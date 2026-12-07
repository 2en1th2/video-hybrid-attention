"""Chunk-causal attention operators for unpadded Wan video tokens."""
import math

import torch
import torch.nn.functional as F
from torch import nn

METHODS = ("CausalForcing", "ARL2", "FrameGDN", "VDN", "LinVideo", "VHA")


def rotary(x, grid, freqs, start):
    frames, height, width = grid
    half = x.size(-1) // 2
    nt = half - 2 * (half // 3)
    ft, fy, fx = freqs.split((nt, half // 3, half // 3), dim=-1)
    phase = torch.cat([
        ft[start:start + frames, None, None].expand(frames, height, width, -1),
        fy[None, :height, None].expand(frames, height, width, -1),
        fx[None, None, :width].expand(frames, height, width, -1),
    ], -1).reshape(1, 1, frames * height * width, half)
    pairs = torch.view_as_complex(x.double().reshape(*x.shape[:-1], half, 2))
    return torch.view_as_real(pairs * phase).flatten(-2).to(x.dtype)


def mapped(x, weight):
    return torch.einsum("bhnd,hde->bhne", x, weight.to(x.dtype))


def joint_fit(prior, k, v, beta):
    weighted = (beta * k).transpose(-1, -2)
    gram = weighted @ k
    eye = torch.eye(k.size(-1), device=k.device)
    chol = torch.linalg.cholesky(eye + (gram + gram.transpose(-1, -2)) * 0.5)
    return torch.cholesky_solve(prior + weighted @ v, chol)


def update(method, state, k, v, log_a, beta, spatial):
    # Float32 sufficient statistics. Each frame occupies 'spatial' consecutive tokens.
    frames = k.size(-2) // spatial
    if not frames:
        return state
    with torch.autocast(device_type=k.device.type, enabled=False):
        k, v, log_a, beta = (a.float() for a in (k, v, log_a, beta))
        if method == "ARL2":
            if k.is_cuda:
                from fla.ops.gated_delta_rule import chunk_gated_delta_rule
                key = k.transpose(1, 2).contiguous().bfloat16()
                _, final = chunk_gated_delta_rule(
                    q=key, k=key, v=v.transpose(1, 2).contiguous().bfloat16(),
                    g=log_a.squeeze(-1).transpose(1, 2).contiguous(),
                    beta=beta.squeeze(-1).transpose(1, 2).contiguous(),
                    initial_state=state, output_final_state=True)
                return final
            for key, value, a, b in zip(*(t.unbind(2) for t in (k, v, log_a, beta))):
                prior = a.exp().unsqueeze(-1) * state
                key = key.unsqueeze(-2)
                residual = value.unsqueeze(-2) - key @ prior
                state = prior + key.transpose(-1, -2) @ (b.unsqueeze(-1) * residual)
            return state
        frame_log_a = log_a.unflatten(2, (frames, spatial)).mean(3).clamp(-30, 0)
        if method == "VHA":
            prior = frame_log_a.sum(2).exp().unsqueeze(-1) * state
            return joint_fit(prior, k, v, beta)
        for i, (key, value, b) in enumerate(zip(k.split(spatial, 2), v.split(spatial, 2), beta.split(spatial, 2))):
            prior = frame_log_a[:, :, i].exp().unsqueeze(-1) * state
            if method == "VDN":
                state = joint_fit(prior, key, value, b)
            else:
                key = key / math.sqrt(spatial)
                state = prior + key.transpose(-1, -2) @ (b * (value - key @ prior))
        return state


class VideoAttention(nn.Module):
    """Wan self_attn interface. For streaming, set cache['update_state'] on each call."""
    def __init__(self, source, method, chunk=3):
        super().__init__()
        if method not in METHODS or chunk <= 0:
            raise ValueError("Unsupported method or chunk size")
        self.method, self.chunk = method, chunk
        self.heads = source.num_heads
        width = source.q.in_features
        self.d = width // self.heads
        for name in ("q", "k", "v", "o", "norm_q", "norm_k"):
            setattr(self, name, getattr(source, name).requires_grad_(False))
        if method == "CausalForcing":
            return
        if method == "LinVideo":
            for name in ("phi_q", "phi_k"):
                w = nn.Parameter(torch.empty(self.heads, self.d, self.d // 2))
                for h in w.unbind(0):
                    nn.init.orthogonal_(h)
                setattr(self, name, w)
            return
        for name in ("phi_q", "phi_k", "phi_v"):
            setattr(self, name, nn.Parameter(torch.eye(self.d).repeat(self.heads, 1, 1)))
        channels = width if method == "VHA" else self.heads
        self.a_proj = nn.Linear(width, channels, bias=False)
        self.b_proj = nn.Linear(width, self.heads, bias=False)
        self.gate_proj = nn.Linear(width, self.heads, bias=False)
        for proj in (self.a_proj, self.b_proj, self.gate_proj):
            nn.init.xavier_uniform_(proj.weight, gain=2 ** -2.5)
        self.A_log = nn.Parameter(torch.empty(channels).uniform_(0, 16).clamp_min(1e-12).log())
        dt = torch.empty(channels).uniform_(math.log(.001), math.log(.1)).exp()
        self.dt_bias = nn.Parameter(dt + torch.log(-torch.expm1(-dt)))

    def heads_view(self, x):
        return x.unflatten(-1, (self.heads, -1)).transpose(1, 2)

    def block(self, x, grid, freqs, start, history, write=True):
        b, n, _ = x.shape
        q0 = self.heads_view(self.norm_q(self.q(x)))
        k0 = self.heads_view(self.norm_k(self.k(x)))
        v = self.heads_view(self.v(x))
        q, k = (rotary(t, grid, freqs, start) for t in (q0, k0))
        h = self.heads
        state = history.get("memory")
        if state is None:
            state = v.new_zeros((b, h, self.d, self.d), dtype=torch.float32)
        if self.method == "LinVideo":
            def feature(t, w):
                logits = mapped(t, w).float()
                return torch.cat([logits.softmax(-1), (-logits).softmax(-1)], -1)
            with torch.autocast(device_type=x.device.type, enabled=False):
                key, query = feature(k.float(), self.phi_k), feature(q.float(), self.phi_q)
                state = state + key.transpose(-1, -2) @ v.float()
                z = history.get("normalizer", 0) + key.sum(2)
                y = (query @ state) / (query @ z.unsqueeze(-1)).clamp_min(1e-6)
            return self.o(y.transpose(1, 2).flatten(2).to(v.dtype)), {"memory": state, "normalizer": z}
        def append(name, t):
            return torch.cat((history[name], t), 2) if name in history else t
        local_k, local_v = append("local_k", k), append("local_v", v)
        y = F.scaled_dot_product_attention(q, local_k, local_v)
        if self.method == "CausalForcing":
            return self.o(y.transpose(1, 2).flatten(2)), {"local_k": local_k, "local_v": local_v}
        query = F.normalize(rotary(mapped(q0, self.phi_q), grid, freqs, start).float(), dim=-1)
        gate = self.gate_proj(x).sigmoid().transpose(1, 2).unsqueeze(-1)
        y = y + (query @ state / math.sqrt(self.d)).to(y.dtype) * gate.to(y.dtype)
        if not write:
            return self.o(y.transpose(1, 2).flatten(2)), history
        key = F.normalize(rotary(mapped(k0, self.phi_k), grid, freqs, start).float(), dim=-1)
        value = mapped(v, self.phi_v)
        log_a = -self.A_log.float().exp() * F.softplus(self.a_proj(x).float() + self.dt_bias.float())
        log_a = log_a.reshape(b, n, h, -1).transpose(1, 2)
        beta = self.b_proj(x).float().sigmoid().transpose(1, 2).unsqueeze(-1)
        if self.method != "VHA":
            beta = beta * 2
        keys = ("write_k", "write_v", "log_a", "beta")
        pending = [append(name, t) for name, t in zip(keys, (key, value, log_a, beta))]
        spatial = grid[1] * grid[2]
        keep = spatial if self.method in ("VDN", "VHA") else 0
        stop = local_k.size(2) - keep
        result = {"memory": update(self.method, state, *(t[:, :, :stop] for t in pending), spatial)}
        if keep:
            result.update({name: t[:, :, stop:].contiguous() for name, t in
                           zip((*keys, "local_k", "local_v"), (*pending, local_k, local_v))})
        return self.o(y.transpose(1, 2).flatten(2)), result

    def forward(self, x, seq_lens, grid_sizes, freqs, block_mask=None, kv_cache=None,
                current_start=0, cache_start=None):
        grid = tuple(int(i) for i in grid_sizes[0].tolist())
        frames, height, width = grid
        spatial = height * width
        if not (grid_sizes == grid_sizes[0]).all() or math.prod(grid) != x.size(1) or not (seq_lens == x.size(1)).all():
            raise ValueError("Expected a uniform unpadded video grid")
        if kv_cache is not None:
            if frames != self.chunk or current_start != kv_cache.get("vha_cursor", 0):
                raise ValueError("Streaming requires the next aligned complete chunk")
            if type(kv_cache.get("update_state")) is not bool:
                raise ValueError("Set update_state=False for denoising and True for the clean pass")
            y, state = self.block(x, grid, freqs, current_start // spatial, kv_cache.get("vha_state", {}), kv_cache["update_state"])
            if kv_cache["update_state"]:
                kv_cache.update(vha_state={k: v.detach() for k, v in state.items()}, vha_cursor=current_start + x.size(1))
                for key in ("global_end_index", "local_end_index"):
                    if key in kv_cache:
                        kv_cache[key].fill_(kv_cache["vha_cursor"])
            return y
        history, rows = {}, []
        for start in range(0, frames, self.chunk):
            end = min(start + self.chunk, frames)
            y, history = self.block(x[:, start*spatial:end*spatial], (end-start, height, width),
                                    freqs, start, history)
            rows.append(y)
        return torch.cat(rows, 1)
