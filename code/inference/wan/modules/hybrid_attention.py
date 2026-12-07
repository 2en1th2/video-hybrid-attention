# Modified for the VHA release.
# Copyright 2026 Kunyang Li, Mubarak Shah, Yuzhang Shang (ARL²)
# Licensed under the Apache License, Version 2.0
"""Causal block attention with a bounded local window and gated historical memory.

For VHA, use the `vdn` rule and one overlapping clean frame. Each chunk reads
the same historical state during denoising. The clean-context pass jointly fits
the outgoing frames once they leave the local window.
"""

import math
import os
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from fla.modules.l2norm import l2_norm
from wan.modules.model import WanRMSNorm, rope_apply
from wan.modules.causal_model import causal_rope_apply, CausalWanSelfAttention


class HybridBlockAttention(nn.Module):

    def __init__(
        self,
        dim: int,
        num_heads: int,
        num_frame_per_block: int = 1,
        local_attn_size: int = -1,
        sink_size: int = 0,
        qk_norm: bool = True,
        eps: float = 1e-6,
        overlap_frames: Optional[int] = None,
    ):
        super().__init__()
        assert dim % num_heads == 0
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.num_frame_per_block = num_frame_per_block
        self.local_attn_size = local_attn_size
        self.sink_size = sink_size
        self.qk_norm = qk_norm
        self.eps = eps
        self.scale = self.head_dim ** -0.5
        variant = os.environ.get("ARL2_FRAME_GDN_VARIANT", "").strip().lower()
        if variant not in {"explicit", "implicit", "vdn"}:
            raise RuntimeError(
                "ARL2_FRAME_GDN_VARIANT must be explicit, implicit, or vdn"
            )
        self.frame_gdn_variant = variant
        self.memory_rule = "vdn_chunk_joint" if variant == "vdn" else f"{variant}_frame_gdn"
        self.overlap_frames = int(os.environ.get("ARL2_FRAME_GDN_OVERLAP_FRAMES", "0")) if overlap_frames is None else int(overlap_frames)
        self._validate_overlap()

        # === Shared projections (copied from teacher, frozen) ===
        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.o = nn.Linear(dim, dim)
        self.norm_q = WanRMSNorm(dim, eps=eps) if qk_norm else nn.Identity()
        self.norm_k = WanRMSNorm(dim, eps=eps) if qk_norm else nn.Identity()

        # === Per-token gate projections for GDN state update ===
        # VDN predicts decay for each head/key channel, without changing the
        # scalar/head parameterization of the archived explicit/implicit rules.
        decay_dim = dim if variant == "vdn" else num_heads
        self.a_proj = nn.Linear(dim, decay_dim, bias=False)
        self.b_proj = nn.Linear(dim, num_heads, bias=False)
        A = torch.empty(decay_dim, dtype=torch.float32).uniform_(0, 16)
        self.A_log = nn.Parameter(torch.log(A))
        self.A_log._no_weight_decay = True
        dt_min, dt_max = 0.001, 0.1
        dt = torch.exp(
            torch.rand(decay_dim) * (math.log(dt_max) - math.log(dt_min))
            + math.log(dt_min)
        ).clamp(min=1e-4)
        self.dt_bias = nn.Parameter(dt + torch.log(-torch.expm1(-dt)))
        self.dt_bias._no_weight_decay = True

        # === Per-head feature maps for GDN Q/K/V ===
        self.phi_q = nn.Conv1d(dim, dim, kernel_size=1, groups=num_heads, bias=False)
        self.phi_k = nn.Conv1d(dim, dim, kernel_size=1, groups=num_heads, bias=False)
        self.phi_v = nn.Conv1d(dim, dim, kernel_size=1, groups=num_heads, bias=False)

        # === Data-dependent headwise sigmoid gate (replaces inter_gate + gate_proj) ===
        # Per-token per-head: sigmoid(W_h @ x) ∈ R^{B,L,H}
        # Qwen (NeurIPS 2025): headwise ≈ elementwise, head-specific is what matters
        # 18K params vs old 2.36M (130x reduction)
        self.gate_proj = nn.Linear(dim, num_heads, bias=False)
        nn.init.xavier_uniform_(self.gate_proj.weight, gain=2 ** -2.5)

        # === GDN-path LoRA (Stage 2) ===
        self.lora_rank = 0
        self._diagnostics_enabled = False
        self.latest_diagnostics = None
        self._frame_diagnostic_samples = []

        self._init_weights()
        self._init_phi_identity()

    def _init_weights(self):
        nn.init.xavier_uniform_(self.a_proj.weight, gain=2 ** -2.5)
        nn.init.xavier_uniform_(self.b_proj.weight, gain=2 ** -2.5)

    def _validate_overlap(self):
        if not 0 <= self.overlap_frames <= self.num_frame_per_block:
            raise ValueError("overlap_frames must be between 0 and num_frame_per_block")

    def architecture_contract(self):
        """Persist this alongside weights: tensors alone do not encode semantics."""
        self._validate_overlap()
        contract = {
            "frame_gdn_variant": self.frame_gdn_variant,
            "memory_rule": self.memory_rule,
            "overlap_frames": self.overlap_frames,
            "num_frame_per_block": self.num_frame_per_block,
            "context_policy": "past_clean_kv_disjoint_delayed_memory_v1",
            "frame_write_scale": {"explicit": "1_over_spatial_tokens", "implicit": "head_dim_over_spatial_tokens", "vdn": "unscaled_beta"}[self.frame_gdn_variant],
            "vdn_decay": "scalar_per_head_geometric_mean",
        }
        if self.frame_gdn_variant == "vdn":
            contract.update(
                architecture_revision="vdn_chunk_vector_alpha_v2",
                vdn_decay="vector_per_head_key_channel_geometric_mean",
                beta_gate="sigmoid_per_token_per_head",
                write_unit="leaving_overlap_frame_group",
                write_semantics="joint_proximal_once_per_chunk",
                chunk_decay="product_of_committed_frame_alpha",
                temporal_write_weight="none",
            )
        return contract

    def _init_phi_identity(self):
        H, D = self.num_heads, self.head_dim
        with torch.no_grad():
            for phi in (self.phi_q, self.phi_k, self.phi_v):
                phi.weight.zero_()
                for h in range(H):
                    phi.weight[h * D:(h + 1) * D, :, 0] = torch.eye(D)

    def _apply_phi(self, phi, x):
        B, L, H, D = x.shape
        out = phi(x.flatten(2).transpose(1, 2)).transpose(1, 2).contiguous()
        return out.view(B, L, H, D)

    def _apply_output_gate(self, inter_out, x):
        """Headwise sigmoid gate (no RMSNorm — gate handles amplitude implicitly).
        gate: sigmoid(W_h @ x) ∈ R^{B,L,H,1} — per-token per-head scalar.
        """
        B, L, H, D = inter_out.shape
        g = self.gate_proj(x).sigmoid().view(B, L, H, 1)
        return inter_out * g, g

    def set_diagnostics_enabled(self, enabled: bool) -> None:
        self._diagnostics_enabled = bool(enabled)
        if not self._diagnostics_enabled:
            self.latest_diagnostics = None
            self._frame_diagnostic_samples = []

    def _record_frame_diagnostics(
        self,
        *,
        alpha,
        beta,
        state_before,
        state_after,
        solve_diag=None,
        frame_count=None,
    ):
        if not self._diagnostics_enabled:
            return
        with torch.no_grad():
            sample = {
                "alpha_mean": alpha.float().mean(),
                "alpha_std": alpha.float().std(unbiased=False),
                "alpha_min": alpha.float().amin(),
                "alpha_max": alpha.float().amax(),
                "beta_mean": beta.float().mean(),
                "beta_std": beta.float().std(unbiased=False),
                "beta_min": beta.float().amin(),
                "beta_max": beta.float().amax(),
                "state_rms": state_after.float().square().mean().sqrt(),
                "state_max_abs": state_after.float().abs().amax(),
                "state_delta_rms": (
                    state_after.float() - state_before.float()
                ).square().mean().sqrt(),
                "state_delta_max_abs": (
                    state_after.float() - state_before.float()
                ).abs().amax(),
            }
            if solve_diag is not None:
                sample["cholesky_diag_min"] = solve_diag.float().amin()
                sample["cholesky_diag_max"] = solve_diag.float().amax()
                sample["cholesky_diag_ratio"] = (
                    solve_diag.float().amax()
                    / solve_diag.float().amin().clamp_min(self.eps)
                )
            if frame_count is not None:
                sample["committed_frames"] = alpha.new_tensor(frame_count)
            self._frame_diagnostic_samples.append(sample)

    def _update_diagnostics(self, intra_out, inter_out, gated_inter, gate):
        if not self._diagnostics_enabled:
            self.latest_diagnostics = None
            self._frame_diagnostic_samples = []
            return
        with torch.no_grad():
            intra_rms = intra_out.float().pow(2).mean().sqrt()
            inter_raw_rms = inter_out.float().pow(2).mean().sqrt()
            gated_inter_rms = gated_inter.float().pow(2).mean().sqrt()
            gate_f = gate.float()
            self.latest_diagnostics = {
                "memory_rule": self.memory_rule,
                "inter_raw_rms": inter_raw_rms.item(),
                "intra_rms": intra_rms.item(),
                "gated_inter_rms": gated_inter_rms.item(),
                "gated_inter_over_intra": (
                    gated_inter_rms / intra_rms.clamp_min(self.eps)
                ).item(),
                "gate_mean": gate_f.mean().item(),
                "gate_std": gate_f.std(unbiased=False).item(),
                "gate_min": gate_f.amin().item(),
                "gate_max": gate_f.amax().item(),
                "gate_sat_frac": (
                    ((gate_f < 0.05) | (gate_f > 0.95)).float().mean().item()
                ),
            }
            if self._frame_diagnostic_samples:
                keys = sorted(
                    {
                        key
                        for sample in self._frame_diagnostic_samples
                        for key in sample
                    }
                )
                for key in keys:
                    values = [
                        sample[key]
                        for sample in self._frame_diagnostic_samples
                        if key in sample
                    ]
                    # VDN samples are joint commit groups, not frame updates.
                    prefix = "chunk" if self.frame_gdn_variant == "vdn" else "frame"
                    self.latest_diagnostics[f"{prefix}_{key}"] = float(
                        torch.stack(values).mean().item()
                    )
                prefix = "chunk" if self.frame_gdn_variant == "vdn" else "frame"
                self.latest_diagnostics[f"{prefix}_update_count"] = len(
                    self._frame_diagnostic_samples
                )
            self._frame_diagnostic_samples = []

    def enable_gdn_lora(self, rank=16, alpha=32.0):
        dim = self.dim
        self.lora_rank = rank
        self.lora_alpha = alpha
        self.lora_scale = alpha / rank
        self.lora_q_A = nn.Parameter(torch.zeros(dim, rank))
        self.lora_q_B = nn.Parameter(torch.zeros(rank, dim))
        nn.init.kaiming_uniform_(self.lora_q_A, a=5 ** 0.5)
        self.lora_k_A = nn.Parameter(torch.zeros(dim, rank))
        self.lora_k_B = nn.Parameter(torch.zeros(rank, dim))
        nn.init.kaiming_uniform_(self.lora_k_A, a=5 ** 0.5)
        self.lora_v_A = nn.Parameter(torch.zeros(dim, rank))
        self.lora_v_B = nn.Parameter(torch.zeros(rank, dim))
        nn.init.kaiming_uniform_(self.lora_v_A, a=5 ** 0.5)
        return [self.lora_q_A, self.lora_q_B,
                self.lora_k_A, self.lora_k_B,
                self.lora_v_A, self.lora_v_B]

    def _lora_delta(self, x, A, B):
        return ((x @ A) @ B) * self.lora_scale

    @classmethod
    def from_teacher(cls, teacher_attn, num_frame_per_block=1):
        hybrid = cls(
            dim=teacher_attn.dim, num_heads=teacher_attn.num_heads,
            num_frame_per_block=num_frame_per_block,
            local_attn_size=teacher_attn.local_attn_size,
            sink_size=teacher_attn.sink_size,
            qk_norm=teacher_attn.qk_norm, eps=teacher_attn.eps)
        for name in ('q', 'k', 'v', 'o', 'norm_q', 'norm_k'):
            getattr(hybrid, name).load_state_dict(
                getattr(teacher_attn, name).state_dict())
        return hybrid

    def _intra_block_attention(self, roped_q, roped_k, v, num_blocks, block_seqlen):
        B = roped_q.shape[0]
        H, D = self.num_heads, self.head_dim
        q_b = roped_q[:, :num_blocks * block_seqlen].reshape(
            B * num_blocks, block_seqlen, H, D).transpose(1, 2)
        k_b = roped_k[:, :num_blocks * block_seqlen].reshape(
            B * num_blocks, block_seqlen, H, D).transpose(1, 2)
        v_b = v[:, :num_blocks * block_seqlen].reshape(
            B * num_blocks, block_seqlen, H, D).transpose(1, 2)
        out = F.scaled_dot_product_attention(q_b, k_b, v_b)
        return out.transpose(1, 2).reshape(B, num_blocks * block_seqlen, H, D)

    def _overlap_attention(self, q, k, v, num_blocks, block_seqlen, frame_seqlen, history_k=None, history_v=None):
        """Core queries only. Previous *clean* frames are KV, never new queries.

        In TF, history_k/v are the clean stream, while k/v are the current
        clean or noisy stream. No token from a later block is visible.
        """
        past_k = k if history_k is None else history_k
        past_v = v if history_v is None else history_v
        halo = self.overlap_frames * frame_seqlen
        # Chunk 0 has no history. All later chunks have a complete halo because
        # O <= C. Two unmasked SDPA calls avoid an arbitrary padding mask that
        # could disable a fused attention backend on CUDA.
        first = self._intra_block_attention(q[:, :block_seqlen], k[:, :block_seqlen], v[:, :block_seqlen], 1, block_seqlen)
        if num_blocks == 1:
            return first
        keys_by_block, values_by_block = [], []
        for i in range(1, num_blocks):
            s, e = i * block_seqlen, (i + 1) * block_seqlen
            lo = max(0, s - halo)
            keys = torch.cat((past_k[:, lo:s], k[:, s:e]), dim=1)
            values = torch.cat((past_v[:, lo:s], v[:, s:e]), dim=1)
            keys_by_block.append(keys)
            values_by_block.append(values)
        B, _, H, D = q.shape
        count = num_blocks - 1
        q_batch = q[:, block_seqlen:].reshape(B * count, block_seqlen, H, D).transpose(1, 2)
        k_batch = torch.stack(keys_by_block, dim=1).reshape(B * count, block_seqlen + halo, H, D).transpose(1, 2)
        v_batch = torch.stack(values_by_block, dim=1).reshape(B * count, block_seqlen + halo, H, D).transpose(1, 2)
        output = F.scaled_dot_product_attention(q_batch, k_batch, v_batch)
        return torch.cat((first, output.transpose(1, 2).reshape(B, count * block_seqlen, H, D)), dim=1)

    # ── Block-level query + legacy frame / VDN joint chunk writes ──

    def _prepare_frame_gates(self, x_frame):
        """Frame decay and token/head write weight, with explicit semantics.

        Historical ARL2 predicts a tokenwise log decay. We summarize each
        frame with a permutation-invariant spatial geometric mean:
        alpha = exp(mean(log_decay)). VDN alpha is [B,H,key_dim]; legacy
        alpha is [B,H]. VDN beta is sigmoid per spatial token/head as in the
        official VDN implementation. Legacy variants keep 2*sigmoid.
        """
        log_decay = -self.A_log.float().exp()[None, None, :] * F.softplus(
            self.a_proj(x_frame).float() + self.dt_bias.float()[None, None, :]
        )
        log_alpha = log_decay.mean(dim=1).clamp(min=-30.0, max=0.0)
        alpha = log_alpha.exp()
        beta = self.b_proj(x_frame).float().sigmoid()
        if self.frame_gdn_variant == "vdn":
            alpha = alpha.reshape(x_frame.shape[0], self.num_heads, self.head_dim)
        else:
            beta = beta * 2.0
        return alpha, beta

    def _explicit_frame_update(self, state, k_frame, v_frame, alpha, beta):
        """SANA-style explicit frame delta rule in ARL2 state orientation.

        ARL2 keys are already L2-normalized.  Dividing by sqrt(S), rather than
        sqrt(D*S), therefore matches SANA's frame normalization without an
        extra head-dimension shrinkage.
        """
        spatial_tokens = k_frame.shape[1]
        k_hat = k_frame.float() * (float(spatial_tokens) ** -0.5)
        v_fp32 = v_frame.float()
        prior = alpha[..., None, None] * state.float()
        prediction = torch.einsum("bshd,bhdv->bshv", k_hat, prior)
        residual = v_fp32 - prediction
        delta = torch.einsum(
            "bshd,bshv->bhdv", k_hat, beta[..., None] * residual
        )
        return prior + delta, None

    def _implicit_frame_update(self, state, k_frame, v_frame, alpha, beta):
        """Implicit proximal frame update solved by batched FP32 Cholesky.

        M_new = (I + K^T Gamma K)^-1 (alpha*M_old + K^T Gamma V)
        in the [key_dim, value_dim] ARL2 state orientation.  Gamma uses the
        D/S frame scaling advocated for L2-normalized spatial keys.
        """
        _, spatial_tokens, _, head_dim = k_frame.shape
        k_fp32 = k_frame.float()
        v_fp32 = v_frame.float()
        rho = beta * (float(head_dim) / float(spatial_tokens))
        gram = torch.einsum(
            "bshd,bshe->bhde", k_fp32, rho[..., None] * k_fp32
        )
        write = torch.einsum(
            "bshd,bshv->bhdv", k_fp32, rho[..., None] * v_fp32
        )
        eye = torch.eye(
            head_dim, device=state.device, dtype=torch.float32
        ).view(1, 1, head_dim, head_dim)
        system = eye + 0.5 * (gram + gram.transpose(-1, -2))
        chol = torch.linalg.cholesky(system)
        rhs = alpha[..., None, None] * state.float() + write
        return torch.cholesky_solve(rhs, chol), chol.diagonal(
            dim1=-2, dim2=-1
        )

    def _vdn_frame_update(self, state, k_frame, v_frame, alpha, beta):
        """Single-frame special case of the joint VDN proximal write.

        alpha has [B,H,key_dim] shape and scales state rows. Unlike legacy
        implicit, beta is NOT rescaled by D/U. Production chunk commits use
        _apply_write_group to solve once for all departing frames.
        """
        with torch.autocast(device_type=k_frame.device.type, enabled=False):
            k, v = k_frame.float(), v_frame.float()
            gram = torch.einsum("buhd,buhe->bhde", k, beta.float()[..., None] * k)
            write = torch.einsum("buhd,buhv->bhdv", k, beta.float()[..., None] * v)
            eye = torch.eye(k.shape[-1], device=k.device, dtype=torch.float32)
            chol = torch.linalg.cholesky(eye + 0.5 * (gram + gram.transpose(-1, -2)))
            result = torch.cholesky_solve(alpha.float()[..., None] * state.float() + write, chol)
        return result, chol.diagonal(dim1=-2, dim2=-1)

    def _frame_write_statistics(self, x, k, v, frame_seqlen):
        """Batch frame-local sufficient statistics, without updating memory.

        Pending halo stores sufficient statistics, not hidden activations.
        VDN retains Gram/write matrices for one joint solve at commit time.
        Legacy implicit still batches frame Cholesky. Inference calls this
        only on clean writes. No inverse is materialized.
        """
        B, L, H, D = k.shape
        if L % frame_seqlen:
            raise ValueError("Frame write requires complete frames")
        frames = L // frame_seqlen
        alpha, beta = self._prepare_frame_gates(x.reshape(B * frames, frame_seqlen, self.dim))
        alpha = alpha.reshape(B, frames, H, D) if self.frame_gdn_variant == "vdn" else alpha.reshape(B, frames, H)
        beta = beta.reshape(B, frames, frame_seqlen, H)
        k = k.float().reshape(B, frames, frame_seqlen, H, D)
        v = v.float().reshape(B, frames, frame_seqlen, H, D)
        rho = beta
        if self.frame_gdn_variant == "explicit":
            k = k * (frame_seqlen ** -0.5)
        elif self.frame_gdn_variant == "implicit":
            rho = beta * (D / frame_seqlen)
        with torch.autocast(device_type=k.device.type, enabled=False):
            gram = torch.einsum("bfuhd,bfuhe->bfhde", k, rho[..., None] * k)
            write = torch.einsum("bfuhd,bfuhv->bfhdv", k, rho[..., None] * v)
            chol = None
            if self.frame_gdn_variant == "implicit":
                eye = torch.eye(D, device=k.device, dtype=torch.float32)
                chol = torch.linalg.cholesky(eye + 0.5 * (gram + gram.transpose(-1, -2)))
        return [dict(alpha=alpha[:, f], beta=beta[:, f] if self._diagnostics_enabled else None,
                     write=write[:, f], gram=gram[:, f] if chol is None else None,
                     chol=chol[:, f] if chol is not None else None) for f in range(frames)]

    def _apply_frame_statistics(self, state, stats):
        if self.frame_gdn_variant == "vdn":
            return self._apply_write_group(state, [stats])
        chol = stats["chol"]
        with torch.autocast(device_type=state.device.type, enabled=False):
            prior = stats["alpha"][..., None, None] * state.float()
            if chol is None:
                result = prior + stats["write"] - stats["gram"] @ prior
            else:
                result = torch.cholesky_solve(prior + stats["write"], chol)
        if self._diagnostics_enabled and stats["beta"] is not None:
            self._record_frame_diagnostics(alpha=stats["alpha"], beta=stats["beta"], state_before=state, state_after=result,
                solve_diag=chol.diagonal(dim1=-2, dim2=-1) if chol is not None else None)
        return result

    def _apply_write_group(self, state, statistics):
        """Commit each departing frame exactly once, jointly for VDN.

        M' = solve(I + sum_f G_f, diag(prod_f alpha_f) M + sum_f P_f).
        This defines a NEW proximal objective, not an equivalent factorization
        of sequential frame updates. There are no extra temporal write weights.
        RoPE remains on Q/K at the frames' original absolute positions.
        """
        if not statistics:
            return state
        if self.frame_gdn_variant != "vdn":
            for stats in statistics:
                state = self._apply_frame_statistics(state, stats)
            return state
        with torch.autocast(device_type=state.device.type, enabled=False):
            alpha = torch.stack([s["alpha"].float() for s in statistics], dim=0).prod(dim=0)
            gram = torch.stack([s["gram"].float() for s in statistics], dim=0).sum(dim=0)
            write = torch.stack([s["write"].float() for s in statistics], dim=0).sum(dim=0)
            eye = torch.eye(state.shape[-2], device=state.device, dtype=torch.float32)
            chol = torch.linalg.cholesky(eye + 0.5 * (gram + gram.transpose(-1, -2)))
            result = torch.cholesky_solve(alpha[..., None] * state.float() + write, chol)
        # Do not invent beta observations if diagnostics were disabled while
        # any pending frame was produced. Log complete commit groups only.
        if self._diagnostics_enabled and all(s["beta"] is not None for s in statistics):
            self._record_frame_diagnostics(
                alpha=alpha, beta=torch.cat([s["beta"] for s in statistics], dim=1),
                state_before=state, state_after=result,
                solve_diag=chol.diagonal(dim1=-2, dim2=-1),
                frame_count=len(statistics),
            )
        return result

    def _update_one_frame(self, state, x_frame, k_frame, v_frame):
        alpha, beta = self._prepare_frame_gates(x_frame)
        state_before = state
        if self.frame_gdn_variant == "explicit":
            state, solve_diag = self._explicit_frame_update(
                state, k_frame, v_frame, alpha, beta
            )
        elif self.frame_gdn_variant == "implicit":
            state, solve_diag = self._implicit_frame_update(
                state, k_frame, v_frame, alpha, beta
            )
        else:
            state, solve_diag = self._vdn_frame_update(state, k_frame, v_frame, alpha, beta)
        self._record_frame_diagnostics(
            alpha=alpha,
            beta=beta,
            state_before=state_before,
            state_after=state,
            solve_diag=solve_diag,
        )
        return state

    def _update_block_by_frame(
        self, state, x_block, k_block, v_block, frame_seqlen
    ):
        if x_block.shape[1] % frame_seqlen:
            raise RuntimeError("Block token count is not divisible by frame_seqlen")
        if self.frame_gdn_variant == "vdn":
            return self._apply_write_group(state, self._frame_write_statistics(
                x_block, k_block, v_block, frame_seqlen))
        for start in range(0, x_block.shape[1], frame_seqlen):
            end = start + frame_seqlen
            state = self._update_one_frame(
                state,
                x_block[:, start:end],
                k_block[:, start:end],
                v_block[:, start:end],
            )
        return state

    def _inter_block_gdn(self, x, q_l2, k_l2, v_gdn, num_blocks, block_seqlen,
                         frame_seqlen,
                         initial_state=None):
        """Block-level pre-update read + variant-specific chunk commit.

        State updates:
          - All tokens in a block query the SAME pre-update state → spatial consistency
          - Legacy ordered frames / VDN joint write after each block read
          - Mathematically identical to inference behavior
        """
        B, H, D = q_l2.shape[0], self.num_heads, self.head_dim
        state = initial_state if initial_state is not None else \
            torch.zeros(B, H, D, D, device=q_l2.device, dtype=torch.float32)

        if self.overlap_frames:
            outputs, state = self._inter_overlap(x, [q_l2], k_l2, v_gdn,
                num_blocks, block_seqlen, frame_seqlen, state)
            return outputs[0], state

        self._frame_diagnostic_samples = []
        inter_outs = []
        for i in range(num_blocks):
            s, e = i * block_seqlen, (i + 1) * block_seqlen

            # Query: ALL tokens in block query the SAME state (block-level)
            inter_raw = torch.einsum(
                'bthd,bhdv->bthv', q_l2[:, s:e], state.type_as(q_l2)) * self.scale
            inter_outs.append(inter_raw)

            # All tokens read the same pre-update state. VDN jointly commits
            # the clean block; legacy variants commit its frames sequentially.
            state = self._update_block_by_frame(
                state,
                x[:, s:e],
                k_l2[:, s:e],
                v_gdn[:, s:e],
                frame_seqlen,
            )

        return torch.cat(inter_outs, dim=1), state

    def _inter_block_gdn_tf(self, x, q_l2, k_l2, v_gdn, num_blocks,
                            block_seqlen, frame_seqlen):
        """Block-level query for teacher forcing (clean/noisy split)."""
        B, H, D = q_l2.shape[0], self.num_heads, self.head_dim
        L_half = num_blocks * block_seqlen

        q_clean, q_noisy = q_l2[:, :L_half], q_l2[:, L_half:]
        k_clean = k_l2[:, :L_half]
        v_clean = v_gdn[:, :L_half]

        x_clean = x[:, :L_half]
        state = torch.zeros(B, H, D, D, device=q_l2.device, dtype=torch.float32)
        if self.overlap_frames:
            outputs, _ = self._inter_overlap(x_clean, [q_clean, q_noisy], k_clean, v_clean,
                num_blocks, block_seqlen, frame_seqlen, state)
            return torch.cat(outputs, dim=1)
        self._frame_diagnostic_samples = []
        clean_outs, noisy_outs = [], []

        for i in range(num_blocks):
            s, e = i * block_seqlen, (i + 1) * block_seqlen
            sc = state.type_as(q_clean)
            # Block-level query: both clean and noisy tokens see same state
            clean_outs.append(torch.einsum('bthd,bhdv->bthv', q_clean[:, s:e], sc) * self.scale)
            noisy_outs.append(torch.einsum('bthd,bhdv->bthv', q_noisy[:, s:e], sc) * self.scale)
            # State updated from clean frames only.
            state = self._update_block_by_frame(
                state,
                x_clean[:, s:e],
                k_clean[:, s:e],
                v_clean[:, s:e],
                frame_seqlen,
            )

        return torch.cat([torch.cat(clean_outs, 1), torch.cat(noisy_outs, 1)], 1)

    def _inter_overlap(self, x_clean, queries, k_clean, v_clean, num_blocks, block_seqlen, frame_seqlen, state):
        """Delayed writes: remote state excludes the exact local halo.

        This causal migration uses no future frames and no VDN bidirectional
        scan/decay bridge. Read time is the boundary before the retained halo.
        """
        self._frame_diagnostic_samples = []
        pending, outputs = [], [[] for _ in queries]
        for i in range(num_blocks):
            s, e = i * block_seqlen, (i + 1) * block_seqlen
            for out, q in zip(outputs, queries):
                out.append(torch.einsum("bthd,bhdv->bthv", q[:, s:e], state.type_as(q)) * self.scale)
            pending.extend(self._frame_write_statistics(x_clean[:, s:e], k_clean[:, s:e], v_clean[:, s:e], frame_seqlen))
            to_write = max(0, len(pending) - self.overlap_frames)
            state = self._apply_write_group(state, pending[:to_write])
            pending = pending[to_write:]
        return [torch.cat(out, dim=1) for out in outputs], state

    # ── GDN Q/K/V preparation ──

    def _prepare_gdn_qkv(self, q_gdn_base, k_gdn_base, v, grid_sizes, freqs,
                          is_inference=False, start_frame=0):
        """phi → RoPE → L2Norm (Q/K), phi_v (V)."""
        q_phi = self._apply_phi(self.phi_q, q_gdn_base)
        if is_inference:
            q_roped = causal_rope_apply(q_phi, grid_sizes, freqs, start_frame=start_frame)
        else:
            q_roped = rope_apply(q_phi, grid_sizes, freqs)
        q_gdn = l2_norm(q_roped.type_as(q_phi))

        k_phi = self._apply_phi(self.phi_k, k_gdn_base)
        if is_inference:
            k_roped = causal_rope_apply(k_phi, grid_sizes, freqs, start_frame=start_frame)
        else:
            k_roped = rope_apply(k_phi, grid_sizes, freqs)
        k_gdn = l2_norm(k_roped.type_as(k_phi))

        v_gdn = self._apply_phi(self.phi_v, v)

        return q_gdn, k_gdn, v_gdn

    # ── Forward paths ──

    def forward(self, x, seq_lens, grid_sizes, freqs, block_mask,
                kv_cache=None, current_start=0, cache_start=None):
        self._validate_overlap()
        B, L, _ = x.shape
        H, D = self.num_heads, self.head_dim
        if cache_start is None:
            cache_start = current_start

        q_raw, k_raw, v_raw = self.q(x), self.k(x), self.v(x)
        q = self.norm_q(q_raw).view(B, L, H, D)
        k = self.norm_k(k_raw).view(B, L, H, D)
        v = v_raw.view(B, L, H, D)

        if self.lora_rank > 0:
            q_gdn_base = self.norm_q(q_raw + self._lora_delta(x, self.lora_q_A, self.lora_q_B)).view(B, L, H, D)
            k_gdn_base = self.norm_k(k_raw + self._lora_delta(x, self.lora_k_A, self.lora_k_B)).view(B, L, H, D)
            v_for_gdn = (v_raw + self._lora_delta(x, self.lora_v_A, self.lora_v_B)).view(B, L, H, D)
        else:
            q_gdn_base, k_gdn_base = q, k
            v_for_gdn = v

        if kv_cache is not None:
            recorded = kv_cache.get("frame_gdn_contract")
            if recorded is not None and recorded != self.architecture_contract():
                raise RuntimeError("Cannot reuse cache after changing context/write configuration")
            if self.overlap_frames or self.frame_gdn_variant == "vdn":
                if not torch.all(grid_sizes == grid_sizes[0]) or int(torch.prod(grid_sizes[0]).item()) != L or not torch.all(seq_lens == L):
                    raise RuntimeError("Context inference requires equal, unpadded current-block grids")
            return self._forward_inference(x, q, k, v, q_gdn_base, k_gdn_base, v_for_gdn,
                                           grid_sizes, freqs, kv_cache, current_start, cache_start)

        frame_seqlen = math.prod(grid_sizes[0][1:]).item()
        num_frames = grid_sizes[0][0].item()
        block_seqlen = frame_seqlen * self.num_frame_per_block
        num_blocks = num_frames // self.num_frame_per_block
        is_tf = (L == seq_lens[0].item() * 2)
        if self.overlap_frames or self.frame_gdn_variant == "vdn":
            if num_frames % self.num_frame_per_block or num_frames < 1:
                raise ValueError("Experimental context requires complete causal blocks")
            expected = num_frames * frame_seqlen * (2 if is_tf else 1)
            if L != expected or not torch.all(grid_sizes == grid_sizes[0]):
                raise ValueError("Experimental context requires equal unpadded grids; no silent truncation")

        if is_tf:
            return self._forward_train_tf(x, q, k, v, q_gdn_base, k_gdn_base, v_for_gdn,
                                          grid_sizes, freqs, num_blocks, block_seqlen, frame_seqlen)
        else:
            return self._forward_train(x, q, k, v, q_gdn_base, k_gdn_base, v_for_gdn,
                                       grid_sizes, freqs, num_blocks, block_seqlen, frame_seqlen)

    def _forward_train(self, x, q, k, v, q_gdn_base, k_gdn_base, v_for_gdn,
                       grid_sizes, freqs, num_blocks, block_seqlen, frame_seqlen):
        B, L, H, D = q.shape

        roped_q = rope_apply(q, grid_sizes, freqs).type_as(v)
        roped_k = rope_apply(k, grid_sizes, freqs).type_as(v)
        if self.overlap_frames:
            intra_out = self._overlap_attention(roped_q, roped_k, v, num_blocks, block_seqlen, frame_seqlen)
        else:
            intra_out = self._intra_block_attention(roped_q, roped_k, v, num_blocks, block_seqlen)

        q_gdn, k_gdn, v_gdn = self._prepare_gdn_qkv(
            q_gdn_base, k_gdn_base, v_for_gdn, grid_sizes, freqs)

        inter_out, _ = self._inter_block_gdn(
            x, q_gdn, k_gdn, v_gdn, num_blocks, block_seqlen, frame_seqlen
        )

        o_inter, gate = self._apply_output_gate(inter_out, x)
        self._update_diagnostics(intra_out, inter_out, o_inter, gate)
        output = intra_out + o_inter.type_as(intra_out)

        return self.o(output.flatten(2))

    def _forward_train_tf(self, x, q, k, v, q_gdn_base, k_gdn_base, v_for_gdn,
                          grid_sizes, freqs, num_blocks, block_seqlen, frame_seqlen):
        B, L, H, D = q.shape
        L_half = num_blocks * block_seqlen

        q_c, q_n = q[:, :L_half], q[:, L_half:]
        k_c, k_n = k[:, :L_half], k[:, L_half:]
        v_c, v_n = v[:, :L_half], v[:, L_half:]

        rq_c = rope_apply(q_c, grid_sizes, freqs).type_as(v)
        rk_c = rope_apply(k_c, grid_sizes, freqs).type_as(v)
        rq_n = rope_apply(q_n, grid_sizes, freqs).type_as(v)
        rk_n = rope_apply(k_n, grid_sizes, freqs).type_as(v)

        if self.overlap_frames:
            intra_out = torch.cat([
                self._overlap_attention(rq_c, rk_c, v_c, num_blocks, block_seqlen, frame_seqlen),
                self._overlap_attention(rq_n, rk_n, v_n, num_blocks, block_seqlen, frame_seqlen, rk_c, v_c),
            ], dim=1)
        else:
            intra_out = torch.cat([
                self._intra_block_attention(rq_c, rk_c, v_c, num_blocks, block_seqlen),
                self._intra_block_attention(rq_n, rk_n, v_n, num_blocks, block_seqlen),
            ], dim=1)

        if self.overlap_frames or self.frame_gdn_variant == "vdn":
            # Wan rope_apply rotates only grid F*H*W tokens. Rotate each
            # clean/noisy half separately, with matching temporal origins.
            clean = self._prepare_gdn_qkv(q_gdn_base[:, :L_half], k_gdn_base[:, :L_half], v_for_gdn[:, :L_half], grid_sizes, freqs)
            noisy = self._prepare_gdn_qkv(q_gdn_base[:, L_half:], k_gdn_base[:, L_half:], v_for_gdn[:, L_half:], grid_sizes, freqs)
            q_gdn, k_gdn, v_gdn = [torch.cat((a, b), dim=1) for a, b in zip(clean, noisy)]
        else:
            q_gdn, k_gdn, v_gdn = self._prepare_gdn_qkv(
                q_gdn_base, k_gdn_base, v_for_gdn, grid_sizes, freqs)

        inter_out = self._inter_block_gdn_tf(
            x, q_gdn, k_gdn, v_gdn, num_blocks, block_seqlen, frame_seqlen
        )

        o_inter, gate = self._apply_output_gate(inter_out, x)
        self._update_diagnostics(intra_out, inter_out, o_inter, gate)
        output = intra_out + o_inter.type_as(intra_out)

        return self.o(output.flatten(2))

    def _forward_inference(self, x, q, k, v, q_gdn_base, k_gdn_base, v_for_gdn,
                           grid_sizes, freqs, kv_cache, current_start, cache_start):
        B, L, H, D = q.shape
        frame_seqlen = math.prod(grid_sizes[0][1:]).item()
        csf = current_start // frame_seqlen

        if self.overlap_frames or self.frame_gdn_variant == "vdn":
            return self._forward_inference_context(x, q, k, v, q_gdn_base, k_gdn_base,
                v_for_gdn, grid_sizes, freqs, kv_cache, current_start, frame_seqlen)

        roped_q = causal_rope_apply(q, grid_sizes, freqs, start_frame=csf).type_as(v)
        roped_k = causal_rope_apply(k, grid_sizes, freqs, start_frame=csf).type_as(v)
        intra_out = self._intra_block_attention(roped_q, roped_k, v, 1, L)

        # q_gdn is always needed to query the pre-update state.
        q_phi = self._apply_phi(self.phi_q, q_gdn_base)
        q_roped = causal_rope_apply(q_phi, grid_sizes, freqs, start_frame=csf)
        q_gdn = l2_norm(q_roped.type_as(q_phi))

        state = kv_cache.get("gdn_state", None)
        if state is None:
            state = torch.zeros(B, H, D, D, device=x.device, dtype=torch.float32)

        # Block-level query: all tokens in current block query same state
        inter_out = torch.einsum(
            'bthd,bhdv->bthv', q_gdn, state.type_as(q_gdn)) * self.scale

        # State update: only when update_state=True (skip during denoising).
        # k_gdn/v_gdn/g/beta are only consumed by frame writes, so defer them
        # — avoids 2 phi Conv1d + 1 rope + 1 l2norm + a_proj/b_proj per denoising
        # pass (4 of 5 passes per video block).
        if kv_cache.get("update_state", True):
            k_phi = self._apply_phi(self.phi_k, k_gdn_base)
            k_roped = causal_rope_apply(k_phi, grid_sizes, freqs, start_frame=csf)
            k_gdn = l2_norm(k_roped.type_as(k_phi))
            v_gdn = self._apply_phi(self.phi_v, v_for_gdn)

            new_state = self._update_block_by_frame(
                state,
                x,
                k_gdn,
                v_gdn,
                frame_seqlen,
            )
            kv_cache["gdn_state"] = new_state
            current_end = current_start + L
            if "global_end_index" not in kv_cache:
                kv_cache["global_end_index"] = torch.tensor(current_end, device=x.device)
            else:
                kv_cache["global_end_index"].fill_(current_end)

        # Diagnostics are only consumed by WanLayerAligner during training;
        # skip the per-layer fp32 materialization + .item() CUDA syncs at inference.
        o_inter, _ = self._apply_output_gate(inter_out, x)
        output = intra_out + o_inter.type_as(intra_out)
        return self.o(output.flatten(2))

    def _forward_inference_context(self, x, q, k, v, q_base, k_base, v_base,
                                   grid_sizes, freqs, cache, current_start, frame_seqlen):
        B, L, H, D = q.shape
        current_start = int(current_start)
        if L != self.num_frame_per_block * frame_seqlen or current_start % L:
            raise RuntimeError("Context inference requires aligned full causal blocks")
        contract = self.architecture_contract()
        if "frame_gdn_contract" in cache and cache["frame_gdn_contract"] != contract:
            raise RuntimeError("Cannot reuse cache after changing context/write configuration")
        expected_start = cache.get("frame_gdn_next_start", 0)
        if current_start != expected_start:
            raise RuntimeError("Repeated, skipped, or out-of-order block; use a fresh cache per sequence")
        if "frame_gdn_contract" not in cache and cache.get("gdn_state") is not None:
            raise RuntimeError("Legacy recurrent state cannot be imported into experimental context")
        csf = current_start // frame_seqlen
        rq = causal_rope_apply(q, grid_sizes, freqs, start_frame=csf).type_as(v)
        rk = causal_rope_apply(k, grid_sizes, freqs, start_frame=csf).type_as(v)
        old_k, old_v = cache.get("overlap_k"), cache.get("overlap_v")
        keys = rk if old_k is None else torch.cat((old_k, rk), dim=1)
        values = v if old_v is None else torch.cat((old_v, v), dim=1)
        intra = F.scaled_dot_product_attention(rq.transpose(1, 2), keys.transpose(1, 2), values.transpose(1, 2)).transpose(1, 2)
        q_phi = self._apply_phi(self.phi_q, q_base)
        q_gdn = l2_norm(causal_rope_apply(q_phi, grid_sizes, freqs, start_frame=csf).type_as(q_phi))
        state = cache.get("gdn_state")
        if state is None:
            state = torch.zeros(B, H, D, D, device=x.device, dtype=torch.float32)
        inter = torch.einsum("bthd,bhdv->bthv", q_gdn, state.type_as(q_gdn)) * self.scale
        # Denoising reads do not mutate any cache. Only one final clean pass
        # commits the new block. A caller must opt out of writes explicitly.
        if cache.get("update_state", True):
            k_phi = self._apply_phi(self.phi_k, k_base)
            k_gdn = l2_norm(causal_rope_apply(k_phi, grid_sizes, freqs, start_frame=csf).type_as(k_phi))
            v_gdn = self._apply_phi(self.phi_v, v_base)
            pending = list(cache.get("pending_frame_writes", []))
            pending.extend(self._frame_write_statistics(x, k_gdn, v_gdn, frame_seqlen))
            to_write = len(pending) - self.overlap_frames
            self._frame_diagnostic_samples = []
            state = self._apply_write_group(state, pending[:to_write])
            # clone slices so O-frame storage does not pin a C-frame tensor.
            cache["pending_frame_writes"] = [{name: value.clone() if torch.is_tensor(value) else value
                for name, value in stats.items()} for stats in pending[to_write:]]
            halo = self.overlap_frames * frame_seqlen
            cache["overlap_k"] = rk[:, -halo:].clone() if halo else None
            cache["overlap_v"] = v[:, -halo:].clone() if halo else None
            cache["gdn_state"] = state
            cache["frame_gdn_contract"] = contract
            cache["frame_gdn_next_start"] = current_start + L
            if "global_end_index" in cache:
                cache["global_end_index"].fill_(current_start + L)
            else:
                cache["global_end_index"] = torch.tensor(current_start + L, device=x.device)
        gated, _ = self._apply_output_gate(inter, x)
        return self.o((intra + gated.type_as(intra)).flatten(2))
