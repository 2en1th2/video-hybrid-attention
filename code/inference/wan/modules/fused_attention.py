# Modified for the VHA release.
# Copyright 2026 Kunyang Li, Mubarak Shah, Yuzhang Shang (ARL²)
# Licensed under the Apache License, Version 2.0
"""Fused inference path for one BF16 sample with complete 128-channel heads."""

import math

import torch
import torch.nn.functional as F

from .hybrid_attention import HybridBlockAttention
from .triton_ops import fused_output, fused_rope, fused_system, fused_weighted


class FusedHybridBlockAttention(HybridBlockAttention):
    """Use the trained VHA parameters with the fused CUDA implementation."""

    def _apply_phi(self, phi, x):
        B, L, H, D = x.shape
        if not self.training and not torch.is_grad_enabled():
            weights = phi.weight[:, :, 0].view(H, D, D)
            inputs = x.permute(2, 0, 1, 3).reshape(H, B * L, D)
            out = torch.bmm(inputs, weights.transpose(1, 2))
            return out.view(H, B, L, D).permute(1, 2, 0, 3).contiguous()
        out = phi(x.flatten(2).transpose(1, 2)).transpose(1, 2).contiguous()
        return out.view(B, L, H, D)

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
        alpha = (
            alpha.reshape(B, frames, H, D)
            if self.frame_gdn_variant == "vdn"
            else alpha.reshape(B, frames, H)
        )
        beta = beta.reshape(B, frames, frame_seqlen, H)
        fuse = not self.training and not torch.is_grad_enabled() and self.frame_gdn_variant == "vdn"
        if fuse:
            k, weighted_k, weighted_v = fused_weighted(k, v, beta.reshape(B, L, H))
            weighted_k = weighted_k.reshape(B, frames, frame_seqlen, H, D)
            weighted_v = weighted_v.reshape(B, frames, frame_seqlen, H, D)
        k = k.float().reshape(B, frames, frame_seqlen, H, D)
        if not fuse:
            v = v.float().reshape(B, frames, frame_seqlen, H, D)
        rho = beta
        if self.frame_gdn_variant == "explicit":
            k = k * (frame_seqlen**-0.5)
        elif self.frame_gdn_variant == "implicit":
            rho = beta * (D / frame_seqlen)
        with torch.autocast(device_type=k.device.type, enabled=False):
            gram = torch.einsum("bfuhd,bfuhe->bfhde", k, weighted_k if fuse else rho[..., None] * k)
            write = torch.einsum("bfuhd,bfuhv->bfhdv", k, weighted_v if fuse else rho[..., None] * v)
            chol = None
            if self.frame_gdn_variant == "implicit":
                eye = torch.eye(D, device=k.device, dtype=torch.float32)
                chol = torch.linalg.cholesky(eye + 0.5 * (gram + gram.transpose(-1, -2)))
        return [
            dict(
                alpha=alpha[:, f],
                beta=beta[:, f] if self._diagnostics_enabled else None,
                write=write[:, f],
                gram=gram[:, f] if chol is None else None,
                chol=chol[:, f] if chol is not None else None,
            )
            for f in range(frames)
        ]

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
            if not self.training and not torch.is_grad_enabled():
                matrix, rhs = fused_system(gram, write, alpha, state)
            else:
                eye = torch.eye(state.shape[-2], device=state.device, dtype=torch.float32)
                matrix = eye + 0.5 * (gram + gram.transpose(-1, -2))
                rhs = alpha[..., None] * state.float() + write
            if not self.training and not torch.is_grad_enabled():
                chol, info = torch.linalg.cholesky_ex(matrix, check_errors=False)
                torch._assert_async((info == 0).all(), "VHA Cholesky factorization failed")
            else:
                chol = torch.linalg.cholesky(matrix)
            result = torch.cholesky_solve(rhs, chol)
        # Do not invent beta observations if diagnostics were disabled while
        # any pending frame was produced. Log complete commit groups only.
        if self._diagnostics_enabled and all(s["beta"] is not None for s in statistics):
            self._record_frame_diagnostics(
                alpha=alpha,
                beta=torch.cat([s["beta"] for s in statistics], dim=1),
                state_before=state,
                state_after=result,
                solve_diag=chol.diagonal(dim1=-2, dim2=-1),
                frame_count=len(statistics),
            )
        return result

    def forward(
        self,
        x,
        seq_lens,
        grid_sizes,
        freqs,
        block_mask,
        kv_cache=None,
        current_start=0,
        cache_start=None,
    ):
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
            q_gdn_base = self.norm_q(q_raw + self._lora_delta(x, self.lora_q_A, self.lora_q_B)).view(
                B, L, H, D
            )
            read_only_context = (
                not self.training
                and not torch.is_grad_enabled()
                and kv_cache is not None
                and kv_cache.get("update_state", True) is False
                and (self.overlap_frames or self.frame_gdn_variant == "vdn")
            )
            if read_only_context:
                # Context reads consume only q_gdn_base; K/V adapters are used at commit.
                k_gdn_base, v_for_gdn = k, v
            else:
                k_gdn_base = self.norm_k(k_raw + self._lora_delta(x, self.lora_k_A, self.lora_k_B)).view(
                    B, L, H, D
                )
                v_for_gdn = (v_raw + self._lora_delta(x, self.lora_v_A, self.lora_v_B)).view(B, L, H, D)
        else:
            q_gdn_base, k_gdn_base = q, k
            v_for_gdn = v

        if kv_cache is not None:
            recorded = kv_cache.get("frame_gdn_contract")
            if recorded is not None and recorded != self.architecture_contract():
                raise RuntimeError("Cannot reuse cache after changing context/write configuration")
            if self.overlap_frames or self.frame_gdn_variant == "vdn":
                if (
                    not torch.all(grid_sizes == grid_sizes[0])
                    or int(torch.prod(grid_sizes[0]).item()) != L
                    or not torch.all(seq_lens == L)
                ):
                    raise RuntimeError("Context inference requires equal, unpadded current-block grids")
            return self._forward_inference(
                x,
                q,
                k,
                v,
                q_gdn_base,
                k_gdn_base,
                v_for_gdn,
                grid_sizes,
                freqs,
                kv_cache,
                current_start,
                cache_start,
            )

        frame_seqlen = math.prod(grid_sizes[0][1:]).item()
        num_frames = grid_sizes[0][0].item()
        block_seqlen = frame_seqlen * self.num_frame_per_block
        num_blocks = num_frames // self.num_frame_per_block
        is_tf = L == seq_lens[0].item() * 2
        if self.overlap_frames or self.frame_gdn_variant == "vdn":
            if num_frames % self.num_frame_per_block or num_frames < 1:
                raise ValueError("Experimental context requires complete causal blocks")
            expected = num_frames * frame_seqlen * (2 if is_tf else 1)
            if L != expected or not torch.all(grid_sizes == grid_sizes[0]):
                raise ValueError(
                    "Experimental context requires equal unpadded grids; no silent truncation"
                )

        if is_tf:
            return self._forward_train_tf(
                x,
                q,
                k,
                v,
                q_gdn_base,
                k_gdn_base,
                v_for_gdn,
                grid_sizes,
                freqs,
                num_blocks,
                block_seqlen,
                frame_seqlen,
            )
        else:
            return self._forward_train(
                x,
                q,
                k,
                v,
                q_gdn_base,
                k_gdn_base,
                v_for_gdn,
                grid_sizes,
                freqs,
                num_blocks,
                block_seqlen,
                frame_seqlen,
            )

    def _forward_inference_context(
        self, x, q, k, v, q_base, k_base, v_base, grid_sizes, freqs, cache, current_start, frame_seqlen
    ):
        B, L, H, D = q.shape
        current_start = int(current_start)
        if L != self.num_frame_per_block * frame_seqlen or current_start % L:
            raise RuntimeError("Context inference requires aligned full causal blocks")
        contract = self.architecture_contract()
        if "frame_gdn_contract" in cache and cache["frame_gdn_contract"] != contract:
            raise RuntimeError("Cannot reuse cache after changing context/write configuration")
        expected_start = cache.get("frame_gdn_next_start", 0)
        if current_start != expected_start:
            raise RuntimeError(
                "Repeated, skipped, or out-of-order block; use a fresh cache per sequence"
            )
        if "frame_gdn_contract" not in cache and cache.get("gdn_state") is not None:
            raise RuntimeError("Legacy recurrent state cannot be imported into experimental context")
        csf = current_start // frame_seqlen
        rq = fused_rope(q, grid_sizes, freqs, start_frame=csf).type_as(v)
        rk = fused_rope(k, grid_sizes, freqs, start_frame=csf).type_as(v)
        old_k, old_v = cache.get("overlap_k"), cache.get("overlap_v")
        keys = rk if old_k is None else torch.cat((old_k, rk), dim=1)
        values = v if old_v is None else torch.cat((old_v, v), dim=1)
        intra = F.scaled_dot_product_attention(
            rq.transpose(1, 2), keys.transpose(1, 2), values.transpose(1, 2)
        ).transpose(1, 2)
        q_phi = self._apply_phi(self.phi_q, q_base)
        q_gdn = fused_rope(q_phi, grid_sizes, freqs, start_frame=csf, normalize=True)
        state = cache.get("gdn_state")
        if state is None:
            state = torch.zeros(B, H, D, D, device=x.device, dtype=torch.float32)
        inter = torch.einsum("bthd,bhdv->bthv", q_gdn, state.type_as(q_gdn))
        # Denoising reads do not mutate any cache. Only one final clean pass
        # commits the new block. A caller must opt out of writes explicitly.
        if cache.get("update_state", True):
            k_phi = self._apply_phi(self.phi_k, k_base)
            k_gdn = fused_rope(k_phi, grid_sizes, freqs, start_frame=csf, normalize=True)
            v_gdn = self._apply_phi(self.phi_v, v_base)
            pending = list(cache.get("pending_frame_writes", []))
            pending.extend(self._frame_write_statistics(x, k_gdn, v_gdn, frame_seqlen))
            to_write = len(pending) - self.overlap_frames
            self._frame_diagnostic_samples = []
            state = self._apply_write_group(state, pending[:to_write])
            # clone slices so O-frame storage does not pin a C-frame tensor.
            cache["pending_frame_writes"] = [
                {
                    name: value.clone() if torch.is_tensor(value) else value
                    for name, value in stats.items()
                }
                for stats in pending[to_write:]
            ]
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
        return self.o(fused_output(intra, inter, self.gate_proj(x), self.scale).flatten(2))
