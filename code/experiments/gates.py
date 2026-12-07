"""Hard K-of-L architecture samples with budget-coupled surrogate gradients.

The sigmoid proxy is NOT the inclusion probability of a Gumbel top-k sample.
Its threshold is solved numerically; backward uses the implicit constrained
Jacobian, not differentiation through the bisection decisions.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import torch
from torch import nn
from torch.autograd.function import once_differentiable


def _validate(scores, k, temperature):
    if scores.ndim != 1 or not scores.is_floating_point():
        raise ValueError('scores must be a floating one-dimensional tensor')
    if scores.dtype not in (torch.float32, torch.float64):
        raise ValueError('architecture scores must be FP32 or FP64')
    if type(k) is not int or not 0 < k < scores.numel():
        raise ValueError('k must be an integer strictly between 0 and L')
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError('temperature must be finite and positive')
    if not torch.isfinite(scores).all():
        raise ValueError('architecture scores must be finite')


class _BudgetedSigmoid(torch.autograd.Function):
    @staticmethod
    def forward(ctx, scores, k, temperature):
        # Only 30 scalars: FP64 solving avoids accumulating FP32 budget error.
        # Subtracting the mean preserves shift invariance and improves bracketing.
        s = scores.double() - scores.double().mean()
        lo = s.min() - 40 * temperature
        hi = s.max() + 40 * temperature
        for _ in range(96):
            mid = (lo + hi) / 2
            q = torch.sigmoid((s - mid) / temperature)
            high_mass = q.sum() > k
            lo = torch.where(high_mass, mid, lo)
            hi = torch.where(high_mass, hi, mid)
        q = torch.sigmoid((s - (lo + hi) / 2) / temperature)
        if torch.equal(s, torch.zeros_like(s)):
            q = torch.full_like(s, k / scores.numel())
        if abs(q.sum().item() - k) > 1e-9:
            raise FloatingPointError('budgeted sigmoid solve did not converge')
        d = q * (1 - q)
        if d.sum().item() <= 1e-14:
            raise FloatingPointError('proxy saturated: increase temperature or reduce score spread')
        ctx.save_for_backward(d)
        ctx.temperature = temperature
        ctx.input_dtype = scores.dtype
        return q.to(scores.dtype)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output):
        (d,) = ctx.saved_tensors
        g = grad_output.double()
        grad = d * (g - (g * d).sum() / d.sum()) / ctx.temperature
        return grad.to(ctx.input_dtype), None, None


def budgeted_soft_topk(scores, k=15, temperature=1.0):
    temperature = float(temperature)
    _validate(scores, k, temperature)
    return _BudgetedSigmoid.apply(scores, k, temperature)


def topk_mask(scores, k=15):
    _validate(scores, k, 1.0)
    # Explicit final-export tie rule: equal scores prefer smaller layer IDs.
    order = torch.argsort(scores, descending=True, stable=True)
    result = torch.zeros_like(scores)
    result[order[:k]] = 1
    return result


def sample_gumbel(scores, generator):
    if generator is None:
        raise ValueError('an explicit checkpointable generator is required')
    u = torch.rand(scores.shape, generator=generator, device=scores.device, dtype=scores.dtype)
    eps = torch.finfo(scores.dtype).eps
    return -torch.log(-torch.log(u.clamp(min=eps, max=1-eps)))


@dataclass(frozen=True)
class ArchitectureSample:
    hard: torch.Tensor
    soft: torch.Tensor
    gate: torch.Tensor
    scores: torch.Tensor


class BudgetedLayerSelector(nn.Module):
    def __init__(self, layers=30, k=15, device=None):
        super().__init__()
        if type(layers) is not int or type(k) is not int or not 0 < k < layers:
            raise ValueError('require integer 0 < k < layers')
        self.k = k
        self.logits = nn.Parameter(torch.zeros(layers, dtype=torch.float32, device=device))

    def sample(self, *, noise_scale, temperature, generator):
        if not math.isfinite(noise_scale) or noise_scale < 0:
            raise ValueError('noise_scale must be finite and nonnegative')
        if noise_scale == 0 and torch.unique(self.logits.detach()).numel() == 1:
            raise ValueError('neutral initialization requires positive exploration noise')
        noise = sample_gumbel(self.logits, generator) if noise_scale else torch.zeros_like(self.logits)
        scores = self.logits + noise_scale * noise
        hard = topk_mask(scores, self.k)
        soft = budgeted_soft_topk(scores, self.k, temperature)
        gate = hard + (soft - soft.detach())
        return ArchitectureSample(hard, soft, gate, scores)

    def export(self):
        return topk_mask(self.logits.detach(), self.k)


class _HardBranch(torch.autograd.Function):
    @staticmethod
    def forward(ctx, full, hybrid, gate):
        if full.shape != hybrid.shape or full.dtype != hybrid.dtype or full.device != hybrid.device:
            raise ValueError('branch outputs must have identical shape, dtype, and device')
        if gate.numel() != 1 or gate.item() not in (0.0, 1.0):
            raise ValueError('forward gate must be exactly zero or one')
        ctx.save_for_backward(full, hybrid, gate)
        # Exact branch output, avoiding cancellation in full + gate*(hybrid-full).
        return torch.where(gate.bool(), hybrid, full)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output):
        full, hybrid, gate = ctx.saved_tensors
        # Only the chosen branch propagates an input gradient; both values are
        # needed for the STE derivative with respect to the architecture gate.
        selected = gate.bool()
        zeros = torch.zeros_like(grad_output)
        grad_full = torch.where(selected, zeros, grad_output)
        grad_hybrid = torch.where(selected, grad_output, zeros)
        work_dtype = torch.float64 if full.dtype == torch.float64 else torch.float32
        grad_gate = (grad_output.to(work_dtype) * (hybrid.to(work_dtype)-full.to(work_dtype))).sum()
        return grad_full, grad_hybrid, grad_gate.to(gate.dtype).reshape_as(gate)


def hard_branch(full, hybrid, gate):
    return _HardBranch.apply(full, hybrid, gate)
