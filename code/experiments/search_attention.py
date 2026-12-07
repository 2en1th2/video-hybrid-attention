"""Hard attention replacement for the full-sequence hidden-state alignment objective.

This adapter intentionally accepts only cache-free full-sequence calls. Each
branch reconstructs its own causal state from that sequence. A cached rollout
needs an explicit two-branch state adapter, not a shared KV dictionary.
"""
from __future__ import annotations

from contextlib import contextmanager
import inspect
import torch
from torch import nn
from gates import ArchitectureSample, hard_branch


class ArchitectureLease:
    """Keep one sample alive through forward AND checkpoint backward replay.

    Enter search(sample), perform forward/loss/backward inside the context, then
    exit before updating logits. A fresh sample cannot be installed mid-replay.
    """
    def __init__(self, selector):
        self.selector = selector
        self.mode = 'idle'
        self.sample = None
        self.mask = None
        self._backward_seen = False
        self._logit_version = None

    def assert_live(self):
        if self.mode == 'idle':
            raise RuntimeError('Attention used outside an architecture lease')
        if self._logit_version != self.selector.logits._version:
            raise RuntimeError('Architecture logits changed during an active forward/backward')

    @contextmanager
    def _scope(self, mode):
        if self.mode != 'idle':
            raise RuntimeError('Cannot change architecture during an active lease')
        self.mode = mode
        self._logit_version = self.selector.logits._version
        try:
            yield
        finally:
            self.mode = 'idle'
            self.sample = self.mask = None

    @contextmanager
    def teacher(self):
        with self._scope('teacher'), torch.no_grad():
            yield

    @contextmanager
    def search(self, sample: ArchitectureSample):
        if sample.gate.shape != self.selector.logits.shape or not sample.gate.requires_grad:
            raise ValueError('Search requires a live, differentiable architecture sample')
        if not torch.equal(sample.hard, sample.gate.detach()) or sample.hard.sum().item() != self.selector.k:
            raise ValueError('Search sample violates the hard budget')
        if not ((sample.hard == 0) | (sample.hard == 1)).all():
            raise ValueError('Nonbinary architecture sample')
        with self._scope('search'):
            self.sample = sample
            self._backward_seen = False
            def on_backward(grad):
                self.assert_live()
                if not torch.isfinite(grad).all():
                    raise FloatingPointError('Nonfinite architecture gradient')
                self._backward_seen = True
                return grad
            handle = sample.gate.register_hook(on_backward)
            try:
                yield
                self.assert_live()
                if not self._backward_seen:
                    raise RuntimeError('Search lease ended before backward; checkpoint replay would be unsafe')
            finally:
                handle.remove()

    @contextmanager
    def fixed(self, mask):
        if mask.shape != self.selector.logits.shape or mask.sum().item() != self.selector.k or not ((mask == 0) | (mask == 1)).all():
            raise ValueError('Fixed evaluation requires an exact K-of-L mask')
        with self._scope('fixed'), torch.no_grad():
            self.mask = mask.detach().clone()
            yield


class HardAttention(nn.Module):
    def __init__(self, full, hybrid, layer_id, lease):
        super().__init__()
        self.full = full.eval().requires_grad_(False)
        self.hybrid = hybrid.eval().requires_grad_(False)
        self.layer_id = layer_id
        # Lease is a plain Python object: selector is registered only centrally.
        self.lease = lease
        self.signature = inspect.signature(full.forward)
        for name in ('dim', 'num_heads', 'local_attn_size', 'sink_size', 'qk_norm', 'eps', 'max_attention_size'):
            if hasattr(full, name):
                setattr(self, name, getattr(full, name))

    def forward(self, *args, **kwargs):
        self.lease.assert_live()
        bound = self.signature.bind(*args, **kwargs)
        # Fail on positional caches too. Never let the two branches mutate a
        # shared cache, including in a teacher call using the same wrapper.
        if bound.arguments.get('kv_cache') is not None:
            raise ValueError('Cached rollout requires isolated branch-state integration')
        if bound.arguments.get('current_start', 0) not in (0, None) or bound.arguments.get('cache_start') not in (0, None):
            raise ValueError('Full-sequence adapter cannot resume an old history')
        mode = self.lease.mode
        if mode == 'teacher':
            return self.full(*args, **kwargs)
        if mode == 'fixed':
            branch = self.hybrid if self.lease.mask[self.layer_id].item() else self.full
            return branch(*args, **kwargs)
        if not torch.is_grad_enabled():
            raise RuntimeError('Search student must retain input and architecture gradients')
        full = self.full(*args, **kwargs)
        hybrid = self.hybrid(*args, **kwargs)
        return hard_branch(full, hybrid, self.lease.sample.gate[self.layer_id])


def install(model, candidates, selector):
    blocks = model.model.blocks
    if len(blocks) != 30 or len(candidates) != 30 or selector.logits.numel() != 30:
        raise ValueError('DLS runtime requires all 30 layers')
    model.eval().requires_grad_(False)
    lease = ArchitectureLease(selector)
    for i, (block, hybrid) in enumerate(zip(blocks, candidates)):
        if isinstance(block.self_attn, HardAttention):
            raise ValueError('Cannot install twice')
        block.self_attn = HardAttention(block.self_attn, hybrid, i, lease)
    if any(p.requires_grad for p in model.parameters()):
        raise RuntimeError('Backbone or candidate weights are not frozen')
    if [(n, p.numel(), p.dtype) for n, p in selector.named_parameters()] != [('logits', 30, torch.float32)]:
        raise RuntimeError('Expected exactly 30 FP32 architecture scores')
    return lease


@contextmanager
def aligned_hidden_loss(blocks, references, target_tokens):
    """Hooks survive non-reentrant checkpoint replay until backward completes."""
    losses = [None] * len(blocks)
    handles = []
    for i, block in enumerate(blocks):
        def hook(_module, _inputs, output, index=i):
            diff = output[:, -target_tokens:].float() - references[index].float()
            losses[index] = diff.square().sum(-1).mean()
        handles.append(block.register_forward_hook(hook))
    def loss():
        if any(x is None for x in losses):
            raise RuntimeError('Missing layer alignment outputs')
        return torch.stack(losses).mean()
    try:
        yield loss
    finally:
        for handle in handles:
            handle.remove()
