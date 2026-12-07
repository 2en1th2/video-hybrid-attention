"""Candidate initialization, discrete selection and joint velocity distillation."""
import copy
import hashlib
import json
import math
import os
import tempfile
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from attention import VideoAttention
from dls_gates import BudgetedLayerSelector, hard_branch


def atomic_save(data, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        temp = Path(f.name)
    try:
        torch.save(data, temp)
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def load(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def adapter_state(module):
    return {n: p.detach().cpu() for n, p in module.named_parameters() if p.requires_grad}


def restore(module, data):
    params = dict(module.named_parameters())
    with torch.no_grad():
        for n, tensor in data.items():
            if n not in params or params[n].shape != tensor.shape:
                raise ValueError(f"Incompatible checkpoint tensor {n}")
            params[n].copy_(tensor)


def make_pool(net, method, artifact=None):
    torch.manual_seed(20260811)
    blocks = net.model.blocks
    pool = nn.ModuleList(VideoAttention(b.self_attn, method) for b in blocks)
    pool.to(next(net.parameters()).device)
    if artifact is not None:
        if artifact["method"] != method or len(artifact["layers"]) != len(pool):
            raise ValueError("Candidate pool does not match model")
        for layer, state in zip(pool, artifact["layers"]):
            if set(adapter_state(layer)) != set(state):
                raise ValueError("Incomplete candidate checkpoint")
            restore(layer, state)
    return pool


def optim(module):
    decay, exempt = [], []
    for n, p in module.named_parameters():
        if p.requires_grad:
            (exempt if n.rsplit(".", 1)[-1] in ("A_log", "dt_bias") else decay).append(p)
    return torch.optim.AdamW([{"params": decay}, {"params": exempt, "weight_decay": 0.}],
                             lr=1e-4, betas=(.9, .95), weight_decay=.01)


def lr(step, total):
    warm = min(100, total)
    if step < warm:
        return 1e-4 * (step + 1) / warm
    return 5e-5 * (1 + math.cos(math.pi * (step - warm) / max(1, total - warm)))


def velocity(net, packet):
    x, t, ctx = packet
    device = x.device
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        return net.model(x.permute(0, 2, 1, 3, 4), t=t, context=ctx, seq_len=net.seq_len)


def stage1(net, method, sample, output, steps=6000, validation=None):
    # Local backward calls keep each layer's alignment graph independent.
    pool = make_pool(net, method)
    optimizers = [optim(m) for m in pool]
    hooks = []
    validation_losses = None
    def align(candidate):
        def hook(module, args, kwargs, target):
            if validation_losses is not None:
                pred = candidate(*args, **kwargs)
                validation_losses.append(F.mse_loss(pred.float(), target.float()).item())
                return
            with torch.enable_grad():
                pred = candidate(*args, **kwargs)
                F.mse_loss(pred.float(), target.detach().float()).backward()
        return hook
    for block, candidate in zip(net.model.blocks, pool):
        hooks.append(block.self_attn.register_forward_hook(align(candidate), with_kwargs=True))
    try:
        for step in range(steps):
            for opt in optimizers:
                opt.zero_grad(set_to_none=True)
            with torch.no_grad():
                velocity(net, sample(step))
            for candidate, opt in zip(pool, optimizers):
                for group in opt.param_groups:
                    group["lr"] = lr(step, steps)
                torch.nn.utils.clip_grad_norm_(candidate.parameters(), 1., error_if_nonfinite=True)
                opt.step()
            if (step + 1) % 1000 == 0 or step + 1 == steps:
                if validation is not None:
                    validation_losses = []
                    with torch.no_grad():
                        for index in range(32):
                            velocity(net, validation(index))
                    print(f"Stage 1 step {step+1}, validation MSE {sum(validation_losses)/len(validation_losses):.6g}", flush=True)
                    validation_losses = None
                atomic_save({"method": method, "steps": step + 1,
                             "layers": [adapter_state(m) for m in pool]}, output)
    finally:
        for hook in hooks:
            hook.remove()


class Choice(nn.Module):
    def __init__(self, original, candidate):
        super().__init__()
        self.original, self.candidate = original, candidate
        self.gate = None

    def forward(self, *args, **kwargs):
        full = self.original(*args, **kwargs)
        if self.gate is None:
            return full
        return hard_branch(full, self.candidate(*args, **kwargs), self.gate)


def stage2(net, pool_file, sample, output, k, steps=250):
    artifact = load(pool_file)
    pool = make_pool(net, artifact["method"], artifact).requires_grad_(False)
    blocks = net.model.blocks
    choices = [Choice(b.self_attn, c) for b, c in zip(blocks, pool)]
    for block, choice in zip(blocks, choices):
        block.self_attn = choice
    device = next(net.parameters()).device
    selector = BudgetedLayerSelector(len(blocks), k, device=device)
    rng = torch.Generator(device=device).manual_seed(42)
    optimizer = torch.optim.AdamW(selector.parameters(), lr=.02, betas=(.9, .95), weight_decay=0.)
    cursor = 0
    old_checkpointing = getattr(net.model, "gradient_checkpointing", False)
    net.model.gradient_checkpointing = True
    features = []
    hooks = [b.register_forward_hook(lambda module, args, out: features.append(out)) for b in blocks]
    try:
        for step in range(steps):
            count = 3 if step < 111 else 2
            fraction = min(1., max(0., (step - 199) / 50))
            optimizer.param_groups[0]["lr"] = .02 * min(1., (step + 1) / 50) * (1 - .9 * fraction)
            optimizer.zero_grad()
            for _ in range(count):
                packet = sample(cursor)
                cursor += 1
                for choice in choices:
                    choice.gate = None
                features.clear()
                with torch.no_grad():
                    velocity(net, packet)
                targets = features.copy()
                features.clear()
                arch = selector.sample(noise_scale=1 - .9 * fraction, temperature=1., generator=rng)
                for i, choice in enumerate(choices):
                    choice.gate = arch.gate[i]
                velocity(net, packet)
                if len(features) != len(blocks) or len(targets) != len(blocks):
                    raise RuntimeError("Missing block output")
                loss = sum((a.float() - b.float()).square().sum(-1).mean()
                           for a, b in zip(features, targets)) / len(blocks)
                (loss / count).backward()
                features.clear()
            if not torch.isfinite(selector.logits.grad).all():
                raise FloatingPointError("Nonfinite architecture gradient")
            optimizer.step()
        indices = selector.export().nonzero().flatten().tolist()
        assert len(indices) == k
        Path(output).write_text(json.dumps({"method": artifact["method"], "layers": indices}) + "\n")
    finally:
        net.model.gradient_checkpointing = old_checkpointing
        for h in hooks:
            h.remove()
        for b, c in zip(blocks, choices):
            b.self_attn = c.original


class LoRALinear(nn.Module):
    def __init__(self, linear, rank=16, scale=32):
        super().__init__()
        self.base = linear.requires_grad_(False)
        self.down = nn.Linear(linear.in_features, rank, bias=False)
        self.up = nn.Linear(rank, linear.out_features, bias=False)
        nn.init.kaiming_uniform_(self.down.weight, a=math.sqrt(5))
        nn.init.zeros_(self.up.weight)
        self.factor = scale / rank
        self.to(device=linear.weight.device, dtype=linear.weight.dtype)

    def forward(self, x):
        return self.base(x) + self.up(self.down(x)) * self.factor


def install_selected(net, artifact, selection):
    if artifact["method"] != selection["method"]:
        raise ValueError("Selection and pool use different methods")
    layers = selection["layers"]
    blocks = net.model.blocks
    if not layers or len(set(layers)) != len(layers) or any(i < 0 or i >= len(blocks) for i in layers):
        raise ValueError("Invalid selected layers")
    pool = make_pool(net, artifact["method"], artifact)
    for i in layers:
        block = blocks[i]
        block.self_attn = pool[i].to(dtype=next(block.parameters()).dtype)
        for name in ("q", "k", "v"):
            setattr(block.self_attn, name, LoRALinear(getattr(block.self_attn, name)))
        for j in (0, 2):
            block.ffn[j] = LoRALinear(block.ffn[j])


def stage3(teacher, pool_file, selection, sample, output, steps=6000, student_device=None):
    pool = load(pool_file)
    torch.manual_seed(42)
    student = copy.deepcopy(teacher).to(student_device or next(teacher.parameters()).device)
    student.model.gradient_checkpointing = True
    install_selected(student, pool, selection)
    optimizer = optim(student)
    for step in range(steps):
        optimizer.zero_grad(set_to_none=True)
        for pair in range(2):
            packet = sample(step, pair)
            with torch.no_grad():
                target = velocity(teacher, packet)
            device = next(student.parameters()).device
            pred = velocity(student, tuple(t.to(device) for t in packet))
            (F.mse_loss(pred.float(), target.to(device).float()) / 2).backward()
        for group in optimizer.param_groups:
            group["lr"] = lr(step, steps)
        torch.nn.utils.clip_grad_norm_(student.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        if (step + 1) % 1000 == 0 or step + 1 == steps:
            atomic_save({"selection": selection, "step": step + 1,
                         "parameters": adapter_state(student)}, output)


def load_converted(net, pool_path, checkpoint):
    final = load(checkpoint)
    install_selected(net, load(pool_path), final["selection"])
    if set(adapter_state(net)) != set(final["parameters"]):
        raise ValueError("Incomplete distilled checkpoint")
    restore(net, final["parameters"])
    return net.requires_grad_(False).eval()


def sample_seed(stream, index, reuse):
    key = f"42|{stream}|{index}|{reuse}".encode()
    return int.from_bytes(hashlib.blake2b(key, digest_size=8, person=b"arl2-s2").digest(),
                          "little") & ((1 << 63) - 1)
