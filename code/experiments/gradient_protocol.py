"""Average gradients across the two teacher/student pairs before clipping."""

from __future__ import annotations

import hashlib
import json

import torch
import torch.distributed as dist


def ordered_trainables(wrapper, expected_names):
    named = dict(wrapper.named_parameters())
    actual = {name for name, parameter in named.items() if parameter.requires_grad}
    if actual != set(expected_names) or len(actual) != len(expected_names):
        raise ValueError("Trainables do not match the source-bound contract")
    return [(name, named[name]) for name in sorted(actual)]


def require_two_rank_nccl():
    if not dist.is_available() or not dist.is_initialized():
        raise RuntimeError("An initialized distributed group is required")
    if dist.get_backend() != "nccl" or dist.get_world_size() != 2:
        raise RuntimeError("Stage2 needs exactly two Student ranks on NCCL")
    return dist.get_rank()


def _agree_parameters(params):
    signature = [(name, list(parameter.shape), str(parameter.dtype))
                 for name, parameter in params]
    digest = hashlib.sha256(json.dumps(signature, separators=(",", ":")).encode()).hexdigest()
    peers = [None, None]
    dist.all_gather_object(peers, digest)
    if peers != [digest, digest]:
        raise ValueError("Student trainable parameter order/shape/dtype differs across pairs")


def broadcast_initial_trainables(wrapper, expected_names):
    """Make newly initialized LoRA/trainable state identical on both pairs."""
    require_two_rank_nccl()
    params = ordered_trainables(wrapper, expected_names)
    _agree_parameters(params)
    with torch.no_grad():
        for _, parameter in params:
            if parameter.device.type != "cuda":
                raise ValueError("NCCL trainables must be CUDA tensors")
            dist.broadcast(parameter, src=0)
    return len(params)


def _gradient_presence_and_finiteness(params):
    # Agree on the entire collective schedule *before* reducing large grads;
    # a rank-local missing/nonfinite gradient must fail both ranks together.
    local = [(name, parameter.grad is not None,
              bool(torch.isfinite(parameter.grad).all().item())
              if parameter.grad is not None else False)
             for name, parameter in params]
    peers = [None, None]
    dist.all_gather_object(peers, local)
    if peers != [local, local] or any(not present or not finite
                                     for _, present, finite in local):
        raise ValueError("Missing, nonfinite, or disagreeing Student gradients")


def mean_gradients(wrapper, expected_names):
    """Average the two local batch-one gradients before any clipping."""
    require_two_rank_nccl()
    params = ordered_trainables(wrapper, expected_names)
    _agree_parameters(params)
    _gradient_presence_and_finiteness(params)
    for _, parameter in params:
        if parameter.grad.device.type != "cuda":
            raise ValueError("NCCL gradients must be CUDA tensors")
        dist.all_reduce(parameter.grad, op=dist.ReduceOp.SUM)
        parameter.grad.mul_(0.5)
    return params


def update_once(wrapper, optimizer, scheduler, expected_names, max_grad_norm=1.0):
    """One synchronized optimizer update on both ranks of a single model."""
    params = mean_gradients(wrapper, expected_names)
    norm = torch.nn.utils.clip_grad_norm_(
        [parameter for _, parameter in params], max_grad_norm,
        error_if_nonfinite=True)
    optimizer.step()
    scheduler.step()
    if any(not bool(torch.isfinite(parameter).all().item())
           for _, parameter in params):
        raise ValueError("Nonfinite Student parameter after synchronized update")
    return float(norm.item())
