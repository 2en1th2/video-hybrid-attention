"""Historical 6000-step AdamW/cosine policy; effective batch is two elsewhere."""

import math

import torch


TOTAL_STEPS = 6000
WARMUP_STEPS = 100
POLICY = {"lr": 1e-4, "betas": (.9, .95), "eps": 1e-8,
          "weight_decay": .01, "max_grad_norm": 1.0}


def lr_multiplier(step):
    if step < WARMUP_STEPS:
        return max(step + 1, 1) / float(WARMUP_STEPS)
    progress = (step - WARMUP_STEPS) / (TOTAL_STEPS - WARMUP_STEPS)
    return .5 * (1 + math.cos(math.pi * min(max(progress, 0.), 1.)))


def build_optimizer(wrapper, required_names):
    named = {name: parameter for name, parameter in wrapper.named_parameters()
             if parameter.requires_grad}
    if not named or set(named) != set(required_names):
        raise ValueError("AdamW trainables differ from Stage 2 architecture")
    groups = [[], []]
    group_names = [[], []]
    for name, parameter in named.items():
        if not parameter.is_floating_point() or not bool(torch.isfinite(parameter).all()):
            raise ValueError(f"Invalid trainable parameter: {name}")
        no_decay = (name.endswith("A_log") or name.endswith("dt_bias")
                    or getattr(parameter, "_no_weight_decay", False))
        index = int(bool(no_decay))
        groups[index].append(parameter)
        group_names[index].append(name)
    if not all(groups):
        raise ValueError("Both AdamW decay and no-decay groups must be present")
    optimizer = torch.optim.AdamW(
        [{"params": groups[0], "weight_decay": POLICY["weight_decay"]},
         {"params": groups[1], "weight_decay": 0.}],
        lr=POLICY["lr"], betas=POLICY["betas"], eps=POLICY["eps"])
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_multiplier)
    return optimizer, scheduler, group_names
