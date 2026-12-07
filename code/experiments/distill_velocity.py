"""Train the fixed VHA architecture against the Causal Forcing flow target."""
from __future__ import annotations

import torch
from schema import ATTENTION_PARAMETERS, expected_names

from data_protocol import SHAPE

CANDIDATE_KEYS = set(ATTENTION_PARAMETERS)

ATTENTION_LORA_KEYS = {f"lora_{branch}_{side}" for branch in "qkv" for side in "AB"}


def enable_training(wrapper, layers, apply_lora_to_ffn):
    """Install fresh LoRA on a CPU-staged student; never mutate the Teacher."""
    layers = list(layers)
    expected = set(expected_names(layers))
    if len(wrapper.model.blocks) != 30:
        raise ValueError("Expected exactly 30 Student blocks")
    selected = set(layers)
    for layer, block in enumerate(wrapper.model.blocks):
        attention = block.self_attn
        if layer in selected:
            if (getattr(attention, "frame_gdn_variant", None) != "vdn"
                    or getattr(attention, "overlap_frames", None) != 1
                    or getattr(attention, "memory_rule", None) != "vdn_chunk_joint"):
                raise ValueError(f"Layer {layer} is not the selected VDN/O1 candidate")
            if not CANDIDATE_KEYS.issubset(dict(attention.named_parameters())):
                raise ValueError(f"Layer {layer} lacks Stage1 candidate trainables")
            if any(name.startswith("lora_") for name, _ in attention.named_parameters()):
                raise ValueError("Candidate already has LoRA; double injection refused")
            if not all(isinstance(block.ffn[index], torch.nn.Linear) for index in (0, 2)):
                raise ValueError("FFN is not the frozen unadapted architecture")
        elif hasattr(attention, "architecture_contract"):
            raise ValueError(f"Unexpected hybrid attention in Full layer {layer}")
    wrapper.requires_grad_(False)
    for layer in layers:
        block = wrapper.model.blocks[layer]
        attention = block.self_attn
        before = attention.architecture_contract()
        reference = attention.q.weight
        attention.enable_gdn_lora(rank=16, alpha=32.0)
        for name, parameter in attention.named_parameters():
            parameter.requires_grad_(name in CANDIDATE_KEYS | ATTENTION_LORA_KEYS)
        # Frozen inference disables this hook. Restore only on the independent
        # trainable copy, and disable its collection outside scheduled logging.
        attention._update_diagnostics = type(attention)._update_diagnostics.__get__(attention)
        attention.set_diagnostics_enabled(False)
        adapters = apply_lora_to_ffn(block, rank=16, alpha=32.0)
        if len(adapters) != 4:
            raise ValueError("Expected exactly two FFN LoRA pairs")
        block.to(device=reference.device, dtype=reference.dtype)
        if attention.architecture_contract() != before:
            raise ValueError("LoRA changed the Stage1 VDN architecture")
    trainable = {name: parameter for name, parameter in wrapper.named_parameters()
                 if parameter.requires_grad}
    if set(trainable) != expected:
        raise ValueError(f"Trainables differ from final Stage2 contract: {sorted(set(trainable) ^ expected)}")
    for name, parameter in trainable.items():
        if not bool(torch.isfinite(parameter).all().item()):
            raise ValueError(f"Nonfinite initial trainable: {name}")
        if (name.endswith("_B") or name.endswith(".lora_B")) and bool(torch.count_nonzero(parameter).item()):
            raise ValueError("Fresh LoRA B must be zero")
    wrapper.model.gradient_checkpointing = True
    wrapper.seq_len = 21 * 1560
    wrapper.train()
    return trainable


def direct_velocity(wrapper, x_t, timesteps, prompt_embeds):
    from contextlib import nullcontext
    scope = torch.cuda.device(x_t.device) if x_t.device.type == "cuda" else nullcontext()
    with scope:
        return wrapper.model(x_t.permute(0, 2, 1, 3, 4), t=timesteps,
                             context=prompt_embeds, seq_len=wrapper.seq_len).permute(0, 2, 1, 3, 4)


def velocity_loss(student, teacher):
    if (tuple(student.shape) != SHAPE or tuple(teacher.shape) != SHAPE
            or student.dtype != torch.bfloat16 or teacher.dtype != torch.bfloat16):
        raise ValueError("Stage2 requires matching full21 BF16 velocities")
    if not bool(torch.isfinite(student).all()) or not bool(torch.isfinite(teacher).all()):
        raise ValueError("Nonfinite Teacher/Student velocity")
    # The exact historical objective is unweighted, all-token raw MSE.
    squared = (student.float() - teacher.detach().float()).square()
    loss = squared.mean()
    frames = squared.detach().mean(dim=(0, 2, 3, 4))
    energy = teacher.detach().float().square().mean()
    return loss, {
        "loss": float(loss.detach().item()),
        "velocity_mse": float(loss.detach().item()),
        "teacher_velocity_energy": float(energy.item()),
        "relative_mse": float((loss.detach() / energy.clamp_min(1e-12)).item()),
        "frame_mse": frames.cpu().tolist(),
        "chunk_mse": frames.reshape(7, 3).mean(dim=1).cpu().tolist(),
    }
