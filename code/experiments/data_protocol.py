"""Deterministic effective-batch-two clean-latent and noise schedule.

Each optimizer update consumes two *different* frozen clean latents.  Each
pair traverses the original 6000-draw Stage2 stream once, with pair 1 offset
by half of the 3000-item clean cache.  Consequently batch size, not the
noise/timestep law, is the intentional change from the batch-one protocol.
"""

from __future__ import annotations

import hashlib

TOTAL_STEPS = 6000
PAIR_COUNT = 2
CACHE_COUNT = 3000
SHAPE = (1, 21, 16, 60, 104)


def step_identity(step: int, pair: int) -> tuple[int, int]:
    """Return (clean index, reuse index) for a zero-based optimizer step."""
    if type(step) is not int or not 0 <= step < TOTAL_STEPS:
        raise ValueError("Expected optimizer cursor in [0,6000)")
    if type(pair) is not int or not 0 <= pair < PAIR_COUNT:
        raise ValueError("Expected data-parallel pair 0 or 1")
    clean_index = ((step // 2) + pair * (CACHE_COUNT // 2)) % CACHE_COUNT
    return clean_index, step % 2


def derive_seed(stream: str, prompt_index: int, reuse_index: int) -> int:
    if stream not in ("noise", "timesteps"):
        raise ValueError("Expected noise or timesteps seed stream")
    if type(prompt_index) is not int or not 0 <= prompt_index < CACHE_COUNT:
        raise ValueError("Expected clean-latent index in [0,3000)")
    if type(reuse_index) is not int or reuse_index not in (0, 1):
        raise ValueError("Expected frozen clean-latent reuse 0 or 1")
    raw = f"42|{stream}|{prompt_index}|{reuse_index}".encode()
    digest = hashlib.blake2b(raw, digest_size=8, person=b"arl2-s2").digest()
    return int.from_bytes(digest, "little") & ((1 << 63) - 1)


def sample_training_inputs(clean, scheduler, step: int, pair: int):
    """Keep original per-block timestep and CPU-FP32 noise semantics."""
    import torch

    prompt_index, reuse_index = step_identity(step, pair)
    if tuple(clean.shape) != SHAPE or clean.dtype != torch.bfloat16:
        raise ValueError("Expected full21 BF16 clean latent")
    if not torch.isfinite(clean).all().item():
        raise ValueError("Nonfinite clean latent")
    timestep_seed = derive_seed("timesteps", prompt_index, reuse_index)
    noise_seed = derive_seed("noise", prompt_index, reuse_index)
    schedule = scheduler.timesteps.detach().cpu()
    if schedule.ndim != 1 or not schedule.numel() or not torch.isfinite(schedule).all().item():
        raise ValueError("Invalid scheduler timesteps")
    indices = torch.randint(0, len(schedule), (7,), dtype=torch.int64,
                            generator=torch.Generator(device="cpu").manual_seed(timestep_seed))
    timesteps = schedule[indices].repeat_interleave(3).unsqueeze(0).to(
        device=clean.device, dtype=torch.float32)
    noise = torch.randn(SHAPE, dtype=torch.float32,
                        generator=torch.Generator(device="cpu").manual_seed(noise_seed)).to(
                            device=clean.device, dtype=clean.dtype)
    x_t = scheduler.add_noise(clean.flatten(0, 1), noise.flatten(0, 1),
                              timesteps.flatten(0, 1)).unflatten(0, clean.shape[:2])
    if tuple(x_t.shape) != SHAPE or x_t.dtype != torch.bfloat16 or not torch.isfinite(x_t).all().item():
        raise ValueError("Invalid scheduler noisy latent")
    return dict(x_t=x_t, timesteps=timesteps, prompt_index=prompt_index,
                reuse_index=reuse_index, timestep_seed=timestep_seed,
                noise_seed=noise_seed, pair=pair)
