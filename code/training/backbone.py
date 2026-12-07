"""Causal Forcing model, text encoder and data interfaces."""
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from convert import load, sample_seed


def teacher(checkpoint, device, shift):
    from utils.wan_wrapper import WanDiffusionWrapper
    net = WanDiffusionWrapper(model_name="Wan2.1-T2V-1.3B", timestep_shift=shift, is_causal=True)
    net.load_state_dict(load(checkpoint)["generator"], strict=True)
    net.model.num_frame_per_block = 3
    net.model.gradient_checkpointing = False
    return net.to(device, dtype=torch.bfloat16).eval().requires_grad_(False)


def read_prompts(path):
    prompts = Path(path).read_text().splitlines()
    if not prompts or any(not p.strip() for p in prompts):
        raise ValueError("Expected one nonempty prompt per line")
    return prompts


@torch.no_grad()
def encode(prompts, root, device):
    from utils.wan_wrapper import WanTextEncoder
    from convert import atomic_save
    model = WanTextEncoder().to(device).eval()
    for i, prompt in enumerate(prompts):
        ctx = model([prompt])["prompt_embeds"].detach().cpu()
        atomic_save(ctx, root / f"{i:05d}.pt")


@torch.no_grad()
def write_video(vae, latents, output):
    """Decode one Wan latent sequence to a 16 fps H.264 clip."""
    import imageio.v2 as imageio
    if hasattr(vae.model, "clear_cache"):
        vae.model.clear_cache()
    pixels = vae.decode_to_pixel(latents, use_cache=False)[0]
    frames = pixels.add(1).mul(127.5).clamp_(0, 255).permute(0, 2, 3, 1).byte().cpu().numpy()
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        video = Path(tmp) / "clip.mp4"
        imageio.mimwrite(video, frames, fps=16, codec="libx264", macro_block_size=1)
        video.replace(output)


class Calibration:
    def __init__(self, net, folder, seed):
        self.net, self.seed = net, seed
        self.rows = sorted(Path(folder).glob("*.pt"))
        if not self.rows:
            raise ValueError("No encoded prompts")
        self.device = next(net.parameters()).device

    def __call__(self, step):
        rng = torch.Generator().manual_seed(self.seed + step)
        latent = torch.randn((1, 21, 16, 60, 104), generator=rng)
        schedule = self.net.scheduler.timesteps.cpu()
        indices = torch.randint(len(schedule), (7,), generator=rng)
        time = schedule[indices].repeat_interleave(3)[None]
        ctx = load(self.rows[step % len(self.rows)])
        return (latent.to(self.device, dtype=torch.bfloat16), time.to(self.device), ctx.to(self.device))


class CleanSamples:
    def __init__(self, net, clean, contexts):
        self.net, self.clean, self.contexts = net, Path(clean), Path(contexts)
        self.count = len(list(self.clean.glob("*.pt")))
        if self.count < 2 or self.count % 2:
            raise ValueError("Use an even number of distinct clean latents")
        self.device = next(net.parameters()).device

    def __call__(self, step, pair):
        i = (step // 2 + pair * (self.count // 2)) % self.count
        reuse = step % 2
        clean = load(self.clean / f"{i:05d}.pt").to(self.device, torch.bfloat16)
        ctx = load(self.contexts / f"{i:05d}.pt").to(self.device)
        schedule = self.net.scheduler.timesteps.cpu()
        trng = torch.Generator().manual_seed(sample_seed("timesteps", i, reuse))
        nrng = torch.Generator().manual_seed(sample_seed("noise", i, reuse))
        t = schedule[torch.randint(len(schedule), (7,), generator=trng)].repeat_interleave(3)[None].to(self.device)
        noise = torch.randn(clean.shape, generator=nrng).to(clean)
        noisy = self.net.scheduler.add_noise(clean.flatten(0, 1), noise.flatten(0, 1), t.flatten())
        return noisy.unflatten(0, clean.shape[:2]), t, ctx


@torch.no_grad()
def rollout(net, context, seed, frames=21):
    """Four denoising calls and one clean cache commit per three latent frames."""
    from attention import VideoAttention
    if frames <= 0 or frames % 3:
        raise ValueError("The latent-frame count must be positive and divisible by three")
    device = next(net.parameters()).device
    rng = torch.Generator(device=device).manual_seed(seed)
    shape = (1, frames, 16, 60, 104)
    noise = torch.randn(shape, device=device, dtype=torch.bfloat16, generator=rng)
    caches, cross = [], []
    for block in net.model.blocks:
        indices = {name: torch.zeros(1, dtype=torch.long, device=device)
                   for name in ("global_end_index", "local_end_index")}
        # Unreplaced teacher layers use the upstream full-history KV cache.
        if not isinstance(block.self_attn, VideoAttention):
            for key in ("k", "v"):
                indices[key] = noise.new_zeros((1, frames * 1560, 12, 128))
        caches.append(indices)
        cross.append({**{key: noise.new_zeros((1, 512, 12, 128)) for key in ("k", "v")},
                      "is_init": False})
    net.model.block_mask = None
    schedule = net.scheduler.timesteps.cpu()
    times = schedule[[0, 250, 500, 750]].to(device)
    output = []
    def predict(x, t, start, clean):
        for cache in caches:
            cache["update_state"] = clean
        return net(noisy_image_or_video=x, conditional_dict={"prompt_embeds": context},
                   timestep=t, kv_cache=caches, crossattn_cache=cross, current_start=start*1560)[1]
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for start in range(0, frames, 3):
            x = noise[:, start:start+3]
            for j, time in enumerate(times):
                t = time.expand(1, 3).long()
                denoised = predict(x, t, start, False)
                if j + 1 < len(times):
                    eps = torch.randn(denoised.shape, device=device, dtype=x.dtype, generator=rng)
                    x = net.scheduler.add_noise(denoised.flatten(0, 1), eps.flatten(0, 1),
                                                times[j+1].expand(3)).unflatten(0, (1, 3))
            predict(denoised, torch.zeros_like(t), start, True)
            output.append(denoised)
    return torch.cat(output, dim=1)
