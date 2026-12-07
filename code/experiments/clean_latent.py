"""Clean-latent collection with the frozen teacher."""
import contextlib
import hashlib
import random

SHAPE = (1, 21, 16, 60, 104)


def derive_seed(prompt_index):
    if not isinstance(prompt_index, int) or not 0 <= prompt_index < 3000:
        raise ValueError('Expected one of the original first 3000 prompts')
    material = f'42|clean_latent|{prompt_index}|None'.encode()
    digest = hashlib.blake2b(material, digest_size=8, person=b'arl2-s2').digest()
    return int.from_bytes(digest, 'little') & ((1 << 63) - 1)


@contextlib.contextmanager
def owned_rng(seed, device):
    import torch
    index = device.index if device.index is not None else torch.cuda.current_device()
    python_state = random.getstate()
    try:
        with torch.random.fork_rng(devices=[index], enabled=True):
            random.seed(seed)
            torch.default_generator.manual_seed(seed)
            torch.cuda.manual_seed(seed)
            yield
    finally:
        random.setstate(python_state)


def sample(pipeline, prompt, prompt_index, device):
    """Draw CPU FP32 noise and run the frozen teacher without pixel decoding.
    """
    import torch
    if device.type != 'cuda':
        raise ValueError('Sampler requires a CUDA device')
    if int(pipeline.frame_seq_length) != 1560:
        raise ValueError('Unexpected spatial token count')
    if int(pipeline.generator.model.num_frame_per_block) != 3:
        raise ValueError('Expected three-frame causal block')
    for block in pipeline.generator.model.blocks:
        if hasattr(block.self_attn, 'architecture_contract'):
            raise ValueError('Clean latent must use the full Teacher, not a hybrid')
    pipeline.generator.seq_len = 21 * 1560
    pipeline.kv_cache1 = None
    pipeline.crossattn_cache = None
    seed = derive_seed(prompt_index)
    generator = torch.Generator(device='cpu').manual_seed(seed)
    noise = torch.randn(SHAPE, generator=generator, dtype=torch.float32)
    noise = noise.to(device=device, dtype=torch.bfloat16)
    original = pipeline.vae.decode_to_pixel
    bypass_calls = 0

    def bypass(output, use_cache=False):
        nonlocal bypass_calls
        bypass_calls += 1
        return output

    pipeline.vae.decode_to_pixel = bypass
    try:
        with owned_rng(seed, device), torch.inference_mode():
            _, clean = pipeline.inference(noise=noise, text_prompts=[prompt],
                return_latents=True, initial_latent=None)
    finally:
        pipeline.vae.decode_to_pixel = original
    if bypass_calls != 1:
        raise RuntimeError('Unexpected VAE bypass call count')
    if tuple(clean.shape) != SHAPE or clean.dtype != torch.bfloat16:
        raise RuntimeError('Invalid clean-latent shape/dtype')
    if not torch.isfinite(clean).all().item():
        raise RuntimeError('Nonfinite clean latent')
    return clean.detach(), dict(seed=seed, vae_decode_executed=False,
                               initial_noise='cpu_fp32_then_cuda_bf16',
                               cache_reset='fresh_kv_and_cross_attention')
