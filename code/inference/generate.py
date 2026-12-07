"""Generate a video with the original VHA Stage 2 checkpoint format."""

import argparse
import os
from pathlib import Path
import random
import tempfile
from types import SimpleNamespace

from schema import expected_names


def selected_layers(payload, num_blocks):
    if not isinstance(payload, dict) or payload.get("format") != "stage2_inference_final_v1":
        raise ValueError("Expected a VHA stage2_inference_final_v1 checkpoint")
    if payload.get("family") != "new_vdn":
        raise ValueError("Expected family='new_vdn' (VHA)")
    layers = payload.get("hybrid_layers")
    if not isinstance(layers, (list, tuple)) or not layers:
        raise ValueError("Expected a nonempty list of VHA layer indices")
    if any(type(index) is not int or not 0 <= index < num_blocks for index in layers):
        raise ValueError("Layer indices must refer to generator blocks")
    if len(set(layers)) != len(layers):
        raise ValueError("Layer indices must be unique")
    trainables = payload.get("trainables")
    if not isinstance(trainables, dict) or set(trainables) != expected_names(layers):
        raise ValueError("The trainable parameter names do not match the selected VHA layers")
    return layers


def load_pipeline(wan_dir, teacher, checkpoint, *, fused=True):
    # cuBLAS reads this setting when CUDA is first initialized.
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    os.environ["ARL2_FRAME_GDN_VARIANT"] = "vdn"
    os.environ["ARL2_FRAME_GDN_OVERLAP_FRAMES"] = "1"
    import numpy as np
    import torch
    import numerics

    if torch.cuda.device_count() != 2 or any(
        torch.cuda.get_device_capability(i)[0] < 8 for i in range(2)
    ):
        raise RuntimeError("Select two BF16-capable CUDA GPUs using CUDA_VISIBLE_DEVICES")
    import flash_attn  # Verify the compiled kernel is installed before loading weights.
    from pipeline.causal_inference import CausalInferencePipeline
    from placement import install
    from utils.lora import apply_lora_to_ffn
    from utils.wan_wrapper import WanDiffusionWrapper, WanTextEncoder, WanVAEWrapper
    from wan.modules.hybrid_attention import HybridBlockAttention

    attention_class = HybridBlockAttention
    if fused:
        from wan.modules.fused_attention import FusedHybridBlockAttention

        attention_class = FusedHybridBlockAttention

    numerics.configure_torch()
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    torch.set_num_threads(4)
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    layers = selected_layers(payload, 30)
    config = SimpleNamespace(
        denoising_step_list=[1000, 750, 500, 250],
        warp_denoising_step=True,
        num_frame_per_block=3,
        independent_first_frame=False,
        context_noise=0,
    )
    pipe = CausalInferencePipeline(
        config,
        device=torch.device("cpu"),
        generator=WanDiffusionWrapper(model_dir=wan_dir, timestep_shift=5.0, is_causal=True),
        text_encoder=WanTextEncoder(model_dir=wan_dir),
        vae=WanVAEWrapper(model_dir=wan_dir),
    )
    base = torch.load(teacher, map_location="cpu", weights_only=True)
    pipe.generator.load_state_dict(base["generator"], strict=True)
    del base
    pipe.to(dtype=torch.bfloat16)
    numerics.install_attention_adapters()
    for index in layers:
        block = pipe.generator.model.blocks[index]
        attention = attention_class.from_teacher(block.self_attn, num_frame_per_block=3)
        attention.enable_gdn_lora(rank=16, alpha=32.0)
        attention.set_diagnostics_enabled(False)
        block.self_attn = attention
        apply_lora_to_ffn(block, rank=16, alpha=32.0)
        block.to(dtype=torch.bfloat16)
    parameters = dict(pipe.generator.named_parameters())
    with torch.no_grad():
        for name, value in payload["trainables"].items():
            parameter = parameters[name]
            if (
                not torch.is_tensor(value)
                or value.shape != parameter.shape
                or value.dtype != parameter.dtype
            ):
                raise ValueError(f"Incompatible tensor for {name}")
            parameter.copy_(value)
    pipe.eval().requires_grad_(False)
    pipe.generator.model.gradient_checkpointing = False
    install(pipe)
    return pipe


def write_video(pixels, output, expected_frames):
    import imageio.v2 as imageio
    import numpy as np
    import torch

    if (
        tuple(pixels.shape) != (1, expected_frames, 3, 480, 832)
        or not torch.isfinite(pixels).all().item()
    ):
        raise ValueError("Invalid decoded frame dimensions or nonfinite pixels")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=output.parent, suffix=".mp4", delete=False) as partial:
        temporary = Path(partial.name)
    try:
        with imageio.get_writer(
            str(temporary), fps=16, codec="libx264", quality=8, macro_block_size=None
        ) as writer:
            for frame in pixels[0]:
                rgb = frame.clamp(0, 1).permute(1, 2, 0).float().cpu().numpy()
                writer.append_data((rgb * 255).round().astype(np.uint8))
        with imageio.get_reader(str(temporary)) as reader:
            meta = reader.get_meta_data()
            if (
                reader.count_frames() != expected_frames
                or meta["fps"] != 16
                or tuple(meta["size"]) != (832, 480)
            ):
                raise ValueError("Encoded MP4 has invalid dimensions, frame rate or length")
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)


def render(pipe, prompt, seed, latent_frames, output):
    import torch

    pipe.kv_cache1 = None
    pipe.crossattn_cache = None
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    generator = torch.Generator(device="cpu").manual_seed(seed)
    noise = torch.randn((1, latent_frames, 16, 60, 104), generator=generator, dtype=torch.float32)
    noise = noise.to("cuda:0", torch.bfloat16)
    with torch.inference_mode():
        pixels = pipe.inference(noise=noise, text_prompts=[prompt])
        write_video(pixels, output, 4 * latent_frames - 3)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wan-dir", required=True, type=Path, help="Local Wan2.1-T2V-1.3B directory")
    parser.add_argument(
        "--teacher", required=True, type=Path, help="Causal Forcing chunkwise generator .pt"
    )
    parser.add_argument("--checkpoint", required=True, type=Path, help="VHA Stage 2 trainable weights")
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--latent-frames", type=int, default=81, help="Multiple of 3 (81 yields 321 decoded frames)"
    )
    parser.add_argument("--fused", action="store_true", default=True, help=argparse.SUPPRESS)
    parser.add_argument("--no-fused", dest="fused", action="store_false", help=argparse.SUPPRESS)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not args.prompt.strip():
        parser.error("provide a nonempty prompt")
    if args.latent_frames < 3 or args.latent_frames % 3:
        parser.error("--latent-frames must be a positive multiple of 3")
    if not 0 <= args.seed < 2**63:
        parser.error("--seed must be in [0, 2^63)")
    if args.output.suffix.lower() != ".mp4":
        parser.error("--output must be an MP4 filename")
    if not args.wan_dir.is_dir() or not args.teacher.is_file() or not args.checkpoint.is_file():
        parser.error("check --wan-dir, --teacher and --checkpoint paths")
    pipe = load_pipeline(
        args.wan_dir.resolve(), args.teacher.resolve(), args.checkpoint.resolve(), fused=args.fused
    )
    render(pipe, args.prompt, args.seed, args.latent_frames, args.output)


if __name__ == "__main__":
    main()
