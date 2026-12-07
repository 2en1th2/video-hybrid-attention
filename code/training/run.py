"""Train and select replacement layers in the Causal Forcing backbone."""
import argparse
import json
from pathlib import Path

import torch

from attention import METHODS
from backbone import Calibration, CleanSamples, encode, read_prompts, rollout, teacher, write_video
from convert import atomic_save, load, load_converted, sample_seed, stage1, stage2, stage3
from arr import render_sweep, score_sweep


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    def command(name, *, weights=True, contexts=False, pool=False, budget=False):
        p = sub.add_parser(name)
        p.add_argument("--out", required=True, type=Path)
        if weights:
            p.add_argument("--teacher", required=True, type=Path)
        if contexts:
            p.add_argument("--contexts", required=True, type=Path)
        if pool:
            p.add_argument("--pool", required=True, type=Path)
        if budget:
            p.add_argument("--budget", type=int, choices=(15, 23), required=True)
        return p

    p = command("encode", weights=False)
    p.add_argument("--prompts", required=True, type=Path)
    command("clean", contexts=True)
    p = command("init", contexts=True)
    p.add_argument("--method", choices=METHODS[1:], default="VHA")
    p.add_argument("--validation", type=Path, required=True)
    p.add_argument("--steps", type=int, default=6000)
    p = command("dls", contexts=True, pool=True, budget=True)
    p.add_argument("--steps", type=int, default=250)
    p = command("arr-render", contexts=True, pool=True)
    p.add_argument("--prompts", required=True, type=Path)
    p = command("arr-score", weights=False, budget=True)
    p.add_argument("--videos", type=Path, required=True)
    p.add_argument("--prompts", type=Path, required=True)
    p.add_argument("--method", choices=METHODS[1:], required=True)
    p = command("distill", contexts=True, pool=True)
    p.add_argument("--selection", type=Path, required=True)
    p.add_argument("--clean", type=Path, required=True)
    p.add_argument("--student-device", default="cuda:0")
    p.add_argument("--steps", type=int, default=6000)
    p = command("generate", pool=True)
    p.add_argument("--checkpoint", required=True, type=Path)
    p.add_argument("--context", required=True, type=Path)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--latent-frames", type=int, default=21)
    args = parser.parse_args()
    if args.command == "generate" and args.out.suffix.lower() not in (".mp4", ".pt"):
        parser.error("Use an .mp4 video or a .pt latent file for --out.")
    args.out.parent.mkdir(exist_ok=True, parents=True)
    action = args.command
    if action == "arr-score":
        return score_sweep(args.videos, args.prompts, args.out, args.method, args.budget)
    device = "cuda:0"
    if action == "encode":
        return encode(read_prompts(args.prompts), args.out, device)
    net = teacher(args.teacher, device, 8. if action in ("init", "dls") else 5.)
    if action == "init":
        stage1(net, args.method, Calibration(net, args.contexts, 20260810), args.out, args.steps,
               Calibration(net, args.validation, 20260810 + 100000))
    elif action == "dls":
        stage2(net, args.pool, Calibration(net, args.contexts, 42), args.out, args.budget, args.steps)
    elif action == "arr-render":
        render_sweep(net, args.pool, args.prompts, args.contexts, args.out)
    elif action == "clean":
        for i, p in enumerate(sorted(args.contexts.glob("*.pt"))):
            atomic_save(rollout(net, load(p).to(device), sample_seed("clean_latent", i, None)).cpu(), args.out / p.name)
    elif action == "distill":
        stage3(net, args.pool, json.loads(args.selection.read_text()),
               CleanSamples(net, args.clean, args.contexts), args.out, args.steps, args.student_device)
    elif action == "generate":
        net = load_converted(net, args.pool, args.checkpoint)
        latents = rollout(net, load(args.context).to(device), args.seed, args.latent_frames)
        if args.out.suffix.lower() == ".pt":
            atomic_save(latents.cpu(), args.out)
        else:
            from utils.wan_wrapper import WanVAEWrapper
            del net
            vae = WanVAEWrapper().eval().to(device, dtype=torch.bfloat16)
            write_video(vae, latents, args.out)


if __name__ == "__main__":
    main()
