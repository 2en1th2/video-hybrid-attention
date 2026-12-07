"""Paired single-layer sweeps, VBench metrics, and the protected ARR ranking."""
import importlib
import json
from pathlib import Path

import torch
from torch import nn

from backbone import read_prompts, rollout, write_video
from convert import load, make_pool

HR = ("subject_consistency", "background_consistency", "motion_smoothness", "aesthetic_quality")
DIMS = (*HR, "imaging_quality")


def rank(rows, k):
    if not 0 < k < len(rows):
        raise ValueError("Invalid replacement budget")
    priorities, recovery = {}, {}
    for row in rows:
        i = row["layer"]
        base, replacement, skip = (row[key] for key in ("baseline", "replace", "skip"))
        ratios = {}
        for m in DIMS:
            divisor = base[m] - skip[m]
            if abs(divisor) <= 1e-8:
                raise ValueError(f"Undefined ARR at layer {i}, metric {m}")
            ratios[m] = (replacement[m] - skip[m]) / divisor
        recovery[i] = ratios
        hr = sum(base[m] - replacement[m] for m in HR) / len(HR)
        priorities[i] = base["imaging_quality"] - replacement["imaging_quality"] + .5 * max(hr, 0.)
    return sorted(sorted(priorities, key=lambda i: (priorities[i], i))[:k]), recovery


class Skip(nn.Module):
    def forward(self, x, *args, **kwargs):
        return torch.zeros_like(x)


@torch.no_grad()
def render_sweep(net, pool_path, prompts_path, contexts, root):
    from utils.wan_wrapper import WanVAEWrapper
    device = next(net.parameters()).device
    artifact = load(pool_path)
    pool = make_pool(net, artifact["method"], artifact).to(device, dtype=torch.bfloat16).eval()
    vae = WanVAEWrapper().eval().to(device, dtype=torch.bfloat16)
    blocks = net.model.blocks
    prompts = read_prompts(prompts_path)
    configs = [("baseline", None, None)]
    for i in range(len(blocks)):
        configs.extend([(f"replace_{i:02d}", i, pool[i]), (f"skip_{i:02d}", i, Skip())])
    for label, i, module in configs:
        directory = Path(root) / label
        directory.mkdir(parents=True, exist_ok=True)
        if i is not None:
            original, blocks[i].self_attn = blocks[i].self_attn, module
        try:
            for j in range(len(prompts)):
                ctx = load(Path(contexts) / f"{j:05d}.pt").to(device)
                x0 = rollout(net, ctx, 20260812 + j)
                write_video(vae, x0, directory / f"{j:05d}.mp4")
        finally:
            if i is not None:
                blocks[i].self_attn = original


def score_sweep(root, prompts_path, output, method, k):
    from vbench.utils import init_submodules
    root = Path(root)
    prompts = read_prompts(prompts_path)
    groups = {}
    modules = init_submodules(list(DIMS), local=False, read_frame=False)
    configs = sorted(p for p in root.iterdir() if p.is_dir() and
                     (p.name == "baseline" or p.name.startswith(("skip_", "replace_"))))
    for config in configs:
        inputs = [{"prompt_en": p, "dimension": list(DIMS),
                   "video_list": [str((config / f"{j:05d}.mp4").resolve())]} for j, p in enumerate(prompts)]
        if not all(Path(row["video_list"][0]).is_file() for row in inputs):
            raise ValueError(f"Incomplete videos in {config.name}")
        path = root / "vbench_input.json"
        path.write_text(json.dumps(inputs))
        groups[config.name] = {}
        for dim in DIMS:
            compute = getattr(importlib.import_module("vbench." + dim), "compute_" + dim)
            _, per_video = compute(str(path), "cuda", modules[dim])
            measured = {str(Path(d["video_path"]).resolve()): float(d["video_results"]) for d in per_video}
            if set(measured) != {row["video_list"][0] for row in inputs}:
                raise ValueError(f"Incomplete metric {dim}")
            value = sum(measured.values()) / len(prompts)
            groups[config.name][dim] = value / 100 if dim == "imaging_quality" else value
    layers = sorted(int(key[8:]) for key in groups if key.startswith("replace_"))
    rows = [dict(layer=i, baseline=groups["baseline"], replace=groups[f"replace_{i:02d}"],
                 skip=groups[f"skip_{i:02d}"]) for i in layers]
    selected, ratios = rank(rows, k)
    Path(output).write_text(json.dumps(dict(method=method, layers=selected, recovery=ratios,
                                           metrics=rows), indent=2))
