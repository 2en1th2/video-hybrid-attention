"""Train and export VHA with the native Wan/Causal Forcing backbone."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile
from types import SimpleNamespace

# These modules are also used by the native video generator.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "inference"))


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("stage1", "search", "collect", "stage2"):
        cmd = sub.add_parser(name)
        cmd.add_argument("--wan-dir", type=Path, required=True)
        cmd.add_argument("--teacher", type=Path, required=True)
        cmd.add_argument("--prompts", type=Path, required=True, help="One caption per line, in dataset order.")
        cmd.add_argument("--output", type=Path, required=True, help="Directory for this stage.")
        if name in ("search", "stage2"):
            cmd.add_argument("--candidates", type=Path, required=True, help="Stage 1 candidates.pt")
        if name == "search":
            cmd.add_argument("--budget", type=int, default=15, choices=range(1, 30), metavar="K")
        if name == "stage2":
            cmd.add_argument("--layers", type=Path, required=True, help="DLS layers.json")
            cmd.add_argument("--latents", type=Path, required=True, help="Output of collect")
        if name == "collect":
            cmd.add_argument("--start", type=int, default=0, help="First index, inclusive")
            cmd.add_argument("--stop", type=int, default=3000, help="Last index, exclusive")
        else:
            limit = 250 if name == "search" else 6000
            cmd.add_argument("--steps", type=int, default=limit, help="Stop after this many optimizer updates.")
            cmd.add_argument("--resume", type=Path, help="Resume from this stage's resume.pt")
    args = parser.parse_args()
    if args.command == "collect":
        if not 0 <= args.start < args.stop <= 3000:
            parser.error("collect requires 0 <= start < stop <= 3000")
    elif not 1 <= args.steps <= (250 if args.command == "search" else 6000):
        parser.error("steps must fit the original stage schedule")
    return args


def atomic_save(obj, path):
    import torch
    with NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        tmp = Path(handle.name)
    try:
        torch.save(obj, tmp)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def file_digest(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load(path):
    import torch
    return torch.load(path, map_location="cpu", weights_only=True)


def copy_params(module, weights):
    import torch
    params = dict(module.named_parameters())
    with torch.no_grad():
        for name, value in weights.items():
            p = params[name]
            if p.shape != value.shape or not value.is_floating_point() or not torch.isfinite(value).all():
                raise ValueError(f"Invalid parameter {name}")
            p.copy_(value)


def state(params):
    return {name: value.detach().cpu() for name, value in params.items()}


def backbone(args, shift):
    import torch
    from utils.wan_wrapper import WanDiffusionWrapper
    model = WanDiffusionWrapper(model_dir=args.wan_dir, timestep_shift=shift, is_causal=True)
    model.load_state_dict(load(args.teacher)["generator"], strict=True)
    model.model.num_frame_per_block = 3
    model.seq_len = 21 * 1560
    return model.eval().requires_grad_(False).to(dtype=torch.bfloat16)


def encoder(args, device):
    import torch
    from utils.wan_wrapper import WanTextEncoder
    return WanTextEncoder(model_dir=args.wan_dir).eval().requires_grad_(False).to(device, torch.bfloat16)


def make_candidate(full, tensors):
    import torch
    from schema import ATTENTION_PARAMETERS
    from wan.modules.hybrid_attention import HybridBlockAttention
    if set(tensors) != set(ATTENTION_PARAMETERS):
        raise ValueError("Missing or unexpected Stage 1 parameters")
    hybrid = HybridBlockAttention.from_teacher(full, num_frame_per_block=3)
    hybrid = hybrid.to(full.q.weight.device, torch.bfloat16)
    copy_params(hybrid, tensors)
    hybrid.set_diagnostics_enabled(False)
    return hybrid.eval().requires_grad_(False)


def stage1(args, prompts, resumed, signature):
    import torch
    from local_distill import inject_stage1_distillation, split_weight_decay_parameters
    from optimization import lr_multiplier
    from search_sample import forward, prepare_sample
    from schema import ATTENTION_PARAMETERS
    model = backbone(args, 8.).cuda()
    text_model = encoder(args, torch.device("cuda"))
    wrappers, optimizers, schedulers = [], [], []
    for index in range(len(model.model.blocks)):
        # Isolated layer fits all started with the same candidate initialization.
        torch.manual_seed(20260811)
        wrapper = inject_stage1_distillation(model, index, 3)
        wrapper.configure_side_branch(enabled=True, local_backward_scale=1.)
        wrapper.configure_diagnostics(enabled=False)
        decay, no_decay = split_weight_decay_parameters(wrapper)
        optimizer = torch.optim.AdamW([{"params": decay, "weight_decay": .01},
                                       {"params": no_decay, "weight_decay": 0.}],
                                      lr=1e-4, betas=(.9, .95), eps=1e-8)
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_multiplier)
        if resumed:
            weights = resumed["candidates"][index]
            if set(weights) != set(ATTENTION_PARAMETERS):
                raise ValueError("Invalid candidate checkpoint")
            copy_params(wrapper.student, weights)
            optimizer.load_state_dict(resumed["optimizers"][index])
            scheduler.load_state_dict(resumed["schedulers"][index])
        wrappers.append(wrapper)
        optimizers.append(optimizer)
        schedulers.append(scheduler)
    for wrapper in wrappers:
        wrapper.student.train()
    for step in range(resumed.get("step", 0), args.steps):
        with torch.no_grad():
            context = text_model([prompts[step % len(prompts)]])["prompt_embeds"]
        sample = prepare_sample(model, context, step, seed=20260810)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            forward(model, sample)
        losses = []
        for wrapper, optimizer, scheduler in zip(wrappers, optimizers, schedulers):
            wrapper.consume_loss()
            losses.append(wrapper.consume_loss_scalar())
            torch.nn.utils.clip_grad_norm_(wrapper.trainable_named_parameters.values(), 1., error_if_nonfinite=True)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
        if step % 10 == 0:
            print(f"stage1 {step + 1}: mean local MSE {sum(losses)/len(losses):.6g}", flush=True)
        if (step + 1) % 1000 == 0 or step + 1 == args.steps:
            candidates = [state(w.trainable_named_parameters) for w in wrappers]
            atomic_save(candidates, args.output / "candidates.pt")
            atomic_save(dict(step=step + 1, signature=signature, candidates=candidates,
                             optimizers=[opt.state_dict() for opt in optimizers],
                             schedulers=[sch.state_dict() for sch in schedulers]), args.output / "resume.pt")


def search(args, prompts, resumed, signature):
    import torch
    from gates import BudgetedLayerSelector
    from search_attention import aligned_hidden_loss, install
    from search_sample import encode_prompts, forward, prepare_sample, teacher_hidden
    from search_schedule import learning_rate, noise_scale, sample_counts
    model = backbone(args, 8.).cuda()
    model.model.gradient_checkpointing = True
    weights = load(args.candidates)
    if len(weights) != len(model.model.blocks):
        raise ValueError("The candidate pool must cover every transformer block")
    options = [make_candidate(block.self_attn, tensor) for block, tensor in zip(model.model.blocks, weights)]
    del weights
    selector = BudgetedLayerSelector(k=args.budget, device="cuda")
    lease = install(model, options, selector)
    contexts = encode_prompts(encoder(args, torch.device("cuda")), prompts)
    torch.cuda.empty_cache()
    optim = torch.optim.AdamW(selector.parameters(), lr=.02, betas=(.9, .95), weight_decay=0)
    rng = torch.Generator(device="cuda").manual_seed(42)
    counts = sample_counts()
    start = resumed.get("step", 0)
    sample_index = sum(counts[:start])
    if resumed:
        selector.load_state_dict(resumed["selector"])
        optim.load_state_dict(resumed["optimizer"])
        rng.set_state(resumed["rng"])
    for step in range(start, args.steps):
        optim.param_groups[0]["lr"] = learning_rate(step)
        optim.zero_grad(set_to_none=True)
        count = counts[step]
        for _ in range(count):
            sample = prepare_sample(model, contexts[sample_index % len(contexts)], sample_index)
            refs = teacher_hidden(model, lease, sample)
            arch = selector.sample(noise_scale=noise_scale(step), temperature=1., generator=rng)
            with lease.search(arch), aligned_hidden_loss(model.model.blocks, refs, model.seq_len) as get_loss:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    output = forward(model, sample)
                    loss = get_loss()
                if not torch.isfinite(loss):
                    raise FloatingPointError("Nonfinite DLS loss")
                (loss / count).backward()
            del refs, output, arch, loss, sample
            sample_index += 1
        grad = selector.logits.grad
        if grad is None or not torch.isfinite(grad).all() or grad.abs().sum().item() == 0:
            raise FloatingPointError("Invalid DLS gradient")
        optim.step()
        if step % 10 == 0:
            print(f"search {step + 1}: {sample_index} samples", flush=True)
        if (step + 1) % 25 == 0 or step + 1 == args.steps:
            atomic_save(dict(step=step + 1, signature=signature, selector=selector.state_dict(),
                             optimizer=optim.state_dict(), rng=rng.get_state()), args.output / "resume.pt")
            layers = selector.export().nonzero().flatten().tolist()
            with NamedTemporaryFile(dir=args.output, mode="w", delete=False) as f:
                json.dump(layers, f)
                f.write("\n")
            Path(f.name).replace(args.output / "layers.json")


def collect(args, prompts, signature):
    import torch
    from clean_latent import sample
    from pipeline.causal_inference import CausalInferencePipeline
    # The original collector returns the generator latent and bypasses VAE decode.
    class LatentOutput(torch.nn.Module):
        def decode_to_pixel(self, latent, use_cache=False):
            return latent
    device = torch.device("cuda", torch.cuda.current_device())
    config = SimpleNamespace(denoising_step_list=[1000, 750, 500, 250], warp_denoising_step=True,
                             num_frame_per_block=3, independent_first_frame=False, context_noise=0)
    pipe = CausalInferencePipeline(config, device, generator=backbone(args, 5.).to(device),
                                   text_encoder=encoder(args, device), vae=LatentOutput())
    pipe.eval().requires_grad_(False)
    for index in range(args.start, args.stop):
        path = args.output / f"{index:04d}.pt"
        if path.is_file():
            packet = load(path)
            if packet.get("signature") != signature or packet.get("index") != index:
                raise ValueError(f"Cache entry {index} belongs to a different run")
            continue
        clean, _ = sample(pipe, prompts[index], index, device)
        atomic_save(dict(index=index, signature=signature, clean=clean.cpu()), path)
        print(f"collect {index + 1}/3000", flush=True)


def stage2(args, prompts, resumed, signature):
    import copy
    import torch
    import torch.distributed as dist
    from data_protocol import sample_training_inputs, step_identity
    from distill_velocity import direct_velocity, enable_training, velocity_loss
    from gradient_protocol import broadcast_initial_trainables, require_two_rank_nccl, update_once
    from optimization import build_optimizer
    from utils.lora import apply_lora_to_ffn
    if int(os.environ.get("WORLD_SIZE", 0)) != 2 or torch.cuda.device_count() < 4:
        raise ValueError("Launch stage2 with torchrun --standalone --nproc-per-node=2 and four visible GPUs")
    local_rank = int(os.environ["LOCAL_RANK"])
    teacher_device = torch.device("cuda", 2 * local_rank)
    student_device = torch.device("cuda", 2 * local_rank + 1)
    torch.cuda.set_device(student_device)
    dist.init_process_group(backend="nccl")
    try:
        rank = require_two_rank_nccl()
        layers = json.loads(args.layers.read_text())
        if (not isinstance(layers, list) or not layers or
                any(type(i) is not int or i not in range(30) for i in layers) or len(set(layers)) != len(layers)):
            raise ValueError("Expected a nonempty list of distinct layer indices in [0,30)")
        cache_sig = {name: signature[name] for name in ("teacher", "prompts")}
        cache_sig["command"] = "collect"
        base = backbone(args, 5.)
        student = copy.deepcopy(base)
        weights = load(args.candidates)
        if len(weights) != 30:
            raise ValueError("Expected a full pool of Stage 1 candidates")
        for index in layers:
            block = student.model.blocks[index]
            block.self_attn = make_candidate(block.self_attn, weights[index])
        del weights
        trainables = enable_training(student, layers, apply_lora_to_ffn)
        if resumed:
            if set(trainables) != set(resumed["trainables"]):
                raise ValueError("Stage 2 trainable parameter mismatch")
            copy_params(student, resumed["trainables"])
        student.to(student_device)
        trainables = {n: p for n, p in student.named_parameters() if p.requires_grad}
        broadcast_initial_trainables(student, trainables)
        optimizer, scheduler, _ = build_optimizer(student, trainables)
        if resumed:
            optimizer.load_state_dict(resumed["optimizer"])
            scheduler.load_state_dict(resumed["scheduler"])
        teacher = base.to(teacher_device)
        text_model = encoder(args, teacher_device)
        last_index = None
        for step in range(resumed.get("step", 0), args.steps):
            index, _ = step_identity(step, rank)
            with torch.cuda.device(teacher_device), torch.no_grad():
                if index != last_index:
                    incoming = load(args.latents / f"{index:04d}.pt")
                    if incoming.get("signature") != cache_sig or incoming.get("index") != index:
                        raise ValueError(f"Cache/teacher/prompt mismatch for entry {index}")
                    clean = incoming["clean"].to(teacher_device)
                    context = text_model([prompts[index]])["prompt_embeds"]
                    last_index = index
                packet = sample_training_inputs(clean, teacher.scheduler, step, rank)
                target = direct_velocity(teacher, packet["x_t"], packet["timesteps"], context)
            optimizer.zero_grad(set_to_none=True)
            prediction = direct_velocity(student, packet["x_t"].to(student_device),
                                         packet["timesteps"].to(student_device), context.to(student_device))
            loss, _ = velocity_loss(prediction, target.to(student_device))
            loss.backward()
            update_once(student, optimizer, scheduler, trainables)
            if rank == 0 and step % 10 == 0:
                print(f"stage2 {step + 1}: rank 0 velocity MSE {loss.item():.6g}", flush=True)
            if (step + 1) % 1000 == 0 or step + 1 == args.steps:
                if rank == 0:
                    weights = state(trainables)
                    atomic_save(dict(format="stage2_inference_final_v1", family="new_vdn",
                                     hybrid_layers=layers, trainables=weights), args.output / "stage2.pt")
                    atomic_save(dict(step=step + 1, signature=signature, trainables=weights,
                                     optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict()),
                                args.output / "resume.pt")
                dist.barrier()
    finally:
        dist.destroy_process_group()


def main():
    args = parse_args()
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    os.environ["ARL2_FRAME_GDN_VARIANT"] = "vdn"
    os.environ["ARL2_FRAME_GDN_OVERLAP_FRAMES"] = "1"
    import torch
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("The native trainer needs CUDA with BF16 support")
    if args.command in ("collect", "stage2"):
        import numerics
        numerics.configure_torch()
        numerics.install_attention_adapters()
    torch.manual_seed(42)
    prompts = [line.strip() for line in args.prompts.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not prompts or (args.command in ("collect", "stage2") and len(prompts) < 3000):
        raise ValueError("Provide training prompts; the clean-latent protocol needs at least 3000")
    if args.command == "search" and len(prompts) != 12:
        raise ValueError("The original DLS schedule uses 12 calibration prompts")
    args.output.mkdir(parents=True, exist_ok=True)
    signature = dict(command=args.command, teacher=file_digest(args.teacher), prompts=file_digest(args.prompts))
    if args.command == "collect":
        collect(args, prompts, signature)
        return
    if hasattr(args, "candidates"):
        signature["candidates"] = file_digest(args.candidates)
    if args.command == "search":
        signature["budget"] = args.budget
    elif args.command == "stage2":
        signature["layers"] = file_digest(args.layers)
    resumed = load(args.resume) if args.resume else {}
    if resumed and (resumed.get("signature") != signature or not 0 <= resumed["step"] < args.steps):
        raise ValueError("Checkpoint inputs differ or the requested stopping step was already reached")
    if not resumed and (args.output / "resume.pt").exists():
        raise FileExistsError("Output already has a checkpoint; pass --resume or choose a fresh output")
    functions = {"stage1": stage1, "search": search, "stage2": stage2}
    functions[args.command](args, prompts, resumed, signature)


if __name__ == "__main__":
    main()
