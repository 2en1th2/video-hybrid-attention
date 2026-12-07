# Training the native Causal Forcing model

This path trains the 30-block Wan2.1-T2V-1.3B generator used by Causal Forcing. Its Stage 2 checkpoint loads directly in [the native video generator](../inference). The experimental attention pairing, Discrete Layer Selection (DLS) gradient, clean-latent sampling, and final distillation objective use the same implementation as the training runs. The command-line interface accepts local files and checkpoints.

Install the [native runtime dependencies](../inference/README.md) on a CUDA machine with BF16 and FlashAttention support. Run the commands below from the repository root. Supply the Wan2.1-T2V-1.3B directory and the chunkwise Causal Forcing teacher checkpoint. The latter must contain a `generator` state dictionary.

Use one UTF-8 caption per line. Stage 1 reads the training captions in order. DLS uses a separate file of 12 calibration prompts. Clean-latent collection and Stage 2 both read the same file of at least 3,000 captions and use its first 3,000 entries. The commands use your local captions. Provide the training and clean-cache caption files for your own run.

```bash
WAN=/path/to/Wan2.1-T2V-1.3B
TEACHER=/path/to/causal_forcing.pt
TRAIN=code/experiments/train.py

# Fit a candidate at every layer against the frozen attention output.
CUDA_VISIBLE_DEVICES=0 python "$TRAIN" stage1 \
  --wan-dir "$WAN" --teacher "$TEACHER" --prompts train.txt --output runs/stage1

# Choose a fixed budget of 15 layers. Use --budget 23 for the larger budget.
CUDA_VISIBLE_DEVICES=0 python "$TRAIN" search \
  --wan-dir "$WAN" --teacher "$TEACHER" --prompts code/training/calibration.txt \
  --candidates runs/stage1/candidates.pt --budget 15 --output runs/dls15

# Generate clean full-sequence latents with the frozen teacher.
CUDA_VISIBLE_DEVICES=0 python "$TRAIN" collect \
  --wan-dir "$WAN" --teacher "$TEACHER" --prompts clean.txt --output runs/latents

# Two NCCL ranks. Each rank owns one teacher GPU and one student GPU.
CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --standalone --nproc-per-node=2 "$TRAIN" stage2 \
  --wan-dir "$WAN" --teacher "$TEACHER" --prompts clean.txt \
  --candidates runs/stage1/candidates.pt --layers runs/dls15/layers.json \
  --latents runs/latents --output runs/stage2

CUDA_VISIBLE_DEVICES=0,1 python code/inference/generate.py \
  --wan-dir "$WAN" --teacher "$TEACHER" --checkpoint runs/stage2/stage2.pt \
  --prompt "A blue sedan accelerates along a country road." --seed 42 --output video.mp4
```

## What each command optimizes

- Stage 1 runs the 30 candidate side branches on the frozen teacher trajectory. It fits each candidate independently with raw attention-output MSE, FP32 trainable parameters, and one AdamW optimizer per layer. The default is 6,000 updates. Each input has 21 latent frames and one sampled timestep per three-frame block.
- DLS optimizes only the 30 layer scores. Every forward uses a hard, exact-budget architecture. Its constrained sigmoid supplies the backward gradient. Across 250 updates, 611 sequences contribute about 20 million token positions. The exported layer IDs come from deterministic top-K selection.
- Collection runs four denoising steps per block, with prompt-indexed CPU noise, and writes one BF16 tensor of shape `[1, 21, 16, 60, 104]` per prompt. Reserve about 12 GiB for the 3,000 latents. Use disjoint `--start` and `--stop` ranges to collect on several workers.
- Stage 2 fits the selected attention parameters and rank-16 LoRA adapters on Q/K/V and the FFN, with alpha 32. Each optimizer update averages two independently computed gradients over NCCL, clips once, and takes one AdamW step. The target is the frozen teacher's velocity on all 21 frames. The default is 6,000 updates.

For a short check, pass `--steps 1` to a training command. The first Stage 2 update reads clean-latent indices 0 and 1500. Each training command writes `resume.pt` in its output directory. To continue, repeat the command with `--resume <output>/resume.pt` and a larger stopping step. Stage 1 and Stage 2 checkpoint every 1,000 updates, DLS every 25 updates, and all three checkpoint at the requested stopping step. Re-running collection reuses completed entries for that teacher and caption file.
