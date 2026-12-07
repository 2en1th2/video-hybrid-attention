# Train and run a VHA student

`attention.py` implements chunk-causal softmax, ARL², FrameGDN, VDN, LinVideo and VHA. Each module accepts the Wan self-attention call signature. The training path processes an unpadded video in three-frame chunks. The inference path keeps a separate cache per layer. Set `update_state=False` during denoising and `True` on the clean pass. VHA retains one clean overlap frame and solves once for the frames that leave the window.

## Quick check

Run `python check.py` with Python 3.10+ and PyTorch. It compares full-sequence and streaming attention, checks the two ARR selections against their recorded values, and trains and reloads each replacement family on a small CPU backbone. With `imageio` and `imageio-ffmpeg` installed, `python check.py --video` also writes and reads a three-frame H.264 clip to check MP4 export.

## Backbone and inputs

Full training uses a CUDA build of PyTorch and the public Causal Forcing backbone. Follow the [Causal Forcing setup](https://github.com/thu-ml/Causal-Forcing) and install the packages in `requirements.txt` in the same environment. Place the [Wan 2.1 T2V 1.3B backbone, text encoder and VAE](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B) in `wan_models/Wan2.1-T2V-1.3B` inside the backbone checkout. Download the [four-step chunk-wise teacher](https://huggingface.co/zhuhz22/Causal-Forcing/blob/main/chunkwise/causal_forcing.pt) to `checkpoints/chunkwise/causal_forcing.pt`. ARL² on CUDA also uses the `chunk_gated_delta_rule` operator from Flash Linear Attention. ARR scoring requires [VBench](https://github.com/Vchitect/VBench) and its subject consistency, background consistency, motion smoothness, aesthetic quality and imaging quality models.

Run the commands below from the backbone checkout. Set `CODE` to this code directory and add the checkout to the Python import path. `TEACHER` is the public teacher checkpoint.

```sh
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
CODE=/path/to/code/training
TEACHER=checkpoints/chunkwise/causal_forcing.pt
python "$CODE/run.py" encode --prompts train.txt --out inputs/train
python "$CODE/run.py" encode --prompts validation.txt --out inputs/validation
python "$CODE/run.py" encode --prompts "$CODE/calibration.txt" --out inputs/search
python "$CODE/run.py" encode --prompts clean.txt --out inputs/clean-context
```

Prompt files contain one caption per line. Encoding writes one tensor per caption, starting at `00000.pt`. Keep the clean contexts and their latents in the same order. The experiment used 50,000 training captions, 1,000 validation captions, 12 search captions and 3,000 captions for the clean cache. The 12 search captions are included. Other prompt sets, model weights and training caches are separate inputs.

## Convert a teacher

```sh
python "$CODE/run.py" init --teacher "$TEACHER" --method VHA \
  --contexts inputs/train --validation inputs/validation --out runs/pool.pt
python "$CODE/run.py" dls --teacher "$TEACHER" --pool runs/pool.pt \
  --contexts inputs/search --budget 15 --out runs/selection.json
python "$CODE/run.py" clean --teacher "$TEACHER" \
  --contexts inputs/clean-context --out inputs/clean-latents
python "$CODE/run.py" distill --teacher "$TEACHER" --pool runs/pool.pt \
  --selection runs/selection.json --contexts inputs/clean-context \
  --clean inputs/clean-latents --student-device cuda:1 --out runs/distilled.pt
```

Stage 1 trains each candidate against its teacher attention output. Stage 2 freezes both branches, samples exactly the requested number of replacements on each forward pass, and fits the layer scores to the teacher's block outputs. Stage 3 adds rank-16 LoRA to Q/K/V and both feed-forward projections of the selected layers. It averages velocity MSE over two distinct clean samples per update. The teacher runs on the first visible GPU. Use `--student-device cuda:0` to place the student on the same device if memory permits.

The default run uses 6,000 initialization updates, 250 search steps and 6,000 joint updates. Use `--budget 23` for the nominal 75% setting. To change the candidate family, pass `ARL2`, `FrameGDN`, `VDN` or `LinVideo` at initialization and give the resulting pool to the later stages. Pool and distilled checkpoint files store the learned tensors. Reconstruct the model with the same teacher and pool via `load_converted` in `convert.py`.

```sh
python "$CODE/run.py" generate --teacher "$TEACHER" --pool runs/pool.pt \
  --checkpoint runs/distilled.pt --context inputs/search/00000.pt \
  --latent-frames 81 --seed 42 --out runs/example.mp4
```

The example generates 321 video frames at 16 fps and 832 × 480. For a shorter clip set `--latent-frames 21` (81 video frames). The latent-frame count must be a positive multiple of three. Use `--out runs/example.pt` to save the clean latents before VAE decoding. Generation reads the same teacher, candidate pool and distilled checkpoint built above.

## ARR

ARR evaluates the frozen teacher, a single replacement, and a single skipped attention layer at matched seeds. For 30 layers and 12 prompts the sweep yields 732 clips. Run the sweep with the same prompt file used to encode the calibration contexts.

```sh
python "$CODE/run.py" arr-render --teacher "$TEACHER" --pool runs/pool.pt \
  --prompts "$CODE/calibration.txt" --contexts inputs/search --out runs/arr-videos
python "$CODE/run.py" arr-score --method VHA --videos runs/arr-videos \
  --prompts "$CODE/calibration.txt" --budget 15 --out runs/arr-selection.json
```

Use the exported JSON as the Stage 3 selection. `arr.py` computes recovery ratios per dimension and ranks layers using the experiment's protected imaging-quality criterion. `arr_scores.json` contains the original VDN calibration means and the corresponding 15- and 23-layer selections.
