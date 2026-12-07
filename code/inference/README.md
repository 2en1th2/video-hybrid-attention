# Generate a video from VHA Stage 2 weights

`generate.py` restores the Causal Forcing teacher, installs VHA in the layers selected by the checkpoint, and writes a 16 fps H.264 video. It uses the two-GPU layout of the original 480 × 832 experiments. The first 15 transformer blocks run on the first GPU. The remaining blocks, text encoder and VAE run on the second.

## Install

Use Linux, Python 3.10 or 3.11, two NVIDIA GPUs with BF16 support, and a CUDA 12.8 development toolkit for building FlashAttention.

```bash
cd code/inference
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel packaging ninja
python -m pip install --index-url https://download.pytorch.org/whl/cu128 torch==2.9.1 torchvision==0.24.1
python -m pip install -r requirements.txt
MAX_JOBS=4 python -m pip install --no-build-isolation flash-attn==2.8.3.post1
```

## Weights

Download the Wan model and Causal Forcing's chunkwise generator. Run the following commands from the directory above while the environment is active.

```bash
hf download Wan-AI/Wan2.1-T2V-1.3B --local-dir models/Wan2.1-T2V-1.3B \
  --include config.json diffusion_pytorch_model.safetensors Wan2.1_VAE.pth \
  models_t5_umt5-xxl-enc-bf16.pth 'google/umt5-xxl/*'
hf download zhuhz22/Causal-Forcing chunkwise/causal_forcing.pt --local-dir models/Causal-Forcing
```

For the third input, pass the `stage2.pt` file written to the Stage 2 output directory by [the experiment training workflow](../experiments/README.md). The original format stores `format="stage2_inference_final_v1"`, `family="new_vdn"`, zero-based `hybrid_layers`, and a `trainables` mapping. Each selected layer holds eight attention tensors, six rank-16 Q/K/V adapter tensors, and four rank-16 feed-forward adapter tensors in BF16. The generator restores the remaining parameters from the teacher. The separate [portable training workflow](../training/README.md) saves its student in a different format and includes an MP4 generation command for that model.

## Generate

```bash
CUDA_VISIBLE_DEVICES=0,1 python generate.py \
  --wan-dir models/Wan2.1-T2V-1.3B \
  --teacher models/Causal-Forcing/chunkwise/causal_forcing.pt \
  --checkpoint weights/stage2.pt \
  --prompt "A cyclist rides along a sunlit waterfront as the camera tracks alongside her." \
  --seed 42 --output videos/cyclist.mp4
```

The default is 81 latent frames (321 video frames). For a shorter clip, pass `--latent-frames 21` (81 video frames). Use a positive multiple of three. The renderer writes to a temporary file and checks the frame count, frame rate and dimensions before replacing the output.

The Wan backbone and the Causal Forcing integration retain their upstream notices. See [NOTICE](NOTICE) and [LICENSE](LICENSE).
