<h1 align="center">Improving Hybrid Attention for Efficient<br>Autoregressive Video Generation</h1>
<p align="center"><strong>Video Hybrid Attention (VHA)</strong></p>
<p align="center">
  <a href="https://2en1th2.github.io/video-hybrid-attention/">Project Page</a> ·
  <a href="https://2en1th2.github.io/video-hybrid-attention/#comparisons">Video Comparisons</a> ·
  <a href="code/">Code</a> ·
  Paper (arXiv soon)
</p>

## Overview

VHA uses two kinds of memory for autoregressive video generation. Each new chunk attends directly to its own frames and a short overlap with the previous chunk. When older frames leave this window, VHA writes their keys and values to a shared memory in a single solve. Discrete Layer Selection (DLS) learns which attention layers to replace by matching the teacher’s hidden states under a fixed layer budget.

[![VHA and DLS method overview showing the local attention window, joint memory update and layer selection](assets/method.png)](assets/method.pdf)

At 921 frames and 75% layer replacement, VHA generates video **2.14× faster** than the Causal Forcing teacher and uses **51.7% less peak memory**. In the layer-selection experiment, 50 steps of DLS took **58.14 minutes**, compared with **243.83 minutes** for ARR (**4.19× speedup**).

## Code release

The training and inference code is public. Start with the guide for the task you want to run.

| Task | Guide |
| --- | --- |
| Generate a video from a Stage 2 checkpoint, prompt and seed | [Inference setup and MP4 generation](code/inference/README.md) |
| Train candidate layers, select which layers to replace and distill the final model | [Training and checkpoint export](code/experiments/README.md) |
| Compare attention variants, run ARR or check streaming attention on CPU | [Attention and layer-selection experiments](code/training/README.md) |

Training starts from the Wan 2.1 T2V 1.3B backbone and the chunkwise Causal Forcing teacher. The final distillation step writes the `stage2.pt` checkpoint used by the video generator. [Backbone and teacher downloads](code/inference/README.md#weights)

## Contact

Questions about the method or implementation are welcome in [GitHub Issues](https://github.com/2en1th2/video-hybrid-attention/issues).
