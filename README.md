<h1 align="center">Improving Hybrid Attention for Efficient<br>Autoregressive Video Generation</h1>
<p align="center">
  Liuzhou&nbsp;Zhang<sup>*</sup> · Disen&nbsp;Lan<sup>*†</sup> · Harold&nbsp;Haodong&nbsp;Chen<sup>*</sup> · Yuanlei&nbsp;Wang · Jingwen&nbsp;Wu<br>
  Kexu&nbsp;Cheng · Zhenhao&nbsp;Zhang · Haoqin&nbsp;Hong · Xinye&nbsp;Li · Harry&nbsp;Yang<sup>‡</sup>
</p>
<p align="center">
  HKUST · FDU · SYSU · NJNU · UCAS · THU · USTC · CUHK<br>
  <sub>* Equal contribution · † Project lead · ‡ Corresponding author</sub>
</p>
<p align="center">
  <a href="https://arxiv.org/abs/2612.13428"><img src="assets/links/paper.svg" alt="arXiv:2612.13428" height="30"></a>
  <a href="https://2en1th2.github.io/video-hybrid-attention/"><img src="assets/links/project.svg" alt="Project Website" height="30"></a>
  <a href="code/"><img src="assets/links/code.svg" alt="Code" height="30"></a>&nbsp;<a href="#citation"><img src="assets/links/bibtex.svg" alt="BibTeX" height="30"></a>
</p>

**Video Hybrid Attention (VHA)** combines local attention with a compact memory of earlier frames. Discrete Layer Selection (DLS) learns which layers of a pretrained video generator can use this memory. With half the attention layers replaced, VHA preserves teacher-level quality on VBench Short and Long. [Watch the video comparisons](https://2en1th2.github.io/video-hybrid-attention/#comparisons).

<a name="efficiency"></a>

## 921 frames in 268 seconds

The Causal Forcing teacher takes **573 seconds** to generate a video of the same length. Replacing 23 of its 30 attention layers with VHA gives a **2.14× speedup** and reduces peak GPU memory from **89.4 to 43.2 GiB**.

<picture>
  <source media="(max-width: 900px)" srcset="assets/efficiency-mobile.svg">
  <img src="assets/efficiency.svg" width="100%" alt="Layer selection is 4.19× faster with DLS. At 921 frames, VHA (75%) generates video 2.14× faster with 51.7% less peak GPU memory.">
</picture>

At a budget of 15 layers, 50-step DLS takes **58.14 minutes** to select layers, down from **243.83 minutes** with ARR. The memory plot sums peak usage across four GPUs. [Figure 1 in the paper](https://arxiv.org/html/2612.13428v1#S0.F1)

## How VHA works

VHA uses two kinds of memory for autoregressive video generation. Each new chunk attends directly to its own frames and a short overlap with the previous chunk. When older frames leave this window, VHA writes their keys and values to a shared memory in a single solve. Discrete Layer Selection (DLS) learns which attention layers to replace by matching the teacher’s hidden states under a fixed layer budget.

[![VHA and DLS method overview showing the local attention window, joint memory update and layer selection](assets/method.png)](assets/method.pdf)

## Training and inference

| Task | Guide |
| --- | --- |
| Generate a video from a Stage 2 checkpoint, prompt and seed | [Inference setup and MP4 generation](code/inference/README.md) |
| Train candidate layers, select which layers to replace and distill the final model | [Training and checkpoint export](code/experiments/README.md) |
| Compare attention variants, run ARR or check streaming attention on CPU | [Attention and layer-selection experiments](code/training/README.md) |

Training starts from the Wan 2.1 T2V 1.3B backbone and the chunkwise Causal Forcing teacher. The final distillation step writes the `stage2.pt` checkpoint used by the video generator. [Backbone and teacher downloads](code/inference/README.md#weights)

## Citation

```bibtex
@misc{zhang2026improvinghybridattentionefficient,
  title = {Improving Hybrid Attention for Efficient Autoregressive Video Generation},
  author = {Liuzhou Zhang and Disen Lan and Harold Haodong Chen and Yuanlei Wang and Jingwen Wu and
            Kexu Cheng and Zhenhao Zhang and Haoqin Hong and Xinye Li and Harry Yang},
  year = {2026},
  eprint = {2612.13428},
  archivePrefix = {arXiv},
  primaryClass = {cs.CV},
  url = {https://arxiv.org/abs/2612.13428}
}
```

## Contact

Questions about the method or implementation are welcome in [GitHub Issues](https://github.com/2en1th2/video-hybrid-attention/issues).
