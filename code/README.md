# Video Hybrid Attention

**Improving Hybrid Attention for Efficient Autoregressive Video Generation**

Liuzhou Zhang, Disen Lan, Harold Haodong Chen, Yuanlei Wang, Jingwen Wu, Kexu Cheng, Zhenhao Zhang, Haoqin Hong, Xinye Li, Harry Yang

<p>
  <a href="https://arxiv.org/abs/2612.13428"><img src="../assets/links/paper.svg" alt="arXiv:2612.13428" height="30"></a>
  <a href="https://2en1th2.github.io/video-hybrid-attention/"><img src="../assets/links/project.svg" alt="Project Website" height="30"></a>
  <a href="../README.md#citation"><img src="../assets/links/bibtex.svg" alt="BibTeX" height="30"></a>
</p>

To train a VHA model and generate a video with it, start with the [experiment training guide](experiments/README.md). It covers candidate attention training, fixed-budget layer selection and distillation of the selected layers. The resulting Stage 2 checkpoint loads directly in the [video generator](inference/README.md).

| Task | Entry point |
| --- | --- |
| Train with the experiment architecture and export a Stage 2 checkpoint | [Experiment training](experiments/) |
| Generate an MP4 from a Stage 2 checkpoint, a text prompt and a seed | [Inference](inference/) |
| Compare attention families, run ARR layer ranking, or test on a small CPU backbone | [Training and comparisons](training/) |

The generator uses the Wan 2.1 T2V 1.3B backbone and the chunkwise Causal Forcing teacher. Its guide lists the upstream weights and expected directory layout. Model weights and training data are separate downloads or inputs.

The comparison implementation uses its own candidate pool and distilled checkpoint. To render a student trained in that directory, use its `run.py generate` command with both files. For the experiment training and inference pair, the final Stage 2 export contains all learned VHA and LoRA tensors in one file.

See the [source license](LICENSE) and [third-party notices](inference/NOTICE).
