# Video Hybrid Attention

**Improving Hybrid Attention for Efficient Autoregressive Video Generation**

[Project page](https://2en1th2.github.io/video-hybrid-attention/) · [Training and inference code](code/)

VHA uses overlapping local softmax attention for nearby frames and a joint memory update for groups of frames leaving the window. Discrete Layer Selection (DLS) learns which attention layers to replace under a fixed budget.

The project page includes the method overview, synchronized video comparisons and a gallery of prompts and generated videos. Installation, checkpoint formats and commands for training and sampling are in the [code guide](code/README.md).
