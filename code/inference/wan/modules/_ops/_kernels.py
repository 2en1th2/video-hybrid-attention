"""Inference-only VHA elementwise fusion. Preserve eager rounding boundaries."""

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _output(
    I,
    R,
    G,
    Y,
    N: tl.constexpr,
    H: tl.constexpr,
    D: tl.constexpr,
    IS1: tl.constexpr,
    IS2: tl.constexpr,
    RS1: tl.constexpr,
    RS2: tl.constexpr,
    SCALE: tl.constexpr,
    B: tl.constexpr,
):
    idx = tl.program_id(0) * B + tl.arange(0, B)
    mask = idx < N
    d = idx % D
    head = idx // D % H
    t = idx // (D * H)
    intra = tl.load(I + t * IS1 + head * IS2 + d, mask, 0).to(tl.float32)
    raw = tl.load(R + t * RS1 + head * RS2 + d, mask, 0).to(tl.float32)
    logits = tl.load(G + idx // D, mask, 0).to(tl.float32)
    gate = (1.0 / (1.0 + libdevice.exp(-logits))).to(Y.dtype.element_ty).to(tl.float32)
    scaled = (raw * SCALE).to(Y.dtype.element_ty).to(tl.float32)
    gated = (scaled * gate).to(Y.dtype.element_ty).to(tl.float32)
    tl.store(Y + idx, intra + gated, mask)


def fused_output(intra, raw, logits, scale):
    assert not torch.is_grad_enabled() and intra.shape[0] == 1
    assert intra.dtype == raw.dtype == logits.dtype == torch.bfloat16
    assert intra.stride(-1) == raw.stride(-1) == 1 and logits.is_contiguous()
    y = torch.empty(intra.shape, device=intra.device, dtype=intra.dtype)
    _output[(triton.cdiv(y.numel(), 256),)](
        intra,
        raw,
        logits,
        y,
        y.numel(),
        y.shape[2],
        y.shape[3],
        intra.stride(1),
        intra.stride(2),
        raw.stride(1),
        raw.stride(2),
        scale,
        256,
        enable_fp_fusion=False,
    )
    return y


@triton.jit
def _weighted(K, V, R, KF, WK, WV, N: tl.constexpr, D: tl.constexpr, B: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B)
    m = i < N
    k = tl.load(K + i, m, 0).to(tl.float32)
    v = tl.load(V + i, m, 0).to(tl.float32)
    rho = tl.load(R + i // D, m, 0).to(tl.float32)
    tl.store(KF + i, k, m)
    tl.store(WK + i, k * rho, m)
    tl.store(WV + i, v * rho, m)


def fused_weighted(k, v, rho):
    assert (
        not torch.is_grad_enabled() and k.is_contiguous() and v.is_contiguous() and rho.is_contiguous()
    )
    kf = torch.empty_like(k, dtype=torch.float32)
    wk = torch.empty_like(kf)
    wv = torch.empty_like(kf)
    _weighted[(triton.cdiv(k.numel(), 256),)](
        k, v, rho, kf, wk, wv, k.numel(), k.shape[-1], 256, enable_fp_fusion=False
    )
    return kf, wk, wv


@triton.jit
def _system(G, W, A, S, M, R, N: tl.constexpr, D: tl.constexpr, B: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B)
    m = i < N
    col = i % D
    row = i // D % D
    base = i // (D * D) * (D * D)
    g = tl.load(G + i, m, 0)
    gt = tl.load(G + base + col * D + row, m, 0)
    w = tl.load(W + i, m, 0)
    a = tl.load(A + i // D, m, 0)
    s = tl.load(S + i, m, 0)
    matrix = (g + gt) * 0.5 + (row == col).to(tl.float32)
    rhs = a * s + w
    tl.store(M + i, matrix, m)
    tl.store(R + i, rhs, m)


def fused_system(gram, write, alpha, state):
    assert not torch.is_grad_enabled()
    assert all(t.is_contiguous() for t in (gram, write, alpha))
    state = state.contiguous()
    mat = torch.empty_like(gram)
    rhs = torch.empty_like(write)
    _system[(triton.cdiv(gram.numel(), 256),)](
        gram, write, alpha, state, mat, rhs, gram.numel(), gram.shape[-1], 256, enable_fp_fusion=False
    )
    return mat, rhs


@triton.jit
def _rope(
    X,
    F,
    Y,
    N: tl.constexpr,
    H: tl.constexpr,
    D: tl.constexpr,
    GH: tl.constexpr,
    GW: tl.constexpr,
    START: tl.constexpr,
    BT: tl.constexpr,
):
    r = tl.program_id(0) * BT + tl.arange(0, BT)
    d = tl.arange(0, D)
    token = r // H
    pair = d // 2
    C: tl.constexpr = D // 2
    S: tl.constexpr = C // 3
    frame = token // (GH * GW) + START
    height = token // GW % GH
    width = token % GW
    pos = tl.where(
        pair[None, :] < C - 2 * S,
        frame[:, None],
        tl.where(pair[None, :] < C - S, height[:, None], width[:, None]),
    )
    fi = pos * C + pair[None, :]
    real = tl.load(F + fi * 2, r[:, None] < N, other=0).to(tl.float64)
    imag = tl.load(F + fi * 2 + 1, r[:, None] < N, other=0).to(tl.float64)
    a = tl.load(X + r[:, None] * D + pair[None, :] * 2, r[:, None] < N, other=0).to(tl.float64)
    b = tl.load(X + r[:, None] * D + pair[None, :] * 2 + 1, r[:, None] < N, other=0).to(tl.float64)
    value = tl.where(d[None, :] % 2 == 0, a * real - b * imag, a * imag + b * real)
    rounded = value.to(tl.float32).to(Y.dtype.element_ty).to(tl.float32)
    tl.store(Y + r[:, None] * D + d[None, :], rounded, r[:, None] < N)


def fused_rope(x, grid_sizes, freqs, start_frame=0, normalize=False):
    assert not torch.is_grad_enabled(), "Inference only"
    assert x.is_contiguous() and x.shape[0] == 1 and x.shape[-1] == 128
    assert x.dtype == torch.bfloat16 and freqs.is_contiguous()
    f, h, w = grid_sizes[0].tolist()
    assert x.shape[1] == f * h * w
    y = torch.empty_like(x)
    _rope[(triton.cdiv(x.shape[1] * x.shape[2], 4),)](
        x,
        torch.view_as_real(freqs),
        y,
        x.shape[1] * x.shape[2],
        x.shape[2],
        128,
        h,
        w,
        int(start_frame),
        4,
        num_warps=4,
        enable_fp_fusion=True,
    )
    if normalize:
        from fla.modules.l2norm import l2_norm

        return l2_norm(y)
    return y
