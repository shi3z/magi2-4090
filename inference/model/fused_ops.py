"""Fused Triton kernels for the single-GPU path (MAGI2_FUSED_OPS=1).

Nsight Systems shows that at 640x384 the GPU is busy 99.6 % of a denoising step, and that
about 3.6 s of a 13.4 s step goes to small kernels that each read and write a whole
activation tensor (q / k / v are 188 MB each in bf16 and 377 MB in fp32; the four mHC
streams are 772 MB).  The time is memory traffic, not launch overhead, so the remedy is
fewer passes, not CUDA graphs.  Each kernel here replaces a chain of PyTorch operations
with one read and one write and computes the same formula in the same precision (fp32
intermediates, bf16 results).

  qk_norm_rope   RMSNorm over the head dimension (per-modality weight) -> undo the modality
                 permutation -> RoPE -> bf16.   Replaces clone, norm, index_select,
                 tensor_split, 2x cat, 2x mul, add and a cast (about 9 passes).
  permute_gate   out[perm] * sigmoid(g) -> bf16.  Replaces index_select, sigmoid, mul, cast.
  norm_project   RMSNorm over the flattened mHC streams followed by the fp32 projection
                 onto phi (12288 -> 24).  Replaces a 1.5 GB fp32 intermediate and an sgemm.
  topk_rows      The router's top-6 of 256 expert scores, in registers, instead of
                 torch.topk's radix select.  Same selection.

Differences from the unfused path are limited to fp32 rounding (fused multiply-add,
summation order); tools/test_fused_4090.py measures them.
"""

from __future__ import annotations

import os

import torch
import triton
import triton.language as tl
from torch.library import triton_op, wrap_triton

__all__ = ["fused_ops_enabled", "norm_groups", "qk_norm_rope", "permute_gate", "norm_project", "topk_rows"]


# Tokens per program for the attention kernels; (tokens, channels) per step for the mHC
# projection.  Chosen on an RTX 4090 with Triton 3.5.0; the mHC kernel exceeds the sm_89
# shared-memory limit (101,376 B) at 16 x 256 and above.
_QK_BLOCK_T = 16
_NP_BLOCK_T = 32
_NP_BLOCK_C = 128


def fused_ops_enabled() -> bool:
    return os.environ.get("MAGI2_FUSED_OPS", "0") == "1"


def norm_groups(norm, modality_dispatcher, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """(weight [G, dim], cumulative group sizes [G + 1]) of a MultiModalityRMSNorm.

    A norm with num_modality == 1 (every layer outside mm_layers) has one weight for all
    tokens, whatever the dispatcher's grouping.
    """
    if norm.num_modality > 1:
        cu = modality_dispatcher.cu_group_sizes.to(device=x.device, dtype=torch.int32)
        if cu.numel() - 1 != norm.num_modality:
            raise ValueError("norm_groups: dispatcher groups do not match the norm's modalities")
    else:
        # One group: the kernels then never read the boundaries, only their count.
        cu = modality_dispatcher.cu_group_sizes[:2].to(device=x.device, dtype=torch.int32)
    return norm.weight.view(norm.num_modality, -1), cu


# ───────────────────────────── q / k: norm + inverse permutation + RoPE ─────────────────────────────


@triton.jit
def _qk_norm_rope_kernel(
    x_ptr,  # bf16 [S, row_width]: the qkv projection, rows in modality-grouped order
    out_ptr,  # bf16 [S, H, D], rows in original token order
    w_ptr,  # fp32 [G, D] RMSNorm weight per modality
    cu_ptr,  # int32 [G + 1] cumulative group sizes
    inv_perm_ptr,  # int64 [S]: original position -> grouped position
    rope_ptr,  # fp32 [S, 2 * RH]: sin in the first half, cos in the second
    x_stride_t,
    col0,  # first column of this tensor inside a qkv row
    rope_stride_t,
    S,
    eps,
    weight_bias,
    H: tl.constexpr,
    D: tl.constexpr,
    RH: tl.constexpr,  # half of the rotated width; dims >= 2 * RH pass through
    G: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    t = tl.program_id(0) * BLOCK_T + tl.arange(0, BLOCK_T)
    h = tl.program_id(1)
    mask = t < S
    src = tl.load(inv_perm_ptr + t, mask=mask, other=0)
    grp = tl.zeros([BLOCK_T], dtype=tl.int64)
    for g in tl.static_range(1, G):
        grp += (src >= tl.load(cu_ptr + g)).to(tl.int64)

    d = tl.arange(0, D)
    rotated = d < 2 * RH
    first = d < RH
    ridx = tl.where(first, d, d - RH)  # column of sin / cos
    pidx = tl.where(first, d + RH, d - RH)  # rotation partner
    pidx = tl.where(rotated, pidx, d)

    x_base = x_ptr + src[:, None] * x_stride_t + col0 + h * D
    x = tl.load(x_base + d[None, :], mask=mask[:, None], other=0.0).to(tl.float32)
    xp = tl.load(x_base + pidx[None, :], mask=mask[:, None], other=0.0).to(tl.float32)
    rinv = tl.rsqrt(tl.sum(x * x, axis=1) / D + eps)
    w_base = w_ptr + grp[:, None] * D
    y = x * rinv[:, None] * (tl.load(w_base + d[None, :]) + weight_bias)
    yp = xp * rinv[:, None] * (tl.load(w_base + pidx[None, :]) + weight_bias)

    r_base = rope_ptr + t[:, None].to(tl.int64) * rope_stride_t
    r_mask = mask[:, None] & rotated[None, :]
    sin = tl.load(r_base + ridx[None, :], mask=r_mask, other=0.0)
    cos = tl.load(r_base + RH + ridx[None, :], mask=r_mask, other=1.0)
    # x * cos + rotate_half(x) * sin with rotate_half(x) = cat(-x2, x1)
    o = y * cos + tl.where(first[None, :], -yp, yp) * sin

    o_base = out_ptr + t[:, None].to(tl.int64) * (H * D) + h * D
    tl.store(o_base + d[None, :], o.to(out_ptr.dtype.element_ty), mask=mask[:, None])


@triton_op("magi2::fused_qk_norm_rope", mutates_args={})
def qk_norm_rope(
    qkv: torch.Tensor,
    seqlen: int,
    col0: int,
    num_heads: int,
    head_dim: int,
    weight: torch.Tensor,
    cu_group_sizes: torch.Tensor,
    inv_permute: torch.Tensor,
    rope: torch.Tensor,
    eps: float,
    weight_bias: float,
) -> torch.Tensor:
    """bf16 [S, H, D] = RoPE(RMSNorm(qkv[:, col0 : col0 + H*D])[inv_permute]); original order.

    ``seqlen`` is qkv.shape[0], passed by the caller as the layer input's length: under
    magi_compile qkv.shape[0] is a sum of data-dependent group sizes, and an output shaped
    by it cannot be guarded on.
    """
    S = seqlen
    out = torch.empty(S, num_heads, head_dim, dtype=torch.bfloat16, device=qkv.device)
    wrap_triton(_qk_norm_rope_kernel)[(triton.cdiv(S, _QK_BLOCK_T), num_heads)](
        qkv,
        out,
        weight,
        cu_group_sizes,
        inv_permute,
        rope,
        qkv.stride(0),
        col0,
        rope.stride(0),
        S,
        eps,
        weight_bias,
        H=num_heads,
        D=head_dim,
        RH=rope.shape[1] // 2,
        G=cu_group_sizes.shape[0] - 1,
        BLOCK_T=_QK_BLOCK_T,
        num_warps=4,
    )
    return out


def qk_norm_rope_supported(qkv, weight, rope, head_dim: int, inv_permute) -> bool:
    return (
        qkv.is_cuda
        and qkv.dtype == torch.bfloat16
        and qkv.dim() == 2
        and qkv.stride(1) == 1
        and weight.dtype == torch.float32
        and rope.dim() == 2
        and rope.shape[1] % 2 == 0
        and rope.shape[1] <= head_dim  # the rotated width; the remaining dims pass through
        and rope.stride(1) == 1
        and rope.dtype == torch.float32
        and head_dim == triton.next_power_of_2(head_dim)
        and inv_permute.dtype == torch.int64
    )


# ───────────────────────────── attention output: permutation + gate ─────────────────────────────


@triton.jit
def _permute_gate_kernel(
    o_ptr,  # bf16 [S, H, D], original token order
    g_ptr,  # bf16 [S, row_width]: gate logits, grouped order
    perm_ptr,  # int64 [S]: grouped position -> original position
    out_ptr,  # bf16 [S, H * D], grouped order
    g_stride_t,
    S,
    H: tl.constexpr,
    D: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    p = tl.program_id(0) * BLOCK_T + tl.arange(0, BLOCK_T)
    h = tl.program_id(1)
    mask = p < S
    src = tl.load(perm_ptr + p, mask=mask, other=0)
    g = tl.load(g_ptr + p.to(tl.int64) * g_stride_t + h, mask=mask, other=0.0).to(tl.float32)
    # The unfused path computes sigmoid in bf16 and multiplies two bf16 tensors: round the gate first.
    gate = tl.sigmoid(g).to(g_ptr.dtype.element_ty).to(tl.float32)
    d = tl.arange(0, D)
    o = tl.load(o_ptr + src[:, None] * (H * D) + h * D + d[None, :], mask=mask[:, None], other=0.0).to(tl.float32)
    y = o * gate[:, None]
    tl.store(
        out_ptr + p[:, None].to(tl.int64) * (H * D) + h * D + d[None, :],
        y.to(out_ptr.dtype.element_ty),
        mask=mask[:, None],
    )


@triton_op("magi2::fused_permute_gate", mutates_args={})
def permute_gate(out: torch.Tensor, g: torch.Tensor, permute: torch.Tensor) -> torch.Tensor:
    """bf16 [S, H*D] = out[permute] * sigmoid(g); ``out`` is [S, H, D] in original order."""
    S, H, D = out.shape
    res = torch.empty(S, H * D, dtype=torch.bfloat16, device=out.device)
    wrap_triton(_permute_gate_kernel)[(triton.cdiv(S, _QK_BLOCK_T), H)](
        out, g, permute, res, g.stride(0), S, H=H, D=D, BLOCK_T=_QK_BLOCK_T, num_warps=4
    )
    return res


def permute_gate_supported(out, g, permute) -> bool:
    return (
        out.is_cuda
        and out.dtype == torch.bfloat16
        and out.dim() == 3
        and out.is_contiguous()
        and g.dtype == torch.bfloat16
        and g.dim() == 2
        and g.stride(1) == 1
        and permute.dtype == torch.int64
    )


# ───────────────────────────── mHC: RMSNorm over the streams + projection ─────────────────────────────


@triton.jit
def _norm_project_kernel(
    x_ptr,  # bf16 [S, C], rows in grouped order
    w_ptr,  # fp32 [G, C] RMSNorm weight per modality
    phi_ptr,  # fp32 [C, N]
    cu_ptr,  # int32 [G + 1]
    out_ptr,  # fp32 [S, N]
    x_stride_t,
    S,
    eps,
    weight_bias,
    C: tl.constexpr,
    N: tl.constexpr,
    NP: tl.constexpr,  # N rounded up to a power of two
    G: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    # One pass over x: the RMS factor is a per-row scalar, so
    #   (x * rinv * w) @ phi == rinv * ((x * w) @ phi)
    # and the sum of squares and the projection are accumulated together.
    t = tl.program_id(0) * BLOCK_T + tl.arange(0, BLOCK_T)
    mask = t < S
    grp = tl.zeros([BLOCK_T], dtype=tl.int64)
    for g in tl.static_range(1, G):
        grp += (t >= tl.load(cu_ptr + g)).to(tl.int64)
    c = tl.arange(0, BLOCK_C)
    n = tl.arange(0, NP)
    n_mask = n < N
    x_row = x_ptr + t[:, None].to(tl.int64) * x_stride_t
    w_row = w_ptr + grp[:, None] * C

    ss = tl.zeros([BLOCK_T], dtype=tl.float32)
    acc = tl.zeros([BLOCK_T, NP], dtype=tl.float32)
    for c0 in tl.range(0, C, BLOCK_C):
        x = tl.load(x_row + c0 + c[None, :], mask=mask[:, None], other=0.0).to(tl.float32)
        ss += tl.sum(x * x, axis=1)
        w = tl.load(w_row + c0 + c[None, :]) + weight_bias
        phi = tl.load(phi_ptr + (c0 + c)[:, None] * N + n[None, :], mask=n_mask[None, :], other=0.0)
        acc = tl.dot(x * w, phi, acc, input_precision="ieee")  # the default is TF32 (10-bit mantissa)
    rinv = tl.rsqrt(ss / C + eps)
    tl.store(
        out_ptr + t[:, None].to(tl.int64) * N + n[None, :],
        acc * rinv[:, None],
        mask=mask[:, None] & n_mask[None, :],
    )


@triton_op("magi2::fused_norm_project", mutates_args={})
def norm_project(
    x: torch.Tensor,
    weight: torch.Tensor,
    phi: torch.Tensor,
    cu_group_sizes: torch.Tensor,
    eps: float,
    weight_bias: float,
) -> torch.Tensor:
    """fp32 [S, N] = RMSNorm(x; per-modality weight) @ phi, without the [S, C] fp32 intermediate."""
    S, C = x.shape
    N = phi.shape[1]
    out = torch.empty(S, N, dtype=torch.float32, device=x.device)
    wrap_triton(_norm_project_kernel)[(triton.cdiv(S, _NP_BLOCK_T),)](
        x,
        weight,
        phi,
        cu_group_sizes,
        out,
        x.stride(0),
        S,
        eps,
        weight_bias,
        C=C,
        N=N,
        NP=max(16, triton.next_power_of_2(N)),
        G=cu_group_sizes.shape[0] - 1,
        BLOCK_T=_NP_BLOCK_T,
        BLOCK_C=_NP_BLOCK_C,
        num_warps=4,
    )
    return out


def norm_project_supported(x, phi) -> bool:
    return (
        x.is_cuda
        and x.dtype == torch.bfloat16
        and x.dim() == 2
        and x.stride(1) == 1
        and x.shape[1] % _NP_BLOCK_C == 0
        and phi.dtype == torch.float32
        and phi.is_contiguous()
    )


# ───────────────────────────── MoE router: top-k of the expert scores ─────────────────────────────


@triton.jit
def _topk_rows_kernel(x_ptr, idx_ptr, R, E: tl.constexpr, K: tl.constexpr, BLOCK_R: tl.constexpr):
    r = tl.program_id(0) * BLOCK_R + tl.arange(0, BLOCK_R)
    mask = r < R
    cols = tl.arange(0, E)
    x = tl.load(x_ptr + r[:, None].to(tl.int64) * E + cols[None, :], mask=mask[:, None], other=0.0)
    for j in tl.static_range(K):
        best = tl.argmax(x, axis=1, tie_break_left=True)
        tl.store(idx_ptr + r.to(tl.int64) * K + j, best.to(tl.int64), mask=mask)
        x = tl.where(cols[None, :] == best[:, None], float("-inf"), x)


@triton_op("magi2::fused_topk_rows", mutates_args={})
def topk_rows(scores: torch.Tensor, k: int) -> torch.Tensor:
    """Indices of the k largest entries along the last dimension, largest first.

    Replaces ``torch.topk(scores, k, dim=-1)[1]`` for the router (256 experts, k = 6):
    0.47 ms instead of 4-7 ms for 12 x 31,426 rows.  Among equal scores the lowest index
    wins.  The selected *set* is the same as torch.topk's also when many scores tie
    (tools/test_fused_4090.py --topk); the order inside a group of exactly equal scores
    can differ, which the router does not depend on.
    """
    E = scores.shape[-1]
    R = scores.numel() // E
    idx = torch.empty(scores.shape[:-1] + (k,), dtype=torch.int64, device=scores.device)
    wrap_triton(_topk_rows_kernel)[(triton.cdiv(R, 16),)](scores, idx, R, E=E, K=k, BLOCK_R=16, num_warps=4)
    return idx


def topk_rows_supported(scores: torch.Tensor, k: int) -> bool:
    E = scores.shape[-1]
    return (
        scores.is_cuda
        and scores.dtype == torch.float32
        and scores.is_contiguous()
        and 16 <= E <= 1024
        and E == triton.next_power_of_2(E)
        and 0 < k <= 16
    )
