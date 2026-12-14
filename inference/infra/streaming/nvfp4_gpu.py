"""GPU-side NVFP4 decode for streamed MoE experts.

Input is the raw checkpoint layout, untouched since it left the disk:

  packed        U8 [E, out, in/2]   two E2M1 codes per byte, element 2i in the high nibble
  block scales  E4M3 bytes          one per 16 weights, cuBLAS 128x4 tiles
  expert scale  F32 [E]

Output is ``value = E2M1(code) * block_scale * expert_scale`` rounded to bf16, in the
checkpoint's own [E, out, in] order.  The arithmetic and its order match
``inference.infra.checkpoint.nvfp4.dequant_experts`` so the two agree bit for bit; the
MoE kernel reads the result through strides, so the [E, in, out] transpose the model
expects costs nothing.

Block-scale addressing.  ``unblock_scales`` views one expert's scales as
``[n_rb, n_cb, 32, 4, 4]`` indexed (rb, cb, j, i, k) with row = rb*128 + i*32 + j and
col = cb*4 + k.  For the shapes in this model (out in {1280, 256}, in/16 in {16, 80})
there is no padding, so the byte for (row, col) sits at

  ((((row >> 7) * n_cb + (col >> 2)) * 32 + (row & 31)) * 4 + ((row >> 5) & 3)) * 4 + (col & 3)

which needs shifts and masks only.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

__all__ = ["nvfp4_decode_to", "check_tileable"]

_ROWS = 32
_COLS = 128  # bytes per program along in/2; in/2 is 128 (gate/up) or 640 (down)


@triton.jit
def e2m1_to_f32(code):
    """E2M1 value of a 4-bit code (int32). Magnitudes 0, .5, 1, 1.5, 2, 3, 4, 6; bit 3 is the sign."""
    m = code & 7
    # 4*|v|: subnormal codes 0,1 -> 0,2; normal codes -> (2 + mantissa) << exponent.
    x4 = tl.where(m < 2, m * 2, (2 + (m & 1)) << (m >> 1))
    mag = x4.to(tl.float32) * 0.25
    # The sign is OR-ed into the bit pattern: ``where(sign, -mag, mag)`` loses the sign of
    # -0.0 on Triton 3.5 (codes 8 and 0 must stay distinguishable to match the reference).
    return (mag.to(tl.int32, bitcast=True) | ((code & 8) << 28)).to(tl.float32, bitcast=True)


@triton.jit
def e4m3_to_f32(byte):
    """float8_e4m3fn bits (int32, 0..255) -> float32, exact. Bias 7, 3 mantissa bits."""
    exp = (byte >> 3) & 15
    man = byte & 7
    normal = (((exp + 120) << 23) | (man << 20)).to(tl.float32, bitcast=True)
    subnormal = man.to(tl.float32) * 0.001953125  # man * 2**-9
    mag = tl.where(exp == 0, subnormal, normal)
    return (mag.to(tl.int32, bitcast=True) | ((byte & 128) << 24)).to(tl.float32, bitcast=True)


@triton.jit
def tiled_scale_offset(row, col16, N_CB: tl.constexpr):
    """Byte offset of the block scale for (row, col16) inside one expert's tiled scale array."""
    tile = (row >> 7) * N_CB + (col16 >> 2)
    return ((tile * 32 + (row & 31)) * 4 + ((row >> 5) & 3)) * 4 + (col16 & 3)


@triton.jit
def _nvfp4_decode_kernel(
    w_ptr,
    s_ptr,
    s2_ptr,
    out_ptr,
    expert_base,
    stride_o_e,
    stride_o_out,
    OUT: tl.constexpr,
    IN_HALF: tl.constexpr,
    N_CB: tl.constexpr,
    ROWS: tl.constexpr,
    COLS: tl.constexpr,
):
    e_local = tl.program_id(0).to(tl.int64)
    e = e_local + expert_base
    rows = tl.program_id(1) * ROWS + tl.arange(0, ROWS)
    cols = tl.program_id(2) * COLS + tl.arange(0, COLS)

    packed = tl.load(w_ptr + e * (OUT * IN_HALF) + rows[:, None] * IN_HALF + cols[None, :]).to(tl.int32)
    soff = tiled_scale_offset(rows[:, None], (cols >> 3)[None, :], N_CB)
    scale = e4m3_to_f32(tl.load(s_ptr + e * (OUT * IN_HALF // 8) + soff).to(tl.int32))
    s2 = tl.load(s2_ptr + e)

    # (code * block_scale) * expert_scale, the reference's order; the first product is exact.
    hi = e2m1_to_f32(packed >> 4) * scale * s2
    lo = e2m1_to_f32(packed & 15) * scale * s2

    # One contiguous store of the interleaved row.  Two stride-2 stores (even / odd elements)
    # are 9x slower on an RTX 4090: 2.35 ms vs 0.25 ms per 256 experts (measured, bit-identical).
    both = tl.interleave(hi, lo).to(out_ptr.dtype.element_ty)
    out_cols = tl.program_id(2) * (COLS * 2) + tl.arange(0, COLS * 2)
    tl.store(out_ptr + e_local * stride_o_e + rows[:, None] * stride_o_out + out_cols[None, :], both)


def check_tileable(out_dim: int, in_dim: int) -> None:
    """The in-kernel tiled-scale addressing assumes the tiling needs no padding."""
    if out_dim % 128 or (in_dim // 16) % 4 or out_dim % _ROWS or (in_dim // 2) % _COLS:
        raise ValueError(
            f"NVFP4 tensor [out={out_dim}, in={in_dim}] needs padded scale tiles; "
            "the streaming decoder supports out % 128 == 0 and in % 256 == 0 only"
        )


def nvfp4_decode_to(
    out: torch.Tensor,
    packed: torch.Tensor,
    block_scales: torch.Tensor,
    scale2: torch.Tensor,
    expert_base: int,
    out_dim: int,
    in_dim: int,
) -> None:
    """Decode experts [expert_base, expert_base + out.shape[0]) into ``out`` ([n, out, in]).

    ``packed`` and ``block_scales`` are flat uint8 views of the whole layer; ``scale2`` is fp32 [E].
    """
    n = out.shape[0]
    if out.stride(2) != 1:
        raise ValueError("nvfp4_decode_to: the last dimension of `out` must be contiguous")
    _nvfp4_decode_kernel[(n, out_dim // _ROWS, (in_dim // 2) // _COLS)](
        packed,
        block_scales,
        scale2,
        out,
        expert_base,
        out.stride(0),
        out.stride(1),
        OUT=out_dim,
        IN_HALF=in_dim // 2,
        N_CB=(in_dim // 16) // 4,
        ROWS=_ROWS,
        COLS=_COLS,
        num_warps=4,
    )
