"""Multi-head MoE forward for streamed NVFP4 experts (single-GPU path).

Two interchangeable back ends compute exactly the layer the stock kernel computes
(gather -> gate/up GEMM -> SwiGLU7 -> down GEMM -> prob-weighted scatter):

``chunk``  Decode ``chunk_heads`` heads of experts from NVFP4 to bf16 once, into a
           reused scratch buffer, then run the bf16 tensor-core kernel on that range
           of experts.  The whole layer is never expanded: with one head per chunk
           the scratch is 0.5 GB instead of 6 GB.  The decoded values are bit-identical
           to ``dequant_experts``, so this is the stock kernel on the stock numbers.

``cuda``   Same as ``chunk`` with a hand-written CUDA kernel in place of the Triton one:
           128-token tiles, activations and weight slices staged in shared memory
           (inference/flash_mh_moe/cuda/mh_moe_chunk_fwd.cu).  Per-(token, expert) outputs are
           bit-identical to ``chunk``.
``cuda_nvfp4``  The same CUDA kernel decoding NVFP4 into its shared-memory staging buffers
           itself: no decode pass and no bf16 scratch.  Bit-identical to ``cuda`` and, before
           aggregation, to ``chunk``; the fastest of the four.
``fused``  One kernel reads the packed bytes and block scales directly, decodes them
           in registers and feeds the tensor cores; no bf16 weight tensor exists at
           all.  Each byte holds the weights for an even and an odd input element, so
           the kernel splits the *activations* by parity instead of interleaving the
           weights:  x @ W = x_even @ W_hi + x_odd @ W_lo.  ``code * block_scale`` has
           at most 5 significant bits and is exact in bf16; the per-expert scale is
           applied to the fp32 accumulator, so no rounding of the weights happens.

On sm_89 the tensor cores take fp16 / bf16 / tf32 / int8 operands.  There is no FP8
MMA below sm_100, so both back ends multiply in bf16 with fp32 accumulation; FP8 would
only be an extra, lossy storage step here.
"""

from __future__ import annotations

import math
import os

import torch
import triton
import triton.language as tl

from inference.flash_mh_moe.triton.mh_moe_fwd import (
    _binary_search_expert_id,
    _scatter_back,
    _swiglu7_fwd,
)
from inference.infra.streaming.nvfp4_gpu import (
    e2m1_to_f32,
    e4m3_to_f32,
    check_tileable,
    nvfp4_decode_to,
    tiled_scale_offset,
)

__all__ = ["mh_moe_stream_fwd", "MoEScratch", "select_stream_block_config"]


# ═══════════════════════════════════════════════════════════════════════════
#  bf16 kernel over a contiguous range of experts (chunk back end)
# ═══════════════════════════════════════════════════════════════════════════


@triton.jit
def _mh_moe_chunk_fwd_kernel(
    x_ptr,
    wg_ptr,
    wu_ptr,
    wd_ptr,
    y_ptr,
    gather_ids_ptr,
    probs_ptr,
    expert_offsets_ptr,  # offsets[lo : hi + 1], absolute positions into gather_ids / probs
    cu_expert_tile_counts_ptr,  # cumulative tile counts of this range, starting at 0
    expert_base,  # lo: global id of the first expert in the range
    stride_x_s,
    stride_x_h,
    stride_x_dh,
    stride_wg_ne,
    stride_wg_dh,
    stride_wg_de,
    stride_wu_ne,
    stride_wu_dh,
    stride_wu_de,
    stride_wd_ne,
    stride_wd_de,
    stride_wd_dh,
    stride_y_s,
    stride_y_h,
    stride_y_dh,
    D_HEAD: tl.constexpr,
    D_EXPERT: tl.constexpr,
    LOG2_EXPERTS_PER_HEAD: tl.constexpr,
    NUM_EXPERTS: tl.constexpr,
    LOG2_NUM_EXPERTS: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_DH: tl.constexpr,
    BLOCK_DE: tl.constexpr,
    DETERMINISTIC: tl.constexpr = False,
):
    tile_id = tl.program_id(0)
    total_tiles = tl.load(cu_expert_tile_counts_ptr + NUM_EXPERTS)
    if tile_id >= total_tiles:
        return

    expert_id = _binary_search_expert_id(cu_expert_tile_counts_ptr, tile_id, NUM_EXPERTS, LOG2_NUM_EXPERTS)
    expert_id_i64 = expert_id.to(tl.int64)
    head_id = (expert_id + expert_base) >> LOG2_EXPERTS_PER_HEAD

    tile_in_expert = tile_id - tl.load(cu_expert_tile_counts_ptr + expert_id)
    token_start = tl.load(expert_offsets_ptr + expert_id) + tile_in_expert * BLOCK_T
    expert_end = tl.load(expert_offsets_ptr + expert_id + 1)
    n = tl.minimum(token_start + BLOCK_T, expert_end) - token_start

    block_dh_offs = tl.arange(0, BLOCK_DH)
    block_de_offs = tl.arange(0, BLOCK_DE)
    block_t_offs = tl.arange(0, BLOCK_T)
    dh_offs = tl.arange(0, D_HEAD)

    block_token_offs = token_start + block_t_offs
    block_token_mask = block_t_offs < n

    gather_ids = tl.load(gather_ids_ptr + block_token_offs, mask=block_token_mask, other=0)
    probs = tl.load(probs_ptr + block_token_offs, mask=block_token_mask, other=0.0)
    x_offs = gather_ids.to(tl.int64) * stride_x_s + head_id * stride_x_h

    y_acc = tl.zeros([BLOCK_T, D_HEAD], dtype=tl.float32)
    for dexpert_start in tl.range(0, D_EXPERT, BLOCK_DE):
        dexpert_block_offs = dexpert_start + block_de_offs

        gate_acc = tl.zeros([BLOCK_T, BLOCK_DE], dtype=tl.float32)
        up_acc = tl.zeros([BLOCK_T, BLOCK_DE], dtype=tl.float32)
        for dhead_start in tl.static_range(0, D_HEAD, BLOCK_DH):
            dhead_block_offs = dhead_start + block_dh_offs
            x_block = tl.load(
                x_ptr + x_offs[:, None] + dhead_block_offs[None, :] * stride_x_dh,
                mask=block_token_mask[:, None],
                other=0.0,
            )
            w_gate = tl.load(
                wg_ptr
                + expert_id_i64 * stride_wg_ne
                + dhead_block_offs[:, None] * stride_wg_dh
                + dexpert_block_offs[None, :] * stride_wg_de
            )
            w_up = tl.load(
                wu_ptr
                + expert_id_i64 * stride_wu_ne
                + dhead_block_offs[:, None] * stride_wu_dh
                + dexpert_block_offs[None, :] * stride_wu_de
            )
            gate_acc += tl.dot(x_block, w_gate)
            up_acc += tl.dot(x_block, w_up)

        hidden = _swiglu7_fwd(gate_acc, up_acc, wd_ptr.dtype.element_ty)
        w_down = tl.load(
            wd_ptr
            + expert_id_i64 * stride_wd_ne
            + dexpert_block_offs[:, None] * stride_wd_de
            + dh_offs[None, :] * stride_wd_dh
        )
        y_acc += tl.dot(hidden, w_down)

    y_acc = y_acc * probs[:, None]

    if DETERMINISTIC:
        y_ptrs = y_ptr + block_token_offs[:, None].to(tl.int64) * stride_y_s + dh_offs[None, :] * stride_y_dh
        tl.store(y_ptrs, y_acc.to(y_ptr.dtype.element_ty), mask=block_token_mask[:, None])
    else:
        y_offs = gather_ids.to(tl.int64) * stride_y_s + head_id * stride_y_h
        y_ptrs = y_ptr + y_offs[:, None] + dh_offs[None, :] * stride_y_dh
        tl.atomic_add(y_ptrs, y_acc.to(y_ptr.dtype.element_ty), mask=block_token_mask[:, None])


# ═══════════════════════════════════════════════════════════════════════════
#  Fully fused kernel: NVFP4 bytes in, MoE output out
# ═══════════════════════════════════════════════════════════════════════════


@triton.jit
def _mh_moe_nvfp4_fwd_kernel(
    x_ptr,
    wg_ptr,  # U8 [E, D_EXPERT, D_HEAD/2]
    wu_ptr,  # U8 [E, D_EXPERT, D_HEAD/2]
    wd_ptr,  # U8 [E, D_HEAD, D_EXPERT/2]
    sg_ptr,  # E4M3 bytes, tiled, [E, D_EXPERT * D_HEAD/16]
    su_ptr,
    sd_ptr,  # E4M3 bytes, tiled, [E, D_HEAD * D_EXPERT/16]
    s2g_ptr,  # F32 [E]
    s2u_ptr,
    s2d_ptr,
    y_ptr,
    gather_ids_ptr,
    probs_ptr,
    expert_offsets_ptr,
    cu_expert_tile_counts_ptr,
    stride_x_s,
    stride_x_h,
    stride_x_dh,
    stride_y_s,
    stride_y_h,
    stride_y_dh,
    D_HEAD: tl.constexpr,
    D_EXPERT: tl.constexpr,
    LOG2_EXPERTS_PER_HEAD: tl.constexpr,
    NUM_EXPERTS: tl.constexpr,
    LOG2_NUM_EXPERTS: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_IH: tl.constexpr,  # packed bytes per step along the head dim (covers 2*BLOCK_IH inputs)
    BLOCK_JE: tl.constexpr,  # packed bytes per step along the expert dim (covers 2*BLOCK_JE units)
    DETERMINISTIC: tl.constexpr = False,
):
    tile_id = tl.program_id(0)
    total_tiles = tl.load(cu_expert_tile_counts_ptr + NUM_EXPERTS)
    if tile_id >= total_tiles:
        return

    expert_id = _binary_search_expert_id(cu_expert_tile_counts_ptr, tile_id, NUM_EXPERTS, LOG2_NUM_EXPERTS)
    e = expert_id.to(tl.int64)
    head_id = expert_id >> LOG2_EXPERTS_PER_HEAD

    tile_in_expert = tile_id - tl.load(cu_expert_tile_counts_ptr + expert_id)
    token_start = tl.load(expert_offsets_ptr + expert_id) + tile_in_expert * BLOCK_T
    expert_end = tl.load(expert_offsets_ptr + expert_id + 1)
    n = tl.minimum(token_start + BLOCK_T, expert_end) - token_start

    block_t_offs = tl.arange(0, BLOCK_T)
    dh_offs = tl.arange(0, D_HEAD)
    ih_offs = tl.arange(0, BLOCK_IH)
    je_offs = tl.arange(0, BLOCK_JE)

    block_token_offs = token_start + block_t_offs
    block_token_mask = block_t_offs < n
    gather_ids = tl.load(gather_ids_ptr + block_token_offs, mask=block_token_mask, other=0)
    probs = tl.load(probs_ptr + block_token_offs, mask=block_token_mask, other=0.0)
    x_offs = gather_ids.to(tl.int64) * stride_x_s + head_id * stride_x_h

    s2g = tl.load(s2g_ptr + e)
    s2u = tl.load(s2u_ptr + e)
    s2d = tl.load(s2d_ptr + e)

    DH2: tl.constexpr = D_HEAD // 2
    DE2: tl.constexpr = D_EXPERT // 2
    wg_base = wg_ptr + e * (D_EXPERT * DH2)
    wu_base = wu_ptr + e * (D_EXPERT * DH2)
    wd_base = wd_ptr + e * (D_HEAD * DE2)
    sg_base = sg_ptr + e * (D_EXPERT * D_HEAD // 16)
    su_base = su_ptr + e * (D_EXPERT * D_HEAD // 16)
    sd_base = sd_ptr + e * (D_HEAD * D_EXPERT // 16)
    N_CB_UP: tl.constexpr = D_HEAD // 64  # scale column tiles of W_gate / W_up (in = D_HEAD)
    N_CB_DOWN: tl.constexpr = D_EXPERT // 64  # scale column tiles of W_down (in = D_EXPERT)

    y_acc = tl.zeros([BLOCK_T, D_HEAD], dtype=tl.float32)
    for je_start in tl.range(0, DE2, BLOCK_JE):
        je = je_start + je_offs  # byte index along W_down's input; units 2*je and 2*je + 1
        # W_down bytes for these units, arranged [unit-pair, d_head] so each nibble plane is K x N.
        wd_bytes = tl.load(wd_base + dh_offs[None, :] * DE2 + je[:, None]).to(tl.int32)
        wd_scale = e4m3_to_f32(
            tl.load(sd_base + tiled_scale_offset(dh_offs[None, :], (je >> 3)[:, None], N_CB_DOWN)).to(tl.int32)
        )
        for parity in tl.static_range(2):
            units = je * 2 + parity  # rows of W_gate / W_up
            gate_acc = tl.zeros([BLOCK_T, BLOCK_JE], dtype=tl.float32)
            up_acc = tl.zeros([BLOCK_T, BLOCK_JE], dtype=tl.float32)
            for ih_start in tl.static_range(0, DH2, BLOCK_IH):
                ih = ih_start + ih_offs  # byte index along the head dim; inputs 2*ih and 2*ih + 1
                x_even = tl.load(
                    x_ptr + x_offs[:, None] + (ih * 2)[None, :] * stride_x_dh,
                    mask=block_token_mask[:, None],
                    other=0.0,
                )
                x_odd = tl.load(
                    x_ptr + x_offs[:, None] + (ih * 2 + 1)[None, :] * stride_x_dh,
                    mask=block_token_mask[:, None],
                    other=0.0,
                )
                soff = tiled_scale_offset(units[None, :], (ih >> 3)[:, None], N_CB_UP)
                g_bytes = tl.load(wg_base + units[None, :] * DH2 + ih[:, None]).to(tl.int32)
                g_scale = e4m3_to_f32(tl.load(sg_base + soff).to(tl.int32))
                gate_acc += tl.dot(x_even, (e2m1_to_f32(g_bytes >> 4) * g_scale).to(x_ptr.dtype.element_ty))
                gate_acc += tl.dot(x_odd, (e2m1_to_f32(g_bytes & 15) * g_scale).to(x_ptr.dtype.element_ty))
                u_bytes = tl.load(wu_base + units[None, :] * DH2 + ih[:, None]).to(tl.int32)
                u_scale = e4m3_to_f32(tl.load(su_base + soff).to(tl.int32))
                up_acc += tl.dot(x_even, (e2m1_to_f32(u_bytes >> 4) * u_scale).to(x_ptr.dtype.element_ty))
                up_acc += tl.dot(x_odd, (e2m1_to_f32(u_bytes & 15) * u_scale).to(x_ptr.dtype.element_ty))

            hidden = _swiglu7_fwd(gate_acc * s2g, up_acc * s2u, x_ptr.dtype.element_ty)
            if parity == 0:
                nibble = wd_bytes >> 4
            else:
                nibble = wd_bytes & 15
            y_acc += tl.dot(hidden, (e2m1_to_f32(nibble) * wd_scale).to(x_ptr.dtype.element_ty))

    y_acc = y_acc * (probs * s2d)[:, None]

    if DETERMINISTIC:
        y_ptrs = y_ptr + block_token_offs[:, None].to(tl.int64) * stride_y_s + dh_offs[None, :] * stride_y_dh
        tl.store(y_ptrs, y_acc.to(y_ptr.dtype.element_ty), mask=block_token_mask[:, None])
    else:
        y_offs = gather_ids.to(tl.int64) * stride_y_s + head_id * stride_y_h
        y_ptrs = y_ptr + y_offs[:, None] + dh_offs[None, :] * stride_y_dh
        tl.atomic_add(y_ptrs, y_acc.to(y_ptr.dtype.element_ty), mask=block_token_mask[:, None])


# ═══════════════════════════════════════════════════════════════════════════
#  Host side
# ═══════════════════════════════════════════════════════════════════════════

# (BLOCK_T, BLOCK_DH, BLOCK_DE, NUM_STAGES, NUM_WARPS) for the chunk kernel on sm_89.
# Chosen by tools/bench_moe_4090.py on an RTX 4090; override with MAGI2_MOE_BLOCK_CONFIG.
_SM89_CHUNK_CONFIG = (64, 64, 32, 2, 4)
# (BLOCK_T, BLOCK_IH, BLOCK_JE, NUM_STAGES, NUM_WARPS) for the fused kernel;
# override with MAGI2_MOE_FUSED_BLOCK_CONFIG.
_SM89_FUSED_CONFIG = (64, 32, 16, 1, 4)


def select_stream_block_config(backend: str) -> tuple[int, int, int, int, int]:
    env = "MAGI2_MOE_FUSED_BLOCK_CONFIG" if backend == "fused" else "MAGI2_MOE_BLOCK_CONFIG"
    override = os.environ.get(env)
    if override:
        return tuple(int(v) for v in override.split(","))  # type: ignore[return-value]
    return _SM89_FUSED_CONFIG if backend == "fused" else _SM89_CHUNK_CONFIG


class MoEScratch:
    """Reused bf16 decode buffers for the chunk back end (one chunk of heads at a time)."""

    def __init__(self) -> None:
        self._bufs: dict[tuple, torch.Tensor] = {}

    def get(self, name: str, shape: tuple[int, ...], device: torch.device) -> torch.Tensor:
        key = (name, shape, str(device))
        buf = self._bufs.get(key)
        if buf is None:
            # Drop buffers of other shapes first so a config change cannot double the footprint.
            for k in [k for k in self._bufs if k[0] == name]:
                del self._bufs[k]
            buf = torch.empty(shape, dtype=torch.bfloat16, device=device)
            self._bufs[key] = buf
        return buf

    def nbytes(self) -> int:
        return sum(b.numel() * 2 for b in self._bufs.values())

    def clear(self) -> None:
        self._bufs.clear()


_TILE_TABLES: dict = {}


def _tile_table(num_heads: int, experts_per_head: int, device) -> torch.Tensor:
    """Cumulative tile counts per head, read by the CUDA kernels through a raw pointer.

    The kernels are launched asynchronously from ctypes, so nothing ties the lifetime of a
    tensor to them: a table that went out of scope when the launching function returned
    could be handed to someone else by the allocator before the kernels had read it.  This
    buffer is never freed; the next call overwrites it on the same stream, i.e. after them.
    """
    key = (num_heads, experts_per_head, str(device))
    table = _TILE_TABLES.get(key)
    if table is None:
        table = torch.zeros(num_heads, experts_per_head + 1, dtype=torch.int32, device=device)
        _TILE_TABLES[key] = table
    return table


def _cuda_chunk_fwd(x, gather_ids, probs, expert_offsets, views, scratch, y, deterministic, on_last_launch) -> None:
    """``cuda`` back end: decode one head at a time like ``chunk``, then the hand-written kernel
    (inference/flash_mh_moe/cuda/mh_moe_chunk_fwd.cu) instead of the Triton one."""
    from inference.flash_mh_moe.cuda import load_moe_kernel

    lib = load_moe_kernel()
    T = gather_ids.size(0)
    _, num_heads, d_head = x.shape
    num_experts = expert_offsets.size(0) - 1
    experts_per_head = num_experts // num_heads
    _, d_expert, _ = views.dims["W_gate"]
    if (d_head, d_expert) != (lib.mh_moe_chunk_fwd_dims(0), lib.mh_moe_chunk_fwd_dims(1)):
        raise ValueError(f"the CUDA MoE kernel is built for other dimensions than ({d_head}, {d_expert})")
    if not _cuda_kernel_layout_ok(x, y, gather_ids, probs, expert_offsets):
        raise ValueError("the CUDA MoE kernel got tensors of an unexpected dtype or layout")
    tile = lib.mh_moe_chunk_fwd_tile()
    wg = scratch.get("W_gate", (experts_per_head, d_expert, d_head), x.device)
    wu = scratch.get("W_up", (experts_per_head, d_expert, d_head), x.device)
    wd = scratch.get("W_down", (experts_per_head, d_head, d_expert), x.device)
    tile_counts = (expert_offsets.diff() + tile - 1) // tile
    cu_all = _tile_table(num_heads, experts_per_head, x.device)
    cu_all[:, 1:] = torch.cumsum(tile_counts.view(num_heads, experts_per_head), dim=1, dtype=torch.int32)
    grid = (T // num_heads + tile - 1) // tile + experts_per_head  # upper bound; surplus blocks return at once
    stream = torch.cuda.current_stream(x.device).cuda_stream
    for h in range(num_heads):
        lo = h * experts_per_head
        for attr, buf in (("W_gate", wg), ("W_up", wu), ("W_down", wd)):
            _, out_dim, in_dim = views.dims[attr]
            nvfp4_decode_to(buf, views.packed[attr], views.scales[attr], views.scale2[attr], lo, out_dim, in_dim)
        if h == num_heads - 1 and on_last_launch is not None:
            on_last_launch()  # the kernel below reads only the scratch, not the streamed slot
        rc = lib.mh_moe_chunk_fwd_launch(
            x.data_ptr(), wg.data_ptr(), wu.data_ptr(), wd.data_ptr(), y.data_ptr(),
            gather_ids.data_ptr(), probs.data_ptr(), expert_offsets.data_ptr() + 8 * lo, cu_all[h].data_ptr(),
            x.stride(0), x.stride(1), y.stride(0), y.stride(1),
            lo, _log2(experts_per_head), experts_per_head, int(deterministic), grid, stream,
        )
        if rc != 0:
            raise RuntimeError(f"mh_moe_chunk_fwd_launch failed with CUDA error {rc}")


def _cuda_kernel_layout_ok(x, y, gather_ids, probs, expert_offsets) -> bool:
    return bool(
        x.dtype == torch.bfloat16 and x.stride(2) == 1 and y.dtype == torch.bfloat16 and y.stride(2) == 1
        and x.stride(0) % 8 == 0 and x.stride(1) % 8 == 0 and x.data_ptr() % 16 == 0  # 16-byte cp.async
        and y.stride(0) % 2 == 0 and y.stride(1) % 2 == 0 and y.data_ptr() % 4 == 0  # 32-bit compare-and-swap
        and gather_ids.dtype == torch.int32 and gather_ids.is_contiguous()
        and probs.dtype == torch.float32 and probs.is_contiguous()
        and expert_offsets.dtype == torch.int64 and expert_offsets.is_contiguous()
    )


def cuda_nvfp4_supported(views) -> bool:
    """The NVFP4-reading kernel loads packed bytes four at a time: the views must be 4-byte aligned."""
    return all(views.packed[a].data_ptr() % 4 == 0 and views.packed[a].dtype == torch.uint8 for a in views.packed)


def _cuda_nvfp4_fwd(x, gather_ids, probs, expert_offsets, views, y, deterministic, on_last_launch) -> None:
    """``cuda_nvfp4`` back end: the hand-written kernel decoding NVFP4 into shared memory itself."""
    from inference.flash_mh_moe.cuda import load_moe_kernel

    lib = load_moe_kernel()
    T = gather_ids.size(0)
    _, num_heads, d_head = x.shape
    num_experts = expert_offsets.size(0) - 1
    experts_per_head = num_experts // num_heads
    _, d_expert, _ = views.dims["W_gate"]
    if (d_head, d_expert) != (lib.mh_moe_chunk_fwd_dims(0), lib.mh_moe_chunk_fwd_dims(1)):
        raise ValueError(f"the CUDA MoE kernel is built for other dimensions than ({d_head}, {d_expert})")
    if not _cuda_kernel_layout_ok(x, y, gather_ids, probs, expert_offsets) or not cuda_nvfp4_supported(views):
        raise ValueError("the CUDA MoE kernel got tensors of an unexpected dtype, layout or alignment")
    for attr in ("W_gate", "W_up", "W_down"):
        _, out_dim, in_dim = views.dims[attr]
        check_tileable(out_dim, in_dim)
    tile = lib.mh_moe_chunk_fwd_tile()
    tile_counts = (expert_offsets.diff() + tile - 1) // tile
    cu_all = _tile_table(num_heads, experts_per_head, x.device)
    cu_all[:, 1:] = torch.cumsum(tile_counts.view(num_heads, experts_per_head), dim=1, dtype=torch.int32)
    grid = (T // num_heads + tile - 1) // tile + experts_per_head
    stream = torch.cuda.current_stream(x.device).cuda_stream
    pk, sc, s2 = views.packed, views.scales, views.scale2
    for h in range(num_heads):  # one launch per head keeps that head's outputs in the L2 cache
        lo = h * experts_per_head
        rc = lib.mh_moe_nvfp4_fwd_launch(
            x.data_ptr(), pk["W_gate"].data_ptr(), pk["W_up"].data_ptr(), pk["W_down"].data_ptr(),
            sc["W_gate"].data_ptr(), sc["W_up"].data_ptr(), sc["W_down"].data_ptr(),
            s2["W_gate"].data_ptr(), s2["W_up"].data_ptr(), s2["W_down"].data_ptr(), y.data_ptr(),
            gather_ids.data_ptr(), probs.data_ptr(), expert_offsets.data_ptr() + 8 * lo, cu_all[h].data_ptr(),
            x.stride(0), x.stride(1), y.stride(0), y.stride(1),
            lo, _log2(experts_per_head), experts_per_head, int(deterministic), grid, stream,
        )
        if rc != 0:
            raise RuntimeError(f"mh_moe_nvfp4_fwd_launch failed with CUDA error {rc}")
    if on_last_launch is not None:
        on_last_launch()  # every kernel that reads the streamed slot has been enqueued


def _log2(v: int) -> int:
    lg = int(math.log2(v))
    if 1 << lg != v:
        raise ValueError(f"{v} must be a power of two")
    return lg


def mh_moe_stream_fwd(
    x: torch.Tensor,
    gather_ids: torch.Tensor,
    probs: torch.Tensor,
    expert_offsets: torch.Tensor,
    views,  # LayerViews
    scratch: MoEScratch,
    backend: str = "chunk",
    chunk_heads: int = 1,
    deterministic: bool = False,
    on_last_launch=None,
) -> torch.Tensor:
    """MoE forward from streamed NVFP4 weights. Same contract as ``mh_moe_fwd_func``.

    Args:
        x: (S, H, d_head) bf16
        gather_ids / probs / expert_offsets: output of ``flash_mh_moe_global_sort``
        views: the layer's NVFP4 data on the GPU
        on_last_launch: called once the last kernel that reads ``views`` has been enqueued
    """
    T = gather_ids.size(0)
    S, num_heads, d_head = x.shape
    if T == 0:
        if on_last_launch is not None:
            on_last_launch()
        return torch.zeros_like(x)

    num_experts = expert_offsets.size(0) - 1
    experts_per_head = num_experts // num_heads
    _, d_expert, _ = views.dims["W_gate"]
    if deterministic:
        y = torch.empty(T, 1, d_head, device=x.device, dtype=x.dtype)
    else:
        y = torch.zeros_like(x)

    if backend == "fused":
        BLOCK_T, BLOCK_IH, BLOCK_JE, NUM_STAGES, NUM_WARPS = select_stream_block_config("fused")
        tile_counts = (expert_offsets.diff() + BLOCK_T - 1) // BLOCK_T
        cu = torch.zeros(num_experts + 1, dtype=torch.int32, device=x.device)
        cu[1:] = torch.cumsum(tile_counts, dim=0, dtype=torch.int32)
        grid = (T + BLOCK_T - 1) // BLOCK_T + num_experts
        _mh_moe_nvfp4_fwd_kernel[(grid,)](
            x,
            views.packed["W_gate"],
            views.packed["W_up"],
            views.packed["W_down"],
            views.scales["W_gate"],
            views.scales["W_up"],
            views.scales["W_down"],
            views.scale2["W_gate"],
            views.scale2["W_up"],
            views.scale2["W_down"],
            y,
            gather_ids,
            probs,
            expert_offsets,
            cu,
            x.stride(0),
            x.stride(1),
            x.stride(2),
            y.stride(0),
            y.stride(1),
            y.stride(2),
            D_HEAD=d_head,
            D_EXPERT=d_expert,
            LOG2_EXPERTS_PER_HEAD=_log2(experts_per_head),
            NUM_EXPERTS=num_experts,
            LOG2_NUM_EXPERTS=max(1, math.ceil(math.log2(num_experts + 1))),
            BLOCK_T=BLOCK_T,
            BLOCK_IH=BLOCK_IH,
            BLOCK_JE=BLOCK_JE,
            DETERMINISTIC=deterministic,
            num_stages=NUM_STAGES,
            num_warps=NUM_WARPS,
        )
        if on_last_launch is not None:
            on_last_launch()
    elif backend == "chunk":
        BLOCK_T, BLOCK_DH, BLOCK_DE, NUM_STAGES, NUM_WARPS = select_stream_block_config("chunk")
        chunk_heads = max(1, min(chunk_heads, num_heads))
        chunk_e = chunk_heads * experts_per_head
        # Natural NVFP4 order [E, out, in]; the kernel reads [E, in, out] through strides.
        wg = scratch.get("W_gate", (chunk_e, d_expert, d_head), x.device)
        wu = scratch.get("W_up", (chunk_e, d_expert, d_head), x.device)
        wd = scratch.get("W_down", (chunk_e, d_head, d_expert), x.device)
        tile_counts = (expert_offsets.diff() + BLOCK_T - 1) // BLOCK_T
        tokens_per_head = T // num_heads  # every token routes to exactly top_k experts in each head
        for h0 in range(0, num_heads, chunk_heads):
            h1 = min(h0 + chunk_heads, num_heads)
            lo, hi = h0 * experts_per_head, h1 * experts_per_head
            n_e = hi - lo
            for attr, buf in (("W_gate", wg), ("W_up", wu), ("W_down", wd)):
                _, out_dim, in_dim = views.dims[attr]
                nvfp4_decode_to(buf[:n_e], views.packed[attr], views.scales[attr], views.scale2[attr], lo, out_dim, in_dim)
            if h1 == num_heads and on_last_launch is not None:
                on_last_launch()  # the kernel below reads only the scratch, not the streamed slot
                on_last_launch = None
            cu = torch.zeros(n_e + 1, dtype=torch.int32, device=x.device)
            cu[1:] = torch.cumsum(tile_counts[lo:hi], dim=0, dtype=torch.int32)
            grid = ((h1 - h0) * tokens_per_head + BLOCK_T - 1) // BLOCK_T + n_e
            _mh_moe_chunk_fwd_kernel[(grid,)](
                x,
                wg,
                wu,
                wd,
                y,
                gather_ids,
                probs,
                expert_offsets[lo : hi + 1],
                cu,
                lo,
                x.stride(0),
                x.stride(1),
                x.stride(2),
                wg.stride(0),
                wg.stride(2),  # step along d_head (the "in" dim) in [E, out, in]
                wg.stride(1),  # step along d_expert
                wu.stride(0),
                wu.stride(2),
                wu.stride(1),
                wd.stride(0),
                wd.stride(2),  # step along d_expert (the "in" dim of W_down)
                wd.stride(1),  # step along d_head
                y.stride(0),
                y.stride(1),
                y.stride(2),
                D_HEAD=d_head,
                D_EXPERT=d_expert,
                LOG2_EXPERTS_PER_HEAD=_log2(experts_per_head),
                NUM_EXPERTS=n_e,
                LOG2_NUM_EXPERTS=max(1, math.ceil(math.log2(n_e + 1))),
                BLOCK_T=BLOCK_T,
                BLOCK_DH=BLOCK_DH,
                BLOCK_DE=BLOCK_DE,
                DETERMINISTIC=deterministic,
                num_stages=NUM_STAGES,
                num_warps=NUM_WARPS,
            )
    elif backend == "cuda":
        _cuda_chunk_fwd(x, gather_ids, probs, expert_offsets, views, scratch, y, deterministic, on_last_launch)
    elif backend == "cuda_nvfp4":
        if cuda_nvfp4_supported(views):
            _cuda_nvfp4_fwd(x, gather_ids, probs, expert_offsets, views, y, deterministic, on_last_launch)
        else:  # packed bytes not 4-byte aligned in this slot: decode to scratch instead
            _cuda_chunk_fwd(x, gather_ids, probs, expert_offsets, views, scratch, y, deterministic, on_last_launch)
    else:
        raise ValueError(f"unknown MoE stream backend {backend!r}")

    if deterministic:
        y = _scatter_back(
            y_sorted=y.view(T, d_head),
            ref_y=x,
            gather_ids=gather_ids,
            expert_offsets=expert_offsets,
            num_flatten_experts=num_experts,
            num_heads=num_heads,
        )
    return y
