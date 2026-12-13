"""Decode the NVFP4 MoE expert format written by colinb83/MAGI-2-preview-NVFP4.

Only the MoE expert tensors are quantized; everything else keeps its bf16 key.
For every expert tensor ``<prefix>.{W_gate,W_up,W_down}`` the checkpoint stores

  <key>.weight         U8        [E, out, in/2]   two E2M1 codes per byte
                                                   (element 2i in the high nibble)
  <key>.weight_scale   F8_E4M3   [E, ...]          16-wide block scales, cuBLAS-tiled
  <key>.weight_scale_2 F32       [E]               per-expert scale
  <key>.comfy_quant    U8 JSON   {"format": "nvfp4", ...}

with  value[e, out, in] = E2M1(code) * block_scale[e, out, in // 16] * scale_2[e].

``<key>`` here is the bf16 tensor name the model expects, with the transposed
layout [E, in, out] (the source tensor was [E, in, out] and was permuted).
"""

import os

import torch

NVFP4_MANIFEST = "nvfp4_manifest.json"
EXPERT_ATTRS = ("W_gate", "W_up", "W_down")
_BLOCK = 16

# E2M1 magnitudes for the 3-bit code (sign is bit 3).
_E2M1_MAG = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def is_nvfp4_checkpoint(checkpoint_dir: str) -> bool:
    return os.path.exists(os.path.join(checkpoint_dir, NVFP4_MANIFEST))


def expert_key_base(weight_key: str) -> str:
    """'...moe_mlp.W_gate.weight' -> '...moe_mlp.W_gate'."""
    return weight_key[: -len(".weight")]


def _e2m1_lut(device: torch.device) -> torch.Tensor:
    mags = torch.tensor(_E2M1_MAG, dtype=torch.float32, device=device)
    return torch.cat([mags, -mags])  # index = code (sign bit is the top bit)


def unpack_e2m1(packed: torch.Tensor) -> torch.Tensor:
    """U8 [..., n/2] -> float32 [..., n] using the E2M1 lookup table."""
    lut = _e2m1_lut(packed.device)
    high = (packed >> 4).to(torch.long)
    low = (packed & 0x0F).to(torch.long)
    codes = torch.stack([high, low], dim=-1).flatten(-2)  # element 2i = high, 2i+1 = low
    return lut[codes]


def unblock_scales(blocked: torch.Tensor, rows: int, cols16: int) -> torch.Tensor:
    """Undo the cuBLAS 128x4 tiling of one expert's block-scale matrix.

    ``blocked`` holds a [rows, cols16] scale matrix (rows = out, cols16 = in/16)
    in the layout produced by ``to_blocked``: row-blocks of 128 and column-blocks
    of 4, each 128x4 tile stored as [32, 4, 4] (row-in-32, row-group, col-in-4).
    Returns float32 [rows, cols16].
    """
    n_rb = -(-rows // 128)
    n_cb = -(-cols16 // 4)
    tiles = blocked.reshape(n_rb, n_cb, 32, 4, 4)  # (rb, cb, j, i, k)
    full = tiles.permute(0, 3, 2, 1, 4).reshape(n_rb * 128, n_cb * 4)  # row = rb*128 + i*32 + j
    return full[:rows, :cols16].to(torch.float32)


@torch.no_grad()
def dequant_experts(
    packed: torch.Tensor,
    blocked_scales: torch.Tensor,
    scale_2: torch.Tensor,
    out_dim: int,
    in_dim: int,
    out_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Dequantize a stack of experts to [E, in, out] (the model's layout).

    packed:         U8  [E, out, in/2]
    blocked_scales: F8_E4M3 (any shape holding E * tiled(out, in/16) bytes)
    scale_2:        F32 [E]
    """
    num_experts = packed.shape[0]
    cols16 = in_dim // _BLOCK
    per_expert = blocked_scales.reshape(num_experts, -1)
    # MAGI2_NVFP4_SCALE_LAYOUT=raw reads the scales in logical [out, in/16] order instead of
    # the cuBLAS tiled order; only for A/B-testing the layout if the tiled decode looks wrong.
    raw_layout = os.environ.get("MAGI2_NVFP4_SCALE_LAYOUT", "tiled").strip().lower() == "raw"
    outs = []
    for e in range(num_experts):
        codes = unpack_e2m1(packed[e])  # [out, in]
        if raw_layout:
            scale = per_expert[e].to(torch.float32).reshape(out_dim, cols16)
        else:
            scale = unblock_scales(per_expert[e].to(torch.float32), out_dim, cols16)  # [out, in/16]
        scale = scale.repeat_interleave(_BLOCK, dim=1)  # [out, in]
        value = codes * scale * scale_2[e].to(torch.float32)
        outs.append(value.t().to(out_dtype))  # [in, out]
    return torch.stack(outs, dim=0)


def read_expert_slice(handle, base: str, start: int, rows: int, shard_rows: int, device):
    """Read expert rows [start, start+rows) of one tensor for one EP rank.

    ``rows`` (> 0) is the number of real experts this rank owns; if it is
    smaller than ``shard_rows`` the tail is zero-filled (zero codes and a zero
    per-expert scale dequantize to exact zeros, as the fork's padding expects).
    Returns (packed, blocked_scales, scale_2) on ``device``.
    """
    packed = handle.get_slice(f"{base}.weight")[start : start + rows]
    scales = handle.get_slice(f"{base}.weight_scale")[start : start + rows]
    scale2 = handle.get_slice(f"{base}.weight_scale_2")[start : start + rows]
    pad = shard_rows - rows
    if pad > 0:
        packed = torch.cat([packed, torch.zeros((pad, *packed.shape[1:]), dtype=packed.dtype)])
        scales = torch.cat([scales, torch.zeros((pad, *scales.shape[1:]), dtype=scales.dtype)])
        scale2 = torch.cat([scale2, torch.zeros((pad,), dtype=scale2.dtype)])
    return packed.to(device), scales.to(device), scale2.to(device)
