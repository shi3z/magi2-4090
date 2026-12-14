"""SageAttention behind the attention sink (MAGI2_ATTN_SAGE=fp16|fp8).  Approximate; off by default.

SageAttention (https://github.com/thu-ml/SageAttention) quantises Q and K to INT8 for
Q.K^T and computes P.V in fp16 ("fp16") or FP8 ("fp8", sm_89 and newer).  Unlike everything
else in the single-GPU path this is not a rounding-level change: on synthetic q/k/v at the
640x384 token count it differs from FlashAttention-2 by 8e-3 (fp16) and 2.8e-2 (fp8).
It is here so that the trade can be measured, not because it is free.

The attention sink needs no kernel support.  MAGI-2's "sh" sink is a per-head logit that
takes part in the softmax and contributes no value, so it is applied afterwards from the
log-sum-exp the kernel returns -- the same correction magi_attention applies after
FlashAttention:  out *= exp(lse - logaddexp(lse, lse_sink)).

Variable-length batches are handled one sequence at a time (sequential CFG has exactly one).
"""

from __future__ import annotations

from typing import Optional

import torch

__all__ = ["sage_attn_with_sink"]


def sage_attn_with_sink(
    q: torch.Tensor,  # bf16 [S, H, D]
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens: Optional[torch.Tensor],
    sink: Optional[torch.Tensor],
    mode: str,
) -> torch.Tensor:
    from magi_attention.functional.utils import correct_attn_out_lse_with_sink
    from sageattention import sageattn_qk_int8_pv_fp8_cuda, sageattn_qk_int8_pv_fp16_cuda

    if mode == "fp8":
        fn, accum = sageattn_qk_int8_pv_fp8_cuda, "fp32+fp16"
    elif mode == "fp16":
        fn, accum = sageattn_qk_int8_pv_fp16_cuda, "fp32"
    else:
        raise ValueError(f"MAGI2_ATTN_SAGE must be fp16 or fp8, got {mode!r}")
    bounds = [0, q.shape[0]] if cu_seqlens is None else cu_seqlens.tolist()
    outs = []
    for s, e in zip(bounds[:-1], bounds[1:]):
        o, lse = fn(
            q[s:e].unsqueeze(0).contiguous(),
            k[s:e].unsqueeze(0).contiguous(),
            v[s:e].unsqueeze(0).contiguous(),
            tensor_layout="NHD",
            is_causal=False,
            return_lse=True,
            pv_accum_dtype=accum,
        )
        o = o.squeeze(0)
        if sink is not None:
            lse = lse.squeeze(0).transpose(0, 1).contiguous().float()  # [H, S] -> [S, H]
            o, _ = correct_attn_out_lse_with_sink(out=o, lse=lse, sink=sink, sink_layout="sh")
        outs.append(o)
    return outs[0] if len(outs) == 1 else torch.cat(outs, dim=0)
