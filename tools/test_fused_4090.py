"""Fused kernels (MAGI2_FUSED_OPS=1) vs the unfused path, on one DiT layer with real weights.

Uses a dense layer by default (layer 0): it has no MoE, so the unfused path is
deterministic run to run and any difference is due to the fused kernels alone.

On a MoE layer the number is NOT a rounding-error measure: a change at fp32 rounding level
upstream of the router swaps the top-6 expert set for about 0.6 % of (token, head) slots,
and the layer output then differs by about 2e-2.  A control that uses no fused kernel and
only evaluates the mHC projection through fp64 gives the same 2e-2 (docs/RTX4090_PORT.md).

Usage:  MAGI2_CKPT_ROOT=../ckpt python tools/test_fused_4090.py [--layer 0] [--width 640 --height 384 --latent-frames 32]
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("MAGI_COMPILE_COMPILE_MODE", "NONE")
os.environ.setdefault("MAGI2_ATTN_BACKEND", "fa2")
os.environ["MAGI2_MOE_STREAM"] = "0"

from tools.test_layer_4090 import DEV, _load_dense, _load_prefix, _load_reference_experts, _rel  # noqa: E402


def test_topk(capture_paths: list[str], ckpt: str) -> bool:
    """fused_ops.topk_rows against torch.topk: on synthetic scores with many exact ties and on
    the real router scores of captured MoE inputs (sigmoid(x . gate) + expert_bias)."""
    from inference.model import fused_ops as fo

    ok = True
    torch.manual_seed(0)
    H, S, E, K = 12, 31426, 256, 6
    cases = [
        ("synthetic, 8 distinct values", torch.randint(0, 8, (H, S, E), device=DEV).float() / 8),
        ("synthetic, saturated sigmoid", torch.sigmoid(torch.randn(H, S, E, device=DEV) * 40)),
    ]
    for path in capture_paths:
        cap = torch.load(path, map_location=DEV)
        layer = int(cap["layer"])
        dense = _load_prefix(ckpt, f"block.layers.{layer}.")
        x = cap["x_heads"].float()
        gate = dense["mlp.moe_mlp.gate"].to(DEV).view(x.shape[1], -1, x.shape[2]).float()
        bias = dense["mlp.moe_mlp.router.expert_bias"].to(DEV).view(x.shape[1], 1, -1)
        cases.append((f"real router scores, layer {layer}", torch.sigmoid(torch.einsum("shd,hed->hse", x, gate)) + bias))
        del cap, x, gate
    for name, scores in cases:
        scores = scores.contiguous()
        ref_v, ref_i = torch.topk(scores, K, dim=-1)
        got = fo.topk_rows(scores, K)
        res = {
            "case": name,
            "rows": scores.numel() // scores.shape[-1],
            "same_set": bool((got.sort(-1).values == ref_i.sort(-1).values).all()),
            "same_values_in_order": bool(torch.equal(scores.gather(-1, got), ref_v)),
            "rows_with_same_index_order": float((got == ref_i).all(-1).float().mean()),
        }
        for label, fn in (("fused_ms", lambda: fo.topk_rows(scores, K)), ("torch_ms", lambda: torch.topk(scores, K, dim=-1))):
            fn()
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(10):
                fn()
            torch.cuda.synchronize()
            res[label] = round((time.perf_counter() - t0) / 10 * 1e3, 2)
        print(json.dumps(res))
        ok &= res["same_set"] and res["same_values_in_order"]
        del scores, ref_v, ref_i, got
        torch.cuda.empty_cache()
    print("PASSED" if ok else "FAILED")
    return ok


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--topk", nargs="*", metavar="CAPTURE", help="test the top-k kernel (optionally on captured MoE inputs) and exit")
    ap.add_argument("--layer", type=int, default=0)
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=384)
    ap.add_argument("--latent-frames", type=int, default=32)
    ap.add_argument("--config", default="configs/local/1gpu_4090.json")
    ap.add_argument("--env", action="append", default=[], help="KEY=VALUE set for the candidate run (repeatable)")
    ap.add_argument("--json")
    args = ap.parse_args()
    cand_env = dict(kv.split("=", 1) for kv in args.env) or {"MAGI2_FUSED_OPS": "1"}

    from inference.common.magi2_config import load_config

    if args.topk is not None:
        sys.exit(0 if test_topk(args.topk, load_config(args.config).engine_config.load) else 1)
    from inference.model import magi2_preview as mp
    from inference.pipeline.preview_data_proxy import Magi2DataProxy
    from inference.pipeline.sampler import Magi2PreviewSampler

    config = load_config(args.config)
    arch, ckpt, layer = config.arch_config, config.engine_config.load, args.layer
    is_moe = layer in arch.moe_config.moe_layers
    torch.manual_seed(0)

    proxy = Magi2DataProxy(config.evaluation_config.data_proxy_config)
    sampler = Magi2PreviewSampler(model=None, data_proxy=proxy, device=str(DEV), dtype=torch.bfloat16)
    latent = torch.randn(1, 48, args.latent_frames, args.height // 16, args.width // 16, device=DEV)
    audio = torch.randn(1, 25 * args.latent_frames // 3, 64, device=DEV)
    txt = torch.randn(1, 456, 5120, device=DEV, dtype=torch.bfloat16)
    mi = sampler.prepare_model_input(
        latent=latent, audio_latent=audio, txt_feat=txt, null_txt_feat=txt[:, :60],
        ref_audio_feat=torch.zeros(1, 0, 64, device=DEV), t=torch.tensor(500.0, device=DEV),
    )
    from inference.pipeline.sampler import _slice_model_input

    x, coords, modality, varlen, time_tokens = proxy.process_input(_slice_model_input(mi, 0, 2))  # one CFG branch
    with torch.device(DEV):
        pre = mp.PreAdapter(
            mp.AdapterConfig(
                hidden_size=arch.hidden_size, num_attention_heads=arch.num_heads_q,
                text_in_channels=arch.text_in_channels, video_in_channels=arch.video_in_channels,
                audio_in_channels=arch.audio_in_channels, virtual_width_factor=arch.mhc_config.num_stream,
            )
        )
    _load_dense(pre, _load_prefix(ckpt, "pre_adapter."))
    pre.to(DEV)
    modality = modality.clone()
    time_mask = modality == mp.Modality.TIME
    modality[time_mask] = mp.Modality.TEXT
    dispatcher = mp.ModalityDispatcher(modality, 3)
    idx = lambda m: (modality == m).nonzero().flatten()
    with torch.inference_mode():
        h, rope = pre(x, coords, idx(mp.Modality.VIDEO), idx(mp.Modality.AUDIO), idx(mp.Modality.TEXT), time_mask.nonzero().flatten())
        if time_tokens is not None and time_tokens.shape[-1] > 0:
            h[:, : time_tokens.shape[-1]] = time_tokens.to(h.dtype)
        h = dispatcher._permute(h.to(torch.bfloat16))
    del pre
    cp_split = torch.tensor([h.shape[0]], device=DEV, dtype=torch.long)
    dense = _load_prefix(ckpt, f"block.layers.{layer}.")

    def build(env: dict):
        saved = {k: os.environ.get(k) for k in env}
        os.environ.update(env)
        with torch.device(DEV):
            mod = mp.TransformerLayer(arch, layer)
        _load_dense(mod, dense)
        mod = mod.to(DEV).eval()
        if is_moe:
            _load_reference_experts(mod, ckpt, layer)
        return mod, saved

    def run(mod, env, reps=3):
        os.environ.update(env)
        with torch.inference_mode():
            out = mod(h, rope, varlen, dispatcher, cp_split)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            t0 = time.perf_counter()
            for _ in range(reps):
                out = mod(h, rope, varlen, dispatcher, cp_split)
            torch.cuda.synchronize()
        return out, (time.perf_counter() - t0) / reps * 1e3, torch.cuda.max_memory_allocated() / 2**30

    base_env = {k: "0" for k in cand_env}
    ref_mod, _ = build(base_env)
    ref, t_ref, peak_ref = run(ref_mod, base_env)
    ref2, _, _ = run(ref_mod, base_env)
    ref, ref2 = ref.cpu(), ref2.cpu()
    del ref_mod
    gc.collect()
    torch.cuda.empty_cache()
    cand_mod, _ = build(cand_env)
    out, t_c, peak_c = run(cand_mod, cand_env)
    out = out.cpu()
    res = {
        "layer": layer, "is_moe_layer": is_moe, "tokens": int(h.shape[0]), "candidate_env": cand_env,
        "rel_err": _rel(out, ref), "reference_run_to_run_rel": _rel(ref2, ref),
        "max_abs_err": float((out.float() - ref.float()).abs().max()), "out_rms": float(ref.float().pow(2).mean().sqrt()),
        "bf16_values_changed_frac": float((out.view(torch.int16) != ref.view(torch.int16)).float().mean()),
        "finite": bool(torch.isfinite(out.float()).all()),
        "ref_ms": round(t_ref, 1), "candidate_ms": round(t_c, 1),
    }
    print(json.dumps(res, indent=1))
    if args.json:
        with open(args.json, "w") as fh:
            json.dump(res, fh, indent=1)


if __name__ == "__main__":
    main()
