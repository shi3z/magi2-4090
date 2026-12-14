"""MoE layer benchmark for the single-GPU streaming path.

Times one real MoE layer (real NVFP4 weights, real router) at a given token count:

  stock      stock bf16 kernel on a fully decoded, resident layer (6 GB) -- the reference
             cost of the GEMMs alone; this is what cannot be kept resident on 24 GB.
  decode     NVFP4 -> bf16 decode of the whole layer, by itself.
  chunk-N    streamed path: decode N heads into a reused scratch, run the kernel, repeat.
  fused      streamed path: one kernel decoding NVFP4 in registers.

and sweeps the kernel block configurations.  Also reports routing statistics (how many
experts a pass really touches), which decides whether selective transfer could pay.

Usage:
  python tools/bench_moe_4090.py --ckpt ../ckpt/preview --tokens 31000 [--sweep] [--json out.json]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from inference.infra.checkpoint.nvfp4 import EXPERT_ATTRS  # noqa: E402
from tools.test_stream_4090 import _load_router, _rel  # noqa: E402

DEV = torch.device("cuda")


def timeit(fn, reps: int = 3, warmup: int = 1) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(reps):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / reps * 1e3


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=os.path.join(os.environ.get("MAGI2_CKPT_ROOT", "../ckpt"), "preview"))
    ap.add_argument("--layer", type=int, default=19)
    ap.add_argument("--tokens", type=int, default=31000)
    ap.add_argument("--inputs", help=".pt with captured MoE inputs {layerN: [S, 12, 256]}")
    ap.add_argument("--capture", help="moe_layerN.pt saved by MAGI2_MOE_CAPTURE: real inputs and routing")
    ap.add_argument("--sweep", action="store_true", help="sweep kernel block configurations")
    ap.add_argument("--chunk-sweep", action="store_true", help="sweep block configurations of the chunk back end")
    ap.add_argument("--no-fused", action="store_true")
    ap.add_argument("--no-stock", action="store_true", help="skip the 6 GB resident reference")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--json")
    args = ap.parse_args()

    from inference.flash_mh_moe import compute_topk_probs_and_indices, flash_mh_moe_global_sort
    from inference.flash_mh_moe.triton.mh_moe_fwd import mh_moe_fwd_func
    from inference.flash_mh_moe.triton.mh_moe_stream_fwd import MoEScratch, mh_moe_stream_fwd
    from inference.infra.streaming.layer_streamer import LayerViews
    from inference.infra.streaming.nvfp4_gpu import nvfp4_decode_to
    from inference.infra.streaming.nvfp4_store import NVFP4ExpertStore

    layer = args.layer
    store = NVFP4ExpertStore(args.ckpt, host_mode="staged", layers=[layer], verbose=False)
    blob = store.blobs[layer]
    buf = blob.host.to(DEV)
    packed, scales, scale2, dims = {}, {}, {}, {}
    for attr in EXPERT_ATTRS:
        w, s = blob.spans[attr]["weight"], blob.spans[attr]["weight_scale"]
        packed[attr] = buf[w.offset : w.offset + w.nbytes]
        scales[attr] = buf[s.offset : s.offset + s.nbytes]
        scale2[attr] = blob.scale2[attr].to(DEV)
        dims[attr] = blob.dims(attr)
    views = LayerViews(layer, packed, scales, scale2, dims)

    cap = torch.load(args.capture, map_location=DEV) if args.capture else None
    if cap is not None:
        if cap["layer"] != layer:
            raise SystemExit(f"capture is of layer {cap['layer']}; pass --layer {cap['layer']}")
        x = cap["x_heads"].to(torch.bfloat16)
    elif args.inputs:
        x = torch.load(args.inputs, map_location=DEV)[f"layer{layer}"].to(torch.bfloat16)
    else:
        g = torch.Generator(device=DEV).manual_seed(0)
        x = torch.randn(args.tokens, 12, 256, generator=g, device=DEV).to(torch.bfloat16)
    S = x.shape[0]
    res: dict = {"layer": layer, "tokens": S, "gpu": torch.cuda.get_device_name(0), "triton": __import__("triton").__version__,
                 "routing_source": "capture" if cap is not None else "router on given inputs"}

    if cap is not None:
        gather_ids, probs, offsets = cap["gather_ids"], cap["probs"], cap["expert_offsets"]
    else:
        gate, bias = _load_router(args.ckpt, layer)

        def route():
            logits = torch.einsum("shd,hed->hse", x.float(), gate.view(12, 256, -1).float())
            return compute_topk_probs_and_indices(
                router_logits=logits, top_k=6, score_func="sigmoid", expert_bias=bias.view(12, 256), route_norm=True
            )

        res["route_ms"] = round(timeit(route, args.reps), 2)
        probs_k, idx_k = route()
        res["sort_ms"] = round(
            timeit(lambda: flash_mh_moe_global_sort(topk_probs=probs_k * 4.9, topk_indices=idx_k, num_experts=256), args.reps), 2
        )
        gather_ids, probs, offsets = flash_mh_moe_global_sort(topk_probs=probs_k * 4.9, topk_indices=idx_k, num_experts=256)
    counts = offsets.diff().view(12, 256)
    res["routing"] = {
        "pairs": int(gather_ids.numel()),
        "experts_used": int((counts > 0).sum()),
        "experts_total": int(counts.numel()),
        "tokens_per_expert_min": int(counts.min()),
        "tokens_per_expert_median": int(counts.float().median()),
        "tokens_per_expert_max": int(counts.max()),
    }
    # GEMM work of the routed experts: 3 matrices of 256 x 1280, 2 flops per MAC.
    flops = gather_ids.numel() * 3 * 256 * 1280 * 2
    res["gemm_tflop"] = round(flops / 1e12, 3)

    # ── decode alone ──
    scratch_full = {}

    def decode_all():
        for attr in EXPERT_ATTRS:
            e, out_dim, in_dim = dims[attr]
            if attr not in scratch_full:
                scratch_full[attr] = torch.empty(256, out_dim, in_dim, dtype=torch.bfloat16, device=DEV)
            for lo in range(0, e, 256):
                nvfp4_decode_to(scratch_full[attr], packed[attr], scales[attr], scale2[attr], lo, out_dim, in_dim)

    res["decode_layer_ms"] = round(timeit(decode_all, args.reps), 2)
    scratch_full.clear()

    # ── stock kernel on a resident layer ──
    y_ref = None
    if not args.no_stock:
        full = {}
        for attr in EXPERT_ATTRS:
            e, out_dim, in_dim = dims[attr]
            nat = torch.empty(e, out_dim, in_dim, dtype=torch.bfloat16, device=DEV)
            for lo in range(0, e, 256):
                nvfp4_decode_to(nat[lo : lo + 256], packed[attr], scales[attr], scale2[attr], lo, out_dim, in_dim)
            full[attr] = nat.transpose(1, 2)  # [E, in, out] view, read through strides
        fn = lambda: mh_moe_fwd_func(x, gather_ids, probs, offsets, full["W_gate"], full["W_up"], full["W_down"])
        ms = timeit(fn, args.reps)
        res["stock_resident_ms"] = round(ms, 2)
        res["stock_resident_tflops"] = round(flops / 1e12 / (ms / 1e3), 1)
        y_ref = mh_moe_fwd_func(x, gather_ids, probs, offsets, full["W_gate"], full["W_up"], full["W_down"], deterministic=True)
        if args.sweep:
            res["stock_sweep"] = {}
            for cfg in ("64,64,32,2,4", "128,64,32,2,8", "128,64,64,2,8", "128,32,32,2,8", "128,64,32,3,8",
                        "256,64,32,2,8", "128,64,32,1,8", "128,128,32,2,8", "64,64,64,2,8", "128,64,32,2,4"):
                os.environ["MAGI2_MOE_BLOCK_CONFIG"] = cfg
                try:
                    res["stock_sweep"][cfg] = round(timeit(fn, args.reps), 2)
                except Exception as exc:  # resource limits of a config are a result, not a failure
                    res["stock_sweep"][cfg] = f"error: {type(exc).__name__}: {str(exc)[:60]}"
                print("stock", cfg, res["stock_sweep"][cfg], flush=True)
            os.environ.pop("MAGI2_MOE_BLOCK_CONFIG", None)
        del full
        torch.cuda.empty_cache()

    # ── streamed back ends ──
    scratch = MoEScratch()
    for chunk_heads in (1, 2, 4, 12):
        fn = lambda: mh_moe_stream_fwd(x, gather_ids, probs, offsets, views, scratch, backend="chunk", chunk_heads=chunk_heads)
        ms = timeit(fn, args.reps)
        res[f"chunk{chunk_heads}_ms"] = round(ms, 2)
        res[f"chunk{chunk_heads}_scratch_gib"] = round(scratch.nbytes() / 2**30, 2)
        if y_ref is not None and chunk_heads == 1:
            y = mh_moe_stream_fwd(x, gather_ids, probs, offsets, views, scratch, backend="chunk", chunk_heads=1, deterministic=True)
            res["chunk1_rel_err_vs_stock_after_bf16_reduce"] = _rel(y, y_ref)
        scratch.clear()
        torch.cuda.empty_cache()
        print(f"chunk{chunk_heads}", res[f"chunk{chunk_heads}_ms"], flush=True)

    if args.chunk_sweep:
        res["chunk_sweep"] = {}
        for cfg in ("64,64,32,2,4", "64,64,32,1,4", "64,64,32,3,4", "64,64,64,2,4", "64,128,32,2,4", "32,64,32,2,4",
                    "32,64,32,2,2", "64,64,32,2,8", "128,64,32,1,8", "64,32,32,2,4", "64,64,16,2,4", "64,256,32,1,4",
                    "64,64,64,1,4", "32,64,64,2,4", "64,128,64,1,4", "128,64,32,1,4", "64,128,32,1,4"):
            os.environ["MAGI2_MOE_BLOCK_CONFIG"] = cfg
            fn = lambda: mh_moe_stream_fwd(x, gather_ids, probs, offsets, views, scratch, backend="chunk", chunk_heads=1)
            try:
                res["chunk_sweep"][cfg] = round(timeit(fn, args.reps), 2)
            except Exception as exc:
                res["chunk_sweep"][cfg] = f"error: {type(exc).__name__}: {str(exc)[:60]}"
            print("chunk cfg", cfg, res["chunk_sweep"][cfg], flush=True)
        os.environ.pop("MAGI2_MOE_BLOCK_CONFIG", None)

    fused_cfgs = [] if args.no_fused else ["64,32,16,1,4"]
    if args.sweep:
        fused_cfgs += ["64,32,16,2,4", "128,32,16,1,8", "64,64,16,1,4", "64,32,32,1,4", "128,64,16,1,8",
                       "32,32,16,1,4", "64,16,16,1,4", "128,32,32,1,8", "64,32,16,1,8"]
    res["fused"] = {}
    for cfg in fused_cfgs:
        os.environ["MAGI2_MOE_FUSED_BLOCK_CONFIG"] = cfg
        fn = lambda: mh_moe_stream_fwd(x, gather_ids, probs, offsets, views, scratch, backend="fused")
        try:
            ms = timeit(fn, args.reps)
            entry = {"ms": round(ms, 2)}
            if y_ref is not None:
                y = mh_moe_stream_fwd(x, gather_ids, probs, offsets, views, scratch, backend="fused", deterministic=True)
                entry["rel_err_vs_stock"] = _rel(y, y_ref)
            res["fused"][cfg] = entry
        except Exception as exc:
            res["fused"][cfg] = f"error: {type(exc).__name__}: {str(exc)[:80]}"
        print("fused", cfg, res["fused"][cfg], flush=True)
    os.environ.pop("MAGI2_MOE_FUSED_BLOCK_CONFIG", None)

    print(json.dumps(res, indent=1))
    if args.json:
        with open(args.json, "w") as fh:
            json.dump(res, fh, indent=1)


if __name__ == "__main__":
    main()
