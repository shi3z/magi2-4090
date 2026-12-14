"""Correctness tests for the single-GPU NVFP4 streaming path (RTX 4090 port).

  decode   Test 1: GPU NVFP4 decode vs the repository's reference decoder
           (E2M1 unpack, tiled block scales, expert scale, transpose), on synthetic
           data covering every code / scale byte and on real checkpoint layers.
           Also reports what the A100 path's FP8 re-quantization costs.
  moe      Test 2: one MoE layer, streamed back ends vs the stock bf16 kernel fed with
           reference-decoded weights. Random inputs, or real ones from --inputs.
  stream   Streamer ordering: every layer read through the GPU ring must equal the
           host blob, for 1 and 2 buffers and for pinned and staged hosts.

Usage:
  python tools/test_stream_4090.py decode moe stream --ckpt /path/to/ckpt/preview
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from inference.infra.checkpoint.nvfp4 import EXPERT_ATTRS, dequant_experts  # noqa: E402
from inference.infra.streaming.nvfp4_gpu import nvfp4_decode_to  # noqa: E402

DEV = torch.device("cuda")
FP8_MAX = torch.finfo(torch.float8_e4m3fn).max


def _bits(t: torch.Tensor) -> torch.Tensor:
    return t.contiguous().view(torch.int16)


def _rel(a: torch.Tensor, b: torch.Tensor) -> float:
    a, b = a.float(), b.float()
    return float((a - b).norm() / b.norm().clamp_min(1e-30))


def fp8_requant(w: torch.Tensor) -> torch.Tensor:
    """The A100 path's expert storage (CoreMultiHeadMoE.load_expert_weight_ + _expert_weight).

    ``w`` is [E, in, out]; one scale per (expert, output channel).
    """
    v = w.float()
    scale = v.abs().amax(dim=1, keepdim=True).clamp_min(1e-12) / FP8_MAX
    return ((v / scale).to(torch.float8_e4m3fn).float() * scale).to(torch.bfloat16)


# ── Test 1 ──────────────────────────────────────────────────────────────────


def _decode_ours(packed, scales, scale2, out_dim, in_dim, lo, n):
    out = torch.empty(n, out_dim, in_dim, dtype=torch.bfloat16, device=DEV)
    nvfp4_decode_to(out, packed.reshape(-1), scales.reshape(-1), scale2, lo, out_dim, in_dim)
    return out


def test_decode_synthetic() -> dict:
    """All 256 packed bytes x all finite E4M3 scale bytes, both tensor shapes of the model."""
    res = {}
    g = torch.Generator().manual_seed(0)
    finite = torch.tensor([b for b in range(256) if (b & 0x7F) != 0x7F], dtype=torch.uint8)
    for name, (out_dim, in_dim) in {"gate_up[1280x256]": (1280, 256), "down[256x1280]": (256, 1280)}.items():
        e = 6
        packed = torch.randint(0, 256, (e, out_dim, in_dim // 2), generator=g, dtype=torch.uint8)
        idx = torch.randint(0, finite.numel(), (e, out_dim, in_dim // 16), generator=g)
        scales_u8 = finite[idx]
        scale2 = torch.rand(e, generator=g) * 1e-3 + 1e-5
        ref = dequant_experts(
            packed.to(DEV), scales_u8.view(torch.float8_e4m3fn).to(DEV), scale2.to(DEV), out_dim, in_dim
        )  # [E, in, out]
        ours = _decode_ours(packed.to(DEV), scales_u8.to(DEV), scale2.to(DEV), out_dim, in_dim, 0, e)
        # a sub-range, to exercise expert_base
        part = _decode_ours(packed.to(DEV), scales_u8.to(DEV), scale2.to(DEV), out_dim, in_dim, 2, 3)
        res[name] = {
            "bit_exact": bool(torch.equal(_bits(ours.transpose(1, 2)), _bits(ref))),
            "bit_exact_subrange": bool(torch.equal(_bits(part.transpose(1, 2)), _bits(ref[2:5]))),
            "codes_seen": int(packed.unique().numel()),
            "scale_bytes_seen": int(scales_u8.unique().numel()),
            "nonfinite": int((~torch.isfinite(ours.float())).sum()),
        }
    return res


def test_decode_real(store, layers, n_experts=96) -> dict:
    res = {}
    for layer in layers:
        blob = store.blobs[layer]
        buf = blob.host.to(DEV)
        for attr in EXPERT_ATTRS:
            e, out_dim, in_dim = blob.dims(attr)
            w, s = blob.spans[attr]["weight"], blob.spans[attr]["weight_scale"]
            packed = buf[w.offset : w.offset + w.nbytes]
            scales = buf[s.offset : s.offset + s.nbytes]
            scale2 = blob.scale2[attr].to(DEV)
            lo = (e - n_experts) // 2 // 256 * 256 + 37  # straddles a head boundary
            ours = _decode_ours(packed, scales, scale2, out_dim, in_dim, lo, n_experts)
            ref = dequant_experts(
                packed.view(e, out_dim, in_dim // 2)[lo : lo + n_experts],
                scales.view(torch.float8_e4m3fn).view(e, -1)[lo : lo + n_experts],
                scale2[lo : lo + n_experts],
                out_dim,
                in_dim,
            )
            q = fp8_requant(ref)
            res[f"layer{layer}.{attr}"] = {
                "bit_exact": bool(torch.equal(_bits(ours.transpose(1, 2)), _bits(ref))),
                "max_abs": float(ref.float().abs().max()),
                "fp8_requant_rel_fro_err": round(_rel(q, ref), 6),
                "fp8_requant_changed_frac": round(float((_bits(q) != _bits(ref)).float().mean()), 4),
            }
            del ours, ref, q
        del buf
        torch.cuda.empty_cache()
    return res


# ── Test 2 ──────────────────────────────────────────────────────────────────


def _load_router(ckpt: str, layer: int):
    from safetensors import safe_open

    with open(os.path.join(ckpt, "model.safetensors.index.json")) as fh:
        wm = json.load(fh)["weight_map"]
    pre = f"block.layers.{layer}.mlp.moe_mlp."
    with safe_open(os.path.join(ckpt, wm[pre + "gate"]), framework="pt") as h:
        return h.get_tensor(pre + "gate").to(DEV), h.get_tensor(pre + "router.expert_bias_ema").to(DEV)


def _route(x_heads, gate, bias, num_experts=256, top_k=6, route_scale=4.9):
    from inference.flash_mh_moe import compute_topk_probs_and_indices, flash_mh_moe_global_sort

    h = x_heads.size(1)
    logits = torch.einsum("shd,hed->hse", x_heads.float(), gate.view(h, num_experts, -1).float())
    probs, idx = compute_topk_probs_and_indices(
        router_logits=logits, top_k=top_k, score_func="sigmoid", expert_bias=bias.view(h, num_experts), route_norm=True
    )
    return flash_mh_moe_global_sort(topk_probs=probs * route_scale, topk_indices=idx, num_experts=num_experts)


def test_moe_layer(store, ckpt: str, layer: int, tokens: int, inputs: str | None, check_fused: bool = True) -> dict:
    from inference.flash_mh_moe.triton.mh_moe_fwd import mh_moe_fwd_func
    from inference.flash_mh_moe.triton.mh_moe_stream_fwd import MoEScratch, mh_moe_stream_fwd
    from inference.infra.streaming.layer_streamer import LayerViews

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

    if inputs:
        x = torch.load(inputs, map_location=DEV)[f"layer{layer}"].to(torch.bfloat16)
        src = "captured"
    else:
        g = torch.Generator(device=DEV).manual_seed(layer)
        x = torch.randn(tokens, 12, 256, generator=g, device=DEV).to(torch.bfloat16)
        src = "random"
    gate, bias = _load_router(ckpt, layer)
    gather_ids, probs, offsets = _route(x, gate, bias)

    # Reference: the repository's decoder for the whole layer (6 GB bf16) + the stock kernel.
    ref_w = {}
    for attr in EXPERT_ATTRS:
        e, out_dim, in_dim = dims[attr]
        parts = []
        for lo in range(0, e, 256):
            parts.append(
                dequant_experts(
                    packed[attr].view(e, out_dim, in_dim // 2)[lo : lo + 256],
                    scales[attr].view(torch.float8_e4m3fn).view(e, -1)[lo : lo + 256],
                    scale2[attr][lo : lo + 256],
                    out_dim,
                    in_dim,
                )
            )
        ref_w[attr] = torch.cat(parts)
        del parts
    res = {"layer": layer, "tokens": int(x.shape[0]), "input": src}
    scratch = MoEScratch()

    # Kernel-only comparison: the outputs per routed (token, expert) pair, before the
    # bf16 reduction over experts.  That reduction (scatter_add_ / atomic add) is order
    # dependent in bf16, so even the stock kernel differs from itself after it.
    import inference.flash_mh_moe.triton.mh_moe_fwd as stock_mod
    import inference.flash_mh_moe.triton.mh_moe_stream_fwd as stream_mod

    keep = (stock_mod._scatter_back, stream_mod._scatter_back)
    stock_mod._scatter_back = stream_mod._scatter_back = lambda y_sorted, **kw: y_sorted
    try:
        p_ref = mh_moe_fwd_func(x, gather_ids, probs, offsets, ref_w["W_gate"], ref_w["W_up"], ref_w["W_down"], deterministic=True)
        p_ref2 = mh_moe_fwd_func(x, gather_ids, probs, offsets, ref_w["W_gate"], ref_w["W_up"], ref_w["W_down"], deterministic=True)
        res["pairs.stock_run_to_run_bit_exact"] = bool(torch.equal(_bits(p_ref), _bits(p_ref2)))
        for chunk_heads in (1, 4, 12):
            p = mh_moe_stream_fwd(x, gather_ids, probs, offsets, views, scratch, backend="chunk",
                                  chunk_heads=chunk_heads, deterministic=True)
            res[f"pairs.chunk{chunk_heads}.bit_exact"] = bool(torch.equal(_bits(p), _bits(p_ref)))
            res[f"pairs.chunk{chunk_heads}.rel"] = _rel(p, p_ref)
        scratch.clear()
        if check_fused:
            p = mh_moe_stream_fwd(x, gather_ids, probs, offsets, views, scratch, backend="fused", deterministic=True)
            res["pairs.fused.rel"] = _rel(p, p_ref)
            res["pairs.fused.changed_frac"] = float((_bits(p) != _bits(p_ref)).float().mean())
        q = {a: torch.cat([fp8_requant(ref_w[a][lo : lo + 256]) for lo in range(0, ref_w[a].shape[0], 256)]) for a in EXPERT_ATTRS}
        p_q = mh_moe_fwd_func(x, gather_ids, probs, offsets, q["W_gate"], q["W_up"], q["W_down"], deterministic=True)
        res["pairs.a100_fp8_requant.rel"] = _rel(p_q, p_ref)
        del q, p_q, p_ref, p_ref2, p
    finally:
        stock_mod._scatter_back, stream_mod._scatter_back = keep
    for det in (True, False):
        tag = "det" if det else "atomic"
        y_ref = mh_moe_fwd_func(x, gather_ids, probs, offsets, ref_w["W_gate"], ref_w["W_up"], ref_w["W_down"], deterministic=det)
        y_ref2 = mh_moe_fwd_func(x, gather_ids, probs, offsets, ref_w["W_gate"], ref_w["W_up"], ref_w["W_down"], deterministic=det)
        res[f"{tag}.stock_run_to_run_rel"] = _rel(y_ref2, y_ref)
        for chunk_heads in (1, 4, 12):
            y = mh_moe_stream_fwd(x, gather_ids, probs, offsets, views, scratch, backend="chunk",
                                  chunk_heads=chunk_heads, deterministic=det)
            res[f"{tag}.chunk{chunk_heads}.rel"] = _rel(y, y_ref)
            res[f"{tag}.chunk{chunk_heads}.bit_exact"] = bool(torch.equal(_bits(y), _bits(y_ref)))
        scratch.clear()
        if check_fused:
            y = mh_moe_stream_fwd(x, gather_ids, probs, offsets, views, scratch, backend="fused", deterministic=det)
            res[f"{tag}.fused.rel"] = _rel(y, y_ref)
            res[f"{tag}.fused.max_abs"] = float((y.float() - y_ref.float()).abs().max())
        res[f"{tag}.out_rms"] = float(y_ref.float().pow(2).mean().sqrt())
    # What the A100 path computes: same kernel, FP8-requantized weights.
    q = {a: torch.cat([fp8_requant(ref_w[a][lo : lo + 256]) for lo in range(0, ref_w[a].shape[0], 256)]) for a in EXPERT_ATTRS}
    y_q = mh_moe_fwd_func(x, gather_ids, probs, offsets, q["W_gate"], q["W_up"], q["W_down"], deterministic=True)
    y_ref = mh_moe_fwd_func(x, gather_ids, probs, offsets, ref_w["W_gate"], ref_w["W_up"], ref_w["W_down"], deterministic=True)
    res["a100_fp8_requant_vs_nvfp4.rel"] = _rel(y_q, y_ref)
    used = (offsets.diff() > 0).view(12, 256).sum(1)
    res["experts_used_per_head"] = [int(v) for v in used.tolist()]
    return res


# ── Streamer ────────────────────────────────────────────────────────────────


def test_streamer(ckpt: str, layers: list[int]) -> dict:
    """Read layers through the ring in order, twice around, with a busy GPU in between."""
    from inference.infra.streaming.layer_streamer import MoELayerStreamer
    from inference.infra.streaming.nvfp4_store import NVFP4ExpertStore

    res = {}
    a = torch.randn(4096, 4096, device=DEV, dtype=torch.bfloat16)
    for host_mode in ("pinned", "staged", "mmap"):
        store = NVFP4ExpertStore(ckpt, host_mode=host_mode, layers=layers, verbose=False)
        sums = {}
        for layer in layers:
            blob = store.blobs[layer]
            sums[layer] = {
                attr: int(blob.host[sp["weight"].offset : sp["weight"].offset + sp["weight"].nbytes].to(torch.int64).sum())
                for attr, sp in blob.spans.items()
            }
        for nbuf in (1, 2):
            st = MoELayerStreamer(store, DEV, num_buffers=nbuf, profile=True)
            ok = True
            t0 = time.perf_counter()
            results = []
            for _ in range(2):
                for layer in layers:
                    v = st.acquire(layer)
                    # Enqueue the reads, release, then keep the GPU busy: a wrong ordering
                    # would let the next transfer overwrite the slot under these reads.
                    got = {attr: v.packed[attr].to(torch.int64).sum() for attr in EXPERT_ATTRS}
                    st.release(layer)
                    for _ in range(3):
                        a @ a
                    results.append((layer, got))
            torch.cuda.synchronize()
            for layer, got in results:
                ok &= all(int(got[attr]) == sums[layer][attr] for attr in EXPERT_ATTRS)
            dt = time.perf_counter() - t0
            stats = st.collect_stats().as_dict()
            res[f"{host_mode}.buffers{nbuf}"] = {"data_ok": ok, "wall_s": round(dt, 2), **stats}
            st.drop_gpu_buffers()
            del st
        del store
        torch.cuda.empty_cache()
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("tests", nargs="+", choices=["decode", "moe", "stream"])
    ap.add_argument("--ckpt", default=os.path.join(os.environ.get("MAGI2_CKPT_ROOT", "../ckpt"), "preview"))
    ap.add_argument("--layers", default="2,19,37")
    ap.add_argument("--tokens", type=int, default=4096)
    ap.add_argument("--inputs", help=".pt with captured MoE inputs {layerN: [S, 12, 256]}")
    ap.add_argument("--no-fused", action="store_true")
    ap.add_argument("--json")
    args = ap.parse_args()
    layers = [int(v) for v in args.layers.split(",")]

    from inference.infra.streaming.nvfp4_store import NVFP4ExpertStore

    out = {}
    failed = []
    if "decode" in args.tests:
        out["decode_synthetic"] = test_decode_synthetic()
        store = NVFP4ExpertStore(args.ckpt, host_mode="staged", layers=layers, verbose=False)
        out["decode_real"] = test_decode_real(store, layers)
        for group in ("decode_synthetic", "decode_real"):
            for k, v in out[group].items():
                if not v["bit_exact"] or not v.get("bit_exact_subrange", True):
                    failed.append(f"{group}.{k}")
        del store
    if "moe" in args.tests:
        store = NVFP4ExpertStore(args.ckpt, host_mode="staged", layers=layers[:2], verbose=False)
        out["moe"] = []
        for layer in layers[:2]:
            r = test_moe_layer(store, args.ckpt, layer, args.tokens, args.inputs, check_fused=not args.no_fused)
            out["moe"].append(r)
            if not (r["pairs.chunk1.bit_exact"] and r["pairs.chunk4.bit_exact"] and r["pairs.chunk12.bit_exact"]):
                failed.append(f"moe.layer{layer}.chunk1")
            torch.cuda.empty_cache()
        del store
    if "stream" in args.tests:
        out["stream"] = test_streamer(args.ckpt, layers)
        failed += [f"stream.{k}" for k, v in out["stream"].items() if not v["data_ok"]]

    print(json.dumps(out, indent=1))
    if args.json:
        with open(args.json, "w") as fh:
            json.dump(out, fh, indent=1)
    print("FAILED: " + ", ".join(failed) if failed else "ALL PASSED")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
