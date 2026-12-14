"""The hand-written CUDA MoE kernel (backend "cuda") against the Triton chunk kernel, on real
weights and on routing captured from a real run (MAGI2_MOE_CAPTURE=<dir> during a pipeline run).

Compares the per-(token, expert) outputs before aggregation, where both kernels are
deterministic, then the aggregated outputs, then times both.

Usage:  MAGI2_CKPT_ROOT=../ckpt python tools/test_moe_cuda_4090.py --capture output_4090/capture/moe_layer19.pt [...]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import inference.flash_mh_moe.triton.mh_moe_stream_fwd as stream_fwd  # noqa: E402
from inference.flash_mh_moe.cuda import cuda_moe_available  # noqa: E402
from inference.flash_mh_moe.triton.mh_moe_stream_fwd import MoEScratch, mh_moe_stream_fwd  # noqa: E402
from inference.infra.checkpoint.nvfp4 import EXPERT_ATTRS  # noqa: E402
from inference.infra.streaming.layer_streamer import LayerViews  # noqa: E402
from inference.infra.streaming.nvfp4_store import NVFP4ExpertStore  # noqa: E402

DEV = torch.device("cuda")


def _views(ckpt: str, layer: int):
    store = NVFP4ExpertStore(ckpt, host_mode="staged", layers=[layer], verbose=False)
    blob = store.blobs[layer]
    buf = blob.host.to(DEV)
    packed, scales, scale2, dims = {}, {}, {}, {}
    for a in EXPERT_ATTRS:
        w, sc = blob.spans[a]["weight"], blob.spans[a]["weight_scale"]
        packed[a], scales[a] = buf[w.offset : w.offset + w.nbytes], buf[sc.offset : sc.offset + sc.nbytes]
        scale2[a], dims[a] = blob.scale2[a].to(DEV), blob.dims(a)
    return LayerViews(layer, packed, scales, scale2, dims), buf


def _time(fn, reps: int = 7) -> float:
    fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(reps):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / reps * 1e3


def _rel(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.float() - b.float()).norm() / b.float().norm())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--capture", nargs="+", required=True)
    ap.add_argument("--ckpt", default=os.path.join(os.environ.get("MAGI2_CKPT_ROOT", "../ckpt"), "preview"))
    ap.add_argument("--json")
    args = ap.parse_args()
    ok, why = cuda_moe_available()
    if not ok:
        sys.exit(f"CUDA MoE kernel unavailable: {why}")

    results, failed = [], False
    for path in args.capture:
        cap = torch.load(path, map_location=DEV)
        layer = int(cap["layer"])
        views, _buf = _views(args.ckpt, layer)
        x = cap["x_heads"].bfloat16().contiguous()
        gid, pr, off = cap["gather_ids"], cap["probs"], cap["expert_offsets"]
        scratch = MoEScratch()

        def run(backend: str, det: bool):
            return mh_moe_stream_fwd(x, gid, pr, off, views, scratch, backend=backend, chunk_heads=1, deterministic=det)

        # Per-pair outputs: the deterministic layout, with the final scatter replaced by identity.
        saved = stream_fwd._scatter_back
        stream_fwd._scatter_back = lambda y_sorted, **_: y_sorted.clone()
        try:
            pairs_ref, pairs_new, pairs_nv = run("chunk", True), run("cuda", True), run("cuda_nvfp4", True)
        finally:
            stream_fwd._scatter_back = saved
        det_ref = run("chunk", True)
        # Order-free reference for the aggregation: the per-pair outputs summed in fp32.
        S, H, Dh = x.shape
        eph = (off.numel() - 1) // H
        head_of_pair = torch.repeat_interleave(torch.arange(off.numel() - 1, device=DEV) // eph, off.diff())
        exact = torch.zeros(S * H, Dh, device=DEV, dtype=torch.float32)
        exact.index_add_(0, gid.long() * H + head_of_pair, pairs_ref.view(-1, Dh).float())
        exact = exact.view(S, H, Dh)
        del head_of_pair
        res = {
            "layer": layer,
            "tokens": int(x.shape[0]),
            "pairs": int(gid.numel()),
            "pairs_rel_err": _rel(pairs_new, pairs_ref),
            "pairs_bf16_values_differing": float((pairs_new != pairs_ref).float().mean()),
            "pairs_max_abs_err": float((pairs_new.float() - pairs_ref.float()).abs().max()),
            "finite": bool(torch.isfinite(pairs_new.float()).all()),
            "cuda_nvfp4_pairs_bit_identical_to_cuda": bool(torch.equal(pairs_nv.view(torch.int16), pairs_new.view(torch.int16))),
            "cuda_nvfp4_pairs_rel_err_vs_cuda": _rel(pairs_nv, pairs_new),
            "aggregated_cuda_vs_chunk_deterministic": _rel(run("cuda", False), det_ref),
            "aggregated_chunk_vs_chunk_deterministic": _rel(run("chunk", False), det_ref),
            "aggregated_vs_fp32_sum": {b: _rel(run(b, False), exact) for b in ("chunk", "cuda", "cuda_nvfp4")},
            "chunk_ms": round(_time(lambda: run("chunk", False)), 2),
            "cuda_ms": round(_time(lambda: run("cuda", False)), 2),
            "cuda_nvfp4_ms": round(_time(lambda: run("cuda_nvfp4", False)), 2),
        }
        del pairs_ref, pairs_new, pairs_nv, det_ref, exact
        print(json.dumps(res))
        results.append(res)
        failed |= not res["finite"] or res["pairs_rel_err"] > 1e-3 or not res["cuda_nvfp4_pairs_bit_identical_to_cuda"]
        del views, _buf, cap, x, scratch
        torch.cuda.empty_cache()
    if args.json:
        with open(args.json, "w") as fh:
            json.dump(results, fh, indent=1)
    print("FAILED" if failed else "PASSED")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
