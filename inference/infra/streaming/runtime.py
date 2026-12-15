"""Glue between ``CoreMultiHeadMoE`` and the single-GPU expert streamer.

Environment:

  MAGI2_MOE_STREAM=1                 enable (set by scripts/run_local_4090.sh)
  MAGI2_MOE_STREAM_BACKEND=chunk     chunk | cuda | cuda_nvfp4 | fused   (see mh_moe_stream_fwd.py)
  MAGI2_MOE_CHUNK_HEADS=1            heads decoded per chunk (chunk back end);
                                     scratch = heads * 0.5 GB
  MAGI2_STREAM_BUFFERS=2             GPU ring size, in layers (1.7 GB each)
  MAGI2_STREAM_HOST=auto             auto | pinned | staged | mmap
  MAGI2_MOE_PROFILE=1                per-phase timing and expert-usage statistics
                                     (synchronizes the GPU after every phase; slow)
"""

from __future__ import annotations

import os
import time
from collections import defaultdict

import torch

from inference.flash_mh_moe.triton.mh_moe_stream_fwd import MoEScratch, mh_moe_stream_fwd
from inference.infra.streaming.layer_streamer import MoELayerStreamer
from inference.infra.streaming.nvfp4_store import NVFP4ExpertStore

_RUNTIME: "MoEStreamRuntime | None" = None


class MoEProfile:
    """Per-layer MoE phase timings and expert-usage statistics (MAGI2_MOE_PROFILE=1)."""

    def __init__(self) -> None:
        self.phase_ms: dict[str, float] = defaultdict(float)
        self.calls = 0
        self.layers: dict[int, dict] = {}

    def add_phase(self, name: str, ms: float) -> None:
        self.phase_ms[name] += ms

    def add_usage(self, layer: int, expert_offsets: torch.Tensor, num_heads: int, weight_bytes_per_expert: int) -> None:
        counts = expert_offsets.diff().view(num_heads, -1).float()  # [H, E] tokens routed to each expert
        used = counts > 0
        rec = self.layers.setdefault(layer, {"calls": 0, "used_min": 1e9, "used_sum": 0.0, "freq": None})
        rec["calls"] += 1
        per_head_used = used.sum(dim=1)
        rec["used_min"] = min(rec["used_min"], int(per_head_used.min()))
        rec["used_sum"] += float(per_head_used.float().mean())
        rec["tokens_per_expert_mean"] = float(counts.mean())
        rec["tokens_per_expert_min"] = float(counts.min())
        rec["tokens_per_expert_max"] = float(counts.max())
        rec["selected_weight_gib"] = float(used.sum()) * weight_bytes_per_expert / 2**30
        freq = used.float().cpu()
        rec["freq"] = freq if rec["freq"] is None else rec["freq"] + freq
        # Share of routed (token, expert) pairs served by the most-used 10% / 50% of experts.
        flat = counts.flatten().sort(descending=True).values
        total = flat.sum().clamp_min(1)
        rec["top10pct_share"] = float(flat[: max(1, flat.numel() // 10)].sum() / total)
        rec["top50pct_share"] = float(flat[: max(1, flat.numel() // 2)].sum() / total)

    def summary(self) -> dict:
        out = {"calls": self.calls, "phase_s": {k: round(v / 1e3, 3) for k, v in self.phase_ms.items()}, "layers": {}}
        for layer, rec in sorted(self.layers.items()):
            n_exp = rec["freq"].shape[1]
            out["layers"][layer] = {
                "experts_used_per_head_mean": round(rec["used_sum"] / rec["calls"], 1),
                "experts_used_per_head_min": rec["used_min"],
                "experts_per_head": n_exp,
                "always_used_frac": round(float((rec["freq"] == rec["calls"]).float().mean()), 4),
                "never_used_frac": round(float((rec["freq"] == 0).float().mean()), 4),
                "tokens_per_expert_mean": round(rec["tokens_per_expert_mean"], 1),
                "tokens_per_expert_min": rec["tokens_per_expert_min"],
                "tokens_per_expert_max": rec["tokens_per_expert_max"],
                "selected_weight_gib": round(rec["selected_weight_gib"], 3),
                "top10pct_share": round(rec["top10pct_share"], 4),
                "top50pct_share": round(rec["top50pct_share"], 4),
            }
        return out


class MoEStreamRuntime:
    def __init__(self, checkpoint_dir: str, device: torch.device | str, layers: list[int] | None = None) -> None:
        self.device = torch.device(device)
        self.backend = os.environ.get("MAGI2_MOE_STREAM_BACKEND", "chunk").strip().lower()
        if self.backend in ("cuda", "cuda_nvfp4"):
            from inference.flash_mh_moe.cuda import cuda_moe_available

            ok, why = cuda_moe_available()
            if not ok:
                print(f"[magi2 stream] CUDA MoE kernel unavailable ({why}); using the Triton chunk kernel", flush=True)
                self.backend = "chunk"
        self.chunk_heads = int(os.environ.get("MAGI2_MOE_CHUNK_HEADS", "1"))
        # Index only; the 61 GB host load is deferred to ensure_loaded() so that it can
        # happen after the text encoder has been released.
        self.store = NVFP4ExpertStore(checkpoint_dir, layers=layers, load=False)
        self.streamer: MoELayerStreamer | None = None
        self.scratch = MoEScratch()
        self.profile = MoEProfile() if os.environ.get("MAGI2_MOE_PROFILE", "0") == "1" else None
        self.deterministic = os.environ.get("MAGI2_DETERMINISTIC", "0") == "1"
        self._capture_dir = os.environ.get("MAGI2_MOE_CAPTURE", "")
        self._capture_layers = {int(v) for v in os.environ.get("MAGI2_MOE_CAPTURE_LAYERS", "19").split(",") if v}

    def ensure_loaded(self) -> None:
        """Load the NVFP4 stack into host memory and create the GPU ring, if not done yet."""
        if self.streamer is not None:
            return
        self.store.load()
        self.streamer = MoELayerStreamer(self.store, self.device)
        print(f"[magi2 stream] ready: {self.describe()}", flush=True)

    def unload(self) -> None:
        """Release the GPU ring, the decode scratch and the host copy of the experts."""
        if self.streamer is not None:
            self.streamer.drop_gpu_buffers()
            self.streamer = None
        self.scratch.clear()
        self.store.unload()
        torch.cuda.empty_cache()

    def release_gpu(self) -> None:
        """Free only the GPU side (ring + scratch), e.g. before VAE decode."""
        if self.streamer is not None:
            self.streamer.drop_gpu_buffers()
        self.scratch.clear()
        torch.cuda.empty_cache()

    def forward(self, moe, x_heads, gather_ids, probs, expert_offsets) -> torch.Tensor:
        layer = moe._stream_layer_idx
        if layer is None:
            raise RuntimeError("MoE module is not attached to the streamer (attach_moe_streaming not called)")
        if self.streamer is None:
            self.ensure_loaded()
        self.streamer.restore_gpu_buffers()
        if self._capture_dir and layer in self._capture_layers:
            # Real routing for tools/bench_moe_4090.py --capture (first call of each layer).
            self._capture_layers.discard(layer)
            os.makedirs(self._capture_dir, exist_ok=True)
            torch.save(
                {"layer": layer, "x_heads": x_heads.cpu(), "gather_ids": gather_ids.cpu(),
                 "probs": probs.cpu(), "expert_offsets": expert_offsets.cpu()},
                os.path.join(self._capture_dir, f"moe_layer{layer}.pt"),
            )
        prof = self.profile
        if prof is not None:
            torch.cuda.synchronize(self.device)
            t0 = time.perf_counter()
        views = self.streamer.acquire(layer)
        if prof is not None:
            torch.cuda.synchronize(self.device)
            prof.add_phase("wait_weights", (time.perf_counter() - t0) * 1e3)
            t0 = time.perf_counter()
        nan_check = os.environ.get("MAGI2_NAN_CHECK", "0") in ("1", "2")
        y = mh_moe_stream_fwd(
            x_heads,
            gather_ids,
            probs,
            expert_offsets,
            views,
            self.scratch,
            backend=self.backend,
            chunk_heads=self.chunk_heads,
            deterministic=self.deterministic,
            # MAGI2_NAN_CHECK holds the slot until the output has been checked.
            on_last_launch=None if nan_check else (lambda: self.streamer.release(layer)),
        )
        if nan_check:
            if not bool(torch.isfinite(y).all()):
                self._diagnose_non_finite(layer, x_heads, gather_ids, probs, expert_offsets, views, y)
            self.streamer.release(layer)
        if prof is not None:
            torch.cuda.synchronize(self.device)
            prof.add_phase("decode_gemm_scatter", (time.perf_counter() - t0) * 1e3)
            prof.calls += 1
            e, out_dim, in_dim = views.dims["W_gate"]
            per_expert = 3 * (out_dim * in_dim // 2 + out_dim * in_dim // 16) + 12
            prof.add_usage(layer, expert_offsets, x_heads.size(1), per_expert)
        return y

    def _diagnose_non_finite(self, layer, x_heads, gather_ids, probs, expert_offsets, views, y) -> None:
        """MAGI2_NAN_CHECK=1: the MoE output of ``layer`` is not finite.  Say which input is at
        fault, and whether the same call gives a finite result when repeated."""
        torch.cuda.synchronize(self.device)
        blob = self.store.blobs[layer]
        slot_of = self.streamer._slot_of
        report = {
            "layer": layer,
            "y_nonfinite": int((~torch.isfinite(y)).sum()),
            "x_finite": bool(torch.isfinite(x_heads).all()),
            "probs_finite": bool(torch.isfinite(probs).all()),
            "gather_ids_range": [int(gather_ids.min()), int(gather_ids.max()), x_heads.size(0)],
            "offsets_monotonic": bool((expert_offsets.diff() >= 0).all()),
            "offsets_last": [int(expert_offsets[-1]), gather_ids.numel()],
            "slot_of": dict(slot_of),
        }
        for attr in ("W_gate", "W_up", "W_down"):
            w, sc = blob.spans[attr]["weight"], blob.spans[attr]["weight_scale"]
            for name, view, span in (("packed", views.packed[attr], w), ("scales", views.scales[attr], sc)):
                host = blob.host[span.offset : span.offset + span.nbytes]
                diff = int((view.cpu() != host).sum())
                report[f"{attr}.{name}_bytes_differing_from_host"] = diff
        # The same call again, into a fresh output (the slot is still held).
        y2 = mh_moe_stream_fwd(x_heads, gather_ids, probs, expert_offsets, views, self.scratch,
                               backend=self.backend, chunk_heads=self.chunk_heads,
                               deterministic=self.deterministic, on_last_launch=None)
        torch.cuda.synchronize(self.device)
        report["repeat_finite"] = bool(torch.isfinite(y2).all())
        print(f"[magi2 stream] NON-FINITE MoE output: {report}", flush=True)

    def describe(self) -> dict:
        return {
            "backend": self.backend,
            "chunk_heads": self.chunk_heads,
            "gpu_ring_gib": round(self.streamer.gpu_bytes() / 2**30, 2) if self.streamer else 0.0,
            "buffers": self.streamer.num_buffers if self.streamer else 0,
            **self.store.describe(),
        }


def forward(moe, x_heads, gather_ids, probs, expert_offsets) -> torch.Tensor:
    if _RUNTIME is None:
        raise RuntimeError("MAGI2_MOE_STREAM=1 but no streaming runtime is attached")
    return _RUNTIME.forward(moe, x_heads, gather_ids, probs, expert_offsets)


def get_runtime() -> "MoEStreamRuntime | None":
    return _RUNTIME


def attach_moe_streaming(model: torch.nn.Module, checkpoint_dir: str, device, layers: list[int] | None = None):
    """Create the store + streamer and bind every streamed MoE module to its layer index."""
    global _RUNTIME
    from inference.model.magi2_preview import CoreMultiHeadMoE

    bound: dict[int, CoreMultiHeadMoE] = {}
    for name, module in model.named_modules():
        if isinstance(module, CoreMultiHeadMoE) and module.stream_experts:
            parts = name.split(".")
            layer_idx = int(parts[parts.index("layers") + 1])
            bound[layer_idx] = module
    if not bound:
        raise RuntimeError("no streamed MoE module found; is MAGI2_MOE_STREAM=1 set before the model is built?")
    runtime = MoEStreamRuntime(checkpoint_dir, device, layers=sorted(bound) if layers is None else layers)
    missing = sorted(set(bound) - set(runtime.store.blobs))
    if missing:
        raise KeyError(f"checkpoint has no NVFP4 experts for MoE layers {missing}")
    for layer_idx, module in bound.items():
        e, out_dim, in_dim = runtime.store.blobs[layer_idx].dims("W_gate")
        if (e, out_dim, in_dim) != (module.flatten_num_experts, module.d_expert, module.d_head):
            raise ValueError(
                f"layer {layer_idx}: checkpoint experts {(e, out_dim, in_dim)} do not match the model "
                f"{(module.flatten_num_experts, module.d_expert, module.d_head)}"
            )
        module._stream_layer_idx = layer_idx
    _RUNTIME = runtime
    return runtime


def detach_moe_streaming() -> None:
    global _RUNTIME
    _RUNTIME = None
