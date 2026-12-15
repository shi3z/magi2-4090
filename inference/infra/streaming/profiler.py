"""Memory and time profiling for the single-GPU path.

Two levels, both off by default:

MAGI2_STEP_LOG=<file.jsonl>
    One JSON line per denoising step: wall time, peak VRAM (allocated / reserved),
    host RSS, and the streamer's transfer statistics (bytes, H2D time, time the compute
    stream stalled waiting for weights, overlap ratio).  Costs one synchronize per step.

MAGI2_PROFILE=1
    Additionally attributes time and peak VRAM to modules (attention, the attention
    kernel, MoE layer, routed-expert core, dense MLP, mHC, whole layer).  It synchronizes
    around every profiled module, so timings are exact but the run is slower, and it
    needs eager mode (MAGI_COMPILE_COMPILE_MODE=NONE) because compiled graphs do not
    run module hooks.  Peak attribution uses the allocator's high-water mark, reset at
    each module boundary and propagated to every enclosing module.
"""

from __future__ import annotations

import json
import os
import time
from collections import defaultdict

import torch

_GIB = 2**30


def host_memory() -> dict:
    out = {}
    try:
        with open("/proc/self/status") as fh:
            for line in fh:
                if line.startswith(("VmRSS:", "VmLck:", "VmHWM:")):
                    out[line.split(":")[0].lower() + "_gib"] = round(int(line.split()[1]) / 2**20, 2)
        with open("/proc/meminfo") as fh:
            for line in fh:
                if line.startswith(("MemAvailable:", "Cached:")):
                    out[line.split(":")[0].lower() + "_gib"] = round(int(line.split()[1]) / 2**20, 2)
    except OSError:
        pass
    return out


class ModuleProfiler:
    """Per-module synchronized wall time and peak-VRAM attribution (MAGI2_PROFILE=1)."""

    def __init__(self, device) -> None:
        self.device = device
        self.time_ms: dict[str, float] = defaultdict(float)
        self.calls: dict[str, int] = defaultdict(int)
        self.peak: dict[str, int] = defaultdict(int)  # absolute high-water mark while inside
        self.peak_delta: dict[str, int] = defaultdict(int)  # high-water mark minus allocated at entry
        self.global_peak = 0
        self.global_peak_owner = ""
        self._stack: list[dict] = []
        self._handles = []

    def _fold(self) -> None:
        cur = torch.cuda.max_memory_allocated(self.device)
        for entry in self._stack:
            if cur > entry["peak"]:
                entry["peak"] = cur
        if cur > self.global_peak:
            self.global_peak = cur
            self.global_peak_owner = "/".join(e["name"] for e in self._stack) or "<outside>"
        torch.cuda.reset_peak_memory_stats(self.device)

    def enter(self, name: str) -> None:
        torch.cuda.synchronize(self.device)
        self._fold()
        self._stack.append(
            {"name": name, "t0": time.perf_counter(), "base": torch.cuda.memory_allocated(self.device), "peak": 0}
        )

    def exit(self, name: str) -> None:
        torch.cuda.synchronize(self.device)
        self._fold()
        entry = self._stack.pop()
        assert entry["name"] == name, f"profiler stack mismatch: {entry['name']} != {name}"
        self.time_ms[name] += (time.perf_counter() - entry["t0"]) * 1e3
        self.calls[name] += 1
        self.peak[name] = max(self.peak[name], entry["peak"])
        self.peak_delta[name] = max(self.peak_delta[name], entry["peak"] - entry["base"])

    def wrap_function(self, owner, attr: str, name: str) -> None:
        fn = getattr(owner, attr)

        def wrapped(*args, **kwargs):
            self.enter(name)
            try:
                return fn(*args, **kwargs)
            finally:
                self.exit(name)

        setattr(owner, attr, wrapped)
        self._handles.append((owner, attr, fn))

    def hook_module(self, module: torch.nn.Module, name: str) -> None:
        pre = module.register_forward_pre_hook(lambda m, a, n=name: self.enter(n))
        post = module.register_forward_hook(lambda m, a, o, n=name: self.exit(n), always_call=True)
        self._handles += [pre, post]

    def install(self, model: torch.nn.Module) -> None:
        import inference.model.magi2_preview as mp

        for mod in model.modules():
            if isinstance(mod, mp.Attention):
                self.hook_module(mod, "attention")
            elif isinstance(mod, mp.MultiHeadMoELayer):
                self.hook_module(mod, "moe_layer")
            elif isinstance(mod, mp.MLP):
                self.hook_module(mod, "dense_mlp")
            elif isinstance(mod, mp.TransformerLayer):
                self.hook_module(mod, "layer")
        self.wrap_function(mp, "_flash_attn_with_sink_impl", "attention_kernel")
        self.wrap_function(mp.CoreMultiHeadMoE, "_route", "moe_route")
        self.wrap_function(mp, "_mh_moe_global_sort", "moe_sort")
        self.wrap_function(mp.CoreMultiHeadMoE, "_forward_impl", "moe_core")
        self.wrap_function(mp.MHCHandler, "apply_norm_and_compute_h_", "mhc_norm_h")
        self.wrap_function(mp.MHCHandler, "apply_hpost_and_hres", "mhc_connect")
        self.wrap_function(mp.MHCHandler, "compute_and_apply_hpre", "mhc_hpre")

    def remove(self) -> None:
        for h in self._handles:
            if isinstance(h, tuple):
                setattr(h[0], h[1], h[2])
            else:
                h.remove()
        self._handles = []

    def summary(self, reset: bool = True) -> dict:
        out = {
            name: {
                "s": round(self.time_ms[name] / 1e3, 3),
                "calls": self.calls[name],
                "peak_gib": round(self.peak[name] / _GIB, 2),
                "peak_delta_gib": round(self.peak_delta[name] / _GIB, 2),
            }
            for name in sorted(self.time_ms, key=lambda n: -self.time_ms[n])
        }
        out["_global_peak_gib"] = round(self.global_peak / _GIB, 2)
        out["_global_peak_in"] = self.global_peak_owner
        if reset:
            self.time_ms.clear()
            self.calls.clear()
        return out


class StepLogger:
    """Per-denoising-step record. Created by the sampler when MAGI2_STEP_LOG or MAGI2_PROFILE is set."""

    def __init__(self, model: torch.nn.Module, device) -> None:
        self.device = torch.device(device)
        self.path = os.environ.get("MAGI2_STEP_LOG")
        self.modules = None
        if os.environ.get("MAGI2_PROFILE", "0") == "1":
            self.modules = ModuleProfiler(self.device)
            self.modules.install(model)
        self.step = 0
        self.t0 = None
        self.records: list[dict] = []
        if self.path:
            os.makedirs(os.path.dirname(os.path.abspath(self.path)), exist_ok=True)
            open(self.path, "w").close()

    @staticmethod
    def enabled() -> bool:
        return bool(os.environ.get("MAGI2_STEP_LOG")) or os.environ.get("MAGI2_PROFILE", "0") == "1"

    def begin(self) -> None:
        torch.cuda.synchronize(self.device)
        if self.modules is None:
            torch.cuda.reset_peak_memory_stats(self.device)
        self.t0 = time.perf_counter()

    def end(self, extra: dict | None = None) -> dict:
        from inference.infra.streaming.runtime import get_runtime

        torch.cuda.synchronize(self.device)
        rec = {
            "step": self.step,
            "wall_s": round(time.perf_counter() - self.t0, 3),
            "vram_alloc_gib": round(torch.cuda.memory_allocated(self.device) / _GIB, 2),
            "vram_reserved_gib": round(torch.cuda.memory_reserved(self.device) / _GIB, 2),
            **host_memory(),
        }
        if self.modules is None:
            rec["vram_peak_gib"] = round(torch.cuda.max_memory_allocated(self.device) / _GIB, 2)
        else:
            self.modules._fold()
            rec["modules"] = self.modules.summary()
            rec["vram_peak_gib"] = rec["modules"]["_global_peak_gib"]
        runtime = get_runtime()
        if runtime is not None:
            rec["stream"] = runtime.streamer.collect_stats().as_dict()
            runtime.streamer.reset_stats()
            if runtime.profile is not None:
                rec["moe_profile"] = runtime.profile.summary()
        if extra:
            rec.update(extra)
        self.records.append(rec)
        if self.path:
            with open(self.path, "a") as fh:
                fh.write(json.dumps(rec) + "\n")
        self.step += 1
        return rec
