"""Layer-by-layer streaming of NVFP4 MoE experts to a single GPU.

Only the MoE layers that are about to run have their experts on the GPU.  A small ring
of GPU byte buffers (``MAGI2_STREAM_BUFFERS``, default 2) holds whole layers in NVFP4:

    slot A: layer being computed            slot B: next layer, in flight

Ordering is enforced on the GPU, not by blocking the CPU:

  * every transfer runs on a dedicated copy stream and ends with a ``ready`` event;
    the compute stream ``wait_event(ready)`` before any kernel touches the slot, so
    weights are never read before they have fully arrived;
  * after the last kernel that reads a slot is enqueued, a ``free`` event is recorded
    on the compute stream; the copy stream ``wait_event(free)`` before overwriting the
    slot, so a buffer is never overwritten while a kernel still reads it.

Layers are requested strictly in execution order and the order wraps, so the first MoE
layer of the next forward pass is prefetched while the tail of the current one (the
last dense layers, the sampler update) is still running.
"""

from __future__ import annotations

import os
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field

import torch

from inference.infra.checkpoint.nvfp4 import EXPERT_ATTRS
from inference.infra.streaming.nvfp4_gpu import check_tileable
from inference.infra.streaming.nvfp4_store import LayerBlob, NVFP4ExpertStore


@dataclass
class LayerViews:
    """GPU views of one layer's NVFP4 data, valid between acquire() and release()."""

    layer_idx: int
    packed: dict[str, torch.Tensor]  # attr -> flat U8 [E * out * in/2]
    scales: dict[str, torch.Tensor]  # attr -> flat U8 (E4M3 bits) [E * out * in/16]
    scale2: dict[str, torch.Tensor]  # attr -> F32 [E]
    dims: dict[str, tuple[int, int, int]]  # attr -> (E, out, in)


@dataclass(eq=False)  # identity comparison: fields hold tensors
class _Slot:
    buf: torch.Tensor
    layer: int | None = None
    ready: torch.cuda.Event | None = None
    free: torch.cuda.Event | None = None
    pending: Future | None = None  # staged modes: the worker job that issues the H2D copy
    stage: torch.Tensor | None = None  # staged modes: pinned staging buffer of this slot
    seq: int = -1  # issue order of the layer held; lower = older


@dataclass
class StreamStats:
    transfers: int = 0
    bytes: int = 0
    transfer_ms: float = 0.0  # sum of H2D durations on the copy stream
    stall_ms: float = 0.0  # time the compute stream sat waiting for weights
    stage_ms: float = 0.0  # host pageable -> pinned staging copies (staged modes)
    cold: int = 0  # acquires that found nothing prefetched
    _open: list = field(default_factory=list, repr=False)

    def as_dict(self) -> dict:
        gbps = self.bytes / (self.transfer_ms / 1e3) / 1e9 if self.transfer_ms > 0 else 0.0
        overlap = 1.0 - self.stall_ms / self.transfer_ms if self.transfer_ms > 0 else 0.0
        return {
            "transfers": self.transfers,
            "gib": round(self.bytes / 2**30, 2),
            "transfer_s": round(self.transfer_ms / 1e3, 3),
            "h2d_gbps": round(gbps, 2),
            "stall_s": round(self.stall_ms / 1e3, 3),
            "overlap_ratio": round(overlap, 4),
            "stage_s": round(self.stage_ms / 1e3, 3),
            "cold": self.cold,
        }


class MoELayerStreamer:
    def __init__(
        self,
        store: NVFP4ExpertStore,
        device: torch.device | str,
        num_buffers: int | None = None,
        profile: bool | None = None,
    ) -> None:
        self.store = store
        self.device = torch.device(device)
        self.order = list(store.layer_order)
        self._pos = {layer: i for i, layer in enumerate(self.order)}
        n = int(num_buffers or os.environ.get("MAGI2_STREAM_BUFFERS", "2"))
        if n < 1:
            raise ValueError("MAGI2_STREAM_BUFFERS must be >= 1")
        self.num_buffers = min(n, len(self.order))
        self.profile = bool(int(os.environ.get("MAGI2_STREAM_PROFILE", "1"))) if profile is None else profile
        self.copy_stream = torch.cuda.Stream(self.device)
        self.staged = store.host_mode != "pinned"
        self.slots = [
            _Slot(buf=torch.empty(store.max_blob_bytes, dtype=torch.uint8, device=self.device))
            for _ in range(self.num_buffers)
        ]
        if self.staged:
            for slot in self.slots:
                slot.stage = torch.empty(store.max_blob_bytes, dtype=torch.uint8, pin_memory=True)
            self._worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="magi2-stage")
        self._seq = 0
        self._slot_of: dict[int, int] = {}
        self._in_use: int | None = None
        self._lock = threading.Lock()
        self.stats = StreamStats()
        # Per-expert scales are tiny (36 layers * 3 * 3072 fp32 = 1.3 MB): keep them resident.
        self.scale2 = {
            layer: {a: store.blobs[layer].scale2[a].to(self.device) for a in EXPERT_ATTRS} for layer in self.order
        }
        self.dims = {layer: {a: store.blobs[layer].dims(a) for a in EXPERT_ATTRS} for layer in self.order}
        for layer in self.order:
            for a in EXPERT_ATTRS:
                _, out_dim, in_dim = self.dims[layer][a]
                check_tileable(out_dim, in_dim)

    # -- transfers ----------------------------------------------------------------

    def _issue_copy(self, slot: _Slot, blob: LayerBlob, src: torch.Tensor) -> torch.cuda.Event:
        """Enqueue one H2D copy of a whole layer on the copy stream; returns its ready event."""
        with torch.cuda.stream(self.copy_stream):
            if slot.free is not None:
                self.copy_stream.wait_event(slot.free)  # do not overwrite a slot still being read
            start = torch.cuda.Event(enable_timing=self.profile)
            start.record(self.copy_stream)
            slot.buf[: blob.nbytes].copy_(src[: blob.nbytes], non_blocking=True)
            ready = torch.cuda.Event(enable_timing=self.profile)
            ready.record(self.copy_stream)
        if self.profile:
            with self._lock:
                self.stats._open.append(("xfer", start, ready, blob.nbytes))
        return ready

    def _pick_slot(self, protect: int | None) -> _Slot:
        """An empty slot if there is one, else the oldest slot that is not in use."""
        empty = [s for s in self.slots if s.layer is None]
        if empty:
            return min(empty, key=lambda s: s.seq)
        busy = {self._in_use, protect}
        candidates = [s for s in self.slots if s.layer not in busy]
        if not candidates:
            raise RuntimeError("streamer: no slot can be reused (all in use)")
        victim = min(candidates, key=lambda s: s.seq)
        self._slot_of.pop(victim.layer, None)
        return victim

    def prefetch(self, layer: int, protect: int | None = None) -> None:
        """Start moving ``layer`` to the GPU unless it is already there or in flight."""
        if layer in self._slot_of:
            return
        slot = self._pick_slot(protect)
        slot.layer = layer
        slot.seq = self._seq
        self._seq += 1
        self._slot_of[layer] = self.slots.index(slot)
        blob = self.store.blobs[layer]
        if not self.staged:
            slot.ready = self._issue_copy(slot, blob, blob.host)
            return

        prev_pending, prev_ready = slot.pending, slot.ready

        def job() -> torch.cuda.Event:
            if prev_pending is not None:
                prev_pending.result()
            if prev_ready is not None:
                prev_ready.synchronize()  # the previous H2D out of this staging buffer is done
            t0 = time.perf_counter()
            slot.stage[: blob.nbytes].copy_(blob.host[: blob.nbytes])
            with self._lock:
                self.stats.stage_ms += (time.perf_counter() - t0) * 1e3
            return self._issue_copy(slot, blob, slot.stage)

        slot.ready = None
        slot.pending = self._worker.submit(job)

    def acquire(self, layer: int) -> LayerViews:
        """Views of ``layer`` on the GPU. Kernels enqueued after this call see complete weights."""
        if self._in_use is not None:
            raise RuntimeError(f"streamer: layer {self._in_use} was not released")
        if layer not in self._slot_of:
            self.stats.cold += 1
            self.prefetch(layer)
        pos = self._pos[layer]
        for k in range(1, self.num_buffers):  # fill the other slots with the layers that follow
            self.prefetch(self.order[(pos + k) % len(self.order)], protect=layer)
        slot = self.slots[self._slot_of[layer]]
        if slot.pending is not None:
            slot.ready = slot.pending.result()
            slot.pending = None
        compute = torch.cuda.current_stream(self.device)
        if self.profile:
            a = torch.cuda.Event(enable_timing=True)
            a.record(compute)
        compute.wait_event(slot.ready)
        if self.profile:
            b = torch.cuda.Event(enable_timing=True)
            b.record(compute)
            with self._lock:
                self.stats._open.append(("stall", a, b, 0))
        self._in_use = layer
        blob = self.store.blobs[layer]
        packed, scales = {}, {}
        for attr in EXPERT_ATTRS:
            w, s = blob.spans[attr]["weight"], blob.spans[attr]["weight_scale"]
            packed[attr] = slot.buf[w.offset : w.offset + w.nbytes]
            scales[attr] = slot.buf[s.offset : s.offset + s.nbytes]
        return LayerViews(layer, packed, scales, self.scale2[layer], self.dims[layer])

    def release(self, layer: int) -> None:
        """Call after the last kernel reading ``layer`` is enqueued; starts the next prefetch."""
        if self._in_use != layer:
            raise RuntimeError(f"streamer: release({layer}) but layer {self._in_use} is in use")
        slot = self.slots[self._slot_of[layer]]
        slot.free = torch.cuda.Event()
        slot.free.record(torch.cuda.current_stream(self.device))
        self._in_use = None
        if len(self.order) > self.num_buffers:
            # Hand this slot to the layer num_buffers ahead; its copy waits on ``free`` above.
            self._slot_of.pop(layer, None)
            slot.layer = None
            self.prefetch(self.order[(self._pos[layer] + self.num_buffers) % len(self.order)])

    # -- bookkeeping --------------------------------------------------------------

    def collect_stats(self) -> StreamStats:
        """Fold finished timing events into the totals. Synchronizes; call between steps."""
        if not self.profile:
            return self.stats
        torch.cuda.synchronize(self.device)
        with self._lock:
            pending, self.stats._open = self.stats._open, []
        keep = []
        for kind, a, b, nbytes in pending:
            if not (a.query() and b.query()):
                keep.append((kind, a, b, nbytes))
                continue
            ms = a.elapsed_time(b)
            if kind == "xfer":
                self.stats.transfers += 1
                self.stats.bytes += nbytes
                self.stats.transfer_ms += ms
            else:
                self.stats.stall_ms += ms
        with self._lock:
            self.stats._open.extend(keep)
        return self.stats

    def reset_stats(self) -> None:
        self.collect_stats()
        open_events = self.stats._open
        self.stats = StreamStats()
        self.stats._open = open_events

    def gpu_bytes(self) -> int:
        return sum(s.buf.numel() for s in self.slots)

    def drop_gpu_buffers(self) -> None:
        """Free the GPU ring (e.g. before VAE decode). The next acquire reloads cold."""
        torch.cuda.synchronize(self.device)
        for slot in self.slots:
            if slot.pending is not None:
                slot.pending.result()
        self.copy_stream.synchronize()
        self._slot_of.clear()
        for slot in self.slots:
            slot.layer = slot.ready = slot.free = slot.pending = None
            slot.buf = torch.empty(0, dtype=torch.uint8, device=self.device)

    def restore_gpu_buffers(self) -> None:
        if self.slots[0].buf.numel() != 0:
            return
        for slot in self.slots:
            if slot.buf.numel() == 0:
                slot.buf = torch.empty(self.store.max_blob_bytes, dtype=torch.uint8, device=self.device)
