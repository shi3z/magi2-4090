"""Host-side storage of NVFP4 MoE expert weights for single-GPU streaming.

The NVFP4 checkpoint keeps one MoE layer per safetensors shard: three packed
weight tensors, three block-scale tensors and three per-expert scales, laid out
back to back.  This module keeps each layer as ONE contiguous byte blob, still
in NVFP4 (4.5 bits per weight, about 1.7 GB per layer), so that a layer goes to
the GPU with a single host-to-device copy.  Nothing is expanded to bf16 or FP8
on the host.

Host placement (``MAGI2_STREAM_HOST``):

  pinned   every layer lives in page-locked memory; H2D needs no staging copy.
  staged   layers stay pageable (read into RAM) and are copied into a small
           ring of pinned staging buffers right before their transfer.
  mmap     as ``staged`` but the pageable copy is the page cache (np.memmap),
           for hosts whose RAM cannot hold the whole stack.
  auto     ``pinned`` when MemAvailable covers the stack plus a reserve
           (``MAGI2_STREAM_RAM_RESERVE_GB``, default 16), else ``staged`` when
           it covers the stack, else ``mmap``.
"""

from __future__ import annotations

import json
import os
import re
import struct
import time
from dataclasses import dataclass, field

import numpy as np
import torch

from inference.infra.checkpoint.nvfp4 import EXPERT_ATTRS, NVFP4_MANIFEST

_LAYER_RE = re.compile(r"^block\.layers\.(\d+)\.mlp\.moe_mlp\.(W_gate|W_up|W_down)\.(weight|weight_scale|weight_scale_2)$")
_READ_CHUNK = 64 << 20


@dataclass
class TensorSpan:
    offset: int  # byte offset inside the layer blob
    shape: tuple[int, ...]
    dtype: str

    @property
    def nbytes(self) -> int:
        n = 1
        for s in self.shape:
            n *= s
        return n * (4 if self.dtype == "F32" else 1)


@dataclass
class LayerBlob:
    layer_idx: int
    path: str
    file_offset: int  # absolute offset of the blob in the shard
    nbytes: int
    # spans[attr][field], attr in EXPERT_ATTRS, field in weight / weight_scale / weight_scale_2
    spans: dict[str, dict[str, TensorSpan]] = field(default_factory=dict)
    host: torch.Tensor | None = None  # uint8 [nbytes]; pinned, pageable, or a memmap view
    scale2: dict[str, torch.Tensor] = field(default_factory=dict)  # fp32 [E], host copies

    def dims(self, attr: str) -> tuple[int, int, int]:
        """(num_experts, out_dim, in_dim) of one packed tensor."""
        e, out, in_half = self.spans[attr]["weight"].shape
        return e, out, in_half * 2


def _read_header(path: str) -> tuple[dict, int]:
    with open(path, "rb") as fh:
        (n,) = struct.unpack("<Q", fh.read(8))
        header = json.loads(fh.read(n))
    header.pop("__metadata__", None)
    return header, 8 + n


def _mem_available_gb() -> float:
    with open("/proc/meminfo") as fh:
        for line in fh:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / 2**20
    return 0.0


def _readinto(path: str, offset: int, dest: np.ndarray, drop_cache: bool) -> None:
    """Fill ``dest`` (uint8, contiguous) from ``path`` without an intermediate copy."""
    view = memoryview(dest)
    done = 0
    total = dest.nbytes
    fd = os.open(path, os.O_RDONLY)
    try:
        while done < total:
            got = os.preadv(fd, [view[done : min(done + _READ_CHUNK, total)]], offset + done)
            if got <= 0:
                raise IOError(f"short read from {path} at {offset + done}")
            done += got
        if drop_cache:
            # The bytes now live in our own buffer; let the kernel drop its copy.
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    finally:
        os.close(fd)


class NVFP4ExpertStore:
    """All MoE layers of an NVFP4 checkpoint, one contiguous blob per layer."""

    def __init__(self, checkpoint_dir: str, host_mode: str | None = None, layers: list[int] | None = None,
                 verbose: bool = True, load: bool = True) -> None:
        if not os.path.exists(os.path.join(checkpoint_dir, NVFP4_MANIFEST)):
            raise FileNotFoundError(
                f"{checkpoint_dir} is not an NVFP4 checkpoint (no {NVFP4_MANIFEST}); MoE streaming needs one"
            )
        self.checkpoint_dir = checkpoint_dir
        self.blobs: dict[int, LayerBlob] = {}
        self._index(layers)
        self.layer_order = sorted(self.blobs)
        self.total_bytes = sum(b.nbytes for b in self.blobs.values())
        self.max_blob_bytes = max(b.nbytes for b in self.blobs.values())
        self._requested_host_mode = host_mode
        self.host_mode = "unloaded"
        self.load_seconds = 0.0
        self.verbose = verbose
        if load:
            self.load()

    @property
    def loaded(self) -> bool:
        return self.host_mode != "unloaded"

    def load(self) -> None:
        """Bring every layer into host memory (the placement is decided now, from free RAM)."""
        if self.loaded:
            return
        self.host_mode = self._resolve_host_mode(self._requested_host_mode)
        self._load(self.verbose)

    def unload(self) -> None:
        """Drop the host copies (e.g. to make room for the text encoder)."""
        for blob in self.blobs.values():
            blob.host = None
        self.host_mode = "unloaded"
        import gc

        gc.collect()

    # -- indexing -----------------------------------------------------------------

    def _index(self, layers: list[int] | None) -> None:
        with open(os.path.join(self.checkpoint_dir, "model.safetensors.index.json")) as fh:
            weight_map = json.load(fh)["weight_map"]
        by_layer: dict[int, set[str]] = {}
        for key, shard in weight_map.items():
            m = _LAYER_RE.match(key)
            if m and (layers is None or int(m.group(1)) in layers):
                by_layer.setdefault(int(m.group(1)), set()).add(shard)
        if not by_layer:
            raise KeyError("no NVFP4 expert tensors found in the checkpoint index")
        for layer_idx, shards in sorted(by_layer.items()):
            if len(shards) != 1:
                raise ValueError(f"layer {layer_idx} expert tensors span {len(shards)} shards; expected one")
            path = os.path.join(self.checkpoint_dir, next(iter(shards)))
            header, data_start = _read_header(path)
            entries = {}
            for key, meta in header.items():
                m = _LAYER_RE.match(key)
                if m and int(m.group(1)) == layer_idx:
                    entries[(m.group(2), m.group(3))] = meta
            lo = min(meta["data_offsets"][0] for meta in entries.values())
            hi = max(meta["data_offsets"][1] for meta in entries.values())
            blob = LayerBlob(layer_idx=layer_idx, path=path, file_offset=data_start + lo, nbytes=hi - lo)
            for attr in EXPERT_ATTRS:
                blob.spans[attr] = {}
                for fld in ("weight", "weight_scale", "weight_scale_2"):
                    meta = entries[(attr, fld)]
                    blob.spans[attr][fld] = TensorSpan(meta["data_offsets"][0] - lo, tuple(meta["shape"]), meta["dtype"])
                if blob.spans[attr]["weight"].dtype != "U8" or blob.spans[attr]["weight_scale"].dtype != "F8_E4M3":
                    raise TypeError(f"unexpected NVFP4 dtypes for layer {layer_idx} {attr}")
            self.blobs[layer_idx] = blob

    def _resolve_host_mode(self, host_mode: str | None) -> str:
        mode = (host_mode or os.environ.get("MAGI2_STREAM_HOST") or "auto").strip().lower()
        if mode != "auto":
            if mode not in ("pinned", "staged", "mmap"):
                raise ValueError(f"MAGI2_STREAM_HOST={mode!r}: expected auto|pinned|staged|mmap")
            return mode
        need = self.total_bytes / 2**30
        avail = _mem_available_gb()
        reserve = float(os.environ.get("MAGI2_STREAM_RAM_RESERVE_GB", "16"))
        if avail >= need + reserve:
            return "pinned"
        if avail >= need + 4:
            return "staged"
        return "mmap"

    # -- loading ------------------------------------------------------------------

    def _load(self, verbose: bool) -> None:
        t0 = time.perf_counter()
        drop_cache = os.environ.get("MAGI2_STREAM_DROP_PAGECACHE", "1") != "0"
        for i, layer_idx in enumerate(self.layer_order):
            blob = self.blobs[layer_idx]
            if self.host_mode == "mmap":
                mm = np.memmap(blob.path, dtype=np.uint8, mode="r", offset=blob.file_offset, shape=(blob.nbytes,))
                blob.host = torch.from_numpy(mm)  # read-only view; only ever copied from
            else:
                blob.host = torch.empty(blob.nbytes, dtype=torch.uint8, pin_memory=self.host_mode == "pinned")
                _readinto(blob.path, blob.file_offset, blob.host.numpy(), drop_cache)
            for attr in EXPERT_ATTRS:
                if attr in blob.scale2:
                    continue
                span = blob.spans[attr]["weight_scale_2"]
                raw = blob.host[span.offset : span.offset + span.nbytes]
                # tobytes() copies, so the fp32 view is aligned whatever the span offset is.
                blob.scale2[attr] = torch.from_numpy(np.frombuffer(raw.numpy().tobytes(), dtype=np.float32).copy())
            if verbose and (i % 6 == 5 or i == len(self.layer_order) - 1):
                dt = time.perf_counter() - t0
                done = sum(self.blobs[l].nbytes for l in self.layer_order[: i + 1])
                print(f"[magi2 stream] host load {i + 1}/{len(self.layer_order)} layers, "
                      f"{done / 2**30:.1f} GiB in {dt:.0f}s ({done / dt / 1e9:.2f} GB/s), mode={self.host_mode}",
                      flush=True)
        self.load_seconds = time.perf_counter() - t0

    def describe(self) -> dict:
        return {
            "layers": len(self.layer_order),
            "total_gib": round(self.total_bytes / 2**30, 2),
            "max_layer_gib": round(self.max_blob_bytes / 2**30, 3),
            "host_mode": self.host_mode,
            "load_seconds": round(self.load_seconds, 1),
        }
