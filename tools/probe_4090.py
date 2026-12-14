"""Hardware probe for the single-GPU (RTX 4090) port.

Measures what the streaming design depends on, instead of assuming it:

  * GPU, free VRAM, compute capability, PCIe link (idle and under load)
  * host RAM, CUDA / PyTorch / Triton versions
  * whether FP8 can be *computed* on this GPU (only through torch._scaled_mm / cuBLASLt)
  * disk sequential read bandwidth (optional, needs a file)
  * host-to-device bandwidth: pageable / pinned / pinned-async, by transfer size
  * host memcpy bandwidth (bounds any pageable -> pinned staging copy)
  * overlap of an H2D copy with a GEMM running on another stream

Usage:
  python tools/probe_4090.py [--file /path/to/large/file] [--json out.json]
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import subprocess
import threading
import time

import torch


def _sh(cmd: str) -> str:
    try:
        return subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=20).stdout.strip()
    except Exception as exc:  # pragma: no cover - diagnostics only
        return f"<{exc}>"


def pcie_link() -> dict:
    """Current / max link from sysfs for the first NVIDIA VGA device."""
    for dev in glob.glob("/sys/bus/pci/devices/*"):
        try:
            if open(f"{dev}/vendor").read().strip() != "0x10de":
                continue
            if not open(f"{dev}/class").read().strip().startswith("0x03"):
                continue
            return {
                "bdf": os.path.basename(dev),
                "current_speed": open(f"{dev}/current_link_speed").read().strip(),
                "current_width": open(f"{dev}/current_link_width").read().strip(),
                "max_speed": open(f"{dev}/max_link_speed").read().strip(),
                "max_width": open(f"{dev}/max_link_width").read().strip(),
            }
        except OSError:
            continue
    return {}


def system_info() -> dict:
    info = {
        "gpu": _sh("nvidia-smi --query-gpu=name,memory.total,memory.free,driver_version,"
                   "pcie.link.gen.current,pcie.link.gen.max,pcie.link.width.current --format=csv,noheader"),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "capability": torch.cuda.get_device_capability(0),
        "pcie_idle": pcie_link(),
        "cpu": _sh("lscpu | grep 'Model name' | sed 's/.*: *//'"),
        "threads": os.cpu_count(),
        "mem": _sh("free -g | sed -n 2p"),
        "memlock_ulimit": _sh("ulimit -l"),
    }
    try:
        import triton

        info["triton"] = triton.__version__
    except ImportError:
        info["triton"] = None
    free, total = torch.cuda.mem_get_info()
    info["vram_free_gb"] = round(free / 2**30, 2)
    info["vram_total_gb"] = round(total / 2**30, 2)
    return info


def fp8_compute_support() -> dict:
    """FP8 is a storage dtype in PyTorch; check which ops actually exist for it on this GPU."""
    out = {}
    a = torch.randn(256, 256, device="cuda")
    try:
        q = a.to(torch.float8_e4m3fn)
        out["cast_to_fp8"] = True
    except Exception as exc:
        out["cast_to_fp8"] = f"no: {type(exc).__name__}"
        return out
    for name, fn in (
        ("matmul_fp8", lambda: q @ q),
        ("mul_fp8", lambda: q * q),
        ("fp8_to_bf16", lambda: q.to(torch.bfloat16)),
    ):
        try:
            fn()
            out[name] = True
        except Exception as exc:
            out[name] = f"no: {type(exc).__name__}: {str(exc)[:80]}"
    try:
        import triton
        import triton.language as tl

        out["triton_has_fp8_dtype"] = any(hasattr(tl, n) for n in ("float8e4nv", "float8_e4m3fn", "float8e4b8"))
    except ImportError:
        pass
    # torch.matmul rejects FP8 on every GPU.  The FP8 GEMM entry point is cuBLASLt through
    # torch._scaled_mm, which works on sm_89 (measured 387 TFLOP/s on an RTX 4090).
    try:
        one = torch.tensor(1.0, device=a.device)
        b = a.t().contiguous().to(torch.float8_e4m3fn).t()
        torch._scaled_mm(q, b, scale_a=one, scale_b=one, out_dtype=torch.bfloat16)
        out["scaled_mm_fp8"] = True
    except Exception as exc:  # noqa: BLE001
        out["scaled_mm_fp8"] = f"no: {type(exc).__name__}: {str(exc)[:80]}"
    out["note"] = (
        "FP8 GEMM exists iff scaled_mm_fp8 is True.  It needs both operands in FP8, so it is "
        "an approximation of the bf16 path and is not used by the 4090 port."
    )
    return out


def _sync():
    torch.cuda.synchronize()


def h2d_bandwidth(sizes_mb=(1, 16, 256, 1700)) -> list[dict]:
    rows = []
    for mb in sizes_mb:
        n = mb * 2**20
        dst = torch.empty(n, dtype=torch.uint8, device="cuda")
        pageable = torch.empty(n, dtype=torch.uint8)
        pageable.random_(0, 255)
        pinned = torch.empty(n, dtype=torch.uint8).pin_memory()
        pinned.copy_(pageable)
        reps = max(3, min(50, int(4000 / mb)))
        row = {"size_mb": mb, "reps": reps}
        for label, src, nb in (("pageable", pageable, False), ("pinned", pinned, False), ("pinned_async", pinned, True)):
            dst.copy_(src)
            _sync()
            t0 = time.perf_counter()
            for _ in range(reps):
                dst.copy_(src, non_blocking=nb)
            _sync()
            dt = time.perf_counter() - t0
            row[f"{label}_gbps"] = round(n * reps / dt / 1e9, 2)
        rows.append(row)
        del dst, pageable, pinned
    return rows


def memcpy_bandwidth(mb: int = 1700) -> dict:
    n = mb * 2**20
    a = torch.empty(n, dtype=torch.uint8)
    a.random_(0, 255)
    b = torch.empty(n, dtype=torch.uint8)
    b.copy_(a)
    out = {}
    for threads in (1, 4, 8, 16):
        torch.set_num_threads(threads)
        t0 = time.perf_counter()
        for _ in range(3):
            b.copy_(a)
        out[f"memcpy_{threads}t_gbps"] = round(n * 3 / (time.perf_counter() - t0) / 1e9, 2)
    torch.set_num_threads(os.cpu_count() or 8)
    return out


def overlap(mb: int = 1700) -> dict:
    """Run a bf16 GEMM loop on the default stream while an H2D copy runs on a second stream."""
    n = mb * 2**20
    pinned = torch.empty(n, dtype=torch.uint8).pin_memory()
    pinned.random_(0, 255)
    dst = torch.empty(n, dtype=torch.uint8, device="cuda")
    a = torch.randn(8192, 8192, device="cuda", dtype=torch.bfloat16)
    side = torch.cuda.Stream()

    def gemm(iters):
        for _ in range(iters):
            a @ a

    gemm(3)
    _sync()
    t0 = time.perf_counter()
    gemm(20)
    _sync()
    t_gemm = time.perf_counter() - t0

    reps = 6
    t0 = time.perf_counter()
    for _ in range(reps):
        dst.copy_(pinned, non_blocking=True)
    _sync()
    t_copy = time.perf_counter() - t0

    link_during = {}

    def sample_link():
        time.sleep(0.15)
        link_during.update(pcie_link())

    th = threading.Thread(target=sample_link)
    th.start()
    t0 = time.perf_counter()
    with torch.cuda.stream(side):
        for _ in range(reps):
            dst.copy_(pinned, non_blocking=True)
    gemm(20)
    _sync()
    side.synchronize()
    t_both = time.perf_counter() - t0
    th.join()
    # 1.0 = fully overlapped (wall time == max), 0.0 = fully serial (wall time == sum).
    ratio = (t_gemm + t_copy - t_both) / min(t_gemm, t_copy)
    return {
        "gemm_s": round(t_gemm, 3),
        "copy_s": round(t_copy, 3),
        "copy_gbps": round(n * reps / t_copy / 1e9, 2),
        "both_s": round(t_both, 3),
        "overlap_ratio": round(ratio, 3),
        "pcie_under_load": link_during,
    }


def disk_read(path: str, gb: float = 4.0) -> dict:
    """Sequential read; drops nothing from the page cache, so report whether it looked cached."""
    size = os.path.getsize(path)
    want = int(min(size, gb * 1e9))
    buf = bytearray(64 * 2**20)
    t0 = time.perf_counter()
    done = 0
    with open(path, "rb", buffering=0) as fh:
        while done < want:
            got = fh.readinto(buf)
            if not got:
                break
            done += got
    dt = time.perf_counter() - t0
    gbps = done / dt / 1e9
    return {
        "file": path,
        "read_gb": round(done / 1e9, 2),
        "gbps": round(gbps, 2),
        "rotational": _sh("lsblk -d -o NAME,ROTA,MODEL,TRAN | grep -v loop"),
        "note": "above ~1 GB/s on a SATA disk means the page cache served the read",
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", help="large file for a sequential read test")
    ap.add_argument("--json", help="write results here")
    args = ap.parse_args()

    res = {"system": system_info()}
    print(json.dumps(res["system"], indent=1))
    res["fp8"] = fp8_compute_support()
    print("fp8:", json.dumps(res["fp8"], indent=1))
    res["memcpy"] = memcpy_bandwidth()
    print("memcpy:", res["memcpy"])
    res["h2d"] = h2d_bandwidth()
    for row in res["h2d"]:
        print("h2d:", row)
    res["overlap"] = overlap()
    print("overlap:", res["overlap"])
    if args.file:
        res["disk"] = disk_read(args.file)
        print("disk:", res["disk"])
    if args.json:
        os.makedirs(os.path.dirname(os.path.abspath(args.json)), exist_ok=True)
        with open(args.json, "w") as fh:
            json.dump(res, fh, indent=1)


if __name__ == "__main__":
    main()
