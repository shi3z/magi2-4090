"""Build and load mh_moe_chunk_fwd.cu as a plain shared library.

The kernel uses nothing from PyTorch: it is compiled with nvcc alone (a few seconds, a few
hundred MB of RAM) and launched through ctypes with raw device pointers and the current
PyTorch stream.  The library is cached under ``MAGI2_CUDA_KERNEL_CACHE`` (default
``~/.cache/magi2/cuda_kernels``), keyed by the source, the flags and the compiler version.
"""

from __future__ import annotations

import ctypes
import hashlib
import os
import shutil
import subprocess
from pathlib import Path

import torch

_SRC = Path(__file__).with_name("mh_moe_chunk_fwd.cu")
_LIB = None
_ERR: str | None = None


def _find_nvcc() -> str | None:
    for root in (os.environ.get("CUDA_HOME"), os.environ.get("CUDA_PATH"), "/usr/local/cuda"):
        if root and os.access(os.path.join(root, "bin", "nvcc"), os.X_OK):
            return os.path.join(root, "bin", "nvcc")
    return shutil.which("nvcc")


def _build() -> ctypes.CDLL:
    major, minor = torch.cuda.get_device_capability()
    if (major, minor) < (8, 0):
        raise RuntimeError(f"the CUDA MoE kernel needs bf16 tensor cores (sm_80+), found sm_{major}{minor}")
    nvcc = _find_nvcc()
    if nvcc is None:
        raise RuntimeError("nvcc not found (set CUDA_HOME)")
    version = subprocess.run([nvcc, "--version"], capture_output=True, text=True, check=True).stdout
    flags = ["-O3", "-std=c++17", f"-arch=sm_{major}{minor}", "-shared", "-Xcompiler", "-fPIC"]
    key = hashlib.sha256(_SRC.read_bytes() + " ".join(flags).encode() + version.encode()).hexdigest()[:16]
    cache = Path(os.environ.get("MAGI2_CUDA_KERNEL_CACHE", Path.home() / ".cache" / "magi2" / "cuda_kernels"))
    cache.mkdir(parents=True, exist_ok=True)
    lib_path = cache / f"mh_moe_chunk_fwd_{key}.so"
    if not lib_path.exists():
        tmp = cache / f".{lib_path.name}.{os.getpid()}"
        proc = subprocess.run([nvcc, *flags, "-o", str(tmp), str(_SRC)], capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(f"nvcc failed building {_SRC.name}:\n{proc.stderr[-2000:]}")
        os.replace(tmp, lib_path)
    lib = ctypes.CDLL(str(lib_path))
    ptr, i64, i32 = ctypes.c_void_p, ctypes.c_int64, ctypes.c_int32
    lib.mh_moe_chunk_fwd_launch.argtypes = [ptr] * 9 + [i64] * 4 + [i32] * 5 + [ptr]
    lib.mh_moe_chunk_fwd_launch.restype = ctypes.c_int
    lib.mh_moe_chunk_fwd_dims.argtypes = [ctypes.c_int]
    lib.mh_moe_nvfp4_fwd_launch.argtypes = [ptr] * 15 + [i64] * 4 + [i32] * 5 + [ptr]
    lib.mh_moe_nvfp4_fwd_launch.restype = ctypes.c_int
    return lib


def load_moe_kernel() -> ctypes.CDLL:
    """The loaded library; builds it on first call.  Raises RuntimeError if it cannot be built."""
    global _LIB, _ERR
    if _LIB is None:
        if _ERR is not None:
            raise RuntimeError(_ERR)
        try:
            _LIB = _build()
        except Exception as exc:  # noqa: BLE001 - remembered so that a broken build is reported once
            _ERR = f"{type(exc).__name__}: {exc}"
            raise RuntimeError(_ERR) from exc
    return _LIB


def cuda_moe_available() -> tuple[bool, str]:
    try:
        load_moe_kernel()
        return True, ""
    except RuntimeError as exc:
        return False, str(exc)
