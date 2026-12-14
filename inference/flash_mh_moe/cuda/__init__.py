"""Hand-written CUDA kernels for the single-GPU MoE path, built on first use with nvcc."""

from inference.flash_mh_moe.cuda.loader import cuda_moe_available, load_moe_kernel

__all__ = ["cuda_moe_available", "load_moe_kernel"]
