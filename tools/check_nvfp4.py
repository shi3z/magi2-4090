"""Decode a few real NVFP4 experts and print sanity stats (no GPU needed)."""
import importlib.util
import json
import os
import sys

import torch
from safetensors import safe_open

CKPT = os.environ.get("MAGI2_CKPT_DIR", "ckpt/preview")
spec = importlib.util.spec_from_file_location(
    "nvfp4", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "inference", "infra", "checkpoint", "nvfp4.py"))
nvfp4 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(nvfp4)

index = json.load(open(os.path.join(CKPT, "model.safetensors.index.json")))["weight_map"]
layer = sys.argv[1] if len(sys.argv) > 1 else "0"
n_exp = int(sys.argv[2]) if len(sys.argv) > 2 else 4
for attr in nvfp4.EXPERT_ATTRS:
    base = f"block.layers.{layer}.mlp.moe_mlp.{attr}"
    shard = os.path.join(CKPT, index[f"{base}.weight"])
    with safe_open(shard, framework="pt") as h:
        packed = h.get_slice(f"{base}.weight")[:n_exp]
        scales = h.get_slice(f"{base}.weight_scale")[:n_exp]
        s2 = h.get_slice(f"{base}.weight_scale_2")[:n_exp]
        print(attr, "packed", tuple(packed.shape), "scales", tuple(scales.shape),
              scales.get_dtype() if hasattr(scales, "get_dtype") else "", "s2", tuple(s2.shape))
    w = nvfp4.dequant_experts(packed, scales, s2, out_dim=packed.shape[1], in_dim=packed.shape[2] * 2,
                              out_dtype=torch.float32)
    print(f"  decoded {tuple(w.shape)} finite={bool(torch.isfinite(w).all())} "
          f"std={w.std().item():.4g} absmax={w.abs().max().item():.4g} zeros={(w == 0).float().mean().item():.3f}")
