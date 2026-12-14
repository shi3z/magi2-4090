"""Compare the final latents of runs made with MAGI2_SAVE_LATENT_PATH.

A MoE layer's top-k routing flips under perturbations at fp32 rounding level, so two runs of
the *same* configuration already differ (the scatter-add in the MoE kernel is not ordered).
A change is therefore judged against that run-to-run difference, not against zero.

Usage:  python tools/compare_latents_4090.py REF.pt OTHER.pt [OTHER2.pt ...]
"""

from __future__ import annotations

import json
import sys

import torch


def compare(ref: torch.Tensor, other: torch.Tensor) -> dict:
    a, b = ref.float().flatten(), other.float().flatten()
    diff = b - a
    mse = float(diff.pow(2).mean())
    peak = float(a.abs().max())
    return {
        "rel_l2": float(diff.norm() / a.norm()),
        "cosine": float(torch.nn.functional.cosine_similarity(a, b, dim=0)),
        "max_abs": float(diff.abs().max()),
        "ref_rms": float(a.pow(2).mean().sqrt()),
        "psnr_db": float(10 * torch.log10(torch.tensor(peak * peak / mse))) if mse > 0 else float("inf"),
    }


def main() -> None:
    ref = torch.load(sys.argv[1], map_location="cpu")
    for path in sys.argv[2:]:
        other = torch.load(path, map_location="cpu")
        print(json.dumps({"ref": sys.argv[1], "other": path, "shape": list(ref.shape), **compare(ref, other)}))


if __name__ == "__main__":
    main()
