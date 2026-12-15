#!/usr/bin/env python3
"""Table for a --sweep output directory: time, block evaluations, and each clip against a reference.

  python tools/compare_sweep_4090.py output_4090/sweep1 --ref output_4090/sweep1/rec100

Video: PSNR / SSIM of the decoded frames against the reference clip (ffmpeg).  Audio: mean and
peak level, and the PSNR of the waveform against the reference's.  Latent: relative L2 of the
final video latent.  Two runs of the *same* settings already differ (about 30 dB / 0.94 at
100 steps), so read the numbers against that floor, not against infinity.
"""
import argparse
import json
import os
import re
import subprocess
import sys


def _ff(args: list[str]) -> str:
    return subprocess.run(["ffmpeg", "-hide_banner", "-nostats", *args], capture_output=True, text=True).stderr


def video_metrics(path: str, ref: str) -> dict:
    out = _ff(["-i", path, "-i", ref, "-lavfi", "[0:v][1:v]psnr;[0:v][1:v]ssim", "-an", "-f", "null", "-"])
    psnr = re.search(r"PSNR.*average:([0-9.]+|inf)", out)
    ssim = re.search(r"SSIM.*All:([0-9.]+)", out)
    return {"psnr": float(psnr.group(1)) if psnr else None, "ssim": float(ssim.group(1)) if ssim else None}


def audio_metrics(path: str, ref: str | None) -> dict:
    out = _ff(["-i", path, "-af", "volumedetect", "-vn", "-f", "null", "-"])
    mean = re.search(r"mean_volume: (-?[0-9.]+)", out)
    peak = re.search(r"max_volume: (-?[0-9.]+)", out)
    res = {"mean_db": float(mean.group(1)) if mean else None, "max_db": float(peak.group(1)) if peak else None}
    if ref:
        import numpy as np

        def pcm(p):
            raw = subprocess.run(["ffmpeg", "-v", "error", "-i", p, "-vn", "-ac", "1", "-ar", "16000", "-f", "f32le", "-"],
                                 capture_output=True).stdout
            return np.frombuffer(raw, dtype=np.float32)

        a, b = pcm(path), pcm(ref)
        n = min(len(a), len(b))
        if n:
            a, b = a[:n], b[:n]
            res["wave_snr_db"] = round(float(10 * np.log10((b**2).sum() / max(((a - b) ** 2).sum(), 1e-20))), 2)
            # envelope correlation: 50 ms RMS frames, robust to phase
            f = 800
            ea = np.sqrt((a[: n // f * f].reshape(-1, f) ** 2).mean(1))
            eb = np.sqrt((b[: n // f * f].reshape(-1, f) ** 2).mean(1))
            res["envelope_corr"] = round(float(np.corrcoef(ea, eb)[0, 1]), 3)
    return res


def latent_rel(path: str, ref: str) -> float | None:
    if not (os.path.exists(path) and os.path.exists(ref)):
        return None
    import torch

    a, b = torch.load(path).float(), torch.load(ref).float()
    return round(float((a - b).norm() / b.norm()), 4) if a.shape == b.shape else None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("sweep_dir")
    ap.add_argument("--ref", required=True, help="reference variant directory (or a directory with sample_000.mp4)")
    ap.add_argument("--json", default=None)
    args = ap.parse_args()
    ref_mp4 = os.path.join(args.ref, "sample_000.mp4")
    rows = []
    for name in sorted(os.listdir(args.sweep_dir)):
        d = os.path.join(args.sweep_dir, name)
        mp4 = os.path.join(d, "sample_000.mp4")
        if not os.path.isfile(mp4):
            continue
        row = {"name": name}
        steps_path = os.path.join(d, "steps.jsonl")
        if os.path.exists(steps_path):
            recs = [json.loads(line) for line in open(steps_path)]
            row["steps"] = len(recs)
            row["denoise_s"] = round(sum(r["wall_s"] for r in recs), 1)
            row["block_evals"] = sum(0 if r.get("cached") else (2 if r.get("guided", True) else 1) for r in recs)
            row["cached"] = sum(1 for r in recs if r.get("cached"))
            row["peak_gib"] = max(r["vram_peak_gib"] for r in recs)
        same = os.path.abspath(d) == os.path.abspath(args.ref)
        row.update(video_metrics(mp4, ref_mp4) if not same else {"psnr": None, "ssim": None})
        row.update(audio_metrics(mp4, None if same else ref_mp4))
        row["latent_rel"] = None if same else latent_rel(os.path.join(d, "latent", "latent_0.pt"), os.path.join(args.ref, "latent", "latent_0.pt"))
        rows.append(row)
    cols = ["name", "steps", "block_evals", "cached", "denoise_s", "peak_gib", "psnr", "ssim", "latent_rel", "mean_db", "max_db", "wave_snr_db", "envelope_corr"]
    print(" | ".join(cols))
    for r in rows:
        print(" | ".join("" if r.get(c) is None else str(r.get(c)) for c in cols))
    if args.json:
        with open(args.json, "w") as fh:
            json.dump(rows, fh, indent=1)


if __name__ == "__main__":
    sys.exit(main())
