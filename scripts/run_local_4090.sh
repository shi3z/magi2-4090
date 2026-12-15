#!/usr/bin/env bash
# Run MAGI-2 Preview on ONE RTX 4090 (24 GB, sm_89). No Docker, no torchrun, no NCCL.
#
# What is different from scripts/run_local_2gpu.sh (see docs/RTX4090_PORT.md):
#   - cp = ep = 1 (configs/local/1gpu_4090.json): one process, no all-to-all.
#   - MoE experts stay in NVFP4 in host RAM and are streamed to the GPU one layer at a
#     time (MAGI2_MOE_STREAM=1); the FP8 resident storage of the 2-GPU path is off.
#   - FlashAttention-2 with attention sinks (MAGI2_ATTN_BACKEND=fa2); FA3 is Hopper-only.
#   - The Qwen3.5 text encoder runs on the CPU, is freed before the expert stack is
#     loaded, and its embeddings are cached on disk.
#   - VAEs wait on the CPU and visit the GPU only for the decode.
#
# Usage:
#   scripts/run_local_4090.sh [--width 640] [--height 384] [--output DIR] [entry.py args...]
#   scripts/run_local_4090.sh --prompt-file prompts/fox_structured.json --num-inference-steps 100
#
# Environment (all optional):
#   MAGI2_VENV                 virtualenv built by scripts/setup_4090_env.sh
#   MAGI2_CKPT_ROOT_HOST       checkpoint root (default ../ckpt); preview/ must be the NVFP4 release
#   MAGI2_CFG_SEQUENTIAL=0|1   run cond / uncond one after the other (half the activations)
#   MAGI2_MOE_STREAM_BACKEND   cuda_nvfp4 (default) | cuda | chunk | fused
#   MAGI2_ATTN_SAGE            fp8 (default) | fp16 | 0.  SageAttention: INT8 Q.K^T, approximate, 1.4 s per
#                              step faster.  0 = exact FlashAttention-2 (also used when the package is missing).
#   MAGI2_MOE_CHUNK_HEADS      heads decoded per chunk, 0.5 GB of scratch each (default 1)
#   MAGI2_STREAM_BUFFERS       GPU ring size in layers, 1.7 GB each (default 2)
#   MAGI2_STREAM_HOST          auto | pinned | staged | mmap
#   MAGI2_STEP_LOG=<file>      per-step JSON lines (time, peak VRAM, transfer statistics)
#   MAGI2_PROFILE=1            per-module time / peak VRAM (forces eager mode; slower)
#   MAGI2_COMPILE=0|1          magi_compile the transformer block (default 0: eager)
#
# Sampling shortcuts (off by default; they change the sampling algorithm, see docs section 11):
#   MAGI2_STEP_CACHE=<thr>     reuse the block's residual on steps that changed little (0.03: 44 of 100
#                              steps cached, 1.7x faster denoising); inference/model/step_cache.py
#   MAGI2_CFG_INTERVAL=lo,hi   run the unconditional forward only on that fraction of the steps
#   --sweep variants.json      several variants in one process (the expert stack is loaded once)
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CKPT="${MAGI2_CKPT_ROOT_HOST:-$(dirname "$REPO")/ckpt}"
CACHE="${MAGI2_CACHE_HOST:-$(dirname "$REPO")/cache}"
VENV="${MAGI2_VENV:-$(dirname "$REPO")/magi2_deps/venv}"

WIDTH=640
HEIGHT=384
OUTPUT="output/runs/$(date +%Y%m%d_%H%M%S)"
ARGS=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --width) WIDTH="$2"; shift 2 ;;
    --height) HEIGHT="$2"; shift 2 ;;
    --output) OUTPUT="$2"; shift 2 ;;
    *) ARGS+=("$1"); shift ;;
  esac
done
[[ " ${ARGS[*]-} " == *" --prompt"* || " ${ARGS[*]-} " == *" --samples"* ]] \
  || ARGS+=(--prompt-file "$REPO/prompts/fox_structured.json")

[[ -f "$CKPT/preview/nvfp4_manifest.json" ]] || {
  echo "[run_local_4090] $CKPT/preview is not the NVFP4 checkpoint (nvfp4_manifest.json missing)." >&2
  echo "  hf download colinb83/MAGI-2-preview-NVFP4 --include 'preview/*' --local-dir $CKPT" >&2
  exit 1
}
# shellcheck disable=SC1091
source "$VENV/bin/activate"

mkdir -p "$CACHE/magi_compiler/4090_${WIDTH}x${HEIGHT}" "$CACHE/magi_attention" "$CACHE/text_emb" "$REPO/$OUTPUT"
cd "$REPO"

export MAGI2_CKPT_ROOT="$CKPT"
export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

# Single-GPU expert streaming.
export MAGI2_MOE_STREAM=1
export MAGI2_MOE_FP8=0
export MAGI2_MOE_STREAM_BACKEND="${MAGI2_MOE_STREAM_BACKEND:-cuda_nvfp4}"   # cuda_nvfp4, cuda (both fall back to chunk without nvcc), chunk, fused
export MAGI2_MOE_CHUNK_HEADS="${MAGI2_MOE_CHUNK_HEADS:-1}"
export MAGI2_STREAM_BUFFERS="${MAGI2_STREAM_BUFFERS:-2}"
export MAGI2_STREAM_HOST="${MAGI2_STREAM_HOST:-auto}"
export MAGI2_CFG_SEQUENTIAL="${MAGI2_CFG_SEQUENTIAL:-1}"
export MAGI2_FUSED_OPS="${MAGI2_FUSED_OPS:-1}"
# MoE tile shape (BLOCK_T, BLOCK_DH, BLOCK_DE, stages, warps).  4-6 % faster than the code default
# 64,64,32,2,4 on layers 2 / 19 / 37; it only reorders fp32 partial sums (3e-4 on a layer's MoE
# output).  The bit-exactness tests use the code default.
export MAGI2_MOE_BLOCK_CONFIG="${MAGI2_MOE_BLOCK_CONFIG:-64,32,32,2,4}"
export MAGI2_ATTN_BACKEND=fa2
# SageAttention (INT8 Q.K^T, FP8 P.V) in front of the sink correction: 10.0 -> 8.7 s per step at
# 640x384.  An approximation (4.5e-3 on a dense layer); MAGI2_ATTN_SAGE=0 gives exact attention.
export MAGI2_ATTN_SAGE="${MAGI2_ATTN_SAGE:-fp8}"
if [[ "$MAGI2_ATTN_SAGE" != 0 ]] && ! python -c "import sageattention" 2>/dev/null; then
  echo "[run_local_4090] sageattention is not installed; using exact FlashAttention-2 (scripts/setup_4090_env.sh builds it)" >&2
  export MAGI2_ATTN_SAGE=0
fi

# Placement of everything else.
export MAGI2_PREVIEW_OFFLOAD_MODE=gpu
export MAGI2_TEXT_ENC_OFFLOAD_MODE=cpu
export MAGI2_TEXT_ENC_RELEASE="${MAGI2_TEXT_ENC_RELEASE:-1}"
export MAGI2_TEXT_EMB_CACHE="${MAGI2_TEXT_EMB_CACHE:-$CACHE/text_emb}"
export MAGI2_VAE_OFFLOAD_MODE="${MAGI2_VAE_OFFLOAD_MODE:-roundtrip}"
export MAGI2_REFINER_OFFLOAD_MODE=roundtrip

# expandable_segments keeps fragmentation down (without it a 982 MiB request failed with 20.3 GiB
# allocated), but with it the 7th generation of one process (--sweep, or --samples with several
# prompts) came out non-finite in its first forward, three processes out of three.  Waiting for
# the GPU after every part of a layer during the first step of each run avoids that
# (MAGI2_SYNC_FIRST_STEP); the sampler raises on a non-finite velocity in any case.
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export MAGI2_SYNC_FIRST_STEP="${MAGI2_SYNC_FIRST_STEP:-1}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-16}"
export MAGI_COMPILE_CACHE_ROOT_DIR="$CACHE/magi_compiler/4090_${WIDTH}x${HEIGHT}"
export MAGI_ATTENTION_WORKSPACE_BASE="$CACHE/magi_attention"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-$CACHE/triton}"
if [[ "${MAGI2_COMPILE:-0}" != 1 || "${MAGI2_PROFILE:-0}" == 1 ]]; then
  export MAGI_COMPILE_COMPILE_MODE=NONE
fi

echo "[run_local_4090] ${WIDTH}x${HEIGHT} -> $REPO/$OUTPUT  (backend=$MAGI2_MOE_STREAM_BACKEND, attn_sage=$MAGI2_ATTN_SAGE, cfg_sequential=$MAGI2_CFG_SEQUENTIAL)" >&2
exec python inference/pipeline/entry.py --config configs/local/1gpu_4090.json --resolution 540p \
  --preview-width "$WIDTH" --preview-height "$HEIGHT" --seconds 10 --output "$OUTPUT" "${ARGS[@]}"
