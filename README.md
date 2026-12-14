# MAGI-2 Preview on RTX 4090

Running [MAGI-2 Preview](https://sand.ai/blog/magi-2-preview), a 114B-parameter audio-video diffusion
model, on **one NVIDIA RTX 4090 (24 GB)**. The MoE expert weights stay in 4-bit NVFP4 in host RAM and
are streamed to the GPU one layer at a time; everything else is resident. No Docker, no multi-GPU.

This is a port of [shi3z/magi2-A100x2](https://github.com/shi3z/magi2-A100x2). The 2× A100 path is
still in the tree and unchanged; it is described [further down](#the-2-a100-path).

**Sample (generated on one RTX 4090):**
[samples/rtx4090_fox_448x256_100steps.mp4](samples/rtx4090_fox_448x256_100steps.mp4) — 4 s, 448×256,
49 frames, 100 denoising steps, with audio. Prompt: `prompts/fox_structured.json` (a red fox in a
snowy pine forest at dawn).

<video src="https://github.com/shi3z/magi2-4090/raw/main/samples/rtx4090_fox_448x256_100steps.mp4" controls width="448">
  Your browser does not support embedded video. <a href="samples/rtx4090_fox_448x256_100steps.mp4">Download the sample.</a>
</video>

![Frame at 2 s of the RTX 4090 sample](docs/figures/rtx4090_fox_448x256_frame2s.png)

---

## Status

| Item | Status |
|---|---|
| 448×256, 4 s (49 frames), 100 steps, with audio | Works. 7.9 s per step, 15.4 GiB peak VRAM. |
| 640×384, 10 s (125 frames), 3 steps | Works. **18.3 s per step, 20.4 GiB peak VRAM.** |
| 640×384, 10 s, 100 steps, with audio | Run in progress when this was written; result to be added here. |
| 640×384, 10 s, CFG as one batch | **Out of memory.** The launcher runs the two CFG branches sequentially. |
| 896×512, refiner to 1080p | Not tried. |
| Quality vs. the A100 or upstream output | Not compared numerically. The 448×256 sample matches its prompt. |

Numbers come from one host (Ryzen 9 5950X, 125 GB RAM, PCIe Gen4, SATA HDD) and single runs.
They are not a benchmark. Design, memory budget, tests and measurements:
[docs/RTX4090_PORT.md](docs/RTX4090_PORT.md).


---

## Requirements

- One RTX 4090 (24 GB, sm_89). Other 24 GB cards were not tested.
- **About 125 GB of host RAM.** 57 GiB of expert weights are pinned; the text encoder (52 GB) runs on
  the CPU first and is released before they are loaded.
- CUDA toolkit with `nvcc` (to build FlashAttention 2), `uv`, Python 3.12.
- About 130 GB of disk for weights. A fast disk matters: the expert stack is read on every run
  (6 minutes on our HDD).

---

## Quick start

```bash
# 1. Environment: venv with PyTorch, flash-attn (built from source), MagiAttention, MagiCompiler
scripts/setup_4090_env.sh

# 2. Check the hardware (PCIe link, pinned transfer rate, FP8 support)
python tools/probe_4090.py

# 3. Generate: 640x384, 10 s, 100 steps, with audio
MAGI2_CKPT_ROOT_HOST=/path/to/ckpt \
scripts/run_local_4090.sh --prompt-file prompts/fox_structured.json --num-inference-steps 100 \
  --output output/fox
```

Smaller and faster: add `--width 448 --height 256 --seconds 4`.

The flash-attn build is memory-hungry. With its default settings it used 107 GB of RAM on our host;
`setup_4090_env.sh` restricts it to one architecture and a few jobs.

Main environment variables (full list in `scripts/run_local_4090.sh` and the port document):

| Variable | Default | Purpose |
|---|---|---|
| `MAGI2_CFG_SEQUENTIAL` | `1` | Run the two CFG branches one after the other. `0` is faster but only fits at small sizes. |
| `MAGI2_STREAM_BUFFERS` | `2` | Expert layers held on the GPU at once (1.58 GiB each). |
| `MAGI2_STREAM_HOST` | `auto` | `pinned`, `staged` or `mmap` host storage for the experts. |
| `MAGI2_TEXT_EMB_CACHE` | `../cache/text_emb` | Disk cache for text embeddings (the CPU encode takes minutes). |
| `MAGI2_STEP_LOG` | unset | Write per-step time, peak VRAM and transfer statistics as JSON lines. |

---

## How it fits in 24 GB

1. **Experts stay in NVFP4 on the host.** 36 MoE layers × 3072 experts are 57 GiB in NVFP4 and would be
   about 217 GB in bf16. They are read into pinned host memory once, one contiguous block per layer.
2. **Layer streaming.** A ring of two GPU buffers holds the layer being computed and the next one.
   Copies run on their own CUDA stream at 26.7 GB/s and are ordered against compute with events.
3. **Decode to bf16 on the GPU, one head at a time.** A Triton kernel expands 256 experts into a
   0.47 GiB scratch buffer, and the existing tensor-core MoE kernel runs on it. The decoder is
   bit-exact against the repository's reference decoder.
4. **No FP8 compute.** The 4090 has no FP8 tensor-core path (PyTorch: `addmm_cuda not implemented
   for Float8_e4m3fn`), so bf16 is used. This also avoids the FP8 re-quantization of the A100 path.
5. **Sequential CFG**, a CPU text encoder that is released after use, and VAEs that visit the GPU
   only for decoding.

The model, weights, MoE routing, attention sinks, mHC, sampler and CFG formula are not changed.

---

## What is in this repository

| Path | Contents |
|---|---|
| `inference/` | Model, sampler, pipeline, VAEs, text encoder. Upstream code with the A100 and 4090 changes. |
| `inference/infra/streaming/` | 4090: NVFP4 host store, GPU layer ring, NVFP4→bf16 decoder, profiler. |
| `inference/flash_mh_moe/triton/mh_moe_stream_fwd.py` | 4090: MoE forward over streamed experts. |
| `configs/local/1gpu_4090.json` | Single-GPU layout (cp = ep = 1). `2gpu_preview.json` is the A100 layout. |
| `scripts/setup_4090_env.sh`, `scripts/run_local_4090.sh` | Environment build and launcher for the 4090. |
| `scripts/run_local_2gpu.sh` | Launcher for 2× A100 inside the upstream Docker image. |
| `tools/probe_4090.py`, `test_stream_4090.py`, `test_layer_4090.py`, `bench_moe_4090.py` | Hardware probe, correctness tests, MoE benchmark for the 4090. |
| `tools/nccl_probe.py`, `tools/check_nvfp4.py` | Multi-GPU transport check and NVFP4 decode check (A100). |
| `prompts/` | Example and evaluation prompts. |
| `samples/` | `rtx4090_*`: clip generated on the 4090. `a100x2_*`: reference clip from the 2× A100 run. |
| `docs/RTX4090_PORT.md` | The 4090 port: design, memory, tests, measurements, open problems. |
| `docs/ALGORITHM.md` | How MAGI-2 works: architecture, MoE routing, sampler, decoders, parallelism. |
| `docs/A100_ADAPTATIONS.md` | What was changed to run on 2× A100, and why. |
| `docs/UPSTREAM_README.md`, `docs/ORIGINAL_FORK_README_2x_RTX_PRO_6000.md` | READMEs of the upstream project and of the fork this started from. |

Model weights are **not** included.

---

## Getting the weights

The 4-bit expert weights we used come from the NVFP4 release
[`colinb83/MAGI-2-preview-NVFP4`](https://huggingface.co/colinb83/MAGI-2-preview-NVFP4). The
non-expert weights, text encoder, audio VAE and video VAE come from the official Sand AI release
[`sand-ai/MAGI-2-preview`](https://huggingface.co/sand-ai/MAGI-2-preview) and related repositories.

Expected layout under the checkpoint root (`MAGI2_CKPT_ROOT`):

```
ckpt/
├── preview/            # DiT (NVFP4 experts, bf16 everything else), nvfp4_manifest.json
├── text_encoder/       # Qwen3.5-27B
├── stable-audio-open-1.0/
├── vae/                # Wan2.2 VAE
└── turbo_vae/          # TurboV3-Wan22-TinyShallow config and checkpoint
```

`scripts/verify_weights.py` checks the layout. `scripts/download_weights.sh` documents the download
sources. Do not commit weights to this repository.

---

## The 2× A100 path

Needs 2× A100 80GB and Docker with the NVIDIA runtime (upstream image `sandai/magi-2-preview`).
About 10 s per step at 640×384; 896×512 runs out of memory.

```bash
# Check that both GPUs and the image are ready
scripts/check_system.sh

# 640x384 sample, 100 steps, on GPUs 0 and 1 (default 540p preset, smaller preview size)
MAGI2_GPUS='"device=0,1"' \
MAGI2_CKPT_ROOT_HOST=/path/to/ckpt \
MAGI2_CACHE_HOST=/path/to/cache \
MAGI2_BYPASS_ENTRYPOINT=1 \
TRITON_LIBCUDA_PATH=/usr/lib/x86_64-linux-gnu \
scripts/run_local_2gpu.sh --resolution 540p \
  --preview-width 640 --preview-height 384 \
  --num-inference-steps 100 \
  --prompt "A red fox trots through fresh snow at dawn, breath steaming, soft crunching footsteps." \
  --output output/fox
```

Important environment variables:

| Variable | Default | Purpose |
|---|---|---|
| `MAGI2_GPUS` | `all` | Docker GPU selector, e.g. `'"device=4,5"'`. |
| `MAGI2_MOE_FP8` | `1` | Store expert weights as FP8 on the GPU. |
| `MAGI2_BYPASS_ENTRYPOINT` | `0` | Run `torchrun` directly as the container entrypoint. Use `1` if the image entrypoint hangs on your host. |
| `TRITON_LIBCUDA_PATH` | unset | Set to the directory containing `libcuda.so` on hosts where denoising stalls at step 1. |
| `NCCL_P2P_DISABLE` | `1` | Disable PCIe peer-to-peer; it hung on our host. |
| `MAGI2_ATTN_BACKEND` | auto | `fa2` or `fa3` to force the attention backend. |
| `MAGI2_TURBO_VAE` | `1` at 540p | `1` uses the distilled turbo video decoder; `0` uses the full Wan2.2 decoder. |

See `scripts/run_local_2gpu.sh` for the full list of options.

If a multi-GPU run stalls, run the NCCL probe in the same environment first. On two idle A100s it
completes in about 2 seconds (all_to_all, all_reduce and all_gather all pass):

```bash
docker run --rm --gpus '"device=0,1"' --ipc=host --entrypoint torchrun \
  -v "$PWD/tools:/tools:ro" -e NCCL_P2P_DISABLE=1 -e NCCL_ALGO='^NVLS' \
  sandai/magi-2-preview@sha256:a81785240796338b9552bade5e62721aabace4a80dd1b30a9bdaa2651821b020 \
  --nproc_per_node=2 /tools/nccl_probe.py
```

We used the digest above, which is the image version we tested. An unpinned `sandai/magi-2-preview`
pulls `latest`, which we have not tested.

---

## What we changed for A100

The upstream code targets Hopper GPUs and eight-way parallelism. The changes here make it run on two
A100s. In brief:

1. **NVFP4 expert weights.** The checkpoint stores 36 MoE layers' expert tensors in 4-bit E2M1 with
   block scales. A decoder (`inference/infra/checkpoint/nvfp4.py`) turns each rank's expert slice into
   bf16, and the streaming loader stores it as FP8. The full expert stack is never materialized.
2. **2-GPU layout.** Expert parallelism and context parallelism are both set to 2.
3. **FlashAttention 2 fallback.** Ampere has no FA3; the model selects the FA2 path with the same
   attention-sink handling.
4. **Launcher fixes.** GPU selection, an entrypoint bypass, and the NCCL and Triton environment that
   avoided the hangs we hit.

Details, measurements and the problems we did not solve are in
[docs/A100_ADAPTATIONS.md](docs/A100_ADAPTATIONS.md).

---

## Known limitations of the A100 path

- **896×512 does not fit** on an 80 GB card during denoising. Use `--preview-width 640 --preview-height 384`.
  Activation chunking would likely fix this; it is not implemented.
- The refiner (1080p) path has not been run on this setup.
- Denoising time is about 10 s per step at 640×384 on two A100s; a 100-step clip takes about 20 minutes.
- Only Ampere PCIe was tested. NVLink systems were not tested, and the P2P-disabled default may be
  slower than necessary there.

---

## Documentation

- [docs/RTX4090_PORT.md](docs/RTX4090_PORT.md): the single RTX 4090 path.
- [docs/ALGORITHM.md](docs/ALGORITHM.md): how MAGI-2 Preview works, with figures.
- [docs/A100_ADAPTATIONS.md](docs/A100_ADAPTATIONS.md): how we ran it on two A100s, with figures.

---

## License and attribution

- The code in this repository is licensed under the Apache License 2.0; see [LICENSE](LICENSE).
- The upstream model is [MAGI-2 Preview by Sand AI](https://huggingface.co/sand-ai/MAGI-2-preview). See [docs/UPSTREAM_README.md](docs/UPSTREAM_README.md) for its license and terms.
- The 2-GPU fork this work started from is [Abbara/MAGI-2-preview-2gpu](https://github.com/Abbara/MAGI-2-preview-2gpu) (Apache 2.0).
- Model weights are governed by their own licenses on Hugging Face. Check each repository before use.
