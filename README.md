# MAGI-2 Preview on 2× A100 80GB

> **RTX 4090 port.** This repository also runs MAGI-2 Preview on **one RTX 4090 (24 GB)**:
> MoE experts stay in NVFP4 in host RAM and are streamed to the GPU layer by layer.
> 640×384, 10 s: 18.3 s per denoising step, 20.4 GiB peak VRAM. See
> [docs/RTX4090_PORT.md](docs/RTX4090_PORT.md).
>
> ```bash
> scripts/setup_4090_env.sh          # venv with flash-attn, MagiAttention, MagiCompiler (no Docker)
> scripts/run_local_4090.sh --prompt-file prompts/fox_structured.json --num-inference-steps 100
> ```
> Needs about 125 GB of host RAM and the NVFP4 checkpoint. The 2× A100 path below is unchanged.

Running [MAGI-2 Preview](https://sand.ai/blog/magi-2-preview), a 114B-parameter audio-video diffusion
model, on two NVIDIA A100 80GB PCIe cards. This repository contains the inference code, the
changes that make it run on Ampere, a 2-GPU launcher, and one sample video produced on this setup.

**Sample:** [samples/fox_640x384_100steps.mp4](samples/fox_640x384_100steps.mp4) — 10 s, 640×384,
125 frames, 100 denoising steps, with audio. Prompt: a red fox on a snowy path.

<video src="https://github.com/shi3z/magi2-A100x2/raw/main/samples/fox_640x384_100steps.mp4" controls width="640">
  Your browser does not support embedded video. <a href="samples/fox_640x384_100steps.mp4">Download the sample.</a>
</video>

![Frame at 5 s of the sample](docs/figures/fox_640x384_frame5s.png)

---

## Status

| Item | Status |
|---|---|
| 640×384, 100 steps, 2× A100 80GB | Works. About 25 minutes end to end (19.6 min of denoising). |
| 896×512 (upstream default preview size), 100 steps | **Out of memory** at denoising step 2 on an 80 GB card. Not fixed. |
| Refiner to 1080p | Not run on this setup. |
| Quality vs. upstream 8-GPU output | Not compared. We checked that the sample matches its prompt. |

Numbers come from one host and one run. They are not a benchmark.

---

## What is in this repository

| Path | Contents |
|---|---|
| `inference/` | Model, sampler, pipeline, VAEs, text encoder, parallel primitives. Upstream code with our changes. |
| `configs/` | Model configs; `configs/local/2gpu_preview.json` sets the 2-GPU layout (cp = ep = 2). |
| `scripts/run_local_2gpu.sh` | Launcher for two GPUs inside the upstream Docker image. |
| `scripts/` (others) | Upstream helper scripts: weight download and verification, batch evaluation, system checks. |
| `prompts/` | Example and evaluation prompts (structured and plain). |
| `tools/` | `nccl_probe.py` (multi-GPU transport check) and `check_nvfp4.py` (NVFP4 decode check). |
| `samples/` | The sample video above. |
| `docs/ALGORITHM.md` | How MAGI-2 works: architecture, MoE routing, sampler, decoders, parallelism. Figures included. |
| `docs/RTX4090_PORT.md` | The single RTX 4090 path: design, memory, tests, measurements. |
| `docs/A100_ADAPTATIONS.md` | What we changed to run on A100s, and why. Figures included. |
| `docs/UPSTREAM_README.md` | The upstream project's README. |
| `docs/ORIGINAL_FORK_README_2x_RTX_PRO_6000.md` | The README of the fork we started from (targets 2× RTX PRO 6000). |

Model weights are **not** included. See [Getting the weights](#getting-the-weights).

---

## Requirements

- 2× NVIDIA A100 80GB (sm_80). Other 80 GB cards may work; we tested only A100 PCIe.
- Docker with the NVIDIA container runtime.
- About 130 GB of disk for weights (see below), plus room for outputs.
- Host RAM sufficient for the Qwen3.5-27B text encoder, which runs on the CPU.

The launcher uses the upstream image `sandai/magi-2-preview` (PyTorch 2.9, CUDA 13, FlashAttention 2,
MagiAttention, MagiCompiler). Build from `Dockerfile` or pull the published image.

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

## Quick start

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

## Known limitations

- **896×512 does not fit** on an 80 GB card during denoising. Use `--preview-width 640 --preview-height 384`.
  Activation chunking would likely fix this; it is not implemented.
- The refiner (1080p) path has not been run on this setup.
- Denoising time is about 10 s per step at 640×384 on two A100s; a 100-step clip takes about 20 minutes.
- Only Ampere PCIe was tested. NVLink systems were not tested, and the P2P-disabled default may be
  slower than necessary there.

---

## Documentation

- [docs/ALGORITHM.md](docs/ALGORITHM.md): how MAGI-2 Preview works, with figures.
- [docs/A100_ADAPTATIONS.md](docs/A100_ADAPTATIONS.md): how we ran it on two A100s, with figures.

---

## License and attribution

- The code in this repository is licensed under the Apache License 2.0; see [LICENSE](LICENSE).
- The upstream model is [MAGI-2 Preview by Sand AI](https://huggingface.co/sand-ai/MAGI-2-preview). See [docs/UPSTREAM_README.md](docs/UPSTREAM_README.md) for its license and terms.
- The 2-GPU fork this work started from is [Abbara/MAGI-2-preview-2gpu](https://github.com/Abbara/MAGI-2-preview-2gpu) (Apache 2.0).
- Model weights are governed by their own licenses on Hugging Face. Check each repository before use.
