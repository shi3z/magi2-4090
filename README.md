# MAGI-2 Preview on RTX 4090

Running [MAGI-2 Preview](https://sand.ai/blog/magi-2-preview), a 114B-parameter audio-video diffusion
model, on **one NVIDIA RTX 4090 (24 GB)**. The MoE expert weights stay in 4-bit NVFP4 in host RAM and
are streamed to the GPU one layer at a time; everything else is resident. No Docker, no multi-GPU.

The model, weights, MoE routing, attention sinks, mHC, sampler and CFG formula are unchanged. One
approximation is on by default in the launcher: attention runs through SageAttention (INT8 Q·Kᵀ,
FP8 P·V), which is 1.4 s per step faster and 4.5e-3 off on a dense layer. `MAGI2_ATTN_SAGE=0` gives
exact FlashAttention-2 at 10.0 s per step.

## Latest result

**10 s of 640×384 video with audio, 100 steps, in 15.5 minutes on one RTX 4090** (8.7 min of
denoising, 5.3 min loading experts from a SATA disk, 20.1 GiB peak VRAM):

```bash
MAGI2_STEP_CACHE=0.03 scripts/run_local_4090.sh --output out --seconds 10 --num-inference-steps 100
```

<video src="https://github.com/shi3z/magi2-4090/raw/main/samples/rtx4090_fox_640x384_100steps_stepcache.mp4" controls width="640">
  Your browser does not support embedded video. <a href="samples/rtx4090_fox_640x384_100steps_stepcache.mp4">Download the sample.</a>
</video>

![Frame at 5 s of the step-cache sample](docs/figures/rtx4090_fox_640x384_stepcache_frame5s.png)

[samples/rtx4090_fox_640x384_100steps_stepcache.mp4](samples/rtx4090_fox_640x384_100steps_stepcache.mp4)
— 125 frames, prompt `prompts/fox_structured.json` (a red fox in a snowy pine forest at dawn).

| Configuration (640×384, 10 s, 100 steps unless noted) | Denoising | Cold start, end to end | Hot start | Sample |
|---|---|---|---|---|
| **`MAGI2_STEP_CACHE=0.03`** (opt-in: 43–45 of 100 steps reuse the block's residual) | **524 s** | **15.5 min** | **8.4–8.7 min** (506 and 519 s) | [clip](samples/rtx4090_fox_640x384_100steps_stepcache.mp4) |
| Launcher defaults (SageAttention FP8), 8.7 s per step | 869 s | 20.3 min | 15.1 min (907 s) | [clip](samples/rtx4090_fox_640x384_100steps.mp4) |
| Exact attention (`MAGI2_ATTN_SAGE=0`), 10.0 s per step | 1005 s | 22.6 min | not measured | |
| First version of this port, 18.4 s per step | 1838 s | 36.5 min | not measured | |
| `MAGI2_STEP_CACHE=0.045` (59 steps reused; detail moves) | 380 s | not measured | 6.4 min (384 s) | |
| 50 steps + `MAGI2_STEP_CACHE=0.06` (a different clip of the same scene) | 238 s | not measured | **4.0 min** (241 s) | |

*Cold start* is a fresh process: it reads the 57 GiB expert stack from disk first (5.3 min on
this SATA HDD). *Hot start* is a generation in a process that already holds the experts and the
text embedding (`--samples`, or `--sweep variants.json`): denoising, decoding and writing the
mp4, measured per generation inside such a process. The first generation of a process is always
a cold one.

The step cache is off by default because it changes what is computed: its clip is
28.6 dB / SSIM 0.919 from the default one, where a plain rerun of the default is 31.6 dB / 0.954;
audio level is unchanged. All settings and measurements:
[Going faster by sampling differently](#going-faster-by-sampling-differently-optional).

---

## Status

| Item | Status |
|---|---|
| **640×384, 10 s (125 frames), 100 steps, with audio** | **Works. 20.3 min end to end: 14.5 min of denoising (8.7 s per step), 5.3 min loading experts from disk. 19.9 GiB peak VRAM, 78 GiB peak host RAM.** Text embeddings were cached. The sample above is this run. The 2× A100 port needs about 10 s per step; the first full run of this port took 36.5 min (18.4 s per step). |
| Same with exact attention (`MAGI2_ATTN_SAGE=0`) | Works. 22.6 min end to end, 10.0 s per step. Same scene; PSNR 34.0 dB / SSIM 0.967 against the default run. |
| 448×256, 4 s (49 frames), 100 steps, with audio | Works. 7.9 s per step, 15.4 GiB peak VRAM. 29 min including a cold CPU text encode (7.8 min). |
| 640×384, 10 s, CFG as one batch | **Out of memory.** The launcher runs the two CFG branches sequentially. |
| 896×512, refiner to 1080p | Not tried. |
| Quality vs. the A100 or upstream output | Not compared numerically. The samples match their prompt. |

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
3. **Decode inside the MoE kernel.** A hand-written CUDA kernel (`inference/flash_mh_moe/cuda/`)
   reads the packed NVFP4 bytes and expands them to bf16 in shared memory, right where the
   tensor cores consume them: 32 ms per MoE layer, against 55 ms for decoding into a scratch
   buffer and running the stock Triton kernel, with bit-identical per-expert outputs. The Triton
   path (decoder bit-exact against the repository's reference decoder) is the fallback when nvcc
   is missing.
4. **bf16 compute, not FP8.** The 4090 does have FP8 tensor-core GEMM (`torch._scaled_mm`:
   up to 387 TFLOP/s against 195 for bf16), but FP8 needs both operands in FP8. Quantizing
   activations to FP8 costs 3.8 % relative error on random data, far above the 1e-3 used as the
   bar here, so bf16 is used. This also avoids the FP8 re-quantization of the A100 path.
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
| `inference/flash_mh_moe/cuda/` | 4090: hand-written CUDA MoE kernel (bf16 and NVFP4-reading variants), built by nvcc on first use. |
| `inference/model/fused_ops.py`, `inference/model/sage_attention.py` | 4090: fused q/k, gate and mHC kernels (on by default in the launcher); SageAttention in front of the sink correction (on by default in the launcher). |
| `configs/local/1gpu_4090.json` | Single-GPU layout (cp = ep = 1). `2gpu_preview.json` is the A100 layout. |
| `scripts/setup_4090_env.sh`, `scripts/run_local_4090.sh` | Environment build and launcher for the 4090. |
| `scripts/run_local_2gpu.sh` | Launcher for 2× A100 inside the upstream Docker image. |
| `tools/probe_4090.py`, `test_stream_4090.py`, `test_layer_4090.py`, `test_fused_4090.py`, `test_moe_cuda_4090.py`, `compare_latents_4090.py`, `bench_moe_4090.py` | Hardware probe, correctness tests, latent comparison, MoE benchmark for the 4090. |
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

```bash
hf download colinb83/MAGI-2-preview-NVFP4 --include 'preview/*' --local-dir ckpt
hf download sand-ai/MAGI-2-preview --include 'text_encoder/*' 'vae/*' 'turbo_vae/*' 'stable-audio-open-1.0/*' --local-dir ckpt
```

`preview/` must be the NVFP4 release: the launcher checks for `preview/nvfp4_manifest.json`. The
download is about 130 GB. Do not commit weights to this repository.

---

## Checking that it is correct

The tests compare the streamed path with the pre-existing resident path on real weights.

```bash
export MAGI2_CKPT_ROOT=/path/to/ckpt
python tools/test_stream_4090.py decode    # NVFP4 -> bf16 decoder vs the reference decoder: bit-exact
python tools/test_stream_4090.py moe       # one MoE layer: bit-exact before the bf16 aggregation
python tools/test_stream_4090.py stream    # layer ring: data integrity, transfer rate
python tools/test_layer_4090.py --layer 19 # one full DiT layer (mHC + sink attention + MoE)
python tools/bench_moe_4090.py             # MoE kernel timings
python tools/test_fused_4090.py --layer 0  # fused kernels vs the unfused path on a dense layer
python tools/test_moe_cuda_4090.py --capture <moe_layerN.pt>  # CUDA MoE kernel vs the Triton one
```

On a full DiT layer the streamed output differs from the resident one by 8.6e-4 (relative), which is
the same as the resident path differs from itself between two runs (8.8e-4): the final bf16
aggregation of expert outputs is order-dependent.

The fused kernels (`MAGI2_FUSED_OPS=1`) change a dense layer's output by 8.8e-4: the same formulas
in fp32, with 1.5 % of the bf16 results landing one ulp away. End to end, the latent after three
steps differs from an unfused run by 0.100 (relative L2), and two unfused runs differ from each
other by 0.104.

---

## Going faster by sampling differently (optional)

Off by default, because these change what is computed. Enable them with environment variables:

```bash
# recommended: 20.3 -> 15.5 min end to end, 869 -> 511-524 s of denoising
MAGI2_STEP_CACHE=0.03 scripts/run_local_4090.sh --output out --seconds 10 --num-inference-steps 100
```

| Variable | Meaning |
|---|---|
| `MAGI2_STEP_CACHE=<threshold>` | Step cache (First-Block-Cache style). Layer 0 always runs; when its output has changed little since the last full step (accumulated relative L1, video and audio tokens judged separately), the residual of layers 1–39 is reused. `0.03` is the recommended value. |
| `MAGI2_STEP_CACHE_WARMUP` / `_TAIL` / `_MAX_SKIP` | Steps always computed at the start (5) and end (3); longest run of reused steps (3). |
| `MAGI2_STEP_CACHE_LIVE_TAIL=<n>` | Also compute the last *n* layers on reused steps (0). |
| `MAGI2_CFG_INTERVAL=<lo>,<hi>` | Run the unconditional pass only in this fraction of the steps. Not recommended: it damages the audio. |

Measured at 640×384 / 10 s / seed and prompt of the sample clip, against the default
(SageAttention FP8, 100 steps) clip. A second run of the *same* settings is already
31.6 dB / SSIM 0.954 away from it; that is the floor to read the numbers against.
Audio: mean level, and correlation of the loudness envelope with the reference.

| Setting | Steps reused | Denoising | PSNR / SSIM | Audio level, envelope |
|---|---|---|---|---|
| default (rerun) | 0 | 869 s | 31.6 dB / 0.954 | −35.7 dB, 0.988 |
| `MAGI2_STEP_CACHE=0.02` | 31 | 622 s | 29.7 dB / 0.940 | −35.8 dB, 0.980 |
| **`MAGI2_STEP_CACHE=0.03`** (three runs) | 43–44 | **511–524 s** | 28.2–29.1 dB / 0.913–0.931 | −35.8 dB, 0.978–0.991 |
| `MAGI2_STEP_CACHE=0.045` | 59 | 380 s | 24.4 dB / 0.846 | −35.9 dB, 0.980 |
| `MAGI2_STEP_CACHE=0.045` + `_LIVE_TAIL=2` | 59 | 411 s | 26.5 dB / 0.892 | −36.0 dB, 0.979 |
| `MAGI2_CFG_INTERVAL=0,0.7` | 0 | 738 s | 30.0 dB / 0.942 | −36.9 dB, 0.949 |
| `MAGI2_CFG_INTERVAL=0,0.5` | 0 | 652 s | 29.9 dB / 0.937 | **−38.9 dB, 0.848** |
| `--num-inference-steps 60` | 0 | 522 s | 19.3 dB / 0.674 | level unchanged |
| `--num-inference-steps 40` | 0 | 347 s | 19.2 dB / 0.656 | level unchanged |
| `--num-inference-steps 50` + `MAGI2_STEP_CACHE=0.06` | 24 | 238 s | 19.4 dB / 0.690 | −37.4 dB, 0.958 |

- **`MAGI2_STEP_CACHE=0.03` is the setting to use**: 1.7× faster denoising, 2.5–3.4 dB below
  the rerun floor, audio level unchanged, peak VRAM 20.1–20.5 GiB. A single run from the
  launcher took 15 min 31 s in total (20 min 19 s without). It also held on a second prompt
  (a talking head: 887 → 502 s, 29.3 dB / 0.927, same speech level).
- **Fewer steps give a different clip** of the same scene (about 19 dB whatever the count), so
  PSNR cannot rank them; the frames inspected were clean. The sampler is already second-order
  UniPC, so there was no solver to upgrade.
- **Skipping the unconditional pass** keeps the picture but not the sound.
- **Keeping hot experts resident on the GPU** gains nothing: the MoE kernel takes 32.3–32.9 ms
  with zero, one or two layer copies running beside it.
- The audio was compared by level, waveform SNR and envelope, not by listening.

The cold start (5.3 min reading 57 GiB from a SATA disk) is untouched by all of this. To
generate several clips without paying it each time, run them in one process: `--samples`, or
`--sweep variants.json` for variants of one prompt (each variant: `name`, optional `env`,
`steps`, `seed`, `prompt_file`). A generation then takes 8.4–8.7 min with
`MAGI2_STEP_CACHE=0.03` and 15.1 min without (measured; see the table at the top). `tools/compare_sweep_4090.py
<dir> --ref <reference dir>` prints the table above. Details in section 11 of the
[technical notes](docs/RTX4090_PORT.md).

## Known limitations

- **Slow start.** The 57 GiB expert stack is read from disk on every run: 6 minutes on a SATA HDD.
  The first run of a prompt also spends several minutes in the CPU text encoder (cached afterwards).
- **8.7 s per step at 640×384** with the launcher defaults (the 2× A100 port needs about 10 s; the
  first version of this port 18.4 s). 1.4 s of that comes from SageAttention, which is an
  approximation: 4.5e-3 on a dense layer, above the 1e-3 used for everything else. In the one
  100-step comparison made, its clip is closer to the exact one (PSNR 34.0 dB) than two exact
  runs are to each other (29.9 dB); that is one prompt and one seed. With exact attention
  (`MAGI2_ATTN_SAGE=0`) the step takes 10.0 s: attention 3.4 s, MoE 2.3 s, dense GEMM 2.0 s.
- **Runs do not reproduce bit for bit.** Two runs with the same seed differ by about 10 % in the
  latent after three steps: the MoE routers amplify rounding-level differences. See the correctness
  section of the technical notes.
- **Sequential CFG is required at 640×384.** It moves the expert stack over PCIe twice per step.
- 896×512 and the 1080p refiner have not been tried. The reported runs are eager (no `magi_compile`).
- One host, one GPU model. Nothing here was tested on other 24 GB cards.
- **Many generations in one process** need `MAGI2_SYNC_FIRST_STEP=1` (set by the launcher): without
  it the 7th generation came out non-finite. This is a workaround for a problem whose root cause
  was not found; the sampler stops with an error on a non-finite result rather than writing it.
- Building flash-attn needs care with RAM; see the note in the quick start.

---

## Relation to the 2× A100 port

This repository started as [shi3z/magi2-A100x2](https://github.com/shi3z/magi2-A100x2), which runs the
same model on two A100 80GB cards with the experts resident in FP8. That path (`scripts/run_local_2gpu.sh`,
`configs/local/2gpu_preview.json`, Docker) is still in the tree and was not modified in behaviour; the
4090 path is selected by its own config and `MAGI2_MOE_STREAM=1`. For A100 usage see that repository's
README and [docs/A100_ADAPTATIONS.md](docs/A100_ADAPTATIONS.md). We did not re-run the A100 path after
adding the 4090 code.

---

## Documentation

- [docs/RTX4090_PORT.md](docs/RTX4090_PORT.md): the RTX 4090 port in detail: design, memory budget, tests, measurements, open problems.
- [docs/ALGORITHM.md](docs/ALGORITHM.md): how MAGI-2 Preview works, with figures.
- [docs/A100_ADAPTATIONS.md](docs/A100_ADAPTATIONS.md): the earlier 2× A100 port this builds on.

---

## License and attribution

- The code in this repository is licensed under the Apache License 2.0; see [LICENSE](LICENSE).
- The upstream model is [MAGI-2 Preview by Sand AI](https://huggingface.co/sand-ai/MAGI-2-preview). See [docs/UPSTREAM_README.md](docs/UPSTREAM_README.md) for its license and terms.
- This port builds on [shi3z/magi2-A100x2](https://github.com/shi3z/magi2-A100x2), which in turn started from [Abbara/MAGI-2-preview-2gpu](https://github.com/Abbara/MAGI-2-preview-2gpu) (Apache 2.0).
- Model weights are governed by their own licenses on Hugging Face. Check each repository before use.
