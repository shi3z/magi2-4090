# MAGI-2 Preview on one RTX 4090 (24 GB)

This document describes the single-GPU path added on top of the 2× A100 port: what was
changed, where the memory goes, what was measured, and what is still slow. All numbers come
from one host and are measurements, not estimates, unless marked otherwise.

The 2× A100 path is untouched. Everything here is behind `configs/local/1gpu_4090.json`,
`scripts/run_local_4090.sh` and the `MAGI2_MOE_STREAM` family of environment flags.

## 1. Result

| Run | Result |
|---|---|
| 448×256, 4 s (49 frames), 100 steps, audio | Works. 7.9 s/step, peak VRAM 15.4 GiB, 29 min end to end including a cold text encode. |
| 640×384, 10 s (125 frames), 3 steps, after the decoder fix (section 6) | **13.4 s/step**, peak VRAM 20.4 GiB (sequential CFG, eager). 12.5 s/step with `MAGI2_COMPILE=1`. |
| **640×384, 10 s (125 frames), 100 steps, audio** | **Works. 36.5 min end to end, 18.4 s/step, peak VRAM 20.4 GiB.** Section 8. |
| 640×384, 10 s, CFG as one batch of 2 | **Out of memory.** Sequential CFG is required at this size. |

The model, weights, routing, attention sinks, mHC, sampler and CFG formula are unchanged.
The only numerical differences from the existing path are listed in section 5.

## 2. Host

| Item | Measured |
|---|---|
| GPU | RTX 4090, 24564 MiB, compute capability 8.9, driver 590.48.01 |
| PCIe | 16 GT/s ×16 under load (Gen4). Reports 2.5 GT/s when idle (link power management). |
| CPU / RAM | Ryzen 9 5950X (32 threads), 125 GB |
| Disk | SATA HDD. Cold sequential read of the checkpoint: **0.18 GB/s** |
| Software | PyTorch 2.15.0+cu132, **Triton 3.5.0** (pinned by MagiCompiler; see section 6), flash-attn 2.8.3 built from source, no Docker |
| Host memcpy | 9.6–10.7 GB/s (does not scale with threads) |
| H2D, 1.7 GB block | pageable 11.6 GB/s, **pinned 26.7 GB/s**, pinned async 26.7 GB/s |
| H2D by block size (pinned async) | 1 MB: 20 GB/s, 16 MB: 25 GB/s, 256 MB: 26.7 GB/s |

Reproduce with `python tools/probe_4090.py`.

### FP8 on sm_89

The task assumed FP8 tensor-core GEMM. **That does not exist on this GPU.** Ada (sm_89) has
no FP8 MMA; PyTorch reports `addmm_cuda not implemented for Float8_e4m3fn`. FP8 is a storage
format only here, exactly as on A100. The fastest correct path is therefore: keep NVFP4 in
memory, decode to **bf16** on the GPU, and run the bf16 tensor-core kernel. Decoding straight
to bf16 is also more accurate than the A100 path, which re-quantizes to FP8 (section 5).

## 3. Memory

MAGI-2 Preview has 114 B parameters. In the NVFP4 checkpoint:

| Part | Size | Where it lives |
|---|---|---|
| Dense weights (attention, adapters, mHC, routers, 4 dense MLP layers), bf16 | 10.7 GB | GPU, resident |
| MoE experts, 36 layers × 3072 experts, NVFP4 | 57.0 GiB (1.58 GiB per layer) | **Host RAM, pinned** |
| Same experts as FP8 / as bf16 | ~110 GB / ~217 GB | Not materialized anywhere |
| Qwen3.5 text encoder | 52 GB | Host RAM, CPU inference, freed before the experts are loaded |
| VAEs | small | CPU; on the GPU only during decode |

GPU budget at 640×384, 10 s (31.4 k tokens per CFG branch):

| Item | GiB |
|---|---|
| Dense weights + VAEs staged | 10.5 |
| Expert ring: 2 layers in NVFP4 | 3.16 |
| Decode scratch: one head (256 experts) in bf16 | 0.47 |
| Activations, one CFG branch (peak in the dense MLP / mHC norm) | ~6.2 |
| **Peak allocated** | **20.4** |

Host RAM cannot hold the text encoder (52 GB) and the pinned expert stack (57 GiB) at the
same time, so the encoder is loaded lazily, released after encoding, and its embeddings are
cached on disk (`MAGI2_TEXT_EMB_CACHE`). Peak host RSS in a full run was 78 GiB.

## 4. What was changed

| Path | Change |
|---|---|
| `configs/local/1gpu_4090.json` | cp = ep = 1. |
| `inference/pipeline/entry.py` | With cp = ep = 1 and no launcher, forms a one-process group (gloo). No torchrun, no NCCL, no all-to-all. |
| `inference/infra/streaming/nvfp4_store.py` | Indexes the checkpoint and reads each MoE layer as one contiguous NVFP4 blob into pinned host memory (`pinned`), or pageable memory with a pinned staging buffer (`staged`), or mmap (`mmap`); `auto` picks by free RAM. |
| `inference/infra/streaming/layer_streamer.py` | Ring of GPU byte buffers. One H2D copy per layer on a dedicated CUDA stream. A `ready` event gates the compute stream; a `free` event gates overwriting. Prefetch wraps across forward passes. |
| `inference/infra/streaming/nvfp4_gpu.py` | Triton kernel: NVFP4 (E2M1 nibbles, tiled E4M3 block scales, fp32 per-expert scale) → bf16, for any expert range. |
| `inference/flash_mh_moe/triton/mh_moe_stream_fwd.py` | `chunk` back end: decode one head to bf16 scratch, run the stock MoE kernel on that expert range. `fused` back end: decode inside the GEMM kernel (kept for comparison). |
| `inference/flash_mh_moe/triton/mh_moe_fwd.py` | Block config for sm_89. The default needs 122 880 B of shared memory; the 4090 limit is 101 376 B. sm_80 selection unchanged. |
| `inference/model/magi2_preview.py` | `MAGI2_MOE_STREAM=1`: expert parameters are not allocated; `_flash_forward` calls the streaming runtime. |
| `inference/pipeline/sampler.py` | `MAGI2_CFG_SEQUENTIAL=1`: cond and uncond run one after the other and are concatenated; the CFG formula is untouched. Per-step log. |
| `inference/pipeline/inference_engine.py` | Lazy text encoder, release, disk cache of embeddings; expert host load after the encoder is gone; GPU ring freed before VAE decode. |
| `inference/infra/streaming/profiler.py` | Per-module time and peak-VRAM attribution (`MAGI2_PROFILE=1`), per-step JSON lines (`MAGI2_STEP_LOG`). |
| `scripts/setup_4090_env.sh`, `scripts/run_local_4090.sh` | Environment build without Docker; launcher. |
| `tools/probe_4090.py`, `test_stream_4090.py`, `test_layer_4090.py`, `bench_moe_4090.py` | Hardware probe, correctness tests, MoE benchmark. |

## 5. Correctness

| Test | Result |
|---|---|
| 1. NVFP4 decode vs the repository decoder (`dequant_experts`) | **Bit-exact**: synthetic tensors covering all 256 packed bytes and 254 finite scale bytes; real layers 2, 19, 37, all three tensors. |
| 2. One MoE layer, 4096 tokens, layers 2 and 19 | `chunk` back end **bit-exact** on the per-(token, expert) outputs, for 1, 4 and 12 heads per chunk. |
| 3. One full DiT layer (mHC + sink attention + MoE), 7560 real-shaped tokens | Streamed vs resident: rel. error 8.6e-4. Resident vs itself, run to run: 8.8e-4. |
| 4. Pipeline, 448×256, 2–6 steps | Runs; video and audio written. |
| 5a. 448×256, 4 s, 100 steps, real text encoder | Prompt-faithful fox in a snowy forest; audio track present. |

Notes on the numbers:

- The final aggregation of expert outputs is a bf16 `scatter_add`, whose result depends on
  summation order. The stock kernel differs from itself run to run by about 1e-3 relative.
  That is why test 2 compares before aggregation and test 3 reports the run-to-run figure.
- `fused` back end: rel. 3.4e-3 before aggregation (different rounding point), so it is not
  the default.
- The A100 path re-quantizes decoded weights to FP8: rel. Frobenius error 0.027 on the
  weights and 3.4e-2 on a MoE layer's output. The 4090 path does not do this.
- NVFP4 itself is about 8 % (rel. Frobenius) away from the bf16 originals. That is a property
  of the published checkpoint and is the same for every path that uses it.

## 6. Performance measurements

### Where the time goes (Nsight Systems)

`nsys profile -t cuda` over three denoising steps at 640×384, 10 s, sequential CFG, eager.
GPU kernel time per denoising step:

| Kernel | First version | After the decoder fix |
|---|---|---|
| NVFP4 → bf16 decode (`_nvfp4_decode_kernel`) | **5.7 s (30.5 %)** | 0.67 s (4.8 %) |
| MoE GEMM (`_mh_moe_chunk_fwd_kernel`) | 3.4 s | 3.5 s (25.3 %) |
| FlashAttention-2 (`flash_fwd_kernel`) | 3.4 s | 3.4 s (24.8 %) |
| Dense bf16 GEMM (cuBLAS, two kernels) | 2.0 s | 2.0 s (14.6 %) |
| Everything else (norms, top-k, cat, casts, mHC, fp32 router GEMM) | ~4 s | ~4 s |
| **Step, wall clock** | **18.3 s** | **13.4 s** |

The GPU is busy for essentially the whole step; the sum of kernel times equals the wall
clock. Host-to-device copies run on their own stream and do not appear as stalls.

### The decoder fix

The first decoder wrote the even and odd elements of each row with two stride-2 stores.
On this stack that cost 2.35 ms per 256 experts, 80 ms per layer. Interleaving in registers
(`tl.interleave`) and issuing one contiguous store takes 0.25 ms, 9.7 ms per layer, and is
bit-identical. Tile shape and warp count made no difference (sweep of 12 configurations).

An earlier revision of this document reported 9.7 ms per layer for the *old* kernel. That
was measured on Triton 3.9.0. Installing MagiCompiler's requirements replaced it with
Triton 3.5.0, on which the same source was 8× slower and also lost the sign of −0.0 in
`where(sign, -mag, mag)`. The sign is now OR-ed into the bit pattern, and the decoder is
bit-exact against the reference on Triton 3.5.0. The 100-step sample in `samples/` was
generated before this fix: its zero weights could carry the wrong sign, which does not change
any product or sum that is not itself zero; the per-(token, expert) MoE outputs were
bit-identical to the reference path in the same environment.

### MoE layer in isolation (layer 19, real routing captured from a 640×384 run, Triton 3.5.0)

31 426 tokens, 2 262 672 routed (token, expert) pairs, 4.45 TFLOP of GEMM.

| Variant | Time | Extra GPU memory |
|---|---|---|
| Stock kernel, experts resident in bf16 (does not fit in a real run) | 47.5–49.7 ms (90–94 TFLOP/s) | 6 GB |
| `chunk`, 1 head per chunk (**default**), decode included | 54.6–54.9 ms | 0.47 GiB |
| `chunk`, 2 / 4 / 12 heads | 55.5 / 55.9 / 55.7 ms | 0.94 / 1.88 / 5.62 GiB |
| NVFP4 → bf16 decode of a whole layer | 9.7 ms | — |

Streaming now costs 10–15 % over a fully resident layer. Block-configuration sweep of the
chunk kernel (17 configurations): best 53.1 ms (`64,32,32,2,4`), default 55.0 ms; larger
tiles exceed the 101 376 B shared-memory limit of sm_89 or are slower.

For scale, cuBLAS bf16 on the same shapes reaches 180 TFLOP/s for one 32 k-row product and
135–143 TFLOP/s for batches of 512–1024 rows per expert. Feeding the kernel activations
pre-sorted into routed order (contiguous rows instead of a gather) did not help
(56.3 vs 54.6 ms) and was not kept. The `fused` back end was 245 ms on Triton 3.9.0 and
was not re-measured.

### Compile mode

`MAGI2_COMPILE=1` (magi_compile on the transformer block) works with expert streaming:
12.3–12.6 s/step instead of 13.4, 21.7 GiB peak instead of 20.4, and 144 s of extra
compile time in the first step of a run. Its output was not compared against eager
mode, so the launcher still defaults to eager.

### Transfer

| Quantity | Value |
|---|---|
| Expert transfer per step | 113.9 GiB (the stack twice, once per CFG branch), 4.58 s on the copy stream, 26.7 GB/s |
| Compute stream waiting for weights | ~0 after the first layer |

With the faster decoder a MoE layer plus its attention still takes about 90 ms of GPU time
per CFG branch, against 64 ms to copy the next layer, so the copy stays hidden.

### Which experts to transfer

Measured on real inputs at 640×384: per layer, 208–227 of 256 experts per head receive at
least one token (81–89 %), and the top 50 % of experts serve 93–99 % of the routed pairs.
Transferring only selected experts would save 11–19 % of the bytes, at the cost of
many small copies, and transfer is not the bottleneck. **Whole-layer transfer is kept.**

## 7. Bottlenecks and limits

- **Disk.** Loading the 57 GiB expert stack takes about 6 minutes on this HDD (0.18 GB/s),
  every run. An NVMe drive would cut this to well under a minute. Page cache cannot help:
  57 GiB pinned plus 57 GiB cached does not fit in 125 GB.
- **PCIe.** Sequential CFG moves the stack twice per step: 4.6 s of copy per step at
  26.7 GB/s, 7.6 minutes per 100 steps. At 640×384 it is hidden behind compute. At 448×256
  it is not: 7.0 s/step sequential vs 3.9 s/step batched, with 4.6 / 2.3 s of copy
  (measured before the decoder fix).
- **GPU compute.** After the decoder fix the step is compute-bound: MoE GEMM 3.5 s,
  attention 3.4 s, dense GEMM 2.0 s, many small kernels ~4 s. The MoE kernel runs at about
  95 TFLOP/s where cuBLAS reaches 135–180 on the same shapes.
- **Where host RAM and expert representation stand.** Neither VRAM nor PCIe limits speed at
  640×384. Keeping frequently used experts decoded on the GPU could save at most the
  remaining decode time (0.67 s per step, 5 %). Moving more to host RAM would matter for
  batched CFG or larger frames, not for this configuration.
- **Text encoder on CPU.** 360 s + 109 s for the two prompts of one sample, once per prompt
  (cached afterwards).
- **VRAM.** 20.4 GiB peak at 640×384, 10 s. 896×512 has not been tried and is not expected
  to fit without streaming the dense weights as well.
- **Build memory.** Compiling flash-attn with its defaults used 107 GB of RAM here and
  triggered `systemd-oomd`. `setup_4090_env.sh` builds one architecture with few jobs.

## 8. Full run: 640×384, 10 s, 125 frames, 100 steps (before the decoder fix)

`scripts/run_local_4090.sh --prompt-file prompts/fox_structured.json --num-inference-steps 100`,
text embeddings already cached, eager mode, sequential CFG. Output:
`samples/rtx4090_fox_640x384_100steps.mp4` (125 frames, 44.1 kHz audio).

| Quantity | Value |
|---|---|
| Wall clock, process start to exit | **36 min 28 s** |
| Denoising, 100 steps | 1838 s (median 18.36 s/step, max 20.2 s) |
| Expert stack, disk → pinned RAM | 318 s (0.19 GB/s) |
| Dense weights to GPU, VAE decode, encode, startup | remainder, about 30 s |
| Text encoding | 0 s (cache hit). Cold: 7.8 min on the CPU. |
| Peak VRAM allocated / reserved | 20.4 / 22.4 GiB |
| Peak host RSS | 78 GiB |
| H2D volume | 11.4 TiB over 7200 layer copies, 458 s on the copy stream, 26.7 GB/s |
| Compute stream waiting for weights | 0.06 s in total (first layer only) |

The 2× A100 port needs about 10 s per step at the same size (19.6 min of denoising).
The clip shows the prompted scene (fox, snowy pine forest, dawn, breath steam); it was
checked by eye only.

## 9. Not done

- Closing the gap between the MoE kernel and cuBLAS; trimming the many small kernels.
- Comparing compile-mode output with eager output.
- Batched CFG at 448×256 by default (it fits and is 1.8× faster there).
- CUDA Graphs.
- Refiner to 1080p.
- A numerical comparison of final videos against the A100 output. Only prompt fidelity
  was checked by eye.

## 10. Flags

| Flag | Default in the launcher | Meaning |
|---|---|---|
| `MAGI2_MOE_STREAM` | 1 | Stream experts from host RAM. |
| `MAGI2_MOE_STREAM_BACKEND` | `chunk` | `chunk` or `fused`. |
| `MAGI2_MOE_CHUNK_HEADS` | 1 | Heads decoded per chunk (0.47 GiB each). |
| `MAGI2_STREAM_BUFFERS` | 2 | Layers in the GPU ring (1.58 GiB each). |
| `MAGI2_STREAM_HOST` | `auto` | `pinned`, `staged`, `mmap`. |
| `MAGI2_CFG_SEQUENTIAL` | 1 | Run CFG branches one at a time. |
| `MAGI2_TEXT_ENC_RELEASE` | 1 | Free the text encoder after encoding. |
| `MAGI2_TEXT_EMB_CACHE` | `../cache/text_emb` | Disk cache for text embeddings. |
| `MAGI2_STEP_LOG` | unset | JSON lines per denoising step. |
| `MAGI2_PROFILE`, `MAGI2_MOE_PROFILE` | 0 | Per-module and per-MoE-phase profiling (slower). |
