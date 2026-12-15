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
| 640×384, 10 s, 3 steps: fused kernels (section 6) | 11.9 s/step, peak VRAM 20.4 GiB (sequential CFG, eager). |
| Same, plus the CUDA MoE kernel reading NVFP4 and the top-k kernel (section 6) | 9.95 s/step, peak VRAM 19.9 GiB. Every kernel exact; `MAGI2_ATTN_SAGE=0`. |
| Same, plus SageAttention FP8 (`MAGI2_ATTN_SAGE=fp8`, approximate). **The launcher default.** | 8.6 s/step over 3 steps; 3-step latent vs the eager reference 0.109 (two reference runs: 0.104). |
| **640×384, 10 s (125 frames), 100 steps, audio**, launcher defaults | **Works. 20.3 min end to end, 8.7 s/step (median 8.68), 869 s of denoising, peak VRAM 19.9 GiB.** Section 8. |
| Same with exact attention (`MAGI2_ATTN_SAGE=0`) | 22.6 min end to end, 10.0 s/step (median 10.04), 1005 s of denoising. |
| Same, fused kernels but the Triton MoE kernel | 25.7 min end to end, 11.9 s/step, 1190 s of denoising. |
| Same, decoder fix only (no fused kernels) | 28.3 min end to end, 13.5 s/step, 1349 s of denoising. |
| Same, first version | 36.5 min end to end, 18.4 s/step, 1838 s of denoising. |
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

The 4090 **does** have FP8 tensor-core GEMM. It is reached through cuBLASLt
(`torch._scaled_mm`), not through `torch.matmul`, which rejects FP8 dtypes on every GPU
(`addmm_cuda not implemented for Float8_e4m3fn`). An earlier version of this document
concluded from that error that sm_89 has no FP8 path; that was wrong.

| Shape (M × K × N) | bf16 `matmul` | FP8 `_scaled_mm` |
|---|---|---|
| 31,426 × 3,072 × 9,216 (the qkv projection) | 195 TFLOP/s | 387 TFLOP/s |
| 32,768 × 1,280 × 256 | 170 | 332 |
| 32,768 × 256 × 1,280 | 183 | 209 |
| 31,426 × 12,288 × 3,072 | 183 | 219 |
| 4,096 × 256 × 1,280 | 104 | 129 |
| 512 × 256 × 1,280 (a small expert) | 31 | 17 |

It is not used. FP8 GEMM needs **both** operands in FP8, so activations must be quantized
too: on Gaussian inputs the product then differs from the fp32 result by 3.8 % (the kernel
itself is accurate to 1.7e-3 on the quantized inputs). The NVFP4 weights are not exactly
representable in E4M3 either; the A100 path's FP8 re-quantization costs 0.027 on the weights
(section 5). The path used here keeps NVFP4 in memory, decodes to **bf16** on the GPU and
runs bf16 tensor-core kernels.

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

### What "the same output" can mean for this model

Two findings limit how any change upstream of a MoE router can be checked.

**A MoE layer amplifies fp32 rounding.** The router picks the top 6 of 256 experts per
(token, head). Layer 19, 31,442 tokens, real weights: evaluating the mHC projection through
fp64 instead of fp32 — no other change, no new kernel — moves the MoE input by 1.1e-3 (bf16
values flipping by one ulp), swaps the expert set in 0.56 % of the 377,304 (token, head)
slots, and changes the layer output by **2.1e-2**. A relative error of 1e-3 on a MoE layer's
output is therefore not attainable by anything that changes rounding before the router,
however exact. Test 3 above reaches 8.6e-4 only because both sides feed the router
bit-identical inputs.

**The pipeline does not reproduce itself.** Two runs of the same eager configuration, same
seed, 640×384, 3 steps, differ in the final latent by **rel. L2 0.104** (cosine 0.9946,
PSNR 29.6 dB): the unordered `scatter_add` perturbs one layer by ~1e-3 and the routers of
the following layers amplify it.

Changes are therefore judged by (a) a dense layer (layer 0, no router), where the unfused
path is deterministic, and (b) the final latent against the run-to-run figure above.
`tools/test_fused_4090.py` does (a); `tools/compare_latents_4090.py` does (b).

| Change | Dense layer 0, rel. error | 3-step latent vs eager reference (rel. L2 / cosine) |
|---|---|---|
| Eager reference, second run | 0 | 0.104 / 0.9946 |
| Fused kernels (`MAGI2_FUSED_OPS=1`) | 8.8e-4 (1.5 % of bf16 values move by one ulp) | 0.100 / 0.9950 |
| SageAttention, INT8 QK + fp16 PV | 3.5e-3 | not run |
| SageAttention, INT8 QK + FP8 PV, with fused kernels | 4.5e-3 | 0.091 / 0.9959 |
| `MAGI2_COMPILE=1` with fused kernels, two runs | — | 0.088 / 0.9962 and 0.102 / 0.9948 |

The fused kernels evaluate the same formulas in fp32; standalone they differ from the
operations they replace by 1.1e-5 (q/k), 0 (gate) and 2.8e-6 (mHC projection). The 8.8e-4
on the layer output is those differences rounded to bf16.

## 6. Performance measurements

### Where the time goes (Nsight Systems)

`nsys profile -t cuda` over three denoising steps at 640×384, 10 s, sequential CFG, eager.
GPU kernel time per denoising step:

| Kernel | First version | After the decoder fix | With fused kernels |
|---|---|---|---|
| NVFP4 → bf16 decode (`_nvfp4_decode_kernel`) | **5.7 s (30.5 %)** | 0.67 s | 0.67 s |
| MoE GEMM (`_mh_moe_chunk_fwd_kernel`) | 3.4 s | 3.5 s | 3.5 s (30 %) |
| FlashAttention-2 (`flash_fwd_kernel`) | 3.4 s | 3.4 s | 3.4 s (28 %) |
| Dense bf16 GEMM (cuBLAS) | 2.0 s | 2.0 s | 2.0 s (17 %) |
| Everything else | ~4 s | ~3.6 s | ~2.0 s |
| **Step, wall clock** | **18.3 s** | **13.4 s** | **11.9 s** |

The CUDA MoE kernel and the top-k kernel (below) came after this profile and bring the step
to 9.95–10.0 s. That configuration was not profiled with Nsight; from the isolated layer
timings, MoE GEMM plus decode went from 4.2 s to about 2.3 s and top-k from 0.29 s to 0.03 s.

"Everything else" after fusion, per step: mHC `hyper_connect` 0.32 s, top-k 0.29 s,
mHC norm + projection 0.28 s, PyTorch elementwise 0.28 s, mHC `apply_hpre` 0.16 s, `cat`
0.13 s, fp32 router GEMM 0.08 s, q/k norm + RoPE 0.08 s.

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
bit-exact against the reference on Triton 3.5.0. (The first 100-step sample was generated
before this fix: its zero weights could carry the wrong sign, which does not change any
product or sum that is not itself zero. The sample now in `samples/` was generated after it.)

### Fused kernels (`MAGI2_FUSED_OPS=1`, default in the launcher)

The small kernels were not slow because there were many of them: the GPU was 99.6 % busy
and the 7,000 launches per step shorter than 50 µs added up to 0.06 s. They were slow
because each one read and wrote a whole activation tensor (q, k and v are 188 MB each in
bf16 and 377 MB in fp32; the mHC streams are 772 MB). CUDA Graphs would not have helped;
doing the work in fewer passes did. `inference/model/fused_ops.py`:

| Kernel | Replaces | Before | After |
|---|---|---|---|
| `qk_norm_rope` | clone, RMSNorm (fp32 out), index_select, 3× cat, 2× mul, add, cast — for q and for k | 6.9 ms | 0.46 ms |
| `norm_project` | RMSNorm over the 12,288-wide mHC streams (1.5 GB fp32 intermediate) + fp32 `sgemm` onto 24 outputs | 4.5 ms | 1.6–1.8 ms |
| `permute_gate` | index_select, sigmoid, mul, cast | 0.86 ms | 0.44 ms |

One dense layer: 118 → 101 ms. Pipeline: **13.4 → 11.9 s/step**, same 20.4 GiB peak.

Three things that were wrong on the first attempt and are worth knowing:

- RoPE rotates 96 of the 128 head dimensions; the other 32 pass through.
- Layers outside `mm_layers` have a single norm weight (`num_modality == 1`) although the
  dispatcher still reports three groups. Indexing the weight by group read out of bounds.
- `tl.dot` on fp32 operands defaults to TF32 (10-bit mantissa): 8e-4 error instead of
  2.8e-6. The mHC projection asks for `input_precision="ieee"`.

The "fp32 router GEMM" is 0.08 s per step. The fp32 GEMM that mattered (0.32 s) was the mHC
projection, now inside `norm_project`. The router GEMM was left in fp32: moving its logits
to bf16 would change which experts are selected.

### Attention

`Attention.forward` calls FlashAttention-2 2.8.3 (`flash_fwd_kernel`, head dim 128, 24 heads,
non-causal, bf16, no softcap) once per layer per CFG branch: 43 ms for 31,426 tokens, about
283 TFLOP/s. The sink is not a mask and causes no fallback: the "sh" sink is one logit per
head that joins the softmax and contributes no value, so it is applied after the kernel from
the returned log-sum-exp (`out *= exp(lse − logaddexp(lse, lse_sink))`).

SageAttention (INT8 Q·Kᵀ) was built for sm_89 and wired in behind `MAGI2_ATTN_SAGE=fp16|fp8`
(`inference/model/sage_attention.py`). It is off in the code and, at the user's decision after
the 100-step comparison in section 8, on (`fp8`) in the 4090 launcher. It returns the log-sum-exp, so the
same sink correction applies.

| Kernel, 31,426 tokens | Time | vs FA2 on synthetic q/k/v | Dense layer 0, real weights |
|---|---|---|---|
| FlashAttention-2, bf16 | 46.7 ms | — | — |
| Sage, INT8 QK + fp16 PV | 36.2 ms | 7.9e-3 | 3.5e-3, −10 ms per layer |
| Sage, INT8 QK + FP8 PV | 27.5–28.9 ms | 2.8e-2 | 4.5e-3, −16 ms per layer |

That is 1.3–1.7× on the kernel, not 2×, and the layer error is 4–5× that of the fused
kernels. In the pipeline, FP8 PV with the fused kernels gives **10.5 s/step** (11.9 without),
and its 3-step latent is as close to the eager reference (0.091) as a second eager run is
(0.104) — which says only that three steps cannot tell them apart. It is an approximation
at the kernel level.

A 100-step run with it (same prompt and seed as section 8): 23 min 19 s end to end, 1047 s
of denoising, median 10.46 s/step, 20.4 GiB peak. The clip shows the same scene, the same
fox and the same motion as the default run; details differ by a few pixels.

| 100-step clip compared with the launcher-default clip | PSNR | SSIM |
|---|---|---|
| Decoder fix only (no fused kernels; another exact run) | 30.7 dB | 0.950 |
| SageAttention FP8 + fused kernels | 29.0 dB | 0.926 |

One pair each, so this is an indication, not a measurement of the distribution. In this
earlier pair (Triton MoE kernel) Sage landed somewhat further from the exact run than a
second exact run did; in the later pair of section 8 (CUDA MoE kernel) it landed closer
(34.0 dB / 0.967 against 29.9 dB / 0.942 for two exact runs). The final latents of the
earlier Sage and exact runs differ by 0.161 (cosine 0.987); there is no second exact latent
at 100 steps to compare that with. It is an approximation at the kernel level, and whether
1.4 s per step is worth it is a decision for whoever uses the output. That decision was
taken after the section 8 run: **the launcher now enables it (`fp8`)**, and
`MAGI2_ATTN_SAGE=0` restores exact attention.

### MoE GEMM: what was tried

The chunk kernel runs at 94–103 TFLOP/s on real routing. Two explanations were tested and
both were wrong:

- **Sorted tokens + cuBLAS batched GEMM.** Experts bucketed by token count, padded, three
  `bmm` per bucket, real routing of layer 19: the GEMMs alone take 48–52 ms
  (86–92 TFLOP/s on the real pairs, 5–23 % padding), against about 45 ms for the GEMM part
  of the Triton kernel. With the gather, SwiGLU and scatter the path takes 198–258 ms.
- **L2 locality.** With all tokens of a head routed to *one* expert — weights always in L2,
  M as large as it can be — the kernel reaches 102–106 TFLOP/s; with 4, 32 or 256 equally
  loaded experts, 98–106. Locality and M are not what limits it.

What limits it is the kernel itself and the weight traffic it implies; see the next
subsection.

### A hand-written MoE kernel (`MAGI2_MOE_STREAM_BACKEND=cuda_nvfp4`, default in the launcher)

`inference/flash_mh_moe/cuda/mh_moe_chunk_fwd.cu`: CUDA with inline `mma.sync`, `ldmatrix`
and `cp.async`, compiled by nvcc on first use (about a second, no PyTorch headers) and
launched through ctypes on PyTorch's current stream.

Why the Triton kernel stops at about 100 TFLOP/s: every 64-token tile reads the expert's
whole 1.9 MB of weights, so at that rate the weights move through the L2 cache at 1.6 TB/s.
FlashAttention-2 does twice as much arithmetic per byte it reads. The remedy is more rows
per weight byte, which Triton could not give (a 128-row tile exceeds its shared memory and
registers). The CUDA kernel:

- one block = 128 routed tokens of one expert, 8 warps, 16 rows each;
- the 128×256 activation tile is gathered into shared memory once per tile, not re-read
  from global memory for each of 20–40 slices;
- the hidden dimension is walked 16 units at a time; the W_gate / W_up rows of a slice are
  staged while the down-projection of the previous slice runs, and the W_down columns while
  the gate / up products run, so one buffer of each suffices (96.8 KB of the 99 KB available);
- gate and up accumulators become the A operand of the down-projection in registers (the
  accumulator layout of two 16×8 tiles is the operand layout of one 16×16), with no trip
  through memory;
- the 16×256 fp32 output accumulator of a warp stays in registers for the whole tile
  (223–237 registers per thread, no spills);
- the bf16 scatter-add is a 32-bit compare-and-swap over two adjacent elements, with four
  reads in flight ahead of the swaps.

Two variants share that structure:

- `cuda` runs on the decoded bf16 scratch, staging slices with `cp.async`.
- `cuda_nvfp4` reads NVFP4 itself. Packed words and block scales of the next slice are read
  into registers before the MMA phase and decoded into shared memory after it, so the
  memory latency hides behind the arithmetic. |E2M1| is {1, 1.5}·2^k and its product with
  the block scale is exact, so a block of 16 weights needs two bf16 products and each weight
  an exponent adjustment, two weights per 32-bit word. The separate decode pass and its
  1.4 GiB of scratch disappear and the weight traffic drops to a quarter; in exchange each
  tile decodes its expert again (about six tiles per expert).

Real routing, real weights, whole layer including any decode (`tools/test_moe_cuda_4090.py`):

| Layer | Triton `chunk` | `cuda` | `cuda_nvfp4` | Per-(token, expert) outputs |
|---|---|---|---|---|
| 2 | 54.6 ms | 35.3 ms | 32.3 ms | all three bit-identical |
| 19 | 54.9 ms | 35.3 ms | 32.3 ms | all three bit-identical |
| 37 | 55.6 ms | 35.7 ms | 32.4 ms | all three bit-identical |

The outputs before aggregation are **bit-identical** to the Triton kernel's on all 2.26
million routed pairs of each layer. After the bf16 scatter-add the three back ends are
equally far (3.0–3.2e-3) from the same sum taken in fp32, which is the rounding of the
aggregate itself; they differ from one another by 5–9e-4, the order of the additions.

Two things found on the way:

- SwiGLU was a fifth of the kernel's time with `expf` and an exact divide. With CUDA's
  `__expf` / `__fdividef` it is 5 ms per layer faster — and that is what made the outputs
  bit-identical to Triton, which uses the same fast exponential. With `expf` they differed
  by 2e-5.
- The first `cuda_nvfp4` was slower than `cuda` (40.2 vs 38.0 ms): decoding weight by weight
  cost more than the decode pass it replaced. Decoding two weights per word made it the
  fastest.

Where the bf16 variant's time goes (variants with parts disabled, layer 19): gate / up
products about 11 ms, down-projection 5 ms, staging the weights 5.7 ms, output scatter
2.3 ms (4.6 ms before reading ahead), the rest in barriers and overhead. 9.1 % of the tile
rows are padding at 128 rows per tile.

In the pipeline: 11.9 → 10.65 s/step with `cuda` (before the SwiGLU change) and
**10.2 s/step with `cuda_nvfp4`**, peak VRAM 19.9 GiB instead of 20.4; 3-step latents vs the
eager reference 0.086 and 0.091 (two reference runs: 0.104). With the top-k kernel below:
9.92–9.97 s/step over 3 steps (latent 0.090), median 10.04 over 100. Without nvcc the runtime falls
back to the Triton kernel and says so.

### Top-k of the router (`fused_ops.topk_rows`, part of `MAGI2_FUSED_OPS`)

`torch.topk(scores, 6)` over 256 experts was 0.29 s per step (4 ms per layer). A kernel that
keeps 16 rows in registers and takes the maximum six times does it in 0.45 ms. On the real
router scores of layers 2, 19 and 37 (377,112 rows each) it selects the same experts with
the same values in every row, and in the same order in all but one or two rows per layer
(exactly equal scores; the lowest index goes first). On synthetic scores made of ties it
still selects the same set as `torch.topk`. `tools/test_fused_4090.py --topk`.

### MoE layer in isolation (layer 19, real routing captured from a 640×384 run, Triton 3.5.0)

31 426 tokens, 2 262 672 routed (token, expert) pairs, 4.45 TFLOP of GEMM.

| Variant | Time | Extra GPU memory |
|---|---|---|
| Stock kernel, experts resident in bf16 (does not fit in a real run) | 47.5–49.7 ms (90–94 TFLOP/s) | 6 GB |
| `chunk`, 1 head per chunk (**default**), decode included | 54.6–54.9 ms | 0.47 GiB |
| `chunk`, 2 / 4 / 12 heads | 55.5 / 55.9 / 55.7 ms | 0.94 / 1.88 / 5.62 GiB |
| NVFP4 → bf16 decode of a whole layer | 9.7 ms | — |

Streaming now costs 10–15 % over a fully resident layer. Block-configuration sweep of the
chunk kernel (17 configurations): best `64,32,32,2,4`; larger tiles and three pipeline stages
exceed the 101 376 B shared-memory limit of sm_89, smaller ones are slower. On real routing:

| Layer | `64,64,32,2,4` (code default) | `64,32,32,2,4` (launcher default) | Output difference |
|---|---|---|---|
| 2 | 55.0 ms | 52.8 ms | 3.5e-4 |
| 19 | 56.1 ms | 52.9 ms | 3.4e-4 |
| 37 | 55.2 ms | 53.1 ms | 2.8e-4 |

The two differ only in the order of fp32 partial sums. The launcher uses the faster one; the bit-exactness tests run with the code default. In the
pipeline the gain is at the edge of what can be measured: steps 2–3 took 11.81–11.84 s
against 11.86–11.93 s.

For scale, cuBLAS bf16 on the same shapes reaches 180 TFLOP/s for one 32 k-row product and
135–143 TFLOP/s for batches of 512–1024 rows per expert. Feeding the kernel activations
pre-sorted into routed order (contiguous rows instead of a gather) did not help
(56.3 vs 54.6 ms) and was not kept. The `fused` back end was 245 ms on Triton 3.9.0 and
was not re-measured.

### Compile mode

`MAGI2_COMPILE=1` (magi_compile on the transformer block) works with expert streaming and
with the fused kernels, which are registered as `triton_op`s. Measured with the fused
kernels, 3 steps, two consecutive runs:

| | Eager | Compiled, first run | Compiled, second run (cache on disk) |
|---|---|---|---|
| First step | 13.4 s | 89.5 s | 63.7 s |
| Later steps | 11.86–11.96 s | 11.69–11.75 s | 11.65–11.73 s |
| Peak VRAM | 20.4 GiB | 20.8 GiB | 20.8 GiB |
| 3-step latent vs eager reference (rel. L2) | 0.104 (second eager run) | 0.088 | 0.102 |

The output is as close to eager as eager is to itself. But the fused kernels took most of
what compilation used to give (12.5 vs 13.4 s before them): 0.2 s per step now, against
50–78 s of compilation per run even with the 1.1 GB cache in place. That pays back after
260–390 steps, so **the launcher stays eager**. Before the fused kernels were registered as
ops with an explicit sequence length, compilation failed in MagiCompiler's
`remove_useless_ops` pass (`GuardOnDataDependentSymNode`): the output shape was a sum of
data-dependent modality group sizes.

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
- **GPU compute.** The step is compute-bound: attention 3.4 s, MoE about 2.3 s including
  its decode, dense GEMM 2.0 s, everything else about 2.3 s (10.0 s). Attention runs at about
  283 TFLOP/s, cuBLAS at 180–195 and the MoE kernel at about 165 on decoded weights.
- **What 9.5 s/step would take.** The target was not reached: 10.0 s. No single exact item
  worth half a second is left in the measurements. The MoE kernel still spends about a
  third of its time outside the tensor cores, and 9 % of its tile rows are padding.
  SageAttention FP8 crosses the line (8.68 s/step over 100 steps together with the kernels
  above), but it is an approximation: 4.5e-3 on a dense layer, above the 1e-3 criterion,
  and its 3-step latent is 0.109 from the reference where two exact runs are 0.104 apart.
  It is the launcher default; `MAGI2_ATTN_SAGE=0` gives the exact 10.0 s/step.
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

## 8. Full run: 640×384, 10 s, 125 frames, 100 steps

`scripts/run_local_4090.sh --num-inference-steps 100` (prompt `prompts/fox_structured.json`),
text embeddings already cached, eager mode, sequential CFG. Five runs of the same command
at five stages of the port; the last is `samples/rtx4090_fox_640x384_100steps.mp4`
(125 frames, 44.1 kHz audio).

| Quantity | First version | Decoder fix | + fused kernels | + CUDA MoE kernel (bf16) | + NVFP4 kernel, top-k (exact attention) |
|---|---|---|---|---|---|
| Wall clock, process start to exit | 36 min 28 s | 28 min 19 s | 25 min 40 s | 23 min 44 s | **22 min 36 s** |
| Denoising, 100 steps | 1838 s | 1349 s | 1190 s | 1074 s | **1005 s** |
| Median step | 18.36 s | 13.47 s | 11.89 s | 10.73 s | **10.04 s** |
| Expert stack, disk → pinned RAM | 318 s | 318 s | about 320 s | about 320 s | about 320 s |
| Peak VRAM allocated | 20.4 GiB | 20.4 GiB | 20.4 GiB | 20.4 GiB | 19.9 GiB |
| Peak host RSS | 78 GiB | 78 GiB | 78 GiB | 78 GiB | 78 GiB |

Text encoding was a cache hit in all five (cold: 7.8 min on the CPU). The first version
moved 11.4 TiB over 7200 layer copies in 458 s on the copy stream (26.7 GB/s), with the
compute stream waiting 0.06 s in total; that part is unchanged.

The 2× A100 port needs about 10 s per step at the same size (19.6 min of denoising); one
4090 now needs 16.7 min of denoising for the same job, after a slower start.
All five clips show the prompted scene (fox, snowy pine forest, dawn, breath steam) and
carry an audio track (mean −35.6 dB, peak −11.3 dB in the last); they were checked by eye
only, and the audio was not listened to. As section 5 explains, the runs are different
samples of the same prompt, not reproductions of one another: the last two clips compare at
PSNR 29.9 dB / SSIM 0.942, like any two exact runs.

**The same run with SageAttention FP8** (`MAGI2_ATTN_SAGE=fp8`, now the launcher default;
the table above is `MAGI2_ATTN_SAGE=0`): 20 min 19 s end to end, 869 s of denoising, median 8.68 s/step, peak VRAM
19.9 GiB. The clip shows the same scene and motion as the exact run (three frames
compared by eye); against the exact run it measures PSNR 34.0 dB / SSIM 0.967, closer
than two exact runs are to each other (29.9 dB / 0.942). Audio is present at a similar
level (mean −35.6 dB, peak −12.2 dB) and was not listened to. One prompt and one seed;
the layer-level error of 4.5e-3 stands. The repository's sample is this clip.

## 9. Not done

- Tuning the CUDA MoE kernel further (9 % of its tile rows are padding; its down-projection
  is slower per flop than its gate / up products).
- Sharing one NVFP4 decode between the two CFG branches of a layer; a dedicated top-k kernel.
- Enough 100-step pairs to say whether SageAttention is distinguishable from run-to-run
  variation (one pair was compared, section 6).
- FP8 dense GEMM (`torch._scaled_mm`): available and up to 2× faster, not wired in because
  it quantizes activations.
- Step caches (TeaCache, first-block cache): they skip model evaluations and change the
  output; not attempted.
- Batched CFG at 448×256 by default (it fits and is 1.8× faster there).
- CUDA Graphs: measured to be pointless here (GPU 99.6 % busy, launch overhead 0.06 s/step).
- Refiner to 1080p.
- A numerical comparison of final videos against the A100 output. Only prompt fidelity
  was checked by eye.

## 10. Flags

| Flag | Default in the launcher | Meaning |
|---|---|---|
| `MAGI2_MOE_STREAM` | 1 | Stream experts from host RAM. |
| `MAGI2_MOE_STREAM_BACKEND` | `cuda_nvfp4` | `cuda_nvfp4` (hand-written kernel decoding NVFP4 itself; no scratch), `cuda` (same kernel on decoded bf16), `chunk` (Triton; also the fallback of the first two without nvcc), `fused` (Triton, slow). Code default `chunk`. |
| `MAGI2_CUDA_KERNEL_CACHE` | `~/.cache/magi2/cuda_kernels` | Where the compiled kernel library is kept. |
| `MAGI2_MOE_CHUNK_HEADS` | 1 | Heads decoded per chunk (0.47 GiB each). |
| `MAGI2_STREAM_BUFFERS` | 2 | Layers in the GPU ring (1.58 GiB each). |
| `MAGI2_STREAM_HOST` | `auto` | `pinned`, `staged`, `mmap`. |
| `MAGI2_CFG_SEQUENTIAL` | 1 | Run CFG branches one at a time. |
| `MAGI2_MOE_BLOCK_CONFIG` | `64,32,32,2,4` | Tile shape of the Triton `chunk` kernel; code default `64,64,32,2,4`. |
| `MAGI2_COMPILE` | 0 | magi_compile on the transformer block. Works; not worth its compile time (section 6). |
| `MAGI2_FUSED_OPS` | 1 | Fused q/k norm + RoPE, output gate and mHC norm + projection kernels. Off in every other launcher. |
| `MAGI2_ATTN_SAGE` | `fp8` | `fp8` or `fp16`: SageAttention instead of FlashAttention-2 (approximate). `0`: exact. Code default unset (exact). Needs the `sageattention` package, which `setup_4090_env.sh` builds; without it the launcher falls back to exact attention and says so. |
| `MAGI2_STEP_CACHE` | unset | Threshold of the step cache (section 11); `0.03` caches 44 of 100 steps. Changes the sampler. |
| `MAGI2_STEP_CACHE_WARMUP`, `_TAIL`, `_MAX_SKIP`, `_AUDIO_WEIGHT`, `_LIVE_TAIL` | 5, 3, 3, 1.0, 0 | Steps always evaluated at the start / end, longest cached run, weight of the audio distance, layers kept live on cached steps. |
| `MAGI2_CFG_INTERVAL`, `MAGI2_CFG_INTERVAL_MODE`, `MAGI2_CFG_REFRESH` | unset, `drop`, 0 | Unconditional forward only on a fraction of the steps (section 11). Hurts the audio. |
| `MAGI2_NAN_CHECK` | 0 | `1`: check every layer's output and the MoE output; `2`: every tensor of a layer. |
| `MAGI2_SYNC_FIRST_STEP` | 1 | Wait for the GPU after every part of a layer during the first step of a run (section 11, workaround). |
| `MAGI2_SAVE_LATENT_PATH` | unset | Directory for the final latent (for `tools/compare_latents_4090.py`). |
| `MAGI2_TEXT_ENC_RELEASE` | 1 | Free the text encoder after encoding. |
| `MAGI2_TEXT_EMB_CACHE` | `../cache/text_emb` | Disk cache for text embeddings. |
| `MAGI2_STEP_LOG` | unset | JSON lines per denoising step. |
| `MAGI2_PROFILE`, `MAGI2_MOE_PROFILE` | 0 | Per-module and per-MoE-phase profiling (slower). |

## 11. Sampling shortcuts (they change the algorithm; all off by default)

Sections 1–10 keep the sampler as upstream: 100 UniPC steps (`solver_order` 2, flow shift 5),
two forwards per step. This section is about doing fewer block evaluations. Everything here
changes what is computed, is behind a flag, and is off unless the flag is set.

**How it is judged.** Each variant is one 640×384 / 10 s clip with the launcher defaults
(SageAttention FP8), same prompt and seed, compared with the 100-step clip of section 8:
PSNR / SSIM of the frames, relative L2 of the final video latent, and for the audio its
level, the SNR of the waveform and the correlation of its 50 ms loudness envelope. The
floor is what a second run of the *same* settings gives, because runs do not reproduce
(section 5): **31.6 dB / 0.954, latent 0.116, audio SNR 14.3 dB, envelope 0.988.**
`tools/compare_sweep_4090.py`.

All variants of a table ran in one process (`entry.py --sweep variants.json`), so the
expert stack was read from disk once.

### Step cache (`MAGI2_STEP_CACHE=<threshold>`, `inference/model/step_cache.py`)

First-Block Cache / TeaCache on the transformer block. Layer 0 always runs. The change of
its residual from the previous step (relative L1, on every 8th token, video and audio
separately, the larger of the two) is accumulated; while the sum is under the threshold
the other 39 layers are skipped and the block output is `x_1` plus the residual
`x_out − x_1` of the last evaluated step. The two CFG branches keep separate residuals and
share one decision. The first 5 and last 3 steps are always evaluated, at most 3 steps in
a row are cached.

A cached step takes 0.30 s instead of 8.7 s. The distance is large in the first 8 steps
(0.11 → 0.02), flat at 0.012–0.017 in the middle and rises to 0.09 at the end; audio moves
faster than video from step 12 on, so audio usually decides.

| Variant | Cached steps | Block evaluations | Denoising | PSNR / SSIM | Latent | Audio: level, SNR, envelope |
|---|---|---|---|---|---|---|
| none (second run of the reference settings) | 0 | 200 | 869–904 s | 31.6 dB / 0.954 | 0.116 | −35.7 dB, 14.3 dB, 0.988 |
| `MAGI2_STEP_CACHE=0.02` | 31 | 138 | 622 s | 29.7 dB / 0.940 | 0.150 | −35.8 dB, 9.6 dB, 0.980 |
| **`MAGI2_STEP_CACHE=0.03`** | 44 | 112 | **511 s** | 29.1 dB / 0.931 | 0.162 | −35.9 dB, 12.0 dB, 0.991 |
| `MAGI2_STEP_CACHE=0.03`, earlier run | 43 | 114 | 516 s | 28.2 dB / 0.913 | 0.188 | −35.8 dB, 12.4 dB, 0.987 |
| `MAGI2_STEP_CACHE=0.03`, single run from the launcher | 43 | 114 | 524 s | 28.6 dB / 0.919 | 0.178 | −35.9 dB, 9.3 dB, 0.978 |
| `MAGI2_STEP_CACHE=0.045` | 59 | 82 | 380 s | 24.4 dB / 0.846 | 0.263 | −35.9 dB, 10.0 dB, 0.980 |
| `MAGI2_STEP_CACHE=0.045`, last 2 layers live (`MAGI2_STEP_CACHE_LIVE_TAIL=2`) | 59 | 82 | 411 s | 26.5 dB / 0.892 | 0.216 | −36.0 dB, 9.4 dB, 0.979 |
| `MAGI2_STEP_CACHE=0.03`, last 2 layers live | 45 | 110 | 524 s | 28.5 dB / 0.919 | 0.173 | −35.9 dB, 10.2 dB, 0.983 |

At 0.03 the clip is 2.5–3.4 dB further from the reference than a rerun is, with the audio
envelope unchanged; at 0.045 the picture has visibly moved away (same scene and motion,
different detail). Frames of all of them were looked at and none shows artifacts.

*Live tail*: with `MAGI2_STEP_CACHE_LIVE_TAIL=2` the residual covers layers 1–37 and the
two dense layers after them run on cached steps too (0.64 s per cached step instead of
0.30 s, peak VRAM 20.8–21.1 GiB). At 0.045 that recovers 2 dB (one run each, and two runs
of one setting differ by about 1 dB); at 0.03 it changes nothing measurable.

Things that did not help:

- *Extrapolating the residual* linearly in the timestep from the last two evaluated steps:
  26.1 dB / 0.886 against 29.1 dB / 0.931 at the same 44 cached steps. Removed.
- *Keeping the residuals on the GPU*: two residuals and `x_1` are 2.3 GiB at the peak of
  the step; the card filled up (allocator mapping failures, 22.6 GiB allocated). They now
  live in pinned host memory (three 0.77 GB copies per evaluated forward, 0.2 s per step);
  peak VRAM 20.4–20.5 GiB.

### CFG interval (`MAGI2_CFG_INTERVAL=lo,hi`)

The unconditional forward runs only on steps with `lo ≤ step / steps < hi`; elsewhere the
conditional velocity is used alone. An unguided step takes 4.3 s instead of 8.7 s.

| Variant | Block evaluations | Denoising | PSNR / SSIM | Audio: level, SNR, envelope |
|---|---|---|---|---|
| `0,0.7` | 170 | 738 s | 30.0 dB / 0.942 | −36.9 dB, 1.6 dB, 0.949 |
| `0,0.5` | 150 | 652 s | 29.9 dB / 0.937 | −38.9 dB, 0.3 dB, 0.848 |
| `0,0.5`, guidance term of the last guided step carried over (`MAGI2_CFG_INTERVAL_MODE=reuse`) | 150 | 652 s | 25.7 dB / 0.868 | −32.2 dB (peak −3.3 dB), −3.8 dB, 0.864 |

The picture tolerates it; **the audio does not**. Without guidance in the last half the
track is 3 dB quieter and its envelope no longer follows the reference; carrying the
guidance term over instead overshoots (3.5 dB louder, peaks near clipping). The two
modalities share one forward, so the unconditional pass cannot be dropped for video only.
Not recommended; the flag stays for experiments.

### Fewer steps

The solver is already second order (UniPC with corrector), so there is no solver to
upgrade; what can change is the step count.

| Variant | Block evaluations | Denoising | PSNR / SSIM vs the 100-step clip | Audio: level, envelope |
|---|---|---|---|---|
| 60 steps | 120 | 522 s | 19.3 dB / 0.674 | −35.4 dB, 0.896 |
| 40 steps | 80 | 347 s | 19.2 dB / 0.656 | −36.2 dB, 0.918 |
| 50 steps + `MAGI2_STEP_CACHE=0.06` | 52 | 238 s | 19.4 dB / 0.690 | −37.4 dB, 0.958 |

A different step count gives a different clip: same scene, composition and motion, other
details, 19 dB from the 100-step one whatever the count (60 and 40 steps are 18.8 dB from
each other). PSNR against the 100-step clip therefore cannot rank these; by eye all three
are clean and sharp. They are a different trade from the step cache, which stays close to
the 100-step clip.

### Hot experts resident on the GPU: no

The idea was to spend the 3–4 GiB of free VRAM on the most used experts. It cannot make a
step faster, for two measured reasons. The copy of the next layer is already hidden
(section 6: the compute stream waits about 0 ms for weights), and it does not slow the MoE
kernel down either: layer 19 takes 32.3–32.9 ms with zero, one or two whole-layer copies
(1.58 GiB, 63.6 ms each) running on the copy stream at the same time. There is no
contention to remove. With the step cache the free VRAM is in any case smaller
(20.5 GiB peak).

### What it adds up to

| | Denoising | Cold start, end to end | Hot start (measured in a `--sweep` process) |
|---|---|---|---|
| default | 869 s | 20.3 min | 907 s = 15.1 min (the run that also recorded cache distances) |
| `MAGI2_STEP_CACHE=0.03` | 511–524 s | **15.5 min** (15 min 31 s; 524 s of denoising, 28.6 dB / 0.919) | 519 s and 506 s (second prompt) = 8.4–8.7 min |
| `MAGI2_STEP_CACHE=0.045` | 380 s | not run | 384 s = 6.4 min |
| 40 steps | 347 s | not run | 351 s = 5.8 min |
| 50 steps + `MAGI2_STEP_CACHE=0.06` | 238 s | not run | 241 s = 4.0 min |

Hot start is the wall time of one variant inside a sweep (denoising, VAE decode, mp4), not the
first one of the process; decode and write add 3–4 s to the denoising time. The cold start
adds 5.3 min of reading 57 GiB from a SATA disk at 0.19 GB/s, which nothing here touches.
The stated goal of 5–8 minutes in total is met hot by `0.045` (with visible drift from the
reference) and by the reduced-step rows (a different clip from the 100-step one);
`0.03`, the setting that stays close to the reference, is at 8.4–8.7 min hot.

### A second prompt

`prompts/eval/01_talking_head.json` (a woman speaking two sentences to the camera), same
settings, against its own 100-step clip:

| Variant | Cached steps | Denoising | PSNR / SSIM | Latent | Audio: level, SNR, envelope |
|---|---|---|---|---|---|
| none | 0 | 887 s | reference | | −29.5 dB |
| `MAGI2_STEP_CACHE=0.03` | 45 | 502 s | 29.3 dB / 0.927 | 0.258 | −29.5 dB, 4.3 dB, 0.996 |

Same face, expressions and framing in the frames compared; the speech has the same level
and loudness envelope. There is no rerun of this prompt to give its floor, and the speech
was not listened to.

### A bug found on the way: generations after the 6th in one process

With `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` (the launcher's setting) the
**7th generation of one process is not finite**: the hidden state after layer 2, the
first MoE layer, in the first forward of the run; the MoE kernel's own output is finite.
Three processes out of three failed at exactly that generation. Single-generation runs,
which is everything in sections 1–10, never did.

- `expandable_segments:False`: nine generations fine, but the allocator then fragments;
  a later run died with out-of-memory on a 982 MiB request at 20.3 GiB allocated.
- Checking every tensor of a layer for NaN (`MAGI2_NAN_CHECK=2`), which waits for the GPU
  after every part of a layer: nine generations fine. The failure needs the queue.
- So the launcher keeps `expandable_segments:True` and sets `MAGI2_SYNC_FIRST_STEP=1`: the
  first step of every run waits for the GPU after each part of a layer (12.2 s instead of
  8.7 s, once per run). Ten generations in one process were fine with it.

**This is a workaround; which kernel reads memory the allocator has remapped was not
established.** The sampler now raises on a non-finite velocity instead of writing a clip
from it, and `MAGI2_NAN_CHECK=1|2` names the layer or tensor.

