# Running MAGI-2 Preview on two A100 80GB cards

This document explains what we changed, and why, to run MAGI-2 Preview on two NVIDIA A100 80GB PCIe
cards (sm_80, no FP8 tensor cores, no NVLink). The upstream project targets eight Hopper GPUs, and
the fork this repository is based on targets two RTX PRO 6000 cards. The model itself is unchanged;
the changes are about weight format, memory, parallel layout, and kernel choice.

For how the model works, read [ALGORITHM.md](ALGORITHM.md).

---

## 1. The problem

| Constraint | Upstream assumption | A100 x2 reality |
|---|---|---|
| Parameters | 114B total, bf16 (about 217 GB of expert weights) | 2 x 80 GB = 160 GB total VRAM |
| GPU architecture | Hopper (sm_90): FA3, FP8 tensor cores | Ampere (sm_80): FA2 only, no native FP8 |
| Parallelism | ep = 8, cp = 8 | ep = 2, cp = 2 |
| Interconnect | NVLink / NVSwitch | PCIe; P2P between the two cards is unreliable |

Weights alone do not fit at bf16. The expert weights are about 217 GB in bf16, so they need a
compact storage format and per-GPU sharding. The checkpoint we used is the NVFP4 release
(`colinb83/MAGI-2-preview-NVFP4`), which stores the expert weights in 4-bit floating point.

---

## 2. Weight format: NVFP4 experts

The NVFP4 checkpoint keeps the 36 MoE layers' expert tensors in 4-bit form and leaves all other
tensors in bf16 under their original names. A manifest (`nvfp4_manifest.json`) marks the format.

For each expert tensor, `block.layers.L.mlp.moe_mlp.{W_gate,W_up,W_down}` the file stores:

- `.weight`: `U8 [E, out, in/2]`. Each byte holds two E2M1 (4-bit) codes; the high nibble is the even element.
- `.weight_scale`: `F8_E4M3`, one scale per 16 consecutive weights, laid out in cuBLAS 128x4 tiles.
- `.weight_scale_2`: `F32 [E]`, one scale per expert.

Decoding is `value = E2M1(code) * block_scale * expert_scale`, followed by a transpose from
`[E, out, in]` to the model's `[E, in, out]` layout. The code is in `inference/infra/checkpoint/nvfp4.py`:

- `unpack_e2m1` splits the bytes and maps codes through a 16-entry table.
- `unblock_scales` reverses the cuBLAS tiling (reshape to 32x4x4 blocks, permute, crop).
- `dequant_experts` runs one expert at a time to bound temporary memory.
- `read_expert_slice` reads only this rank's expert rows from the safetensors shard, so each GPU
  decodes only its own half of the experts.

The 36-layer expert stack is about 61 GB on disk, against about 217 GB in bf16.

Two things made the format work without changes to the loader's public interface:

1. `magi2_checkpointing.py` detects the manifest and routes the expert keys through
   `_stream_nvfp4_experts`. That function decodes a slice to bf16 and hands it to the existing
   `load_expert_weight_`.
2. `MAGI2_NVFP4_SCALE_LAYOUT=raw` reads the block scales in logical order. It is for A/B tests of the
   tiling inverse; the default `tiled` is the correct one.

Non-expert weights are loaded through the usual path, unchanged.

---

## 3. Memory: FP8 expert storage and streaming load

Decoding to bf16 for the whole model would need about 217 GB, so experts are never materialized
in full. The loader works one layer at a time:

1. Read one expert tensor slice from disk (NVFP4).
2. Decode to bf16 on the GPU.
3. Quantize to `float8_e4m3fn` with one scale per (expert, output channel). This is the
   `MAGI2_MOE_FP8=1` path; `load_expert_weight_` in `magi2_preview.py` owns the storage.
4. Free the bf16 copy.

During the forward pass, `_expert_weight` dequantizes the FP8 weights of the active layer on the
fly. FP8 storage halves the expert footprint relative to bf16, and with `ep = 2` each GPU holds about
half of the remaining bytes.

`MAGI2_MOE_FP8` defaults to 1 in our launcher. Because it needs the GPU-side build, the loader
builds the model on the GPU when it is set (`load_checkpoint.py`).

Memory budget on one A100 80GB, measured in our 640x384 run:

![Figure 6: GPU memory budget](figures/fig6_memory_budget.svg)

- Before denoising: 64.5 GB allocated, 69.0 GB reserved.
- Peak during the run: about 79.5 GB, close to the card limit.
- At 896x512 the same run ran out of memory at denoising step 2, trying to allocate 1.0 GB more
  with 77.9 GB already allocated.

The 896x512 failure is an activation problem, not a weight problem. The weights are fixed; the
per-step activations of 896x512 are larger than what fits beside them. We did not fix this; see
Section 8.

---

## 4. Parallel layout: ep = 2, cp = 2

The 8-GPU upstream layout is replaced with a 2-GPU layout that keeps the same primitives:

- **Expert parallelism (ep = 2).** Each GPU holds 128 of the 256 experts per MoE layer. The
  streaming loader slices expert rows by rank, so no GPU ever holds the full stack.
- **Context parallelism (cp = 2).** Ulysses-style sequence parallelism splits attention between
  the two GPUs. It needs one all-to-all per attention block.
- **Dense weights.** Replicated on both GPUs; they are small compared with the experts.

The layout is in `configs/local/2gpu_preview.json`, which extends the upstream preview config and
sets `cp_size` and `ep_size` to 2. Figure 5 shows where each piece lives.

![Figure 5: two-GPU layout](figures/fig5_two_gpu_parallelism.svg)

---

## 5. Communication: NCCL settings

Two environment settings are essential on this machine:

- **`NCCL_P2P_DISABLE=1`.** Peer-to-peer transfer between the two PCIe A100s hung on our host. With
  P2P disabled, NCCL routes through host memory. The launcher sets this by default.
- **`NCCL_ALGO=^NVLS`.** NVLS (NVLink SHARP) is not available on PCIe A100s; excluding it avoids a
  path NCCL would otherwise try.

We checked the transport with a model-free probe (`tools/nccl_probe.py`). It runs 200 iterations
of `all_to_all`, 200 of `all_reduce`, and 20 of `all_gather` across the two GPUs; it completed
in about 1.6 s. The probe is the first thing to run when a multi-GPU job stalls.

The launcher also sets `TORCH_NCCL_ASYNC_ERROR_HANDLING=1` so a failed collective raises an error
instead of hanging silently.

---

## 6. Kernels: FlashAttention-2 on Ampere

The preview model uses FlashAttention-3 on Hopper (sm_90). On the A100 (sm_80) the model selects the
FA2 path with the same sink handling (`fa2_func_with_sink`, `fa2_varlen_func_with_sink`). This is
decided at runtime by device capability; `MAGI2_ATTN_BACKEND=fa2|fa3` forces a choice.

The refiner checks for FA3 in the same way and falls back to FA2 (`magi2_refiner.py`). Its block-sparse
attention path uses `flex_attention`.

MoE routing and expert dispatch use the fork's `flash_mh_moe` Triton kernels. These ran on the A100 in
our tests.

---

## 7. Launch and environment problems we hit

These are the issues we actually saw on this host and how we worked around them. They are specific
to our machine and may not apply to yours.

### 7.1 The container entrypoint hung

The image's default entrypoint, `nvidia_entrypoint.sh`, sometimes never returned on our host, so the
container sat at 0% GPU before any Python ran. `scripts/run_local_2gpu.sh` has an escape hatch:

```bash
MAGI2_BYPASS_ENTRYPOINT=1 scripts/run_local_2gpu.sh ...
```

This runs `torchrun` directly as the container entrypoint. 

### 7.2 Denoising looked hung, but the cause was Triton

At the first denoising step the process stopped making progress for more than 17 minutes at 0% GPU.
Stack dumps (taken with `faulthandler`) showed the main thread inside Triton's
`libcuda_dirs()`, which runs `/sbin/ldconfig -p` through a subprocess to locate `libcuda`, and that
call never returned on this host.

Setting the library path explicitly avoids the search:

```bash
TRITON_LIBCUDA_PATH=/usr/lib/x86_64-linux-gnu
```

With this set, the run completed. We did not isolate whether `torch.compile` was involved; the
successful run had compilation enabled, and disabling compilation alone (`TORCH_COMPILE_DISABLE=1`
`MAGI2_DISABLE_MAGI_COMPILE=1`) did not avoid the hang. We recommend setting `TRITON_LIBCUDA_PATH`
on any host where denoising stalls at step 1.

### 7.3 Other GPU users on the same host

The machine was shared. We selected GPUs with `MAGI2_GPUS` (for example `'"device=4,5"'`) and
stopped only our own inference servers. Before the run, check `nvidia-smi` for processes that hold
memory; a process holding 9 GB on one card was enough to make a smoke test run out of memory.

---

## 8. Resolution and timing

### 8.1 What we ran

| Setting | Result |
|---|---|
| 640x384, 10 s, 125 frames, 100 steps | Completed; 25 min 5 s total |
| 896x512, 10 s, 125 frames, 100 steps | Out of memory at step 2 (rank 0) |
| 896x512, 1 step (smoke test) | Completed, but the frames are not meaningful |

Sample output: [samples/a100x2_fox_640x384_100steps.mp4](../samples/a100x2_fox_640x384_100steps.mp4) (prompt: a
red fox on a snowy path). The frame at 5 s is shown in `docs/figures/fox_640x384_frame5s.png`.

### 8.2 Denoising time

![Figure 7: denoising time](figures/fig7_step_timing.svg)

- The first step took about 3 minutes, including compilation.
- Steady state is 10.0 s per step (tqdm: 19 steps at 6:02, 99 steps at 19:24).
- The full 100-step denoising took 19 min 34 s.
- Model loading and decoding took about 1 minute.

Per-step time is close to linear: 100 steps at 10 s, plus compile and load overhead, gives the
measured total.

### 8.3 Why 640x384 and not 896x512

Upstream's default preview resolution is 896x512. On the A100s that resolution runs out of memory at
the second denoising step, as described in Section 3. Two options are open:

1. **Reduce the preview resolution** (`--preview-width 640 --preview-height 384`). This is what the
   sample video uses. It completes but produces lower-resolution output.
2. **Chunk the activations** so that the per-step working set fits. This is not implemented here.
   It would keep the 896x512 default, at a cost in speed that we have not measured.

---

## 9. Summary of changes

| Area | Change | File |
|---|---|---|
| Checkpoint | NVFP4 decode, tiled-scale inverse, per-rank expert slicing | `inference/infra/checkpoint/nvfp4.py` |
| Checkpoint | Route NVFP4 expert keys through the streaming loader | `inference/infra/checkpoint/magi2_checkpointing.py` |
| Config | 2-GPU layout (cp = ep = 2) | `configs/local/2gpu_preview.json` |
| Launcher | GPU selection, entrypoint bypass, NCCL and Triton environment | `scripts/run_local_2gpu.sh` |
| Diagnostics | NCCL probe; NVFP4 decode check | `tools/nccl_probe.py`, `tools/check_nvfp4.py` |

The upstream model, sampler, and VAEs are unchanged.

---

## 10. Open issues

- 896x512 does not fit on 80 GB cards. Activation chunking is the likely fix.
- We did not measure quality against the upstream 8-GPU output; we only checked that the content
  matches the prompt.
- The timing numbers above come from one run on one host and are not a benchmark.
