# How MAGI-2 works

This document describes the MAGI-2 Preview inference algorithm as implemented in this repository.
It covers the model, the sampler, and the decoders, and it points to the source files for each part.
Everything here follows the upstream code and configuration (`configs/magi2_preview.json`); the only
change to the algorithm in this repository is the weight format of the MoE experts (see
[A100_ADAPTATIONS.md](A100_ADAPTATIONS.md)).

Model weights and the official project are from Sand AI:
[MAGI-2 Preview](https://sand.ai/blog/magi-2-preview) and
[sand-ai/MAGI-2-preview](https://huggingface.co/sand-ai/MAGI-2-preview).

---

## 1. Overview

MAGI-2 Preview is a 114-billion-parameter **unified audio-video diffusion model**. It generates a
10-second clip with synchronized sound from:

- a text prompt (text-to-video, T2V), or
- a text prompt plus a reference image (image-to-video, I2V).

Only 6 billion parameters are active per token, because most feed-forward capacity sits in a
mixture-of-experts (MoE) layer with 256 experts per head.

![Figure 1: pipeline](figures/fig1_pipeline.svg)

The stages are:

1. **Text encoding.** A Qwen3.5-27B encoder turns the prompt into per-token features (5120 dimensions).
   It runs on the CPU once per prompt.
2. **Latent denoising.** The DiT (diffusion transformer) denoises video and audio latents together,
   over 100 steps, with classifier-free guidance.
3. **Decoding.** A video decoder maps video latents to frames (Wan2.2 VAE, or a distilled "turbo" VAE),
   and an audio decoder maps audio latents to a waveform (Stable Audio Open VAE, 44.1 kHz).
4. **Muxing.** `ffmpeg` writes the frames and the audio into an MP4.
5. **Optional refinement.** A separate refiner model takes the 512x896 preview to 1088x1920 in 5 steps.

The entry point is `inference/pipeline/entry.py`. The stages are orchestrated in
`inference/pipeline/pipeline.py` and `inference/pipeline/inference_engine.py`.

---

## 2. Conditioning

| Input | How it enters the model | Source |
|---|---|---|
| Prompt | Qwen3.5-27B hidden states (5120-d), one vector per prompt token | `inference/model/qwen35.py` |
| Negative prompt | Encoded the same way; used for the unconditional branch of CFG | `use_negative_prompt: true` |
| Reference image (I2V) | Encoded to video latents and placed as the first frame; a special token marks it | `preview_data_proxy.py` |

A "structured" prompt (for example `prompts/fox_structured.json`) describes the scene and the
sound in separate fields. The fork's original README reports that a structured caption produced the
expected footsteps and wind, while plain prompts did not. The prompt-enhancement code under
`inference/prompt_enhancement/` can generate such prompts.

---

## 3. Latents and tokens

- **Video latents.** A Wan2.2-style 3D VAE encodes frames into 48-channel latents
  (`z_dim: 48`). The temporal compression is 4x with the first frame kept as a single frame
  (`num_frames = (t_lat - 1) * 4 + 1`, see `inference_engine.py`).
- **Audio latents.** The Stable Audio Open VAE encodes the waveform. The data proxy uses 25 Hz audio latents.
- **Tokens.** Video latent patches and audio latent frames become one sequence. The model attends
  over video and audio tokens jointly, so sound and motion stay in sync.
- **Position.** Spatial rotary position embeddings use the `extra` interpolation mode. Time tokens
  are disabled in this configuration (`add_time_token: false`).

---

## 4. The DiT

The DiT is `Transformer` in `inference/model/magi2_preview.py`.

| Setting | Value | Notes |
|---|---|---|
| Layers | 40 | |
| Hidden size | 3072 | |
| Residual streams | 4 | multi-stream residual (mHC), `alpha_init = 0.01` |
| Attention | Q/K normalization, RoPE, attention gating, one learned attention-sink token | |
| Modality-specific layers | 0, 1, 38, 39 | separate weights for video, audio and text tokens |
| MoE layers | 2 to 37 | routed experts |
| MoE experts | 256 per head, 12 heads, top-6 per head | expert width 1280 |
| Activation | `swiglu7` (SwiGLU variant) | |

![Figure 2: one DiT block](figures/fig2_dit_block.svg)

### 4.1 Multi-head MoE

Each token's 3072-dimensional hidden state is split into 12 head slices of 256 dimensions.
Each slice has its own router over its own 256 experts. This gives each token up to
12 x 6 = 72 expert evaluations per layer, while the parameter count stays at 114B.

![Figure 3: multi-head MoE routing](figures/fig3_moe_routing.svg)

- **Scoring.** The router score is a sigmoid (`score_func: sigmoid`), not a softmax.
- **Selection.** The top-6 experts are chosen per head. Selection uses the routing bias
  `expert_bias`, which the checkpoint provides as an EMA copy (`expert_bias_ema`).
- **Weights.** The chosen weights are normalized (`route_norm: true`) and multiplied by
  `route_scale = 4.9`.
- **Combination.** Each expert is a SwiGLU FFN (256 to 1280 to 256). Outputs are weighted and summed per head,
  then the 12 heads are concatenated back to 3072 dimensions.

Expert parallelism (Section 7) splits the expert list across GPUs. An all-to-all moves each token to
the GPU that holds its selected experts, and a second all-to-all brings the results back.

### 4.2 Attention

- **Gating.** An output gate is enabled for attention (`attn_gating.enable: true`).
- **Sinks.** Learned attention-sink parameters (`attn_sinks`, `sink_token_num: 1`) are part of the
  attention softmax. The exact formulation is in `magi2_preview.py`.
- **Kernels.** The preview model uses FlashAttention-3 on Hopper (sm_90). On other GPUs such as the A100
  (sm_80) it falls back to a FlashAttention-2 path with the same sink handling. `MAGI2_ATTN_BACKEND=fa2|fa3`
  overrides the choice. See A100_ADAPTATIONS.md.
- **Context parallelism.** With `cp_size > 1`, attention uses Ulysses-style sequence parallelism
  (`cp_strategy: cp_ulysses`). An all-to-all swaps the sharding from tokens to heads, so each GPU
  computes full attention for a subset of heads.

### 4.3 Residual streams (mHC)

Instead of one residual stream, the block carries 4 streams (mHC, `num_stream: 4`). The block mixes
these streams with learned weights around each sub-layer. The config sets the initial mixing
parameter to `alpha_init = 0.01`. The exact formulation is in `magi2_preview.py`.

---

## 5. Sampling

The sampler is `Magi2PreviewSampler` in `inference/pipeline/sampler.py`.

### 5.1 Flow matching with a shifted schedule

The model predicts a velocity field for a flow-matching process. The sigma schedule is shifted toward
high noise (`shift = 7.0`):

```
sigma'(s) = shift * s / (1 + (shift - 1) * s)
```

where `s` is the unshifted noise level in [0, 1]. The shift moves more of the schedule toward high
noise, the regime where the coarse layout and motion are set. The solver is a multistep UniPC integrator
(`FlowUniPCMultistepScheduler`), run for 100 steps by default.

### 5.2 Classifier-free guidance

At each step the model runs once for the prompt and once for the negative (unconditional) prompt.
The guided velocity is

```
v = v_uncond + s * (v_cond - v_uncond)
```

with separate scales for the two modalities: `s = 5.0` for video and `s = 7.0` for audio.
The fork keeps the upstream settings: no CFG rescale (`cfg_rescale = 0`), no skimmed-CFG
(`use_skimmed_cfg_linear = false`), and no dynamic CFG.

### 5.3 One step, in order

1. Build the model input: text features, the null-text features, and the noisy video and audio latents.
2. Run the DiT once in batch of two (conditional and unconditional).
3. Apply CFG to each modality (Section 5.2).
4. Advance both latents with the UniPC update.

---

## 6. Decoding and the refiner

- **Video.** The Wan2.2 VAE decodes the latents to frames. The turbo decoder (`turbo_vae`,
  `TurboV3-Wan22-TinyShallow`) is a distilled, faster decoder; `use_turbo_vae: true` is the default
  in `configs/magi2_preview.json`.
- **Audio.** The Stable Audio Open VAE decodes the audio latents to a 44.1 kHz waveform.
- **Refiner.** `magi2_refiner` takes the preview output (512x896 in the upstream 1080p path) to 1088x1920 in
  5 steps (`magi2_refiner_num_inference_steps`). It needs its own checkpoint (about 14 GB).
- **Mux.** `ffmpeg` writes H.264 video and AAC audio. A 10-second clip has 125 frames at 12.5 fps.

---

## 7. Parallelism

Upstream runs with `cp = ep = 8`. This repository's 2-GPU configuration uses `cp = ep = 2`
(`configs/local/2gpu_preview.json`).

![Figure 5: two-GPU layout](figures/fig5_two_gpu_parallelism.svg)

- **Expert parallelism (EP).** Each GPU holds half of the experts in every MoE layer.
- **Context parallelism (CP).** The sequence is sharded for attention; all-to-all converts between
  token and head sharding.
- **Dense weights.** Attention and other non-expert weights are replicated on both GPUs.

---

## 8. Source map

| Component | File |
|---|---|
| Entry point and CLI | `inference/pipeline/entry.py` |
| Pipeline and stages | `inference/pipeline/pipeline.py`, `inference_engine.py` |
| Sampler and UniPC scheduler | `inference/pipeline/sampler.py` |
| Conditioning, latents, positions | `inference/pipeline/preview_data_proxy.py` |
| DiT (MoE, attention, mHC) | `inference/model/magi2_preview.py` |
| Refiner | `inference/model/magi2_refiner.py` |
| Text encoder | `inference/model/qwen35.py` |
| Video VAE and turbo VAE | `inference/model/vae2_2.py`, `inference/model/turbo_vaed.py` |
| Audio VAE | `inference/model/sa_audio_vae.py` |
| Parallel primitives | `inference/infra/parallelism/` |
| Checkpoint loading | `inference/infra/checkpoint/` |
| Configs | `configs/magi2_preview.json`, `configs/magi2_refiner.json` |
