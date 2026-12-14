"""Test 3: one complete DiT layer (mHC + sink attention + MoE), streamed vs resident.

Builds the same TransformerLayer twice with the real checkpoint weights:

  reference  experts decoded by the repository's NVFP4 decoder and kept resident in bf16
             (6 GB for one layer), stock MoE kernel -- the pre-existing code path;
  streamed   MAGI2_MOE_STREAM=1: experts fetched through the NVFP4 store / GPU ring and
             computed by the streaming back end.

Both get identical inputs produced by the real data proxy and pre-adapter (video, audio
and text tokens of a conditional + unconditional pair), so attention runs through the
variable-length FA2 sink path exactly as in the pipeline.

Usage:
  MAGI2_CKPT_ROOT=../ckpt python tools/test_layer_4090.py --layer 19 [--backend chunk|fused]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("MAGI_COMPILE_COMPILE_MODE", "NONE")
os.environ.setdefault("MAGI2_ATTN_BACKEND", "fa2")

DEV = torch.device("cuda")


def _rel(a, b) -> float:
    a, b = a.float(), b.float()
    return float((a - b).norm() / b.norm().clamp_min(1e-30))


def _load_prefix(ckpt: str, prefix: str) -> dict[str, torch.Tensor]:
    from safetensors import safe_open

    with open(os.path.join(ckpt, "model.safetensors.index.json")) as fh:
        wm = json.load(fh)["weight_map"]
    out = {}
    by_shard: dict[str, list[str]] = {}
    for key, shard in wm.items():
        if key.startswith(prefix):
            by_shard.setdefault(shard, []).append(key)
    for shard, keys in by_shard.items():
        with safe_open(os.path.join(ckpt, shard), framework="pt") as h:
            for key in keys:
                if key.endswith((".weight_scale", ".weight_scale_2", ".comfy_quant")) or ".moe_mlp.W_" in key:
                    continue
                out[key[len(prefix):]] = h.get_tensor(key)
    return out


def _load_dense(module: torch.nn.Module, state: dict[str, torch.Tensor]) -> None:
    own = module.state_dict()
    state = dict(state)
    if "mlp.moe_mlp.router.expert_bias_ema" in state:  # the loader pairs the router with the EMA bias
        state["mlp.moe_mlp.router.expert_bias"] = state["mlp.moe_mlp.router.expert_bias_ema"].clone()
    missing = [k for k in own if k not in state and ".moe_mlp.W_" not in k]
    if missing:
        raise KeyError(f"missing dense tensors: {missing[:5]}")
    with torch.no_grad():
        for k, v in own.items():
            if k in state:
                v.copy_(state[k].to(v.dtype))


def _load_reference_experts(layer_mod, ckpt: str, layer: int) -> None:
    from inference.infra.checkpoint.nvfp4 import EXPERT_ATTRS, dequant_experts
    from inference.infra.streaming.nvfp4_store import NVFP4ExpertStore

    store = NVFP4ExpertStore(ckpt, host_mode="staged", layers=[layer], verbose=False)
    blob = store.blobs[layer]
    buf = blob.host.to(DEV)
    moe = layer_mod.mlp.moe_mlp
    for attr in EXPERT_ATTRS:
        e, out_dim, in_dim = blob.dims(attr)
        w, s = blob.spans[attr]["weight"], blob.spans[attr]["weight_scale"]
        packed = buf[w.offset : w.offset + w.nbytes].view(e, out_dim, in_dim // 2)
        scales = buf[s.offset : s.offset + s.nbytes].view(torch.float8_e4m3fn).view(e, -1)
        scale2 = blob.scale2[attr].to(DEV)
        param = getattr(moe, attr)
        for lo in range(0, e, 256):
            param.data[lo : lo + 256].copy_(
                dequant_experts(packed[lo : lo + 256], scales[lo : lo + 256], scale2[lo : lo + 256], out_dim, in_dim)
            )
    del buf, store
    torch.cuda.empty_cache()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--layer", type=int, default=19)
    ap.add_argument("--width", type=int, default=448)
    ap.add_argument("--height", type=int, default=256)
    ap.add_argument("--latent-frames", type=int, default=8)
    ap.add_argument("--backend", default="chunk")
    ap.add_argument("--config", default="configs/local/1gpu_4090.json")
    ap.add_argument("--json")
    args = ap.parse_args()

    os.environ["MAGI2_MOE_STREAM_BACKEND"] = args.backend
    os.environ["MAGI2_MOE_FP8"] = "0"
    from inference.common.magi2_config import load_config
    from inference.infra.streaming.runtime import attach_moe_streaming
    from inference.model import magi2_preview as mp
    from inference.pipeline.preview_data_proxy import Magi2DataProxy
    from inference.pipeline.sampler import Magi2PreviewSampler

    config = load_config(args.config)
    arch = config.arch_config
    ckpt = config.engine_config.load
    layer = args.layer
    is_moe = layer in arch.moe_config.moe_layers
    torch.manual_seed(0)

    # ── inputs through the real data proxy and pre-adapter ──
    proxy = Magi2DataProxy(config.evaluation_config.data_proxy_config)
    sampler = Magi2PreviewSampler(model=None, data_proxy=proxy, device=str(DEV), dtype=torch.bfloat16)
    lh, lw = args.height // 16, args.width // 16
    latent = torch.randn(1, 48, args.latent_frames, lh, lw, device=DEV)
    audio = torch.randn(1, 25 * args.latent_frames // 3, 64, device=DEV)
    txt = torch.randn(1, 200, 5120, device=DEV, dtype=torch.bfloat16)
    null_txt = torch.randn(1, 60, 5120, device=DEV, dtype=torch.bfloat16)
    mi = sampler.prepare_model_input(
        latent=latent, audio_latent=audio, txt_feat=txt, null_txt_feat=null_txt,
        ref_audio_feat=torch.zeros(1, 0, 64, device=DEV), t=torch.tensor(500.0, device=DEV),
    )
    x, coords, modality, varlen, time_tokens = proxy.process_input(mi)

    with torch.device(DEV):
        pre = mp.PreAdapter(
            mp.AdapterConfig(
                hidden_size=arch.hidden_size,
                num_attention_heads=arch.num_heads_q,
                text_in_channels=arch.text_in_channels,
                video_in_channels=arch.video_in_channels,
                audio_in_channels=arch.audio_in_channels,
                virtual_width_factor=arch.mhc_config.num_stream,
            )
        )
    _load_dense(pre, _load_prefix(ckpt, "pre_adapter."))
    pre.to(DEV)
    modality = modality.clone()
    time_mask = modality == mp.Modality.TIME
    modality[time_mask] = mp.Modality.TEXT
    dispatcher = mp.ModalityDispatcher(modality, 3)
    idx = lambda m: (modality == m).nonzero().flatten()
    with torch.inference_mode():
        h, rope = pre(x, coords, idx(mp.Modality.VIDEO), idx(mp.Modality.AUDIO), idx(mp.Modality.TEXT), time_mask.nonzero().flatten())
        if time_tokens is not None and time_tokens.shape[-1] > 0:
            h[:, : time_tokens.shape[-1]] = time_tokens.to(h.dtype)
        h = dispatcher._permute(h.to(torch.bfloat16))
    cp_split = torch.tensor([h.shape[0]], device=DEV, dtype=torch.long)
    res = {"layer": layer, "tokens": int(h.shape[0]), "is_moe_layer": is_moe, "backend": args.backend,
           "seqlens": [int(v) for v in varlen.cu_seqlens_q.diff().tolist()]}

    dense = _load_prefix(ckpt, f"block.layers.{layer}.")

    def build(stream: bool):
        os.environ["MAGI2_MOE_STREAM"] = "1" if stream else "0"
        with torch.device(DEV):
            mod = mp.TransformerLayer(arch, layer)
        _load_dense(mod, dense)
        return mod.to(DEV).eval()

    def run(mod):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        with torch.inference_mode():
            out = mod(h, rope, varlen, dispatcher, cp_split)
        torch.cuda.synchronize()
        return out, time.perf_counter() - t0, torch.cuda.max_memory_allocated() / 2**30

    outs = {}
    for det in ("1", "0"):
        os.environ["MAGI2_DETERMINISTIC"] = det
        tag = "det" if det == "1" else "atomic"
        ref_mod = build(stream=False)
        if is_moe:
            _load_reference_experts(ref_mod, ckpt, layer)
        run(ref_mod)
        ref, t_ref, peak_ref = run(ref_mod)
        ref2, _, _ = run(ref_mod)
        del ref_mod
        torch.cuda.empty_cache()

        st_mod = build(stream=True)
        if is_moe:
            holder = torch.nn.Module()
            holder.layers = torch.nn.ModuleDict({str(layer): st_mod})
            runtime = attach_moe_streaming(holder, ckpt, DEV, layers=[layer])
            runtime.deterministic = det == "1"
            runtime.ensure_loaded()
        run(st_mod)
        out, t_st, peak_st = run(st_mod)
        res[tag] = {
            "rel_err": _rel(out, ref),
            "bit_exact": bool(torch.equal(out.view(torch.int16), ref.view(torch.int16))),
            "reference_run_to_run_rel": _rel(ref2, ref),
            "max_abs_err": float((out.float() - ref.float()).abs().max()),
            "out_rms": float(ref.float().pow(2).mean().sqrt()),
            "finite": bool(torch.isfinite(out.float()).all()),
            "ref_ms": round(t_ref * 1e3, 1),
            "stream_ms": round(t_st * 1e3, 1),
            "ref_peak_gib": round(peak_ref, 2),
            "stream_peak_gib": round(peak_st, 2),
        }
        if is_moe:
            runtime.unload()
        outs[tag] = out
        del st_mod, ref, ref2, out
        torch.cuda.empty_cache()

    print(json.dumps(res, indent=1))
    if args.json:
        with open(args.json, "w") as fh:
            json.dump(res, fh, indent=1)
    ok = res["det"]["finite"] and res["atomic"]["finite"] and res["det"]["rel_err"] < 1e-2
    print("PASSED" if ok else "FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
