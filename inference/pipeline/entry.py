# Copyright (c) 2026 SandAI. All Rights Reserved.
# Apache-2.0.
"""MAGI-2 inference entry point.

Quick start:
    # Image-to-video, 1080p (prompt from file)
    torchrun --nproc_per_node=8 inference/pipeline/entry.py \
        --resolution 1080p --image assets/sample_000.png \
        --prompt-file assets/sample_000.txt --output output/

    # Text-to-video, 1080p (inline prompt)
    torchrun --nproc_per_node=8 inference/pipeline/entry.py \
        --resolution 1080p --prompt "A red fox in snow" --output output/

    # Batch from JSON (can mix i2v and t2v):
    torchrun --nproc_per_node=8 inference/pipeline/entry.py \
        --resolution 1080p --samples assets/demo_samples.json --output output/
"""

import argparse
import os

import torch
import torch.distributed as dist

from inference.common.magi2_config import Magi2Config, load_config
from inference.infra.distributed import initialize_expert_parallel, initialize_model_parallel
from inference.utils import print_rank_0

RESOLUTION_PRESETS = {
    "272p": {"config": "configs/magi2_preview.json", "pw": 448, "ph": 256},
    "540p": {"config": "configs/magi2_preview.json", "pw": 896, "ph": 512},
    "1080p": {"config": "configs/magi2_refiner.json", "pw": 896, "ph": 512, "rw": 1920, "rh": 1088},
}


def parse_args():
    p = argparse.ArgumentParser(description="MAGI-2 video generation")
    p.add_argument("--resolution", choices=list(RESOLUTION_PRESETS), default="1080p")
    p.add_argument("--prompt", type=str, nargs="*", default=None,
                   help="Inline prompt text(s). Mutually exclusive with --prompt-file.")
    p.add_argument("--prompt-file", type=str, nargs="*", default=None,
                   help="Path(s) to .txt file(s) containing prompts.")
    p.add_argument("--image", type=str, nargs="*", default=None,
                   help="First-frame image(s) for i2v. Omit for text-to-video.")
    p.add_argument("--ref-video", type=str, default=None,
                   help="Source clip for video-to-video: the draft starts from this clip, noised, so its "
                   "motion and timing carry over while the prompt and --image redraw the look. MAGI-2 has "
                   "no trained reference-video input; this conditions the start of the denoise (SDEdit).")
    p.add_argument("--ref-video-start", type=float, default=0.0,
                   help="Seconds into --ref-video where the clip starts.")
    p.add_argument("--ref-video-strength", type=float, default=0.85,
                   help="Noise level the draft starts from, 0-1. 1 ignores the clip; lower keeps more of its "
                   "motion and layout, and also more of its look.")
    p.add_argument("--samples", type=str, default=None,
                   help="Path to JSON file describing a batch of samples. "
                   "Each entry: {prompt|prompt_file, image?}. Mutually exclusive with --prompt/--image.")
    p.add_argument("--output", type=str, default="output", help="Output directory.")
    p.add_argument("--seconds", type=float, default=10.0,
                   help="Clip duration. 10s is the only duration the model supports.")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--sweep", type=str, default=None,
                   help="JSON list of variants [{name, env: {VAR: value}, steps}] run one after "
                        "the other in this process with the same seed (the model is loaded once). "
                        "Each variant writes to <output>/<name>/.")
    # Advanced overrides
    p.add_argument("--config", type=str, default=None)
    p.add_argument("--preview-width", type=int, default=None)
    p.add_argument("--preview-height", type=int, default=None)
    p.add_argument("--refiner-width", type=int, default=None)
    p.add_argument("--refiner-height", type=int, default=None)
    p.add_argument("--output-width", type=int, default=None)
    p.add_argument("--output-height", type=int, default=None)
    p.add_argument("--num-inference-steps", type=int, default=None)
    p.add_argument("--refiner-num-inference-steps", type=int, default=None)
    p.add_argument("--deterministic", action="store_true", help="Enable deterministic mode (also triggered by MAGI2_DETERMINISTIC=1)")
    return p.parse_args()


def _resolve_prompts(args) -> list[dict]:
    """Build list of {prompt, image_path} from CLI args."""
    prompts: list[str] = []
    if args.prompt_file:
        for pf in args.prompt_file:
            prompts.append(open(pf).read().strip())
    elif args.prompt:
        prompts = list(args.prompt)
    else:
        prompts = ["A person speaks naturally to the camera."]

    images = args.image or [None] * len(prompts)
    if len(images) == 1 and len(prompts) > 1:
        images = images * len(prompts)
    assert len(images) == len(prompts), (
        f"Number of images ({len(images)}) must match prompts ({len(prompts)})"
    )
    return [{"prompt": p, "image_path": img} for p, img in zip(prompts, images)]



def _load_samples(path: str) -> list[dict]:
    """Load batch samples from a JSON file.

    Each entry is ``{"prompt": "...", "image": "path"}`` or
    ``{"prompt_file": "path.txt", "image": "path"}``.
    Omit ``image`` for text-to-video. ``ref_video``, ``ref_video_start`` and
    ``ref_video_strength`` work as the CLI flags of the same names, per sample.
    """
    import json
    with open(path) as f:
        entries = json.load(f)
    samples = []
    for entry in entries:
        if "prompt_file" in entry:
            prompt = open(entry["prompt_file"]).read().strip()
        else:
            prompt = entry["prompt"]
        samples.append({"prompt": prompt, "image_path": entry.get("image"),
                        **{k: entry[k] for k in ("ref_video", "ref_video_start", "ref_video_strength") if k in entry}})
    return samples


def _init_distributed(config: Magi2Config):
    if not dist.is_initialized():
        backend = config.engine_config.distributed_backend
        single = config.engine_config.cp_size == 1 and config.engine_config.ep_size == 1
        if single and "RANK" not in os.environ and "WORLD_SIZE" not in os.environ:
            # Single-GPU run started with plain `python` (no torchrun): make a one-process
            # group so the rest of the pipeline is unchanged.  At world size 1 every
            # scatter / gather / all-to-all in this code base returns its input, so no
            # collective runs and NCCL is not needed.
            import socket

            with socket.socket() as sock:
                sock.bind(("127.0.0.1", 0))
                port = sock.getsockname()[1]
            os.environ.update(RANK="0", LOCAL_RANK="0", WORLD_SIZE="1",
                              MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
            backend = "gloo"
        dist.init_process_group(backend=backend)
    local_rank = int(os.environ.get("LOCAL_RANK", dist.get_rank()))
    torch.cuda.set_device(local_rank)
    initialize_model_parallel(
        cp_size=config.engine_config.cp_size,
        distributed_timeout_minutes=config.engine_config.distributed_timeout_minutes,
    )
    if config.engine_config.ep_size > 1:
        initialize_expert_parallel(config.engine_config.ep_size)
    print_rank_0(
        f"[magi2] distributed: world={dist.get_world_size()} "
        f"cp={config.engine_config.cp_size} ep={config.engine_config.ep_size}"
    )


def _enable_deterministic(seed: int):
    import random, numpy as np
    os.environ["MAGI_ATTENTION_DETERMINISTIC_MODE"] = "1"
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # Implies cudnn.deterministic=True; no separate cudnn settings needed.
    # https://docs.pytorch.org/docs/stable/notes/randomness.html
    torch.use_deterministic_algorithms(True)
    # PyTorch 2.9: use_deterministic_algorithms does NOT propagate to Inductor
    # compile-time autotuning. Manually disable configs that cause run-to-run
    # non-determinism under parallel GPU load.
    import torch._inductor.config as _ic
    _ic.dynamic_scale_rblock = False
    _ic.shape_padding = False
    _ic.comprehensive_padding = False
    _ic.benchmark_epilogue_fusion = False
    _ic.coordinate_descent_tuning = False
    # Deterministic env for vendored Triton MoE kernel is MAGI2_DETERMINISTIC (set above)
    print_rank_0(f"[magi2] deterministic mode enabled, seed={seed}")


def _run_sweep(args, pipeline, sample, pw, ph, rw, rh) -> None:
    """Variants of one generation in one process: same prompt and seed, different environment
    flags (only flags read at run time take effect) and step counts."""
    import json
    import time

    summary_path = os.path.join(args.output, "sweep.jsonl")
    os.makedirs(args.output, exist_ok=True)
    done: set[str] = set()
    while True:
        # The file is read again after every variant, so variants can be appended to a
        # running sweep (the expert stack takes minutes to load).  A variant named "stop"
        # ends it; with nothing left to do the sweep waits for the file to change.
        with open(args.sweep) as fh:
            variants = json.load(fh)
        todo = [v for v in variants if v["name"] not in done
                and not os.path.exists(os.path.join(args.output, v["name"], "sample_000.mp4"))]
        if not todo:
            if any(v["name"] == "stop" for v in variants) or os.environ.get("MAGI2_SWEEP_WAIT", "0") != "1":
                return
            time.sleep(5)
            continue
        variant = todo[0]
        name = variant["name"]
        if name == "stop":
            return
        done.add(name)
        out_dir = os.path.join(args.output, name)
        os.makedirs(out_dir, exist_ok=True)
        overrides = {k: str(v) for k, v in variant.get("env", {}).items()}
        overrides["MAGI2_STEP_LOG"] = os.path.join(out_dir, "steps.jsonl")
        overrides["MAGI2_SAVE_LATENT_PATH"] = os.path.join(out_dir, "latent")
        saved = {k: os.environ.get(k) for k in overrides}
        os.environ.update(overrides)
        if hasattr(pipeline.evaluator.inference_engine, "_latent_save_counter"):
            pipeline.evaluator.inference_engine._latent_save_counter = 0
        print_rank_0(f"[magi2 sweep] {name}: {variant}")
        seed = int(variant.get("seed", args.seed))
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        prompt = sample["prompt"]
        if variant.get("prompt_file"):  # another prompt for this variant (text embeddings must be cached)
            with open(variant["prompt_file"]) as fh:
                prompt = fh.read().strip()
        t0 = time.time()
        try:
            pipeline.run_offline(
                prompt=prompt, image_path=sample["image_path"],
                save_path_prefix=f"{out_dir}/sample_000", seconds=args.seconds,
                preview_width=pw, preview_height=ph, refiner_width=rw, refiner_height=rh,
                output_width=args.output_width, output_height=args.output_height,
                num_inference_steps=int(variant.get("steps", args.num_inference_steps or 100)),
                magi2_refiner_num_inference_steps=args.refiner_num_inference_steps,
            )
        except FloatingPointError as exc:
            # A variant that went non-finite is recorded and the sweep goes on.
            print_rank_0(f"[magi2 sweep] {name}: FAILED: {exc}")
            with open(summary_path, "a") as fh:
                fh.write(json.dumps({"name": name, "variant": variant, "error": str(exc)}) + "\n")
            torch.cuda.empty_cache()
            continue
        finally:
            for k, v in saved.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
        with open(summary_path, "a") as fh:
            fh.write(json.dumps({"name": name, "variant": variant, "run_s": round(time.time() - t0, 1)}) + "\n")


def main():
    args = parse_args()
    preset = RESOLUTION_PRESETS[args.resolution]

    config = load_config(args.config or preset["config"])
    config.engine_config.seed = args.seed
    # Local quality-testing overrides (the JSON config otherwise wins over the
    # VG/AG defaults in magi2_config.py).
    ev = config.evaluation_config
    if os.environ.get("MAGI2_VG"):
        ev.video_txt_guidance_scale = float(os.environ["MAGI2_VG"])
    if os.environ.get("MAGI2_AG"):
        ev.audio_txt_guidance_scale = float(os.environ["MAGI2_AG"])
    if os.environ.get("MAGI2_TURBO_VAE") in ("0", "1"):
        ev.use_turbo_vae = os.environ["MAGI2_TURBO_VAE"] == "1"
    print_rank_0(
        f"[magi2] guidance video={ev.video_txt_guidance_scale} audio={ev.audio_txt_guidance_scale} "
        f"turbo_vae={ev.use_turbo_vae}"
    )
    if os.environ.get("MAGI2_DETERMINISTIC", "0") == "1" or getattr(args, "deterministic", False):
        _enable_deterministic(config.engine_config.seed)

    _init_distributed(config)

    from inference.pipeline.pipeline import Magi2Pipeline
    pipeline = Magi2Pipeline(config)

    pw = args.preview_width or preset["pw"]
    ph = args.preview_height or preset["ph"]
    rw = args.refiner_width if args.refiner_width is not None else preset.get("rw")
    rh = args.refiner_height if args.refiner_height is not None else preset.get("rh")

    samples = _load_samples(args.samples) if args.samples else _resolve_prompts(args)
    os.makedirs(args.output, exist_ok=True)

    if args.sweep:
        _run_sweep(args, pipeline, samples[0], pw, ph, rw, rh)
        samples = []

    for idx, sample in enumerate(samples):
        print_rank_0(f"[magi2] sample {idx+1}/{len(samples)}")
        seed = args.seed + idx
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        pipeline.run_offline(
            prompt=sample["prompt"],
            image_path=sample["image_path"],
            save_path_prefix=f"{args.output}/sample_{idx:03d}",
            seconds=args.seconds,
            preview_width=pw,
            preview_height=ph,
            refiner_width=rw,
            refiner_height=rh,
            output_width=args.output_width,
            output_height=args.output_height,
            num_inference_steps=args.num_inference_steps,
            magi2_refiner_num_inference_steps=args.refiner_num_inference_steps,
            ref_video=sample.get("ref_video", args.ref_video),
            ref_video_start=float(sample.get("ref_video_start", args.ref_video_start)),
            ref_video_strength=float(sample.get("ref_video_strength", args.ref_video_strength)),
        )

    if dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
