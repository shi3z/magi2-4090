"""Step-to-step residual cache for the transformer block (First-Block Cache / TeaCache style).

This is a change to the sampling algorithm, not an implementation detail: on a cached step
the 39 layers after the first are not evaluated, and the block output is approximated by

    x_out  ~=  x_1 + (x_out - x_1) of the last evaluated step        x_1 = layer_0(x_in)

Off unless MAGI2_STEP_CACHE is set.  The decision follows TeaCache: the relative L1 change
of the first layer's residual r_1 = x_1 - x_in from one step to the next is accumulated, and
a step is evaluated when the sum reaches the threshold (which resets it).  The change is
measured separately on video and audio tokens and the larger one is used, so the modality
that moves faster decides.

    MAGI2_STEP_CACHE=<thr>          threshold on the accumulated distance; 0 only records
    MAGI2_STEP_CACHE_WARMUP=<n>     first n steps are always evaluated (default 5)
    MAGI2_STEP_CACHE_TAIL=<n>       last n steps are always evaluated (default 3)
    MAGI2_STEP_CACHE_MAX_SKIP=<n>   at most n cached steps in a row (default 3)
    MAGI2_STEP_CACHE_AUDIO_WEIGHT   weight of the audio distance in the max (default 1.0)
    MAGI2_STEP_CACHE_LIVE_TAIL=<n>  the last n layers are evaluated on cached steps too, on top of
                                    the reused residual of the layers before them (default 0)

The sampler drives it (begin_run / set_step / end_run) and runs the two CFG branches as
separate forwards; each branch has its own residual, the decision is taken on the first
branch of a step and shared.  One residual is S x 12288 bf16 (0.77 GB at 640x384, 10 s);
they are kept in pinned host memory, so the GPU peak is that of a run without the cache.
"""

from __future__ import annotations

import os

import torch

_INDICATOR_STRIDE = 8  # every 8th token row is enough to measure the change of r_1


class StepCache:
    def __init__(self, num_steps: int) -> None:
        env = os.environ.get
        self.threshold = float(env("MAGI2_STEP_CACHE", "0"))
        self.warmup = int(env("MAGI2_STEP_CACHE_WARMUP", "5"))
        self.tail = int(env("MAGI2_STEP_CACHE_TAIL", "3"))
        self.max_skip = int(env("MAGI2_STEP_CACHE_MAX_SKIP", "3"))
        self.audio_weight = float(env("MAGI2_STEP_CACHE_AUDIO_WEIGHT", "1.0"))
        self.live_tail_layers = int(env("MAGI2_STEP_CACHE_LIVE_TAIL", "0"))
        self.num_steps = num_steps
        self.step = -1
        self.branch = 0
        self.residual: dict[int, torch.Tensor] = {}
        self.residual_step: dict[int, int] = {}
        self.prev_indicator: torch.Tensor | None = None
        self.acc = 0.0
        self.skips_in_row = 0
        self.decision_step = -1
        self.decision_skip = False
        self.info: dict = {}
        self.cached_steps = 0
        self._host_bufs: dict = {}

    # -- driven by the sampler -------------------------------------------------------------
    def set_step(self, step: int, branch: int) -> None:
        self.step, self.branch = step, branch

    def summary(self) -> dict:
        return {"steps": self.num_steps, "cached_steps": self.cached_steps, "threshold": self.threshold}

    # -- used by TransformerBlock ----------------------------------------------------------
    def _distances(self, x0: torch.Tensor, x1: torch.Tensor, group_size: torch.Tensor) -> dict:
        ind = (x1[::_INDICATOR_STRIDE].float() - x0[::_INDICATOR_STRIDE].float())
        out = {}
        if self.prev_indicator is not None and self.prev_indicator.shape == ind.shape:
            diff = (ind - self.prev_indicator).abs().sum(dim=1)
            ref = self.prev_indicator.abs().sum(dim=1)
            n_video, n_audio = int(group_size[0]), int(group_size[1])
            # rows are permuted to [video | audio | text]; row i of the indicator is token i * stride
            v_end = (n_video + _INDICATOR_STRIDE - 1) // _INDICATOR_STRIDE
            a_end = (n_video + n_audio + _INDICATOR_STRIDE - 1) // _INDICATOR_STRIDE
            for name, lo, hi in (("video", 0, v_end), ("audio", v_end, a_end), ("text", a_end, ind.shape[0])):
                if hi > lo:
                    out[name] = float(diff[lo:hi].sum() / ref[lo:hi].sum().clamp_min(1e-12))
        self.prev_indicator = ind
        return out

    def decide(self, x0: torch.Tensor, x1: torch.Tensor, group_size: torch.Tensor) -> bool:
        """True if this forward should reuse the cached residual.  x0 / x1: block input and
        first-layer output, token rows in permuted order."""
        if self.step != self.decision_step:  # first branch of the step decides
            dist = self._distances(x0, x1, group_size)
            d = max(dist.get("video", float("inf")), self.audio_weight * dist.get("audio", 0.0)) if dist else float("inf")
            self.acc += d
            protected = self.step < self.warmup or self.step >= self.num_steps - self.tail
            skip = (
                self.threshold > 0
                and not protected
                and self.branch in self.residual
                and self.acc < self.threshold
                and self.skips_in_row < self.max_skip
            )
            self.info = {"cached": skip, "dist": {k: round(v, 5) for k, v in dist.items()},
                         "acc": round(self.acc, 5) if self.acc != float("inf") else None}
            if skip:
                self.skips_in_row += 1
                self.cached_steps += 1
            else:
                self.acc = 0.0
                self.skips_in_row = 0
            self.decision_step, self.decision_skip = self.step, skip
            return skip
        # later branches follow, unless their residual is missing or from another step
        first = min(self.residual_step) if self.residual_step else None
        return (
            self.decision_skip
            and self.branch in self.residual
            and first is not None
            and self.residual_step[self.branch] == self.residual_step[first]
        )

    # The residuals (and x_1 while its block runs) live in pinned host memory: on the GPU they
    # cost 1.5-2.3 GiB at the peak of the step, which filled the card (the allocator started to
    # fail mappings).  A copy is 0.77 GB, tens of milliseconds each way.
    def _host(self, key, like: torch.Tensor) -> torch.Tensor:
        buf = self._host_bufs.get(key)
        if buf is None or buf.shape != like.shape:
            buf = torch.empty(like.shape, dtype=like.dtype, pin_memory=True)
            self._host_bufs[key] = buf
        return buf

    def apply(self, x1: torch.Tensor) -> torch.Tensor:
        # Reused as is.  Extrapolating it linearly in the timestep from the last two evaluated
        # steps was tried and was worse (PSNR 26.1 dB against 29.1 dB at the same 44 cached steps).
        return x1.add_(self.residual[self.branch].to(x1.device, non_blocking=True))

    def begin_compute(self, x1: torch.Tensor) -> None:
        """The block is about to be evaluated: park x_1 on the host until store()."""
        self._host(("x1", self.branch), x1).copy_(x1)

    def store(self, x_out: torch.Tensor) -> None:
        """Keeps x_out - x_1 (x_1 as parked by begin_compute)."""
        x1 = self._host_bufs[("x1", self.branch)].to(x_out.device, non_blocking=True)
        torch.sub(x_out, x1, out=x1)
        self.residual[self.branch] = self._host(("res", self.branch), x1).copy_(x1)
        self.residual_step[self.branch] = self.step

    def drop_branch(self, branch: int) -> None:
        self.residual.pop(branch, None)
        self.residual_step.pop(branch, None)


_active: StepCache | None = None


def begin_run(num_steps: int) -> StepCache | None:
    """Called by the sampler before the first step.  Returns None when the cache is off."""
    global _active
    _active = StepCache(num_steps) if os.environ.get("MAGI2_STEP_CACHE", "") not in ("", "off") else None
    return _active


def end_run() -> None:
    global _active
    _active = None


def active() -> StepCache | None:
    return _active
