"""Training-time image augmentation (domain randomisation) for the vision inputs.

    python -m experiments.train_ppo --obs graph --stage s0_static --augment ...

Question it answers (paper, robustness section): can the object-level inputs
keep their clean accuracy *and* gain the CNN's robustness if they see varied
colours during training?

Each training episode draws one appearance (like a lighting condition that
stays fixed for the episode); pixel noise is redrawn every frame. With
probability ``P_CLEAN`` the episode is left untouched, so the policy still
sees the clean renderer.

Training ranges are deliberately NARROWER than the test shifts in
experiments/perturb.py, so the robustness test measures generalisation beyond
the training distribution rather than recall of it:

    parameter      training range            test conditions (perturb.py)
    hue            uniform(-15, +15) deg     +10 (inside), +25 (outside)
    saturation     x uniform(0.75, 1.25)     x0.6 (outside)
    brightness     x uniform(0.75, 1.25)     x0.6 (outside)
    noise sigma    uniform(0, 6)             10 (outside)
    blur           3x3 with prob. 0.25       5x5 (outside)

Evaluation during training and the final test always use clean frames.
"""

from __future__ import annotations

from typing import List, Sequence

import cv2
import numpy as np

P_CLEAN = 0.2
HUE_DEG = 15.0
SAT_RANGE = (0.75, 1.25)
VAL_RANGE = (0.75, 1.25)
NOISE_MAX = 6.0
BLUR_P = 0.25


class Appearance:
    """One episode's appearance parameters; ``__call__`` maps frame -> frame."""

    def __init__(self, rng: np.random.Generator):
        self.rng = rng
        self.clean = bool(rng.random() < P_CLEAN)
        self.hue = float(rng.uniform(-HUE_DEG, HUE_DEG))
        self.sat = float(rng.uniform(*SAT_RANGE))
        self.val = float(rng.uniform(*VAL_RANGE))
        self.noise = float(rng.uniform(0.0, NOISE_MAX))
        self.blur = bool(rng.random() < BLUR_P)

    def __call__(self, frame: np.ndarray) -> np.ndarray:
        if self.clean:
            return frame
        hsv = cv2.cvtColor(frame, cv2.COLOR_RGB2HSV).astype(np.float32)
        hsv[..., 0] = np.mod(hsv[..., 0] + self.hue / 2.0, 180.0)  # OpenCV hue is 0..180
        hsv[..., 1] = np.clip(hsv[..., 1] * self.sat, 0.0, 255.0)
        hsv[..., 2] = np.clip(hsv[..., 2] * self.val, 0.0, 255.0)
        out = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)
        if self.blur:
            out = cv2.GaussianBlur(out, (3, 3), 0)
        if self.noise > 0.0:
            out = np.clip(out.astype(np.float32) + self.rng.normal(0.0, self.noise, out.shape), 0, 255)
            out = out.astype(np.uint8)
        return out

    def describe(self) -> str:
        if self.clean:
            return "clean"
        return (f"hue{self.hue:+.0f} sat{self.sat:.2f} val{self.val:.2f} "
                f"noise{self.noise:.1f}" + (" blur3" if self.blur else ""))


class AugmentedAdapter:
    """Wraps an observation adapter for TRAINING only. The wrapped adapter keeps
    all state (frame history), so evaluation can keep using the bare adapter."""

    def __init__(self, base, seed: int):
        self.base = base
        self.needs_render = base.needs_render
        self.rng = np.random.default_rng([int(seed), 20261204])
        self.app = Appearance(self.rng)

    @property
    def last_ms(self) -> float:
        return self.base.last_ms

    def _apply(self, raw_obs: Sequence[np.ndarray]) -> List[np.ndarray]:
        return [self.app(np.ascontiguousarray(f)) for f in raw_obs]

    def reset(self, raw_obs, env):
        self.app = Appearance(self.rng)
        return self.base.reset(self._apply(raw_obs), env)

    def step(self, raw_obs, env):
        return self.base.step(self._apply(raw_obs), env)

    def collate(self, obs, device):
        return self.base.collate(obs, device)

    def build_encoder(self, state_dim):
        return self.base.build_encoder(state_dim)
