"""Test-time appearance shifts for the robustness study.

Every vision pipeline in the paper reads the same 128x128 RGB frame. The
colour-blob nodes and the colour detector rely on the renderer's flat, bright
team colours, so the obvious reviewer question is: what happens when those
colours change? These perturbations are applied to the raw frame *before*
any perception code runs, only at evaluation time (policies are never trained
on them), and are deterministic given (condition, episode index).

Conditions (name -> description):
    clean      unchanged frame (must reproduce final_eval.csv)
    hue10      hue rotated by +10 degrees
    hue25      hue rotated by +25 degrees
    sat60      saturation scaled to 60%
    dark60     brightness (HSV value) scaled to 60%
    noise10    additive Gaussian pixel noise, sigma = 10 (0-255 scale)
    blur5      5x5 Gaussian blur
"""

from __future__ import annotations

from typing import Callable, Dict, List, Sequence

import cv2
import numpy as np

CONDITIONS: Dict[str, str] = {
    "clean": "unchanged",
    "hue10": "hue +10 deg",
    "hue25": "hue +25 deg",
    "sat60": "saturation x0.6",
    "dark60": "brightness x0.6",
    "noise10": "Gaussian noise sigma=10",
    "blur5": "5x5 Gaussian blur",
}


def _hsv_apply(frame: np.ndarray, fn: Callable[[np.ndarray], None]) -> np.ndarray:
    hsv = cv2.cvtColor(frame, cv2.COLOR_RGB2HSV).astype(np.float32)
    fn(hsv)
    hsv[..., 0] = np.mod(hsv[..., 0], 180.0)
    hsv[..., 1:] = np.clip(hsv[..., 1:], 0.0, 255.0)
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)


def hue_shift(frame: np.ndarray, degrees: float) -> np.ndarray:
    def fn(hsv):
        hsv[..., 0] += degrees / 2.0  # OpenCV hue is 0..180

    return _hsv_apply(frame, fn)


def scale_channel(frame: np.ndarray, channel: int, factor: float) -> np.ndarray:
    def fn(hsv):
        hsv[..., channel] *= factor

    return _hsv_apply(frame, fn)


class Perturbation:
    """Callable frame -> frame. ``new_episode`` reseeds the noise stream."""

    def __init__(self, name: str, seed: int = 0):
        if name not in CONDITIONS:
            raise ValueError(f"unknown perturbation {name!r}; choose from {list(CONDITIONS)}")
        self.name = name
        self.base_seed = seed
        self.episode = -1
        self.rng = np.random.default_rng(seed)

    def new_episode(self) -> None:
        self.episode += 1
        self.rng = np.random.default_rng([self.base_seed, list(CONDITIONS).index(self.name), self.episode])

    def __call__(self, frame: np.ndarray) -> np.ndarray:
        n = self.name
        if n == "clean":
            return frame
        if n == "hue10":
            return hue_shift(frame, 10.0)
        if n == "hue25":
            return hue_shift(frame, 25.0)
        if n == "sat60":
            return scale_channel(frame, 1, 0.6)
        if n == "dark60":
            return scale_channel(frame, 2, 0.6)
        if n == "noise10":
            noisy = frame.astype(np.float32) + self.rng.normal(0.0, 10.0, frame.shape)
            return np.clip(noisy, 0, 255).astype(np.uint8)
        if n == "blur5":
            return cv2.GaussianBlur(frame, (5, 5), 0)
        raise AssertionError(n)


class PerturbedAdapter:
    """Wraps any observation adapter; perturbs raw frames before perception."""

    def __init__(self, base, perturbation: Perturbation):
        self.base = base
        self.p = perturbation
        self.needs_render = base.needs_render

    @property
    def last_ms(self) -> float:
        return self.base.last_ms

    def _apply(self, raw_obs: Sequence[np.ndarray]) -> List[np.ndarray]:
        return [self.p(np.ascontiguousarray(f)) for f in raw_obs]

    def reset(self, raw_obs, env):
        self.p.new_episode()
        return self.base.reset(self._apply(raw_obs), env)

    def step(self, raw_obs, env):
        return self.base.step(self._apply(raw_obs), env)

    def collate(self, obs, device):
        return self.base.collate(obs, device)

    def build_encoder(self, state_dim):
        return self.base.build_encoder(state_dim)
