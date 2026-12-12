"""Modular raw-frame preprocessing for Baseline A.

Spec: each 128x128x3 RGB camera frame is converted to grayscale, resized to
84x84, and stacked over the last 4 frames per agent. This module is the only
place that knows about the CNN baseline's raw-pixel preprocessing, so YOLO or
SIFT/ORB/GAT front-ends can later replace it without changing DQN/training.
"""

from __future__ import annotations

from collections import deque
from typing import Sequence

import numpy as np

from . import config


class FramePreprocessor:
    """Convert RGB observations to fixed-shape frame stacks per blue agent."""

    def __init__(
        self,
        num_agents: int | None = config.NUM_AGENTS,
        height: int = config.PREPROCESS_HEIGHT,
        width: int = config.PREPROCESS_WIDTH,
        frame_stack: int = config.FRAME_STACK,
    ):
        self.num_agents = int(num_agents or 0)
        self.height = height
        self.width = width
        self.frame_stack = frame_stack
        self.history: list[deque[np.ndarray]] = []
        self._ensure_agent_count(self.num_agents)

    def _ensure_agent_count(self, count: int) -> None:
        """Keep preprocessing state aligned with the environment batch size.

        This is important for curriculum/full-game switching: the same shared
        CNN may receive one or five independent camera frames, and a stale
        imported config must not cause an indexing failure at reset.
        """
        if count == self.num_agents and len(self.history) == count:
            return
        self.num_agents = int(count)
        self.history = [deque(maxlen=self.frame_stack) for _ in range(self.num_agents)]

    @property
    def output_shape(self) -> tuple[int, int, int]:
        return (self.frame_stack, self.height, self.width)

    def reset(self, observations: Sequence[np.ndarray]) -> tuple[np.ndarray, ...]:
        self._ensure_agent_count(len(observations))
        processed = [self.process_frame(obs) for obs in observations]
        for agent_index, frame in enumerate(processed):
            self.history[agent_index].clear()
            for _ in range(self.frame_stack):
                self.history[agent_index].append(frame)
        return self.current_stacks()

    def step(self, observations: Sequence[np.ndarray]) -> tuple[np.ndarray, ...]:
        self._ensure_agent_count(len(observations))
        for agent_index, obs in enumerate(observations):
            self.history[agent_index].append(self.process_frame(obs))
        return self.current_stacks()

    def current_stacks(self) -> tuple[np.ndarray, ...]:
        return tuple(np.stack(list(frames), axis=0).astype(np.uint8) for frames in self.history)

    def process_frame(self, frame: np.ndarray) -> np.ndarray:
        if frame.shape != (config.RAW_FRAME_HEIGHT, config.RAW_FRAME_WIDTH, config.RAW_FRAME_CHANNELS):
            raise ValueError(f"Expected raw frame shape (128, 128, 3), got {frame.shape}")
        gray = rgb_to_grayscale(frame)
        return resize_nearest(gray, self.height, self.width)


def rgb_to_grayscale(frame: np.ndarray) -> np.ndarray:
    rgb = frame.astype(np.float32)
    gray = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    return np.clip(gray, 0, 255).astype(np.uint8)


def resize_nearest(frame: np.ndarray, height: int, width: int) -> np.ndarray:
    """Dependency-light nearest-neighbor resize for small RL observations."""
    y_idx = np.floor(np.linspace(0, frame.shape[0] - 1, height)).astype(np.int64)
    x_idx = np.floor(np.linspace(0, frame.shape[1] - 1, width)).astype(np.int64)
    return frame[y_idx][:, x_idx]


def stacks_to_batch(stacks: Sequence[np.ndarray]) -> np.ndarray:
    arr = np.asarray(stacks, dtype=np.uint8)
    if arr.ndim != 4:
        raise ValueError(f"Expected stacked observations shaped (B, C, H, W), got {arr.shape}")
    return arr
