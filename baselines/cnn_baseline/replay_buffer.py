"""Shared replay buffer for the 5-agent shared-policy DQN baseline."""

from __future__ import annotations

import random
from collections import deque
from dataclasses import dataclass

import numpy as np


@dataclass
class Transition:
    state: np.ndarray
    action: int
    reward: float
    next_state: np.ndarray
    done: bool
    next_action_mask: np.ndarray | None = None


class ReplayBuffer:
    """One pooled replay buffer for all five blue agents.

    Each env step contributes one transition per blue agent. Sampling from this
    single buffer trains one shared CNN+DQN; there are no per-agent learners or
    per-agent replay buffers.
    """

    def __init__(self, capacity: int):
        self.storage: deque[Transition] = deque(maxlen=capacity)

    def add(self, transition: Transition) -> None:
        self.storage.append(transition)

    def sample(self, batch_size: int) -> list[Transition]:
        return random.sample(self.storage, batch_size)

    def __len__(self) -> int:
        return len(self.storage)
