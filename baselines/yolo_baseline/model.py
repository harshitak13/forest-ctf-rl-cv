"""YOLO detection-vector encoder plus the shared DQN head."""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Sequence

import numpy as np
import torch
from torch import nn

from baselines.cnn_baseline.dqn import DQNHead, SharedDQN

from . import config


class YOLOFeatureEncoder(nn.Module):
    """Fixed detection vector -> 256-d state vector."""

    def __init__(self, input_dim: int = config.DETECTION_VECTOR_DIM, state_dim: int = config.STATE_DIM):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.ReLU(inplace=True),
            nn.Linear(256, state_dim),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x.float())


@dataclass
class YoloDQNAgent:
    """One shared YOLO-feature encoder and DQN head for all blue agents."""

    online: SharedDQN
    target: SharedDQN
    num_actions: int
    device: torch.device

    def select_actions(
        self,
        states: Sequence[np.ndarray],
        epsilon: float,
        action_masks: Sequence[np.ndarray] | None = None,
    ) -> list[int]:
        actions: list[int] = []
        greedy_indices: list[int] = []
        greedy_states: list[np.ndarray] = []
        for index, state in enumerate(states):
            valid = _valid_actions(action_masks, index, self.num_actions)
            if random.random() < epsilon:
                actions.append(int(random.choice(valid)))
            else:
                actions.append(-1)
                greedy_indices.append(index)
                greedy_states.append(state)
        if greedy_states:
            batch = states_to_tensor(greedy_states, self.device)
            with torch.no_grad():
                q_values = self.online(batch)
            for row, index in enumerate(greedy_indices):
                valid = _valid_actions(action_masks, index, self.num_actions)
                masked = q_values[row].clone()
                invalid = [a for a in range(self.num_actions) if a not in valid]
                if invalid:
                    masked[invalid] = -torch.inf
                actions[index] = int(masked.argmax().item())
        return actions

    def update_target(self) -> None:
        self.target.load_state_dict(self.online.state_dict())


def make_yolo_dqn_agent(device: torch.device) -> YoloDQNAgent:
    online = SharedDQN(YOLOFeatureEncoder(), DQNHead(config.STATE_DIM, config.NUM_ACTIONS)).to(device)
    target = SharedDQN(YOLOFeatureEncoder(), DQNHead(config.STATE_DIM, config.NUM_ACTIONS)).to(device)
    agent = YoloDQNAgent(online=online, target=target, num_actions=config.NUM_ACTIONS, device=device)
    agent.update_target()
    target.eval()
    return agent


def states_to_tensor(states: Sequence[np.ndarray], device: torch.device) -> torch.Tensor:
    arr = np.asarray(states, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] != config.DETECTION_VECTOR_DIM:
        raise ValueError(f"Expected states shaped (B, {config.DETECTION_VECTOR_DIM}), got {arr.shape}")
    return torch.from_numpy(arr).to(device)


def _valid_actions(
    action_masks: Sequence[np.ndarray] | None,
    index: int,
    num_actions: int,
) -> list[int]:
    if action_masks is None:
        return list(range(num_actions))
    valid = np.flatnonzero(np.asarray(action_masks[index], dtype=bool)).tolist()
    return valid or [9]
