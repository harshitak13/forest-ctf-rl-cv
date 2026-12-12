"""Shared DQN network and action selection helpers."""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Sequence

import numpy as np
import torch
from torch import nn

from . import config
from .encoder import CNNEncoder


class DQNHead(nn.Module):
    """Reusable DQN head: state vector -> action Q-values."""

    def __init__(self, state_dim: int = 256, num_actions: int = 11):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, 256),
            nn.ReLU(inplace=True),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, num_actions),
        )

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        return self.net(state)


class SharedDQN(nn.Module):
    """One shared encoder and one shared DQN head for all five blue agents."""

    def __init__(self, encoder: CNNEncoder, head: DQNHead):
        super().__init__()
        self.encoder = encoder
        self.head = head

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.head(self.encoder(obs))


@dataclass
class DQNAgent:
    """Thin controller around online/target networks.

    There is exactly one instance of this class in training. The same weights
    are applied independently to each blue observation, so no per-agent model
    or per-agent hidden state can accidentally appear here.
    """

    online: SharedDQN
    target: SharedDQN
    num_actions: int
    device: torch.device

    def select_actions(
        self,
        observations: Sequence[np.ndarray],
        epsilon: float,
        action_masks: Sequence[np.ndarray] | None = None,
    ) -> list[int]:
        actions: list[int] = []
        greedy_indices: list[int] = []
        greedy_obs: list[np.ndarray] = []
        for index, obs in enumerate(observations):
            valid = _valid_actions(action_masks, index, self.num_actions)
            if random.random() < epsilon:
                actions.append(int(random.choice(valid)))
            else:
                actions.append(-1)
                greedy_indices.append(index)
                greedy_obs.append(obs)
        if greedy_obs:
            batch = observations_to_tensor(greedy_obs, self.device)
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


def make_dqn_agent(state_dim: int, num_actions: int, device: torch.device) -> DQNAgent:
    online = SharedDQN(
        CNNEncoder(config.INPUT_CHANNELS, state_dim, config.PREPROCESS_HEIGHT),
        DQNHead(state_dim, num_actions),
    ).to(device)
    target = SharedDQN(
        CNNEncoder(config.INPUT_CHANNELS, state_dim, config.PREPROCESS_HEIGHT),
        DQNHead(state_dim, num_actions),
    ).to(device)
    agent = DQNAgent(online=online, target=target, num_actions=num_actions, device=device)
    agent.update_target()
    target.eval()
    return agent


def observations_to_tensor(observations: Sequence[np.ndarray], device: torch.device) -> torch.Tensor:
    arr = np.asarray(observations, dtype=np.uint8)
    if arr.ndim != 4:
        raise ValueError(f"Expected stacked states shaped (batch, C, H, W), got {arr.shape}")
    # Normalize before moving to CUDA. This keeps old GPU stacks away from
    # uint8-to-float conversion in the model hot path.
    return torch.from_numpy(arr).float().div_(255.0).to(device)


def _valid_actions(
    action_masks: Sequence[np.ndarray] | None,
    index: int,
    num_actions: int,
) -> list[int]:
    if action_masks is None:
        return list(range(num_actions))
    valid = np.flatnonzero(np.asarray(action_masks[index], dtype=bool)).tolist()
    return valid or [9]
