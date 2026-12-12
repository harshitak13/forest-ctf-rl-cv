"""Centralised critic for multi-agent PPO (MAPPO-style), Phase 4.

    python -m experiments.train_ppo --obs privileged --stage s3_full5v5 --critic central --team-reward

Baseline in the paper (``--critic local``): every blue agent runs the same
recurrent actor-critic on its own observation (independent PPO with shared
parameters, "IPPO"). MAPPO (Yu et al., 2022) keeps that decentralised actor
but trains the value function on the *global* state, which is only available
during training. At test time only the actor is used, so evaluation is
unchanged and comparable with every other run.

The critic sees the full game state plus a one-hot agent id, and outputs one
value per blue agent. It is a feed-forward MLP: the global state below is
close to Markov (positions, carriers, flag status, time), so it needs no
memory of its own.

Global state (dimension depends only on the team sizes and the 20x20 map):
    per blue agent  x, y, carrying, active, height/4, respawn/18, yaw one-hot(8)   14
    per red agent   x, y, carrying, active, role one-hot(attacker/defender/roamer)  7
    objects         blue base, red base, blue flag, red flag (x, y each)           8
    status          blue flag home, red flag home, blue flag covered, t/T          4
    map             blocked-ground occupancy grid                                 W*H
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import torch
from torch import nn

ROLES = ("attacker", "defender", "roamer")
RESPAWN_STEPS = 18  # env/ctf_forest_multi.RESPAWN_STEPS


class GlobalState:
    def __init__(self, env):
        self.n_blue = env.team_size
        self.n_red = env.red_team_size
        self.W, self.H = env.grid_size
        self.dim = 14 * self.n_blue + 7 * self.n_red + 8 + 4 + self.W * self.H
        self._grid_for: Optional[int] = None
        self._grid = np.zeros(self.W * self.H, dtype=np.float32)

    def _occupancy(self, fmap) -> np.ndarray:
        if self._grid_for != id(fmap):  # tiles are static within an episode
            self._grid = np.array([float(fmap.is_blocked_ground((x, y)))
                                   for y in range(self.H) for x in range(self.W)], dtype=np.float32)
            self._grid_for = id(fmap)
        return self._grid

    def __call__(self, env) -> np.ndarray:
        fmap = env.fmap
        W, H = float(fmap.width), float(fmap.height)
        f = []
        for b in env.blues:
            yaw = [0.0] * 8
            yaw[b.yaw % 8] = 1.0
            f += [b.x / W, b.y / H, float(b.carrying_flag), float(b.active), b.height_level / 4.0,
                  b.respawn_timer / RESPAWN_STEPS] + yaw
        for r in env.reds:
            role = [float(r.role == k) for k in ROLES]
            f += [r.x / W, r.y / H, float(r.carrying_flag), float(r.active)] + role
        for p in (fmap.blue_base, fmap.red_base, fmap.blue_flag, fmap.red_flag):
            f += [p[0] / W, p[1] / H]
        f += [float(env.blue_flag_home), float(env.red_flag_home), float(env.flag_covered("blue")),
              env.steps / float(env.max_steps)]
        out = np.concatenate([np.asarray(f, dtype=np.float32), self._occupancy(fmap)])
        assert out.shape[0] == self.dim, (out.shape, self.dim)
        return out


class CentralCritic(nn.Module):
    def __init__(self, state_dim: int, n_agents: int, hidden: int = 256):
        super().__init__()
        self.n = n_agents
        self.net = nn.Sequential(nn.Linear(state_dim + n_agents, hidden), nn.ReLU(),
                                 nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, 1))
        for m in self.net:
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, np.sqrt(2) if m.out_features != 1 else 1.0)
                nn.init.zeros_(m.bias)

    def forward(self, g: torch.Tensor, agent: torch.Tensor) -> torch.Tensor:
        """g: (..., state_dim) global state; agent: (...) long agent index -> (...) values."""
        onehot = torch.nn.functional.one_hot(agent, self.n).to(g.dtype)
        return self.net(torch.cat([g, onehot], -1)).squeeze(-1)

    def all_agents(self, g: torch.Tensor) -> torch.Tensor:
        """g: (state_dim,) -> (n_agents,) values for every blue agent."""
        agent = torch.arange(self.n, device=g.device)
        return self.forward(g.unsqueeze(0).expand(self.n, -1), agent)
