"""Potential-based progress shaping (Ng, Harada & Russell, 1999), training only.

The env's built-in shaping pays `scale * (d_before - d_after)` in Manhattan
distance to the current goal, but skips agents that are respawning. A blue
agent that walks out of spawn, is tagged and teleported back therefore keeps
all the progress reward it collected: walking into the attackers that wait
outside blue's spawn is a positive-reward loop (the 5v5 "spawn trap").

Here the potential of a blue agent is minus the number of ground steps still
needed to score, measured with BFS on the map (trees block, red agents ignored):

    phi = -(path(pos, red_flag) + path(red_flag, blue_base))   not carrying
    phi = -path(pos, blue_base)                                 carrying

and every agent, including one that was just tagged, receives
`scale * (phi(s') - phi(s))` (undiscounted, like the env's own shaping, so a
negative potential cannot turn into a per-step bonus or reward a lost game). A tag sends the agent back to spawn
(and drops a carried flag), so it gives back exactly the progress it undoes;
picking up the flag is continuous in phi. Ng et al.'s guarantee that shaping
leaves the optimal policy unchanged holds for the discounted difference
`gamma * phi(s') - phi(s)`, so it does not strictly cover this version. With --shaping potential, train_ppo switches the
env's own progress shaping (and its pickup bonus) off; the task rewards and
every evaluation are unchanged.
"""

from __future__ import annotations

from collections import deque
from typing import Dict, Tuple

import numpy as np


def _bfs(fmap, goal) -> Dict[Tuple[int, int], int]:
    dist = {goal: 0}
    q = deque([goal])
    while q:
        x, y = q.popleft()
        for nb in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
            if nb in dist or fmap.is_blocked_ground(nb):
                continue
            dist[nb] = dist[(x, y)] + 1
            q.append(nb)
    return dist


class PathPotential:
    def __init__(self, scale: float):
        self.scale = float(scale)
        self._map = None

    def _fields(self, env):
        if self._map is not env.fmap:  # new episode / new map
            fmap = env.fmap
            self._map = fmap
            self.to_flag = _bfs(fmap, fmap.red_flag)
            self.to_base = _bfs(fmap, fmap.blue_base)
            self.far = 2 * (fmap.width + fmap.height)
            self.flag_leg = self.to_base.get(fmap.red_flag, self.far)
        return self.to_flag, self.to_base

    def phi(self, env) -> np.ndarray:
        to_flag, to_base = self._fields(env)
        out = np.empty(len(env.blues), dtype=np.float32)
        for i, blue in enumerate(env.blues):
            if blue.carrying_flag:
                out[i] = -to_base.get(blue.pos, self.far)
            else:
                out[i] = -(to_flag.get(blue.pos, self.far) + self.flag_leg)
        return out

    def reward(self, phi_before: np.ndarray, phi_after: np.ndarray) -> np.ndarray:
        return self.scale * (phi_after - phi_before)
