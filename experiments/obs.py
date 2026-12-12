"""Observation adapters: one per perception method, same interface for all.

An adapter turns raw env output into per-agent observations, batches them for
the network (``collate``) and builds the matching encoder (obs -> state_dim).
The policy/value heads and the RL algorithms never see which adapter is used.
"""

from __future__ import annotations

import math
from collections import deque
from time import perf_counter
from typing import Any, List, Sequence

import numpy as np
import torch
from torch import nn

from env.ctf_forest_multi import ACTION_COUNT, YAW_TO_VEC
from env.opponent import manhattan


class ObsAdapter:
    needs_render = True

    def __init__(self) -> None:
        self.last_ms = 0.0  # perception time per frame for the latest call

    def reset(self, raw_obs: Sequence[np.ndarray], env) -> List[Any]:
        raise NotImplementedError

    def step(self, raw_obs: Sequence[np.ndarray], env) -> List[Any]:
        raise NotImplementedError

    def collate(self, obs: Sequence[Any], device: torch.device) -> Any:
        raise NotImplementedError

    def build_encoder(self, state_dim: int) -> nn.Module:
        raise NotImplementedError


# ---------------------------------------------------------------------------
# Privileged state (Step 1 diagnostic): ground-truth game state, no vision.
# ---------------------------------------------------------------------------
class PrivilegedAdapter(ObsAdapter):
    """Egocentric ground-truth features. If RL can't learn from this, the
    problem is the RL setup, not perception."""

    needs_render = False
    GRID = 2  # local occupancy window radius -> (2*GRID+1)^2 cells
    ROLES = ("attacker", "defender", "roamer")
    RED_FEAT = 2 + 1 + 1 + 1 + 3  # ego xy, distance, present, carrying, role one-hot

    NAV_DIM = 4 * 2 + 2 + 1  # per move: safe / plain path length; here: safe / plain; safe path exists

    def __init__(self, n_reds: int = 1, view: int = GRID, nav: bool = False) -> None:
        super().__init__()
        # nav: shortest-path features (what the scripted oracle plans with). For
        # each of the 4 moves, the BFS path length to the current goal from the
        # tile it leads to, (a) avoiding red agents and the tiles next to them,
        # (b) ignoring reds. Off by default (original input).
        self.nav = bool(nav)
        # n_reds == 1 and view == GRID reproduce the original input exactly.
        self.n_reds = max(1, int(n_reds))
        # view > GRID: wider local window with two layers (terrain, active reds).
        self.view = max(self.GRID, int(view))

    @property
    def grid_dim(self) -> int:
        cells = (2 * self.view + 1) ** 2
        return cells if self.view == self.GRID else 2 * cells

    @property
    def red_dim(self) -> int:
        return 4 if self.n_reds == 1 else self.n_reds * self.RED_FEAT

    @property
    def dim(self) -> int:
        return 3 + 3 + 8 + 2 + self.red_dim + self.grid_dim + 1 + ACTION_COUNT + (self.NAV_DIM if self.nav else 0)

    @staticmethod
    def _bfs_from(fmap, goal, avoid) -> dict:
        dist = {goal: 0}
        q = deque([goal])
        while q:
            cur = q.popleft()
            x, y = cur
            for nb in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
                if nb in dist or nb in avoid or fmap.is_blocked_ground(nb):
                    continue
                dist[nb] = dist[cur] + 1
                q.append(nb)
        return dist

    def _nav_features(self, env, blue, reds, fields) -> List[float]:
        fmap = env.fmap
        goal = fmap.blue_base if blue.carrying_flag else fmap.red_flag
        if goal not in fields:
            danger = {r.pos for r in reds}
            for r in reds:
                x, y = r.pos
                danger.update({(x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)})
            danger.discard(goal)
            fields[goal] = (self._bfs_from(fmap, goal, danger), self._bfs_from(fmap, goal, set()))
        safe, plain = fields[goal]
        norm = float(fmap.width + fmap.height)
        fx, fy = YAW_TO_VEC[blue.yaw]
        moves = [(fx, fy), (-fx, -fy), (fy, -fx), (-fy, fx)]  # actions 0..3, as in the env
        out = []
        for d in (safe, plain):
            for dx, dy in moves:
                tile = (blue.x + dx, blue.y + dy)
                out.append(min(d.get(tile, norm), norm) / norm)
        out += [min(safe.get(blue.pos, norm), norm) / norm, min(plain.get(blue.pos, norm), norm) / norm,
                float(any(safe.get((blue.x + dx, blue.y + dy)) is not None for dx, dy in moves))]
        return out

    def _features(self, env) -> List[np.ndarray]:
        fmap = env.fmap
        masks = env.action_masks()
        size = float(max(fmap.width, fmap.height))
        reds = [r for r in env.reds if r.active]
        red_tiles = {r.pos for r in reds}
        fields: dict = {}
        out = []
        for index, blue in enumerate(env.blues):
            fx, fy = YAW_TO_VEC[blue.yaw]
            theta = math.atan2(fy, fx)
            c, s = math.cos(theta), math.sin(theta)

            def ego(target):
                rx, ry = target[0] - blue.x, target[1] - blue.y
                return [(rx * c + ry * s) / size, (-rx * s + ry * c) / size]

            goal = fmap.blue_base if blue.carrying_flag else fmap.red_flag
            feat = ego(goal) + [manhattan(blue.pos, goal) / (2 * size)]
            feat += [float(blue.carrying_flag), float(blue.active), blue.height_level / 4.0]
            yaw = [0.0] * 8
            yaw[blue.yaw % 8] = 1.0
            feat += yaw
            feat += [blue.x / fmap.width, blue.y / fmap.height]
            if self.n_reds == 1:
                if reds:
                    near = min(reds, key=lambda r: manhattan(r.pos, blue.pos))
                    feat += ego(near.pos) + [manhattan(near.pos, blue.pos) / (2 * size), 1.0]
                else:
                    feat += [0.0, 0.0, 1.0, 0.0]
            else:
                ranked = sorted(reds, key=lambda r: manhattan(r.pos, blue.pos))[: self.n_reds]
                for red in ranked:
                    role = [float(red.role == name) for name in self.ROLES]
                    feat += ego(red.pos) + [manhattan(red.pos, blue.pos) / (2 * size), 1.0,
                                            float(red.carrying_flag)] + role
                feat += [0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0] * (self.n_reds - len(ranked))
            window = [(blue.x + dx, blue.y + dy) for dy in range(-self.view, self.view + 1)
                      for dx in range(-self.view, self.view + 1)]
            feat += [float(fmap.is_blocked_ground(pos)) for pos in window]
            if self.view != self.GRID:
                feat += [float(pos in red_tiles) for pos in window]
            feat.append(float(env.blue_flag_home))
            feat += np.asarray(masks[index], dtype=np.float32).tolist()
            if self.nav:
                feat += self._nav_features(env, blue, reds, fields)
            out.append(np.asarray(feat, dtype=np.float32))
        return out

    def reset(self, raw_obs, env):
        return self._features(env)

    def step(self, raw_obs, env):
        return self._features(env)

    def collate(self, obs, device):
        return torch.from_numpy(np.stack(obs)).to(device)

    def build_encoder(self, state_dim):
        return nn.Sequential(nn.Linear(self.dim, 256), nn.ReLU(), nn.Linear(256, state_dim), nn.ReLU())


# ---------------------------------------------------------------------------
# Baseline A: raw-pixel CNN (same preprocessing + encoder as baselines/cnn)
# ---------------------------------------------------------------------------
class CNNAdapter(ObsAdapter):
    def __init__(self, frame_stack: int = 4):
        super().__init__()
        from baselines.cnn_baseline.preprocessing import FramePreprocessor

        self.frame_stack = frame_stack
        self.pre = FramePreprocessor(num_agents=1, frame_stack=frame_stack)

    def _timed(self, fn, raw_obs):
        t0 = perf_counter()
        out = fn(list(raw_obs))
        self.last_ms = (perf_counter() - t0) * 1000.0 / max(1, len(raw_obs))
        return list(out)

    def reset(self, raw_obs, env):
        return self._timed(self.pre.reset, raw_obs)

    def step(self, raw_obs, env):
        return self._timed(self.pre.step, raw_obs)

    def collate(self, obs, device):
        return torch.from_numpy(np.stack(obs)).to(device).float().div_(255.0)

    def build_encoder(self, state_dim):
        from baselines.cnn_baseline.encoder import CNNEncoder

        return CNNEncoder(self.frame_stack, state_dim, 84)


# ---------------------------------------------------------------------------
# Baseline B: detection vector (YOLO / colour-segmentation fallback)
# ---------------------------------------------------------------------------
class YoloAdapter(ObsAdapter):
    def __init__(self, frame_stack: int = 4):
        super().__init__()
        from baselines.yolo_baseline import config as ycfg
        from baselines.yolo_baseline.perception import YoloPerception

        self.perception = YoloPerception()
        self.backend = self.perception.used_backend
        self.vec_dim = ycfg.DETECTION_VECTOR_DIM
        self.frame_stack = frame_stack
        self.hist: List[deque] = []

    def _encode(self, raw_obs):
        t0 = perf_counter()
        vecs = [self.perception.encode_frame(f)[0] for f in raw_obs]
        self.last_ms = (perf_counter() - t0) * 1000.0 / max(1, len(raw_obs))
        return vecs

    def reset(self, raw_obs, env):
        vecs = self._encode(raw_obs)
        self.hist = [deque([v] * self.frame_stack, maxlen=self.frame_stack) for v in vecs]
        return [np.concatenate(list(h)) for h in self.hist]

    def step(self, raw_obs, env):
        for h, v in zip(self.hist, self._encode(raw_obs)):
            h.append(v)
        return [np.concatenate(list(h)) for h in self.hist]

    def collate(self, obs, device):
        return torch.from_numpy(np.stack(obs).astype(np.float32)).to(device)

    def build_encoder(self, state_dim):
        d = self.vec_dim * self.frame_stack
        return nn.Sequential(nn.Linear(d, 256), nn.ReLU(), nn.Linear(256, state_dim), nn.ReLU())


def make_adapter(args) -> ObsAdapter:
    if args.obs == "privileged":
        return PrivilegedAdapter(getattr(args, "priv_reds", 1), getattr(args, "priv_view", PrivilegedAdapter.GRID),
                                 getattr(args, "priv_nav", False))
    if args.obs == "cnn":
        return CNNAdapter(args.frame_stack)
    if args.obs == "yolo":
        return YoloAdapter(args.frame_stack)
    if args.obs == "graph":
        from .graph_obs import GraphAdapter

        return GraphAdapter(
            detector=args.graph_detector,
            encoder=args.graph_encoder,
            top_k=args.graph_top_k,
            knn=args.graph_knn,
            features=args.graph_features,
            frame_stack=args.frame_stack,
        )
    raise ValueError(args.obs)
