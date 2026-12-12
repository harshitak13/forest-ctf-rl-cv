"""Method C v2: keypoint graph perception with the Step-3 fixes.

Changes vs. method_c/ (kept untouched for reproducing old numbers):
  1. Padded keypoints are DROPPED, not zero-filled. Old code turned every
     missing keypoint into a node at (0, 0) that received k-NN edges and was
     averaged into the mean-pool readout. Graphs now contain only real nodes,
     so both message passing and pooling are implicitly masked.
  2. Colour-blob keypoints ("sift+blob"): saturated red/blue connected
     components (flags, agents, bases) become nodes. SIFT on the flat-shaded
     renderer rarely fires on these task-critical objects.
  3. Edge attribute is the raw normalised distance (bounded). The old
     1/(d+1e-5) exploded to 1e5 when the same keypoint appeared in two
     stacked frames (d = 0).
  4. k-NN is vectorised and computed once per observation (stored as int16),
     instead of a Python loop rebuilt for every replay sample.
  5. Edges point neighbour -> centre so each node aggregates its k nearest.
  6. Ablation switches: encoder gat|deepsets, feature subsets, top-k, k.
"""

from __future__ import annotations

import math
from collections import deque
from time import perf_counter
from typing import List, Sequence, Tuple

import cv2
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

import method_c  # noqa: F401  (installs torch_scatter/sparse fallbacks on the server)
from method_c import compat  # noqa: F401
from method_c.gat_encoder import GATv2Conv, global_max_pool, global_mean_pool

GEOM, COLOR, DESC, TYPE = 4, 6, 128, 2
FRAME_DIM = GEOM + COLOR + DESC + TYPE  # 140
SL_GEOM = slice(0, GEOM)
SL_COLOR = slice(GEOM, GEOM + COLOR)
SL_DESC = slice(GEOM + COLOR, GEOM + COLOR + DESC)
SL_TYPE = slice(GEOM + COLOR + DESC, FRAME_DIM)


class KeypointGraphExtractor:
    def __init__(self, detector: str = "sift+blob", top_k: int = 64, max_blobs: int = 16,
                 features: str = "all"):
        self.detector_name = detector
        self.top_k = top_k
        self.max_blobs = max_blobs if "blob" in detector else 0
        self.features = features
        self.kp = None
        if detector in ("sift", "sift+blob"):
            self.kp = cv2.SIFT_create(nfeatures=top_k * 2)
        elif detector == "orb":
            self.kp = cv2.ORB_create(nfeatures=top_k * 2)

    # -- colour blobs ------------------------------------------------------
    @staticmethod
    def _blob_masks(hsv: np.ndarray) -> List[np.ndarray]:
        h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
        red = ((h <= 4) | (h >= 172)) & (s >= 170) & (v >= 40)
        blue = (h >= 108) & (h <= 130) & (s >= 200) & (v >= 40)
        return [red.astype(np.uint8), blue.astype(np.uint8)]

    def _blobs(self, rgb: np.ndarray, hsv_n: np.ndarray, hsv: np.ndarray) -> List[np.ndarray]:
        H, W = hsv.shape[:2]
        found: List[Tuple[int, np.ndarray]] = []
        for mask in self._blob_masks(hsv):
            n, labels, stats, cents = cv2.connectedComponentsWithStats(mask, connectivity=4)
            for i in range(1, n):
                area = int(stats[i, cv2.CC_STAT_AREA])
                if area < 3:
                    continue
                sel = labels == i
                row = np.zeros(FRAME_DIM, dtype=np.float32)
                row[0] = cents[i][0] / W
                row[1] = cents[i][1] / H
                row[2] = math.sqrt(area) / W
                row[3] = stats[i, cv2.CC_STAT_HEIGHT] / float(H)  # blob height in angle slot
                row[SL_COLOR] = np.concatenate([rgb[sel].mean(0), hsv_n[sel].mean(0)])
                row[SL_TYPE] = (0.0, 1.0)
                found.append((area, row))
        found.sort(key=lambda t: -t[0])
        return [r for _, r in found[: self.max_blobs]]

    # -- SIFT / ORB --------------------------------------------------------
    def _keypoints(self, gray, rgb, hsv_n, budget: int) -> List[np.ndarray]:
        if self.kp is None or budget <= 0:
            return []
        kps, desc = self.kp.detectAndCompute(gray, None)
        if not kps or desc is None:
            return []
        H, W = gray.shape
        order = sorted(range(len(kps)), key=lambda i: -kps[i].response)[:budget]
        rows = []
        for i in order:
            kp = kps[i]
            row = np.zeros(FRAME_DIM, dtype=np.float32)
            row[0], row[1] = kp.pt[0] / W, kp.pt[1] / H
            row[2] = kp.size / 100.0
            row[3] = (math.radians(kp.angle) if kp.angle >= 0 else 0.0) / (2 * math.pi)
            x, y = int(round(kp.pt[0])), int(round(kp.pt[1]))
            ys, xs = slice(max(0, y - 2), min(H, y + 3)), slice(max(0, x - 2), min(W, x + 3))
            row[SL_COLOR] = np.concatenate([rgb[ys, xs].reshape(-1, 3).mean(0), hsv_n[ys, xs].reshape(-1, 3).mean(0)])
            d = desc[i].astype(np.float32)
            d = d / 255.0 if self.detector_name == "orb" else d / (np.linalg.norm(d) + 1e-8)
            row[SL_DESC][: min(DESC, d.shape[0])] = d[:DESC]
            row[SL_TYPE] = (1.0, 0.0)
            rows.append(row)
        return rows

    def extract(self, frame: np.ndarray) -> np.ndarray:
        """Return (n, FRAME_DIM) real nodes only (n may be 0)."""
        rgb = frame.astype(np.float32) / 255.0
        hsv = cv2.cvtColor(frame, cv2.COLOR_RGB2HSV)
        hsv_n = hsv.astype(np.float32) / np.array([180.0, 255.0, 255.0], dtype=np.float32)
        rows = self._blobs(rgb, hsv_n, hsv) if self.max_blobs else []
        gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
        rows += self._keypoints(gray, rgb, hsv_n, self.top_k - len(rows))
        if not rows:
            return np.zeros((0, FRAME_DIM), dtype=np.float32)
        out = np.stack(rows)
        if self.features in ("no_desc", "geom_only"):
            out[:, SL_DESC] = 0.0
        if self.features in ("no_color", "geom_only"):
            out[:, SL_COLOR] = 0.0
        return out


def knn_edges(pos: np.ndarray, k: int) -> np.ndarray:
    """(2, E) int16 edges, neighbour -> centre, k nearest in image space."""
    n = pos.shape[0]
    if n <= 1:
        return np.zeros((2, 1), dtype=np.int16)  # single self-loop
    k = min(k, n - 1)
    d2 = ((pos[:, None, :] - pos[None, :, :]) ** 2).sum(-1)
    np.fill_diagonal(d2, np.inf)
    nbr = np.argpartition(d2, k - 1, axis=1)[:, :k]
    dst = np.repeat(np.arange(n), k)
    return np.stack([nbr.reshape(-1), dst]).astype(np.int16)


class GraphBatch:
    __slots__ = ("x", "edge_index", "edge_attr", "batch", "num_graphs")

    def __init__(self, x, edge_index, edge_attr, batch, num_graphs):
        self.x, self.edge_index, self.edge_attr = x, edge_index, edge_attr
        self.batch, self.num_graphs = batch, num_graphs


class GraphAdapter:
    needs_render = True

    def __init__(self, detector="sift+blob", encoder="gat", top_k=64, knn=8, features="all", frame_stack=4):
        self.ext = KeypointGraphExtractor(detector, top_k, features=features)
        self.encoder_kind = encoder
        self.knn = knn
        self.frame_stack = frame_stack
        self.node_dim = FRAME_DIM + frame_stack
        self.hist: List[deque] = []
        self.last_ms = 0.0
        self.node_sum = 0
        self.node_n = 0

    def _stack(self, h: deque) -> Tuple[np.ndarray, np.ndarray]:
        parts = []
        for t, nodes in enumerate(h):
            onehot = np.zeros((nodes.shape[0], self.frame_stack), dtype=np.float32)
            onehot[:, t] = 1.0
            parts.append(np.concatenate([nodes, onehot], 1))
        x = np.concatenate(parts, 0)
        if x.shape[0] == 0:  # nothing detected in any frame: one empty node
            x = np.zeros((1, self.node_dim), dtype=np.float32)
        edges = knn_edges(x[:, :2], self.knn)
        self.node_sum += x.shape[0]
        self.node_n += 1
        return x.astype(np.float16), edges

    def _frames(self, raw_obs):
        return [self.ext.extract(f) for f in raw_obs]

    def reset(self, raw_obs, env):
        t0 = perf_counter()
        frames = self._frames(raw_obs)
        self.hist = [deque([f] * self.frame_stack, maxlen=self.frame_stack) for f in frames]
        out = [self._stack(h) for h in self.hist]
        self.last_ms = (perf_counter() - t0) * 1000.0 / max(1, len(raw_obs))
        return out

    def step(self, raw_obs, env):
        t0 = perf_counter()
        for h, f in zip(self.hist, self._frames(raw_obs)):
            h.append(f)
        out = [self._stack(h) for h in self.hist]
        self.last_ms = (perf_counter() - t0) * 1000.0 / max(1, len(raw_obs))
        return out

    def collate(self, obs: Sequence[Tuple[np.ndarray, np.ndarray]], device) -> GraphBatch:
        sizes = [o[0].shape[0] for o in obs]
        offsets = np.cumsum([0] + sizes[:-1])
        x = torch.from_numpy(np.concatenate([o[0] for o in obs]).astype(np.float32))
        ei = torch.from_numpy(np.concatenate([o[1].astype(np.int64) + off for o, off in zip(obs, offsets)], 1))
        batch = torch.repeat_interleave(torch.arange(len(obs)), torch.tensor(sizes))
        pos = x[:, :2]
        edge_attr = (pos[ei[0]] - pos[ei[1]]).norm(dim=1, keepdim=True)
        return GraphBatch(x.to(device), ei.to(device), edge_attr.to(device), batch.to(device), len(obs))

    def build_encoder(self, state_dim):
        if self.encoder_kind == "gat":
            return GATEncoder(self.node_dim, state_dim)
        return DeepSetsEncoder(self.node_dim, state_dim)


class _Readout(nn.Module):
    def __init__(self, width: int, state_dim: int):
        super().__init__()
        self.fc = nn.Sequential(nn.Linear(2 * width, 256), nn.ReLU(), nn.Linear(256, state_dim), nn.ReLU())

    def forward(self, h, g: GraphBatch):
        pooled = torch.cat([global_mean_pool(h, g.batch, g.num_graphs), global_max_pool(h, g.batch, g.num_graphs)], 1)
        return self.fc(pooled)


class GATEncoder(nn.Module):
    """2-layer GATv2 (4 heads x 64), mean+max readout - same size as method_c."""

    def __init__(self, in_dim: int, state_dim: int, hidden: int = 64, heads: int = 4, layers: int = 2):
        super().__init__()
        self.norm = nn.LayerNorm(in_dim)
        dims = [in_dim] + [hidden * heads] * layers
        self.convs = nn.ModuleList(
            GATv2Conv(dims[i], hidden, heads=heads, concat=True, edge_dim=1) for i in range(layers)
        )
        self.readout = _Readout(hidden * heads, state_dim)

    def forward(self, g: GraphBatch):
        h = self.norm(g.x)
        for conv in self.convs:
            h = F.elu(conv(h, g.edge_index, edge_attr=g.edge_attr))
        return self.readout(h, g)


class DeepSetsEncoder(nn.Module):
    """Same nodes, no edges: per-node MLP + the same readout (ablation)."""

    def __init__(self, in_dim: int, state_dim: int, width: int = 256):
        super().__init__()
        self.norm = nn.LayerNorm(in_dim)
        self.phi = nn.Sequential(nn.Linear(in_dim, width), nn.ELU(), nn.Linear(width, width), nn.ELU())
        self.readout = _Readout(width, state_dim)

    def forward(self, g: GraphBatch):
        return self.readout(self.phi(self.norm(g.x)), g)
