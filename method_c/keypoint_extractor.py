"""SIFT / ORB Keypoint Extractor and Temporal Preprocessor for Method C."""

from __future__ import annotations

from collections import deque
import math
from typing import List, Sequence, Tuple

import cv2
import numpy as np


class KeypointExtractor:
    """Extracts top-K SIFT or ORB keypoints augmented with local patch color features."""

    def __init__(
        self,
        detector_type: str = "SIFT",
        top_k: int = 64,
        desc_dim: int = 128,
        color_patch_radius: int = 2,
    ):
        self.detector_type = detector_type.upper()
        self.top_k = top_k
        self.desc_dim = desc_dim
        self.color_patch_radius = color_patch_radius
        self.color_dim = 6  # 3 mean RGB channels + 3 mean HSV channels

        if self.detector_type == "SIFT":
            self.detector = cv2.SIFT_create(nfeatures=top_k * 2)
        elif self.detector_type == "ORB":
            self.detector = cv2.ORB_create(nfeatures=top_k * 2)
        else:
            raise ValueError(f"Unsupported detector_type: {detector_type}. Choose 'SIFT' or 'ORB'.")

    @property
    def single_frame_node_dim(self) -> int:
        """4 geometric + 6 color (RGB+HSV) + desc_dim."""
        return 4 + self.color_dim + self.desc_dim

    def extract(self, frame: np.ndarray) -> np.ndarray:
        """Extract top-K keypoint feature matrix from an RGB frame with color features.

        Args:
            frame: ndarray shaped (H, W, 3) or (H, W), uint8.

        Returns:
            features: ndarray shaped (K, single_frame_node_dim) float32.
                      Indices:
                        [0:2] = (x_norm, y_norm)
                        [2]   = scale_norm
                        [3]   = angle_rad_norm
                        [4:7] = mean_rgb [0, 1]
                        [7:10]= mean_hsv [0, 1]
                        [10:] = normalized descriptor (desc_dim)
        """
        if frame.ndim == 3 and frame.shape[2] == 3:
            gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
            rgb_norm = frame.astype(np.float32) / 255.0
            hsv = cv2.cvtColor(frame, cv2.COLOR_RGB2HSV).astype(np.float32)
            hsv[:, :, 0] /= 180.0  # OpenCV hue in [0, 179]
            hsv[:, :, 1] /= 255.0
            hsv[:, :, 2] /= 255.0
        elif frame.ndim == 2:
            gray = frame
            g_norm = frame.astype(np.float32) / 255.0
            rgb_norm = np.stack([g_norm, g_norm, g_norm], axis=-1)
            hsv = np.zeros_like(rgb_norm)
            hsv[:, :, 2] = g_norm
        else:
            raise ValueError(f"Expected frame shaped (H, W, 3) or (H, W), got {frame.shape}")

        height, width = gray.shape[:2]
        keypoints, descriptors = self.detector.detectAndCompute(gray, None)

        features = np.zeros((self.top_k, self.single_frame_node_dim), dtype=np.float32)

        if keypoints is None or len(keypoints) == 0 or descriptors is None:
            return features

        # Sort keypoints by response strength (descending order)
        kp_desc_pairs = sorted(zip(keypoints, descriptors), key=lambda x: x[0].response, reverse=True)
        selected_pairs = kp_desc_pairs[: self.top_k]

        r = self.color_patch_radius
        for i, (kp, desc) in enumerate(selected_pairs):
            x_norm = kp.pt[0] / float(width)
            y_norm = kp.pt[1] / float(height)
            scale_norm = kp.size / 100.0
            angle_rad_norm = (math.radians(kp.angle) if kp.angle >= 0 else 0.0) / (2.0 * math.pi)

            # Local patch color extraction in [0, 1]
            kx = int(round(kp.pt[0]))
            ky = int(round(kp.pt[1]))
            x0 = max(0, kx - r)
            x1 = min(width, kx + r + 1)
            y0 = max(0, ky - r)
            y1 = min(height, ky + r + 1)

            mean_rgb = rgb_norm[y0:y1, x0:x1].mean(axis=(0, 1))
            mean_hsv = hsv[y0:y1, x0:x1].mean(axis=(0, 1))

            desc_vec = desc.astype(np.float32)
            if self.detector_type == "ORB":
                desc_vec = desc_vec / 255.0
            else:
                norm = np.linalg.norm(desc_vec) + 1e-8
                desc_vec = desc_vec / norm

            if len(desc_vec) < self.desc_dim:
                pad_width = self.desc_dim - len(desc_vec)
                desc_vec = np.pad(desc_vec, (0, pad_width), mode="constant")
            elif len(desc_vec) > self.desc_dim:
                desc_vec = desc_vec[: self.desc_dim]

            features[i, 0] = x_norm
            features[i, 1] = y_norm
            features[i, 2] = scale_norm
            features[i, 3] = angle_rad_norm
            features[i, 4:7] = mean_rgb
            features[i, 7:10] = mean_hsv
            features[i, 10:] = desc_vec

        return features


class KeypointPreprocessor:
    """Manages multi-frame temporal keypoint history per agent, matching CNN FramePreprocessor."""

    def __init__(
        self,
        extractor: KeypointExtractor,
        num_agents: int = 1,
        frame_stack: int = 4,
    ):
        self.extractor = extractor
        self.num_agents = int(num_agents or 1)
        self.frame_stack = int(frame_stack or 4)
        self.history: list[deque[np.ndarray]] = []
        self._ensure_agent_count(self.num_agents)

    def _ensure_agent_count(self, count: int) -> None:
        if count == self.num_agents and len(self.history) == count:
            return
        self.num_agents = int(count)
        self.history = [deque(maxlen=self.frame_stack) for _ in range(self.num_agents)]

    @property
    def node_feature_dim(self) -> int:
        """Single-frame node dim + one-hot temporal indicators (frame_stack)."""
        return self.extractor.single_frame_node_dim + self.frame_stack

    @property
    def nodes_per_agent(self) -> int:
        return self.extractor.top_k * self.frame_stack

    def reset(self, observations: Sequence[np.ndarray]) -> list[np.ndarray]:
        """Reset temporal history at episode start by replicating the initial frame N times."""
        self._ensure_agent_count(len(observations))
        for agent_idx, obs in enumerate(observations):
            self.history[agent_idx].clear()
            kp_feat = self.extractor.extract(obs)
            for _ in range(self.frame_stack):
                self.history[agent_idx].append(kp_feat)
        return self.current_stacks()

    def step(self, observations: Sequence[np.ndarray]) -> list[np.ndarray]:
        """Append new frame keypoints to history and return updated temporal graph nodes."""
        self._ensure_agent_count(len(observations))
        for agent_idx, obs in enumerate(observations):
            kp_feat = self.extractor.extract(obs)
            self.history[agent_idx].append(kp_feat)
        return self.current_stacks()

    def current_stacks(self) -> list[np.ndarray]:
        """Combine history of N frames into a spatio-temporal node feature matrix per agent.

        Returns:
            list of ndarrays, each shaped (frame_stack * top_k, node_feature_dim).
            Indices [0:2] remain normalized (x, y) image coordinates so GraphBuilder builds
            spatial k-NN edges across keypoints from the recent temporal window.
        """
        stacked = []
        for agent_idx in range(self.num_agents):
            frames_kps = list(self.history[agent_idx])
            agent_nodes = []
            for t_idx, kp_mat in enumerate(frames_kps):
                # t_idx ranges from 0 (oldest) to frame_stack - 1 (current)
                K = kp_mat.shape[0]
                one_hot = np.zeros((K, self.frame_stack), dtype=np.float32)
                one_hot[:, t_idx] = 1.0
                node_with_time = np.concatenate([kp_mat, one_hot], axis=1)
                agent_nodes.append(node_with_time)
            stacked_agent = np.concatenate(agent_nodes, axis=0)  # (N * K, feat_dim)
            stacked.append(stacked_agent)
        return stacked
