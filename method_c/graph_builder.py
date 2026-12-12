"""Graph builder module for Method C: converts node features into PyG Data objects."""

from __future__ import annotations

import numpy as np
import torch
from torch_geometric.data import Data


class GraphBuilder:
    """Constructs a spatial k-NN PyTorch Geometric Data graph from keypoint node features."""

    def __init__(self, k_neighbors: int = 8):
        self.k_neighbors = k_neighbors

    def build_graph(self, node_features: np.ndarray) -> Data:
        """Build PyG Data object from (K, feature_dim) spatio-temporal node feature matrix.

        Args:
            node_features: ndarray shaped (K, feature_dim), e.g. (256, 142) across 4 stacked frames.
                           Indices [0, 1] are (x_norm, y_norm) image coordinates.
                           Subsequent indices encode scale, orientation, local patch color (RGB+HSV),
                           SIFT descriptor (128-d), and one-hot temporal indicators.

        Returns:
            Data: PyTorch Geometric Data object with x, edge_index, and edge_attr.
        """
        K, feat_dim = node_features.shape
        x_tensor = torch.from_numpy(node_features).float()

        pos = node_features[:, :2]  # (K, 2)
        # Compute pairwise Euclidean distance matrix
        diff = pos[:, None, :] - pos[None, :, :]  # (K, K, 2)
        dist_matrix = np.sqrt(np.sum(diff**2, axis=-1))  # (K, K)

        # Exclude self-loops by setting diagonal to infinity
        np.fill_diagonal(dist_matrix, np.inf)

        num_neighbors = min(self.k_neighbors, K - 1)
        src_nodes = []
        dst_nodes = []
        edge_weights = []

        for i in range(K):
            # Pick top-k nearest neighbors in spatial image space
            nearest_indices = np.argsort(dist_matrix[i])[:num_neighbors]
            for j in nearest_indices:
                d = dist_matrix[i, j]
                w = 1.0 / (d + 1e-5)
                src_nodes.append(i)
                dst_nodes.append(j)
                edge_weights.append(w)

        edge_index = torch.tensor([src_nodes, dst_nodes], dtype=torch.long)
        edge_attr = torch.tensor(edge_weights, dtype=torch.float).unsqueeze(1)

        return Data(x=x_tensor, edge_index=edge_index, edge_attr=edge_attr)
