"""GAT (Graph Attention Network) perception encoder module for Method C."""

from __future__ import annotations

from typing import Optional, Tuple

torch = None
try:
    import torch
    from torch import nn
    import torch.nn.functional as F
    try:
        from torch_geometric.nn.conv import GATv2Conv
    except ImportError:
        from torch_geometric.nn import GATv2Conv

    try:
        from torch_geometric.nn.glob import global_max_pool, global_mean_pool
    except ImportError:
        try:
            from torch_geometric.nn.pool import global_max_pool, global_mean_pool
        except ImportError:
            from torch_geometric.nn import global_max_pool, global_mean_pool
except ImportError:
    pass


class GATv2Encoder(nn.Module):
    """Encodes PyG Batch of keypoint graphs into a fixed 256-d state vector."""

    def __init__(
        self,
        in_channels: int = 142,
        hidden_dim: int = 64,
        heads: int = 4,
        out_state_dim: int = 256,
        num_layers: int = 2,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.hidden_dim = hidden_dim
        self.heads = heads
        self.out_state_dim = out_state_dim

        # Layer 1: in_channels -> hidden_dim * heads
        self.conv1 = GATv2Conv(
            in_channels=in_channels,
            out_channels=hidden_dim,
            heads=heads,
            concat=True,
            edge_dim=1,
        )

        # Layer 2: (hidden_dim * heads) -> hidden_dim * heads
        self.conv2 = GATv2Conv(
            in_channels=hidden_dim * heads,
            out_channels=hidden_dim,
            heads=heads,
            concat=True,
            edge_dim=1,
        )

        # Projection head: concatenated (mean_pool + max_pool) -> out_state_dim
        pooled_dim = (hidden_dim * heads) * 2
        self.fc = nn.Sequential(
            nn.Linear(pooled_dim, 256),
            nn.ReLU(inplace=True),
            nn.Linear(256, out_state_dim),
            nn.ReLU(inplace=True),
        )

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
        batch: torch.Tensor,
        return_attention_weights: bool = False,
    ):
        """Forward pass for graph batch.

        Args:
            x: Node features (N_total, in_channels)
            edge_index: Edge indices (2, E_total)
            edge_attr: Edge attributes (E_total, 1)
            batch: Batch index mapping nodes to graph IDs (N_total,)
            return_attention_weights: If True, returns (out_state, att_layer1, att_layer2)

        Returns:
            state_vec: (B, out_state_dim) state vector tensor
        """
        if return_attention_weights:
            h1, att1 = self.conv1(x, edge_index, edge_attr=edge_attr, return_attention_weights=True)
            h1 = F.elu(h1)
            h2, att2 = self.conv2(h1, edge_index, edge_attr=edge_attr, return_attention_weights=True)
            h2 = F.elu(h2)
        else:
            h1 = F.elu(self.conv1(x, edge_index, edge_attr=edge_attr))
            h2 = F.elu(self.conv2(h1, edge_index, edge_attr=edge_attr))

        # Global Readout Pooling over nodes in each graph
        mean_pooled = global_mean_pool(h2, batch)
        max_pooled = global_max_pool(h2, batch)
        pooled = torch.cat([mean_pooled, max_pooled], dim=1)

        out_state = self.fc(pooled)

        if return_attention_weights:
            return out_state, att1, att2
        return out_state
