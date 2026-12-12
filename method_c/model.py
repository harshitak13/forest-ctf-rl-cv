"""Model wrapper and agent controller for Method C (GAT + Shared DQN)."""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import List, Sequence, Tuple

import numpy as np
import torch
from torch import nn
from torch_geometric.data import Batch, Data

from baselines.cnn_baseline.dqn import DQNHead
from . import config
from .gat_encoder import GATv2Encoder
from .graph_builder import GraphBuilder
from .keypoint_extractor import KeypointExtractor


class GATSharedDQN(nn.Module):
    """Shared GAT encoder and shared DQN head across all agents."""

    def __init__(self, encoder: GATv2Encoder, head: DQNHead):
        super().__init__()
        self.encoder = encoder
        self.head = head

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
        batch: torch.Tensor,
    ) -> torch.Tensor:
        state_vec = self.encoder(x, edge_index, edge_attr, batch)
        return self.head(state_vec)


@dataclass
class GATDQNAgent:
    """Controller for online/target GAT-DQN networks."""

    online: GATSharedDQN
    target: GATSharedDQN
    graph_builder: GraphBuilder
    num_actions: int
    device: torch.device

    def select_actions(
        self,
        states: Sequence[np.ndarray],
        epsilon: float,
        action_masks: Sequence[np.ndarray] | None = None,
    ) -> List[int]:
        actions: List[int] = []
        greedy_indices: List[int] = []
        greedy_states: List[np.ndarray] = []

        for index, state in enumerate(states):
            valid = _valid_actions(action_masks, index, self.num_actions)
            if random.random() < epsilon:
                actions.append(int(random.choice(valid)))
            else:
                actions.append(-1)
                greedy_indices.append(index)
                greedy_states.append(state)

        if greedy_states:
            pyg_batch = states_to_pyg_batch(greedy_states, self.graph_builder, self.device)
            with torch.no_grad():
                q_values = self.online(
                    pyg_batch.x,
                    pyg_batch.edge_index,
                    pyg_batch.edge_attr,
                    pyg_batch.batch,
                )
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


def make_gat_dqn_agent(device: torch.device) -> GATDQNAgent:
    encoder_online = GATv2Encoder(
        in_channels=config.NODE_FEATURE_DIM,
        hidden_dim=config.GAT_HIDDEN_DIM,
        heads=config.GAT_HEADS,
        out_state_dim=config.STATE_DIM,
        num_layers=config.GAT_LAYERS,
    )
    encoder_target = GATv2Encoder(
        in_channels=config.NODE_FEATURE_DIM,
        hidden_dim=config.GAT_HIDDEN_DIM,
        heads=config.GAT_HEADS,
        out_state_dim=config.STATE_DIM,
        num_layers=config.GAT_LAYERS,
    )

    head_online = DQNHead(state_dim=config.STATE_DIM, num_actions=config.NUM_ACTIONS)
    head_target = DQNHead(state_dim=config.STATE_DIM, num_actions=config.NUM_ACTIONS)

    online = GATSharedDQN(encoder_online, head_online).to(device)
    target = GATSharedDQN(encoder_target, head_target).to(device)

    graph_builder = GraphBuilder(k_neighbors=config.SPATIAL_K_NEIGHBORS)
    agent = GATDQNAgent(
        online=online,
        target=target,
        graph_builder=graph_builder,
        num_actions=config.NUM_ACTIONS,
        device=device,
    )
    agent.update_target()
    target.eval()
    return agent


def states_to_pyg_batch(
    states: Sequence[np.ndarray],
    graph_builder: GraphBuilder,
    device: torch.device,
) -> Batch:
    """Convert a sequence of (K, node_dim) feature matrices to a PyG Batch on device."""
    data_list = []
    for st in states:
        data = graph_builder.build_graph(st)
        data_list.append(data)
    batch = Batch.from_data_list(data_list)
    return batch.to(device)


def _valid_actions(
    action_masks: Sequence[np.ndarray] | None,
    index: int,
    num_actions: int,
) -> list[int]:
    if action_masks is None:
        return list(range(num_actions))
    valid = np.flatnonzero(np.asarray(action_masks[index], dtype=bool)).tolist()
    return valid or [9]
