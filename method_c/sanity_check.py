"""Sanity check and timing benchmark for Method C (SIFT -> Graph -> GAT)."""

from __future__ import annotations

import os
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch

from . import config
from .gat_encoder import GATv2Encoder
from .graph_builder import GraphBuilder
from .keypoint_extractor import KeypointExtractor
from .model import states_to_pyg_batch


def main() -> None:
    print("=" * 60)
    print("METHOD C SANITY CHECK & BENCHMARK")
    print("=" * 60)

    # 1. Initialize components
    extractor = KeypointExtractor(
        detector_type=config.KEYPOINT_DETECTOR,
        top_k=config.TOP_K_KEYPOINTS,
        desc_dim=config.SIFT_DESC_DIM,
    )
    builder = GraphBuilder(k_neighbors=config.SPATIAL_K_NEIGHBORS)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    gat = GATv2Encoder(
        in_channels=config.NODE_FEATURE_DIM,
        hidden_dim=config.GAT_HIDDEN_DIM,
        heads=config.GAT_HEADS,
        out_state_dim=config.STATE_DIM,
        num_layers=config.GAT_LAYERS,
    ).to(device)
    gat.eval()

    print(f"Device: {device}")
    print(f"Detector: {config.KEYPOINT_DETECTOR}")
    print(f"Top K keypoints: {config.TOP_K_KEYPOINTS}")
    print(f"Spatial k-NN: {config.SPATIAL_K_NEIGHBORS}")
    print(f"Node feature dim: {config.NODE_FEATURE_DIM}")

    # 2. Generate dummy frame / read sample frame
    sample_dir = Path("sample_frames")
    frame = None
    if sample_dir.exists():
        for p in sample_dir.glob("*.png"):
            img = cv2.imread(str(p))
            if img is not None:
                frame = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                print(f"Loaded sample frame from: {p}")
                break

    if frame is None:
        print("Creating synthetic test frame...")
        frame = np.random.randint(0, 255, (128, 128, 3), dtype=np.uint8)
        # Add some artificial circles/squares to guarantee keypoints
        cv2.circle(frame, (32, 32), 15, (255, 0, 0), -1)
        cv2.rectangle(frame, (64, 64), (100, 100), (0, 255, 0), -1)

    # 3. Test Keypoint Extraction
    t0 = perf_counter()
    node_features = extractor.extract(frame)
    t_extract = (perf_counter() - t0) * 1000.0

    print(f"\n[Keypoint Extraction]")
    print(f"  Shape: {node_features.shape}")
    print(f"  Extraction time: {t_extract:.2f} ms")
    non_zero_kps = np.count_nonzero(node_features.sum(axis=1))
    print(f"  Non-zero keypoints detected: {non_zero_kps} / {config.TOP_K_KEYPOINTS}")

    # 4. Save Keypoint Overlay Visualization
    output_dir = Path("results/method_c_sanity")
    output_dir.mkdir(parents=True, exist_ok=True)
    overlay = frame.copy()
    H, W = frame.shape[:2]
    for kp_feat in node_features:
        x_p = int(kp_feat[0] * W)
        y_p = int(kp_feat[1] * H)
        if x_p > 0 or y_p > 0:
            cv2.circle(overlay, (x_p, y_p), 3, (0, 255, 0), -1)

    viz_path = output_dir / "sample_keypoint_overlay.png"
    cv2.imwrite(str(viz_path), cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))
    print(f"  Overlay saved to: {viz_path}")

    # 5. Test Graph Construction
    t0 = perf_counter()
    pyg_data = builder.build_graph(node_features)
    t_graph = (perf_counter() - t0) * 1000.0

    print(f"\n[Graph Construction]")
    print(f"  Nodes (x): {pyg_data.x.shape}")
    print(f"  Edge index: {pyg_data.edge_index.shape}")
    print(f"  Edge attr: {pyg_data.edge_attr.shape}")
    print(f"  Graph build time: {t_graph:.2f} ms")

    # 6. Test PyG Batch & GAT Forward Pass
    batch_states = [node_features for _ in range(config.NUM_AGENTS)]
    t0 = perf_counter()
    pyg_batch = states_to_pyg_batch(batch_states, builder, device)
    with torch.no_grad():
        state_vecs = gat(
            pyg_batch.x,
            pyg_batch.edge_index,
            pyg_batch.edge_attr,
            pyg_batch.batch,
        )
    t_gat = (perf_counter() - t0) * 1000.0

    print(f"\n[GAT Forward Pass (5 agents)]")
    print(f"  Batch state vector output shape: {state_vecs.shape}")
    print(f"  GAT inference time (5 agents): {t_gat:.2f} ms")

    total_per_step_5_agents = (t_extract * config.NUM_AGENTS) + (t_graph * config.NUM_AGENTS) + t_gat
    print(f"\n[Timing Benchmark Summary]")
    print(f"  Extractor (5 agents): {t_extract * config.NUM_AGENTS:.2f} ms")
    print(f"  Graph Build (5 agents): {t_graph * config.NUM_AGENTS:.2f} ms")
    print(f"  GAT Forward (5 agents): {t_gat:.2f} ms")
    print(f"  TOTAL EST. PER STEP (5 agents): {total_per_step_5_agents:.2f} ms")
    print("=" * 60)
    print("SANITY CHECK PASSED SUCCESSFULLY!")
    print("=" * 60)


if __name__ == "__main__":
    main()
