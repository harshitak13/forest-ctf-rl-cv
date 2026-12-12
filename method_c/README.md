# Method C: Graph-Based Perception (SIFT + Graph + GAT + Shared DQN)

## Overview
Method C implements a graph-based perception pipeline for the 5v5 Forest Capture-The-Flag (CTF) environment.
It replaces raw-pixel CNN (Baseline A) and object-detection YOLO (Baseline B) state encoders with a Graph Attention Network (GAT) built on extracted visual keypoints.

```
Agent Camera Frame (128x128)
   ↓
SIFT Keypoint Extractor (Top-K = 64)
   ↓
Spatial k-NN Graph Construction (k = 8)
   ↓
GATv2 Encoder (2 layers, 4 attention heads)
   ↓
Global Readout (Mean + Max Pooling) -> 256-d State Vector
   ↓
Shared DQN Policy Head (11 Actions)
```

## Architectural Specifications

1. **Keypoint Extractor:**
   - Detector: OpenCV SIFT (`cv2.SIFT_create`)
   - Top Keypoints: $K = 64$ per frame (zero-padded if $< 64$ keypoints detected)
   - Node Feature Vector ($132$-d): `[x_norm, y_norm, scale_norm, angle_rad_norm, descriptor_128d]`

2. **Graph Construction Rule:**
   - Topology: Spatial $k$-Nearest Neighbors ($k = 8$) in normalized image coordinate space $(x, y)$.
   - Justification: Spatial $k$-NN graph preserves local spatial topology and geometric relationships between visual landmarks (trees, flags, agents) across the agent's field of view.
   - Edge Attribute: Inverse Euclidean distance $w_{ij} = \frac{1}{d(i, j) + 1e-5}$.

3. **Graph Attention Network (GAT):**
   - Convolution: 2 layers of `GATv2Conv` with multi-head attention ($4$ heads, hidden dim $64$ per head).
   - Global Readout: Concatenated Global Mean Pooling + Global Max Pooling projected via linear layers to `STATE_DIM = 256`.

4. **Integration & Compatibility:**
   - Downstream DQN head and Gymnasium environment wrappers remain 100% identical to Baselines A & B.

## Commands

- **Sanity Check & Timing Benchmark:**
  ```bash
  python -m method_c.sanity_check
  ```

- **Train Method C:**
  ```bash
  python -m method_c.train
  ```

- **Evaluate & Benchmark Comparison:**
  ```bash
  python -m method_c.evaluate
  ```
