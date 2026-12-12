"""Smoke test YOLO perception + shared DQN on saved sample frames."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from panda3d.core import PNMImage

from . import config
from .model import make_yolo_dqn_agent, states_to_tensor
from .perception import YoloPerception
from .train import get_device


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--frames-dir", type=Path, default=Path("sample_frames_orientation_fixed"))
    args = parser.parse_args()

    frames = [load_png(args.frames_dir / f"reset_blue_{idx}.png") for idx in range(config.NUM_AGENTS)]
    perception = YoloPerception()
    states, detector_ms = perception.encode_batch(frames)
    device = get_device()
    dqn = make_yolo_dqn_agent(device)
    batch = states_to_tensor(states, device)
    with torch.no_grad():
        state_vectors = dqn.online.encoder(batch)
        q_values = dqn.online.head(state_vectors)
    print("detector_backend:", perception.used_backend)
    print("encoding_spec:", {
        "top_k": config.TOP_K_DETECTIONS,
        "classes": list(config.DETECTION_CLASSES),
        "per_detection_width": config.PER_DETECTION_WIDTH,
        "detection_vector_dim": config.DETECTION_VECTOR_DIM,
        "state_dim": config.STATE_DIM,
    })
    print("detector_ms_per_frame:", round(detector_ms, 6))
    print("detection_batch_shape:", tuple(batch.shape), "dtype:", str(batch.dtype))
    print("state_vector_shape:", tuple(state_vectors.shape))
    print("q_values_shape:", tuple(q_values.shape))
    print("state_has_nan:", bool(torch.isnan(state_vectors).any().item()))
    print("q_has_nan:", bool(torch.isnan(q_values).any().item()))
    print("greedy_actions:", q_values.argmax(dim=1).cpu().tolist())


def load_png(path: Path) -> np.ndarray:
    image = PNMImage(str(path))
    arr = np.zeros((image.getYSize(), image.getXSize(), 3), dtype=np.uint8)
    for y in range(image.getYSize()):
        for x in range(image.getXSize()):
            r, g, b = image.getXel(x, y)
            arr[y, x] = [int(r * 255), int(g * 255), int(b * 255)]
    return arr


if __name__ == "__main__":
    main()
