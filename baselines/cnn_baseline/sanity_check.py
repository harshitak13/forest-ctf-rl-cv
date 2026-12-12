"""Smoke-test Baseline A CNN/DQN on saved PNG test frames."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from panda3d.core import PNMImage

from . import config
from .dqn import make_dqn_agent, observations_to_tensor
from .preprocessing import FramePreprocessor
from .train import get_device, set_seed


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--frames-dir", type=Path, default=Path("sample_frames_orientation_fixed"))
    args = parser.parse_args()

    set_seed(config.SEED)
    device = get_device()
    frames = load_sample_agent_frames(args.frames_dir)
    preprocessor = FramePreprocessor()
    states = preprocessor.reset(frames)
    batch = observations_to_tensor(states, device)
    agent = make_dqn_agent(config.STATE_DIM, config.NUM_ACTIONS, device)
    agent.online.eval()

    with torch.no_grad():
        state_vectors = agent.online.encoder(batch)
        q_values = agent.online.head(state_vectors)

    print("preprocessing_spec:", {
        "raw_resolution": [config.RAW_FRAME_HEIGHT, config.RAW_FRAME_WIDTH],
        "output_resolution": [config.PREPROCESS_HEIGHT, config.PREPROCESS_WIDTH],
        "grayscale": config.GRAYSCALE,
        "frame_stack": config.FRAME_STACK,
        "state_dim": config.STATE_DIM,
    })
    print("batch_shape:", tuple(batch.shape), "dtype:", str(batch.dtype))
    print("state_vector_shape:", tuple(state_vectors.shape))
    print("q_values_shape:", tuple(q_values.shape))
    print("state_has_nan:", bool(torch.isnan(state_vectors).any().item()))
    print("q_has_nan:", bool(torch.isnan(q_values).any().item()))
    print("state_min_max:", float(state_vectors.min().item()), float(state_vectors.max().item()))
    print("q_min_max:", float(q_values.min().item()), float(q_values.max().item()))
    print("greedy_actions:", q_values.argmax(dim=1).cpu().tolist())


def load_sample_agent_frames(frames_dir: Path) -> list[np.ndarray]:
    frames = []
    for index in range(config.NUM_AGENTS):
        path = frames_dir / f"reset_blue_{index}.png"
        if not path.exists():
            raise FileNotFoundError(f"Missing expected test frame: {path}")
        frames.append(load_png(path))
    return frames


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
