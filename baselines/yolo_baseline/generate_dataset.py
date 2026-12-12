"""Generate synthetic YOLO-format labels from rendered CTF frames.

This creates an auto-labeled dataset without manual annotation. The current
labeler uses deterministic color segmentation of the procedural renderer; the
output format is standard YOLO txt labels, so it can be used to fine-tune
YOLOv8n/YOLOv11n with Ultralytics later.
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import numpy as np
from panda3d.core import PNMImage

from env import CTFForestEnv

from . import config
from .perception import YoloPerception


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("datasets/ctf_yolo_synth"))
    parser.add_argument("--frames", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=config.SEED)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    image_dir = args.output / "images" / "train"
    label_dir = args.output / "labels" / "train"
    image_dir.mkdir(parents=True, exist_ok=True)
    label_dir.mkdir(parents=True, exist_ok=True)

    env = CTFForestEnv(render_mode="rgb_array", max_steps=config.MAX_STEPS_PER_EPISODE)
    detector = YoloPerception(backend="color_fallback")
    class_to_idx = {name: idx for idx, name in enumerate(config.DETECTION_CLASSES)}
    obs, _ = env.reset(seed=args.seed)
    frame_count = 0

    while frame_count < args.frames:
        for agent_index, frame in enumerate(obs):
            if frame_count >= args.frames:
                break
            stem = f"ctf_{frame_count:06d}"
            save_png(frame, image_dir / f"{stem}.png")
            detections = detector._detect_color_fallback(frame)
            with (label_dir / f"{stem}.txt").open("w", encoding="utf-8") as f:
                for det in detections:
                    class_idx = class_to_idx[det.class_name]
                    f.write(
                        f"{class_idx} {det.x:.6f} {det.y:.6f} "
                        f"{det.w:.6f} {det.h:.6f} {det.confidence:.6f}\n"
                    )
            frame_count += 1
        actions = [random.randrange(config.NUM_ACTIONS) for _ in range(config.NUM_AGENTS)]
        obs, _, terminated, truncated, _ = env.step(actions)
        if terminated or truncated:
            obs, _ = env.reset(seed=args.seed + frame_count)

    env.close()
    write_dataset_yaml(args.output)
    print(f"Wrote {frame_count} frames to {args.output}")
    print(f"Dataset yaml: {args.output / 'ctf_yolo.yaml'}")


def save_png(frame: np.ndarray, path: Path) -> None:
    image = PNMImage(frame.shape[1], frame.shape[0])
    for y in range(frame.shape[0]):
        for x in range(frame.shape[1]):
            r, g, b = frame[y, x] / 255.0
            image.setXel(x, y, float(r), float(g), float(b))
    image.write(str(path))


def write_dataset_yaml(root: Path) -> None:
    names = "\n".join(f"  {idx}: {name}" for idx, name in enumerate(config.DETECTION_CLASSES))
    text = f"""path: {root.resolve()}
train: images/train
val: images/train
names:
{names}
"""
    (root / "ctf_yolo.yaml").write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
