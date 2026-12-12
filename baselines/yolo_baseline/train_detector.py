"""Fine-tune a lightweight Ultralytics YOLO model on the synthetic CTF dataset."""

from __future__ import annotations

import argparse
from pathlib import Path

from . import config


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("datasets/ctf_yolo_synth/ctf_yolo.yaml"))
    parser.add_argument("--weights", default=config.YOLO_WEIGHTS)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--imgsz", type=int, default=128)
    parser.add_argument("--project", type=Path, default=Path("results/yolo_detector"))
    args = parser.parse_args()

    try:
        from ultralytics import YOLO
    except Exception as exc:
        raise RuntimeError("Install ultralytics first: pip install ultralytics") from exc

    model = YOLO(args.weights)
    model.train(
        data=str(args.data),
        epochs=args.epochs,
        imgsz=args.imgsz,
        project=str(args.project),
        name="ctf_yolo",
    )


if __name__ == "__main__":
    main()
