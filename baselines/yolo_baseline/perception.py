"""YOLO-style perception and fixed-size detection encoding.

The intended production path is Ultralytics YOLOv8n fine-tuned on synthetic
Panda3D frames. The fallback path is deterministic color segmentation, included
so the RL pipeline is runnable before YOLO fine-tuning labels/weights exist.
Both paths produce the same fixed detection vector.
"""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter
from typing import Sequence

import numpy as np

from . import config


@dataclass
class Detection:
    class_name: str
    x: float
    y: float
    w: float
    h: float
    confidence: float


class YoloPerception:
    """Raw RGB frame -> YOLO detections -> fixed vector for DQN training."""

    def __init__(self, backend: str = config.DETECTOR_BACKEND):
        self.backend = backend
        self.model = None
        self.used_backend = backend
        if backend in ("auto", "ultralytics"):
            try:
                from ultralytics import YOLO

                self.model = YOLO(config.YOLO_WEIGHTS)
                self.used_backend = "ultralytics"
            except Exception:
                if backend == "ultralytics":
                    raise
                self.used_backend = "color_fallback"
        else:
            self.used_backend = "color_fallback"

    def encode_batch(self, frames: Sequence[np.ndarray]) -> tuple[tuple[np.ndarray, ...], float]:
        states: list[np.ndarray] = []
        elapsed_ms = 0.0
        for frame in frames:
            state, frame_ms = self.encode_frame(frame)
            states.append(state)
            elapsed_ms += frame_ms
        return tuple(states), elapsed_ms / max(1, len(frames))

    def encode_frame(self, frame: np.ndarray) -> tuple[np.ndarray, float]:
        start = perf_counter()
        if self.used_backend == "ultralytics":
            detections = self._detect_ultralytics(frame)
        else:
            detections = self._detect_color_fallback(frame)
        vector = encode_detections(detections)
        elapsed_ms = (perf_counter() - start) * 1000.0
        return vector, elapsed_ms

    def _detect_ultralytics(self, frame: np.ndarray) -> list[Detection]:
        """Run YOLO and map detections into our CTF classes.

        COCO-pretrained YOLO will not natively know flags/trees/agents. This
        method is mainly for fine-tuned weights with class names matching
        config.DETECTION_CLASSES. Unknown classes are ignored.
        """
        assert self.model is not None
        result = self.model.predict(frame, verbose=False, conf=config.YOLO_CONF_THRESHOLD)[0]
        names = result.names
        detections: list[Detection] = []
        if result.boxes is None:
            return detections
        h, w = frame.shape[:2]
        for box in result.boxes:
            cls_idx = int(box.cls.item())
            class_name = str(names.get(cls_idx, cls_idx))
            if class_name not in config.DETECTION_CLASSES:
                continue
            x1, y1, x2, y2 = box.xyxy[0].detach().cpu().numpy().astype(float)
            detections.append(
                Detection(
                    class_name=class_name,
                    x=((x1 + x2) * 0.5) / w,
                    y=((y1 + y2) * 0.5) / h,
                    w=max(0.0, (x2 - x1) / w),
                    h=max(0.0, (y2 - y1) / h),
                    confidence=float(box.conf.item()),
                )
            )
        return detections

    def _detect_color_fallback(self, frame: np.ndarray) -> list[Detection]:
        """Synthetic detector for the procedural renderer's distinct colors.

        This is not a replacement for fine-tuned YOLO in the paper result; it
        lets the Baseline B training/eval code run before generated labels and
        custom YOLO weights are available.
        """
        rgb = frame.astype(np.int16)
        masks = {
            "teammate": (rgb[..., 2] > 145) & (rgb[..., 0] < 80),
            "enemy": (rgb[..., 0] > 145) & (rgb[..., 1] < 90) & (rgb[..., 2] < 90),
            "blue_flag": (rgb[..., 2] > 150) & (rgb[..., 0] < 100),
            "red_flag": (rgb[..., 0] > 160) & (rgb[..., 1] < 100),
            "tree": (rgb[..., 0] > 65) & (rgb[..., 0] < 130) & (rgb[..., 1] > 35) & (rgb[..., 1] < 100),
            "foliage_obstacle": (rgb[..., 1] > 70) & (rgb[..., 0] < 70) & (rgb[..., 2] < 80),
        }
        detections: list[Detection] = []
        for class_name, mask in masks.items():
            detections.extend(mask_to_detections(mask, class_name))
        return detections


def mask_to_detections(mask: np.ndarray, class_name: str) -> list[Detection]:
    """4-connected components -> boxes. OpenCV fast path, same output as the
    original Python flood fill (kept below as the fallback)."""
    try:
        import cv2
    except ImportError:
        return _mask_to_detections_py(mask, class_name)
    height, width = mask.shape
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=4)
    detections: list[Detection] = []
    for i in range(1, n):
        count = int(stats[i, cv2.CC_STAT_AREA])
        if count < 8:
            continue
        x1, y1 = int(stats[i, cv2.CC_STAT_LEFT]), int(stats[i, cv2.CC_STAT_TOP])
        x2 = x1 + int(stats[i, cv2.CC_STAT_WIDTH]) - 1
        y2 = y1 + int(stats[i, cv2.CC_STAT_HEIGHT]) - 1
        area = count / float(width * height)
        detections.append(
            Detection(
                class_name=class_name,
                x=((x1 + x2) * 0.5) / width,
                y=((y1 + y2) * 0.5) / height,
                w=max(1, x2 - x1 + 1) / width,
                h=max(1, y2 - y1 + 1) / height,
                confidence=min(1.0, 0.45 + area * 24.0),
            )
        )
    return detections


def _mask_to_detections_py(mask: np.ndarray, class_name: str) -> list[Detection]:
    visited = np.zeros(mask.shape, dtype=bool)
    detections: list[Detection] = []
    height, width = mask.shape
    for y in range(height):
        for x in range(width):
            if not mask[y, x] or visited[y, x]:
                continue
            stack = [(x, y)]
            visited[y, x] = True
            xs: list[int] = []
            ys: list[int] = []
            while stack:
                cx, cy = stack.pop()
                xs.append(cx)
                ys.append(cy)
                for nx, ny in ((cx + 1, cy), (cx - 1, cy), (cx, cy + 1), (cx, cy - 1)):
                    if 0 <= nx < width and 0 <= ny < height and mask[ny, nx] and not visited[ny, nx]:
                        visited[ny, nx] = True
                        stack.append((nx, ny))
            if len(xs) < 8:
                continue
            x1, x2 = min(xs), max(xs)
            y1, y2 = min(ys), max(ys)
            area = len(xs) / float(width * height)
            detections.append(
                Detection(
                    class_name=class_name,
                    x=((x1 + x2) * 0.5) / width,
                    y=((y1 + y2) * 0.5) / height,
                    w=max(1, x2 - x1 + 1) / width,
                    h=max(1, y2 - y1 + 1) / height,
                    confidence=min(1.0, 0.45 + area * 24.0),
                )
            )
    return detections


def encode_detections(detections: Sequence[Detection]) -> np.ndarray:
    class_to_idx = {name: idx for idx, name in enumerate(config.DETECTION_CLASSES)}
    detections = sorted(detections, key=lambda det: det.confidence, reverse=True)[: config.TOP_K_DETECTIONS]
    vector = np.zeros(config.DETECTION_VECTOR_DIM, dtype=np.float32)
    counts = np.zeros(len(config.DETECTION_CLASSES), dtype=np.float32)
    stride = config.PER_DETECTION_WIDTH
    for det_idx, det in enumerate(detections):
        class_idx = class_to_idx.get(det.class_name)
        if class_idx is None:
            continue
        offset = det_idx * stride
        vector[offset + class_idx] = 1.0
        vector[offset + len(config.DETECTION_CLASSES) : offset + stride] = [
            np.clip(det.x, 0.0, 1.0),
            np.clip(det.y, 0.0, 1.0),
            np.clip(det.w, 0.0, 1.0),
            np.clip(det.h, 0.0, 1.0),
            np.clip(det.confidence, 0.0, 1.0),
        ]
        counts[class_idx] += 1.0
    vector[-len(config.DETECTION_CLASSES) :] = np.clip(counts / max(1, config.TOP_K_DETECTIONS), 0.0, 1.0)
    return vector
