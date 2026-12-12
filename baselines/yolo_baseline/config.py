"""Hyperparameters for Baseline B: YOLO detections + shared DQN."""

from __future__ import annotations

RAW_FRAME_HEIGHT = 128
RAW_FRAME_WIDTH = 128
RAW_FRAME_CHANNELS = 3

SIMPLE_MODE = True
SIMPLE_TEAM_SIZE = 1
SIMPLE_CLIMBING = False
SIMPLE_FOLIAGE = False
SIMPLE_BASE_DISTANCE_SCALE = 0.30
SIMPLE_RED_CHASE_STRENGTH = 0.0
SIMPLE_DISTANCE_REWARD_SCALE = 0.08
NUM_AGENTS = SIMPLE_TEAM_SIZE if SIMPLE_MODE else 5
NUM_ACTIONS = 11
STATE_DIM = 256

NUM_TRAINING_EPISODES = 200
MAX_STEPS_PER_EPISODE = 500

LEARNING_RATE = 1e-4
GAMMA = 0.995
BATCH_SIZE = 32
BUFFER_SIZE = 50_000
LEARNING_STARTS = 5_000
TRAIN_EVERY_STEPS = 4
TARGET_UPDATE_FREQUENCY = 2_000
CHECKPOINT_EVERY_EPISODES = 5

EPSILON_START = 1.0
EPSILON_END = 0.10
EPSILON_DECAY_STEPS = 150_000

GRAD_CLIP_NORM = 10.0
SEED = 7
DEVICE = "auto"
DISABLE_CUDNN = True
RUN_CUDA_SELF_TEST = True

# Detection encoding spec:
# Top-K detections sorted by confidence, padded with zeros. Each detection is:
# [class_one_hot(6), x_center, y_center, width, height, confidence].
# Coordinates are normalized to [0, 1]. Then 6 normalized class-count features
# are appended. The trainable YOLOFeatureEncoder maps this fixed vector to
# STATE_DIM=256 so the DQN head is identical to Baseline A's DQN head.
DETECTION_CLASSES = ("enemy", "teammate", "blue_flag", "red_flag", "tree", "foliage_obstacle")
TOP_K_DETECTIONS = 20
PER_DETECTION_WIDTH = len(DETECTION_CLASSES) + 5
DETECTION_VECTOR_DIM = TOP_K_DETECTIONS * PER_DETECTION_WIDTH + len(DETECTION_CLASSES)

# "ultralytics" attempts YOLOv8 inference. "color_fallback" uses deterministic
# color segmentation of our procedural Panda3D scene. "auto" tries ultralytics
# and falls back to color_fallback if ultralytics/weights are unavailable.
DETECTOR_BACKEND = "auto"
YOLO_WEIGHTS = "yolov8n.pt"
YOLO_CONF_THRESHOLD = 0.15

RESULTS_ROOT = "results/yolo_baseline"
