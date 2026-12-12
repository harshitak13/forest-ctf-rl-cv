"""Hyperparameters for Baseline A: raw-pixel CNN + shared DQN."""

from __future__ import annotations

RAW_FRAME_HEIGHT = 128
RAW_FRAME_WIDTH = 128
RAW_FRAME_CHANNELS = 3

# Fixed Baseline A preprocessing spec:
# raw RGB camera frame -> grayscale -> 84x84 -> stack last 4 frames.
# The CNN sees only these raw-pixel-derived tensors; no keypoints, labels,
# object detections, or cross-agent features are added.
PREPROCESS_HEIGHT = 84
PREPROCESS_WIDTH = 84
GRAYSCALE = True
FRAME_STACK = 4
INPUT_CHANNELS = FRAME_STACK if GRAYSCALE else RAW_FRAME_CHANNELS * FRAME_STACK
# Curriculum switch. False means the original full 5v5 game settings below
# are used regardless of the simple-mode tuning values.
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

# Short schedule for the deliberately tiny 20-episode smoke-training budget.
# For serious runs, raise NUM_TRAINING_EPISODES and EPSILON_DECAY_STEPS together.
EPSILON_START = 1.0
EPSILON_END = 0.10
EPSILON_DECAY_STEPS = 150_000

GRAD_CLIP_NORM = 10.0
SEED = 7
DEVICE = "auto"

# K80/older CUDA stacks can crash inside cuDNN convolution kernels with
# "illegal memory access". Keep cuDNN off by default for this baseline; the
# model still runs on CUDA, just through PyTorch's non-cuDNN kernels.
DISABLE_CUDNN = True

# Fail fast with a tiny CNN forward pass before launching a long training run.
RUN_CUDA_SELF_TEST = True

RESULTS_ROOT = "results/cnn_baseline"
