"""Train Baseline B: YOLO detections with the same shared DQN protocol."""

from __future__ import annotations

import csv
import json
import random
from datetime import datetime
from pathlib import Path
from time import perf_counter
from typing import Sequence

import numpy as np
import torch
import torch.nn.functional as F

from env import CTFForestEnv
from env.mode import mode_kwargs

from baselines.cnn_baseline.replay_buffer import ReplayBuffer, Transition
from baselines.cnn_baseline.train import count_new_respawns

from . import config
from .model import YoloDQNAgent, make_yolo_dqn_agent, states_to_tensor
from .perception import YoloPerception


def main() -> None:
    set_seed(config.SEED)
    device = get_device()
    configure_torch_backend(device)
    run_dir = create_run_dir()
    dump_config(run_dir)
    print(f"Writing YOLO baseline results to: {run_dir.resolve()}", flush=True)

    env = CTFForestEnv(render_mode="rgb_array", max_steps=config.MAX_STEPS_PER_EPISODE, **mode_kwargs(config))
    perception = YoloPerception()
    print(f"Detector backend: {perception.used_backend}", flush=True)
    dqn = make_yolo_dqn_agent(device)
    if device.type == "cuda" and config.RUN_CUDA_SELF_TEST:
        run_cuda_self_test(dqn, device)
    optimizer = torch.optim.Adam(dqn.online.parameters(), lr=config.LEARNING_RATE)
    replay = ReplayBuffer(config.BUFFER_SIZE)

    global_step = 0
    metrics_path = run_dir / "metrics.csv"
    with metrics_path.open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "episode_num",
                "success",
                "steps_to_flag",
                "team_reward",
                "blue_tags_taken",
                "red_tags_made",
                "outcome",
                "avg_detector_ms_per_frame",
                "avg_dqn_ms_per_step",
            ],
        )
        writer.writeheader()

        for episode in range(1, config.NUM_TRAINING_EPISODES + 1):
            raw_obs, info = env.reset(seed=config.SEED + episode)
            state, det_ms = perception.encode_batch(raw_obs)
            done = False
            team_reward = 0.0
            blue_tags_taken = 0
            red_tags_made = 0
            last_blue_respawn = list(info["blue_respawn_timer"])
            last_red_respawn = list(info["red_respawn_timer"])
            episode_step = 0
            success = False
            outcome = "timeout"
            detector_ms_total = det_ms * config.NUM_AGENTS
            detector_frames = config.NUM_AGENTS
            dqn_ms_total = 0.0

            while not done:
                epsilon = epsilon_by_step(global_step)
                dqn_start = perf_counter()
                actions = dqn.select_actions(state, epsilon, info["blue_action_masks"])
                dqn_ms_total += (perf_counter() - dqn_start) * 1000.0

                next_raw_obs, rewards, terminated, truncated, next_info = env.step(actions)
                next_state, det_ms = perception.encode_batch(next_raw_obs)
                detector_ms_total += det_ms * config.NUM_AGENTS
                detector_frames += config.NUM_AGENTS
                done = bool(terminated or truncated)
                success = success or bool(terminated and max(rewards) > 0.5)
                if terminated:
                    outcome = "blue_win" if success else "red_win"
                team_reward += float(sum(rewards))
                blue_tags_taken += count_new_respawns(last_blue_respawn, next_info["blue_respawn_timer"])
                red_tags_made += count_new_respawns(last_red_respawn, next_info["red_respawn_timer"])
                last_blue_respawn = list(next_info["blue_respawn_timer"])
                last_red_respawn = list(next_info["red_respawn_timer"])

                for agent_index in range(config.NUM_AGENTS):
                    replay.add(
                        Transition(
                            state=np.asarray(state[agent_index], dtype=np.float32),
                            action=int(actions[agent_index]),
                            reward=float(rewards[agent_index]),
                            next_state=np.asarray(next_state[agent_index], dtype=np.float32),
                            done=done or not next_info["blue_active"][agent_index],
                            next_action_mask=np.asarray(
                                next_info["blue_action_masks"][agent_index], dtype=bool
                            ),
                        )
                    )

                if global_step >= config.LEARNING_STARTS and global_step % config.TRAIN_EVERY_STEPS == 0:
                    train_step(dqn, optimizer, replay, device)
                if global_step > 0 and global_step % config.TARGET_UPDATE_FREQUENCY == 0:
                    dqn.update_target()

                state = next_state
                global_step += 1
                episode_step += 1

            row = {
                "episode_num": episode,
                "success": int(success),
                "steps_to_flag": episode_step if success else "",
                "team_reward": f"{team_reward:.6f}",
                "blue_tags_taken": blue_tags_taken,
                "red_tags_made": red_tags_made,
                "outcome": outcome,
                "avg_detector_ms_per_frame": f"{detector_ms_total / max(1, detector_frames):.6f}",
                "avg_dqn_ms_per_step": f"{dqn_ms_total / max(1, episode_step):.6f}",
            }
            writer.writerow(row)
            f.flush()
            print(row, flush=True)

            if episode % config.CHECKPOINT_EVERY_EPISODES == 0 or episode == config.NUM_TRAINING_EPISODES:
                save_checkpoint(run_dir, dqn, optimizer, episode, global_step, perception.used_backend)
    env.close()


def train_step(dqn: YoloDQNAgent, optimizer: torch.optim.Optimizer, replay: ReplayBuffer, device: torch.device) -> None:
    if len(replay) < config.BATCH_SIZE:
        return
    batch = replay.sample(config.BATCH_SIZE)
    obs = states_to_tensor([t.state for t in batch], device)
    next_obs = states_to_tensor([t.next_state for t in batch], device)
    actions = torch.tensor([t.action for t in batch], dtype=torch.long, device=device)
    rewards = torch.tensor([t.reward for t in batch], dtype=torch.float32, device=device)
    dones = torch.tensor([t.done for t in batch], dtype=torch.float32, device=device)

    q_values = dqn.online(obs).gather(1, actions.unsqueeze(1)).squeeze(1)
    with torch.no_grad():
        next_q_values = dqn.target(next_obs)
        next_masks = np.asarray(
            [t.next_action_mask if t.next_action_mask is not None else np.ones(config.NUM_ACTIONS, dtype=bool) for t in batch],
            dtype=bool,
        )
        next_q_values = next_q_values.masked_fill(
            ~torch.as_tensor(next_masks, dtype=torch.bool, device=device),
            -torch.inf,
        )
        next_q = next_q_values.max(dim=1).values
        target = rewards + config.GAMMA * (1.0 - dones) * next_q
    loss = F.smooth_l1_loss(q_values, target)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(dqn.online.parameters(), config.GRAD_CLIP_NORM)
    optimizer.step()


def epsilon_by_step(step: int) -> float:
    frac = min(1.0, step / config.EPSILON_DECAY_STEPS)
    return config.EPSILON_START + frac * (config.EPSILON_END - config.EPSILON_START)


def create_run_dir() -> Path:
    root = Path(config.RESULTS_ROOT)
    root.mkdir(parents=True, exist_ok=True)
    while True:
        stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        run_dir = root / stamp
        try:
            (run_dir / "checkpoints").mkdir(parents=True, exist_ok=False)
            return run_dir
        except FileExistsError:
            continue


def dump_config(run_dir: Path) -> None:
    values = {
        name: value
        for name, value in vars(config).items()
        if name.isupper() and isinstance(value, (str, int, float, bool, tuple))
    }
    (run_dir / "config_used.json").write_text(json.dumps(values, indent=2), encoding="utf-8")


def save_checkpoint(
    run_dir: Path,
    dqn: YoloDQNAgent,
    optimizer: torch.optim.Optimizer,
    episode: int,
    step: int,
    detector_backend: str,
) -> None:
    path = run_dir / "checkpoints" / f"episode_{episode:04d}.pt"
    torch.save(
        {
            "episode": episode,
            "global_step": step,
            "detector_backend": detector_backend,
            "online_state_dict": dqn.online.state_dict(),
            "target_state_dict": dqn.target.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
        },
        path,
    )


def get_device() -> torch.device:
    if config.DEVICE == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(config.DEVICE)


def configure_torch_backend(device: torch.device) -> None:
    if device.type != "cuda":
        print("Using device: cpu", flush=True)
        return
    if config.DISABLE_CUDNN:
        torch.backends.cudnn.enabled = False
    print(
        "Using device:",
        device,
        "name=",
        torch.cuda.get_device_name(device),
        "capability=",
        torch.cuda.get_device_capability(device),
        "cudnn_enabled=",
        torch.backends.cudnn.enabled,
        flush=True,
    )


def run_cuda_self_test(dqn: YoloDQNAgent, device: torch.device) -> None:
    sample = torch.zeros(config.NUM_AGENTS, config.DETECTION_VECTOR_DIM, dtype=torch.float32, device=device)
    with torch.no_grad():
        q_values = dqn.online(sample)
    torch.cuda.synchronize(device)
    if torch.isnan(q_values).any():
        raise RuntimeError("CUDA self-test produced NaN Q-values")
    print("CUDA self-test passed:", tuple(q_values.shape), flush=True)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


if __name__ == "__main__":
    main()
