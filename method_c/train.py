"""Train Method C: SIFT keypoint graph + GAT perception with shared DQN policy."""

from __future__ import annotations

from method_c import compat

import csv
import json
import random
from datetime import datetime
from pathlib import Path
from time import perf_counter
from typing import List, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from env import CTFForestEnv
from env.mode import mode_kwargs
from env.opponent import manhattan
from baselines.cnn_baseline.replay_buffer import ReplayBuffer, Transition
from baselines.cnn_baseline.train import count_new_respawns

from . import config
from .keypoint_extractor import KeypointExtractor, KeypointPreprocessor
from .model import GATDQNAgent, make_gat_dqn_agent, states_to_pyg_batch


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def get_device() -> torch.device:
    if config.DEVICE == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(config.DEVICE)


def configure_torch_backend(device: torch.device) -> None:
    if device.type == "cuda" and config.DISABLE_CUDNN:
        torch.backends.cudnn.enabled = False


def create_run_dir() -> Path:
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    run_dir = Path(config.RESULTS_ROOT) / timestamp
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "checkpoints").mkdir(exist_ok=True)
    return run_dir


def dump_config(run_dir: Path) -> None:
    payload = {k: v for k, v in vars(config).items() if k.isupper()}
    with (run_dir / "config_used.json").open("w") as f:
        json.dump(payload, f, indent=2)


def epsilon_by_step(step: int) -> float:
    if step >= config.EPSILON_DECAY_STEPS:
        return config.EPSILON_END
    fraction = step / float(config.EPSILON_DECAY_STEPS)
    return config.EPSILON_START + fraction * (config.EPSILON_END - config.EPSILON_START)


def encode_raw_obs_batch(
    raw_obs: List[np.ndarray],
    extractor: KeypointExtractor,
    preprocessor: KeypointPreprocessor | None = None,
    is_reset: bool = False,
) -> Tuple[List[np.ndarray], float]:
    """Extract keypoints + color with temporal frame stacking for blue agents."""
    t0 = perf_counter()
    if preprocessor is not None:
        if is_reset:
            states = preprocessor.reset(raw_obs)
        else:
            states = preprocessor.step(raw_obs)
    else:
        states = [extractor.extract(frame) for frame in raw_obs]
    det_ms = ((perf_counter() - t0) * 1000.0) / float(len(raw_obs))
    return states, det_ms


def distance_to_enemy_flag(env: CTFForestEnv) -> float:
    """Mean grounded blue-agent distance to the red flag for progress logs."""
    if not env.blues:
        return 0.0
    return float(np.mean([manhattan(blue.pos, env.fmap.red_flag) for blue in env.blues]))


def save_checkpoint(
    path: Path,
    dqn: GATDQNAgent,
    optimizer: torch.optim.Optimizer,
    episode: int,
    global_step: int,
    evaluation: dict | None = None,
) -> None:
    payload = {
        "episode": episode,
        "global_step": global_step,
        "online_state_dict": dqn.online.state_dict(),
        "target_state_dict": dqn.target.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
    }
    if evaluation is not None:
        payload["evaluation"] = evaluation
    torch.save(payload, path)


def evaluate_current_policy(
    dqn: GATDQNAgent,
    device: torch.device,
    extractor: KeypointExtractor,
    eval_env: CTFForestEnv,
    episodes: int,
) -> dict[str, float]:
    """Run greedy evaluation without exploration at a saved checkpoint."""
    was_training = dqn.online.training
    dqn.online.eval()
    wins = 0
    pickups = 0
    reward_total = 0.0
    distance_total = 0.0
    distance_steps = 0
    eval_preprocessor = KeypointPreprocessor(extractor, num_agents=len(eval_env.blues), frame_stack=config.FRAME_STACK)
    for episode in range(episodes):
        raw_obs, info = eval_env.reset(seed=config.SEED + 10_000 + episode)
        states, _ = encode_raw_obs_batch(raw_obs, extractor, preprocessor=eval_preprocessor, is_reset=True)
        carrying_before = any(eval_env.blues[index].carrying_flag for index in range(len(eval_env.blues)))
        done = False
        episode_reward = 0.0
        picked_up = False
        while not done:
            distance_total += distance_to_enemy_flag(eval_env)
            distance_steps += 1
            actions = dqn.select_actions(states, epsilon=0.0, action_masks=info["blue_action_masks"])
            next_raw_obs, rewards, terminated, truncated, info = eval_env.step(actions)
            states, _ = encode_raw_obs_batch(next_raw_obs, extractor, preprocessor=eval_preprocessor, is_reset=False)
            episode_reward += float(sum(rewards))
            carrying_now = any(eval_env.blues[index].carrying_flag for index in range(len(eval_env.blues)))
            picked_up = picked_up or (not carrying_before and carrying_now)
            carrying_before = carrying_now
            done = bool(terminated or truncated)
        wins += int(terminated and max(rewards) > 0.5)
        pickups += int(picked_up)
        reward_total += episode_reward
    if was_training:
        dqn.online.train()
    return {
        "episodes": float(episodes),
        "win_rate": wins / float(episodes),
        "flag_pickup_rate": pickups / float(episodes),
        "mean_distance_to_flag": distance_total / float(max(1, distance_steps)),
        "mean_episode_reward": reward_total / float(episodes),
    }


def train_step(
    dqn: GATDQNAgent,
    optimizer: torch.optim.Optimizer,
    replay: ReplayBuffer,
    device: torch.device,
) -> float:
    if len(replay) < config.BATCH_SIZE:
        return 0.0

    transitions = replay.sample(config.BATCH_SIZE)

    states_list = [t.state for t in transitions]
    actions = torch.tensor([t.action for t in transitions], dtype=torch.long, device=device)
    rewards = torch.tensor([t.reward for t in transitions], dtype=torch.float, device=device)
    next_states_list = [t.next_state for t in transitions]
    dones = torch.tensor([float(t.done) for t in transitions], dtype=torch.float, device=device)

    # Convert graph states into PyG Batch objects
    state_batch = states_to_pyg_batch(states_list, dqn.graph_builder, device)
    next_state_batch = states_to_pyg_batch(next_states_list, dqn.graph_builder, device)

    # Current Q values
    q_values = dqn.online(
        state_batch.x,
        state_batch.edge_index,
        state_batch.edge_attr,
        state_batch.batch,
    )
    state_action_values = q_values.gather(1, actions.unsqueeze(1)).squeeze(1)

    # Target Q values (Double-DQN)
    # Online network selects the action; target network evaluates it.
    # This eliminates the overestimation bias of plain DQN's max() backup.
    with torch.no_grad():
        # Step 1: online network picks the best action in next_state
        online_next_q = dqn.online(
            next_state_batch.x,
            next_state_batch.edge_index,
            next_state_batch.edge_attr,
            next_state_batch.batch,
        )
        next_masks = np.asarray(
            [
                t.next_action_mask
                if t.next_action_mask is not None
                else np.ones(config.NUM_ACTIONS, dtype=bool)
                for t in transitions
            ],
            dtype=bool,
        )
        online_next_q = online_next_q.masked_fill(
            ~torch.as_tensor(next_masks, dtype=torch.bool, device=device),
            -torch.inf,
        )
        next_actions_online = online_next_q.argmax(dim=1, keepdim=True)

        # Step 2: target network evaluates the value of that action
        next_q_values = dqn.target(
            next_state_batch.x,
            next_state_batch.edge_index,
            next_state_batch.edge_attr,
            next_state_batch.batch,
        ).gather(1, next_actions_online).squeeze(1)

        expected_state_action_values = rewards + (1.0 - dones) * config.GAMMA * next_q_values

    loss = F.smooth_l1_loss(state_action_values, expected_state_action_values)

    optimizer.zero_grad()
    loss.backward()
    if config.GRAD_CLIP_NORM is not None and config.GRAD_CLIP_NORM > 0:
        torch.nn.utils.clip_grad_norm_(dqn.online.parameters(), config.GRAD_CLIP_NORM)
    optimizer.step()

    return float(loss.item())


def main() -> None:
    set_seed(config.SEED)
    device = get_device()
    configure_torch_backend(device)
    run_dir = create_run_dir()
    dump_config(run_dir)
    print(f"Writing Method C results to: {run_dir.resolve()}", flush=True)

    env = CTFForestEnv(render_mode="rgb_array", max_steps=config.MAX_STEPS_PER_EPISODE, **mode_kwargs(config))
    extractor = KeypointExtractor(
        detector_type=config.KEYPOINT_DETECTOR,
        top_k=config.TOP_K_KEYPOINTS,
        desc_dim=config.SIFT_DESC_DIM,
    )
    preprocessor = KeypointPreprocessor(extractor, num_agents=config.NUM_AGENTS, frame_stack=config.FRAME_STACK)

    dqn = make_gat_dqn_agent(device)
    optimizer = torch.optim.Adam(dqn.online.parameters(), lr=config.LEARNING_RATE)
    replay = ReplayBuffer(config.BUFFER_SIZE)

    global_step = 0
    metrics_path = run_dir / "metrics.csv"
    progress_path = run_dir / "training_progress.csv"
    eval_path = run_dir / "checkpoint_eval.csv"
    progress_file = progress_path.open("w", newline="")
    progress_writer = csv.DictWriter(
        progress_file,
        fieldnames=[
            "global_step",
            "episode_num",
            "win_rate",
            "flag_pickup_rate",
            "mean_distance_to_flag",
            "mean_episode_reward",
        ],
    )
    progress_writer.writeheader()
    eval_file = eval_path.open("w", newline="")
    eval_writer = csv.DictWriter(
        eval_file,
        fieldnames=[
            "checkpoint_episode",
            "global_step",
            "eval_episodes",
            "win_rate",
            "flag_pickup_rate",
            "mean_distance_to_flag",
            "mean_episode_reward",
            "qualifying_streak",
        ],
    )
    eval_writer.writeheader()
    progress_episode_rows: list[dict] = []
    progress_distance_total = 0.0
    progress_distance_steps = 0
    qualifying_streak = 0
    qualified_checkpoint: Path | None = None
    with metrics_path.open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "episode_num",
                "success",
                "picked_up",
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
            state, det_ms = encode_raw_obs_batch(raw_obs, extractor, preprocessor=preprocessor, is_reset=True)
            done = False
            team_reward = 0.0
            blue_tags_taken = 0
            red_tags_made = 0
            last_blue_respawn = list(info["blue_respawn_timer"])
            last_red_respawn = list(info["red_respawn_timer"])
            episode_step = 0
            success = False
            picked_up = False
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
                next_state, det_ms = encode_raw_obs_batch(next_raw_obs, extractor, preprocessor=preprocessor, is_reset=False)
                detector_ms_total += det_ms * config.NUM_AGENTS
                detector_frames += config.NUM_AGENTS

                done = bool(terminated or truncated)
                success = success or bool(terminated and max(rewards) > 0.5)
                if terminated:
                    outcome = "blue_win" if success else "red_win"

                team_reward += float(sum(rewards))
                picked_up = picked_up or any(next_info["blue_carrying_flag"])
                blue_tags_taken += count_new_respawns(last_blue_respawn, next_info["blue_respawn_timer"])
                red_tags_made += count_new_respawns(last_red_respawn, next_info["red_respawn_timer"])
                last_blue_respawn = list(next_info["blue_respawn_timer"])
                last_red_respawn = list(next_info["red_respawn_timer"])

                for agent_index in range(config.NUM_AGENTS):
                    replay.add(
                        Transition(
                            state=state[agent_index],
                            action=int(actions[agent_index]),
                            reward=float(rewards[agent_index]),
                            next_state=next_state[agent_index],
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

                progress_distance_total += distance_to_enemy_flag(env)
                progress_distance_steps += 1

                state = next_state
                global_step += 1
                episode_step += 1

                if global_step > 0 and global_step % config.TRAINING_LOG_EVERY_STEPS == 0:
                    completed = len(progress_episode_rows)
                    progress_row = {
                        "global_step": global_step,
                        "episode_num": episode,
                        "win_rate": f"{(sum(int(row['success']) for row in progress_episode_rows) / max(1, completed)):.6f}",
                        "flag_pickup_rate": f"{(sum(int(row['picked_up']) for row in progress_episode_rows) / max(1, completed)):.6f}",
                        "mean_distance_to_flag": f"{(progress_distance_total / max(1, progress_distance_steps)):.6f}",
                        "mean_episode_reward": f"{(sum(float(row['team_reward']) for row in progress_episode_rows) / max(1, completed)):.6f}",
                    }
                    progress_writer.writerow(progress_row)
                    progress_file.flush()
                    print({"training_progress": progress_row}, flush=True)
                    progress_episode_rows.clear()
                    progress_distance_total = 0.0
                    progress_distance_steps = 0

            avg_det_ms = detector_ms_total / float(detector_frames)
            avg_dqn_ms = dqn_ms_total / float(episode_step)

            row = {
                "episode_num": episode,
                "success": int(success),
                "steps_to_flag": episode_step if success else "",
                "team_reward": f"{team_reward:.6f}",
                "blue_tags_taken": blue_tags_taken,
                "red_tags_made": red_tags_made,
                "outcome": outcome,
                "avg_detector_ms_per_frame": f"{avg_det_ms:.6f}",
                "avg_dqn_ms_per_step": f"{avg_dqn_ms:.6f}",
            }
            row["picked_up"] = int(picked_up)
            writer.writerow(row)
            f.flush()
            print(f"{row}", flush=True)
            progress_episode_rows.append(row)

            if episode % config.CHECKPOINT_EVERY_EPISODES == 0 or episode == config.NUM_TRAINING_EPISODES:
                ckpt_path = run_dir / "checkpoints" / f"checkpoint_ep{episode:04d}.pt"
                evaluation = evaluate_current_policy(
                    dqn,
                    device,
                    extractor,
                    env,
                    config.EVAL_EPISODES_PER_CHECKPOINT,
                )
                if evaluation["win_rate"] >= config.TARGET_EVAL_WIN_RATE:
                    qualifying_streak += 1
                else:
                    qualifying_streak = 0
                evaluation["qualifying_streak"] = float(qualifying_streak)
                save_checkpoint(ckpt_path, dqn, optimizer, episode, global_step, evaluation)
                eval_writer.writerow(
                    {
                        "checkpoint_episode": episode,
                        "global_step": global_step,
                        "eval_episodes": int(evaluation["episodes"]),
                        "win_rate": f"{evaluation['win_rate']:.6f}",
                        "flag_pickup_rate": f"{evaluation['flag_pickup_rate']:.6f}",
                        "mean_distance_to_flag": f"{evaluation['mean_distance_to_flag']:.6f}",
                        "mean_episode_reward": f"{evaluation['mean_episode_reward']:.6f}",
                        "qualifying_streak": qualifying_streak,
                    }
                )
                eval_file.flush()
                print(
                    {"checkpoint_evaluation": episode, **evaluation},
                    flush=True,
                )
                if qualifying_streak >= config.REQUIRED_WIN_CHECKPOINTS:
                    qualified_checkpoint = run_dir / "checkpoints" / f"qualified_checkpoint_ep{episode:04d}.pt"
                    save_checkpoint(qualified_checkpoint, dqn, optimizer, episode, global_step, evaluation)
                    print(f"Target reached for three consecutive checkpoints: {qualified_checkpoint}", flush=True)
                    break

    progress_file.close()
    eval_file.close()

    if qualified_checkpoint is None:
        diagnosis_path = run_dir / "learning_diagnosis.txt"
        diagnosis_path.write_text(
            "Method C did not reach the target win rate before the configured budget.\n"
            f"Simple mode: {config.SIMPLE_MODE}\n"
            f"Distance reward scale: {config.SIMPLE_DISTANCE_REWARD_SCALE}\n"
            f"Learning starts: {config.LEARNING_STARTS}\n"
            f"Epsilon decay steps: {config.EPSILON_DECAY_STEPS}\n"
            "Inspect checkpoint_eval.csv: low pickup means exploration/perception or flag approach is failing; "
            "high pickup with low wins means return/scoring behavior needs more reward shaping.\n",
            encoding="utf-8",
        )
        print(f"No qualifying checkpoint. Wrote diagnosis to {diagnosis_path.resolve()}", flush=True)

    print(f"Method C training finished. Saved to {run_dir.resolve()}", flush=True)


if __name__ == "__main__":
    main()
