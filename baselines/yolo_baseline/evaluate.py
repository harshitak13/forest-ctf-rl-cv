"""Evaluate a saved YOLO+detection-vector DQN checkpoint."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from env import CTFForestEnv

from baselines.cnn_baseline.train import count_new_respawns

from . import config
from .model import make_yolo_dqn_agent
from .perception import YoloPerception
from .train import configure_torch_backend, get_device, run_cuda_self_test


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default=None)
    parser.add_argument("--skip-cuda-self-test", action="store_true")
    args = parser.parse_args()

    device = get_device() if args.device is None else torch.device(args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))
    configure_torch_backend(device)
    checkpoint = args.checkpoint or latest_checkpoint(args.run_dir)
    perception = YoloPerception()
    dqn = make_yolo_dqn_agent(device)
    if device.type == "cuda" and config.RUN_CUDA_SELF_TEST and not args.skip_cuda_self_test:
        run_cuda_self_test(dqn, device)
    payload = torch.load(checkpoint, map_location=device)
    dqn.online.load_state_dict(payload["online_state_dict"])
    dqn.update_target()
    dqn.online.eval()
    print(f"Loaded checkpoint: {checkpoint}", flush=True)
    print(f"Detector backend: {perception.used_backend}", flush=True)

    env = CTFForestEnv(render_mode="rgb_array", max_steps=config.MAX_STEPS_PER_EPISODE)
    for episode in range(1, args.episodes + 1):
        raw_obs, info = env.reset(seed=config.SEED + 20_000 + episode)
        state, _ = perception.encode_batch(raw_obs)
        done = False
        team_reward = 0.0
        blue_tags_taken = 0
        red_tags_made = 0
        last_blue_respawn = list(info["blue_respawn_timer"])
        last_red_respawn = list(info["red_respawn_timer"])
        steps = 0
        success = False
        outcome = "timeout"
        while not done:
            actions = dqn.select_actions(state, epsilon=0.0, action_masks=info["blue_action_masks"])
            raw_obs, rewards, terminated, truncated, info = env.step(actions)
            state, _ = perception.encode_batch(raw_obs)
            done = bool(terminated or truncated)
            success = success or bool(terminated and max(rewards) > 0.5)
            if terminated:
                outcome = "blue_win" if success else "red_win"
            team_reward += float(sum(rewards))
            blue_tags_taken += count_new_respawns(last_blue_respawn, info["blue_respawn_timer"])
            red_tags_made += count_new_respawns(last_red_respawn, info["red_respawn_timer"])
            last_blue_respawn = list(info["blue_respawn_timer"])
            last_red_respawn = list(info["red_respawn_timer"])
            steps += 1
        print(
            {
                "episode_num": episode,
                "success": int(success),
                "steps_to_flag": steps if success else "",
                "team_reward": round(team_reward, 6),
                "blue_tags_taken": blue_tags_taken,
                "red_tags_made": red_tags_made,
                "outcome": outcome,
            },
            flush=True,
        )
    env.close()


def latest_checkpoint(run_dir: Path) -> Path:
    checkpoints = sorted((run_dir / "checkpoints").glob("*.pt"))
    if not checkpoints:
        raise FileNotFoundError(f"No checkpoints found under {run_dir / 'checkpoints'}")
    return checkpoints[-1]


if __name__ == "__main__":
    main()
