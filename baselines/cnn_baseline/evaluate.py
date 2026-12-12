"""Evaluate a saved CNN baseline checkpoint greedily."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from env import CTFForestEnv
from env.mode import mode_kwargs

from . import config
from .dqn import make_dqn_agent
from .preprocessing import FramePreprocessor
from .train import configure_torch_backend, count_new_respawns, get_device, run_cuda_self_test, set_seed


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir", type=Path, help="Path like results/cnn_baseline/<timestamp>")
    parser.add_argument("--episodes", type=int, default=5)
    parser.add_argument("--checkpoint", type=Path, default=None)
    args = parser.parse_args()

    set_seed(config.SEED)
    device = get_device()
    configure_torch_backend(device)
    checkpoint = args.checkpoint or latest_checkpoint(args.run_dir)
    dqn = make_dqn_agent(config.STATE_DIM, config.NUM_ACTIONS, device)
    if device.type == "cuda" and config.RUN_CUDA_SELF_TEST:
        run_cuda_self_test(dqn, device)
    payload = torch.load(checkpoint, map_location=device)
    dqn.online.load_state_dict(payload["online_state_dict"])
    dqn.update_target()
    dqn.online.eval()

    env = CTFForestEnv(render_mode="rgb_array", max_steps=config.MAX_STEPS_PER_EPISODE, **mode_kwargs(config))
    print(f"Loaded checkpoint: {checkpoint}")
    for episode in range(1, args.episodes + 1):
        raw_obs, info = env.reset(seed=config.SEED + 10_000 + episode)
        # Size this state from the actual environment batch. This keeps
        # evaluation robust when a remote checkout has stale team-size config.
        preprocessor = FramePreprocessor(num_agents=len(raw_obs))
        state = preprocessor.reset(raw_obs)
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
            state = preprocessor.step(raw_obs)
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
            }
        )
    env.close()


def latest_checkpoint(run_dir: Path) -> Path:
    checkpoints = sorted((run_dir / "checkpoints").glob("*.pt"))
    if not checkpoints:
        raise FileNotFoundError(f"No checkpoints found under {run_dir / 'checkpoints'}")
    return checkpoints[-1]


if __name__ == "__main__":
    main()
