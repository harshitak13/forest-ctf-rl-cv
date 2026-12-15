"""Where does the training reward come from in 5v5? Needs the step18 checkpoints.

    python -m experiments.diag_reward --results-root results_v2

Plays each policy (sampled actions, held-out maps) and records, per blue agent
and episode: the env's progress shaping, the same play scored with the path
potential of experiments/shaping.py, and the total env reward, undiscounted and
discounted. Also the progress reward an agent keeps from a life that ends in a tag.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import torch
import numpy as np

from .common import make_env
from .evaluation import eval_seeds
from .obs import make_adapter
from .shaping import PathPotential
from .train_ppo import RecurrentAC, RecurrentPolicy

LABELS = ("bc_privileged_nav", "ppo_privileged_nav_ft_env", "ppo_privileged_nav_ft_pot", "ppo_privileged_nav_ft_pot_bc")


def play(env, adapter, policy, episodes: int, gamma: float = 0.995) -> dict:
    sums, lives = [], []
    pot = PathPotential(env.distance_reward_scale)
    for seed in eval_seeds(episodes, None):
        raw, info = env.reset(seed=seed)
        obs = adapter.reset(raw, env)
        policy.reset(env.team_size)
        life = np.zeros(env.team_size)
        tot = dict.fromkeys(("shaping", "potential", "return", "return_disc"), 0.0)
        t, done, tags = 0, False, 0
        while not done:
            actions = policy.act(obs, info["blue_action_masks"], env)
            timer = list(info["blue_respawn_timer"])
            carrying = [b.carrying_flag for b in env.blues]
            dist = [env._blue_goal_distance(b, c) for b, c in zip(env.blues, carrying)]
            phi = pot.phi(env)
            raw, rewards, terminated, truncated, info = env.step(actions)
            obs = adapter.step(raw, env)
            shaping = env._progress_rewards(carrying, dist)
            life += shaping
            for i, (a, b) in enumerate(zip(timer, info["blue_respawn_timer"])):
                if a == 0 and b > 0:
                    lives.append(float(life[i]))
                    life[i] = 0.0
                    tags += 1
            tot["shaping"] += float(shaping.mean())
            tot["potential"] += float(pot.reward(phi, pot.phi(env)).mean())
            tot["return"] += float(np.mean(rewards))
            tot["return_disc"] += gamma ** t * float(np.mean(rewards))
            t += 1
            done = bool(terminated or truncated)
        sums.append({**tot, "tags": tags, "win": float(terminated and max(rewards) > 0.5)})
    out = {k: float(np.mean([s[k] for s in sums])) for k in sums[0]}
    out["kept_per_tag"] = float(np.mean(lives)) if lives else 0.0
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--results-root", default="results_v2")
    p.add_argument("--episodes", type=int, default=100)
    args = p.parse_args()
    torch.manual_seed(0)
    root = Path(args.results_root)
    adapter = make_adapter(SimpleNamespace(obs="privileged", priv_reds=5, priv_view=2, priv_nav=True))
    env = make_env("s3_full5v5", render=False)
    result = {}
    for label in LABELS:
        per_seed = []
        for ck in sorted((root / "s3_full5v5" / label).glob("seed*/checkpoints/last.pt")):
            net = RecurrentAC(adapter.build_encoder(256), 256)
            net.load_state_dict(torch.load(ck, map_location="cpu")["model"])
            net.eval()
            per_seed.append(play(env, adapter, RecurrentPolicy(net, adapter, "cpu", False), args.episodes))
            print(label, ck.parent.parent.name, {k: round(v, 3) for k, v in per_seed[-1].items()}, flush=True)
        if per_seed:
            result[label] = per_seed
    (root / "diag_reward.json").write_text(json.dumps(result, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
