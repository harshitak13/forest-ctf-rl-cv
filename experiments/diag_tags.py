"""Where are blue agents tagged? (paper, Section "Why does 5v5 fail?")

    python -m experiments.diag_tags --results-root results_v2 --episodes 100

Plays the random policy and the BFS oracle on the held-out S3 maps (1v1 and
5v5) and records, for every tag of a blue agent, its Manhattan distance to the
blue spawn point just before it was tagged, plus how often a red attacker that
is not carrying a flag stands within 4 tiles of the blue spawn. Writes
<results-root>/diag_tags.json, which experiments/paper_tables.py turns into
\\R{diag/...} macros.

Why: red attackers without the flag head for a waypoint two tiles from blue's
base (env/opponent.py, _near_enemy_base_waypoint), which lies on the way out of
blue's spawn. A policy that has not yet learned to avoid them is tagged right
after respawning, where the distance-based shaping reward has almost nothing
to lose.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np

from env.opponent import manhattan

from .baselines_eval import OraclePolicy, RandomPolicy
from .common import EVAL_SEED_BASE, make_env

NEAR = 4


def run(stage: str, policy: str, episodes: int) -> dict:
    env = make_env(stage, render=False)
    rng = random.Random(0)
    pol = OraclePolicy(rng) if policy == "oracle" else RandomPolicy(rng)
    dists, near, att_steps = [], 0, 0
    for ep in range(episodes):
        env.reset(seed=EVAL_SEED_BASE + ep)
        done = False
        while not done:
            prev = [b.pos for b in env.blues]
            was = [b.active for b in env.blues]
            _, _, term, trunc, _ = env.step(pol.act(None, env.action_masks(), env))
            done = bool(term or trunc)
            for i, b in enumerate(env.blues):
                if was[i] and not b.active:
                    dists.append(manhattan(prev[i], env.fmap.blue_spawn))
            for red in env.reds:
                if getattr(red, "role", "") == "attacker" and red.active and not red.carrying_flag:
                    att_steps += 1
                    near += manhattan(red.pos, env.fmap.blue_spawn) <= NEAR
    d = np.asarray(dists)
    return {"tags_per_episode": len(d) / episodes,
            "tags_near_spawn": float(np.mean(d <= NEAR)) if len(d) else 0.0,
            "attacker_near_spawn": near / max(1, att_steps)}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--results-root", default="results_v2")
    p.add_argument("--episodes", type=int, default=100)
    args = p.parse_args()
    out = {}
    for stage in ("s3_full1v1", "s3_full5v5"):
        for policy in ("random", "oracle"):
            out[f"{stage}/{policy}"] = r = run(stage, policy, args.episodes)
            print(stage, policy, r, flush=True)
    path = Path(args.results_root) / "diag_tags.json"
    path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"-> {path}")


if __name__ == "__main__":
    main()
