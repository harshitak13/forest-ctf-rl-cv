"""Reference policies for every table: uniform-random and a legal-action oracle.

    python -m experiments.baselines_eval --policy random --stage s0_static --seed 0
    python -m experiments.baselines_eval --policy oracle --stage s0_static

The oracle reads the true map and uses BFS, but - unlike test_privileged_oracle
which writes ``blue.yaw`` directly - it only issues real actions, so it is a
valid upper bound for what a policy could achieve in this action space.
"""

from __future__ import annotations

import argparse
import random
from collections import deque
from typing import List, Optional

import numpy as np

from env.ctf_forest_multi import YAW_TO_VEC
from env.map_gen import neighbors4

from .common import EVAL_FIELDS, STAGES, CsvLog, make_env, make_run_dir, dump_json, run_metadata
from .evaluation import Policy, evaluate, fmt


class RandomPolicy(Policy):
    def __init__(self, rng: random.Random):
        self.rng = rng

    def act(self, obs, masks, env):
        return [int(self.rng.choice(np.flatnonzero(m).tolist() or [9])) for m in masks]


def _target(blue, action: int):
    dx, dy = YAW_TO_VEC[blue.yaw]
    if action == 1:
        dx, dy = -dx, -dy
    elif action == 2:
        dx, dy = dy, -dx
    elif action == 3:
        dx, dy = -dy, dx
    return (blue.x + dx, blue.y + dy)


def bfs_next(env, start, goal, avoid) -> Optional[tuple]:
    prev = {start: None}
    q = deque([start])
    while q:
        cur = q.popleft()
        if cur == goal:
            while prev[cur] != start and prev[cur] is not None:
                cur = prev[cur]
            return cur
        for nb in neighbors4(cur):
            if nb in prev or nb in avoid or env.fmap.is_blocked_ground(nb):
                continue
            prev[nb] = cur
            q.append(nb)
    return None


class OraclePolicy(Policy):
    def __init__(self, rng: random.Random):
        self.rng = rng

    def act(self, obs, masks, env) -> List[int]:
        actions = []
        reds = [r.pos for r in env.reds if r.active]
        for i, blue in enumerate(env.blues):
            if not blue.active:
                actions.append(9)
                continue
            if blue.height_level > 0:
                actions.append(10)
                continue
            goal = env.fmap.blue_base if blue.carrying_flag else env.fmap.red_flag
            danger = set(reds)
            for r in reds:
                danger.update(neighbors4(r))
            danger.discard(goal)
            nxt = bfs_next(env, blue.pos, goal, danger) or bfs_next(env, blue.pos, goal, set(reds))
            if nxt is None:
                actions.append(int(self.rng.choice(np.flatnonzero(masks[i]).tolist() or [9])))
                continue
            if blue.yaw % 2 == 1:  # diagonal heading: rotate to a cardinal one
                actions.append(4)
                continue
            act = next((a for a in (0, 1, 2, 3) if _target(blue, a) == nxt), 9)
            actions.append(act)
        return actions


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--policy", choices=["random", "oracle"], required=True)
    p.add_argument("--stage", default="s0_static", choices=list(STAGES))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--episodes", type=int, default=100)
    p.add_argument("--fixed-map-seed", type=int, default=None)
    p.add_argument("--results-root", default="results_v2")
    args = p.parse_args()

    rng = random.Random(args.seed)
    env = make_env(args.stage, render=False)
    policy = RandomPolicy(rng) if args.policy == "random" else OraclePolicy(rng)
    run_dir = make_run_dir(args.results_root, args.stage, args.policy, args.seed, args.fixed_map_seed)
    meta = run_metadata(argparse.Namespace(**{**vars(args), "obs": "none"}))
    dump_json(run_dir / "config.json", meta)
    log = CsvLog(run_dir / "final_eval.csv", EVAL_FIELDS)
    mode = "stochastic" if args.policy == "random" else "greedy"
    res = evaluate(env, None, policy, args.episodes, args.fixed_map_seed, 0, mode)
    log.write(res)
    log.close()
    (run_dir / "DONE").write_text("ok\n")
    print(fmt(res), flush=True)
    print(f"saved {run_dir / 'final_eval.csv'}", flush=True)


if __name__ == "__main__":
    main()
