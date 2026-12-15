"""Hand-written rule on the agent's own path-length input (--priv-reds 5 --priv-nav).

    python -m experiments.nav_rule --results-root results_v2

It reads only the observation vector and the action mask: wait while respawning,
climb down, turn to a cardinal heading, otherwise take the legal move with the
shortest opponent-avoiding path (shortest plain path if there is none; lowest
action index on ties). Shows whether the input is sufficient to play 5v5.
"""

from __future__ import annotations

import argparse
from types import SimpleNamespace

import torch  # noqa: F401  (on Windows torch must load before panda3d / cv2)
import numpy as np

from .common import EVAL_FIELDS, CsvLog, dump_json, make_env, make_run_dir, run_metadata
from .evaluation import Policy, evaluate, fmt
from .obs import make_adapter


class NavRule(Policy):
    def __init__(self, nav_dim: int):
        self.nav_dim = nav_dim

    def reset(self, n_agents: int) -> None:
        pass

    def act(self, obs, masks, env):
        out = []
        for o, m in zip(obs, masks):
            nav = o[-self.nav_dim:]
            if o[4] < 0.5:
                out.append(9)
            elif o[5] > 0:
                out.append(10)
            elif int(np.argmax(o[6:14])) % 2 == 1:
                out.append(4)
            else:
                legal = [a for a in range(4) if m[a]]
                for dist in (nav[:4], nav[4:8]):
                    moves = [a for a in legal if dist[a] < 0.999]
                    if moves:
                        out.append(min(moves, key=lambda a: dist[a]))
                        break
                else:
                    out.append(9)
        return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--stage", default="s3_full5v5")
    p.add_argument("--episodes", type=int, default=100)
    p.add_argument("--results-root", default="results_v2")
    args = p.parse_args()
    adapter = make_adapter(SimpleNamespace(obs="privileged", priv_reds=5, priv_view=2, priv_nav=True))
    env = make_env(args.stage, render=False)
    run_dir = make_run_dir(args.results_root, args.stage, "nav_rule", 0, None)
    dump_json(run_dir / "config.json", run_metadata(argparse.Namespace(**vars(args), obs="privileged", seed=0)))
    res = evaluate(env, adapter, NavRule(adapter.NAV_DIM), args.episodes, None, 0, "greedy")
    log = CsvLog(run_dir / "final_eval.csv", EVAL_FIELDS)
    log.write(res)
    log.close()
    (run_dir / "DONE").write_text("ok\n")
    print(fmt(res))


if __name__ == "__main__":
    main()
