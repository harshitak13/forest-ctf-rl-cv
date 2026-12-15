"""Shared plumbing: curriculum stages, env factory, seeds, run dirs, logging."""

from __future__ import annotations

import csv
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import numpy as np

# ---------------------------------------------------------------------------
# Curriculum stages (Step 5). s0 is identical to the old SIMPLE_MODE settings,
# so s0 results are directly comparable with the earlier runs.
# ---------------------------------------------------------------------------
STAGES: Dict[str, Dict[str, Any]] = {
    "s0_static": dict(team_size=1, climbing=False, foliage=False, base_distance_scale=0.30,
                      red_chase_strength=0.0, distance_reward_scale=0.08),
    "s1_chase": dict(team_size=1, climbing=False, foliage=False, base_distance_scale=0.50,
                     red_chase_strength=0.5, distance_reward_scale=0.05),
    "s2_conceal": dict(team_size=1, climbing=True, foliage=True, base_distance_scale=0.75,
                       red_chase_strength=1.0, distance_reward_scale=0.03),
    "s3_full5v5": dict(team_size=5, climbing=True, foliage=True, base_distance_scale=1.0,
                       red_chase_strength=1.0, distance_reward_scale=0.02),
    # Diagnostic (paper Sec. "Why does 5v5 fail?"): S3 map/rules with one agent
    # per team. Separates "bigger, harder map" from "five agents per team".
    "s3_full1v1": dict(team_size=1, climbing=True, foliage=True, base_distance_scale=1.0,
                       red_chase_strength=1.0, distance_reward_scale=0.02),
    # Phase 4 diagnostics: which side of 5v5 causes the failure? 1v5 = one blue
    # learner against the full red team (2 attackers, 2 flag defenders, roamer);
    # 5v1 = five blue learners against one red attacker.
    "s3_1v5": dict(team_size=1, red_team_size=5, climbing=True, foliage=True, base_distance_scale=1.0,
                   red_chase_strength=1.0, distance_reward_scale=0.02),
    "s3_5v1": dict(team_size=5, red_team_size=1, climbing=True, foliage=True, base_distance_scale=1.0,
                   red_chase_strength=1.0, distance_reward_scale=0.02),
    # Phase 5 opponent curriculum: the S3 5v5 game, but each red agent only acts
    # on a fraction of the steps (otherwise stands still); 1.0 = s3_full5v5.
    **{f"s3_5v5_chase{int(c * 100)}": dict(team_size=5, climbing=True, foliage=True, base_distance_scale=1.0,
                                           red_chase_strength=c, distance_reward_scale=0.02)
       for c in (0.25, 0.5, 0.75)},
}
MAX_STEPS = 500

# Held-out evaluation maps: identical for every method and never used in
# training (training seeds are run_seed * 1_000_000 + episode < 10**8).
EVAL_SEED_BASE = 900_000_000


def eval_seeds(n: int, fixed_map_seed: Optional[int] = None) -> List[int]:
    if fixed_map_seed is not None:
        return [int(fixed_map_seed)] * n
    return [EVAL_SEED_BASE + i for i in range(n)]


def train_seed(run_seed: int, episode: int, fixed_map_seed: Optional[int] = None) -> int:
    if fixed_map_seed is not None:
        return int(fixed_map_seed)
    return int(run_seed) * 1_000_000 + int(episode)


class NullRenderer:
    """Stand-in renderer for state-only runs (privileged / random / oracle)."""

    def __init__(self, team_size: int):
        self.team_size = team_size

    def build_static_scene(self, fmap) -> None:  # noqa: D401
        return None

    def close(self) -> None:
        return None


def make_env(stage: str, render: bool = True):
    from env import CTFForestEnv

    if stage not in STAGES:
        raise ValueError(f"Unknown stage {stage!r}; choose from {list(STAGES)}")
    kwargs = dict(STAGES[stage])
    env = CTFForestEnv(render_mode="rgb_array", max_steps=MAX_STEPS, **kwargs)
    if not render:
        blank = tuple(np.zeros((1, 1, 3), dtype=np.uint8) for _ in range(env.team_size))
        env.renderer = NullRenderer(env.team_size)
        env.render = lambda: blank  # instance attribute shadows the method
    return env


# ---------------------------------------------------------------------------
# Seeding / device
# ---------------------------------------------------------------------------
def set_seed(seed: int) -> None:
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device(name: str):
    import torch

    if name == "auto":
        if torch.cuda.is_available():
            try:  # old K80 stacks: fail over to CPU instead of crashing mid-run
                torch.zeros(1, device="cuda").add_(1)
                torch.cuda.synchronize()
                torch.backends.cudnn.enabled = False
                return torch.device("cuda")
            except Exception as exc:  # pragma: no cover
                print(f"CUDA unusable ({exc}); falling back to CPU", flush=True)
        return torch.device("cpu")
    dev = torch.device(name)
    if dev.type == "cuda":
        torch.backends.cudnn.enabled = False
    return dev


# ---------------------------------------------------------------------------
# Run directories and CSV logging
# ---------------------------------------------------------------------------
def method_label(algo: str, obs: str, variant: str = "") -> str:
    return f"{algo}_{obs}" + (f"_{variant}" if variant else "")


def make_run_dir(root: str, stage: str, label: str, seed: int, fixed_map_seed: Optional[int]) -> Path:
    stage_name = stage + (f"_fixedmap{fixed_map_seed}" if fixed_map_seed is not None else "")
    run_dir = Path(root) / stage_name / label / f"seed{seed}"
    (run_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
    return run_dir


def dump_json(path: Path, payload: Dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")


def git_hash() -> str:
    try:
        import subprocess

        here = Path(__file__).resolve().parent.parent
        out = subprocess.run(["git", "-C", str(here), "rev-parse", "--short", "HEAD"],
                             capture_output=True, text=True, timeout=5)
        return out.stdout.strip() or "uncommitted"
    except Exception:
        return "unknown"


def run_metadata(args) -> Dict[str, Any]:
    return {
        "args": vars(args),
        "stage_env": STAGES[args.stage],
        "git": git_hash(),
        "python": sys.version.split()[0],
        "host": os.uname().nodename if hasattr(os, "uname") else os.environ.get("COMPUTERNAME", "?"),
        "started": time.strftime("%Y-%m-%d %H:%M:%S"),
    }


class CsvLog:
    """Append-only CSV writer that flushes every row (safe for nohup runs)."""

    def __init__(self, path: Path, fields: Iterable[str]):
        self.path = path
        self.fields = list(fields)
        new = not path.exists() or path.stat().st_size == 0
        self.f = path.open("a", newline="", encoding="utf-8")
        self.w = csv.DictWriter(self.f, fieldnames=self.fields, extrasaction="ignore")
        if new:
            self.w.writeheader()
            self.f.flush()

    def write(self, row: Dict[str, Any]) -> None:
        self.w.writerow(row)
        self.f.flush()

    def close(self) -> None:
        self.f.close()


TRAIN_FIELDS = ["episode", "global_step", "success", "picked_up", "team_return", "length",
                "blue_tags_taken", "outcome", "explore", "perception_ms", "wall_s"]
EVAL_FIELDS = ["global_step", "eval_mode", "episodes", "win_rate", "pickup_rate", "mean_return",
               "mean_length", "mean_steps_to_win", "turn_noop_frac", "action_hist", "perception_ms"]


def add_common_args(p) -> None:
    p.add_argument("--stage", default="s0_static", choices=list(STAGES))
    p.add_argument("--obs", required=True, choices=["privileged", "cnn", "yolo", "graph"])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--total-steps", type=int, default=300_000, help="env steps (same for every method)")
    p.add_argument("--fixed-map-seed", type=int, default=None,
                   help="train AND evaluate on one fixed map (Step 1 sanity check)")
    p.add_argument("--eval-every", type=int, default=25_000)
    p.add_argument("--eval-episodes", type=int, default=10, help="episodes per mode during training")
    p.add_argument("--final-eval-episodes", type=int, default=100)
    p.add_argument("--gamma", type=float, default=0.995)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--state-dim", type=int, default=256)
    p.add_argument("--frame-stack", type=int, default=4)
    p.add_argument("--device", default="auto")
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--results-root", default="results_v2")
    p.add_argument("--variant", default="", help="free-form label suffix, e.g. an ablation name")
    p.add_argument("--init-from", default=None, help="checkpoint to warm-start from (curriculum)")
    # Graph (Method C) options; ignored for other observation types.
    p.add_argument("--graph-detector", default="sift+blob", choices=["sift", "orb", "sift+blob", "blob"])
    p.add_argument("--graph-encoder", default="gat", choices=["gat", "deepsets"])
    p.add_argument("--graph-top-k", type=int, default=64)
    p.add_argument("--graph-knn", type=int, default=8)
    p.add_argument("--graph-features", default="all", choices=["all", "no_desc", "no_color", "geom_only"])
    # Phase 4 (PPO only): training-time image augmentation and multi-agent options.
    p.add_argument("--augment", action="store_true",
                   help="randomise colour/brightness/noise/blur of training frames (experiments/augment.py)")
    p.add_argument("--critic", default="local", choices=["local", "central"],
                   help="central = MAPPO-style critic on the global state (experiments/marl.py)")
    p.add_argument("--team-reward", action="store_true",
                   help="every blue agent receives the team-mean reward instead of its own")
    # Phase 5: how many red agents the true-state input describes. 1 = the
    # original input (nearest red only); K>1 = the K nearest reds with role and
    # flag-carrier flags (what the scripted oracle uses to plan around reds).
    p.add_argument("--priv-reds", type=int, default=1)
    # Local map window radius of the true-state input (2 = original 5x5 terrain
    # only); larger values add a second layer with the positions of red agents.
    p.add_argument("--priv-view", type=int, default=2)
    # Shortest-path features for the true-state input (experiments/obs.py).
    p.add_argument("--priv-nav", action="store_true")
    # Training-only reward term: subtract this from an agent's reward each time it
    # is tagged (the env only charges carriers; others just lose distance progress,
    # which is ~0 near their own base where red attackers wait). 0 = original.
    p.add_argument("--tag-penalty", type=float, default=0.0)
    p.add_argument("--shaping", default="env", choices=["env", "potential"],
                   help="training reward shaping: env = built-in Manhattan progress (default, all paper runs); "
                        "potential = path-length potential that also charges tags (experiments/shaping.py)")
    p.add_argument("--shaping-scale", type=float, default=0.02, help="per tile, as the env's own shaping")
