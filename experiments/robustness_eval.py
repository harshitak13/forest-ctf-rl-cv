"""Zero-shot robustness of trained PPO policies to appearance shifts.

    python -m experiments.robustness_eval --run-dir results_v2/s0_static/ppo_graph_blob/seed0

Rebuilds the exact adapter and network from the run's config.json and
checkpoints/last.pt, then evaluates on the same 100 held-out maps as
final_eval.csv under each condition in experiments/perturb.py, in both
"stochastic" and "greedy" mode. Nothing is retrained.

Output: <run-dir>/robustness.csv  (one row per condition x mode)
        <run-dir>/ROBUST_DONE     (written when every condition is finished)

Resumable: conditions already present in robustness.csv are skipped, so a
server reboot only loses the condition that was running.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import torch

from .common import EVAL_FIELDS, CsvLog, get_device, make_env, set_seed
from .evaluation import evaluate, fmt
from .obs import make_adapter
from .perturb import CONDITIONS, Perturbation, PerturbedAdapter
from .train_ppo import RecurrentAC, RecurrentPolicy

FIELDS = ["condition"] + EVAL_FIELDS


def load_policy(run_dir: Path, device):
    cfg = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    args = argparse.Namespace(**cfg["args"])
    if args.obs == "privileged":
        raise SystemExit("privileged runs have no image input; nothing to perturb")
    adapter = make_adapter(args)
    net = RecurrentAC(adapter.build_encoder(args.state_dim), args.state_dim).to(device)
    state = torch.load(run_dir / "checkpoints" / "last.pt", map_location="cpu")
    net.load_state_dict(state.get("model", state), strict=True)
    net.eval()
    return args, adapter, net, int(state.get("step", 0))


def done_conditions(path: Path, modes) -> set:
    if not path.exists():
        return set()
    with path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    have = {}
    for r in rows:
        have.setdefault(r["condition"], set()).add(r["eval_mode"])
    return {c for c, m in have.items() if set(modes) <= m}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--run-dir", required=True)
    p.add_argument("--conditions", default=",".join(CONDITIONS),
                   help="comma-separated subset of: " + ",".join(CONDITIONS))
    p.add_argument("--episodes", type=int, default=100)
    p.add_argument("--modes", default="stochastic,greedy")
    p.add_argument("--seed", type=int, default=0, help="torch/numpy seed for action sampling")
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--device", default="cpu")
    args = p.parse_args()

    torch.set_num_threads(args.threads)
    run_dir = Path(args.run_dir)
    if not (run_dir / "DONE").exists():
        raise SystemExit(f"{run_dir} has no DONE file (training not finished)")
    device = get_device(args.device)
    run_args, base_adapter, net, step = load_policy(run_dir, device)
    env = make_env(run_args.stage, render=True)
    modes = [m for m in args.modes.split(",") if m]
    conds = [c for c in args.conditions.split(",") if c]
    out = run_dir / "robustness.csv"
    finished = done_conditions(out, modes)
    log = CsvLog(out, FIELDS)
    print(f"[robustness] {run_dir}  step={step}  todo={[c for c in conds if c not in finished]}", flush=True)

    for cond in conds:
        if cond in finished:
            print(f"skip {cond} (already in robustness.csv)", flush=True)
            continue
        for mode in modes:
            set_seed(args.seed)
            adapter = PerturbedAdapter(base_adapter, Perturbation(cond, seed=args.seed))
            policy = RecurrentPolicy(net, adapter, device, greedy=(mode == "greedy"))
            res = evaluate(env, adapter, policy, args.episodes, None, step, mode)
            res["condition"] = cond
            log.write(res)
            print(f"{cond:8s} {fmt(res)}", flush=True)
    log.close()
    if done_conditions(out, modes) >= set(conds) and set(conds) == set(CONDITIONS):
        (run_dir / "ROBUST_DONE").write_text("ok\n")
    print(f"done -> {out}", flush=True)


if __name__ == "__main__":
    main()
