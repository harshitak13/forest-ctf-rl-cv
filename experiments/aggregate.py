"""Aggregate all runs into paper tables + sample-efficiency curves (Step 4).

    python -m experiments.aggregate --results-root results_v2

Writes  <root>/summary.md, <root>/summary.csv, <root>/plots/*.png

Statistics follow Agarwal et al. 2021 ("rliable"): interquartile mean (IQM,
scipy-style 25% trimmed mean) across seeds, with 95% percentile-bootstrap CIs
over seeds. Mean +- std is reported alongside.
"""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

METRICS = ["win_rate", "pickup_rate", "mean_return", "mean_steps_to_win", "turn_noop_frac", "perception_ms"]


def iqm(x: np.ndarray) -> float:
    x = np.sort(np.asarray(x, dtype=float))
    cut = int(0.25 * len(x))
    core = x[cut: len(x) - cut] if len(x) - 2 * cut > 0 else x
    return float(core.mean())


def boot_ci(x: np.ndarray, fn=iqm, reps: int = 5000, seed: int = 0) -> Tuple[float, float]:
    x = np.asarray(x, dtype=float)
    if len(x) < 2:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    stats = [fn(x[rng.integers(0, len(x), len(x))]) for _ in range(reps)]
    return float(np.percentile(stats, 2.5)), float(np.percentile(stats, 97.5))


def read_csv(path: Path) -> List[Dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def collect(root: Path):
    finals = defaultdict(list)   # (stage, label, mode) -> [(seed, row)]
    curves = defaultdict(list)   # (stage, label, mode) -> [(steps, wins)]
    train = defaultdict(list)    # (stage, label) -> [(steps, success)]
    pending = []
    for seed_dir in sorted(root.glob("*/*/seed*")):
        stage, label, seed = seed_dir.parent.parent.name, seed_dir.parent.name, seed_dir.name
        fe = seed_dir / "final_eval.csv"
        if fe.exists():
            for row in read_csv(fe):
                finals[(stage, label, row["eval_mode"])].append((seed, row))
        else:
            pending.append(str(seed_dir))
        ev = seed_dir / "eval.csv"
        if ev.exists():
            by_mode = defaultdict(list)
            for row in read_csv(ev):
                by_mode[row["eval_mode"]].append((int(row["global_step"]), float(row["win_rate"])))
            for mode, pts in by_mode.items():
                pts.sort()
                curves[(stage, label, mode)].append((np.array([p[0] for p in pts]), np.array([p[1] for p in pts])))
        tm = seed_dir / "train_metrics.csv"
        if tm.exists():
            rows = read_csv(tm)
            if rows:
                train[(stage, label)].append((np.array([int(r["global_step"]) for r in rows]),
                                              np.array([float(r["success"]) for r in rows])))
    return finals, curves, train, pending


def summarize(finals) -> List[Dict[str, object]]:
    out = []
    for (stage, label, mode), runs in sorted(finals.items()):
        rec: Dict[str, object] = {"stage": stage, "method": label, "eval_mode": mode, "n_seeds": len(runs),
                                  "episodes_per_seed": runs[0][1].get("episodes", "")}
        for m in METRICS:
            vals = np.array([float(r[m]) for _, r in runs if r.get(m, "") not in ("", None)])
            if len(vals) == 0:
                continue
            lo, hi = boot_ci(vals)
            rec[f"{m}_iqm"] = iqm(vals)
            rec[f"{m}_lo"], rec[f"{m}_hi"] = lo, hi
            rec[f"{m}_mean"], rec[f"{m}_std"] = float(vals.mean()), float(vals.std(ddof=1)) if len(vals) > 1 else 0.0
        out.append(rec)
    return out


def pct(rec, m) -> str:
    if f"{m}_iqm" not in rec:
        return "-"
    lo, hi = rec[f"{m}_lo"], rec[f"{m}_hi"]
    ci = "" if np.isnan(lo) else f" [{100 * lo:.0f}, {100 * hi:.0f}]"
    return f"{100 * rec[f'{m}_iqm']:.1f}{ci}"


def num(rec, m, digits=1) -> str:
    return f"{rec[f'{m}_mean']:.{digits}f}" if f"{m}_mean" in rec else "-"


def write_markdown(root: Path, recs, pending) -> None:
    lines = ["# Results summary", "",
             "IQM across seeds with 95% bootstrap CI in brackets (percent). Evaluation on held-out maps, "
             "identical seeds for every method.", ""]
    for stage in sorted({r["stage"] for r in recs}):
        lines += [f"## {stage}", "",
                  "| Method | Eval mode | Seeds | Win % | Pickup % | Steps to win | Turn/no-op frac | Perception ms/frame |",
                  "|---|---|---|---|---|---|---|---|"]
        for r in [r for r in recs if r["stage"] == stage]:
            lines.append(f"| {r['method']} | {r['eval_mode']} | {r['n_seeds']} | {pct(r, 'win_rate')} | "
                         f"{pct(r, 'pickup_rate')} | {num(r, 'mean_steps_to_win', 0)} | "
                         f"{num(r, 'turn_noop_frac', 2)} | {num(r, 'perception_ms', 1)} |")
        lines.append("")
    if pending:
        lines += ["## Runs without final_eval.csv (still running or crashed)", ""] + [f"- {p}" for p in pending]
    (root / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def plot(root: Path, curves, train) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed - skipping plots")
        return
    out = root / "plots"
    out.mkdir(exist_ok=True)
    groups = defaultdict(dict)
    for (stage, label, mode), runs in curves.items():
        groups[(stage, mode)][label] = runs
    for (stage, mode), by_label in groups.items():
        fig, ax = plt.subplots(figsize=(6.5, 4))
        for label, runs in sorted(by_label.items()):
            xmax = min(r[0][-1] for r in runs)
            grid = np.linspace(0, xmax, 40)
            ys = np.stack([np.interp(grid, s, w) for s, w in runs])
            mid = np.array([iqm(ys[:, j]) for j in range(len(grid))])
            ci = np.array([boot_ci(ys[:, j], reps=500) for j in range(len(grid))])
            ax.plot(grid, 100 * mid, label=f"{label} (n={len(runs)})")
            if len(runs) > 1:
                ax.fill_between(grid, 100 * ci[:, 0], 100 * ci[:, 1], alpha=0.2)
        ax.set(xlabel="environment steps", ylabel="held-out win rate (%)", title=f"{stage} - {mode} eval", ylim=(-2, 102))
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(out / f"curve_{stage}_{mode}.png", dpi=150)
        plt.close(fig)
    by_stage = defaultdict(dict)
    for (stage, label), runs in train.items():
        by_stage[stage][label] = runs
    for stage, by_label in by_stage.items():
        fig, ax = plt.subplots(figsize=(6.5, 4))
        for label, runs in sorted(by_label.items()):
            xmax = min(r[0][-1] for r in runs)
            grid = np.linspace(0, xmax, 60)
            ys = []
            for s, w in runs:
                k = max(1, len(w) // 50)
                smooth = np.convolve(w, np.ones(k) / k, mode="same")
                ys.append(np.interp(grid, s, smooth))
            ax.plot(grid, 100 * np.mean(ys, 0), label=label)
        ax.set(xlabel="environment steps", ylabel="training-episode win rate (%)", title=f"{stage} - training (with exploration)", ylim=(-2, 102))
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(out / f"train_{stage}.png", dpi=150)
        plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--results-root", default="results_v2")
    args = p.parse_args()
    root = Path(args.results_root)
    finals, curves, train, pending = collect(root)
    recs = summarize(finals)
    if recs:
        keys = sorted({k for r in recs for k in r}, key=lambda k: (k not in ("stage", "method", "eval_mode", "n_seeds"), k))
        with (root / "summary.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(recs)
    write_markdown(root, recs, pending)
    plot(root, curves, train)
    print((root / "summary.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
