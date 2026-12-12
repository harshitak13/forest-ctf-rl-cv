"""Regenerate every paper figure from the results folder.

    python -m experiments.make_figs --results-root results_v2 --out research_paper_draft/figs
    python -m experiments.make_figs --perturb-frame --out research_paper_draft/figs   # needs Panda3D

Figures:
    s0_curves.pdf    held-out win rate during S0 training (greedy | stochastic)
    curriculum.pdf   final stochastic win rate on S1 / S2 / S3, oracle line
    transfer.pdf     S1 / S2 privileged-state learning curves, curriculum vs scratch,
                     x axis = total environment steps including earlier stages
    robustness.pdf   zero-shot appearance shifts on S0 (only if robustness.csv exist)
    perturb.png      one frame under every perturbation (--perturb-frame)
Lines are the IQM over seeds, bands the 95% bootstrap CI.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from .aggregate import boot_ci, iqm
from .paper_tables import MIN_SEEDS, Results

COL = {"privileged": "#4d4d4d", "cnn": "#1f77b4", "yolo": "#d62728", "graph": "#2ca02c",
       "graph_blob": "#9467bd", "graph_sift": "#8c564b", "graph_deepsets": "#e377c2"}
NAME = {"privileged": "Privileged state", "cnn": "Pixel CNN", "yolo": "Detection vector",
        "graph": "Keypoint graph", "graph_blob": "Blob-only graph", "graph_sift": "SIFT-only graph",
        "graph_deepsets": "DeepSets graph"}


def setup():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "font.family": "serif", "axes.spines.top": False,
                         "axes.spines.right": False, "pdf.fonttype": 42})
    return plt


def curves(res: Results, stage: str, label: str, mode: str):
    """Per-seed (steps, win) from eval.csv plus the 100-episode final_eval.csv point."""
    from .aggregate import read_csv

    runs = []
    for d in sorted((res.root / stage / label).glob("seed*")):
        pts = []
        for name in ("eval.csv", "final_eval.csv"):
            f = d / name
            if f.exists():
                pts += [(int(r["global_step"]), float(r["win_rate"])) for r in read_csv(f) if r["eval_mode"] == mode]
        if (d / "DONE").exists() and pts:
            pts.sort()
            runs.append((np.array([p[0] for p in pts]), np.array([p[1] for p in pts])))
    return runs


def band(runs, grid):
    ys = np.stack([np.interp(grid, s, w) for s, w in runs]) * 100
    mid = np.array([iqm(ys[:, j]) for j in range(len(grid))])
    ci = np.array([boot_ci(ys[:, j], reps=1000) for j in range(len(grid))]) if len(runs) > 1 else None
    return mid, ci


def fig_s0(res: Results, out: Path, plt) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.3), sharey=True)
    for ax, mode in zip(axes, ["greedy", "stochastic"]):
        for key in ["privileged", "cnn", "yolo", "graph", "graph_blob"]:
            runs = curves(res, "s0_static", f"ppo_{key}", mode)
            if not runs:
                continue
            xmax = min(r[0][-1] for r in runs)
            grid = np.linspace(min(r[0][0] for r in runs), xmax, 30)
            mid, ci = band(runs, grid)
            ax.plot(grid / 1000, mid, color=COL[key], lw=1.4, label=f"{NAME[key]} (n={len(runs)})")
            if ci is not None:
                ax.fill_between(grid / 1000, ci[:, 0], ci[:, 1], color=COL[key], alpha=0.12, lw=0)
        ax.set_title(f"S0, {mode} evaluation")
        ax.set_xlabel("environment steps (k)")
        ax.set_ylim(-2, 102)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("held-out win rate (%)")
    axes[1].legend(fontsize=6.5, loc="lower right", frameon=False)
    fig.tight_layout()
    fig.savefig(out / "s0_curves.pdf", bbox_inches="tight")
    plt.close(fig)


def fig_curriculum(res: Results, out: Path, plt) -> None:
    bars = [("privileged", "ppo_privileged_cur", None), ("privileged", "ppo_privileged_scratch", "////"),
            ("cnn", "ppo_cnn_cur", None), ("yolo", "ppo_yolo_cur", None),
            ("graph", "ppo_graph_cur", None), ("graph_blob", "ppo_graph_blob_cur", None)]
    ticks = ["Priv.", "Priv.\n(scratch)", "CNN", "Det.", "Graph", "Blob"]
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.1), sharey=True)
    for ax, stage in zip(axes, ["s1_chase", "s2_conceal", "s3_full5v5"]):
        for i, (key, lab, hatch) in enumerate(bars):
            v = res.values(stage, lab, "stochastic")
            if len(v) < MIN_SEEDS:
                ax.text(i, 2, "n/a", ha="center", fontsize=6)
                continue
            m = 100 * iqm(v)
            lo, hi = boot_ci(v)
            ax.bar(i, m, color=COL[key], width=0.7, hatch=hatch, edgecolor="white" if hatch else None,
                   yerr=[[m - 100 * lo], [100 * hi - m]], capsize=2, error_kw={"lw": 0.7})
        o = res.values(stage, "oracle", "greedy")
        if len(o):
            ax.axhline(100 * o.mean(), color="k", ls="--", lw=0.8)
            ax.text(len(bars) - 0.55, 100 * o.mean() + 2, "BFS oracle", ha="right", fontsize=6)
        ax.set_xticks(range(len(bars)))
        ax.set_xticklabels(ticks, fontsize=6)
        ax.set_title(stage.replace("_", " "))
        ax.set_ylim(0, 100)
    axes[0].set_ylabel("win rate (%), stochastic")
    fig.tight_layout()
    fig.savefig(out / "curriculum.pdf", bbox_inches="tight")
    plt.close(fig)


def fig_transfer(res: Results, out: Path, plt) -> None:
    # Steps the privileged-state curriculum had already spent before the stage starts:
    # S0 = 150k (step1), S1 = 300k. Scratch runs got 600k (S1) / 1.1M (S2).
    offset = {"s1_chase": 150_000, "s2_conceal": 450_000}
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.2))
    for ax, stage in zip(axes, ["s1_chase", "s2_conceal"]):
        for lab, name, off, ls in (("ppo_privileged_cur", "curriculum (S0$\\to$...)", offset[stage], "-"),
                                   ("ppo_privileged_scratch", "from scratch", 0, "--")):
            runs = curves(res, stage, lab, "stochastic")
            if not runs:
                continue
            runs = [(s + off, w) for s, w in runs]
            grid = np.linspace(max(r[0][0] for r in runs), min(r[0][-1] for r in runs), 30)
            mid, ci = band(runs, grid)
            ax.plot(grid / 1000, mid, color=COL["privileged"], ls=ls, lw=1.4, label=f"{name} (n={len(runs)})")
            if ci is not None:
                ax.fill_between(grid / 1000, ci[:, 0], ci[:, 1], color=COL["privileged"], alpha=0.10, lw=0)
        o = res.values(stage, "oracle", "greedy")
        if len(o):
            ax.axhline(100 * o.mean(), color="k", ls=":", lw=0.8)
        ax.set_title(f"{stage.replace('_', ' ')}, privileged state, stochastic")
        ax.set_xlabel("total environment steps incl. earlier stages (k)")
        ax.set_ylim(-2, 102)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("held-out win rate (%)")
    axes[0].legend(fontsize=6.5, loc="lower right", frameon=False)
    fig.tight_layout()
    fig.savefig(out / "transfer.pdf", bbox_inches="tight")
    plt.close(fig)


def fig_robustness(res: Results, out: Path, plt) -> bool:
    from .paper_tables import CONDS, ROBUST

    if not res.robust:
        print("no robustness.csv found - skipping robustness.pdf")
        return False
    fig, axes = plt.subplots(2, 1, figsize=(7.0, 3.6), sharex=True)
    width = 0.8 / len(ROBUST)
    for ax, mode in zip(axes, ["stochastic", "greedy"]):
        for i, (lab, name) in enumerate(ROBUST):
            key = lab[len("ppo_"):]
            ms, los, his = [], [], []
            for c, _ in CONDS:
                v = res.robust_values(lab, c, mode)
                if len(v) == 0:
                    ms.append(np.nan); los.append(0); his.append(0)
                    continue
                m = 100 * iqm(v)
                lo, hi = boot_ci(v) if len(v) > 1 else (iqm(v), iqm(v))
                ms.append(m); los.append(m - 100 * lo); his.append(100 * hi - m)
            x = np.arange(len(CONDS)) + (i - (len(ROBUST) - 1) / 2) * width
            ax.bar(x, ms, width=width, color=COL[key], label=name, yerr=[los, his], capsize=1.2,
                   error_kw={"lw": 0.5})
        ax.set_ylabel(f"win % ({mode})")
        ax.set_ylim(0, 105)
        ax.grid(axis="y", alpha=0.3)
    axes[1].set_xticks(range(len(CONDS)))
    axes[1].set_xticklabels([n.replace("\\ ", " ").replace("$", "").replace("\\times", "x").replace("^\\circ", "°")
                             .replace("{=}", "=").replace("{\\times}", "x").replace("\\sigma", "σ") for _, n in CONDS],
                            fontsize=7)
    axes[0].legend(fontsize=6, ncol=3, loc="lower left", frameon=False)
    fig.tight_layout()
    fig.savefig(out / "robustness.pdf", bbox_inches="tight")
    plt.close(fig)
    return True


def fig_perturb_frame(out: Path, plt) -> None:
    from .common import make_env
    from .perturb import CONDITIONS, Perturbation

    env = make_env("s0_static", render=True)
    raw, _ = env.reset(seed=900_000_003)
    for _ in range(3):
        raw, *_ = env.step([0])
    frame = raw[0]
    fig, axes = plt.subplots(1, len(CONDITIONS), figsize=(7.0, 1.25))
    for ax, name in zip(axes, CONDITIONS):
        p = Perturbation(name)
        p.new_episode()
        ax.imshow(p(frame), interpolation="nearest")
        ax.set_title(name, fontsize=7)
        ax.axis("off")
    fig.tight_layout(pad=0.2)
    fig.savefig(out / "perturb.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--results-root", default="results_v2")
    p.add_argument("--out", default="research_paper_draft/figs")
    p.add_argument("--perturb-frame", action="store_true", help="also render perturb.png (needs Panda3D)")
    args = p.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    plt = setup()
    if args.perturb_frame:
        fig_perturb_frame(out, plt)
    res = Results(Path(args.results_root))
    fig_s0(res, out, plt)
    fig_curriculum(res, out, plt)
    fig_transfer(res, out, plt)
    fig_robustness(res, out, plt)
    print(f"figures -> {out}")


if __name__ == "__main__":
    main()
