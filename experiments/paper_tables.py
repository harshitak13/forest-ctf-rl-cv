"""Generate every number in the paper from the results folder.

    python -m experiments.paper_tables --results-root results_v2 --out research_paper_draft

Writes into <out>/tables/:
    results_macros.tex   \\R{key} lookup for numbers quoted in the text
    tab_main.tex         S0 comparison (PPO + DQN, both test modes)
    tab_ablation.tex     keypoint-graph ablations on S0
    tab_curriculum.tex   S1 / S2 / S3, curriculum and from-scratch
    tab_s3diag.tex       S3 map with 1 vs 5 agents per team
    tab_robustness.tex   zero-shot appearance shifts on S0
    tab_marl.tex         Phase 4: IPPO / MAPPO on 5v5, from scratch and from the 1v1 policy
    tab_augment.tex      Phase 4: robustness with and without training-time augmentation
    tab_stats.tex        probability of improvement for the key claims
and <out>/tables/stats.md (same comparisons, human-readable).

Statistics: IQM over seeds with 95% percentile-bootstrap CIs (5000 resamples,
Agarwal et al. 2021). Probability of improvement P(X > Y) is computed over all
seed pairs (ties count 1/2) with a stratified bootstrap CI over seeds.
Tables only show methods with >= MIN_SEEDS finished seeds; anything else is
printed as "n/a" so a half-finished run can never leak into the paper.
"""

from __future__ import annotations

import argparse
import json
import csv
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .aggregate import boot_ci, collect, iqm, read_csv

MIN_SEEDS = 3
MODES_PPO = ("stochastic", "greedy")


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
class Results:
    def __init__(self, root: Path):
        self.root = root
        finals, self.curves, self.train, self.pending = collect(root)
        # (stage, label, mode) -> {seed: row}
        self.finals: Dict[Tuple[str, str, str], Dict[str, Dict[str, str]]] = {
            k: {seed: row for seed, row in v} for k, v in finals.items()}
        self.robust = self._load_robust()

    def _load_robust(self):
        out: Dict[Tuple[str, str, str], Dict[str, Dict[str, str]]] = defaultdict(dict)
        for f in sorted(self.root.glob("*/*/seed*/robustness.csv")):
            label, seed = f.parent.parent.name, f.parent.name
            for row in read_csv(f):
                out[(label, row["condition"], row["eval_mode"])][seed] = row  # last row wins
        return out

    def values(self, stage: str, label: str, mode: str, metric: str = "win_rate") -> np.ndarray:
        rows = self.finals.get((stage, label, mode), {})
        return np.array([float(r[metric]) for r in rows.values() if r.get(metric, "") not in ("", None)])

    def robust_values(self, label: str, cond: str, mode: str, metric: str = "win_rate") -> np.ndarray:
        rows = self.robust.get((label, cond, mode), {})
        return np.array([float(r[metric]) for r in rows.values() if r.get(metric, "") not in ("", None)])


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------
def prob_improvement(x: np.ndarray, y: np.ndarray) -> float:
    gt = (x[:, None] > y[None, :]).mean()
    eq = (x[:, None] == y[None, :]).mean()
    return float(gt + 0.5 * eq)


def prob_improvement_ci(x, y, reps: int = 5000, seed: int = 0) -> Tuple[float, float, float]:
    x, y = np.asarray(x, float), np.asarray(y, float)
    rng = np.random.default_rng(seed)
    stats = [prob_improvement(x[rng.integers(0, len(x), len(x))], y[rng.integers(0, len(y), len(y))])
             for _ in range(reps)]
    return prob_improvement(x, y), float(np.percentile(stats, 2.5)), float(np.percentile(stats, 97.5))


def iqm_diff_ci(x, y, reps: int = 5000, seed: int = 0) -> Tuple[float, float, float]:
    x, y = np.asarray(x, float), np.asarray(y, float)
    rng = np.random.default_rng(seed)
    stats = [iqm(x[rng.integers(0, len(x), len(x))]) - iqm(y[rng.integers(0, len(y), len(y))])
             for _ in range(reps)]
    return iqm(x) - iqm(y), float(np.percentile(stats, 2.5)), float(np.percentile(stats, 97.5))


# ---------------------------------------------------------------------------
# Formatting
# ---------------------------------------------------------------------------
def p1(x: float) -> str:
    return f"{100 * x:.1f}"


def cell(v: np.ndarray, ci: bool = True, bold: bool = False) -> str:
    if len(v) < MIN_SEEDS:
        return "n/a"
    s = p1(iqm(v))
    if bold:
        s = f"\\textbf{{{s}}}"
    if ci:
        lo, hi = boot_ci(v)
        s += f" [{100 * lo:.0f}, {100 * hi:.0f}]"
    return s


def plain(v: np.ndarray) -> str:
    return "n/a" if len(v) < MIN_SEEDS else p1(iqm(v))


def mean_of(res: Results, stage, label, mode, metric, digits=0, scale=1.0) -> str:
    v = res.values(stage, label, mode, metric)
    if len(v) == 0:
        return "-"
    return f"{scale * float(np.mean(v)):.{digits}f}"


def frac(res: Results, stage, label, mode) -> str:
    v = res.values(stage, label, mode, "turn_noop_frac")
    return "-" if len(v) == 0 else f"{np.mean(v):.2f}".lstrip("0")


def ms(res: Results, stage, label, mode) -> str:
    v = res.values(stage, label, mode, "perception_ms")
    return "-" if len(v) == 0 or np.mean(v) < 0.05 else f"{np.mean(v):.1f}"


def nseeds(res: Results, stage, label, mode) -> int:
    return len(res.values(stage, label, mode))


# ---------------------------------------------------------------------------
# Macros: \R{stage/label/mode/metric}
# ---------------------------------------------------------------------------
def write_macros(res: Results, path: Path, extra: Dict[str, str]) -> None:
    lines = ["% Auto-generated by experiments/paper_tables.py - do not edit by hand.",
             "\\makeatletter",
             "\\providecommand{\\R}[1]{\\@ifundefined{r@#1}{\\textbf{??}}{\\@nameuse{r@#1}}}"]

    def put(key: str, val: str) -> None:
        lines.append(f"\\@namedef{{r@{key}}}{{{val}}}")

    for (stage, label, mode), rows in sorted(res.finals.items()):
        for metric, short in (("win_rate", "win"), ("pickup_rate", "pick")):
            v = res.values(stage, label, mode, metric)
            if len(v) == 0:
                continue
            put(f"{stage}/{label}/{mode}/{short}", p1(iqm(v)))
            lo, hi = boot_ci(v)
            if not np.isnan(lo):
                put(f"{stage}/{label}/{mode}/{short}ci", f"[{100 * lo:.0f}, {100 * hi:.0f}]")
        put(f"{stage}/{label}/{mode}/n", str(len(rows)))
        put(f"{stage}/{label}/{mode}/tn", frac(res, stage, label, mode))
        put(f"{stage}/{label}/{mode}/ms", ms(res, stage, label, mode))
        put(f"{stage}/{label}/{mode}/steps", mean_of(res, stage, label, mode, "mean_steps_to_win"))
    for (label, cond, mode), rows in sorted(res.robust.items()):
        v = res.robust_values(label, cond, mode)
        put(f"robust/{label}/{cond}/{mode}/win", p1(iqm(v)))
        put(f"robust/{label}/{cond}/{mode}/n", str(len(v)))
    for k, v in extra.items():
        put(k, v)
    lines.append("\\makeatother")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------
def tab_main(res: Results) -> str:
    S = "s0_static"
    rows = [
        "\\begin{tabular}{llcccc}", "\\toprule",
        "Method (seeds) & Test & Win \\% & Pickup \\% & T/N & ms \\\\", "\\midrule",
        f"Random ({nseeds(res, S, 'random', 'stochastic')}) & stoch. & {cell(res.values(S, 'random', 'stochastic'))} & "
        f"{plain(res.values(S, 'random', 'stochastic', 'pickup_rate'))} & {frac(res, S, 'random', 'stochastic')} & - \\\\",
        f"BFS oracle (1) & greedy & {p1(res.values(S, 'oracle', 'greedy').mean())} & "
        f"{p1(res.values(S, 'oracle', 'greedy', 'pickup_rate').mean())} & {frac(res, S, 'oracle', 'greedy')} & - \\\\",
        "\\midrule",
    ]
    best_greedy = max((iqm(res.values(S, f"ppo_{o}", "greedy")) for o in ("cnn", "yolo", "graph")
                       if len(res.values(S, f"ppo_{o}", "greedy"))), default=None)
    for obs, name in (("privileged", "PPO privileged state"), ("cnn", "PPO pixel CNN"),
                      ("yolo", "PPO detection"), ("graph", "PPO keypoint graph")):
        lab = f"ppo_{obs}"
        n = nseeds(res, S, lab, "greedy")
        for i, (mode, short) in enumerate((("greedy", "greedy"), ("stochastic", "stoch."))):
            v = res.values(S, lab, mode)
            bold = obs != "privileged" and mode == "greedy" and len(v) and iqm(v) == best_greedy
            head = f"\\multirow{{2}}{{*}}{{{name} ({n})}}" if i == 0 else ""
            rows.append(f"{head} & {short} & {cell(v, bold=bold)} & {plain(res.values(S, lab, mode, 'pickup_rate'))} & "
                        f"{frac(res, S, lab, mode)} & {ms(res, S, lab, mode)} \\\\")
    rows.append("\\midrule")
    for obs, name in (("privileged", "DQN privileged state"), ("cnn", "DQN pixel CNN"), ("yolo", "DQN detection")):
        lab = f"dqn_{obs}"
        n = nseeds(res, S, lab, "greedy")
        for i, (mode, short) in enumerate((("greedy", "$\\epsilon{=}0$"), ("eps0.05", "$\\epsilon{=}.05$"))):
            head = f"\\multirow{{2}}{{*}}{{{name} ({n})}}" if i == 0 else ""
            rows.append(f"{head} & {short} & {cell(res.values(S, lab, mode))} & "
                        f"{plain(res.values(S, lab, mode, 'pickup_rate'))} & {frac(res, S, lab, mode)} & "
                        f"{ms(res, S, lab, mode)} \\\\")
    rows += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(rows)


ABLATIONS = [
    ("ppo_graph", "Full (SIFT+blob, GAT, $K{=}64$, $k{=}8$)"),
    ("ppo_graph_sift", "SIFT only (no blobs)"),
    ("ppo_graph_blob", "Blobs only (no SIFT)"),
    ("ppo_graph_deepsets", "DeepSets (no edges)"),
    ("ppo_graph_nodesc", "No SIFT descriptor"),
    ("ppo_graph_nocolor", "No colour features"),
    ("ppo_graph_k32", "$K{=}32$ nodes"),
    ("ppo_graph_knn4", "$k{=}4$ neighbours"),
    ("ppo_graph_knn16", "$k{=}16$ neighbours"),
]


def tab_ablation(res: Results) -> str:
    S = "s0_static"
    rows = ["\\begin{tabular}{lccccc}", "\\toprule",
            "Variant & Seeds & Greedy win \\% & Stoch.\\ win \\% & Steps & ms \\\\", "\\midrule"]
    vals = {lab: res.values(S, lab, "greedy") for lab, _ in ABLATIONS}
    best = max((iqm(v) for v in vals.values() if len(v) >= MIN_SEEDS), default=None)
    for lab, name in ABLATIONS:
        v = vals[lab]
        rows.append(f"{name} & {len(v)} & {cell(v, bold=len(v) >= MIN_SEEDS and iqm(v) == best)} & "
                    f"{plain(res.values(S, lab, 'stochastic'))} & {mean_of(res, S, lab, 'greedy', 'mean_steps_to_win')} & "
                    f"{ms(res, S, lab, 'greedy')} \\\\")
        if lab == "ppo_graph":
            rows.append("\\midrule")
    rows += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(rows)


CUR_STAGES = ("s1_chase", "s2_conceal", "s3_full5v5")


def cur_cell(res: Results, stage: str, lab: str, bold: bool = False) -> str:
    st = res.values(stage, lab, "stochastic")
    if len(st) < MIN_SEEDS:
        return "n/a"
    gr = res.values(stage, lab, "greedy")
    pk = res.values(stage, lab, "stochastic", "pickup_rate")
    s = p1(iqm(st))
    if bold:
        s = f"\\textbf{{{s}}}"
    return f"{s} / {plain(gr)} ({plain(pk)})"


def tab_curriculum(res: Results) -> str:
    rows = ["\\begin{tabular}{lcccc}", "\\toprule",
            "Method & Seeds & S1 chase & S2 conceal & S3 full 5v5 \\\\", "\\midrule"]
    rnd = " & ".join(f"{plain(res.values(s, 'random', 'stochastic'))} ({plain(res.values(s, 'random', 'stochastic', 'pickup_rate'))})"
                     for s in CUR_STAGES)
    rows.append(f"Random & 5 & {rnd} \\\\")
    orc = " & ".join(p1(res.values(s, "oracle", "greedy").mean()) if len(res.values(s, "oracle", "greedy")) else "-"
                     for s in CUR_STAGES)
    rows.append(f"BFS oracle & 1 & {orc} \\\\")
    rows.append("\\midrule")
    entries = [("ppo_privileged_cur", "Privileged state, curriculum"), ("ppo_privileged_scratch", "Privileged state, from scratch"),
               ("ppo_cnn_cur", "Pixel CNN"), ("ppo_yolo_cur", "Detection"),
               ("ppo_graph_cur", "Keypoint graph"), ("ppo_graph_blob_cur", "Blob-only graph")]
    for lab, name in entries:
        seeds = sorted({nseeds(res, s, lab, "stochastic") for s in CUR_STAGES if nseeds(res, s, lab, "stochastic") >= MIN_SEEDS})
        seed_txt = "/".join(str(x) for x in seeds) if seeds else "-"
        cells = []
        for s in CUR_STAGES:
            vis = [l for l, _ in entries[2:]]
            best = max((iqm(res.values(s, l, "stochastic")) for l in vis
                        if len(res.values(s, l, "stochastic")) >= MIN_SEEDS), default=None)
            v = res.values(s, lab, "stochastic")
            cells.append(cur_cell(res, s, lab, bold=lab in vis and len(v) >= MIN_SEEDS and iqm(v) == best and best > 0))
        rows.append(f"{name} & {seed_txt} & " + " & ".join(cells) + " \\\\")
        if lab == "ppo_privileged_scratch":
            rows.append("\\midrule")
    rows += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(rows)


def tab_s3diag(res: Results) -> str:
    cols = [("s3_full1v1", "S3 map, 1v1"), ("s3_1v5", "S3 map, 1v5"), ("s3_5v1", "S3 map, 5v1"),
            ("s3_full5v5", "S3 map, 5v5")]
    cols = [c for c in cols if c[0] in ("s3_full1v1", "s3_full5v5") or nseeds(res, c[0], "ppo_privileged_scratch", "stochastic")
            or len(res.values(c[0], "oracle", "greedy"))]  # uneven games appear once step10 has run
    rows = ["\\begin{tabular}{l" + "c" * len(cols) + "}", "\\toprule",
            "Method & " + " & ".join(c for _, c in cols) + " \\\\", "\\midrule"]

    def orc(s):
        v = res.values(s, "oracle", "greedy")
        return "-" if not len(v) else f"{p1(v.mean())} ({p1(res.values(s, 'oracle', 'greedy', 'pickup_rate').mean())})"

    def rnd(s):
        v = res.values(s, "random", "stochastic")
        return "-" if not len(v) else f"{plain(v)} ({plain(res.values(s, 'random', 'stochastic', 'pickup_rate'))})"

    rows.append("Random & " + " & ".join(rnd(s) for s, _ in cols) + " \\\\")
    rows.append("BFS oracle & " + " & ".join(orc(s) for s, _ in cols) + " \\\\")
    for lab, name in (("ppo_privileged_cur", "Privileged state, curriculum"),
                      ("ppo_privileged_scratch", "Privileged state, 1.4M from scratch")):
        rows.append(f"{name} & " + " & ".join(cur_cell(res, s, lab) if nseeds(res, s, lab, "stochastic") else "-"
                                             for s, _ in cols) + " \\\\")
    rows += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(rows)


# Phase 4: multi-agent learners on full 5v5 (true-state input).
MARL_ROWS = [("IPPO, own reward (baseline)", "ppo_privileged_scratch", "ppo_privileged_from1v1"),
             ("IPPO, team reward", "ppo_privileged_ippo_team", "ppo_privileged_ippo_team_from1v1"),
             ("MAPPO (central critic, team reward)", "ppo_privileged_mappo", "ppo_privileged_mappo_from1v1")]


def tab_marl(res: Results) -> str:
    S = "s3_full5v5"
    rows = ["\\begin{tabular}{lcc}", "\\toprule",
            "Learner & From scratch & From 1v1 policy \\\\", "\\midrule"]
    orc = res.values(S, "oracle", "greedy")
    rows.append(f"BFS oracle & \\multicolumn{{2}}{{c}}{{{p1(orc.mean()) if len(orc) else '-'}}} \\\\")
    rows.append("\\midrule")
    for name, scratch, warm in MARL_ROWS:
        rows.append(f"{name} & {cur_cell(res, S, scratch)} & {cur_cell(res, S, warm)} \\\\")
    rows += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(rows)


# Phases 4-5: training-time augmentation, at 300k steps and continued to 600k.
# (input, [(label, training text)])
AUG_ROWS = [("Pixel CNN", [("ppo_cnn", "clean, 300k"), ("ppo_cnn_aug", "aug., 300k"),
                           ("ppo_cnn_long", "clean, 600k"), ("ppo_cnn_aug_long", "aug., 600k")]),
            ("Keypoint graph", [("ppo_graph", "clean, 300k"), ("ppo_graph_aug", "aug., 300k"),
                                ("ppo_graph_long", "clean, 600k"), ("ppo_graph_aug_long", "aug., 600k")]),
            ("Detection", [("ppo_yolo", "clean, 300k"), ("ppo_yolo_aug", "aug., 300k"),
                           ("ppo_yolo_long", "clean, 600k"), ("ppo_yolo_aug_long", "aug., 600k")]),
            ("Blob-only graph", [("ppo_graph_blob", "clean, 300k"), ("ppo_graph_blob_aug", "aug., 300k"),
                                 ("ppo_graph_blob_long", "clean, 600k"), ("ppo_graph_blob_aug_long", "aug., 600k")])]


def tab_augment(res: Results, mode: str) -> str:
    rows = ["\\begin{tabular}{ll" + "c" * len(CONDS) + "}", "\\toprule",
            "Input & Training (seeds) & " + " & ".join(n for _, n in CONDS) + " \\\\", "\\midrule"]
    for i, (name, variants) in enumerate(AUG_ROWS):
        variants = [v for v in variants if len(res.robust_values(v[0], "clean", mode)) >= MIN_SEEDS]
        for j, (lab, tag) in enumerate(variants):
            n = len(res.robust_values(lab, "clean", mode))
            head = f"\\multirow{{{len(variants)}}}{{*}}{{{name}}}" if j == 0 else ""
            cells = [plain(res.robust_values(lab, c, mode)) for c, _ in CONDS]
            if lab.endswith("aug_long"):
                cells = [f"\\textbf{{{c}}}" for c in cells]
            rows.append(f"{head} & {tag} ({n}) & " + " & ".join(cells) + " \\\\")
        if i < len(AUG_ROWS) - 1:
            rows.append("\\midrule")
    rows += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(rows)


# Phase 5: everything we tried to make 5v5 learnable (privileged input, PPO, 1.4M steps, 5 seeds).
# (section, row name, {stage: label})
S3_GAMES = ("s3_full1v1", "s3_1v5", "s3_full5v5")
FIVE_ROWS = [
    ("Learner (input: nearest opponent only)", [
        ("IPPO, own reward", {"s3_full1v1": "ppo_privileged_scratch", "s3_1v5": "ppo_privileged_scratch",
                              "s3_full5v5": "ppo_privileged_scratch"}),
        ("\\quad started from the 1v1 policy", {"s3_full5v5": "ppo_privileged_from1v1"}),
        ("IPPO, team reward", {"s3_full5v5": "ppo_privileged_ippo_team"}),
        ("\\quad started from the 1v1 policy", {"s3_full5v5": "ppo_privileged_ippo_team_from1v1"}),
        ("MAPPO (central critic, team reward)", {"s3_full5v5": "ppo_privileged_mappo"}),
        ("\\quad started from the 1v1 policy", {"s3_full5v5": "ppo_privileged_mappo_from1v1"}),
    ]),
    ("Input (IPPO unless stated)", [
        ("All 5 opponents with roles", {g: "ppo_privileged_reds5" for g in S3_GAMES}),
        ("\\quad with MAPPO", {"s3_full5v5": "ppo_privileged_reds5_mappo"}),
        ("\\quad with an $11{\\times}11$ window and opponent layer", {"s3_full5v5": "ppo_privileged_reds5_view5"}),
        ("\\quad with the oracle's path lengths", {g: "ppo_privileged_reds5_nav" for g in S3_GAMES}),
        ("\\quad\\quad with MAPPO", {"s3_full5v5": "ppo_privileged_reds5_nav_mappo"}),
    ]),
    ("Opponent curriculum $c{=}.25{\\to}.5{\\to}.75{\\to}1$ (all 5 opponents)", [
        ("$5{\\times}5$ window", {"s3_full5v5": "ppo_privileged_reds5_chasecur"}),
        ("$11{\\times}11$ window", {"s3_full5v5": "ppo_privileged_reds5_view5_chasecur"}),
    ]),
    ("Reward (all 5 opponents)", [
        ("Penalty $-0.25$ per tag", {"s3_1v5": "ppo_privileged_reds5_tagpen", "s3_full5v5": "ppo_privileged_reds5_tagpen"}),
        ("\\quad with the opponent curriculum", {"s3_full5v5": "ppo_privileged_reds5_tagpen_chasecur"}),
        ("Path-potential shaping, with path lengths", {"s3_full5v5": "ppo_privileged_reds5_nav_pot"}),
    ]),
    ("Imitation of the oracle (all 5 opponents, path lengths)", [
        ("DAgger, 200k steps", {"s3_full5v5": "bc_privileged_nav"}),
        ("\\quad then PPO, original shaping", {"s3_full5v5": "ppo_privileged_nav_ft_env"}),
        ("\\quad then PPO, original shaping + imitation term", {"s3_full5v5": "ppo_privileged_nav_ft_env_bc"}),
        ("\\quad then PPO, path-potential shaping", {"s3_full5v5": "ppo_privileged_nav_ft_pot"}),
        ("\\quad then PPO, path-potential shaping + imitation term", {"s3_full5v5": "ppo_privileged_nav_ft_pot_bc"}),
    ]),
]


def train_summary(root: Path, stage: str, label: str) -> Optional[Tuple[float, float, int]]:
    """(blue win fraction, tags per episode, episodes) over every finished seed's training log."""
    rows = []
    for f in sorted((root / stage / label).glob("seed*/train_metrics.csv")):
        if (f.parent / "DONE").exists():
            rows += read_csv(f)
    if not rows:
        return None
    return (sum(r["outcome"] == "blue_win" for r in rows) / len(rows),
            float(np.mean([float(r["blue_tags_taken"]) for r in rows])), len(rows))


def tab_5v5(res: Results) -> str:
    def game(stage, lab):
        v = res.values(stage, lab, "stochastic")
        if len(v) < MIN_SEEDS:
            return "-"
        return f"{plain(v)} ({plain(res.values(stage, lab, 'stochastic', 'pickup_rate'))})"

    rows = ["\\begin{tabular}{lccccc}", "\\toprule",
            "& \\multicolumn{3}{c}{Test win \\% (pickup \\%)} & \\multicolumn{2}{c}{5v5 training} \\\\",
            "\\cmidrule(lr){2-4}\\cmidrule(lr){5-6}",
            "Change & 1v1 & 1v5 & 5v5 & wins \\% & tags/ep. \\\\", "\\midrule"]

    def orc(s):
        v = res.values(s, "oracle", "greedy")
        return "-" if not len(v) else f"{p1(v.mean())} ({p1(res.values(s, 'oracle', 'greedy', 'pickup_rate').mean())})"

    rows.append("BFS oracle & " + " & ".join(orc(s) for s in S3_GAMES) + " & - & - \\\\")
    def rule(s):
        v = res.values(s, "nav_rule", "greedy")
        return "" if not len(v) else f"{p1(v.mean())} ({p1(res.values(s, 'nav_rule', 'greedy', 'pickup_rate').mean())})"

    rows.append("Shortest-safe-path rule & " + " & ".join(rule(s) for s in S3_GAMES) + " & - & - \\\\")
    rows.append("Random & " + " & ".join(game(s, "random") for s in S3_GAMES) + " & - & - \\\\")
    for section, entries in FIVE_ROWS:
        rows.append("\\midrule")
        rows.append(f"\\multicolumn{{6}}{{l}}{{\\textit{{{section}}}}} \\\\")
        for name, labs in entries:
            if not len(res.values("s3_full5v5", labs["s3_full5v5"], "stochastic")):
                continue  # not run (yet)
            cells = [game(s, labs[s]) if s in labs else "" for s in S3_GAMES]
            tr = train_summary(res.root, "s3_full5v5", labs["s3_full5v5"])
            tcells = [p1(tr[0]), f"{tr[1]:.1f}"] if tr else ["-", "-"]
            rows.append(f"{name} & " + " & ".join(cells + tcells) + " \\\\")
    rows += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(rows)


ROBUST = [("ppo_cnn", "Pixel CNN"), ("ppo_yolo", "Detection"), ("ppo_graph", "Keypoint graph"),
          ("ppo_graph_blob", "Blob-only graph"), ("ppo_graph_sift", "SIFT-only graph"),
          ("ppo_graph_deepsets", "DeepSets graph")]
CONDS = [("clean", "clean"), ("hue10", "hue $+10^\\circ$"), ("hue25", "hue $+25^\\circ$"),
         ("sat60", "sat.\\ $\\times0.6$"), ("dark60", "bright.\\ $\\times0.6$"),
         ("noise10", "noise $\\sigma{=}10$"), ("blur5", "blur $5{\\times}5$")]


def tab_robustness(res: Results, mode: str) -> str:
    rows = ["\\begin{tabular}{l" + "c" * len(CONDS) + "}", "\\toprule",
            "Method & " + " & ".join(n for _, n in CONDS) + " \\\\", "\\midrule"]
    any_data = False
    for lab, name in ROBUST:
        cells = []
        for c, _ in CONDS:
            v = res.robust_values(lab, c, mode)
            any_data = any_data or len(v) > 0
            cells.append(plain(v))
        n = len(res.robust_values(lab, "clean", mode))
        rows.append(f"{name} ({n}) & " + " & ".join(cells) + " \\\\")
    rows += ["\\bottomrule", "\\end{tabular}"]
    if not any_data:
        return "\\textit{Robustness runs pending (python -m experiments.launch --step step7).}"
    return "\n".join(rows)


# (claim, stage, mode, X label, Y label)
COMPARISONS = [
    ("Keypoint graph > CNN", "s0_static", "greedy", "ppo_graph", "ppo_cnn"),
    ("Keypoint graph > detection", "s0_static", "greedy", "ppo_graph", "ppo_yolo"),
    ("Blob-only > keypoint graph", "s0_static", "greedy", "ppo_graph_blob", "ppo_graph"),
    ("Blob-only > CNN", "s0_static", "greedy", "ppo_graph_blob", "ppo_cnn"),
    ("Keypoint graph > SIFT-only", "s0_static", "greedy", "ppo_graph", "ppo_graph_sift"),
    ("GAT > DeepSets", "s0_static", "greedy", "ppo_graph", "ppo_graph_deepsets"),
    ("PPO CNN > DQN CNN", "s0_static", "greedy", "ppo_cnn", "dqn_cnn"),
    ("Privileged state > keypoint graph", "s1_chase", "stochastic", "ppo_privileged_cur", "ppo_graph_cur"),
    ("Keypoint graph > CNN", "s1_chase", "stochastic", "ppo_graph_cur", "ppo_cnn_cur"),
    ("Detection > CNN", "s1_chase", "stochastic", "ppo_yolo_cur", "ppo_cnn_cur"),
    ("Curriculum > scratch (privileged)", "s1_chase", "stochastic", "ppo_privileged_cur", "ppo_privileged_scratch"),
    ("Curriculum > scratch (privileged)", "s2_conceal", "stochastic", "ppo_privileged_cur", "ppo_privileged_scratch"),
    # Phase 4 (rows appear once both sides have >= MIN_SEEDS finished seeds)
    ("Keypoint graph > CNN, 600k", "s0_static", "greedy", "ppo_graph_long", "ppo_cnn_long"),
    # augmentation; stage "robust:<condition>" reads robustness.csv instead of final_eval.csv
    ("Aug.\\ graph > graph (clean, 300k)", "robust:clean", "greedy", "ppo_graph_aug", "ppo_graph"),
    ("Aug.\\ graph 600k > aug.\\ graph 300k (clean)", "robust:clean", "greedy", "ppo_graph_aug_long", "ppo_graph_aug"),
    ("Aug.\\ graph > graph (hue $+10^\\circ$, 600k)", "robust:hue10", "greedy", "ppo_graph_aug_long", "ppo_graph_long"),
    ("Aug.\\ graph > graph (noise, 600k)", "robust:noise10", "greedy", "ppo_graph_aug_long", "ppo_graph_long"),
    ("Aug.\\ CNN > aug.\\ graph (sat.\\ $\\times0.6$, 600k)", "robust:sat60", "greedy", "ppo_cnn_aug_long", "ppo_graph_aug_long"),
    ("Aug.\\ detection > detection (clean, 600k)", "robust:clean", "greedy", "ppo_yolo_aug_long", "ppo_yolo_long"),
    ("Aug.\\ blob-only > blob-only (dark, 600k)", "robust:dark60", "greedy", "ppo_graph_blob_aug_long", "ppo_graph_blob_long"),
    ("Fine-tuned > imitation only (5v5)", "s3_full5v5", "stochastic", "ppo_privileged_nav_ft_pot_bc", "bc_privileged_nav"),
    ("Path-potential > original shaping, both + imitation term (5v5)", "s3_full5v5", "stochastic",
     "ppo_privileged_nav_ft_pot_bc", "ppo_privileged_nav_ft_env_bc"),
    ("Path-potential > original shaping (5v5)", "s3_full5v5", "stochastic", "ppo_privileged_nav_ft_pot", "ppo_privileged_nav_ft_env"),
    ("All opponents + path lengths > nearest only", "s3_full1v1", "stochastic", "ppo_privileged_reds5_nav", "ppo_privileged_scratch"),
]
STAGE_SHORT = {"s0_static": "S0", "s1_chase": "S1", "s2_conceal": "S2", "s3_full5v5": "S3", "s3_full1v1": "S3-1v1",
               "s3_1v5": "S3-1v5", "s3_5v1": "S3-5v1", "robust:clean": "S0", "robust:hue10": "S0 hue",
               "robust:noise10": "S0 noise", "robust:sat60": "S0 sat.", "robust:dark60": "S0 dark"}


def stats_rows(res: Results):
    out = []
    for claim, stage, mode, a, b in COMPARISONS:
        if stage.startswith("robust:"):
            cond = stage.split(":", 1)[1]
            x, y = res.robust_values(a, cond, mode), res.robust_values(b, cond, mode)
        else:
            x, y = res.values(stage, a, mode), res.values(stage, b, mode)
        if len(x) < MIN_SEEDS or len(y) < MIN_SEEDS:
            continue
        pi, plo, phi = prob_improvement_ci(x, y)
        d, dlo, dhi = iqm_diff_ci(x, y)
        out.append((claim, stage, mode, len(x), len(y), pi, plo, phi, d, dlo, dhi, a, b))
    return out


def tab_stats(rows) -> str:
    lines = ["\\begin{tabular}{llccc}", "\\toprule",
             "Comparison $X > Y$ & Stage & Seeds & $P(X{>}Y)$ & $\\Delta$ IQM (pp) \\\\", "\\midrule"]
    for claim, stage, mode, nx, ny, pi, plo, phi, d, dlo, dhi, *_ in rows:
        lines.append(f"{claim.replace(' > ', ' $>$ ')} & {STAGE_SHORT[stage]}, {mode[:5]}. & {nx}/{ny} & "
                     f"{pi:.2f} [{plo:.2f}, {phi:.2f}] & {100 * d:+.1f} [{100 * dlo:+.0f}, {100 * dhi:+.0f}] \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(lines)


def stats_md(rows) -> str:
    lines = ["# Key comparisons", "", "| Claim | Stage | Mode | Seeds | P(X>Y) [95% CI] | IQM diff pp [95% CI] |",
             "|---|---|---|---|---|---|"]
    for claim, stage, mode, nx, ny, pi, plo, phi, d, dlo, dhi, *_ in rows:
        lines.append(f"| {claim} | {stage} | {mode} | {nx}/{ny} | {pi:.2f} [{plo:.2f}, {phi:.2f}] | "
                     f"{100 * d:+.1f} [{100 * dlo:+.1f}, {100 * dhi:+.1f}] |")
    return "\n".join(lines) + "\n"


def compute_budget(root: Path) -> Dict[str, str]:
    """Wall-clock of every finished training run (2 CPU threads each)."""
    hours, runs = 0.0, 0
    for f in root.glob("*/*/seed*/train_metrics.csv"):
        if not (f.parent / "DONE").exists():
            continue
        last = None
        with f.open(newline="", encoding="utf-8") as fh:
            for last in csv.DictReader(fh):
                pass
        if last and last.get("wall_s"):
            hours += float(last["wall_s"]) / 3600.0
            runs += 1
    for f in root.glob("*/bc_*/seed*/DONE"):  # imitation runs have no train_metrics.csv
        hours += float(f.read_text().strip().split(" in ")[1].rstrip("s")) / 3600.0
        runs += 1
    return {"compute/runs": str(runs), "compute/hours": f"{hours:,.0f}", "compute/corehours": f"{2 * hours:,.0f}"}


def training_outcomes(root: Path) -> Dict[str, str]:
    """How training episodes end (all seeds pooled), for the 5v5 failure analysis."""
    out: Dict[str, str] = {}
    for stage, label in (("s3_full5v5", "ppo_privileged_scratch"), ("s3_full5v5", "ppo_privileged_cur"),
                         ("s2_conceal", "ppo_privileged_cur"), ("s1_chase", "ppo_privileged_cur"),
                         ("s3_full1v1", "ppo_privileged_scratch"), ("s3_full1v1", "ppo_privileged_cur"),
                         ("s3_1v5", "ppo_privileged_scratch"), ("s3_5v1", "ppo_privileged_scratch"),
                         *(("s3_full5v5", lab) for _, a, b in MARL_ROWS for lab in (a, b)
                           if lab != "ppo_privileged_scratch"),
                         *((stage, lab) for _, entries in FIVE_ROWS for _, labs in entries
                           for stage, lab in labs.items()),
                         *((s, "ppo_privileged_reds5_chasecur") for s in
                           ("s3_5v5_chase25", "s3_5v5_chase50", "s3_5v5_chase75"))):
        if f"train/{stage}/{label}/episodes" in out:
            continue
        rows, fifths = [], ([], [])
        for f in sorted((root / stage / label).glob("seed*/train_metrics.csv")):
            if (f.parent / "DONE").exists():
                r = read_csv(f)
                rows += r
                k = max(1, len(r) // 5)
                fifths[0].extend(r[:k])
                fifths[1].extend(r[-k:])
        if not rows:
            continue
        n = len(rows)
        key = f"train/{stage}/{label}"
        for part, sel in zip(("first", "last"), fifths):  # first / last fifth of each run's episodes
            out[f"{key}/{part}/blue_win"] = p1(sum(r["outcome"] == "blue_win" for r in sel) / len(sel))
            out[f"{key}/{part}/tags"] = f"{np.mean([float(r['blue_tags_taken']) for r in sel]):.1f}"
        out[f"{key}/episodes"] = f"{n:,}"
        for outcome in ("blue_win", "red_win", "timeout"):
            out[f"{key}/{outcome}"] = p1(sum(r["outcome"] == outcome for r in rows) / n)
        out[f"{key}/tags"] = f"{np.mean([float(r['blue_tags_taken']) for r in rows]):.1f}"
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--results-root", default="results_v2")
    p.add_argument("--out", default="research_paper_draft")
    args = p.parse_args()
    res = Results(Path(args.results_root))
    out = Path(args.out) / "tables"
    out.mkdir(parents=True, exist_ok=True)
    srows = stats_rows(res)
    extra = compute_budget(Path(args.results_root))
    extra.update(training_outcomes(Path(args.results_root)))
    diag = Path(args.results_root) / "diag_tags.json"  # written by experiments/diag_tags.py
    if diag.exists():
        for key, d in json.loads(diag.read_text(encoding="utf-8")).items():
            extra[f"diag/{key}/tags"] = f"{d['tags_per_episode']:.1f}"
            extra[f"diag/{key}/nearspawn"] = p1(d["tags_near_spawn"])
            extra[f"diag/{key}/attnear"] = p1(d["attacker_near_spawn"])
    rew = Path(args.results_root) / "diag_reward.json"  # written by experiments/diag_reward.py
    if rew.exists():
        for label, seeds in json.loads(rew.read_text(encoding="utf-8")).items():
            for key in ("shaping", "potential", "return", "tags", "kept_per_tag"):
                extra[f"rew/{label}/{key}"] = f"{np.mean([s[key] for s in seeds]):.2f}"
    for claim, stage, mode, nx, ny, pi, plo, phi, d, dlo, dhi, a, b in srows:
        extra[f"pi/{stage}/{a}/{b}"] = f"{pi:.2f} [{plo:.2f}, {phi:.2f}]"
    write_macros(res, out / "results_macros.tex", extra)
    (out / "tab_main.tex").write_text(tab_main(res) + "\n", encoding="utf-8")
    (out / "tab_ablation.tex").write_text(tab_ablation(res) + "\n", encoding="utf-8")
    (out / "tab_curriculum.tex").write_text(tab_curriculum(res) + "\n", encoding="utf-8")
    (out / "tab_s3diag.tex").write_text(tab_s3diag(res) + "\n", encoding="utf-8")
    (out / "tab_robustness.tex").write_text(tab_robustness(res, "stochastic") + "\n", encoding="utf-8")
    (out / "tab_robustness_greedy.tex").write_text(tab_robustness(res, "greedy") + "\n", encoding="utf-8")
    (out / "tab_marl.tex").write_text(tab_marl(res) + "\n", encoding="utf-8")
    (out / "tab_5v5.tex").write_text(tab_5v5(res) + "\n", encoding="utf-8")
    (out / "tab_augment.tex").write_text(tab_augment(res, "stochastic") + "\n", encoding="utf-8")
    (out / "tab_augment_greedy.tex").write_text(tab_augment(res, "greedy") + "\n", encoding="utf-8")
    (out / "tab_stats.tex").write_text(tab_stats(srows) + "\n", encoding="utf-8")
    (out / "stats.md").write_text(stats_md(srows), encoding="utf-8")
    print(stats_md(srows))
    print(f"compute: {extra['compute/runs']} finished runs, {extra['compute/hours']} wall-clock hours")
    print(f"tables -> {out}")


if __name__ == "__main__":
    main()
