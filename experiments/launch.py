"""Queue + run the whole experiment plan with N parallel workers.

    python -m experiments.launch --step step1 --jobs 6            # run
    python -m experiments.launch --step step1 --dry-run           # just list jobs
    python -m experiments.launch --step all --jobs 6              # 1 -> 2 -> 3 -> 5

Finished runs (DONE file) are skipped, so re-launching after a crash/reboot
only re-runs what is missing. Unfinished run dirs are wiped and restarted.
Per-job logs: logs/<step>/<job>.log ; progress: printed to stdout.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import List, Optional, Tuple

ROOT = "results_v2"
SEEDS5 = [0, 1, 2, 3, 4]
SEEDS3 = [0, 1, 2]
FIXED_MAP = 12345
EVAL = ["--eval-every", "50000", "--eval-episodes", "10", "--final-eval-episodes", "100"]
VISUAL = ["cnn", "yolo", "graph"]

# A job is a list of (run_dir, argv) executed sequentially (curriculum chains).
Job = Tuple[str, List[Tuple[str, List[str]]]]


def run_dir(stage, algo, obs, seed, variant="", fixed=None) -> str:
    st = stage + (f"_fixedmap{fixed}" if fixed is not None else "")
    label = f"{algo}_{obs}" + (f"_{variant}" if variant else "")
    return f"{ROOT}/{st}/{label}/seed{seed}"


def train(algo, obs, stage, seed, steps, variant="", fixed=None, extra=(), init=None):
    argv = ["-m", f"experiments.train_{algo}", "--obs", obs, "--stage", stage, "--seed", str(seed),
            "--total-steps", str(steps), "--results-root", ROOT, *EVAL, *extra]
    if obs != "privileged" and algo == "ppo" and "--frame-stack" not in extra:
        argv += ["--frame-stack", "1"]  # LSTM is the memory; keeps graph cost manageable
    if variant:
        argv += ["--variant", variant]
    if fixed is not None:
        argv += ["--fixed-map-seed", str(fixed)]
    if init:
        argv += ["--init-from", init]
    return run_dir(stage, algo, obs, seed, variant, fixed), argv


def baseline(policy, stage, seed):
    d = f"{ROOT}/{stage}/{policy}/seed{seed}"
    return d, ["-m", "experiments.baselines_eval", "--policy", policy, "--stage", stage, "--seed", str(seed),
               "--episodes", "100", "--results-root", ROOT]


def step1() -> List[Job]:
    jobs: List[Job] = []
    for stage in ["s0_static", "s1_chase", "s2_conceal", "s3_full5v5"]:
        for s in SEEDS5:
            jobs.append((f"random_{stage}_s{s}", [baseline("random", stage, s)]))
        jobs.append((f"oracle_{stage}", [baseline("oracle", stage, 0)]))
    for algo in ["dqn", "ppo"]:
        for s in SEEDS3:
            jobs.append((f"{algo}_priv_fixedmap_s{s}", [train(algo, "privileged", "s0_static", s, 100_000, fixed=FIXED_MAP)]))
        for s in SEEDS5:
            jobs.append((f"{algo}_priv_s{s}", [train(algo, "privileged", "s0_static", s, 150_000)]))
    # vision on a single fixed map: does any perception pipeline learn at all?
    for obs in VISUAL:
        for s in SEEDS3:
            jobs.append((f"ppo_{obs}_fixedmap_s{s}", [train("ppo", obs, "s0_static", s, 150_000, fixed=FIXED_MAP)]))
    return jobs


def step2() -> List[Job]:
    """Main comparison: same algorithm, budget, seeds and eval for all methods."""
    return [(f"ppo_{obs}_s{s}", [train("ppo", obs, "s0_static", s, 300_000)]) for obs in VISUAL for s in SEEDS5]


def step2_dqn() -> List[Job]:
    """Optional: fixed DQN on vision (frame stack 4). Graph-DQN is very slow on CPU."""
    return [(f"dqn_{obs}_s{s}", [train("dqn", obs, "s0_static", s, 300_000)]) for obs in VISUAL for s in SEEDS3]


ABLATIONS = {
    "sift": ["--graph-detector", "sift"],          # no colour-blob nodes (closest to old Method C)
    "blob": ["--graph-detector", "blob"],          # colour blobs only
    "deepsets": ["--graph-encoder", "deepsets"],   # same nodes, no edges: does the graph help?
    "nodesc": ["--graph-features", "no_desc"],
    "nocolor": ["--graph-features", "no_color"],
    "k32": ["--graph-top-k", "32"],
    "knn4": ["--graph-knn", "4"],
    "knn16": ["--graph-knn", "16"],
}


def step3() -> List[Job]:
    return [(f"abl_{name}_s{s}", [train("ppo", "graph", "s0_static", s, 300_000, variant=name, extra=extra)])
            for name, extra in ABLATIONS.items() for s in SEEDS3]


CURRICULUM = [("s1_chase", 300_000), ("s2_conceal", 500_000), ("s3_full5v5", 300_000)]


def step5() -> List[Job]:
    """Curriculum chains warm-started from the s0 runs of step1/step2."""
    jobs: List[Job] = []
    for obs in ["privileged"] + VISUAL:
        for s in SEEDS5:
            prev = run_dir("s0_static", "ppo", obs, s) + "/checkpoints/last.pt"
            chain = []
            for stage, steps in CURRICULUM:
                d, argv = train("ppo", obs, stage, s, steps, variant="cur", init=prev)
                chain.append((d, argv))
                prev = d + "/checkpoints/last.pt"
            jobs.append((f"cur_{obs}_s{s}", chain))
    return jobs


# ---------------------------------------------------------------------------
# Paper-readiness experiments (Phase 3)
# ---------------------------------------------------------------------------
def step6() -> List[Job]:
    """Seeds 3-4 for the ablations the paper's claims rest on (-> 5 seeds), and
    the blob-only curriculum for those seeds (s0 -> s1 -> s2)."""
    jobs: List[Job] = []
    for s in (3, 4):
        d0, a0 = train("ppo", "graph", "s0_static", s, 300_000, variant="blob", extra=ABLATIONS["blob"])
        d1, a1 = train("ppo", "graph", "s1_chase", s, 300_000, variant="blob_cur", extra=ABLATIONS["blob"],
                       init=d0 + "/checkpoints/last.pt")
        d2, a2 = train("ppo", "graph", "s2_conceal", s, 500_000, variant="blob_cur", extra=ABLATIONS["blob"],
                       init=d1 + "/checkpoints/last.pt")
        jobs.append((f"blob_chain_s{s}", [(d0, a0), (d1, a1), (d2, a2)]))
        for name in ("sift", "deepsets", "k32"):
            jobs.append((f"abl_{name}_s{s}", [train("ppo", "graph", "s0_static", s, 300_000, variant=name,
                                                    extra=ABLATIONS[name])]))
    return jobs


ROBUST_LABELS = ["ppo_cnn", "ppo_yolo", "ppo_graph", "ppo_graph_blob", "ppo_graph_sift", "ppo_graph_deepsets"]


def step7() -> List[Job]:
    """Zero-shot robustness to appearance shifts for every finished S0 vision run.
    Re-run after step6 to include the new seeds (finished ones are skipped)."""
    jobs: List[Job] = []
    for label in ROBUST_LABELS:
        for s in range(5):
            d = run_dir("s0_static", "ppo", label[len("ppo_"):], s)
            if not (Path(d) / "DONE").exists():
                continue
            argv = ["-m", "experiments.robustness_eval", "--run-dir", d]
            jobs.append((f"robust_{label}_s{s}", [(d, argv, "ROBUST_DONE")]))
    return jobs


def step8() -> List[Job]:
    """Why does 5v5 fail? Same map and rules as S3, one agent per team."""
    st = "s3_full1v1"
    jobs: List[Job] = [(f"random_{st}_s{s}", [baseline("random", st, s)]) for s in SEEDS5]
    jobs.append((f"oracle_{st}", [baseline("oracle", st, 0)]))
    for s in SEEDS5:
        init = run_dir("s2_conceal", "ppo", "privileged", s, variant="cur") + "/checkpoints/last.pt"
        jobs.append((f"priv_cur_{st}_s{s}", [train("ppo", "privileged", st, s, 300_000, variant="cur", init=init)]))
        jobs.append((f"priv_scratch_{st}_s{s}",
                     [train("ppo", "privileged", st, s, 1_400_000, variant="scratch",
                            extra=["--eval-every", "100000"])]))
    return jobs


# ---------------------------------------------------------------------------
# Phase 4: the two experiments a main-track reviewer would ask for
# ---------------------------------------------------------------------------
# (variant label, graph options) for the augmentation study; same S0 budget as step2.
AUG_INPUTS = [("cnn", "aug", []), ("yolo", "aug", []), ("graph", "aug", []),
              ("graph", "blob_aug", ABLATIONS["blob"])]


def step9() -> List[Job]:
    """Can the object-level inputs be accurate AND robust? S0, 300k steps, training
    frames randomised (experiments/augment.py), then the same zero-shot robustness
    test as step7 on the trained policy (one job = train + robustness)."""
    jobs: List[Job] = []
    for obs, variant, extra in AUG_INPUTS:
        for s in SEEDS5:
            d, argv = train("ppo", obs, "s0_static", s, 300_000, variant=variant, extra=[*extra, "--augment"])
            rob = ["-m", "experiments.robustness_eval", "--run-dir", d]
            jobs.append((f"aug_{obs}_{variant}_s{s}", [(d, argv), (d, rob, "ROBUST_DONE")]))
    return jobs


S3_BUDGET = 1_400_000
S3_EVAL = ["--eval-every", "100000"]


def step10() -> List[Job]:
    """Which side of 5v5 breaks learning? 1v5 (one learner vs the full red team,
    incl. flag defenders) and 5v1 (five learners vs one red attacker); same map,
    rules, learner and budget as the 5v5 / 1v1 from-scratch runs."""
    jobs: List[Job] = []
    for st in ("s3_1v5", "s3_5v1"):
        jobs += [(f"random_{st}_s{s}", [baseline("random", st, s)]) for s in SEEDS5]
        jobs.append((f"oracle_{st}", [baseline("oracle", st, 0)]))
        jobs += [(f"priv_scratch_{st}_s{s}", [train("ppo", "privileged", st, s, S3_BUDGET, variant="scratch",
                                                     extra=S3_EVAL)]) for s in SEEDS5]
    return jobs


# variant -> extra flags; all on the full 5v5 game, true-state input, 5 seeds.
MARL = {
    "ippo_team": ["--team-reward"],                           # shared reward only
    "mappo": ["--critic", "central", "--team-reward"],        # + centralised critic (MAPPO)
}


def step11() -> List[Job]:
    """Does a multi-agent learner fix 5v5? Baseline = existing ppo_privileged_scratch
    (independent PPO, shared weights, own rewards). Each learner is trained (a) from
    scratch and (b) starting from the S3-1v1 policy (step8), which already wins ~60%
    of 1v1 games, so that the first 5v5 wins are reachable. Same 1.4M 5v5 steps."""
    st = "s3_full5v5"
    jobs: List[Job] = []
    for s in SEEDS5:
        init = run_dir("s3_full1v1", "ppo", "privileged", s, variant="scratch") + "/checkpoints/last.pt"
        for name, extra in MARL.items():
            jobs.append((f"{name}_{st}_s{s}", [train("ppo", "privileged", st, s, S3_BUDGET, variant=name,
                                                      extra=[*extra, *S3_EVAL])]))
            jobs.append((f"{name}_from1v1_{st}_s{s}",
                         [train("ppo", "privileged", st, s, S3_BUDGET, variant=f"{name}_from1v1",
                                extra=[*extra, *S3_EVAL], init=init)]))
        jobs.append((f"ippo_from1v1_{st}_s{s}",
                     [train("ppo", "privileged", st, s, S3_BUDGET, variant="from1v1", extra=S3_EVAL, init=init)]))
    return jobs


def step12() -> List[Job]:
    """Phase 5: the true-state input only described the NEAREST red agent, while the
    scripted oracle plans around all of them. With one red (1v1, 5v1) that is the
    full picture; with five (1v5, 5v5) it is not. Re-train with the K=5 nearest reds
    (+ role, flag carrier). 1v1 is the control (one red: nothing new to see)."""
    reds = ["--priv-reds", "5", *S3_EVAL]
    arms = [("s3_full1v1", "reds5", []), ("s3_1v5", "reds5", []), ("s3_full5v5", "reds5", []),
            ("s3_full5v5", "reds5_mappo", ["--critic", "central", "--team-reward"])]
    return [(f"{var}_{st}_s{s}", [train("ppo", "privileged", st, s, S3_BUDGET, variant=var, extra=[*reds, *extra])])
            for st, var, extra in arms for s in SEEDS5]


def step13() -> List[Job]:
    """Augmented policies are robust when sampled but weak when greedy after 300k steps
    (flatter policies loop). Continue every 300k S0 policy for another 300k steps (600k
    in total; lr is constant, so this equals longer training), augmented runs with
    --augment, clean runs without, then repeat the robustness test."""
    jobs: List[Job] = []
    for obs, aug in (("cnn", False), ("graph", False), ("cnn", True), ("graph", True)):
        for s in SEEDS5:
            init = run_dir("s0_static", "ppo", obs, s, variant="aug" if aug else "") + "/checkpoints/last.pt"
            extra = ["--augment"] if aug else []
            d, argv = train("ppo", obs, "s0_static", s, 300_000, variant="aug_long" if aug else "long",
                            extra=extra, init=init)
            rob = ["-m", "experiments.robustness_eval", "--run-dir", d]
            jobs.append((f"{'aug_' if aug else ''}long_{obs}_s{s}", [(d, argv), (d, rob, "ROBUST_DONE")]))
    return jobs


CHASE_CUR = ["s3_5v5_chase25", "s3_5v5_chase50", "s3_5v5_chase75", "s3_full5v5"]


def step14() -> List[Job]:
    """Phase 5b: in 1v5/5v5 blue is tagged ~10x per agent and game (18 respawn steps
    each), so it must evade; the true-state input only shows a 5x5 terrain patch.
    Arms (5v5, K=5 nearest reds, 1.4M steps each): opponent curriculum (reds act on
    25 -> 50 -> 75 -> 100% of steps, 350k each), wider 11x11 view with a red layer,
    and both."""
    base = ["--priv-reds", "5", *S3_EVAL]
    jobs: List[Job] = []
    for s in SEEDS5:
        for var, extra in (("reds5_chasecur", []), ("reds5_view5_chasecur", ["--priv-view", "5"])):
            chain, init = [], None
            for st in CHASE_CUR:
                d, argv = train("ppo", "privileged", st, s, S3_BUDGET // 4, variant=var,
                                extra=[*base, *extra], init=init)
                chain.append((d, argv))
                init = d + "/checkpoints/last.pt"
            jobs.append((f"{var}_s{s}", chain))
        jobs.append((f"reds5_view5_s{s}", [train("ppo", "privileged", "s3_full5v5", s, S3_BUDGET,
                                                  variant="reds5_view5", extra=[*base, "--priv-view", "5"])]))
    return jobs


def step15() -> List[Job]:
    """Phase 5c: red attackers wait 2 tiles from blue's base (4 from its spawn), and a
    tag there costs blue almost nothing, so 5v5 learners are tagged ~16x per game even
    against slow reds. Add a training-only tag penalty (0.25 per tag), with and without
    the opponent curriculum, on 5v5 and 1v5 (K=5 nearest reds, 1.4M steps)."""
    base = ["--priv-reds", "5", "--tag-penalty", "0.25", *S3_EVAL]
    jobs: List[Job] = []
    for s in SEEDS5:
        for st in ("s3_full5v5", "s3_1v5"):
            jobs.append((f"reds5_tagpen_{st}_s{s}", [train("ppo", "privileged", st, s, S3_BUDGET,
                                                              variant="reds5_tagpen", extra=base)]))
        chain, init = [], None
        for st in CHASE_CUR:
            d, argv = train("ppo", "privileged", st, s, S3_BUDGET // 4, variant="reds5_tagpen_chasecur",
                            extra=base, init=init)
            chain.append((d, argv))
            init = d + "/checkpoints/last.pt"
        jobs.append((f"reds5_tagpen_chasecur_s{s}", chain))
    return jobs


def step16() -> List[Job]:
    """Phase 5e: the scripted oracle's moves are shortest paths that avoid red agents,
    computed over the whole map; a small network cannot recompute that search from raw
    tiles. Give the true-state input the result instead (--priv-nav: for each move, the
    path length to the goal avoiding reds / ignoring reds) and train PPO from scratch:
    1v1 (control), 1v5, 5v5 (IPPO) and 5v5 (MAPPO), K=5 nearest reds, 1.4M steps."""
    base = ["--priv-reds", "5", "--priv-nav", *S3_EVAL]
    arms = [("s3_full1v1", "reds5_nav", []), ("s3_1v5", "reds5_nav", []), ("s3_full5v5", "reds5_nav", []),
            ("s3_full5v5", "reds5_nav_mappo", ["--critic", "central", "--team-reward"])]
    return [(f"{var}_{st}_s{s}", [train("ppo", "privileged", st, s, S3_BUDGET, variant=var, extra=[*base, *extra])])
            for st, var, extra in arms for s in SEEDS5]


def step17() -> List[Job]:
    """Phase 6: close the two gaps a reviewer could raise.
    (a) Detection and blob-only graph had augmentation only at 300k. Continue their clean
        and augmented S0 runs for another 300k steps exactly as step13 did for CNN/graph
        (variants long / aug_long, blob_long / blob_aug_long), then the robustness test.
    (b) The S3 stage of the vision curricula (step5) has 1 (graph) or 3 (CNN, detection)
        finished seeds. Re-run the missing S3 stages from each seed's own S2 model, so
        every vision input has 5 seeds on S3. Finished runs are skipped as usual."""
    jobs: List[Job] = []
    for obs, base, extra in (("yolo", "", []), ("graph", "blob", ABLATIONS["blob"])):
        for aug in (False, True):
            src = "_".join(x for x in (base, "aug" if aug else "") if x)
            dst = "_".join(x for x in (base, "aug_long" if aug else "long") if x)
            for s in SEEDS5:
                init = run_dir("s0_static", "ppo", obs, s, variant=src) + "/checkpoints/last.pt"
                d, argv = train("ppo", obs, "s0_static", s, 300_000, variant=dst,
                                extra=[*extra, *(["--augment"] if aug else [])], init=init)
                rob = ["-m", "experiments.robustness_eval", "--run-dir", d]
                jobs.append((f"{dst}_{obs}_s{s}", [(d, argv), (d, rob, "ROBUST_DONE")]))
    for obs in VISUAL:
        for s in SEEDS5:
            init = run_dir("s2_conceal", "ppo", obs, s, variant="cur") + "/checkpoints/last.pt"
            jobs.append((f"cur_s3_{obs}_s{s}", [train("ppo", obs, "s3_full5v5", s, 300_000, variant="cur", init=init)]))
    return jobs


def step18() -> List[Job]:
    """Phase 7: solve 5v5 instead of only explaining the failure.
    A rule that reads only the agent's own --priv-nav input (take the move with the shortest
    red-avoiding path) wins 62% of 5v5 games, so the input suffices and PPO's 0% is a learning
    problem with two parts: (1) the env's progress shaping skips respawning agents, so walking
    out of spawn into the waiting attackers and being tagged is a positive-reward loop; (2) even
    with that fixed (--shaping potential, experiments/shaping.py) PPO from scratch never wins.
    Per seed: DAgger imitation of the oracle on the nav input (200k steps), then three 300k PPO
    fine-tunes from it - potential shaping + imitation term, potential shaping only, and the
    original shaping (control). Separately: PPO from scratch with potential shaping, 1.4M."""
    base = ["--priv-reds", "5", "--priv-nav"]
    st = "s3_full5v5"
    jobs: List[Job] = []
    for s in SEEDS5:
        d_bc, a_bc = train("bc", "privileged", st, s, 200_000, variant="nav", extra=[*base, "--iters", "10"])
        chain = [(d_bc, a_bc)]
        init = d_bc + "/checkpoints/last.pt"
        for var, extra in (("nav_ft_pot_bc", ["--shaping", "potential", "--bc-coef", "0.1"]),
                           ("nav_ft_pot", ["--shaping", "potential"]),
                           ("nav_ft_env", [])):
            chain.append(train("ppo", "privileged", st, s, 300_000, variant=var, init=init,
                               extra=[*base, *extra, "--eval-every", "100000"]))
        jobs.append((f"bc_nav_{st}_s{s}", chain))
    for s in SEEDS5:
        jobs.append((f"reds5_nav_pot_{st}_s{s}", [train("ppo", "privileged", st, s, S3_BUDGET, variant="reds5_nav_pot",
                                                       extra=[*base, "--shaping", "potential", *S3_EVAL])]))
    return jobs



def step19() -> List[Job]:
    """Phase 7b: the missing cell of step18's 2x2 - fine-tune the imitation policy with the
    ORIGINAL shaping plus the imitation term (step18 has the other three combinations)."""
    st, jobs = "s3_full5v5", []
    for s in SEEDS5:
        init = run_dir(st, "bc", "privileged", s, "nav") + "/checkpoints/last.pt"
        jobs.append((f"nav_ft_env_bc_s{s}", [train("ppo", "privileged", st, s, 300_000, variant="nav_ft_env_bc", init=init,
                                                   extra=["--priv-reds", "5", "--priv-nav", "--bc-coef", "0.1",
                                                          "--eval-every", "100000"])]))
    return jobs


STEPS = {"step1": step1, "step2": step2, "step2_dqn": step2_dqn, "step3": step3, "step5": step5,
         "step6": step6, "step7": step7, "step8": step8, "step9": step9, "step10": step10, "step11": step11,
         "step12": step12, "step13": step13, "step14": step14, "step15": step15, "step16": step16,
         "step17": step17, "step18": step18, "step19": step19}
PAPER_STEPS = ["step8", "step6", "step7"]
PHASE4_STEPS = ["step10", "step11", "step9"]


def _entry(item):
    """Chain entries are (dir, argv) for training (marker DONE, partial dirs are
    wiped) or (dir, argv, marker) for resumable post-hoc evaluations."""
    d, argv = item[0], item[1]
    marker = item[2] if len(item) > 2 else "DONE"
    return d, argv, marker


def run_job(name: str, chain, log_dir: Path, python: str, threads: int) -> Tuple[str, str]:
    log = log_dir / f"{name}.log"
    env = dict(os.environ, OMP_NUM_THREADS=str(threads), MKL_NUM_THREADS=str(threads), PYTHONUNBUFFERED="1")
    env["PYTHONPATH"] = os.pathsep.join([str(Path.cwd()), env.get("PYTHONPATH", "")])
    with log.open("a", encoding="utf-8") as f:
        for item in chain:
            d, argv, marker = _entry(item)
            if (Path(d) / marker).exists():
                f.write(f"skip ({marker}): {d}\n")
                continue
            if marker == "DONE" and Path(d).exists():
                shutil.rmtree(d)  # partial run from a crash: restart cleanly
            f.write(f"\n$ {python} {' '.join(argv)}\n")
            f.flush()
            if "--threads" not in argv and "baselines_eval" not in argv[1]:
                argv = argv + ["--threads", str(threads)]
            rc = subprocess.call([python, *argv], stdout=f, stderr=subprocess.STDOUT, env=env)
            if rc != 0:
                return name, f"FAILED (exit {rc}) - see {log}"
    return name, "ok"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--step", required=True, choices=list(STEPS) + ["all", "paper", "phase4"])
    p.add_argument("--jobs", type=int, default=4, help="parallel processes")
    p.add_argument("--threads", type=int, default=2, help="torch threads per process")
    p.add_argument("--only", default="", help="substring filter on job names, e.g. 'graph'")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()

    if args.step == "all":
        steps = ["step1", "step2", "step3", "step5"]
    elif args.step == "paper":
        # step7 last and evaluated lazily, so it also covers step6's new seeds
        steps = PAPER_STEPS
    elif args.step == "phase4":
        steps = PHASE4_STEPS
    else:
        steps = [args.step]
    for step in steps:
        jobs = [j for j in STEPS[step]() if args.only in j[0]]
        todo = [j for j in jobs if not all((Path(d) / m).exists() for d, _, m in map(_entry, j[1]))]
        print(f"=== {step}: {len(jobs)} jobs, {len(todo)} to run, {args.jobs} parallel ===", flush=True)
        if args.dry_run:
            for name, chain in todo:
                for d, argv, _ in map(_entry, chain):
                    print(f"  {name}: python {' '.join(argv)}")
            continue
        log_dir = Path("logs") / step
        log_dir.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        with ThreadPoolExecutor(max_workers=args.jobs) as pool:
            futs = [pool.submit(run_job, n, c, log_dir, sys.executable, args.threads) for n, c in todo]
            for i, fut in enumerate(as_completed(futs), 1):
                name, status = fut.result()
                print(f"[{time.strftime('%H:%M:%S')}] {i}/{len(todo)} {name}: {status} "
                      f"({(time.time() - t0) / 3600:.1f} h elapsed)", flush=True)
        subprocess.call([sys.executable, "-m", "experiments.aggregate", "--results-root", ROOT],
                        stdout=open(log_dir / "aggregate.log", "w"), stderr=subprocess.STDOUT)
        print(f"=== {step} finished; summary in {ROOT}/summary.md ===", flush=True)


if __name__ == "__main__":
    main()
