# Reproducing the paper

Every number, table and figure in `research_paper_draft/main.tex` is generated
from the run folders in `results_v2/` by two scripts. Nothing is typed by hand.

```
results_v2/<stage>/<method>/seed<k>/
    config.json        all arguments + stage settings + code version
    train_metrics.csv  one row per training episode
    eval.csv           10-map held-out test every 50k steps (both test modes)
    final_eval.csv     100-map held-out test at the end (both test modes)
    robustness.csv     100-map test under each image perturbation (S0 vision runs)
    checkpoints/last.pt
```

## 1. Environment

```bash
conda activate darl_k80          # or: pip install -r requirements.txt
export PYTHONPATH=$PWD           # run everything from the AP/ folder
pip freeze > env_freeze.txt      # record the exact versions once
```

Panda3D renders offscreen in software; no GPU or display is needed. The
"Could not open display" messages on a headless server are harmless.

## 2. Experiments

All jobs go through `experiments/launch.py`. Finished runs (a `DONE` /
`ROBUST_DONE` file) are skipped, so any step can be re-launched after a crash
or reboot. `--dry-run` prints the exact commands.

| Step | What | Paper |
|---|---|---|
| `step1` | random + oracle on every stage, true-state DQN/PPO, fixed-map sanity check | Tab. main, Sec. VI-A |
| `step2` | PPO CNN / detection / keypoint graph, 5 seeds, S0 | Tab. main, Fig. S0 curves |
| `step2_dqn` | DQN on CNN / detection (graph-DQN is too slow on CPU) | Tab. main |
| `step3` | 8 keypoint-graph ablations, 3 seeds | Tab. ablation |
| `step5` | curriculum S0 -> S1 -> S2 -> S3 for every input | Tab. curriculum, Fig. curriculum |
| `step6` | seeds 3-4 for the blob / SIFT / DeepSets / K=32 ablations and the blob-only curriculum | Tab. ablation, Tab. curriculum |
| `step7` | zero-shot robustness to image perturbations (no training) | Tab. robustness, Sec. VI-D |
| `step8` | S3 map with one agent per team (diagnostic) | Tab. S3 1v1/5v5, Sec. VI-F |
| `paper` | step8, step6, step7 in that order | |
| `step9` | S0 training with image augmentation (`--augment`, `experiments/augment.py`) for CNN / detection / graph / blob-only, 5 seeds, each followed by the robustness test | Tab. augment |
| `step10` | uneven games on the S3 map: 1v5 and 5v1 (random, oracle, true state from scratch) | Tab. S3 1v1/1v5/5v1/5v5 |
| `step11` | multi-agent learners on 5v5 (`--team-reward`, `--critic central` = MAPPO, `experiments/marl.py`), from scratch and from the S3-1v1 policy | Tab. MARL |
| `phase4` | step10, step11, step9 in that order | |
| `step12` | true-state input with the 5 nearest red agents (`--priv-reds 5`) on S3 1v1 / 1v5 / 5v5 (IPPO and MAPPO) | Tab. S3, Tab. MARL |
| `step13` | CNN and keypoint graph, clean and augmented: continue the S0 policies for another 300k steps (600k total), then the robustness test | Tab. augment |
| `step14` | 5v5 with the 5 nearest reds: opponent curriculum (reds act on 25 -> 50 -> 75 -> 100% of steps, `s3_5v5_chase*`), wider 11x11 view with a red layer (`--priv-view 5`), and both | Tab. MARL |
| `step15` | training-only tag penalty (`--tag-penalty 0.25`) on 5v5 and 1v5, and on 5v5 with the opponent curriculum (K=5 nearest reds) | Tab. MARL |
| `step16` | true-state input with shortest-path features (`--priv-nav`) and the 5 nearest reds: PPO from scratch on S3 1v1 / 1v5 / 5v5 (IPPO and MAPPO) | Tab. S3, Tab. MARL |
| `step17` | detection / blob-only S0 runs continued to 600k with and without augmentation; missing S3 seeds of the vision curricula | Tab. augmentation, Tab. curriculum |
| `step18` | 5v5: DAgger imitation on the path-length input (`train_bc`), three PPO fine-tunes from it, and PPO from scratch with `--shaping potential` | Tab. 5v5 |
| `step19` | 5v5: fourth fine-tune, original shaping with the imitation term | Tab. 5v5 |

Runs that were started by hand rather than through the launcher:

```bash
# fixed-map DQN with the shorter epsilon decay (Sec. VI-A)
python -m experiments.train_dqn --stage s0_static --obs privileged --seed $S --fixed-map-seed 12345 \
    --total-steps 100000 --eps-decay-steps 50000 --variant eps50k --eval-every 50000 --final-eval-episodes 100
# true-state from scratch on S1 / S2 / S3 (curriculum control)
python -m experiments.train_ppo --stage s1_chase   --obs privileged --seed $S --total-steps 600000  --variant scratch --eval-every 50000  --final-eval-episodes 100
python -m experiments.train_ppo --stage s2_conceal --obs privileged --seed $S --total-steps 1100000 --variant scratch --eval-every 100000 --final-eval-episodes 100
python -m experiments.train_ppo --stage s3_full5v5 --obs privileged --seed $S --total-steps 1400000 --variant scratch --eval-every 100000 --final-eval-episodes 100
# blob-only curriculum, seeds 0-2 (seeds 3-4 are in step6)
python -m experiments.train_ppo --obs graph --graph-detector blob --stage s1_chase   --seed $S --total-steps 300000 --frame-stack 1 --variant blob_cur \
    --init-from results_v2/s0_static/ppo_graph_blob/seed$S/checkpoints/last.pt --eval-every 50000 --eval-episodes 10 --final-eval-episodes 100
python -m experiments.train_ppo --obs graph --graph-detector blob --stage s2_conceal --seed $S --total-steps 500000 --frame-stack 1 --variant blob_cur \
    --init-from results_v2/s1_chase/ppo_graph_blob_cur/seed$S/checkpoints/last.pt --eval-every 50000 --eval-episodes 10 --final-eval-episodes 100
```

Phase 4 options of `train_ppo` (all off by default, so every earlier run is
reproduced exactly):

- `--augment`: each training episode gets a random hue (±15°), saturation and
  brightness (×0.75–1.25), pixel noise (σ ≤ 6) and, with probability 0.25, a 3×3
  blur; 20% of episodes stay clean. These ranges are deliberately narrower than
  the robustness test shifts (only hue +10° lies inside them). Evaluation always
  uses clean frames.
- `--critic central`: MAPPO-style value function on the global game state plus
  an agent id (feed-forward MLP). The actor, and therefore the evaluation, is
  unchanged.
- `--team-reward`: every blue agent is trained on the team-mean reward.

The 5v5 baseline these are compared with is `s3_full5v5/ppo_privileged_scratch`
(independent PPO with shared weights and per-agent rewards). Stages `s3_1v5`
and `s3_5v1` set `red_team_size` separately from `team_size`; with five red
agents the roles are 2 attackers, 2 flag defenders and 1 roamer, as in 5v5.

`--shaping potential` (training only, `experiments/shaping.py`) replaces the
env's progress reward by a path-length potential that also charges agents for
the ground they lose when tagged. Steps before step18 use the env's own reward.

Not used in the paper: graph-DQN was stopped at ~58% of its budget (0.84 s per step on CPU).

## 3. Tables, numbers and figures

```bash
python -m experiments.aggregate    --results-root results_v2                      # summary.md / summary.csv
python -m experiments.paper_tables --results-root results_v2 --out research_paper_draft
# local, a few minutes each: oracle on the opponent-curriculum stages and the tag-location diagnostic
for c in 25 50 75; do python -m experiments.baselines_eval --policy oracle --stage s3_5v5_chase$c --results-root results_v2; done
python -m experiments.diag_tags    --results-root results_v2 --episodes 100
# the rule that reads only the path-length input, and the 5v5 reward accounting (needs the step18 checkpoints)
python -m experiments.diag_reward --results-root results_v2 --episodes 100
for s in s3_full1v1 s3_1v5 s3_full5v5; do python -m experiments.nav_rule --stage $s --results-root results_v2; done
python -m experiments.make_figs    --results-root results_v2 --out research_paper_draft/figs [--perturb-frame]
cd research_paper_draft && pdflatex main.tex && pdflatex main.tex
```

`paper_tables` writes `research_paper_draft/tables/*.tex` and
`tables/results_macros.tex`. The text quotes numbers through
`\R{stage/method/mode/metric}` (e.g. `\R{s0_static/ppo_graph_blob/greedy/win}`),
so re-running the script after new runs updates the PDF. A number that does
not exist yet prints as a bold **??**; text that still has to be written is
marked with a red `\todo{...}`. Before submission, `grep -n "todo{" main.tex`
must return nothing and the PDF must contain no "??".

Statistics: IQM over seeds with 95% percentile-bootstrap CIs (5000 resamples)
and probability of improvement P(X>Y) with a bootstrap CI (Agarwal et al.,
2021). A table cell is only filled when at least 3 seeds have finished.
