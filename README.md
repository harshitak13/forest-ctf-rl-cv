# CTF-Vision: visual reinforcement learning in a 3D forest Capture-the-Flag game

Code, per-run results and paper source for a study comparing observation
types for recurrent PPO agents in a procedurally generated 3D forest
Capture-the-Flag game:

- **Pixel CNN** on the rendered first-person frame
- **Detection vector** from colour-threshold object detection
- **Keypoint graph** (SIFT + colour-blob nodes, GATv2 encoder)
- **Privileged state** (positions and map features) as an upper reference

The study covers a four-stage curriculum (static opponent → chasing opponent →
concealment and climbing → full 5v5), robustness to image perturbations with
and without training-time augmentation, and a diagnosis of the full 5v5
game: PPO from scratch never learns it, imitating a path-planning oracle does,
and a flaw in the progress reward makes PPO unlearn a working policy.

## Layout

| Path | Contents |
|---|---|
| `env/` | Game: map generation, Panda3D renderer, single- and multi-agent environments, scripted opponents |
| `method_c/` | Keypoint extraction, graph construction and GAT encoder |
| `baselines/` | CNN and detection feature extractors |
| `experiments/` | Training (PPO, DQN, DAgger imitation), evaluation, robustness, launcher, tables and figures |
| `research_paper_draft/` | LaTeX source of the paper; tables and figures are generated |

## Quick start

```bash
pip install -r requirements.txt
export PYTHONPATH=$PWD
python -m experiments.train_ppo --obs graph --stage s0_static --seed 0 \
    --total-steps 300000 --results-root results_v2
```

Rendering is offscreen and CPU-only; no GPU or display is needed.

## Results and reproduction

The per-run logs behind every number in the paper (configs, training metrics,
evaluations, robustness tests; no checkpoints) are attached to the
[`v1.0-paper` release](../../releases/tag/v1.0-paper) as `results_paper.tgz`.
Unpack it in this folder and regenerate all tables and figures with:

```bash
tar xzf results_paper.tgz             # creates results_v2/
python -m experiments.paper_tables --results-root results_v2
python -m experiments.make_figs    --results-root results_v2
```

`REPRODUCE.md` lists the launcher step that produces each table and figure.

## License

MIT
