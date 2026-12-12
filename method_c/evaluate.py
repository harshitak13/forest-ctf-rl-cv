"""Evaluation and comparison script for Method C vs Baseline A (CNN) and Baseline B (YOLO)."""

from __future__ import annotations

from method_c import compat

import argparse
import csv
from pathlib import Path
from typing import Dict, Any, List, Optional

import matplotlib
matplotlib.use("Agg")  # headless backend before any display import
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

# Force Panda3D fully headless (no X11/OpenGL needed) — must be before env import
from panda3d.core import loadPrcFileData
loadPrcFileData("", "\n".join([
    "window-type offscreen",
    "load-display p3tinydisplay",
    "aux-display p3tinydisplay",
    "framebuffer-hardware 0",
    "framebuffer-software 1",
]))

from env import CTFForestEnv
from env.mode import mode_kwargs
from baselines.cnn_baseline.train import count_new_respawns, set_seed

from . import config
from .gat_encoder import GATv2Encoder
from .graph_builder import GraphBuilder
from .keypoint_extractor import KeypointExtractor, KeypointPreprocessor
from .model import make_gat_dqn_agent, states_to_pyg_batch


def latest_checkpoint(run_dir: Path) -> Path:
    checkpoints = sorted((run_dir / "checkpoints").glob("*.pt"))
    if not checkpoints:
        raise FileNotFoundError(f"No checkpoints found under {run_dir / 'checkpoints'}")
    return checkpoints[-1]


def evaluate_method_c_checkpoint(run_dir: Path, checkpoint: Optional[Path] = None, episodes: int = 10) -> pd.DataFrame:
    """Run greedy evaluation rollout for Method C checkpoint."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_path = checkpoint or latest_checkpoint(run_dir)

    dqn = make_gat_dqn_agent(device)
    payload = torch.load(ckpt_path, map_location=device)
    dqn.online.load_state_dict(payload["online_state_dict"])
    dqn.update_target()
    dqn.online.eval()

    extractor = KeypointExtractor(
        detector_type=config.KEYPOINT_DETECTOR,
        top_k=config.TOP_K_KEYPOINTS,
        desc_dim=config.SIFT_DESC_DIM,
    )

    env = CTFForestEnv(render_mode="rgb_array", max_steps=config.MAX_STEPS_PER_EPISODE, **mode_kwargs(config))
    print(f"Loaded Method C checkpoint: {ckpt_path}")

    preprocessor = KeypointPreprocessor(extractor, num_agents=config.NUM_AGENTS, frame_stack=config.FRAME_STACK)
    records = []
    set_seed(config.SEED)

    for episode in range(1, episodes + 1):
        raw_obs, info = env.reset(seed=config.SEED + 10_000 + episode)
        states = preprocessor.reset(raw_obs)
        done = False
        team_reward = 0.0
        blue_tags_taken = 0
        red_tags_made = 0
        last_blue_respawn = list(info["blue_respawn_timer"])
        last_red_respawn = list(info["red_respawn_timer"])
        steps = 0
        success = False
        picked_up = False
        carrying_before = any(blue.carrying_flag for blue in env.blues)
        outcome = "timeout"

        while not done:
            actions = dqn.select_actions(states, epsilon=0.0, action_masks=info["blue_action_masks"])
            next_raw_obs, rewards, terminated, truncated, next_info = env.step(actions)
            next_states = preprocessor.step(next_raw_obs)

            done = bool(terminated or truncated)
            success = success or bool(terminated and max(rewards) > 0.5)
            if terminated:
                outcome = "blue_win" if success else "red_win"

            team_reward += float(sum(rewards))
            carrying_now = any(blue.carrying_flag for blue in env.blues)
            picked_up = picked_up or (not carrying_before and carrying_now)
            carrying_before = carrying_now
            blue_tags_taken += count_new_respawns(last_blue_respawn, next_info["blue_respawn_timer"])
            red_tags_made += count_new_respawns(last_red_respawn, next_info["red_respawn_timer"])
            last_blue_respawn = list(next_info["blue_respawn_timer"])
            last_red_respawn = list(next_info["red_respawn_timer"])
            steps += 1
            states = next_states

        rec = {
            "episode_num": episode,
            "success": int(success),
            "picked_up": int(picked_up),
            "steps_to_flag": steps if success else np.nan,
            "team_reward": team_reward,
            "blue_tags_taken": blue_tags_taken,
            "red_tags_made": red_tags_made,
            "outcome": outcome,
        }
        records.append(rec)
        print(f"Eval Episode {episode}: win={success}, reward={team_reward:.2f}, outcome={outcome}")

    env.close()
    return pd.DataFrame(records)


def load_latest_metrics(results_dir: Path) -> pd.DataFrame:
    """Find the latest metrics.csv file under results_dir."""
    if not results_dir.exists():
        return pd.DataFrame()

    metric_files = list(results_dir.glob("**/metrics.csv"))
    if not metric_files:
        return pd.DataFrame()

    latest_file = max(metric_files, key=lambda p: p.stat().st_mtime)
    df = pd.read_csv(latest_file)
    return df


def summarize_baseline_metrics(df: pd.DataFrame, method_name: str) -> Dict[str, Any]:
    if df.empty:
        return {
            "Method": method_name,
            "Episodes": 0,
            "Win Rate (%)": "N/A",
            "Avg Team Reward": "N/A",
            "Avg Blue Tags Taken": "N/A",
            "Avg Red Tags Made": "N/A",
            "Timeouts (%)": "N/A",
        }

    total_episodes = len(df)
    wins = (df["success"] == 1).sum()
    win_rate = (wins / float(total_episodes)) * 100.0 if total_episodes > 0 else 0.0

    avg_reward = df["team_reward"].astype(float).mean()
    avg_blue_tags = df["blue_tags_taken"].astype(float).mean()
    avg_red_tags = df["red_tags_made"].astype(float).mean()
    timeouts = (df["outcome"] == "timeout").sum()
    timeout_pct = (timeouts / float(total_episodes)) * 100.0

    return {
        "Method": method_name,
        "Episodes": total_episodes,
        "Win Rate (%)": f"{win_rate:.1f}%",
        "Avg Team Reward": f"{avg_reward:.2f}",
        "Avg Blue Tags Taken": f"{avg_blue_tags:.1f}",
        "Avg Red Tags Made": f"{avg_red_tags:.1f}",
        "Timeouts (%)": f"{timeout_pct:.1f}%",
    }


def generate_comparison_table() -> str:
    cnn_df = load_latest_metrics(Path("results/cnn_baseline"))
    yolo_df = load_latest_metrics(Path("results/yolo_baseline"))
    method_c_df = load_latest_metrics(Path("results/method_c"))

    cnn_summary = summarize_baseline_metrics(cnn_df, "Baseline A (CNN)")
    yolo_summary = summarize_baseline_metrics(yolo_df, "Baseline B (YOLO)")
    method_c_summary = summarize_baseline_metrics(method_c_df, "Method C (SIFT+GAT)")

    summary_df = pd.DataFrame([cnn_summary, yolo_summary, method_c_summary])
    md_table = summary_df.to_markdown(index=False)
    return md_table


def visualize_attention_weights(run_dir: Path) -> Path:
    """Generate GAT keypoint visualization on sample frame."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    extractor = KeypointExtractor(
        detector_type=config.KEYPOINT_DETECTOR,
        top_k=config.TOP_K_KEYPOINTS,
        desc_dim=config.SIFT_DESC_DIM,
    )
    builder = GraphBuilder(k_neighbors=config.SPATIAL_K_NEIGHBORS)

    gat = GATv2Encoder(
        in_channels=config.NODE_FEATURE_DIM,
        hidden_dim=config.GAT_HIDDEN_DIM,
        heads=config.GAT_HEADS,
        out_state_dim=config.STATE_DIM,
        num_layers=config.GAT_LAYERS,
    ).to(device)
    gat.eval()

    env = CTFForestEnv(render_mode="rgb_array", max_steps=10, **mode_kwargs(config))
    raw_obs, _ = env.reset(seed=42)
    frame = raw_obs[0]
    env.close()

    kp_feats = extractor.extract(frame)
    pyg_batch = states_to_pyg_batch([kp_feats], builder, device)

    with torch.no_grad():
        out_state = gat(
            pyg_batch.x,
            pyg_batch.edge_index,
            pyg_batch.edge_attr,
            pyg_batch.batch,
        )

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.imshow(frame)
    H, W = frame.shape[:2]

    for kp in kp_feats:
        x_p = kp[0] * W
        y_p = kp[1] * H
        if x_p > 0 or y_p > 0:
            ax.scatter(x_p, y_p, c="lime", s=25, alpha=0.8)

    ax.set_title("Method C: SIFT Keypoints & GAT Perception")
    ax.axis("off")

    output_path = run_dir / "gat_attention_visualization.png"
    plt.savefig(output_path, bbox_inches="tight", dpi=150)
    plt.close()
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run_dir", type=Path, default=None, help="Path like results/method_c/<timestamp>")
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--checkpoint", type=Path, default=None)
    args = parser.parse_args()

    print("=" * 60)
    print("EVALUATION & BENCHMARK COMPARISON REPORT")
    print("=" * 60)

    if args.run_dir or args.checkpoint:
        run_d = args.run_dir or args.checkpoint.parent.parent
        eval_df = evaluate_method_c_checkpoint(run_d, args.checkpoint, args.episodes)
        eval_csv = run_d / "eval_results.csv"
        eval_df.to_csv(eval_csv, index=False)
        print(f"Eval results saved to: {eval_csv}")

    table_md = generate_comparison_table()
    print("\n### Perception Baseline Comparison Table:\n")
    print(table_md)
    print("\n" + "=" * 60)

    results_c = Path("results/method_c")
    results_c.mkdir(parents=True, exist_ok=True)
    table_path = results_c / "benchmark_comparison.md"
    with table_path.open("w") as f:
        f.write("# Perception Baseline Comparison\n\n")
        f.write(table_md)
        f.write("\n")

    print(f"Comparison report saved to: {table_path.resolve()}")

    try:
        viz_path = visualize_attention_weights(results_c)
        print(f"GAT visualization saved to: {viz_path.resolve()}")
    except Exception as e:
        print(f"Notice: GAT visualization skipped due to: {e}")


if __name__ == "__main__":
    main()
