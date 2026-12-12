"""Evaluate a Method C checkpoint in the configured simple 1v1 mode."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from . import config
from .evaluate import evaluate_method_c_checkpoint, latest_checkpoint


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir", type=Path, help="Method C timestamped results directory")
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--episodes", type=int, default=50)
    args = parser.parse_args()

    if not config.SIMPLE_MODE or config.NUM_AGENTS != 1:
        raise SystemExit(
            "Refusing evaluation: method_c/config.py must have SIMPLE_MODE=True and NUM_AGENTS=1."
        )

    checkpoint = args.checkpoint or latest_checkpoint(args.run_dir)
    results = evaluate_method_c_checkpoint(args.run_dir, checkpoint, args.episodes)
    output_path = args.run_dir / "eval_simple_results.csv"
    results.to_csv(output_path, index=False)

    print(f"Simple-mode checkpoint: {checkpoint}")
    print(f"Evaluation episodes: {len(results)}")
    print(f"Win rate: {results['success'].mean() * 100.0:.1f}%")
    print(f"Flag pickup rate: {results.get('picked_up', pd.Series(dtype=int)).mean() * 100.0:.1f}%")
    print(f"Mean team reward: {results['team_reward'].mean():.4f}")
    print(f"Saved evaluation results: {output_path}")


if __name__ == "__main__":
    main()
