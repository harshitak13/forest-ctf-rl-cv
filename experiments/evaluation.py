"""One evaluation loop for every method (learned, random, oracle)."""

from __future__ import annotations

import json
from collections import Counter
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from .common import eval_seeds

TURN_NOOP = {4, 5, 9}


class Policy:
    """Minimal policy interface used by the evaluator."""

    def reset(self, n_agents: int) -> None:
        pass

    def act(self, obs: Sequence[Any], masks: Sequence[np.ndarray], env) -> List[int]:
        raise NotImplementedError


def evaluate(env, adapter, policy: Policy, n_episodes: int, fixed_map_seed: Optional[int] = None,
             global_step: int = 0, mode: str = "") -> Dict[str, Any]:
    wins = pickups = 0
    returns: List[float] = []
    lengths: List[int] = []
    win_steps: List[int] = []
    hist: Counter = Counter()
    active_steps = 0
    perc_ms: List[float] = []
    for seed in eval_seeds(n_episodes, fixed_map_seed):
        raw, info = env.reset(seed=seed)
        obs = adapter.reset(raw, env) if adapter is not None else raw
        policy.reset(env.team_size)
        done = False
        ep_ret, steps, picked, won = 0.0, 0, False, False
        while not done:
            masks = info["blue_action_masks"]
            actions = policy.act(obs, masks, env)
            for i, a in enumerate(actions):
                if info["blue_active"][i]:
                    hist[int(a)] += 1
                    active_steps += 1
            raw, rewards, terminated, truncated, info = env.step(actions)
            if adapter is not None:
                obs = adapter.step(raw, env)
                perc_ms.append(adapter.last_ms)
            ep_ret += float(sum(rewards))
            steps += 1
            picked = picked or any(info["blue_carrying_flag"])
            won = bool(terminated and max(rewards) > 0.5)
            done = bool(terminated or truncated)
        wins += int(won)
        pickups += int(picked)
        returns.append(ep_ret)
        lengths.append(steps)
        if won:
            win_steps.append(steps)
    total = max(1, sum(hist.values()))
    return {
        "global_step": global_step,
        "eval_mode": mode,
        "episodes": n_episodes,
        "win_rate": wins / n_episodes,
        "pickup_rate": pickups / n_episodes,
        "mean_return": float(np.mean(returns)),
        "mean_length": float(np.mean(lengths)),
        "mean_steps_to_win": float(np.mean(win_steps)) if win_steps else "",
        "turn_noop_frac": sum(hist[a] for a in TURN_NOOP) / total,
        "action_hist": json.dumps({str(k): round(v / total, 4) for k, v in sorted(hist.items())}),
        "perception_ms": float(np.mean(perc_ms)) if perc_ms else 0.0,
    }


def fmt(r: Dict[str, Any]) -> str:
    return (f"[eval {r['eval_mode']} @ {r['global_step']}] win={r['win_rate']:.2f} "
            f"pickup={r['pickup_rate']:.2f} ret={r['mean_return']:.2f} len={r['mean_length']:.0f} "
            f"turn/noop={r['turn_noop_frac']:.2f}")
