"""Config-to-environment settings for full-game and curriculum runs."""

from __future__ import annotations


def mode_kwargs(config) -> dict:
    """Return environment kwargs, keeping full mode at the original defaults."""
    if not getattr(config, "SIMPLE_MODE", False):
        return {
            "team_size": 5,
            "climbing": True,
            "foliage": True,
            "base_distance_scale": 1.0,
            "red_chase_strength": 1.0,
            "distance_reward_scale": 0.02,
        }
    return {
        "team_size": int(getattr(config, "SIMPLE_TEAM_SIZE", 1)),
        "climbing": bool(getattr(config, "SIMPLE_CLIMBING", False)),
        "foliage": bool(getattr(config, "SIMPLE_FOLIAGE", False)),
        "base_distance_scale": float(getattr(config, "SIMPLE_BASE_DISTANCE_SCALE", 0.30)),
        "red_chase_strength": float(getattr(config, "SIMPLE_RED_CHASE_STRENGTH", 0.0)),
        "distance_reward_scale": float(getattr(config, "SIMPLE_DISTANCE_REWARD_SCALE", 0.08)),
    }
