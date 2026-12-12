"""Gymnasium-compatible 5v5 forest Capture-The-Flag environment."""

from __future__ import annotations

from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .map_gen import ForestMap, Pos, generate_forest_map, neighbors4
from .opponent import AgentState, BASE_VISIBILITY_RADIUS, ScriptedOpponent, manhattan
from .renderer_panda3d import Panda3DRenderer


BLUE_COUNT = 5
RED_COUNT = 5
RESPAWN_STEPS = 18
FRAME_SPACE = spaces.Box(0, 255, shape=(128, 128, 3), dtype=np.uint8)
ACTION_COUNT = 11
PROGRESS_REWARD_SCALE = 0.02
FLAG_PICKUP_REWARD = 0.10


class CTFForestEnv(gym.Env):
    """A fixed-size multi-agent Gymnasium Env.

    This keeps ``gymnasium.Env`` instead of switching frameworks so the
    dependency list stays at gymnasium/numpy/panda3d. The action and
    observation spaces are ``Tuple`` spaces with five entries, one per blue
    learning agent using the same shared policy independently.
    """

    metadata = {"render_modes": ["rgb_array"], "render_fps": 15}

    def __init__(
        self,
        grid_size: Tuple[int, int] = (20, 20),
        max_tree_height: int = 4,
        max_steps: int = 500,
        render_mode: Optional[str] = None,
        reward_shaping: bool = True,
        team_size: int = 5,
        climbing: bool = True,
        foliage: bool = True,
        base_distance_scale: float = 1.0,
        red_chase_strength: float = 1.0,
        distance_reward_scale: float = PROGRESS_REWARD_SCALE,
        simple_mode: bool = False,
        red_team_size: Optional[int] = None,
    ):
        super().__init__()
        if simple_mode:
            team_size = 1
            climbing = False
            foliage = False
            base_distance_scale = 0.30
            red_chase_strength = 0.0
            distance_reward_scale = max(float(distance_reward_scale), 0.08)
        self.team_size = max(1, int(team_size))
        # Uneven games (1v5 / 5v1) are only used by the team-size diagnostic;
        # by default red mirrors blue, exactly as before.
        self.red_team_size = self.team_size if red_team_size is None else max(1, int(red_team_size))
        self.climbing = bool(climbing)
        self.foliage_enabled = bool(foliage)
        self.base_distance_scale = float(base_distance_scale)
        self.red_chase_strength = float(red_chase_strength)
        self.distance_reward_scale = float(distance_reward_scale)
        self.grid_size = grid_size
        self.max_tree_height = max_tree_height
        self.max_steps = max_steps
        self.render_mode = render_mode
        self.reward_shaping = reward_shaping
        self.observation_space = spaces.Tuple([FRAME_SPACE for _ in range(self.team_size)])
        self.action_space = spaces.Tuple([spaces.Discrete(11) for _ in range(self.team_size)])
        self.rng = np.random.default_rng()
        self.fmap: ForestMap = generate_forest_map(
            grid_size, max_tree_height, climbing=self.climbing,
            foliage=self.foliage_enabled, base_distance_scale=self.base_distance_scale,
        )
        self.blues: List[AgentState] = []
        self.reds: List[AgentState] = []
        self.red_policies: List[ScriptedOpponent] = []
        self.renderer: Optional[Panda3DRenderer] = None
        self.steps = 0
        self.blue_flag_home = True
        self.red_flag_home = True

    def reset(self, seed: Optional[int] = None, options: Optional[Dict[str, Any]] = None):
        super().reset(seed=seed)
        self.rng = np.random.default_rng(seed)
        self.fmap = generate_forest_map(
            self.grid_size, self.max_tree_height, seed,
            climbing=self.climbing, foliage=self.foliage_enabled,
            base_distance_scale=self.base_distance_scale,
        )
        self.blues = [
            AgentState(*pos, yaw=2)
            for pos in self._spawn_cluster(self.fmap.blue_spawn, toward=1, count=self.team_size)
        ]
        roles = (["attacker", "attacker", "defender", "defender", "roamer"] if self.red_team_size == 5
                 else ["attacker"] * self.red_team_size)
        self.reds = [
            AgentState(*pos, yaw=6, role=roles[index])
            for index, pos in enumerate(self._spawn_cluster(self.fmap.red_spawn, toward=-1, count=self.red_team_size))
        ]
        self.red_policies = [
            ScriptedOpponent(
                np.random.default_rng(self.rng.integers(0, 2**32 - 1)),
                chase_strength=self.red_chase_strength,
            )
            for _ in range(self.red_team_size)
        ]
        self.steps = 0
        self.blue_flag_home = True
        self.red_flag_home = True
        if self.renderer is None:
            self.renderer = Panda3DRenderer(128, 128)
        self.renderer.build_static_scene(self.fmap)
        return self.render(), self._info()

    def step(self, actions: Sequence[int] | Dict[Any, int]):
        self.steps += 1
        rewards = np.full(self.team_size, -0.01, dtype=np.float32)
        actions = self._normalize_actions(actions)
        before_carrying = [blue.carrying_flag for blue in self.blues]
        before_distances = [
            self._blue_goal_distance(blue, carrying)
            for blue, carrying in zip(self.blues, before_carrying)
        ]

        for agent in self.blues + self.reds:
            self._tick_respawn(agent)

        for index, action in enumerate(actions):
            if self.blues[index].active:
                self._apply_blue_action(index, int(action))

        self._resolve_pickups()
        self._apply_red_turns()
        self._resolve_pickups()

        rewards += self._resolve_tags()
        team_delta, terminated = self._resolve_scoring()
        rewards += team_delta
        if self.reward_shaping:
            rewards += self._progress_rewards(
                before_carrying,
                before_distances,
            )
        truncated = self.steps >= self.max_steps and not terminated
        return self.render(), tuple(float(r) for r in rewards), terminated, truncated, self._info()

    def render(self):
        if self.renderer is None:
            self.renderer = Panda3DRenderer(128, 128)
            self.renderer.build_static_scene(self.fmap)
        return self.renderer.render_observations(
            self.fmap,
            self.blues,
            self.reds,
            self.blue_flag_home,
            self.red_flag_home,
            self.flag_covered("blue"),
            self.flag_covered("red"),
            self._base_visibility_radius(),
        )

    def close(self):
        if self.renderer is not None:
            self.renderer.close()
            self.renderer = None

    def flag_covered(self, team: str) -> bool:
        return self.fmap.foliage_on_flag(team) is not None

    def _base_visibility_radius(self) -> int:
        if self.red_policies:
            return self.red_policies[0].detection_radius
        return BASE_VISIBILITY_RADIUS

    def _normalize_actions(self, actions: Sequence[int] | Dict[Any, int]) -> List[int]:
        if isinstance(actions, dict):
            return [int(actions.get(i, actions.get(f"blue_{i}", 9))) for i in range(self.team_size)]
        values = list(actions) if isinstance(actions, Iterable) and not isinstance(actions, (str, bytes)) else [int(actions)]
        values = values[:self.team_size] + [9] * max(0, self.team_size - len(values))
        return [int(action) for action in values]

    def _apply_blue_action(self, index: int, action: int) -> None:
        blue = self.blues[index]
        # State machine: grounded agents use 2D grid movement. While climbing,
        # all lateral movement is suppressed and action 6/10 move vertically
        # on the currently attached climbable tree.
        if blue.height_level > 0:
            if action == 6 and blue.climbing_tree_id is not None:
                tree = self.fmap.trees[blue.climbing_tree_id]
                blue.height_level = min(tree.height, blue.height_level + 1)
            elif action == 10:
                blue.height_level -= 1
                if blue.height_level <= 0:
                    blue.height_level = 0
                    blue.climbing_tree_id = None
            elif action in (4, 5):
                self._turn(blue, -1 if action == 4 else 1)
            return

        if action in (0, 1, 2, 3):
            self._move_grounded(blue, action)
        elif action in (4, 5):
            self._turn(blue, -1 if action == 4 else 1)
        elif action == 6 and self.climbing:
            tree_id = self.fmap.climbable_tree_adjacent(blue.pos)
            if tree_id is not None:
                blue.climbing_tree_id = tree_id
                blue.height_level = 1
        elif action == 7:
            self._move_foliage(blue, onto_flag=True)
        elif action == 8:
            self._move_foliage(blue, onto_flag=False)

    def _blue_goal_distance(self, blue: AgentState, carrying: bool) -> int:
        target = self.fmap.blue_base if carrying else self.fmap.red_flag
        return manhattan(blue.pos, target)

    def _progress_rewards(
        self,
        before_carrying: Sequence[bool],
        before_distances: Sequence[int],
    ) -> np.ndarray:
        """Give small dense feedback for moving toward the current CTF goal.

        The task rewards remain authoritative. This shaping only rewards a
        decrease in Manhattan distance to the enemy flag, or back to base
        after pickup, and gives a one-time signal for picking up the flag.
        """
        rewards = np.zeros(self.team_size, dtype=np.float32)
        for index, blue in enumerate(self.blues):
            if not blue.active:
                continue
            after_distance = self._blue_goal_distance(blue, blue.carrying_flag)
            rewards[index] += self.distance_reward_scale * (
                float(before_distances[index]) - float(after_distance)
            )
            if not before_carrying[index] and blue.carrying_flag:
                rewards[index] += FLAG_PICKUP_REWARD
        return rewards

    def _move_grounded(self, agent: AgentState, action: int) -> None:
        dx, dy = YAW_TO_VEC[agent.yaw]
        if action == 1:
            dx, dy = -dx, -dy
        elif action == 2:
            dx, dy = dy, -dx
        elif action == 3:
            dx, dy = -dy, dx
        target = (agent.x + dx, agent.y + dy)
        if not self.fmap.is_blocked_ground(target):
            agent.set_pos(target)

    def _turn(self, agent: AgentState, delta: int) -> None:
        agent.yaw = (agent.yaw + delta) % len(YAW_TO_VEC)

    def _move_foliage(self, blue: AgentState, onto_flag: bool) -> None:
        flag = self.fmap.blue_flag
        adjacent_to_flag = blue.pos == flag or blue.pos in neighbors4(flag)
        if not adjacent_to_flag:
            return
        if onto_flag:
            if self.flag_covered("blue"):
                return
            for foliage in self.fmap.foliage.values():
                nearby = neighbors4(blue.pos) + [blue.pos]
                if foliage.team == "blue" and foliage.pos in nearby and flag in foliage.legal_positions:
                    foliage.pos = flag
                    return
        else:
            fid = self.fmap.foliage_on_flag("blue")
            if fid is None:
                return
            foliage = self.fmap.foliage[fid]
            for pos in foliage.legal_positions:
                if pos != flag and not self._foliage_occupied(pos):
                    foliage.pos = pos
                    return

    def _foliage_occupied(self, pos: Pos) -> bool:
        return any(f.pos == pos for f in self.fmap.foliage.values())

    def _resolve_pickups(self) -> None:
        if self.red_flag_home:
            for blue in self.blues:
                if blue.active and blue.height_level == 0 and blue.pos == self.fmap.red_flag:
                    blue.carrying_flag = True
                    self.red_flag_home = False
                    break
        if self.blue_flag_home:
            for red in self.reds:
                if red.active and red.pos == self.fmap.blue_flag:
                    red.carrying_flag = True
                    self.blue_flag_home = False
                    break

    def _apply_red_turns(self) -> None:
        occupied_next: set[Pos] = {red.pos for red in self.reds if red.active}
        for index, red in enumerate(self.reds):
            if not red.active:
                continue
            occupied_next.discard(red.pos)
            next_pos = self.red_policies[index].choose_action(
                self.fmap,
                red,
                self.blues,
                self.flag_covered("blue"),
                role=red.role or "attacker",
            )
            if not self.fmap.is_blocked_ground(next_pos) and next_pos not in occupied_next:
                red.set_pos(next_pos)
            occupied_next.add(red.pos)

    def _resolve_tags(self) -> np.ndarray:
        rewards = np.zeros(self.team_size, dtype=np.float32)
        blue_spawns = self._spawn_cluster(self.fmap.blue_spawn, 1, self.team_size)
        red_spawns = self._spawn_cluster(self.fmap.red_spawn, -1, self.red_team_size)

        # Blue defenders get first chance to tag red flag-carriers. This keeps
        # the requested +0.5 defensive credit from being swallowed by the red
        # collision/respawn path when both agents occupy the same tile.
        for red_index, red in enumerate(self.reds):
            if not red.active or not red.carrying_flag:
                continue
            for blue_index, blue in enumerate(self.blues):
                if not blue.active or blue.height_level > 0 or manhattan(blue.pos, red.pos) > 0:
                    continue
                red.carrying_flag = False
                self.blue_flag_home = True
                rewards[blue_index] += 0.5
                self._send_to_respawn(red, red_spawns[red_index])
                break

        for blue_index, blue in enumerate(self.blues):
            if not blue.active or blue.height_level > 0:
                continue
            for red in self.reds:
                if not red.active or manhattan(blue.pos, red.pos) > 0:
                    continue
                if blue.carrying_flag:
                    blue.carrying_flag = False
                    self.red_flag_home = True
                    rewards[blue_index] -= 0.3
                self._send_to_respawn(blue, blue_spawns[blue_index])
                break
        return rewards

    def _resolve_scoring(self) -> Tuple[float, bool]:
        for blue in self.blues:
            if blue.active and blue.carrying_flag and blue.height_level == 0 and blue.pos == self.fmap.blue_base:
                return 1.0, True
        for red in self.reds:
            if red.active and red.carrying_flag and red.pos == self.fmap.red_base:
                return -1.0, True
        return 0.0, False

    def _tick_respawn(self, agent: AgentState) -> None:
        if agent.respawn_timer > 0:
            agent.respawn_timer -= 1

    def _send_to_respawn(self, agent: AgentState, spawn: Pos) -> None:
        agent.set_pos(spawn)
        agent.height_level = 0
        agent.climbing_tree_id = None
        agent.carrying_flag = False
        agent.respawn_timer = RESPAWN_STEPS

    def _spawn_cluster(self, anchor: Pos, toward: int, count: int) -> List[Pos]:
        ax, ay = anchor
        offsets = [(0, 0), (0, -1), (0, 1), (toward, -1), (toward, 1), (toward, 0), (-toward, 0)]
        positions: List[Pos] = []
        for dx, dy in offsets:
            pos = (ax + dx, ay + dy)
            if not self.fmap.is_blocked_ground(pos) and pos not in positions:
                positions.append(pos)
            if len(positions) == count:
                return positions
        for y in range(1, self.fmap.height - 1):
            for x in range(1, self.fmap.width - 1):
                pos = (x, y)
                if not self.fmap.is_blocked_ground(pos) and pos not in positions:
                    positions.append(pos)
                if len(positions) == count:
                    return positions
        return positions

    def _info(self) -> Dict[str, Any]:
        carriers = []
        for index, blue in enumerate(self.blues):
            if blue.carrying_flag:
                carriers.append(f"blue_{index}")
        for index, red in enumerate(self.reds):
            if red.carrying_flag:
                carriers.append(f"red_{index}")
        return {
            "flag_carrier": carriers[0] if len(carriers) == 1 else carriers or None,
            "blue_pos": [blue.pos for blue in self.blues],
            "blue_height_level": [blue.height_level for blue in self.blues],
            "red_pos": [red.pos for red in self.reds],
            "red_roles": [red.role for red in self.reds],
            "flag_covered": self.flag_covered("blue"),
            "blue_active": [blue.active for blue in self.blues],
            "red_active": [red.active for red in self.reds],
            "blue_respawn_timer": [blue.respawn_timer for blue in self.blues],
            "red_respawn_timer": [red.respawn_timer for red in self.reds],
            "blue_carrying_flag": [blue.carrying_flag for blue in self.blues],
            "blue_action_masks": self.action_masks(),
            "red_carrying_flag": [red.carrying_flag for red in self.reds],
            "steps": self.steps,
        }

    def action_masks(self) -> List[np.ndarray]:
        """Return legal-action masks for the five blue agents.

        The mask follows the grounded/climbing state machine. Respawning
        agents may only no-op. Policies use this for both exploration and
        greedy action selection; the environment still remains authoritative.
        """
        masks: List[np.ndarray] = []
        for blue in self.blues:
            mask = np.zeros(ACTION_COUNT, dtype=np.bool_)
            mask[9] = True
            if not blue.active:
                masks.append(mask)
                continue
            if blue.height_level > 0 and blue.climbing_tree_id is not None:
                tree = self.fmap.trees[blue.climbing_tree_id]
                mask[6] = blue.height_level < tree.height
                mask[10] = True
                mask[4] = True
                mask[5] = True
                masks.append(mask)
                continue

            for action in (0, 1, 2, 3):
                target = self._ground_target(blue, action)
                mask[action] = not self.fmap.is_blocked_ground(target)
            mask[4] = True
            mask[5] = True
            mask[6] = self.climbing and self.fmap.climbable_tree_adjacent(blue.pos) is not None

            flag = self.fmap.blue_flag
            adjacent_to_flag = blue.pos == flag or blue.pos in neighbors4(flag)
            nearby = neighbors4(blue.pos) + [blue.pos]
            mask[7] = adjacent_to_flag and not self.flag_covered("blue") and any(
                foliage.team == "blue"
                and foliage.pos in nearby
                and flag in foliage.legal_positions
                for foliage in self.fmap.foliage.values()
            )
            mask[8] = adjacent_to_flag and self.flag_covered("blue")
            masks.append(mask)
        return masks

    def _ground_target(self, agent: AgentState, action: int) -> Pos:
        dx, dy = YAW_TO_VEC[agent.yaw]
        if action == 1:
            dx, dy = -dx, -dy
        elif action == 2:
            dx, dy = dy, -dx
        elif action == 3:
            dx, dy = -dy, dx
        return (agent.x + dx, agent.y + dy)


YAW_TO_VEC = {
    0: (0, -1),
    1: (1, -1),
    2: (1, 0),
    3: (1, 1),
    4: (0, 1),
    5: (-1, 1),
    6: (-1, 0),
    7: (-1, -1),
}
