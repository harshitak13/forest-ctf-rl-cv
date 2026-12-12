"""Scripted red opponent policy and approximate visibility checks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import numpy as np

from .map_gen import BUSH, ROCK, TREE, ForestMap, Pos


DIRS = [
    (0, -1),
    (1, -1),
    (1, 0),
    (1, 1),
    (0, 1),
    (-1, 1),
    (-1, 0),
    (-1, -1),
]

BASE_VISIBILITY_RADIUS = 7


def visibility_radius_for_height(height_level: int, base_radius: int = BASE_VISIBILITY_RADIUS) -> int:
    """Shared visibility radius rule used by gameplay and camera fog."""
    return base_radius + max(0, int(height_level))


@dataclass
class AgentState:
    x: int
    y: int
    yaw: int = 0
    height_level: int = 0
    climbing_tree_id: Optional[int] = None
    carrying_flag: bool = False
    respawn_timer: int = 0
    role: str = ""

    @property
    def active(self) -> bool:
        return self.respawn_timer <= 0

    @property
    def pos(self) -> Pos:
        return (self.x, self.y)

    def set_pos(self, pos: Pos) -> None:
        self.x, self.y = pos


class ScriptedOpponent:
    """Rule-based red agent.

    Detection is intentionally simple and tunable. Bushes, rocks, and trees
    block line-of-sight at ground level. A blue agent up a tree cannot be
    tagged and is harder to notice, while covered blue flags cannot be
    targeted directly until red is close enough to search the tile.
    """

    def __init__(
        self,
        rng: np.random.Generator,
        detection_radius: int = BASE_VISIBILITY_RADIUS,
        chase_strength: float = 1.0,
    ):
        self.rng = rng
        self.detection_radius = detection_radius
        self.chase_strength = float(np.clip(chase_strength, 0.0, 1.0))
        self.search_radius = 2
        self.patrol_index = 0

    def choose_action(
        self,
        fmap: ForestMap,
        red: AgentState,
        blues: List[AgentState],
        blue_flag_covered: bool,
        role: str = "attacker",
    ) -> Pos:
        # At zero the scripted opponent is stationary. The default value 1.0
        # skips this branch, preserving the original policy and RNG sequence.
        if self.chase_strength <= 0.0:
            return red.pos
        if self.chase_strength < 1.0 and self.rng.random() > self.chase_strength:
            return red.pos
        if self.rng.random() < 0.08:
            return self._random_step(fmap, red.pos)

        if red.carrying_flag:
            return self._step_toward(fmap, red.pos, fmap.red_base)

        chase_radius = 4 if role == "defender" else self.detection_radius
        visible_blue = self._nearest_visible_blue(fmap, red, blues, chase_radius)
        if visible_blue is not None and visible_blue.height_level == 0:
            return self._step_toward(fmap, red.pos, visible_blue.pos)

        flag_radius = {"attacker": self.detection_radius + 3, "roamer": self.detection_radius, "defender": 4}[role]
        if not blue_flag_covered and self.can_see_tile(fmap, red.pos, fmap.blue_flag, flag_radius):
            return self._step_toward(fmap, red.pos, fmap.blue_flag)

        if blue_flag_covered and manhattan(red.pos, fmap.blue_flag) <= self.search_radius:
            return self._step_toward(fmap, red.pos, fmap.blue_flag)

        if role == "attacker" or blue_flag_covered:
            return self._step_toward(fmap, red.pos, self._near_enemy_base_waypoint(fmap))
        if role == "roamer":
            return self._step_toward(fmap, red.pos, (fmap.width // 2, fmap.height // 2))

        return self._patrol(fmap, red.pos)

    def can_see_agent(self, fmap: ForestMap, observer: AgentState, target: AgentState) -> bool:
        if not target.active:
            return False
        distance = manhattan(observer.pos, target.pos)
        if target.height_level > 0:
            # Tree hiding: elevated blue has partial concealment and is out of
            # tag reach. The chance decreases with height and distance.
            if distance > max(3, self.detection_radius - target.height_level):
                return False
            chance = max(0.15, 0.55 - 0.1 * target.height_level)
            if self.rng.random() > chance:
                return False
        elif distance > self.detection_radius:
            return False
        return self.can_see_tile(
            fmap,
            observer.pos,
            target.pos,
            visibility_radius_for_height(target.height_level, self.detection_radius),
        )

    def _nearest_visible_blue(
        self,
        fmap: ForestMap,
        red: AgentState,
        blues: List[AgentState],
        radius: int,
    ) -> Optional[AgentState]:
        visible = [
            blue
            for blue in blues
            if blue.active
            and manhattan(red.pos, blue.pos) <= radius
            and self.can_see_agent(fmap, red, blue)
        ]
        if not visible:
            return None
        return min(visible, key=lambda blue: manhattan(red.pos, blue.pos))

    def can_see_tile(self, fmap: ForestMap, start: Pos, end: Pos, radius: int) -> bool:
        if manhattan(start, end) > radius:
            return False
        for pos in bresenham(start, end)[1:-1]:
            if fmap.tile(pos) in {TREE, ROCK, BUSH}:
                return False
        return True

    def _patrol(self, fmap: ForestMap, pos: Pos) -> Pos:
        target = fmap.red_patrol[self.patrol_index % len(fmap.red_patrol)]
        if pos == target:
            self.patrol_index += 1
            target = fmap.red_patrol[self.patrol_index % len(fmap.red_patrol)]
        return self._step_toward(fmap, pos, target)

    def _near_enemy_base_waypoint(self, fmap: ForestMap) -> Pos:
        bx, by = fmap.blue_base
        return (min(fmap.width - 2, bx + 2), by)

    def _random_step(self, fmap: ForestMap, pos: Pos) -> Pos:
        candidates = [(pos[0] + dx, pos[1] + dy) for dx, dy in DIRS[::2]]
        self.rng.shuffle(candidates)
        for candidate in candidates:
            if not fmap.is_blocked_ground(candidate):
                return candidate
        return pos

    def _step_toward(self, fmap: ForestMap, start: Pos, target: Pos) -> Pos:
        sx, sy = start
        tx, ty = target
        candidates = [(sx + np.sign(tx - sx), sy), (sx, sy + np.sign(ty - sy))]
        candidates += [(sx + dx, sy + dy) for dx, dy in DIRS[::2]]
        best = start
        best_dist = manhattan(start, target)
        for candidate in candidates:
            candidate = (int(candidate[0]), int(candidate[1]))
            if fmap.is_blocked_ground(candidate):
                continue
            dist = manhattan(candidate, target)
            if dist < best_dist:
                best = candidate
                best_dist = dist
        return best


def manhattan(a: Pos, b: Pos) -> int:
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def bresenham(start: Pos, end: Pos) -> list[Pos]:
    x0, y0 = start
    x1, y1 = end
    points = []
    dx = abs(x1 - x0)
    dy = -abs(y1 - y0)
    sx = 1 if x0 < x1 else -1
    sy = 1 if y0 < y1 else -1
    err = dx + dy
    while True:
        points.append((x0, y0))
        if x0 == x1 and y0 == y1:
            return points
        e2 = 2 * err
        if e2 >= dy:
            err += dy
            x0 += sx
        if e2 <= dx:
            err += dx
            y0 += sy
