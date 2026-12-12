"""Symmetric forest map generation for the CTF environment."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

Pos = Tuple[int, int]

GROUND = "ground"
TREE = "tree"
ROCK = "rock"
BUSH = "bush"
BASE_BLUE = "base_blue"
BASE_RED = "base_red"


@dataclass
class Tree:
    id: int
    pos: Pos
    height: int
    climbable: bool


@dataclass
class Foliage:
    id: int
    home_pos: Pos
    pos: Pos
    team: str
    legal_positions: List[Pos]


@dataclass
class ForestMap:
    width: int
    height: int
    tiles: np.ndarray
    trees: Dict[int, Tree] = field(default_factory=dict)
    tree_at: Dict[Pos, int] = field(default_factory=dict)
    foliage: Dict[int, Foliage] = field(default_factory=dict)
    blue_base: Pos = (1, 1)
    red_base: Pos = (1, 1)
    blue_flag: Pos = (1, 1)
    red_flag: Pos = (1, 1)
    blue_spawn: Pos = (1, 1)
    red_spawn: Pos = (1, 1)
    red_patrol: List[Pos] = field(default_factory=list)

    def in_bounds(self, pos: Pos) -> bool:
        x, y = pos
        return 0 <= x < self.width and 0 <= y < self.height

    def tile(self, pos: Pos) -> str:
        x, y = pos
        return str(self.tiles[y, x])

    def is_blocked_ground(self, pos: Pos) -> bool:
        if not self.in_bounds(pos):
            return True
        return self.tile(pos) in {TREE, ROCK, BUSH}

    def climbable_tree_adjacent(self, pos: Pos) -> Optional[int]:
        for npos in neighbors4(pos):
            tree_id = self.tree_at.get(npos)
            if tree_id is not None and self.trees[tree_id].climbable:
                return tree_id
        return None

    def foliage_on_flag(self, team: str) -> Optional[int]:
        flag = self.blue_flag if team == "blue" else self.red_flag
        for fid, foliage in self.foliage.items():
            if foliage.team == team and foliage.pos == flag:
                return fid
        return None


def neighbors4(pos: Pos) -> List[Pos]:
    x, y = pos
    return [(x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)]


def mirror_pos(pos: Pos, width: int, height: int) -> Pos:
    x, y = pos
    return (width - 1 - x, height - 1 - y)


def generate_forest_map(
    grid_size: Tuple[int, int] = (20, 20),
    max_tree_height: int = 4,
    seed: Optional[int] = None,
    climbing: bool = True,
    foliage: bool = True,
    base_distance_scale: float = 1.0,
) -> ForestMap:
    """Create a mirrored map so neither team gets a terrain advantage."""
    rng = np.random.default_rng(seed)
    width, height = grid_size
    max_tree_height = max(2, int(max_tree_height))
    tiles = np.full((height, width), GROUND, dtype=object)

    fmap = ForestMap(width=width, height=height, tiles=tiles)

    # Boundary obstacles are hard walls: mostly trees, with some rock breaks.
    for x in range(width):
        tiles[0, x] = TREE
        tiles[height - 1, x] = TREE
    for y in range(height):
        tiles[y, 0] = TREE
        tiles[y, width - 1] = TREE
    for _ in range(max(4, (width + height) // 4)):
        edge = int(rng.integers(4))
        if edge == 0:
            pos = (int(rng.integers(width)), 0)
        elif edge == 1:
            pos = (int(rng.integers(width)), height - 1)
        elif edge == 2:
            pos = (0, int(rng.integers(height)))
        else:
            pos = (width - 1, int(rng.integers(height)))
        tiles[pos[1], pos[0]] = ROCK

    midpoint_x = (width - 1) / 2.0
    full_base_x = 2
    scale = float(np.clip(base_distance_scale, 0.05, 1.0))
    base_x = full_base_x if scale >= 0.999 else int(round(midpoint_x - (midpoint_x - full_base_x) * scale))
    base_x = max(1, min(width // 2 - 1, base_x))
    flag_x = min(width // 2 - 1, base_x + 1)
    fmap.blue_base = (base_x, height // 2)
    fmap.red_base = mirror_pos(fmap.blue_base, width, height)
    fmap.blue_flag = (flag_x, height // 2)
    fmap.red_flag = mirror_pos(fmap.blue_flag, width, height)
    fmap.blue_spawn = (2, height // 2 + 2 if height // 2 + 2 < height - 1 else height // 2 - 2)
    fmap.red_spawn = mirror_pos(fmap.blue_spawn, width, height)

    reserved = {
        fmap.blue_base,
        fmap.red_base,
        fmap.blue_flag,
        fmap.red_flag,
        fmap.blue_spawn,
        fmap.red_spawn,
    }
    for pos in list(reserved):
        reserved.update(neighbors4(pos))
    for pos in reserved:
        if 0 < pos[0] < width - 1 and 0 < pos[1] < height - 1:
            tiles[pos[1], pos[0]] = GROUND
    tiles[fmap.blue_base[1], fmap.blue_base[0]] = BASE_BLUE
    tiles[fmap.red_base[1], fmap.red_base[0]] = BASE_RED

    def place_pair(pos: Pos, kind: str) -> None:
        other = mirror_pos(pos, width, height)
        if pos in reserved or other in reserved or pos == other:
            return
        if tiles[pos[1], pos[0]] != GROUND or tiles[other[1], other[0]] != GROUND:
            return
        tiles[pos[1], pos[0]] = kind
        tiles[other[1], other[0]] = kind

    interior = [(x, y) for y in range(2, height - 2) for x in range(2, width // 2)]
    rng.shuffle(interior)
    tree_pairs = max(10, (width * height) // 28)
    rock_pairs = max(5, (width * height) // 55)
    bush_pairs = max(8, (width * height) // 38)

    for pos in interior[:tree_pairs]:
        place_pair(pos, TREE)
    for pos in interior[tree_pairs : tree_pairs + rock_pairs]:
        place_pair(pos, ROCK)
    for pos in interior[tree_pairs + rock_pairs : tree_pairs + rock_pairs + bush_pairs]:
        place_pair(pos, BUSH)

    tree_id = 0
    for y in range(height):
        for x in range(width):
            if tiles[y, x] == TREE:
                pos = (x, y)
                boundary = x in (0, width - 1) or y in (0, height - 1)
                climbable = bool(climbing and (not boundary) and (rng.random() < 0.55))
                tree_height = int(rng.integers(2, max_tree_height + 1))
                fmap.trees[tree_id] = Tree(tree_id, pos, tree_height, climbable)
                fmap.tree_at[pos] = tree_id
                tree_id += 1

    # Each side gets a tiny, discrete set of branch/leaf props that can cover
    # its own flag tile or sit on adjacent legal staging tiles. No physics.
    if foliage:
        foliage_id = 0
        for team, flag in (("blue", fmap.blue_flag), ("red", fmap.red_flag)):
            legal = [flag] + [p for p in neighbors4(flag) if fmap.in_bounds(p) and not fmap.is_blocked_ground(p)]
            homes = [p for p in legal[1:] if p != (fmap.blue_base if team == "blue" else fmap.red_base)]
            for home in homes[:3]:
                fmap.foliage[foliage_id] = Foliage(
                    id=foliage_id,
                    home_pos=home,
                    pos=home,
                    team=team,
                    legal_positions=legal,
                )
                foliage_id += 1

    bx, by = fmap.red_base
    fmap.red_patrol = [
        fmap.red_base,
        (max(1, bx - 2), by),
        (max(1, bx - 2), max(1, by - 3)),
        (max(1, bx - 2), min(height - 2, by + 3)),
    ]
    return fmap
