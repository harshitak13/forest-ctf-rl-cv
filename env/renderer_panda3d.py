"""Panda3D offscreen renderer for the forest CTF environment."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np

# Force fully headless Panda3D rendering before any ShowBase/pipe init.
# TinyOffscreenGraphicsPipe needs no X11 or OpenGL driver.
from panda3d.core import loadPrcFileData
loadPrcFileData("", "\n".join([
    "window-type offscreen",
    "load-display p3tinydisplay",
    "aux-display p3tinydisplay",
    "framebuffer-hardware 0",
    "framebuffer-software 1",
]))

from direct.showbase.ShowBase import ShowBase
from panda3d.core import (
    AmbientLight,
    CardMaker,
    DirectionalLight,
    Fog,
    FrameBufferProperties,
    GraphicsPipe,
    LColor,
    NodePath,
    PNMImage,
    Texture,
    WindowProperties,
)

from .map_gen import BASE_BLUE, BASE_RED, BUSH, ROCK, TREE, ForestMap, Pos
from .opponent import AgentState, BASE_VISIBILITY_RADIUS, visibility_radius_for_height
from .agent_model import make_agent_model, make_cylinder, make_ellipsoid, make_mesh


class Panda3DRenderer:
    """Small procedural scene rendered to a texture-backed offscreen buffer.

    Uses p3tinydisplay (pure software) so no X11 / Xvfb is required on
    headless GPU servers.
    """

    def __init__(self, width: int = 128, height: int = 128):
        self.width = width
        self.height = height
        self.base = ShowBase(windowType="offscreen")
        self.base.disableMouse()
        self.root = NodePath("forest-root")
        self.root.reparentTo(self.base.render)
        self.texture = Texture()
        props = WindowProperties.size(width, height)
        fb_props = FrameBufferProperties()
        fb_props.setRgbColor(True)
        fb_props.setDepthBits(24)
        self.buffer = self.base.graphicsEngine.makeOutput(
            self.base.pipe,
            "ctf-forest-buffer",
            -2,
            fb_props,
            props,
            GraphicsPipe.BFRefuseWindow,
            self.base.win.getGsg() if self.base.win else None,
            self.base.win,
        )
        if self.buffer is None:
            self.buffer = self.base.win.makeTextureBuffer("ctf-forest-buffer", width, height)
        self.buffer.setClearColor(LColor(0.42, 0.62, 0.82, 1))
        if self.base.win is not None:
            self.base.win.setClearColor(LColor(0.42, 0.62, 0.82, 1))
        self.buffer.addRenderTexture(self.texture, self.base.win.RTMCopyRam)
        self.camera = self.base.makeCamera(self.buffer)
        self.camera.reparentTo(self.root)
        self.camera.node().getLens().setFov(84)
        self.camera.node().getLens().setNearFar(0.08, 80)
        self.tile_nodes: list[NodePath] = []
        self.dynamic = NodePath("dynamic")
        self.dynamic.reparentTo(self.root)
        self._setup_lights()

    def close(self) -> None:
        self.base.destroy()

    def build_static_scene(self, fmap: ForestMap) -> None:
        for node in self.tile_nodes:
            node.removeNode()
        self.tile_nodes.clear()
        self.dynamic.removeNode()
        self.dynamic = NodePath("dynamic")
        self.dynamic.reparentTo(self.root)

        for y in range(fmap.height):
            for x in range(fmap.width):
                self._make_ground_tile(x, y)

        for y in range(fmap.height):
            for x in range(fmap.width):
                tile = fmap.tiles[y, x]
                pos = (x + 0.5, y + 0.5, 0)
                if tile == TREE:
                    tree_id = fmap.tree_at[(x, y)]
                    tree = fmap.trees[tree_id]
                    self._make_tree(pos, tree.height, tree.climbable)
                elif tile == ROCK:
                    self._make_rock(pos)
                elif tile == BUSH:
                    self._make_bush(pos)
                elif tile == BASE_BLUE:
                    self._make_base(pos, (0.05, 0.18, 0.85, 1))
                elif tile == BASE_RED:
                    self._make_base(pos, (0.85, 0.05, 0.05, 1))

    def render_observations(
        self,
        fmap: ForestMap,
        blues: List[AgentState],
        reds: List[AgentState],
        blue_flag_home: bool,
        red_flag_home: bool,
        blue_flag_covered: bool,
        red_flag_covered: bool,
        base_visibility_radius: int = BASE_VISIBILITY_RADIUS,
    ) -> tuple[np.ndarray, ...]:
        frames = []
        for observer_index, observer in enumerate(blues):
            if observer.active:
                frames.append(
                    self.render_frame(
                        fmap,
                        observer,
                        blues,
                        reds,
                        blue_flag_home,
                        red_flag_home,
                        blue_flag_covered,
                        red_flag_covered,
                        base_visibility_radius,
                        hide_blue_index=observer_index,
                    )
                )
            else:
                frames.append(np.zeros((self.height, self.width, 3), dtype=np.uint8))
        return tuple(frames)

    def render_frame(
        self,
        fmap: ForestMap,
        observer: AgentState,
        blues: List[AgentState],
        reds: List[AgentState],
        blue_flag_home: bool,
        red_flag_home: bool,
        blue_flag_covered: bool,
        red_flag_covered: bool,
        base_visibility_radius: int = BASE_VISIBILITY_RADIUS,
        hide_blue_index: Optional[int] = None,
    ) -> np.ndarray:
        self.dynamic.removeNode()
        self.dynamic = NodePath("dynamic")
        self.dynamic.reparentTo(self.root)

        if blue_flag_home and not blue_flag_covered:
            self._make_flag(fmap.blue_flag, (0.05, 0.18, 1.0, 1))
        if red_flag_home and not red_flag_covered:
            self._make_flag(fmap.red_flag, (1.0, 0.03, 0.03, 1))
        for foliage in fmap.foliage.values():
            self._make_foliage(foliage.pos)
        for index, blue in enumerate(blues):
            if blue.active and index != hide_blue_index:
                self._make_agent(blue, (0.1, 0.25, 1.0, 1))
        for red in reds:
            if red.active:
                self._make_agent(red, (1.0, 0.08, 0.05, 1))
        self._place_camera(observer)
        self._apply_camera_fog(observer, base_visibility_radius)

        self.base.graphicsEngine.renderFrame()
        self.root.clearFog()
        fast = self._read_texture_fast()
        if fast is not None:
            return fast
        image = PNMImage()
        self.texture.store(image)
        arr = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        for y in range(self.height):
            for x in range(self.width):
                r, g, b = image.getXel(x, y)
                arr[y, x] = [int(r * 255), int(g * 255), int(b * 255)]
        return arr

    # Set to False to force the original (slow, per-pixel) PNMImage readback.
    FAST_READBACK = True

    def _read_texture_fast(self) -> Optional[np.ndarray]:
        """Vectorized texture readback; identical pixels to the PNMImage loop.

        Panda3D stores RAM images bottom-up, so rows are flipped to match the
        top-down ``PNMImage.getXel`` convention used by the original loop.
        """
        if not self.FAST_READBACK:
            return None
        try:
            data = self.texture.getRamImageAs("RGB")
            if not data or len(data) != self.width * self.height * 3:
                return None
            arr = np.frombuffer(bytes(data), dtype=np.uint8).reshape(self.height, self.width, 3)
            return np.ascontiguousarray(arr[::-1])
        except Exception:
            return None

    def _setup_lights(self) -> None:
        ambient = AmbientLight("ambient")
        ambient.setColor(LColor(0.42, 0.42, 0.38, 1))
        self.root.attachNewNode(ambient)
        self.root.setLight(self.root.find("**/ambient"))
        sun = DirectionalLight("sun")
        sun.setColor(LColor(0.85, 0.82, 0.72, 1))
        sun_np = self.root.attachNewNode(sun)
        sun_np.setHpr(-35, -55, 0)
        self.root.setLight(sun_np)

    def _make_ground_tile(self, x: int, y: int) -> None:
        node = make_mesh(
            "grass-tile",
            [(x, y, 0), (x + 1, y, 0), (x + 1, y + 1, 0), (x, y + 1, 0)],
            [(0, 1, 2), (0, 2, 3), (2, 1, 0), (3, 2, 0)],
        )
        node.reparentTo(self.root)
        variation = ((x * 17 + y * 31 + (x * y) * 7) % 11 - 5) / 100.0
        stripe = 0.025 if (x + 2 * y) % 5 == 0 else 0.0
        r = max(0.06, min(0.20, 0.12 + variation * 0.45))
        g = max(0.28, min(0.56, 0.39 + variation + stripe))
        b = max(0.08, min(0.22, 0.12 + variation * 0.35))
        node.setColor(r, g, b, 1)
        self.tile_nodes.append(node)

    def _make_tree(self, pos: Tuple[float, float, float], height: int, climbable: bool) -> None:
        trunk_height = 0.9 + 0.32 * height
        trunk = make_cylinder("trunk", 0.18, trunk_height, 10)
        trunk.reparentTo(self.root)
        trunk.setPos(pos[0], pos[1], trunk_height / 2)
        trunk.setColor(0.34, 0.18, 0.08, 1)
        self.tile_nodes.append(trunk)
        for i in range(2):
            canopy = make_ellipsoid("canopy", 0.52 + i * 0.08, 0.52 + i * 0.08, 0.33, 8, 6)
            canopy.reparentTo(self.root)
            canopy.setPos(pos[0], pos[1], 1.1 + 0.28 * height + i * 0.28)
            canopy.setColor((0.07, 0.36, 0.12, 1) if climbable else (0.05, 0.25, 0.08, 1))
            self.tile_nodes.append(canopy)

    def _make_rock(self, pos: Tuple[float, float, float]) -> None:
        rock = make_ellipsoid("rock", 0.45, 0.35, 0.25, 7, 5)
        rock.reparentTo(self.root)
        rock.setPos(pos[0], pos[1], 0.25)
        rock.setColor(0.37, 0.38, 0.35, 1)
        self.tile_nodes.append(rock)

    def _make_bush(self, pos: Tuple[float, float, float]) -> None:
        for dx, dy in ((-0.16, 0), (0.12, 0.11), (0.08, -0.15)):
            bush = make_ellipsoid("bush", 0.28, 0.24, 0.2, 7, 5)
            bush.reparentTo(self.root)
            bush.setPos(pos[0] + dx, pos[1] + dy, 0.22)
            bush.setColor(0.04, 0.32, 0.11, 1)
            self.tile_nodes.append(bush)

    def _make_base(self, pos: Tuple[float, float, float], color: Tuple[float, float, float, float]) -> None:
        x, y, z = pos
        r = 0.42
        node = make_mesh(
            "base",
            [(x - r, y - r, z + 0.012), (x + r, y - r, z + 0.012), (x + r, y + r, z + 0.012), (x - r, y + r, z + 0.012)],
            [(0, 1, 2), (0, 2, 3), (2, 1, 0), (3, 2, 0)],
        )
        node.reparentTo(self.root)
        node.setColor(*color)
        self.tile_nodes.append(node)

    def _make_flag(self, pos: Pos, color: Tuple[float, float, float, float]) -> None:
        x, y = pos[0] + 0.5, pos[1] + 0.5
        pole = make_cylinder("flag-pole", 0.035, 0.84, 8)
        pole.reparentTo(self.dynamic)
        pole.setPos(x - 0.12, y, 0.42)
        pole.setColor(0.8, 0.75, 0.6, 1)
        cm = CardMaker("flag")
        cm.setFrame(0, 0.42, -0.18, 0.18)
        flag = self.dynamic.attachNewNode(cm.generate())
        flag.setPos(x - 0.1, y, 0.78)
        flag.setHpr(90, 0, 0)
        flag.setColor(*color)

    def _make_foliage(self, pos: Pos) -> None:
        x, y = pos[0] + 0.5, pos[1] + 0.5
        # Movable foliage is low cover, not a tree canopy. Keep it below the
        # first-person eye line so covered flags are obscured without making
        # the scene read as upside-down trees.
        for dx, dy, dz in ((0, 0, 0.24), (0.18, 0.08, 0.31), (-0.12, -0.1, 0.28)):
            leaf = make_ellipsoid("movable-foliage", 0.26, 0.22, 0.14, 7, 5)
            leaf.reparentTo(self.dynamic)
            leaf.setPos(x + dx, y + dy, dz)
            leaf.setColor(0.03, 0.42, 0.13, 1)

    def _make_agent(self, agent: AgentState, color: Tuple[float, float, float, float]) -> None:
        body = make_agent_model("agent")
        body.reparentTo(self.dynamic)
        z = 0.45 + 0.65 * agent.height_level
        body.setPos(agent.x + 0.5, agent.y + 0.5, z)
        body.setColor(*color)

    def _place_camera(self, agent: AgentState) -> None:
        dx, dy = YAW_TO_VEC[agent.yaw % len(YAW_TO_VEC)]
        z = 0.82 + 0.65 * agent.height_level
        self.camera.setPos(agent.x + 0.5 - dx * 0.52, agent.y + 0.5 - dy * 0.52, z)
        self.camera.lookAt(agent.x + 0.5 + dx * 4.0, agent.y + 0.5 + dy * 4.0, z + 0.08)

    def _apply_camera_fog(self, agent: AgentState, base_visibility_radius: int) -> None:
        """Apply depth-aware Panda3D fog using the shared gameplay radius.

        Option A: Panda3D linear Fog. The fog is attached per rendered camera
        frame, so each blue agent gets an independent soft distance falloff.
        The center of the falloff uses the same height-extended radius helper
        used by opponent visibility checks.
        """
        radius = float(visibility_radius_for_height(agent.height_level, base_visibility_radius))
        fog = Fog("agent-visibility-fog")
        fog.setColor(0.06, 0.075, 0.065)
        fog.setLinearRange(max(0.5, radius * 0.55), max(1.0, radius * 0.98))
        self.root.setFog(fog)


YAW_TO_VEC: Dict[int, Tuple[int, int]] = {
    0: (0, -1),
    1: (1, -1),
    2: (1, 0),
    3: (1, 1),
    4: (0, 1),
    5: (-1, 1),
    6: (-1, 0),
    7: (-1, -1),
}
