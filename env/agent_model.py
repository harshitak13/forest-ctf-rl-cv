"""Shared low-poly agent model used by both teams."""

from __future__ import annotations

import math
from typing import Iterable, Tuple

from panda3d.core import (
    Geom,
    GeomNode,
    GeomTriangles,
    GeomVertexData,
    GeomVertexFormat,
    GeomVertexWriter,
    NodePath,
)


def make_agent_model(name: str = "agent") -> NodePath:
    """Create one tile-proportionate body mesh for every blue/red agent.

    Keeping agent geometry here prevents per-team scale drift. The returned
    model is centered on its local origin and should be positioned at
    ``(tile_x + 0.5, tile_y + 0.5, 0.45 + 0.65 * height_level)``.
    """
    return make_ellipsoid(name, 0.22, 0.22, 0.38, 8, 6)


def make_cylinder(name: str, radius: float, height: float, segments: int) -> NodePath:
    vertices: list[Tuple[float, float, float]] = []
    for z in (-height / 2, height / 2):
        for i in range(segments):
            angle = 2 * math.pi * i / segments
            vertices.append((math.cos(angle) * radius, math.sin(angle) * radius, z))
    vertices.append((0, 0, -height / 2))
    vertices.append((0, 0, height / 2))
    bottom_center = len(vertices) - 2
    top_center = len(vertices) - 1
    triangles = []
    for i in range(segments):
        j = (i + 1) % segments
        triangles.append((i, j, segments + j))
        triangles.append((i, segments + j, segments + i))
        triangles.append((bottom_center, j, i))
        triangles.append((top_center, segments + i, segments + j))
    return make_mesh(name, vertices, triangles)


def make_ellipsoid(
    name: str,
    rx: float,
    ry: float,
    rz: float,
    segments: int,
    rings: int,
) -> NodePath:
    vertices: list[Tuple[float, float, float]] = []
    for ring in range(rings + 1):
        phi = math.pi * ring / rings
        z = math.cos(phi) * rz
        ring_radius = math.sin(phi)
        for seg in range(segments):
            theta = 2 * math.pi * seg / segments
            vertices.append((math.cos(theta) * ring_radius * rx, math.sin(theta) * ring_radius * ry, z))
    triangles = []
    for ring in range(rings):
        for seg in range(segments):
            a = ring * segments + seg
            b = ring * segments + (seg + 1) % segments
            c = (ring + 1) * segments + seg
            d = (ring + 1) * segments + (seg + 1) % segments
            triangles.append((a, c, d))
            triangles.append((a, d, b))
    return make_mesh(name, vertices, triangles)


def make_mesh(
    name: str,
    vertices: Iterable[Tuple[float, float, float]],
    triangles: Iterable[Tuple[int, int, int]],
) -> NodePath:
    vdata = GeomVertexData(name, GeomVertexFormat.getV3(), Geom.UHStatic)
    writer = GeomVertexWriter(vdata, "vertex")
    for vertex in vertices:
        writer.addData3(*vertex)
    prim = GeomTriangles(Geom.UHStatic)
    for tri in triangles:
        prim.addVertices(*tri)
    prim.closePrimitive()
    geom = Geom(vdata)
    geom.addPrimitive(prim)
    node = GeomNode(name)
    node.addGeom(geom)
    return NodePath(node)
