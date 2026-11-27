"""A small walled room, baked as a tileset, for the lighting tests.

The room is a 6 metre square of brick walls with a door gap in the south wall, an oak floor and
a plaster roof, so the sun reaches the floor outside it and not inside. :class:`RoomLayer`
gives each octree cell the parts whose centres it holds, so a world of depth 0 is one tile and a
world of depth 1 is the root with four quarters.
"""
from __future__ import annotations

import numpy as np
from OpenGLContext.loaders.gltf.writer import SceneNode
from OpenGLContext.scenegraph import basenodes, surfaces
from OpenGLContext.scenegraph.pbrmesh import PBRMesh

from OpenGLContext_editor.bake.bounds import BoundingBox
from OpenGLContext_editor.bake.driver import bake_world

#: Texels on a side of a part's maps: enough to read as brick, small enough for a suite.
TEXTURE = 64

#: Where the room's parts are (name, size, centre) and what they are made of.
PARTS = (
    ('floor', (8.0, 0.2, 8.0), (0.0, -0.1, 0.0), 'oak'),
    ('roof', (8.0, 0.2, 8.0), (0.0, 3.1, 0.0), 'plaster'),
    ('north', (6.6, 3.0, 0.3), (0.0, 1.5, -3.15), 'brick'),
    ('south-west', (2.7, 3.0, 0.3), (-1.95, 1.5, 3.15), 'brick'),
    ('south-east', (2.7, 3.0, 0.3), (1.95, 1.5, 3.15), 'brick'),
    ('west', (0.3, 3.0, 6.0), (-3.15, 1.5, 0.0), 'brick'),
    ('east', (0.3, 3.0, 6.0), (3.15, 1.5, 0.0), 'brick'),
)

EXTENT = BoundingBox((-4.0, -0.2, -4.0), (4.0, 3.2, 4.0))


def _maps(kind: str) -> surfaces.Maps:
    return {'brick': surfaces.brick, 'oak': surfaces.wood, 'plaster': surfaces.plaster}[kind](TEXTURE)


def part_node(name: str, size: tuple[float, float, float], centre: tuple[float, float, float],
              kind: str) -> SceneNode:
    """One part as a node of the tile: a block of ``kind``'s maps, placed at ``centre``."""
    geometry = surfaces.block(size, repeat=0.5)
    material = surfaces.pbr_material(_maps(kind), relief=2.0, metallic=0.0, roughness=0.9)
    mesh = PBRMesh(positions=geometry.positions, normals=geometry.normals,
                   texcoords=geometry.texcoords, tangents=geometry.tangents,
                   indices=geometry.indices,
                   appearance=basenodes.Appearance(material=material))
    return SceneNode(mesh=mesh, name=name, translation=centre)


class RoomLayer:
    """The room, a part to the cell that holds its centre."""

    name = 'room'

    def bounds(self) -> BoundingBox:
        return EXTENT

    def content(self, region: BoundingBox, error: float) -> list[SceneNode]:  # noqa: ARG002 Layer.content protocol
        centres = np.array([centre for _name, _size, centre, _kind in PARTS])
        held = region.holds(centres)
        return [part_node(*part) for part, mine in zip(PARTS, held, strict=True) if mine]


def bake_room(directory: str, depth: int = 0):
    """Bake the room into ``directory`` as a tileset ``depth`` levels deep."""
    return bake_world([RoomLayer()], directory, depth=depth, bounds=EXTENT)
