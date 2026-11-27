"""A small walled room, baked as a tileset, for the lighting tests.

The room is a 6 metre square of brick walls with an oak floor, a plaster roof and a plaster pillar
at each corner. It is closed, so the sun that falls on the roof and the south wall does not reach
its inside. :class:`RoomLayer` gives each octree cell the parts whose centres it holds, so a world
of depth 0 is one tile and a world of depth 1 is the root with four quarters, each holding a pillar.
"""
from __future__ import annotations

from typing import Any

import numpy as np
from OpenGLContext.context import Context
from OpenGLContext.loaders.gltf.writer import SceneNode
from OpenGLContext.scenegraph import basenodes, surfaces
from OpenGLContext.scenegraph.pbrmesh import PBRMesh
from OpenGLContext.testing.scenes import drawn_image

from OpenGLContext_editor.bake.bounds import BoundingBox
from OpenGLContext_editor.bake.driver import bake_world

#: Texels on a side of a part's maps: enough to read as brick, small enough for a suite.
TEXTURE = 64

#: Where the room's parts are (name, size, centre) and what they are made of.
PARTS = (
    ('floor', (8.0, 0.2, 8.0), (0.0, -0.1, 0.0), 'oak'),
    ('roof', (8.0, 0.2, 8.0), (0.0, 3.1, 0.0), 'plaster'),
    ('north', (6.6, 3.0, 0.3), (0.0, 1.5, -3.15), 'brick'),
    ('south', (6.6, 3.0, 0.3), (0.0, 1.5, 3.15), 'brick'),
    ('west', (0.3, 3.0, 6.0), (-3.15, 1.5, 0.0), 'brick'),
    ('east', (0.3, 3.0, 6.0), (3.15, 1.5, 0.0), 'brick'),
    ('pillar-nw', (0.5, 3.0, 0.5), (-3.3, 1.5, -3.3), 'plaster'),
    ('pillar-ne', (0.5, 3.0, 0.5), (3.3, 1.5, -3.3), 'plaster'),
    ('pillar-sw', (0.5, 3.0, 0.5), (-3.3, 1.5, 3.3), 'plaster'),
    ('pillar-se', (0.5, 3.0, 0.5), (3.3, 1.5, 3.3), 'plaster'),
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


def room_lights(_world: Any = None) -> list[Any]:
    """A pale sky and a sun from the south, 30 degrees up: the roof and the south wall are lit, the north wall is not."""
    return [
        basenodes.Background(skyColor=[(0.55, 0.7, 1.0), (0.9, 0.93, 1.0)], skyAngle=[1.5],
                             groundColor=[(0.3, 0.27, 0.22)], groundAngle=[]),
        basenodes.DirectionalLight(direction=(0.0, -0.5, -0.85), color=(1.0, 0.95, 0.85),
                                   intensity=2.0, shadows=True),
    ]


def render(children: list[Any], position: tuple[float, float, float], orientation: tuple[float, ...],
           size: tuple[int, int] = (160, 120), **definition: Any) -> np.ndarray:
    """One frame of ``children`` seen from ``position``, drawn in an offscreen context: ``(H, W, 3)`` uint8."""
    nodes = [*children, basenodes.NavigationInfo(headlight=False, type=['NONE']),
             basenodes.Viewpoint(position=position, orientation=orientation)]

    class Frame(Context):
        windowSystemName = 'offscreen'
        renderer = 'pbr'
        profile = 'core'

        def OnInit(self) -> None:
            self.sg = basenodes.sceneGraph(children=nodes)

    with Frame(size=size, **definition) as context:
        context.OnDraw(force=1)
        return drawn_image(context)
