"""Light-probe grids baked for a world: one grid a tile, sized to the tile.

A character or a vehicle has no lightmap coordinates, and a
:class:`~OpenGLContext.scenegraph.lightprobegrid.LightProbeGrid` lights it from the probes around
it (``OpenGLContext/docs/probegrid.rst``). This module bakes a grid for each tile of a world
(:func:`bake_probe_grids`) and records it so the engine loads it with the tile:

* the grid's two data files, :mod:`OpenGLContext.loaders.probegridfile`'s ``OGPG`` layout, are written
  under ``probegrids/`` beside the tile's document;
* the tile's glTF document gains a node at the grid's centre tagged with the ``probegrid`` kind of
  ``OGLC_hook`` (:mod:`OpenGLContext.scenegraph.probegridhooks`), naming the files;
* the tileset's ``extras.lighting.probeGrids`` lists each grid with its files.

:func:`plan_probe_grids` and the functions that edit a document have no GL. The bake opens the world
in an offscreen context and calls the engine's
:func:`~OpenGLContext.passes.probegridbake.bake_probe_grid`; ``oglc-bake-probes`` is the command.
"""
from __future__ import annotations

import math
import posixpath
from dataclasses import dataclass
from typing import Any

from OpenGLContext.loaders import probegridfile
from OpenGLContext.loaders.gltf import hooks
from OpenGLContext.scenegraph.probegridhooks import KIND

from OpenGLContext_editor.bake.lighting import Target, Targets, record_lighting

__all__ = [
    'DEFAULT_MAX_PROBES', 'DEFAULT_SPACING', 'DIRECTORY', 'NODE_NAME', 'GridPlan', 'clear_grid_data',
    'place_grid', 'plan_probe_grids', 'record_grids',
]

#: Where a tile's data files are written, in the directory of its document.
DIRECTORY = 'probegrids'

#: What the node that carries a grid is called in a tile's document.
NODE_NAME = 'LightProbeGrid'

#: Metres between probes where a bake is not told otherwise.
DEFAULT_SPACING = 4.0

#: The most probes one tile's grid holds where a bake is not told otherwise: 1.3 MB of data with
#: visibility records.
DEFAULT_MAX_PROBES = 4096

#: How much a spacing grows each time a grid has more probes than it may.
_WIDEN = 1.1


@dataclass(frozen=True)
class GridPlan:
    """The grid of one tile: where it is, how many probes it holds and the files it is kept in.

    ``irradiance`` and ``visibility`` are paths relative to the world's directory; ``visibility`` is
    None where the grid has no distance records. ``bias`` and ``intensity`` are the node's fields where
    they are not the engine's defaults.
    """

    target: Target
    center: tuple[float, float, float]
    size: tuple[float, float, float]
    counts: tuple[int, int, int]
    irradiance: str
    visibility: str | None
    bias: float | None = None
    intensity: float | None = None

    @property
    def content(self) -> str:
        """The tile's document, relative to the world's directory."""
        return self.target.content

    @property
    def probes(self) -> int:
        """How many probes the grid holds."""
        return self.counts[0] * self.counts[1] * self.counts[2]

    @property
    def spacing(self) -> tuple[float, float, float]:
        """Metres between neighbouring probes along each axis; the box's size where an axis has one probe."""
        return (self.size[0] / max(1, self.counts[0] - 1),
                self.size[1] / max(1, self.counts[1] - 1),
                self.size[2] / max(1, self.counts[2] - 1))

    def hook(self) -> dict[str, Any]:
        """The ``OGLC_hook`` block that loads as this grid, its files named from the tile's own directory."""
        directory = posixpath.dirname(self.content)
        block: dict[str, Any] = {'kind': KIND, 'size': list(self.size), 'resolution': list(self.counts)}
        if self.bias is not None:
            block['bias'] = self.bias
        if self.intensity is not None:
            block['intensity'] = self.intensity
        block['irradiance'] = posixpath.relpath(self.irradiance, directory or '.')
        if self.visibility is not None:
            block['visibility'] = posixpath.relpath(self.visibility, directory or '.')
        return block

    def record(self) -> dict[str, Any]:
        """The entry the tileset's ``extras.lighting.probeGrids`` holds for this grid."""
        entry: dict[str, Any] = {'content': self.content, 'center': list(self.center),
                                 'size': list(self.size), 'resolution': list(self.counts),
                                 'irradiance': self.irradiance}
        if self.visibility is not None:
            entry['visibility'] = self.visibility
        return entry


def _counts(size: tuple[float, float, float], spacing: float, limit: int) -> tuple[int, int, int]:
    """Probes along each axis at about ``spacing``, the spacing widened until there are at most ``limit``."""
    while True:
        counts = tuple(max(1, int(round(extent / spacing)) + 1) for extent in size)
        if counts[0] * counts[1] * counts[2] <= limit:
            return counts[0], counts[1], counts[2]
        spacing *= _WIDEN


def plan_probe_grids(targets: Targets, spacing: float = DEFAULT_SPACING, max_probes: int = DEFAULT_MAX_PROBES,
                     margin: float = 0.0, visibility: bool = True, bias: float | None = None,
                     intensity: float | None = None) -> list[GridPlan]:
    """A :class:`GridPlan` for each target: its bounds grown by ``margin`` metres, a probe every ``spacing`` metres.

    A grid is widened in spacing until it holds at most ``max_probes`` probes. ``visibility`` plans the
    distance records that keep a probe behind a wall from lighting a surface in front of it.
    ``ValueError`` for a spacing that is not a positive number, a negative margin, or a probe limit
    the engine's files cannot hold (:data:`~OpenGLContext.loaders.probegridfile.MAXIMUM_PROBES`).
    """
    if not (math.isfinite(spacing) and spacing > 0.0):
        raise ValueError('the probe spacing is a positive number of metres, not %r' % (spacing,))
    if not (math.isfinite(margin) and margin >= 0.0):
        raise ValueError('the margin is a number of metres from 0, not %r' % (margin,))
    if not 1 <= max_probes <= probegridfile.MAXIMUM_PROBES:
        raise ValueError('a grid holds 1 to %d probes, not %r' % (probegridfile.MAXIMUM_PROBES, max_probes))
    found = []
    for target in targets.targets:
        box = target.bounds.expanded(margin)
        size = (float(box.size[0]), float(box.size[1]), float(box.size[2]))
        centre = box.center
        directory = posixpath.join(posixpath.dirname(target.content), DIRECTORY)
        found.append(GridPlan(
            target, (float(centre[0]), float(centre[1]), float(centre[2])), size,
            _counts(size, spacing, max_probes),
            posixpath.join(directory, target.stem + '.irradiance.ogpg'),
            posixpath.join(directory, target.stem + '.visibility.ogpg') if visibility else None,
            bias, intensity))
    return found


def _ours(node: dict[str, Any]) -> bool:
    block = (node.get('extensions') or {}).get(hooks.EXTENSION)
    return node.get('name') == NODE_NAME and isinstance(block, dict) and block.get('kind') == KIND


def place_grid(document: dict[str, Any], plan: GridPlan) -> None:
    """Make ``document`` (a glTF document's JSON) hold the grid's node, named for its files.

    A node this function made earlier is changed in place; any other node is left alone.
    """
    node = {'name': NODE_NAME, 'translation': list(plan.center),
            'extensions': {hooks.EXTENSION: plan.hook()}}
    nodes = document.setdefault('nodes', [])
    for index, held in enumerate(nodes):
        if _ours(held):
            nodes[index] = node
            break
    else:
        nodes.append(node)
        scenes = document.setdefault('scenes', [{'nodes': []}])
        scene = scenes[document.setdefault('scene', 0)]
        scene.setdefault('nodes', []).append(len(nodes) - 1)
    used = document.setdefault('extensionsUsed', [])
    if hooks.EXTENSION not in used:
        used.append(hooks.EXTENSION)


def clear_grid_data(document: dict[str, Any]) -> bool:
    """Take the file names out of the grid node :func:`place_grid` made; whether there was one.

    The node stays, so the tile loads with an empty grid, which lights nothing.
    """
    cleared = False
    for node in document.get('nodes', ()):
        if _ours(node):
            block = node['extensions'][hooks.EXTENSION]
            cleared = ('irradiance' in block or 'visibility' in block) or cleared
            block.pop('irradiance', None)
            block.pop('visibility', None)
    return cleared


def record_grids(tileset: str, plans: list[GridPlan]) -> None:
    """List ``plans`` in the tileset's ``extras.lighting.probeGrids``, replacing an earlier list."""
    record_lighting(tileset, 'probeGrids', [plan.record() for plan in plans])
