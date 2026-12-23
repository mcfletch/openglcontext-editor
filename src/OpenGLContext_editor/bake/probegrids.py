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

import contextlib
import copy
import math
import os
import posixpath
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from OpenGLContext import atomicfiles, windowsystem
from OpenGLContext.context import Context
from OpenGLContext.loaders import gltf, probegridfile
from OpenGLContext.loaders.gltf import hooks
from OpenGLContext.passes import probegridbake
from OpenGLContext.scenegraph.basenodes import sceneGraph
from OpenGLContext.scenegraph.lightprobegrid import LightProbeGrid
from OpenGLContext.scenegraph.probegridhooks import KIND
from OpenGLContext.scenegraph.tilesterrain import TilesTerrain
from OpenGLContext.viewer.environment import horizon_background
from OpenGLContext.viewer.sceneviewer import ViewerContext

from OpenGLContext_editor.bake import glbdocument
from OpenGLContext_editor.bake.lighting import (
    Skipped,
    Target,
    Targets,
    balanced,
    content_path,
    find_targets,
    record_lighting,
    run_in_processes,
)

__all__ = [
    'DEFAULT_MAX_PROBES', 'DEFAULT_SPACING', 'DIRECTORY', 'NODE_NAME', 'GridPlan', 'ProbeBakeResult',
    'adopt_grid', 'bake_probe_grids', 'clear_grid_data', 'grid_node', 'place_grid', 'plan_probe_grids', 'record_grids',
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

#: What a data file's name ends with while the bake is running.
STAGING = '.baking'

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


def grid_node(document: dict[str, Any]) -> dict[str, Any] | None:
    """The node :func:`place_grid` made in ``document``, or None."""
    for node in document.get('nodes', ()):
        if _ours(node):
            found: dict[str, Any] = node
            return found
    return None


def place_grid(document: dict[str, Any], plan: GridPlan) -> None:
    """Make ``document`` (a glTF document's JSON) hold the grid's node, named for its files.

    A node this function made earlier is changed in place; any other node is left alone.
    """
    adopt_grid(document, {'name': NODE_NAME, 'translation': list(plan.center),
                          'extensions': {hooks.EXTENSION: plan.hook()}})


def adopt_grid(document: dict[str, Any], node: dict[str, Any]) -> None:
    """Put a grid node (one :func:`grid_node` found in another document) in ``document``'s default scene."""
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


@dataclass
class ProbeBakeResult:
    """What :func:`bake_probe_grids` wrote: the grids, the tiles left out, and the bytes of data files."""

    plans: list[GridPlan]
    skipped: list[Skipped] = field(default_factory=list)
    bytes_written: int = 0

    def summary(self) -> str:
        """One line a command prints."""
        return '%d grids, %d probes, %.2f MB, %d tiles skipped' % (
            len(self.plans), sum(plan.probes for plan in self.plans), self.bytes_written / (1024 * 1024),
            len(self.skipped))


#: Reports each probe of each tile: the tile's document, probes done of the tile's total.
Progress = Callable[[str, int, int], None]


def _default_lights(_world: Any) -> list[Any]:
    """The sky and the engine viewer's sun and fill, which a world with no lights of its own is baked under."""
    return [horizon_background(), *ViewerContext.defaultLights(1000.0)]


def bake_probe_grids(source: str, *, spacing: float = DEFAULT_SPACING, max_probes: int = DEFAULT_MAX_PROBES,
                     margin: float = 0.0, visibility: bool = True, bias: float | None = None,
                     intensity: float | None = None, leaves_only: bool = True,
                     size: int = probegridbake.SIZE, bounces: int = probegridbake.BOUNCES,
                     window: tuple[int, int] = (64, 64), scene: Callable[[Any], list[Any]] | None = None,
                     progress: Progress | None = None, jobs: int = 1) -> ProbeBakeResult:
    """Bake a light-probe grid for each tile of the world at ``source`` and record it.

    ``source`` is a tileset, the directory of one, or a glTF document (:func:`~OpenGLContext_editor.bake.lighting.find_targets`).
    The grids are planned by :func:`plan_probe_grids` from ``spacing``, ``max_probes``, ``margin``,
    ``visibility``, ``bias`` and ``intensity``; ``leaves_only`` bakes the finest tiles alone.
    ``size`` is the width of a probe's capture in texels, ``bounces`` how many times each grid is baked
    (the engine's :func:`~OpenGLContext.passes.probegridbake.bake_probe_grid`), and ``window`` the
    offscreen context's size in pixels, which a streamed world's level of detail is chosen against.
    ``scene(world)`` answers the nodes that light the world; the default is a sky, a sun and a fill.
    ``jobs`` bakes the tiles in that many processes, each with an offscreen context of its own, which is what a
    baker held by the Python of its draws, not the GPU, gains from; ``scene`` is then a module-level function.

    Each tile's data files are written beside their final names as its grid is baked and moved into
    place once every grid is done, then the tile documents and the tileset are rewritten. A tile
    therefore never loads another tile's new grid while the world streams past the probes; a
    document that already held grid data is emptied first, so it does not light the captures, and put
    back with its old files if the bake fails. ``RuntimeError`` where the machine has no offscreen GL.
    """
    found = find_targets(source, leaves_only)
    plans = plan_probe_grids(found, spacing, max_probes, margin, visibility, bias, intensity)
    result = ProbeBakeResult(plans, found.skipped)
    if not plans:
        return result
    unavailable = windowsystem.probe(windowsystem.offscreenName())
    if unavailable is not None:
        raise RuntimeError('no offscreen GL context to bake in: %s' % (unavailable,))
    originals = []
    for plan in plans:
        held = glbdocument.read_document(content_path(found.directory, plan.content))
        if grid_node(held.json) is None:
            continue
        before = copy.deepcopy(held)
        if clear_grid_data(held.json):
            originals.append(before)
            glbdocument.write_document(held)
    staged: list[tuple[str, str]] = []
    try:
        if jobs > 1 and len(plans) > 1:
            result.bytes_written = _bake_in_processes(found, plans, size, bounces, window, scene or _default_lights,
                                                      progress, staged, jobs)
        else:
            result.bytes_written = _bake(found, plans, size, bounces, window, scene or _default_lights, progress,
                                         staged)
    except BaseException:
        for held in originals:
            glbdocument.write_document(held)
        for temporary, _final in staged:
            _remove(temporary)
        for plan in plans:
            for name in (plan.irradiance, plan.visibility):
                if name is not None:
                    _remove(content_path(found.directory, name) + STAGING)
        raise
    for temporary, final in staged:
        os.replace(temporary, final)
    for plan in plans:
        held = glbdocument.read_document(content_path(found.directory, plan.content))
        place_grid(held.json, plan)
        glbdocument.write_document(held)
    if found.tileset is not None:
        record_grids(found.tileset, plans)
    return result


def _bake_chunk(job: tuple[Targets, list[GridPlan], int, int, tuple[int, int], Callable[[Any], list[Any]]]
                ) -> tuple[int, list[tuple[str, str]]]:
    """:func:`_bake` for one process's plans: the bytes written and the staged files."""
    found, plans, size, bounces, window, scene = job
    staged: list[tuple[str, str]] = []
    return _bake(found, plans, size, bounces, window, scene, None, staged), staged


def _bake_in_processes(found: Targets, plans: list[GridPlan], size: int, bounces: int, window: tuple[int, int],
                       scene: Callable[[Any], list[Any]], progress: Progress | None,
                       staged: list[tuple[str, str]], jobs: int) -> int:
    """Bake ``plans`` in ``jobs`` processes, the dearest grids dealt out first; the bytes written."""
    chunks = [[plans[i] for i in chosen] for chosen in balanced([math.prod(plan.counts) for plan in plans], jobs)]

    def finished(index: int, answer: tuple[int, list[tuple[str, str]]]) -> None:
        staged.extend(answer[1])
        if progress is not None:
            for plan in chunks[index]:
                progress(plan.content, 1, 1)

    answers = run_in_processes(_bake_chunk, [(found, chunk, size, bounces, window, scene) for chunk in chunks],
                               jobs, finished)
    return sum(answer[0] for answer in answers)


def _bake(found: Targets, plans: list[GridPlan], size: int, bounces: int, window: tuple[int, int],
          scene: Callable[[Any], list[Any]], progress: Progress | None,
          staged: list[tuple[str, str]]) -> int:
    """Bake every plan in one offscreen context; the bytes of the files written, which are added to ``staged``."""
    terrain = TilesTerrain(found.tileset, workers=2) if found.tileset is not None else None
    world: Any = terrain if terrain is not None else gltf.load_gltf(
        content_path(found.directory, plans[0].content)).group
    grid = LightProbeGrid()
    lights = scene(world)

    class Baker(Context):
        api = 'gl'   # the engine's bake passes draw with desktop OpenGL
        windowSystemName = 'offscreen'
        renderer = 'pbr'
        profile = 'core'

        def OnInit(self) -> None:
            self.sg = sceneGraph(children=[*lights, world, grid])

    def stream(eye: tuple[float, float, float]) -> None:
        if terrain is not None:
            terrain.update_for_camera(np.asarray(eye, 'd'), window[1])
            terrain.wait_for_loads(timeout=5.0)

    written = 0
    try:
        with Baker(size=window, ibl='full') as context:
            for plan in plans:
                grid.center = list(plan.center)
                grid.size = list(plan.size)
                grid.resolution = [float(count) for count in plan.counts]
                if plan.bias is not None:
                    grid.bias = plan.bias
                baked = probegridbake.bake_probe_grid(
                    context, grid, size=size, bounces=bounces,
                    before_frame=stream,
                    progress=_reporter(progress, plan.content))
                written += _write(found.directory, plan, baked, staged)
    finally:
        if terrain is not None:
            terrain.shutdown()
    return written


def _reporter(progress: Progress | None, name: str) -> Callable[[int, int], None] | None:
    """``progress`` as the engine's ``(done, total)`` callback for the tile ``name``."""
    if progress is None:
        return None

    def report(done: int, total: int) -> None:
        progress(name, done, total)
    return report


def _write(directory: str, plan: GridPlan, baked: probegridbake.ProbeGridBake,
           staged: list[tuple[str, str]]) -> int:
    """Write the grid's data files beside their names, each added to ``staged`` as (written, final); their size in bytes."""
    files = [(plan.irradiance, probegridfile.encode_irradiance(plan.counts, baked.coefficients))]
    if plan.visibility is not None:
        files.append((plan.visibility, probegridfile.encode_visibility(plan.counts, baked.tiles)))
    for name, data in files:
        final = content_path(directory, name)
        os.makedirs(os.path.dirname(final), exist_ok=True)
        staged.append((atomicfiles.write_bytes(final + STAGING, data), final))
    return sum(len(data) for _name, data in files)


def _remove(path: str) -> None:
    with contextlib.suppress(FileNotFoundError):
        os.remove(path)
