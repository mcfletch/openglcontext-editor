"""Lightmaps baked for the static shapes of a world's tiles.

A lightmap is a picture of the light arriving on a surface that never moves, read at every frame in
place of the lamps, shadow maps and bounced light that would otherwise be worked out
(``OpenGLContext/docs/lightmaps.rst``). :func:`bake_lightmaps` bakes one for each shape of each tile
through the engine's :func:`~OpenGLContext.passes.lightmapcapture.bake_lightmaps` and writes the tile
again with:

* a second set of texture coordinates (``TEXCOORD_1``) on each baked shape, laid out by the engine's
  baker where the shape has none, which splits vertices along the charts;
* a material of its own for each baked shape, carrying an ``OGLC_materials_lightmap`` extension whose
  two images (ambient, and the direction and colour of the strongest light) are embedded in the
  tile's ``.glb``.

The tile is read and written whole through the engine's loader and writer, so what the writer does not
carry is lost. :func:`unsupported_content` says which tiles are left alone for that reason: skinned or
animated content, instanced content, cameras, zones, sounds, level-of-detail chains and hooks. The
lamps of a tile (``KHR_lights_punctual``) are baked into its lightmaps and are not written back, which
keeps them from lighting a surface a second time. A probe grid the tile holds is kept.

Each tile is baked alone, in an offscreen context of its own with ``ibl='off'`` as the engine's guide
asks, lit by the nodes ``scene`` returns and the tile's own lamps. :func:`write_tile`,
:func:`unsupported_content` and :func:`record_lightmaps` have no GL; ``oglc-bake-lightmaps`` is the command.
"""
from __future__ import annotations

import contextlib
import os
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from OpenGLContext import windowsystem
from OpenGLContext.context import Context
from OpenGLContext.loaders import gltf
from OpenGLContext.loaders.gltf.writer import GLTFWriter, SceneNode
from OpenGLContext.passes import lightmapcapture
from OpenGLContext.scenegraph.basenodes import sceneGraph
from OpenGLContext.viewer.environment import horizon_background
from OpenGLContext.viewer.sceneviewer import ViewerContext
from vrml.node import NULL

from OpenGLContext_editor.bake import glbdocument, probegrids
from OpenGLContext_editor.bake.lighting import (
    Skipped,
    balanced,
    content_path,
    find_targets,
    record_lighting,
    run_in_processes,
)

__all__ = [
    'LightmapBakeResult', 'ShapeRecord', 'TileRecord', 'TileShape', 'bake_lightmaps', 'lamp_count',
    'record_lightmaps', 'unsupported_content', 'write_tile',
]

#: What a tile's document holds that a rewrite through the engine's writer does not carry.
_LOST_EXTENSIONS = ('EXT_mesh_gpu_instancing', 'MSFT_lod', 'KHR_audio_emitter', 'OGLC_zone')

#: Document-level lists a rewrite does not carry, with what each is called in a reason.
_LOST_LISTS = (('skins', 'skins'), ('animations', 'animations'), ('cameras', 'cameras'))


@dataclass(frozen=True)
class ShapeRecord:
    """One baked shape: its node's ``name``, the atlas's side in texels and whether the baker laid the atlas out."""

    name: str
    size: int
    generated: bool


@dataclass(frozen=True)
class TileRecord:
    """What a tile's rewrite holds: the baked shapes and how many lamps were baked into them and removed."""

    content: str
    shapes: Sequence[ShapeRecord]
    lamps: int = 0

    def record(self) -> dict[str, Any]:
        """The entry the tileset's ``extras.lighting.lightmaps`` holds for this tile."""
        return {'content': self.content, 'lamps': self.lamps,
                'shapes': [{'name': one.name, 'size': one.size, 'generated': one.generated}
                           for one in self.shapes]}


@dataclass
class LightmapBakeResult:
    """What :func:`bake_lightmaps` wrote: the tiles baked and the tiles left out, each with its reason."""

    tiles: list[TileRecord] = field(default_factory=list)
    skipped: list[Skipped] = field(default_factory=list)

    def summary(self) -> str:
        """One line a command prints."""
        return '%d tiles, %d lightmaps, %d tiles skipped' % (
            len(self.tiles), sum(len(tile.shapes) for tile in self.tiles), len(self.skipped))


@dataclass
class TileShape:
    """A shape of a rewritten tile: its node ``name``, ``geometry`` (a PBRMesh), ``appearance`` and
    the row-vector ``matrix`` that places it in the world."""

    name: str
    geometry: Any
    appearance: Any
    matrix: np.ndarray


def unsupported_content(document: dict[str, Any]) -> list[str]:
    """Why a tile's document cannot be rewritten without losing something; empty where it can."""
    reasons = []
    for key, name in _LOST_LISTS:
        if document.get(key):
            reasons.append('the document has %s' % (name,))
    for name in _LOST_EXTENSIONS:
        carried = name in (document.get('extensionsUsed') or ()) or any(
            name in (node.get('extensions') or {}) for node in document.get('nodes', ()))
        if carried:
            reasons.append('the document uses %s' % (name,))
    hooked = any(_hook_kind(node) not in (None, probegrids.KIND) for node in document.get('nodes', ()))
    if hooked:
        reasons.append('a node carries an OGLC_hook other than the probe grid')
    return reasons


def _hook_kind(node: dict[str, Any]) -> str | None:
    """The ``kind`` of the ``OGLC_hook`` a node carries, as an extension or as extras; None for none."""
    block = (node.get('extensions') or {}).get('OGLC_hook') or (node.get('extras') or {}).get('OGLC_hook')
    if isinstance(block, dict):
        return str(block.get('kind') or 'hook')
    if isinstance(block, str):
        return block
    return None


def lamp_count(document: dict[str, Any]) -> int:
    """How many ``KHR_lights_punctual`` lamps the document holds."""
    lights = ((document.get('extensions') or {}).get('KHR_lights_punctual') or {}).get('lights')
    return len(lights) if isinstance(lights, list) else 0


def write_tile(path: str, shapes: Sequence[TileShape], exposure: float | None = None) -> int:
    """Write ``shapes`` as the glb at ``path``, one node each, and return its size in bytes.

    A probe grid node the file already holds is put in the new one. ``exposure`` is the camera exposure the
    baked light is shown at, which goes in the glTF scene's ``extras.OGLC_exposure``; the scene's ``extras.OGLC_headlight``
    is false, since the tile carries its own light.
    """
    kept = None
    with contextlib.suppress(FileNotFoundError):
        kept = probegrids.grid_node(glbdocument.read_document(path).json)
    writer = GLTFWriter()
    for one in shapes:
        one.geometry.appearance = one.appearance
        writer.add_node(SceneNode(mesh=one.geometry, name=one.name,
                                  matrix=[float(value) for value in np.asarray(one.matrix).ravel()]))
    held = glbdocument.parse_document(path, writer.to_glb())
    if kept is not None:
        probegrids.adopt_grid(held.json, kept)
    scenes = held.json.setdefault('scenes', [{'nodes': list(range(len(shapes)))}])
    extras = scenes[held.json.get('scene', 0) or 0].setdefault('extras', {})
    extras['OGLC_headlight'] = False
    if exposure is not None:
        extras['OGLC_exposure'] = float(exposure)
    glbdocument.write_document(held)
    return os.path.getsize(path)


def record_lightmaps(tileset: str, records: Sequence[TileRecord]) -> None:
    """List ``records`` in the tileset's ``extras.lighting.lightmaps``, replacing the entries of the same tiles."""
    record_lighting(tileset, 'lightmaps', [record.record() for record in records])


#: Reports a tile's bake: the tile's document, the stage, and how far through it.
Progress = Callable[[str, str, int, int], None]


def _default_lights(_world: Any) -> list[Any]:
    """The sky and the engine viewer's sun and fill."""
    return [horizon_background(), *ViewerContext.defaultLights(1000.0)]


def _receives(shape: Any) -> bool:
    """Whether ``shape`` is drawn with a material that carries a lightmap."""
    return hasattr(getattr(shape.appearance, 'material', None), 'lightmap')


def bake_lightmaps(source: str, *, texels_per_unit: float = 16.0, max_size: int = 1024, size: int = 256,
                   bounces: int = 1, sample_step: int = 8, cube_size: int = 16, leaves_only: bool = True,
                   window: tuple[int, int] = (64, 64), scene: Callable[[Any], list[Any]] | None = None,
                   progress: Progress | None = None, jobs: int = 1, neighbours: float = 0.0) -> LightmapBakeResult:
    """Bake lightmaps for the shapes of each tile of the world at ``source`` and write the tiles again.

    ``source`` is a tileset, the directory of one, or a glTF document
    (:func:`~OpenGLContext_editor.bake.lighting.find_targets`; ``leaves_only`` is its option). The
    remaining options go to the engine's :func:`~OpenGLContext.passes.lightmapcapture.bake_lightmaps`:
    ``texels_per_unit``, ``max_size``, ``size``, ``bounces``, ``sample_step`` and ``cube_size``.
    ``scene(world)`` answers the nodes that light a tile, which the default makes a sky, a sun and a fill.
    ``window`` is the offscreen context's size in pixels. ``progress(tile, stage, done, total)`` reports
    the engine's stages. ``neighbours`` is how many metres around a tile the other tiles are loaded as well,
    to shadow it and shut the sky out of it: a tile baked alone is lit as if the world ended at its edge. ``jobs`` bakes the tiles in that many processes, each with an offscreen context of
    its own (``scene`` is then a module-level function, and ``progress`` hears only of each tile's ``'baked'``).

    A tile is written when its bake is done, so an error leaves the tiles before it baked and the
    ones after it as they were; the tileset lists the tiles baked. ``RuntimeError`` where the machine has
    no offscreen GL. Tiles left alone are in :attr:`LightmapBakeResult.skipped`.
    """
    found = find_targets(source, leaves_only)
    result = LightmapBakeResult(skipped=list(found.skipped))
    work = []
    for target in found.targets:
        path = content_path(found.directory, target.content)
        document = glbdocument.read_document(path).json
        reasons = unsupported_content(document)
        if reasons:
            result.skipped.append(Skipped(target.content, '; '.join(reasons)))
        else:
            near = [content_path(found.directory, other.content) for other in found.targets
                    if other is not target and neighbours > 0.0
                    and bool(np.all(other.bounds.minimum <= target.bounds.maximum + neighbours)
                             and np.all(other.bounds.maximum >= target.bounds.minimum - neighbours))]
            work.append((target.content, path, target.stem, lamp_count(document), near))
    if not work:
        return result
    unavailable = windowsystem.probe(windowsystem.offscreenName())
    if unavailable is not None:
        raise RuntimeError('no offscreen GL context to bake in: %s' % (unavailable,))
    options = dict(texels_per_unit=texels_per_unit, max_size=max_size, size=size, bounces=bounces,
                   sample_step=sample_step, cube_size=cube_size)
    try:
        if jobs > 1 and len(work) > 1:
            order = [i for chosen in balanced([os.path.getsize(item[1]) for item in work], jobs) for i in chosen]
            records = run_in_processes(
                _bake_tile_job, [(*work[i], scene or _default_lights, window, options) for i in order], jobs,
                (lambda index, _record: progress(work[order[index]][0], 'baked', 1, 1)) if progress is not None else None)
            for i, record in zip(order, records, strict=True):
                if record is None:
                    result.skipped.append(Skipped(work[i][0], 'no shape has a physical material to carry a lightmap'))
                else:
                    result.tiles.append(record)
            work = []
        for content, path, stem, lamps, near in work:
            def report(stage: str, done: int, total: int, content: str = content) -> None:
                if progress is not None:
                    progress(content, stage, done, total)

            record = _bake_tile(content, path, stem, lamps, scene or _default_lights, window, report, options, near)
            if record is None:
                result.skipped.append(Skipped(content, 'no shape has a physical material to carry a lightmap'))
            else:
                result.tiles.append(record)
    finally:
        if found.tileset is not None and result.tiles:
            record_lightmaps(found.tileset, result.tiles)
    return result


def _bake_tile_job(job: tuple[Any, ...]) -> TileRecord | None:
    """:func:`_bake_tile` for one process: ``(content, path, stem, lamps, neighbours, scene, window, options)``."""
    content, path, stem, lamps, near, scene, window, options = job
    return _bake_tile(content, path, stem, lamps, scene, window, lambda _stage, _done, _total: None, options, near)


def _bake_tile(content: str, path: str, stem: str, lamps: int, scene: Callable[[Any], list[Any]],
               window: tuple[int, int], report: Callable[[str, int, int], None],
               options: dict[str, Any], near: Sequence[str] = ()) -> TileRecord | None:
    """Bake and rewrite one tile; its record, or None where it has nothing to bake.

    The documents in ``near`` are loaded beside it, to shadow it and to shut the sky out of it; they are not baked.
    """
    loaded = gltf.load_gltf(path)
    placed = lightmapcapture.scene_shapes(loaded.group)
    receivers = [shape for shape, _matrix in placed if _receives(shape)]
    if not receivers:
        return None
    for shape in receivers:
        shape.appearance.material.lightmap = NULL
    lights = scene(loaded.group)

    class Baker(Context):
        api = 'gl'   # the engine's bake passes draw with desktop OpenGL
        windowSystemName = 'offscreen'
        renderer = 'pbr'
        profile = 'core'

        def OnInit(self) -> None:
            self.sg = sceneGraph(children=[*lights, loaded.group, *[gltf.load_gltf(other).group for other in near]])

    with Baker(size=window, ibl='off') as context:
        baked = lightmapcapture.bake_lightmaps(context, receivers, progress=report, **options)
        if not any(one.holds_light for one in baked):
            raise ValueError(
                '%s: every lightmap baked black. The tile holds %d lamp%s and the bake %d bounce%s; the sky, and the light of other '
                'shapes, reach a lightmap only through a bounce, so a bake of the sky alone needs --bounces 1 or more.'
                % (content, lamps, '' if lamps == 1 else 's', int(options.get('bounces', 0)),
                   '' if int(options.get('bounces', 0)) == 1 else 's'))
        for one in baked:
            one.install()
        exposure = lightmapcapture.metered_exposure(baked)
    atlas = {id(one.shape): one for one in baked}
    shapes, records = [], []
    for index, (shape, matrix) in enumerate(placed):
        name = '%s-%d' % (stem, index)
        shapes.append(TileShape(name, shape.geometry, shape.appearance, matrix))
        found = atlas.get(id(shape))
        if found is not None:
            records.append(ShapeRecord(name, int(found.texels.size), found.layout is not None))
    write_tile(path, shapes, exposure)
    return TileRecord(content, records, lamps)
