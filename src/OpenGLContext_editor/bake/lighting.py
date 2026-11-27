"""What a lighting bake works on: the glTF documents of a world and the box each one occupies.

:func:`find_targets` reads a 3D Tiles ``tileset.json`` (or the directory that holds one) and answers a
:class:`Target` for each tile that has glTF content, with the tile's bounds in the engine's Y-up frame.
A ``.glb`` or ``.gltf`` document is one target, bounded by what it draws. Tiles the stages cannot work
on (a transform, a geodetic region, content that is not glTF or leaves the world's directory) are
listed with the reason in :attr:`Targets.skipped`, so a bake says what it left out.

By default a tile that has finer tiles beneath it is not a target: the finer tiles cover its ground
and replace it where the camera is near, and a grid or lightmap of the coarse tile would be a second
copy of the same light. ``leaves_only=False`` makes every tile a target.

The module has no GL; it is the planning that :mod:`~OpenGLContext_editor.bake.probegrids` and
:mod:`~OpenGLContext_editor.bake.lightmaps` share.
"""
from __future__ import annotations

import json
import multiprocessing
import os
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import unquote

import numpy as np
from OpenGLContext import atomicfiles
from OpenGLContext.loaders import gltf
from OpenGLContext.passes.lightmapcapture import scene_shapes
from OpenGLContext.scenegraph.meshdata import geometry_arrays

from OpenGLContext_editor.bake.bounds import BoundingBox

__all__ = ['Skipped', 'Target', 'Targets', 'balanced', 'box_from_tiles', 'content_path', 'find_targets', 'record_lighting',
           'run_in_processes', 'sky_only', 'tileset_name']

#: The tileset a directory is baked from.
tileset_name = 'tileset.json'

#: The deepest chain of external tilesets followed, which stops a tileset that names itself.
MAXIMUM_NESTING = 8

_GLTF = ('.glb', '.gltf')


@dataclass(frozen=True)
class Target:
    """A document to light: ``content`` is its path relative to the world's directory, ``/`` separated."""

    content: str
    bounds: BoundingBox

    @property
    def stem(self) -> str:
        """The document's file name without its extension, which names the files baked for it."""
        return os.path.splitext(os.path.basename(self.content))[0]


@dataclass(frozen=True)
class Skipped:
    """A tile the stages leave alone, with ``reason`` in a sentence."""

    content: str
    reason: str


@dataclass
class Targets:
    """The documents of a world: where it is (``directory``, and ``tileset`` where it has one)."""

    directory: str
    tileset: str | None
    targets: list[Target] = field(default_factory=list)
    skipped: list[Skipped] = field(default_factory=list)


def box_from_tiles(box: Any) -> BoundingBox:
    """The Y-up box enclosing a 3D Tiles ``box`` volume (a centre and three half-axes, Z up).

    The inverse of :meth:`BoundingBox.tiles_box`; axes that are not aligned are enclosed.
    """
    numbers = np.asarray(box, dtype='d').reshape(4, 3)
    centre = numbers[0]
    half = np.abs(numbers[1:]).sum(axis=0)
    return BoundingBox.centred((centre[0], centre[2], -centre[1]), (half[0], half[2], half[1]))


def content_path(directory: str, uri: str) -> str:
    """The file ``uri`` names under ``directory``; ``ValueError`` where it leaves the directory."""
    if '://' in uri or uri.startswith(('data:', '/', '\\')):
        raise ValueError('%r is not a file under the world\'s directory' % (uri,))
    path = os.path.normpath(os.path.join(directory, *unquote(uri).split('/')))
    root = os.path.abspath(directory)
    if os.path.commonpath([root, os.path.abspath(path)]) != root:
        raise ValueError('%r leaves the world\'s directory' % (uri,))
    return path


def find_targets(source: str, leaves_only: bool = True) -> Targets:
    """The documents of the world at ``source``: a tileset, the directory of one, or a glTF document.

    ``FileNotFoundError`` where ``source`` is not there or a directory has no ``tileset.json``;
    ``ValueError`` for a document that draws nothing.
    """
    if os.path.isdir(source):
        source = os.path.join(source, tileset_name)
        if not os.path.exists(source):
            raise FileNotFoundError('%s: the directory holds no %s' % (os.path.dirname(source), tileset_name))
    if not os.path.exists(source):
        raise FileNotFoundError(source)
    directory = os.path.dirname(os.path.abspath(source))
    if source.lower().endswith(_GLTF):
        return Targets(directory, None, [Target(os.path.basename(source), _document_bounds(source))])
    found = Targets(directory, source)
    with open(source, encoding='utf-8') as handle:
        document = json.load(handle)
    _visit(document.get('root') or {}, directory, directory, found, leaves_only, set(), 0, False)
    return found


def _document_bounds(path: str) -> BoundingBox:
    """The box a glTF document draws in, from its shapes' triangles placed in the world."""
    scene = gltf.load_gltf(path)
    boxes = []
    for shape, matrix in scene_shapes(scene.group):
        arrays = geometry_arrays(shape.geometry)
        if arrays is not None and len(arrays.attributes['POSITION']):
            points = arrays.attributes['POSITION'].astype('d') @ matrix[:3, :3] + matrix[3, :3]
            boxes.append(BoundingBox.of_points(points))
    box = BoundingBox.joined(boxes)
    if box is None:
        raise ValueError('%s draws nothing: it has no triangles to light' % (path,))
    return box


def _contents(tile: dict[str, Any]) -> Iterator[str]:
    entries = list(tile.get('contents') or [])
    if tile.get('content'):
        entries.append(tile['content'])
    for entry in entries:
        uri = entry.get('uri', entry.get('url')) if isinstance(entry, dict) else None
        if isinstance(uri, str) and uri:
            yield uri


def _bounds(volume: dict[str, Any]) -> BoundingBox | None:
    if 'box' in volume:
        return box_from_tiles(volume['box'])
    if 'sphere' in volume:
        x, y, z, radius = (float(value) for value in volume['sphere'])
        return BoundingBox.centred((x, z, -y), (radius, radius, radius))
    return None


def _visit(tile: dict[str, Any], root: str, here: str, found: Targets, leaves_only: bool,
           seen: set[str], depth: int, moved: bool) -> int:
    """Add ``tile``'s targets and its descendants'; how many of them there are."""
    moved = moved or _moved(tile.get('transform'))
    count = 0
    for child in tile.get('children') or ():
        count += _visit(child, root, here, found, leaves_only, seen, depth, moved)
    for uri in _contents(tile):
        count += _content(uri, tile, root, here, found, leaves_only, seen, depth, moved, count)
    return count


def _moved(transform: Any) -> bool:
    return transform is not None and not np.allclose(np.asarray(transform, dtype='d').reshape(4, 4), np.identity(4))


def _content(uri: str, tile: dict[str, Any], root: str, here: str, found: Targets, leaves_only: bool,
             seen: set[str], depth: int, moved: bool, finer: int) -> int:
    try:
        path = content_path(here, uri)
    except ValueError:
        found.skipped.append(Skipped(uri, 'the content is outside the world\'s directory'))
        return 0
    name = os.path.relpath(path, root).replace(os.sep, '/')
    if path.lower().endswith('.json'):
        if depth >= MAXIMUM_NESTING or name in seen or not os.path.exists(path):
            found.skipped.append(Skipped(name, 'the external tileset is missing or nested too deeply'))
            return 0
        seen.add(name)
        with open(path, encoding='utf-8') as handle:
            document = json.load(handle)
        return _visit(document.get('root') or {}, root, os.path.dirname(path), found, leaves_only,
                      seen, depth + 1, moved)
    if not path.lower().endswith(_GLTF):
        found.skipped.append(Skipped(name, 'the content is not glTF (%s)' % (os.path.splitext(name)[1],)))
        return 0
    if moved:
        found.skipped.append(Skipped(name, 'the tile or a tile above it has a transform'))
        return 0
    bounds = _bounds(tile.get('boundingVolume') or {})
    if bounds is None:
        found.skipped.append(Skipped(name, 'the bounding volume is a region or absent, which only a box or sphere is baked for'))
        return 0
    if name in seen:
        return 1
    seen.add(name)
    if leaves_only and finer:
        return 1
    found.targets.append(Target(name, bounds))
    return 1


def record_lighting(tileset: str, key: str, entries: list[dict[str, Any]]) -> None:
    """Add ``entries`` to ``extras.lighting[key]`` of the tileset at ``tileset``.

    The entries name what a bake wrote for each tile, so a release step that ships a world's files
    finds them in the tileset. An entry replaces the one for the same ``content`` that a bake before
    it recorded, and entries for other tiles are kept; other keys of ``extras`` and ``extras.lighting``
    are kept too.
    """
    with open(tileset, encoding='utf-8') as handle:
        document = json.load(handle)
    held = document.setdefault('extras', {}).setdefault('lighting', {})
    replaced = {entry['content'] for entry in entries}
    held[key] = [entry for entry in held.get(key, ()) if entry.get('content') not in replaced] + entries
    atomicfiles.write_text(tileset, json.dumps(document, separators=(',', ':')))


#: The environment variables that set how many threads the numerical libraries start, each held to one in a baking process.
THREAD_LIMITS = ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS')


def sky_only(_world: Any) -> list[Any]:
    """The nodes that light a bake with the sky alone, for a world whose sun and lamps are drawn live."""
    from OpenGLContext.viewer.environment import horizon_background  # noqa: PLC0415 kept with its use
    return [horizon_background()]


def balanced(costs: Sequence[float], workers: int) -> list[list[int]]:
    """The indices of ``costs`` dealt to ``workers`` lists, the dearest first to whichever list holds least.

    Empty lists are dropped, so there are at most as many as there are costs.
    """
    lists: list[list[int]] = [[] for _ in range(max(1, int(workers)))]
    load = [0.0] * len(lists)
    for index in sorted(range(len(costs)), key=lambda i: -float(costs[i])):
        target = load.index(min(load))
        lists[target].append(index)
        load[target] += float(costs[index])
    return [chosen for chosen in lists if chosen]


def run_in_processes(function: Callable[[Any], Any], arguments: Sequence[Any], workers: int,
                     done: Callable[[int, Any], None] | None = None) -> list[Any]:
    """``function(argument)`` for each of ``arguments``, in as many as ``workers`` processes; the answers in order.

    The processes are started, not forked, so each opens a GL context of its own, and ``function`` and
    the arguments are pickled: a module-level function and plain data. ``done(index, answer)`` is
    called in this process as each finishes. One that raises ends the run with its error.
    """
    # NumPy's BLAS starts a spinning thread for every core in each process: with several processes the spinners take the
    # cores the draws need, and a bake that wants one core burns ten. The processes inherit these.
    for name in THREAD_LIMITS:
        os.environ.setdefault(name, '1')  # noqa: TID251 numerical libraries read these as they load, in the processes started below
    with ProcessPoolExecutor(max_workers=max(1, min(int(workers), len(arguments))),
                             mp_context=multiprocessing.get_context('spawn')) as pool:
        futures = {pool.submit(function, argument): index for index, argument in enumerate(arguments)}
        answers: list[Any] = [None] * len(arguments)
        for future in as_completed(futures):
            index = futures[future]
            answers[index] = future.result()
            if done is not None:
                done(index, answers[index])
    return answers
