"""Baking light-probe grids into a world, reading the world back through the engine, and looking at it (GL).

Each bake runs in an offscreen context on whatever the machine renders with, so the grids are small.
"""
import glob
import json
import os
import shutil

import numpy as np
import pytest
from OpenGLContext import windowsystem
from OpenGLContext.loaders import gltf, probegridfile
from OpenGLContext.loaders.tiles3d.tileset import build_runtime_tileset
from OpenGLContext.scenegraph.lightprobegrid import LightProbeGrid

from OpenGLContext_editor.bake import glbdocument, probegrids
from tests.lighting_world import bake_room, render, room_lights

#: Probe captures this wide, one bounce, a probe every two metres: seconds on a software rasteriser.
FAST = dict(spacing=2.0, size=24, bounces=1, scene=room_lights)


def grids_of(path):
    """Every :class:`LightProbeGrid` of the glTF document at ``path``, with the translation of the node that holds it."""
    scene = gltf.load_gltf(path)
    found = []

    def walk(node, offset):
        here = np.asarray(offset) + np.asarray(getattr(node, 'translation', (0, 0, 0)), 'd')
        if isinstance(node, LightProbeGrid):
            found.append((node, tuple(offset)))
        for child in getattr(node, 'children', None) or []:
            walk(child, here)
    walk(scene.group, (0.0, 0.0, 0.0))
    return found


@pytest.fixture(scope='module')
def baked(tmp_path_factory):
    directory = str(tmp_path_factory.mktemp('room'))
    bake_room(directory)
    ticks = []
    result = probegrids.bake_probe_grids(directory, progress=lambda name, done, total: ticks.append((name, done, total)),
                                         **FAST)
    return directory, result, ticks


def test_the_data_files_hold_a_probe_each_and_nothing_is_left_half_written(baked):
    directory, result, _ticks = baked
    plan, = result.plans
    irradiance = probegridfile.decode(open(os.path.join(directory, plan.irradiance), 'rb').read())
    visibility = probegridfile.decode(open(os.path.join(directory, plan.visibility), 'rb').read())
    assert irradiance.kind == probegridfile.IRRADIANCE and visibility.kind == probegridfile.VISIBILITY
    assert irradiance.counts == visibility.counts == plan.counts == (5, 3, 5)
    assert np.isfinite(irradiance.values).all() and np.isfinite(visibility.values).all()
    assert result.bytes_written == sum(os.path.getsize(os.path.join(directory, name))
                                       for name in (plan.irradiance, plan.visibility))
    assert glob.glob(os.path.join(directory, '**', '*' + probegrids.STAGING), recursive=True) == []


def test_each_probe_is_reported_as_it_is_captured(baked):
    _directory, result, ticks = baked
    assert ticks == [('t_0_0_0.glb', done, result.plans[0].probes) for done in range(1, 76)]


def test_the_tile_loads_with_a_filled_grid_at_the_tiles_centre(baked):
    directory, result, _ticks = baked
    plan, = result.plans
    (grid, where), = grids_of(os.path.join(directory, plan.content))
    assert grid.filled and grid.visibility_tiles is not None
    assert grid.counts == plan.counts
    assert tuple(grid.size) == pytest.approx(plan.size)
    assert where == pytest.approx(plan.center)


def test_probes_inside_the_closed_room_are_darker_than_the_probes_outside_it(baked):
    directory, result, _ticks = baked
    plan, = result.plans
    (grid, _where), = grids_of(os.path.join(directory, plan.content))
    inside = grid.layout.index(2, 1, 2)
    outside = grid.layout.index(0, 2, 0)
    ambient = grid.coefficients[:, 0].mean(axis=1)
    assert ambient[inside] < 0.5 * ambient[outside]


def test_the_tileset_names_the_grid_and_still_parses(baked):
    directory, result, _ticks = baked
    with open(os.path.join(directory, 'tileset.json')) as handle:
        document = json.load(handle)
    assert document['extras']['lighting']['probeGrids'] == [result.plans[0].record()]
    runtime = build_runtime_tileset(document, base_uri=directory + os.sep, recenter=True)
    assert [tile.content_uri for tile in runtime.root.iter_tiles()]


def _inside_and_outside(directory, **definition):
    """The mean of a band of the north wall seen from inside the room and from outside it."""
    def seen(position, orientation):
        scene = gltf.load_gltf(os.path.join(directory, 't_0_0_0.glb'))
        frame = render([*room_lights(), scene.group], position, orientation, ibl='full', **definition)
        return float(frame[35:85].mean())
    return seen((0.0, 1.5, 2.6), (0, 1, 0, 0)), seen((0.0, 1.5, -9.0), (0, 1, 0, np.pi))


def test_the_baked_grid_darkens_the_wall_the_sun_does_not_reach(baked):
    """Environment light reaches both faces of the north wall alike; the grid knows the inside is shut in."""
    directory, _result, _ticks = baked
    lit_inside, lit_outside = _inside_and_outside(directory, probeGrid=True)
    flat_inside, flat_outside = _inside_and_outside(directory, probeGrid=False)
    assert lit_inside < 0.6 * lit_outside
    assert flat_inside > 0.8 * flat_outside


def test_a_second_bake_replaces_the_first_and_is_not_lit_by_it(tmp_path):
    bake_room(str(tmp_path))
    first = probegrids.bake_probe_grids(str(tmp_path), **dict(FAST, spacing=4.0))
    held = []

    def watching(name, done, total):  # noqa: ARG001 progress protocol
        document = glbdocument.read_document(str(tmp_path / name)).json
        held.append([node['extensions']['OGLC_hook'] for node in document['nodes']
                     if node.get('name') == probegrids.NODE_NAME])

    second = probegrids.bake_probe_grids(str(tmp_path), progress=watching, **dict(FAST, spacing=8.0))
    assert first.plans[0].counts == (3, 2, 3) and second.plans[0].counts == (2, 1, 2)
    assert held and all('irradiance' not in hooks[0] for hooks in held)
    document = glbdocument.read_document(str(tmp_path / 't_0_0_0.glb')).json
    named = [node for node in document['nodes'] if node.get('name') == probegrids.NODE_NAME]
    assert len(named) == 1 and named[0]['extensions']['OGLC_hook']['resolution'] == [2, 1, 2]
    (grid, _where), = grids_of(str(tmp_path / 't_0_0_0.glb'))
    assert grid.filled and grid.counts == (2, 1, 2)


def test_a_bake_that_fails_leaves_the_world_as_it_was(tmp_path):
    bake_room(str(tmp_path))
    probegrids.bake_probe_grids(str(tmp_path), **dict(FAST, spacing=4.0))
    names = ['t_0_0_0.glb', 'tileset.json', 'probegrids/t_0_0_0.irradiance.ogpg',
             'probegrids/t_0_0_0.visibility.ogpg']
    before = {name: (tmp_path / name).read_bytes() for name in names}

    def stop(_name, done, _total):
        if done == 3:
            raise RuntimeError('stopped')

    with pytest.raises(RuntimeError, match='stopped'):
        probegrids.bake_probe_grids(str(tmp_path), progress=stop, **dict(FAST, spacing=8.0))
    assert {name: (tmp_path / name).read_bytes() for name in names} == before
    assert glob.glob(str(tmp_path / '**' / ('*' + probegrids.STAGING)), recursive=True) == []


def test_every_finest_tile_gets_a_grid_sized_to_it(tmp_path):
    bake_room(str(tmp_path), depth=1)
    result = probegrids.bake_probe_grids(str(tmp_path), **dict(FAST, spacing=4.0))
    assert len(result.plans) == 4
    centres = set()
    for plan in result.plans:
        (grid, where), = grids_of(str(tmp_path / plan.content))
        assert grid.filled and grid.counts == plan.counts
        centres.add(tuple(round(v, 3) for v in where))
        assert (tmp_path / plan.irradiance).exists()
    assert len(centres) == 4
    with open(tmp_path / 'tileset.json') as handle:
        assert len(json.load(handle)['extras']['lighting']['probeGrids']) == 4
    assert grids_of(str(tmp_path / 't_0_0_0.glb')) == []


def test_a_glb_document_is_baked_in_place(tmp_path):
    bake_room(str(tmp_path / 'world'))
    document = tmp_path / 'room.glb'
    shutil.copy(tmp_path / 'world' / 't_0_0_0.glb', document)
    result = probegrids.bake_probe_grids(str(document), **dict(FAST, spacing=4.0))
    (grid, _where), = grids_of(str(document))
    assert grid.filled and grid.counts == result.plans[0].counts
    assert (tmp_path / 'probegrids' / 'room.irradiance.ogpg').exists()


def test_a_machine_with_no_offscreen_gl_is_told_so_and_nothing_is_written(tmp_path, monkeypatch):
    bake_room(str(tmp_path))
    before = (tmp_path / 't_0_0_0.glb').read_bytes()
    monkeypatch.setattr(windowsystem, 'offscreenName', lambda _platform=None: 'no-such-window-system')
    with pytest.raises(RuntimeError, match='offscreen'):
        probegrids.bake_probe_grids(str(tmp_path), **FAST)
    assert (tmp_path / 't_0_0_0.glb').read_bytes() == before
    assert not (tmp_path / 'probegrids').exists()


def test_a_world_with_nothing_to_bake_is_returned_without_a_context(tmp_path, monkeypatch):
    bake_room(str(tmp_path))
    with open(tmp_path / 'tileset.json') as handle:
        document = json.load(handle)
    document['root']['content'] = {'uri': 'tile.b3dm'}
    (tmp_path / 'tileset.json').write_text(json.dumps(document))
    monkeypatch.setattr(windowsystem, 'offscreenName', lambda _platform=None: 'no-such-window-system')
    result = probegrids.bake_probe_grids(str(tmp_path), **FAST)
    assert result.plans == [] and len(result.skipped) == 1
    assert 'skipped' in result.summary()


def test_tiles_baked_in_two_processes_have_the_grids_a_single_process_makes(tmp_path):
    alone, together = tmp_path / 'alone', tmp_path / 'together'
    for directory in (alone, together):
        bake_room(str(directory), depth=1)
    heard = []
    one = probegrids.bake_probe_grids(str(alone), **dict(FAST, spacing=4.0))
    two = probegrids.bake_probe_grids(str(together), jobs=2, progress=lambda *held: heard.append(held[0]),
                                      **dict(FAST, spacing=4.0))
    assert len(two.plans) == len(one.plans) == 4
    assert sorted(heard) == sorted(plan.content for plan in two.plans)
    for plan in one.plans:
        first = probegridfile.decode((alone / plan.irradiance).read_bytes())
        second = probegridfile.decode((together / plan.irradiance).read_bytes())
        assert second.counts == first.counts
        assert np.allclose(second.values, first.values, atol=2e-3)
    assert not glob.glob(str(together / '**' / '*.baking'), recursive=True)
