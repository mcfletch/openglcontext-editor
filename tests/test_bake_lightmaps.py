"""Baking lightmaps into a world's tiles, reading the tiles back through the engine and looking at them (GL).

The room's tile is baked at a few texels to the metre, which is coarse, and the checks are of what
a coarse lightmap still shows: the sunlit wall and the shadowed wall, lit by their lightmaps alone.
"""
import json
import os
import shutil

import numpy as np
import pytest
from OpenGLContext import windowsystem
from OpenGLContext.loaders import gltf
from OpenGLContext.passes.lightmapcapture import scene_shapes

from OpenGLContext_editor.bake import glbdocument, lightmaps, probegrids
from OpenGLContext_editor.bake.lighting import sky_only
from tests.lighting_world import PARTS, bake_room, render, room_lights

FAST = dict(texels_per_unit=3.0, size=32, bounces=0, sample_step=8, cube_size=8, scene=room_lights)

SOUTH = ((0.0, 1.5, 9.0), (0, 1, 0, 0))
NORTH = ((0.0, 1.5, -9.0), (0, 1, 0, np.pi))


def tile_scene(directory, name='t_0_0_0.glb'):
    return gltf.load_gltf(os.path.join(directory, name))


def wall_seen(directory, view, lit=False, name='t_0_0_0.glb'):
    """The mean of the middle of a frame of the tile seen from outside it, with no environment and, unless ``lit``, no lamps."""
    position, orientation = view
    lamps = room_lights()[1:] if lit else []
    frame = render([*lamps, tile_scene(directory, name).group], position, orientation, ibl='off')
    return float(frame[35:85, 50:110].mean())


@pytest.fixture(scope='module')
def worlds(tmp_path_factory):
    """The room before its bake, and after it."""
    before = str(tmp_path_factory.mktemp('before'))
    bake_room(before)
    after = str(tmp_path_factory.mktemp('after'))
    shutil.copytree(before, after, dirs_exist_ok=True)
    ticks = []
    result = lightmaps.bake_lightmaps(after, progress=lambda *held: ticks.append(held), **FAST)
    return before, after, result, ticks


def test_every_part_of_the_tile_is_baked_and_written_with_a_lightmap_and_a_second_set_of_coordinates(worlds):
    _before, after, result, _ticks = worlds
    tile, = result.tiles
    assert tile.content == 't_0_0_0.glb' and len(tile.shapes) == len(PARTS)
    assert all(one.generated and one.size > 8 for one in tile.shapes)
    shapes = scene_shapes(tile_scene(after).group)
    assert len(shapes) == len(PARTS)
    for shape, _matrix in shapes:
        lightmap = shape.appearance.material.lightmap
        assert lightmap.directional and lightmap.uvSet == 1
        assert shape.geometry.texcoords1 is not None
        assert len(shape.geometry.texcoords1) == len(shape.geometry.positions)


def test_the_stages_of_the_bake_are_reported_with_the_tile(worlds):
    _before, _after, _result, ticks = worlds
    assert ticks and all(held[0] == 't_0_0_0.glb' for held in ticks)
    assert {held[1] for held in ticks} >= {'direct'}


def test_the_tileset_lists_the_lightmaps_and_still_names_the_tile(worlds):
    _before, after, result, _ticks = worlds
    with open(os.path.join(after, 'tileset.json')) as handle:
        document = json.load(handle)
    assert document['extras']['lighting']['lightmaps'] == [result.tiles[0].record()]
    assert document['root']['content'] == {'uri': 't_0_0_0.glb'}


def test_the_sunlit_wall_is_lit_by_its_lightmap_and_the_shadowed_wall_is_not(worlds):
    before, after, _result, _ticks = worlds
    sunlit, shadowed = wall_seen(after, SOUTH), wall_seen(after, NORTH)
    bare = wall_seen(before, SOUTH)
    assert bare < 5.0
    assert sunlit > 5 * max(bare, 1.0)
    assert sunlit > 3 * shadowed


def test_the_baked_wall_is_about_as_bright_as_the_wall_lit_by_the_sun(worlds):
    before, after, _result, _ticks = worlds
    live = wall_seen(before, SOUTH, lit=True)
    assert wall_seen(after, SOUTH) == pytest.approx(live, rel=0.4)


def test_a_bounce_lights_the_wall_the_sun_does_not_reach(tmp_path, worlds):
    before, _after, _result, _ticks = worlds
    shutil.copytree(before, tmp_path, dirs_exist_ok=True)
    lightmaps.bake_lightmaps(str(tmp_path), **dict(FAST, bounces=1))
    direct = wall_seen(worlds[1], NORTH)
    bounced = wall_seen(str(tmp_path), NORTH)
    assert bounced > 1.5 * max(direct, 1.0)


def test_a_second_bake_keeps_the_layout_and_is_not_lit_by_the_first(worlds, tmp_path):
    _before, after, _result, _ticks = worlds
    shutil.copytree(after, tmp_path, dirs_exist_ok=True)
    again = lightmaps.bake_lightmaps(str(tmp_path), **FAST)
    assert len(again.tiles[0].shapes) == len(PARTS)
    assert not any(one.generated for one in again.tiles[0].shapes)
    assert wall_seen(str(tmp_path), SOUTH) == pytest.approx(wall_seen(after, SOUTH), rel=0.25)
    assert wall_seen(str(tmp_path), NORTH) == pytest.approx(wall_seen(after, NORTH), abs=6.0)


def test_a_probe_grid_the_tile_holds_is_kept(tmp_path):
    bake_room(str(tmp_path))
    probegrids.bake_probe_grids(str(tmp_path), spacing=8.0, size=16, bounces=1, scene=room_lights)
    lightmaps.bake_lightmaps(str(tmp_path), **FAST)
    document = glbdocument.read_document(str(tmp_path / 't_0_0_0.glb')).json
    assert probegrids.grid_node(document) is not None
    assert len(scene_shapes(tile_scene(str(tmp_path)).group)) == len(PARTS)


def test_every_finest_tile_is_baked_on_its_own(tmp_path):
    bake_room(str(tmp_path), depth=1)
    result = lightmaps.bake_lightmaps(str(tmp_path), **FAST)
    assert len(result.tiles) == 4
    assert sum(len(tile.shapes) for tile in result.tiles) == len(PARTS)
    for tile in result.tiles:
        assert all(shape.appearance.material.lightmap.directional
                   for shape, _matrix in scene_shapes(tile_scene(str(tmp_path), tile.content).group))


def test_a_tile_with_what_a_rewrite_would_lose_is_left_as_it_is_and_no_context_is_opened(tmp_path, monkeypatch):
    bake_room(str(tmp_path))
    path = str(tmp_path / 't_0_0_0.glb')
    held = glbdocument.read_document(path)
    held.json['cameras'] = [{'type': 'perspective', 'perspective': {'yfov': 1.0, 'znear': 0.1}}]
    glbdocument.write_document(held)
    before = (tmp_path / 't_0_0_0.glb').read_bytes()
    monkeypatch.setattr(windowsystem, 'offscreenName', lambda _platform=None: 'no-such-window-system')
    result = lightmaps.bake_lightmaps(str(tmp_path), **FAST)
    assert result.tiles == [] and 'cameras' in result.skipped[0].reason
    assert (tmp_path / 't_0_0_0.glb').read_bytes() == before
    assert 'skipped' in result.summary()


def test_a_machine_with_no_offscreen_gl_is_told_so_and_nothing_is_written(tmp_path, monkeypatch):
    bake_room(str(tmp_path))
    before = (tmp_path / 't_0_0_0.glb').read_bytes()
    monkeypatch.setattr(windowsystem, 'offscreenName', lambda _platform=None: 'no-such-window-system')
    with pytest.raises(RuntimeError, match='offscreen'):
        lightmaps.bake_lightmaps(str(tmp_path), **FAST)
    assert (tmp_path / 't_0_0_0.glb').read_bytes() == before


def test_a_glb_document_is_baked_in_place(tmp_path):
    bake_room(str(tmp_path / 'world'))
    document = tmp_path / 'room.glb'
    shutil.copy(tmp_path / 'world' / 't_0_0_0.glb', document)
    result = lightmaps.bake_lightmaps(str(document), **FAST)
    assert len(result.tiles[0].shapes) == len(PARTS)
    assert all(shape.appearance.material.lightmap.directional
               for shape, _matrix in scene_shapes(gltf.load_gltf(str(document)).group))


def test_tiles_baked_in_two_processes_are_recorded_as_a_single_process_records_them(tmp_path):
    alone, together = tmp_path / 'alone', tmp_path / 'together'
    for directory in (alone, together):
        bake_room(str(directory), depth=1)
    heard = []
    one = lightmaps.bake_lightmaps(str(alone), **FAST)
    two = lightmaps.bake_lightmaps(str(together), jobs=2, progress=lambda *held: heard.append(held[0]), **FAST)
    assert sorted(record.content for record in two.tiles) == sorted(record.content for record in one.tiles)
    assert len(two.tiles) == len(one.tiles) > 1
    assert sorted(heard) == sorted(record.content for record in two.tiles)


def test_the_tiles_within_reach_of_a_tile_are_loaded_beside_it_and_the_rest_are_not(tmp_path, monkeypatch):
    bake_room(str(tmp_path), depth=1)
    asked = {}

    def spy(content, _path, _stem, _lamps, _scene, _window, _report, _options, near=()):
        asked[content] = sorted(os.path.basename(other) for other in near)

    monkeypatch.setattr(lightmaps, '_bake_tile', spy)
    lightmaps.bake_lightmaps(str(tmp_path), neighbours=0.0, **FAST)
    assert all(others == [] for others in asked.values())
    asked.clear()
    lightmaps.bake_lightmaps(str(tmp_path), neighbours=1000.0, **FAST)
    assert len(asked) == 4
    for content, others in asked.items():
        assert len(others) == 3 and os.path.basename(content) not in others


def lightmap_level(directory, name):
    """The mean level of every lightmap image of the tile ``name``, 0 to 255."""
    levels = []
    for shape, _matrix in scene_shapes(tile_scene(directory, name).group):
        found = getattr(shape.appearance.material, 'lightmap', None)
        texture = getattr(found, 'texture', None)
        if texture is not None and hasattr(texture, 'image'):
            levels.append(np.asarray(texture.image.convert('RGB'), dtype='d').mean())
    return float(np.mean(levels))


def test_a_tile_baked_beside_its_neighbours_is_lit_differently_from_one_baked_alone(tmp_path):
    alone, beside = tmp_path / 'alone', tmp_path / 'beside'
    for directory in (alone, beside):
        bake_room(str(directory), depth=1)
    options = dict(FAST, bounces=1, scene=sky_only)
    lightmaps.bake_lightmaps(str(alone), neighbours=0.0, **options)
    lightmaps.bake_lightmaps(str(beside), neighbours=1000.0, **options)
    names = sorted(path.name for path in alone.glob('t_*.glb'))
    pairs = [(lightmap_level(str(alone), name), lightmap_level(str(beside), name)) for name in names]
    assert any(abs(second - first) > 0.05 for first, second in pairs)


def test_a_bake_of_the_sky_alone_with_no_bounce_is_refused_as_black(tmp_path):
    bake_room(str(tmp_path))
    options = dict(FAST, bounces=0, scene=sky_only)
    with pytest.raises(ValueError, match='baked black.*bounce'):
        lightmaps.bake_lightmaps(str(tmp_path), **options)
    assert not any('OGLC_materials_lightmap' in path.read_bytes().decode('latin-1') for path in tmp_path.glob('t_*.glb'))


def test_the_sky_alone_with_a_bounce_lights_the_tile(tmp_path):
    bake_room(str(tmp_path))
    result = lightmaps.bake_lightmaps(str(tmp_path), **dict(FAST, bounces=1, scene=sky_only))
    assert len(result.tiles) == 1
