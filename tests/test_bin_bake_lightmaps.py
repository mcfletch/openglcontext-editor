"""``oglc-bake-lightmaps``: the options it passes on, what it prints, and one bake through it (GL for the last)."""
import pytest
from OpenGLContext.loaders import gltf
from OpenGLContext.passes.lightmapcapture import scene_shapes
from OpenGLContext.scenegraph.lightmap import Lightmap

from OpenGLContext_editor.bake import lightmaps
from OpenGLContext_editor.bin import lightmaps as command
from tests.lighting_world import PARTS, bake_room


@pytest.fixture
def asked(monkeypatch):
    """The keyword arguments the command gave the library, which is replaced by a function that bakes nothing."""
    calls = []

    def fake(source, **named):
        calls.append((source, named))
        progress = named['progress']
        for stage, done, total in (('direct', 1, 2), ('direct', 2, 2), ('direct', 2, 2),
                                   ('bounce 1', 3, 3), ('capture', 1, 5)):
            progress('t_0.glb', stage, done, total)
        return lightmaps.LightmapBakeResult([lightmaps.TileRecord('t_0.glb', [])], [])

    monkeypatch.setattr(lightmaps, 'bake_lightmaps', fake)
    return calls


def test_the_options_default_to_the_librarys(asked):
    assert command.main(['world']) == 0
    source, named = asked[0]
    assert source == 'world' and named['scene'] is None and named['leaves_only'] is True
    assert (named['texels_per_unit'], named['max_size'], named['size']) == (16.0, 1024, 256)
    assert (named['bounces'], named['sample_step'], named['cube_size']) == (1, 8, 16)


def test_each_option_reaches_the_library(asked):
    command.main(['world', '--texels-per-unit', '4', '--max-size', '512', '--size', '64', '--bounces', '2',
                  '--sample-step', '4', '--cube-size', '8', '--all-tiles', '--window', '128', '96',
                  '--lights', 'sky'])
    _source, named = asked[0]
    assert (named['texels_per_unit'], named['max_size'], named['size']) == (4.0, 512, 64)
    assert (named['bounces'], named['sample_step'], named['cube_size']) == (2, 4, 8)
    assert named['leaves_only'] is False and named['window'] == (128, 96)
    assert len(named['scene'](None)) == 1


@pytest.mark.usefixtures('asked')
def test_each_finished_stage_is_printed_once(capsys):
    command.main(['world'])
    lines = capsys.readouterr().out.splitlines()
    assert lines == ['t_0.glb                          direct', 't_0.glb                          bounce 1',
                     '1 tiles, 0 lightmaps, 0 tiles skipped']


def test_a_source_that_is_not_there_is_reported_and_fails(tmp_path, capsys):
    assert command.main([str(tmp_path / 'absent')]) == 1
    assert 'oglc-bake-lightmaps:' in capsys.readouterr().err


def test_a_world_with_nothing_to_bake_fails_and_says_why(tmp_path, capsys):
    bake_room(str(tmp_path))
    (tmp_path / 'tileset.json').write_text(
        (tmp_path / 'tileset.json').read_text().replace('t_0_0_0.glb', 'tile.b3dm'))
    assert command.main([str(tmp_path)]) == 1
    assert 'skipped tile.b3dm' in capsys.readouterr().err


def test_the_command_bakes_a_world_and_prints_the_summary(tmp_path, capsys):
    bake_room(str(tmp_path))
    assert command.main([str(tmp_path), '--texels-per-unit', '2', '--size', '16', '--bounces', '0',
                         '--cube-size', '8']) == 0
    assert '1 tiles, %d lightmaps' % len(PARTS) in capsys.readouterr().out
    found = scene_shapes(gltf.load_gltf(str(tmp_path / 't_0_0_0.glb')).group)
    assert all(isinstance(shape.appearance.material.lightmap, Lightmap) for shape, _matrix in found)
