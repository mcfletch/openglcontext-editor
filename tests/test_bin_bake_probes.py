"""``oglc-bake-probes``: the options it passes on, what it prints, and one bake through it (GL for the last)."""
import os

import pytest
from OpenGLContext.loaders import probegridfile

from OpenGLContext_editor.bake import probegrids
from OpenGLContext_editor.bin import probegrids as command
from tests.lighting_world import bake_room


@pytest.fixture
def asked(monkeypatch):
    """The keyword arguments the command gave the library, which is replaced by a function that bakes nothing."""
    calls = []

    def fake(source, **named):
        calls.append((source, named))
        progress = named['progress']
        progress('t_0.glb', 1, 2)
        progress('t_0.glb', 2, 2)
        progress('t_0.glb', 2, 2)
        return probegrids.ProbeBakeResult([object()], [], 2048)

    monkeypatch.setattr(probegrids, 'bake_probe_grids', fake)
    monkeypatch.setattr(probegrids.ProbeBakeResult, 'summary', lambda _self: 'summary line')
    return calls


def test_the_options_default_to_the_librarys(asked):
    assert command.main(['world']) == 0
    source, named = asked[0]
    assert source == 'world'
    assert named['spacing'] == probegrids.DEFAULT_SPACING and named['max_probes'] == probegrids.DEFAULT_MAX_PROBES
    assert named['visibility'] is True and named['leaves_only'] is True and named['scene'] is None
    assert named['margin'] == 0.0 and named['bias'] is None and named['intensity'] is None


def test_each_option_reaches_the_library(asked):
    command.main(['world', '--spacing', '2.5', '--max-probes', '100', '--margin', '1', '--no-visibility',
                  '--bias', '0.4', '--intensity', '1.5', '--all-tiles', '--size', '32', '--bounces', '3',
                  '--window', '128', '96', '--lights', 'sky'])
    _source, named = asked[0]
    assert (named['spacing'], named['max_probes'], named['margin']) == (2.5, 100, 1.0)
    assert named['visibility'] is False and named['leaves_only'] is False
    assert (named['bias'], named['intensity'], named['size'], named['bounces']) == (0.4, 1.5, 32, 3)
    assert named['window'] == (128, 96)
    assert len(named['scene'](None)) == 1


@pytest.mark.usefixtures('asked')
def test_a_tile_is_reported_once_when_its_last_probe_is_done(capsys):
    command.main(['world'])
    assert capsys.readouterr().out == 't_0.glb                          2 probes\nsummary line\n'


def test_a_source_that_is_not_there_is_reported_and_fails(tmp_path, capsys):
    assert command.main([str(tmp_path / 'absent')]) == 1
    assert 'oglc-bake-probes:' in capsys.readouterr().err


def test_a_bad_spacing_is_reported_and_fails(tmp_path, capsys):
    bake_room(str(tmp_path))
    assert command.main([str(tmp_path), '--spacing', '0']) == 1
    assert 'spacing' in capsys.readouterr().err


def test_a_world_with_nothing_to_bake_fails_and_says_why(tmp_path, capsys):
    bake_room(str(tmp_path))
    (tmp_path / 'tileset.json').write_text(
        (tmp_path / 'tileset.json').read_text().replace('t_0_0_0.glb', 'tile.b3dm'))
    assert command.main([str(tmp_path)]) == 1
    assert 'skipped tile.b3dm' in capsys.readouterr().err


def test_the_command_bakes_a_world_and_prints_the_summary(tmp_path, capsys):
    bake_room(str(tmp_path))
    assert command.main([str(tmp_path), '--spacing', '4', '--size', '16', '--bounces', '1']) == 0
    assert '18 probes' in capsys.readouterr().out
    found = probegridfile.decode((tmp_path / 'probegrids' / 't_0_0_0.irradiance.ogpg').read_bytes())
    assert found.counts == (3, 2, 3)
    assert os.path.exists(tmp_path / 'probegrids' / 't_0_0_0.visibility.ogpg')
