"""Which documents a lighting bake works on, and the box each one is baked for (no GL)."""
import json
import os

import numpy as np
import pytest
from OpenGLContext.loaders.gltf.writer import SceneNode, write_glb

from OpenGLContext_editor.bake import lighting
from OpenGLContext_editor.bake.bounds import BoundingBox
from tests.lighting_world import bake_room, part_node


def _tileset(directory):
    return os.path.join(str(directory), 'tileset.json')


def test_a_tiles_box_is_read_back_as_the_box_it_was_written_from():
    box = BoundingBox((-3.0, 2.0, -7.0), (5.0, 9.0, 1.0))
    found = lighting.box_from_tiles(box.tiles_box())
    assert np.allclose(found.minimum, box.minimum) and np.allclose(found.maximum, box.maximum)


def test_a_box_with_axes_that_are_not_aligned_is_enclosed():
    turned = [0, 0, 0, 3, 3, 0, -2, 2, 0, 0, 0, 1]
    found = lighting.box_from_tiles(turned)
    assert np.allclose(found.size, (10.0, 2.0, 10.0))


def test_a_world_of_one_tile_has_one_target_with_the_tiles_bounds(tmp_path):
    bake_room(str(tmp_path))
    found = lighting.find_targets(_tileset(tmp_path))
    assert [target.content for target in found.targets] == ['t_0_0_0.glb']
    assert found.skipped == []
    assert np.allclose(found.targets[0].bounds.size, (8.0, 3.4, 8.0), atol=1e-3)


def test_a_directory_names_its_tileset(tmp_path):
    bake_room(str(tmp_path))
    assert lighting.find_targets(str(tmp_path)).targets[0].content == 't_0_0_0.glb'


def test_the_finest_tiles_are_the_default_targets(tmp_path):
    bake_room(str(tmp_path), depth=1)
    leaves = lighting.find_targets(_tileset(tmp_path)).targets
    everything = lighting.find_targets(_tileset(tmp_path), leaves_only=False).targets
    assert len(leaves) == 4 and len(everything) == 5
    assert {target.content for target in leaves} < {target.content for target in everything}
    assert all(target.content.startswith('t_1_') for target in leaves)


def test_a_tile_named_twice_is_a_target_once(tmp_path):
    bake_room(str(tmp_path))
    path = _tileset(tmp_path)
    with open(path) as handle:
        document = json.load(handle)
    document['root']['children'] = [{'boundingVolume': document['root']['boundingVolume'],
                                     'geometricError': 0.0, 'content': {'uri': 't_0_0_0.glb'}}]
    with open(path, 'w') as handle:
        json.dump(document, handle)
    assert len(lighting.find_targets(path, leaves_only=False).targets) == 1


def _edited(tmp_path, change):
    bake_room(str(tmp_path))
    path = _tileset(tmp_path)
    with open(path) as handle:
        document = json.load(handle)
    change(document['root'])
    with open(path, 'w') as handle:
        json.dump(document, handle)
    return path


@pytest.mark.parametrize('change, reason', [
    (lambda tile: tile.update(transform=[2] + [0] * 4 + [2] + [0] * 4 + [2] + [0] * 4 + [1]), 'transform'),
    (lambda tile: tile.update(boundingVolume={'region': [0, 0, 1, 1, 0, 1]}), 'region'),
    (lambda tile: tile.update(content={'uri': 'tile.b3dm'}), 'glTF'),
    (lambda tile: tile.update(content={'uri': '../outside.glb'}), 'outside'),
    (lambda tile: tile.update(content={'uri': 'https://example.com/t.glb'}), 'outside'),
])
def test_a_tile_that_cannot_be_baked_is_skipped_with_the_reason(tmp_path, change, reason):
    found = lighting.find_targets(_edited(tmp_path, change))
    assert found.targets == []
    assert len(found.skipped) == 1 and reason in found.skipped[0].reason


def test_a_tileset_named_by_a_tile_is_followed(tmp_path):
    bake_room(str(tmp_path / 'inner'))
    outer = {'asset': {'version': '1.1'}, 'geometricError': 10,
             'root': {'boundingVolume': {'box': BoundingBox((-4, 0, -4), (4, 3, 4)).tiles_box()},
                      'geometricError': 5, 'content': {'uri': 'inner/tileset.json'}}}
    (tmp_path / 'tileset.json').write_text(json.dumps(outer))
    found = lighting.find_targets(str(tmp_path / 'tileset.json'))
    assert [target.content for target in found.targets] == ['inner/t_0_0_0.glb']


def test_a_document_is_one_target_bounded_by_what_it_draws(tmp_path):
    path = tmp_path / 'room.glb'
    path.write_bytes(write_glb([part_node('floor', (8.0, 0.2, 8.0), (1.0, -0.1, 0.0), 'oak')]))
    found = lighting.find_targets(str(path))
    assert [target.content for target in found.targets] == ['room.glb']
    assert np.allclose(found.targets[0].bounds.minimum, (-3.0, -0.2, -4.0), atol=1e-4)
    assert np.allclose(found.targets[0].bounds.maximum, (5.0, 0.0, 4.0), atol=1e-4)
    assert found.tileset is None and found.directory == str(tmp_path)


def test_a_document_that_draws_nothing_is_refused(tmp_path):
    path = tmp_path / 'empty.glb'
    path.write_bytes(write_glb(SceneNode(name='nothing')))
    with pytest.raises(ValueError, match='nothing'):
        lighting.find_targets(str(path))


def test_a_source_that_is_not_there_is_refused(tmp_path):
    with pytest.raises(FileNotFoundError):
        lighting.find_targets(str(tmp_path / 'absent'))
    with pytest.raises(FileNotFoundError, match='tileset.json'):
        lighting.find_targets(str(tmp_path))


def test_a_content_path_is_made_from_a_uri_and_stays_in_its_directory(tmp_path):
    assert lighting.content_path(str(tmp_path), 'a/b.glb') == os.path.join(str(tmp_path), 'a', 'b.glb')
    assert lighting.content_path(str(tmp_path), 'a/b%20c.glb').endswith('b c.glb')
