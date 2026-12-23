"""The example world's species: what it plants, and that a caller's changes stay
the caller's.

A species is a scenegraph node, and a node's fields can be set. The example
world's species are made afresh for each caller, so one that retunes a tree
for its own world does not retune every world after it.
"""
import os

import pytest
from OpenGLContext.contentpacks.application import NotInstalled
from OpenGLContext.scenegraph.vegetation import treeart

from OpenGLContext_editor.bake.bounds import BoundingBox
from OpenGLContext_editor.bake.driver import bake_world
from OpenGLContext_editor.bake.glbdocument import read_document
from OpenGLContext_editor.world import species
from OpenGLContext_editor.world.procedural import IMPOSTOR_ERROR, ProceduralWorld


class TestTheExampleWorldsSpecies:
    def test_four_kinds_of_tree(self) -> None:
        assert [one.name for one in species.shipped_trees()] == [
            'fir', 'noel', 'maple0', 'maple2']

    def test_a_change_to_one_is_not_a_change_to_the_next(self) -> None:
        mine = species.shipped_trees()
        mine[0].cardWidth = 9.0
        assert species.shipped_trees()[0].cardWidth == 0.50

    def test_nor_to_the_default_cover(self) -> None:
        mine = species.default_cover()
        mine.density = 99.0
        assert species.default_cover().density == 1.6

    def test_varied_is_how_to_make_one_s_own(self) -> None:
        taller = species.default_cover().varied(height=1.2)
        assert taller.height == 1.2
        assert species.default_cover().height == 0.5


class TestAMachineWithoutTheTrees:
    def test_the_message_names_the_command_that_fetches_them(self, monkeypatch) -> None:
        def missing():
            raise NotInstalled('Forest demo art is not on this machine. To fetch '
                               'the trees: python -m %s' % treeart.__name__)
        monkeypatch.setattr(treeart, 'tree_directory', missing)
        with pytest.raises(LookupError, match=treeart.__name__):
            species.species_directory()
        assert not species.species_are_available()

    def test_a_tiles_forest_says_the_same(self, monkeypatch) -> None:
        def missing():
            raise NotInstalled('fetch it with python -m %s' % treeart.__name__)
        monkeypatch.setattr(treeart, 'tree_directory', missing)
        world = ProceduralWorld(extent=256.0, resolution=9, forest='tiles', road=False)
        with pytest.raises(LookupError, match=treeart.__name__):
            world.trees()


class TestATiledForest:
    """``forest='tiles'``: the pack's conifers, instanced into the tile tree."""

    def _layer(self, tree_files, **named):
        world = ProceduralWorld(extent=256.0, resolution=9, seed=3, forest='tiles',
                                road=False, species_directory=tree_files, **named)
        return world, world.trees()

    def _nodes(self, layer, error):
        box = layer.bounds()
        return layer.content(BoundingBox(box.minimum - 1.0, box.maximum + 1.0), error)

    def test_both_conifers_are_planted(self, tree_files) -> None:
        _world, layer = self._layer(tree_files)
        assert [one.name for one in layer.species] == ['fir', 'noel']
        assert set(layer.species_id.tolist()) == {0, 1}
        assert layer.tree_count == len(_world.scatter().positions)

    def test_a_fine_tile_holds_the_trees_and_a_coarse_one_cards(self, tree_files) -> None:
        _world, layer = self._layer(tree_files)
        near = self._nodes(layer, 0.0)
        far = self._nodes(layer, IMPOSTOR_ERROR)
        assert len(near) == 4                     # trunk and foliage, each species
        assert len(far) == 2                      # one card each
        assert all(len(node.mesh.indices) == 12 for node in far)
        for nodes in (near, far):
            assert sum(len(node.instances.translations) for node in nodes
                       if not node.mesh.solid) == layer.tree_count

    def test_the_trees_stand_their_height(self, tree_files) -> None:
        world, layer = self._layer(tree_files, tree_height=20.0)
        tallest = float(world.scatter().scales.max()) * 20.0
        assert layer.bounds().maximum[1] >= world.scatter().positions[:, 1].max() + 0.9 * tallest

    def test_the_pictures_are_written_once_and_named_by_the_tiles(self, tree_files,
                                                                  tmp_path) -> None:
        world, _layer = self._layer(tree_files)
        result = bake_world(world.layers(), str(tmp_path), depth=1)
        names = sorted(os.listdir(tmp_path / 'trees'))
        assert names == ['fir_bark.png', 'fir_branch.png', 'fir_imp.png',
                         'noel_bark.png', 'noel_branch.png', 'noel_imp.png']
        document = read_document(str(tmp_path / _first_tile_with_trees(result.tileset))).json
        uris = {image.get('uri') for image in document['images']}
        assert 'trees/fir_imp.png' in uris or 'trees/fir_bark.png' in uris

    def test_the_world_credits_the_two_models(self, tree_files) -> None:
        world, _layer = self._layer(tree_files)
        said = ' '.join(world.credits())
        assert 'Georgeous' in said and '3D Error 404' in said
        assert 'LOLIPOP' not in said and 'generated procedurally' in said


def _first_tile_with_trees(tileset_path):
    directory = os.path.dirname(tileset_path)
    for name in sorted(os.listdir(directory)):
        if name.endswith('.glb'):
            with open(os.path.join(directory, name), 'rb') as handle:
                if b'trees/fir_' in handle.read():
                    return name
    raise AssertionError('no tile holds a tree')
