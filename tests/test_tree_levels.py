"""Baked trees draw at full detail near, reduced further off and as a card beyond."""
import numpy as np
import pytest
from OpenGLContext.loaders.gltf import load_gltf
from OpenGLContext.loaders.gltf.writer import GLTFWriter
from OpenGLContext.scenegraph import lod
from OpenGLContext.scenegraph.instancedshape import InstancedLOD
from OpenGLContext.scenegraph.pbrmesh import PBRMesh
from OpenGLContext.scenegraph.vegetation import treeart
from OpenGLContext.scenegraph.walk import reachable

from OpenGLContext_editor.bake import treelod
from OpenGLContext_editor.bake.bounds import BoundingBox
from OpenGLContext_editor.bake.vegetation import TreeInstanceLayer


def _cards(count):
    """``count`` separate leaf cards of two triangles each."""
    corners = np.array([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)], 'f4')
    positions = np.concatenate([corners + (3 * i, 0, 0) for i in range(count)])
    indices = np.concatenate([np.array([0, 1, 2, 0, 2, 3]) + 4 * i for i in range(count)])
    return PBRMesh(positions=positions, normals=np.tile((0, 0, 1), (4 * count, 1)).astype('f4'),
                   texcoords=positions[:, :2].copy(), indices=indices.astype('u4'), solid=False)


def test_a_thinned_crown_keeps_one_card_in_four_and_grows_it():
    thin = treelod.thinned_crown(_cards(8))
    assert len(thin.indices) // 3 == 4
    first = thin.positions[:4]
    assert first.mean(axis=0) == pytest.approx((0.5, 0.5, 0.0))
    assert np.ptp(first[:, 0]) == pytest.approx(np.sqrt(4 * treelod.CROWN_AREA))


def _grid(side):
    at = np.linspace(0.0, 1.0, side + 1)
    x, y = np.meshgrid(at, at)
    positions = np.stack([x.ravel(), y.ravel(), np.zeros(x.size)], axis=1).astype('f4')
    indices = []
    for row in range(side):
        for column in range(side):
            a = row * (side + 1) + column
            indices += [a, a + 1, a + side + 2, a, a + side + 2, a + side + 1]
    return PBRMesh(positions=positions, normals=np.tile((0, 0, 1), (len(positions), 1)).astype('f4'),
                   texcoords=positions[:, :2].copy(), indices=np.asarray(indices, 'u4'))


def test_a_trunk_is_decimated_and_a_small_one_left():
    assert len(treelod.simpler_trunk(_grid(32)).indices) // 3 <= 210
    small = _grid(4)
    assert treelod.simpler_trunk(small) is small


def test_the_finest_tiles_choose_each_trees_level_by_distance(tmp_path):
    layer = TreeInstanceLayer(positions=[(0, 0, -5), (0, 0, -500)], heights=[15.0, 15.0],
                              species=treeart.conifer_species()[:1], card_error=1.0)
    writer = GLTFWriter()
    for node in layer.content(BoundingBox((-1000, -1, -1000), (1000, 100, 1000)), 0.0):
        writer.add_node(node)
    for name, data in layer.assets().items():
        (tmp_path / name).parent.mkdir(exist_ok=True)
        (tmp_path / name).write_bytes(data)
    (tmp_path / 'tile.glb').write_bytes(writer.to_glb())
    scene = load_gltf(str(tmp_path / 'tile.glb'))
    trunk, crown = [node for node in reachable(scene.group) if isinstance(node, InstancedLOD)]
    assert (len(trunk.levelNodes()), len(crown.levelNodes())) == (2, 3)

    viewer = lod.Viewer(np.identity(4), float(np.tan(np.radians(30.0))))

    for node in (trunk, crown):
        node.partition(np.identity(4), [viewer])
    counts = [[0 if (found := level.children[0].instancePlacements()) is None else len(found)
               for level in node.levelNodes()] for node in (trunk, crown)]
    assert counts == [[1, 0], [1, 0, 1]]
