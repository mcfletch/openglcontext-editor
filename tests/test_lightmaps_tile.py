"""What a lightmap bake does to a tile's document: what it can carry, how it is written, what it records (no GL)."""
import json

import numpy as np
import pytest
from OpenGLContext.loaders import gltf
from OpenGLContext.passes.lightmapcapture import scene_shapes
from OpenGLContext.scenegraph import basenodes, surfaces
from OpenGLContext.scenegraph.imagedata import ImageDataTexture
from OpenGLContext.scenegraph.lightmap import Lightmap
from OpenGLContext.scenegraph.pbrmesh import PBRMesh
from PIL import Image

from OpenGLContext_editor.bake import glbdocument, lightmaps, probegrids
from OpenGLContext_editor.bake.bounds import BoundingBox
from OpenGLContext_editor.bake.lighting import Target, Targets
from tests.lighting_world import bake_room

PLAIN = {'asset': {'version': '2.0'}, 'nodes': [{'mesh': 0}], 'meshes': [{'primitives': []}]}


def _with(**named):
    return dict(PLAIN, **named)


def test_a_document_of_plain_meshes_can_be_rewritten():
    assert lightmaps.unsupported_content(PLAIN) == []


@pytest.mark.parametrize('document, reason', [
    (_with(skins=[{'joints': [0]}]), 'skins'),
    (_with(animations=[{'channels': []}]), 'animations'),
    (_with(cameras=[{'type': 'perspective'}]), 'cameras'),
    (_with(extensionsUsed=['EXT_mesh_gpu_instancing']), 'EXT_mesh_gpu_instancing'),
    (_with(extensionsUsed=['MSFT_lod']), 'MSFT_lod'),
    (_with(extensionsUsed=['KHR_audio_emitter']), 'KHR_audio_emitter'),
    (_with(extensionsUsed=['OGLC_zone']), 'OGLC_zone'),
    (_with(nodes=[{'mesh': 0, 'extensions': {'OGLC_hook': {'kind': 'mirror'}}}]), 'OGLC_hook'),
    (_with(nodes=[{'mesh': 0, 'extras': {'OGLC_hook': 'mirror'}}]), 'OGLC_hook'),
])
def test_a_document_with_what_a_rewrite_would_lose_is_left_alone_and_the_reason_named(document, reason):
    found = lightmaps.unsupported_content(document)
    assert len(found) == 1 and reason in found[0]


def test_the_probe_grid_a_bake_wrote_is_not_a_reason_to_leave_a_tile_alone():
    document = _with(nodes=[{'mesh': 0}, {'name': probegrids.NODE_NAME,
                                          'extensions': {'OGLC_hook': {'kind': 'probegrid'}}}])
    assert lightmaps.unsupported_content(document) == []


def test_lamps_are_counted_since_the_bake_takes_them_out_of_the_tile():
    document = _with(extensions={'KHR_lights_punctual': {'lights': [{'type': 'point'}, {'type': 'point'}]}})
    assert lightmaps.lamp_count(document) == 2 and lightmaps.lamp_count(PLAIN) == 0


def _wall(positions_shift=0.0):
    geometry = surfaces.panel(2.0, 2.0, repeat=0.5)
    material = surfaces.pbr_material(surfaces.brick(32), metallic=0.0, roughness=0.9)
    appearance = basenodes.Appearance(material=material)
    mesh = PBRMesh(positions=geometry.positions + positions_shift, normals=geometry.normals,
                   texcoords=geometry.texcoords, tangents=geometry.tangents, indices=geometry.indices,
                   texcoords1=np.array([[0, 1], [1, 1], [1, 0], [0, 0]], 'f'), appearance=appearance)
    return mesh, appearance


def _lightmap(seed):
    rng = np.random.default_rng(seed)
    images = [Image.fromarray(rng.integers(0, 255, (4, 4, 4), dtype=np.uint8), 'RGBA') for _ in range(2)]
    return images, Lightmap(texture=ImageDataTexture(image=images[0]),
                            directionTexture=ImageDataTexture(image=images[1]), intensity=1.5)


def _tile_shape(name, where, seed):
    mesh, appearance = _wall()
    images, lightmap = _lightmap(seed)
    shape = basenodes.Shape(geometry=mesh, appearance=appearance)
    lightmap.apply(shape)
    mesh.appearance = shape.appearance
    matrix = np.identity(4)
    matrix[3, :3] = where
    return lightmaps.TileShape(name, mesh, shape.appearance, matrix), images


def test_a_tile_is_written_as_a_node_a_shape_with_its_world_matrix_and_the_lightmap_on_its_material(tmp_path):
    path = str(tmp_path / 'tile.glb')
    (first, first_images), (second, second_images) = _tile_shape('a', (5, 0, 0), 1), _tile_shape('b', (0, 3, 0), 2)
    size = lightmaps.write_tile(path, [first, second])
    assert size == (tmp_path / 'tile.glb').stat().st_size
    loaded = scene_shapes(gltf.load_gltf(path).group)
    assert [tuple(matrix[3, :3]) for _shape, matrix in loaded] == [(5, 0, 0), (0, 3, 0)]
    for (shape, _matrix), images in zip(loaded, (first_images, second_images), strict=True):
        lightmap = shape.appearance.material.lightmap
        assert lightmap.directional and lightmap.uvSet == 1 and lightmap.intensity == 1.5
        assert np.array_equal(np.asarray(lightmap.texture.image.convert('RGBA')), np.asarray(images[0]))
        assert np.array_equal(np.asarray(lightmap.directionTexture.image.convert('RGBA')), np.asarray(images[1]))
        assert shape.geometry.texcoords1 is not None
    document = glbdocument.read_document(path).json
    assert 'OGLC_materials_lightmap' in document['extensionsUsed']
    assert [node['name'] for node in document['nodes']] == ['a', 'b']


def test_a_tile_says_in_its_scene_that_it_has_no_headlight_and_what_exposure_its_light_is_shown_at(tmp_path):
    path = str(tmp_path / 'tile.glb')
    (shape, _images), = [_tile_shape('a', (0, 0, 0), 1)]
    lightmaps.write_tile(path, [shape], exposure=4.25)
    assert glbdocument.read_document(path).json['scenes'][0]['extras'] == {'OGLC_headlight': False, 'OGLC_exposure': 4.25}
    assert gltf.load_gltf(path).baked_exposure == 4.25
    lightmaps.write_tile(path, [shape])
    assert glbdocument.read_document(path).json['scenes'][0]['extras'] == {'OGLC_headlight': False}
    assert gltf.load_gltf(path).baked_exposure is None


def test_the_probe_grid_a_tile_holds_survives_the_rewrite(tmp_path):
    path = str(tmp_path / 'tile.glb')
    (shape, _images), = [_tile_shape('a', (0, 0, 0), 1)]
    lightmaps.write_tile(path, [shape])
    held = glbdocument.read_document(path)
    plan = probegrids.plan_probe_grids(_targets(), spacing=2.0)[0]
    probegrids.place_grid(held.json, plan)
    glbdocument.write_document(held)
    lightmaps.write_tile(path, [shape])
    document = glbdocument.read_document(path).json
    named = [node for node in document['nodes'] if node.get('name') == probegrids.NODE_NAME]
    assert len(named) == 1 and named[0]['extensions']['OGLC_hook'] == plan.hook()
    assert document['scenes'][0]['nodes'][-1] == document['nodes'].index(named[0])
    assert 'OGLC_hook' in document['extensionsUsed']


def _targets():
    return Targets('/world', None, [Target('tile.glb', BoundingBox((0, 0, 0), (4, 4, 4)))])


def test_the_tileset_lists_the_lightmaps_each_tile_holds_and_a_second_list_replaces_the_first(tmp_path):
    bake_room(str(tmp_path))
    path = str(tmp_path / 'tileset.json')
    records = [lightmaps.TileRecord('t_0_0_0.glb', [lightmaps.ShapeRecord('t_0_0_0-0', 128, True),
                                                     lightmaps.ShapeRecord('t_0_0_0-1', 64, False)], 2)]
    lightmaps.record_lightmaps(path, records)
    lightmaps.record_lightmaps(path, records)
    with open(path) as handle:
        held = json.load(handle)['extras']['lighting']['lightmaps']
    assert held == [{'content': 't_0_0_0.glb', 'lamps': 2,
                     'shapes': [{'name': 't_0_0_0-0', 'size': 128, 'generated': True},
                                {'name': 't_0_0_0-1', 'size': 64, 'generated': False}]}]
