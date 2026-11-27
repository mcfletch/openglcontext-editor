"""A glTF document's JSON edited and written back, its binary chunk untouched."""
import json
import struct

import numpy as np
import pytest
from OpenGLContext.loaders import gltf
from OpenGLContext.loaders.gltf.writer import SceneNode, write_glb
from OpenGLContext.scenegraph.pbrmesh import PBRMesh

from OpenGLContext_editor.bake import glbdocument


def _triangle():
    return PBRMesh(positions=np.array([(0, 0, 0), (1, 0, 0), (0, 1, 0)], 'f'),
                   indices=np.array([0, 1, 2], np.uint32))


def _glb(tmp_path, name='tile.glb'):
    path = tmp_path / name
    path.write_bytes(write_glb(SceneNode(mesh=_triangle(), name='part')))
    return str(path)


def test_a_glb_is_read_as_its_document_and_its_binary_chunk(tmp_path):
    held = glbdocument.read_document(_glb(tmp_path))
    assert held.binary_container
    assert held.json['nodes'][0]['name'] == 'part'
    assert len(held.binary) >= 3 * 12


def test_an_edit_is_written_and_the_mesh_still_loads(tmp_path):
    path = _glb(tmp_path)
    before = glbdocument.read_document(path)
    before.json['nodes'][0]['name'] = 'renamed'
    glbdocument.write_document(before)
    after = glbdocument.read_document(path)
    assert after.json['nodes'][0]['name'] == 'renamed'
    assert after.binary == before.binary
    scene = gltf.load_gltf(path)
    assert scene.getDEF('renamed') is not None


def test_a_gltf_document_is_read_and_written_as_json(tmp_path):
    path = tmp_path / 'room.gltf'
    path.write_text(json.dumps({'asset': {'version': '2.0'}, 'nodes': []}))
    held = glbdocument.read_document(str(path))
    assert not held.binary_container and held.binary == b''
    held.json['nodes'].append({'name': 'added'})
    glbdocument.write_document(held)
    assert json.loads(path.read_text())['nodes'] == [{'name': 'added'}]


def test_a_file_that_is_not_a_glb_is_refused_by_name(tmp_path):
    path = tmp_path / 'tile.glb'
    path.write_bytes(b'not a container at all')
    with pytest.raises(ValueError, match='tile.glb'):
        glbdocument.read_document(str(path))


def test_a_chunk_longer_than_the_file_is_refused(tmp_path):
    path = tmp_path / 'tile.glb'
    path.write_bytes(struct.pack('<III', 0x46546C67, 2, 20) + struct.pack('<II', 1 << 30, 0x4E4F534A))
    with pytest.raises(ValueError, match='longer'):
        glbdocument.read_document(str(path))


def test_a_document_with_no_binary_chunk_stays_without_one(tmp_path):
    path = tmp_path / 'bare.glb'
    path.write_bytes(write_glb([]))
    held = glbdocument.read_document(str(path))
    assert held.binary == b''
    glbdocument.write_document(held)
    assert glbdocument.read_document(str(path)).binary == b''
