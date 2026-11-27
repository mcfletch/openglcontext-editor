"""A glTF document read as JSON, edited, and written back with its binary chunk as it was.

The lighting stages add nodes and extension blocks to tiles the baker has already written. Loading
a tile through the engine and writing it again would drop whatever the loader does not model, so
this edits the document itself: the JSON chunk of a ``.glb`` (or the whole of a ``.gltf``) is
parsed, changed and written, and the binary chunk is carried across unread.
"""
from __future__ import annotations

import json
import struct
from dataclasses import dataclass
from typing import Any

from OpenGLContext import atomicfiles

__all__ = ['Document', 'parse_document', 'read_document', 'write_document']

_MAGIC = 0x46546C67
_JSON_CHUNK = 0x4E4F534A
_BIN_CHUNK = 0x004E4942
_HEADER = struct.Struct('<III')
_CHUNK = struct.Struct('<II')


@dataclass
class Document:
    """A document's ``json``, the glb's ``binary`` chunk (empty for none) and where it lives.

    ``binary_container`` says whether the file is a ``.glb``; a ``.gltf`` is written back as JSON.
    """

    path: str
    json: dict[str, Any]
    binary: bytes = b''
    binary_container: bool = True


def read_document(path: str) -> Document:
    """The document at ``path``; ``ValueError`` naming the file where it is not a glTF container."""
    with open(path, 'rb') as handle:
        return parse_document(path, handle.read())


def parse_document(path: str, data: bytes) -> Document:
    """The document whose file content is ``data``, to be written at ``path``; ``ValueError`` as :func:`read_document`."""
    if data[:4] != struct.pack('<I', _MAGIC):
        return _read_json(path, data)
    if len(data) < _HEADER.size + _CHUNK.size:
        raise ValueError('%r is shorter than a glb header' % (path,))
    _magic, _version, length = _HEADER.unpack_from(data)
    if length > len(data):
        raise ValueError('%r declares a length longer than the file' % (path,))
    chunks = _chunks(path, data[:length])
    if _JSON_CHUNK not in chunks:
        raise ValueError('%r has no JSON chunk' % (path,))
    return Document(path, _parse(path, chunks[_JSON_CHUNK]), chunks.get(_BIN_CHUNK, b''), True)


def _chunks(path: str, data: bytes) -> dict[int, bytes]:
    found: dict[int, bytes] = {}
    at = _HEADER.size
    while at + _CHUNK.size <= len(data):
        size, kind = _CHUNK.unpack_from(data, at)
        at += _CHUNK.size
        if at + size > len(data):
            raise ValueError('%r has a chunk longer than the file' % (path,))
        found.setdefault(kind, data[at:at + size])
        at += size
    return found


def _read_json(path: str, data: bytes) -> Document:
    return Document(path, _parse(path, data), b'', False)


def _parse(path: str, data: bytes) -> dict[str, Any]:
    try:
        parsed = json.loads(data.decode('utf-8'))
    except (UnicodeDecodeError, ValueError) as error:
        raise ValueError('%r is not a glTF document: %s' % (path, error)) from None
    if not isinstance(parsed, dict):
        raise ValueError('%r is not a glTF document: its JSON is not an object' % (path,))
    return parsed


def write_document(document: Document) -> None:
    """Write ``document`` to its path whole or not at all (:mod:`OpenGLContext.atomicfiles`)."""
    if not document.binary_container:
        atomicfiles.write_text(document.path, json.dumps(document.json, separators=(',', ':')))
        return
    text = json.dumps(document.json, separators=(',', ':')).encode('utf-8')
    text += b' ' * (-len(text) % 4)
    chunks = [(_JSON_CHUNK, text)]
    if document.binary:
        chunks.append((_BIN_CHUNK, document.binary + b'\x00' * (-len(document.binary) % 4)))
    out = bytearray(_HEADER.pack(_MAGIC, 2, _HEADER.size + sum(_CHUNK.size + len(c) for _, c in chunks)))
    for kind, chunk in chunks:
        out += _CHUNK.pack(len(chunk), kind) + chunk
    atomicfiles.write_bytes(document.path, bytes(out))
