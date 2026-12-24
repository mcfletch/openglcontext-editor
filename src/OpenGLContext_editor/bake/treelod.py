"""Reduced trees for the middle distance: a thinner crown and a simpler trunk."""
from __future__ import annotations

from typing import Any

import numpy as np
from opengl_decimate import SimplifyOptions, simplify
from OpenGLContext.scenegraph.pbrmesh import PBRMesh

__all__ = ['simpler_trunk', 'thinned_crown']

#: The share of its triangles a trunk keeps, and the fewest it is reduced to.
TRUNK_SHARE = 0.1
TRUNK_TRIANGLES = 120
#: One leaf card in this many is kept, enlarged to stand for the others.
CARDS_PER_KEPT = 4
#: How much of the crown's area the kept cards cover after enlarging.
CROWN_AREA = 0.8


def _pieces(positions: np.ndarray, triangles: np.ndarray) -> np.ndarray:
    """For each triangle, which connected piece of the mesh it belongs to."""
    label = np.arange(len(positions))
    while True:
        lowest = label[triangles].min(axis=1)
        before = label.copy()
        for corner in range(3):
            np.minimum.at(label, triangles[:, corner], lowest)
        label = label[label]
        if np.array_equal(before, label):
            break
    pieces: np.ndarray = np.unique(label[triangles[:, 0]], return_inverse=True)[1].reshape(-1)
    return pieces


def _mesh(source: PBRMesh, positions: Any, normals: Any, texcoords: Any, indices: Any) -> PBRMesh:
    return PBRMesh(positions=positions, normals=normals, texcoords=texcoords,
                   indices=np.asarray(indices, 'u4').reshape(-1),
                   appearance=source.appearance,
                   solid=source.solid)


def thinned_crown(crown: PBRMesh, per_kept: int = CARDS_PER_KEPT) -> PBRMesh:
    """``crown`` with one card in ``per_kept``, each enlarged about its own middle.

    Leaf cards are separate pieces of a few triangles, which decimation cannot
    reduce without opening holes in them; dropping whole cards and growing the
    rest keeps the outline and about the same covered area.
    """
    positions = np.asarray(crown.positions, 'd')
    triangles = np.asarray(crown.indices, np.int64).reshape(-1, 3)
    piece = _pieces(positions, triangles)
    kept = triangles[piece % per_kept == 0]
    owner = piece[piece % per_kept == 0]
    used, renumbered = np.unique(kept, return_inverse=True)
    renumbered = renumbered.reshape(-1, 3)
    vertex_piece = np.zeros(len(used), dtype=np.int64)
    vertex_piece[renumbered.reshape(-1)] = np.repeat(owner, 3)
    moved = positions[used]
    middle = np.zeros((piece.max() + 1, 3))
    count = np.zeros(piece.max() + 1)
    np.add.at(middle, vertex_piece, moved)
    np.add.at(count, vertex_piece, 1.0)
    middle /= np.maximum(count, 1.0)[:, None]
    grow = np.sqrt(per_kept * CROWN_AREA)
    moved = middle[vertex_piece] + (moved - middle[vertex_piece]) * grow
    return _mesh(crown, moved.astype('f4'), np.asarray(crown.normals)[used],
                 np.asarray(crown.texcoords)[used], renumbered)


def simpler_trunk(trunk: PBRMesh, share: float = TRUNK_SHARE) -> PBRMesh:
    """``trunk`` decimated to ``share`` of its triangles (opengl_decimate)."""
    triangles = len(np.asarray(trunk.indices)) // 3
    wanted = max(TRUNK_TRIANGLES, int(triangles * share))
    if wanted >= triangles:
        return trunk
    result = simplify(
        {'POSITION': np.asarray(trunk.positions), 'NORMAL': np.asarray(trunk.normals),
         'TEXCOORD_0': np.asarray(trunk.texcoords)},
        np.asarray(trunk.indices), SimplifyOptions(target_count=wanted))
    attributes = result.attributes
    return _mesh(trunk, attributes['POSITION'], attributes['NORMAL'],
                 attributes['TEXCOORD_0'], result.indices)
