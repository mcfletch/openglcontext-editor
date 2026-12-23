"""Where a forest stands: clumps of trees scattered over the land, and the open ground between them.

A stand is a ragged disc with a dense heart and a thin fringe. They sit one to
a cell of a jittered grid, close enough that from any distance the crowns of one
run into the next, with open ground to be seen on foot between them.

:class:`Stands` answers questions about any place: how close it is to a stand,
what share of the trees offered there to keep, and whether bare rock breaks the
ground there.
"""
from __future__ import annotations

from typing import Any

import numpy as np

#: How far apart the stands are, in metres, one to a cell of a jittered grid.
STAND_SPACING = 55.0

#: The smallest and largest a stand's radius is, as shares of the spacing.
STAND_RADIUS = (0.28, 0.55)

#: How far a stand's centre wanders from its cell's, as a share of the spacing.
STAND_WANDER = 0.4

#: The share of cells left as clearings with no stand.
CLEARINGS = 0.08

#: The part of a stand's radius that is its heart, keeping every tree offered.
HEART = 0.65

#: The share of trees kept in a stand's fringe, and the share that stand alone in the open.
FRINGE_SHARE = 0.3
LONE_SHARE = 0.004

#: How broad an outcrop of rock is, in metres, and how much of the noise is rock.
OUTCROP_METRES = 38.0
OUTCROP_LEVEL = 0.66


class Stands:
    """The stands over a square of land ``extent`` metres across, centred on the origin.

    The same ``seed`` grows the same stands. Positions are ``x`` and ``z`` in
    metres, as arrays of any matching shape.
    """

    def __init__(self, extent: float, spacing: float = STAND_SPACING, seed: int = 0) -> None:
        if not spacing > 0.0:
            raise ValueError("stands are spaced a distance apart in metres, not %r" % (spacing,))
        self.spacing = float(spacing)
        self.origin = -float(extent) / 2.0 - self.spacing
        self.cells = int(np.ceil(float(extent) / self.spacing)) + 2
        rng = np.random.default_rng(seed)
        shape = (self.cells, self.cells)
        corner = self.origin + np.arange(self.cells) * self.spacing
        grid_x, grid_z = np.meshgrid(corner + self.spacing / 2.0, corner + self.spacing / 2.0)
        wander = STAND_WANDER * self.spacing
        self._x = grid_x + rng.uniform(-wander, wander, shape)
        self._z = grid_z + rng.uniform(-wander, wander, shape)
        self._radius = rng.uniform(*STAND_RADIUS, shape) * self.spacing
        self._radius[rng.random(shape) < CLEARINGS] = 0.0
        # Two waves round each stand, so its edge bulges and bites.
        self._turns = rng.uniform(0.0, 2.0 * np.pi, (2,) + shape)
        self._noise = rng.random((self.cells * 4, self.cells * 4))

    @property
    def centres(self) -> np.ndarray:
        """The ``(x, z)`` of every stand, clearings left out."""
        live = self._radius > 0.0
        return np.stack([self._x[live], self._z[live]], axis=-1)

    def closeness(self, x: Any, z: Any) -> np.ndarray:
        """The distance to the nearest stand in radii of that stand: under 1 is inside it."""
        x, z = np.broadcast_arrays(np.asarray(x, dtype='d'), np.asarray(z, dtype='d'))
        column = np.floor((x - self.origin) / self.spacing).astype(int)
        row = np.floor((z - self.origin) / self.spacing).astype(int)
        nearest = np.full(x.shape, np.inf)
        for across in (-1, 0, 1):
            for down in (-1, 0, 1):
                i = np.clip(column + across, 0, self.cells - 1)
                j = np.clip(row + down, 0, self.cells - 1)
                dx, dz = x - self._x[j, i], z - self._z[j, i]
                angle = np.arctan2(dz, dx)
                radius = self._radius[j, i] * (1.0 + 0.3 * np.sin(3.0 * angle + self._turns[0, j, i])
                                               + 0.2 * np.sin(5.0 * angle + self._turns[1, j, i]))
                with np.errstate(divide='ignore', invalid='ignore'):
                    here = np.where(radius > 0.0, np.hypot(dx, dz) / radius, np.inf)
                nearest = np.minimum(nearest, here)
        return nearest

    def share(self, x: Any, z: Any) -> np.ndarray:
        """The share of the trees offered at each place that stand there."""
        close = self.closeness(x, z)
        return np.where(close <= HEART, 1.0, np.where(close <= 1.0, FRINGE_SHARE, LONE_SHARE))

    def outcrops(self, x: Any, z: Any) -> np.ndarray:
        """How much of the ground at each place is bare rock, 0 to 1: patches in the open."""
        u = (np.asarray(x, dtype='d') - self.origin) / OUTCROP_METRES
        v = (np.asarray(z, dtype='d') - self.origin) / OUTCROP_METRES
        i, j = np.floor(u).astype(int), np.floor(v).astype(int)
        fu, fv = u - i, v - j
        fu, fv = fu * fu * (3.0 - 2.0 * fu), fv * fv * (3.0 - 2.0 * fv)
        size = self._noise.shape[0]

        def at(di: int, dj: int) -> np.ndarray:
            found: np.ndarray = self._noise[(j + dj) % size, (i + di) % size]
            return found
        value = ((at(0, 0) * (1 - fu) + at(1, 0) * fu) * (1 - fv)
                 + (at(0, 1) * (1 - fu) + at(1, 1) * fu) * fv)
        rock = np.clip((value - OUTCROP_LEVEL) / 0.08, 0.0, 1.0)
        # Fading in clear of the fringe.
        open_ground = np.clip((self.closeness(x, z) - 1.0) / 0.4, 0.0, 1.0)
        found: np.ndarray = rock * open_ground
        return found
