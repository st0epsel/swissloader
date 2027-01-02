"""Where a landscape is fine: square tiles along the course, each worked on with a rim around it,
so that neighbours agree where they meet. Places count in metres from the corner of the area, x
to the east and y to the north."""

from __future__ import annotations

import numpy as np
from scipy import ndimage

from .filters import look_up

TILE, RIM = 100.0, 38.0  # [m] side of a tile; what is worked on around it
STEP, MASK, PHOTO = 0.5, 0.25, 0.2  # [m] terrain, kinds of ground, photo
WIDE, HIGH = 60.0, 80.0  # [m] fine so far beside the course, where it isn't higher than this
START = 90.0  # [m] around the start gate: there one stands, waits and lands
MOST = 100  # tiles; each takes about 3.5 MB of the graphics card's memory
MIDDLE = 600.0  # [m] side of the fine part if there is no course


def middle(area: float) -> list[tuple[int, int]]:
    """The tiles (east, north) in the middle of an area."""
    a, b = (round((area + s * MIDDLE) / 2 / TILE) for s in (-1, 1))
    return [(i, j) for j in range(a, b) for i in range(a, b)]


def along(line, start, ground, area: float) -> list[tuple[int, int]]:
    """The tiles near a course, at most MOST: the nearest ones to it. line: x, y, height; start:
    x, y; ground(x, y): height. Those at the rim of the area stay coarse."""
    line = np.asarray(line, float)
    over = np.maximum(line[:, 2] - ground(line[:, 0], line[:, 1]), 0)
    low = over < HIGH
    k = np.arange(1, round(area / TILE) - 1)
    i, j = (v.ravel() for v in np.meshgrid(k, k))
    beside = lambda p, q: np.maximum(np.maximum(q * TILE - p, p - (q + 1) * TILE), 0)
    away = np.full(len(i), np.inf)
    for (x, y, _), up in zip(line[low], over[low], strict=True):
        d = np.hypot(beside(x, i), beside(y, j))
        away = np.minimum(away, np.where(d < WIDE, np.hypot(d, 0.5 * up), np.inf))
    d = np.hypot(beside(start[0], i), beside(start[1], j))
    away = np.where(d < START, np.minimum(away, 0.5 * d), away)
    best = np.argsort(away, kind="stable")[: min(MOST, int(np.isfinite(away).sum()))]
    return sorted(((int(i[k]), int(j[k])) for k in best), key=lambda t: t[::-1])


class Blocks:
    """The tiles with their rims. Grids of a block have values at the corners of their cells,
    from its south-west corner."""

    size = TILE + 2 * RIM

    def __init__(self, tiles, area: float):
        self.tiles, self.area = list(tiles), area
        side = round(area / TILE)
        self.number = np.full((side, side), -1)
        for k, (i, j) in enumerate(self.tiles):
            self.number[j, i] = k

    def __len__(self):
        return len(self.tiles)

    def corner(self, k: int) -> np.ndarray:
        """Of the block, with its rim."""
        return np.array(self.tiles[k]) * TILE - RIM

    def places(self, k: int, step: float, cells=False):
        """x and y of the values of a grid, or of the middles of its cells."""
        v = (np.arange(round(self.size / step) + (not cells)) + 0.5 * cells) * step
        x0, y0 = self.corner(k)
        return np.meshgrid(x0 + v, y0 + v)

    def which(self, x, y) -> np.ndarray:
        """The tile at each place, -1: none."""
        i, j = (np.floor(np.asarray(v, float) / TILE).astype(int) for v in (x, y))
        ok = (np.minimum(i, j) >= 0) & (np.maximum(i, j) < len(self.number))
        n = len(self.number) - 1
        return np.where(ok, self.number[np.clip(j, 0, n), np.clip(i, 0, n)], -1)

    def inner(self, a: np.ndarray, step: float, over=1) -> np.ndarray:
        """The tile itself out of a grid of its block; over: with the values of its far edge."""
        r, m = round(RIM / step), round(TILE / step) + over
        return a[r : r + m, r : r + m]

    def look(self, grids, x, y, step: float, otherwise, smooth=False, cells=False) -> np.ndarray:
        """Values at places; otherwise: those of places without a tile."""
        x, y = np.asarray(x, float), np.asarray(y, float)
        out, at = np.array(otherwise), self.which(x, y)
        for k in np.unique(at[at >= 0]):
            on = at == k
            p, q = x[on] - self.corner(k)[0], y[on] - self.corner(k)[1]
            if smooth:
                out[on] = ndimage.map_coordinates(grids[k], [q / step, p / step], order=1)
            else:
                half = 0 if cells else step / 2
                out[on] = look_up(grids[k], p + half, q + half, step)
        return out

    def rim(self, k: int, step: float) -> np.ndarray:
        """Distance to the edge of all tiles together, 0 on it and beyond [m]."""
        x, y = self.places(k, step)
        e = step / 4
        corners = [self.which(x + a, y + b) >= 0 for a in (-e, e) for b in (-e, e)]
        return ndimage.distance_transform_edt(np.all(corners, 0)) * step

    def join(self, grids, step: float) -> list[np.ndarray]:
        """The tiles of these grids; neighbours have the same values on their common edge."""
        out = [self.inner(a, step).copy() for a in grids]
        was = [a.copy() for a in out]
        v = np.arange(round(TILE / step) + 1) * step
        for k, (i, j) in enumerate(self.tiles):
            for to, x, y in (
                (np.s_[-1, :], i * TILE + v, np.full(len(v), (j + 1) * TILE)),
                (np.s_[:, -1], np.full(len(v), (i + 1) * TILE), j * TILE + v),
            ):
                at = self.which(x, y)
                for n in np.unique(at[at >= 0]):
                    on = at == n
                    a, b = self.tiles[n]
                    row, col = ((y[on] - b * TILE) / step), ((x[on] - a * TILE) / step)
                    out[k][to][on] = was[n][row.round().astype(int), col.round().astype(int)]
        return out
