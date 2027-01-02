"""Triangles of houses, and houses from their outline on the map."""

from __future__ import annotations

import numpy as np


def in_triangles(p, tris) -> np.ndarray:
    a, b, c = tris[:, 0], tris[:, 1], tris[:, 2]
    side = lambda u, v: (
        (v[:, 0] - u[:, 0]) * (p[:, None, 1] - u[:, 1])
        - (v[:, 1] - u[:, 1]) * (p[:, None, 0] - u[:, 0])
    )
    s = np.stack([side(a, b), side(b, c), side(c, a)])
    return ((s >= -1e-6).all(0) | (s <= 1e-6).all(0)).any(1)


class Mesh:
    """Triangles with texture coordinates [m], a material, the number of the house and what the
    viewer has to paint on them."""

    def __init__(self):
        self.pos, self.uv, self.mat, self.of, self.paint = [], [], [], [], []
        self.house = -1

    def add(self, tris, uv, mat, paint=0):
        tris = np.asarray(tris, float).reshape(-1, 3)
        self.pos.append(tris)
        self.uv.append(np.asarray(uv, float).reshape(-1, 2))
        for a, v in ((self.mat, mat), (self.of, self.house), (self.paint, paint)):
            a.append(np.full(len(tris), v, np.float32))

    def box(self, middle, along, out, size, mat, sides=False, front=None):
        """A box with its axes along the wall, out of it and upwards. sides: without the back,
        which nobody sees. front: material and paint of the front, if it is another one."""
        axes = np.array([along, out, [0, 0, 1.0]])
        half = np.asarray(size, float) / 2
        for k in range(3):
            i, j = (k + 1) % 3, (k + 2) % 3
            if k == 1:
                i, j = 0, 2  # upright, as it is seen from outside
            for s in (-1, 1):
                if sides and k == 1 and s < 0:
                    continue
                c = middle + s * half[k] * axes[k]
                a, b = half[i] * axes[i], half[j] * axes[j]
                q = [c - a - b, c + a - b, c + a + b, c - a + b]
                w, h = 2 * half[i], 2 * half[j]
                t = [[0, 0], [w, 0], [w, h], [0, h]]
                pick = [0, 1, 2, 0, 2, 3]
                m = front if front and k == 1 and s > 0 else (mat, 0)
                self.add([q[n] for n in pick], [t[n] for n in pick], *m)

    def rows(self, origin) -> np.ndarray:
        if not self.pos:
            return np.zeros((0, 8))
        rest = (np.concatenate(a) for a in (self.mat, self.of, self.paint))
        return np.column_stack([np.vstack(self.pos) - origin, np.vstack(self.uv), *rest])


def from_outline(ring, surface, ground) -> dict | None:
    """A house from its outline on the map, where there is no model of it: the narrowest rectangle
    around it with a gable roof along its longer side. Eaves and ridge are as high as the surface
    model says. ring: (n, 2) in metres; surface, ground: heights at places (x, y)."""
    p = np.asarray(ring, float)
    edges = np.diff(np.vstack([p, p[:1]]), axis=0)
    edges = edges[np.hypot(*edges.T) > 0.3]
    if len(edges) < 3:
        return None
    best = None
    for a in np.arctan2(edges[:, 1], edges[:, 0]):
        axes = np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]])
        q = p @ axes.T
        size = np.ptp(q, axis=0)
        if best is None or size.prod() < best[0]:
            best = size.prod(), axes, q.min(0), q.max(0)
    area, axes, lo, hi = best
    if area < 9 or min(hi - lo) < 2:
        return None
    if (hi - lo)[0] < (hi - lo)[1]:  # first axis along the ridge
        axes, lo, hi = axes[::-1], lo[::-1], hi[::-1]
    u, v = np.meshgrid(np.linspace(0.05, 0.95, 12), np.linspace(0.05, 0.95, 12))
    inside = (lo + np.stack([u.ravel(), v.ravel()], 1) * (hi - lo)) @ axes
    top = surface(inside[:, 0], inside[:, 1])
    top = top[np.isfinite(top)]
    floor = ground(inside[:, 0], inside[:, 1])
    if not len(top) or np.median(top) - floor.max() < 1.5:
        return None  # not there when the surface was measured
    ridge = np.percentile(top, 90)
    eaves = np.clip(np.percentile(top, 25), floor.max() + 1.5, ridge - 0.02 * (hi - lo)[1])
    at = lambda s, t, z: np.array([*((lo + np.array([s, t]) * (hi - lo)) @ axes), z])
    low = floor.min() - 0.5
    c = [(0, 0), (1, 0), (1, 1), (0, 1)]
    walls, roof = [], []
    for (s0, t0), (s1, t1) in zip(c, c[1:] + c[:1], strict=True):
        a, b, d, e = at(s0, t0, low), at(s1, t1, low), at(s1, t1, eaves), at(s0, t0, eaves)
        walls += [[a, b, d], [a, d, e]]
    for s in (0, 1):
        walls.append([at(s, 0, eaves), at(s, 1, eaves), at(s, 0.5, ridge)])
    for t in (0, 1):
        a, b, d, e = at(0, t, eaves), at(1, t, eaves), at(1, 0.5, ridge), at(0, 0.5, ridge)
        roof += [[a, b, d], [a, d, e]]
    return {"kind": "from the map", "tris": np.array(walls + roof),
            "part": np.array(["wall"] * len(walls) + ["roof"] * len(roof))}  # fmt: skip
