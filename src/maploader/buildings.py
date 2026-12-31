"""Houses: walls and roofs are real; windows, doors, shutters and materials are invented."""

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
    """Triangles with normal, texture coordinates and a material number."""

    def __init__(self):
        self.pos, self.normal, self.uv, self.mat = [], [], [], []

    def add(self, tris, uv, mat, normal=None):
        tris = np.asarray(tris, float).reshape(-1, 3, 3)
        if normal is None:
            normal = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
            normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-9)
        self.pos.append(tris.reshape(-1, 3))
        self.normal.append(np.repeat(np.broadcast_to(normal, (len(tris), 3)), 3, axis=0))
        self.uv.append(np.asarray(uv, float).reshape(-1, 2))
        self.mat.append(np.full(3 * len(tris), mat))

    def box(self, middle, along, out, size, mat):
        """A box with its axes along the wall, out of it and upwards."""
        up = np.array([0, 0, 1.0])
        axes = np.array([along, out, up])
        half = np.asarray(size) / 2
        for k in range(3):
            i, j = (k + 1) % 3, (k + 2) % 3
            for s in (-1, 1):
                c = middle + s * half[k] * axes[k]
                a, b = half[i] * axes[i], half[j] * axes[j]
                q = [c - a - b, c + a - b, c + a + b, c - a + b]
                w, h = 2 * half[i], 2 * half[j]
                t = [[0, 0], [w, 0], [w, h], [0, h]]
                pick = [0, 1, 2, 0, 2, 3]
                self.add([q[m] for m in pick], [t[m] for m in pick], mat, s * axes[k])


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


PLASTER, WOOD, TILES, GLASS, WHITE, SHUTTER, STONE = range(7)


def tinted(colour) -> float:
    """The material of a roof with its colour (0 to 255) in the decimals: 4 bits for red, green
    and blue each."""
    r, g, b = (int(np.clip(round(v / 17), 0, 15)) for v in colour)
    return TILES + (256 * r + 16 * g + b + 0.5) / 4096


def house(mesh: Mesh, one: dict, floor: float, rng, roofing: float = TILES):
    tris, part = one["tris"], one["part"]
    walls, roof = tris[part == "wall"], tris[part == "roof"]
    if not len(walls):
        walls = np.zeros((0, 3, 3))
    top = tris[..., 2].max()
    spread = np.ptp(tris[..., :2].reshape(-1, 2), axis=0).max()
    barn = rng.random() < 0.45 or spread < 7
    base = 0.6 if barn else 3.0  # height of the plastered part
    n = np.cross(walls[:, 1] - walls[:, 0], walls[:, 2] - walls[:, 0])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
    middle = tris.reshape(-1, 3).mean(0)
    # Walls that lie in the same plane belong together.
    flat = np.abs(n[:, 2]) < 0.2
    angle = np.arctan2(n[:, 1], n[:, 0]) % np.pi
    direction = np.stack([np.cos(angle), np.sin(angle), 0 * angle], 1)
    offset = np.einsum("ij,ij->i", walls[:, 0] - middle, direction)
    keys = np.round(np.stack([(angle / np.pi * 60) % 60, offset / 0.3], 1)).astype(int)
    for key in np.unique(keys[flat], axis=0):
        w = walls[flat & (keys == key).all(1)]
        d = direction[flat & (keys == key).all(1)][0]
        out = d * (1 if (w.reshape(-1, 3).mean(0) - middle) @ d > 0 else -1)
        along = np.array([-out[1], out[0], 0.0])
        flat2 = np.stack([(w - middle) @ along, w[..., 2] - floor], -1)
        mesh.add(w, flat2, PLASTER, out)  # the shader makes it wood above `base`
        mesh.mat[-1] = np.full(3 * len(w), PLASTER) + base / 100
        u0, u1 = flat2[..., 0].min(), flat2[..., 0].max()
        v1 = flat2[..., 1].max()
        if u1 - u0 < 2.6:
            continue
        columns = max(1, int((u1 - u0 - 0.8) / (5.5 if barn else 2.7)))
        door = rng.integers(columns) if rng.random() < 0.5 else -1
        for c in range(columns):
            u = u0 + (u1 - u0) * (c + 0.5) / columns
            for storey in range(int(v1 // 2.8) + 1):
                high = 2.05 if c == door and storey == 0 else 1.25
                wide = 1.0 if high > 2 or not barn else 0.8
                v = 1.05 if high > 2 else 1.65 + 2.8 * storey
                e, f = wide / 2 + 0.45, high / 2 + 0.2
                corners = np.array([[u + a * e, v + b * f * (0 if high > 2 and b < 0 else 1)]
                                    for a in (-1, 0, 1) for b in (-1, 0, 1)])  # fmt: skip
                if not in_triangles(corners, flat2).all():
                    continue
                q = middle + along * u + out * ((w[0, 0] - middle) @ out)
                q[2] = floor + v
                if high > 2:
                    mesh.box(q + out * 0.02, along, out, (wide + 0.2, 0.12, high + 0.1), WHITE)
                    mesh.box(q + out * 0.05, along, out, (wide, 0.12, high), SHUTTER)
                    continue
                mesh.box(q, along, out, (wide + 0.16, 0.14, high + 0.16), WHITE)
                mesh.box(q + out * 0.02, along, out, (wide, 0.12, high), GLASS)
                mesh.box(q + out * 0.03, along, out, (0.06, 0.13, high), WHITE)
                mesh.box(q + out * 0.03, along, out, (wide, 0.13, 0.05), WHITE)
                sill = q + out * 0.08 - np.array([0, 0, high / 2 + 0.08])
                mesh.box(sill, along, out, (wide + 0.3, 0.2, 0.06), STONE)
                if not barn:
                    for s in (-1, 1):
                        at = q + along * s * (wide / 2 + 0.33) + out * 0.04
                        mesh.box(at, along, out, (0.48, 0.05, high + 0.1), SHUTTER)
    # The roof gets a thickness: a lower side and edges.
    if len(roof):
        m = np.cross(roof[:, 1] - roof[:, 0], roof[:, 2] - roof[:, 0])
        m /= np.maximum(np.linalg.norm(m, axis=1, keepdims=True), 1e-9)
        m *= np.where(m[:, 2:] < 0, -1, 1)
        down = np.stack([m[:, 0], m[:, 1], 0 * m[:, 0]], 1)
        size = np.linalg.norm(down, axis=1, keepdims=True)
        down = np.where(size > 0.02, down / np.maximum(size, 1e-9), [1.0, 0, 0])
        across = np.stack([-down[:, 1], down[:, 0], 0 * down[:, 0]], 1)
        fall = np.cross(across, m)
        rel = roof - middle
        uv = np.stack(
            [np.einsum("ijk,ik->ij", rel, across), np.einsum("ijk,ik->ij", rel, fall)], -1
        )
        thick = np.array([0, 0, 0.2])
        up = roof + [0, 0, 0.06]
        mesh.add(up, uv, roofing, m)
        mesh.add(up - thick, uv, WOOD, -m)
        q = np.round(up, 2)
        count: dict = {}
        for t in q:
            for i in range(3):
                e = tuple(sorted([tuple(t[i]), tuple(t[(i + 1) % 3])]))
                count[e] = count.get(e, 0) + 1
        for (a, b), k in count.items():
            a, b = np.array(a), np.array(b)
            length = np.linalg.norm(b - a)
            if k == 1 and length > 0.05:
                quad = [a, b, b - thick, a, b - thick, a - thick]
                t = [[0, 0], [length, 0], [length, 0.2], [0, 0], [length, 0.2], [0, 0.2]]
                mesh.add(quad, t, WOOD)
        if spread > 9 and not barn:
            best = np.argmax(roof[..., 2].max(1))
            at = roof[best].mean(0)
            mesh.box(np.array([at[0], at[1], top + 0.1]), np.array([1.0, 0, 0]),
                     np.array([0, 1.0, 0]), (0.7, 0.7, 2.2), STONE)  # fmt: skip
