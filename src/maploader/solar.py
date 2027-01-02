"""Solar panels on roofs. Which house has them, and how many kW, is known from the register of
power plants; where on the roof they are is looked for in the photo. Where it doesn't show them
(newer than the photo, or too little contrast) they lie where the sun is best."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from .buildings import in_triangles

WIDE, HIGH = 1.04, 1.76  # [m] a panel with its gap
PITCH = 1.35  # [m] from row to row on flat roofs, where panels are tilted
RIM = 0.25  # [m] kept free along the edges of a roof
FLAT = 0.09  # rise per metre
SURE = 0.9  # contrast from which on the photo decides
LUM = np.array([0.2126, 0.7152, 0.0722])


@dataclass
class Plane:
    tris: np.ndarray  # (n, 3, 3)
    flat: np.ndarray  # the same as distances along `across` and `fall` from `origin`
    origin: np.ndarray
    across: np.ndarray
    fall: np.ndarray
    normal: np.ndarray

    def at(self, u, v, off=0.0):
        u, v = np.asarray(u)[..., None], np.asarray(v)[..., None]
        return self.origin + self.across * u + self.fall * v + self.normal * off


@dataclass
class Panels:
    plane: Plane
    at: np.ndarray  # lower left corners (n, 2)
    size: tuple  # along across and fall
    tilted: bool


def power_of_panel(year: float) -> float:
    """[kW] usual in that year."""
    return float(np.interp(year, [2005, 2012, 2018, 2022, 2025], [0.18, 0.25, 0.30, 0.38, 0.43]))


def planes(roof) -> list[Plane]:
    """Even parts of a roof with room for panels."""
    n = np.cross(roof[:, 1] - roof[:, 0], roof[:, 2] - roof[:, 0])
    n *= np.where(n[:, 2:] < 0, -1, 1)
    size = np.linalg.norm(n, axis=1)
    ok = (size > 1e-3) & (n[:, 2] > 0.35 * size)
    roof, n, size = roof[ok], n[ok], size[ok]
    if not len(roof):
        return []
    m = n / size[:, None]
    middle = roof.reshape(-1, 3).mean(0)
    left, out = np.argsort(-size), []
    while len(left):
        first = left[0]
        same = (m[left] @ m[first] > 0.997) & (
            np.abs((roof[left].mean(1) - roof[first].mean(0)) @ m[first]) < 0.25
        )
        t, a = roof[left[same]], n[left[same]].sum(0)
        left = left[~same]
        if np.linalg.norm(a) / 2 < 4:
            continue
        a = a / np.linalg.norm(a)
        if np.hypot(a[0], a[1]) < FLAT * a[2]:  # along the longest edge
            e = (np.roll(t, -1, 1) - t).reshape(-1, 3)
            across = e[np.argmax(np.hypot(e[:, 0], e[:, 1]))] * [1, 1, 0]
        else:
            across = np.array([-a[1], a[0], 0.0])
        across = across / np.linalg.norm(across)
        fall = np.cross(across, a)
        flat = np.stack([(t - middle) @ across, (t - middle) @ fall], -1)
        origin = middle + a * ((t.reshape(-1, 3) - middle) @ a).mean()
        out.append(Plane(t, flat, origin, across, fall, a))
    return out


def _sunny(normal) -> float:
    """Yearly sun on a slope against the best one, about 0.55 to 1."""
    best = np.array([0.0, -np.sin(np.radians(32)), np.cos(np.radians(32))])
    return float(0.35 + 0.65 * max(0.0, normal @ best))


def _grids(p: Plane):
    """Ways to lay panels on a plane: corners on a grid (rows, columns, 2), which of them fit, and
    the size of a panel."""
    even = abs(p.fall[2]) < FLAT
    lo, hi = p.flat.min((0, 1)), p.flat.max((0, 1))
    for w, h in ((WIDE, HIGH), (HIGH, WIDE)):
        su, sv = (w, h) if not even else (w, PITCH if h == WIDE else HIGH + 0.3)
        for a in (0, 0.5):
            for b in (0, 0.5):
                u = np.arange(lo[0] + RIM + a * su, hi[0] - RIM - w + 0.01, su)
                v = np.arange(lo[1] + RIM + b * sv, hi[1] - RIM - h + 0.01, sv)
                if not len(u) or not len(v):
                    continue
                c = np.stack(np.meshgrid(u, v), -1)
                r = RIM * 0.8
                test = np.stack([c + [x, y] for x in (-r, w / 2, w + r) for y in (-r, h + r)], -2)
                fits = in_triangles(test.reshape(-1, 2), p.flat).reshape(*c.shape[:2], 6).all(-1)
                if fits.any():
                    yield c, fits, (w, h)


def _seen(photo, p: Plane, c, size):
    """Brightness (log), blueness and unevenness of the photo at each panel. photo(x, y): RGB."""
    a, b = (np.arange(4) + 0.5) / 4, (np.arange(5) + 0.5) / 5
    g = np.stack(np.meshgrid(a * size[0], b * size[1]), -1).reshape(-1, 2)
    q = p.at(c[..., None, 0] + g[:, 0], c[..., None, 1] + g[:, 1])
    rgb = (np.asarray(photo(q[..., 0], q[..., 1]), float) / 255) ** 2.2
    lum = np.log(rgb @ LUM + 0.004)
    mean = np.median(rgb, axis=-2)
    return np.stack([np.median(lum, -1), (mean[..., 2] - mean[..., 0]) / (mean.sum(-1) + 0.01),
                     lum.std(-1)], -1)  # fmt: skip


def _smooth(s, fits, times=2):
    """Panels lie next to each other: each place counts partly by its neighbours."""
    around = np.array([[0.5, 1, 0.5], [1, 0, 1], [0.5, 1, 0.5]])
    for _ in range(times):
        n = ndimage.convolve(fits.astype(float), around, mode="constant")
        m = ndimage.convolve(np.where(fits, s, 0.0), around, mode="constant")
        s = np.where(fits, 0.5 * s + 0.5 * m / np.maximum(n, 3.5), 0)
    return s


def find(roof, power: float, year: float, photo=None) -> tuple[list[Panels], bool]:
    """Panels of a plant on a roof (triangles), and whether the photo shows them."""
    parts = planes(np.asarray(roof, float))
    want = max(2, round(power / power_of_panel(year)))
    options = []  # for each plane: its grids with what the photo shows there
    for p in parts:
        got = [(c, f, s, _seen(photo, p, c, s) if photo else None) for c, f, s in _grids(p)]
        if got:
            options.append((p, got))
    if not options:
        return [], False
    shown = False
    if photo:
        # Dark and bluish against the rest of this roof.
        every = np.concatenate([s[f] for _, got in options for _, f, _, s in got[:1]])
        usual = np.percentile(every[:, 0], 70)
        value = lambda s: (np.clip((usual - s[..., 0]) / 0.5, -1, 2.0)
                           + np.clip(s[..., 1] / 0.05, -1.5, 1.5)
                           - np.clip((s[..., 2] - 0.35) / 0.3, 0, 1.5))  # fmt: skip
        picked = _choose(options, want, lambda p, c, f, s: value(s) + 1.2 * _sunny(p.normal))
        inside = np.concatenate([value(s)[take] for _, _, _, s, take in picked])
        outside = np.concatenate([value(s)[f & ~take] for _, _, f, s, take in picked] or [[]])
        rest = np.median(outside) if len(outside) > 3 else 0.0
        shown = np.median(inside) - rest > SURE and np.median(inside) > 0.4
    if not shown:

        def value(p, c, f, _, s=(WIDE, HIGH)):
            middle = (p.flat.min((0, 1)) + p.flat.max((0, 1))) / 2
            reach = np.maximum(np.ptp(p.flat, axis=(0, 1)), 1)
            return 15 * _sunny(p.normal) - (np.abs(c + np.array(s) / 2 - middle) / reach).max(-1)

        picked = _choose(options, want, value, smooth=False)
    out = []
    for p, c, _, _, take in picked:
        size = next(s for q, got in options if q is p for cc, _, s, _ in got if cc is c)
        out.append(Panels(p, c[take], size, abs(p.fall[2]) < FLAT))
    return out, bool(shown)


def _choose(options, want, value, smooth=True):
    """The best places of all planes together, on the best grid of each."""
    grids = []
    for p, got in options:
        best = None
        for c, f, _, s in got:
            v = value(p, c, f, s)
            v = _smooth(v, f) if smooth else np.where(f, v, -99.0)
            k = min(want, f.sum())
            total = np.sort(v[f])[-k:].sum()
            if best is None or total > best[0]:
                best = (total, p, c, f, s, v)
        grids.append(best[1:])
    every = np.concatenate([v[f] for _, _, f, _, v in grids])
    least = np.sort(every)[-min(want, len(every))]
    picked = []
    for p, c, f, s, v in grids:
        take = f & (v >= least)
        beside = ndimage.convolve(take.astype(int), [[0, 1, 0], [1, 0, 1], [0, 1, 0]],
                                  mode="constant")  # fmt: skip
        take = (take & (beside > 0)) | (f & (beside >= 3))  # no single ones, no single gaps
        if take.any():
            picked.append((p, c, f, s, take))
    if not picked:  # room for single panels only
        p, c, f, s, v = max(grids, key=lambda g: g[4][g[2]].max())
        picked = [(p, c, f, s, f & (v == v[f].max()))]
    return picked
