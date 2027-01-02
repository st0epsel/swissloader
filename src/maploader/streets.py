"""Streets, tracks and paths: their course and surface come from the base map, their width and
colour from the photo. Everything follows rules."""

from __future__ import annotations

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

from .filters import LUM

WIDTHS = {
    "trail": 0.7,
    "path": 0.9,
    "footway": 1.4,
    "track": 2.6,
    "minor": 3.6,
    "service": 3.0,
    "tertiary": 5.8,
    "secondary": 6.6,
    "primary": 7.5,
    "motorway": 11.0,
}  # [m], where the photo doesn't tell
NO_WAY = {"rail", "transit", "aerialway_goods", "mask_terrain"}
MARKED = {"secondary", "primary", "motorway"}  # with a line in the middle
CAR = 2.4  # [m] wide enough for cars
CELL = 0.75  # [m] cells of the picture of distances
EDGE, MIDDLE = 25.0, 20.0  # grey levels per metre: from the edge; across from the middle
DASH = 9.0  # [m] a dash and its gap


class Streets:
    """Points along all ways, from the corner of the area [m]."""

    def __init__(self, features, area: float):
        self.area, self.lines = area, []
        for name, kind, p, lines in features:
            c = p.get("class")
            if name != "transportation" or kind != 2 or c in NO_WAY or p.get("brunnel"):
                continue
            unpaved = {"track", "path", "trail"}
            paved = p["surface"] == "paved" if p.get("surface") else c not in unpaved
            for q in lines:
                q = np.asarray(q, float)
                step = np.hypot(*np.diff(q, axis=0).T)
                q, step = q[np.r_[True, step > 0.05]], step[step > 0.05]
                if len(q) < 2 or q.max() < 0 or q.min() > area:
                    continue
                s = np.r_[0, np.cumsum(step)]
                n = max(2, int(s[-1] / 2) + 1)
                t = np.linspace(0, s[-1], n)
                at = np.column_stack([np.interp(t, s, q[:, k]) for k in (0, 1)])
                way = np.gradient(at, axis=0)
                way /= np.maximum(np.hypot(*way.T), 1e-9)[:, None]
                self.lines.append({
                    "at": at, "way": way, "wide": np.full(n, WIDTHS.get(c, 3.5)), "s": t,
                    "paved": bool(paved), "marked": c in MARKED, "class": c,
                })  # fmt: skip

    def measure(self, look, step: float, hidden, least=CAR) -> int:
        """Width and exact place of streets from the photo: as far to both sides as the colour
        stays that of the middle. look(x, y): colour, or not a number outside the photo.
        hidden(x, y): under trees."""
        off = np.arange(-8, 8 + step / 2, step)
        mid, found = np.abs(off) < 0.9, 0
        for one in self.lines:
            if one["wide"][0] < least or len(one["at"]) < 5:
                continue
            side = np.column_stack([-one["way"][:, 1], one["way"][:, 0]])
            p = one["at"][:, None] + side[:, None] * off[None, :, None]
            c = look(p[..., 0], p[..., 1])
            ok = np.isfinite(c[..., 0]).all(1) & ~hidden(*one["at"].T)
            if ok.sum() < 5:
                continue
            c = c[ok]
            usual = np.median(c[:, mid], axis=1, keepdims=True)
            alike = np.abs(c - usual).max(2) < 0.13 * usual.mean(2) + 7
            share = ndimage.uniform_filter1d(alike.mean(0), 3)
            k = len(off) // 2
            left = right = k
            while left > 0 and share[left - 1] > 0.55:
                left -= 1
            while right < len(off) - 1 and share[right + 1] > 0.55:
                right += 1
            wide = (right - left + 1) * step
            usual_wide = one["wide"][0]
            if not 0.6 * usual_wide < wide < 1.7 * usual_wide:
                continue  # a square, a car park, or nothing to be seen
            shift = np.clip((off[left] + off[right]) / 2, -1.2, 1.2)
            one["wide"] = np.full(len(one["at"]), wide)
            one["at"] = one["at"] + side * shift
            found += 1
        return found

    def _all(self, key, of=None):
        lines = self.lines if of is None else [v for v in self.lines if of(v)]
        if not lines:
            return np.zeros((0, 2)) if key in ("at", "way") else np.zeros(0)
        one = lambda v: v[key] if np.ndim(v[key]) else np.full(len(v["at"]), v[key])
        return np.concatenate([one(v) for v in lines])

    def nearest(self, cars: bool):
        """A function: x, y -> distance, and the place on the nearest way."""
        of = (lambda v: v["wide"][0] >= CAR) if cars else None
        p = self._all("at", of)
        if not len(p):
            return None
        tree = cKDTree(p)

        def find(x, y):
            d, i = tree.query((x, y))
            return float(d), *p[i]

        return find

    def picture(self) -> tuple[np.ndarray, np.ndarray]:
        """For the viewer, rows from south to north: distance to the edge, surface with the
        rhythm of the dashes, distance from the middle of marked streets. And the distance to the
        edge in metres (inside positive)."""
        n = round(self.area / CELL)
        inside = np.full((n, n), -5.0, np.float32)
        paved = np.zeros((n, n), np.float32)
        across = np.full((n, n), 6.0, np.float32)
        order = sorted(self.lines, key=lambda v: (v["marked"], v["paved"], v["wide"][0]))
        for one in order:
            p, half = one["at"], one["wide"][0] / 2
            keep = np.unique(np.r_[np.arange(0, len(p), 4), len(p) - 1])  # long pieces are faster
            if _bent(p) > 0.02:
                keep = np.arange(len(p))
            reach = half + 5 if half * 2 >= CAR else half + 2.5
            for a, b, s0 in zip(p[keep[:-1]], p[keep[1:]], one["s"][keep[:-1]], strict=True):
                lo = np.maximum(((np.minimum(a, b) - reach) / CELL).astype(int), 0)
                hi = np.minimum(((np.maximum(a, b) + reach) / CELL).astype(int) + 2, n)
                if (hi <= lo).any():
                    continue
                box = np.s_[lo[1] : hi[1], lo[0] : hi[0]]
                x = (np.arange(lo[0], hi[0]) + 0.5) * CELL - a[0]
                y = ((np.arange(lo[1], hi[1]) + 0.5) * CELL - a[1])[:, None]
                d = b - a
                length = max(np.hypot(*d), 1e-6)
                d = d / length
                along, lateral = x * d[0] + y * d[1], y * d[0] - x * d[1]
                far = np.hypot(along - np.clip(along, 0, length), lateral)
                new = half - far
                mine = new > np.maximum(inside[box], -1.5)
                wave = np.abs(((s0 + along) / DASH) % 1 * 2 - 1)
                paved[box] = np.where(mine, 0.6 + 0.4 * wave if one["paved"] else 0.0, paved[box])
                if one["marked"]:
                    on = mine & (along > -0.4) & (along < length + 0.4) & (np.abs(lateral) < 6)
                    across[box] = np.where(on, lateral, across[box])
                elif half * 2 >= CAR:
                    across[box] = np.where(mine & (new > 0), 6.0, across[box])
                inside[box] = np.maximum(inside[box], new)
        rgb = np.dstack([128 + EDGE * inside, 255 * paved, 128 + MIDDLE * across])
        return np.clip(rgb, 0, 255).astype(np.uint8), inside

    def colours(self, look, hidden) -> tuple[np.ndarray, np.ndarray]:
        """The colour of the surface along all ways without cars, shadows and trees: places and
        colours."""
        out = []
        for one in self.lines:
            side = np.column_stack([-one["way"][:, 1], one["way"][:, 0]])
            t = np.linspace(-0.32, 0.32, 5) * one["wide"][0]
            p = one["at"][:, None] + side[:, None] * t[None, :, None]
            c = look(p[..., 0], p[..., 1])
            c = np.where(hidden(p[..., 0], p[..., 1])[..., None], np.nan, c)
            if one["paved"]:  # asphalt and concrete are grey; blue is light of the sky
                c = c + 0.7 * ((c @ LUM)[..., None] - c)
            n = len(c)
            got = np.full((n, 3), np.nan)
            for i in range(0, n, 3):  # a car is shorter than 14 m
                block = c[max(0, i - 3) : i + 4].reshape(-1, 3)
                block = block[np.isfinite(block[:, 0])]
                if len(block) >= 6:
                    got[i : i + 3] = np.median(block, axis=0)
            out.append(got)
        if not out:
            return np.zeros((0, 2)), np.zeros((0, 3))
        for paved in (True, False):  # nothing seen of it: like the others of its kind
            mine = [i for i, v in enumerate(self.lines) if v["paved"] == paved]
            seen = [out[i][np.isfinite(out[i][:, 0])] for i in mine]
            usual = np.concatenate(seen) if seen else np.zeros((0, 3))
            usual = np.median(usual, axis=0) if len(usual) else np.array([140.0, 138, 134])
            for i in mine:
                ok = np.isfinite(out[i][:, 0])
                ok &= np.nan_to_num(out[i] @ LUM) > 0.72 * (usual @ LUM)  # the rest is shade
                k = np.arange(len(ok))
                for c in range(3):
                    out[i][:, c] = np.interp(k, k[ok], out[i][ok, c]) if ok.any() else usual[c]
                grey = out[i] @ LUM  # what is still green or dark was grass or shade
                low = 0.7 * (usual @ LUM)
                out[i] *= np.clip(low / np.maximum(grey, 1), 1, 3)[:, None]
                out[i] = 0.75 * out[i] + 0.25 * usual * (out[i] @ LUM / (usual @ LUM))[:, None]
        return self._all("at"), np.concatenate(out)

    def painted(self, photo, inside, colours, corner, step) -> np.ndarray:
        """The photo with clean streets. inside: distance to the edge at its pixels; corner: of
        the photo in the area; step: size of its pixels."""
        places, c = colours
        i, j = np.nonzero(inside > -0.4)
        if not len(i) or not len(places):
            return photo
        at = np.column_stack([(j + 0.5) * step + corner[0], (i + 0.5) * step + corner[1]])
        d, k = cKDTree(places).query(at, k=range(1, min(3, len(places)) + 1), workers=4)
        w = 1 / (d + 0.3) ** 2
        new = (c[k] * w[..., None]).sum(1) / w.sum(1)[:, None]
        show = np.clip((inside[i, j] + 0.4) / 0.6, 0, 1)[:, None] * 0.88
        out = np.array(photo, np.float32)
        out[i, j] += (new - out[i, j]) * show
        return out

    def levelled(self, z, inside, corner, step) -> np.ndarray:
        """Terrain that is level across the streets for cars. z: heights at corners of cells."""
        of = lambda v: v["wide"][0] >= CAR
        p, way = self._all("at", of), self._all("way", of)
        i, j = np.nonzero(inside > -1.5)
        if not len(p) or not len(i):
            return z
        look = lambda q: ndimage.map_coordinates(
            z, [(q[:, 1] - corner[1]) / step, (q[:, 0] - corner[0]) / step], order=1, mode="nearest"
        )
        size = (np.array(z.shape[::-1]) - 1) * step
        middle, rise, start = np.zeros(len(p)), np.zeros(len(p)), 0
        for one in (v for v in self.lines if of(v)):
            n = len(one["at"])
            h = ndimage.gaussian_filter1d(look(one["at"]), 1.5, mode="nearest")
            middle[start : start + n] = h
            rise[start : start + n] = np.gradient(h, one["s"])
            start += n
        q = p - corner
        on = ((q > -5) & (q < size + 5)).all(1)
        if not on.any():
            return z
        p, way, middle, rise = p[on], way[on], middle[on], rise[on]
        at = np.column_stack([j * step + corner[0], i * step + corner[1]])
        d, k = cKDTree(p).query(at, k=range(1, min(3, len(p)) + 1))
        along = np.einsum("nkj,nkj->nk", at[:, None] - p[k], way[k])
        w = 1 / (d + 0.2) ** 2
        level = ((middle[k] + np.clip(rise[k], -0.3, 0.3) * along) * w).sum(1) / w.sum(1)
        out = np.array(z)
        near = d[:, 0] < 9
        show = np.clip((inside[i, j] + 1.5) / 1.5, 0, 1) * near
        # Where the ground isn't level at all, a wall or a ramp, it stays as it is.
        show = show * np.clip(2 - np.abs(level - z[i, j]) / 0.6, 0, 1)
        out[i, j] += (level - z[i, j]) * show
        return out


def _bent(p) -> float:
    """Largest distance of points in fours from the straight line between every fourth."""
    k = np.arange(len(p))
    few = np.unique(np.r_[np.arange(0, len(p), 4), len(p) - 1])
    return max(np.abs(np.interp(k, few, p[few, i]) - p[:, i]).max() for i in (0, 1))
