"""Distant terrain as a wheel of rings and spokes around the area, without the slopes that can't
be seen from there."""

from __future__ import annotations

import struct
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

import numpy as np
from PIL import Image
from scipy import ndimage

from . import swisstopo

EARTH = 6_371_000 / (1 - 0.13)  # [m] radius, with the usual refraction of light


def lzw(data: bytes) -> bytes:
    """Unpacks LZW as used in TIFF."""
    out, bits, have, width, at = [], 0, 0, 9, 0
    table: list[bytes] = [bytes([i]) for i in range(256)] + [b"", b""]
    start, last = list(table), b""
    while True:
        while have < width:
            if at >= len(data):
                return b"".join(out)
            bits, have, at = (bits << 8 | data[at]) & 0xFFFFFFFF, have + 8, at + 1
        code = bits >> (have - width) & ((1 << width) - 1)
        have -= width
        if code == 256:
            table, width, last = list(start), 9, b""
            continue
        if code == 257:
            return b"".join(out)
        if not last:
            word = table[code]
        else:
            word = table[code] if code < len(table) else last + last[:1]
            table.append(last + word[:1])
        out.append(word)
        last = word
        if len(table) >= (1 << width) - 1 and width < 12:
            width += 1


class Coarse:
    """swissALTIRegio, of which only the needed tiles of a coarse level are downloaded."""

    def __init__(self, store: swisstopo.Store, step: float):
        self.store = store
        files = swisstopo.assets(store, "swissaltiregio", 2.67e6, 1.2e6)
        self.url = next(v for k, v in files.items() if k.endswith("swissaltiregio_2056_5728.tif"))
        size = {1: 1, 2: 1, 3: 2, 4: 4, 5: 8, 12: 8, 16: 8}
        code = {1: "B", 2: "B", 3: "H", 4: "I", 5: "II", 12: "d", 16: "Q"}
        if (head := self._read(0, 16))[:4] != b"II+\0":
            raise ValueError("the coarse terrain has another format than expected")
        at, base = struct.unpack("<Q", head[8:16])[0], None
        while at:
            n = struct.unpack("<Q", self._read(at, 8))[0]
            block = self._read(at + 8, 20 * n + 8)
            tags = {}
            for i in range(n):
                tag, kind, count, value = struct.unpack("<HHQ8s", block[20 * i : 20 * i + 20])
                if tag in (256, 257, 259, 317, 322, 324, 325, 33550, 33922):
                    long = size[kind] * count
                    if long > 8:
                        value = self._read(struct.unpack("<Q", value)[0], long)
                    tags[tag] = struct.unpack(f"<{count}{code[kind]}", value[:long])
            base = base or tags
            self.step = base[33550][0] * round(base[256][0] / tags[256][0])
            if self.step >= step or not struct.unpack("<Q", block[-8:])[0]:
                break
            at = struct.unpack("<Q", block[-8:])[0]
        if tags[259][0] != 5 or tags.get(317, (1,))[0] != 1:
            raise ValueError("the coarse terrain is packed in another way than expected")
        self.tags, self.corner = tags, base[33922][3:5]

    def _read(self, at: int, length: int) -> bytes:
        return self.store.get(self.url, (at, length))

    def square(self, east, north, half: float) -> tuple[np.ndarray, float, float]:
        """Heights around a point, rows from south to north, and the place of the first value."""
        w, h, t = self.tags[256][0], self.tags[257][0], self.tags[322][0]
        col, row = (east - self.corner[0]) / self.step, (self.corner[1] - north) / self.step
        k = half / self.step
        c0, c1 = max(0, int((col - k) // t)), min((w - 1) // t, int((col + k) // t))
        r0, r1 = max(0, int((row - k) // t)), min((h - 1) // t, int((row + k) // t))
        across = -(-w // t)

        cells = [r * across + c for r in range(r0, r1 + 1) for c in range(c0, c1 + 1)]
        path = lambda i: self.store.folder / f"coarse_{self.step:g}_{self.tags[324][i]}.npy"
        new = [i for i in cells if self.tags[325][i] and not path(i).exists()]
        if new:  # unpacking is slow: on all cores, and only once
            with ThreadPoolExecutor(6) as pool:
                raw = list(
                    pool.map(lambda i: self._read(self.tags[324][i], self.tags[325][i]), new)
                )
            with ProcessPoolExecutor() as pool:
                for i, data in zip(new, pool.map(lzw, raw), strict=True):
                    np.save(path(i), np.frombuffer(data, "<f4")[: t * t].reshape(t, t))
        empty = np.full((t, t), np.nan, np.float32)
        got = [np.load(path(i)) if self.tags[325][i] else empty for i in cells]
        n = c1 - c0 + 1
        z = np.vstack([np.hstack(got[i : i + n]) for i in range(0, len(got), n)])
        z = np.where((z < -400) | (z > 5000), np.nan, z)[::-1]
        first = self.corner[0] + (c0 * t + 0.5) * self.step
        return z, first, self.corner[1] - ((r1 + 1) * t - 0.5) * self.step


def _filled(z):
    """Where there is no data (abroad), the terrain goes on as at its edge."""
    gap = np.isnan(z)
    if not gap.any():
        return z
    return z[tuple(ndimage.distance_transform_edt(gap, return_distances=False,
                                                  return_indices=True))]  # fmt: skip


def make(store, out, middle, zero: float, near, inner: float, outer: float, graded,
         spokes=1024, rings=160) -> dict:  # fmt: skip
    """``near``: function (east, north) from the origin -> height, for the viewpoints."""
    levels = []
    for step, half in ((10.0, 4000.0), (40.0, outer * 1.06)):
        coarse = Coarse(store, step)
        levels.append((*coarse.square(*middle, half), coarse.step, half))
    levels = [(_filled(z), *rest) for z, *rest in levels]

    def read(k, e, n):
        z, e0, n0, step, _ = levels[k]
        at = [(n + middle[1] - n0) / step, (e + middle[0] - e0) / step]
        return ndimage.map_coordinates(z, at, order=1, mode="nearest")

    def height(e, n):  # the finer one near the area, with a soft change
        w = np.clip((levels[0][4] - np.maximum(abs(e), abs(n))) / 800, 0, 1)
        return w * read(0, e, n) + (1 - w) * read(1, e, n)

    radius = inner * (outer / inner) ** (np.arange(rings) / (rings - 1))
    turn = np.arange(spokes) * 2 * np.pi / spokes
    e, n = np.outer(radius, np.sin(turn)), np.outer(radius, np.cos(turn))
    up = height(e, n) - zero - (radius**2 / (2 * EARTH))[:, None]

    # Lakes are perfectly level in the data.
    z, e0, n0, step, _ = levels[1]
    flat = ndimage.maximum_filter(z, 3) - ndimage.minimum_filter(z, 3) < 0.02
    flat = ndimage.binary_opening(flat, np.ones((3, 3)))
    label, m = ndimage.label(flat)
    large = ndimage.sum(flat, label, np.arange(m + 1)) > 60
    lake = ndimage.binary_dilation(large[label] & flat).astype(np.float32)

    # Seen from places all over the area, low and high.
    seen = np.zeros((rings, spokes), bool)
    steps = 200.0 * ((outer * 1.05) / 200.0) ** (np.arange(420) / 419)
    fine = np.arange(2 * spokes) * np.pi / spokes
    ratio = np.log(outer / inner)
    for a in np.linspace(-0.9, 0.9, 5) * inner:
        for b in np.linspace(-0.9, 0.9, 5) * inner:
            pe, pn = a + np.outer(steps, np.sin(fine)), b + np.outer(steps, np.cos(fine))
            there = height(pe, pn) - zero - (steps**2 / (2 * EARTH))[:, None]
            r, t = np.hypot(pe, pn), np.arctan2(pe, pn)
            i = np.clip(np.round(np.log(r / inner) / ratio * (rings - 1)), 0, rings - 1)
            j = np.round(t / (2 * np.pi) * spokes).astype(int) % spokes
            ok = (r >= inner * 0.98) & (r <= outer * 1.02)
            for above in (3.0, 120.0):
                angle = (there - float(near(a, b)) - above) / steps[:, None]
                free = ok & (angle >= np.maximum.accumulate(angle, axis=0) - 0.0015)
                seen[i[free].astype(int), j[free]] = True
    wide = np.concatenate([seen[:, -3:], seen, seen[:, :3]], axis=1)
    seen = ndimage.binary_dilation(wide, np.ones((3, 3)), iterations=2)[:, 3:-3]
    seen[:2] = True

    # The photo on the same wheel, from four squares.
    w, h = 4096, 2048
    r = inner * (outer / inner) ** ((np.arange(h) + 0.5) / h)
    t = (np.arange(w) + 0.5) * 2 * np.pi / w
    pe, pn = np.outer(r, np.sin(t)), np.outer(r, np.cos(t))
    water = ndimage.map_coordinates(
        lake, [(pn + middle[1] - n0) / step, (pe + middle[0] - e0) / step], order=1)  # fmt: skip
    colour, done = np.zeros((h, w, 3), np.float32), np.zeros((h, w), bool)
    for s, scale in ((6000.0, 2.5), (12_000.0, 5.0), (32_000.0, 10.0), (2.0 * outer, 20.0)):
        a = swisstopo.coarse_photo(store, middle[0] - s / 2, middle[1] - s / 2, s, scale)
        inside = ~done & (np.maximum(abs(pe), abs(pn)) < s / 2)
        at = [(pn[inside] + s / 2) / scale - 0.5, (pe[inside] + s / 2) / scale - 0.5]
        for k in range(3):
            colour[inside, k] = ndimage.map_coordinates(
                a[..., k].astype(np.float32), at, order=1, mode="nearest")  # fmt: skip
        done |= inside
    white = (colour.min(2) > 250) | ~done  # no photo abroad
    if white.any() and not white.all():
        near_ = ndimage.distance_transform_edt(white, return_distances=False, return_indices=True)
        colour = colour[tuple(near_)]
    Image.fromarray(graded(colour)[::-1].astype(np.uint8)).save(out / "horizon.jpg", quality=88)
    water = (np.clip(water, 0, 1)[::4, ::2] * 255).astype(np.uint8)
    (out / "horizon.f32").write_bytes(up.astype("<f4").tobytes())
    (out / "horizon_seen.u8").write_bytes(seen.astype(np.uint8).tobytes())
    (out / "horizon_water.u8").write_bytes(water.tobytes())
    return {"spokes": spokes, "rings": rings, "inner": inner, "outer": outer,
            "heights": "horizon.f32", "seen": "horizon_seen.u8", "photo": "horizon.jpg",
            "water": {"file": "horizon_water.u8", "width": w // 2, "height": h // 4}}  # fmt: skip
