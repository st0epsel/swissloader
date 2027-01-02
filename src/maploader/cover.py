"""What kind of ground is where: the vector tiles of the national base map (swisstopo) and the
share of conifers in woods (National Forest Inventory)."""

from __future__ import annotations

import gzip
import io
import math
import struct
import urllib.parse

import numpy as np
from PIL import Image

from .geo import rough_lonlat
from .swisstopo import WMS, Store

TILES = "https://vectortiles.geo.admin.ch/tiles/ch.swisstopo.base.vt/v1.0.0/{}/{}/{}.pbf"
ZOOM = 14


def _varint(b, i):
    value = shift = 0
    while True:
        value |= (b[i] & 127) << shift
        i += 1
        if b[i - 1] < 128:
            return value, i
        shift += 7


def _message(b):
    """(field, value) of a protobuf message."""
    i = 0
    while i < len(b):
        key, i = _varint(b, i)
        kind = key & 7
        if kind == 0:
            value, i = _varint(b, i)
        elif kind == 2:
            n, i = _varint(b, i)
            value, i = b[i : i + n], i + n
        else:
            n = {1: 8, 5: 4}[kind]
            value, i = struct.unpack("<d" if n == 8 else "<f", b[i : i + n])[0], i + n
        yield key >> 3, value


def _numbers(b):
    out, i = [], 0
    while i < len(b):
        v, i = _varint(b, i)
        out.append(v)
    return out


def _lines(commands):
    """Rings or lines of a geometry, in tile units."""
    out, x, y, i = [], 0, 0, 0
    while i < len(commands):
        what, count = commands[i] & 7, commands[i] >> 3
        i += 1
        if what == 7:
            out[-1].append(out[-1][0])
            continue
        for _ in range(count):
            dx, dy = ((v >> 1) ^ -(v & 1) for v in commands[i : i + 2])
            i, x, y = i + 2, x + dx, y + dy
            if what == 1:
                out.append([])
            out[-1].append((x, y))
    return out


def features(store: Store, east: float, north: float, size: float, layers: set[str]):
    """(layer, kind 1 point / 2 line / 3 area, properties, [points east, north from the corner])."""
    n = 2**ZOOM
    # Web map coordinates of the corners; within a few km a linear relation is exact to 0.1 m.
    base = [(east + a * size, north + b * size) for a, b in ((0, 0), (1, 0), (0, 1), (1, 1))]
    web = []
    for p in base:
        lo, la = rough_lonlat(*p)
        merc = math.asinh(math.tan(math.radians(la)))
        web.append(((lo + 180) / 360 * n, (1 - merc / math.pi) / 2 * n))
    web = np.array(web)
    known = np.column_stack([web - web[0], np.ones(4)])
    to = np.linalg.lstsq(known, np.array(base) - [east, north], rcond=None)[0]
    lo, hi = np.floor(web.min(0)).astype(int), np.floor(web.max(0)).astype(int)
    out = []
    for tx in range(lo[0], hi[0] + 1):
        for ty in range(lo[1], hi[1] + 1):
            raw = store.get(TILES.format(ZOOM, tx, ty))
            raw = gzip.decompress(raw) if raw[:2] == b"\x1f\x8b" else raw
            for field, layer in _message(raw):
                if field != 3:
                    continue
                parts = list(_message(layer))
                name = next(v for f, v in parts if f == 1).decode()
                if name not in layers:
                    continue
                keys = [v.decode() for f, v in parts if f == 3]
                values = [next((x for _, x in _message(v)), None) for f, v in parts if f == 4]
                values = [v.decode() if isinstance(v, bytes) else v for v in values]
                extent = next((v for f, v in parts if f == 5), 4096)
                for f, feature in parts:
                    if f != 2:
                        continue
                    got = dict(_message(feature))
                    tags = _numbers(got.get(2, b""))
                    props = {keys[a]: values[b] for a, b in zip(tags[::2], tags[1::2], strict=True)}
                    rings = []
                    for ring in _lines(_numbers(got.get(4, b""))):
                        p = np.array(ring) / extent + [tx, ty] - web[0]
                        rings.append(np.column_stack([p, np.ones(len(p))]) @ to)
                    out.append((name, got.get(3, 0), props, rings))
    return out


def _picture(store: Store, layer: str, east, north, size, pixels: int) -> np.ndarray:
    """A map layer as a picture, rows from south to north, RGBA."""
    query = {
        "SERVICE": "WMS", "REQUEST": "GetMap", "VERSION": "1.3.0", "CRS": "EPSG:2056",
        "LAYERS": layer, "STYLES": "",
        "FORMAT": "image/png", "TRANSPARENT": "true", "WIDTH": pixels, "HEIGHT": pixels,
        "BBOX": f"{east},{north},{east + size},{north + size}",
    }  # fmt: skip
    data = store.get(f"{WMS}?{urllib.parse.urlencode(query)}")
    return np.asarray(Image.open(io.BytesIO(data)).convert("RGBA"))[::-1]


def conifers(store: Store, east, north, size, pixels: int) -> np.ndarray:
    return _picture(store, "ch.bafu.landesforstinventar-waldmischungsgrad",
                    east, north, size, pixels)  # fmt: skip


MIX = np.array([  # colours of the map: 0 to 10 % broadleaf, 10 to 20 %, ...
    (0, 76, 115), (29, 83, 92), (38, 92, 70), (42, 102, 50), (40, 110, 24),
    (42, 128, 0), (52, 156, 0), (62, 186, 0), (73, 219, 0), (85, 255, 0)], float)  # fmt: skip


def conifer_share(picture: np.ndarray) -> np.ndarray:
    """0 to 1 from the colours of the map, which shows ten steps of the share of broadleaf trees.
    Where the map has no value: a quarter."""
    c = picture[..., None, :3].astype(float)
    step = ((c - MIX) ** 2).sum(-1).argmin(-1)
    return np.where(picture[..., 3] > 128, 0.95 - 0.1 * step, 0.25)


def drawn_map(store: Store, east, north, size, pixels: int) -> np.ndarray:
    return _picture(store, "ch.swisstopo.swisstlm3d-karte-farbe", east, north, size, pixels)


def rock(picture: np.ndarray) -> np.ndarray:
    """Where the national map draws rock: areas of a middle grey, larger than its lines."""
    from scipy import ndimage

    c = picture[..., :3]  # in whole numbers: these pictures are large
    light = c.sum(2, dtype=np.uint16)
    grey = (c.max(2) - c.min(2) < 16) & (light > 3 * 95) & (light < 3 * 212)
    scale = picture.shape[0] / 1200
    area = ndimage.gaussian_filter(grey.astype(np.float32), 9 * scale) > 0.45
    label, n = ndimage.label(area)
    sizes = ndimage.sum(area, label, np.arange(n + 1))
    return ((sizes > 4000 * scale**2) & (np.arange(n + 1) > 0))[label]
