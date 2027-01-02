"""Downloads and reads open geodata of swisstopo: terrain, houses, trees and aerial photos.

Terms: free use, the source has to be named (``SOURCE``).
"""

from __future__ import annotations

import io
import json
import os
import re
import struct
import threading
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha1
from pathlib import Path

import numpy as np

from .geo import lv95, rough_lonlat

SOURCE = "Bundesamt für Landestopografie swisstopo"
STAC = "https://data.geo.admin.ch/api/stac/v0.9/collections/ch.swisstopo."
TREES = "https://3d.geo.admin.ch/ch.swisstopo.vegetation.3d/v1/tileset.json"
WMS = "https://wms.geo.admin.ch/"
WMTS = "https://wmts.geo.admin.ch/1.0.0/ch.swisstopo.swissimage/default/current/2056/"
SCALES = {20.0: 19, 10.0: 20, 5.0: 21, 2.5: 22, 2.0: 23}  # [m] per pixel -> level of the tiles
HOSTS = {"data.geo.admin.ch", "3d.geo.admin.ch", "wms.geo.admin.ch", "wmts.geo.admin.ch",
         "vectortiles.geo.admin.ch", "api3.geo.admin.ch",
         "api.polyhaven.com", "dl.polyhaven.org"}  # fmt: skip
MAX_BYTES = 400_000_000  # of one file, also unpacked
MAX_UNPACKED = 6_000_000_000  # of a file that is read piece by piece


class Store:
    """Downloads, each only once."""

    def __init__(self, folder: Path):
        self.folder = folder
        folder.mkdir(parents=True, exist_ok=True)

    def get(self, url: str, part: tuple[int, int] | None = None) -> bytes:
        """A file, or a part of it: first byte and length."""
        if urllib.parse.urlsplit(url).hostname not in HOSTS:
            raise ValueError(f"unexpected address {url}")
        key = f"{url} {part}" if part else url
        path = self.folder / sha1(key.encode()).hexdigest()
        if not path.exists():
            headers = {"User-Agent": "maploader"}
            if part:
                headers["Range"] = f"bytes={part[0]}-{part[0] + part[1] - 1}"
            request = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(request, timeout=120) as r:
                if part and r.status != 206:
                    raise ValueError(f"{url} can't be read in parts")
                data = r.read(MAX_BYTES + 1)
            if len(data) > MAX_BYTES:
                raise ValueError(f"{url} is too large")
            # A name of its own, so that builds running side by side can share the folder.
            new = path.with_name(f"{path.name}.{os.getpid()}_{threading.get_ident()}.part")
            new.write_bytes(data)
            new.replace(path)
        return path.read_bytes()

    def json(self, url: str):
        return json.loads(self.get(url))


def unzip(data: bytes) -> bytes:
    """The largest file of an archive."""
    z = zipfile.ZipFile(io.BytesIO(data))
    info = max(z.infolist(), key=lambda i: i.file_size)
    if info.file_size > MAX_BYTES:
        raise ValueError(f"{info.filename} is too large")
    return z.read(info)


def assets(store: Store, collection: str, east: float, north: float) -> dict[str, str]:
    """Files of a data set at a place, newest last: name -> address."""
    lon, lat = rough_lonlat(east, north)
    box = f"{lon - 1e-5:.6f},{lat - 1e-5:.6f},{lon + 1e-5:.6f},{lat + 1e-5:.6f}"
    found = store.json(f"{STAC}{collection}/items?bbox={box}&limit=100")["features"]
    return dict(sorted((k, a["href"]) for f in found for k, a in f["assets"].items()))


# --------------------------------------------------------------------------- terrain
def terrain_tile(store: Store, e_km: int, n_km: int, step: float) -> np.ndarray:
    """Heights of one km² [m above sea], rows from south to north, cell centres."""
    path = store.folder / f"terrain_{e_km}_{n_km}_{step}.npy"
    if not path.exists():
        files = assets(store, "swissalti3d", e_km * 1000 + 500, n_km * 1000 + 500)
        end = f"_{e_km}-{n_km}_{step:g}_2056_5728.xyz.zip"
        names = [k for k in files if k.endswith(end)]
        if not names:
            raise ValueError(f"no terrain for {e_km}-{n_km}")
        text = unzip(store.get(files[names[-1]])).split(b"\n", 1)[1]
        xyz = np.array(text.split(), dtype=np.float64).reshape(-1, 3)
        n = round(1000 / step)
        z = np.full((n, n), np.nan, np.float32)
        col = np.floor((xyz[:, 0] - e_km * 1000) / step).astype(int)
        row = np.floor((xyz[:, 1] - n_km * 1000) / step).astype(int)
        z[row, col] = xyz[:, 2]
        part = path.with_name(f"{path.stem}.{threading.get_ident()}.npy")
        np.save(part, z)
        part.replace(path)  # whole at once: another one may be looking for it
    return np.load(path)


def terrain(store: Store, east, north, size, step: float) -> np.ndarray:
    """Heights at ``east + i step``, ``north + j step`` (rows north) for a square of ``size``.
    The data has values at cell centres; these are interpolated to the corners."""
    from scipy.ndimage import map_coordinates

    e0, e1 = int((east - step) // 1000), int((east + size + step) // 1000)
    n0, n1 = int((north - step) // 1000), int((north + size + step) // 1000)
    cells = [(e, n) for n in range(n0, n1 + 1) for e in range(e0, e1 + 1)]
    with ThreadPoolExecutor(4) as pool:
        got = list(pool.map(lambda c: terrain_tile(store, *c, step), cells))
    w = e1 - e0 + 1
    z = np.vstack([np.hstack(got[i : i + w]) for i in range(0, len(got), w)])
    if np.isnan(z).any():
        raise ValueError("the terrain has gaps")
    k = np.arange(round(size / step) + 1) * step
    rows = (north + k - n0 * 1000) / step - 0.5
    cols = (east + k - e0 * 1000) / step - 0.5
    return map_coordinates(z, np.meshgrid(rows, cols, indexing="ij"), order=1).astype(np.float32)


# --------------------------------------------------------------------------- surface
def surface(store: Store, east, north, size) -> np.ndarray | None:
    """The highest point, trees and houses included, in cells of 0.5 m of a square; rows from south
    to north. NaN where the data have a gap; None if there are none at all."""
    from PIL import Image

    step, side = 0.5, 2000
    n, i0, j0 = round(size / step), round(north / step), round(east / step)
    out = np.full((n, n), np.nan, np.float32)

    def read(cell):
        e, m = cell
        files = assets(store, "swisssurface3d-raster", e * 1000 + 500, m * 1000 + 500)
        names = [k for k in files if f"_{e}-{m}_0.5_" in k and k.endswith(".tif")]
        if not names:
            return
        im = Image.open(io.BytesIO(store.get(files[names[-1]])))
        if im.size != (side, side):
            raise ValueError(f"{names[-1]} has an unexpected size")
        a = np.asarray(im, np.float32)[::-1]
        i, j = m * side - i0, e * side - j0
        to = (slice(max(0, i), min(n, i + side)), slice(max(0, j), min(n, j + side)))
        part = a[to[0].start - i : to[0].stop - i, to[1].start - j : to[1].stop - j]
        out[to] = np.where(part > -100, part, np.nan)

    cells = [(e, m) for m in range(int(north // 1000), int((north + size - 1) // 1000) + 1)
             for e in range(int(east // 1000), int((east + size - 1) // 1000) + 1)]  # fmt: skip
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(read, cells))
    return None if np.isnan(out).all() else out


# ---------------------------------------------------------------------------- houses
def _buildings(data: bytes):
    """The text of each building of a packed CityGML file. A city takes gigabytes unpacked, so it
    is read piece by piece."""
    z = zipfile.ZipFile(io.BytesIO(data))
    info = max(z.infolist(), key=lambda i: i.file_size)
    if info.file_size > MAX_UNPACKED:
        raise ValueError(f"{info.filename} is too large")
    rest = b""
    with z.open(info) as f:
        while piece := f.read(1 << 24):
            *whole, rest = (rest + piece).split(b"</bldg:Building>")
            for block in whole:
                at = block.find(b"<bldg:Building ")
                if at >= 0:
                    yield block[at:]


SURFACE = re.compile(rb"<bldg:(Roof|Wall)Surface .*?</bldg:\1Surface>", re.S)
NAME = re.compile(rb'<bldg:Building gml:id="([^"]+)"')
RING = re.compile(rb"<gml:Polygon gml:id=.*?<gml:posList[^>]*>([^<]+)<", re.S)
KIND = re.compile(rb'name="OBJEKTART">\s*<gen:value>([^<]+)<')


def houses(store: Store, east: float, north: float, size: float) -> list[dict]:
    """All buildings with their middle in a square with its corner at (east, north): triangles
    (n, 3, 3) in LV95 and heights above sea, and one part ("roof", "wall") per triangle. Empty
    where swisstopo has no file in this format, as in much of the high mountains."""
    found = {}  # the square may lie on several map sheets
    for a, b in (
        (0.5, 0.5),
        (0, 0),
        (0, 1),
        (1, 0),
        (1, 1),
        (0, 0.5),
        (0.5, 0),
        (1, 0.5),
        (0.5, 1),
    ):
        files = assets(store, "swissbuildings3d_3_0", east + a * size, north + b * size)
        for name in (k for k in files if k.endswith(".citygml.zip")):
            sheet = name.split("_2056_")[0].rsplit("_", 1)[1]
            found[sheet] = max(found.get(sheet, ("", "")), (name, files[name]))
    corner, out, known = np.array([east, north]), [], set()
    for _, url in found.values():
        for block in _buildings(store.get(url)):
            name = NAME.search(block)
            if name and name[1] in known:  # a house on the edge of two sheets is in both
                continue
            first = RING.search(block)
            if not first:
                continue
            at = np.array(first[1].split(None, 2)[:2], float) - corner
            if at.min() < -300 or at.max() > size + 300:
                continue
            tris, parts = [], []
            for s in SURFACE.finditer(block):
                for p in RING.finditer(s[0]):
                    ring = np.array(p[1].split(), float).reshape(-1, 3)[:-1]
                    fan = [ring[[0, i, i + 1]] for i in range(1, len(ring) - 1)]
                    tris += fan
                    parts += [s[1].decode().lower()] * len(fan)
            if not tris:
                continue
            tris = np.array(tris)
            middle = (tris[..., :2].min((0, 1)) + tris[..., :2].max((0, 1))) / 2 - corner
            if middle.min() >= 0 and middle.max() < size:
                kind = KIND.search(block)
                known.add(name and name[1])
                out.append({"kind": kind[1].decode() if kind else "", "tris": tris,
                            "part": np.array(parts)})  # fmt: skip
    return out


# ----------------------------------------------------------------------------- trees
def _tree_tiles(store: Store, west, south, east_, north_):
    out = []

    def walk(tile, base, matrix):
        if "transform" in tile:
            matrix = matrix @ np.array(tile["transform"], float).reshape(4, 4).T
        region = tile["boundingVolume"].get("region")
        if region:
            w, s, e, n = np.degrees(region[:4])
            if w > east_ or e < west or s > north_ or n < south:
                return
        content = tile.get("content")
        if content:
            url = urllib.parse.urljoin(base, content.get("uri") or content.get("url"))
            if url.split("?")[0].endswith(".json"):
                walk(store.json(url)["root"], url, matrix)
            else:
                out.append((url, matrix))
        for child in tile.get("children", []):
            walk(child, base, matrix)

    walk(store.json(TREES)["root"], TREES, np.eye(4))
    return out


def _instances(data: bytes) -> list[tuple]:
    """(model, feature table, positions, scales, batch table) of each i3dm in a tile."""
    if data[:4] == b"cmpt":
        out, at = [], 16
        for _ in range(struct.unpack("<I", data[12:16])[0]):
            n = struct.unpack("<I", data[at + 8 : at + 12])[0]
            out += _instances(data[at : at + n])
            at += n
        return out
    if data[:4] != b"i3dm":
        return []
    fj, fb, bj, bb = struct.unpack("<4I", data[12:28])
    head = json.loads(data[32 : 32 + fj])
    body = data[32 + fj : 32 + fj + fb]
    batch = json.loads(data[32 + fj + fb : 32 + fj + fb + bj] or b"{}")
    n = head["INSTANCES_LENGTH"]
    pos = np.frombuffer(body, "<f4", 3 * n, head["POSITION"]["byteOffset"]).reshape(-1, 3)
    pos = pos.astype(float) + np.array(head.get("RTC_CENTER", [0, 0, 0]))
    scale = np.frombuffer(body, "<f4", n, head["SCALE"]["byteOffset"]) if "SCALE" in head else 1.0
    model = data[32 + fj + fb + bj + bb :].decode("utf-8", "replace").strip("\0 ")
    return [(model, head, pos, scale * np.ones(n), batch)]


def trees(store: Store, east, north, size) -> np.ndarray:
    """Single trees in a square: east, north, height over the ellipsoid, scale, kind."""
    (w, s), (e, n) = rough_lonlat(east, north), rough_lonlat(east + size, north + size)
    tiles = _tree_tiles(store, w - 1e-3, s - 1e-3, e + 1e-3, n + 1e-3)

    def tile(at):
        try:
            return store.get(at[0])
        except urllib.error.HTTPError as e:
            # The index also lists tiles that don't exist, near the border; the server says 403
            # to every address it doesn't know.
            if e.code not in (403, 404):
                raise
            return b""

    with ThreadPoolExecutor(6) as pool:
        data = list(pool.map(tile, tiles))
    if tiles and not any(data):
        raise ValueError(f"none of the {len(tiles)} tiles with trees can be read")
    rows = []
    for raw, (_, m) in zip(data, tiles, strict=True):
        for model, _, pos, scale, _ in _instances(raw):
            kind = int((re.search(r"(\d+)\.glb", model) or [0, 0])[1])
            p = lv95(pos @ m[:3, :3].T + m[:3, 3])
            rows.append(np.column_stack([p, scale, np.full(len(p), kind)]))
    t = np.vstack(rows) if rows else np.zeros((0, 5))
    inside = (t[:, 0] >= east) & (t[:, 0] <= east + size) & (t[:, 1] >= north)
    return t[inside & (t[:, 1] <= north + size)]


# ---------------------------------------------------------------------------- photo
def photo(store: Store, east, north, size, pixels: int) -> bytes:
    """Aerial photo of a square as JPEG, north up."""
    query = {
        "SERVICE": "WMS", "REQUEST": "GetMap", "VERSION": "1.3.0", "CRS": "EPSG:2056",
        "LAYERS": "ch.swisstopo.swissimage", "STYLES": "", "FORMAT": "image/jpeg",
        "BBOX": f"{east},{north},{east + size},{north + size}", "WIDTH": pixels, "HEIGHT": pixels,
    }  # fmt: skip
    data = store.get(f"{WMS}?{urllib.parse.urlencode(query)}")
    if data[:2] != b"\xff\xd8":
        raise ValueError(f"no photo: {data[:200]!r}")
    return data


def coarse_photo(store: Store, east, north, size, scale: float) -> np.ndarray:
    """Aerial photo of a large square from ready-made tiles; rows from south to north. White
    where there is none."""
    from PIL import Image

    side = 256 * scale
    c0, c1 = int((east - 2_420_000) // side), int((east + size - 2_420_000) // side)
    r0, r1 = int((1_350_000 - north - size) // side), int((1_350_000 - north) // side)

    def tile(at):
        row, col = at
        try:
            data = store.get(f"{WMTS}{SCALES[scale]}/{col}/{row}.jpeg")
        except urllib.error.HTTPError as e:
            if e.code not in (400, 404):
                raise
            return np.full((256, 256, 3), 255, np.uint8)
        return np.asarray(Image.open(io.BytesIO(data)).convert("RGB"))

    cells = [(r, c) for r in range(r0, r1 + 1) for c in range(c0, c1 + 1)]
    with ThreadPoolExecutor(8) as pool:
        got = list(pool.map(tile, cells))
    w = c1 - c0 + 1
    a = np.vstack([np.hstack(got[i : i + w]) for i in range(0, len(got), w)])
    x = round((east - 2_420_000) / scale) - 256 * c0
    y = round((1_350_000 - north - size) / scale) - 256 * r0
    n = round(size / scale)
    return a[y : y + n, x : x + n][::-1]
