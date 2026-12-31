"""A landscape of 3 x 3 km: coarse everywhere, with fine tiles where the course runs.

Real: terrain, colours of the ground, places and heights of trees, shapes of houses.
Invented, always the same for the same seed: kinds of trees, windows, materials, boulders,
undergrowth. The result is described in docs/format.md.
"""

from __future__ import annotations

import heapq
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

from . import cover, format, horizon, looks, skies, swisstopo
from .buildings import PLASTER, TILES, Mesh, house, in_triangles

Image.MAX_IMAGE_PIXELS = 100_000_000
AREA, COARSE = 3000.0, 2.0  # [m] side of the landscape; its terrain and kinds of ground
TILE, STEP, MASK, PHOTO = 250.0, 0.5, 0.25, 0.2  # [m] fine tiles: terrain, kinds, photo
COVER = {"landcover", "transportation", "water"}
WIDTHS = {
    "trail": 0.7,
    "path": 0.9,
    "footway": 1.2,
    "track": 2.4,
    "minor": 3.0,
    "service": 3.0,
    "tertiary": 5.5,
    "secondary": 6.5,
    "primary": 7.5,
    "motorway": 11.0,
}  # [m]
NO_WAY = {"rail", "aerialway_goods", "mask_terrain"}
SUN = (0.28, -0.75, 0.95)  # east, north, up: as the shadows in the photo of the Buergenstock
TREE_KINDS = [
    *({"shape": "broadleaf", "seed": s, "tall": True, "tint": t}
      for s, t in ((1, "#a4cc90"), (2, "#8fbd80"), (3, "#b2d094"))),
    *({"shape": "broadleaf", "seed": s, "tall": False, "tint": t}
      for s, t in ((4, "#a8d092"), (5, "#98c486"), (6, "#bcd698"))),
    *({"shape": "fir", "seed": s, "tall": True, "tint": t}
      for s, t in ((7, "#a8bda0"), (8, "#b4c29c"))),
]  # fmt: skip


def _discs(shape, step, x, y, r) -> np.ndarray:
    """True inside circles; x east, y north from the corner [m]."""
    out = np.zeros(shape, bool)
    for a, b, c in zip(x, y, r, strict=True):
        j0, j1 = max(0, int((a - c) / step)), min(shape[1], int((a + c) / step) + 2)
        i0, i1 = max(0, int((b - c) / step)), min(shape[0], int((b + c) / step) + 2)
        if j1 > j0 and i1 > i0:
            jj, ii = np.meshgrid(np.arange(j0, j1) * step, np.arange(i0, i1) * step)
            out[i0:i1, j0:j1] |= (jj - a) ** 2 + (ii - b) ** 2 < c * c
    return out


def _blur(a, sigma: float) -> np.ndarray:
    """Gaussian blur; wide ones on a coarser grid, which looks the same and is much faster."""
    a, k = np.asarray(a, np.float32), max(1, int(sigma // 6))
    if k == 1:
        return ndimage.gaussian_filter(a, sigma)
    h, w = (-(-v // k) * k for v in a.shape)
    b = np.pad(a, ((0, h - a.shape[0]), (0, w - a.shape[1])), mode="edge")
    b = ndimage.gaussian_filter(b.reshape(h // k, k, w // k, k).mean((1, 3)), sigma / k)
    at = [(np.arange(n) - (k - 1) / 2) / k for n in a.shape]
    i, j = (np.clip(v, 0, n - 1) for v, n in zip(at, b.shape, strict=True))
    i0, j0 = (np.minimum(v.astype(int), n - 2) for v, n in zip((i, j), b.shape, strict=True))
    f, g = (i - i0)[:, None].astype(np.float32), (j - j0)[None].astype(np.float32)
    rows = b[i0] * (1 - f) + b[i0 + 1] * f
    return rows[:, j0] * (1 - g) + rows[:, j0 + 1] * g


def _filled(colour: np.ndarray, bad: np.ndarray, avoid: np.ndarray) -> np.ndarray:
    """Replaces bad places by the colours around them, from near to far; not by those of places
    to avoid."""
    source, need, made = ~(bad | avoid), bad.astype(float), np.zeros_like(colour)
    for sigma in (4, 12, 40, 120, 300):
        w = _blur(source, sigma)
        near = np.dstack([_blur(c * source, sigma) for c in np.moveaxis(colour, 2, 0)])
        share = np.clip(w * 8, 0, 1) * need
        made += share[..., None] * near / np.maximum(w, 1e-6)[..., None]
        need -= share
    return np.where(bad[..., None], made + need[..., None] * colour, colour)


def _drawn(n: int, step: float, areas=(), lines=()) -> np.ndarray:
    """Areas (lists of rings; holes stay free) and lines (points, width) as a grid of 0 and 1."""
    total = np.zeros((n, n), bool)
    dots = lambda ring: [tuple(p) for p in np.asarray(ring) / step]
    for rings in areas:
        im = np.zeros((n, n), bool)
        for ring in rings:
            one = Image.new("1", (n, n))
            ImageDraw.Draw(one).polygon(dots(ring), fill=1)
            im ^= np.asarray(one)
        total |= im
    one = Image.new("1", (n, n))
    draw = ImageDraw.Draw(one)
    for points, width in lines:
        draw.line(dots(points), fill=1, width=max(1, round(width / step)), joint="curve")
    return total | np.asarray(one)


def _route(cost: np.ndarray, points) -> np.ndarray:
    """The cheapest way through a grid past all points (Dijkstra with a goal, A*)."""
    way = []
    for a, b in zip(points[:-1], points[1:], strict=True):
        best, back, heap = {a: 0.0}, {}, [(0.0, a)]
        while heap:
            _, p = heapq.heappop(heap)
            if p == b:
                break
            for di in (-1, 0, 1):
                for dj in (-1, 0, 1):
                    q = (p[0] + di, p[1] + dj)
                    if (di or dj) and 0 <= q[0] < cost.shape[0] and 0 <= q[1] < cost.shape[1]:
                        c = best[p] + np.hypot(di, dj) * cost[q]
                        if c < best.get(q, np.inf):
                            best[q], back[q] = c, p
                            heapq.heappush(heap, (c + np.hypot(q[0] - b[0], q[1] - b[1]), q))
        leg = [b]
        while leg[-1] != a:
            leg.append(back[leg[-1]])
        way += leg[::-1][:-1]
    return np.array(way, float)


def graded(a):
    """The photo is taken through a lot of air: more colour, and meadows a little greener."""
    a = (a / 255.0) ** 2.2
    grey = (a @ [0.21, 0.72, 0.07])[..., None]
    a = np.clip(grey + 1.22 * (a - grey), 0, 1) * [0.98, 0.98, 0.82]
    return np.clip(a, 0, 1) ** (1 / 2.2) * 255


def _picture(data) -> np.ndarray:
    """Rows from south to north."""
    return np.asarray(Image.open(BytesIO(data)).convert("RGB"))[::-1]


def _save(a, path: Path, quality=90):
    Image.fromarray(np.clip(a[::-1], 0, 255).astype(np.uint8)).save(path, quality=quality)


def _ways(features) -> list:
    return [
        (line, WIDTHS.get(p.get("class"), 3.5))
        for name, kind, p, q in features
        if name == "transportation" and kind == 2 and not p.get("brunnel")
        and p.get("class") not in NO_WAY
        for line in q
    ]  # fmt: skip


def _areas(features, layer: str, kinds: set) -> list:
    return [q for name, k, p, q in features if name == layer and k == 3 and p.get("class") in kinds]


def _rock(store, corner) -> np.ndarray:
    """Drawn rock of the whole area, on the coarse grid."""
    side = int(AREA // 1000)

    def block(k):
        e, n = corner[0] + 1000 * (k % side), corner[1] + 1000 * (k // side)
        return cover.rock(cover.drawn_map(store, e, n, 1000, 4000))[::8, ::8]

    with ThreadPoolExecutor(4) as pool:
        got = list(pool.map(block, range(side * side)))
    a = np.vstack([np.hstack(got[i : i + side]) for i in range(0, len(got), side)])
    return np.pad(a, ((0, 1), (0, 1)), mode="edge").astype(float)


def _kinds(grass, gravel, wood, rock) -> bytes:
    a = np.dstack([grass, gravel, wood, rock])
    return (np.clip(a, 0, 1) * 255).astype(np.uint8).tobytes()


def make(store: swisstopo.Store, out: Path, east: float, north: float, title="", seed=1, sun=SUN,
         route=((0.5, 0.27), (0.68, 0.38), (0.63, 0.57), (0.47, 0.67), (0.34, 0.56), (0.38, 0.38)),
         say=print) -> dict:  # fmt: skip
    """Writes the landscape with its middle at (east, north); four fine tiles in the middle."""
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    mid, size = np.array([east, north], float), 2 * TILE
    east, north = mid - size / 2  # from here on the corner of the fine part
    corner = mid - AREA / 2
    with ThreadPoolExecutor(8) as pool:
        jobs = {
            "z": pool.submit(swisstopo.terrain, store, east, north, size, STEP),
            "z2": pool.submit(swisstopo.terrain, store, *corner, AREA, COARSE),
            "houses": pool.submit(swisstopo.houses, store, *mid, AREA),
            "trees": pool.submit(swisstopo.trees, store, *corner, AREA),
            "photo": pool.submit(swisstopo.photo, store, east, north, size, 5000),
            "area": pool.submit(swisstopo.photo, store, *corner, AREA, 4096),
            "cover": pool.submit(cover.features, store, east, north, size, COVER),
            "cover2": pool.submit(cover.features, store, *corner, AREA, COVER),
            "rock2": pool.submit(_rock, store, corner),
            "conifers": pool.submit(cover.conifers, store, *corner, AREA, 300),
            "map": pool.submit(cover.drawn_map, store, east, north, size, round(size / MASK)),
            "surfaces": pool.submit(looks.surfaces, store, out),
            "models": pool.submit(looks.models, store, out),
            "leaves": pool.submit(looks.leaf_cards, store, out),
            "firs": pool.submit(looks.fir_cards, store, out),
            "skies": pool.submit(skies.make, store, out, np.array(sun)),
        }
        got = {k: j.result() for k, j in jobs.items()}
    say("downloaded and read")
    z, big = got["z"], got["z2"]
    zero = float(big[big.shape[0] // 2, big.shape[1] // 2])
    # At its rim the fine terrain passes into the coarse one, so that there is no step.
    k = np.arange(z.shape[0]) * STEP
    at = [(k + north - corner[1]) / COARSE, (k + east - corner[0]) / COARSE]
    rough = ndimage.map_coordinates(big, np.meshgrid(*at, indexing="ij"), order=1)
    rim = np.minimum(k, size - k)
    w = np.clip(np.minimum(rim[:, None], rim[None]) / 6, 0, 1)
    z = w * z + (1 - w) * rough
    ground = lambda x, y: ndimage.map_coordinates(z, [y / STEP, x / STEP], order=1, mode="nearest")
    wide = lambda x, y: ndimage.map_coordinates(  # x, y from the corner of the fine part
        big, [(y + north - corner[1]) / COARSE, (x + east - corner[0]) / COARSE],
        order=1, mode="nearest")  # fmt: skip

    # Houses: those in the fine part in detail, all others as they are.
    local = np.array([east, north, 0.0])
    mesh, rest, prints = Mesh(), Mesh(), []
    for h in got["houses"]:
        c = h["tris"].reshape(-1, 3)
        if h["kind"].startswith(("Unterird", "Gebaeude unsicht")):
            continue
        q = c - local
        if (q[:, :2].max(0) > 0).all() and (q[:, :2].min(0) < size).all():
            one = {**h, "tris": h["tris"] - local}
            house(mesh, one, float(ground(q[:, 0], q[:, 1]).max()), rng)
            prints.append(one["tris"][..., :2])
        elif np.abs(c[:, :2] - mid).max() < AREA / 2:
            plaster = PLASTER + (0.03 if rng.random() < 0.35 else 0.3)
            for p, m in (("wall", plaster), ("roof", TILES)):
                t = h["tris"][h["part"] == p] - local
                if len(t):
                    q = t.reshape(-1, 3)
                    rest.add(t, np.column_stack([q[:, 0] + q[:, 1], q[:, 2] - q[:, 2].min()]), m)
    meshes = {}
    for name, m in (("houses", mesh), ("around", rest)):
        row = np.zeros((0, 9))
        if m.pos:
            pos = np.vstack(m.pos) - [size / 2, size / 2, zero]
            row = np.column_stack(
                [pos, np.vstack(m.normal), np.vstack(m.uv), np.concatenate(m.mat)]
            )
        format.raw(out / f"{name}.f32", row)
        meshes[name] = {"file": f"{name}.f32", "count": len(row), "columns": format.CORNERS,
                        "solid": True}  # fmt: skip

    # Trees: place and height are real; fir or broadleaf is not known.
    t = got["trees"]
    x, y, high = t[:, 0] - east, t[:, 1] - north, t[:, 3]
    inside = (x > 0) & (y > 0) & (x < size) & (y < size)
    n = round(size / MASK) + 1
    foot = np.zeros((n, n), bool)
    gx, gy = np.meshgrid(np.arange(n) * MASK, np.arange(n) * MASK)
    for p in prints:
        lo, hi = p.min((0, 1)) - 1, p.max((0, 1)) + 1
        sel = (gx >= lo[0]) & (gx <= hi[0]) & (gy >= lo[1]) & (gy <= hi[1])
        if sel.any():
            foot[sel] |= in_triangles(np.stack([gx[sel], gy[sel]], 1), p)
    at = lambda a, x, y: a[np.clip((y / MASK).round().astype(int), 0, n - 1),
                           np.clip((x / MASK).round().astype(int), 0, n - 1)]  # fmt: skip
    keep = ~(inside & at(ndimage.binary_dilation(foot, iterations=4), x, y)) & (high > 2.5)
    x, y, high, inside = x[keep], y[keep], high[keep], inside[keep]
    # x and y are measured from the corner of the fine part.
    cell = lambda v, m: np.clip(((v + (AREA - size) / 2) / m).astype(int), 0, round(AREA / m) - 1)
    wood = np.zeros((round(AREA / 10),) * 2)
    np.add.at(wood, (cell(y, 10), cell(x, 10)), 1)
    wood = _blur(wood, 1.5)
    dense = wood[cell(y, 10), cell(x, 10)] > 0.35
    share = cover.conifer_share(got["conifers"])
    fir = (rng.random(len(x)) < np.where(dense, share[cell(y, 10), cell(x, 10)], 0.04)) & (high > 9)

    # Ground: the photo without what stands on it, and what kind of ground it is.
    photo = np.asarray(Image.open(BytesIO(got["photo"])).convert("RGB").resize((n, n)))[::-1]
    c = photo.astype(float)
    bright, sat = c.mean(2), np.ptp(c, axis=2) / np.maximum(c.max(2), 1)
    single = inside & ~dense
    crown = _discs((n, n), MASK, x[single], y[single], 0.32 * high[single] + 1.2)
    woods, ways = _areas(got["cover"], "landcover", {"wood"}), _ways(got["cover"])
    # In the photo the crowns reach a little beyond the edge on the map.
    wooded = _drawn(n, MASK, woods)
    under = ndimage.binary_dilation(wooded, iterations=round(5 / MASK))
    forest = _blur(wooded.astype(float), 1.5 / MASK)
    soft = _blur(bright, 1.5)
    meadow = ~under & (bright > 70)
    usual = _blur(np.where(meadow, bright, 0.0), 50)
    usual /= np.maximum(_blur(meadow.astype(float), 50), 0.02)
    dark = ndimage.binary_dilation((soft < 0.84 * usual) | (soft < 62), iterations=7)
    grey = _blur(((sat < 0.2) & (bright > 105)).astype(float), 1.6) > 0.5
    label, m = ndimage.label(grey & ~foot & ~crown)
    sizes = ndimage.sum(np.ones_like(label), label, np.arange(m + 1))
    drawn = _drawn(n, MASK, lines=ways)
    near_way = ndimage.binary_dilation(drawn | foot, iterations=round(6 / MASK))
    path = drawn | ((sizes[label] > 25 / MASK**2) & (label > 0) & near_way)
    odd = path & (dark | (sat > 0.25))  # a tree above the lane, or grass beside it
    bad = (crown | ndimage.binary_dilation(foot, iterations=6) | dark | under) & (~path | odd)
    wet = _drawn(n, MASK, _areas(got["cover"], "water", {"lake", "river", "pool"}))
    bad &= ~wet  # water is dark too
    clean = _filled(c, bad, ndimage.binary_dilation(path | wet, iterations=4))
    clean[odd] = 0.35 * clean[odd] + 0.65 * np.array([150.0, 146.0, 136.0])
    slope = np.hypot(*np.gradient(z, STEP))
    slope = ndimage.zoom(slope, (n / z.shape[0], n / z.shape[1]), order=1)
    drawing = ndimage.zoom(cover.rock(got["map"]).astype(float), n / round(size / MASK), order=1)
    drawing = np.pad(drawing, ((0, n - drawing.shape[0]), (0, n - drawing.shape[1])), mode="edge")
    steep = np.clip((slope - 1.0) / 0.5, 0, 1)
    rock = _blur(np.maximum(steep, drawing * np.clip(slope / 0.8, 0, 1)), 2)
    # Gaps in the woods are filled with invented trees.
    gap = (forest > 0.5) & (rock < 0.6) & ~foot & ~path
    known = np.stack([x[inside], y[inside]], 1)
    extra = []
    for _ in range(17000):
        p = rng.random(2) * size
        if at(gap, p[:1], p[1:])[0] and np.hypot(*(known - p).T).min() > 4.6:
            known = np.vstack([known, p])
            extra.append([*p, rng.uniform(13, 25)])
    if extra:
        ex = np.array(extra)
        x, y, high = np.r_[x, ex[:, 0]], np.r_[y, ex[:, 1]], np.r_[high, ex[:, 2]]
        inside, dense = (np.r_[a, np.ones(len(ex), bool)] for a in (inside, dense))
        fir = np.r_[fir, rng.random(len(ex)) < share[cell(ex[:, 1], 10), cell(ex[:, 0], 10)]]

    path_soft = _blur(path.astype(float), 1.5)
    grass = (1 - path_soft) * (1 - rock) * ~ndimage.binary_dilation(foot, iterations=2)
    kinds = [grass, path_soft, forest * (1 - path_soft), rock]
    pixels = round(size / PHOTO)
    full = Image.open(BytesIO(got["photo"])).convert("RGB").resize((pixels, pixels), Image.BOX)
    full = np.asarray(full).astype(float)
    swap = _blur(((clean != c).any(2)).astype(float), 1)[::-1]
    up = lambda a: np.asarray(Image.fromarray(a).resize((pixels, pixels), Image.BILINEAR))
    w = (up((swap * 255).astype(np.uint8)) / 255.0)[..., None]

    done = graded(full * (1 - w) + up(np.clip(clean[::-1], 0, 255).astype(np.uint8)) * w)[::-1]

    # Cut into tiles.
    per = lambda step: round(TILE / step)
    tiles, half = [], round(AREA / TILE / 2)
    for i in range(2):
        for j in range(2):
            name = f"tile_{half - 1 + j}_{half - 1 + i}"
            part = lambda a, m, i=i, j=j, over=1: a[i * m : (i + 1) * m + over,
                                                    j * m : (j + 1) * m + over]  # fmt: skip
            format.raw(out / f"{name}.f32", part(z, per(STEP)) - zero)
            (out / f"{name}.u8").write_bytes(_kinds(*(part(a, per(MASK)) for a in kinds)))
            _save(part(done, per(PHOTO), over=0), out / f"{name}.jpg", 91)
            tiles.append({"at": [half - 1 + j, half - 1 + i], "heights": f"{name}.f32",
                          "ground": f"{name}.u8", "photo": f"{name}.jpg"})  # fmt: skip

    # The whole area, coarse.
    m = round(AREA / COARSE) + 1
    format.raw(out / "area.f32", big - zero)
    _save(graded(_picture(got["area"]).astype(np.float32)), out / "area.jpg", 88)
    blur = _blur
    way = blur(_drawn(m, COARSE, lines=_ways(got["cover2"])), 0.5)
    wood = blur(_drawn(m, COARSE, _areas(got["cover2"], "landcover", {"wood"})), 0.7)
    lake = _drawn(m, COARSE, _areas(got["cover2"], "water", {"lake", "river"}))
    slope = np.hypot(*np.gradient(big, COARSE))
    stone = blur(np.maximum(np.clip((slope - 1.0) / 0.5, 0, 1),
                            got["rock2"] * np.clip(slope / 0.8, 0, 1)), 0.7)  # fmt: skip
    shore = np.clip(blur(lake, 0.6) * 1.4 - 0.2, 0, 1)
    dry = 1 - shore
    (out / "area.u8").write_bytes(_kinds((1 - way) * (1 - stone) * dry, way * dry,
                                         wood * (1 - way) * dry, stone * dry))  # fmt: skip
    (out / "area_water.u8").write_bytes((shore * 255).astype(np.uint8).tobytes())

    # Trees: which shape, how wide, how turned. All of it is in the file, because trees are solid.
    drowned = shore[cell(y, COARSE), cell(x, COARSE)] > 0.5
    x, y, high, inside, fir = (a[~drowned] for a in (x, y, high, inside, fir))
    pick, turn, w = rng.random((3, len(x)))
    kind = np.where(fir, 6 + (pick > 0.5), np.where(high > 13, 0, 3) + (3 * pick).astype(int))
    broad = np.where(fir, 1.05, 0.95 + 0.35 * w)
    in_fine = np.clip(x, 0, size), np.clip(y, 0, size)
    stand = np.where(inside, ground(*in_fine), wide(x, y)) - zero
    trunk = np.where(fir, 0.015, np.where(kind < 3, 0.015, 0.023)) * high * broad
    crown = np.where(fir, 0.18, np.where(kind < 3, 0.33, 0.42)) * high * broad
    rows = np.column_stack([x - size / 2, y - size / 2, stand, high, kind, 2 * np.pi * turn,
                            broad, trunk, crown])  # fmt: skip
    format.raw(out / "trees.f32", rows)
    tables = {"trees": {"file": "trees.f32", "count": len(rows), "columns": format.TREES}}

    # Boulders and undergrowth.
    free = ~foot & (path_soft < 0.1)
    edge = np.clip(1 - np.abs(forest - 0.35) / 0.35, 0, 1)
    for name, count, weight, (low, top), tilt in (
        ("rock", 390, free * (0.004 + rock + 0.15 * forest), (0.35, 2.2), 0.5),
        ("fern", 2500, free * (forest**2 + 0.6 * edge) + 1e-9, (0.5, 0.9), 0.0),
        ("shrub", 1170, free * (edge + 0.15 * forest) + 1e-9, (0.8, 1.7), 0.0),
    ):
        i, j = np.unravel_index(
            rng.choice(weight.size, count, p=weight.ravel() / weight.sum()), weight.shape
        )
        px, py = j * MASK, i * MASK
        big_ = low + (top - low) * rng.random(count) ** 2.5
        up_ = ground(px, py) - zero - (0.15 * big_ if name == "rock" else 0.03)
        a = np.column_stack(
            [
                px - size / 2,
                py - size / 2,
                up_,
                big_,
                2 * np.pi * rng.random(count),
                tilt * (2 * rng.random(count) - 1),
            ]
        )
        format.raw(out / f"{name}.f32", a)
        tables[name] = {"file": f"{name}.f32", "count": count, "columns": format.THINGS}
        got["models"][name] |= {"file": f"m_{name}.bin", "picture": f"m_{name}.png",
                                "solid": name == "rock"}  # fmt: skip

    # A way through at low height that keeps clear of trees and houses.
    s = 1.0
    m = round(size / s) + 1
    trunk = _discs((m, m), s, x[inside], y[inside], np.full(inside.sum(), 0.6))
    solid = trunk | foot[:: round(s / MASK), :: round(s / MASK)][:m, :m]
    room = ndimage.distance_transform_edt(~solid) * s
    cost = 1 + 60 * np.exp(-room / 2.0) + 500 * (room < 1.5)
    stops = [(int(b * (m - 1)), int(a * (m - 1))) for a, b in (*route, route[0])]
    stops = [min(((i, j) for i in range(max(0, p[0] - 12), min(m, p[0] + 13))
                  for j in range(max(0, p[1] - 12), min(m, p[1] + 13))),
                 key=lambda q, p=p: cost[q] * 3 + np.hypot(q[0] - p[0], q[1] - p[1]))
             for p in stops]  # fmt: skip
    way = _route(cost, stops)
    smooth = ndimage.gaussian_filter1d(way, 5, axis=0, mode="wrap")
    clear = float(ndimage.map_coordinates(room, smooth.T, order=1).min())
    e, f = smooth[:, 1] * s, smooth[:, 0] * s
    line = np.column_stack([e - size / 2, f - size / 2, ground(e, f) - zero])
    format.raw(out / "course.f32", line)
    near = lambda x, y: float(wide(np.array([x + size / 2]), np.array([y + size / 2]))[0]) - zero
    far = horizon.make(store, out, mid, zero, near, AREA / 2, 40_000.0, graded)
    return format.finish(out, {
        "name": out.name.removeprefix(".").removesuffix(".part"), "title": title, "seed": seed,
        "sources": [f"© {swisstopo.SOURCE}", looks.SOURCE],
        "place": {"crs": "EPSG:2056", "east": mid[0], "north": mid[1], "altitude": zero},
        "size": AREA, "sun": (np.array(sun) / np.linalg.norm(sun)).round(5).tolist(),
        "area": {"step": COARSE, "heights": "area.f32", "ground": "area.u8", "photo": "area.jpg",
                 "water": "area_water.u8"},
        "tiles": {"size": TILE, "step": STEP, "ground_step": MASK, "photo_step": PHOTO,
                  "list": tiles},
        "horizon": far, "skies": got["skies"], "tables": tables, "tree_kinds": TREE_KINDS,
        "meshes": meshes, "models": got["models"], "textures": got["surfaces"],
        "course": {"file": "course.f32", "count": len(line), "clear": round(clear, 2)},
    })  # fmt: skip
