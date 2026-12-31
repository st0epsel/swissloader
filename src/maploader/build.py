"""A landscape of 3 x 3 km: coarse everywhere, with fine tiles where the course runs.

Real: terrain, colours of the ground, places and heights of trees, shapes of houses.
Invented, always the same for the same seed: kinds of trees, windows, materials, boulders,
undergrowth. The result is described in docs/format.md.
"""

from __future__ import annotations

import contextlib
import ctypes
import heapq
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

from . import beyond, cover, filters, format, horizon, looks, skies, swisstopo
from .buildings import PLASTER, Mesh, from_outline, house, in_triangles, tinted
from .filters import blur as _blur
from .filters import look_up, ramp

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
CELL = 1.0  # [m] cells of the height of trees and houses
TREES_END = 2400.0  # [m] above sea: no trees higher up in Switzerland, only errors of the data
MORE_TREES = 60_000  # at most so many are added from the surface model
TREE_KINDS = [
    *({"shape": "broadleaf", "seed": s, "tall": True, "tint": t}
      for s, t in ((1, "#a4cc90"), (2, "#8fbd80"), (3, "#b2d094"), (9, "#9cc486"))),
    *({"shape": "broadleaf", "seed": s, "tall": False, "tint": t}
      for s, t in ((4, "#a8d092"), (5, "#98c486"), (6, "#bcd698"), (10, "#a4c890"))),
    *({"shape": "fir", "seed": s, "tall": True, "tint": t}
      for s, t in ((7, "#7f9079"), (8, "#889376"), (11, "#768a71"), (12, "#839179"))),
    *({"shape": "fir", "seed": s, "tall": True, "tint": t, "worn": True}
      for s, t in ((13, "#7d8c72"), (14, "#86906f"), (15, "#78886c"))),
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
    """The photo is taken through a lot of air: more colour, and meadows a little greener. Rock
    stays grey."""
    a = np.asarray(a, np.float32)
    if len(a) > 600:  # in strips: each pixel stands for itself, and a photo is large
        out = np.empty_like(a)
        for i in range(0, len(a), 500):
            out[i : i + 500] = graded(a[i : i + 500])
        return out
    green = ramp(filters.greenness(a), 0.02, 0.1)[..., None]
    a = (a / 255.0) ** 2.2
    grey = (a @ filters.LUM)[..., None]
    less = np.array([0.02, 0.02, 0.18], np.float32)
    a = np.clip(grey + 1.22 * (a - grey), 0, 1) * (1 - green * less)
    return np.clip(a, 0, 1) ** (1 / 2.2) * 255


def give_back():
    """Returns freed memory to the system at once; otherwise the process keeps it to the end."""
    with contextlib.suppress(OSError, AttributeError):  # only Linux has it
        ctypes.CDLL("libc.so.6").malloc_trim(0)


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


def _rock(store, corner, area) -> np.ndarray:
    """Drawn rock of the whole area, on the coarse grid."""
    side = int(area // 1000)

    def block(k):
        e, n = corner[0] + 1000 * (k % side), corner[1] + 1000 * (k // side)
        return cover.rock(cover.drawn_map(store, e, n, 1000, 4000))[::8, ::8]

    with ThreadPoolExecutor(2) as pool:  # each of these maps needs much memory
        got = list(pool.map(block, range(side * side)))
    a = np.vstack([np.hstack(got[i : i + side]) for i in range(0, len(got), side)])
    return np.pad(a, ((0, 1), (0, 1)), mode="edge").astype(float)


def _kinds(grass, gravel, wood, rock) -> bytes:
    a = np.dstack([grass, gravel, wood, rock])
    return (np.clip(a, 0, 1) * 255).astype(np.uint8).tobytes()


def _drawn_small(shape, tris) -> np.ndarray:
    """Triangles seen from above as a mask; in units of cells."""
    out = np.zeros(shape, bool)
    lo = np.maximum(np.floor(tris.min((0, 1))).astype(int), 0)
    hi = np.minimum(np.ceil(tris.max((0, 1))).astype(int) + 1, shape[::-1])
    one = Image.new("1", tuple(int(v) for v in hi - lo))
    draw = ImageDraw.Draw(one)
    for t in tris - lo:
        draw.polygon([tuple(p) for p in t], fill=1)
    out[lo[1] : hi[1], lo[0] : hi[0]] = np.asarray(one)
    return out


def _mapped_houses(store, surface, ground, corner, area) -> list[dict]:
    if surface is None:
        return []
    low = lambda x, y: ndimage.map_coordinates(ground, [y / COARSE, x / COARSE], order=1,
                                               mode="nearest")  # fmt: skip
    top = lambda x, y: look_up(surface, x, y, 0.5)
    out = []
    for name, kind, _, rings in cover.features(store, *corner, area, {"building"}):
        if name != "building" or kind != 3:
            continue
        for ring in rings:
            if ring.min() > 0 and ring.max() < area and (one := from_outline(ring, top, low)):
                one["tris"] = one["tris"] + [*corner, 0]
                out.append(one)
    return out


def _standing(surface, ground, trees, corner, area) -> np.ndarray:
    """Height of trees and houses in cells of 1 m: surface model minus terrain. Without a surface
    model, or in its gaps, a cone for each known tree."""
    n = round(area / CELL)
    k = (np.arange(n) + 0.5) * CELL / COARSE
    grid = np.meshgrid(k, k, indexing="ij")
    out = np.full((n, n), np.nan, np.float32)
    if surface is not None:
        per = round(CELL / 0.5)
        top = surface.reshape(n, per, n, per).max((1, 3))
        lean = np.hypot(*filters.slopes(ground, COARSE))
        # The highest point of a cell on a slope lies above its middle.
        out = top - ndimage.map_coordinates(ground + 0.45 * CELL * lean, grid, order=1)
    gap = np.isnan(out)
    if gap.any():
        cones = np.zeros((n, n), np.float32)
        for (e, m), h in zip(trees[:, :2] - corner, trees[:, 3], strict=True):
            r = 0.3 * h + 0.5
            i0, i1, j0, j1 = (int(np.clip(v, 0, n)) for v in (m - r, m + r + 1, e - r, e + r + 1))
            y, x = np.mgrid[i0:i1, j0:j1] + 0.5
            cone = h * (1 - 0.6 * np.hypot(x - e, y - m) / r) * (np.hypot(x - e, y - m) < r)
            cones[i0:i1, j0:j1] = np.maximum(cones[i0:i1, j0:j1], cone)
        out = np.where(gap, cones, out)
    return np.clip(out, 0, 60).astype(np.float32)


def _to_corners(picture, m, size, step) -> np.ndarray:
    """A picture (rows from south to north) at the corners of a grid."""
    per = size / len(picture)
    k = np.clip(np.arange(m) * step / per - 0.5, 0, len(picture) - 1)
    grid = np.meshgrid(k, k, indexing="ij")
    return np.dstack([ndimage.map_coordinates(_blur(v, 0.4 * step / per), grid, order=1)
                      for v in np.moveaxis(picture, 2, 0)])  # fmt: skip


def _grown(a, pixels: int) -> np.ndarray:
    """Values at the corners of a grid as a picture of the same square."""
    box = (0.5, 0.5, a.shape[1] - 0.5, a.shape[0] - 0.5)
    one = lambda v: np.asarray(Image.fromarray(np.ascontiguousarray(v, np.float32)).resize(
        (pixels, pixels), Image.BILINEAR, box=box))  # fmt: skip
    return one(a) if a.ndim == 2 else np.dstack([one(v) for v in np.moveaxis(a, 2, 0)])


def _roof_colour(photo, one, corner, area) -> np.ndarray:
    """The usual colour of a roof in the photo."""
    roof = one["tris"][one["part"] == "roof"]
    if not len(roof):
        return np.array([150.0, 110, 90])
    a, b = (roof[:, k, :2] - roof[:, 0, :2] for k in (1, 2))
    size = np.abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0])
    t = roof[np.argsort(-size)[:12], :, :2] - corner
    p = np.concatenate([(t * w).sum(1) for w in np.array(
        [[1, 1, 1], [4, 1, 1], [1, 4, 1], [1, 1, 4]])[..., None] / [[[3]], [[6]], [[6]], [[6]]]])  # fmt: skip  # noqa: E501
    return np.median(look_up(photo, p[:, 0], p[:, 1], area / len(photo)), axis=0)


def _firs(inventory, photo, ground, high, x, y, tall, dense, rng, area):
    """Which trees are conifers: the share of the forest inventory, told apart by the photo and
    the shape of the crown. Single trees outside woods: broadleaf in the lowlands, towards the
    limit of the woods as the woods around."""
    known = inventory[..., 3] > 128
    share = cover.conifer_share(inventory)
    per = area / len(share)
    if known.any():
        share = filters.spread(share[..., None], known, ~known, (2, 8, 30, 100))[..., 0]
    altitude = look_up(ground, x, y, COARSE)
    here = look_up(share, x, y, per) if known.any() else 0.9 * ramp(altitude, 700, 1500)
    here = np.where(dense, here, 0.04 + (here - 0.04) * ramp(altitude, 900, 1500))
    here = np.clip(here, 0, 1)
    step = area / len(photo)
    c = np.maximum(np.stack([look_up(_blur(v, 1.0 / step), x, y, step)
                             for v in np.moveaxis(photo, 2, 0)], 1), 1)  # fmt: skip
    total = c.sum(1)
    around = look_up(_blur(high, 2.0 / CELL), x, y, CELL)
    crown = [np.log(total), (2 * c[:, 1] - c[:, 0] - c[:, 2]) / total,
             1 - around / np.maximum(tall, 1), (c[:, 0] - c[:, 2]) / total, tall]  # fmt: skip
    return filters.conifers(np.stack([x, y], 1), tall, np.stack(crown, 1), here, rng)


def make(store: swisstopo.Store, out: Path, east: float, north: float, title="", seed=1, sun=None,
         area=AREA,
         route=((0.5, 0.27), (0.68, 0.38), (0.63, 0.57), (0.47, 0.67), (0.34, 0.56), (0.38, 0.38)),
         say=print) -> dict:  # fmt: skip
    """Writes the landscape with its middle at (east, north); four fine tiles in the middle."""
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    mid, size = np.array([east, north], float), 2 * TILE
    east, north = mid - size / 2  # from here on the corner of the fine part
    corner = mid - area / 2
    with ThreadPoolExecutor(8) as pool:
        jobs = {
            "z": pool.submit(swisstopo.terrain, store, east, north, size, STEP),
            "z2": pool.submit(swisstopo.terrain, store, *corner, area, COARSE),
            "houses": pool.submit(swisstopo.houses, store, *mid, area),
            "trees": pool.submit(swisstopo.trees, store, *corner, area),
            "photo": pool.submit(swisstopo.photo, store, east, north, size, 5000),
            "area": pool.submit(swisstopo.photo, store, *corner, area, round(4096 * area / AREA)),
            "cover": pool.submit(cover.features, store, east, north, size, COVER),
            "cover2": pool.submit(cover.features, store, *corner, area, COVER),
            "rock2": pool.submit(_rock, store, corner, area),
            "conifers": pool.submit(cover.conifers, store, *corner, area, round(area / 10)),
            "map": pool.submit(cover.drawn_map, store, east, north, size, round(size / MASK)),
            "surfaces": pool.submit(looks.surfaces, store, out),
            "models": pool.submit(looks.models, store, out),
            "leaves": pool.submit(looks.leaf_cards, store, out),
            "firs": pool.submit(looks.fir_cards, store, out),
            "surface": pool.submit(swisstopo.surface, store, *corner, area),
        }
        got = {k: j.result() for k, j in jobs.items()}
    give_back()
    say("downloaded and read")
    z, big = got["z"], got["z2"]
    zero = float(big[big.shape[0] // 2, big.shape[1] // 2])
    # The whole area: what stands on the ground, the sun in the photo, kinds of ground.
    m = round(area / COARSE) + 1
    side = round(area / CELL)
    t = got["trees"]
    built = np.zeros((side, side), bool)
    if not got["houses"]:
        got["houses"] = _mapped_houses(store, got["surface"], big, corner, area)
        say(f"no models of houses here: {len(got['houses'])} from the map and the surface model")
    for h in got["houses"]:
        c = h["tris"][..., :2] - corner
        if (c.max((0, 1)) > 0).all() and (c.min((0, 1)) < area).all():
            built |= _drawn_small(built.shape, c / CELL)
    built = ndimage.binary_dilation(built, iterations=2)
    high = _standing(got.pop("surface"), big, t, corner, area)  # against the terrain as measured
    roofs = np.where(built, high, 0)
    high[built] = 0
    closure = filters.closed(high, CELL)
    pair = lambda a: np.pad(a, 1, mode="edge").reshape(m, 2, m, 2).max((1, 3))  # cells to corners
    slope2 = np.hypot(*filters.slopes(big, COARSE))
    lake = _drawn(m, COARSE, _areas(got["cover2"], "water", {"lake", "river"}))
    way = _drawn(m, COARSE, lines=_ways(got["cover2"]))
    closure2 = pair(closure)
    taken4 = _picture(got.pop("area"))
    photo4 = taken4.astype(np.float32)
    shrink = lambda a: _to_corners(a, m, area, COARSE)
    photo2 = shrink(photo4)
    roof_photo = photo4
    surface = big + np.maximum(pair(high), pair(roofs))
    open2 = (closure2 < 0.05) & ~pair(built).astype(bool) & ~lake & (slope2 < 1.2)
    if sun is None:
        lin = (photo2 / 255) ** 2.2 @ filters.LUM
        sun, fits = filters.find_sun(lin, surface, COARSE, ~lake)
    else:
        sun, fits = np.array(sun, float), 1.0
    say(
        f"sun {np.degrees(np.arctan2(sun[0], sun[1])) % 360:.0f}° from north, "
        f"{np.degrees(np.arcsin(sun[2] / np.linalg.norm(sun))):.0f}° high (fits {fits:.2f})"
    )
    if fits > 0.12:
        hills, things, left, air = filters.light_gain(
            photo2, big, surface, COARSE, sun, open2, lake
        )
        say(f"light left in the photo's shadows: {np.round(left, 2)}")
        k = np.arange(m) * COARSE
        k = np.minimum(k, area - k)  # towards the rim the photo stays as it is beyond it
        fade = np.clip(np.minimum(k[:, None], k[None]) / 150, 0, 1)[..., None]
        hills, things = (1 + (g - 1) * fade for g in (hills, things))
        photo2 = filters.relit(photo2, things, air)
        # A roof lies above the ground that the shadows of things are computed for.
        roof_photo = filters.relit(photo4, _grown(hills, len(photo4)), air, area / len(photo4))
        photo4 = filters.relit(photo4, _grown(things, len(photo4)), air, area / len(photo4))
    else:
        hills = None
    near_ways = ramp(_blur(pair(built) | way, 4), 0.05, 0.25)
    kinds2 = filters.bare_kinds(photo2, slope2, closure2, got["rock2"], big, COARSE, near_ways)
    stone, scree, soil, snow, made = kinds2
    bare = np.clip(stone + scree, 0, 1) * ~lake
    fixed = filters.unstretched(photo2, slope2, bare, closure2, stone, COARSE)
    need = np.maximum(
        ramp(np.sqrt(1 + slope2**2), 1.4, 2.0) * (1 - ramp(closure2, 0.3, 0.7)), stone
    )
    need *= ramp(np.sqrt(1 + slope2**2), 1.2, 1.4)
    pixels4 = len(photo4)
    wide4 = lambda a: _grown(a, pixels4)
    walls = filters.own_look(
        photo4, taken4, wide4(fixed), wide4(stone), wide4(closure2), area / len(photo4)
    )
    walls -= photo4
    walls *= wide4(need)[..., None]
    photo4 += walls
    meadow4 = (
        (1 - ramp(closure2, 0.3, 0.7)) * (1 - stone) * ~ndimage.binary_dilation(lake, iterations=2)
    )
    photo4 = filters.lifted(photo4, wide4(meadow4), area / len(photo4))
    del walls, taken4, surface, open2, fixed, need, bare
    give_back()
    rough_rock = stone * (1 - way) * ~lake * ~pair(built).astype(bool)
    big = filters.smooth_woods(big, COARSE, closure2 * (1 - way))
    big = big + filters.rougher(big, COARSE, rough_rock, *corner, seed)
    say("kinds: " + ", ".join(f"{n} {100 * (a * ~lake).mean():.0f} %" for n, a in zip(
        ("rock", "scree", "soil", "snow", "woods"), (stone, scree, soil, snow, closure2),
        strict=True)))  # fmt: skip
    got["skies"] = skies.make(store, out, np.array(sun))
    # Values of the area at the fine grid of kinds, and the photo without shadows of mountains.
    n = round(size / MASK) + 1
    fine = lambda a, order=1: ndimage.map_coordinates(a, np.meshgrid(
        (np.arange(n) * MASK + north - corner[1]) / COARSE,
        (np.arange(n) * MASK + east - corner[0]) / COARSE, indexing="ij"), order=order)  # fmt: skip
    photo = np.asarray(Image.open(BytesIO(got["photo"])).convert("RGB").resize((n, n)))[::-1]
    sunny = photo.astype(np.float32)  # without shadows of the mountains
    if hills is not None:
        hills = np.dstack([fine(v) for v in np.moveaxis(hills, 2, 0)])
        sunny = filters.relit(sunny, hills, air, MASK)
    shift = (area - size) / 2
    gx, gy = np.meshgrid(np.arange(n) * MASK, np.arange(n) * MASK)
    stands = look_up(high, gx + shift, gy + shift, CELL)
    cover_ = np.clip(look_up(closure, gx + shift, gy + shift, CELL), 0, 1)
    cover_ = _blur(cover_, 1.0 / MASK)
    slope = np.hypot(*filters.slopes(z, STEP))
    slope = ndimage.zoom(slope, (n / z.shape[0], n / z.shape[1]), order=1)
    drawing = ndimage.zoom(cover.rock(got["map"]).astype(float), n / round(size / MASK), order=1)
    drawing = np.pad(drawing, ((0, n - drawing.shape[0]), (0, n - drawing.shape[1])), mode="edge")
    altitude = ndimage.zoom(z, (n / z.shape[0], n / z.shape[1]), order=1)
    fine_kinds = filters.bare_kinds(sunny, slope, cover_, drawing, altitude, MASK, fine(near_ways))
    lanes = ndimage.zoom(_drawn(z.shape[0], STEP, lines=_ways(got["cover"])).astype(float),
                         (n / z.shape[0], n / z.shape[1]), order=1)  # fmt: skip
    z = filters.smooth_woods(z, STEP, (cover_ * (1 - lanes))[::2, ::2])
    z = z + filters.rougher(z, STEP, (fine_kinds[0] * (1 - lanes))[::2, ::2], east, north, seed)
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
            roof = _roof_colour(roof_photo, h, corner, area)
            house(mesh, one, float(ground(q[:, 0], q[:, 1]).max()), rng, tinted(roof))
            prints.append(one["tris"][..., :2])
        elif np.abs(c[:, :2] - mid).max() < area / 2:
            plaster = PLASTER + (0.03 if rng.random() < 0.35 else 0.3)
            for p, m in (
                ("wall", plaster),
                ("roof", tinted(_roof_colour(roof_photo, h, corner, area))),
            ):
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

    # Trees: places and heights are real; those that the list lacks come from the surface model.
    listed = got["trees"]
    known = listed[:, :2] - corner
    seen = look_up(ndimage.maximum_filter(high, 5), known[:, 0], known[:, 1], CELL)
    tall = np.where((seen > 3) & (seen < 55), seen, listed[:, 3])
    new = filters.crowns(high, CELL, closure, known)
    new = new[look_up(big, new[:, 0], new[:, 1], COARSE) < TREES_END]
    say(f"{len(new)} trees more in the surface model than in the list of {len(listed)}")
    if len(new) > MORE_TREES:  # rather those that one sees: high ones
        new = new[np.argsort(-new[:, 2] * rng.uniform(0.6, 1, len(new)))[:MORE_TREES]]
    place = np.vstack([known, new[:, :2]]) - shift
    x, y, high_ = place[:, 0], place[:, 1], np.r_[tall, new[:, 2]]
    inside = (x > 0) & (y > 0) & (x < size) & (y < size)
    foot = np.zeros((n, n), bool)
    for p in prints:
        lo, hi = p.min((0, 1)) - 1, p.max((0, 1)) + 1
        sel = (gx >= lo[0]) & (gx <= hi[0]) & (gy >= lo[1]) & (gy <= hi[1])
        if sel.any():
            foot[sel] |= in_triangles(np.stack([gx[sel], gy[sel]], 1), p)
    at = lambda a, x, y: a[np.clip((y / MASK).round().astype(int), 0, n - 1),
                           np.clip((x / MASK).round().astype(int), 0, n - 1)]  # fmt: skip
    keep = ~(inside & at(ndimage.binary_dilation(foot, iterations=4), x, y)) & (high_ > 2.5)
    keep &= ~look_up(ndimage.binary_erosion(built, iterations=2), x + shift, y + shift, CELL)
    x, y, tall, inside = x[keep], y[keep], high_[keep], inside[keep]
    # x and y are measured from the corner of the fine part.
    cell = lambda v, m: np.clip(((v + shift) / m).astype(int), 0, round(area / m) - 1)
    ax, ay, xy = x + shift, y + shift, np.stack([x, y], 1)
    dense = look_up(closure, ax, ay, CELL) > 0.35
    fir, explained = _firs(got["conifers"], photo4, big, high, ax, ay, tall, dense, rng, area)
    say(
        f"{100 * fir.sum() / max(len(fir), 1):.0f} % conifers; "
        f"colour and shape explain {100 * explained:.0f} % "
        "of the forest inventory"
    )

    # Ground: the photo without what stands on it, and what kind of ground it is.
    c = sunny.astype(np.float32)
    bright, sat = c.mean(2), np.ptp(c, axis=2) / np.maximum(c.max(2), 1)
    single = inside & ~dense
    crown = _discs((n, n), MASK, x[single], y[single], 0.32 * tall[single] + 1.2)
    ways = _ways(got["cover"])
    # In the photo the crowns reach a little beyond their trunks. Clearings show the real ground.
    under = ndimage.binary_dilation((cover_ > 0.3) | (stands > 2), iterations=round(2 / MASK))
    # Ground of the woods: where the crowns close, wherever the map draws its border.
    mapped = _drawn(n, MASK, _areas(got["cover"], "landcover", {"wood"}))
    forest = np.maximum(
        ramp(cover_, 0.45, 0.8), _blur(mapped, 1.5 / MASK) * ramp(cover_, 0.1, 0.45)
    ) * look_up(filters.among_trees(closure, CELL), gx + shift, gy + shift, CELL)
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
    rock, scree_, soil_, snow_, made_ = (a * ~wet for a in fine_kinds)
    even = filters.unstretched(
        clean, slope, np.clip(rock + scree_, 0, 1) * ~bad, cover_, rock, MASK
    )
    walls = filters.own_look(sunny, photo, even, rock, cover_, MASK)
    clean = even + (walls - even) * (rock * ramp(np.sqrt(1 + slope**2), 1.2, 1.6))[..., None]

    path_soft = _blur(path.astype(float), 1.5)
    rock = rock * (1 - path_soft)
    bare = np.clip(rock + scree_ + soil_ + snow_ + made_, 0, 1)
    grass = ~wet * (1 - path_soft) * (1 - bare) * ~ndimage.binary_dilation(foot, iterations=2)
    kinds = [grass, np.maximum(path_soft, made_), forest * (1 - path_soft), rock]
    covers = [scree_ * (1 - path_soft), soil_ * (1 - path_soft), snow_, 1 - cover_]
    pixels = round(size / PHOTO)
    full = Image.open(BytesIO(got["photo"])).convert("RGB").resize((pixels, pixels), Image.BOX)
    full = np.asarray(full).astype(np.float32)
    if hills is not None:
        full = filters.relit(full[::-1], _grown(hills, pixels), air, PHOTO)[::-1]
    swap = _blur((np.abs(clean - c).max(2) > 1).astype(float), 1)[::-1]
    up = lambda a: np.asarray(Image.fromarray(a).resize((pixels, pixels), Image.BILINEAR))
    w = (up((swap * 255).astype(np.uint8)) / 255.0)[..., None]

    done = graded(full * (1 - w) + up(np.clip(clean[::-1], 0, 255).astype(np.uint8)) * w)[::-1]

    # Cut into tiles.
    per = lambda step: round(TILE / step)
    tiles, half = [], round(area / TILE / 2)
    for i in range(2):
        for j in range(2):
            name = f"tile_{half - 1 + j}_{half - 1 + i}"
            part = lambda a, m, i=i, j=j, over=1: a[i * m : (i + 1) * m + over,
                                                    j * m : (j + 1) * m + over]  # fmt: skip
            format.raw(out / f"{name}.f32", part(z, per(STEP)) - zero)
            (out / f"{name}.u8").write_bytes(_kinds(*(part(a, per(MASK)) for a in kinds)))
            (out / f"{name}_c.u8").write_bytes(_kinds(*(part(a, per(MASK)) for a in covers)))
            _save(part(done, per(PHOTO), over=0), out / f"{name}.jpg", 91)
            tiles.append({"at": [half - 1 + j, half - 1 + i], "heights": f"{name}.f32",
                          "ground": f"{name}.u8", "cover": f"{name}_c.u8", "photo": f"{name}.jpg"})  # fmt: skip  # noqa: E501
    del full, sunny, photo, even, walls, clean, done, swap
    give_back()

    # The whole area, coarse.
    format.raw(out / "area.f32", big - zero)
    _save(graded(photo4), out / "area.jpg", 88)
    m = round(area / COARSE) + 1
    way = np.maximum(_blur(way, 0.5), made)
    wood = _drawn(m, COARSE, _areas(got["cover2"], "landcover", {"wood"}))
    wood = np.maximum(ramp(closure2, 0.45, 0.8), _blur(wood, 0.7) * ramp(closure2, 0.1, 0.45))
    wood *= filters.among_trees(closure2, COARSE)
    shore = np.clip(_blur(lake, 0.6) * 1.4 - 0.2, 0, 1)
    dry = 1 - shore
    open_rock = np.clip(stone + scree + soil + snow, 0, 1)
    (out / "area.u8").write_bytes(_kinds((1 - way) * (1 - open_rock) * dry, way * dry,
                                         wood * (1 - way) * dry, stone * (1 - way) * dry))  # fmt: skip  # noqa: E501
    (out / "area_c.u8").write_bytes(_kinds(scree * (1 - way) * dry, soil * (1 - way) * dry,
                                           snow * dry, 1 - closure2))  # fmt: skip
    (out / "area_water.u8").write_bytes((shore * 255).astype(np.uint8).tobytes())

    # Trees: which shape, how wide, how turned. All of it is in the file, because trees are solid.
    drowned = shore[cell(y, COARSE), cell(x, COARSE)] > 0.5
    x, y, tall, inside, fir = (a[~drowned] for a in (x, y, tall, inside, fir))
    ax, ay, xy = x + shift, y + shift, np.stack([x, y], 1)
    # The foot is where the data have the tree; on steep ground its upright part stands off.
    in_fine = np.clip(x, 0, size), np.clip(y, 0, size)
    foot_up = np.where(inside, ground(*in_fine), wide(x, y)) - zero
    lean = []
    soft = (_blur(z, 2 / STEP), STEP), (_blur(big, 2 / COARSE), COARSE)
    for a, b in zip(*(filters.slopes(*v) for v in soft), strict=True):
        at = [in_fine[1] / STEP, in_fine[0] / STEP], [ay / COARSE, ax / COARSE]
        a, b = (ndimage.map_coordinates(v, k, order=1, mode="nearest")
                for v, k in zip((a, b), at, strict=True))  # fmt: skip
        lean.append(np.where(inside, a, b))
    tall, stem = filters.on_steep_ground(tall, *lean)
    pick, turn, w = rng.random((3, len(x)))
    kind = np.where(fir, 8, np.where(tall > 13, 0, 4)) + (4 * pick).astype(int)
    # Conifers in the open are weather-beaten: crooked, with gaps, wide to the lee. Their heights
    # are measured, so they are low already.
    near = lambda a: ndimage.map_coordinates(a, [ay / COARSE, ax / COARSE], order=1, mode="nearest")
    above = big - _blur(big, 40 / COARSE)
    risk = filters.exposure(xy, near(big), near(above), np.hypot(*lean), near(stone + scree))
    chance, sort, gust = np.random.default_rng(seed + 2).random((3, len(x)))
    worn = fir & (chance < ramp(risk, 0.4, 0.8))
    kind = np.where(worn, 12 + (3 * sort).astype(int), kind)
    turn = np.where(worn, (filters.LEE + 90 * (gust - 0.5)) / 360 % 1, turn)
    say(f"{worn.sum()} of {fir.sum()} conifers are weather-beaten")
    usual = np.where(fir, 0.18, np.where(kind < 4, 0.33, 0.42))
    broad = filters.crown_width(xy, tall, usual) * (0.9 + 0.2 * w)
    broad = np.where(worn, np.clip(broad, 1.0, 1.3), broad)
    tone, warm = filters.tones(photo4, ax, ay, area / len(photo4), tall, xy)
    trunk = np.where((kind > 3) & (kind < 8), 0.023, 0.015) * tall * broad
    crown = usual * tall * broad
    axis = np.clip(xy - size / 2 - stem[:, :2], -area / 2, area / 2)
    rows = np.column_stack([axis, foot_up, tall, kind, 2 * np.pi * turn,
                            broad, trunk, crown, tone, warm])  # fmt: skip
    format.raw(out / "trees.f32", rows)
    tables = {"trees": {"file": "trees.f32", "count": len(rows), "columns": format.TREES}}
    bent = np.flatnonzero(np.hypot(stem[:, 0], stem[:, 1]) > 0.05)
    format.raw(out / "stems.f32", np.column_stack([bent, stem[bent]]))
    tables["stems"] = {"file": "stems.f32", "count": len(bent), "columns": format.STEMS}
    say(f"{len(bent)} trees grow out of ground steeper than {filters.STEEP:.0f}°")

    # Leaves as green as those of the crowns in this photo.
    leaf = {}
    for name in ("leaves", "fir"):
        a = np.asarray(Image.open(out / f"{name}.png").resize((256, 128))).astype(float)
        leaf[name] = ((a[a[..., 3] > 128][:, :3] / 255) ** 2.2).mean(0)
    seen = look_up(graded(photo4), ax, ay, area / len(photo4))
    tree_kinds = []
    for k in TREE_KINDS:
        like = seen[(fir if k["shape"] == "fir" else ~fir) & (tall > 8)]
        texture = leaf["fir" if k["shape"] == "fir" else "leaves"]
        tree_kinds.append({**k, "tint": filters.leaf_tint(k["tint"], texture, like)})
    say(
        f"leaves {TREE_KINDS[0]['tint']} -> {tree_kinds[0]['tint']}, "
        f"needles {TREE_KINDS[8]['tint']} -> {tree_kinds[8]['tint']}"
    )

    # Boulders and undergrowth, as many as their ground is large. Bushes stand where the surface
    # model shows low growth.
    free = ~foot & (path_soft < 0.1) & ~wet
    low_growth = free * ramp(stands, 0.5, 0.9) * (stands < 4) * (1 - bare) * (slope < 1.6)
    edge = np.clip(1 - np.abs(forest - 0.35) / 0.35, 0, 1) * (cover_ > 0.05)
    gaps = forest * ramp(1 - cover_, 0.05, 0.4)
    for name, each, most, weight, (low, top), tilt in (
        (
            "rock",
            0.012,
            5000,
            free * (scree_ + 0.4 * rock + 0.03 * forest + 0.002),
            (0.35, 2.2),
            0.5,
        ),
        ("fern", 0.06, 5000, free * (gaps + 0.35 * forest + 0.3 * edge) + 1e-9, (0.5, 0.9), 0.0),
        (
            "shrub",
            0.1,
            12000,
            low_growth + free * (0.15 * edge + 0.03 * forest) + 1e-9,
            (0.8, 1.7),
            0,
        ),
    ):
        count = int(np.clip(each * weight.sum() * MASK**2, 50, most))
        i, j = np.unravel_index(
            rng.choice(weight.size, count, p=weight.ravel() / weight.sum()), weight.shape
        )
        px, py = j * MASK, i * MASK
        big_ = low + (top - low) * rng.random(count) ** 2.5
        if name == "shrub":  # the real height where there is one
            real = stands[i, j]
            big_ = np.where((real > 0.5) & (real < 4), np.clip(real, 0.6, 3), big_)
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
    del roof_photo, hills, photo4
    give_back()
    near = lambda x, y: float(wide(np.array([x + size / 2]), np.array([y + size / 2]))[0]) - zero
    far = horizon.make(store, out, mid, zero, near, area / 2, 40_000.0, graded)
    tables["beyond"] = beyond.make(store, out, mid, area, far, seed, zero)
    say(f"{tables['beyond']['count']} trees outside the area")
    return format.finish(out, {
        "name": out.name.removeprefix(".").removesuffix(".part"), "title": title, "seed": seed,
        "sources": [f"© {swisstopo.SOURCE}", looks.SOURCE],
        "place": {"crs": "EPSG:2056", "east": mid[0], "north": mid[1], "altitude": zero},
        "size": area, "sun": (np.array(sun) / np.linalg.norm(sun)).round(5).tolist(),
        "area": {"step": COARSE, "heights": "area.f32", "ground": "area.u8", "photo": "area.jpg",
                 "cover": "area_c.u8", "water": "area_water.u8"},
        "tiles": {"size": TILE, "step": STEP, "ground_step": MASK, "photo_step": PHOTO,
                  "list": tiles},
        "horizon": far, "skies": got["skies"], "tables": tables, "tree_kinds": tree_kinds,
        "meshes": meshes, "models": got["models"], "textures": got["surfaces"],
        "course": {"file": "course.f32", "count": len(line), "clear": round(clear, 2)},
    })  # fmt: skip
