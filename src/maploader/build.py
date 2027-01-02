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
from scipy import ndimage, signal
from scipy.spatial import cKDTree

from . import (
    atlas,
    beyond,
    cover,
    filters,
    format,
    homes,
    horizon,
    looks,
    register,
    skies,
    solar,
    streets,  # fmt: skip
    swisstopo,
)
from .buildings import Mesh, from_outline, in_triangles
from .filters import blur as _blur
from .filters import look_up, ramp

Image.MAX_IMAGE_PIXELS = 100_000_000
AREA, COARSE = 3000.0, 2.0  # [m] side of the landscape; its terrain and kinds of ground
TILE, STEP, MASK, PHOTO = 250.0, 0.5, 0.25, 0.2  # [m] fine tiles: terrain, kinds, photo
COVER = {"landcover", "transportation", "water"}
DENSE = 20.0  # [m] cells of the density of houses
HOUSE = 0.5  # [m] cells that know their house
STONES = 4.0  # [m] cells of the kinds of rock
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


def _roof_colour(photo, one, corner, light, area) -> np.ndarray:
    """The colour of a roof (linear): the photo at its larger parts, without the light that falls
    on each. light: direction of the sun and what is left of it in the shade, or None."""
    roof = one["tris"][one["part"] == "roof"]
    if not len(roof):
        return np.array([0.3, 0.16, 0.1])
    n = np.cross(roof[:, 1] - roof[:, 0], roof[:, 2] - roof[:, 0])
    n *= np.where(n[:, 2:] < 0, -1, 1)
    big = np.argsort(-n[:, 2])[:12]
    n = n[big] / np.maximum(np.linalg.norm(n[big], axis=1, keepdims=True), 1e-9)
    t = roof[big][:, :, :2] - corner
    mix = np.array([[2, 2, 2], [4, 1, 1], [1, 4, 1], [1, 1, 4]]) / 6
    p = np.einsum("wk,tkj->twj", mix, t)
    c = (look_up(photo, p[..., 0], p[..., 1], area / len(photo)) / 255.0) ** 2.2
    if light:
        sun, left = light
        face = np.clip(n @ sun, 0, 1) / sun[2]
        c = c / np.clip(left + (1 - left) * face[:, None], 0.45, 1.6)[:, None]
        lit = np.repeat(face > 0.4, len(mix))
    c = c.reshape(-1, 3)
    if light and lit.sum() >= 4:
        c = c[lit]
    c = np.median(c, axis=0)
    # Photos from the air lack colour and contrast.
    grey = c @ filters.LUM
    return np.clip((grey + 1.35 * (c - grey)) * 0.85, 0.012, 0.8)


def _asked(say, what, otherwise, ask, *where):
    """An answer of a federal service; without it the landscape is still made, by rules."""
    try:
        return ask(*where)
    except (OSError, ValueError, KeyError, TypeError) as e:
        say(f"{what} can't be had, rules decide: {e}")
        return otherwise


def _solar(store, houses, facts, plants) -> dict:
    """Solar panels of each house that has some: their places, the year, and whether the photo
    shows them. Places count from the corner of the map, as those of the houses."""

    def one(job):
        h, power, year = job
        roof = h["tris"][h["part"] == "roof"]
        if not len(roof):
            return None
        low = np.floor(roof[..., :2].min((0, 1))).astype(int) - 2
        size = int(np.ceil(np.ptp(roof[..., :2].reshape(-1, 2), axis=0).max())) + 5
        pixels = min(4000, 10 * size)
        im = _picture(swisstopo.photo(store, *low, size, pixels))
        look = lambda x, y: look_up(im, x - low[0], y - low[1], size / pixels)
        return h["id"], (*solar.find(roof, power, year, look), year)

    jobs = []
    for h in houses:
        own = [plants[n] for n in facts.get(h["id"], {}).get("numbers", ()) if n in plants]
        if own:
            jobs.append((h, sum(p for p, _ in own), min(y for _, y in own)))
    with ThreadPoolExecutor(6) as pool:
        return dict(r for r in pool.map(one, jobs) if r)


def _cleared(photo, high, built, closure, edge, lake, area) -> np.ndarray:
    """The photo of the area without single trees, houses and their shadows; in their place the
    ground around them. Woods stay. edge: distance to the edge of streets at each pixel."""
    n = len(photo) // 2
    small = photo.reshape(n, 2, n, 2, 3).mean((1, 3))
    size = area / n
    at = np.minimum(((np.arange(n) + 0.5) * size / CELL).astype(int), len(high) - 1)
    pick = lambda a: a[np.ix_(at, at)]
    woods = _blur(pick(closure), 12 / size) > 0.55  # not a few trees in a street
    things = ndimage.binary_dilation(pick(high) > 2, iterations=1)
    things |= ndimage.binary_dilation(pick(built), iterations=2)
    wet = _grown(lake.astype(np.float32), n) > 0.3
    street = edge.reshape(n, 2, n, 2).mean((1, 3)) > -0.5
    light = small @ filters.LUM
    free = (~things & ~woods & ~wet & ~street).astype(np.float32)
    usual = _blur(light * free, 25) / np.maximum(_blur(free, 25), 0.02)
    shade = ndimage.binary_dilation(_blur(light, 0.7) < 0.72 * usual, iterations=1)
    near = ndimage.binary_dilation(things, iterations=round(14 / size))  # shadows of something
    bad = (things | (shade & near)) & ~woods & ~wet & ~street
    fixed = _filled(small, bad, woods | wet | street)
    show = _grown(np.pad(_blur(bad.astype(np.float32), 0.7), ((0, 1), (0, 1)), "edge"), len(photo))
    new = np.asarray(
        [Image.fromarray(v.astype(np.float32)).resize((len(photo),) * 2, Image.BILINEAR)
         for v in np.moveaxis(fixed, 2, 0)]
    )  # fmt: skip
    return photo + (np.moveaxis(new, 0, 2) - photo) * np.clip(show * 1.5, 0, 1)[..., None]


def _moved(found, by):
    return found[0], found[1] + by, found[2] + by


def _other(tops, owner, x, y, own):
    """Height of another house at places, or -inf."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    who = look_up(owner, x, y, HOUSE)
    return np.where((who > 0) & (who != own), look_up(tops, x, y, HOUSE), -np.inf)


def _owners(houses, corner, area):
    """Which house covers a place, and how high its roof is there at most."""
    n = round(area / HOUSE)
    owner, tops = np.zeros((n, n), np.int32), np.full((n, n), -np.inf, np.float32)
    for h in houses:
        if h["kind"].startswith(("Unterird", "Gebaeude unsicht")):
            continue
        t = h["tris"][h["part"] == "roof"]
        t = (t if len(t) else h["tris"]) - [*corner, 0]
        lo, hi = t[..., :2].min((0, 1)), t[..., :2].max((0, 1))
        if lo.min() < 0 or hi.max() >= area:
            continue
        i0, j0 = (lo[::-1] / HOUSE).astype(int)
        i1, j1 = (hi[::-1] / HOUSE).astype(int) + 1
        im = Image.new("1", (j1 - j0, i1 - i0))
        draw = ImageDraw.Draw(im)
        for q in t[..., :2] / HOUSE - [j0, i0]:
            draw.polygon([tuple(v) for v in q], fill=1)
        on = np.asarray(im)
        owner[i0:i1, j0:j1][on] = h["id"]
        tops[i0:i1, j0:j1][on] = t[..., 2].max()
    return owner, tops


def _facts(rows, owner, corner, area) -> dict:
    """What the register says about each house, by its number."""
    out: dict = {}
    n = len(owner)
    for x, y, a, b, floors, use, year, number in rows:
        i, j = int((y - corner[1]) / HOUSE), int((x - corner[0]) / HOUSE)
        k = np.s_[max(0, i - 5) : max(0, i + 6), max(0, j - 5) : max(0, j + 6)]
        if not (0 <= i < n and 0 <= j < n):
            continue
        who = owner[i, j] or (np.bincount(owner[k][owner[k] > 0]).argmax() if owner[k].any() else 0)
        if not who:
            continue
        f = out.setdefault(
            int(who), {"doors": [], "floors": 0, "use": None, "year": None, "numbers": set()}
        )
        if np.isfinite(number):
            f["numbers"].add(int(number))
        if np.isfinite(a):
            f["doors"].append((a - corner[0] - (area - 2 * TILE) / 2,
                               b - corner[1] - (area - 2 * TILE) / 2))  # fmt: skip
        if np.isfinite(floors):
            f["floors"] = max(f["floors"], int(floors))
        if np.isfinite(use) and (f["use"] is None or f["use"] not in homes.HOMES):
            f["use"] = int(use)
        if np.isfinite(year) and f["year"] is None:
            f["year"] = year
    return out


def _turn(ring) -> float:
    x, y = ring.T
    return float((x[:-1] * y[1:] - x[1:] * y[:-1]).sum())


def _density(store, corner, area) -> np.ndarray:
    """How densely built it is around each place, 0 to 1: the share of the ground that houses
    cover within a circle of 1 km²."""
    radius = np.sqrt(1e6 / np.pi)
    rim = DENSE * int(np.ceil(radius / DENSE))
    side, fine = area + 2 * rim, 2.0
    n = round(side / fine)
    im = Image.new("1", (n, n))
    draw = ImageDraw.Draw(im)
    for name, kind, _, rings in cover.features(store, *(corner - rim), side, {"building"}):
        if name != "building" or kind != 3:
            continue
        for ring in rings:
            same = _turn(ring) * _turn(rings[0]) > 0  # holes turn the other way
            draw.polygon([tuple(p) for p in ring / fine], fill=int(same))
    per = round(DENSE / fine)
    a = np.asarray(im, np.float32).reshape(n // per, per, n // per, per).mean((1, 3))
    k = int(radius / DENSE)
    y, x = np.mgrid[-k : k + 1, -k : k + 1]
    disc = (np.hypot(x, y) * DENSE <= radius).astype(np.float32)
    a = signal.fftconvolve(a, disc / disc.sum(), mode="same")
    r = round(rim / DENSE)
    return homes.density(a[r:-r, r:-r])


def _firs(inventory, single, photo, ground, high, x, y, tall, dense, rng, area):
    """Which trees are conifers: the share of the forest inventory, told apart by the photo and
    the shape of the crown. Of most single trees the habitat map knows it (single: x, y, height,
    evergreen); the others are broadleaf in the lowlands, towards the limit of the woods as the
    woods around."""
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
    fir, explained = filters.conifers(np.stack([x, y], 1), tall, np.stack(crown, 1), here, rng)
    if len(single) and len(x):
        far, which = cKDTree(single[:, :2]).query(np.stack([x, y], 1))
        known = far < 1.5 + 0.1 * tall
        fir = np.where(known, single[which, 3] > 0.5, fir)
    return fir, explained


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
            "houses": pool.submit(swisstopo.houses, store, *corner, area),
            "trees": pool.submit(swisstopo.trees, store, *corner, area),
            "photo": pool.submit(swisstopo.photo, store, east, north, size, 5000),
            "area": pool.submit(
                swisstopo.photo, store, *corner, area, 2 * round(2048 * area / AREA)
            ),
            "register": pool.submit(
                _asked,
                say,
                "the register of buildings",
                np.zeros((0, len(register.FIELDS))),
                register.entries,
                store,
                *corner,
                area,
            ),
            "plants": pool.submit(
                _asked, say, "the register of solar plants", {}, atlas.solar, store, *corner, area
            ),
            "single": pool.submit(
                _asked,
                say,
                "the map of single trees",
                np.zeros((0, 4)),
                atlas.trees,
                store,
                *corner,
                area,
            ),
            "stones": pool.submit(
                _asked,
                say,
                "the geological map",
                np.zeros((round(area / STONES),) * 2, np.uint8),
                atlas.rocks,
                store,
                *corner,
                area,
                STONES,
            ),
            "density": pool.submit(_density, store, corner, area),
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
    for i, h in enumerate(got["houses"]):
        h["id"] = i + 1
    owner, tops = _owners(got["houses"], corner, area)
    built = ndimage.binary_dilation(built, iterations=2)
    high = _standing(got.pop("surface"), big, t, corner, area)  # against the terrain as measured
    roofs = np.where(built, high, 0)
    high[built] = 0
    closure = filters.closed(high, CELL)
    pair = lambda a: np.pad(a, 1, mode="edge").reshape(m, 2, m, 2).max((1, 3))  # cells to corners
    slope2 = np.hypot(*filters.slopes(big, COARSE))
    lake = _drawn(m, COARSE, _areas(got["cover2"], "water", {"lake", "river"}))
    closure2 = pair(closure)
    taken4 = _picture(got.pop("area"))
    photo4 = taken4.astype(np.float32)
    # Streets: how wide they are, the photo tells where no tree or house hides them.
    roads = streets.Streets(got["cover2"], area)
    shift, per4 = (area - size) / 2, area / len(photo4)
    close = _picture(got["photo"])
    covered = _blur(built, 1) + closure
    hidden = lambda x, y: look_up(covered, x, y, CELL) > 0.3
    in_middle = lambda x, y: (np.minimum(x, y) > shift) & (np.maximum(x, y) < shift + size)

    def seen_from_above(x, y, near=close, far=photo4):
        c = look_up(far, x, y, per4).astype(np.float32)
        ok = in_middle(x, y)
        c[ok] = look_up(near, x[ok] - shift, y[ok] - shift, size / len(near))
        c[(np.minimum(x, y) < 0) | (np.maximum(x, y) >= area)] = np.nan
        return c

    measured = roads.measure(seen_from_above, 0.25, hidden)
    painting, inside_way = roads.picture()
    Image.fromarray(painting[::-1]).save(out / "streets.png")
    say(f"{len(roads.lines)} pieces of streets and paths, {measured} measured in the photo")
    to_edge = lambda x, y: ndimage.map_coordinates(  # x, y from the corner of the area
        inside_way, [y / streets.CELL - 0.5, x / streets.CELL - 0.5], order=1, mode="nearest"
    )
    k = np.arange(m) * COARSE
    way = np.clip(to_edge(*np.meshgrid(k, k)) + 0.5, 0, 1)
    shrink = lambda a: _to_corners(a, m, area, COARSE)
    photo2 = shrink(photo4)
    photo_roofs, light = photo4, None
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
        light = np.array(sun) / np.linalg.norm(sun), left
        photo4 = filters.relit(photo4, _grown(things, len(photo4)), air, area / len(photo4))
    else:
        hills = None
    near_ways = ramp(_blur(np.maximum(pair(built), way), 4), 0.05, 0.25)
    kinds2 = filters.bare_kinds(photo2, slope2, closure2, got["rock2"], big, COARSE, near_ways)
    stone, scree, soil, snow, made = kinds2
    bare = np.clip(stone + scree, 0, 1) * ~lake
    # Kinds of rock; those that cover next to nothing count as the most common one.
    share = np.bincount(got["stones"].ravel(), minlength=len(atlas.NAMES)) / got["stones"].size
    main = int(share.argmax())
    common = [main, *(k for k in np.argsort(-share) if k != main and share[k] > 0.003)]
    number = np.zeros(len(atlas.NAMES), np.uint8)
    number[common] = np.arange(len(common))
    (out / "stones.u8").write_bytes(number[got["stones"]].tobytes())
    stone_kinds, colours = looks.stones(store, out, [atlas.NAMES[k] for k in common])
    got["surfaces"] |= colours
    usual_rock = atlas.ROCKS[atlas.NAMES[main]][1]
    say("rock: " + ", ".join(f"{100 * share[k]:.0f} % {atlas.NAMES[k]}" for k in common))
    fixed = filters.unstretched(photo2, slope2, bare, closure2, stone, COARSE, usual_rock)
    need = np.maximum(
        ramp(np.sqrt(1 + slope2**2), 1.4, 2.0) * (1 - ramp(closure2, 0.3, 0.7)), stone
    )
    need *= ramp(np.sqrt(1 + slope2**2), 1.2, 1.4)
    pixels4 = len(photo4)
    wide4 = lambda a: _grown(a, pixels4)
    walls = filters.own_look(
        photo4, taken4, wide4(fixed), wide4(stone), wide4(closure2), area / len(photo4), usual_rock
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
    k = np.arange(n) * MASK + shift
    edge_far = to_edge(*np.meshgrid(k, k))
    lanes = np.clip(edge_far + 0.5, 0, 1)
    z = filters.smooth_woods(z, STEP, (cover_ * (1 - lanes))[::2, ::2])
    z = z + filters.rougher(z, STEP, (fine_kinds[0] * (1 - lanes))[::2, ::2], east, north, seed)
    # At its rim the fine terrain passes into the coarse one, so that there is no step.
    k = np.arange(z.shape[0]) * STEP
    at = [(k + north - corner[1]) / COARSE, (k + east - corner[0]) / COARSE]
    rough = ndimage.map_coordinates(big, np.meshgrid(*at, indexing="ij"), order=1)
    rim = np.minimum(k, size - k)
    w = np.clip(np.minimum(rim[:, None], rim[None]) / 6, 0, 1)
    z = w * z + (1 - w) * rough
    k = np.arange(z.shape[0]) * STEP + shift
    z = roads.levelled(z, to_edge(*np.meshgrid(k, k)), np.array([shift, shift]), STEP)
    ground = lambda x, y: ndimage.map_coordinates(z, [y / STEP, x / STEP], order=1, mode="nearest")
    wide = lambda x, y: ndimage.map_coordinates(  # x, y from the corner of the fine part
        big, [(y + north - corner[1]) / COARSE, (x + east - corner[0]) / COARSE],
        order=1, mode="nearest")  # fmt: skip

    # Houses: walls and roofs are real, the register knows doors and storeys of many.
    local = np.array([east, north, 0.0])
    mesh, rest, prints, table = Mesh(), Mesh(), [], []
    level = lambda x, y: np.where(
        (np.minimum(x, y) > 0) & (np.maximum(x, y) < size),
        ground(np.asarray(x, float), np.asarray(y, float)),
        wide(np.asarray(x, float), np.asarray(y, float)),
    )
    here = lambda find: find and (lambda x, y: _moved(find(x + shift, y + shift), -shift))
    other = lambda x, y, own: _other(tops, owner, x + shift, y + shift, own)
    around = homes.Around(level, here(roads.nearest(True)), here(roads.nearest(False)), other)
    dense, facts = got["density"], _facts(got["register"], owner, corner, area)
    counts = {
        "doors": 0,
        "known": 0,
        "garages": 0,
        "dormers": 0,
        "towers": 0,
        "glass": 0,
        "solar": 0,
    }
    panels = _solar(store, got["houses"], facts, got["plants"])
    say(f"{len(got['plants'])} solar plants, {len(panels)} on a known roof, "
        f"{sum(p[1] for p in panels.values())} of them seen in the photo")  # fmt: skip
    for h in got["houses"]:
        c = h["tris"].reshape(-1, 3)
        if h["kind"].startswith(("Unterird", "Gebaeude unsicht")):
            continue
        if np.abs(c[:, :2] - mid).max() >= area / 2:
            continue
        q = c - local
        near = (q[:, :2].max(0) > 0).all() and (q[:, :2].min(0) < size).all()
        middle = (c[:, :2].min(0) + c[:, :2].max(0)) / 2 - corner
        d = float(look_up(dense, middle[0], middle[1], DENSE))
        one, known = {**h, "tris": h["tris"] - local}, facts.get(h["id"], {})
        roof = _roof_colour(photo_roofs, h, corner, light, area)
        p = homes.plan(one, known, d, around, rng, roof)
        if h["id"] in panels:
            p.panels, _, p.panels_from = panels[h["id"]]
            for g in p.panels:
                g.plane.origin = g.plane.origin - local
        homes.build(mesh if near else rest, one, p, near, level, around.other)
        if near:
            rest.house += 1
            prints.append(one["tris"][..., :2])
        else:
            mesh.house += 1
        table.append(p.style)
        for k, v in (("doors", p.door), ("known", known), ("garages", p.garage),
                     ("dormers", p.attic_dark), ("towers", p.tower),
                     ("glass", p.style[6] == homes.GLASS), ("solar", p.panels)):  # fmt: skip
            counts[k] += bool(v)
    say(f"{len(table)} houses: " + ", ".join(f"{v} {k}" for k, v in counts.items()))
    meshes = {}
    for name, m in (("houses", mesh), ("around", rest)):
        row = m.rows([size / 2, size / 2, zero])
        format.raw(out / f"{name}.f32", row)
        meshes[name] = {"file": f"{name}.f32", "count": len(row), "columns": format.CORNERS,
                        "solid": True}  # fmt: skip
    table = np.array(table or np.zeros((0, len(format.STYLES))))
    format.raw(out / "styles.f32", table)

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
    keep &= to_edge(x + shift, y + shift) < 0.2  # nothing grows on a street
    keep &= ~look_up(ndimage.binary_erosion(built, iterations=2), x + shift, y + shift, CELL)
    x, y, tall, inside = x[keep], y[keep], high_[keep], inside[keep]
    # x and y are measured from the corner of the fine part.
    cell = lambda v, m: np.clip(((v + shift) / m).astype(int), 0, round(area / m) - 1)
    ax, ay, xy = x + shift, y + shift, np.stack([x, y], 1)
    dense = look_up(closure, ax, ay, CELL) > 0.35
    fir, explained = _firs(
        got["conifers"],
        got["single"] - [*corner, 0, 0],
        photo4,
        big,
        high,
        ax,
        ay,
        tall,
        dense,
        rng,
        area,
    )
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
    drawn = edge_far > 0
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
        clean, slope, np.clip(rock + scree_, 0, 1) * ~bad, cover_, rock, MASK, usual_rock
    )
    walls = filters.own_look(sunny, photo, even, rock, cover_, MASK, usual_rock)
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

    fresh = (full * (1 - w) + up(np.clip(clean[::-1], 0, 255).astype(np.uint8)) * w)[::-1]
    # Streets in their own colour, without cars and shadows.
    surface = roads.colours(
        lambda x, y, near=sunny, far=photo4: seen_from_above(x, y, near, far), hidden
    )
    k = (np.arange(pixels) + 0.5) * PHOTO + shift
    edge = to_edge(*np.meshgrid(k, k))
    done = graded(roads.painted(fresh, edge, surface, (shift, shift), PHOTO))
    k = (np.arange(len(photo4)) + 0.5) * per4
    edge = to_edge(*np.meshgrid(k, k))
    photo4 = _cleared(photo4, high, built, closure, edge, lake, area)
    photo4 = roads.painted(photo4, edge, surface, (0, 0), per4)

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
    tables = {
        "styles": {"file": "styles.f32", "count": len(table), "columns": format.STYLES},
        "trees": {"file": "trees.f32", "count": len(rows), "columns": format.TREES},
    }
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
    del photo_roofs, hills, photo4
    give_back()
    near = lambda x, y: float(wide(np.array([x + size / 2]), np.array([y + size / 2]))[0]) - zero
    far = horizon.make(store, out, mid, zero, near, area / 2, 40_000.0, graded)
    tables["beyond"] = beyond.make(store, out, mid, area, far, seed, zero)
    say(f"{tables['beyond']['count']} trees outside the area")
    return format.finish(out, {
        "name": out.name.removeprefix(".").removesuffix(".part"), "title": title, "seed": seed,
        "sources": [f"© {swisstopo.SOURCE}", f"© {register.SOURCE}",
                    *(f"© {s}" for s in atlas.SOURCES.values()), looks.SOURCE],
        "stones": {"kind": "stones.u8", "step": STONES, "kinds": stone_kinds},
        "streets": {"picture": "streets.png", "step": streets.CELL, "edge": streets.EDGE,
                    "middle": streets.MIDDLE},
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
