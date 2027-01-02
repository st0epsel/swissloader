"""A landscape: a square of 1 to 5 km, coarse everywhere, with fine tiles where the course runs.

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
    clearance,
    course,
    cover,
    filters,
    format,
    homes,
    horizon,
    looks,
    obstacles,
    register,
    skies,
    solar,
    streets,  # fmt: skip
    swisstopo,
)
from .buildings import Mesh, from_outline, in_triangles
from .filters import blur as _blur
from .filters import look_up, ramp
from .fine import MASK, PHOTO, STEP, TILE, Blocks, along, middle

Image.MAX_IMAGE_PIXELS = 100_000_000
AREA, COARSE = 3000.0, 2.0  # [m] side of the landscape; its terrain and kinds of ground
COVER = {"landcover", "transportation", "water"}
DENSE = 20.0  # [m] cells of the density of houses
HOUSE = 0.5  # [m] cells that know their house
HABITAT = 2.0  # [m] cells of the kind of ground in the habitat map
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


def _filled(colour, bad, avoid, sigmas=(4, 12, 40, 120, 300), last=None) -> np.ndarray:
    """Replaces bad places by the colours around them, from near to far; not by those of places
    to avoid. last: the colours where nothing near is good."""
    source, need, made = ~(bad | avoid), bad.astype(float), np.zeros_like(colour)
    last = colour if last is None else last
    for sigma in sigmas:
        w = _blur(source, sigma)
        near = np.dstack([_blur(c * source, sigma) for c in np.moveaxis(colour, 2, 0)])
        share = np.clip(w * 8, 0, 1) * need
        made += share[..., None] * near / np.maximum(w, 1e-6)[..., None]
        need -= share
    return np.where(bad[..., None], made + need[..., None] * last, colour)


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


def _mapped(habitat) -> dict[str, np.ndarray]:
    """What the habitat map says about the ground, as shares with soft borders: it was drawn from
    pictures of other years, and not to the metre."""
    name = np.array([*atlas.KINDS, "none"])[habitat]
    soft = lambda *kinds: _blur(np.isin(name, kinds).astype(np.float32), 1.5)
    number = np.array([float(v[0][0]) for v in atlas.HABITATS.values()] + [0.0])[habitat]
    bushes = np.array([v[3] for v in atlas.HABITATS.values()] + [0.0], np.float32)[habitat]
    return {
        "rock": soft("rock", "slab turf"),
        "stones": soft("scree", "gravel flat"),
        "ice": soft("glacier"),
        "growth": _blur(np.isin(number, (2, 4, 5)).astype(np.float32), 1.5),
        "bushes": _blur(bushes, 1.5),
    }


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
            f["doors"].append((a - corner[0], b - corner[1]))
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


def _meets(ring, x, y, size) -> bool:
    """Does the frame of a ring touch a square?"""
    return bool((ring.max(0) > (x, y)).all() and (ring.min(0) < (x + size, y + size)).all())


def _low_way(blocks, foot, trees, route) -> tuple[np.ndarray, float]:
    """A way around the middle, near the ground, that keeps clear of trees and houses, and how
    far it keeps. route: where it should pass, as shares of 500 m."""
    s, size = 1.0, 500.0
    start, m = (blocks.area - size) / 2, round(size / s) + 1
    k = start + np.arange(m) * s
    solid = blocks.look(foot, *np.meshgrid(k, k), MASK, np.zeros((m, m), bool))
    solid = solid | _discs((m, m), s, *(trees - start).T, np.full(len(trees), 0.6))
    room = ndimage.distance_transform_edt(~solid) * s
    cost = 1 + 60 * np.exp(-room / 2.0) + 500 * (room < 1.5)
    stops = [(int(b * (m - 1)), int(a * (m - 1))) for a, b in (*route, route[0])]
    stops = [min(((i, j) for i in range(max(0, p[0] - 12), min(m, p[0] + 13))
                  for j in range(max(0, p[1] - 12), min(m, p[1] + 13))),
                 key=lambda q, p=p: cost[q] * 3 + np.hypot(q[0] - p[0], q[1] - p[1]))
             for p in stops]  # fmt: skip
    smooth = ndimage.gaussian_filter1d(_route(cost, stops), 5, axis=0, mode="wrap")
    clear = float(ndimage.map_coordinates(room, smooth.T, order=1).min())
    return start + smooth[:, ::-1] * s, clear


def _tiles(way, closed, area, ground):
    """The fine tiles along a course; way: its gates, as course.line takes them."""
    if not way:
        return middle(area)
    line = course.line(way, 4.0, closed)[:, [1, 0, 2]] + [area / 2, area / 2, 0]
    return along(line, line[0, :2], ground, area) or middle(area)


class Cancelled(Exception):
    """Raised by ``progress`` to stop a build."""


def make(store: swisstopo.Store, out: Path, east: float, north: float, title="", seed=1, sun=None,
         area=AREA, gates=None, closed=True,
         route=((0.5, 0.27), (0.68, 0.38), (0.63, 0.57), (0.47, 0.67), (0.34, 0.56), (0.38, 0.38)),
         say=print, progress=lambda share: None) -> dict:  # fmt: skip
    """Writes the landscape with its middle at (east, north). It is fine along the course through
    gates (``at``: north, east, up from the middle; ``heading``, ``tilt``), otherwise in the middle,
    where a way near the ground is looked for. progress gets the share that is done, 0 to 1; what
    it raises ends the work."""
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    mid = np.array([east, north], float)
    corner = mid - area / 2  # all places count from here
    big = swisstopo.terrain(store, *corner, area, COARSE)
    zero = float(big[big.shape[0] // 2, big.shape[1] // 2])
    wide = lambda x, y, z: ndimage.map_coordinates(z, [y / COARSE, x / COARSE], order=1,
                                                   mode="nearest")  # fmt: skip
    blocks = Blocks(_tiles(gates, closed, area, lambda x, y: wide(x, y, big) - zero), area)
    say(f"{len(blocks)} fine tiles")
    with ThreadPoolExecutor(8) as pool:
        jobs = {
            **{
                f"photo {k}": pool.submit(
                    swisstopo.photo,
                    store,
                    *(corner + blocks.corner(k)),
                    blocks.size,
                    round(blocks.size / 0.1),
                )
                for k in range(len(blocks))
            },
            "z": pool.submit(swisstopo.terrain, store, *corner, area, STEP),
            "houses": pool.submit(swisstopo.houses, store, *corner, area),
            "trees": pool.submit(swisstopo.trees, store, *corner, area),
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
            "habitat": pool.submit(
                _asked,
                say,
                "the habitat map",
                np.full((round(area / HABITAT),) * 2, -1, np.int8),
                atlas.habitats,
                store,
                *corner,
                area,
                HABITAT,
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
            "cover2": pool.submit(cover.features, store, *corner, area, COVER),
            "rock2": pool.submit(_rock, store, corner, area),
            "conifers": pool.submit(cover.conifers, store, *corner, area, round(area / 10)),
            "surfaces": pool.submit(looks.surfaces, store, out),
            "models": pool.submit(looks.models, store, out),
            "leaves": pool.submit(looks.leaf_cards, store, out),
            "firs": pool.submit(looks.fir_cards, store, out),
            "surface": pool.submit(swisstopo.surface, store, *corner, area),
        }
        got = {}
        try:
            for done, (k, j) in enumerate(jobs.items()):
                got[k] = j.result()
                progress(0.45 * (done + 1) / len(jobs))
        except BaseException:
            pool.shutdown(wait=True, cancel_futures=True)
            raise
    give_back()
    say("downloaded and read")
    del got["z"]  # only to have it at hand for the tiles
    progress(0.45)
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
    per4 = area / len(photo4)
    pixels = round(blocks.size / PHOTO)

    def near_photo(k):
        im = Image.open(BytesIO(got.pop(f"photo {k}"))).convert("RGB")
        return np.asarray(im.resize((pixels, pixels), Image.BOX))[::-1]

    with ThreadPoolExecutor(4) as pool:
        close = list(pool.map(near_photo, range(len(blocks))))
    covered = _blur(built, 1) + closure
    hidden = lambda x, y: look_up(covered, x, y, CELL) > 0.3

    def seen_from_above(x, y, near=close, step=PHOTO, cells=True):
        c = look_up(photo4, x, y, per4).astype(np.float32)
        c = blocks.look(near, x, y, step, c, cells=cells)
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
    mapped = _mapped(got["habitat"])
    at_corner = np.minimum(np.arange(m) * COARSE / HABITAT, len(got["habitat"]) - 1).astype(int)
    kinds2 = filters.bare_kinds(
        photo2, slope2, closure2, got["rock2"], big, COARSE, near_ways,
        {k: a[np.ix_(at_corner, at_corner)] for k, a in mapped.items()})  # fmt: skip
    stone, scree, soil, snow, made = kinds2
    bare = np.clip(stone + scree, 0, 1) * ~lake
    # Kinds of rock; those that cover next to nothing count as the most common one.
    share = np.bincount(got["stones"].ravel(), minlength=len(atlas.NAMES)) / got["stones"].size
    main = int(share.argmax())
    common = [main, *(k for k in np.argsort(-share) if k != main and share[k] > 0.003)]
    number = np.zeros(len(atlas.NAMES), np.uint8)
    number[common] = np.arange(len(common))
    (out / "stones.u8").write_bytes(number[got["stones"]].tobytes())
    (out / "habitat.u8").write_bytes(atlas.nearest(got["habitat"]).tobytes())
    stone_kinds, colours = looks.stones(store, out, [atlas.NAMES[k] for k in common])
    got["surfaces"] |= colours
    usual_rock = atlas.ROCKS[atlas.NAMES[main]][1]
    say("rock: " + ", ".join(f"{100 * share[k]:.0f} % {atlas.NAMES[k]}" for k in common))
    last = filters.rock_colour(photo2, slope2, bare, closure2, usual_rock)
    fixed = filters.unstretched(photo2, slope2, bare, closure2, stone, COARSE, last)
    need = np.maximum(
        ramp(np.sqrt(1 + slope2**2), 1.4, 2.0) * (1 - ramp(closure2, 0.3, 0.7)), stone
    )
    need *= ramp(np.sqrt(1 + slope2**2), 1.2, 1.4)
    pixels4 = len(photo4)
    wide4 = lambda a: _grown(a, pixels4)
    walls, tint = filters.own_look(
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
    progress(0.6)
    # The fine tiles: terrain, kinds of ground, and the photo without shadows of mountains. What is
    # taken from a whole picture (usual colours, how rough rock is) is the same for all of them.
    n = round(blocks.size / MASK) + 1
    fine = lambda a, k: wide(*blocks.places(k, MASK), a)
    byte = lambda a: np.clip(a * 255 + 0.5, 0, 255).astype(np.uint8)

    def around(k):
        """What is already known of a block from the whole area."""
        at = blocks.places(k, MASK)
        cover_ = _blur(np.clip(look_up(closure, *at, CELL), 0, 1), 1.0 / MASK)
        return at, look_up(high, *at, CELL), cover_, to_edge(*at)

    def sunny_(k):  # without shadows of the mountains
        im = Image.fromarray(close[k]).resize((n, n))
        photo = np.asarray(im)
        sunny = photo.astype(np.float32)
        if hills is not None:
            gain = np.dstack([fine(v, k) for v in np.moveaxis(hills, 2, 0)])
            sunny = filters.relit(sunny, gain, air, MASK)
        return photo, np.clip(sunny + 0.5, 0, 255).astype(np.uint8)

    # The ground where the photo shows none: under woods its colour comes from far away.
    things2 = (closure2 > 0.2) | (pair(high) > 2) | pair(built).astype(bool)
    light2 = photo2 @ filters.LUM
    free = (~things2 & ~lake & (way < 0.3)).astype(np.float32)
    usual = _blur(light2 * free, 6) / np.maximum(_blur(free, 6), 0.02)
    hidden2 = ndimage.binary_dilation(things2, iterations=2) | (light2 < 0.84 * usual)
    hidden2 |= stone > 0.5
    under_woods = _filled(photo2, hidden2 & ~lake, lake | (way > 0.3), (2, 5, 15, 40, 120))

    def first(k):
        z = swisstopo.terrain(store, *(corner + blocks.corner(k)), blocks.size, STEP)
        at, _, cover_, edge = around(k)
        bigger = lambda a: ndimage.zoom(a, n / len(a), order=1)
        slope = bigger(np.hypot(*filters.slopes(z, STEP)))
        _, sunny = sunny_(k)
        found = filters.bare_kinds(
            sunny.astype(np.float32), slope, cover_, np.clip(fine(got["rock2"], k), 0, 1),
            bigger(z), MASK, fine(near_ways, k),
            {name: look_up(a, *at, HABITAT) for name, a in mapped.items()})  # fmt: skip
        free = 1 - np.clip(edge + 0.5, 0, 1)
        z = filters.smooth_woods(z, STEP, (cover_ * free)[::2, ::2])
        rock = (found[0] * free)[::2, ::2]
        own = filters.roughness(z, STEP, rock)
        return z, rock, own, (rock > 0.6).sum(), sunny, [byte(a) for a in found]

    with ThreadPoolExecutor(3) as pool:
        made_first = list(pool.map(first, range(len(blocks))))
    progress(0.7)
    weight = np.array([v[3] * (v[2][0] > 0) for v in made_first], float)
    like = (0.0, 0.5)
    if weight.sum():
        like = tuple(np.average([v[2] for v in made_first], axis=0, weights=weight))

    def second(k):
        z, rock = made_first[k][:2]
        x0, y0 = blocks.corner(k)
        z = z + filters.rougher(z, STEP, rock, corner[0] + x0, corner[1] + y0, seed, like)
        # At the rim the fine terrain passes into the coarse one, so that there is no step.
        at = blocks.places(k, STEP)
        w = np.clip(blocks.rim(k, STEP) / 6, 0, 1)
        z = w * z + (1 - w) * wide(*at, big)
        return roads.levelled(z, to_edge(*at), np.array([x0, y0]), STEP)

    with ThreadPoolExecutor(3) as pool:
        z = list(pool.map(second, range(len(blocks))))
    sunny, fine_kinds = [v[4] for v in made_first], [v[5] for v in made_first]
    made_first = None
    give_back()
    progress(0.75)

    def ground(x, y):
        x, y = np.asarray(x, float), np.asarray(y, float)
        return blocks.look(z, x, y, STEP, wide(x, y, big), smooth=True)

    # Houses: walls and roofs are real, the register knows doors and storeys of many.
    local = np.array([*corner, 0.0])
    mesh, rest, prints, table = Mesh(), Mesh(), [], []
    other = lambda x, y, own: _other(tops, owner, x, y, own)
    street = homes.Around(ground, roads.nearest(True), roads.nearest(False), other)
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
        near = (blocks.which(q[:, 0], q[:, 1]) >= 0).any()
        middle = (c[:, :2].min(0) + c[:, :2].max(0)) / 2 - corner
        d = float(look_up(dense, middle[0], middle[1], DENSE))
        one, known = {**h, "tris": h["tris"] - local}, facts.get(h["id"], {})
        roof = _roof_colour(photo_roofs, h, corner, light, area)
        p = homes.plan(one, known, d, street, rng, roof)
        if h["id"] in panels:
            p.panels, _, p.panels_from = panels[h["id"]]
            for g in p.panels:
                g.plane.origin = g.plane.origin - local
        homes.build(mesh if near else rest, one, p, near, ground, other)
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
        row = m.rows([area / 2, area / 2, zero])
        format.raw(out / f"{name}.f32", row)
        meshes[name] = {"file": f"{name}.f32", "count": len(row), "columns": format.CORNERS,
                        "solid": True}  # fmt: skip
    table = np.array(table or np.zeros((0, len(format.STYLES))))
    format.raw(out / "styles.f32", table)

    # Masts and cables: places and heights are real.
    masts, cables = _asked(
        say, "the map of obstacles", (np.zeros((0, 8)), np.zeros((0, 9))), obstacles.find,
        store, corner, area, lambda x, y: wide(x, y, big),
        lambda x, y: look_up(built, x, y, CELL), say)  # fmt: skip
    say(f"{len(masts)} masts, {len(cables)} cables")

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
    place = np.vstack([known, new[:, :2]])
    x, y, high_ = place[:, 0], place[:, 1], np.r_[tall, new[:, 2]]
    inside = blocks.which(x, y) >= 0

    def foot_(k):  # where houses stand
        gx, gy = blocks.places(k, MASK)
        foot, low = np.zeros((n, n), bool), blocks.corner(k)
        for p in prints:
            lo, hi = p.min((0, 1)) - 1, p.max((0, 1)) + 1
            if (hi < low).any() or (lo > low + blocks.size).any():
                continue
            sel = (gx >= lo[0]) & (gx <= hi[0]) & (gy >= lo[1]) & (gy <= hi[1])
            foot[sel] |= in_triangles(np.stack([gx[sel], gy[sel]], 1), p)
        return foot

    with ThreadPoolExecutor(4) as pool:
        foot = list(pool.map(foot_, range(len(blocks))))
    near_house = [ndimage.binary_dilation(a, iterations=4) for a in foot]
    keep = ~blocks.look(near_house, x, y, MASK, np.zeros(len(x), bool)) & (high_ > 2.5)
    keep &= to_edge(x, y) < 0.2  # nothing grows on a street
    keep &= ~look_up(ndimage.binary_erosion(built, iterations=2), x, y, CELL)
    x, y, tall, inside = x[keep], y[keep], high_[keep], inside[keep]
    cell = lambda v, m: np.clip((v / m).astype(int), 0, round(area / m) - 1)
    xy = np.stack([x, y], 1)
    dense = look_up(closure, x, y, CELL) > 0.35
    fir, explained = _firs(
        got["conifers"],
        got["single"] - [*corner, 0, 0],
        photo4,
        big,
        high,
        x,
        y,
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

    progress(0.82)

    # Streets in their own colour, without cars and shadows.
    surface = roads.colours(lambda x, y: seen_from_above(x, y, sunny, MASK, False), hidden)
    woods = _areas(got["cover2"], "landcover", {"wood"})
    waters = _areas(got["cover2"], "water", {"lake", "river", "pool"})
    shady = filters.among_trees(closure, CELL)
    single = ~dense

    def ground_of(k):
        """The ground of a tile: the photo without what stands on it, and its kinds. Writes it;
        returns where boulders, ferns and bushes may be, and what stands in the way."""
        at, stands, cover_, edge_far = around(k)
        x0, y0 = blocks.corner(k)
        slope = ndimage.zoom(np.hypot(*filters.slopes(z[k], STEP)), n / len(z[k]), order=1)
        photo, c = sunny_(k)
        c = c.astype(np.float32)
        bright, sat = c.mean(2), np.ptp(c, axis=2) / np.maximum(c.max(2), 1)
        mine = single & (np.abs(xy - [x0, y0] - blocks.size / 2).max(1) < blocks.size / 2 + 15)
        crown = _discs((n, n), MASK, x[mine] - x0, y[mine] - y0, 0.32 * tall[mine] + 1.2)
        # In the photo the crowns reach a little beyond their trunks. Clearings show the real
        # ground.
        under = ndimage.binary_dilation((cover_ > 0.3) | (stands > 2), iterations=round(2 / MASK))
        # Ground of the woods: where the crowns close, wherever the map draws its border.
        meets = lambda rings: _meets(rings[0], x0, y0, blocks.size)
        here = lambda areas: _drawn(
            n, MASK, [[r - [x0, y0] for r in rings] for rings in areas if meets(rings)]
        )
        forest = np.maximum(
            ramp(cover_, 0.45, 0.8), _blur(here(woods), 1.5 / MASK) * ramp(cover_, 0.1, 0.45)
        ) * look_up(shady, *at, CELL)
        soft = _blur(bright, 1.5)
        meadow = ~under & (bright > 70)
        usual = _blur(np.where(meadow, bright, 0.0), 50)
        usual /= np.maximum(_blur(meadow.astype(float), 50), 0.02)
        dark = ndimage.binary_dilation((soft < 0.84 * usual) | (soft < 62), iterations=7)
        grey = _blur(((sat < 0.2) & (bright > 105)).astype(float), 1.6) > 0.5
        label, m = ndimage.label(grey & ~foot[k] & ~crown)
        sizes = ndimage.sum(np.ones_like(label), label, np.arange(m + 1))
        drawn = edge_far > 0
        near_way = ndimage.binary_dilation(drawn | foot[k], iterations=round(6 / MASK))
        path = drawn | ((sizes[label] > 25 / MASK**2) & (label > 0) & near_way)
        odd = path & (dark | (sat > 0.25))  # a tree above the lane, or grass beside it
        bad = (crown | ndimage.binary_dilation(foot[k], iterations=6) | dark | under) & (
            ~path | odd
        )
        wet = here(waters)
        bad &= ~wet  # water is dark too
        far = np.dstack([fine(v, k) for v in np.moveaxis(under_woods, 2, 0)])
        clean = _filled(c, bad, ndimage.binary_dilation(path | wet, iterations=4), (4, 12, 32), far)
        clean[odd] = 0.35 * clean[odd] + 0.65 * np.array([150.0, 146.0, 136.0])
        rock, scree_, soil_, snow_, made_ = (a * (~wet / 255.0) for a in fine_kinds[k])
        even = filters.unstretched(
            clean, slope, np.clip(rock + scree_, 0, 1) * ~bad, cover_, rock, MASK, last
        )
        walls, _ = filters.own_look(c, photo, even, rock, cover_, MASK, usual_rock, tint)
        clean = even + (walls - even) * (rock * ramp(np.sqrt(1 + slope**2), 1.2, 1.6))[..., None]

        path_soft = _blur(path.astype(float), 1.5)
        rock = rock * (1 - path_soft)
        bare = np.clip(rock + scree_ + soil_ + snow_ + made_, 0, 1)
        grass = ~wet * (1 - path_soft) * (1 - bare) * ~ndimage.binary_dilation(
            foot[k], iterations=2)  # fmt: skip
        kinds = [grass, np.maximum(path_soft, made_), forest * (1 - path_soft), rock]
        covers = [scree_ * (1 - path_soft), soil_ * (1 - path_soft), snow_, 1 - cover_]
        full = close[k].astype(np.float32)
        if hills is not None:
            gain = np.dstack([fine(v, k) for v in np.moveaxis(hills, 2, 0)])
            full = filters.relit(full, _grown(gain, pixels), air, PHOTO)
        w = _grown(_blur((np.abs(clean - c).max(2) > 1).astype(float), 1), pixels)[..., None]
        fresh = full * (1 - w) + _grown(np.clip(clean, 0, 255), pixels) * w
        edge = to_edge(*blocks.places(k, PHOTO, cells=True))
        done = graded(roads.painted(fresh, edge, surface, (x0, y0), PHOTO))

        i, j = blocks.tiles[k]
        name = f"tile_{i}_{j}"
        tile = lambda of: _kinds(*(blocks.inner(a, MASK) for a in of))
        (out / f"{name}.u8").write_bytes(tile(kinds))
        (out / f"{name}_c.u8").write_bytes(tile(covers))
        _save(blocks.inner(done, PHOTO, 0), out / f"{name}.jpg", 91)

        # Boulders and undergrowth, as many as their ground is large. Bushes stand where the
        # surface model shows low growth.
        bushy = look_up(mapped["bushes"], *at, HABITAT)
        free = ~foot[k] & (path_soft < 0.1) & ~wet
        low_growth = free * ramp(stands, 0.5, 0.9) * (stands < 4) * (1 - bare) * (slope < 1.6)
        edge = np.clip(1 - np.abs(forest - 0.35) / 0.35, 0, 1) * (cover_ > 0.05)
        gaps = forest * ramp(1 - cover_, 0.05, 0.4)
        likely = {
            "rock": free * (scree_ + 0.4 * rock + 0.03 * forest + 0.002),
            "fern": free * (gaps + 0.35 * forest + 0.3 * edge) + 1e-9,
            "shrub": low_growth
            + free * (0.15 * edge + 0.03 * forest + 0.6 * bushy * (1 - bare))
            + 1e-9,
        }
        small = lambda a: blocks.inner(a, MASK, 0).astype(np.float32)
        return {k: small(a) for k, a in likely.items()}, small(stands)

    with ThreadPoolExecutor(3) as pool:
        growth = []
        for k, one in enumerate(pool.map(ground_of, range(len(blocks)))):
            growth.append(one)
            progress(0.82 + 0.1 * (k + 1) / len(blocks))
    k = (np.arange(len(photo4)) + 0.5) * per4
    edge = to_edge(*np.meshgrid(k, k))
    photo4 = _cleared(photo4, high, built, closure, edge, lake, area)
    photo4 = roads.painted(photo4, edge, surface, (0, 0), per4)
    tiles = []
    for (i, j), a in zip(blocks.tiles, blocks.join(z, STEP), strict=True):
        name = f"tile_{i}_{j}"
        format.raw(out / f"{name}.f32", a - zero)
        tiles.append({"at": [i, j], "heights": f"{name}.f32", "ground": f"{name}.u8",
                      "cover": f"{name}_c.u8", "photo": f"{name}.jpg"})  # fmt: skip
    sunny = close = None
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
    xy = np.stack([x, y], 1)
    # The foot is where the data have the tree; on steep ground its upright part stands off.
    foot_up = ground(x, y) - zero
    near = lambda a: wide(x, y, a)
    fine_slopes = [filters.slopes(_blur(a, 2 / STEP), STEP) for a in z]
    lean = [
        blocks.look([v[i] for v in fine_slopes], x, y, STEP, near(a), smooth=True)
        for i, a in enumerate(filters.slopes(_blur(big, 2 / COARSE), COARSE))
    ]
    tall, stem = filters.on_steep_ground(tall, *lean)
    pick, turn, w = rng.random((3, len(x)))
    kind = np.where(fir, 8, np.where(tall > 13, 0, 4)) + (4 * pick).astype(int)
    # Conifers in the open are weather-beaten: crooked, with gaps, wide to the lee. Their heights
    # are measured, so they are low already.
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
    tone, warm = filters.tones(photo4, x, y, area / len(photo4), tall, xy)
    thick = np.where((kind > 3) & (kind < 8), 0.023, 0.015) * tall
    stay, slim, short, raised = clearance.clear(
        roads, lambda x, y: ground(x, y) - zero, xy - stem[:, :2], foot_up, tall, broad,
        thick * broad, clearance.shapes(fir, tall, worn), np.hypot(*stem[:, :2].T) == 0,
    )  # fmt: skip
    say(
        f"room for traffic: {(stay & (short < 1)).sum()} conifers lower and {(fir & ~stay).sum()} "
        f"left out; of other trees {(stay & (raised > 0)).sum()} with a higher crown, "
        f"{(stay & (slim < 1)).sum()} narrower, {(~fir & ~stay).sum()} left out"
    )
    tall, thick = tall * short, thick * short
    broad = broad * slim
    trunk, crown = thick * broad, usual * tall * broad
    axis = np.clip(xy - area / 2 - stem[:, :2], -area / 2, area / 2)
    rows = np.column_stack([axis, foot_up, tall, kind, 2 * np.pi * turn,
                            broad, trunk, crown, tone, warm])  # fmt: skip
    stem[raised > 0] = np.column_stack([np.zeros((len(raised), 2)), raised])[raised > 0]
    rows, stem, x, y, xy, tall, inside, fir = (
        a[stay] for a in (rows, stem, x, y, xy, tall, inside, fir)
    )
    format.raw(out / "trees.f32", rows)
    tables = {
        "styles": {"file": "styles.f32", "count": len(table), "columns": format.STYLES},
        "trees": {"file": "trees.f32", "count": len(rows), "columns": format.TREES},
    }
    for name, a, columns in (
        ("masts", masts, format.MASTS),
        ("cables", cables, format.CABLES),
    ):
        a = a - format.origin(columns, area / 2, zero)
        format.raw(out / f"{name}.f32", a)
        tables[name] = {"file": f"{name}.f32", "count": len(a), "columns": columns}
    bent = np.hypot(stem[:, 0], stem[:, 1]) > 0.05
    other = np.flatnonzero(bent | ((stem[:, :2] == 0).all(1) & (stem[:, 2] > 0)))
    format.raw(out / "stems.f32", np.column_stack([other, stem[other]]))
    tables["stems"] = {"file": "stems.f32", "count": len(other), "columns": format.STEMS}
    say(f"{bent.sum()} trees grow out of ground steeper than {filters.STEEP:.0f}°")

    # Leaves as green as those of the crowns in this photo.
    leaf = {}
    for name in ("leaves", "fir"):
        a = np.asarray(Image.open(out / f"{name}.png").resize((256, 128))).astype(float)
        leaf[name] = ((a[a[..., 3] > 128][:, :3] / 255) ** 2.2).mean(0)
    seen = look_up(graded(photo4), x, y, area / len(photo4))
    tree_kinds = []
    for k in TREE_KINDS:
        like = seen[(fir if k["shape"] == "fir" else ~fir) & (tall > 8)]
        texture = leaf["fir" if k["shape"] == "fir" else "leaves"]
        tree_kinds.append({**k, "tint": filters.leaf_tint(k["tint"], texture, like)})
    say(
        f"leaves {TREE_KINDS[0]['tint']} -> {tree_kinds[0]['tint']}, "
        f"needles {TREE_KINDS[8]['tint']} -> {tree_kinds[8]['tint']}"
    )

    # Boulders and undergrowth. The more ground is fine, the more there may be.
    more = np.clip(len(blocks) * TILE**2 / 0.25e6, 0.5, 3)
    stands = np.stack([v[1] for v in growth])
    for name, each, most, (low, top), tilt in (
        ("rock", 0.012, 5000, (0.35, 2.2), 0.5),
        ("fern", 0.06, 5000, (0.5, 0.9), 0.0),
        ("shrub", 0.1, 12000, (0.8, 1.7), 0),
    ):
        weight = np.stack([v[0][name] for v in growth]).astype(float)
        count = int(np.clip(each * weight.sum() * MASK**2, 50, more * most))
        at = np.searchsorted(np.cumsum(weight), np.sort(rng.random(count)) * weight.sum())
        b, i, j = np.unravel_index(np.minimum(at, weight.size - 1), weight.shape)
        foot_x, foot_y = np.array(blocks.tiles)[b].T * TILE
        px, py = foot_x + j * MASK, foot_y + i * MASK
        big_ = low + (top - low) * rng.random(count) ** 2.5
        if name == "shrub":  # the real height where there is one
            real = stands[b, i, j]
            big_ = np.where((real > 0.5) & (real < 4), np.clip(real, 0.6, 3), big_)
        up_ = ground(px, py) - zero - (0.15 * big_ if name == "rock" else 0.03)
        a = np.column_stack([px - area / 2, py - area / 2, up_, big_,
                             2 * np.pi * rng.random(count), tilt * (2 * rng.random(count) - 1)])  # fmt: skip  # noqa: E501
        format.raw(out / f"{name}.f32", a)
        tables[name] = {"file": f"{name}.f32", "count": count, "columns": format.THINGS}
        got["models"][name] |= {"file": f"m_{name}.bin", "picture": f"m_{name}.png",
                                "solid": name == "rock"}  # fmt: skip
    del growth, stands
    progress(0.95)

    way = None
    if not gates:
        line, clear = _low_way(blocks, foot, xy[inside] if len(xy) else xy, route)
        up_ = ground(*line.T) - zero
        format.raw(out / "course.f32", np.column_stack([line - area / 2, up_]))
        way = {"file": "course.f32", "count": len(line), "clear": round(clear, 2)}
    photo_roofs = hills = photo4 = None
    give_back()
    near = lambda x, y: (
        float(wide(np.array([x + area / 2]), np.array([y + area / 2]), big)[0]) - zero
    )
    far = horizon.make(store, out, mid, zero, near, area / 2, 40_000.0, graded)
    tables["beyond"] = beyond.make(store, out, mid, area, far, seed, zero)
    say(f"{tables['beyond']['count']} trees outside the area")
    return format.finish(out, {
        "name": out.name.removeprefix(".").removesuffix(".part"), "title": title, "seed": seed,
        "sources": [f"© {swisstopo.SOURCE}", f"© {register.SOURCE}",
                    *(f"© {s}" for s in atlas.SOURCES.values()), looks.SOURCE,
                    f"© {obstacles.SOURCE}"],
        "stones": {"kind": "stones.u8", "step": STONES, "kinds": stone_kinds},
        "habitat": {"kind": "habitat.u8", "step": HABITAT, "kinds": [
            {"name": k, "dry": v[1], "tall": v[2]} for k, v in atlas.HABITATS.items()]},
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
        "course": way,
    })  # fmt: skip
