"""Trees outside the area, so that the woods don't end at its edge. Only drawn, never hit: they are
real single trees, but with distance fewer and wider ones stand for all."""

from __future__ import annotations

import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

from . import cover, filters, format, swisstopo

REACH = 5000.0  # [m] from the middle to the sides of the square with such trees
ALL = 350.0  # [m] outside the area up to which every tree is kept
FADE = 1200.0  # [m] over which they get lower towards the end


def _on_wheel(far: dict, east, north):
    """Ring and spoke, with decimals, of places on the horizon's wheel."""
    grow = np.log(far["outer"] / far["inner"])
    ring = np.log(np.hypot(east, north) / far["inner"]) / grow * (far["rings"] - 1)
    return ring, (np.arctan2(east, north) / (2 * np.pi) % 1) * far["spokes"]


def _ground(far: dict, heights, east, north) -> np.ndarray:
    """Height of the mesh that is drawn there, not of the real terrain: trees have to touch it."""
    ring, spoke = _on_wheel(far, east, north)
    i = np.clip(ring.astype(int), 0, far["rings"] - 2)
    j = spoke.astype(int) % far["spokes"]
    p, q, k = ring - i, spoke - np.floor(spoke), (j + 1) % far["spokes"]
    a, b, c, d = heights[i, j], heights[i, k], heights[i + 1, j], heights[i + 1, k]
    return np.where(
        p + q < 1, a + (b - a) * q + (c - a) * p, d + (c - d) * (1 - q) + (b - d) * (1 - p)
    )


def share(outside) -> np.ndarray:
    """Which share of the trees is kept at this distance [m] from the area."""
    return np.minimum(1, (ALL / np.maximum(outside, 1.0)) ** 1.5)


def make(
    store: swisstopo.Store, out, middle, size: float, far: dict, seed: int, zero: float
) -> dict:
    """Writes the table `beyond`; its columns are those of the trees."""
    rng = np.random.default_rng(seed + 1)
    corner = np.asarray(middle, float) - REACH
    t = swisstopo.trees(store, *corner, 2 * REACH)
    x, y, tall = t[:, 0] - middle[0], t[:, 1] - middle[1], t[:, 3].astype(float)
    away = np.maximum(abs(x), abs(y))
    keep = share(away - size / 2)
    # A tree with much room stays what it is and mostly stays: each one is seen.
    room = cKDTree(np.column_stack([x, y])).query(np.column_stack([x, y]), k=4)[0][:, 1:].mean(1)
    alone = filters.ramp(room, 12, 25)
    keep = keep ** (1 - 0.6 * alone)
    ok = (away > size / 2) & (rng.random(len(t)) < keep) & (tall > 2.5)
    x, y, tall, away, keep, alone = (a[ok] for a in (x, y, tall, away, keep, alone))

    read = lambda name, kind: np.fromfile(out / name, kind).reshape(far["rings"], far["spokes"])
    ring, spoke = _on_wheel(far, x, y)
    ok = ring >= 0  # in the corners between the square and the first ring too
    i = np.clip(ring.round().astype(int), 0, far["rings"] - 1)
    ok &= read(far["seen"], "u1")[i, spoke.round().astype(int) % far["spokes"]] > 0
    x, y, tall, away, keep, alone = (a[ok] for a in (x, y, tall, away, keep, alone))
    up = _ground(far, read(far["heights"], "<f4"), x, y)

    # Their colour against the others, from the distant photo.
    photo = np.asarray(Image.open(out / far["photo"]).convert("RGB"))[::-1].astype(np.float32)
    ring, spoke = _on_wheel(far, x, y)
    row = np.clip(ring / (far["rings"] - 1) * len(photo), 0, len(photo) - 1).astype(int)
    c = photo[row, (spoke / far["spokes"] * photo.shape[1]).astype(int) % photo.shape[1]] / 255
    c = np.maximum(c**2.2, 1e-3)
    light, warm = np.log(c @ filters.LUM), np.log(c[:, 0] / c[:, 2])
    if len(x):
        light, warm = light - np.median(light), warm - np.median(warm)
    # From far one sees the lit tops of crowns, less of the shade between them.
    tone = np.exp(np.clip(0.4 * light, -0.4, 0.35)) * keep**-0.2

    picture = cover.conifers(store, *corner, 2 * REACH, 1000)
    conifer = cover.conifer_share(picture)
    cell = lambda v: np.clip((v + REACH) / (2 * REACH) * 1000, 0, 999).astype(int)
    fir = rng.random(len(x)) < conifer[cell(y), cell(x)]
    pick, turn, w = rng.random((3, len(x)))
    kind = np.where(fir, 8, np.where(tall > 13, 0, 4)) + (4 * pick).astype(int)
    high = filters.ramp(up + zero, 1500, 2050)
    worn = fir & (rng.random(len(x)) < 0.75 * high + 0.35 * alone * (1 - high))
    kind = np.where(worn, 12 + (3 * pick).astype(int), kind)
    # One stands for several: wider, and a little higher. At the end they sink into the photo.
    wide = (0.85 + 0.25 * w) * keep ** (-0.38 * (1 - alone))
    tall = tall * keep**-0.08 * (0.35 + 0.65 * np.clip((REACH - away) / FADE, 0, 1))
    usual = np.where(fir, 0.18, np.where(kind < 4, 0.33, 0.42))
    rows = np.column_stack([x, y, up, tall, kind, 2 * np.pi * turn, wide, 0.015 * tall * wide,
                            usual * tall * wide, tone, np.clip(warm, -0.6, 0.6)])  # fmt: skip
    format.raw(out / "beyond.f32", rows)
    return {"file": "beyond.f32", "count": len(rows), "columns": format.TREES}
