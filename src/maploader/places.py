"""Small landscapes of 1 km² all over Switzerland, to try changes of loader and renderer on more
than one place, and a few numbers of each. The list is in tests/places.json."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy import ndimage

from . import filters, format, swisstopo

LIST = Path(__file__).parents[2] / "tests" / "places.json"
SIZE = 1000.0  # [m]


def load() -> list[dict]:
    return json.loads(LIST.read_text(encoding="utf-8"))


def uneven(z, wall, north, east) -> float:
    """How far a wall jumps to and fro from point to point along it, measured across it [m]."""
    along = np.abs(east) > np.abs(north)
    jump = [np.abs(z - (np.roll(z, 1, k) + np.roll(z, -1, k)) / 2) for k in (0, 1)]
    out = np.where(along, *jump) / np.maximum(np.hypot(north, east), 0.3)
    return float(out[wall].mean()) if wall.sum() > 20 else float("nan")


def measure(store: swisstopo.Store, folder: Path) -> dict:
    info = json.loads((folder / "landscape.json").read_text(encoding="utf-8"))
    size, step, place = info["size"], info["area"]["step"], info["place"]
    n = round(size / step) + 1
    read = lambda name, kind, m: np.fromfile(folder / name, kind).reshape(-1, m)
    now = read(info["area"]["heights"], "<f4", n)
    raw = swisstopo.terrain(store, place["east"] - size / 2, place["north"] - size / 2, size, step)
    north, east = filters.slopes(ndimage.gaussian_filter(raw, 1.0), step)
    slope = np.degrees(np.arctan(np.hypot(north, east)))
    wall = slope > 72
    wall[[0, -1]] = wall[:, [0, -1]] = False
    kinds = read(info["area"]["ground"], "u1", 4) / 255
    trees = read(info["tables"]["trees"]["file"], "<f4", len(format.TREES))
    stems = info["tables"].get("stems")
    stems = read(stems["file"], "<f4", len(format.STEMS)) if stems else np.zeros((0, 4))
    fir, worn = trees[:, 4] > 7.5, trees[:, 4] > 11.5
    return {
        "altitude": place["altitude"],
        "steepest": float(np.percentile(slope, 99.5)),
        "walls": float(100 * wall.mean()),
        "uneven_raw": uneven(raw, wall, north, east),
        "uneven_now": uneven(now, wall, north, east),
        "rock": float(100 * kinds[:, 3].mean()),
        "trees": len(trees),
        "conifers": float(100 * fir.mean()) if len(trees) else 0.0,
        "beaten": float(100 * worn.sum() / max(fir.sum(), 1)),
        "bent": int((stems[:, 1:3] != 0).any(1).sum()),
    }


HEAD = (
    "place          altitude steepest  walls  uneven walls [m]   rock   trees conifers beaten  bent"
    "\n                      m        °      %   raw -> loader      %               %      %"
)


def told(name: str, m: dict) -> str:
    walls = (
        f"{m['uneven_raw']:5.2f} -> {m['uneven_now']:.2f}" if m["walls"] > 0.01 else "       -     "
    )
    return (
        f"{name:14s} {m['altitude']:8.0f} {m['steepest']:8.0f} {m['walls']:6.2f}   {walls:16s}"
        f"{m['rock']:6.0f} {m['trees']:7d} {m['conifers']:8.0f} {m['beaten']:6.0f} {m['bent']:5d}"
    )
