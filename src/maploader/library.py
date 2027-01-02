"""What other programs use: a quick preview of a place, and the finished landscape.

Both write a folder in the format of docs/format.md. A preview lacks what takes long: fine tiles,
horizon, skies, textures. Work goes on beside the folder, and it is replaced only at the end, so a
failed or cancelled build never harms what was there."""

from __future__ import annotations

import contextlib
import json
import os
import shutil
from collections.abc import Callable
from pathlib import Path

import numpy as np

from . import format
from .filters import look_up, ramp

HOME = Path(__file__).parents[2]
SIZES = range(1000, 5001, 1000)  # [m]
SWITZERLAND = (2_485_000, 1_075_000, 2_834_000, 1_296_000)  # LV95: west, south, east, north
PREVIEW_STEP, PREVIEW_PHOTO = 2.0, 2048  # [m] terrain; pixels of the whole photo
FORMAT = format.FORMAT


def cache() -> Path:
    """Where downloads are kept."""
    if given := os.environ.get("MAPLOADER_CACHE"):
        return Path(given)
    if (HOME / "pyproject.toml").is_file():  # a working copy
        return HOME / ".cache"
    return Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "maploader"


@contextlib.contextmanager
def alone(say=lambda text: None):
    """One build at a time: each needs up to 4 GB, and a computer without memory stands still."""
    try:
        import fcntl
    except ImportError:  # Windows
        yield
        return
    cache().mkdir(parents=True, exist_ok=True)
    with open(cache() / "build.lock", "w") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            say("waiting for another build to finish")
            fcntl.flock(f, fcntl.LOCK_EX)
        yield


def asked(east: float, north: float, size: float):
    """Raises ValueError if there can't be a landscape here."""
    if size not in SIZES:
        raise ValueError(f"the size has to be one of {', '.join(map(str, SIZES))} m")
    w, s, e, n = SWITZERLAND
    half = size / 2
    if not (w + half <= east <= e - half and s + half <= north <= n - half):
        raise ValueError(
            f"{east:.0f}, {north:.0f} isn't in Switzerland: these are Swiss coordinates (LV95), "
            "for example 2669650, 1204270"
        )


@contextlib.contextmanager
def replacing(folder: Path):
    """A new folder that takes the place of this one if nothing goes wrong."""
    folder = Path(folder).resolve()
    folder.parent.mkdir(parents=True, exist_ok=True)
    part, old = (folder.with_name(f".{folder.name}.{k}") for k in ("part", "old"))
    for p in (part, old):
        shutil.rmtree(p, ignore_errors=True)
    try:
        yield part
        if folder.exists():
            folder.rename(old)
        try:
            part.rename(folder)
        except OSError:
            if old.exists():
                old.rename(folder)
            raise
    finally:
        for p in (part, old):
            shutil.rmtree(p, ignore_errors=True)


def build(east: float, north: float, size: float, gates, folder: Path,
          progress: Callable[[float, str], None] = lambda share, text: None, *,
          closed=True, title="", **more) -> dict:  # fmt: skip
    """Writes the finished landscape around (east, north), fine along the course through these
    gates: ``{"at": [north, east, up], "heading": degrees, "tilt": degrees}``, in metres from the
    middle and its ground; closed: from the last one back to the first. Without gates the middle is
    fine. progress gets the share that is done and what happens; what it raises stops the work.
    Returns what ``landscape.json`` says."""
    from .build import make
    from .swisstopo import Store

    asked(east, north, size)
    now = [0.0]

    def share(s):
        now[0] = s
        progress(s, "")

    say = lambda text: progress(now[0], text)
    with replacing(folder) as part, alone(say):
        info = make(Store(cache()), part, east, north, title=title or Path(folder).name,
                    area=float(size), gates=gates, closed=closed, say=say, progress=share,
                    **more)  # fmt: skip
        if bad := format.check(part):
            raise ValueError("the result is not valid: " + "; ".join(bad))
    return info


def preview(east: float, north: float, size: float, folder: Path,
            progress: Callable[[float, str], None] = lambda share, text: None) -> dict:  # fmt: skip
    """Writes terrain and photo of a place, and its trees, houses, masts and cables as simple
    shapes. Heights and places are those of ``build``, so gates fit both."""
    from concurrent.futures import ThreadPoolExecutor

    from . import cover, obstacles, streets, swisstopo

    asked(east, north, size)
    store, folder, step = swisstopo.Store(cache()), Path(folder), PREVIEW_STEP
    mid = np.array([east, north], float)
    corner, zero = mid - size / 2, 0.0
    with replacing(folder) as part, ThreadPoolExecutor(4) as pool:
        part.mkdir()
        photo = pool.submit(swisstopo.photo, store, *corner, size, PREVIEW_PHOTO)
        houses = pool.submit(swisstopo.houses, store, *corner, size)
        trees = pool.submit(swisstopo.trees, store, *corner, size)
        ways = pool.submit(cover.features, store, *corner, size, {"transportation"})
        z = swisstopo.terrain(store, *corner, size, step)
        zero = float(z[len(z) // 2, len(z) // 2])
        format.raw(part / "area.f32", z - zero)
        progress(0.3, "")
        (part / "area.jpg").write_bytes(photo.result())
        info = {
            "format": FORMAT, "preview": True, "name": folder.name, "size": float(size),
            "place": {"crs": "EPSG:2056", "east": east, "north": north, "altitude": zero},
            "sources": [f"© {swisstopo.SOURCE}", f"© {obstacles.SOURCE}"],
            "area": {"step": step, "heights": "area.f32", "photo": "area.jpg"},
            "tiles": {"size": float(size), "step": step, "list": []}, "horizon": None,
            "tables": {}, "meshes": {}, "models": {},
            "tree_kinds": [{"shape": "broadleaf"}, {"shape": "fir"}],
        }  # fmt: skip
        progress(0.5, "")
        ground = lambda x, y: look_up(z, x + step / 2, y + step / 2, step)
        try:
            roads = streets.Streets(ways.result(), size)
        except (OSError, ValueError) as e:
            roads = streets.Streets([], size)
            progress(0.5, f"the map of streets can't be had: {e}")
        _stand(part, info, trees.result(), corner, size, ground, zero, roads)
        progress(0.7, "")
        _houses(part, info, houses.result(), corner, size, zero)
        progress(0.9, "")
        try:
            none = lambda x, y: np.zeros(np.shape(x), bool)
            masts, cables = obstacles.find(store, corner, size, ground, none, lambda text: None)
        except (OSError, ValueError, KeyError, TypeError) as e:
            progress(0.9, f"the map of obstacles can't be had: {e}")
        else:
            for name, a, columns in (
                ("masts", masts, format.MASTS),
                ("cables", cables, format.CABLES),
            ):
                _table(part, info, name, a - format.origin(columns, size / 2, zero), columns)
        text = json.dumps(info, ensure_ascii=False)
        (part / "landscape.json").write_text(text, encoding="utf-8")
    return info


def _table(folder, info, name, rows, columns):
    format.raw(folder / f"{name}.f32", rows)
    info["tables"][name] = {"file": f"{name}.f32", "count": len(rows), "columns": columns}


def _stand(folder, info, trees, corner, size, ground, zero, roads):
    """Each tree of the list as a simple crown, clear of the streets as in ``build``. Their kinds
    aren't known yet: conifers higher up."""
    from . import clearance

    trees = trees[trees[:, 3] > 2.5]
    x, y = trees[:, 0] - corner[0], trees[:, 1] - corner[1]
    tall, up = trees[:, 3], ground(x, y)
    fir = (np.sin(127.1 * x + 311.7 * y) * 43758.5453) % 1 < 0.9 * ramp(up, 700, 1500)
    zeros, ones = np.zeros(len(x)), np.ones(len(x))
    stay, slim, short, raised = clearance.clear(
        roads, ground, np.column_stack([x, y]), up, tall, ones, 0.02 * tall,
        clearance.shapes(fir, tall), ones > 0,
    )  # fmt: skip
    tall = tall * short
    crown = np.where(fir, 0.18, 0.33) * tall * slim
    rows = np.column_stack([x - size / 2, y - size / 2, up - zero, tall, fir, zeros, slim,
                            0.02 * tall, crown, ones, zeros])  # fmt: skip
    _table(folder, info, "trees", rows[stay], format.TREES)
    raised = raised[stay]
    high = np.flatnonzero(raised > 0)
    none = np.zeros(len(high))
    _table(folder, info, "stems", np.column_stack([high, none, none, raised[high]]), format.STEMS)


def _houses(folder, info, houses, corner, size, zero):
    """The walls and roofs of the survey, without anything invented."""
    rows = [np.zeros((0, len(format.CORNERS)))]
    for k, h in enumerate(
        h for h in houses if not h["kind"].startswith(("Unterird", "Gebaeude u"))
    ):
        p = h["tris"].reshape(-1, 3) - [*(corner + size / 2), zero]
        roof = np.repeat(h["part"] == "roof", 3)
        zeros = np.zeros(len(p))
        rows.append(np.column_stack([p, zeros, zeros, roof, zeros + k, zeros]))
    rows = np.concatenate(rows)
    format.raw(folder / "houses.f32", rows)
    info["meshes"]["houses"] = {"file": "houses.f32", "count": len(rows), "solid": True,
                                "columns": format.CORNERS}  # fmt: skip
