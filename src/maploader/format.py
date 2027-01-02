"""Writes and checks landscapes. See docs/format.md. Only needs NumPy."""

from __future__ import annotations

import json
from hashlib import sha256
from pathlib import Path

import numpy as np

FORMAT = 5
FIELDS = {
    "format", "name", "title", "seed", "sources", "place", "size", "sun", "area", "tiles",
    "streets", "stones", "habitat", "horizon", "skies", "tables", "tree_kinds", "meshes", "models",
    "textures", "course", "revision", "files",
}  # fmt: skip
TREES = ("east", "north", "up", "height", "kind", "turn", "wide", "trunk", "crown", "tone", "warm")
STEMS = ("tree", "east", "north", "rise")
THINGS = ("east", "north", "up", "size", "turn", "tilt")
CORNERS = ("east", "north", "up", "u", "v", "material", "house", "paint")
STYLES = (
    "storey", "pitch", "wide", "high", "sill", "blinds", "front", "base", "wall_red",
    "wall_green", "wall_blue", "seed", "roof_red", "roof_green", "roof_blue", "roof",
)  # fmt: skip
MASTS = ("east", "north", "up", "height", "kind", "heading", "reach", "marked")
CABLES = ("east", "north", "up", "to_east", "to_north", "to_up", "sag", "kind", "marked")
COLUMNS = {
    "trees": TREES, "beyond": TREES, "stems": STEMS, "styles": STYLES, "masts": MASTS,
    "cables": CABLES,
}  # fmt: skip  # others: THINGS


def origin(columns, half: float, zero: float) -> list[float]:
    """What to take away from a table whose places count from the corner and from the sea."""
    of = lambda k: half if k.endswith(("east", "north")) else zero if k.endswith("up") else 0.0
    return [of(k) for k in columns]


def raw(path: Path, a, kind="<f4"):
    path.write_bytes(np.ascontiguousarray(a).astype(kind).tobytes())


def _state(folder: Path) -> tuple[dict[str, int], str]:
    files = sorted(p for p in folder.iterdir() if p.is_file() and p.name != "landscape.json")
    total = sha256()
    for p in files:
        total.update(p.name.encode() + b"\0" + sha256(p.read_bytes()).digest())
    return {p.name: p.stat().st_size for p in files}, total.hexdigest()[:16]


def finish(folder: Path, info: dict) -> dict:
    """Writes ``landscape.json`` for the files that are in the folder."""
    files, stamp = _state(folder)
    plain = json.dumps(info, sort_keys=True).encode()
    info = {"format": FORMAT, **info, "files": files}
    info["revision"] = sha256(stamp.encode() + plain).hexdigest()[:12]
    text = json.dumps(info, indent=1, ensure_ascii=False) + "\n"
    (folder / "landscape.json").write_text(text, encoding="utf-8")
    return info


def check(folder: Path) -> list[str]:
    """What is wrong with a landscape; empty if nothing is."""
    try:
        info = json.loads((folder / "landscape.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        return [f"landscape.json can't be read: {e}"]
    if not isinstance(info, dict) or info.get("format") != FORMAT:
        return [f"not a landscape of format {FORMAT}"]
    bad = [f"unknown field {k}" for k in sorted(info.keys() - FIELDS)]
    bad += [f"{k} is missing" for k in sorted(FIELDS - info.keys())]
    if bad:
        return bad
    if info["name"] != folder.name.removeprefix(".").removesuffix(".part"):
        bad.append(f"the folder is called {folder.name}, the landscape {info['name']}")
    files, stamp = _state(folder)
    for name in sorted(files.keys() ^ info["files"].keys()):
        bad.append(f"{name} is {'not listed' if name in files else 'missing'}")
    plain = {k: v for k, v in info.items() if k not in ("format", "files", "revision")}
    plain = json.dumps(plain, sort_keys=True).encode()
    if info["revision"] != sha256(stamp.encode() + plain).hexdigest()[:12]:
        bad.append("the files don't fit the revision: something was changed")

    def numbers(name, count, what, kind="<f4"):
        if name not in files:
            bad.append(f"{what}: there is no file {name}")
            return None
        if files[name] != count * np.dtype(kind).itemsize:
            bad.append(f"{what}: {name} has the wrong length")
            return None
        a = np.frombuffer((folder / name).read_bytes(), kind)
        if kind == "<f4" and not np.isfinite(a).all():
            bad.append(f"{what}: {name} has values that aren't numbers")
        return a

    def there(name, what):
        if name not in files:
            bad.append(f"{what}: there is no file {name}")

    size, area, tiles = info["size"], info["area"], info["tiles"]
    m = round(size / area["step"]) + 1
    numbers(area["heights"], m * m, "area")
    numbers(area["ground"], 4 * m * m, "area", "u1")
    numbers(area["cover"], 4 * m * m, "area", "u1")
    there(area["photo"], "area")
    if area["water"]:
        numbers(area["water"], m * m, "area", "u1")
    count, places = round(size / tiles["size"]), set()
    n, k = (round(tiles["size"] / tiles[s]) + 1 for s in ("step", "ground_step"))
    for t in tiles["list"]:
        what = f"tile {t['at']}"
        numbers(t["heights"], n * n, what)
        numbers(t["ground"], 4 * k * k, what, "u1")
        numbers(t["cover"], 4 * k * k, what, "u1")
        there(t["photo"], what)
        if not all(0 <= v < count for v in t["at"]):
            bad.append(f"{what}: lies outside the area")
        if tuple(t["at"]) in places:
            bad.append(f"{what}: is there twice")
        places.add(tuple(t["at"]))
    there(info["streets"]["picture"], "streets")
    s = info["stones"]
    a = numbers(s["kind"], round(size / s["step"]) ** 2, "stones", "u1")
    if a is not None and a.max() >= len(s["kinds"]):
        bad.append("stones: a kind that doesn't exist")
    for k in s["kinds"]:
        for part in ("rough", "beds", "grain"):
            if k[part] not in info["textures"]:
                bad.append(f"stones: there is no texture {k[part]}")
    s = info["habitat"]
    a = numbers(s["kind"], round(size / s["step"]) ** 2, "habitat", "u1")
    if a is not None and a.max() >= len(s["kinds"]):
        bad.append("habitat: a kind that doesn't exist")
    if h := info["horizon"]:
        numbers(h["heights"], h["spokes"] * h["rings"], "horizon")
        numbers(h["seen"], h["spokes"] * h["rings"], "horizon", "u1")
        there(h["photo"], "horizon")
        if h["water"]:
            numbers(h["water"]["file"], h["water"]["width"] * h["water"]["height"], "horizon", "u1")
    if not info["skies"]:
        bad.append("no sky")
    for s in info["skies"]:
        there(s["picture"], f"sky {s['name']}")
        shapes = [np.shape(s[k]) for k in ("sun", "beam", "light", "haze")]
        if shapes != [(3,), (3,), (9, 3), (32, 3)]:
            bad.append(f"sky {s['name']}: wrong number of values")
    if c := info["course"]:
        numbers(c["file"], 3 * c["count"], "course")
    for name in info["textures"]:
        there(f"{name}.jpg", "textures")
        there(f"{name}_n.jpg", "textures")
    for name, t in [*info["tables"].items(), *info["meshes"].items()]:
        a = numbers(t["file"], t["count"] * len(t["columns"]), name)
        want = CORNERS if name in info["meshes"] else COLUMNS.get(name, THINGS)
        if tuple(t["columns"]) != want:
            bad.append(f"{name}: the columns have to be {' '.join(want)}")
        elif a is not None and want is CORNERS and len(a):
            of = a.reshape(-1, len(CORNERS))[:, 6]
            if of.min() < 0 or of.max() >= info["tables"]["styles"]["count"]:
                bad.append(f"{name}: a house without a style")
        elif a is not None and name == "stems" and len(a):
            if a[::4].min() < 0 or a[::4].max() >= info["tables"]["trees"]["count"]:
                bad.append("stems: a tree that doesn't exist")
        elif a is not None and name == "masts" and len(a):
            if a.reshape(-1, len(MASTS))[:, 3].min() <= 0:
                bad.append("masts: heights have to be larger than 0")
        elif a is not None and name == "cables" and len(a):
            if a.reshape(-1, len(CABLES))[:, 6].min() < 0:
                bad.append("cables: none can hang upwards")
        elif a is not None and name in ("trees", "beyond") and len(a):
            a = a.reshape(-1, len(TREES))
            if a[:, 4].min() < 0 or a[:, 4].max() >= len(info["tree_kinds"]):
                bad.append(f"{name}: a kind that doesn't exist")
            if a[:, [3, 6, 7, 8, 9]].min() <= 0:
                bad.append(f"{name}: sizes have to be larger than 0")
            if name == "trees" and abs(a[:, :2]).max() > size / 2:
                bad.append("trees: some stand outside the area")
    for name, m in info["models"].items():
        if m["file"] not in files or files[m["file"]] != 32 * m["vertices"] + 4 * m["indices"]:
            bad.append(f"model {name}: {m['file']} is missing or has the wrong length")
        if name not in info["tables"]:
            bad.append(f"model {name}: there is no table of this name")
    return bad
