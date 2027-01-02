"""Masts and cables from the federal map of obstacles to air navigation (FOCA). Places, heights and
which supports a cable joins are real. Its sag isn't in the data (the height given is that of the
straight line), nor what a mast looks like or how many wires it carries: that follows from rules."""

from __future__ import annotations

from collections import Counter

import numpy as np

from . import atlas
from .swisstopo import Store

SOURCE = "Bundesamt für Zivilluftfahrt, Luftfahrthindernisse"
LAYER = "ch.bazl.luftfahrthindernis"
MASTS = ("pole", "pylon", "support", "mast", "stack", "crane", "turbine")  # `kind` in `masts`
CABLES = ("power line", "cableway", "cable")  # `kind` in `cables`
ROPE = {"TRANSMISSION_LINE": 0, "CABLE_CAR": 1}  # all others: 2
SOLE = {"STACK": "stack", "CRANE": "crane", "WINDMILL": "turbine", "WINDMILL_FARMS": "turbine"}
SKIPPED = ("BUILDING", "BRIDGE", "TREE", "VEGETATION", "TANK", "DOME", "CONTROL_TOWER")
FLAT = (1300.0, 2600.0, 2000.0)  # [m] tension of a cable over its weight, by kind: sag = L² / 8 F
TURBINES = "ch.bfe.windenergieanlagen"  # the Federal Office of Energy knows hub and rotor of each
WIND = 240.0  # [degrees] from where it blows most often; no map says where a rotor looks
PYLON = 25.0  # [m] a power line whose masts are usually higher than this has steel ones
SAME = 2.5  # [m] supports nearer than this are one
CLEAR = 4.0  # [m] a rope hangs at least this high, if the map doesn't say less


def supports(a, b, most, ground, step=4.0) -> list[np.ndarray]:
    """Supports that the map leaves out between two ends of a rope: where the straight line would be
    much higher than the height that the map gives, or in the ground. a, b: east, north, up."""
    length = float(np.hypot(*(b - a)[:2]))
    if length < 6 * step:
        return []
    t = np.linspace(0, 1, int(length / step) + 1)[1:-1]
    way = a + (b - a) * t[:, None]
    under = ground(way[:, 0], way[:, 1])
    high = way[:, 2] - under
    inner = np.minimum(t, 1 - t) * length > 2 * step
    most = max(most or 1e9, CLEAR + 1)
    over, below = np.where(inner, high - most, -1e9), np.where(inner, CLEAR / 2 - high, -1e9)
    if over.max() <= 4 and below.max() <= 0:
        return []
    k = int(below.argmax() if below.max() > 0 else over.argmax())
    up = under[k] + min(0.85 * most, 12.0 if below.max() > 0 else 1e9)
    mid = np.array([*way[k, :2], up])
    return [*supports(a, mid, most, ground, step), mid, *supports(mid, b, most, ground, step)]


def sagging(a, b, kind, ground) -> float:
    """By how much the middle of a cable hangs below the straight line [m], never in the ground."""
    length = float(np.hypot(*(b - a)[:2]))
    t = np.linspace(0, 1, max(int(length / 4), 8) + 1)[1:-1]
    way = a + (b - a) * t[:, None]
    room = way[:, 2] - ground(way[:, 0], way[:, 1]) - CLEAR / 2
    most = (np.maximum(room, 0) / (4 * t * (1 - t))).min()
    return float(min(length**2 / (8 * FLAT[kind]), most))


def _marked(props) -> float:
    return float(props.get("marking") not in (None, "", "NONE"))


def turbines(store: Store, corner, size, ground) -> list[list]:
    """Wind turbines as rows of `masts`: the height is that of the highest tip, reach the radius."""
    out = []
    for p, s in atlas.found(store, TURBINES, *corner, size, shapes=True):
        hub, wide = (float(p.get(f"tur_{k}") or 0) for k in ("hubheight", "diameter"))
        if not s or s["type"] != "Point" or hub <= wide / 2 or not wide:
            continue  # the entry of the whole wind farm, or one without its sizes
        x, y = np.array(s["coordinates"][:2], float) - corner
        if 0 <= x < size and 0 <= y < size:
            foot = float(ground(np.array([x]), np.array([y]))[0])
            turn = np.radians(WIND)
            out.append([x, y, foot, hub + wide / 2, MASTS.index("turbine"), turn, wide / 2, 0.0])
    return out


def find(store: Store, corner, size, ground, built, say=print) -> tuple[np.ndarray, np.ndarray]:
    """Tables `masts` and `cables` (see docs/format.md), from the corner, heights above sea.
    ground(x, y), built(x, y): terrain, and whether a house stands there."""
    masts: list[list] = []  # x, y, foot, height, kind, turn, reach, marked
    cables, left = [], Counter()
    inside = lambda p: 0 <= p[0] < size and 0 <= p[1] < size

    def stand(p, kind, height=None, reach=0.0, marked=0.0):
        for m in masts:
            if np.hypot(m[0] - p[0], m[1] - p[1]) < SAME:
                m[3], m[7] = max(m[3], p[2] - m[2]), max(m[7], marked)
                return
        known = inside(p)
        foot = float(ground(np.array([p[0]]), np.array([p[1]]))[0]) if known else None
        if foot is None:
            foot = p[2] - (height or 15.0)
        tall = max(p[2] - foot, 1.0)
        masts.append([p[0], p[1], foot, tall, MASTS.index(kind), 0.0, reach, marked])

    def standing(kind, line):
        return "support" if kind else "pylon" if np.median(line) > PYLON else "pole"

    entries = [(p, s) for p, s in atlas.found(store, LAYER, *corner, size, shapes=True) if s]
    points = [(p, np.array(s["coordinates"], float)) for p, s in entries if s["type"] == "Point"]
    joined = {p["uuid"] for p, s in entries if s["type"] != "Point"}
    line: dict[str, list[float]] = {}  # heights of the masts of each installation
    for p, _ in points:
        line.setdefault(p["uuid"], []).append(p["maxheightagl"] or 0.0)
    for p, at in points:
        what = p["obstacletype"]
        at = np.append(at[:2] - corner, at[2] if len(at) > 2 else p["topelevationamsl"])
        if what in SKIPPED or not inside(at):
            if what in SKIPPED and inside(at):
                # Nearly all stand among the houses already, from a better source.
                left[what.lower()] += not built(at[:1], at[1:2])[0]
            continue
        tall = p["maxheightagl"] or at[2] - float(ground(at[:1], at[1:2])[0])
        if p["uuid"] in joined or what in ("TRANSMISSION_LINE", "CABLE_CAR", "CATENARY"):
            if tall > 3:
                stand(at, standing(ROPE.get(what, 2), line[p["uuid"]]), tall, 0.0, _marked(p))
        else:
            stand(at, SOLE.get(what, "mast"), tall, p["radius"] or 0.0, _marked(p))
    for p, s in entries:
        what = p["obstacletype"]
        if s["type"] not in ("LineString", "MultiLineString") or what in SKIPPED:
            continue
        kind = ROPE.get(what, 2)
        for line in [s["coordinates"]] if s["type"] == "LineString" else s["coordinates"]:
            way = np.array(line, float) - [*corner, 0]
            for a, b in zip(way[:-1], way[1:], strict=True):
                if not (inside(a) or inside(b)) or np.hypot(*(b - a)[:2]) < 2:
                    continue
                more = supports(a, b, p["maxheightagl"], ground) if inside(a) and inside(b) else []
                for q in more:
                    stand(q, "support", marked=_marked(p))
                for c, d in zip([a, *more], [*more, b], strict=True):
                    c, d = (c, d) if tuple(c) < tuple(d) else (d, c)
                    if not any(np.abs(np.array(o[:6]) - [*c, *d]).max() < SAME for o in cables):
                        cables.append([*c, *d, sagging(c, d, kind, ground), kind, _marked(p)])
    for one in turbines(store, corner, size, ground):  # instead of what this map has there
        near = lambda m, one=one: np.hypot(m[0] - one[0], m[1] - one[1]) < one[6]
        sole = MASTS.index("mast"), MASTS.index("turbine")
        same = [m for m in masts if near(m) and m[4] in sole and m[3] > 0.5 * one[3]]
        one[7] = max((m[7] for m in same), default=0.0)
        masts[:] = [*(m for m in masts if not any(m is s for s in same)), one]
    _turned(masts, cables)
    for what, n in left.items():
        if n:
            say(f"{n} obstacles of the kind {what} left out: no house stands there")
    return np.array(masts, float).reshape(-1, 8), np.array(cables, float).reshape(-1, 9)


def _turned(masts, cables):
    """Each mast across its cables. Ends of cables get the place of the mast they hang on."""
    for m in masts:
        way = np.zeros(2)
        for c in cables:
            for k in (0, 3):
                if np.hypot(c[k] - m[0], c[k + 1] - m[1]) < SAME:
                    d = np.array([c[3] - c[0], c[4] - c[1]])
                    d /= max(np.hypot(*d), 1e-9)
                    way += d if d @ way >= 0 else -d
        if way.any():
            m[5] = float(np.arctan2(way[0], way[1])) % (2 * np.pi)  # clockwise from north


def heights(cables: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Places on each cable (cable, t, 3); t from 0 to 1. The viewer uses the same curve."""
    a, b, sag = cables[:, None, :3], cables[:, None, 3:6], cables[:, None, 6]
    way = a + (b - a) * t[None, :, None]
    way[..., 2] -= 4 * sag * t * (1 - t)
    return way
