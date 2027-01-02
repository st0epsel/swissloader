"""Courses: map files of AircraftSim that lie in a landscape, and how hard they are.

The limits are those of the simulator's canyon, coast and valley (`test_as_hard_as_the_canyon`
in its tests), so a course that keeps them is about as hard as the coast. See docs/format.md.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

from .format import CORNERS, FORMAT, TREES

GATE = (9.0, 6.0)  # [m] opening: width, height
RADIUS, CLIMB = 109.0, 9.0  # [m], [degrees] tightest bend, steepest climb
LENGTH = (3000.0, 3300.0)  # [m] of one lap
LOW = 8.5  # [m] the line is never lower above the ground
ROOM, TIGHT, SINGLE = 18.0, 5.5, 8  # [m] free beside the line; single trees up to here; how many
NEEDED = {"format", "title", "landscape", "laps", "gate_size", "gates"}


def load(path: Path) -> dict:
    course = json.loads(path.read_text(encoding="utf-8"))
    if course.get("format") != 1 or NEEDED - course.keys():
        raise ValueError(f"{path} isn't a map with a landscape")
    if len(course["gates"]) < 3 or course["laps"] < 1:
        raise ValueError(f"{path}: only loops of at least three gates")
    return course


def way(gate: dict) -> np.ndarray:
    """The direction in which a gate is flown through: north, east, up."""
    turn, rise = math.radians(gate["heading"]), math.radians(gate.get("tilt", 0.0))
    flat = math.cos(rise)
    return np.array([flat * math.cos(turn), flat * math.sin(turn), math.sin(rise)])


def line(gates: list[dict], step=1.0, closed=True) -> np.ndarray:
    """North, east, up about every ``step`` metres on the course, closed: back to its first gate.
    The same curve as ``course_line`` in the simulator's sim/race.py."""
    pieces = [] if len(gates) > 1 else [np.array([gates[0]["at"]], float)]
    for a, b in zip(gates, [*gates[1:], gates[0]], strict=True):
        if a is b or (b is gates[0] and not closed):
            continue
        p0, p1 = np.array(a["at"], float), np.array(b["at"], float)
        d0, d1 = way(a), way(b)
        chord = p1 - p0
        c = np.linalg.norm(chord)
        half = float(np.mean(np.arccos(np.clip([d0 @ chord / c, d1 @ chord / c], -1, 1))))
        size = c / math.cos(min(half, 1.4) / 2) ** 2
        s = np.linspace(0, 1, max(8, math.ceil(size / step)) + 1)[:, None]
        h00, h10 = 2 * s**3 - 3 * s**2 + 1, s**3 - 2 * s**2 + s
        h01, h11 = 1 - h00, s**3 - s**2
        q = h00 * p0 + h10 * size * d0 + h01 * p1 + h11 * size * d1
        pieces.append(q if not pieces else q[1:])
    return np.concatenate(pieces)


def curvature(way: np.ndarray) -> np.ndarray:
    """Of the ground track [1/m]."""
    d1 = np.gradient(way[:, :2], axis=0)
    d2 = np.gradient(d1, axis=0)
    speed = np.maximum(np.linalg.norm(d1, axis=1), 1e-9)
    return (d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]) / speed**3


class Solid:
    """What can be hit in a landscape: ground, trees with their crowns, houses."""

    def __init__(self, folder: Path):
        info = json.loads((folder / "landscape.json").read_text(encoding="utf-8"))
        if info["format"] != FORMAT:
            raise ValueError(f"{folder.name} has the format {info['format']}, needed is {FORMAT}")
        read = lambda name, n: np.fromfile(folder / name, "<f4").reshape(-1, n)
        self.half, area, tiles = info["size"] / 2, info["area"], info["tiles"]
        self.step, self.side = area["step"], tiles["size"]
        self.area = read(area["heights"], round(info["size"] / self.step) + 1)
        n = round(self.side / tiles["step"]) + 1
        self.tiles = [(t["at"], read(t["heights"], n)) for t in tiles["list"]]
        self.fine = tiles["step"]
        t = read(info["tables"]["trees"]["file"], len(TREES))
        self.trees, self.top, self.crown = t[:, [1, 0]], t[:, 2] + t[:, 3], t[:, 8]
        self.near = cKDTree(self.trees)
        corners = [read(m["file"], len(CORNERS))[:, [1, 0, 2]] for m in info["meshes"].values()]
        self.houses = _filled(np.concatenate(corners).reshape(-1, 3, 3))
        self.near_house = cKDTree(self.houses[:, :2]) if len(self.houses) else None

    def ground(self, north, east) -> np.ndarray:
        x, y = np.asarray(east) + self.half, np.asarray(north) + self.half
        z = ndimage.map_coordinates(self.area, [y / self.step, x / self.step], order=1,
                                    mode="nearest")  # fmt: skip
        for (i, j), h in self.tiles:
            a, b = x - i * self.side, y - j * self.side
            on = (a >= 0) & (b >= 0) & (a < self.side) & (b < self.side)
            z[on] = ndimage.map_coordinates(h, [b[on] / self.fine, a[on] / self.fine], order=1)
        return z

    def trees_near(self, way, room: float) -> dict[int, float]:
        """Trees that reach up to the line and come nearer than ``room``: number -> distance."""
        out = {}
        for p, found in zip(way, self.near.query_ball_point(way[:, :2], room + 15), strict=True):
            i = np.array([k for k in found if self.top[k] > p[2]], int)
            d = np.hypot(*(self.trees[i] - p[:2]).T) - self.crown[i]
            for k, v in zip(i[d < room], d[d < room], strict=True):
                out[int(k)] = min(out.get(int(k), room), float(v))
        return out

    def houses_near(self, way, room: float) -> float:
        """Smallest distance of a house that reaches up to the line; ``room`` if none does."""
        if self.near_house is None:
            return room
        least = room
        for p, found in zip(way, self.near_house.query_ball_point(way[:, :2], room), strict=True):
            q = self.houses[found]
            q = q[q[:, 2] > p[2]] if len(q) else q
            if len(q):
                least = min(least, float(np.hypot(*(q[:, :2] - p[:2]).T).min()))
        return least


def _filled(triangles, most=2.0) -> np.ndarray:
    """Points on triangles, at most about ``most`` metres apart."""
    out = [triangles.reshape(-1, 3)]
    a, b, c = triangles[:, 0], triangles[:, 1], triangles[:, 2]
    long = np.max([np.linalg.norm(q, axis=1) for q in (b - a, c - a, c - b)], axis=0)
    for n in range(2, 41):
        on = np.ceil(long / most).clip(1, 40) == n
        for i in range(n + 1) if on.any() else ():
            for j in range(n + 1 - i):
                out.append(a[on] + (b - a)[on] * i / n + (c - a)[on] * j / n)
    return np.concatenate(out)


def measure(course: dict, solid: Solid) -> dict:
    way = line(course["gates"])
    d = np.diff(way, axis=0)
    slope = np.degrees(np.arctan2(d[:, 2], np.hypot(d[:, 0], d[:, 1])))
    level = way[::2]
    ring = np.arange(0, 2 * np.pi, np.pi / 12)
    free = [level[:, 2] - solid.ground(level[:, 0] + ROOM * math.cos(a),
                                       level[:, 1] + ROOM * math.sin(a)) for a in ring]  # fmt: skip
    above = way[:, 2] - solid.ground(way[:, 0], way[:, 1])
    trees = solid.trees_near(level, ROOM)
    return {
        "gates": len(course["gates"]),
        "laps": course["laps"],
        "length": float(np.linalg.norm(d, axis=1).sum()),
        "radius": float(1 / np.abs(curvature(way))[3:-3].max()),
        "climb": float(slope.max()),
        "fall": float(-slope.min()),
        "above": (float(above.min()), float(np.median(above)), float(above.max())),
        "beside": float(np.min(free)),
        "trees": len(trees),
        "tree": min(trees.values(), default=ROOM),
        "house": solid.houses_near(level, ROOM),
        "edge": float(solid.half - np.abs(way[:, :2]).max()),
    }


def problems(course: dict, m: dict) -> list[str]:
    """Where a course is harder or easier than the coast; empty if nowhere."""
    sizes = {tuple(g.get("size", course["gate_size"])) for g in course["gates"]}
    tests = [
        (sizes == {GATE}, f"gates have to be {GATE[0]:g} x {GATE[1]:g} m"),
        (LENGTH[0] < m["length"] < LENGTH[1], f"a lap is {m['length']:.0f} m long"),
        (m["radius"] > RADIUS, f"a bend has only {m['radius']:.0f} m radius"),
        (m["climb"] < CLIMB, f"it climbs by {m['climb']:.1f} degrees"),
        (m["fall"] < CLIMB, f"it falls by {m['fall']:.1f} degrees"),
        (m["above"][0] > LOW, f"only {m['above'][0]:.1f} m above the ground"),
        (m["beside"] > 0, f"the ground {ROOM:g} m beside the line is higher than the line"),
        (m["tree"] >= TIGHT, f"a tree is {m['tree']:.1f} m from the line"),
        (m["trees"] <= SINGLE, f"{m['trees']} trees are nearer than {ROOM:g} m"),
        (m["house"] >= ROOM, f"a house is {m['house']:.1f} m from the line"),
        (m["edge"] > 100, "it comes too near to the edge of the landscape"),
    ]
    return [text for good, text in tests if not good]


def told(m: dict) -> str:
    low, usual, high = m["above"]
    return (
        f"{m['laps']} laps of {m['length']:.0f} m, {m['gates']} gates\n"
        f"tightest bend {m['radius']:.0f} m, climbs up to {m['climb']:.1f} "
        f"and falls up to {m['fall']:.1f} degrees\n"
        f"{low:.0f} to {high:.0f} m above the ground, half of it below {usual:.0f} m\n"
        f"{m['trees']} trees nearer than {ROOM:g} m, the nearest {m['tree']:.1f} m from the line"
    )
