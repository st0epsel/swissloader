"""Doors, storeys, windows, dormers and roofs of houses. Walls and roofs are real; the register of
buildings knows the entrance, the number of storeys and the use of many houses. Where it doesn't,
rules decide, and chance within them. Nothing is set by hand for a single house."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .buildings import Mesh, in_triangles

# Materials; what they look like is up to the viewer.
WALL, WOOD, ROOF, WINDOW, WHITE, SHUTTER, STONE, GRAVEL, GARAGE, DOOR, PANEL = range(11)
PLAIN, WINDOWS, GLASS = range(3)  # fronts
CLAY, OLD, GREY, SLATE, METAL = range(5)  # roofs


# Share of the ground that houses cover within 1 km²: a hamlet at the Bürgenstock (Obbürgen) and
# the middle of Zürich. Between them the density goes from 0 to 1.
VILLAGE, CITY = 0.038, 0.472
POPULATED, CROWDED = 0.15, 0.5  # from here on: skyscrapers, not silos; fronts of glass
ORDINARY = {"Gebaeude Einzelhaus", "Hochhaus", "from the map", ""}  # kinds of houses with rooms
FLAT = np.tan(np.radians(5))
THICK, BRIM = 0.25, 0.3  # [m] roofs; the brim around flat ones
GARAGE_NEAR = 15.0  # [m] from the street

SHED, FARM, WORKS, CHURCH = {1242}, {1271, 1252, 1276, 1277, 1278}, {1251, 1241}, {1272, 1273}
HOMES = {1110, 1121, 1122, 1130}


def density(covered) -> np.ndarray:
    return np.clip((np.asarray(covered) - VILLAGE) / (CITY - VILLAGE), 0, 1)


def storey_height(rng, dense: float, ground: float) -> float:
    """[m] 2.2 to 2.8; on average 2.4 in a village and 2.6 in a city, a little more in large
    houses. ground: its area [m²]."""
    large = np.clip(np.log(max(ground, 1) / 150) / np.log(10), 0, 1)
    mean = 2.4 + 0.2 * np.clip(dense + 0.2 * large, 0, 1)
    while not 2.2 <= (h := rng.normal(mean, 0.09)) <= 2.8:
        pass
    return float(h)


@dataclass
class Face:
    """Walls in one plane. flat: triangles (n, 3, 2) as distance along the wall and height."""

    origin: np.ndarray
    along: np.ndarray
    out: np.ndarray
    tris: np.ndarray
    flat: np.ndarray
    blocked: bool = False

    def at(self, u, z, off=0.0):
        p = self.origin + self.along * u + self.out * off
        return np.array([p[0], p[1], z])

    @property
    def ends(self):
        return self.flat[..., 0].min(), self.flat[..., 0].max()

    def holds(self, u0, u1, z0, z1) -> np.ndarray:
        """Whether rectangles lie on the wall (arrays)."""
        u0, u1, z0, z1 = np.broadcast_arrays(*map(np.atleast_1d, (u0, u1, z0, z1)))
        m = (u0 + u1) / 2
        p = np.stack([np.stack([u, z], -1) for z in (z0, z1) for u in (u0, m, u1)], 1)
        return in_triangles(p.reshape(-1, 2), self.flat).reshape(-1, 6).all(1)


@dataclass
class Around:
    """What a house stands in."""

    ground: object  # height at places x, y
    streets: object = None  # nearest(x, y) -> distance, x, y of a street for cars
    ways: object = None  # the same for any way
    other: object = None  # (x, y, own number) -> height of another house there, or -inf


@dataclass
class Plan:
    faces: list
    level: float
    style: np.ndarray
    storeys: int
    door: tuple | None = None  # face, u
    garage: tuple | None = None
    attic_dark: bool = False
    tower: bool = False
    windows: bool = True
    panels: list = field(default_factory=list)  # solar panels
    panels_from: float = 0.0  # year


def faces_of(walls) -> list[Face]:
    if not len(walls):
        return []
    cross = np.cross(walls[:, 1] - walls[:, 0], walls[:, 2] - walls[:, 0])
    size = np.linalg.norm(cross, axis=1)
    keep = (size > 1e-4) & (np.abs(cross[:, 2]) < 0.2 * size)
    walls, cross = walls[keep], cross[keep]
    if not len(walls):
        return []
    middle = walls.reshape(-1, 3).mean(0) * [1, 1, 0]
    angle = np.arctan2(cross[:, 1], cross[:, 0]) % np.pi
    line = np.stack([np.cos(angle), np.sin(angle), 0 * angle], 1)
    offset = np.einsum("ij,ij->i", walls[:, 0] - middle, line)
    keys = np.round(np.stack([(angle / np.pi * 60) % 60, offset / 0.3], 1)).astype(int)
    _, which = np.unique(keys, axis=0, return_inverse=True)
    out = []
    for k in range(which.max() + 1):
        w, c = walls[which.ravel() == k], cross[which.ravel() == k]
        # The triangles of a wall may turn either way, but their sum points outwards.
        way = c.sum(0) * [1, 1, 0]
        if np.linalg.norm(way) < 1e-6:
            continue
        way = way / np.linalg.norm(way)
        along = np.array([-way[1], way[0], 0.0])
        origin = middle + way * ((w.reshape(-1, 3) - middle) @ way).mean()
        flat = np.stack([(w - origin) @ along, w[..., 2]], -1)
        out.append(Face(origin, along, way, w, flat))
    return out


def _measures(tris) -> tuple[float, float, float]:
    """Length and width of the narrowest rectangle around a house, and the area it covers."""
    p = tris[..., :2].reshape(-1, 2)
    best = min((np.ptp(p @ [[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]], axis=0)
                for a in np.radians(np.arange(0, 90, 7.5))), key=np.prod)  # fmt: skip
    a, b = tris[:, 1, :2] - tris[:, 0, :2], tris[:, 2, :2] - tris[:, 0, :2]
    area = np.abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]).sum() / 2
    return best.max(), best.min(), area


def _place(face: Face, u, wide, high, ground):
    """The nearest place to u on a wall where an opening stands on the ground: u, height."""
    u0, u1 = face.ends
    if u1 - u0 < wide + 0.3:
        return None
    tries = np.linspace(u0 + wide / 2 + 0.12, u1 - wide / 2 - 0.12, max(2, int((u1 - u0) / 0.5)))
    if u is not None:
        tries = np.r_[np.clip(u, tries[0], tries[-1]), tries]
        tries = tries[np.argsort(np.abs(tries - u), kind="stable")]
    else:
        tries = tries[np.argsort(np.abs(tries - (u0 + u1) / 2), kind="stable")]
    p = np.stack([face.at(u, 0, 0.7)[:2] for u in tries])
    side = face.along[:2] * wide / 2
    z = np.max([ground(*(p + s * side).T) for s in (-1, 0, 1)], axis=0) + 0.05
    ok = face.holds(tries - wide / 2, tries + wide / 2, z + 0.1, z + high)
    return (float(tries[ok][0]), float(z[ok][0])) if ok.any() else None


def _towards(faces, nearest, reach):
    """Faces that look at a way, best first: the way is near and in front of the wall."""
    found = []
    if nearest is None:
        return found
    for f in faces:
        u = sum(f.ends) / 2
        x, y = f.at(u, 0)[:2]
        far, a, b = nearest(x, y)
        if far > reach or f.blocked:
            continue
        front = ((a - x) * f.out[0] + (b - y) * f.out[1]) / max(far, 0.1)
        if front > 0.5:
            found.append((far / front, f, (np.array([a, b]) - f.origin[:2]) @ f.along[:2]))
    return [f[1:] for f in sorted(found, key=lambda f: f[0])]


def plan(one: dict, known: dict, dense: float, around: Around, rng, roof_colour) -> Plan:
    """Decides how a house looks. known: what the register says (use, floors, year, doors)."""
    tris, part = one["tris"], one["part"]
    faces = faces_of(tris[part == "wall"])
    roof = tris[part == "roof"]
    top = tris[..., 2].max()
    long, short, area = _measures(roof if len(roof) else tris)
    use, year = known.get("use"), known.get("year")
    for f in faces if around.other else ():
        u0, u1 = f.ends
        us = np.linspace(u0, u1, 5)[1:4]
        z = around.other(*np.stack([f.at(u, 0, 1.0)[:2] for u in us]).T, one.get("id", 0))
        f.blocked = bool((z > np.percentile(f.flat[..., 1], 75) - 1).sum() >= 2)

    # The way in: known entrances, then a garage at the street, then a door towards any way.
    door = garage = level = None
    for x, y in known.get("doors", ()):
        off = [(abs((np.array([x, y]) - f.origin[:2]) @ f.out[:2])
                + max(0, f.ends[0] - u, u - f.ends[1]), i, u)
               for i, f in enumerate(faces)
               for u in [(np.array([x, y]) - f.origin[:2]) @ f.along[:2]]]  # fmt: skip
        for far, i, u in sorted(off)[:3]:
            if far < 6 and (p := _place(faces[i], u, 1.1, 2.15, around.ground)):
                door, level = (faces[i], *p), p[1]
                break
        if door:
            break
    # Among other houses a narrow high one is a house in a row; a silo stands in the country.
    low_ = 25 if dense >= POPULATED else 9
    ordinary = one["kind"] in ORDINARY and use not in CHURCH
    height = top - (level if level is not None else tris[..., 2].min())
    tower = one["kind"] == "Hochhaus" or (height > max(long, short) and height > low_)
    homely = use in HOMES if use else area < 350
    if ordinary and not tower and (use in SHED or door is None or (homely and height < 14)):
        for f, u in _towards(faces, around.streets, GARAGE_NEAR):
            if door and f is door[0]:
                continue
            if area > 14 and (p := _place(f, u, 2.6, 2.2, around.ground)):
                garage = (f, *p)
                level = p[1] if level is None else level
                break
    if door is None and garage is None and one["kind"] in ORDINARY:
        order = _towards(faces, around.ways or around.streets, 80)
        order += [(f, None) for f in sorted(faces, key=lambda f: f.ends[0] - f.ends[1])[:4]]
        for f, u in order:
            if p := _place(f, u, 1.1, 2.15, around.ground):
                door, level = (f, *p), p[1]
                break
    if level is None:
        p = tris[tris[..., 2] < tris[..., 2].min() + 1][:, :2]
        level = float(np.max(around.ground(p[:, 0], p[:, 1]))) if len(p) else tris[..., 2].min()

    # Storeys from the door upwards and downwards.
    storey = storey_height(rng, dense, area)
    height = top - level
    tilt = _tilt(roof)
    slanted = bool(len(roof)) and (tilt > 2 * FLAT)
    low = np.percentile(roof[..., 2].min(1), 20) if len(roof) else top
    full = low - level
    if (n := known.get("floors")) and n >= 1:
        # The register counts storeys, one of them perhaps under the roof.
        fits = [full / n] + ([full / (n - 1)] if slanted and n > 1 else [])
        fits = [h for h in fits if 2.1 < h < 4.6]
        if fits:
            storey = float(min(fits, key=lambda h: abs(h - storey)))
    storeys = max(1, int((full + 0.35) / storey))
    tower = one["kind"] == "Hochhaus" or (height > max(long, short) and height > low_)

    # Fronts.
    barn = use in FARM or (not use and dense < POPULATED and rng.random() < 0.45)
    small = area < 25 or long < 5
    windows = ordinary and use not in SHED and not (small and rng.random() < 0.5)
    front = WINDOWS
    if tower and one["kind"] != "Hochhaus":
        if height > 5 * short and area < 120:
            windows = False  # too thin for rooms: a chimney, a mast
        elif dense < POPULATED and use not in HOMES:
            windows = False  # a silo or another industrial building
    if tower and windows and height > 60 and dense > CROWDED:
        front = GLASS
    wide = rng.uniform(0.95, 1.45)
    gap = rng.uniform(1.0, 2.1) * (1 - 0.25 * dense)
    high, sill = rng.uniform(1.2, 1.45), rng.uniform(0.8, 0.95)
    if barn:
        wide, gap, high, sill = 0.8, rng.uniform(3, 6), 0.8, 1.2
    elif use in WORKS:
        wide, gap = rng.uniform(2, 3.2), rng.uniform(0.8, 2)
    if storey > 3.2:
        high = min(storey - sill - 0.5, 2.2)
    old = year < 1975 if year and year == year else rng.random() < 0.85 - 0.6 * dense
    shut = rng.random() < (0.2 if barn or use in WORKS else 0.75 if homely else 0.5)
    blinds = 0 if not shut else 1 if old and not tower else 2
    chalet = dense < 0.35 and area < 500 and not tower and rng.random() < 0.55 - dense
    base = 0.6 if barn and not tower else storey if chalet else 999.0
    # Plaster: mostly white to cream, some houses ochre, reddish, greenish or grey.
    bright, strong = rng.uniform(0.6, 1.02), rng.beta(1.1, 3.5) * (0.35 if tower else 0.75)
    hue = np.array([[1, 0.62, 0.25], [1, 0.5, 0.35], [0.72, 0.85, 0.55], [0.75, 0.8, 0.85]])
    hue = hue[rng.choice(4, p=(0.6, 0.18, 0.1, 0.12))]
    wall = bright * (1 - 0.25 * strong) * (1 + strong * (hue - 1))
    kind = roof_kind(roof_colour, tilt, area, rng)
    style = np.array([storey, wide + gap, wide, high, sill, blinds, front if windows else PLAIN,
                      base, *wall, rng.random(), *roof_colour, kind], np.float32)  # fmt: skip
    return Plan(faces, level, style, storeys, door, garage, tower=tower, windows=windows)


def _tilt(roof) -> float:
    """Usual slope of a roof (rise per metre), by area."""
    if not len(roof):
        return 0.0
    n = np.cross(roof[:, 1] - roof[:, 0], roof[:, 2] - roof[:, 0])
    seen = np.abs(n[:, 2]).sum()
    return float(np.hypot(n[:, 0], n[:, 1]).sum() / max(seen, 1e-6))


def roof_kind(colour, tilt, area, rng) -> int:
    """Which covering fits the colour in the photo (linear) and the slope. Tiles need about 12°."""
    r, _, b = colour
    if tilt < 0.21 or (area > 900 and tilt < 0.35):
        return METAL
    if (r - b) / max(r, 0.01) > 0.3:
        return CLAY if rng.random() < 0.5 else OLD
    return SLATE if tilt > 0.75 or rng.random() < 0.35 else GREY


def openings(columns: int, storeys: int, lowest: int) -> int:
    """Windows that the viewer paints on a wall, as one number."""
    return min(columns, 511) + 512 * min(storeys, 63) + 32768 * (min(max(lowest, -4), 3) + 4)


def build(mesh: Mesh, one: dict, p: Plan, detailed: bool, ground, other=None):
    """Adds a house. detailed: windows are real shapes; otherwise the viewer paints them."""
    storey, pitch, wide, high, sill, blinds, front = p.style[:7]
    mesh.house += 1
    seed = np.random.default_rng(int(p.style[11] * 2**31))
    roof = one["tris"][one["part"] == "roof"]
    ridge = one["tris"][..., 2].max()
    most = max(p.storeys, int((ridge - p.level - sill - high) / storey) + 1)
    bright = np.zeros(most + 8, bool)  # storeys that have a window
    for f in p.faces:
        u0, u1 = f.ends
        columns = int((u1 - u0 - 0.5) / pitch)
        shift = (u0 + u1 - columns * pitch) / 2
        code = 0
        lowest = int(np.floor((f.flat[..., 1].min() - p.level) / storey))
        if front and columns > 0 and not f.blocked and lowest < most:
            rows = np.arange(max(lowest, -4), most)
            if front == GLASS:
                code = openings(columns, most, lowest)
                bright[:] = True
            else:
                nudge = 0.3 * (pitch - wide) * (seed.random(columns) - 0.5)
                u = shift + (np.arange(columns) + 0.5) * pitch + nudge
                uu, zz = np.meshgrid(u, p.level + rows * storey + sill)
                fits = f.holds((uu - wide / 2 - 0.1).ravel(), (uu + wide / 2 + 0.1).ravel(),
                               (zz - 0.1).ravel(), (zz + high + 0.12).ravel())  # fmt: skip
                fits = fits.reshape(uu.shape)
                whole = fits.mean(1) > 0.99
                if detailed:
                    fits &= seed.random(uu.shape) > 0.07
                    fits &= zz - 0.25 > _ground_at(f, uu, ground)
                    if other is not None:
                        fits &= other(*_outside(f, uu), one.get("id", 0)) < zz + high / 2
                    for q in (p.door, p.garage):
                        if q and q[0] is f:
                            half = (1.1 if q is p.door else 2.6) / 2 + wide / 2 + 0.25
                            fits &= (np.abs(uu - q[1]) > half) | (zz > q[2] + 2.4)
                            fits &= (np.abs(uu - q[1]) > half) | (zz + high < q[2])
                    for k, i in zip(*np.nonzero(fits), strict=True):
                        _window(mesh, f, uu[k, i], zz[k, i], p, seed)
                    bright[rows[fits.any(1)] + 4] = True
                else:
                    rising = rows[whole]
                    if len(rising):  # painted: whole rows; what is left under the gable is a shape
                        code = openings(columns, rising.max() - rising.min() + 1, rising.min())
                        bright[rising + 4] = True
                    for k in np.nonzero(fits.any(1) & ~whole & (rows >= p.storeys - 1))[0]:
                        for i in np.nonzero(fits[k])[0]:
                            _window(mesh, f, uu[k, i], zz[k, i], p, seed, plain=True)
                            bright[rows[k] + 4] = True
        uv = np.stack([f.flat[..., 0] - shift, f.flat[..., 1] - p.level], -1)
        mesh.add(f.tris, uv, WALL, code)
    if p.garage:
        f, u, z = p.garage
        mesh.box(f.at(u, z + 1.08), f.along, f.out, (2.75, 0.1, 2.35), WHITE, sides=True)
        mesh.box(f.at(u, z + 1.05), f.along, f.out, (2.6, 0.16, 2.2), GARAGE, sides=True)
    if p.door:
        f, u, z = p.door
        mesh.box(f.at(u, z + 1.06), f.along, f.out, (1.25, 0.12, 2.3), WHITE, sides=True)
        mesh.box(f.at(u, z + 1.03), f.along, f.out, (1.05, 0.18, 2.15), DOOR, sides=True)
        mesh.box(f.at(u, z - 0.08, 0.5), f.along, f.out, (1.5, 1.0, 0.2), STONE, sides=True)
    if not len(roof):
        return
    # A storey under a slanted roof that got no window gets dormers.
    k = int(np.floor((ridge - p.level - 2.2) / storey))
    taken = np.vstack([g.plane.at(*(g.at + np.array(g.size) / 2).T)[:, :2] for g in p.panels]
                      or [np.zeros((0, 2))])  # fmt: skip
    if front == WINDOWS and k > 0 and _tilt(roof) > 0.35 and not bright[k + 4]:
        p.attic_dark = _dormers(mesh, roof, p.level + k * storey, ridge, seed, taken)
    _roof(mesh, roof, detailed)
    for group in p.panels:
        _panels(mesh, group, p.panels_from, detailed)
    if front == WINDOWS and not p.tower and _tilt(roof) > 2 * FLAT and np.ptp(roof[..., 0]) > 7:
        t = roof[np.argmax(roof[..., 2].max(1))].mean(0)
        size = (0.7, 0.7, 1.6)
        mesh.box(np.array([t[0], t[1], ridge + 0.1]), np.array([1.0, 0, 0]),
                 np.array([0, 1.0, 0]), size, STONE)  # fmt: skip


def pane(wide: float, high: float, rng) -> int:
    """Size of a window in cm, and by chance one of ten looks (curtains, blinds), as one number."""
    return 1_000_000 * int(rng.integers(10)) + 1000 * round(high * 100) + round(wide * 100)


def _outside(f: Face, u, off=0.8):
    return tuple(f.origin[k] + f.along[k] * u + f.out[k] * off for k in (0, 1))


def _ground_at(f: Face, u, ground):
    x, y = _outside(f, u[0], 0.4)
    return np.broadcast_to(ground(x, y), u.shape)


def _window(mesh, f, u, z, p: Plan, rng, plain=False):
    wide, high, blinds = p.style[2], p.style[3], p.style[5]
    size = pane(wide, high, rng)
    if plain:
        q = [
            f.at(u + a * wide / 2, z + b * high, 0.04)
            for a, b in ((-1, 0), (1, 0), (1, 1), (-1, 1))
        ]
        t = [[0, 0], [wide, 0], [wide, high], [0, high]]
        mesh.add(
            [q[m] for m in (0, 1, 2, 0, 2, 3)], [t[m] for m in (0, 1, 2, 0, 2, 3)], WINDOW, size
        )
        return
    middle = f.at(u, z + high / 2)
    mesh.box(middle, f.along, f.out, (wide, 0.1, high), WHITE, sides=True, front=(WINDOW, size))
    mesh.box(f.at(u, z - 0.03, 0.06), f.along, f.out, (wide + 0.2, 0.2, 0.06), STONE, sides=True)
    if blinds == 1:
        for s in (-1, 1):
            at = f.at(u + s * (0.75 * wide + 0.03), z + high / 2, 0.04)
            mesh.box(at, f.along, f.out, (wide / 2, 0.05, high + 0.06), SHUTTER, sides=True)


def _planes(roof):
    """Slanted parts of a roof: triangles, direction down the slope, and its rise per metre."""
    n = np.cross(roof[:, 1] - roof[:, 0], roof[:, 2] - roof[:, 0])
    n *= np.where(n[:, 2:] < 0, -1, 1)
    size = np.linalg.norm(n, axis=1)
    ok = (size > 1e-3) & (n[:, 2] > 0.3 * size)
    m = n[ok] / size[ok, None]
    keys = np.round(
        np.column_stack([m * 12, np.einsum("ij,ij->i", roof[ok, 0] - roof[0, 0], m) * 2])
    )
    _, which = np.unique(keys, axis=0, return_inverse=True)
    for k in range(which.max() + 1 if len(which) else 0):
        t, a = roof[ok][which.ravel() == k], n[ok][which.ravel() == k].sum(0)
        rise = np.hypot(a[0], a[1]) / a[2]
        if 0.3 < rise < 2.2:
            yield t, np.array([a[0], a[1], 0]) / np.hypot(a[0], a[1]), rise


def _dormers(mesh, roof, floor, ridge, rng, taken=()) -> bool:
    wide, any_ = 1.5, False
    head = min(floor + 2.25, ridge - 0.25)  # its roof meets the main roof below the ridge
    for t, down, rise in _planes(roof):
        along = np.array([-down[1], down[0], 0.0])
        o = t[0, 0]
        foot = floor + 0.75
        run = (o[2] - foot) / rise  # from o down the slope to the front of the dormer
        deep = (head - foot) / rise
        s = (t - o) @ along
        length = s.max() - s.min()
        count = int((length - 1.0) / rng.uniform(3.2, 4.6))
        if count < 1 or head - foot < 1.0:
            continue
        for u in s.min() + (np.arange(count) + 0.5) * length / count:
            at = lambda a, r, z: np.array([*(o + along * a + down * r)[:2], z])  # noqa: B023
            seen = [at(u + a * (wide / 2 + 0.3), r, 0)[:2]
                    for a in (-1, 1) for r in (run + 0.3, run - deep - 0.1)]  # fmt: skip
            if not in_triangles(np.array(seen), t[..., :2]).all():
                continue
            middle = at(u, run - deep / 2, 0)[:2]
            if len(taken) and np.hypot(*(taken - middle).T).min() < 1.3 + deep / 2:
                continue  # solar panels are there
            a, b = u - wide / 2, u + wide / 2
            face = [
                at(a, run, foot - 0.1),
                at(b, run, foot - 0.1),
                at(b, run, head),
                at(a, run, head),
            ]
            pick = (0, 1, 2, 0, 2, 3)
            mesh.add([face[m] for m in pick], np.zeros((6, 2)), WOOD)
            w, h = 1.1, head - foot - 0.35
            q = [at(u + i * w / 2, run + 0.03, foot + 0.15 + j * h)
                 for i, j in ((-1, 0), (1, 0), (1, 1), (-1, 1))]  # fmt: skip
            uv = [[0, 0], [w, 0], [w, h], [0, h]]
            size = pane(w, h, rng)
            mesh.add([q[m] for m in pick], [uv[m] for m in pick], WINDOW, size)
            for e in (a, b):
                side = [at(e, run, foot - 0.1), at(e, run, head), at(e, run - deep, head)]
                mesh.add(side, [[0, 0], [0, head - foot], [deep, head - foot]], WOOD)
            lift = 0.12
            top = np.array([[at(a - 0.2, run + 0.3, head), at(b + 0.2, run + 0.3, head),
                             at(b + 0.2, run - deep - 0.25, head + lift)],
                            [at(a - 0.2, run + 0.3, head),
                             at(b + 0.2, run - deep - 0.25, head + lift),
                             at(a - 0.2, run - deep - 0.25, head + lift)]])  # fmt: skip
            _roof(mesh, top, True, thick=0.12)
            any_ = True
    return any_


def _panels(mesh, group, year, detailed):
    """Solar panels: each row in one piece, lying on the roof, tilted to the south on flat ones.
    The viewer draws panels from u and v, counted in panels."""
    p, (w, h) = group.plane, group.size
    kind = int(year < 2014) + 2 * int(w > h)  # once blue with bright lines; 2: lying
    up, back = np.array([0, 0, 1.0]), p.fall
    for v in np.unique(group.at[:, 1].round(3)):
        row = np.sort(group.at[np.abs(group.at[:, 1] - v) < 0.01, 0])
        for run in np.split(row, np.flatnonzero(np.diff(row) > w + 0.05) + 1):
            a, b = run[0] + 0.01, run[-1] + w - 0.01
            q = p.at(np.array([a, b, b, a]), np.array([v, v, v + h - 0.02, v + h - 0.02]))
            q = q + up * 0.17  # on top of the covering
            if group.tilted:
                north = [2, 3] if back[1] > 0 else [0, 1]
                q[north] += up * 0.18 * h
            t = np.array([[0, 0], [len(run), 0], [len(run), 1], [0, 1]], float)
            pick = [0, 1, 2, 0, 2, 3]
            mesh.add(q[pick], t[pick], PANEL, kind)
            if detailed or group.tilted:
                for i in range(4):  # edges; u and v of 0 are the frame
                    c, d = q[i], q[(i + 1) % 4]
                    deep = [up * (x[2] - q[:, 2].min() + 0.05 if group.tilted else 0.06)
                            for x in (c, d)]  # fmt: skip
                    mesh.add([c, d, d - deep[1], c, d - deep[1], c - deep[0]],
                             np.zeros((6, 2)), PANEL, kind)  # fmt: skip


def _roof(mesh, roof, detailed, thick=THICK):
    """The covering, and a thickness: edges all around, seen from near also a lower side. Flat
    parts get gravel and a brim."""
    m = np.cross(roof[:, 1] - roof[:, 0], roof[:, 2] - roof[:, 0])
    size = np.linalg.norm(m, axis=1, keepdims=True)
    roof, m = roof[size[:, 0] > 1e-6], (m / np.maximum(size, 1e-9))[size[:, 0] > 1e-6]
    if not len(roof):
        return
    m = m * np.where(m[:, 2:] < 0, -1, 1)
    down = np.stack([m[:, 0], m[:, 1], 0 * m[:, 0]], 1)
    lean = np.linalg.norm(down, axis=1, keepdims=True)
    flat = lean[:, 0] < FLAT * np.abs(m[:, 2])
    down = np.where(lean > 0.02, down / np.maximum(lean, 1e-9), [1.0, 0, 0])
    across = np.stack([-down[:, 1], down[:, 0], 0 * down[:, 0]], 1)
    fall = np.cross(across, m)
    # Measured from the lowest point, so that the rows of tiles start at the eaves.
    rel = roof - roof.reshape(-1, 3)[roof[..., 2].argmin()]
    uv = np.stack([np.einsum("ijk,ik->ij", rel, across), np.einsum("ijk,ik->ij", rel, fall)], -1)
    top = roof + [0, 0, 0.06]
    for part, mat in ((~flat, ROOF), (flat, GRAVEL)):
        if part.any():
            mesh.add(top[part], uv[part], mat)
    if detailed:
        mesh.add(top[~flat] - [0, 0, thick], uv[~flat], WOOD)
    edges: dict = {}
    for i, t in enumerate(np.round(top, 2)):
        for k in range(3):
            a, b = tuple(t[k]), tuple(t[(k + 1) % 3])
            edges.setdefault((min(a, b), max(a, b)), []).append((i, k))
    border = [(i, k) for v in edges.values() if len(v) == 1 for i, k in v]
    if not border:
        return
    i, k = np.array(border).T
    a, b, c = top[i, k], top[i, (k + 1) % 3], top[i, (k + 2) % 3]
    run = b - a
    length = np.linalg.norm(run, axis=1)
    inward = np.stack([-run[:, 1], run[:, 0], 0 * run[:, 0]], 1)
    inward /= np.maximum(np.linalg.norm(inward, axis=1, keepdims=True), 1e-9)
    inward *= np.where(np.einsum("ij,ij->i", c - a, inward) < 0, -1, 1)[:, None]
    # Corners of one part on an edge of another make borders that aren't there.
    test = (a + b) / 2 - 0.15 * inward
    real = (length > 0.1) & (np.hypot(run[:, 0], run[:, 1]) > 0.05)
    near = np.zeros(len(a), bool)
    for s in range(0, len(a), 400):
        near[s : s + 400] = _covered(test[s : s + 400], roof, m)
    real &= ~near
    a, b, inward, length, edge_flat = a[real], b[real], inward[real], length[real], flat[i][real]
    z = np.array([0, 0, 1.0])

    def strip(p, q, r, s, wide, mat):
        n = len(p)
        if n:
            t = np.stack([p, q, r, p, r, s], 1).reshape(-1, 3, 3)
            o, w = np.zeros(n), np.broadcast_to(wide, n)
            mesh.add(t, np.stack([o, o, length_, o, length_, w, o, o, length_, w, o, w], 1), mat)

    for part, up in ((~edge_flat, 0.0), (edge_flat, BRIM)):
        p, q, v, length_ = a[part], b[part], inward[part], length[part]
        mat = STONE if up else WOOD
        strip(p - z * thick, q - z * thick, q + z * up, p + z * up, thick + up, mat)
        if up:  # from far away nobody sees its inner side
            strip(p + z * up, q + z * up, q + z * up + v * 0.22, p + z * up + v * 0.22, 0.22, mat)
            if not detailed:
                continue
            strip(p + v * 0.22, q + v * 0.22, q + z * up + v * 0.22, p + z * up + v * 0.22, up, mat)


def _covered(p, roof, normal) -> np.ndarray:
    """Whether there is roof at about this height."""
    a, b, c = roof[:, 0, :2], roof[:, 1, :2], roof[:, 2, :2]
    side = lambda u, v: ((v[:, 0] - u[:, 0]) * (p[:, None, 1] - u[:, 1])
                         - (v[:, 1] - u[:, 1]) * (p[:, None, 0] - u[:, 0]))  # fmt: skip
    s = np.stack([side(a, b), side(b, c), side(c, a)])
    inside = (s >= 0).all(0) | (s <= 0).all(0)
    slant = normal[:, :2] / np.maximum(normal[:, 2:], 0.05)
    z = roof[:, 0, 2] - ((p[:, None, :2] - a) * slant).sum(-1)
    return (inside & (np.abs(z - p[:, None, 2]) < 0.6)).any(1)
