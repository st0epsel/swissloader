"""Doors, storeys, windows and roofs: the rules, on simple houses."""

import numpy as np
import pytest

from maploader import homes, streets
from maploader.buildings import Mesh


def box(wide, deep, eaves, ridge=None, kind="Gebaeude Einzelhaus"):
    """A house at the origin; with a ridge it has a gable roof."""
    c = [(0, 0), (wide, 0), (wide, deep), (0, deep)]
    walls, roof = [], []
    for (x0, y0), (x1, y1) in zip(c, c[1:] + c[:1], strict=True):
        a, b, d, e = (x0, y0, -1), (x1, y1, -1), (x1, y1, eaves), (x0, y0, eaves)
        walls += [[a, b, d], [a, d, e]]
    if ridge is None:
        a, b, d, e = ((x, y, eaves) for x, y in c)
        roof += [[a, b, d], [a, d, e]]
    else:
        m = deep / 2
        walls += [[(wide, 0, eaves), (wide, deep, eaves), (wide, m, ridge)],
                  [(0, deep, eaves), (0, 0, eaves), (0, m, ridge)]]  # fmt: skip
        for y in (0, deep):
            a, b, d, e = (0, y, eaves), (wide, y, eaves), (wide, m, ridge), (0, m, ridge)
            roof += [[a, b, d], [a, d, e]]
    return {"kind": kind, "id": 1, "tris": np.array(walls + roof, float),
            "part": np.array(["wall"] * len(walls) + ["roof"] * len(roof))}  # fmt: skip


def around(street_y=-8.0):
    def nearest(x, y):
        return abs(y - street_y), x, street_y

    return homes.Around(lambda x, y: np.zeros(np.shape(x)), nearest, nearest)


def made(one, known=None, dense=0.0, seed=1, detailed=True, place=None):
    place = place or around()
    p = homes.plan(one, known or {}, dense, place, np.random.default_rng(seed), [0.3, 0.12, 0.06])
    mesh = Mesh()
    homes.build(mesh, one, p, detailed, place.ground)
    return p, mesh.rows([0, 0, 0])


def corners(rows, material):
    return rows[rows[:, 5] == material]


@pytest.mark.parametrize("dense, mean", [(0.0, 2.4), (1.0, 2.6)])
def test_storeys_are_as_high_as_agreed(dense, mean):
    rng = np.random.default_rng(1)
    h = np.array([homes.storey_height(rng, dense, 100) for _ in range(2000)])
    assert h.min() >= 2.2 and h.max() <= 2.8
    assert abs(h.mean() - mean) < 0.02


def test_a_garage_looks_at_the_street():
    p, _ = made(box(10, 9, 5.5, 8))
    assert p.garage and p.garage[0].out[1] < -0.9
    p, _ = made(box(10, 9, 5.5, 8), place=around(-40))  # too far for a garage
    assert p.garage is None and p.door[0].out[1] < -0.9


def test_the_register_comes_first():
    one = box(12, 9, 9)
    p, _ = made(one, {"doors": [(12.2, 5.0)], "floors": 3, "use": 1122, "year": 1990})
    assert p.door[0].out[0] > 0.9 and abs(p.door[0].at(p.door[1], 0)[1] - 5) < 0.5
    assert p.storeys == 3


@pytest.mark.parametrize("seed", range(6))
def test_windows_lie_on_walls(seed):
    _, rows = made(box(14, 9, 5.8, 9.5), seed=seed, dense=0.2)
    w = corners(rows, homes.WINDOW)
    assert len(w)
    assert w[:, 0].min() > -1.5 and w[:, 0].max() < 15.5
    assert w[:, 2].min() > 0 and w[:, 2].max() < 9.5


def test_dark_storeys_under_a_roof_get_dormers():
    one = box(16, 10, 5.2, 9.8)
    one["tris"][8:10, :, 2] = np.minimum(one["tris"][8:10, :, 2], 5.2)  # no gable to put windows
    p, _ = made(one, dense=0.3)
    assert p.attic_dark


def test_flat_roofs_get_gravel_and_a_brim():
    _, rows = made(box(12, 10, 6))
    assert len(corners(rows, homes.GRAVEL)) and not len(corners(rows, homes.ROOF))
    assert corners(rows, homes.STONE)[:, 2].max() == pytest.approx(6 + 0.06 + homes.BRIM)


def test_slanted_roofs_have_a_thickness():
    _, rows = made(box(12, 10, 6, 9))
    top, wood = corners(rows, homes.ROOF), corners(rows, homes.WOOD)
    assert top[:, 2].min() - wood[:, 2].min() == pytest.approx(homes.THICK)


def test_towers():
    front = lambda p: p.style[6]
    silo, _ = made(box(6, 6, 20), dense=0.0)
    assert front(silo) == homes.PLAIN and (silo.door or silo.garage)
    high, _ = made(box(20, 20, 40), dense=0.3)
    assert front(high) == homes.WINDOWS
    assert front(made(box(30, 30, 80), dense=0.7)[0]) == homes.GLASS
    assert front(made(box(30, 30, 80), dense=0.3)[0]) == homes.WINDOWS


def test_the_same_seed_gives_the_same_house():
    one = box(12, 9, 6, 9)
    assert (made(one, seed=4)[1] == made(one, seed=4)[1]).all()


def street(**more):
    line = np.array([[10.0, 50.0], [90.0, 50.0]])
    p = {"class": "minor", "surface": "paved", **more}
    return streets.Streets([("transportation", 2, p, [line])], 100.0)


def test_the_photo_tells_the_width_of_a_street():
    s = street()

    def look(x, y):
        on = np.abs(y - 50.5) < 2.5  # 5 m wide, drawn half a metre beside its place
        return np.where(on[..., None], 130.0, [60.0, 110, 50])

    assert s.measure(look, 0.25, lambda x, y: np.zeros(np.shape(x), bool)) == 1
    assert abs(s.lines[0]["wide"][0] - 5) < 0.6
    assert abs(s.lines[0]["at"][:, 1].mean() - 50.5) < 0.3
    _, inside = s.picture()
    assert inside[int(50.5 / streets.CELL), 60] > 2 and inside[20, 60] < 0


def test_streets_are_level_across():
    s = street()
    s.measure(lambda x, y: np.full((*x.shape, 3), 9.0), 0.25, lambda x, y: np.zeros(len(x), bool))
    y, x = np.mgrid[0:201, 0:201] * 0.5
    z = 0.05 * x + 0.15 * y
    _, inside = s.picture()
    i = np.minimum((np.arange(201) * 0.5 / streets.CELL).astype(int), len(inside) - 1)
    new = s.levelled(z, inside[np.ix_(i, i)], np.zeros(2), 0.5)
    assert np.ptp(new[98:103, 100]) < 0.05 < np.ptp(z[98:103, 100])
    assert (new[:80] == z[:80]).all()
