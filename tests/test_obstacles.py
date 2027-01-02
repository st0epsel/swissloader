"""Masts and cables from the federal map of obstacles."""

import numpy as np
import pytest

from maploader import obstacles

FLAT = lambda x, y: np.zeros(np.shape(x))


class Answers:
    def __init__(self, *entries):
        self.results = [
            {"id": k, "properties": {"maxheightagl": None, "radius": None, "marking": "NONE",
                                     "uuid": "a", **p},
             "geometry": {"type": "Point" if np.ndim(c) == 1 else "LineString", "coordinates": c}}
            for k, (p, c) in enumerate(entries)]  # fmt: skip

    def json(self, url):
        wind = obstacles.TURBINES in url
        own = lambda p: "fac_name" in p if wind else "obstacletype" in p
        return {"results": [r for r in self.results if own(r["properties"])]}


def _find(*entries, ground=FLAT, built=True, say=print):
    store = Answers(*entries)
    return obstacles.find(
        store, np.zeros(2), 500.0, ground, lambda x, y: np.full(len(x), built), say
    )


LINE = {"obstacletype": "TRANSMISSION_LINE"}


def test_a_line_hangs_from_mast_to_mast():
    a, b = [100, 100, 12], [200, 100, 12]
    masts, cables = _find((LINE, [a, b]), (LINE, a), (LINE, b))
    assert len(masts) == 2 and len(cables) == 1
    assert masts[:, 3].tolist() == [12, 12] and set(masts[:, 4]) == {0}  # wood
    assert masts[0, 5] == pytest.approx(np.pi / 2)  # the line goes east
    way = obstacles.heights(cables, np.array([0, 0.5, 1]))[0]
    assert way[0].tolist() == a and way[2].tolist() == b
    assert way[1, 2] == pytest.approx(12 - 100**2 / 8 / 1300)


def test_high_lines_stand_on_steel_as_a_whole():
    at = lambda *high: [
        (LINE | {"maxheightagl": h}, [100 + 50 * k, 9, h]) for k, h in enumerate(high)
    ]
    kinds = lambda *high: {obstacles.MASTS[int(k)] for k in _find(*at(*high))[0][:, 4]}
    assert kinds(40, 45, 18) == {"pylon"} and kinds(16, 27, 18) == {"pole"}


def test_the_same_span_twice_counts_once():
    a, b = [100, 100, 12], [200, 100, 12]
    assert len(_find((LINE, [a, b]), (LINE, [b, a]))[1]) == 1


def test_no_cable_hangs_into_the_ground():
    _, cables = _find((LINE, [[10, 10, 9], [490, 10, 9]]))
    assert obstacles.heights(cables, np.linspace(0, 1, 50))[..., 2].min() > 1


def test_missing_supports_of_a_cableway_over_a_hill():
    hill = lambda x, y: 40 * np.exp(-(((np.asarray(x) - 250) / 60) ** 2))
    way = {"obstacletype": "CABLE_CAR", "maxheightagl": 15}
    masts, cables = _find((way, [[50, 50, 10], [450, 50, 10]]), ground=hill)
    assert len(masts) >= 1 and len(cables) == len(masts) + 1
    at = obstacles.heights(cables, np.linspace(0, 1, 50))
    assert (at[..., 2] - hill(at[..., 0], at[..., 1])).min() > 0


def test_cranes_reach_out_and_buildings_are_left_to_the_houses():
    told = []
    masts, _ = _find(
        ({"obstacletype": "CRANE", "radius": 50, "marking": "ORANGE_MARKS"}, [99, 99, 60]),
        ({"obstacletype": "BUILDING"}, [200, 99, 60]),
        built=False, say=told.append,
    )  # fmt: skip
    assert len(masts) == 1 and masts[0, 6] == 50 and masts[0, 7] == 1
    assert "1 obstacles of the kind building" in told[0]


TURBINE = {"fac_name": "a farm", "tur_hubheight": "98", "tur_diameter": "92"}


def test_a_wind_turbine_has_its_hub_and_rotor_and_stands_once():
    masts, _ = _find((TURBINE, [100, 100, 0]), ({"obstacletype": "WINDTURBINE"}, [102, 99, 140]),
                     ({"fac_name": "the whole farm"}, [130, 100, 0]),
                     ground=lambda x, y: np.full(np.shape(x), 7.0))  # fmt: skip
    (one,) = [m for m in masts if m[4] == obstacles.MASTS.index("turbine")]
    assert one[2] == 7 and one[3] == 98 + 46 and one[6] == 46
