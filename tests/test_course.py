"""The courses and how hard they are; what needs a landscape is skipped without it."""

import numpy as np
import pytest

from maploader import course
from maploader.cli import COURSES, HOME

NAMES = sorted(p.stem for p in COURSES.glob("*.json"))


@pytest.mark.parametrize("name", NAMES)
def test_line_goes_straight_through_every_gate(name):
    gates = course.load(COURSES / f"{name}.json")["gates"]
    way = course.line(gates)
    assert np.allclose(way[0], way[-1])
    for g in gates:
        i = np.linalg.norm(way[:-1] - g["at"], axis=1).argmin()
        assert np.allclose(way[i], g["at"])
        d = way[i + 1] - way[i - 1 if i else -2]
        off = np.degrees(np.arctan2(d[1], d[0])) - g["heading"]
        assert abs((off + 180) % 360 - 180) < 1
        climb = np.degrees(np.arctan2(d[2], np.hypot(d[0], d[1])))
        assert abs(climb - g.get("tilt", 0)) < 1


@pytest.mark.parametrize("name, harder", [("meadow", []), ("creux-du-van", ["it falls by"])])
def test_about_as_hard_as_the_coast(name, harder):
    """Creux du Van drops into the bowl more steeply, on purpose; nothing else is harder."""
    c = course.load(COURSES / f"{name}.json")
    folder = HOME / "landscapes" / c["landscape"]
    if not folder.exists():
        pytest.skip(f"no landscape {folder.name}")
    m = course.measure(c, course.Solid(folder))
    bad = course.problems(c, m)
    assert len(bad) == len(harder) and all(
        b.startswith(h) for b, h in zip(bad, harder, strict=False)
    ), bad
    assert m["fall"] < 20
