"""The register of buildings: its answers, page by page."""

import urllib.parse

import numpy as np

from maploader import atlas, register


def house(egid, **more):
    p = {"egid": egid, "edid": 0, "gstat": register.STANDS, "gkode": 10.0, "gkodn": 20.0,
         "dkode": 14.0, "dkodn": 20.0, "gastw": 3, "gklas": 1122, "gbauj": 1990}  # fmt: skip
    return {"id": egid, "attributes": p | more}


class Answers:
    def __init__(self, houses):
        self.houses, self.asked = houses, []

    def json(self, url):
        q = dict(urllib.parse.parse_qsl(urllib.parse.urlsplit(url).query))
        a = int(q["offset"])
        self.asked.append(a)
        return {"results": self.houses[a : a + int(q["limit"])]}


def row(**more):
    got = register.entries(Answers([house(1, **more)]), 0, 0, atlas.BLOCK)
    return dict(zip(register.FIELDS, got[0], strict=True)) if len(got) else None


def test_what_is_known():
    assert list(row().values()) == [10, 20, 14, 20, 3, 1122, 1990, 1]


def test_what_is_not_known():
    assert np.isnan(row(gastw=None)["floors"])
    assert np.isnan(row(dkode=10.0)["door_east"])  # only the middle of the house
    assert row(gbauj=None, gbaup=8011)["year"] == 1900
    assert row(gstat=1007) is None  # torn down


def test_all_pages_are_read():
    store = Answers([house(i) for i in range(atlas.MOST + 5)])
    assert len(register.entries(store, 0, 0, atlas.BLOCK)) == atlas.MOST + 5
    assert store.asked == [0, atlas.MOST]
