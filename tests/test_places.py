import io
import urllib.error

import numpy as np
import pytest

from maploader import places, swisstopo


def test_list_of_places():
    all_ = places.load()
    assert len({p["name"] for p in all_}) == len(all_) >= 10
    for p in all_:
        east, north = p["at"]
        assert 2_485_000 < east < 2_834_000 and 1_075_000 < north < 1_296_000
        assert p["kind"] and p["title"]


class Refusing:
    """A store in which some tiles don't exist."""

    def __init__(self, good, code=403):
        self.good, self.code = good, code

    def get(self, url):
        if url in self.good:
            return b"none"
        raise urllib.error.HTTPError(url, self.code, "Forbidden", None, io.BytesIO())


def test_missing_tiles_with_trees(monkeypatch):
    tiles = [("a", np.eye(4)), ("b", np.eye(4))]
    monkeypatch.setattr(swisstopo, "_tree_tiles", lambda *a: tiles)
    where = (2_761_000, 1_134_000, 1000)
    assert swisstopo.trees(Refusing({"a"}), *where).shape == (0, 5)
    with pytest.raises(ValueError, match="none of the 2"):
        swisstopo.trees(Refusing(set()), *where)
    with pytest.raises(urllib.error.HTTPError):
        swisstopo.trees(Refusing({"a"}, 500), *where)
