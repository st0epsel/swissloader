"""Trees leave room for traffic."""

import numpy as np

from maploader import clearance
from maploader.streets import Streets


def _street(kind="minor"):
    line = [np.array([[0.0, 100], [200, 100]])]
    return Streets([("transportation", 2, {"class": kind}, line)], 200)  # 3.6 m wide


def _clear(trees, streets=None, ground=lambda x, y: 0 * x, upright=True):
    """trees: distance of the axis from the middle of the street, height, shape, height of foot."""
    off, tall, shape, up = np.array(trees, float).T
    xy = np.column_stack([np.full(len(off), 100.0), 100 + off])
    ones = np.ones(len(off))
    return clearance.clear(streets or _street(), ground, xy, up, tall, ones, 0.015 * tall,
                           shape.astype(int), ones > (0 if upright else 1))  # fmt: skip


def test_conifers_get_lower_and_others_begin_higher():
    fir, tall, low = clearance.FIR, clearance.TALL, clearance.LOW
    stay, slim, short, raised = _clear([(5, 20, fir, 0), (2.6, 22, fir, 0), (12, 22, fir, 0)])
    assert stay.tolist() == [True, False, True] and (raised == 0).all() and (slim[stay] == 1).all()
    assert 0.5 < short[0] < 0.9 and short[2] == 1
    # A tall broadleaf tree begins high enough by itself; a small one on the edge has no room.
    stay, slim, short, raised = _clear([(5, 24, tall, 0), (4, 42, tall, 0), (2.6, 7, low, 0)])
    assert stay.tolist() == [True, True, False] and (short == 1).all()
    assert 0 < raised[0] < 6 and raised[1] == 0


def test_nothing_is_left_in_the_space():
    rng = np.random.default_rng(1)
    n = 400
    trees = np.column_stack([rng.uniform(2, 12, n), rng.uniform(4, 35, n), rng.integers(0, 4, n),
                             rng.uniform(-8, 8, n)])  # fmt: skip
    stay, slim, short, raised = _clear(trees)
    for (off, tall, shape, up), w, k, r in zip(*(v[stay] for v in (trees, slim, short, raised)),
                                               strict=True):  # fmt: skip
        high = up + r + (1 - r / tall) * clearance.GRID * tall * k
        reach = clearance.REACH[int(shape)] * tall * k * w
        assert (reach[(high > 0) & (high < clearance.HIGH)] <= off - 1.8 - 0.29).all()
    assert 0.3 < stay.mean() < 1


def test_which_ways_and_trees_count():
    fir, tall = clearance.FIR, clearance.TALL
    assert _clear([(3.0, 15, fir, 0)], _street("path"))[2][0] < 1  # footpaths count as well
    assert _clear([(5.0, 24, tall, 0)], upright=False)[3][0] == 0  # a bent stem can't begin higher
    below = _clear([(4, 20, fir, -25)])  # its top is below the street
    assert [v[0] for v in below] == [1, 1, 1, 0]
    assert all(len(v) == 0 for v in clearance.clear(
        _street(), None, np.zeros((0, 2)), *[np.zeros(0)] * 6))  # fmt: skip
