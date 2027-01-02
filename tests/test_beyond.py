import numpy as np

from maploader import beyond


def test_fewer_trees_with_distance():
    d = np.array([0.0, beyond.ALL / 2, beyond.ALL, 1000, 2000, 3500])
    s = beyond.share(d)
    assert (s[:3] == 1).all() and (np.diff(s[2:]) < 0).all() and s[-1] > 0.02


def test_trees_stand_on_the_mesh():
    """On the points of the wheel, and between them on the plane of its triangle."""
    far = {"inner": 1500.0, "outer": 40000.0, "rings": 160, "spokes": 1024}
    radius = 1500 * (40000 / 1500) ** (np.arange(160) / 159)
    turn = np.arange(1024) * 2 * np.pi / 1024
    h = np.random.default_rng(0).random((160, 1024)) * 50
    i, j = np.array([3, 20, 60]), np.array([1, 500, 1022])
    e, n = radius[i] * np.sin(turn[j]), radius[i] * np.cos(turn[j])
    assert np.allclose(beyond._ground(far, h, e * 1.0001, n * 1.0001), h[i, j], atol=1.5)
    e, n = e + radius[i] * np.sin(turn[j + 1]), n + radius[i] * np.cos(turn[j + 1])
    middle = beyond._ground(far, h, e / 2 * 1.0001, n / 2 * 1.0001)
    assert np.allclose(middle, (h[i, j] + h[i, j + 1]) / 2, atol=1.5)
