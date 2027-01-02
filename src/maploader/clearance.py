"""Room for traffic: no tree reaches into the space above a street or a path. Conifers that come too
close are lower, and with that narrower; the crowns of other trees begin higher, and then they get
narrower. What still doesn't fit isn't there."""

from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

HIGH = 6.0  # [m] free above streets and paths
SIDE = 0.3  # [m] free beside them
STEP = 0.5  # [m] between the places on a street that are looked at
RAISED = 0.6  # at most this share of a tree is without branches
SHORT = 0.5  # at least this share of the height of a conifer stays
SLIM = 0.65  # at least this share of its width stays

# How far each shape of the viewer reaches from its axis, in heights of the tree, at 0, 0.05 ... 1
# of its height; the largest of all variants. Crowns that count as solid are inside of it.
TALL, LOW, FIR, WORN = range(4)
REACH = np.array([v.split() for v in (
    "0 0 0 0 .25 .30 .36 .38 .41 .39 .40 .38 .39 .41 .42 .36 .34 .32 .28 .19 .11",
    "0 .32 .41 .47 .46 .51 .55 .53 .56 .63 .59 .61 .62 .58 .57 .49 .45 .40 .42 .36 .31",
    ".23 .23 .24 .24 .24 .23 .22 .22 .20 .19 .17 .17 .15 .13 .12 .12 .11 .08 .07 .04 .01",
    ".38 .46 .53 .38 .46 .43 .53 .36 .44 .39 .35 .36 .33 .37 .36 .33 .38 .34 .38 .30 .01",
)], float)  # fmt: skip
GRID = np.linspace(0, 1, REACH.shape[1])


def _reach(shape, low, high):
    """The largest reach of a shape between two heights, each a share of the crown's height."""
    on = (GRID >= low[:, None] - 0.05) & (GRID <= high[:, None] + 0.05)
    return np.where(high > 0, np.where(on, REACH[shape], 0).max(1), 0.0)


def lanes(streets) -> np.ndarray:
    """Places along all ways: x, y from the corner of the area, half the width [m]."""
    rows = [np.zeros((0, 3))]
    for one in streets.lines:
        s, at = one["s"], one["at"]
        t = np.linspace(0, s[-1], int(s[-1] / STEP) + 2)
        half = np.full(len(t), one["wide"][0] / 2)
        rows.append(np.column_stack([np.interp(t, s, at[:, 0]), np.interp(t, s, at[:, 1]), half]))
    return np.concatenate(rows)


def clear(streets, ground, xy, up, tall, wide, trunk, shape, upright):
    """What has to change so that the space above streets and paths is free. ground(x, y): height;
    of each tree: its place, height of its foot, height, width against the usual, radius of the
    trunk, shape (TALL ...) and whether its stem is upright: others can't begin higher.
    Returns which trees stay, their width and their height as shares of what they were, and how
    much higher [m] their crown begins."""
    n = len(xy)
    stay, slim, short, raised = np.ones(n, bool), np.ones(n), np.ones(n), np.zeros(n)
    lane = lanes(streets)
    if not n or not len(lane):
        return stay, slim, short, raised
    most = REACH.max(1)[shape] * tall * wide + lane[:, 2].max() + SIDE
    places = cKDTree(lane[:, :2])
    near = np.flatnonzero(places.query(xy)[0] < most)
    if not len(near):
        return stay, slim, short, raised
    found = places.query_ball_point(xy[near], most[near])
    of = np.repeat(np.arange(len(near)), [len(v) for v in found])
    lane = lane[np.concatenate(found).astype(int)]
    tree = near[of]
    room = np.hypot(*(lane[:, :2] - xy[tree]).T) - lane[:, 2] - SIDE
    level = ground(lane[:, 0], lane[:, 1]) - up[tree]
    over = (level > -HIGH) & (level < tall[tree])
    of, tree, room, level = (a[over] for a in (of, tree, room, level))

    def share(b, k):  # of its width that has room, if its crown begins at b and its height is k
        high = tall[tree] * k
        low, top = ((level + v) / high for v in (0, HIGH))
        size = _reach(shape[tree], (low - b) / (1 - b), (top - b) / (1 - b)) * high
        out = np.ones(len(near))
        fits = np.maximum(room, 0) / np.maximum(size * wide[tree], 1e-9)
        np.minimum.at(out, of, fits)
        return out

    fir = np.isin(shape[near], (FIR, WORN))
    best, lift, size = np.zeros(len(near)), np.zeros(len(near)), np.ones(len(near))
    for b in np.linspace(0, RAISED, 25):
        now = share(b, 1.0)
        better = ~fir & (now > best + 1e-6) & (upright[near] | (b == 0))
        best[better], lift[better] = now[better], b
    for k in np.linspace(1, SHORT, 26):
        fits = fir & (best < 1) & (share(0.0, k) >= 1)
        best[fits], size[fits] = 1, k
    thick = np.full(len(near), np.inf)
    np.minimum.at(thick, of, room)
    stay[near] = (best >= SLIM) & (thick > 1.5 * trunk[near])
    slim[near], short[near], raised[near] = np.maximum(best, SLIM), size, lift * tall[near]
    return stay, slim, short, raised


def shapes(fir, tall, worn=False):
    return np.where(worn, WORN, np.where(fir, FIR, np.where(tall > 13, TALL, LOW)))
