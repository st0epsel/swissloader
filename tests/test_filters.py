"""The filters on made-up scenes whose answer is known. No network."""

import numpy as np
import pytest

from maploader import filters as f

STEP = 2.0


def hills(n=300, seed=2):
    """Smooth hills with some trees on them: ground and surface."""
    rng = np.random.default_rng(seed)
    z = f.blur(rng.normal(size=(n, n)), 18) * 900
    high = np.zeros((n, n), np.float32)
    for i, j in rng.integers(4, n - 4, (260, 2)):
        high[i - 1 : i + 2, j - 1 : j + 2] = 15
    return z.astype(np.float32), high


def direction(azimuth, height):
    a, h = np.radians([azimuth, height])
    return np.array([np.sin(a) * np.cos(h), np.cos(a) * np.cos(h), np.sin(h)])


def photographed(z, high, sun, albedo, left=0.25, air=(0, 0, 0)):
    """What a camera above would see."""
    dark = f.shadow(z + high, z, STEP, sun, 80)
    light = left + (1 - left) * f.facing(z, STEP, sun) / sun[2] * ~dark
    return np.clip(albedo * light[..., None] + air, 0, 1) ** (1 / 2.2) * 255, dark


@pytest.mark.parametrize("azimuth, height", [(115, 40), (160, 55), (215, 45)])
def test_the_sun_is_found(azimuth, height):
    z, high = hills()
    sun = direction(azimuth, height)
    photo, _ = photographed(z, high, sun, np.full((300, 300, 3), 0.2))
    lin = (photo / 255) ** 2.2 @ f.LUM
    found, fits = f.find_sun(lin, z + high, STEP, np.ones(z.shape, bool))
    assert fits > 0.5
    assert np.degrees(np.arccos(np.clip(found @ sun, -1, 1))) < 9


def test_no_sun_in_noise():
    z, high = hills()
    noise = np.random.default_rng(0).random(z.shape)
    found, fits = f.find_sun(noise, z + high, STEP, np.ones(z.shape, bool))
    assert fits < 0.12 and np.allclose(found, f.USUAL_SUN)


@pytest.mark.parametrize("air", [(0, 0, 0), (0.004, 0.006, 0.012)])  # blue light of the air
def test_shadows_leave_the_photo(air):
    z, high = hills()
    sun = direction(140, 45)
    photo, dark = photographed(z, high, sun, np.full((300, 300, 3), 0.2), air=air)
    ground = high == 0
    _, gain, left, found = f.light_gain(photo, z, z + high, STEP, sun, ground)
    assert abs(left - 0.25).max() < 0.12
    before, after = photo[..., 1], f.relit(photo, gain, found)[..., 1]
    step = lambda a: a[ground & ~dark].mean() - a[ground & dark].mean()
    assert step(after) < 0.5 * step(before)


def kinds(colour, slope, altitude=600, canopy=0.0):
    one = np.ones((40, 40), np.float32)
    got = f.bare_kinds(one[..., None] * np.array(colour), slope * one, canopy * one, 0 * one,
                       altitude * one, STEP, 0 * one)  # fmt: skip
    return dict(zip(("rock", "scree", "soil", "snow", "made"), (a[20, 20] for a in got),
                    strict=True))  # fmt: skip


def test_kinds_of_ground():
    assert max(kinds((95, 125, 70), 0.2).values()) < 0.05  # a meadow is none of them
    assert kinds((150, 150, 146), 0.3)["scree"] > 0.9
    assert kinds((150, 150, 146), 1.1)["rock"] > 0.9
    assert kinds((160, 128, 100), 0.05)["soil"] > 0.8
    assert kinds((235, 238, 242), 0.3, altitude=2800)["snow"] > 0.9
    assert kinds((235, 238, 242), 0.1, altitude=450)["snow"] < 0.01  # a roof or a road
    assert kinds((150, 150, 146), 0.3, canopy=1.0)["scree"] < 0.05  # the photo shows a tree
    assert kinds((95, 125, 70), 3.0)["rock"] > 0.9  # no meadow on a wall


def test_smeared_rock_gets_the_colour_of_the_rock_around():
    slope, photo = np.full((80, 80), 0.3, np.float32), np.full((80, 80, 3), 150, np.float32)
    slope[:, 30:40], photo[:, 30:40] = 4.0, (20, 90, 20)  # a wall on which a treetop is smeared
    got = f.unstretched(
        photo, slope, np.ones_like(slope), np.zeros_like(slope), np.ones_like(slope), STEP
    )
    assert abs(got[40, 35] - 150).max() < 4
    assert (got[:, :20] == photo[:, :20]).all()


def test_missing_trees_are_found_once():
    high = np.zeros((200, 200), np.float32)
    y, x = np.mgrid[:200, :200] + 0.5
    real = np.array([(a, b) for a in range(40, 160, 8) for b in range(40, 160, 8)], float) + 0.5
    for a, b in real:
        high = np.maximum(high, 20 - 3.5 * np.hypot(x - a, y - b))
    high = np.maximum(high, 0)
    new = f.crowns(high, 1.0, f.closed(high, 1.0), real[:100])
    assert 120 <= len(new) <= 125
    d = np.hypot(*(new[:, None, :2] - real[None, 100:]).transpose(2, 0, 1)).min(1)
    assert d.max() < 1.5


@pytest.mark.parametrize("sign", [1, -1])
def test_conifers_are_learnt_whatever_the_season(sign):
    """Firs are darker than leafy trees but greener than bare ones: the scene decides."""
    rng = np.random.default_rng(5)
    xy = rng.random((6000, 2)) * 1000
    share = np.where(xy[:, 0] < 500, 0.8, 0.2)
    true = rng.random(6000) < share
    colour = sign * np.where(true, -1.0, 1.0) + rng.normal(0, 0.4, 6000)
    features = np.stack([colour, *rng.normal(size=(3, 6000))], 1)
    got, _ = f.conifers(xy, np.full(6000, 20.0), features, share, rng)
    assert (got == true).mean() > 0.85
    assert abs(got[share > 0.5].mean() - 0.8) < 0.02


def test_rough_rock_only_where_rock_is():
    rng = np.random.default_rng(1)
    z = sum(f.blur(rng.normal(size=(200, 200)), s) * s**1.6 for s in (1, 2, 4, 8))
    rock = np.zeros((200, 200), np.float32)
    rock[:, 100:] = 1
    a = f.rougher(z, 0.5, rock, 2.6e6, 1.2e6)
    assert np.abs(a[:, :95]).max() == 0 and a[:, 105:].std() > 0.01
    assert a[:, 105:].std() < 0.5 * (z - f.blur(z, 4))[:, 105:].std() + 0.05
    assert (a == f.rougher(z, 0.5, rock, 2.6e6, 1.2e6)).all()


def test_leaves_take_the_green_of_the_photo_but_not_the_brown_of_bare_trees():
    leaf, rng = np.array([0.12, 0.2, 0.05]), np.random.default_rng(0)
    around = lambda c: np.array(c) + rng.normal(0, 4, (200, 3))
    assert f.leaf_tint("#a4cc90", leaf, around((120, 105, 90))) == "#a4cc90"
    new = f.leaf_tint("#a4cc90", leaf, around((60, 85, 55)))
    blue = lambda t: int(t[5:], 16) / int(t[3:5], 16)
    assert new != "#a4cc90" and blue(new) > blue("#a4cc90")


def test_a_house_from_its_outline():
    from maploader.buildings import from_outline

    a = np.radians(30)
    turn = np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]])
    ring = np.array([[0, 0], [12, 0], [12, 8], [0, 8], [0, 0]]) @ turn + 100
    ridge = lambda x, y: 510 - 0.8 * np.abs(((np.stack([x, y], 1) - 100) @ turn.T)[:, 1] - 4)
    level = lambda x, y: np.full(len(x), 500.0)
    got = from_outline(ring, ridge, level)
    p = got["tris"].reshape(-1, 3)
    assert abs(p[:, 2].max() - 510) < 0.6 and p[:, 2].min() < 500
    roof = got["tris"][got["part"] == "roof"]
    along = roof[0, 1] - roof[0, 0]
    assert abs(np.hypot(*along[:2]) - 12) < 1e-6  # the ridge follows the longer side
    assert from_outline(ring, level, level) is None


def test_places_without_trees():
    none = np.zeros((0, 2))
    chosen, explained = f.conifers(none, none[:, 0], np.zeros((0, 5)), none[:, 0], None)
    assert len(chosen) == 0 and explained == 0
    assert len(f.crown_width(none, none[:, 0], none[:, 0])) == 0
    tone, warm = f.tones(np.ones((9, 9, 3)), none[:, 0], none[:, 0], 1.0, none[:, 0], none)
    assert len(tone) == len(warm) == 0
    assert len(f.crowns(np.zeros((50, 50)), 1.0, np.zeros((50, 50)), none)) == 0


def test_blue_ground_is_in_the_shade_of_another_sun():
    flat = np.zeros((200, 200))
    photo = np.full((200, 200, 3), 150.0)
    photo[80:120, 80:120] = (60, 70, 95)
    gain = lambda water: f.light_gain(photo, flat, flat, STEP, direction(140, 45),
                                      np.ones(flat.shape, bool), water)[0]  # fmt: skip
    after = f.relit(photo, gain(False), 0.0, STEP)[90:110, 90:110].mean((0, 1))
    assert after.mean() > 90 and after[2] < after[:2].mean() * 1.03
    assert gain(np.ones(flat.shape, bool))[90:110, 90:110].max() < 1.1  # a lake stays


def test_trees_on_steep_ground():
    """Up to 50 degrees nothing bends; the stem starts at a right angle; the steeper, the lower."""
    rise = np.tan(np.radians([0.0, 30.0, 44.0, 50.0, 60.0, 70.0, 85.0]))
    tall, stem = f.on_steep_ground(np.full(7, 10.0), rise, np.zeros(7))
    assert np.allclose(tall[:3], 10) and (np.diff(tall[2:]) < 0).all() and tall[-1] > 3
    assert np.allclose(stem[:4], 0) and (stem[4:, 1] > 0.4).all() and np.allclose(stem[:, 0], 0)
    # From the foot down the slope and up: at a right angle to the ground, which falls that way.
    way = np.column_stack([-stem[4:, 1], stem[4:, 2]])
    ground = np.column_stack([-np.ones(3), -rise[4:]])
    assert np.allclose((way * ground).sum(1), 0, atol=1e-5)


def test_steep_rock_keeps_its_own_hue():
    """Bands and hue of the wall stay; shade over a part of it neither darkens nor colours it."""
    n = 200
    colour = np.full((n, n, 3), (120.0, 118, 112))
    colour[:, 80:100] = (140, 112, 80)  # an ochre band
    base = np.full((n, n, 3), 170.0)
    raw = colour.copy()
    raw[:60] *= 0.2  # deep shade
    ones = np.ones((n, n))
    out, _ = f.own_look(colour, raw, base, ones, 0 * ones, 1.0)
    warm = lambda a: a[..., 0] / a[..., 2]
    assert warm(out)[150, 90] > 1.4 > 1.15 > warm(out)[150, 30] > 1
    assert out[150, 30].mean() < 165  # darker than the rock at its foot
    assert abs(out[10, 30].mean() / out[150, 30].mean() - 1) < 0.35  # 5 times in the photo


def test_woods_are_smoothed_and_walls_are_not():
    rng = np.random.default_rng(1)
    y, x = np.mgrid[0:120, 0:120] * STEP
    z = 0.2 * y + rng.normal(0, 0.3, x.shape) + 60.0 * (x > 180)
    wood = (x > 80).astype(float)
    out = f.smooth_woods(z, STEP, wood)
    assert np.allclose(out[:, x[0] < 78], z[:, x[0] < 78], atol=0.01)  # in the open
    wall = np.abs(x[0] - 181) < 3
    assert np.allclose(out[:, wall], z[:, wall], atol=0.3)  # trees or not
    inner = (slice(10, 110), slice(50, 75))
    left = lambda a: np.std(a[inner] - 0.2 * y[inner])
    assert left(out) < 0.4 * left(z)


def test_forest_floor_only_among_trees():
    y, x = np.mgrid[0:200, 0:200] * 1.0
    alone = f.among_trees((np.hypot(x - 100, y - 100) < 10).astype(float), 1.0)
    wood = f.among_trees((x > 100).astype(float), 1.0)
    assert alone.max() < 0.05
    assert wood[100, 103] > 0.95 and wood[100, 60] < 0.05


def test_exposed_trees_are_crooked():
    k = np.arange(20) * 6.0
    xy = np.array(np.meshgrid(k, k)).reshape(2, -1).T
    n = np.ones(len(xy))
    tan = lambda slope: np.tan(np.radians(slope))
    risk = lambda xy, altitude, above, slope, bare: float(
        np.median(f.exposure(xy, altitude * n, above * n, tan(slope) * n, bare * n))
    )
    stand = risk(xy, 900, 0, 10, 0)
    assert stand < 0.05
    assert risk(xy, 2000, 0, 10, 0) < risk(5 * xy, 2000, 0, 10, 0)  # neighbours shelter
    for one in ((2000, 0, 10, 0), (900, 12, 10, 0), (900, 0, 60, 0), (900, 0, 10, 1)):
        assert risk(5 * xy, *one) > risk(5 * xy, 900, 0, 10, 0) + 0.05
    assert risk(5 * xy, 2000, 12, 55, 0.8) > 0.8


def test_shadows_on_a_meadow_are_lifted():
    photo = np.full((200, 200, 3), (90.0, 115.0, 60.0))
    photo[90:100, 90:110] = (12, 15, 14)  # the shadow of a tree
    photo[20:30, 20:40] = (70, 92, 48)  # a damp place
    out = f.lifted(photo, np.ones((200, 200)), 1.0)
    assert out[95, 100].mean() > 55
    assert np.allclose(out[25, 30], photo[25, 30], atol=1)
    water = np.ones((200, 200))
    water[85:105, 85:115] = 0
    assert np.allclose(f.lifted(photo, water, 1.0)[95, 100], photo[95, 100], atol=0.5)


def _kinds(colour, slope, **mapped):
    flat = np.full((40, 40), 1.0, np.float32)
    share = {k: mapped.get(k, 0) * flat for k in ("rock", "stones", "ice", "growth")}
    got = f.bare_kinds(np.full((40, 40, 3), colour, np.float32), slope * flat, 0 * flat,
                             0 * flat, 2200 * flat, 2.0, 0 * flat, share)  # fmt: skip
    return dict(
        zip(("rock", "scree", "soil", "snow", "made"), (a.mean() for a in got), strict=True)
    )


def test_the_habitat_map_says_what_bare_ground_is():
    grey = (140, 139, 135)
    assert _kinds(grey, 0.5, rock=1)["rock"] > 0.7 > 0.1 > _kinds(grey, 0.5)["rock"]
    assert _kinds(grey, 0.8, stones=1)["scree"] > _kinds(grey, 0.8)["scree"] + 0.1
    assert _kinds((150, 155, 160), 0.1, ice=1)["snow"] > 0.8
    assert _kinds(grey, 0.1, growth=1)["scree"] < 0.5 * _kinds(grey, 0.1)["scree"]


def test_the_photo_decides_where_grass_grows():
    assert _kinds((70, 120, 50), 0.5, rock=1)["rock"] < 0.1
