"""What the data say about the ground and the woods, beyond the maps: light and shadow in the
photo, kinds of bare ground, the canopy, single crowns, conifer or broadleaf, rough rock.

Pure functions on grids (rows from south to north), without network and without anything set for
one place: thresholds are physical (slopes, heights, ratios of colours), all else is measured in
the scene itself. Photos are 0 to 255; ``step`` is the distance of the values [m]."""

from __future__ import annotations

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

LUM = np.array([0.21, 0.72, 0.07], np.float32)  # with 64 bits, all photos would become so too
USUAL_SUN = (0.28, -0.75, 0.95)  # late morning in summer, when most photos are taken


def ramp(a, low, high):
    """0 below low, 1 above high, smooth between them."""
    t = np.clip((np.asarray(a, np.float32) - low) / (high - low), 0, 1)
    return t * t * (3 - 2 * t)


def blur(a, sigma: float) -> np.ndarray:
    """Gaussian blur; wide ones on a coarser grid, which looks the same and is much faster."""
    a, k = np.asarray(a, np.float32), max(1, int(sigma // 6))
    if k == 1:
        return ndimage.gaussian_filter(a, sigma)
    h, w = (-(-v // k) * k for v in a.shape)
    b = np.pad(a, ((0, h - a.shape[0]), (0, w - a.shape[1])), mode="edge")
    b = ndimage.gaussian_filter(b.reshape(h // k, k, w // k, k).mean((1, 3)), sigma / k)
    at = [(np.arange(n) - (k - 1) / 2) / k for n in a.shape]
    i, j = (np.clip(v, 0, n - 1) for v, n in zip(at, b.shape, strict=True))
    i0, j0 = (np.minimum(v.astype(int), n - 2) for v, n in zip((i, j), b.shape, strict=True))
    f, g = (i - i0)[:, None].astype(np.float32), (j - j0)[None].astype(np.float32)
    rows = b[i0] * (1 - f) + b[i0 + 1] * f
    return rows[:, j0] * (1 - g) + rows[:, j0 + 1] * g


def spread(colour, trust, need, sigmas, last=None) -> np.ndarray:
    """Colours for places that need one, from trusted places around them, from near to far.
    ``trust`` and ``need`` are shares from 0 to 1. last: the colour where none is near enough;
    without it such places keep theirs."""
    trust, left = np.asarray(trust, np.float32), np.ones(need.shape, np.float32)
    made = np.zeros(colour.shape, np.float32)
    for sigma in sigmas:
        w = blur(trust, sigma)
        near = np.dstack([blur(c * trust, sigma) for c in np.moveaxis(colour, 2, 0)])
        share = np.clip(w * 8, 0, 1) * left
        made += share[..., None] * near / np.maximum(w, 1e-6)[..., None]
        left -= share
    made += left[..., None] * (colour if last is None else np.asarray(last, np.float32))
    return colour + np.asarray(need, np.float32)[..., None] * (made - colour)


def greenness(photo) -> np.ndarray:
    """About 0 for rock, 0.1 to 0.2 for meadows."""
    c = np.asarray(photo, np.float32)
    return (2 * c[..., 1] - c[..., 0] - c[..., 2]) / np.maximum(c.sum(-1), 1)


def slopes(z, step: float):
    """Rise per metre towards north and east."""
    return np.gradient(np.asarray(z, np.float32), step)


# ------------------------------------------------------------------------- light in the photo
def facing(z, step, sun) -> np.ndarray:
    """Cosine between the ground and the sun, at least 0."""
    n, e = slopes(z, step)
    s = np.asarray(sun) / np.linalg.norm(sun)
    return np.clip((s[2] - s[0] * e - s[1] * n) / np.sqrt(1 + e * e + n * n), 0, 1)


def shadow(over, ground, step, sun, reach: float) -> np.ndarray:
    """True where ``over`` (what throws shadows) hides the sun from ``ground``, up to a distance.
    Steps grow with distance; each looks at the highest point around, so that none is missed."""
    s = np.asarray(sun, float)
    flat = np.hypot(s[0], s[1])
    rise, di, dj = s[2] / flat, s[1] / flat, s[0] / flat
    h, w = ground.shape
    out, d, top, size = np.zeros((h, w), bool), step, over, 1
    while d < reach:
        want = max(1, int(0.12 * d / step) | 1)
        if want > size:
            top, size = ndimage.maximum_filter(over, want), want
        i, j = round(d * di / step), round(d * dj / step)
        if abs(i) >= h or abs(j) >= w:
            break
        a = (slice(max(0, -i), min(h, h - i)), slice(max(0, -j), min(w, w - j)))
        b = (slice(max(0, i), min(h, h + i)), slice(max(0, j), min(w, w + j)))
        out[a] |= top[b] - d * rise > ground[a] + 0.4
        d += max(step, 0.12 * d)
    return out


def find_sun(light, surface, step, usable):
    """Direction to the sun (east, north, up) whose computed light on the surface - ground, trees
    and houses - fits the photo best, and how well (correlation)."""
    k = 2
    z, a, ok = surface[::k, ::k], light[::k, ::k], usable[::k, ::k]
    a = np.log(np.maximum(a, 0.004))
    a = a - blur(a, 25)  # near differences count, not dark woods against bright fields
    a = np.clip(a, -2, 2)

    def fit(angles):
        az, el = np.radians(angles)
        s = np.array([np.sin(az) * np.cos(el), np.cos(az) * np.cos(el), np.sin(el)])
        lit = facing(z, k * step, s) * ~shadow(z, z, k * step, s, 60)
        lit = lit - blur(lit, 25)
        return np.corrcoef(lit[ok], a[ok])[0, 1]

    if ok.sum() < 5000:
        return np.array(USUAL_SUN), 0.0
    tried = {}
    for az in range(90, 256, 15):
        for el in (35, 50):
            tried[az, el] = fit((az, el))
    for wide in (8, 4):
        az, el = max(tried, key=tried.get)
        for q in ((az - wide, el), (az + wide, el), (az, el - wide), (az, el + wide)):
            if 25 <= q[1] <= 66:
                tried[q] = fit(q)
    best = max(tried, key=tried.get)
    if tried[best] < 0.12:
        return np.array(USUAL_SUN), float(tried[best])
    az, el = np.radians(best)
    sun = np.array([np.sin(az) * np.cos(el), np.cos(az) * np.cos(el), np.sin(el)])
    return sun, float(tried[best])


def blueness(lin, step) -> np.ndarray:
    """0 to 1: how surely only the light of the sky falls here, from the colour (linear)."""
    soft = np.dstack([blur(lin[..., c], 3 / step) for c in range(3)])
    return ramp(soft[..., 2] / np.maximum(soft[..., :2].mean(-1), 1e-3), 1.08, 1.4)


def light_gain(photo, z, surface, step, sun, open_ground, water=False):
    """What the photo has to be multiplied with (linear, per channel) so that it shows the ground
    without sun and shadow. Two grids: for shadows of the mountains and the slope alone, and with
    those of trees and houses too. Measured: how much light is left in the shadow, by comparing
    both sides of its borders; and each shadow only counts where the photo really is dark. Photos
    are put together from several flights, so shadows also lie where this sun throws none: dry
    ground that is blue and darker than around it has only the light of the sky."""
    lin = (np.asarray(photo, np.float32) / 255) ** 2.2
    lum = lin @ LUM.astype(np.float32)
    s = np.asarray(sun) / np.linalg.norm(sun)
    hills = shadow(z, z, step, s, 2500)
    things = hills | shadow(surface, z, step, s, 80)
    face = facing(z, step, s)
    hills |= face < 0.03
    things |= hills
    open_ground = open_ground & (lum < 0.75)  # overexposed snow says nothing about light
    ok = open_ground.astype(np.float32)
    # Shade in a photo from the air holds light that never touched the ground: scattered in the air
    # between. It is what the darkest places still have, but only a part of the light in the shade.
    air = 0.8 * np.percentile(lin[::3, ::3].reshape(-1, 3), 0.5, axis=0)
    shade = lin[things & open_ground]
    if len(shade):
        air = np.minimum(air, 0.35 * np.median(shade, axis=0))
    air = air.astype(np.float32)
    w1, w0 = blur(ok * ~things, 8), blur(ok * things, 8)
    pairs = (w1 > 0.15) & (w0 > 0.15) & open_ground
    left = np.array([0.22, 0.27, 0.36])  # light from the sky alone / with sun; clear summer day
    if pairs.sum() > 3000:
        bright = [blur(lin[..., c] * ok * ~things, 8)[pairs] / w1[pairs] for c in range(3)]
        dark = [blur(lin[..., c] * ok * things, 8)[pairs] / w0[pairs] for c in range(3)]
        # The sunny side is not level either: how much of the direct light its slope catches.
        catch = blur(face / s[2] * ok * ~things, 8)[pairs] / w1[pairs]
        q = [
            np.maximum(d - a, 0) / np.maximum(b, 1e-3)
            for b, d, a in zip(bright, dark, air, strict=True)
        ]
        found = np.array([np.median(v * catch / np.maximum(1 - v * (1 - catch), 0.05)) for v in q])
        left = np.clip(found, 0.12, 0.45)
    blue = blueness(lin, step) * np.logical_not(water)
    # The usual brightness of sunny places around, to see whether a shadow is there at all.
    sunny = spread(
        lum[..., None], (ok + 0.02) * ~things * (1 - blue), np.ones_like(lum), (15, 60, 200)
    )
    really = 1 - ramp(lum / np.maximum(sunny[..., 0], 1e-3), 0.55, 0.95)
    out = []
    for mask in (hills, things):
        dark = np.maximum(blur(mask, 0.5), blur(blue, 1)) * blur(really, 0.5)
        # Light on the slope against light on level ground, for the sunny share.
        slope = left + (1 - left) * (face / s[2])[..., None]
        gain = 1 / (left * dark[..., None] + np.clip(slope, 0.6, 1.5) * (1 - dark[..., None]))
        out.append(np.clip(gain, 0.6, 5).astype(np.float32))
    # Shaded ground is not bluer than sunny ground: what is left of the cast is taken out.
    deep = open_ground & (blur(hills, 1) * blur(really, 1) > 0.7)
    lit = open_ground & ~things
    if min(deep.sum(), lit.sum()) > 0.005 * lum.size:
        fixed = ((relit(photo, out[0], air) / 255) ** 2.2)[deep].mean(0)
        want = lin[lit].mean(0)
        cast = np.clip(want / (want @ LUM) / (fixed / (fixed @ LUM)), 0.6, 1.5)
        # Nor is it much darker. Partly it may be: other rock, wet ground.
        cast = cast * np.clip((want @ LUM) / (fixed @ LUM), 1, 1.8) ** 0.7
        out = [g * (1 + (cast - 1) * ramp(g[..., 1:2], 1.3, 2.2)) for g in out]
    return out[0].astype(np.float32), out[1].astype(np.float32), left, air


def relit(photo, gain, air=0.0, step=2.0) -> np.ndarray:
    """The photo with this gain; brightened places without the light of the air before them. In
    deep shade a photo has hardly any colour left but noise: there it comes from a wider area."""
    lin = (np.asarray(photo, np.float32) / 255) ** 2.2
    blue = blueness(lin, step)
    lin = np.maximum(lin - air * ramp(gain[..., 1:2], 1.2, 2.2), 0.25 * lin) * gain
    much = ramp(gain[..., 1], 1.8, 3.2)
    if much.max() > 0:
        wide = np.dstack([blur(v, 14 / step) for v in np.moveaxis(lin, 2, 0)])
        even = wide * ((lin @ LUM) / np.maximum(wide @ LUM, 1e-4))[..., None]
        del wide
        lin += 0.85 * much[..., None] * (even - lin)
        del even
    # Blue that is left in brightened shade is light of the sky, not the colour of the ground.
    shade = ramp(gain[..., 1], 1.3, 2.0)
    lin += (0.8 * shade * blue)[..., None] * ((lin @ LUM)[..., None] - lin)
    lin[..., 2] -= shade * np.maximum(lin[..., 2] - lin[..., :2].mean(-1), 0)
    return np.clip(lin, 0, 1).astype(np.float32) ** (1 / 2.2) * 255


def lifted(photo, open_ground, step) -> np.ndarray:
    """The photo without what is left of the shadows of trees on open ground: nothing there is much
    darker than the ground around it. ``open_ground``: share of meadow and scree, without water."""
    lin = (np.asarray(photo, np.float32) / 255) ** 2.2
    lum = lin @ LUM
    weight = np.asarray(open_ground, np.float32) * ramp(lum, 0.01, 0.04) + 1e-6
    total = np.maximum(blur(weight, 25 / step), 1e-7)
    usual = np.dstack([blur(v * weight, 25 / step) / total for v in np.moveaxis(lin, 2, 0)])
    level = np.maximum(usual @ LUM, 1e-4)
    dark = open_ground * (1 - ramp(lum / level, 0.3, 0.6))
    # A little of the difference stays; black has no colour of its own.
    lin += dark[..., None] * ((0.55 + 0.4 * lum / level)[..., None] * usual - lin)
    return np.clip(lin, 0, 1) ** (1 / 2.2) * 255


# ----------------------------------------------------------------------------- kinds of ground
def bare_kinds(photo, slope, canopy, drawn_rock, altitude, step, near_ways, mapped=None):
    """Shares of rock, scree, soil and snow, and of made ground (squares, gravel) near houses and
    roads. ``canopy``: how much of the sky the trees hide. ``mapped``: where the habitat map has
    rock, loose stones, ice and growth (shares by name). The photo decides whether ground is bare,
    the map what it consists of."""
    c = np.dstack([blur(v, 0.6 / step) for v in np.moveaxis(np.asarray(photo, np.float32), 2, 0)])
    green = greenness(c)
    warm = (c[..., 0] - c[..., 2]) / np.maximum(c.max(2), 1)
    light = c.mean(2)
    sky = 1 - ramp(canopy, 0.15, 0.5)
    bare = (1 - ramp(green, 0.02, 0.085)) * sky
    flat = 1 - ramp(slope, 0.7, 1.0)
    if mapped:  # a dry or trodden meadow is no scree
        bare = bare * (1 - 0.7 * mapped["growth"] * flat)
        # Where it has rock or stones, a tint of green is lichen or a few blades, not turf.
        stony = np.maximum(mapped["rock"], mapped["stones"])
        bare = np.maximum(bare, stony * (1 - ramp(green, 0.07, 0.16)) * sky)
    high = ramp(altitude, 1300, 1900)
    snow = bare * ramp(light, 172, 205) * (1 - ramp(np.abs(warm), 0.08, 0.2)) * high
    snow *= ramp(blur(snow, 6 / step), 0.25, 0.6) * (1 - ramp(slope, 1.4, 2.2))
    if mapped:  # ice is darker than snow, and grey where stones cover it
        snow = np.maximum(snow, mapped["ice"] * bare * ramp(light, 115, 150))
    soil = (bare - snow) * ramp(warm, 0.17, 0.28) * (1 - ramp(slope, 0.35, 0.7))
    if mapped:  # brown stones
        soil = soil * (1 - stony)
    stone = np.clip(bare - snow - soil, 0, 1)
    # Stony ground lies at its angle of repose or below it; steeper, it is solid rock.
    solid = np.maximum(ramp(slope, 0.72, 1.0), drawn_rock * ramp(slope, 0.4, 0.7))
    if mapped:  # slabs can be flat, and blocks can be piled up steeply
        solid = np.maximum(solid, 0.9 * mapped["rock"] * ramp(slope, 0.15, 0.4))
        solid = solid * (1 - 0.9 * mapped["stones"] * (1 - ramp(slope, 0.95, 1.25)))
    cliff = ramp(slope, 1.25, 1.8) * (1 - snow)  # nothing else holds, whatever the photo shows
    rock = np.maximum(stone * solid, cliff)
    made = stone * (1 - rock) * near_ways * (1 - ramp(slope, 0.3, 0.6))
    scree = np.clip(stone * (1 - solid) - made, 0, 1) * (1 - cliff)
    soil = soil * (1 - cliff)
    return tuple(np.clip(blur(a, 0.8 / step), 0, 1) for a in (rock, scree, soil, snow, made))


ROCK = (142.0, 139.0, 132.0)  # limestone


def _seen_rock(photo, slope, bare, canopy):
    """How well the photo shows bare rock."""
    stretch = np.sqrt(1 + slope * slope)
    seen = (1 - ramp(stretch, 1.35, 1.8)) * bare * (1 - ramp(canopy, 0.1, 0.3))
    lum = np.asarray(photo, np.float32).mean(2)
    # Only what is grey in the photo is rock, not the grass on its ledges.
    return seen * ramp(lum, 45, 80) * (1 - ramp(greenness(photo), 0.015, 0.06)) + 1e-4


def rock_colour(photo, slope, bare, canopy, usual=ROCK) -> np.ndarray:
    """The colour of the rock that this photo shows well, ``usual`` if there is hardly any."""
    good = _seen_rock(photo, slope, bare, canopy) > 0.7
    return np.median(np.asarray(photo)[good], axis=0) if good.sum() > 500 else np.array(usual)


def unstretched(photo, slope, bare, canopy, rock, step, last=None) -> np.ndarray:
    """The photo looks down: at a slope s one of its pixels covers sqrt(1 + s²) of rock. Where
    that smears, or where trees hide the rock, the colour comes from rock around it that the photo
    shows well. last: the colour where there is none near."""
    stretch, seen = np.sqrt(1 + slope * slope), _seen_rock(photo, slope, bare, canopy)
    last = rock_colour(photo, slope, bare, canopy) if last is None else last
    photo = np.asarray(photo, np.float32)
    need = np.maximum(ramp(stretch, 1.4, 2.0), rock * ramp(canopy, 0.1, 0.4))
    return spread(photo, np.where(seen > 0.02, seen, 0), need,
                  [m / step for m in (6, 20, 60, 200)], last)  # fmt: skip


def own_look(photo, raw, base, rock, canopy, step, usual=ROCK, tint=None):
    """Steep rock with the hue and the bands that the photo shows of itself. ``photo``: without sun
    and shade; ``raw``: as it was taken; ``base``: the even colour of `unstretched`. Its brightness
    counts only against its surroundings on the wall, so that light that is left in it doesn't.
    In deep shade and under trees a photo says nothing about rock: there the base stays.
    tint: what the camera added to the colour of rock, if it is known from a larger photo. Returns
    the picture and this tint."""
    lin = lambda a: (np.asarray(a, np.float32) / 255) ** 2.2
    even = lin(base)
    own = np.dstack([blur(v, 0.6 / step) for v in np.moveaxis(lin(photo), 2, 0)])
    lum, dark = np.maximum(own @ LUM, 1e-3), lin(raw) @ LUM
    sure = ramp(rock, 0.3, 0.8) * (1 - ramp(canopy, 0.35, 0.8)) * ramp(dark, 0.012, 0.05)
    weight = sure + 1e-3 * ramp(rock, 0.3, 0.8) + 1e-6
    around = lambda a, r: blur(a * weight, r / step) / np.maximum(blur(weight, r / step), 1e-7)
    log = np.log(lum)
    wall = around(log, 25)  # mean brightness of the wall here
    level = np.log(np.maximum(even @ LUM, 1e-3))
    # The base comes from rock that isn't steep, often fresh scree: the wall itself is darker.
    known = np.clip(blur(sure, 25 / step) * 4, 0, 1)
    level = level + known * np.clip(0.65 * (wall - level), -0.8, 0.1)
    bands = sure * np.clip(0.85 * (log - wall), -1.1, 0.6)
    del log, wall
    hue = own / lum[..., None]
    del own, lum
    # Light of the sky and the camera tint it: well-lit rock as a whole has to be as grey as rock.
    lit = (sure > 0.6) & (dark > 0.08)
    if tint is None:
        grey = lin(usual) / (lin(usual) @ LUM)
        tint = grey / np.median(hue[lit], axis=0) if lit.sum() > 200 else np.ones(3)
    hue *= np.asarray(tint, np.float32)
    # Rock is never green. A little of it is a tint and goes, much of it are plants and stays there.
    grey_green = np.maximum(hue[..., 0], hue[..., 2])
    plants = ramp(hue[..., 1] / np.maximum(grey_green, 0.1), 1.18, 1.5)
    hue[..., 1] = np.minimum(hue[..., 1], grey_green + plants * (hue[..., 1] - grey_green))
    hue /= np.maximum(hue @ LUM, 0.1)[..., None]
    hue = np.clip(1 + 1.2 * (hue - 1), 0.3, 2.0)  # haze between ground and aircraft greys it
    grey = even / np.maximum(even @ LUM, 1e-3)[..., None]
    del even
    weight = weight * (1 - plants)
    near = np.dstack([around(v, 8) for v in np.moveaxis(hue, 2, 0)])
    fine = np.dstack([around(v, 1.5) for v in np.moveaxis(hue, 2, 0)])  # colour noise goes
    hue = fine + plants[..., None] * (hue - fine)
    del fine
    hue = grey + known[..., None] * (near - grey) + sure[..., None] * (hue - near)
    del grey, near
    hue *= np.exp(level + bands)[..., None]
    return np.clip(hue, 0, 1).astype(np.float32) ** (1 / 2.2) * 255, tint


# ------------------------------------------------------------------------------------- canopy
def closed(high, step) -> np.ndarray:
    """Share of the sky hidden by trees, from the height of what stands on the ground."""
    return blur(high > 3.0, 3.0 / step)


def crowns(high, step, closure, known) -> np.ndarray:
    """Tops of trees that the list of trees lacks, inside woods: x, y, height [m]. A top is the
    highest point as far as a crown of this height reaches."""
    a = blur(high, 0.9 / step)
    near = lambda r: ndimage.maximum_filter(a, footprint=_disc(r / step))
    top = np.where(a > 18, near(2.9), np.where(a > 9, near(2.3), near(1.7)))
    i, j = np.nonzero((a >= top) & (a > 2.8) & (closure > 0.25))
    p = np.column_stack([(j + 0.5) * step, (i + 0.5) * step, high[i, j]])
    if len(p) and len(known):
        far, _ = cKDTree(known).query(p[:, :2])
        p = p[far > 2.0 + 0.045 * p[:, 2]]
    return p


def _disc(r):
    k = int(np.ceil(r))
    y, x = np.mgrid[-k : k + 1, -k : k + 1]
    return x * x + y * y <= r * r + 0.5


def look_up(a, x, y, step):
    """Values of a grid of cells at places [m]."""
    i, j = (
        np.clip((v / step).astype(int), 0, n - 1) for v, n in zip((y, x), a.shape, strict=False)
    )
    return a[i, j]


def conifers(xy, height, features, share, rng, block=60.0):
    """Which trees are conifers. The forest inventory only knows the share in an area; which tree
    is which follows from its colour and shape. How these tell conifers apart is learnt from this
    scene (regression of the share on the features), as it differs with season and photo: bare
    broadleaf trees are brown, leafy ones brighter than firs. The share itself is kept.
    Returns the choice and how much of the share the features explain (R²)."""
    if not len(xy):
        return np.zeros(0, bool), 0.0
    f = np.asarray(features, float)
    f = (f - f.mean(0)) / np.maximum(f.std(0), 1e-6)
    f = np.clip(f, -3, 3)
    y = share - share.mean()
    use = np.linalg.solve(f.T @ f + 0.02 * len(f) * np.eye(f.shape[1]), f.T @ y)
    score = f @ use
    enough = len(f) > 200 and y.std() > 0.02
    explained = float(1 - ((y - score) ** 2).mean() / (y**2).mean()) if enough else 0.0
    if explained < 0.02:  # nothing to learn: darker and more pointed is a conifer
        score = -f[:, 0] + f[:, 2]
    score = score / max(score.std(), 1e-9) + 0.5 * rng.normal(size=len(f))
    score = score + 4 * share  # the inventory knows cells of 10 m, smaller than a block
    out = np.zeros(len(f), bool)
    cell = (xy // block).astype(int) @ [1, 100_000]
    order = np.lexsort((-score, cell))
    edges = np.flatnonzero(np.diff(cell[order])) + 1
    for group in np.split(order, edges):
        out[group[: round(share[group].sum())]] = True
    return out & (height > 4), explained


def crown_width(xy, height, usual):
    """How wide a tree is against the usual for its height: as far as its neighbours leave room."""
    if len(xy) < 5:
        return np.ones(len(xy))
    d, _ = cKDTree(xy).query(xy, k=5)
    room = 0.62 * d[:, 1:].mean(1)
    return np.clip(room / np.maximum(usual * height, 0.5), 0.72, 1.3)


STEEP = 50.0  # [degrees] steeper than this, a stem leaves the ground at a right angle


def on_steep_ground(height, north, east):
    """How trees grow where the ground rises by ``north`` and ``east`` per metre: their height,
    and for each the way from its upright part to its foot (east, north) with the height ``rise``
    by which a line at a right angle to the ground climbs on this way [m]. All 0 up to 50 degrees.
    Wind, snow and little soil keep trees on steep ground small."""
    lean = np.hypot(north, east)
    angle = np.degrees(np.arctan(lean))
    height = height * (1 - 0.6 * ramp(angle, 45, 78))
    way = ramp(angle, STEEP, 62) * np.clip(0.2 * height, 0.5, 3.0)
    unit = way / np.maximum(lean, 1e-6)  # uphill: there is the foot
    return height, np.column_stack([east * unit, north * unit, unit])


LEE = -25.0  # [degrees] from east, counter-clockwise: away from the usual wind, west to north-west


def exposure(xy, altitude, above, slope, bare) -> np.ndarray:
    """0 to 1: how likely a tree is crooked. What adds to it: no neighbours to break the wind, a
    ridge (``above``: height over the ground 40 m around [m]), height near the end of the trees,
    snow that creeps down a steep ``slope``, and little soil (``bare``: share of rock and scree).
    A closed stand shelters its trees."""
    if len(xy) < 8:
        return np.zeros(len(xy))
    room = cKDTree(xy).query(xy, k=7)[0][:, 1:].mean(1)
    alone = ramp(room, 11, 25)
    good = 1 - 0.5 * alone
    good *= 1 - 0.5 * ramp(above, 2, 12)
    good *= 1 - 0.7 * ramp(altitude, 1500, 2050)
    good *= 1 - 0.5 * ramp(np.degrees(np.arctan(slope)), 35, 60)
    good *= 1 - 0.4 * ramp(bare, 0.2, 0.7)
    return (1 - good) * (1 - 0.45 * (1 - ramp(room, 7, 11)))


def leaf_tint(tint: str, texture, crowns_, strength=0.6) -> str:
    """The tint of a kind of tree, moved towards the colour that such crowns have in the photo.
    Bare trees say nothing about leaves: then it stays. texture: mean colour of its leaves
    (linear); crowns_: colours of the crowns in the photo (0 to 255)."""
    if len(crowns_) < 30:
        return tint
    lin = (np.asarray(crowns_, float) / 255) ** 2.2
    lum = lin @ LUM
    c = np.median(lin[lum >= np.median(lum)], axis=0)  # the sunny ones
    if c[1] < 1.12 * max(c[0], c[2]):
        return tint
    old = (np.array([int(tint[k : k + 2], 16) for k in (1, 3, 5)]) / 255) ** 2.2
    now = old * texture
    want = c / (c @ LUM) * (now @ LUM)
    new = old * np.clip(want / np.maximum(now, 1e-4), 0.4, 2.5) ** strength
    new = np.clip(new * (now @ LUM) / (new * texture @ LUM), 0, 1) ** (1 / 2.2)
    return "#" + "".join(f"{round(255 * v):02x}" for v in new)


def tones(photo, x, y, step, height, xy):
    """Brightness and warmth of each crown in the photo against the trees around it. Relative, so
    that neither the season nor the haze of the photo is copied, only the differences."""
    lin = (np.asarray(photo, np.float32) / 255) ** 2.2
    lin = np.dstack([blur(v, 1.2 / step) for v in np.moveaxis(lin, 2, 0)])
    c = np.maximum(look_up(lin, x, y, step), 1e-3)
    if len(xy) < 13:
        return np.ones(len(xy)), np.zeros(len(xy))
    _, near = cKDTree(xy).query(xy, k=13)
    lum, warm = np.log(c @ LUM), np.log(c[:, 0] / c[:, 2])
    tone = np.exp(np.clip(0.8 * (lum - lum[near].mean(1)), -0.55, 0.45))
    # A tree below its neighbours stands in their shade.
    tone *= np.clip(1 + 0.6 * (height / np.maximum(height[near].mean(1), 1) - 1), 0.65, 1.15)
    return tone, np.clip(warm - np.median(warm[near], axis=1), -0.6, 0.6)


# -------------------------------------------------------------------------------------- relief
def _noise(p, seed: int) -> np.ndarray:
    """Smooth noise in space, about -1 to 1; p: three arrays, one unit is one wave."""
    i = [np.floor(v).astype(np.int64) for v in p]
    f = [(v - k).astype(np.float32) for v, k in zip(p, i, strict=True)]
    f = [v * v * (3 - 2 * v) for v in f]

    def corner(a, b, c):
        h = (
            (i[0] + a) * 73856093
            ^ (i[1] + b) * 19349663
            ^ (i[2] + c) * 83492791
            ^ seed * 2654435761
        )
        h = (h ^ (h >> 13)) * 1274126177 & 0xFFFFFFFF
        return ((h ^ (h >> 16)) & 0xFFFF).astype(np.float32) / 32767.5 - 1

    x, y, z = f
    lo = [
        corner(0, b, c) * (1 - x) + corner(1, b, c) * x for b, c in ((0, 0), (1, 0), (0, 1), (1, 1))
    ]
    return (lo[0] * (1 - y) + lo[1] * y) * (1 - z) + (lo[2] * (1 - y) + lo[3] * y) * z


def roughness(z, step, rock):
    """How rough the rock is: height of the unevenness at waves of 8 steps, and the factor by which
    it shrinks when waves are halved (measured between 16 and 8 steps)."""
    slope = np.hypot(*slopes(z, step))
    band = []
    for sigma in (4.0, 2.0, 1.0):
        band.append(z - ndimage.gaussian_filter(z, sigma))
    one, two = band[0] - band[1], band[1] - band[2]
    ok = rock > 0.6
    if ok.sum() < 400:
        return 0.0, 0.5
    level = np.sqrt(1 + slope[ok] ** 2)  # across the wall, not upwards
    a, b = (np.sqrt(np.median((q[ok] / level) ** 2)) * 1.48 for q in (one, two))
    return float(b), float(np.clip(b / max(a, 1e-6), 0.35, 0.8))


def smooth_woods(z, step, wood, wide=4.0) -> np.ndarray:
    """The ground under closed woods, evened out over about ``wide`` metres: nobody sees it there,
    and an even ground needs fewer triangles. ``wood`` is the share of closed crowns. Steep ground
    stays as measured."""
    z = np.asarray(z, np.float32)
    steep = np.degrees(np.arctan(np.hypot(*slopes(ndimage.gaussian_filter(z, 2 / step), step))))
    where = ramp(wood, 0.6, 0.9) * (1 - ramp(steep, 45, 55))
    where = ndimage.minimum_filter(where, 2 * round(2 / step) + 1)  # its rim is seen
    where = ndimage.gaussian_filter(where, 2 / step)
    return z + where * (ndimage.gaussian_filter(z, wide / 2 / step) - z)


def among_trees(closure, step) -> np.ndarray:
    """0 below single trees and small groups, 1 in a wood and at its edge: only there the ground
    is forest floor."""
    return ramp(ndimage.gaussian_filter(np.asarray(closure, np.float32), 20 / step), 0.2, 0.4)


def rougher(z, step, rock, east, north, seed=1, like=None):
    """Rock with the unevenness that the terrain model has smoothed away: the measured roughness
    goes on to finer waves at the measured rate. It pushes across the wall; in space, so that
    steep walls get it from top to bottom. like: a roughness measured elsewhere. Returns the change
    of the heights."""
    size, less = like or roughness(z, step, rock)
    if not size:
        return np.zeros_like(z)
    gn, ge = slopes(ndimage.gaussian_filter(z, 1.0), step)
    level = np.minimum(np.sqrt(1 + gn * gn + ge * ge), 2.5)
    x, y = np.meshgrid(east + np.arange(z.shape[1]) * step, north + np.arange(z.shape[0]) * step)
    push, wave, high = np.zeros_like(z), 8 * step, size
    for k in range(2):  # finer waves than 4 steps would only be folds in a wall
        n = _noise((x / wave, y / wave, z / (0.6 * wave)), seed + k)
        push += high * 1.8 * (1 - 2 * np.abs(n))  # ridges and cracks
        wave, high = wave / 2, high * less
    return (push * level * ramp(rock, 0.3, 0.8)).astype(np.float32)
