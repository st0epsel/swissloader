"""Photographed skies (Poly Haven, CC0) as picture, sun, light from the sky and colour of haze."""

from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

from . import looks, swisstopo

WHITE = 3.0  # brightness of the picture's white
PUPILS = 32  # directions of the haze colour
LUM = np.array([0.21, 0.72, 0.07])
GROUND = np.array([0.11, 0.13, 0.07])  # what the ground throws back
# name -> title, source, light on level ground, strength of the clouds' shadows
SKIES = {
    "clouds": ("Fair-weather clouds", "kloofendal_48d_partly_cloudy_puresky", 4.3, 0.55),
    "clear": ("Clear", "kloofendal_43d_clear_puresky", 4.6, 0.0),
    "thin": ("Thin cloud cover", "aristea_wreck_puresky", 3.4, 0.15),
}


def read_hdr(b: bytes, share=1.0) -> np.ndarray:
    """A Radiance picture as linear colours; only the upper share of its rows."""
    i = b.index(b"\n\n") + 2
    j = b.index(b"\n", i)
    size = b[i:j].split()
    if size[0] != b"-Y" or size[2] != b"+X":
        raise ValueError("unexpected order of the pixels")
    h, w, p = round(int(size[1]) * share), int(size[3]), j + 1
    out = np.zeros((h, 4, w), np.uint8)
    for y in range(h):
        if b[p : p + 2] != b"\2\2":
            raise ValueError("unexpected packing of the picture")
        p += 4
        for c in range(4):
            row, x = bytearray(), 0
            while x < w:
                n = b[p]
                if n > 128:
                    row += b[p + 1 : p + 2] * (n - 128)
                    x, p = x + n - 128, p + 2
                else:
                    row += b[p + 1 : p + 1 + n]
                    x, p = x + n, p + n + 1
            out[y, c] = np.frombuffer(row, np.uint8)
    power = np.exp2(out[:, 3].astype(np.float32) - 136)[..., None]
    return out[:, :3].transpose(0, 2, 1) * power


def _write(path: Path, save):
    """Under its name only when complete, as another build may look for it at the same time."""
    part = path.with_name(f"{path.name}.{os.getpid()}.part")
    with part.open("wb") as f:
        save(f)
    part.replace(path)


def _prepare(store: swisstopo.Store, source: str) -> tuple[Path, Path]:
    """The picture (upper half) and a small linear version, once for all places."""
    picture, small = store.folder / f"sky_{source}.jpg", store.folder / f"sky_{source}.npy"
    if not (picture.exists() and small.exists()):
        files = store.json(looks.API + source)["hdri"]
        half = read_hdr(looks._fetch(store, files["8k"]["hdr"]), 0.5)
        h, w, _ = half.shape
        a = half.reshape(h // 16, 16, w // 16, 16, 3).mean((1, 3))
        _write(small, lambda f: np.save(f, a))
        # Brightness is set for each sky in `make`; here only relative to its mean light.
        rng = np.random.default_rng(0)
        k = _light(a) / 4.3
        a = np.clip(half / (k * WHITE), 0, 1) ** (1 / 2.2) * 255 + rng.random((h, w, 1))
        im = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
        _write(picture, lambda f: im.save(f, "JPEG", quality=93))
    return picture, small


def _angles(shape):
    h, w = shape[:2]  # upper half
    up = np.pi / 2 - (np.arange(h) + 0.5) * np.pi / (2 * h)
    along = (np.arange(w) + 0.5) * 2 * np.pi / w
    area = np.cos(up)[:, None] * (np.pi / (2 * h)) * (2 * np.pi / w)
    return up, along, np.broadcast_to(area, (h, w))


def _light(a) -> float:
    up, _, area = _angles(a.shape)
    return float(((a @ LUM) * area * np.sin(up)[:, None]).sum())


def basis(d) -> np.ndarray:
    """Spherical harmonics up to the second order; d = east, north, up."""
    x, y, z = np.moveaxis(d, -1, 0)
    return np.stack([0.282095 + 0 * x, 0.488603 * x, 0.488603 * y, 0.488603 * z,
                     1.092548 * x * y, 1.092548 * y * z, 0.315392 * (3 * z * z - 1),
                     1.092548 * x * z, 0.546274 * (x * x - y * y)], -1)  # fmt: skip


def make(store: swisstopo.Store, out: Path, sun, most=8.0) -> list[dict]:
    """The skies whose sun is about as high as in the photo, turned to its direction."""
    high = np.degrees(np.arcsin(sun[2] / np.linalg.norm(sun)))
    toward = np.arctan2(sun[0], sun[1])
    with ProcessPoolExecutor(3) as pool:
        ready = list(pool.map(_prepare, [store] * len(SKIES), [s[1] for s in SKIES.values()]))
    # Where no sky fits, the nearest one is better than none.
    heights = []
    for _, small in ready:
        a = np.load(small)
        i, _ = np.unravel_index((a @ LUM).argmax(), a.shape[:2])
        heights.append(np.degrees(_angles(a.shape)[0][i]))
    nearest = min(abs(h - high) for h in heights)
    found = []
    for (name, (title, _, level, shadow)), (picture, small) in zip(
        SKIES.items(), ready, strict=True
    ):
        a = np.load(small).astype(float)
        a *= level / _light(a)
        up, along, area = _angles(a.shape)
        i, j = np.unravel_index((a @ LUM).argmax(), a.shape[:2])
        off = abs(np.degrees(up[i]) - high)
        if off > max(most, nearest):
            continue
        turn = toward - along[j]
        t = along + turn
        d = np.stack([np.cos(up)[:, None] * np.sin(t), np.cos(up)[:, None] * np.cos(t),
                      np.repeat(np.sin(up)[:, None], len(t), 1)], -1)  # fmt: skip
        s = d[i, j]
        disc = (d @ s) > np.cos(np.radians(5))
        rim = ((d @ s) > np.cos(np.radians(9))) & ~disc
        glow = np.median(a[rim], axis=0)
        beam = (np.maximum(a[disc] - glow, 0) * area[disc][:, None]).sum(0)
        rest = a.copy()
        rest[disc] = np.minimum(a[disc], glow)
        total = beam * s[2] + (rest * (area * d[..., 2])[..., None]).sum((0, 1))
        sh = np.einsum("ijk,ijl,ij->kl", basis(d), rest, area)
        below = d * [1, 1, -1]
        sh += np.einsum("ijk,l,ij->kl", basis(below), total * GROUND / np.pi, area)
        sh *= np.array([1, 2 / 3, 2 / 3, 2 / 3, 1 / 4, 1 / 4, 1 / 4, 1 / 4, 1 / 4])[:, None]
        low = (up > np.radians(1)) & (up < np.radians(5))
        sector = np.round(t / (2 * np.pi) * PUPILS).astype(int) % PUPILS
        haze = np.array([np.median(rest[low][:, sector == k], (0, 1)) for k in range(PUPILS)])
        haze = (haze + np.roll(haze, 1, 0) + np.roll(haze, -1, 0)) / 3
        (out / f"sky_{name}.jpg").write_bytes(picture.read_bytes())
        found.append({
            "name": name, "title": title, "picture": f"sky_{name}.jpg",
            "white": WHITE * level / 4.3, "turn": float(turn % (2 * np.pi)),
            "sun": s.round(5).tolist(), "beam": beam.round(4).tolist(),
            "light": sh.round(5).tolist(), "haze": haze.round(4).tolist(), "shadows": shadow,
        })  # fmt: skip
    return found
