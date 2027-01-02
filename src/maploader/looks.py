"""Textures and models for the close-up look, from Poly Haven (https://polyhaven.com, CC0),
and the cards for leaves and twigs that are composed from them."""

from __future__ import annotations

import io
import json
from hashlib import md5
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

from .swisstopo import Store

API = "https://api.polyhaven.com/files/"
SOURCE = "Poly Haven (CC0)"
SURFACES = {  # our name -> texture; colour and normal map
    "grass": "leafy_grass", "forest": "forest_ground_04", "gravel": "gravel_road",
    "rock": "rock_face_03", "cliff": "cliff_side", "scree": "gray_rocks", "soil": "brown_mud_dry",
    "snow": "snow_02", "wood": "weathered_brown_planks", "plaster": "white_plaster_02",
    "bark": "pine_bark", "asphalt": "asphalt_04",
    "roof_clay": "clay_roof_tiles_03", "roof_old": "roof_09", "roof_grey": "grey_roof_01",
    "roof_slate": "roof_slates_03", "roof_metal": "box_profile_metal_sheet",
    "roof_gravel": "gravel_concrete",
}  # fmt: skip
STONES = {  # kind of rock -> rough face, face with beds, grain from near, how much it has beds
    "limestone": ("rock_face_03", "cliff_side", "rock_face_03", 1.0),
    "marl": ("lichen_rock", "lichen_rock", "lichen_rock", 1.0),
    "sandstone": ("rock_face_03", "cliff_side", "rock_08", 1.0),
    "conglomerate": ("rock_face_03", "cliff_side", "ganges_river_pebbles", 0.8),
    "dark": ("rock_face_04", "lichen_rock", "rock_face_04", 0.3),
    "granite": ("rock_face_04", "rock_boulder_cracked", "rock_05", 0.15),
    "gneiss": ("rock_face", "lichen_rock", "rock_face", 0.7),
}
MODELS = {"rock": "rock_09", "fern": "fern_02", "shrub": "shrub_03"}


def _fetch(store: Store, info: dict) -> bytes:
    data = store.get(info["url"])
    if md5(data).hexdigest() != info["md5"]:
        raise ValueError(f"{info['url']} is damaged")
    return data


def _image(store: Store, files: dict, key: str, size="1k") -> Image.Image:
    f = files[key][size]
    return Image.open(io.BytesIO(_fetch(store, f.get("jpg") or f["png"])))


def stones(store: Store, out: Path, kinds: list[str]) -> tuple[list[dict], dict]:
    """Textures for kinds of rock: how each is put together, and the mean colours."""
    ours = {source: name for name, source in SURFACES.items()}
    used = {s: ours.get(s, f"stone_{s}") for k in kinds for s in STONES[k][:3]}
    new = {name: s for s, name in used.items() if s not in ours}
    parts = []
    for k in kinds:
        rough, beds, grain = (used[s] for s in STONES[k][:3])
        parts.append({"name": k, "rough": rough, "beds": beds, "grain": grain,
                      "bedded": STONES[k][3]})  # fmt: skip
    return parts, surfaces(store, out, new)


def surfaces(store: Store, out: Path, which=SURFACES) -> dict:
    """Writes tiling textures; returns the mean colour (linear) of each."""
    mean = {}
    for name, source in which.items():
        files = store.json(API + source)
        colour = _image(store, files, "Diffuse").convert("RGB")
        colour.save(out / f"{name}.jpg", quality=90)
        _image(store, files, "nor_gl").convert("RGB").save(out / f"{name}_n.jpg", quality=92)
        mean[name] = ((np.asarray(colour) / 255.0) ** 2.2).mean((0, 1)).round(4).tolist()
    return mean


def _cutouts(store: Store, model: str, part: str, least: int, keep) -> list[Image.Image]:
    """The single leaves or twigs of a texture sheet."""
    files = store.json(API + model)
    colour = np.asarray(_image(store, files, f"{part}_diff").convert("RGB"))
    alpha = np.asarray(_image(store, files, f"{part}_alpha").convert("L"))
    label, n = ndimage.label(alpha > 100)
    out = []
    for i, box in enumerate(ndimage.find_objects(label), 1):
        inside = label[box] == i
        if inside.sum() >= least and keep(box, inside):
            a = np.where(inside, alpha[box], 0).astype(np.uint8)
            out.append(Image.fromarray(np.dstack([colour[box], a])))
    return out


def _finish(card: Image.Image, path: Path):
    """Colour under the transparent parts, so that no dark rims appear in the distance."""
    a = np.asarray(card).astype(float)
    solid = a[..., 3] > 128
    near = ndimage.distance_transform_edt(~solid, return_distances=False, return_indices=True)
    a[..., :3] = a[..., :3][tuple(near)]
    Image.fromarray(a.astype(np.uint8)).save(path)


def _shaded(im: Image.Image, light: float, warm: float) -> Image.Image:
    a = np.asarray(im).astype(float)
    a[..., :3] *= light * np.array([1 + warm, 1.0, 1 - warm])
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))


def leaf_cards(store: Store, out: Path, size=512):
    """Two different sprays of leaves next to each other: ``leaves.png``."""
    leaves = _cutouts(store, "island_tree_02", "leaves", 3000, lambda box, m: m.mean() > 0.4)
    rng = np.random.default_rng(3)
    sheet = Image.new("RGBA", (2 * size, size))
    for k in range(2):
        card = Image.new("RGBA", (size, size))
        draw = ImageDraw.Draw(card)
        root = np.array([size / 2, size * 0.98])
        tips = []
        for a in np.linspace(-1.15, 1.15, 9):
            p, d = root.copy(), np.array([np.sin(0.25 * a), -np.cos(0.25 * a)])
            for step in range(13):
                turn = a * 0.1 + rng.normal(0, 0.06)
                c, s = np.cos(turn), np.sin(turn)
                d = np.array([c * d[0] - s * d[1], s * d[0] + c * d[1]])
                q = p + d * size * 0.07 * (1 - 0.35 * abs(a) / 1.15)
                draw.line([*p, *q], fill=(74, 62, 44, 255), width=max(1, 4 - step // 4))
                p = q
                if step > 1:
                    tips += [(p + rng.normal(0, size * 0.025, 2), np.arctan2(d[0], -d[1]))] * 4
        rng.shuffle(tips := [t for t in tips])
        for i, (p, angle) in enumerate(tips):
            leaf = leaves[rng.integers(len(leaves))]
            h = size * rng.uniform(0.085, 0.125)
            leaf = leaf.resize((max(3, int(h * leaf.width / leaf.height * 1.25)), int(h)))
            leaf = _shaded(leaf, 0.75 + 0.7 * i / len(tips), rng.uniform(-0.05, 0.1))
            turn = -np.degrees(angle) + rng.uniform(-75, 75)
            leaf = leaf.rotate(turn, expand=True, resample=Image.BICUBIC)
            at = p + 0.4 * h * np.array([-np.sin(np.radians(turn)), -np.cos(np.radians(turn))])
            x, y = int(at[0] - leaf.width / 2), int(at[1] - leaf.height / 2)
            if min(x, y) > 0 and max(x + leaf.width, y + leaf.height) < size:
                card.alpha_composite(leaf, (x, y))
        sheet.paste(card, (k * size, 0))
    _finish(sheet, out / "leaves.png")


def fir_cards(store: Store, out: Path, size=512):
    """Two boughs of a fir, growing upwards in the picture: ``fir.png``."""
    big = lambda box, m: box[1].start > 180 and 0.1 < m.mean() < 0.6 and box[0].stop < 880
    twigs = _cutouts(store, "fir_tree_01", "twig", 4000, big)
    rng = np.random.default_rng(5)
    sheet = Image.new("RGBA", (2 * size, size))
    for k in range(2):
        card = Image.new("RGBA", (size, size))
        draw = ImageDraw.Draw(card)
        mid = size / 2
        draw.line([mid, size, mid, size * 0.12], fill=(66, 52, 38, 255), width=7)
        spots = []
        for y in np.linspace(0.93, 0.1, 17):
            reach = 0.44 * min(1.0, 1.25 * y) * (0.75 if y > 0.85 else 1)
            for side in (-1, 1):
                for r in np.arange(0.05, reach, 0.075):
                    spots.append((mid + side * r * size, (y - 0.42 * r) * size, side, r / reach))
                x1, y1 = mid + side * reach * size, (y - 0.42 * reach) * size
                draw.line([mid, y * size, x1, y1], fill=(70, 56, 40, 255), width=3)
        rng.shuffle(spots)
        for i, (x, y, side, share) in enumerate([*spots, *[(mid, size * 0.13, 0, 1)] * 3]):
            h = size * rng.uniform(0.15, 0.21)
            t = twigs[rng.integers(len(twigs))]
            t = t.resize((max(3, int(h * t.width / t.height)), int(h)))
            t = _shaded(t, 0.8 + 0.7 * i / len(spots) + 0.15 * share, rng.uniform(-0.04, 0.05))
            turn = -side * rng.uniform(25, 80)
            t = t.rotate(turn, expand=True, resample=Image.BICUBIC)
            px, py = int(x - t.width / 2), int(y - t.height / 2)
            if px > 0 and py > 0 and px + t.width < size and py + t.height < size:
                card.alpha_composite(t, (px, py))
        sheet.paste(card, (k * size, 0))
    _finish(sheet, out / "fir.png")


def models(store: Store, out: Path) -> dict:
    """The models as raw arrays (positions, normals, texture coordinates, indices)."""
    info = {}
    kinds = {5121: np.uint8, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
    for name, source in MODELS.items():
        files = store.json(API + source)
        entry = files["gltf"]["1k"]["gltf"]
        g = json.loads(_fetch(store, entry))
        binary = _fetch(store, next(v for k, v in entry["include"].items() if k.endswith(".bin")))

        def read(i, g=g, binary=binary):
            a = g["accessors"][i]
            v = g["bufferViews"][a["bufferView"]]
            width = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}[a["type"]]
            at = v.get("byteOffset", 0) + a.get("byteOffset", 0)
            return np.frombuffer(binary, kinds[a["componentType"]], a["count"] * width, at)

        # A set has several plants side by side; the largest one is enough.
        parts = [p for m in g["meshes"] for p in m["primitives"]]
        part = max(parts, key=lambda p: g["accessors"][p["indices"]]["count"])
        pos = read(part["attributes"]["POSITION"]).reshape(-1, 3).astype(np.float32)
        low, high = pos.min(0), pos.max(0)
        pos = (pos - [(low[0] + high[0]) / 2, low[1], (low[2] + high[2]) / 2]) / (high - low).max()
        normal, uv = (read(part["attributes"][k]) for k in ("NORMAL", "TEXCOORD_0"))
        index = read(part["indices"]).astype(np.uint32)
        blob = b"".join(x.astype(t).tobytes() for x, t in
                        [(pos, "<f4"), (normal, "<f4"), (uv, "<f4"), (index, "<u4")])  # fmt: skip
        (out / f"m_{name}.bin").write_bytes(blob)
        info[name] = {"vertices": len(pos), "indices": len(index)}
        colour = _image(store, files, "Diffuse").convert("RGB")
        if "Alpha" in files:
            colour.putalpha(_image(store, files, "Alpha").convert("L").resize(colour.size))
        colour.save(out / f"m_{name}.png")
    return info
