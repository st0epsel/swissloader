"""The format: written, read, checked; and pieces of the build that don't need the network."""

import json
import shutil

import numpy as np
import pytest

from maploader import build, format, skies


def small(folder):
    """A tiny valid landscape: 100 m, tiles of 50 m, one of them fine."""
    folder.mkdir()
    rng = np.random.default_rng(1)
    raw = lambda name, a, kind="<f4": format.raw(folder / name, a, kind)
    raw("area.f32", rng.random((51, 51)))
    raw("area.u8", np.zeros((51, 51, 4)), "u1")
    raw("area_c.u8", np.zeros((51, 51, 4)), "u1")
    raw("t_c.u8", np.zeros((201, 201, 4)), "u1")
    raw("water.u8", np.zeros((51, 51)), "u1")
    raw("t.f32", rng.random((101, 101)))
    raw("t.u8", np.zeros((201, 201, 4)), "u1")
    raw(
        "trees.f32",
        [[1, 2, 0, 12, 1, 0.5, 1, 0.2, 3, 1, 0], [-9, 5, 0, 8, 0, 2.5, 1, 0.2, 3, 1, 0]],
    )
    raw("rock.f32", [[1, 2, 0, 1, 0, 0]])
    raw("m.bin", np.zeros(8 * 3 + 3))
    raw("houses.f32", np.zeros((3, 8)))
    raw("styles.f32", np.ones((1, len(format.STYLES))))
    raw("course.f32", np.zeros((4, 3)))
    raw("stones.u8", np.zeros((1, 1)), "u1")
    raw("habitat.u8", np.zeros((50, 50)), "u1")
    raw("masts.f32", [[1, 2, 0, 12, 0, 0, 0, 0]])
    raw("cables.f32", [[1, 2, 12, 30, 2, 12, 0.5, 0, 0]])
    for name in ("area.jpg", "t.jpg", "m.png", "sky.jpg", "grass.jpg", "grass_n.jpg", "s.png"):
        (folder / name).write_bytes(b"picture")
    kind = {"shape": "fir", "seed": 1, "tall": True, "tint": "#ffffff"}
    table = lambda f, n, c, **k: {"file": f, "count": n, "columns": c, **k}
    return format.finish(folder, {
        "name": folder.name, "title": "Small", "seed": 1, "sources": ["nobody"],
        "place": {"crs": "EPSG:2056", "east": 0, "north": 0, "altitude": 400.0},
        "size": 100.0, "sun": [0, 0, 1],
        "area": {"step": 2.0, "heights": "area.f32", "ground": "area.u8", "photo": "area.jpg",
                 "cover": "area_c.u8", "water": "water.u8"},
        "tiles": {"size": 50.0, "step": 0.5, "ground_step": 0.25, "photo_step": 0.2,
                  "list": [{"at": [1, 0], "heights": "t.f32", "ground": "t.u8", "cover": "t_c.u8",
                            "photo": "t.jpg"}]},
        "streets": {"picture": "s.png", "step": 0.75, "edge": 25.0, "middle": 20.0},
        "stones": {"kind": "stones.u8", "step": 100.0, "kinds": [
            {"name": "marl", "rough": "grass", "beds": "grass", "grain": "grass", "bedded": 1.0}]},
        "habitat": {"kind": "habitat.u8", "step": 2.0, "kinds": [
            {"name": "scree", "dry": 0.4, "tall": 0.3}]},
        "horizon": None,
        "skies": [{"name": "a", "title": "A", "picture": "sky.jpg", "white": 3.0, "turn": 0.0,
                   "sun": [0, 0, 1], "beam": [1, 1, 1], "light": [[0, 0, 0]] * 9,
                   "haze": [[0, 0, 0]] * 32, "shadows": 0.0}],
        "tables": {"trees": table("trees.f32", 2, format.TREES),
                   "styles": table("styles.f32", 1, format.STYLES),
                   "masts": table("masts.f32", 1, format.MASTS),
                   "cables": table("cables.f32", 1, format.CABLES),
                   "rock": table("rock.f32", 1, format.THINGS)},
        "tree_kinds": [kind, kind], "meshes": {"houses": table("houses.f32", 3, format.CORNERS)},
        "models": {"rock": {"file": "m.bin", "vertices": 3, "indices": 3, "picture": "m.png"}},
        "textures": {"grass": [0.1, 0.1, 0.1]}, "course": {"file": "course.f32", "count": 4},
    })  # fmt: skip


def test_valid_and_the_same_again(tmp_path):
    a = small(tmp_path / "one")
    assert format.check(tmp_path / "one") == []
    shutil.rmtree(tmp_path / "one")
    assert small(tmp_path / "one")["revision"] == a["revision"]


def _rewrite(folder, change):
    info = json.loads((folder / "landscape.json").read_text())
    info = {k: v for k, v in info.items() if k not in ("format", "files", "revision")}
    change(info)
    format.finish(folder, info)


@pytest.mark.parametrize("damage, expected", [
    (lambda f: (f / "t.f32").write_bytes(b"1234"), "wrong length"),
    (lambda f: (f / "trees.f32").unlink(), "missing"),
    (lambda f: (f / "new.txt").write_text("x"), "not listed"),
    (lambda f: (f / "area.jpg").write_bytes(b"Picture"), "revision"),
    (lambda f: (f / "landscape.json").write_text("{"), "can't be read"),
    (lambda f: (f / "landscape.json").write_text('{"format": 1}'), "format 5"),
    (lambda f: f.rename(f.with_name("two")), "is called"),
])  # fmt: skip
def test_damaged_copies(tmp_path, damage, expected):
    f = tmp_path / "one"
    small(f)
    damage(f)
    f = f if f.exists() else tmp_path / "two"
    assert any(expected in line for line in format.check(f))


@pytest.mark.parametrize("change, expected", [
    (lambda i: i.update(new=1), "unknown field new"),
    (lambda i: i.pop("sun"), "sun is missing"),
    (lambda i: i["tiles"]["list"][0].update(at=[2, 0]), "outside"),
    (lambda i: i["tiles"]["list"].append(i["tiles"]["list"][0]), "twice"),
    (lambda i: i["tree_kinds"].pop(), "kind that doesn't exist"),
    (lambda i: i["tables"]["trees"].update(columns=["east"]), "columns"),
    (lambda i: i["skies"][0].update(haze=[]), "wrong number"),
    (lambda i: i["tables"].pop("rock"), "no table"),
    (lambda i: i["habitat"].update(step=4.0), "habitat"),
    (lambda i: i["tables"]["cables"].update(columns=["east"]), "cables"),
])  # fmt: skip
def test_wrong_contents(tmp_path, change, expected):
    f = tmp_path / "one"
    small(f)
    _rewrite(f, change)
    assert any(expected in line for line in format.check(f))


def test_values_that_are_no_numbers(tmp_path):
    f = tmp_path / "one"
    small(f)
    a = np.fromfile(f / "area.f32", "<f4")
    a[7] = np.nan
    format.raw(f / "area.f32", a)
    _rewrite(f, lambda i: None)
    assert any("aren't numbers" in line for line in format.check(f))


def test_wide_blur_equals_the_exact_one():
    from scipy.ndimage import gaussian_filter

    a = gaussian_filter(np.random.default_rng(0).random((300, 260)), 5).astype(np.float32)
    a = (a - a.mean()) / a.std()
    inner = np.s_[60:-60, 60:-60]
    assert abs(build._blur(a, 24) - gaussian_filter(a, 24))[inner].max() < 0.02


def test_filling_takes_colours_from_the_right_places():
    colour = np.full((80, 80, 3), 100.0)
    bad, path = np.zeros((2, 80, 80), bool)
    bad[30:50, 30:50], path[:, 50:54] = True, True
    colour[bad], colour[path] = 0, 255
    out = build._filled(colour, bad, path)
    assert abs(out[bad] - 100).max() < 1 and (out[path] == 255).all()


def test_light_of_an_even_sky():
    """A sky that is equally bright everywhere lights every surface equally."""
    up, along, area = skies._angles((64, 256))
    d = np.stack([np.outer(np.cos(up), np.sin(along)), np.outer(np.cos(up), np.cos(along)),
                  np.outer(np.sin(up), np.ones(256))], -1)  # fmt: skip
    both, w = np.concatenate([d, d * [1, 1, -1]]), np.concatenate([area, area])
    sh = np.einsum("ijk,ij->k", skies.basis(both), w) * [1, *[2 / 3] * 3, *[1 / 4] * 5]
    n = np.random.default_rng(0).normal(size=(50, 3))
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    assert np.allclose(skies.basis(n) @ sh, 1.0, atol=2e-3)


def test_packed_sky_picture():
    """Runs and single values of the RGBE format."""
    row = bytes([2, 2, 0, 16]) + bytes([128 + 16, 128]) * 2 + bytes([16, *range(16)])
    data = b"#?RADIANCE\n\n-Y 2 +X 16\n" + (row + bytes([128 + 16, 129])) * 2
    a = skies.read_hdr(data)
    assert a.shape == (2, 16, 3) and np.allclose(a[0, :, 0], 1.0)
    assert np.allclose(a[1, :, 2], np.arange(16) / 128)
