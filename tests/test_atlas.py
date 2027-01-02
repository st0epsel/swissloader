"""Facts from federal maps: kinds of rock, conifers, single trees, solar panels."""

import numpy as np
import pytest

from maploader import atlas, cover, homes, looks, solar
from maploader.buildings import Mesh


@pytest.mark.parametrize("words, kind", [
    ("Kalkstein: mikritisch | Mergelstein", "limestone"),
    ("Sandstein: kalkig: Glaukonit", "sandstone"),
    ("Gneis: granitisch | Gneis", "gneiss"),
    ("Schiefer: kalkig: Serizit", "marl"),
    ("Schiefer: Glimmer-Granat | Basalt", "gneiss"),
    ("Gestein | Serpentinit", "dark"),
    ("Granodiorit", "granite"),
    ("Konglomerat: polymikt: Quarz", "conglomerate"),
])  # fmt: skip
def test_rock_is_told_from_the_words_of_the_map(words, kind):
    assert atlas.NAMES[atlas.rock_of(words)] == kind


def test_unknown_rock():
    assert atlas.rock_of("Gestein") is None and atlas.rock_of(None) is None


def test_every_rock_has_textures():
    assert set(atlas.ROCKS) == set(looks.STONES)


class Answers:
    def __init__(self, results):
        self.results = results

    def json(self, url):
        return {"results": self.results}


def _shape(*rings):
    return {"type": "MultiPolygon", "coordinates": [list(rings)]}


def test_rock_on_a_grid():
    box = lambda a, b: [[a, a], [b, a], [b, b], [a, b], [a, a]]
    store = Answers([
        {"id": 1, "geometry": _shape(box(0, 400), box(100, 300)),
         "properties": {"litho_combined_de": "Granit: Biotit"}},
        {"id": 2, "geometry": _shape(box(150, 250)),
         "properties": {"litho_combined_de": "Kalkstein"}},
    ])  # fmt: skip
    got = atlas.rocks(store, 0, 0, 500, 10.0)
    name = lambda x, y: atlas.NAMES[got[y // 10, x // 10]]
    assert name(50, 50) == "granite" and name(200, 200) == "limestone"
    assert name(480, 50) == "granite"  # no rock on the map: as the nearest


@pytest.mark.parametrize("words, kind", [
    ("4.5.1 Talfettwiesen (Fromentalwiese)", "rich meadow"),
    ("4.0.0.0.3 Rasen, nicht dynamisch", "lawn"),
    ("3 Gletscher, Fels, Schutt und Geröll", "stony"),
    ("3.3 Steinschutt- und Geröllfluren", "scree"),
    ("9221 Gründach", "built"),
])  # fmt: skip
def test_habitat_by_its_number(words, kind):
    assert atlas.KINDS[atlas.habitat_of(words)] == kind


def test_unknown_habitat():
    assert atlas.habitat_of(None) is None and atlas.habitat_of("unbekannt") is None


def test_habitats_without_a_shape_are_left_out():
    store = Answers([{"id": 1, "geometry": None, "properties": {"typoch_de": "3.4 Felsen"}}])
    assert (atlas.habitats(store, 0, 0, 500, 10.0) == -1).all()


def test_single_trees():
    ring = [[10, 20], [14, 20], [14, 26], [10, 26], [10, 20]]
    tree = lambda i, kind, green: {
        "id": i,
        "geometry": _shape(ring),
        "properties": {"typoch_de": kind, "evergreen_de": green, "max_hght": 9.0},
    }
    store = Answers([tree(1, "6000 Einzelbaum", "Ja"), tree(2, "5.3 Gebüsche", "Unbekannt")])
    assert atlas.trees(store, 0, 0, 500).tolist() == [[12, 23, 9, 1]]


def test_solar_plants_of_a_house_add_up():
    plant = lambda i, power, kind="Photovoltaic": {
        "id": i,
        "attributes": {"egid": 7, "total_power": power, "sub_category_en": kind,
                       "beginning_of_operation": f"01.02.20{10 + i}"},
    }  # fmt: skip
    store = Answers([plant(1, "1'200.5 kW"), plant(2, "9.5 kW"), plant(3, "5 kW", "Biomass")])
    assert atlas.solar(store, 0, 0, 500) == {7: (1210.0, 2011.0)}


def test_the_scale_of_the_forest_map():
    picture = np.array([[[0, 76, 115, 255], [42, 128, 0, 255], [85, 255, 0, 255], [0, 0, 0, 0]]])
    assert cover.conifer_share(picture)[0] == pytest.approx([0.95, 0.45, 0.05, 0.25])


def gable(wide=12.0, deep=10.0, low=5.0, high=9.0):
    m = deep / 2
    south = [(0, 0, low), (wide, 0, low), (wide, m, high), (0, m, high)]
    north = [(wide, deep, low), (0, deep, low), (0, m, high), (wide, m, high)]
    return np.array([[q[i] for i in k] for q in (south, north) for k in ((0, 1, 2), (0, 2, 3))])


def _middles(found):
    return np.vstack([g.plane.at(*(g.at + np.array(g.size) / 2).T) for g in found])


def test_panels_lie_where_the_photo_shows_them():
    def photo(x, y):  # a red roof; panels on the northern side, in the east
        on = (x > 6) & (x < 11.5) & (y > 5.5) & (y < 9.6)
        return np.where(on[..., None], [22.0, 26, 40], [150.0, 90, 70])

    found, seen = solar.find(gable(), 3.6, 2020, photo)
    at = _middles(found)
    assert seen and len(at) == pytest.approx(3.6 / solar.power_of_panel(2020), abs=2)
    assert (at[:, 0] > 5.8).all() and (at[:, 1] > 5).all()


def test_without_a_sight_of_them_they_lie_in_the_south():
    found, seen = solar.find(gable(), 4, 2020, lambda x, y: np.full((*x.shape, 3), 90.0))
    assert not seen and (_middles(found)[:, 1] < 5).all()


def test_panels_stay_on_the_roof():
    roof = gable()
    found, _ = solar.find(roof, 500, 2020)  # far more than there is room for
    mesh = Mesh()
    for g in found:
        homes._panels(mesh, g, 2020, True)
    rows = mesh.rows([0, 0, 0])
    assert (rows[:, 5] == homes.PANEL).all()
    assert rows[:, 0].min() > 0 and rows[:, 0].max() < 12
    assert rows[:, 1].min() > 0 and rows[:, 1].max() < 10


def test_panels_placed_by_rule_make_a_rectangle():
    flat = np.array([[[0, 0, 6], [20, 0, 6], [20, 14, 6]], [[0, 0, 6], [20, 14, 6], [0, 14, 6]]])
    found, _ = solar.find(flat, 12, 2022)
    at = np.vstack([g.at for g in found])
    rows = [np.sum(np.abs(at[:, 1] - v) < 0.01) for v in np.unique(at[:, 1].round(3))]
    assert max(rows[1:-1]) - min(rows[1:-1]) == 0  # all inner rows are equally long
