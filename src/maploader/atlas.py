"""Facts from federal maps, asked through geo.admin.ch: kinds of rock (swisstopo, GeoCover), single
trees and habitats (habitat map, FOEN) and power plants (SFOE). Free to use, the
sources have to be named."""

from __future__ import annotations

import re
import urllib.parse
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

from .swisstopo import Store

SOURCES = {
    "rock": "swisstopo, swissGEOCOVER2D",
    "trees": "Bundesamt für Umwelt, Lebensraumkarte der Schweiz",
    "plants": "Bundesamt für Energie, Elektrizitätsproduktionsanlagen",
}
URL = "https://api3.geo.admin.ch/rest/services/all/MapServer/identify?"
MOST = 200  # entries of one answer
BLOCK = 500  # [m]


def found(store: Store, layer: str, east, north, size, shapes=False) -> list[tuple[dict, object]]:
    """Everything of a layer that touches a square: what is known about it, and its shape."""

    def block(at) -> list:
        out: list = []
        while True:
            query = {
                "geometryType": "esriGeometryEnvelope", "tolerance": 0, "sr": 2056,
                "layers": f"all:{layer}", "returnGeometry": str(shapes).lower(),
                "geometryFormat": "geojson", "limit": MOST, "offset": len(out),
                "geometry": f"{at[0]:.0f},{at[1]:.0f},{at[0] + BLOCK:.0f},{at[1] + BLOCK:.0f}",
            }  # fmt: skip
            got = store.json(URL + urllib.parse.urlencode(query))["results"]
            out += got
            if len(got) < MOST:
                return out

    steps = np.arange(0, size, BLOCK)
    with ThreadPoolExecutor(4) as pool:
        blocks = list(pool.map(block, [(east + a, north + b) for a in steps for b in steps]))
    once = {r.get("featureId", r.get("id")): r for b in blocks for r in b}
    return [(r.get("properties") or r.get("attributes"), r.get("geometry")) for r in once.values()]


# ---------------------------------------------------------------------------------------- rock
ROCKS = {  # kind: words of the geological map, and its usual colour (sRGB)
    "limestone": (r"kalk(?!ig)|dolomit|marmor|gips|anhydrit|rauwacke", (142, 139, 132)),
    "marl": (r"mergel|tonstein|silt|ton\b|flysch|schiefer: (ton|kalk|mergel)", (108, 105, 99)),
    "sandstone": (r"sandstein|quarzit|arkose|grauwacke|arenit", (142, 133, 114)),
    "conglomerate": (r"konglomerat|brekzie|nagelfluh", (130, 122, 110)),
    "dark": (r"serpentin|amphibolit|basalt|gabbro|prasinit|eklogit|peridotit|gr[üu]nschiefer",
             (92, 99, 92)),
    "granite": (r"granit|diorit|tonalit|aplit|pegmatit|rhyolit|porphyr|syenit", (140, 139, 137)),
    "gneiss": (r"gneis|schiefer|phyllit|migmatit|mylonit", (120, 119, 115)),
}  # fmt: skip
NAMES = list(ROCKS)


def rock_of(words: str | None) -> int | None:
    """Number of the kind of rock that a description names first, e.g. "Kalkstein: sandig |
    Mergelstein"."""
    for part in (words or "").lower().split("|"):
        part = part.strip()
        # "Gneis: granitisch" is a gneiss: the noun counts, only slates need their adjective.
        noun = part if part.startswith("schiefer") else part.split(":")[0]
        for k, (pattern, _) in enumerate(ROCKS.values()):
            if re.search(pattern, noun):
                return k
    return None


def painted(store: Store, layer: str, kind_of, east, north, size, step: float) -> np.ndarray:
    """Areas of a layer on a grid, rows from south to north: kind_of(properties), or -1."""
    n = round(size / step)
    out = np.full((n, n), -1, np.int8)
    for props, shape in found(store, layer, east, north, size, shapes=True):
        kind = kind_of(props)
        if kind is None or not shape:
            continue
        for rings in _polygons(shape):
            rings = [(np.array(r, float)[:, :2] - [east, north]) / step for r in rings]
            low = np.maximum(np.floor(rings[0].min(0)).astype(int) - 1, 0)
            high = np.minimum(np.ceil(rings[0].max(0)).astype(int) + 2, n)
            if (high <= low).any():
                continue
            im = Image.new("1", tuple(int(v) for v in high - low))
            draw = ImageDraw.Draw(im)
            for k, ring in enumerate(rings):  # the first is the outline, the others are holes
                if len(ring) > 2:
                    draw.polygon([tuple(q) for q in ring - low], fill=int(k == 0))
            out[low[1] : high[1], low[0] : high[0]][np.asarray(im)] = kind
    return out


def rocks(store: Store, east, north, size, step: float) -> np.ndarray:
    """Kind of rock on a grid, rows from south to north. Under loose ground: as the nearest
    bedrock. Limestone, where the map shows none at all."""
    layer = "ch.swisstopo.geologie-swissgeocover2d_bedrock"
    kind = lambda props: rock_of(props.get("litho_combined_de"))
    return nearest(painted(store, layer, kind, east, north, size, step))


def nearest(out: np.ndarray) -> np.ndarray:
    """Gaps (-1) get the value next to them; 0, if there is nothing else."""
    if (out < 0).all():
        return np.zeros(out.shape, np.uint8)
    near = ndimage.distance_transform_edt(out < 0, return_distances=False, return_indices=True)
    return out[tuple(near)].astype(np.uint8)


def _polygons(shape) -> list:
    c = shape["coordinates"]
    return {"Polygon": [c], "MultiPolygon": c}.get(shape["type"], [])


# ------------------------------------------------------------------------------------- habitats
# Kinds of ground by the first digits of their number in the habitat map (TypoCH); the longest one
# that fits counts. How dry its grass is (-1 to 1) and how high (1: a meadow), and the share of it
# that low bushes cover: usual values, the map only names the kind.
HABITATS = {
    "water": ("1", 0.0, 0.0, 0.0),
    "wetland": ("2", -0.8, 1.6, 0.0),
    "bog": ("2.4", -0.3, 0.9, 0.06),
    "stony": ("3", 0.3, 0.3, 0.0),
    "glacier": ("3.1", 0.0, 0.0, 0.0),
    "gravel flat": ("3.2", 0.4, 0.4, 0.02),
    "scree": ("3.3", 0.4, 0.3, 0.0),
    "rock": ("3.4", 0.4, 0.3, 0.0),
    "grassland": ("4", 0.0, 0.8, 0.0),
    "sown meadow": ("4.0", -0.5, 0.8, 0.0),
    "lawn": ("4.0.0", -0.3, 0.2, 0.0),
    "sports lawn": ("4.0.2", -0.4, 0.15, 0.0),
    "slab turf": ("4.1", 0.7, 0.3, 0.0),
    "dry meadow": ("4.2", 0.8, 0.9, 0.0),
    "alpine turf": ("4.3", 0.4, 0.4, 0.0),
    "snow bed": ("4.4", -0.1, 0.2, 0.0),
    "rich meadow": ("4.5", -0.4, 1.0, 0.0),
    "rich pasture": ("4.5.3", -0.3, 0.5, 0.0),
    "mountain pasture": ("4.5.4", -0.2, 0.45, 0.0),
    "tall herbs": ("5", 0.0, 1.5, 0.05),
    "bushes": ("5.3", 0.0, 1.0, 0.5),
    "dwarf shrubs": ("5.4", 0.3, 0.7, 0.35),
    "woods": ("6", 0.0, 1.0, 0.0),
    "waste ground": ("7", 0.5, 0.8, 0.0),
    "field": ("8", 0.2, 0.5, 0.0),
    "built": ("9", 0.0, 0.5, 0.0),
}
KINDS = list(HABITATS)


def habitat_of(words: str | None) -> int | None:
    """Number of the kind in HABITATS, e.g. of "4.5.1 Talfettwiesen (Fromentalwiese)"."""
    number = (words or "").split(" ")[0]
    if "." not in number and len(number) > 1:  # "9221 Gründach"
        number = ".".join(number)
    fits = [k for k, (v, *_) in enumerate(HABITATS.values()) if f"{number}.".startswith(f"{v}.")]
    return max(fits, key=lambda k: len(HABITATS[KINDS[k]][0])) if fits else None


def habitats(store: Store, east, north, size, step: float) -> np.ndarray:
    """Kind of ground on a grid, rows from south to north; -1 where the map has none."""
    kind = lambda props: habitat_of(props.get("typoch_de"))
    return painted(store, "ch.bafu.lebensraumkarte-schweiz", kind, east, north, size, step)


# --------------------------------------------------------------------------------------- trees
def trees(store: Store, east, north, size) -> np.ndarray:
    """Trees outside woods, measured from the air: east, north, height [m], evergreen (0 or 1)."""
    rows = []
    layer = "ch.bafu.lebensraumkarte-schweiz_gehoelze"
    for props, shape in found(store, layer, east, north, size, shapes=True):
        known = {"Ja": 1.0, "Nein": 0.0}.get(props.get("evergreen_de"))
        if known is None or not shape or not str(props.get("typoch_de")).startswith("6000"):
            continue
        p = np.array([q for rings in _polygons(shape) for q in rings[0]], float)
        if len(p):
            rows.append((*(p[:, :2].min(0) + p[:, :2].max(0)) / 2, props["max_hght"] or 0, known))
    return np.array(rows, float).reshape(-1, 4)


# --------------------------------------------------------------------------------- solar power
def solar(store: Store, east, north, size) -> dict[int, tuple[float, float]]:
    """Solar plants by the number of their building (EGID): power [kW] and year."""
    out: dict[int, tuple[float, float]] = {}
    for p, _ in found(store, "ch.bfe.elektrizitaetsproduktionsanlagen", east, north, size):
        if p.get("sub_category_en") != "Photovoltaic" or not p.get("egid"):
            continue
        power = float(re.sub(r"[^\d.]", "", p["total_power"].split(" ")[0]) or 0)
        year = float(p["beginning_of_operation"][-4:])
        old = out.get(int(p["egid"]), (0.0, year))
        out[int(p["egid"])] = (old[0] + power, min(old[1], year))
    return out
