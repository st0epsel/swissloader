"""What is publicly known about each house: the Federal Register of Buildings and Dwellings
(Federal Statistical Office, through geo.admin.ch). Free to use, the source has to be named."""

from __future__ import annotations

import numpy as np

from . import atlas
from .swisstopo import Store

SOURCE = "Bundesamt für Statistik, Eidg. Gebäude- und Wohnungsregister"
LAYER = "ch.bfs.gebaeude_wohnungs_register"
STANDS = 1004
YEARS = dict(zip(range(8011, 8024), (1900, 1932, 1953, 1965, 1975, 1983, 1988, 1993, 1998, 2003,
                                     2008, 2013, 2020), strict=True))  # fmt: skip
FIELDS = ("east", "north", "door_east", "door_north", "floors", "use", "year", "egid")


def entries(store: Store, east: float, north: float, size: float) -> np.ndarray:
    """One row for each entrance in a square: FIELDS. Not a number where it isn't known; the
    entrance only where it isn't just the middle of the house."""
    rows = {}
    number = lambda v: np.nan if v in (None, "", "-") else float(v)
    for p, _ in atlas.found(store, LAYER, east, north, size):
        if p.get("gstat") != STANDS or p.get("gkode") is None:
            continue
        x, y, a, b = (number(p.get(k)) for k in ("gkode", "gkodn", "dkode", "dkodn"))
        if not np.hypot(a - x, b - y) > 0.5:
            a = b = np.nan
        year = number(p.get("gbauj"))
        if np.isnan(year):
            year = YEARS.get(p.get("gbaup"), np.nan)
        rows[p["egid"], p.get("edid")] = (
            x,
            y,
            a,
            b,
            number(p.get("gastw")),
            number(p.get("gklas")),
            year,
            number(p["egid"]),
        )
    return np.array(list(rows.values()), float).reshape(-1, len(FIELDS))
