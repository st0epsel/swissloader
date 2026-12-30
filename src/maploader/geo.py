"""Swiss coordinates (LV95, EPSG:2056) from earth-centred ones (WGS84, as in 3D tiles).

Formulas: swisstopo, "Formulas and constants for the calculation of the Swiss conformal
cylindrical projection". Positions are good to a few centimetres, heights to about a metre:
the geoid is left out, so things are put on the terrain afterwards.
"""

from __future__ import annotations

import numpy as np

SHIFT = np.array([-674.374, -15.056, -405.346])  # WGS84 -> CH1903+ [m]
A, E2 = 6377397.155, 0.006674372230614  # Bessel 1841
LAT0, LON0 = np.radians(46 + 57 / 60 + 8.66 / 3600), np.radians(7 + 26 / 60 + 22.5 / 3600)
_E = np.sqrt(E2)
R = A * np.sqrt(1 - E2) / (1 - E2 * np.sin(LAT0) ** 2)
ALPHA = np.sqrt(1 + E2 / (1 - E2) * np.cos(LAT0) ** 4)
B0 = np.arcsin(np.sin(LAT0) / ALPHA)
_iso = lambda lat: (
    np.log(np.tan(np.pi / 4 + lat / 2))
    - _E / 2 * np.log((1 + _E * np.sin(lat)) / (1 - _E * np.sin(lat)))
)
K = np.log(np.tan(np.pi / 4 + B0 / 2)) - ALPHA * _iso(LAT0)


def lv95(ecef) -> np.ndarray:
    """East, north, height over the ellipsoid of CH1903+ [m] of points (n, 3)."""
    x, y, z = (np.asarray(ecef, float) + SHIFT).T
    p, lon = np.hypot(x, y), np.arctan2(y, x)
    lat = np.arctan2(z, p * (1 - E2))
    for _ in range(6):
        n = A / np.sqrt(1 - E2 * np.sin(lat) ** 2)
        h = p / np.cos(lat) - n
        lat = np.arctan2(z, p * (1 - E2 * n / (n + h)))
    b = 2 * (np.arctan(np.exp(ALPHA * _iso(lat) + K)) - np.pi / 4)
    i = ALPHA * (lon - LON0)
    l_ = np.arctan2(np.sin(i), np.sin(B0) * np.tan(b) + np.cos(B0) * np.cos(i))
    b_ = np.arcsin(np.cos(B0) * np.sin(b) - np.sin(B0) * np.cos(b) * np.cos(i))
    return np.stack([2.6e6 + R * l_, 1.2e6 + R * np.arctanh(np.sin(b_)), h], axis=1)


def rough_lonlat(east, north) -> tuple[float, float]:
    """Longitude and latitude in degrees, good to about a metre (to ask the catalogue)."""
    y, x = (east - 2.6e6) / 1e6, (north - 1.2e6) / 1e6
    lon = 2.6779094 + 4.728982 * y + 0.791484 * y * x + 0.1306 * y * x * x - 0.0436 * y**3
    lat = 16.9023892 + 3.238272 * x - 0.270978 * y * y - 0.002528 * x * x
    lat += -0.0447 * y * y * x - 0.0140 * x**3
    return lon * 100 / 36, lat * 100 / 36
