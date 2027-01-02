# maploader

Makes landscapes for AircraftSim from open geodata: 3 × 3 km around a place in Switzerland, with mountains out to 40 km. A program of its own: the simulator doesn't import it, and it doesn't import the simulator. They only share a [file format](docs/format.md).

**State:** makes and shows landscapes. The course editor and the simulator's side are open, see the [plan](docs/plan.md).

```bash
uv sync
uv run maploader piece buergenstock     # make it: one to two minutes, the first time longer
uv run maploader show buergenstock      # http://localhost:8010
uv run maploader check buergenstock     # are all files there and valid?
uv run pytest
```

`--at EAST,NORTH` (LV95) chooses another place, `--replace` overwrites an existing landscape. `--host 0.0.0.0` lets a browser on another computer open the page; then everybody in the network can. Results go to `landscapes/`, or to `--out` or `MAPLOADER_OUT`. Downloads (about 0.5 GB for the first landscape) go to `.cache/`. Git ignores both.

**Not yet general:** the route is a fixed loop around the middle, made for the Bürgenstock; elsewhere it only avoids what is in the way.

Landscapes made before format 4 don't open any more; make them again with `--replace`.

## Folders

| | |
|---|---|
| `src/maploader/` | `swisstopo.py`, `atlas.py`, `register.py`, `cover.py`, `looks.py`: downloads. `build.py`, `buildings.py`, `homes.py` (doors, storeys, windows, roofs), `streets.py`, `solar.py` (panels on roofs), `horizon.py`, `skies.py`: make the landscape. `filters.py`: finds out from height and photo what the ground is and what grows there. `format.py`: writes and checks it |
| `viewer/landscape/` | draws a landscape; only needs three.js. AircraftSim will use a copy |
| `viewer/` | the preview |
| `docs/` | [format](docs/format.md), [tricks for speed and looks](docs/tricks.md), [plan](docs/plan.md) |

## What is real and what is invented

| Part | Real | Invented |
|---|---|---|
| Ground | shape (0.5 m grid along the course, 2 m elsewhere), colour (photo, with sun and shadow taken out) | colours under trees and houses and on steep rock, where the photo is stretched: from the rock around; fine texture, grass; bumps of rock smaller than about 1 m |
| Kind of ground | woods, lakes, lanes and trails of the base map; rock of the national map; rock, scree, soil and snow from slope and photo | boulders, ferns; bushes where the surface model shows no low growth |
| Trees | place, height, density; colour (photo); share of conifers in woods (10 m cells); conifer or not for most single trees | shape; which tree of a wood is a conifer is estimated from its colour and shape |
| Houses | walls and roofs, colour of the roofs (photo); number of floors, use, year and entrance where the federal register has them; where there is no model, outline (map) and height (surface model) | windows, garages, blinds, dormers, colour and material of the walls, kind of tiles, roof thickness, chimneys; doors and floors that the register lacks |
| Streets and paths | course, paved or not (base map); width where the photo shows it; colour (photo) | width elsewhere (by class); structure, mended places, dashes in the middle of main roads |
| Solar panels | which house has them, power and year (register of power plants); their place, where the photo shows them (about 7 of 10) | their place, where the photo doesn't show them: on the sunniest side |
| Kind of rock | geological map 1:25 000 | which texture stands for which rock; under loose ground the nearest rock |
| Distance | shape (40 m grid), colour, lakes | — |
| Sky | photographs, but not of this place | — |

The same seed always gives the same landscape.

## Sources

- **Terrain, surface model, photo, houses, trees, base map:** © Bundesamt für Landestopografie swisstopo. Free to use, the source has to be named; the page shows it.
- **Floors, use, year and entrance of houses:** Federal Register of Buildings and Dwellings (Federal Statistical Office), through geo.admin.ch; all of Switzerland. Without it, rules decide.
- **Kinds of rock:** swissGEOCOVER2D (swisstopo). **Single trees:** Habitat Map of Switzerland (FOEN). **Solar plants:** electricity production plants (SFOE). All through geo.admin.ch; if one can't be reached, rules decide.
- **Share of conifers:** National Forest Inventory (WSL, BAFU), through geo.admin.ch.
- **Skies, textures and plants:** [Poly Haven](https://polyhaven.com), CC0.
