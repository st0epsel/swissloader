# maploader

Makes landscapes for AircraftSim from open geodata: 3 × 3 km around a place in Switzerland, with mountains out to 40 km. A program of its own: the simulator doesn't import it, and it doesn't import the simulator. They only share a [file format](docs/format.md).

**State:** makes and shows landscapes and flies along courses in the preview. The course editor and the simulator's side are open, see the [plan](docs/plan.md).

```bash
uv sync
uv run maploader piece buergenstock     # make it: one to two minutes, the first time longer
uv run maploader show buergenstock      # http://localhost:8010
uv run maploader check buergenstock     # are all files there and valid?
uv run pytest

uv run maploader fly meadow             # a course with its gates, http://localhost:8010
uv run maploader course meadow          # is it about as hard as the coast in AircraftSim?
```

`--at EAST,NORTH` (LV95) chooses another place, `--sun AZIMUTH,HEIGHT` the direction of the sun in its aerial photo (degrees; if missing, it is found out from light and shadow in the photo), `--replace` overwrites an existing landscape. `--host 0.0.0.0` lets a browser on another computer open the page; then everybody in the network can. Results go to `landscapes/`, or to `--out` or `MAPLOADER_OUT`. Downloads (about 0.5 GB for the first landscape) go to `.cache/`. Git ignores both.

**Not yet general:** only the middle 500 × 500 m have fine tiles, not a whole course, and the route there is a fixed loop, made for the Bürgenstock; elsewhere it only avoids what is in the way.

Landscapes made before format 2 don't open any more; make them again with `--replace`.

## Courses

Map files in `courses/`, each in one landscape. They are proofs of concept, to try things out.

| Course | Landscape | |
|---|---|---|
| `meadow` | `buergenstock` | around the valley meadow and the village; keeps all limits of the coast except for trees |
| `creux-du-van` | `creux-du-van` | drops over the rim into the rock bowl and climbs out again; falls by 17° there, more than the coast's 9° |

Since format 2 there are more trees, from the surface model. Some stand nearer to both lines than on the coast; at Creux du Van one crown reaches into the line. The gates aren't moved yet, so `maploader course` and its test complain.

The second landscape is made with

```bash
uv run maploader piece creux-du-van --at 2545450,1198100 --sun 108,45
```

## Folders

| | |
|---|---|
| `src/maploader/` | `swisstopo.py`, `cover.py`, `looks.py`: downloads. `build.py`, `buildings.py`, `horizon.py`, `skies.py`: make the landscape. `filters.py`: finds out from height and photo what the ground is and what grows there. `format.py`: writes and checks it |
| `viewer/landscape/` | draws a landscape; only needs three.js. AircraftSim uses a copy |
| `viewer/` | the preview |
| `courses/` | courses as map files |
| `docs/` | [format](docs/format.md), [tricks for speed and looks](docs/tricks.md), [plan](docs/plan.md) |

## What is real and what is invented

| Part | Real | Invented |
|---|---|---|
| Ground | shape (0.5 m grid along the course, 2 m elsewhere), colour (photo, with sun and shadow taken out) | colours under trees and houses and on steep rock, where the photo is stretched: from the rock around; fine texture, grass; bumps of rock smaller than about 1 m |
| Kind of ground | woods, lakes, lanes and trails of the base map; rock of the national map; rock, scree, soil and snow from slope and photo | boulders, ferns; bushes where the surface model shows no low growth |
| Trees | place, height, density; colour (photo); share of conifers in woods | shape; which tree is a conifer is estimated from its colour and shape |
| Houses | walls and roofs, colour of the roofs (photo); where there is no model, outline (map) and height (surface model) | materials, windows, doors, shutters, roof thickness, chimneys |
| Distance | shape (40 m grid), colour, lakes | — |
| Sky | photographs, but not of this place | — |

The same seed always gives the same landscape.

## Sources

- **Terrain, surface model, photo, houses, trees, base map:** © Bundesamt für Landestopografie swisstopo. Free to use, the source has to be named; the page shows it.
- **Share of conifers:** National Forest Inventory (WSL, BAFU), through geo.admin.ch.
- **Skies, textures and plants:** [Poly Haven](https://polyhaven.com), CC0.
