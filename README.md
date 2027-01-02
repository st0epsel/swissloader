# maploader

Makes landscapes for AircraftSim from open geodata: 3 × 3 km around a place in Switzerland, with mountains out to 40 km. The game flies without it: it only reads the finished folders, whose [format](docs/format.md) both know. It draws them, too; `maploader show` and `fly` use its renderer and need a copy of AircraftSim.

**State:** makes landscapes, with full detail along a course. AircraftSim's map maker calls it: *New map* → *Switzerland*, place gates, *Build*. What comes next is in the [plan](docs/plan.md).

```bash
uv sync
uv run maploader piece buergenstock     # make it: about three minutes, the first time longer
uv run maploader show buergenstock      # http://localhost:8010
uv run maploader check buergenstock     # are all files there and valid?
uv run maploader places                  # eleven small test places, and a table about them
uv run pytest

# into the game by hand, fine along the gates of one of its maps
uv run maploader --out ../AircraftSim/maps/landscapes piece buergenstock --course ../AircraftSim/maps/buergenstock.json --replace

uv run maploader fly meadow             # a course with its gates, http://localhost:8010
uv run maploader course meadow          # is it about as hard as the coast in AircraftSim?
```

`--at EAST,NORTH` (LV95) chooses another place, `--sun AZIMUTH,HEIGHT` the direction of the sun in its aerial photo (degrees; if missing, it is found out from light and shadow in the photo), `--size METRES` (1000 to 5000) its side, `--replace` overwrites an existing landscape. `--host 0.0.0.0` lets a browser on another computer open the page; then everybody in the network can. Results go to `landscapes/`, or to `--out` or `MAPLOADER_OUT`. Downloads (about 0.5 GB for the first landscape) go to `.cache/`. Git ignores both.

**Fine and coarse:** up to 100 tiles of 100 × 100 m are fine. With `--course FILE` they lie within 60 m of the course where it is less than 80 m above the ground, and around the start gate; without it, in the middle (600 × 600 m). Trees, houses, masts and cables are complete everywhere. Example: 83 tiles along a loop of the Bürgenstock took 217 s, 4.9 GB of memory and 212 MB on the disk.

Landscapes made before format 5 don't open any more; make them again with `--replace`.

A landscape of 3 × 3 km needs up to 5 GB of memory while it is made. Builds therefore wait for each other.

## For other programs

`maploader.library` has two functions; gates and heights count from the middle of the place, whose ground has height 0.

| | |
|---|---|
| `preview(east, north, size, folder, progress)` | terrain, photo, and trees, houses, masts and cables as simple shapes; 3 to 7 s |
| `build(east, north, size, gates, folder, progress, closed=…)` | the finished landscape |

`progress(share, text)` may raise an error to stop the work. A folder is replaced only when the new one is complete and valid. `maploader job` does the same for a program that runs it as a process: one line of JSON in, lines of JSON out (see `cli.py`, `job`).

## Test places

[tests/places.json](tests/places.json) lists eleven places of 1 km² all over Switzerland: lake and river shore, limestone and granite alps, an alpine creek, a pass without trees, and five kinds of woods. `maploader places` makes those that are missing in `landscapes/places/` and prints how steep and uneven they are and what grows there; `places NAME ... --replace` makes some of them again. Look at one with `maploader --out landscapes/places show NAME`. Changes of loader or renderer should look right in all of them, not only in the two large landscapes.

## Courses

Map files in `courses/`, each in one landscape. They are proofs of concept, to try things out.

| Course | Landscape | |
|---|---|---|
| `meadow` | `buergenstock` | around the valley meadow and the village; keeps all limits of the coast |
| `creux-du-van` | `creux-du-van` | drops over the rim into the rock bowl and climbs out again; falls by 13° there, more than the coast's 9° |

Their gates have a `tilt`: the degrees by which the way through climbs or falls. The line then goes up and down in one sweep and has no level piece in every gate.

The second landscape is made with

```bash
uv run maploader piece creux-du-van --at 2545450,1198100 --sun 108,45
```

## Folders

| | |
|---|---|
| `src/maploader/` | `swisstopo.py`, `atlas.py`, `obstacles.py` (masts, cables and wind turbines), `register.py`, `cover.py`, `looks.py`: downloads. `library.py`: what other programs call. `build.py`, `fine.py` (tiles along the course), `buildings.py`, `homes.py` (doors, storeys, windows, roofs), `streets.py`, `solar.py` (panels on roofs), `horizon.py`, `skies.py`: make the landscape. `filters.py`: finds out from height and photo what the ground is and what grows there. `beyond.py`: trees outside the area. `places.py`: the test places. `format.py`: writes and checks it |
| `viewer/` | the preview. What draws the landscape is in AircraftSim, `src/aircraftsim/viz/static/js/landscape/`. It is looked for in the installed package and in the folder beside this one; `--game FOLDER` or `AIRCRAFTSIM` names another |
| `courses/` | courses as map files |
| `docs/` | [format](docs/format.md), [tricks for speed and looks](docs/tricks.md), [plan](docs/plan.md) |

## What is real and what is invented

| Part | Real | Invented |
|---|---|---|
| Ground | shape (0.5 m grid along the course, 2 m elsewhere), colour (photo, with sun and shadow taken out) | colours under trees and houses and on steep rock, where the photo is stretched: from the rock around; fine texture, grass; bumps of rock smaller than about 1 m |
| Kind of ground | woods, lakes, lanes and trails of the base map; rock of the national map; rock, scree, ice, turf and meadows of the habitat map; the photo decides where ground is bare, the slope helps | boulders, ferns; bushes where the surface model shows no low growth |
| Trees | place, height, density; colour (photo); share of conifers in woods (10 m cells); conifer or not for most single trees | shape, also which conifers are weather-beaten; which tree of a wood is a conifer is estimated from its colour and shape |
| Houses | walls and roofs, colour of the roofs (photo); number of floors, use, year and entrance where the federal register has them; where there is no model, outline (map) and height (surface model) | windows, garages, blinds, dormers, colour and material of the walls, kind of tiles, roof thickness, chimneys; doors and floors that the register lacks |
| Streets and paths | course, paved or not (base map); width where the photo shows it; colour (photo) | width elsewhere (by class); structure, mended places, dashes in the middle of main roads |
| Solar panels | which house has them, power and year (register of power plants); their place, where the photo shows them (about 7 of 10) | their place, where the photo doesn't show them: on the sunniest side |
| Kind of rock | geological map 1:25 000 | which texture stands for which rock; under loose ground the nearest rock |
| Masts and cables | place, height, warning marks, which masts a cable joins (obstacles to aviation: mostly those above 25 m, or 60 m in towns, and many lower lines) | look, number of wires, sag; supports of cableways that the map leaves out |
| Distance | shape (40 m grid), colour, lakes | — |
| Sky | photographs, but not of this place | — |

The same seed always gives the same landscape.

## Sources

- **Terrain, surface model, photo, houses, trees, base map:** © Bundesamt für Landestopografie swisstopo. Free to use, the source has to be named; the page shows it.
- **Floors, use, year and entrance of houses:** Federal Register of Buildings and Dwellings (Federal Statistical Office), through geo.admin.ch; all of Switzerland. Without it, rules decide.
- **Kinds of rock:** swissGEOCOVER2D (swisstopo). **Single trees:** Habitat Map of Switzerland (FOEN). **Solar plants:** electricity production plants (SFOE). All through geo.admin.ch; if one can't be reached, rules decide.
- **Kinds of ground:** Habitat Map (FOEN). **Masts and cables:** obstacles to air navigation (FOCA). Both through geo.admin.ch.
- **Share of conifers:** National Forest Inventory (WSL, BAFU), through geo.admin.ch.
- **Skies, textures and plants:** [Poly Haven](https://polyhaven.com), CC0.
