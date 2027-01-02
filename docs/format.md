# Landscape format, version 5

The interface between the map loader and AircraftSim. The loader writes a folder; the simulator reads and draws it. `maploader check NAME` tests a folder ([format.py](../src/maploader/format.py), only needs NumPy, so the simulator can use a copy).

## Rules

- A landscape is a **folder** `<name>/` with `landscape.json` and files next to it, no folders inside. It is moved or packed as a whole.
- **Coordinates:** metres `east`, `north`, `up` from the origin in the middle of the area. North is grid north. `place` says where the origin is on earth.
- **Files with numbers** are little-endian, without a header: `.f32` (float32) or `.u8` (uint8). Rows of a grid go from south to north, values in a row from west to east.
- **What can be hit is in the file.** A program that draws may add only what can't be hit, like grass.
- An unknown field is an error, an unknown `format` too. A change that old programs can't read raises `format`.
- `revision` is a fingerprint of everything. Recordings and race times refer to it.

## landscape.json

| Field | Meaning |
|---|---|
| `format`, `name`, `title`, `seed` | 5; the folder's name; for the menu; of everything random |
| `sources` | has to be shown on the screen |
| `place` | `crs`, `east`, `north`, `altitude` of the origin |
| `size` | side of the square area |
| `sun` | direction to the sun in the aerial photo: east, north, up |
| `area` | the whole area, coarse |
| `tiles` | fine tiles on top of it |
| `horizon` | distant terrain, or `null` |
| `streets` | picture of distances to the edges of streets |
| `stones` | kinds of rock |
| `habitat` | kinds of ground in the habitat map |
| `skies` | skies whose sun fits the photo |
| `tables` | lists of things: `file`, `count`, `columns` |
| `tree_kinds` | how each kind of tree is grown: `shape`, `seed`, `tall`, `tint`; `worn` (optional): weather-beaten, crooked and with gaps |
| `meshes` | triangles, three rows each: `file`, `count`, `columns`, `solid` |
| `models` | shapes for tables of the same name: `file`, `vertices`, `indices`, `picture`, `solid` |
| `textures` | close-up textures with their mean colour (linear); files `<name>.jpg`, `<name>_n.jpg` |
| `course` | the line for which the fine tiles were made, with `clear`: its smallest distance from trees and houses; `null` if it was made for the gates of a map |
| `preview` | `true` in a preview, which has only `format`, `name`, `size`, `place`, `sources`, `area` with `heights` and `photo`, `tree_kinds`, and the tables and meshes `trees`, `masts`, `cables` and `houses`; no tiles, no horizon |
| `revision`, `files` | fingerprint; length of every file |

**`area`:** `heights` every `step` metres (`f32`, *n* × *n*, *n* = size / step + 1). `ground` on the same grid: `u8` × 4, the shares of grass, gravel, woods and rock. `cover` on the same grid: `u8` × 4, the shares of scree, soil and snow, and how much of the sky trees leave open. `water` on the same grid: `u8`, or `null`; the terrain there is the water's surface. `photo`: a picture of the whole area, north up.

**`tiles`:** `size`, `step`, `ground_step` and `photo_step` hold for all tiles in `list`. Each has `at` (column from the west, row from the south, from 0), `heights`, `ground`, `cover` and `photo` like the area. Where there is a tile, its heights count, otherwise those of the area. At the outer rim of the fine part both agree. The loader makes tiles of 100 m, in any arrangement; the last columns and rows of a tile are the first ones of its neighbour.

**`horizon`:** `spokes` × `rings` points between the radii `inner` and `outer`, which grow by the same factor from ring to ring. `heights` (`f32`, ring by ring from the inside, spokes clockwise from north) already contain the curvature of the earth. `seen` (`u8`) is 0 where a point can't be seen from the area. `photo` has the same layout: clockwise from left to right, outwards from bottom to top. `water` with `width` and `height`, or `null`.

**`streets`:** `picture` covers the area, north up, one pixel for `step` metres. Red is 128 + `edge` × distance to the edge in metres, positive on the street. Green is 0 on unpaved ways; on paved ones it is above half and swings along the street, for dashes. Blue is 128 + `middle` × distance from the middle line in metres, 255 where there is no line.

**`stones`:** `kind` (`u8`, one value for `step` metres, rows from south to north) is a number in the list `kinds`. Each has a `name`, three textures (`rough` face, face with `beds`, `grain` from near) and `bedded`, how much it shows beds (0 to 1).

**`habitat`:** `kind` like that of `stones`. Each of its `kinds` has a `name`, and what its grass is like: `dry` (-1 to 1) and `tall` (1: a meadow).

**`skies`:** `picture` is the upper half of the sky, clockwise from left to right, zenith at the top. Its left edge points to `turn` (radians clockwise from north), and white means the brightness `white`. `sun`: direction. `beam`: light of the sun on a surface facing it. `light`: light of the rest of the sky and of the ground as spherical harmonics up to the second order, for `east north up`, so that a surface shines with colour × (`light` + `beam` / π × cosine). `haze`: colour at the horizon in 32 directions clockwise from north. `shadows`: strength of the clouds' shadows.

**Tables**

| Table | Columns | Solid as |
|---|---|---|
| `trees` | `east north up height kind turn wide trunk crown tone warm` | vertical cylinder of radius `trunk`; whether the crown (radius `crown`) counts is up to the simulator |
| `stems` | `tree east north rise` | – |
| `beyond` | as `trees` | not at all, only drawn |
| `masts` | `east north up height kind heading reach marked` | vertical cylinder; wider for stacks |
| `cables` | `east north up to_east to_north to_up sag kind marked` | the hanging curve below |
| `rock`, `fern`, `shrub` | `east north up size turn tilt` | `rock`: its model; the others not |

`turn` is in radians, counter-clockwise seen from above. `wide` stretches a tree sideways. `tone` is its brightness against others of its kind (1: the same), `warm` its colour from bluish (below 0) to yellowish (above 0).

`stems` (may be missing) belongs to trees on ground steeper than 50°. Their stem leaves the ground at a right angle and then turns upwards. `east north up` in `trees` is then the axis of the upright part at the height of the foot, so the vertical cylinder still holds. `tree` is the row in `trees` (from 0), `east north` the way from this axis to the foot, `rise` the height by which the right angle climbs on this way [m]. If `east` and `north` are both 0, the stem is straight and the tree stands by a street: its crown, and everything else above the bare stem, is squeezed into the part above `rise` [m], that is, height y of the usual shape goes to rise + (1 − rise / height) y.

`beyond` (may be missing) are trees outside the area, out to 5 km from the middle, standing on the mesh of the horizon. With distance fewer and wider ones stand for all.

`masts` stand at `up` (their foot). `kind`: 0 wooden pole, 1 steel pylon, 2 support of a cableway, 3 mast, 4 stack, 5 crane, 6 wind turbine (its height is that of the highest tip of a blade, `reach` the radius of the rotor, so the hub is at height − reach; `heading` is where the rotor looks). `heading`: along its cables, radians clockwise from north. `reach`: jib of a crane, blade of a turbine [m], 0 if not known. `marked` is 1 if it is painted or hung with balls as a warning.

`cables` run from `east north up` to `to_east to_north to_up`. At the share *t* of the way a cable hangs 4 × `sag` × *t* × (1 - *t*) below the straight line. `kind`: 0 power line, 1 cableway, 2 other. This is the middle; the single wires lie beside it.

**Meshes** `houses` (detailed) and `around` (coarse) have the columns `east north up`, `u v` in metres, `material`, `house` and `paint`. There are no normals: every triangle is flat. `material`: 0 wall, 1 wood, 2 roof, 3 window, 4 white, 5 shutter, 6 stone, 7 gravel, 8 garage door, 9 house door, 10 solar panels. `house` is a row in the table `styles`.

`paint` on a wall is 0, or windows to be painted on it: columns + 512 × storeys + 32768 × (lowest storey + 4). Column *c* lies between *c* and *c* + 1 times `pitch` along `u`; `v` counts from the level of the door. `paint` on a window is its look (0 to 9) × 1,000,000 + height × 1000 + width, both in cm. On solar panels `u v` count panels; `paint` is 1 for old blue ones, plus 2 for lying ones.

**`styles`**, one row for each house: `storey` height, `pitch` from window to window, `wide`, `high` and `sill` of the windows [m]; `blinds` (0 none, 1 shutters, 2 slats); `front` (0 plain, 1 windows, 2 glass); `base`, the height above which walls are wood; `wall_red wall_green wall_blue`; `seed` (0 to 1); `roof_red roof_green roof_blue` (linear); `roof` (0 clay, 1 old clay, 2 grey, 3 slate, 4 metal).

## Courses

Gates, own objects and laps stay in a map file of the simulator with `"landscape": "<name>"`, so several courses can share one landscape. Its gates get a `look`, and the course can choose a `sky`. The simulator knows `landscape`; `look` and `sky` aren't used anywhere yet.

The heights of the gates count from the origin of the landscape, not from the ground below them. They can be negative. `tilt` of a gate are the degrees by which the way through it climbs (negative: falls); the gate leans with it.

## Changes

- **5:** `masts` and `cables`; `habitat`.
- **4:** `stones` with textures `stone_…`; solar panels.
- **3:** `streets`; table `styles`; other columns and materials for houses; textures `asphalt` and `roof_…` in place of `tiles`.
- **2:** `cover` for the area and each tile, `tone` and `warm` for trees, colour of roofs, textures `cliff`, `scree`, `soil` and `snow`. Later, without a new number because readers can ignore them: the tables `stems` and `beyond`.
