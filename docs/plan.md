# From the test piece to landscapes of 9 km² with your own courses

## Context

The 300 × 300 m test piece at the Bürgenstock looks good, but ran at 24 fps, 15 when warm (measured before the last speed-up). You now want a separate map loader with its own repository, a fixed map format between the two programs, a faster renderer with a good distance and without flicker, and a loader that makes 3 × 3 km around any place, with gates.

**Goal:** pick a place, set a course, race there at 60 fps. It looks good from 1 m above the grass to the horizon.

**Your decisions**
- Order: format → renderer → loader.
- **You place, move, turn, add and delete gates yourself.** A proposed course is an optional start and never overwrites your gates.
- Gates are edited in the loader first, built so the simulator can get the editor later.
- Four gate types: fabric frame, inflatable arch, air race pylons, natural gates.
- Trees are always solid; slopes have real contact.

**Not in this plan:** slopes, crashes and racing inside AircraftSim (step 4 below). That changes the physics core and gets its own plan once the frame rate is right.

## Who does what

| Part | Job |
|---|---|
| Map loader (`maploader`, own repository) | download, edit the course, decide what stands where, write a landscape folder and a map file |
| AircraftSim | the game: read both, draw, fly, collide, race; never needs the internet or the loader |
| Renderer | **one** folder of ES modules in AircraftSim (`viz/static/js/landscape/`) that only needs three.js. The preview of the loader uses it from there |

## State

| Step | State |
|---|---|
| 0 own repository | done, except for moving the folder and the first commit |
| 1 format | done, now version 5: [format.md](format.md), checked by `maploader check` and tests |
| 2 renderer | built; **waiting for the frame rate on a real graphics card** |
| 3 loader | done: any place in Switzerland, 1 to 5 km, fine along the course; preview and build as a library (`library.py`). The editor is the map maker of AircraftSim. Gate types as below are open; all gates are frames |
| 4 AircraftSim | done: renderer in the game, solid ground, trees, houses, wires and turbine towers, map maker with preview and build, tilted gates. Open: wind (turbines already turn, each at its own rate), weather, gliders |

Changed while building: the coarse part is one grid and one photo (0.73 m) instead of 140 tiles, with fine tiles on top. Lakes are a mask, because the terrain already contains their surface. The step 2 landscape is 3 × 3 km at once, so that the measured frame rate counts.

## Step 0: own repository

- `cli.py`: no more paths into AircraftSim. three.js comes from `viewer/vendor/`; results go to `landscapes/`, or to a folder set with `--out`.
- First commit only when you ask for it. You create the GitHub side.
- **You move the folder**, because I can't write outside AircraftSim. Until then I work where it is:
  ```
  mv ~/AircraftSim/maploader ~/maploader
  cd ~/AircraftSim && git reset -q -- maploader
  ```
  Then `/add-dir ~/maploader` here and `uv sync` there.

## Step 1: the format (`docs/format.md`, `src/maploader/format.py`)

- **Tiles of 250 m** in place of nested squares, 12 × 12 for 3 × 3 km. Along the course: heights every 0.5 m, photo 0.2 m. Elsewhere 2 m and 0.5 m. Everything at the finest would be 144 MB of heights and over 1 GB of graphics memory.
- **Everything that can be hit is in the file**, including kind, width and turn of each tree, which the viewer chooses at random today. The renderer only invents what can't be hit, like grass.
- **Course = AircraftSim's map file** (`sim/maps.py`: `gates` with `at`, `heading`, `size`, plus `laps`), with two new fields: `landscape`, and `look` for each gate. Several courses can share one landscape.
- The landscape stores the course line its detail was made for. Moving a gate a little needs nothing; far away, the program says that the ground there is still coarse.
- **Sky:** the landscape stores the direction of the sun in its photo (`sun`) and the skies that fit, each with picture, light and haze colours. The course can choose one (`sky`), otherwise the first counts. For new places the loader estimates the sun from light and shadow in the photo (done); you can correct it in the preview.
- **Water** is stored as outlines with a level, so that the lake can reflect.
- `maploader check NAME`: lengths, missing files, impossible values, fingerprint.
- `piece.py` writes the test piece in this format.

## Step 2: the renderer, on the test piece

Each point is measured before and after (triangles, draw calls, pictures from the same places). Details: `docs/tricks.md`.

1. **Measure first:** key M also shows the card's name and 95 % value. You run it once, warm, as the starting point.
2. **Sky and light** (new `sky.js`; replaces the gradient in `main.js`). Comes early, because it sets the light for all that follows. **One source for everything:** picture, sun, light from the sky, haze and reflections all come from the same sky, so they always fit together.
   - **Photographed skies** from Poly Haven (CC0). It has 59 without ground ("puresky"), made for exactly this. Start with three: clear, fair-weather clouds, thin overcast.
   - **The sun has to fit the aerial photo**, whose shadows can't be changed. The sky is turned until its sun stands in the photo's direction, and only skies with a similar sun height (within about 8°) are offered. In the test piece the sun is set at 50°; `kloofendal_48d_partly_cloudy` was taken at 48°. So no sunset over a photo taken at noon.
   - **Haze takes the sky's colour at the horizon in that direction**: brighter towards the sun, bluer away from it. It gets denser in the valley and thinner above. This is what makes mountains at 5, 15 and 40 km look far apart.
   - **Cloud shadows** drift slowly over terrain, grass and trees: one large soft picture, looked up once per pixel. Off with a clear sky.
   - **The lake reflects** the sky, with small waves, more strongly at a flat angle, and glitters towards the sun. Mountains only as a dark band at the shore, no second drawing of the scene.
   - **Sharp enough:** 8192 pixels all round (23 per degree), upper half only, about 70 MB of graphics memory; 4096 as the choice for weak cards. Drawn last, only where nothing covers it, so it costs little.
   - Clouds stand still. Volumetric clouds would move and could be flown through, but cost several milliseconds per picture, which we don't have.
3. **Flicker of near trees** (`trees.js`, `looks.py`): keep the share of leaves constant in the smaller versions of the leaf picture, sharpen edges to one pixel, store shade inside the crown with the leaves in place of the fixed shadow picture.
4. **Distant trees like near ones:** their pictures store colour and surface direction and get the same light as the meshes. 8 directions in place of 1, soft transition in place of the jump at 45 m.
5. **Camera cone** (`instances.js`): cells of 32 m first, then single trees; also for grass and distant trees, which are always drawn today.
6. **Hidden behind hills:** a skyline from the terrain, once per picture. Not for single trees and houses: too little gain.
7. **Distance:** tiles get coarser with distance, with skirts against gaps. Beyond them real, coarse terrain out to 40 km as a wheel of rings (`horizon.py`), one draw call, without slopes that can't be seen from the area. A painted cylinder wouldn't move correctly: over 3 km of flight, a mountain 10 km away turns by up to 17°.

**Stop here until you measure 60 fps, warm.** If it isn't enough, performance goes on before step 3.

## Step 3: the loader

```
maploader new NAME --at EAST,NORTH    fetch 3 × 3 km and the horizon, quick coarse build
maploader edit NAME                   set the course in the browser
maploader build NAME                  final build with detail along the course, check, pictures
```

**Fetch** stores all downloads, so the rest works offline.

**Course editor** (new `viewer/course.js`; handles from three.js `TransformControls`, as in the simulator's `editor/view.js`):
- Click on the ground to add a gate; drag, turn, raise, resize, delete, change order and type. Undo and redo. View from above and at flying height.
- Heights count from the ground, so a gate follows the slope when moved.
- The course line is always shown (same curve as `sim/race.py` `course_line`) and turns red where it is nearer than 3 m to a tree, house or the ground.
- **"Propose a course"** is a button. With no gates it makes a whole one; otherwise it only fills in between the gates you select. It shows a preview that you accept or discard; undo brings everything back. It builds on `_route` in `piece.py`.
- Saved only with the button, to a file of its own per course. `build` never changes gates.

**Gate types**

| Type | Solid | Opening |
|---|---|---|
| Fabric frame, 1.5 to 5 m | poles, fabric, feet | rectangle |
| Inflatable arch, 5 to 15 m | tube; ropes and anchors kept out of the way | rectangle inside the arch |
| Air race pylons | two cones | between them, up to their top; nothing there to hit |
| Natural gate | the real trees, rock or house, plus flags | rectangle you place; the loader can suggest gaps |

Poles and feet follow the slope. What is drawn is what can be hit, so step 4 needs the same shapes in `sim/gates.py`.

**Build** follows rules, without tuning for a place:
- Kind of ground, slope, altitude, distance to roads, water and the woods' edge give the probability of each thing.
- Within 60 m of the course everything, to 250 m trees and houses in full, beyond that simple.
- Real trees and houses stay. Invented things never stand on roads, in water, in houses or in the course.

**So that it doesn't break:** every kind of data has a replacement if it is missing, and the report names it. Checks for floating houses, trees in houses or water, and holes. A page with pictures from every gate at three heights.

**Honest test of the rules:** I tuned the test piece by looking at this one place. So a village, a rocky alp and a lake shore are built with the same settings. Finished when all of them look right to you.

## Step 4: AircraftSim (own plan later)

Terrain in the physics core, trees and houses as obstacles in a grid, the renderer in the viewer, `landscape` and `look` in `sim/maps.py`, the gate shapes, first race at the Bürgenstock. The design from the earlier plan stays: 64 × 64 height window as an argument, so changing maps never compiles again.

## Risks

- **Frame rate:** 15 fps to 60 is a factor of four, and 9 km² have about 20,000 real trees, 40 times the test piece. Hence the stop after step 2.
- **Rock faces** will look smoother than they are: height data has no overhangs.
- **I have no graphics card here.** I can check pictures and amounts, only you can check fps and flicker in motion.

## Verification

- **Automated tests** (new `tests/` in maploader, without network): format written, read and checked, damaged copies refused; same input gives identical files; trees stand on the ground; the course line equals the simulator's on stored examples; a proposal never changes your gates; missing data gives a valid landscape.
- **Sky:** pictures towards, across and away from the sun with all three skies; shadows of trees point the same way as those in the aerial photo; no visible edge between the farthest mountains and the sky. The test piece has no lake, so water is tried on a small piece at the shore.
- **Pictures** from fixed places before and after each renderer change; for flicker, the change between pictures of a slowly moving camera.
- **Editor:** driven in the test browser: add, move, turn, delete, undo, save, open again.
- **You:** fps and flicker after step 2, the editor and the three places after step 3.
- `ruff check` and `ruff format --check`. I bring `docs/plan.md`, `docs/tricks.md` and `docs/format.md` into line with this plan.
