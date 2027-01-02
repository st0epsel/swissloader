# Tricks for a large, good-looking and fast landscape

The goal: 60 pictures per second on a laptop, good from 1 m above the grass to the mountains 40 km away. The column "State" says what exists today; steps refer to the [plan](plan.md).

**The rule behind all of them:** effort in proportion to the size on the screen. Every step between levels has to be invisible, otherwise the eye notices the trick and not the landscape.

## Draw less

| Trick | How | State |
|---|---|---|
| Only what the camera sees | Everything is sorted into cells. A cell outside the four sides of the camera's view is skipped as a whole, then single trees are tested | done: ground, trees, plants, horizon |
| Grass only ahead | The patch of grass lies in front of the camera, not around it: about half the blades for the same reach | done |
| Hidden behind hills | Once per picture a skyline is computed from the terrain on the processor: for each direction the steepest angle up to each distance. Cells whose top is below it are skipped | done. In 8 test views no pixel changed, with 10 to 88 % fewer distant trees |
| Never visible | The loader computes which distant slopes can be seen from anywhere in the flying area. The others aren't in the file | done: 26 % of the distant slopes are left out |
| Hidden behind houses and trees | Occlusion queries of the graphics card arrive a picture late, and three.js only offers them with WebGPU ([forum](https://discourse.threejs.org/t/in-three-js-have-occlusion-culling/15076.md)). Hills hide far more here | not planned |
| Fewer draw calls | Copies of a shape in one call (instancing) | done |
| Shadows only once | Nothing that casts a shadow moves, so one large shadow picture is drawn at the start | done with two pictures: a fine one around the camera, and a coarse one of the area |
| Shadows ahead of time | The next fine shadow picture is made for where the camera will be (from its speed), in a spare picture, about 0.25 million triangles in each frame. Before, all came in one frame: up to 7 million | done |
| Nothing handed over in flight | three.js hands a thing to the graphics card when it first comes into view. While loading, a corner of everything is drawn once | done |
| Fewer pixels | The sharpness follows the frame rate | done, not yet tried on a real graphics card |

## Simpler with distance

| Trick | How | State |
|---|---|---|
| Terrain in pieces | Each piece leaves out points with distance (fine tiles 1, 2, 4, 20; the others 1, 5, 25). Skirts at the edges hide the gaps between levels. [CDLOD](https://github.com/tschie/terrain-cdlod) and [clipmaps](https://hhoppe.com/geomclipmap.pdf) blend levels smoothly, for more effort | done, without blending |
| Far mountains as a wheel | One mesh of rings and spokes around the area. Cells grow with distance, so all look equally large. One draw call | done |
| Painted horizon | A picture on a cylinder. Cheaper, but it doesn't move against the foreground: over 3 km of flight a mountain 10 km away should turn by 17°. The wheel costs little and moves correctly | not used |
| Curved earth and refraction | Lowers a mountain at 40 km by 109 m | done, in the file |
| Trees: mesh, simpler mesh, picture | Between two levels, one shows the pixels that the other leaves out, over 14 to 30 m, so nothing jumps | done |
| Pictures from several sides | 8 directions and 2 heights for each tree, two neighbours mixed. [Octahedral pictures](https://discourse.threejs.org/t/a-forest-of-octahedral-impostors/85735) have more views, for more memory | done |
| Grass: fewer but wider blades | [Ghost of Tsushima](https://gdcvault.com/play/1027214/) is reported to do the same | done, two levels |

## Look the same near and far

| Trick | How | State |
|---|---|---|
| One light for all levels | The tree pictures store colour and direction of the surface, not finished light. Mesh and picture then use the same formula | done |
| Everything from one sky | Picture, sun, light from all sides, haze and reflections come from the same photographed sky ([Poly Haven](https://polyhaven.com)) | done, three skies |
| Haze | Distance turns things blue-grey, in the colour of the sky at the horizon in that direction; denser in the valley | done |
| Colour from the photo | Grass and ground take the colour of the aerial photo, so there is no visible border where they end | done |

## No flicker

| Trick | How | State |
|---|---|---|
| Leaves don't get thinner with distance | Smaller versions of a cut-out picture lose their leaves ([Castaño](https://www.ludicon.com/castano/blog/articles/computing-alpha-mipmaps/)). The share is raised again with each level | done |
| Soft leaf edges | The edge covers part of a pixel's samples (alpha to coverage) in place of all or nothing | done |
| No shadow picture on leaves | Moving leaves run through a fixed shadow picture and flash. In its place each leaf knows how deep it is inside the crown | done |
| Leaves must not make the image see-through | A partly covered leaf edge also wrote its share into the transparency of the whole image, so the light page background shone through as sparkling dots. Now this share stays as it is | done: half as many pixels that jump between two pictures |
| Averaging over several pictures (TAA) | Very smooth, but smears at racing speed | not planned |

## Place things believably

| Trick | How | State |
|---|---|---|
| Maps of density, not lists | As in [Horizon Zero Dawn](https://www.guerrilla-games.com/read/gpu-based-procedural-placement-in-horizon-zero-dawn): kind of ground, slope, height and distance to roads give the probability of each thing | in part; step 3 |
| Same input, same result | Everything random comes from the seed | done |
| Effort where one flies | Full detail near the course, less beside it | step 3 |
| Nothing impossible | No tree in a house, no grass on a road, no fir in water: checked after placing | in part; step 3 |

## Learn from the data ([filters.py](../src/maploader/filters.py))

Rules for any place; nothing is set by hand for one landscape. Tried on eight places drawn at random.

| Trick | How | State |
|---|---|---|
| Where the sun stood | The direction whose computed light and shadow fits the photo best | done |
| Photo without sun and shadow | The photo is divided by the computed light. How much light is left in shade is measured at the borders of shadows. Photos are put together from several flights, so ground that is blue and dark also counts as shade | done; deep shade keeps little detail |
| What stands on the ground | Surface model minus terrain: height, density and gaps of the woods, low growth, trees that the list lacks (a fifth to a third of all) | done; no trees above 2400 m, where only errors are left |
| Conifer or not | The forest inventory knows the share in cells of 10 m, the habitat map most single trees. Which tree of a wood it is follows from colour and shape, learnt for each landscape; the share stays | done |
| Kind of rock | The geological map names it; seven kinds have their own textures, beds and usual colour. The colour itself comes from the photo | done |
| Solar panels | The register knows house and power, so the number of panels. Panels are laid on the roof as a grid; the photo decides where it is darkest and bluest | done: seen for 70 to 76 % of the plants. Without the register it would also see some on 3 of 10 houses that have none |
| Colour of each tree | From the photo at its crown | done |
| Kind of bare ground | Colour, slope and drawn rock give rock, scree, soil and snow | done |
| Stretched rock | Where a slope stretches the photo or trees hide the rock, the colour comes from well-seen rock around, from near to far. Close up, textures are laid on from three sides | done; grass on steep ground can still look stretched |
| Rougher rock | Terrain is smoother than rock. Its own roughness is measured from wave to wave and continued to smaller ones | done, two steps |
| Pieces of terrain by error | A piece is drawn coarser when nobody can see the difference | done |

## Houses and streets ([homes.py](../src/maploader/homes.py), [streets.py](../src/maploader/streets.py))

| Trick | How | State |
|---|---|---|
| Known before invented | The federal register gives floors, use, year and entrance; rules fill the gaps | done: 94 to 98 % of the houses in three places are in it |
| Village or city | Share of the ground under houses within 1 km²: 3.8 % (Obbürgen) counts as 0, 47 % (Zürich City) as 1. It shifts storey heights and decides between silo, skyscraper and glass front | done |
| Windows near and far | Real shapes in the middle 500 × 500 m; further out the shader paints them on the wall from one number | done |
| One row for each house | Colours and sizes are in a table that the shader looks up, not in every corner | done |
| Roofs | Structure from a sample at its real size, colour from the photo | done |
| Sharp streets from a small picture | The picture stores the distance to the edge, not the street, so the edge stays sharp close up | done; bridges still lie on the ground |
| Width of streets | Measured across the street in the photo where its edges are clear | done for 12 to 24 % of the pieces, the rest by class |
