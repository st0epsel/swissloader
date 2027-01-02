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
| Rock with a structure | Pictures of rock alone look like a carpet. Crags from noise in four sizes, each with a direction of its own (ribs, ledges, blocks), catch light and shade; cracks between them end somewhere. Streaks of water, some ochre, plants on ledges where the photo is green. Each size fades when it gets smaller than a few pixels. Regular beds were tried first: every one is bright above and dark below, so a wall gets stripes. [Noise in place of a pattern](https://wiki.flightgear.org/Procedural_Texturing) doesn't | done |
| Rock pictures in irregular pieces | A picture of layered rock that repeats every 7 m joins its layers to stripes across a whole wall. In its place: pieces of irregular outline, each from another place of the picture and tilted by up to 20°. Two sets of pieces take turns, and each changes its place only where the other one covers it, so ordinary texture reads are enough. With explicit gradients the same cost up to 40 % more time per frame | done; no measurable cost |
| Walls as measured, without bars | A vertical wall is one or two points of the 2 m grid wide and a few pixels of the photo. Where it runs across the grid, it turns into a staircase, seen as upright bars. The renderer takes direction and colour of walls from a coarser level, at places that wander with the height; the shape stays as measured. Smoothing the shape too made walls even (0.4 -> 0.1 m) but took a fifth to a third of their fine relief. Fine tiles for all walls would add 115 to 340 MB to a landscape of 105 MB | done |
| One light for all levels | The tree pictures store colour and direction of the surface, not finished light. Mesh and picture then use the same formula | done |
| Everything from one sky | Picture, sun, light from all sides, haze and reflections come from the same photographed sky ([Poly Haven](https://polyhaven.com)) | done, three skies |
| Haze | Distance turns things blue-grey, in the colour of the sky at the horizon in that direction; denser in the valley | done |
| Colour from the photo | Grass and ground take the colour of the aerial photo, so there is no visible border where they end | done |
| Woods go on outside the area | Beyond its edge there was only a photo on a coarse mesh. Now real single trees stand there out to 5 km from the middle, drawn as pictures. All of them near the edge, then fewer, wider and brighter ones, lower at the end until the photo takes over. The idea is that of [Bruneton and Neyret](https://doi.org/10.1111/j.1467-8659.2012.03016.x): single trees near, a surface with the same mean look far away | done; 34,000 and 91,000 trees in the two landscapes |
| One range of depths for everything outside | The horizon and its trees share the last thin part of the depth range, on a logarithmic scale. So hills out there hide the trees behind them, and nothing covers the area | done |
| Meadows from afar | Blades end after 60 m, and the photo alone is flat. Added: the photo's own contrast, stronger; bumps and lighter, drier and lusher patches of 4.5 to 170 m. Each size fades when it gets smaller than a few pixels, so nothing swims or flickers. [Noise in place of tiles](https://wiki.flightgear.org/Procedural_Texturing) doesn't repeat | done |
| Light on blades | Seen from the side a meadow is brighter (tips), from above darker (shade between blades), and against the sun it glows | done, by eye |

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
| Weather-beaten conifers | Single conifers in rough places grow crooked, with gaps, longer boughs on the lee side and a blunt or forked top. The risk adds up from: no neighbours that break the wind, a ridge, height from 1500 m to the upper limit of trees, slopes of 35 to 60° where snow creeps, and little soil; a closed stand shelters ([stone pines at the limit of trees](https://mdpi.com/1999-4907/10/9/744)). They aren't made lower: the measured heights are so already, about 13 m with much room against 25 m in a stand | done; limits by eye |
| Forest floor only in woods | Below single trees and small groups the meadow goes on; the brown floor needs closed crowns in much of the ground 20 m around | done |
| No black shadows in the photo | Shadows of single trees that are left in the coarse photo of open ground are lifted to the usual colour around; the renderer draws its own shadow there | done |
| Even ground below closed woods | Nobody sees it. Evened out over 4 m, it moves by 0.2 m on average and needs 5 to 8 % fewer triangles in the two landscapes, 35 % fewer in a landscape full of woods. More brings little: at 8 m it moves by up to 2.5 m. Roads and slopes above 50° stay. The files don't get smaller, their grid is fixed | done |
| Maps of density, not lists | As in [Horizon Zero Dawn](https://www.guerrilla-games.com/read/gpu-based-procedural-placement-in-horizon-zero-dawn): kind of ground, slope, height and distance to roads give the probability of each thing | in part; step 3 |
| Same input, same result | Everything random comes from the seed | done |
| Effort where one flies | Full detail near the course, less beside it | step 3 |
| Nothing impossible | No tree in a house, no grass on a road, no fir in water: checked after placing | in part; step 3 |
| Trees on steep ground | Above 50° the stem leaves the ground at a right angle and turns upwards on a curve (Bézier). The steeper, the lower the tree: from 45° on, down to 40 % of its height at 78°. Conifers begin their crown higher there | done, in all levels and shadows |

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
| Room for traffic | Up to 6 m above all streets and paths, and 0.3 m beside them, no tree reaches in. A conifer too close gets lower, and narrower with it, down to half its height; if that isn't enough it is left out. The crowns of other trees begin higher, up to 60 % of their height, then they get narrower, down to 65 %; what still doesn't fit is left out. Higher up crowns may close over the street | done, in the preview, all levels, shadows and the strike detection |
| Kind of bare ground | The habitat map says rock, scree, ice or growth; colour decides how much of it is bare, slope what holds there. Without the map colour, slope and drawn rock decide | done: no more green streaks on rock that the photo shows slightly green |
| Masts and cables | The federal map gives both ends of each cable. Each bar or wire is a strip facing the camera that never gets thinner than a pixel, only fainter, so that wires don't break up into dots | done; the sag is a usual value, the map only has the straight line |
| Hue of steep rock | A wall is only a few pixels wide in the photo, but these show its bands, ochre and plants. They are divided by the brightness of the wall around them and balanced so that well-lit rock is grey; green counts only where it is clearly a plant. In deep shade and under trees the rock around counts | done |
| Stretched rock | Where trees or deep shade hide steep rock, the colour comes from well-seen rock around, from near to far. Close up, textures are laid on from three sides | done; grass on steep ground can still look stretched |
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
