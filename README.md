# Lux

A general-purpose path tracer for NVIDIA cards, written from scratch with CUDA and OptiX. Its goal is to come as close as possible to the exact picture in very little time.

![Midday at a tiled pool: sunlight bent by water and glass](docs/pool.jpg)

*Midday at a pool, sunlight only: 0.31 seconds at 1920 × 1080 on one RTX 4090.*

![A glass flower hangs over a lake at night, with a city behind it](docs/lake.jpg)

*A lake at night, 1.9 million lamps and 5.2 billion triangles counting all copies: 0.97 seconds on the same card.*

Lux renders sunlight, sky and any number of lamps, on matte and coated surfaces, metal, clear and coloured glass, water and haze. It splits light into colours in prisms and draws the bright patterns that sunlight makes behind glass and under water. Both scenes above are in this repository, and so is the program that races them against [Cycles](https://www.cycles-renderer.org/), Blender's renderer.

Almost all of the code was written by Claude, Anthropic's AI model, directed by minosvasilias. The ideas in it are almost all other people's: [CREDITS.md](CREDITS.md) lists 46 earlier works.

Lux has no connection to [LuxCoreRender](https://luxcorerender.org/) (formerly LuxRender). It has no Blender add-on yet: scenes are Python files.

## The numbers

Both programs get the same scene, camera and card. "Error" is the distance to an exact picture, in the picture as it is shown; smaller is better. Loading is left out for both. You can repeat everything in this section with [`compare/race.py`](compare/race.py).

### Sunlight

![Four crops of the pool: Cycles after 0.4 and 55 seconds, Lux after 0.3 and 8 seconds](docs/pool_compare.jpg)

The pool at the top of this page, 1920 × 1080, on one RTX 4090, Blender 5.3:

| | setting | seconds | error | light missing |
|---|---|---|---|---|
| **Lux** | 16 samples | **0.31** | **20.4** | -4.4 % |
| | refining for 2 s | 1.9 | 14.7 | -2.7 % |
| | refining for 8 s | 8.0 | 10.3 | -1.9 % |
| | refining for 24 s | 23.9 | 6.7 | -1.3 % |
| **Cycles** | 16 samples | 0.4 | 136.4 | -24.3 % |
| | 256 samples | 3.7 | 80.7 | -15.9 % |
| | 1024 samples | 13.9 | 45.3 | -7.7 % |
| | 4096 samples | 55.1 | 27.5 | -3.6 % |

**After 55 seconds, Cycles is still further from the exact picture than Lux is after a third of a second.** That holds whichever program makes the exact picture.

This scene is judged by averages over 8 × 8 pixels. Even the exact pictures, 32,768 samples per pixel from each program, keep bright dots here, so single pixels say little. Cycles has an option for exactly this kind of light, "shadow caustics". On an earlier pool like this one it left out about 40 percent of the light under the waves, so it is not used here.

### Many lamps

![Three crops: Cycles after 1.7 seconds, Lux after 1.0 second, and the exact picture](docs/lake_compare.jpg)

The lake at the top of this page, 1920 × 1080, on one RTX 4090, Blender 5.3:

| | samples per pixel | seconds | error | light too much or missing |
|---|---|---|---|---|
| **Lux** | 104 | **0.97** | **35.4** | +4.9 % |
| | 416 | 3.4 | 27.4 | +0.2 % |
| | 1664 | 13.1 | 21.2 | +0.3 % |
| **Cycles** | 16 | 1.7 | 67.1 | -21.4 % |
| | 64 | 5.3 | 51.1 | -13.3 % |
| | 256 | 19.4 | 37.7 | -7.6 % |
| | 1024 | 75.8 | 27.5 | -5.3 % |

For this picture, Cycles needs about 26 seconds to come as close as Lux does in one: **26 times as long** (24 times if only Cycles' own exact picture is the judge). The exact pictures of the two programs differ by 0.06 percent in total light, so both really show the same scene.

Two other views, at 960 × 540, gave **45 times** (above the flower) and **33 times** (the glass waterfall). All tables are in [docs/race.md](docs/race.md).

Lux's one-second picture of the lake is about 5 percent too bright; the other two views are within about 1 percent. Cycles runs with settings that don't cut corners: no clamping, 64 bounces, light tree, Open Image Denoise. In the large city its usual shortcuts were tried as well, and came out further from the exact picture.

### In the large city

![A city at night with a glass flower, towers and an arch, seen from a terrace](docs/city.jpg)

The largest scene so far has 11.9 million lamps and 43.8 billion triangles counting all copies. It is far too large for this repository, so you can't repeat these measurements, only the ones above. On one RTX PRO 4500, at 1920 × 1080, for this one picture:

- After 1.94 seconds, Lux is as close to the exact picture as Cycles is after 85 seconds. That is **43 times faster for this picture**.
- That number depends on who makes the exact picture. Measured only against Cycles' own very long render, it is 29 times. Against Lux's own, it is 49 times. 43 is measured against the average of both.
- Three other views, at 960 × 540, gave 22, 28 and 14 times.
- The lead shrinks with time. If Lux gets 10 seconds instead of 2, it is 35 times.

![Three crops: Cycles after two seconds, Lux after two seconds, and the exact picture](docs/city_compare.jpg)

## Try it

You need Linux, an NVIDIA RTX card and Python 3.10 or newer. The lake uses 15 GB of the card's memory. With `--extra batch=1` it uses 8 GB and takes 1.3 seconds instead of 1. Tested on Ubuntu 24.04 with an RTX 4090, driver 595, CUDA toolkit 12.8, OptiX headers 9.1 and the Open Image Denoise 2.5.0 that comes with Blender 5.3.

```bash
git clone https://github.com/minosvasilias/lux && cd lux
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
```

Get the OptiX headers and Open Image Denoise. NVIDIA's headers have [their own licence](https://github.com/NVIDIA/optix-dev/blob/main/LICENSE.txt).

```bash
git clone --depth 1 -b v9.1.0 https://github.com/NVIDIA/optix-dev deps/optix-dev
curl -L https://github.com/RenderKit/oidn/releases/download/v2.5.0/oidn-2.5.0.x86_64.linux.tar.gz | tar xz -C deps && mv deps/oidn-2.5.0.x86_64.linux deps/oidn
```

Build the engine (half a minute), then build the scene and render it. The first start takes about a minute because the card's driver compiles the ray programs once.

```bash
bash engine/build.sh
python3 render.py
```

The picture is then in `out/lake_hero.png`. If your libraries are somewhere else, the variables at the top of [`engine/build.sh`](engine/build.sh) say where to look.

More to try:

```bash
python3 render.py pool                              # the pool in the sun
python3 render.py --view petals falls shore         # other places at the lake
python3 render.py --cam 0,500,40,0,700,200,18       # your own: camera x,y,z, target x,y,z, lens in mm
python3 render.py --spp 1000                        # more samples: slower and cleaner
python3 render.py pool --seconds 8                  # in the sun: keep refining for 8 seconds
python3 render.py --exact --spp 1024                # plain path tracing without smoothing, to check against
python3 render.py small                             # a tiny scene to copy from
python3 compare/race.py                             # the race against Cycles; needs Blender 5.x
python3 compare/race.py --scene pool                # the same in the sun
```

![Above the flower's petals](docs/petals.jpg)

## How it works

A path tracer follows light backwards: from the camera into the scene, bouncing until it finds a light. That is slow in two cases: when there are millions of lamps to choose from, and when sunlight arrives through glass or water, because a ray that starts at the pool floor almost never happens to leave through a wave exactly towards the sun.

For sunlight:

- **Light is also sent forwards.** Millions of light particles start at the sun, bend through water and glass, and are counted in small patches where they land. The camera's rays then read the patches (`engine/sun/`). The idea is photon mapping, from 1996.
- **Patches are as fine as the picture needs.** They are small where the light is sharp and much larger where it is even.
- **With more time, the light is measured again and again,** each round with new particles on a shifted grid, so the picture keeps coming closer to the exact one instead of stopping at the size of a patch. This is progressive photon mapping, from 2008.

For many lamps (`engine/lamps/`):

- **Lamps are sorted into a tree.** Every group knows how bright it is, where it is and which way it shines, so a point on a wall can pick a likely lamp in about ten steps instead of looking at millions (`live_ltree.*`).
- **One lamp and one bounce per matte point.** It is better to spend a ray on another sample of the pixel than on a better answer for this one (`live_wild*`).
- **Many small programs instead of one big one.** Rays that need the same work wait in a list and are handled together, which keeps the whole card busy (`live_wildw.cuh`).
- **Lamps seen in water and behind bent glass.** A single thin ray rarely hits a tiny lamp there. Lux treats the ray as a cone, about a pixel wide and wider after every curved surface, and collects the lamps inside it. We found nobody who has described this one before; its closest relatives are in the credits.
- **Smoothing that doesn't lose light.** Open Image Denoise removes the last grain, but it also swallows the light of tiny far lamps: about 8 percent of all light in the large city. Lux compares the picture before and after, and gives back what is missing (`restoreLight`).
- **Copies cost almost nothing.** The scene stores each window, leaf and lamp once, and says where it is repeated. Every copy can still have its own brightness, colour and lit rooms.

## Limits

- No skin, wax, hair or uneven smoke, and no image textures in this version.
- Sunlight and very many lamps are two programs so far, `lux_sun` and `lux`; `render.py` picks the right one. `lux` keeps copies apart, so a city fits in memory. `lux_sun` writes every copy out, so it suits scenes of up to some tens of millions of triangles.
- NVIDIA cards only. A picture of a scene the size of the large city needs up to 31 GB of memory.
- Single pictures only. A live version exists (32 milliseconds per picture in the large city), but it is a second engine that is not part of this repository.

## Your own scene

A scene is a Python file in `scenes/` with a function `build()`. Start from [`scenes/small.py`](scenes/small.py), which is a dozen lines long. Meshes are made with the functions in `kit/geo.py` and `kit/kit.py`, materials are in `kit/palette.py`, and `put()` places copies. If your geometry comes from somewhere else, `add(name, material, points, normals, uvs, triangles)` takes plain arrays.

| Folder | What is in it |
|---|---|
| `engine/` | the renderer, `lamps/` and `sun/`: `host.cpp` and `passes.h` run on the computer, `*.cu` and `*.cuh` on the card |
| `kit/` | modelling functions, materials, packing the scene, turning light into a PNG |
| `scenes/` | the pool, the lake, the small scene, and the parts the lake is made of, which come from the large city |
| `compare/` | the same scene in Blender (`cycles.py`) and the race (`race.py`) |

## Licence

[Apache License 2.0](LICENSE). See [NOTICE](NOTICE) and [CREDITS.md](CREDITS.md). Everything in the example scenes is modelled by the scripts in this repository, with no downloaded models or textures.
