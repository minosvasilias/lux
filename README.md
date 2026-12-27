# Lux

A small, experimental GPU renderer for night scenes: millions of tiny lamps, a lot of glass, and long views over water.

![A glass flower hangs over a lake at night, with a city behind it](docs/lake.jpg)

*This is the example scene in this repository, as `python3 render.py` makes it: 1.9 million lamps, 5.2 billion triangles counting all copies, 0.96 seconds of rendering on one RTX 4090 at 1920 × 1080.*

Lux started with one question: how much faster than [Cycles](https://www.cycles-renderer.org/), Blender's renderer, can a single picture get without looking worse? It is a path tracer written from scratch with CUDA and OptiX, and almost all of the code was written by Claude, Anthropic's AI model, directed by minosvasilias. The ideas in it are almost all other people's: [CREDITS.md](CREDITS.md) lists 46 earlier works.

**This is not [LuxCoreRender](https://luxcorerender.org/)** (formerly LuxRender), and it has no connection to it. If you need a complete, maintained renderer with a Blender add-on, go there. The names are similar by accident.

This repository is here to show that it works and how. It is not a product: there is no Blender add-on, no stable interface and no promise of support.

## The numbers

### In this repository

You can repeat this one yourself with `python3 compare/race.py`. Both programs get the same scene, camera and card. "Error" is the distance to an exact picture, pixel by pixel, in the picture as it is shown; smaller is better. Loading is left out for both.

![Three crops: Cycles after 1.6 seconds, Lux after 1.0 second, and the exact picture](docs/lake_compare.jpg)

The picture at the top of this page, 1920 × 1080, on one RTX 4090, Blender 5.3:

| | samples per pixel | seconds | error | light too much or missing |
|---|---|---|---|---|
| **Lux** | 104 | **0.96** | **34.6** | +5.4 % |
| | 416 | 3.4 | 27.0 | +0.7 % |
| | 1664 | 13.0 | 20.8 | +0.6 % |
| **Cycles** | 16 | 1.6 | 67.1 | -21.1 % |
| | 64 | 5.2 | 50.8 | -13.1 % |
| | 256 | 19.2 | 37.3 | -7.6 % |
| | 1024 | 74.6 | 26.9 | -5.3 % |

For this picture, Cycles needs about 26 seconds to come as close as Lux does in one: **about 27 times as long** (25 times if only Cycles' own exact picture is the judge). The exact pictures of the two programs agree: their total light differs by 0.05 percent, so both really show the same scene.

Two other views, at 960 × 540, gave **26 times** (inside the flower) and **34 times** (the glass waterfall). All tables are in [docs/race.md](docs/race.md).

Two things to know when reading this. Lux's one-second picture of this view is about 5 percent too bright (the other two are within 1 percent). And Cycles runs with settings that don't cut corners: no clamping, 64 bounces, light tree, Open Image Denoise. In the large city its usual shortcuts were tried as well, and came out further from the exact picture.

### In the large city

![A city at night with a glass flower, towers and an arch, seen from a terrace](docs/city.jpg)

Lux was made for this scene: 11.9 million lamps and 43.8 billion triangles counting all copies. It is far too large for this repository, so you can't repeat these measurements, only the ones above. On one RTX PRO 4500, at 1920 × 1080, for this one picture:

- After 1.94 seconds, Lux is as close to the exact picture as Cycles is after 85 seconds. That is **43 times faster for this picture**.
- That number depends on who makes the exact picture. Measured only against Cycles' own very long render, it is 29 times. Against Lux's own, it is 49 times. 43 is measured against the average of both.
- Three other views, at 960 × 540, gave 22, 28 and 14 times.
- The lead shrinks with time. If Lux gets 10 seconds instead of 2, it is 35 times.

![Three crops: Cycles after two seconds, Lux after two seconds, and the exact picture](docs/city_compare.jpg)

## Try it

You need Linux, an NVIDIA RTX card and Python 3.10 or newer. The example uses 15 GB of the card's memory. With `--extra batch=1` it uses 8 GB and takes 1.3 seconds instead of 1. Tested on Ubuntu 24.04 with an RTX 4090, driver 595, CUDA toolkit 12.8, OptiX headers 9.1 and the Open Image Denoise 2.5.0 that comes with Blender 5.3.

```bash
git clone https://github.com/minosvasilias/lux && cd lux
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
python3 render.py --view petals falls shore         # other places
python3 render.py --cam 0,500,40,0,700,200,18       # your own: camera x,y,z, target x,y,z, lens in mm
python3 render.py --spp 1000                        # more samples: slower and cleaner
python3 render.py --exact --spp 1024                # plain path tracing without smoothing, to check against
python3 render.py small                             # a second, tiny scene
python3 compare/race.py                             # the race against Cycles; needs Blender 5.x
```

![Above the flower's petals](docs/petals.jpg)

## How it works

A path tracer follows light backwards: from the camera into the scene, bouncing until it finds a lamp. With two million lamps, the hard part is deciding which lamp to ask, and most rays find nothing useful. What helps:

- **Lamps are sorted into a tree.** Every group knows how bright it is, where it is and which way it shines, so a point on a wall can pick a likely lamp in about ten steps instead of looking at millions (`live_ltree.*`).
- **One lamp and one bounce per matte point.** It is better to spend a ray on another sample of the pixel than on a better answer for this one (`live_wild*`).
- **Many small programs instead of one big one.** Rays that need the same work wait in a list and are handled together, which keeps the whole card busy (`live_wildw.cuh`).
- **Lamps seen in water and behind bent glass.** A single thin ray rarely hits a tiny lamp there. Lux treats the ray as a cone, about a pixel wide and wider after every curved surface, and collects the lamps inside it. This is the one small piece for which a short search found no earlier description; its closest relatives are in the credits.
- **Smoothing that doesn't lose light.** Open Image Denoise removes the last grain, but it also swallows the light of tiny far lamps: about 8 percent of all light in the large city. Lux compares the picture before and after, and gives back what is missing (`restoreLight`).
- **Copies cost almost nothing.** The scene stores each window, leaf and lamp once, and says where it is repeated. Every copy can still have its own brightness, colour and lit rooms.

## What it can't do

- No skin, wax, hair or uneven smoke.
- No sharp patterns of focused light under glass in this version. The light is there, but as grain rather than as a clean pattern.
- It is tuned for many small lamps. With one large lamp in a plain room, expect a much smaller lead over Cycles.
- NVIDIA cards only. A picture of a scene the size of the large city needs up to 31 GB of memory.
- There is no motion, no animation and no live view here. A live version exists (32 milliseconds per picture in the large city), but it is a second engine that is not part of this repository.
- The code is dense, with long lines and short names. Sorry about that.

## Your own scene

A scene is a Python file in `scenes/` with a function `build()`. Start from [`scenes/small.py`](scenes/small.py), which is 20 lines long. Meshes are made with the functions in `kit/geo.py` and `kit/kit.py`, materials are in `kit/palette.py`, and `put()` places copies. If your geometry comes from somewhere else, `add(name, material, points, normals, uvs, triangles)` takes plain arrays.

| Folder | What is in it |
|---|---|
| `engine/` | the renderer: `host.cpp` and `passes.h` run on the computer, `*.cu` and `*.cuh` on the card |
| `kit/` | modelling functions, materials, packing the scene, turning light into a PNG |
| `scenes/` | the lake, the small scene, and the parts they are made of (their comments sometimes mention the large city they come from). The people of the original city are left out, because they are 64 MB of simulated cloth |
| `compare/` | the same scene in Blender (`cycles.py`) and the race (`race.py`) |

## Licence

[Apache License 2.0](LICENSE). See [NOTICE](NOTICE) and [CREDITS.md](CREDITS.md). Everything in the example scene is modelled by the scripts in this repository, with no downloaded models or textures.
