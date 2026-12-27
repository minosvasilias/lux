# Earlier work this builds on

Nearly everything in Lux is somebody else's idea, put together in one place. These are the 46 works that the code of Lux's engines names (the two in this repository and a third one that renders live), by year, with what they are used for. If yours is missing or described badly, please open an issue.

| Year | Who | Used for |
|---|---|---|
| 1954 | Cox, Munk | how steep waves are, for the lamps mirrored in the lake |
| 1961 | James, Stein | joining two estimates so that the error shrinks |
| 1973 | Efron, Morris | the same for whole groups of values |
| 1982 | Chao | choosing fairly from a long stream |
| 1984 | Porter, Duff | a picture made of layers |
| 1984 | Amanatides | a ray as a narrow cone |
| 1985 | Vitter | keeping a fair sample of a long stream |
| 1988 | Ward, Rubinstein, Clear | neighbours share their light |
| 1994 | Rushmeier, Ward | light too bright to trust is spread out instead of cut off |
| 1995 | Veach, Guibas | joining several ways to look for light |
| 1996 | Jensen | light is followed from the lamp |
| 1996 | Booth | splitting a ray inside glass without losing light |
| 1997 | Veach | light on surfaces that only look smooth |
| 1998 | Heinrich | only the differences are worked out |
| 1999 | Igehy | how wide a ray has become |
| 1999 | Christensen | a second look close to corners |
| 2000 | Chang, Yu, Vetterli | telling grain from detail by looking around |
| 2004 | Tabellion, Lamorlette | a second look close to corners |
| 2005 | Talbot, Cline, Egbert | the best of many candidates gets the ray |
| 2008 | Hachisuka, Ogaki, Jensen | marks of light that get finer with time |
| 2009 | Aila, Laine | keeping every part of the graphics card busy |
| 2010 | Bruneton, Neyret, Holzschuch | how steep waves are, for the lamps mirrored in the lake |
| 2011 | Knaus, Zwicker | every round with new marks of light |
| 2012 | Rousselle, Knaus, Zwicker | measuring what a smoothing step left behind |
| 2013 | Laine, Karras, Aila | rays sorted into queues |
| 2013 | Kaplanyan, Dachsbacher | slightly blurred highlights instead of lucky hits |
| 2014 | Keller, Dahm, Binder | patches of light on surfaces |
| 2015 | Hanika, Droske, Fascione | the way of light straight through a glass bulb |
| 2016 | Timofte, Rothe, Van Gool | smoothing the mirrored picture as well, and taking the mean |
| 2017 | Schied and others | smoothing over time |
| 2018 | Conty Estevez, Kulla | lamps are kept in boxes |
| 2018 | Vévoda, Kondapaneni, Křivánek | places remember which lamps they can see |
| 2018 | Zirr, Hanika, Dachsbacher | rare bright dots are toned down |
| 2018 | Roberts | numbers spread evenly |
| 2019 | Binder, Fricke, Keller | patches found through a table |
| 2019 | Wächter, Binder | rays that don't hit the spot they start from |
| 2020 | Ahmed, Wonka | numbers spread evenly |
| 2020 | Burley | numbers spread evenly |
| 2020 | Zeltner, Georgiev, Jakob | the way of light straight through a glass bulb |
| 2020 | Back and others | joining a raw and a smoothed picture |
| 2021 | Akenine-Möller and others | how wide a ray has become after a curved mirror |
| 2021 | Boissé | places remember good samples |
| 2022 | Gu, Iglesias-Guitian, Moon | joining a raw and a smoothed picture |
| 2022 | Keller, Wächter, Binder | numbers spread evenly |
| 2023 | Boissé and others | coarse patches around the fine ones |
| 2024 | Ahmed | numbers spread evenly |

## Programs and formats

- [OptiX](https://developer.nvidia.com/rtx/ray-tracing/optix) and [CUDA](https://developer.nvidia.com/cuda-toolkit) by NVIDIA find where rays hit and run everything on the card. Neither is included here; each has its own licence.
- [Open Image Denoise](https://www.openimagedenoise.org/) by Intel (Apache 2.0) smooths the last grain. Not included here.
- [Blender and Cycles](https://www.blender.org/) are what Lux is measured against. So that both programs mean the same thing by a material, a few functions in `common.cuh` and `inst.h` (in `engine/lamps` and `engine/sun`) follow formulas from Cycles' source (bumpy surfaces, coats, the noise that decides which windows are lit). Cycles is under the Apache License 2.0, Copyright Blender Foundation.
- The film curve is AgX by Troy Sobotka, in the polynomial form by Benjamin Wrensch.
- The modelling uses NumPy, SciPy, Shapely, Pillow and mapbox_earcut.
