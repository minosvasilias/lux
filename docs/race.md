# The races, in full

Made with `compare/race.py` on one RTX 4090 (driver 595, Blender 5.3) in December 2026. What is measured and how is at the top of that file.

pool, view hero, 1920 x 1080, judged by averages over 8 x 8 pixels. The two exact pictures are 6.5 apart, their mean light +0.32 %.

| picture | seconds | error by Lux's exact | by Cycles' exact | by both | light missing or too much (both) |
|---|---|---|---|---|---|
| Lux, 16 samples | 0.31 | 20.2 | 20.3 | 20.4 | -4.4 % |
| Lux, refining for 2 s | 1.86 | 14.6 | 15.1 | 14.7 | -2.7 % |
| Lux, refining for 8 s | 7.95 | 9.9 | 11.2 | 10.3 | -1.9 % |
| Lux, refining for 24 s | 23.90 | 6.1 | 8.4 | 6.7 | -1.3 % |
| Cycles, 4 samples | 0.23 | 141.5 | 140.5 | 141.5 | -24.8 % |
| Cycles, 16 samples | 0.40 | 136.4 | 135.4 | 136.4 | -24.3 % |
| Cycles, 64 samples | 1.09 | 119.8 | 118.8 | 119.8 | -22.4 % |
| Cycles, 256 samples | 3.69 | 80.8 | 79.7 | 80.7 | -15.9 % |
| Cycles, 1024 samples | 13.93 | 45.7 | 44.4 | 45.3 | -7.7 % |
| Cycles, 4096 samples | 55.05 | 28.1 | 26.8 | 27.5 | -3.6 % |

By Lux's exact: Cycles is not yet as close as Lux after 0.31 s when it stops at 55 s.
By Cycles' exact: Cycles is not yet as close as Lux after 0.31 s when it stops at 55 s.
By both: Cycles is not yet as close as Lux after 0.31 s when it stops at 55 s.

lake, view hero, 1920 x 1080. The two exact pictures are 3.9 apart, their mean light +0.06 %.

| picture | seconds | error by Lux's exact | by Cycles' exact | by both | light missing or too much (both) |
|---|---|---|---|---|---|
| Lux, 104 samples | 0.97 | 35.7 | 36.3 | 35.4 | +4.9 % |
| Lux, 416 samples | 3.40 | 27.8 | 28.6 | 27.4 | +0.2 % |
| Lux, 1664 samples | 13.13 | 21.8 | 22.9 | 21.2 | +0.3 % |
| Cycles, 4 samples | 0.62 | 85.6 | 85.8 | 86.1 | -34.0 % |
| Cycles, 16 samples | 1.68 | 66.8 | 67.2 | 67.1 | -21.4 % |
| Cycles, 64 samples | 5.26 | 50.8 | 50.9 | 51.1 | -13.3 % |
| Cycles, 256 samples | 19.44 | 37.6 | 37.7 | 37.7 | -7.6 % |
| Cycles, 1024 samples | 75.77 | 27.8 | 28.0 | 27.5 | -5.3 % |

By Lux's exact: Cycles is as close as Lux after 0.97 s when it has had 24.6 s, 25 times as long.
By Cycles' exact: Cycles is as close as Lux after 0.97 s when it has had 23.2 s, 24 times as long.
By both: Cycles is as close as Lux after 0.97 s when it has had 25.5 s, 26 times as long.

lake, view petals, 960 x 540. The two exact pictures are 4.5 apart, their mean light +0.08 %.

| picture | seconds | error by Lux's exact | by Cycles' exact | by both | light missing or too much (both) |
|---|---|---|---|---|---|
| Lux, 104 samples | 0.39 | 45.6 | 46.2 | 45.1 | +1.0 % |
| Lux, 416 samples | 1.19 | 35.3 | 35.9 | 34.5 | +0.4 % |
| Cycles, 4 samples | 0.32 | 108.1 | 108.4 | 109.4 | -21.1 % |
| Cycles, 16 samples | 0.81 | 92.7 | 93.4 | 93.6 | -14.4 % |
| Cycles, 64 samples | 2.29 | 75.0 | 75.8 | 75.7 | -10.1 % |
| Cycles, 256 samples | 7.83 | 54.3 | 54.7 | 54.6 | -6.0 % |
| Cycles, 1024 samples | 29.39 | 40.3 | 40.5 | 39.9 | -3.2 % |

By Lux's exact: Cycles is as close as Lux after 0.39 s when it has had 16.9 s, 43 times as long.
By Cycles' exact: Cycles is as close as Lux after 0.39 s when it has had 16.5 s, 42 times as long.
By both: Cycles is as close as Lux after 0.39 s when it has had 17.6 s, 45 times as long.

lake, view falls, 960 x 540. The two exact pictures are 4.2 apart, their mean light -0.12 %.

| picture | seconds | error by Lux's exact | by Cycles' exact | by both | light missing or too much (both) |
|---|---|---|---|---|---|
| Lux, 104 samples | 0.30 | 37.6 | 38.0 | 37.4 | -1.2 % |
| Lux, 416 samples | 0.86 | 29.1 | 29.6 | 28.8 | -0.9 % |
| Cycles, 4 samples | 0.26 | 96.0 | 96.5 | 96.3 | -34.3 % |
| Cycles, 16 samples | 0.57 | 79.0 | 79.6 | 79.2 | -22.4 % |
| Cycles, 64 samples | 1.52 | 60.2 | 60.3 | 60.4 | -13.6 % |
| Cycles, 256 samples | 5.04 | 44.5 | 44.3 | 44.6 | -6.8 % |
| Cycles, 1024 samples | 18.65 | 32.0 | 31.9 | 31.9 | -4.0 % |

By Lux's exact: Cycles is as close as Lux after 0.30 s when it has had 9.9 s, 32 times as long.
By Cycles' exact: Cycles is as close as Lux after 0.30 s when it has had 9.3 s, 30 times as long.
By both: Cycles is as close as Lux after 0.30 s when it has had 10.0 s, 33 times as long.
