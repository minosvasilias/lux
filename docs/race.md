# The race, in full

Made with `compare/race.py` on one RTX 4090 (driver 595, Blender 5.3) in December 2026. What is measured and how is at the top of that file.

lake, view hero, 1920 x 1080. The two exact pictures are 3.8 apart, their mean light +0.05 %.

| picture | seconds | error by Lux's exact | by Cycles' exact | by both | light missing or too much (both) |
|---|---|---|---|---|---|
| Lux, 104 samples | 0.96 | 35.0 | 35.4 | 34.6 | +5.4 % |
| Lux, 416 samples | 3.36 | 27.4 | 28.0 | 27.0 | +0.7 % |
| Lux, 1664 samples | 12.97 | 21.4 | 22.3 | 20.8 | +0.6 % |
| Cycles, 4 samples | 0.60 | 86.5 | 86.3 | 86.9 | -35.1 % |
| Cycles, 16 samples | 1.57 | 66.9 | 67.0 | 67.1 | -21.1 % |
| Cycles, 64 samples | 5.20 | 50.7 | 50.7 | 50.8 | -13.1 % |
| Cycles, 256 samples | 19.22 | 37.4 | 37.4 | 37.3 | -7.6 % |
| Cycles, 1024 samples | 74.56 | 27.2 | 27.3 | 26.9 | -5.3 % |

By Lux's exact: Cycles is as close as Lux after 0.96 s when it has had 25.5 s, 26 times as long.
By Cycles' exact: Cycles is as close as Lux after 0.96 s when it has had 24.3 s, 25 times as long.
By both: Cycles is as close as Lux after 0.96 s when it has had 26.3 s, 27 times as long.

lake, view petals, 960 x 540. The two exact pictures are 4.7 apart, their mean light +0.06 %.

| picture | seconds | error by Lux's exact | by Cycles' exact | by both | light missing or too much (both) |
|---|---|---|---|---|---|
| Lux, 104 samples | 0.36 | 45.1 | 45.5 | 45.0 | +1.1 % |
| Lux, 416 samples | 1.09 | 34.7 | 35.1 | 34.4 | +0.5 % |
| Cycles, 4 samples | 0.29 | 98.2 | 98.2 | 98.7 | -19.9 % |
| Cycles, 16 samples | 0.67 | 82.8 | 83.0 | 83.4 | -15.7 % |
| Cycles, 64 samples | 1.93 | 64.6 | 64.6 | 65.0 | -10.0 % |
| Cycles, 256 samples | 6.55 | 49.1 | 49.0 | 49.3 | -5.5 % |
| Cycles, 1024 samples | 24.52 | 36.0 | 35.9 | 35.8 | -2.8 % |

By Lux's exact: Cycles is as close as Lux after 0.36 s when it has had 9.4 s, 26 times as long.
By Cycles' exact: Cycles is as close as Lux after 0.36 s when it has had 9.0 s, 25 times as long.
By both: Cycles is as close as Lux after 0.36 s when it has had 9.6 s, 26 times as long.

lake, view falls, 960 x 540. The two exact pictures are 2.6 apart, their mean light -0.03 %.

| picture | seconds | error by Lux's exact | by Cycles' exact | by both | light missing or too much (both) |
|---|---|---|---|---|---|
| Lux, 104 samples | 0.30 | 36.3 | 36.8 | 36.2 | -0.6 % |
| Lux, 416 samples | 0.85 | 28.4 | 29.1 | 28.2 | +0.0 % |
| Cycles, 4 samples | 0.25 | 96.5 | 96.6 | 96.7 | -30.8 % |
| Cycles, 16 samples | 0.55 | 77.9 | 78.2 | 78.0 | -19.1 % |
| Cycles, 64 samples | 1.53 | 60.2 | 60.3 | 60.3 | -11.7 % |
| Cycles, 256 samples | 5.03 | 43.7 | 43.7 | 43.8 | -5.9 % |
| Cycles, 1024 samples | 18.64 | 30.9 | 31.0 | 30.9 | -2.9 % |

By Lux's exact: Cycles is as close as Lux after 0.30 s when it has had 10.1 s, 34 times as long.
By Cycles' exact: Cycles is as close as Lux after 0.30 s when it has had 9.7 s, 32 times as long.
By both: Cycles is as close as Lux after 0.30 s when it has had 10.2 s, 34 times as long.
