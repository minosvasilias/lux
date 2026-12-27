#!/usr/bin/env python3
"""Lux against Blender's Cycles in the same scene, from the same camera, on the same card.
  python3 compare/race.py [--view hero] [--res 1920 1080] [--exact 2048]          (needs `blender` 5.x on the path; about a quarter of an hour)
What is compared: the picture as it is shown (white balance, glare, film curve), pixel by pixel, against exact pictures. error = root of the mean squared difference x 1000, for values between 0 and 1.
The exact pictures: plain path tracing without smoothing, --exact samples per pixel in each of two halves, once by Lux and once by Cycles. Every distance is measured to both halves and multiplied, so the grain left in them falls out.
Two programs never agree perfectly, so there are three judges: Lux's exact picture, Cycles', and the average of both. Read all three.
What is timed: tracing and smoothing. Loading the scene and building search trees is left out for both (Lux needs seconds, Blender longer).
Cycles' settings: OptiX, light tree, 64 bounces, no clamping, no light threshold, Open Image Denoise on the card with colour and normal passes. The usual shortcuts (clamping, few bounces) were tried in a larger scene and came out further from the exact picture."""
import argparse, json, os, re, subprocess, sys, numpy as np
H = os.path.dirname(os.path.abspath(__file__)); R = os.path.dirname(H); sys.path[:0] = [R, R + "/kit"]; import render; from tone import NIGHT, load, agx, glare; from PIL import Image
a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); a.add_argument("--scene", default="lake"); a.add_argument("--view", default="hero"); a.add_argument("--res", nargs=2, type=int, default=[1920, 1080]); a.add_argument("--exact", type=int, default=2048)
a.add_argument("--lux", nargs="+", type=int, default=[104, 416, 1664]); a.add_argument("--cycles", nargs="+", type=int, default=[4, 16, 64, 256, 1024]); a.add_argument("--reuse", action="store_true", help="only judge again, from the pictures of the last run"); a = a.parse_args()
S, V = render.build(a.scene); v = V[a.view]; W, Hh = a.res; O = f"{R}/out/race/{a.scene}_{a.view}"; os.makedirs(O, exist_ok=True); cam = ",".join(f"{x:.6g}" for x in (*v["pos"], *v["target"], v["lens"], v["shift_y"])); T = {}
if not a.reuse:
    com = f"cam={cam} w={W} h={Hh}"; lines = [f"{render.STANDARD} spp={a.lux[0]} {com} seed=9 out={O}/warm.f32"]; one = a.exact // 4
    for n in a.lux: lines += [f"{render.STANDARD} spp={n} {com} seed={s} out={O}/lux_{n}.f32" for s in (3, 2, 1)]      # three times; the last picture stays, the middle time counts
    for h in (0, 1): lines += [f"mode=brute per=16 spp={one} {com} seed={1 + h * 4 + k} out={O}/exact_lux_{h}_{k}.f32" for k in range(4)]
    print("Lux …", flush=True); r = subprocess.run([R + "/engine/build/lux", f"scene={S}/lux.bin", "mode=serve"], input="\n".join(lines) + "\n", capture_output=True, text=True); t = [float(x) / 1e3 for x in re.findall(r"\[lux\] fast .* = ([\d.]+) ms", r.stdout)]; assert len(t) == 1 + 3 * len(a.lux), r.stdout[-2000:] + r.stderr[-2000:]
    for i, n in enumerate(a.lux): T[f"lux_{n}"] = float(np.median(t[1 + 3 * i:4 + 3 * i]))
    ser = [f"{n}:spp={n},preset=ref,denoise=oidn,seed=1" for n in (a.cycles[0], *a.cycles)] + [f"exact{h}:spp={a.exact},preset=ref,seed={11 + h}" for h in (0, 1)]; ser[0] = "warm" + ser[0][ser[0].index(":"):]
    print("Cycles …", flush=True); r = subprocess.run(["blender", "-b", "--python", H + "/cycles.py", "--", S, "--out", O + "/cycles", "--res", str(W), str(Hh), "--volumes", "9000", "--cams", f"{a.view}:{cam}", "--series", ";".join(ser)], capture_output=True, text=True); t = dict(re.findall(r"/cycles_(\w+)_" + a.view + r"\.f32 .*?tracing ([\d.]+) s", r.stdout)); assert len(t) == len(ser), r.stdout[-3000:] + r.stderr[-2000:]
    for n in a.cycles: T[f"cycles_{n}"] = float(t[str(n)])
    json.dump(T, open(O + "/times.json", "w"))
T = json.load(open(O + "/times.json")); rd = lambda f: np.nan_to_num(load(f)).astype(np.float32) * NIGHT; show = lambda x: agx(glare(x), .2).astype(np.float32); f = lambda n: f"{O}/{n}.f32" if n.startswith("lux") else f"{O}/{n}_{a.view}.f32"
E = [[np.mean([rd(f"{O}/exact_lux_{h}_{k}.f32") for k in range(4)], 0) for h in (0, 1)], [rd(f"{O}/cycles_exact{h}_{a.view}.f32") for h in (0, 1)]]; E.append([(E[0][h] + E[1][h]) / 2 for h in (0, 1)]); J = [[show(x) for x in e] for e in E]; names = ("Lux's exact", "Cycles' exact", "both")
rms = lambda p, j, q=None: float(np.sqrt(max(float(((p - j[0]).astype(np.float64) * ((p if q is None else q) - j[1])).mean()), 0)) * 1000); res = {}
for n in T: x = rd(f(n)); p = show(x); res[n] = dict(seconds=T[n], error=[rms(p, j) for j in J], light=[float((x.mean() / np.mean(e) - 1) * 100) for e in E]); Image.fromarray((p * 255 + .5).astype(np.uint8)).save(f"{O}/{n}.png")
Image.fromarray((np.mean(J[2], 0) * 255 + .5).astype(np.uint8)).save(f"{O}/exact.png"); res["apart"] = dict(error=rms(J[0][0], J[1], J[0][1]), light=float((np.mean(E[0]) / np.mean(E[1]) - 1) * 100))
out = [f"{a.scene}, view {a.view}, {W} x {Hh}. The two exact pictures are {res['apart']['error']:.1f} apart, their mean light {res['apart']['light']:+.2f} %.", "", "| picture | seconds | error by " + " | by ".join(names) + " | light missing or too much (both) |", "|---|---|---|---|---|---|"] + [f"| {n.split('_')[0].capitalize()}, {n.split('_')[1]} samples | {q['seconds']:.2f} | " + " | ".join(f"{e:.1f}" for e in q["error"]) + f" | {q['light'][2]:+.1f} % |" for n, q in res.items() if n != "apart"]
c = [res[f"cycles_{n}"] for n in a.cycles]; q = res[f"lux_{a.lux[0]}"]; out.append("")
for i, n in enumerate(names):      # when does Cycles reach the error of Lux's first picture? straight line between two of its pictures, both axes logarithmic
    e = np.array([x["error"][i] for x in c]); t = np.array([x["seconds"] for x in c]); k = np.flatnonzero(e <= q["error"][i])
    if not len(k): out.append(f"By {n}: Cycles is not yet as close as Lux after {q['seconds']:.2f} s when it stops at {t[-1]:.0f} s."); continue
    k = k[0]; s = t[0] if k == 0 else float(np.exp(np.interp(-np.log(q["error"][i]), -np.log(e[k - 1:k + 1]), np.log(t[k - 1:k + 1])))); out.append(f"By {n}: Cycles is as close as Lux after {q['seconds']:.2f} s when it has had {s:.1f} s, {s / q['seconds']:.0f} times as long.")
json.dump(res, open(O + "/race.json", "w"), indent=1); open(O + "/race.md", "w").write("\n".join(out) + "\n"); print("\n".join(out))
