#!/usr/bin/env python3
"""Builds a scene and renders it with Lux.
  python3 render.py                                   the lake, view "hero", 1920 x 1080
  python3 render.py pool                              another scene: midday at a tiled pool
  python3 render.py --view petals close               other views (they are named in scenes/lake.py), all from one start of the program
  python3 render.py --cam x,y,z,tx,ty,tz,lens         from any place: where the camera stands, what it looks at, lens in mm
  python3 render.py --spp 1000                        more samples per pixel: slower and cleaner
  python3 render.py pool --seconds 8                  in the sun: keep refining for so many seconds
  python3 render.py --exact --spp 1024                plain path tracing without smoothing, for checking
Pictures go to out/<scene>_<view>.png. The scene is built only when its files have changed."""
import argparse, hashlib, json, os, subprocess, sys, time
H = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [H + "/kit", H + "/scenes"]
STANDARD = "mode=fast per=16 wild=1 ccell=.3 cdist=15 hzrays=64 cbits=22"
def engine(S):
    """Which of the two programs a scene needs, how it is run, its usual setting, and longer ones. lux is for many lamps and copies, lux_sun for sunlight and the patterns it makes behind glass and water."""
    sun = max(json.load(open(S + "/conf.json"))["sun"]["irr"]) > 0
    return (H + "/engine/build/lux_sun", "mode=fast", "spp=16", ["seconds=2", "seconds=8", "seconds=24"]) if sun else (H + "/engine/build/lux", STANDARD, "spp=104", ["spp=416", "spp=1664"])
def build(name, fresh=False):
    """Runs scenes/<name>.py and writes build/<name>/: plain arrays that both renderers read, and lux.bin for Lux."""
    S = f"{H}/build/{name}"; files = sorted([f"{H}/scenes/{name}.py"] + [f"{H}/{d}/{f}" for d in ("kit", "scenes/parts") for f in os.listdir(f"{H}/{d}") if f.endswith((".py", ".npz"))]); key = hashlib.sha256(b"".join(open(f, "rb").read() for f in files)).hexdigest()
    try: old = json.load(open(S + "/built.json"))
    except (OSError, ValueError): old = {}
    if old.get("key") == key and os.path.exists(S + "/lux.bin") and not fresh: return S, old["views"]
    import importlib, numpy as np, citykit as K, palette; from tone import NIGHT; t = time.time(); importlib.import_module(name).build(); K.put("_scene", name)
    sky = dict(dict(horizon=[.055, .060, .085], zenith=[.010, .016, .034], ground=[.010, .010, .012], glow=[.35, .9, .12], glow_k=1.0, glow_p=5.0), **K.SKY)
    conf = dict(bands=palette.BANDS, sun=dict(dict(dir=[-.5, .4, -.7], irr=[0, 0, 0], angle=1.0), **K.SUN), sky=sky, look=dict(dict(ev=.2, white=NIGHT.tolist()), **K.LOOK), fog=dict(density=K.HAZE["density"], color=[1, 1, 1], lo=K.HAZE.get("lo", [-3e4, -3e4, 0]), hi=K.HAZE.get("hi", [3e4, 3e4, K.HAZE["top"]])), cam=next(iter(K.VIEWS.values())))
    K.export("_scene", S, conf); print(f"modelled in {time.time() - t:.0f} s", flush=True); subprocess.run([sys.executable, H + ("/kit/pack_sun.py" if K.SUN else "/kit/pack.py"), S], check=True)
    json.dump(dict(key=key, views=K.VIEWS), open(S + "/built.json", "w")); return S, K.VIEWS
def picture(S, raw, out, ev=0.0):
    """Raw light to a PNG: the scene's white balance, the glare of a lens, a film curve. The same for every renderer."""
    import numpy as np; from PIL import Image; from tone import load, agx, glare; look = json.load(open(S + "/conf.json"))["look"]
    im = agx(glare(np.nan_to_num(load(raw)) * np.array(look["white"], np.float32)), look["ev"] + ev); os.makedirs(os.path.dirname(out) or ".", exist_ok=True); Image.fromarray((im * 255 + .5).astype(np.uint8)).save(out); print("wrote", os.path.relpath(out))
if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); a.add_argument("scene", nargs="?", default="lake"); a.add_argument("--view", nargs="+"); a.add_argument("--cam"); a.add_argument("--res", nargs=2, type=int, default=[1920, 1080]); a.add_argument("--spp", type=int, help="samples per pixel"); a.add_argument("--seconds", type=float, help="sunny scenes: keep refining for this long")
    a.add_argument("--exact", action="store_true"); a.add_argument("--seed", type=int, default=0); a.add_argument("--ev", type=float, default=0.0, help="brighter or darker, in stops"); a.add_argument("--fresh", action="store_true", help="build the scene again"); a.add_argument("--tag", default="", help="added to the file names"); a.add_argument("--extra", default="", help="more settings for the engine, for example \"oidn=0\""); a.add_argument("--build-only", action="store_true"); a = a.parse_args()
    S, V = build(a.scene, a.fresh); W, Hh = a.res
    if a.build_only: sys.exit()
    if a.cam: c = [float(v) for v in a.cam.split(",")]; V = dict(cam=dict(pos=c[:3], target=c[3:6], lens=c[6] if len(c) > 6 else 24., shift_y=0.)); a.view = ["cam"]
    jobs = []; os.makedirs(H + "/out", exist_ok=True); program, how, usual, _ = engine(S); assert not a.seconds or program.endswith("_sun"), "--seconds is for scenes with a sun; use --spp here"; much = f"seconds={a.seconds:g}" if a.seconds else f"spp={a.spp}" if a.spp else usual
    for n in a.view or [next(iter(V))]:
        v = V[n]; raw = f"{H}/out/{a.scene}_{n}{a.tag}.f32"; jobs.append((raw, f"mode=brute per=16 spp={a.spp or 1024}" if a.exact else f"{how} {much}")); jobs[-1] = (raw, jobs[-1][1] + " cam=" + ",".join(f"{x:.6g}" for x in (*v["pos"], *v["target"], v["lens"], v["shift_y"])) + f" w={W} h={Hh} seed={a.seed} {a.extra} out={raw}")
    r = subprocess.run([program, f"scene={S}/lux.bin", "mode=serve"], input="\n".join(l for _, l in jobs) + "\n", text=True); assert r.returncode == 0, "the engine stopped with an error"
    for raw, _ in jobs: picture(S, raw, raw[:-4] + ".png", a.ev)
