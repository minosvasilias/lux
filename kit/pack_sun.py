"""build/<scene>/ -> lux.bin for engine/build/lux_sun: one body of triangles, sorted by material, copies written out. For scenes with sunlight; pack.py keeps the copies apart and is made for many lamps."""
import os; os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np, json, sys, struct, time
S = sys.argv[1]; t0 = time.time(); conf = json.load(open(S + "/conf.json")); geo = json.load(open(S + "/geo.json")); rd = lambda n, t, k: np.fromfile(f"{S}/{n}.bin", t).reshape(-1, k)
P, N, U, C, T, I = rd("P", np.float32, 3), rd("N", np.float32, 3), rd("U", np.float32, 2), rd("C", np.float32, 4), rd("T", np.int32, 3), np.fromfile(S + "/I.bin", np.float32).reshape(-1, 3, 4); KIND = dict(diel=0, metal=1, glass=2, pane=3, water=4, emit=5)
nrm = lambda v: v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-20)
def oct16(n):      # a direction in 32 bits
    n = n / np.abs(n).sum(1, keepdims=True); x, y = n[:, 0], n[:, 1]; neg = n[:, 2] < 0; a = np.where(neg, (1 - np.abs(y)) * np.where(x >= 0, 1, -1), x); b = np.where(neg, (1 - np.abs(x)) * np.where(y >= 0, 1, -1), y)
    q = lambda v: np.round(np.clip(v * .5 + .5, 0, 1) * 65535).astype(np.uint32); return q(a) | q(b) << 16
def tint8(c): q = np.round(np.c_[np.sqrt(np.clip(c[:, :3] / 2.5, 0, 1)), np.clip(c[:, 3] / 2, 0, 1)] * 255).astype(np.uint32); return q[:, 0] | q[:, 1] << 8 | q[:, 2] << 16 | q[:, 3] << 24
def records(p, M):      # one part in one place -> corners, triangles, 64 bytes of shading per triangle
    v = slice(p["v0"], p["v0"] + p["nv"]); t = T[p["t0"]:p["t0"] + p["nt"]]; w = (P[v].astype(np.float64) @ M[:, :3].T + M[:, 3]).astype(np.float32); n = N[v].astype(np.float64) @ np.linalg.inv(M[:, :3]); e = w[t].astype(np.float64); g = nrm(np.cross(e[:, 1] - e[:, 0], e[:, 2] - e[:, 0]))
    flat = np.linalg.norm(n, axis=1) < 1e-9; n[flat] = [0, 0, 1]; g[np.linalg.norm(g, axis=1) < .5] = [0, 0, 1]; on, uv, c = oct16(nrm(n)), (U[v] / conf["mats"][p["mat"]].get("size", 1.0)).astype(np.float32).view(np.uint32), tint8(C[v]); r = np.zeros((len(t), 16), np.uint32); tangent = oct16(np.array([[1.0, 0, 0]]))[0] & 0xFFFEFFFF | 1 << 16
    for k in range(3): r[:, k] = on[t[:, k]]; r[:, 3 + 2 * k:5 + 2 * k] = uv[t[:, k]]; r[:, 9 + k] = c[t[:, k]]; r[:, 12 + k] = tangent
    r[:, 15] = oct16(g); return w, t, r
used = sorted({p["mat"] for p in geo["parts"]}, key=lambda m: (conf["mats"][m]["kind"] in ("pane", "water"), KIND[conf["mats"][m]["kind"]], m)); mats, ranges, verts, idx, recs, lamps = [], [], [], [], [], []; nv = nt = 0      # what shadow rays pass through comes last
for name in used:
    m = conf["mats"][name]; n0 = nt; absorb = [(1 - c) * m.get("dens", 0) for c in m.get("absorb", (1, 1, 1))]
    mats.append(struct.pack("<4i4f4f4f4f", KIND[m["kind"]], -1, -1, 0, *m.get("color", (1, 1, 1)), m.get("rough", 0), *m.get("edge", (1, 1, 1)), m.get("ior", 1.5), *absorb, m.get("disp", 0), m.get("strength", 0), m.get("thru", 0), 1.0 / m.get("size", 1.0), 1.0))
    for me in geo["meshes"]:
        for k in me["parts"]:
            p = geo["parts"][k]
            if p["mat"] != name: continue
            for M in I[me["i0"]:me["i0"] + me["ni"]].astype(np.float64):
                w, t, r = records(p, M); a = nt
                for l in p.get("lights", ()): e = w[t[a - nt:a - nt + l]].astype(np.float64); A = np.linalg.norm(np.cross(e[:, 1] - e[:, 0], e[:, 2] - e[:, 0]), axis=1) / 2; lamps.append(struct.pack("<4f2i", *(e.mean(1) * A[:, None]).sum(0) / A.sum(), A.sum(), a, l)); a += l
                verts.append(w); idx.append((t + nv).astype(np.uint32)); recs.append(r); nv += len(w); nt += len(t)
    ranges.append((n0, nt - n0))
s, k, f, c = conf["sun"], conf["sky"], conf["fog"], conf["cam"]; h = np.radians(s["angle"]) / 2; glow = nrm(np.array(k["glow"], float)); d = nrm(np.array(s["dir"], float))
with open(S + "/lux.bin", "wb") as o:
    o.write(struct.pack("<8i", 0x4C555831, nv, nt, len(used), 0, len(lamps), 0, 0) + b"".join(mats) + np.array(ranges, np.int32).tobytes()); [o.write(a.tobytes()) for q in (verts, idx, recs) for a in q]; o.write(b"".join(lamps))
    o.write(struct.pack("<24f", *d, np.cos(h), *s["irr"], np.tan(h), *k["horizon"], k["glow_k"], *k["zenith"], k["glow_p"], *k["ground"], 0, *glow, 0) + struct.pack("<8f", *f["lo"], f["density"], *f["hi"], 0) + np.array(conf["bands"], np.float32).tobytes() + struct.pack("<8f", *c["pos"], c["lens"], *c["target"], c["shift_y"]))
print(f"packed {nt:,} triangles and {len(lamps):,} lamps in {time.time() - t0:.1f} s")
