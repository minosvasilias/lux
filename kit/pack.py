"""<scene>/ with copies (written by citykit.export) -> <scene>/lux.bin for the instanced build of lux (-DINST). Every triangle knows its material, and glowing pieces are listed per mesh."""
import os; os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np, json, sys, struct, time, multiprocessing as mp; from PIL import Image; from concurrent.futures import ThreadPoolExecutor
S = sys.argv[1]; t0 = time.time(); conf = json.load(open(S + "/conf.json")); geo = json.load(open(S + "/geo.json")); rd = lambda n, t, k: np.fromfile(f"{S}/{n}.bin", t).reshape(-1, k)
P, N, U, C, T = rd("P", np.float32, 3), rd("N", np.float32, 3), rd("U", np.float32, 2), rd("C", np.float32, 4), rd("T", np.int32, 3); I = rd("I", np.float32, 12)
KIND = dict(diel=0, metal=1, glass=2, pane=3, water=4, emit=5); names = list(conf["mats"]); texs = []
def tex(n):
    if n is None: return -1
    if n not in texs: texs.append(n)
    return texs.index(n)
nrm = lambda v: v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-20)
def oct16(n):
    n = n / np.abs(n).sum(1, keepdims=True); x, y = n[:, 0], n[:, 1]; neg = n[:, 2] < 0
    a = np.where(neg, (1 - np.abs(y)) * np.where(x >= 0, 1, -1), x); b = np.where(neg, (1 - np.abs(x)) * np.where(y >= 0, 1, -1), y)
    q = lambda v: np.round(np.clip(v * .5 + .5, 0, 1) * 65535).astype(np.uint32); return q(a) | (q(b) << 16)
def tint8(c): q = np.round(np.c_[np.sqrt(np.clip(c[:, :3] / 2.5, 0, 1)), np.clip(c[:, 3] / 2, 0, 1)] * 255).astype(np.uint32); return q[:, 0] | (q[:, 1] << 8) | (q[:, 2] << 16) | (q[:, 3] << 24)
def bump_keep(n):
    if n is None: return 1.0
    a = np.asarray(Image.open(f"{S}/tex/{n}.png").convert("RGB"))[::4, ::4] / 127.5 - 1; z = (a[..., 2] / np.linalg.norm(a, axis=2)).clip(.05, 1); t = np.clip(.125 * (1 / z ** 2 - 1), 0, 1); return float(((1 + z) / 2 * (1 - .257 * t ** .62)).mean())
def tangents(Pp, Np, Up, t):
    e1, e2 = Pp[t[:, 1]] - Pp[t[:, 0]], Pp[t[:, 2]] - Pp[t[:, 0]]; d1, d2 = Up[t[:, 1]] - Up[t[:, 0]], Up[t[:, 2]] - Up[t[:, 0]]; det = (d1[:, 0] * d2[:, 1] - d2[:, 0] * d1[:, 1]).astype(np.float64); o = np.where(det >= 0, 1.0, -1.0); tt = nrm((e1 * d2[:, 1:2] - e2 * d1[:, 1:2]) * o[:, None]); tn = np.zeros((len(Pp), 3)); ss = np.zeros(len(Pp))
    for c in range(3):
        i, k, l = t[:, c], t[:, (c + 1) % 3], t[:, (c + 2) % 3]; a = np.arccos(np.clip((nrm(Pp[k] - Pp[i]) * nrm(Pp[l] - Pp[i])).sum(1), -1, 1)); nn = Np[i]; tp = nrm(tt - nn * (tt * nn).sum(1, keepdims=True)) * a[:, None]; ss += np.bincount(i, o * a, len(Pp))
        for q in range(3): tn[:, q] += np.bincount(i, tp[:, q], len(Pp))
    return nrm(tn), np.where(ss >= 0, 1, -1)
def shade(pi):      # one part -> shading records
    p = geo["parts"][pi]; m = conf["mats"][p["mat"]]; v0, nv = p["v0"], p["nv"]; t = T[p["t0"]:p["t0"] + p["nt"]]; Pp, Np, Up, Cp = P[v0:v0 + nv].astype(np.float64), N[v0:v0 + nv], U[v0:v0 + nv] / m.get("size", 1.0), C[v0:v0 + nv]; Ng = nrm(np.cross(Pp[t[:, 1]] - Pp[t[:, 0]], Pp[t[:, 2]] - Pp[t[:, 0]]))
    tn, sg = tangents(Pp, Np, Up, t) if "nrm" in m else (np.zeros((nv, 3)), np.ones(nv)); tn = np.where(np.linalg.norm(tn, axis=1, keepdims=True) < .5, [1, 0, 0], tn); Ng = np.where(np.linalg.norm(Ng, axis=1, keepdims=True) < .5, nrm(Np[t[:, 0]] + [0, 0, 1e-9]), Ng); Np = np.where(np.linalg.norm(Np, axis=1, keepdims=True) < .5, [0, 0, 1.], Np)
    on, ot, oc = oct16(Np.astype(np.float64)), oct16(tn), tint8(Cp); ot = (ot & 0xFFFEFFFF) | ((sg > 0).astype(np.uint32) << 16); r = np.zeros((len(t), 16), np.uint32); Up = Up.astype(np.float32)
    for c in range(3): r[:, c] = on[t[:, c]]; r[:, 3 + 2 * c] = Up[t[:, c], 0].view(np.uint32); r[:, 4 + 2 * c] = Up[t[:, c], 1].view(np.uint32); r[:, 9 + c] = oc[t[:, c]]; r[:, 12 + c] = ot[t[:, c]]
    r[:, 15] = oct16(Ng); L = []
    if m["kind"] == "emit":      # each separate glowing piece: middle, area, main direction, how far its directions spread, size. The records keep its radius, so that a reflected ray that finds it knows how big it is
        q = 0; tr = Pp[t]; g = np.cross(tr[:, 1] - tr[:, 0], tr[:, 2] - tr[:, 0]) / 2; ar = np.linalg.norm(g, axis=1)
        for n in p["lights"]:
            a, b = ar[q:q + n], g[q:q + n]; A = a.sum()
            if A > 1e-10: c = (tr[q:q + n].mean(1) * a[:, None]).sum(0) / A; ax = b.sum(0); l = np.linalg.norm(ax); ax = ax / l if l > .05 * A else np.array([0, 0, 1.]); co = float((nrm(b[a > 0]) @ ax).min()) if l > .05 * A else -1.0; R = float(np.linalg.norm(tr[q:q + n].reshape(-1, 3) - c, axis=1).max()); r[q:q + n, 12] = np.float32(.5 * np.sqrt(A)).view(np.uint32); r[q:q + n, 13] = len(L); L.append((*c, A, *ax, co, q, n, R))
            q += n
    return r, L
order, meshes, to, lig = [], [], 0, []
for me in geo["meshes"]:      # triangles in the order: mesh by mesh, what blocks light first, then what lets it through
    ps = me["parts"]; see = [conf["mats"][geo["parts"][i]["mat"]]["kind"] in ("pane", "water") for i in ps]; a = [i for i, s in zip(ps, see) if not s]; b = [i for i, s in zip(ps, see) if s]; na, nb = [sum(geo["parts"][i]["nt"] for i in q) for q in (a, b)]; order += a + b; meshes.append([to, na, to + na, nb, 0, 0]); to += na + nb
with mp.get_context("fork").Pool(min(48, os.cpu_count())) as pool: res = pool.map(shade, order, chunksize=max(1, len(order) // 400))
at = 0; k = 0; tm = np.zeros(to, np.uint16); idx = []
for me, m in zip(geo["meshes"], meshes):
    m[4] = len(lig)
    for _ in me["parts"]:
        p = geo["parts"][order[k]]; n = p["nt"]; tm[at:at + n] = names.index(p["mat"]); res[k][0][:, 13] += np.uint32(len(lig) - m[4] if res[k][1] else 0); idx.append((T[p["t0"]:p["t0"] + n] + p["v0"]).astype(np.uint32)); lig += [(*l[:8], at + l[8], l[9], l[10], names.index(p["mat"])) for l in res[k][1]]; at += n; k += 1
    m[5] = len(lig) - m[4]
mats = [struct.pack("<4i4f4f4f4f", KIND[m["kind"]], tex(m.get("tex")), tex(m.get("nrm")), 1 if m["kind"] == "emit" else 0, *m.get("color", (1, 1, 1)), m.get("rough", 0), *m.get("edge", (1, 1, 1)), m.get("ior", 1.5), *[(1 - c) * m.get("dens", 0) for c in m.get("absorb", (1, 1, 1))], m.get("disp", 0), m.get("strength", 0), m.get("thru", 0), 1.0 / m.get("size", 1.0), bump_keep(m.get("nrm"))) for m in conf["mats"].values()]
out = open(S + "/lux.bin", "wb"); w = lambda *a: [out.write(x) for x in a]; w(struct.pack("<8i", 0x4C555849, len(P), to, len(names), len(texs), len(meshes), len(I), len(lig)), b"".join(mats), P.tobytes(), np.concatenate(idx).tobytes(), *[r[0].tobytes() for r in res], tm.tobytes(), b"\0" * (len(tm) % 2 * 2), np.array(meshes, np.int32).tobytes())
w(np.repeat(np.arange(len(meshes), dtype=np.uint32), [m["ni"] for m in geo["meshes"]]).tobytes(), I.tobytes(), *[struct.pack("<8f2ifi", *l) for l in lig])
s, k, f, c = conf["sun"], conf["sky"], conf["fog"], conf["cam"]; h = np.radians(s["angle"]) / 2; g = nrm(np.array(k["glow"])[None])[0]
w(struct.pack("<3f f 3f f 3f f 3f f 3f f 3f f", *s["dir"], np.cos(h), *s["irr"], np.tan(h), *k["horizon"], k["glow_k"], *k["zenith"], k["glow_p"], *k["ground"], 0, *k["glow"], 0), struct.pack("<3f f 3f f", *f["lo"], f["density"], *f["hi"], 0), np.array(conf["bands"], np.float32).tobytes(), struct.pack("<3f f 3f f", *c["pos"], c["lens"], *c["target"], c["shift_y"]))
load = lambda n: np.asarray(Image.open(f"{S}/tex/{n}.png").convert("RGBA"))[::-1]
with ThreadPoolExecutor(12) as ex: ims = list(ex.map(load, texs))
for n, im in zip(texs, ims): w(struct.pack("<3i", im.shape[1], im.shape[0], 0 if n.endswith("_n") else 1), im.tobytes())
out.close(); print(f"packed {to:,} triangles, {len(I):,} copies, {len(lig):,} kinds of light in {time.time() - t0:.1f} s")
