"""The city's building kit. A part is a Python file scenes/parts/<name>.py with build(), which fills two tables:
  meshes      pieces of geometry in their own coordinates, made with the functions of geo.py and kit.py. The first argument ("obj") of those functions is the mesh's name.
  assemblies  lists of placed copies: put(assembly, mesh or other assembly, placements). Nesting is fine. Copies cost almost nothing, unique triangles do.
Metres, Z up, right-handed, no mirrored copies."""
import os, sys, json, importlib; H = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [H, H + "/../scenes"]
import numpy as np, geo; from collections import defaultdict
from geo import *; from kit import *
from palette import MAT
ASM = defaultdict(list); VIEWS = {}; VIEWS_OF = {}; SEEN = {}
def material(name, **k):
    """A material only this asset needs. Prefer the shared palette (palette.py)."""
    MAT[name] = k; return name
def place(pos, yaw=0.0, scale=1.0, pitch=0.0, roll=0.0):
    """Placements (n, 3, 4) from positions (n, 3), headings in degrees about Z, optional pitch (about the copy's X), roll (about its Y) and scale (number, (n,) or (n, 3))."""
    p = np.atleast_2d(np.asarray(pos, float)); n = len(p); a, b, c = [np.radians(np.broadcast_to(np.asarray(v, float), (n,))) for v in (yaw, pitch, roll)]; z, o = np.zeros(n), np.ones(n)
    Rz = np.stack([np.cos(a), -np.sin(a), z, np.sin(a), np.cos(a), z, z, z, o], 1).reshape(n, 3, 3); Rx = np.stack([o, z, z, z, np.cos(b), -np.sin(b), z, np.sin(b), np.cos(b)], 1).reshape(n, 3, 3); Ry = np.stack([np.cos(c), z, np.sin(c), z, o, z, -np.sin(c), z, np.cos(c)], 1).reshape(n, 3, 3)
    s = np.asarray(scale, float); s = np.broadcast_to(s[:, None] if s.ndim == 1 and len(s) == n and not (n == 3 and s.shape == (3,)) else s, (n, 3)); return np.concatenate([Rz @ Rx @ Ry * s[:, None], p[:, :, None]], 2)
def frames(pos, x, y, z, scale=1.0):
    """Placements from positions and three axis directions, each (n, 3): the copy's X, Y, Z in the world."""
    p, x, y, z = np.broadcast_arrays(*[np.atleast_2d(np.asarray(v, float)) for v in (pos, x, y, z)]); s = np.broadcast_to(np.asarray(scale, float).reshape(-1, 1) if np.ndim(scale) == 1 else scale, (len(p), 3)); return np.stack([x * s[:, :1], y * s[:, 1:2], z * s[:, 2:3], p], 2)
def as34(M):
    if isinstance(M, tuple): return np.concatenate([M[0], np.asarray(M[1], float)[:, None]], 1)[None]      # a transform of geo.py: (R, t)
    M = np.asarray(M, float); return M[None] if M.ndim == 2 else M
SKY = {}      # a scene's sky: horizon, zenith, ground, glow, glow_k, glow_p
SUN = {}      # its sun: dir (where the light goes), irr (how strong, red green blue), angle (how wide, degrees). A scene with a sun is rendered by engine/build/lux_sun
LOOK = {}      # how its pictures are developed: ev (stops), white (white balance)
MOOD = {}      # (assembly, number of the placement) -> one mood per copy
def mood(gain=1.0, colour=(1, 1, 1), lit=1.0):
    """How the lamps of a copy burn: gain and colour multiply all of them, lit is the share of rooms with somebody at home (1: leave every lamp on). Arrays give one mood per copy."""
    g = np.atleast_2d(np.asarray(colour, float)) * np.atleast_1d(np.asarray(gain, float))[:, None]; q = np.clip(np.round(128 * np.sqrt(g)), 1, 255).astype(np.uint32); o = np.where(np.asarray(lit, float) >= 1, 255, np.clip(np.round(np.asarray(lit, float) * 255), 0, 254)).astype(np.uint32); return q[:, 0] | q[:, 1] << 8 | q[:, 2] << 16 | np.broadcast_to(o, len(q)) << 24
def moods2(a, b):
    """Two moods on the same copy: gains, colours and shares lit multiply. 0 stands for no mood."""
    a, b = np.broadcast_arrays(np.asarray(a, np.uint32), np.asarray(b, np.uint32)); c = lambda k: np.clip(np.round((a >> k & 255) * (b >> k & 255) / 128.0), 1, 255).astype(np.uint32); x, y = a >> 24, b >> 24
    return np.where(a == 0, b, np.where(b == 0, a, c(0) | c(8) << 8 | c(16) << 16 | np.where((x == 255) & (y == 255), 255, np.minimum(np.round(x * (y / 255.0)), 254)).astype(np.uint32) << 24))
def put(asm, child, M=None, moods=None):
    """Place copies of a mesh or an assembly. M: (n, 3, 4), one (3, 4), a geo.py transform, or nothing for one copy at the origin."""
    M = as34((np.eye(3), np.zeros(3)) if M is None else M); assert M.shape[1:] == (3, 4) and np.isfinite(M).all(), (asm, child, M.shape); assert (np.linalg.det(M[:, :, :3]) > 0).all(), f"{asm}: mirrored or flat copy of {child}"; moods is None or MOOD.__setitem__((asm, len(ASM[asm])), np.broadcast_to(np.asarray(moods, np.uint32), len(M))); ASM[asm].append((child, M))
def mul(A, B): return np.concatenate([np.einsum("aij,bjk->abik", A[:, :, :3], B[:, :, :3]).reshape(-1, 3, 3), (np.einsum("aij,bj->abi", A[:, :, :3], B[:, :, 3]) + A[:, None, :, 3]).reshape(-1, 3)[:, :, None]], 2)
def flatten(root):
    """All copies of every mesh in the world: {mesh: (n, 3, 4)}."""
    memo = {}
    def go(a, stack=()):
        if a in memo: return memo[a]
        assert a not in stack, f"{a} contains itself"; out = defaultdict(list)
        for child, M in ASM[a]:
            if not len(M): continue      # a part that places none of something
            if child in ASM:
                for m, Q in go(child, stack + (a,)).items(): out[m].append(mul(M, Q))
            else: out[child].append(M)
        memo[a] = {m: np.concatenate(v) for m, v in out.items()}; return memo[a]
    return go(root)
def flat_moods(root, order):
    """The mood of every copy, in the order of flatten(). What a part sets for its own lamps and what the city sets for the part multiply."""
    memo = {}
    def go(a):
        if a in memo: return memo[a]
        out = defaultdict(list)
        for i, (child, M) in enumerate(ASM[a]):
            mo = MOOD.get((a, i))
            if not len(M): continue
            for m, q in (go(child).items() if child in ASM else ((child, np.zeros(1, np.uint32)),)): w = np.tile(q, len(M)); out[m].append(moods2(np.repeat(mo, len(q)), w) if mo is not None else w)
        memo[a] = {m: np.concatenate(v) for m, v in out.items()}; return memo[a]
    q = go(root); w = np.concatenate([q[m] for m in order]); return np.where(w == 0, np.uint32(0xff808080), w)
def view(name, pos, target, lens=35, shift=0.0): VIEWS[name] = dict(pos=list(map(float, pos)), target=list(map(float, target)), lens=lens, shift_y=shift)
def asset(name):
    """Build another asset once; its assembly then has the asset's name."""
    if name not in SEEN: v = dict(VIEWS); first = not SEEN; SEEN[name] = importlib.import_module("parts." + name); SEEN[name].build(); own = dict(VIEWS); VIEWS.clear(); VIEWS.update({k: q for k, q in own.items() if v.get(k) is not q} if first and not v else v); VIEWS_OF[name] = own      # assets used by another one don't bring their cameras along
    return name
def quad(obj, mat, a, b, c, d, C=None):
    """One flat four-sided piece, corners in order; it faces the side from which they run anticlockwise."""
    v = np.array([a, b, c, d], float); n = nrm(np.cross(v[1] - v[0], v[3] - v[0])); e = nrm(v[1] - v[0]); f = np.cross(n, e); add(obj, mat, v, [n] * 4, np.stack([(v - v[0]) @ e, (v - v[0]) @ f], 1), [[0, 1, 2], [0, 2, 3]], C)
def light(kelvin, level): return f"L{int(kelvin / 100 if kelvin > 100 else kelvin)}{level}"      # light(2700, "f") or light(27, "f")
def groups(P, T):
    """Which separate piece each triangle belongs to (joined through shared corners)."""
    from scipy.sparse import coo_matrix; from scipy.sparse.csgraph import connected_components
    _, w = np.unique(np.round(P * 1e4).astype(np.int64), axis=0, return_inverse=True); t = w.ravel()[T]; n = w.max() + 1; e = np.concatenate([t[:, :2], t[:, 1:]]); k, l = connected_components(coo_matrix((np.ones(len(e), np.int8), (e[:, 0], e[:, 1])), (n, n)), False); return l[t[:, 0]]
def quant(C): q = np.round(np.c_[np.sqrt(np.clip(C[:, :3] / 2.5, 0, 1)), np.clip(C[:, 3] / 2, 0, 1)] * 255) / 255; return np.c_[q[:, :3] ** 2 * 2.5, q[:, 3] * 2].astype(np.float32)
def export(root, out, conf):
    """Write the scene both renderers read: arrays of unique geometry, and the list of copies."""
    os.makedirs(out, exist_ok=True); inst = flatten(root); parts = geo.finalize(None); by = defaultdict(list); [by[k.split("|")[0]].append(k) for k in parts]; miss = [m for m in inst if m not in by]; assert not miss, f"placed but never modelled: {miss}"
    A = {k: [] for k in "PNUCT"}; meta, meshes, Ms, vo, to, io = [], [], [], 0, 0, 0; tri = lig = bad = 0
    for name in sorted(inst):
        me = dict(name=name, parts=[], i0=io, ni=len(inst[name])); nt_ = nl = 0
        for k in sorted(by[name]):
            m = k.split("|")[1]; assert m in MAT, f"unknown material {m} in {name}"; p = parts[k]; P, T = p["P"], p["T"]; assert np.isfinite(P).all() and np.isfinite(p["N"]).all(), k
            if not len(T): continue
            q = dict(obj=name, mat=m, v0=vo, nv=len(P), t0=to, nt=len(T))
            if MAT[m]["kind"] == "emit": g = groups(P, T); o = np.argsort(g, kind="stable"); T = T[o]; _, c = np.unique(g[o], return_counts=True); q["lights"] = c.tolist(); nl += len(c)
            for a, b in zip("PNUCT", (P, p["N"], p["UV"], quant(p["C"]), T)): A[a].append(b)
            me["parts"].append(len(meta)); meta.append(q); vo += len(P); to += len(T); nt_ += len(T)
        me.update(tris=nt_, lights=nl); meshes.append(me); Ms.append(inst[name]); io += me["ni"]; tri += nt_ * me["ni"]; lig += nl * me["ni"]
    for n, a in A.items(): np.concatenate(a).tofile(f"{out}/{n}.bin")
    np.concatenate(Ms).astype(np.float32).tofile(f"{out}/I.bin"); (flat_moods(root, sorted(inst)).astype(np.uint32).tofile(f"{out}/lux.bin.mood") if MOOD else os.path.exists(f"{out}/lux.bin.mood") and os.remove(f"{out}/lux.bin.mood"))
    used = {q["mat"] for q in meta}; mats = {k: v for k, v in MAT.items() if k in used}
    for i, m in enumerate(mats.values()): m["seq"] = i
    stats = dict(unique=to, triangles=tri, copies=io, meshes=len(meshes), lights=lig); json.dump(dict(parts=meta, meshes=meshes, nv=vo, nt=to, ni=io, stats=stats), open(f"{out}/geo.json", "w")); json.dump(dict(conf, mats=mats), open(f"{out}/conf.json", "w"), indent=1)
    print(f"{root}: {to:,} unique triangles in {len(meshes)} meshes, {io:,} copies, {tri:,} triangles in all, {lig:,} lights"); return stats, meshes
HAZE = dict(density=.00003, top=260.0)      # thin haze over the water: share of the light lost per metre, and how high it reaches; a scene may change it
