"""Small numpy mesh kit for the scenes. Everything is world-space, metres, Z up.
A mesh soup is collected per (object, material); every vertex carries normal, uv (metres) and a tint."""
import numpy as np
from collections import defaultdict

TAU = 2 * np.pi
PARTS = defaultdict(list)   # (obj, mat) -> [(P,N,UV,C,T)]

def nrm(v, axis=-1):
    return v / np.maximum(np.linalg.norm(v, axis=axis, keepdims=True), 1e-12)

def add(obj, mat, P, N, UV, T, C=None):
    P = np.asarray(P, np.float32).reshape(-1, 3); N = np.asarray(N, np.float32).reshape(-1, 3)
    UV = np.asarray(UV, np.float32).reshape(-1, 2); T = np.asarray(T, np.int32).reshape(-1, 3)
    C = np.ones((len(P), 4), np.float32) if C is None else np.asarray(C, np.float32)      # tint r g b, then a roughness factor
    if C.shape[-1] == 3: C = np.concatenate([np.broadcast_to(C, P.shape), np.ones((len(P), 1), np.float32)], 1)
    C = np.broadcast_to(C, (len(P), 4)).copy()
    PARTS[(obj, mat)].append((P, N, UV, C, T))

def grid_tris(nu, nv, wu=False, wv=False):
    iu = np.arange(nu if wu else nu - 1); iv = np.arange(nv if wv else nv - 1)
    a, b = np.meshgrid(iu, iv, indexing="ij"); a = a.ravel(); b = b.ravel()
    a1 = (a + 1) % nu; b1 = (b + 1) % nv
    i00, i10, i01, i11 = a * nv + b, a1 * nv + b, a * nv + b1, a1 * nv + b1
    return np.concatenate([np.stack([i00, i10, i11], 1), np.stack([i00, i11, i01], 1)])

def grid(obj, mat, P, UV=None, wu=False, wv=False, flip=False, C=None, N=None, xf=None):
    """P[nu,nv,3]: smooth surface; normals by central differences."""
    P = np.asarray(P, float); nu, nv = P.shape[:2]
    if N is None:
        def d(P, ax, w):
            if w: return np.roll(P, -1, ax) - np.roll(P, 1, ax)
            return np.gradient(P, axis=ax)
        N = np.cross(d(P, 0, wu), d(P, 1, wv))
        bad = np.linalg.norm(N, axis=-1) < 1e-14
        N = nrm(N)
        if bad.any():   # poles
            m = nrm(np.nan_to_num(N[~bad]).mean(0)) if (~bad).any() else np.array([0, 0, 1.])
            for j in (0, nv - 1):
                if bad[:, j].all(): N[:, j] = nrm(np.nanmean(N[:, 1 if j == 0 else nv - 2], 0))
            for i in (0, nu - 1):
                if bad[i].all(): N[i] = nrm(np.nanmean(N[1 if i == 0 else nu - 2], 0))
            N = np.where(np.linalg.norm(N, axis=-1, keepdims=True) < .5, m, N)
        if flip: N = -N
    if wu and UV is not None:      # close the ring with a doubled seam, so the texture does not run backwards across the last strip
        UV = np.asarray(UV, float); P = np.concatenate([P, P[:1]]); N = np.concatenate([np.broadcast_to(N, P[:-1].shape), N[:1]]); UV = np.concatenate([UV, 2 * UV[-1:] - UV[-2:-1]]); C = None if C is None else (C if np.ndim(C) == 1 else np.concatenate([C, C[:1]])); wu = False; nu += 1
    if UV is None:
        du = np.linalg.norm(np.diff(P, axis=0, prepend=P[:1]), axis=-1).mean(1).cumsum()
        dv = np.linalg.norm(np.diff(P, axis=1, prepend=P[:, :1]), axis=-1).mean(0).cumsum()
        UV = np.stack(np.meshgrid(du, dv, indexing="ij"), -1)
    T = grid_tris(nu, nv, wu, wv)
    if xf is not None: P, N = apply(xf, P, N)
    add(obj, mat, P, N, UV, T, C if C is None or np.ndim(C) == 1 else np.asarray(C).reshape(-1, np.shape(C)[-1]))

# ---- transforms: (R 3x3 incl. scale, t)
def apply(xf, P, N=None):
    R, t = xf; P2 = P @ R.T + t
    if N is None: return P2
    return P2, nrm(N @ np.linalg.inv(R))
def compose(a, b): return a[0] @ b[0], a[0] @ b[1] + a[1]
def T(x, y, z): return np.eye(3), np.array([x, y, z], float)
def S(s): return np.eye(3) * s, np.zeros(3)
def R(axis, deg):
    a = np.radians(deg); c, s = np.cos(a), np.sin(a)
    x, y, z = nrm(np.array(dict(x=[1, 0, 0], y=[0, 1, 0], z=[0, 0, 1])[axis] if isinstance(axis, str) else axis, float))
    K = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + s * K + (1 - c) * K @ K, np.zeros(3)
def chain(*xs):
    r = xs[0]
    for x in xs[1:]: r = compose(r, x)
    return r
def frame(o, x, y, z): return np.stack([x, y, z], 1).astype(float), np.array(o, float)

class Group:
    """Record parts, then stamp them many times with transforms."""
    def __init__(self, obj): self.obj = obj; self.items = []
    def __enter__(self):
        global PARTS
        self._save = PARTS; globals()["PARTS"] = defaultdict(list); return self
    def __exit__(self, *a):
        self.items = [(k, v) for k, v in PARTS.items()]; globals()["PARTS"] = self._save
    def stamp(self, xf, obj=None, tint=None, uvo=(0, 0)):
        for (o, m), lst in self.items:
            for P, N, UV, C, Tr in lst:
                P2, N2 = apply(xf, P.astype(float), N.astype(float))
                add(obj or self.obj, m, P2, N2, UV + np.asarray(uvo, np.float32), Tr, C if tint is None else C * np.asarray([*tint, 1.0][:4], np.float32))

# ---- 2D profiles
def profile(pts, closed=False, crease=35):
    """Return (p, n, arclen, breaks) with points doubled at creases. Normals point to the right of travel."""
    p = np.asarray(pts, float); n = len(p)
    seg = np.roll(p, -1, 0) - p if closed else np.diff(p, axis=0)
    L = np.linalg.norm(seg, axis=1); d = seg / np.maximum(L, 1e-12)[:, None]
    sn = np.stack([d[:, 1], -d[:, 0]], 1)
    runs = []; cur = []
    m = len(seg); al = np.concatenate([[0], np.cumsum(L)])
    cosc = np.cos(np.radians(crease))
    def corner(i):  # vertex between seg i-1 and i
        return sn[i - 1] @ sn[i % m] < cosc
    start = 0
    if closed:
        cs = [i for i in range(m) if corner(i)]
        start = cs[0] if cs else 0
    pts_o, n_o, a_o, seg_o = [], [], [], []
    k = 0
    for j in range(m):
        i = (start + j) % m; i1 = (i + 1) % n
        first = (j == 0)
        # start vertex
        if first or corner(i):
            smooth0 = closed and first and not corner(i)
            nn = nrm(sn[i - 1] + sn[i]) if smooth0 else sn[i]
            pts_o.append(p[i]); n_o.append(nn); a_o.append(al[i]); k += 1
        a = k - 1
        last = (j == m - 1)
        nxt = (i + 1) % m
        if last and not closed: nn = sn[i]
        elif corner(i + 1 if not closed else nxt): nn = sn[i]
        else: nn = nrm(sn[i] + sn[nxt])
        pts_o.append(p[i1]); n_o.append(nn); a_o.append(al[i] + L[i]); k += 1
        seg_o.append((a, k - 1))
    return np.array(pts_o), np.array(n_o), np.array(a_o), np.array(seg_o)

def sweep(obj, mat, prof, path, up=None, closed_path=False, closed_prof=True, crease=35, C=None, xf=None, scale=None, frames=None, caps=False):
    """Sweep a 2D profile (x: along `side`, y: along `up`) along a 3D path. `up` = constant plane normal, or a per-point array."""
    path = np.asarray(path, float); n = len(path)
    if closed_path: tg = nrm(np.roll(path, -1, 0) - np.roll(path, 1, 0))
    else: tg = nrm(np.gradient(path, axis=0))
    if frames is not None: side, upv = frames
    else:
        if up is None:
            up = np.array([0, 0, 1.]) if abs(tg[:, 2]).max() < .9 else np.array([1., 0, 0])
        upv = np.broadcast_to(np.asarray(up, float), path.shape)
        side = nrm(np.cross(tg, upv)); upv = nrm(np.cross(side, tg))
        # mitre: keep section width constant around corners
    pp, pn, pa, segs = profile(prof, closed_prof, crease)
    s = np.ones(n) if scale is None else np.broadcast_to(scale, (n,))
    P = path[:, None] + (pp[None, :, 0:1] * side[:, None] + pp[None, :, 1:2] * upv[:, None]) * s[:, None, None]
    N = nrm(pn[None, :, 0:1] * side[:, None] + pn[None, :, 1:2] * upv[:, None])
    step = np.linalg.norm(np.diff(path, axis=0, prepend=path[:1]), axis=1).cumsum()
    UV = np.stack(np.broadcast_arrays(pa[None, :], step[:, None]), -1)
    k = len(pp); ni = n if closed_path else n - 1
    a = np.arange(ni)[:, None]; b = (a + 1) % n
    s0, s1 = segs[:, 0][None], segs[:, 1][None]
    i00, i01, i10, i11 = a * k + s0, a * k + s1, b * k + s0, b * k + s1
    Tr = np.concatenate([np.stack([i00, i10, i11], -1).reshape(-1, 3), np.stack([i00, i11, i01], -1).reshape(-1, 3)])
    if xf is not None:
        P, N = apply(xf, P, N)
    add(obj, mat, P, N, UV, Tr, C)
    if caps and closed_prof:
        q = np.asarray(prof, float); c = q.mean(0); m = len(q)
        for e, sg in ((0, -1), (n - 1, 1)):
            V = path[e] + ((np.vstack([q, c])[:, 0:1]) * side[e] + (np.vstack([q, c])[:, 1:2]) * upv[e]) * s[e]
            Nn = np.broadcast_to(tg[e] * sg, V.shape)
            if xf is not None: V, Nn = apply(xf, V, Nn)
            add(obj, mat, V, Nn, np.vstack([q, c]), np.stack([np.arange(m), (np.arange(m) + 1) % m, np.full(m, m)], 1), C)

def lathe(obj, mat, prof, n=48, xf=None, crease=35, closed=False, C=None, a0=0, a1=TAU):
    """Revolve (r, z) points about Z. Travel up the outside (z increasing) so normals point out."""
    pp, pn, pa, segs = profile(prof, closed, crease)
    full = abs(a1 - a0 - TAU) < 1e-6
    th = np.linspace(a0, a1, n + 1)
    c, s = np.cos(th)[:, None], np.sin(th)[:, None]
    P = np.stack([pp[None, :, 0] * c, pp[None, :, 0] * s, np.broadcast_to(pp[None, :, 1], (n + 1, len(pp)))], -1)
    N = np.stack([pn[None, :, 0] * c, pn[None, :, 0] * s, np.broadcast_to(pn[None, :, 1], (n + 1, len(pp)))], -1)
    rm = max(np.abs(pp[:, 0]).mean(), 1e-3)
    UV = np.stack(np.broadcast_arrays((th * rm)[:, None], pa[None, :]), -1)
    k = len(pp); a = np.arange(n)[:, None]; s0, s1 = segs[:, 0][None], segs[:, 1][None]
    i00, i01, i10, i11 = a * k + s0, a * k + s1, (a + 1) * k + s0, (a + 1) * k + s1
    Tr = np.concatenate([np.stack([i00, i10, i11], -1).reshape(-1, 3), np.stack([i00, i11, i01], -1).reshape(-1, 3)])
    if xf is not None: P, N = apply(xf, P, N)
    add(obj, mat, P, N, UV, Tr, C)

def sphere(obj, mat, r=1, nu=64, nv=32, xf=None, C=None, squash=1):
    th = np.linspace(0, TAU, nu + 1); ph = np.linspace(0, np.pi, nv + 1)
    d = np.stack([np.cos(th)[:, None] * np.sin(ph), np.sin(th)[:, None] * np.sin(ph), np.broadcast_to(np.cos(ph), (nu + 1, nv + 1))], -1)
    P = d * r * np.array([1, 1, squash]); N = nrm(d / np.array([1, 1, squash]))
    UV = np.stack(np.meshgrid(th * r, ph * r, indexing="ij"), -1)
    grid(obj, mat, P, UV, N=N, xf=xf, C=C)

def box(obj, mat, c, h, xf=None, C=None, bevel=0.0):
    """Axis box with optional chamfer, flat shaded. c centre, h half sizes."""
    c = np.asarray(c, float); h = np.asarray(h, float)
    for ax in range(3):
        for sg in (-1, 1):
            u, v = (ax + 1) % 3, (ax + 2) % 3
            P = np.zeros((4, 3)); P[:, ax] = sg * h[ax]
            q = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])
            P[:, u] = q[:, 0] * (h[u] - bevel); P[:, v] = q[:, 1] * (h[v] - bevel)
            N = np.zeros((4, 3)); N[:, ax] = sg
            w = P + c
            uv = np.stack([w[:, u], w[:, v]], 1) if ax != 0 else np.stack([w[:, 1], w[:, 2]], 1)
            if ax == 1: uv = np.stack([w[:, 0], w[:, 2]], 1)
            _emit(obj, mat, w, N, uv, [[0, 1, 2], [0, 2, 3]], xf, C)
    if bevel > 0:
        for ax in range(3):   # 12 edge chamfers
            u, v = (ax + 1) % 3, (ax + 2) % 3
            for su in (-1, 1):
                for sv in (-1, 1):
                    P = np.zeros((4, 3)); l = h[ax] - bevel
                    P[:, ax] = [-l, l, l, -l]
                    P[:, u] = su * np.array([h[u], h[u], h[u] - bevel, h[u] - bevel])
                    P[:, v] = sv * np.array([h[v] - bevel, h[v] - bevel, h[v], h[v]])
                    N = np.zeros((4, 3)); N[:, u] = su; N[:, v] = sv
                    _emit(obj, mat, P + c, nrm(N), np.stack([P[:, ax], P[:, v]], 1), [[0, 1, 2], [0, 2, 3]], xf, C)
        for sx in (-1, 1):   # 8 corners (left open until 25 December 2026: a black notch in every close-up)
            for sy in (-1, 1):
                for sz in (-1, 1):
                    q = np.array([sx, sy, sz], float); P = np.tile(q * (h - bevel), (3, 1)); P[np.arange(3), np.arange(3)] = q * h
                    _emit(obj, mat, P + c, nrm(np.tile(q, (3, 1))), P[:, :2], [[0, 1, 2]] if sx * sy * sz > 0 else [[0, 2, 1]], xf, C)

def _emit(obj, mat, P, N, uv, tr, xf, C):
    if xf is not None: P, N = apply(xf, P, N)
    add(obj, mat, P, N, uv, tr, C)

def tube(obj, mat, path, r, k=10, closed=False, xf=None, C=None, up=None, caps=False):
    a = np.arange(k) / k * TAU
    sweep(obj, mat, np.stack([np.cos(a), np.sin(a)], 1) * r, path, up=up, closed_path=closed, crease=80, xf=xf, C=C, caps=caps)

def circle(r, n, z=0, a0=0): 
    a = a0 + np.arange(n) / n * TAU
    return np.stack([r * np.cos(a), r * np.sin(a), np.full(n, z)], 1)

# ---- pointed arch
class Arch:
    """Pointed arch, half span hs, rise h (centres on the springing line)."""
    def __init__(s, hs, h):
        s.hs, s.h = hs, h; s.c = max((h * h - hs * hs) / (2 * hs), 0); s.r = hs + s.c
    def curve(s, n=33, off=0.0):
        """Left springer -> apex -> right springer, offset outward by off. 2D (s, z)."""
        r = s.r + off; amax = np.arccos(min(s.c / r, 1))
        a = np.linspace(0, amax, n)
        right = np.stack([-s.c + r * np.cos(a), r * np.sin(a)], 1)
        left = right[::-1][:0]
        L = right * [-1, 1]
        return np.vstack([L, right[::-1][1:]])
    def z(s, x, off=0.0):
        r = s.r + off
        return np.sqrt(np.maximum(r * r - (np.abs(x) + s.c) ** 2, 0))

def finalize(tint=None):
    """Concatenate; make winding agree with normals. Returns {obj|mat: arrays}."""
    out = {}
    for (o, m), lst in PARTS.items():
        off = 0; Ps, Ns, Us, Cs, Ts = [], [], [], [], []
        for P, N, UV, C, Tr in lst:
            Ps.append(P); Ns.append(N); Us.append(UV); Cs.append(C); Ts.append(Tr + off); off += len(P)
        P, N, UV, C, Tr = map(np.concatenate, (Ps, Ns, Us, Cs, Ts))
        a, b, c = P[Tr[:, 0]].astype(float), P[Tr[:, 1]].astype(float), P[Tr[:, 2]].astype(float)
        g = np.cross(b - a, c - a); ar = np.linalg.norm(g, axis=1)
        keep = ar > 1e-10
        f = (g * (N[Tr].astype(float).sum(1))).sum(1) < 0
        Tr[f] = Tr[f][:, [0, 2, 1]]; Tr = Tr[keep]
        if tint is not None: C = tint(o, m, P, C)
        N = nrm(N)
        out[f"{o}|{m}"] = dict(P=P.astype(np.float32), N=N.astype(np.float32), UV=UV.astype(np.float32), C=C.astype(np.float32), T=Tr.astype(np.int32))
    return out
