"""Trees of the city: grown, not drawn. Limbs are set like a gardener's cuts, then every branch grows towards free light (space colonisation, Runions 2007), branches are as thick as the twigs they feed, trunk, limbs and roots are one skin, and leaves are two materials at once, one that reflects and one that glows when a lamp hangs behind it. On the skin of the close versions sit the things that make bark: loose scales, peeling strips, corky pores in rows, lichen, moss on the roots.

Every tree is one mesh with the ground at z = 0, best side to -Y, and may be turned to any heading. The trunk goes on 25 cm below the ground, roots run out to .9 m and dive 17 cm: set z = 0 at the height of the paving or the earth, never above it. Sizes are width x height in metres.
  trees.a0, a1   zelkova, the avenue tree: a vase of limbs      9.6 x 12     trees.b0, b1   black pine cut into clouds, 9 x 9, a straw winter belt round the trunk; b1 leans, its long arm (to +X 6.2 m) rests on a cedar crutch. trees.b0_ropes: winter ropes (yukitsuri) for b0, a cedar pole with 40 straw ropes to the tips of its boughs, 9.9 m high: same placement as the tree
  trees.c0       cherry in blossom, a broad umbrella            8 x 7.2      trees.c1       weeping cherry, strands down to 1 m, 6 x 6.7
  trees.d0       slim cypress                                   2.5 x 13.9   trees.e0, e1   maple in tiers, red and gold, 7.8 x 5.8
  trees.f0       date palm with fruit                           5.8 x 11     trees.g0       hedge block 3 x 1 x 1, along X, blocks may stand end to end at 3 m
  trees.h0       hanging garden for a balcony, 1.6 wide: the lip of the wall is the line y = 0, z = 0; it hangs 1.35 m down on the -Y side and needs .3 m of ledge on the +Y side
Four versions of each, same skeleton, same outline, same colour:
  fine("c0")       up to 6 m away. Call it from this module (any but h0); it returns "trees.c0_fine": twigs placed as copies, leaves with teeth and rain drops, flowers with stamens, bark in cells of 5 mm with scales, strips and pores as pieces of their own down to the earth. 370,000 to 1,220,000 (cypress 27,000, hedge 2,100) unique triangles, 1,500 to 12,500 copies. The line-up has made a0, b1, c0, c1, d0, e0, f0, g0.
  trees.<k>        6 to 25 m. 92,000 to 150,000 triangles.
  trees.<k>_md     25 to 250 m, for avenues and gardens. 30,000 to 78,500 triangles, leaves in their true shape and nearly their true size; the two cherries up to 200,000, with round petals of 3 cm in small bunches.
  trees.<k>_lo     from 250 m. 3,200 to 6,700 triangles, the street trees a0 and a1 just under 2,000: cards that each stand for many leaves and together fill the same outline and leave the same gaps (see far).
  trees.a0_lit, c0_lit, e0_lit   assemblies: the tree with 56, 46 or 38 glass lanterns (one light each: a flame in a frosted sleeve in clear glass; two in ten are off). Also _lit_fine, _lit_md (all lanterns, plain drops with cap and cable) and _lit_lo (a quarter as many round ones, and three lamps hidden in the forks that light the leaves; as bright together). The lanterns alone: trees.<k>_bulbs, _bulbs_md, _bulbs_lo; one alone: trees.lantern27, 35, 22, hung at its cap. They are soft: let trees.<k>_lights do the lighting of the crown.
For the light, the easy way:
  trees.<k>_lights    an assembly for every kind (a0 to h0): ground lamps round the foot, lamps in the forks for the inside and top of the crown, path lights for the bed, with the right strengths. Put it with the same placement as the tree, in any of its versions.
  trees.spot          bronze garden lamp, 36 cm, shines up and towards +Y, 24 degrees off the vertical, its hood cut at a slant: long towards people, short towards the tree. 1.6 to 3 m in front of a trunk, scaled by 1 to 1.7, or .7 in a fork
  trees.spot_white    the same with a whiter lamp (4300 K), which keeps cherry blossom pink
  trees.spot_narrow   the same with a deep snoot, for slim trees: 2.75 m from a cypress, scaled by 1.5. trees.spot_high: steeper and three times as strong, for tops at 12 m
  trees.spot_low      the same leaning 46 degrees, .55 as large, 1 m from the trunk: for the roots and the lowest metre. trees.spot_low_white: whiter
  trees.glow          path light, 46 cm: a pool of light on the bed and the foot of the trunk
For the ground:
  trees.bed, bed_c, bed_e0, bed_e1   the earth a tree stands in, 2.4 m across: a mound of 5 cm with cushions of moss, lily turf, crumbs, bark and pebbles (with petals, red or gold leaves); its rim dips 8 cm below z = 0, so set it at the height of the paving. bed_long: the same for a hedge, 3.3 x 1.4 m. All of them also as _fine, for a camera within 6 m: moss in cushions of 420 shoots each
  trees.ring, ring_long              the kerb of granite setts that goes round them, 2.6 m and 3.6 x 1.6 m, 4 cm above z = 0 and 13 cm below
  trees.c_fall, e0_fall, e1_fall     fallen petals and leaves for flat ground, 11 m across     trees.c_drift   petals on the wind under a cherry, drifting to +X
Assembly `trees`: the line-up on wet stone. y = 0 the best ones, y = 25 _md, y = 250 _lo, each row at the distance it is made for. Middle and far versions next to each other at 120, 300 and 900 m: ./city.sh trees --root trees.pair --views n120a,n120b,n300,n900,t0,…,t11. A few trees alone, in much less time: ./city.sh trees --root trees.show_c0_b1 --views c0,c0_bark,c0_hand,c0_foot,c0_up,c0_mid,b1,…"""
from citykit import *
from scipy.spatial import cKDTree
from functools import partial
import geo, os, re, sys
def add(obj, mat, P, *a, **k): return geo.add(obj, mat, P, *a, **k) if np.size(P) else None      # nothing to add is not a part
UP = np.array([0, 0, 1.])
# ---------------------------------------------------------------- materials: a leaf is two things at once, a surface that reflects (diel) and a sheet that glows when light stands behind it (pane, thru 0). Every crown mixes both.
def thru(name, c): return material("trees_" + name, kind="pane", color=c, rough=.6, ior=1.0, thru=0.0)
def blade(name, c, r=.34, ior=1.40): return material("trees_" + name, kind="diel", color=c, rough=r, ior=ior)      # wet after the rain: a gloss that picks up every lamp
blade("twig", (.070, .050, .036), .62); GREEN = blade("leaf", (.048, .118, .023)), thru("green", (.18, .40, .034)); DARK = blade("needle", (.031, .092, .028)), thru("needle_thru", (.063, .160, .028)); RED = blade("red", (.27, .030, .014)), thru("red_thru", (.52, .045, .014)); GOLD = blade("gold", (.40, .20, .022)), thru("gold_thru", (.66, .36, .030)); PETAL = blade("petal", (.78, .62, .68), .50, 1.35), thru("petal_thru", (.71, .58, .66)); WET = blade("wet", (.048, .118, .023), .22, 1.42); BARK = np.array([.14, .13, .12]); blade("bark", tuple(BARK), .88, 1.4); blade("silver", (.17, .22, .15)), thru("silver_thru", (.16, .24, .10))
material("trees_shade", kind="diel", color=(.0050, .0085, .0042), rough=1.0, ior=1.12)      # the dark inside a hedge or a cypress: no gloss at all
material("trees_drop", kind="glass", ior=1.333, absorb=(1, 1, 1), dens=0.0)
# ---------------------------------------------------------------- noise
def _h(i, s): i = i.astype(np.uint64); v = (i[..., 0] * np.uint64(73856093)) ^ (i[..., 1] * np.uint64(19349663)) ^ (i[..., 2] * np.uint64(83492791)) ^ np.uint64(s * 2654435761 % 2 ** 32); v = (v ^ (v >> np.uint64(13))) * np.uint64(1274126177); v ^= v >> np.uint64(16); return (v & np.uint64(0xffffff)).astype(float) / 0xffffff * 2 - 1
def noise(p, s=0):
    p = np.asarray(p, float); i = np.floor(p).astype(np.int64); f = p - i; f = f * f * (3 - 2 * f); o = 0
    for a in (0, 1):
        for b in (0, 1):
            for c in (0, 1): o = o + (f[..., 0] if a else 1 - f[..., 0]) * (f[..., 1] if b else 1 - f[..., 1]) * (f[..., 2] if c else 1 - f[..., 2]) * _h(i + np.array([a, b, c]) + 100000, s)
    return o
def curve(pts, step=.25):
    """Smooth curve through the points, sampled about every step."""
    from scipy.interpolate import PchipInterpolator, CubicSpline
    p = np.asarray(pts, float); t = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]; n = max(int(np.ceil(t[-1] / step)), 2); return (CubicSpline(t, p) if len(p) > 2 else PchipInterpolator(t, p))(np.linspace(0, t[-1], n + 1))
def perp(t, ref=UP):
    x = np.cross(t, ref); l = np.linalg.norm(x, axis=-1, keepdims=True); return np.where(l > .05, x / np.maximum(l, 1e-9), nrm(np.cross(t, [1., .3, 0])))
def turn(v, k, a):
    """Turn vectors v about unit axes k by angles a."""
    a = np.asarray(a)[..., None]; return v * np.cos(a) + np.cross(k, v) * np.sin(a) + k * (k * v).sum(-1, keepdims=True) * (1 - np.cos(a))
# ---------------------------------------------------------------- wood: one skin over trunk, limbs and roots. Every branch is a chain of round cones; where two come close they flow into each other (a smooth union), each skin gives way to the other along the line where both are equally near, and the bark swells into a ridge in the fork.
_G = nrm(np.random.default_rng(5).normal(0, 1, (64 ** 3, 3))).astype(np.float32) * 1.9; _Q = np.float32([[.768, .512, -.384], [-.640, .614, -.461], [0, .600, .800]]); _Z = np.float32([[.875, .484, 0], [-.484, .875, 0], [0, 0, 1]])
def fnoise(p, s=0):
    """Gradient noise (Perlin 1985), about -1 to 1, one bump per unit."""
    p = np.asarray(p, np.float32) + np.float32([(s * 7.13) % 64, (s * 3.77) % 64, (s * 11.9) % 64]); i = np.floor(p); f = p - i; i = i.astype(np.int32); w = f * f * f * (f * (f * 6 - 15) + 10); x, y, z = [((i[..., k] & 63), ((i[..., k] + 1) & 63)) for k in range(3)]; X, Y, Z = f[..., 0], f[..., 1], f[..., 2]; wx, wy, wz = w[..., 0], w[..., 1], w[..., 2]; o = []
    def g(a, b, c): v = _G[(x[a] << 12) + (y[b] << 6) + z[c]]; return v[..., 0] * (X - a) + v[..., 1] * (Y - b) + v[..., 2] * (Z - c)
    for a in (0, 1): u0 = g(a, 0, 0); u0 += (g(a, 0, 1) - u0) * wz; u1 = g(a, 1, 0); u1 += (g(a, 1, 1) - u1) * wz; o.append(u0 + (u1 - u0) * wy)
    return (o[0] + (o[1] - o[0]) * wx).astype(float)
sst = lambda v: (lambda t: t * t * (3 - 2 * t))(np.clip(v, 0, 1))
class Chain:
    """One branch as the skin sees it: axis, radius, and a search tree to ask how far away it is."""
    def __init__(s, p, r, t, kind="limb"):
        from scipy.interpolate import CubicSpline; k = np.r_[True, np.diff(t) > 1e-6]; s.p, s.r, s.t, s.kind = p[k], r[k], t[k], kind; s.L = s.t[-1]; s.cs = CubicSpline(s.t, s.p) if len(s.t) > 2 else lambda u: np.stack([np.interp(u, s.t, s.p[:, i]) for i in range(3)], -1)
        m = int(np.clip(np.ceil(s.L / np.clip(.45 * np.median(s.r), .008, .04)), 4, 900)); u = np.linspace(0, s.L, m + 1); s.c = s.cs(u); s.cr = np.interp(u, s.t, s.r); s.cu = u; R = s.cr.max(); s.lo, s.hi = s.c.min(0) - R, s.c.max(0) + R; s._t = None
        X = np.zeros((m + 1, 3)); T_ = nrm(np.gradient(s.c, axis=0)); x = np.eye(3)[np.argmin(abs(T_[0]))]
        for i in range(m + 1): x = x - T_[i] * (T_[i] @ x); x = x / np.sqrt(x @ x); X[i] = x      # a frame that turns no more than it must
        s.X, s.T_ = X, T_
    def at(s, u): i = lambda A: np.stack([np.interp(u, s.cu, A[:, k]) for k in range(3)], -1); T_ = nrm(i(s.T_)); X = i(s.X); X = nrm(X - T_ * (X * T_).sum(-1, keepdims=True)); return s.cs(u), T_, X, np.cross(T_, X), np.interp(u, s.t, s.r)
    def dist(s, x):
        """Distance to the bark (negative inside), the way out, and the radius there."""
        if s._t is None: s._t = cKDTree(s.c)
        k = np.clip(s._t.query(x)[1], 1, len(s.c) - 2); best = np.full(len(x), 1e9); n = np.zeros((len(x), 3)); rr = np.zeros(len(x))
        for i in (k - 1, k): a, b = s.c[i], s.c[i + 1] - s.c[i]; h = np.clip(((x - a) * b).sum(1) / np.maximum((b * b).sum(1), 1e-12), 0, 1); q = x - a - b * h[:, None]; l = np.linalg.norm(q, axis=1); R = s.cr[i] * (1 - h) + s.cr[i + 1] * h; d = l - R; m = d < best; best[m] = d[m]; n[m] = q[m] / np.maximum(l[m], 1e-9)[:, None]; rr[m] = R[m]
        return best, n, rr
class Bark:      # what a bark function gets to know
    def __init__(s, seed, res, R, kind): s.s, s.res, s.R, s.kind = seed, res, R, kind
    def N(s, p, f, k=0): f = np.broadcast_to(np.asarray(f, float), (3,)); g = np.clip((.80 - s.res * f.max()) / .38, 0, 1); return g * fnoise((np.asarray(p, np.float32) @ (_Q if f.min() == f.max() else _Z)) * f, s.s + k) if g.max() > 0 else np.zeros(len(p))      # relief finer than the mesh can carry fades out instead of turning into grit
    def ring(s, a, u, k, h, j=0): return fnoise(np.stack([np.cos(a) * k, np.sin(a) * k, u * h], -1), s.s + j)
SIDES = 6 * 2 ** np.arange(9)
def sheet(chains, i, bark, seed, step, edge, foot=0.0, quick=False):
    """The skin of one chain where it is the outermost one. step(r, z), edge(r, z): length and width of its cells. Returns points, normals, coordinates along and round the branch, triangles, colour, and the rings, for whatever sits on the bark.
    quick: where two branches flow together is worked out on cells of 1.5 cm and laid over the fine ones, for skins with cells of a few millimetres."""
    ch = chains[i]; g = np.linspace(0, ch.L, max(int(ch.L / .01), 8)); c, _, _, _, r = ch.at(g); d = 1 / step(r, c[:, 2]); n = np.r_[0, np.cumsum((d[1:] + d[:-1]) / 2 * np.diff(g))]; m = max(int(np.ceil(n[-1])), 2); u = np.interp(np.linspace(0, n[-1], m + 1), n, g); c, T_, X, Y, r = ch.at(u); m += 1
    want = np.maximum(TAU * r / edge(r, c[:, 2]), 3); k0 = 6
    if quick: w_ = np.quantile(want, .8) * .9; k0 = min((4, 5, 6, 7), key=lambda q: q * 2 ** np.ceil(np.log2(max(w_ / q, 1))))      # four to seven sides at the start, whatever comes closest to the width asked for once doubled
    lv = np.clip(np.ceil(np.log2(np.maximum(want / k0, 1)) - .25), 0, 8 if quick else 7).astype(int); lv = np.maximum.accumulate(lv[::-1])[::-1]
    for j in range(1, m): lv[j] = max(lv[j], lv[j - 1] - 1)
    k = k0 * 2 ** lv; base = np.r_[0, np.cumsum(k + 1)]; V = base[-1]; ri = np.repeat(np.arange(m), k + 1); j = np.arange(V) - base[ri]; a = TAU * j / k[ri]; R, C0, U = r[ri], c[ri], u[ri]; D = X[ri] * np.cos(a)[:, None] + Y[ri] * np.sin(a)[:, None]
    near = [q for q in range(len(chains)) if q != i and (chains[q].lo < ch.hi + .2).all() and (chains[q].hi > ch.lo - .2).all()]; soft = lambda q, ra, rb: (1.5 if "root" in (ch.kind, chains[q].kind) else 1.15) * np.minimum(ra, rb)
    def settle(C0, D, R):
        """Where the skin lies for these corners: distance from the axis, normal, how far inside its own territory, the other's radius, how sharp the fold."""
        V = len(R); s = R.copy(); P = C0 + D * s[:, None]; N = D.copy(); away = np.full(V, 1e3); ro = R.copy(); conc = np.zeros(V); act = {}
        for q in near:      # which corners feel another branch at all
            b = chains[q]; z = np.flatnonzero(((P > b.lo - .75 * R[:, None] - .02) & (P < b.hi + .75 * R[:, None] + .02)).all(1))
            if len(z): e, _, rb = b.dist(P[z]); z = z[e < 2.0 * np.minimum(R[z], rb) + .02]; len(z) and act.__setitem__(q, z)
        if not act: return s, N, away, ro, conc
        A = np.unique(np.concatenate(list(act.values()))); pos = np.full(V, -1); pos[A] = np.arange(len(A)); act = {q: pos[z] for q, z in act.items()}; n_ = len(A)
        def field(x):
            e, w, rr = ch.dist(x); eo = np.full(n_, 1e3); wo = np.zeros((n_, 3)); rO = np.full(n_, .01); L = []
            for q, z in act.items(): f, v, rb = chains[q].dist(x[z]); L.append((q, z, f, v, rb)); b = f < eo[z]; eo[z[b]] = f[b]; wo[z[b]] = v[b]; rO[z[b]] = rb[b]
            mn = np.minimum(e, eo); own = e <= eo; F = mn.copy(); G = np.where(own[:, None], w, wo); rm = np.where(own, rr, rO)
            for q, z, f, v, rb in [(i, np.arange(n_), e, w, rr)] + L: K = soft(q, rm[z], rb); h = np.where((own[z] if q == i else f <= mn[z] + 1e-12), 0, np.clip(1 - (f - mn[z]) / np.maximum(K, 1e-6), 0, 1)); F[z] -= h * h * K / 4; G[z] += (v - G[z]) * (h / 2)[:, None]
            return F, G, e, eo, w, wo, rO
        sa = s[A] * .8; top = R[A] * 1.05 + np.minimum(R[A] * .9, .16)
        for _ in range(6): F = field(C0[A] + D[A] * sa[:, None])[0]; sa = np.clip(sa - .92 * F, .3 * R[A], top)
        x = C0[A] + D[A] * sa[:, None]; F, G, e, eo, w, wo, rO = field(x); s[A] = sa; N[A] = nrm(G); away[A] = eo - e; ro[A] = rO; conc[A] = np.clip(-(w * wo).sum(1), 0, 1); return s, N, away, ro, conc
    if quick and V > 6000:
        mc = max(int(np.ceil(ch.L / np.clip(.16 * float(np.median(ch.cr)), .007, .018))), 4); uc = np.linspace(0, ch.L, mc + 1); kc = int(np.clip(np.ceil(TAU * ch.cr.max() / .016), 16, 128)); cc, _, Xc, Yc, rc = ch.at(uc); ac = np.arange(kc) / kc * TAU; Dc = Xc[:, None] * np.cos(ac)[None, :, None] + Yc[:, None] * np.sin(ac)[None, :, None]; q = settle(np.repeat(cc, kc, 0), Dc.reshape(-1, 3), np.repeat(rc, kc))
        y = np.clip(U / ch.L * mc, 0, mc - 1e-6); jy = y.astype(int); fy = y - jy; x = (a / TAU * kc) % kc; jx = x.astype(int) % kc; fx = x - np.floor(x); jx1 = (jx + 1) % kc; w4 = [(jy * kc + jx, (1 - fy) * (1 - fx)), (jy * kc + jx1, (1 - fy) * fx), ((jy + 1) * kc + jx, fy * (1 - fx)), ((jy + 1) * kc + jx1, fy * fx)]; lay = lambda Q: sum(Q[o] * (w[:, None] if Q.ndim == 2 else w) for o, w in w4)
        s = lay(q[0] / np.repeat(rc, kc)) * R; N = nrm(lay(q[1])); away = lay(np.minimum(q[2], 9.0)); away = np.where(away > 1, 1e3, away); ro = lay(q[3]); conc = lay(q[4])
    else: s, N, away, ro, conc = settle(C0, D, R)
    P = C0 + D * s[:, None]; res = np.maximum(np.gradient(u)[ri], TAU * R / k[ri]); q = Bark(seed, res, float(np.median(ch.cr)), ch.kind); dh, col, gl = bark(a, U, R, P, q); dh = np.clip(dh, -.32 * R, .32 * R)
    rm = np.minimum(R, ro); W = sst(np.abs(away) / (.22 * rm + .007)); Wc = sst(np.abs(away) / (.09 * rm + .006)); fold = q.N(P, (26, 26, 60), 42) + .5 * q.N(P, 70, 49); rid = np.exp(-(away / ((.010 + .13 * rm) * (1 + .35 * q.N(P, 22, 39)))) ** 2) * np.sqrt(conc) * np.clip(rm / .05, .25, 1.2) * (away < 900); com = RELIEF[bark] * (.0045 * q.N(P, 34, 40) + .005 * q.N(P, (17, 17, 24), 41) + .0025 * q.N(P, 66, 38))
    H = dh * W + com * (1 - W) + rid * (.017 + .009 * fold); mean = MEAN[bark]; col = col * Wc[:, None] + (mean * (.72 + .3 * q.N(P, 30, 43))[:, None]) * (1 - Wc)[:, None]; col = col * (1 - .42 * rid * (.75 + .5 * fold))[:, None]; gl = gl * W + (1 - W)
    if foot:      # damp earth and a thin green film at the foot; quick: the film is only a hint, because cushions of moss sit there as pieces
        moss = sst(1.5 * q.N(P, 5, 44) + .9 * q.N(P, 16, 45) + .5 * q.N(P, 44, 37) + .40 - .9 * P[:, 2] / foot + .45 * N[:, 2]) * (P[:, 2] < 2.2 * foot); wet = np.clip(1 - P[:, 2] / ((.35 if quick else .8) * foot), 0, 1); H = H + (0 if quick else wet * (.004 * q.N(P, 40, 35) + .0035 * q.N(P, 90, 36))); col = col * (1 - (.30 if quick else .42) * wet)[:, None]; col = lerp(col, np.array([.036, .050, .013]) * (.8 + .7 * q.N(P, 60, 47))[:, None], (.38 if quick else .80) * moss); H = H + (.0012 if quick else .0035) * moss * (1 + .8 * q.N(P, 70, 48)); gl = gl * (1 + .3 * moss)
    P = P + N * H[:, None]; I = []
    same = np.flatnonzero(k[1:] == k[:-1]); half = np.flatnonzero(k[1:] < k[:-1])
    if len(same): t = np.repeat(same, k[same]); o = np.arange(len(t)) - np.repeat(np.r_[0, np.cumsum(k[same])[:-1]], k[same]); A0, B0 = base[t] + o, base[t + 1] + o; I += [np.stack([A0, A0 + 1, B0 + 1], 1), np.stack([A0, B0 + 1, B0], 1)]
    if len(half): t = np.repeat(half, k[half + 1]); o = np.arange(len(t)) - np.repeat(np.r_[0, np.cumsum(k[half + 1])[:-1]], k[half + 1]); A0, B0 = base[t] + 2 * o, base[t + 1] + o; I += [np.stack([A0, A0 + 1, B0], 1), np.stack([A0 + 1, B0 + 1, B0], 1), np.stack([A0 + 1, A0 + 2, B0 + 1], 1)]
    F = np.concatenate(I); one = np.arange(V); one[base[1:] - 1] = base[:-1]; f = np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]]); out = np.sign((f * N[F[:, 0]]).sum()); M = np.stack([sum(np.bincount(one[F[:, c_]], f[:, x], V) for c_ in range(3)) for x in range(3)], 1) * out; M = nrm(M[one]); z = sst(np.abs(away) / (.60 * rm + .004))[:, None]; M = nrm(M * z + N * (1 - z)); bad = (M * N).sum(1) < .25; M[bad] = nrm(M[bad] + 1.2 * N[bad])
    marg = .45 * rm + .010 + res; gone = np.clip(-away, 0, marg); P = P - N * (.10 * gone + .50 * np.maximum(gone - res, 0))[:, None]; F = F[~(away[F] < -marg[F]).all(1)]
    UV = np.stack([a / TAU * max(1, round(TAU * q.R / TEX)) * TEX, U + 3.1 * i], 1); return P, M, UV, F, np.c_[col, gl], (u, k, base, r, away)
class Skin:
    """Puts small things on a skin that sheet() made: a place is a length u along the branch and an angle a round it, and at() finds the bark there, relief and all."""
    def __init__(s, sh): s.P, s.N, s.UV, _, s.C, (s.u, s.k, s.base, s.r, s.away) = sh; s.nr = float(np.median(s.r)); s.uvk = s.UV[s.base[1] - 1, 0] / TAU; s.uv0 = s.UV[0, 1] - s.u[0]
    def _row(s, j, a, X): c = np.mod(a, TAU) / TAU * s.k[j]; i = np.minimum(c.astype(int), s.k[j] - 1); f = (c - i)[..., None]; b = s.base[j] + i; return X[b] * (1 - f) + X[b + 1] * f
    def at(s, u, a, want="PN"): u, a = np.broadcast_arrays(np.asarray(u, float), np.asarray(a, float)); j = np.clip(np.searchsorted(s.u, u, "right") - 1, 0, len(s.u) - 2); f = np.clip((u - s.u[j]) / np.maximum(s.u[j + 1] - s.u[j], 1e-9), 0, 1)[..., None]; q = [s._row(j, a, getattr(s, w)) * (1 - f) + s._row(j + 1, a, getattr(s, w)) * f for w in want]; return [nrm(x) if w == "N" else x for x, w in zip(q, want)]
    def uv(s, u, a): return np.stack(np.broadcast_arrays(a * s.uvk, u + s.uv0), -1)
    def spread(s, n, g, rmin=.04, ok=None, margin=.03, lo=0.0):
        """About n places, evenly over the bark of branches thicker than rmin; ok(points) says how welcome a thing is there (0 to 1)."""
        w = np.r_[np.diff(s.u), 0] * s.r * (s.r > rmin)
        if w.sum() <= 0: return np.zeros(0), np.zeros(0), np.zeros(0)
        m = 3 * n + 20; i = g.choice(len(s.u), m, True, w / w.sum()); u = s.u[i] + g.random(m) * np.r_[np.diff(s.u), 0][i]; a = g.uniform(0, TAU, m); P, A = s.at(u, a, ("P",))[0], s.away[s.base[i] + np.minimum((a / TAU * s.k[i]).astype(int), s.k[i] - 1)]; q = (A > margin) & (P[:, 2] > lo); q &= g.random(m) < (1 if ok is None else ok(P)); i = np.flatnonzero(q)[:n]; return u[i], a[i], s.r[np.clip(np.searchsorted(s.u, u[i]) - 1, 0, len(s.r) - 1)]
    def area(s, rmin=.04, z=9): c = s.P[s.base[:-1], 2]; return float((np.r_[np.diff(s.u), 0] * s.r * (s.r > rmin) * (c < z)).sum() * TAU)
def pieces(obj, mat, V, F, ref, C, UV):
    """Many small bodies with the same net of triangles: V (n, v, 3); the normals come from the faces and look to the side of ref (n, v, 3)."""
    n, v = V.shape[:2]
    if not n: return
    f = np.cross(V[:, F[:, 1]] - V[:, F[:, 0]], V[:, F[:, 2]] - V[:, F[:, 0]]); s = np.sign((f * ref[:, F].sum(2)).sum(-1, keepdims=True)); f = f * np.where(s == 0, 1, s); N = np.zeros_like(V); [np.add.at(N, (slice(None), F[:, i]), f) for i in range(3)]; N = nrm(N); bad = (N * ref).sum(-1) < .15; N[bad] = nrm(N[bad] + ref[bad]); add(obj, mat, V.reshape(-1, 3), N.reshape(-1, 3), np.broadcast_to(UV, (n, v, 2)).reshape(-1, 2), (F[None] + (np.arange(n) * v)[:, None, None]).reshape(-1, 3), np.clip(np.broadcast_to(C, (n, v, np.shape(C)[-1])), 0, 2.5).reshape(n * v, -1))
def fan(K, rings, closed=True):
    """Triangles between a middle point and rings of K points each, one after the other."""
    j = np.arange(K); l = (j + 1) % K; F = [np.stack([0 * j, 1 + j, 1 + l], 1)]
    for i in range(rings - 1): a, b = 1 + i * K, 1 + (i + 1) * K; F += [np.stack([a + j, b + j, b + l], 1), np.stack([a + j, b + l, a + l], 1)]
    return np.concatenate(F)
TEX = .46
# ---------------------------------------------------------------- the skeleton: limbs drawn by hand, then branches that grow towards free space (space colonisation, Runions 2007)
class Tree:
    def __init__(s, seed): s.P = np.zeros((0, 3)); s.par = np.zeros(0, int); s.r = np.random.default_rng(seed); s.seed = seed
    def at(s, z): return np.stack([np.interp(z, s.P[:, 2], s.P[:, i]) for i in range(3)], 1)      # a palm's axis at the height z
    def limb(s, pts, parent=-1, step=.25):
        p = curve(pts, step); p = p if parent < 0 else p[1:]; n0 = len(s.P); s.P = np.r_[s.P, p]; s.par = np.r_[s.par, [parent], np.arange(n0, n0 + len(p) - 1)].astype(int); return np.arange(n0, n0 + len(p))
    def near(s, p): return int(np.argmin(np.linalg.norm(s.P - np.asarray(p, float), axis=1)))
    def grow(s, A, di, dk, step, up=(0, 0, .1), inertia=.35, jitter=.12, iters=160, frm=0):
        A = np.asarray(A, float); up = np.asarray(up, float)
        for _ in range(iters):
            if not len(A): break
            d, j = cKDTree(s.P[frm:]).query(A, distance_upper_bound=di); ok = np.isfinite(d)
            if not ok.any(): break
            j = j[ok] + frm; D = np.zeros_like(s.P); np.add.at(D, j, nrm(A[ok] - s.P[j])); u = np.unique(j); pa = s.par[u]; back = np.where(pa[:, None] >= 0, nrm(s.P[u] - s.P[np.maximum(pa, 0)]), up)
            Q = s.P[u] + step * nrm(nrm(D[u]) + inertia * back + up + s.r.normal(0, jitter, (len(u), 3))); free = cKDTree(s.P).query(Q)[0] > .45 * step; Q, u = Q[free], u[free]
            if not len(Q): A = A[~ok]; continue
            s.P = np.r_[s.P, Q]; s.par = np.r_[s.par, u]; A = A[cKDTree(Q).query(A)[0] > dk]
        return s
    def finish(s, r0, rt, smooth=2, frm=0, c=.12):
        """Pipe model: a branch is as thick as the twigs it feeds. r0 at the foot, rt at the tips."""
        n = len(s.P); par = s.par
        for _ in range(smooth):
            cnt = np.bincount(par[1:], minlength=n); m = np.zeros((n, 3)); np.add.at(m, par[1:], s.P[1:]); in_ = (cnt > 0) & (par >= 0) & (np.arange(n) >= frm); q = s.P.copy(); q[in_] = .5 * s.P[in_] + .25 * s.P[par[in_]] + .25 * m[in_] / cnt[in_, None]; s.P = q
        seg = np.where(par >= 0, np.linalg.norm(s.P - s.P[np.maximum(par, 0)], axis=1), 0); s.tip = np.bincount(par[1:], minlength=n) == 0; w = s.tip + c * seg / max(np.median(seg[1:]), 1e-6)
        for i in range(n - 1, 0, -1): w[par[i]] += w[i]
        w = np.maximum(w, 1); s.w = w; s.rd = np.zeros(n); s.rad = rt * w ** (np.log(r0 / rt) / np.log(w[0])); best = np.full(n, -1); bw = np.zeros(n); d = nrm(s.P - s.P[np.maximum(par, 0)]); s.d = d
        for i in range(1, n):
            e = d[i] @ d[par[i]] if par[i] > 0 else 1; q = w[i] * (.35 + max(e, 0))
            if e > .15 and q > bw[par[i]]: bw[par[i]] = q; best[par[i]] = i
        s.chains = []
        for i in range(n):
            if par[i] >= 0 and best[par[i]] == i: continue
            ch = [par[i]] if par[i] >= 0 else []; j = i
            while j >= 0: ch.append(j); j = best[j]
            if len(ch) > 1: s.chains.append((np.array(ch), par[i] >= 0))
        return s
    def radii(s, ch, side, flare=1.0, fh=.5):
        """Radii along one branch: evened out, swelling into the collar where it leaves its parent, or towards the foot."""
        r = s.rad[ch].copy(); p = s.P[ch]; t = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
        if side:
            r[0] = r[1]; q = j = ch[0]; g = 0; big = s.rad[ch[1]] > .011; R0 = s.rd[j] or s.rad[j]
            while big and s.par[q] >= 0 and g < .9 * R0: g += np.linalg.norm(s.P[q] - s.P[s.par[q]]); q = s.par[q]
        for i in range(1, len(r)): r[i] = max(r[i], r[i - 1] * (.74 if r[i - 1] > .008 else .5))
        for _ in range(3): r[1:-1] = np.exp(.25 * np.log(r[:-2]) + .5 * np.log(r[1:-1]) + .25 * np.log(r[2:]))
        if r[-1] > .008: r *= .10 + .90 * np.clip((t[-1] - t) / min(.80, .6 * t[-1]), 0, 1) ** .7
        if side: r = np.minimum(r * (1 + (.34 if big else .75) * np.exp(-t / (3.2 * r[0] + .01))), max(R0 * .85, min(r[0], R0)))
        else: r = r * (1 + (flare - 1) * np.exp(-t / fh * 1.8))
        s.rd[ch[int(side):]] = r[int(side):]
        if side and q != j: p = np.r_[s.P[q][None], p]; r = np.r_[min(r[0], .55 * R0), r]; t = np.r_[0, t + np.linalg.norm(p[1] - p[0])]
        return p, r, t
    def spurs(s, R0, n, reach, seed):
        """Roots: they leave the trunk half a metre up as ridges, run out over the ground and dive below it."""
        g = np.random.default_rng(seed); out = []; a0 = g.uniform(0, TAU); foot = lambda z: np.array([np.interp(z, s.P[:40, 2], s.P[:40, k]) for k in (0, 1)] + [z])
        for i in range(n):
            a = a0 + (i + g.uniform(-.30, .30)) * TAU / n; w = g.uniform(.62, 1.25); b = g.uniform(-.55, .55); L = reach * g.uniform(.65, 1.35); d = lambda t: np.array([np.cos(a + b * t + .10 * np.sin(9 * t)), np.sin(a + b * t + .10 * np.sin(9 * t)), 0]); z0 = R0 * g.uniform(1.5, 2.9); h = .30 * R0 * w
            P = [foot(z0) + d(0) * R0 * .40, foot(z0 * .5) + d(0) * R0 * .68, foot(R0 * .20) + d(.1) * R0 * 1.12, foot(.022) + d(.35) * (R0 * 1.2 + .25 * L), foot(-.004) + d(.62) * (R0 * 1.2 + .55 * L), foot(-.022) + d(.86) * (R0 * 1.2 + .88 * L), foot(-.17) + d(1.1) * (R0 * 1.2 + 1.35 * L)]; r = R0 * w * np.array([.24, .34, .31, .20, .125, .085, .04]); p = curve(P, .05); t = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]; r = np.interp(np.linspace(0, 1, len(p)), np.linspace(0, 1, 7), r) * (1 + .10 * g.normal(0, 1, len(p)).cumsum() / 4); out.append(Chain(p, r, t, "root"))
            if g.random() < .75: j = int(len(p) * g.uniform(.42, .58)); c = p[j]; e = a + b * .45 + g.choice([-1, 1]) * g.uniform(.45, .85); v = np.array([np.cos(e), np.sin(e), 0]); q = curve([c, c + v * .22 * L - UP * (.35 * c[2]), c + v * .5 * L - UP * (c[2] + .025), c + v * .8 * L - UP * (c[2] + .19)], .05); out.append(Chain(q, np.linspace(.80 * r[j], .016, len(q)), np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))], "root"))
        return out
    def wood(s, obj, bark, tint=(1, 1, 1), flare=1.25, fh=.5, fine=1.0, roots=(6, .60), foot=.42):
        """Trunk, limbs and roots as one skin, thin branches as plain tubes. fine: 1 for the tree as one mesh, 2 for a camera at arm's length."""
        s.wa = (bark, tint, flare, fh, fine, roots, foot); U = []; thin = []; near = fine > 1.5
        for ch, side in s.chains:
            p, r, t = s.radii(ch, side, flare, fh)
            if not side: p = np.r_[p[:1] - [0, 0, .25], p]; r = np.r_[r[:1], r]; t = np.r_[0, t + .25]
            if r.max() > (.013 if near else .017): U.append(Chain(p, r, t, "limb" if side else "trunk"))
            else: thin.append((p, r, t))
        R0 = U[0].r[1]; roots and U.extend(s.spurs(R0, *roots, s.seed + 5)); ramp = lambda z, *q: np.interp(z, [q[i] for i in range(0, len(q), 2)], [q[i] for i in range(1, len(q), 2)])
        if near:      # cells of 5 to 6 mm as far up as a hand or an eye gets, then quickly coarser: the crown hides what is lost there
            a0, e0 = {bark_cherry: (.0044, .0062), bark_zelkova: (.0056, .0054), bark_pine: (.0068, .0072), bark_maple: (.0066, .0060)}.get(bark, (.010, .0135)); grow_ = lambda z: ramp(z, -.05, 1.7, .03, 1, 2.5, 1, 3.3, 2.0, 4.6, 3.6, 7, 5.0); step = lambda r, z: np.clip(a0 * np.maximum((.040 / r), 1) ** .9, a0, .12) * grow_(z); edge = lambda r, z: e0 * grow_(z) * np.clip((r / .045), .75, 1)
        else: step = lambda r, z: np.clip(.030 * (.06 / r) ** 1.3, .030, .25) * np.where(z < -.12, 2, np.where(z < .5, .8, np.where(z > 3.4, 2.0, 1))); edge = lambda r, z: np.where(z < .5, .024, np.where(z > 3.4, .050, .034)) + 0 * r
        if hasattr(s, "coarse"): st_, ed_ = step, edge; step = lambda r, z: st_(r, z) * s.coarse; edge = lambda r, z: ed_(r, z) * s.coarse
        s.sheets = []
        for i, c in enumerate(U):
            sh = sheet(U, i, bark, s.seed, step, edge, foot, near); P, N, UV, F, C, k = sh; used, F = np.unique(F, return_inverse=True); C = np.c_[np.clip(C[used, :3] / (MEAN[bark] * 1.5), 0, 2.5), np.clip(C[used, 3], 0, 2)]; add(obj, WOOD[bark], P[used], N[used], UV[used], F.reshape(-1, 3), C); s.sheets.append(sh)
        if thin:
            for p, r, t in thin:
                k = 3 if r.max() < .0075 else 4 if r.max() < .013 else 5; m = max(int(np.ceil(t[-1] / np.clip(r.max() * 8, .10 if near else .18, .3))), 2); u = np.linspace(0, t[-1], m + 1); c = np.stack([np.interp(u, t, p[:, i]) for i in range(3)], 1); rr = np.interp(u, t, r); f = np.clip((rr[:, None] - .005) / .030, 0, 1); C = f * MEAN[bark] / BARK + (1 - f) * np.asarray(tint) * [.5, .385, .30]; skin(obj, "trees_bark", c, rr, k, None, np.repeat(C, k, 0), s.seed, u)
        big = lambda r: [(i, sh) for i, sh in enumerate(s.sheets) if sh[5][3].max() > r]; many = lambda sh, dens, z, r=.05: int(dens * Skin(sh).area(r, z)); sd = s.seed + 70
        if bark is bark_cherry and near:
            for i, sh in big(.045): col_ = (1.06, .80, .60); lips(obj, sh, many(sh, 200, 2.6, .035), sd + i, (.005, .040), (.0018, .0044), .0016, zmax=2.6, col=col_); lips(obj, sh, many(sh, 120, 2.6, .035), sd + 20 + i, (.0015, .007), (.0014, .0028), .0011, zmax=2.6, M=4, col=col_); lips(obj, sh, many(sh, 30, 9, .035), sd + 40 + i, (.006, .030), M=4, col=col_); peels(obj, sh, many(sh, 22, 3.2), sd + 80 + i); crusts(obj, bark, sh, many(sh, 34, 3.5), sd + 120 + i, (.0015, .0065), tone=.42)
        elif bark is bark_cherry: [pores(obj, sh, 120, sd + i, (.012, .045), (.0040, .0100), .0030, (1.1, 1.08, 1.05)) for i, sh in big(.05)]
        if bark is bark_pine: [scales(obj, sh, *((1500, sd + i) if near else (100, sd + i, 5, (.026, .046), 4.0, 600))) for i, sh in big(.045 if near else .06)]
        if bark is bark_pine: belt(obj, s.sheets[0], 2 if near else 1)
        if bark is bark_zelkova and near:
            for i, sh in big(.05): scars(obj, bark, sh, many(sh, 42, 3.4), sd + i, zmax=3.4); S = Skin(sh); g = np.random.default_rng(sd + 40 + i); u, a, r = S.spread(many(sh, 62, 3.4), g, .05, lambda P: (P[:, 2] < 3.4) * (P[:, 2] > .05) * sst(.9 + 2 * fnoise(P * 2.6, sd + i))); flakes(obj, bark, S, g, u, a, r, .009 + .034 * g.random(len(u)) ** 1.7, g.uniform(0, TAU, len(u)), (.001, .011)); lips(obj, sh, many(sh, 95, 2.8, .035), sd + 80 + i, (.003, .011), (.0018, .0030), .0011, 2.8, col=(1.30, 1.14, .96), M=4); crusts(obj, bark, sh, many(sh, 40, 3.5), sd + 120 + i)
        elif bark is bark_zelkova: [pores(obj, sh, 60, sd + i, (.007, .024), (.0025, .0050), .0020, (1.35, 1.2, 1.05)) for i, sh in big(.05)]
        if bark is bark_maple and near: [(crusts(obj, bark, sh, many(sh, 110, 3.5, .035), sd + 120 + i, tone=.82), lips(obj, sh, many(sh, 90, 3.2, .03), sd + 80 + i, (.002, .010), (.0016, .0030), .0011, 3.2, .025, 4, (1.25, 1.2, 1.05))) for i, sh in big(.03)]
    def rootlets(s, obj, m=420, k=4, G=7):
        """A palm has no thick roots: hundreds of thin ones break out of its foot and run down into the ground."""
        r = np.random.default_rng(s.seed + 9); a = r.uniform(0, TAU, m); z = .02 + .34 * r.random(m) ** 1.3; o = np.stack([np.cos(a), np.sin(a), 0 * a], 1); t_ = np.stack([-o[:, 1], o[:, 0], 0 * a], 1); R0 = np.interp(z, s.P[:, 2], s.rad) * .93; out = (r.uniform(.015, .075, m) + .20 * z) * np.where(r.random(m) < .12, 1.7, 1); b = r.normal(0, .045, m); u = np.linspace(0, 1, G)[None, :, None]; c = np.array([.05, .015, 0])
        q = c * z[:, None, None] + o[:, None] * (R0[:, None, None] + out[:, None, None] * np.sin(u * 1.9) ** .8) + t_[:, None] * (b[:, None, None] * u ** 1.5) + UP * (z[:, None, None] * (1 - u ** 1.6) * np.where(r.random(m) < .3, r.uniform(.35, .9, m), 1)[:, None, None] - .07 * u ** 1.6 * (r.random(m) < .8)[:, None, None]); q += r.normal(0, .005, q.shape) * (u > 0); w = np.sort(r.uniform(.004, .011, m))[::-1]
        for g in range(4): i = np.arange(m) * 4 // m == g; strands(obj, "trees_husk", q[i], w[i].mean(), w[i].mean() * .55, np.array([.80, .72, .66]) * (.75 + .16 * g), k)
    def mid(s, obj, flare=1.25, fh=.5, seg=.45, rmin=.0065):
        """The middle version's wood: every branch that shows from 25 m, round enough, with its roots."""
        r = np.random.default_rng(s.seed); mean = MEAN[s.wa[0]] / BARK; roots = s.wa[5]; L = [(*s.radii(ch, side, flare, fh), side) for ch, side in s.chains]; L += [(c.p, c.r, c.t, True) for c in s.spurs(L[0][1][0], *roots, s.seed + 5)] if roots else []
        for p, r_, t, side in L:
            e = np.flatnonzero(r_ > rmin)
            if not len(e) or t[e[-1]] < .12: continue
            e = min(e[-1] + 1, len(t) - 1); top = r_.max(); big = top > .06; k = 14 if top > .12 else 9 if big else 5 if top > .025 else 3; m = max(int(np.ceil(t[e] / (.17 if top > .12 else .28 if big else seg))), 2) + 2 * (not side); u = np.linspace(0, 1, m + 1) ** (1 if side else 1.2) * t[e]; c = np.stack([np.interp(u, t, p[:, i]) for i in range(3)], 1); dark = np.where(c[:, 2] < .3, .7, 1)
            if big: q = Bark(s.seed, np.full((m + 1) * k, .045), float(np.median(r_)), "limb"); f = lambda a, u, r, P, _: (lambda d, col, g: (np.clip(d, -.12, .12).reshape(m + 1, k) * .8, (lerp(mean * BARK, col, .75) * dark.repeat(k)[:, None]).reshape(m + 1, k, 3)))(*s.wa[0](np.tile(a, m + 1), np.repeat(u, k), np.repeat(r, k), P.reshape(-1, 3), q)); skin(obj, "trees_bark", c, np.interp(u, t, r_) * 1.03, k, f, u=u, foot=not side)
            else: skin(obj, "trees_bark", c, np.interp(u, t, r_) * 1.03, k, None, np.repeat(mean[None] * (.9 + .25 * r.normal(0, 1, (m + 1, 1))).clip(.6, 1.4), k, 0) * dark.repeat(k)[:, None], foot=not side)
    def lo(s, obj, tris, mat="trees_bark", tint=(1, 1, 1), flare=1.3, fh=.5, seg=1.3):
        """The thickest branches only, with three to five sides."""
        used = 0; tint = MEAN[s.wa[0]] / BARK * .9
        for ch, side in sorted(s.chains, key=lambda c: -s.rad[c[0][1]] * len(c[0])):
            p, r, t = s.radii(ch, side, flare, fh); keep = r > .0085; keep[:2] = True; e = np.flatnonzero(keep)[-1]; k = 5 if r[0] > .12 else 3; m = max(int(np.ceil(t[e] / seg)), 1) + (not side); m = min(m, 9); u = np.linspace(0, t[e], m + 1)
            if used + 2 * k * m > tris: continue
            used += 2 * k * m; skin(obj, mat, np.stack([np.interp(u, t, p[:, i]) for i in range(3)], 1), np.interp(u, t, r) * 1.1, k, None, tint, foot=not side)
        return used
def skin(obj, mat, c, r, k, bark=None, tint=(1, 1, 1), seed=0, u=None, foot=False, fine=1.0):
    T = nrm(np.gradient(c, axis=0)); m = nrm(T.mean(0)); ref = np.eye(3)[np.argmin(abs(m))]; X = nrm(np.cross(T, ref)); Y = np.cross(T, X); a = np.arange(k) / k * TAU; dirs = X[:, None] * np.cos(a)[None, :, None] + Y[:, None] * np.sin(a)[None, :, None]; C = np.asarray(tint, float); rr = np.broadcast_to(r[:, None], (len(c), k))
    if bark is not None: dr, cc = bark(a, u, r, c[:, None] + dirs * r[:, None, None], seed); rr = rr + dr; C = np.clip(cc / BARK, 0, 2.5).reshape(-1, 3)
    P = c[:, None] + dirs * rr[:, :, None]; P[0, :, 2] -= .12 * foot; grid(obj, mat, P, wv=True, flip=True, C=C)
# ---------------------------------------------------------------- bark: (angle, length along, radius, points, what the mesh can carry) -> relief in metres, colour, roughness factor
def lerp(a, b, f): f = np.asarray(f)[..., None]; return np.asarray(a, float) * (1 - f) + np.asarray(b, float) * f
def rain(a, u, p, q): return sst((.10 + .85 * q.ring(a, u, 3.1, .55, 60) + .40 * q.ring(a, u, 9, 1.1, 61) + .22 * q.ring(a, u, 26, 2.6, 62)) * 2.6 - .35)      # where rain ran down: darker and shinier, in streaks with an edge
def flat_of(col, w, d=.40, g=.52): return col * (1 - d * w)[:, None], 1 - g * w
def lichen(p, q, k=0, share=.0): e = q.N(p, 4.5, 50 + k) + .55 * q.N(p, 13, 51 + k) + .3 * q.N(p, 34, 52 + k) + .15 * q.N(p, 80, 53 + k); return sst((e - .62 + share) * 9)
def bark_zelkova(a, u, r, p, q):      # smooth grey that comes off in scales, a jigsaw of old and fresh places; orange only where one has just gone, and its edge is as sharp as the skin's cells
    n = q.N; g = n(p, (62, 62, 90), 2); g2 = n(p, 118, 21); wr = n(p, (13, 13, 74), 3); zone = sst((n(p, (2.6, 2.6, 1.8), 6) + .45 * n(p, (7, 7, 5), 16) + .16 * n(p, 21, 17) + .10) * 5); big = np.clip(r / .07, .35, 1)
    nx = max(int(round(TAU * q.R / .062)), 4); w = TAU * q.R / nx; x = a / TAU * nx + .34 * n(p, 15, 4) + .16 * n(p, 38, 5); y = u / (w * .80) + .34 * n(p, 14, 9) + .15 * n(p, 40, 10); d, k = cells(x, y, nx, q.s + 7); d2, k2 = cells(x * 2 + .5, y * 2, nx * 2, q.s + 31)
    k = np.where(zone > .5, k, 9.0); gone = (k < -.12) & ~((k2 > .62) & (d2 > .12)); chip = (k > .1) & (k < 5) & (k2 < -.72); gone = gone | chip; age = np.where(chip, .25 + .3 * k2, np.clip((k + 1) / .88, 0, 1)); crack = np.exp(-(d / .085) ** 2) * (zone > .5); crack = np.maximum(crack, .7 * np.exp(-(d2 / .10) ** 2) * gone * (age > .4)); gone = gone.astype(float)
    c = lerp([.108, .106, .097], [.196, .192, .174], .5 + .5 * n(p, (9, 9, 7), 8) + .18 * wr) * (1 + .24 * g + .16 * g2)[:, None]; c = lerp(c, [.235, .232, .214], .5 * sst(3 * n(p, (30, 30, 16), 18) - .6)); inner = lerp([.172, .144, .110], [.166, .152, .128], sst(age * 2.2 - .4)) * (1 + .20 * g + .22 * n(p, (44, 44, 70), 19))[:, None]; c = lerp(c, inner, gone); c = lerp(c, [.050, .040, .030], .70 * crack * (1 - .4 * gone))
    c = lerp(c, [.060, .054, .044], .45 * sst(n(p, (5, 5, 1.4), 20) * 3 - .7)); c, gl = flat_of(c, rain(a, u, p, q), .34, .34)
    return r * .10 * q.ring(a, u, 1.9, .45, 5) + r * .045 * q.ring(a, u, 5, .9, 15) + big * (.0010 * np.where(k > 5, 0, np.clip(k, -.1, 1)) - .0031 * gone * (1 - .35 * age) + .0013 * np.exp(-((d - .10) / .07) ** 2) * (1 - gone) * (zone > .5) - .0014 * crack) + .0011 * wr + .0011 * g + .0005 * g2, c, gl
def cells(x, y, nx, s):
    """Cracked plates on a sheet that closes in x: distance to the crack, one random number per plate."""
    i, j = np.floor(x).astype(np.int64), np.floor(y).astype(np.int64); d = []; q = []
    for di in (-1, 0, 1):
        for dj in (-1, 0, 1): c = np.stack([(i + di) % nx, j + dj, 0 * i], -1) + 1000; X = i + di + .5 + .42 * _h(c, s); Y = j + dj + .5 + .42 * _h(c, s + 1); d.append(np.hypot(X - x, Y - y)); q.append(_h(c, s + 2))
    d, q = np.stack(d, -1), np.stack(q, -1); o = np.argpartition(d, 1, -1)[..., :2]; e = np.take_along_axis(d, o, -1); w = np.argsort(e, -1); o, e = np.take_along_axis(o, w, -1), np.take_along_axis(e, w, -1); return e[..., 1] - e[..., 0], np.take_along_axis(q, o[..., :1], -1)[..., 0]
def bark_pine(a, u, r, p, q):      # black pine: long plates of thin layers, split again by finer cracks; redder and thinner towards the top
    n = q.N; nx = int(np.clip(round(TAU * q.R / np.clip(3.4 * np.median(q.res), .076, .120)), 4, 24)); w = TAU * q.R / nx; hi = np.clip((p[:, 2] - 2.4) / 4, 0, 1); sm_ = np.clip((r - .020) / .05, .15, 1); h = n(p, (27, 27, 19), 6); x = a / TAU * nx + .40 * n(p, (10, 10, 5)) + .13 * h; y = u / (w * 2.35) + .42 * n(p, (9, 9, 5), 3) + .11 * n(p, (30, 30, 24), 9); d, k = cells(x, y, nx, q.s); e = sst((d + .05 * h) / .24); d2, k2 = cells(x * 3, y * 3.6, nx * 3, q.s + 20); f2 = np.clip((.55 - q.res / (w / 3)) / .25, 0, 1); e2 = 1 - (1 - sst(d2 / .20)) * f2; l = (.75 * n(p, (13, 13, 9), 11) + .4 * k + .22 * n(p, (30, 30, 20), 12)) * 3.2; l = np.floor(l) + sst((l - np.floor(l)) * 4.5); g = n(p, (55, 55, 40), 4)
    c = lerp(lerp([.052, .047, .044], [.126, .117, .108], .5 + .5 * k + .22 * l), [.165, .088, .052], hi * .80) * (1 + .18 * g + .12 * k2)[:, None]; c = lerp([.040, .029, .023], c, .25 + .75 * e2); c = lerp([.012, .009, .007], c, .04 + .96 * e); c = lerp(c, [.13, .145, .11], .5 * lichen(p, q, 0, -.20) * e); c, gl = flat_of(c, rain(a, u, p, q), .34, .45)
    return (np.minimum(r * .15, .025) * (e - .55) + (.0050 * k + .0070 * (e2 - 1) * f2 + .0047 * l * e) * sm_) * (1 - .42 * hi) + .0026 * g, c, gl
def bark_cherry(a, u, r, p, q):      # dark grey brown, wrinkled round the trunk like the skin of an elephant: soft bands between fine dark grooves that wander, meet and stop; higher up a satin skin of silver and chestnut; near the foot it tears open lengthwise. Pores, peeling strips and lichen lie on it as pieces of their own
    n = q.N; wob = p + np.stack([0 * u, 0 * u, .010 * n(p, (8, 8, 5), 21) + .004 * n(p, (26, 26, 14), 25)], 1); w1 = n(wob, (5.5, 5.5, 52)) + .22 * n(wob, (17, 17, 60), 1); w2 = n(wob, (9, 9, 96), 24) + .25 * n(wob, (30, 30, 100), 26); act = sst(.72 + 1.5 * n(p, (3.4, 3.4, 6), 27)); g1 = np.exp(-(w1 / .085) ** 2) * act; g2_ = np.exp(-(w2 / .12) ** 2) * (.35 + .65 * act); g = n(p, (50, 50, 90), 2); g2 = n(p, 116, 22); f = q.ring(a, u, 2.1, .8, 3); old = np.clip(r / .08, 0, 1) * sst(1.05 - p[:, 2] * .95 + .8 * n(p, 3.4, 16))
    k = n(p, (15, 15, 2.6), 5) + .30 * n(p, (34, 34, 10), 6) + .16 * n(p, (62, 62, 34), 7); cr = np.exp(-(k / .050) ** 2) * old * sst(.4 + 2.2 * n(p, (5, 5, 6), 28)); lip = np.exp(-((abs(k) - .12) / .06) ** 2) * old
    pl = sst(.5 + 1.7 * n(p, (4, 4, 11), 8) + .25 * w1); c = lerp([.040, .029, .023], [.084, .064, .051], pl) * (1 + .24 * g + .20 * g2)[:, None]; silver = sst((n(p, (4.5, 4.5, 24), 9) + .5 * n(p, (12, 12, 70), 10) + .30 * n(p, (40, 40, 100), 11)) * 9 - 2.6); c = lerp(c, [.116, .100, .086], .55 * silver * (1 - .6 * old)); warm = sst((n(p, (6, 6, 30), 12) + .5 * n(p, (15, 15, 90), 13) + .30 * n(p, (50, 50, 110), 29)) * 13 - 6.2); c = lerp(c, [.088, .043, .026], .55 * warm)
    c = lerp(c, [.021, .0155, .0130], .74 * np.maximum(g1, .55 * g2_)); c = lerp(c, [.074, .064, .056], .40 * lip); c = lerp(c, [.0150, .0105, .0088], .9 * cr); c, gl = flat_of(c, rain(a, u, p, q), .30, .38)
    return r * .070 * f + r * .030 * q.ring(a, u, 5.5, 1.0, 13) + np.clip(r / .06, .3, 1) * (.0014 * np.tanh(3.5 * abs(w1)) - .0016 * g1 - .0011 * warm + .0007 * np.tanh(3 * abs(w2)) - .0007 * g2_) + .0011 * g + .0005 * g2 + .0024 * lip - .0070 * cr, c, gl * (1 + .3 * cr)
def bark_maple(a, u, r, p, q):      # grey green, smooth, with fine stripes along the branch and shallow grooves in old wood
    n = q.N; f = q.ring(a, u, 2.6, .9); s1 = q.ring(a, u, 15, .8, 1) * np.clip((.8 - q.res * 15 / np.maximum(r, .01)) / .4, 0, 1); s2 = n(p, (34, 34, 5), 2); g = n(p, (52, 52, 40), 7); o = np.clip((r - .05) / .08, 0, 1); k = np.exp(-(((n(p, (17, 17, 2.4), 3)) + .3 * n(p, (40, 40, 9), 4)) / .085) ** 2) * o; m = sst(n(p, 4.5, 5) * 2.2 - .2); g2 = n(p, 116, 22); s3 = n(p, (70, 70, 9), 23); fine_ = np.exp(-((n(p, (30, 30, 3.0), 24) + .3 * n(p, (70, 70, 12), 25)) / .10) ** 2); c = lerp([.056, .055, .046], [.108, .105, .090], .5 + .34 * s1 + .30 * s2 + .18 * s3) * (1 + .18 * g + .16 * g2)[:, None]; c = lerp(c, [.056, .072, .036], .45 * m); c = lerp(c, [.034, .030, .025], .60 * fine_); c = lerp(c, [.026, .022, .018], .85 * k)
    c, gl = flat_of(c, rain(a, u, p, q), .34, .46); return r * .10 * f + r * .07 * q.ring(a, u, 5, .7, 12) + .0014 * s1 + .0016 * s2 + .0010 * s3 + .0011 * g + .0005 * g2 - .0014 * fine_ - .0060 * k, c, gl
def bark_fibre(a, u, r, p, q): g = q.ring(a, u, 6, 1.6) + .5 * q.ring(a, u, 13, 3, 1); return r * .14 * g, (1 + .4 * g)[:, None] * np.array([.105, .072, .050]), np.ones(len(a))
MEAN = {bark_zelkova: np.array([.150, .137, .115]), bark_pine: np.array([.092, .068, .053]), bark_cherry: np.array([.063, .048, .039]), bark_maple: np.array([.082, .080, .066]), bark_fibre: np.array([.100, .070, .050])}
RELIEF = {bark_zelkova: .7, bark_pine: 1.7, bark_cherry: .7, bark_maple: .55, bark_fibre: .8}; _tx = 1.5; ROUGH = {bark_zelkova: .98, bark_pine: 1.0, bark_cherry: .92, bark_maple: .96, bark_fibre: 1.0}; WOOD = {}      # every kind of bark: the scan of a rough stone skin for the last millimetre, geometry for the rest
for _b, _n in ((bark_zelkova, "zelkova"), (bark_pine, "pine"), (bark_cherry, "cherry"), (bark_maple, "maple"), (bark_fibre, "fibre")): WOOD[_b] = material("trees_bark_" + _n, kind="diel", color=tuple(float(v) for v in MEAN[_b] * 1.5 / _tx), rough=ROUGH[_b], ior=1.42)
material("trees_pore", kind="diel", color=(.105, .092, .078), rough=.9, ior=1.4); material("trees_curl", kind="diel", color=(.100, .086, .074), rough=.62, ior=1.45); material("trees_moss", kind="diel", color=(.040, .066, .014), rough=.95, ior=1.35)
def wood_c(bark, col): return np.clip(np.asarray(col, float) / (MEAN[bark] * 1.5), 0, 2.5)      # a true colour as the tint of that bark's material
def scars(obj, bark, sh, n, seed, size=(.010, .040), zmax=9, K=24):
    """Fresh places where a scale has just come away: a floor of raw orange bark, round it the broken edge of the old skin, 2 to 3 mm high, which runs out into the bark. And on about half of them the scale itself, still hanging on by one side."""
    S = Skin(sh); g = np.random.default_rng(seed); u0, a0, r0 = S.spread(n, g, .05, lambda P: (P[:, 2] < zmax) * sst(1.2 + 2 * fnoise(P * 2.6, seed))); n = len(u0)
    if n < 2: return
    t = np.arange(K) / K * TAU; q = g.uniform(0, TAU, (n, 3)); R = (size[0] + (size[1] - size[0]) * g.random(n) ** 1.8)[:, None] * (1 + .20 * np.sin(2 * t + q[:, :1]) + .15 * np.sin(3 * t + q[:, 1:2]) + .11 * np.sin(5 * t + q[:, 2:]) + .07 * np.sin(8 * t + 3 * q[:, :1]) + g.normal(0, .035, (n, K))); th = g.uniform(.0017, .0030, n)[:, None]
    def ring(f, h): x, y = R * f * np.cos(t) * 1.12, R * f * np.sin(t) * .90; U, A = u0[:, None] + y, a0[:, None] + x / r0[:, None]; P, N, C = S.at(U, A, "PNC"); return P + N * np.broadcast_to(h, (n, K))[..., None], N, S.uv(U, A), C[..., :3]
    P0, N0, C0 = S.at(u0[:, None], a0[:, None], "PNC"); L = [(P0 + N0 * .0011, N0, S.uv(u0, a0)[:, None])] + [ring(.45, .0011), ring(.98, .0009)]; V, Nn, W = [np.concatenate([l[i] for l in L], 1) for i in range(3)]; age = g.random(n)[:, None, None] ** 1.5; raw = np.array([.265, .128, .060]) * (1 - age) + np.array([.215, .140, .084]) * age; sh_ = np.r_[1.0, np.full(K, 1.06), np.full(K, .72)][None, :, None] * np.exp(g.normal(0, .13, (n, 1 + 2 * K, 1))); pieces(obj, WOOD[bark], V, fan(K, 2), Nn, np.concatenate([wood_c(bark, raw * sh_), np.ones((n, 1 + 2 * K, 1))], 2), W)
    a_, b_, c_ = ring(.98, .0002), ring(1.03, th), ring(1.0 + .011 / R.mean(1, keepdims=True), -.0006); Vw = np.concatenate([a_[0], b_[0], b_[0], c_[0]], 1); inw = nrm(P0 - b_[0]); Nw = np.concatenate([inw + .2 * N0, inw + .2 * N0, b_[1], c_[1]], 1); j = np.arange(K); l = (j + 1) % K; F = np.concatenate([np.stack([o + j, o + K + j, o + K + l], 1) for o in (0, 2 * K)] + [np.stack([o + j, o + K + l, o + l], 1) for o in (0, 2 * K)]); Cw = np.concatenate([np.tile(wood_c(bark, [.085, .052, .030]), (n, 2 * K, 1)), wood_c(bark, np.maximum(b_[3], .06) * 1.12), wood_c(bark, c_[3])], 1); pieces(obj, WOOD[bark], Vw, F, Nw, np.concatenate([Cw, np.ones((n, 4 * K, 1))], 2), np.concatenate([a_[2], b_[2], b_[2], c_[2]], 1))
    i = np.flatnonzero(g.random(n) < .55); b = g.uniform(0, TAU, len(i)); flakes(obj, bark, S, g, u0[i] + R[i].mean(1) * .75 * np.sin(b), a0[i] + R[i].mean(1) * .85 * np.cos(b) / r0[i], r0[i], R[i].mean(1) * g.uniform(.5, .95, len(i)), b + np.pi)
def flakes(obj, bark, S, g, u0, a0, r0, size, b, lift=(.003, .012), K=22, col=None):
    """Loose scales with a torn outline, 1.5 to 3 mm thick, held at one side and lifted at the other (towards the angle b)."""
    n = len(u0)
    if not n: return
    t = np.arange(K) / K * TAU; q = g.uniform(0, TAU, (n, 2)); R = np.asarray(size)[:, None] * (1 + .20 * np.sin(2 * t + q[:, :1]) + .15 * np.sin(3 * t + q[:, 1:]) + .10 * np.sin(5 * t + 2 * q[:, :1]) + .06 * np.sin(9 * t + 3 * q[:, 1:]) + g.normal(0, .035, (n, K))); th = g.uniform(.0013, .0028, n)[:, None]; H = g.uniform(*lift, n)[:, None]; L = []
    for f in (0, .55, 1.0): x, y = R * f * np.cos(t) * 1.1, R * f * np.sin(t) * .92; P, N = S.at(u0[:, None] + y, a0[:, None] + x / r0[:, None]); h = .0004 + th + H * np.clip(.35 + .75 * f * np.cos(t - b[:, None]), 0, 1.2) ** 1.5; L.append((P, N, h, S.uv(u0[:, None] + y, a0[:, None] + x / r0[:, None])))
    P0, N0, h0, W0 = [x[:, :1] for x in L[0]]; top = [P0 + N0 * h0[..., None]] + [P + N * h[..., None] for P, N, h, _ in L[1:]]; low = L[2][0] + L[2][1] * (L[2][2] - th)[..., None]; V = np.concatenate(top + [top[2], low], 1); o = nrm(top[2] - top[0]); Nn = np.concatenate([N0, L[1][1], L[2][1], o, o], 1); j = np.arange(K); l = (j + 1) % K; F = np.concatenate([fan(K, 2), np.stack([1 + 2 * K + j, 1 + 3 * K + j, 1 + 3 * K + l], 1), np.stack([1 + 2 * K + j, 1 + 3 * K + l, 1 + 2 * K + l], 1)])
    base = np.clip(S.at(u0[:, None], a0[:, None], "C")[0][..., :3], .045, 2) if col is None else np.broadcast_to(col, (n, 1, 3)); base = base * np.exp(g.normal(.10, .16, (n, 1, 1))); C = np.concatenate([base * 1.05, np.repeat(base, K, 1), np.repeat(base * .92, K, 1), np.tile([[[.110, .066, .038]]], (n, K, 1)), np.tile([[[.045, .028, .018]]], (n, K, 1))], 1); pieces(obj, WOOD[bark], V, F, Nn, np.concatenate([wood_c(bark, C), np.ones((n, 1 + 4 * K, 1))], 2), np.concatenate([W0, L[1][3], L[2][3], L[2][3], L[2][3]], 1))
def crusts(obj, bark, sh, n, seed, size=(.003, .015), zmax=9, K=22, tone=1.0):
    """Lichen: thin pale rosettes with a lobed rim, lighter at the edge, older and greyer in the middle."""
    S = Skin(sh); g = np.random.default_rng(seed); u0, a0, r0 = S.spread(n, g, .035, lambda P: (P[:, 2] < zmax) * (P[:, 2] > .12) * sst(2.6 * fnoise(P * 3.3, seed + 1) + .30)); n = len(u0)
    if n < 2: return
    t = np.arange(K) / K * TAU; q = g.uniform(0, TAU, (n, 2)); R = (size[0] + (size[1] - size[0]) * g.random(n) ** 2.2)[:, None] * (1 + .13 * np.sin(2 * t + q[:, 1:] * 3) + .12 * abs(np.sin(3.5 * t + q[:, :1])) + .07 * np.sin(8 * t + q[:, 1:]) + g.normal(0, .035, (n, K))); L = []
    for f, h in ((.02, .0006), (.62, .0006), (.92, .0009), (1.0, -.0003)): P, N = S.at(u0[:, None] + R * f * np.sin(t), a0[:, None] + R * f * np.cos(t) / r0[:, None]); L.append((P + N * h, N))
    V = np.concatenate([L[0][0][:, :1]] + [l[0] for l in L[1:]], 1); N = np.concatenate([L[0][1][:, :1]] + [l[1] for l in L[1:]], 1); kind = g.random(n)[:, None]; pale = np.where(kind < .62, 1, 0)[..., None] * np.array([.165, .182, .146]) + np.where(kind >= .62, 1, 0)[..., None] * np.array([.205, .200, .178]); pale = pale * tone; C = np.concatenate([pale * .62, np.repeat(pale * .74, K, 1), np.repeat(pale, K, 1), np.repeat(pale * .62, K, 1)], 1) * np.exp(g.normal(0, .10, (n, 1 + 3 * K, 1))) * np.exp(g.normal(0, .16, (n, 1, 1))); pieces(obj, "trees_pore", V, fan(K, 3), N, C / np.array([.105, .092, .078]), np.zeros((n, 1 + 3 * K, 2)))
def lips(obj, sh, rows, seed, L=(.003, .026), H=(.0022, .0048), h=.0021, zmax=9, rmin=.035, M=6, col=(1, 1, 1)):
    """The pores of a cherry: corky lips that stand 2 to 3 mm proud with a dark slit between them, side by side in rows that run round the branch."""
    S = Skin(sh); g = np.random.default_rng(seed); u0, a0, r0 = S.spread(rows, g, rmin, lambda P: (P[:, 2] < zmax) * np.clip(.55 + 1.2 * fnoise(P * 3.1, seed), .1, 1), .03, .05)
    if not len(u0): return
    k = np.clip(g.geometric(.26, len(u0)), 1, 13); o = np.repeat(np.arange(len(u0)), k); n = len(o); l = np.exp(g.uniform(np.log(L[0]), np.log(L[1]), n)); w = l + np.exp(g.uniform(np.log(.002), np.log(.018), n)); e = np.cumsum(w); s0 = np.r_[0, e[:-1]]; first = np.r_[0, np.cumsum(k)[:-1]]; s0 = s0 - s0[first][o]; r = r0[o]; a = a0[o] + (s0 + l / 2) / r; u = u0[o] + g.normal(0, .0016, n); hh = g.uniform(*H, n); x = np.linspace(-1, 1, M + 1); wd = np.maximum(1 - x ** 4, 0) ** .5 * .86 + .14
    v = np.array([-.60, -.24, 0, .24, .60]); z = np.array([-.0008, 1, .52, .88, -.0008]); K = len(v); A = a[:, None, None] + (x[None] * (l / 2 / r)[:, None])[:, :, None]; Y = u[:, None, None] + (v[None, None] * wd[None, :, None] * hh[:, None, None] + g.normal(0, .05, (n, 1, 1)) * (x[None] * l[:, None])[:, :, None] + g.normal(0, .06, (n, M + 1, 1)) * hh[:, None, None]); P, N = S.at(Y, A); up = np.where(z > 0, z * h * g.uniform(.55, 1.2, (n, 1, 1)) * wd[None, :, None] * np.exp(g.normal(0, .12, (n, M + 1, 1))), z); V = P + N * up[..., None]; sl = np.array([-1.0, -.1, 0, .1, 1.0]); ax = nrm(P[:, :, -1] - P[:, :, 0])[:, :, None]; F = grid_tris(M + 1, K); C = tint(g, n, col, .20, .05)[:, None, None] * np.array([.50, 1.15, .46, 1.05, .50])[None, None, :, None]
    pieces(obj, "trees_pore", V.reshape(n, -1, 3), F, (N + ax * sl[None, None, :, None] * .4).reshape(n, -1, 3), np.broadcast_to(C, V.shape).reshape(n, -1, 3), np.zeros((n, V.shape[1] * K, 2)))
def peels(obj, sh, n, seed, zmax=3.4, L=(.03, .13), W=(.004, .017), M=16):
    """Strips of outer bark that have let go and rolled up round the trunk: silver outside, copper inside, a torn edge."""
    S = Skin(sh); g = np.random.default_rng(seed); u0, a0, r0 = S.spread(n, g, .055, lambda P: (P[:, 2] < zmax) * (P[:, 2] > .25) * sst(1.1 + 2.4 * fnoise(P * 2.4, seed + 3)), .05); n = len(u0)
    if n < 2: return
    s = np.linspace(0, 1, M + 1); l = g.uniform(*L, n); w = g.uniform(*W, n) * (.6 + .5 * l / L[1]); sg = g.choice([-1., 1.], n); hold = g.uniform(.10, .40, n)[:, None]; end = g.uniform(.5, 2.6, n)[:, None] * np.pi * np.where(g.random((n, 1)) < .3, .3, 1); f = np.clip((s[None] - hold) / (1 - hold), 0, 1); phi = end * f ** 1.5; ds = l[:, None] / M; mid = (phi[:, 1:] + phi[:, :-1]) / 2; X = np.c_[np.zeros(n), np.cumsum(np.cos(mid) * ds, 1)]; Y = np.c_[np.zeros(n), np.cumsum(np.sin(mid) * ds, 1)]; y = np.array([-.5, -.17, .17, .5]); K = 4; wd = (.55 + .45 * np.sin(np.pi * np.clip(s * .9 + .1, 0, 1)) ** .5)[None, :, None] * (1 + g.normal(0, .09, (n, M + 1, K))) * np.where(s > .97, .45, 1)[None, :, None]
    P0, N0 = S.at(u0, a0); T_ = S.at(u0, a0 + .02)[0] - P0; T_ = nrm(T_ - N0 * (T_ * N0).sum(1, keepdims=True)) * sg[:, None]; Z = np.cross(N0, T_); Z = Z * np.sign(((S.at(u0 + .01, a0)[0] - P0) * Z).sum(1, keepdims=True)); held = 1 - f; UU, AA = u0[:, None, None] + (y * wd) * w[:, None, None], a0[:, None, None] + (sg / r0)[:, None, None] * np.minimum(s[None] * l[:, None], hold * l[:, None])[:, :, None]; Pb, Nb = S.at(UU, AA); xh = np.interp(hold.ravel(), s, np.arange(M + 1)); xh = X[np.arange(n), xh.round().astype(int)][:, None]; free = np.maximum(X - xh, -9) * (f > 0)
    Q = Pb + Nb * .0011 + T_[:, None, None] * free[:, :, None, None] + N0[:, None, None] * Y[:, :, None, None] * 1.0 + Z[:, None, None] * (g.normal(0, .10, (n, 1, 1)) * s[None, :, None] ** 2 * l[:, None, None])[..., None]; nn = nrm(N0[:, None] * np.cos(phi)[..., None] - T_[:, None] * np.sin(phi)[..., None])[:, :, None]; nn = np.broadcast_to(nn, Q.shape); F = grid_tris(M + 1, K); c = np.exp(g.normal(0, .16, (n, 1, 1, 1))) * np.exp(g.normal(0, .08, (n, M + 1, K, 1)))
    for h, m, col in ((.0005, 1, (.88, .86, .84)), (-.0005, -1, (1.05, .60, .38))): pieces(obj, "trees_curl", (Q + nn * h).reshape(n, -1, 3), F, (nn * m).reshape(n, -1, 3), (c * np.array(col) * np.ones(Q.shape)).reshape(n, -1, 3), np.zeros((n, (M + 1) * K, 2)))
def pores(obj, sh, n, seed, L, H, h, col, zmax=9, rmin=.035, fine=False):
    """Corky pores: small raised lips that lie across the branch, each a piece of its own, so their edges stay sharp."""
    P, N, _, _, _, (u, k, base, r, away) = sh; rg = np.random.default_rng(seed); w = np.r_[np.diff(u), 0] * r * (r > rmin) * (np.r_[k[1:], 0] == k); w[-1] = 0
    if w.sum() <= 0: return
    n = int(n * min(1, w.sum() * TAU)); i = rg.choice(len(u), 2 * n, True, w / w.sum()); f0 = rg.random(2 * n); a = rg.uniform(0, TAU, 2 * n); v = base[i] + (a / TAU * k[i]).astype(int); ok = (away[v] > .035) & (P[v, 2] < zmax) & (fnoise(P[v] * 3.1, seed) + rg.normal(0, .4, 2 * n) > -.15); i, f0, a = i[ok][:n], f0[ok][:n], a[ok][:n]; n = len(i); M = 6 if fine else 4; x = np.linspace(-1, 1, M + 1); l, t = rg.uniform(*L, n) * np.exp(rg.normal(0, .25, n)), rg.uniform(*H, n); prof = np.array([[-.5, -.0012], [-.27, 1], [.27, 1], [.5, -.0012]]) if fine else np.array([[-.5, -.0015], [0, 1], [.5, -.0015]]); K = len(prof); sl = rg.normal(0, .025, n)
    A = (a[:, None] + x[None] * (l / 2 / r[i])[:, None])[:, :, None]; wd = np.sqrt(np.maximum(1 - x ** 2, 0))[None, :, None] * .92 + .08; du = u[np.minimum(i + 1, len(u) - 1)] - u[i]; off = (prof[None, None, :, 0] * wd * t[:, None, None] + (sl[:, None] * x[None] * l[:, None])[:, :, None] + .08 * t[:, None, None] * rg.normal(0, 1, (n, M + 1, 1))) ; g = i[:, None, None] + f0[:, None, None] + off / du[:, None, None]; g = np.clip(g, 0, len(u) - 1.001); j = g.astype(int); same = k[j] == k[i][:, None, None]; j = np.where(same & (k[np.minimum(j + 1, len(u) - 1)] == k[j]), j, i[:, None, None]); g = np.clip(g - j, -.5, 1.5)
    c = np.mod(np.broadcast_to(A, j.shape), TAU) / TAU * k[j]; c0 = np.minimum(c.astype(int), k[j] - 1); fc = (c - c0)[..., None]; g = g[..., None]; bl = lambda Q: (Q[base[j] + c0] * (1 - fc) + Q[base[j] + c0 + 1] * fc) * (1 - g) + (Q[base[j + 1] + c0] * (1 - fc) + Q[base[j + 1] + c0 + 1] * fc) * g
    X, Nn = bl(P), nrm(bl(N)); hh = prof[None, None, :, 1]; hh = np.where(hh > 0, h * wd * rg.uniform(.6, 1.2, (n, 1, 1)), hh); Q = X + Nn * hh[..., None]; ax = nrm(X[:, :, -1] - X[:, :, 0])[:, :, None]; tl = (np.array([-.9, -.35, .35, .9]) if fine else np.array([-.8, 0, .8]))[None, None, :, None]; NN = nrm(Nn + ax * tl); F = grid_tris(M + 1, K); C = tint(rg, n, col, .22, .06)[:, None, None] * np.where(prof[:, 1] > 0, 1, .45)[None, None, :, None]; add(obj, "trees_pore", Q, NN, np.zeros((n * (M + 1) * K, 2)), (F[None] + (np.arange(n) * (M + 1) * K)[:, None, None]).reshape(-1, 3), np.broadcast_to(C, Q.shape).reshape(-1, 3))
material("trees_scale", kind="diel", color=tuple(float(v) for v in MEAN[bark_pine] * 1.5 / _tx), rough=1.0, ior=1.4)
def scales(obj, sh, dens, seed, K=9, size=(.008, .021), top=9.0, nmax=9500):
    """What pine bark sheds: thin loose scales with sharp rims, lifted at one end, and the red-brown scars where one has gone. Each is a piece of its own that follows the plate below it and stops at the crack."""
    P, N, _, _, C, (u, k, base, r, away) = sh; g = np.random.default_rng(seed); du = np.r_[np.diff(u), 0]; ri = np.repeat(np.arange(len(u)), k + 1); z = P[:, 2]; w = du[ri] * TAU * r[ri] / k[ri] * (r[ri] > .022) * (away > np.where(z < .4, .008, .022)) * (1 + 1.4 * sst(1.5 - z / .4)) * np.clip((z + .012) / .03, 0, 1) * ((z < 1.27) | (z > 1.80) | (r[ri] < .10)) * np.where(z < 3.0, 1, .45) * (z < top) * np.clip((C[:, 1] - .024) / .016, 0, 1)
    n = min(int(w.sum() * dens), nmax)
    if n < 8: return
    i = g.choice(len(w), n, True, w / w.sum()); hi = np.clip((z[i] - 2.4) / 4, 0, 1); c, m = P[i] + g.normal(0, .003, (n, 3)), N[i]; Y = nrm(UP - m * m[:, 2:3]); X = np.cross(Y, m); q = g.normal(0, .30, n); X, Y = X * np.cos(q)[:, None] + Y * np.sin(q)[:, None], Y * np.cos(q)[:, None] - X * np.sin(q)[:, None]
    a = (np.arange(K) + g.uniform(-.38, .38, (n, K))) / K * TAU; R = g.uniform(*size, n) * np.exp(g.normal(0, .28, n)) * (1 - .25 * hi) * np.clip(.50 + 1.1 * z[i] + 4 * (r[ri][i] - .05), .42, 1); R = R[:, None] * g.uniform(.74, 1.16, (n, K)); x, y = R * np.cos(a), R * np.sin(a) * g.uniform(1.2, 2.3, n)[:, None]; T = cKDTree(P)
    def down(x, y): p = c[:, None] + X[:, None] * x[..., None] + Y[:, None] * y[..., None]; j = T.query(p)[1]; return ((P[j] - p) * N[j]).sum(-1) / np.maximum((N[j] * m[:, None]).sum(-1), .5)
    d = down(x, y); off = np.where(abs(d) > .0045, .58, 1); x, y = x * off, y * off; d = np.clip(down(x, y), -.0060, .0060); d0 = np.clip(down(x[:, :1] * 0, y[:, :1] * 0), -.004, .004)
    scar = g.random(n) < .22; h = np.where(scar, g.uniform(.0006, .0012, n), g.uniform(.0014, .0034, n))[:, None]; b = g.uniform(0, TAU, n)[:, None]; lift = (~scar)[:, None] * g.uniform(0, .0042, n)[:, None] * np.clip(np.cos(a - b), 0, 1); at = lambda x, y, z: c[:, None] + X[:, None] * x[..., None] + Y[:, None] * y[..., None] + m[:, None] * z[..., None]
    top_, low = at(x, y, d + h + lift), at(x * 1.05, y * 1.05, d - .0016); mid = at(x[:, :1] * 0, y[:, :1] * 0, d0 + h * 1.12 + .0004); o = nrm(X[:, None] * np.cos(a)[..., None] + Y[:, None] * np.sin(a)[..., None]); e1 = top_ - mid; fn = nrm(np.cross(e1, np.roll(e1, -1, 1)).sum(1)); fn = np.where((fn * m).sum(1)[:, None] < .6, m, fn)
    V = np.concatenate([mid, top_, top_, low], 1); Nn = np.concatenate([np.repeat(fn[:, None], K + 1, 1), np.tile(nrm(o + .35 * m[:, None]), (1, 2, 1))], 1); j = np.arange(K); l = np.roll(j, -1); F = np.concatenate([np.stack([0 * j, 1 + j, 1 + l], 1), np.stack([1 + K + j, 1 + 2 * K + j, 1 + 2 * K + l], 1), np.stack([1 + K + j, 1 + 2 * K + l, 1 + K + l], 1)])
    col = np.maximum(C[i, :3], [.040, .036, .033]) * np.where(scar[:, None], [1.14, .90, .76], lerp([.80, .80, .80], [1.42, 1.42, 1.40], g.random(n) ** 1.4)); col = tint(g, n, (1, 1, 1), .10, .03) * col / (MEAN[bark_pine] * 1.5); cc = np.concatenate([np.repeat(col[:, None], K + 1, 1) * np.r_[1.05, np.full(K, .92)][None, :, None], np.repeat(col[:, None] * .40, 2 * K, 1)], 1)
    uv = np.stack([np.concatenate([x[:, :1] * 0, x, x, x * 1.05], 1), np.concatenate([y[:, :1] * 0, y, y, y * 1.05], 1)], -1) + g.uniform(0, 3, (n, 1, 2)); add(obj, "trees_scale", V.reshape(-1, 3), Nn.reshape(-1, 3), uv.reshape(-1, 2), (F[None] + (np.arange(n) * (1 + 3 * K))[:, None, None]).reshape(-1, 3), np.clip(cc, 0, 2.5).reshape(-1, 3))
# ---------------------------------------------------------------- leaves
def template(V, F, shade=None):
    """A leaf in its own frame: x across, y along (0 to 1), z out of the blade in leaf lengths; a brightness per corner."""
    V, F = np.asarray(V, float), np.asarray(F, int); N = np.zeros_like(V); g = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]); g *= np.where(g[:, 2:3] < 0, -1, 1); [np.add.at(N, F[:, i], g) for i in range(3)]; q = V[F]; area = np.linalg.norm(g, axis=1).sum() / 2; return V, F, nrm(N), np.ones(len(V)) if shade is None else np.asarray(shade, float), area
LEAF2 = template([[0, 0, 0], [0, 1, -.10], [-.5, .44, .08], [.5, .44, .08]], [[0, 1, 2], [0, 3, 1]], [.8, 1.1, 1.05, 1.05]); PETAL2 = template([[0, -.5, 0], [0, .5, 0], [-.5, .1, .16], [.5, .1, .16]], [[0, 1, 2], [0, 3, 1]], [.82, 1.08, 1.08, 1.08])
LEAF4 = template([[0, 0, 0], [0, .5, -.02], [0, 1, -.16], [-.5, .42, .07], [.5, .42, .07]], [[0, 1, 3], [1, 2, 3], [0, 4, 1], [1, 4, 2]], [.8, .95, 1.1, 1.05, 1.05])
LEAF6 = template([[0, 0, 0], [0, .48, -.03], [0, 1, -.18], [-.44, .24, .06], [-.42, .62, .03], [.44, .24, .06], [.42, .62, .03]], [[0, 1, 3], [3, 1, 4], [4, 1, 2], [0, 5, 1], [5, 6, 1], [6, 2, 1]], [.75, .9, 1.1, 1.05, 1.1, 1.05, 1.1])
GAIN = dict(a=(1.06, 1.03, 1), b=(1.65, 1.10, 1.10), c=(1.04, 1.06, 1.06), w=(1.06, 1.06, 1.06), d=(1, 1, 1), e=(1.02, 1.1, 1.1), g=(.88, .90, .82))      # what the middle versions need to have the colour of the full ones, measured in daylight
def lobes(an, ln, wd, sinus=None, droop=-.18):
    """A leaf with pointed lobes. Without sinus: one spike each. With: two triangles per lobe, joined between the lobes."""
    an = np.radians(np.asarray(an, float)); d = np.stack([np.sin(an), np.cos(an)], 1); V, F, S = [], [], []
    if sinus is None:
        for (x, y), l, w in zip(d, ln, wd): i = len(V); V += [[-y * w - x * .05, x * w - y * .05, 0], [y * w - x * .05, -x * w - y * .05, 0], [x * l, y * l, droop * l * l]]; F += [[i, i + 1, i + 2]]; S += [.85, .85, 1.12]
    else:
        V, S = [[0, 0, .03]], [.8]; k = len(d); m = (an[1:] + an[:-1]) / 2; e = np.r_[an[0] - .35, m, an[-1] + .35]; V += [[np.sin(t) * sinus * f, np.cos(t) * sinus * f, -.01] for t, f in zip(e, np.r_[.6, (np.asarray(ln)[1:] + np.asarray(ln)[:-1]) / 2, .6])] + [[x * l, y * l, droop * l * l] for (x, y), l in zip(d, ln)]; S += [1.0] * (k + 1) + [1.15] * k
        for i in range(k): F += [[0, 1 + i, k + 2 + i], [0, k + 2 + i, 2 + i]]
    return template(V, F, S)
STAR = [np.radians(-82), np.radians(-42), 0, np.radians(42), np.radians(82)]; _s = np.r_[-2.0, (np.array(STAR[1:]) + STAR[:-1]) / 2, 2.0]; MAPLE8 = template([[np.sin(a) * q, np.cos(a) * q, .02] for a, q in zip(_s, (.13, .27, .33, .33, .27, .13))] + [[np.sin(a) * q, np.cos(a) * q, -.18 * q * q] for a, q in zip(STAR, (.62, .92, 1.0, .92, .62))], [[i, 6 + i, i + 1] for i in range(5)] + [[0, 1, 5], [1, 4, 5], [1, 2, 4], [2, 3, 4]], [.9] * 6 + [1.15] * 5); MAPLE5 = lobes([-82, -42, 0, 42, 82], [.62, .92, 1.0, .92, .62], [.10, .13, .14, .13, .10]); MAPLE7 = lobes([-122, -80, -39, 0, 39, 80, 122], [.40, .72, .95, 1.0, .95, .72, .40], None, .40)
def flower(q):
    """Five petals round the origin, open towards +z. q=1: two triangles each; q=3: rounded with a notch. Radius .5."""
    V, F, S = [[0, 0, 0]], [], [.80]
    for i in range(5):
        a = i * TAU / 5; n = len(V)
        for r, b, z in ([(.42, -.60, .08), (.50, 0, .13), (.42, .60, .08)] if q == 1 else [(.33, -.56, .07), (.49, -.24, .12), (.42, 0, .12), (.49, .24, .12), (.33, .56, .07)]): V.append([r * np.cos(a + b), r * np.sin(a + b), z]); S.append(1.06)
        F += [[0, n + j, n + j + 1] for j in range(2 if q == 1 else 4)]
    return template(V, F, S)
FLOWER1, FLOWER3 = flower(1), flower(3); FLOWER0 = template([[.5 * np.cos(i * TAU / 5), .5 * np.sin(i * TAU / 5), .07 * (i % 2)] for i in range(5)], [[0, 1, 2], [0, 2, 3], [0, 3, 4]], [1.08, 1.0, .92, 1.08, 1.0])
REC = {}
def leaves(obj, mat, tpl, O, Y, N, L, W, C, rec=True):
    """n leaves: foot O, axis Y, face N (both may be rough, they are made square), length, width, tint."""
    V, F, Nt, sh, area = tpl; n = len(O)
    if not n: return
    Y = nrm(Y); X = nrm(np.cross(Y, N)); N = np.cross(X, Y); L = np.broadcast_to(np.asarray(L, float), (n,)); W = np.broadcast_to(np.asarray(W, float), (n,)); C = np.broadcast_to(np.asarray(C, float), (n, 3))
    if rec: REC.setdefault(obj, []).append((mat, O + Y * (V[:, 1].mean() * L)[:, None], Y, N, L, W, C, np.full(n, area) * L * W, np.full(n, len(F))))
    L, W = L[:, None, None], W[:, None, None]; k = len(V); P = O[:, None] + X[:, None] * V[None, :, :1] * W + Y[:, None] * V[None, :, 1:2] * L + N[:, None] * V[None, :, 2:] * L
    Q = X[:, None] * Nt[None, :, :1] / W * L + Y[:, None] * Nt[None, :, 1:2] + N[:, None] * Nt[None, :, 2:]; add(obj, mat, P, nrm(Q), np.zeros((n * k, 2)), (F[None] + (np.arange(n) * k)[:, None, None]).reshape(-1, 3), np.clip(C[:, None] * (sh[:, None] if sh.ndim == 1 else sh)[None], 0, 2.5).reshape(-1, 3))
def shiny(obj, mat, tpl, O, Y, N, L, W, C): leaves(obj, mat, tpl, O, Y, N * np.where(N[:, 2:3] < 0, -1, 1), L, W, C)
def mixed(obj, mats, share, tpl, O, Y, N, L, W, C, r):
    """The same leaves spread over the reflecting and the glowing material."""
    k = r.random(len(O)) < share; L, W = np.broadcast_to(L, len(O)), np.broadcast_to(W, len(O))
    for m, q in ((mats[0], ~k), (mats[1], k)): leaves(obj, m, tpl, O[q], Y[q], N[q], L[q], W[q], C[q])
CROWN = {}
def crown(src):
    """All leaves recorded for a mesh, and how much room each one has: leaves on the rim have more of it than those in the thick of the crown."""
    if src in CROWN: return CROWN[src]
    R = [np.concatenate([x[i] for x in REC[src]]) for i in range(1, 9)]; m = np.concatenate([np.full(len(x[1]), i) for i, x in enumerate(REC[src])]); O = R[0]; q = np.random.default_rng(1).choice(len(O), min(len(O), 6000), False); d = cKDTree(O[q]).query(O, k=9)[0][:, -1]; CROWN[src] = R, m, [x[0] for x in REC[src]], np.clip(np.median(d) / np.maximum(d, 1e-6), .45, 1.8); return CROWN[src]
_az = np.r_[np.arange(8) * np.pi / 8, np.arange(4) * np.pi / 2 + .4]; _el = np.r_[np.zeros(8), np.full(4, .6)]; EYES = np.stack([np.stack([np.cos(_az), np.sin(_az), 0 * _az], 1), np.stack([-np.sin(_az) * np.sin(_el), np.cos(_az) * np.sin(_el), np.cos(_el)], 1)], 1)      # right and up of twelve cameras: eight at eye level (from the other side the outline is the same, mirrored), four from above
DISC = template([[.5 * np.cos(q) * f, .5 * np.sin(q) * f, h] for q, f, h in zip(np.arange(6) * TAU / 6 + .2, (1, .93, 1, .90, 1, .95), (.05, -.02, .06, 0, .05, -.03))], [[0, 1, 2], [2, 3, 4], [4, 5, 0], [0, 2, 4]], [1.08, .98, 1.08, .92, 1.04, .98])      # a petal, round enough: four triangles
def _posy():
    """A small bunch of blossom: a core of 5 cm and three petals of 3.3 cm that lie on it and face different ways, when it is 6.6 cm wide."""
    V, F, S = [], [], []
    for i, (d, a, z, tl, sh) in enumerate(((.74, 0, -.10, 0, .84), (.49, .3, .06, .55, 1.10), (.49, 2.5, .10, .75, 1.02), (.49, 4.5, .03, .65, 1.16))): e = np.array([np.cos(a), np.sin(a), 0.]); g = np.array([-e[1], e[0], 0]); n = np.cross(q := e * np.cos(tl) - UP * np.sin(tl), g); v = DISC[0] * d; F += [[6 * i + x for x in f] for f in DISC[1]]; V += list(e * .26 * (i > 0) + UP * z + q * v[:, :1] + g * v[:, 1:2] + n * v[:, 2:]); S += list(DISC[3] * sh)
    return template(V, F, S)
POSY = _posy()
def along(s):
    """Which way the leafy twig next to a place points: sprays of a far crown lie along it, a little hanging."""
    A, d, L, _ = s.tw; t = cKDTree(np.concatenate([A + d * (L * q)[:, None] for q in (.25, .75)])); return lambda P: np.concatenate([d, d])[t.query(P)[1]] - UP * .12
def far(src, dst, sorts, seed=0, gain=1.0, px=.04, axis=None, only=None, tpl=DISC, blend=None):
    """The light versions of a crown. sorts: (how many, width, length, how much a card shuns free sky, tint), the big dark ones for the shade inside first. A card is one triangle; with length None it is tpl, something round.
    Which ones: of many cards laid on real leaves those are kept that fill what the full crown covers, seen from twelve sides, and leave its gaps open: the outline and the light that comes through stay the same with a tenth of the leaves. A card has the mean colour of the leaves round it, is dark at its foot and pale at its tip, and its normals are bent, so that no flat triangle shows. only: which leaves (a function of their places); axis: which way slim cards point (the same), broad ones lie as their leaf does. blend: (the glowing material, a tint): a big card stands for a handful of leaves of which some reflect and some glow, so it is their mean; as one or the other it would stand out from its neighbours three times as bright or as dark, and be seen as a splinter."""
    r = np.random.default_rng(seed); (O, Y, N, L, W, C, A, _), m, mats, room = crown(src); ok = np.ones(len(O), bool) if only is None else only(O); O, Y, N, L, W, C, A, m, room = [x[ok] for x in (O, Y, N, L, W, C, A, m, room)]; own = Y; mid = (O.min(0) + O.max(0)) / 2; G = int(np.ceil((np.linalg.norm(np.ptp(O, axis=0)) + 2) / px)); V = len(EYES)
    def cells(P): q = np.clip((P - mid) @ EYES.reshape(-1, 3).T / px + G / 2, 0, G - 1).astype(np.int64).reshape(*P.shape[:-1], V, 2); return q[..., 0] * G + q[..., 1] + np.arange(V) * G * G
    X = nrm(np.cross(Y, N)); want = np.zeros(V * G * G, bool); have = np.zeros(V * G * G, bool)
    for u, v in ((-.4, 0), (-.2, -.25), (-.2, .25), (0, 0), (.1, -.4), (.1, .4), (.25, 0), (.42, 0)): want[cells(O + Y * (u * L)[:, None] + X * (v * W)[:, None])] = True
    q = r.choice(len(O), min(9000, len(O)), False); mean = C[cKDTree(O).query(O[q], k=min(14, len(O)))[1]].mean(1); near = cKDTree(O[q]); pr = A / room ** 1.3; pr = pr / pr.sum()
    for n, w0, l0, out, tone in sorts:
        disc = l0 is None; l0 = w0 if disc else l0; Y = own if axis is None or l0 < 2 * w0 else axis(O); J, I = [max(int(np.ceil(x / px)), 2) for x in (l0, w0)]; u, v = [x.ravel() for x in np.meshgrid((np.arange(J) + .5) / J, (np.arange(I) + .5) / I - .5, indexing="ij")]; v = v * (.85 if disc else 1 - u); wt = 1 + 0 * u if disc else 1 - u; wt = wt / wt.sum(); step = max(n // 90, 4); todo = n
        while todo > 0:
            k = r.choice(len(O), step * 24, True, pr); y = nrm(Y[k] + r.normal(0, .12, (len(k), 3))); x = nrm(np.cross(y, N[k] + r.normal(0, .25, (len(k), 3)))); f = r.uniform(.86, 1.14, len(k)); g = r.uniform(.88, 1.13, len(k)); f, g = (f ** .6, g ** .6) if disc else (f, g); l, w = l0 * f * g, w0 * f / g; sk = r.uniform(-.35, .35, len(k)) * (not disc); o = O[k] - y * (l * (.5 if disc else .42))[:, None]; c = cells(o[:, None] + y[:, None] * (u * l[:, None])[..., None] + x[:, None] * (v * w[:, None] + u * (sk * w)[:, None])[..., None])
            val = ((np.where(want[c], 1.0, -out) * ~have[c]).mean(-1) * wt).sum(1); b = np.argsort(-val)[:min(step, todo)]; have[c[b].ravel()] = True; todo -= len(b); o, x, y, l, w, k, sk = o[b], x[b], y[b], l[b], w[b], k[b], sk[b]; h = nrm(np.cross(x, y)); h *= np.where((h * N[k]).sum(1, keepdims=True) < 0, -1, 1); col = (.45 * C[k] + .55 * mean[near.query(O[k])[1]]) * np.asarray(gain) * tone * (blend[1] if blend else 1)
            for i in np.unique(m[k]):
                e = m[k] == i; j = int(e.sum())
                if disc: leaves(dst, mats[i], tpl, o[e] + y[e] * (l[e] * .5)[:, None], y[e], h[e], l[e], w[e], col[e], False); continue
                P = np.stack([o[e] - x[e] * (w[e] * .5)[:, None], o[e] + x[e] * (w[e] * .5)[:, None], o[e] + y[e] * l[e][:, None] + x[e] * (w[e] * sk[e])[:, None]], 1); B = np.stack([h[e] - x[e] * .5, h[e] + x[e] * .5, h[e] + y[e] * .35], 1); add(dst, blend[0] if blend else mats[i], P, nrm(B + r.normal(0, .12, B.shape)), np.zeros((3 * j, 2)), np.arange(3 * j), np.clip(col[e][:, None] * (np.array([.80, .80, 1.25]) * np.exp(r.normal(0, .16, (j, 3))))[..., None], 0, 2.5).reshape(-1, 3))
def middle(src, dst, n, tpl, seed=0, gain=1.0, grow=.96, aspect=None, close=None, share=.22, top=2.6):
    """The middle version: n leaves out of all, in their true shape and place, each as large as those it stands for (never more than 1.4 times its true length: larger ones make a tree look small). close: a rounder leaf for the share of them that hangs nearest to the eye. gain: a tint that evens out the colour of the versions."""
    r = np.random.default_rng(seed + 50); (O, Y, N, L, W, C, A, _), m, mats, room = crown(src); z = room ** .8; pr = A / z; k = r.choice(len(O), min(n, len(O)), False, pr / pr.sum()); a = A.sum() * z[k] / z[k].sum() * grow * r.uniform(.75, 1.25, len(k)); q = np.clip(L[k] / np.maximum(W[k], 1e-4), 1, top) if aspect is None else np.full(len(k), aspect); e = np.zeros(len(k), bool) if close is None else near_eye(O[k], r, share); Yk = nrm(Y[k])
    for T_, h in ((tpl, ~e), (close, e)):
        if not h.any(): continue
        l = np.sqrt(a / T_[4] * q); w = l / q; o = O[k] - Yk * (T_[0][:, 1].mean() * l)[:, None]
        for i in np.unique(m[k][h]): s = h & (m[k] == i); leaves(dst, mats[i], T_, o[s], Yk[s], N[k][s], l[s], w[s], np.clip(C[k][s] * np.asarray(gain), 0, 2.5), False)
def thin(P, share, r):
    """Which leaves stay when a share of them goes, all from the thick of the crown, where nobody misses them."""
    q = r.choice(len(P), min(len(P), 5000), False); d = cKDTree(P[q]).query(P, k=9)[0][:, -1] * np.exp(r.normal(0, .18, len(P))); return d > np.quantile(d, share)
def twigs(obj, mat, A, B, C_, r0, tint):
    """Thin curved twigs through A, B, C: three sides, a pointed end, 9 triangles each."""
    n = len(A); r0 = np.broadcast_to(r0, (n,)); t = nrm(C_ - A); x = perp(t); y = np.cross(t, x); a = np.arange(3) * TAU / 3; d = x[:, None] * np.cos(a)[None, :, None] + y[:, None] * np.sin(a)[None, :, None]
    P = np.concatenate([A[:, None] + d * r0[:, None, None], B[:, None] + d * r0[:, None, None] * .65, C_[:, None]], 1); N = np.concatenate([d, d, t[:, None]], 1); F = np.array([[0, 1, 4], [0, 4, 3], [1, 2, 5], [1, 5, 4], [2, 0, 3], [2, 3, 5], [3, 4, 6], [4, 5, 6], [5, 3, 6]]); add(obj, mat, P, N, np.zeros((7 * n, 2)), (F[None] + (np.arange(n) * 7)[:, None, None]).reshape(-1, 3), np.tile(np.asarray(tint, float), (7 * n, 1)))
def ribbons(obj, A, B, C_, r0, tint, near=None):
    """The finest twigs as three-triangle ribbons; those near the eye round."""
    n = len(A); r0 = np.broadcast_to(r0, (n,)); near = np.zeros(n, bool) if near is None else near; twigs(obj, "bark", A[near], B[near], C_[near], r0[near], tint); q = ~near; A, B, C_, r = A[q], B[q], C_[q], r0[q, None]; n = len(A); t = nrm(C_ - A); x = turn(perp(t), t, np.arange(n) * 2.4); N = np.cross(x, t); P = np.stack([A - x * r, A + x * r, B - x * r * .7, B + x * r * .7, C_], 1); add(obj, "trees_twig", P, np.repeat(N, 5, 0), np.zeros((5 * n, 2)), (np.array([[0, 1, 3], [0, 3, 2], [2, 3, 4]])[None] + (np.arange(n) * 5)[:, None, None]).reshape(-1, 3), np.tile(np.asarray(tint, float), (5 * n, 1)))
def strands(obj, mat, P, r0, r1, tint, k=3):
    """Many thin tubes at once: P (strands, points, 3)."""
    S, n = P.shape[:2]; t = nrm(np.gradient(P, axis=1)); x = perp(t, np.array([1., .02, .03])); y = np.cross(t, x); a = np.arange(k) * TAU / k; d = x[:, :, None] * np.cos(a)[:, None] + y[:, :, None] * np.sin(a)[:, None]; r = np.linspace(r0, r1, n)[None, :, None, None]; V = P[:, :, None] + d * r; F = grid_tris(n, k, False, True); add(obj, mat, V, d, np.zeros((S * n * k, 2)), (F[None] + (np.arange(S) * n * k)[:, None, None]).reshape(-1, 3), np.tile(np.asarray(tint, float), (S * n * k, 1)))
def tint(r, n, base=(1, 1, 1), light=.22, hue=.10): b = np.asarray(base, float); return np.broadcast_to(b, (n, 3)) * np.exp(r.normal(0, light, (n, 1))) * np.stack([np.exp(r.normal(0, hue, n)), np.ones(n), np.exp(r.normal(0, hue, n))], 1)
def inside(prof, n, r, lump=1.4, cut=-.1, shell=.5, seed=0, squash=(1, 1)):
    """Points in a crown given as (height, radius) stations: more towards the outside, in clouds with gaps between them."""
    prof = np.asarray(prof, float); out = []; m = 0; R = prof[:, 1].max()
    while m < n: z = r.uniform(prof[0, 0], prof[-1, 0], 4 * n); q = np.interp(z, prof[:, 0], prof[:, 1]); a = r.uniform(0, TAU, 4 * n); u = r.random(4 * n) ** shell; ok = r.random(4 * n) < (q / R) ** 1.5; p = np.stack([np.cos(a) * u * q * squash[0], np.sin(a) * u * q * squash[1], z], 1); ok &= noise(p / lump, seed) > cut; out.append(p[ok]); m += ok.sum()
    return np.concatenate(out)[:n]
def shoots(s, wmax, count, r, ang=50, up=.15, lo=.22, hi=.42, droop=.12, flat=1.0, mass=None):
    """Leafy twigs on all thin wood, count in all: foot, middle, tip."""
    e = np.flatnonzero(s.tip); i = np.flatnonzero((s.w <= wmax) & (s.par >= 0)); m = max(count - len(e), 0); g = np.linalg.norm(s.P[i] - s.P[s.par[i]], axis=1) * (1 if mass is None else mass(s.P[i])); i = np.r_[r.choice(i, m, True, g / g.sum()), e]; n = len(i); end = np.arange(n) >= m; f = np.where(end, 1, r.random(n)); A = s.P[i] * f[:, None] + s.P[s.par[i]] * (1 - f[:, None]); d = s.d[i]
    b = turn(perp(d), d, r.normal(0, .5, n)) * r.choice([-1, 1], n)[:, None]; g = np.radians(np.where(end, r.normal(0, 14, n), r.normal(ang, 12, n))); d = d * np.cos(g)[:, None] + b * np.sin(g)[:, None]; d[:, 2] *= flat; d = nrm(d + UP * up + r.normal(0, .08, (n, 3))); L = r.uniform(lo, hi, n)[:, None]; s.tw = (A, d, L[:, 0], droop); return A, A + d * L * .5 + UP * L * .04, A + d * L - UP * L * droop
def on_twigs(A, B, C_, n, r, roll=.35, pair=1, t0=.8):
    """n leaf places in two rows along each twig: position, twig direction, sideways direction, face, place along (0 to 1)."""
    m = len(A); j = np.arange(n) // pair * pair; t = (j + t0)[None] / (n - pair + t0) + np.repeat(r.uniform(-.25, .25, (m, -(-n // pair))), pair, 1)[:, :n] / n; t = np.clip(t, .04, 1)[..., None]; P = A[:, None] * (1 - t) ** 2 + (2 * B - .5 * (A + C_))[:, None] * 2 * t * (1 - t) + C_[:, None] * t ** 2; D = nrm((C_ - A)[:, None] * .8 + (C_ - B)[:, None] * .8 * t); X = perp(nrm(C_ - A)); X = turn(X, nrm(C_ - A), r.normal(0, roll, m)); S = X[:, None] * np.where(np.arange(n) % 2, 1., -1.)[None, :, None]; N = nrm(np.cross(np.broadcast_to(X[:, None], D.shape), D)); return [np.broadcast_to(v, (m, n, v.shape[-1])).reshape(-1, v.shape[-1]) for v in (P, D, S, N, t)]
def near_eye(P, r, share):
    """The leaves that people stand closest to: the lowest ones on the outside of the crown."""
    q = P[:, 2] - .45 * np.linalg.norm(P[:, :2] - P[:, :2].mean(0), axis=1) + r.normal(0, .5, len(P)); return q < np.quantile(q, share)
# ---------------------------------------------------------------- a: zelkova, the avenue tree. A vase: limbs rise steeply from one point and fan out into flat sprays.
def cloudy(seed, p): return np.clip(.50 + 1.5 * fnoise(p / 1.35, seed + 90), .06, 1)      # where a crown has more twigs and where the sky shows through
def cloudy_c(seed, p): return (1 + 2.4 * sst((p[:, 2] - 3.7) / 1.2)) * np.clip(.65 + fnoise(p / 1.1, seed + 90), .25, 1.3)
def zelkova(n, seed):
    s = Tree(seed); r = s.r; tr = s.limb([[0, 0, 0], [.04, .02, 1.2], [-.02, .05, 2.5]], step=.2); k = 6; a0 = r.uniform(0, TAU)
    for i in range(k): a = a0 + i * TAU / k + r.normal(0, .16); d = np.array([np.cos(a), np.sin(a), 0]); q = tr[-1 - [0, 3, 1, 5, 2, 4][i]]; h = r.uniform(5.2, 6.6); s.limb([s.P[q], s.P[q] + d * .30 + UP * .75, s.P[q] + d * r.uniform(.8, 1.1) + UP * 2.2, s.P[q] + d * r.uniform(1.5, 2.1) + UP * (h - 2)], q)
    A = inside([(3.4, .9), (5, 2.7), (7, 4.1), (8.8, 4.7), (10.3, 4.0), (11.3, 2.5), (11.9, .8)], 1900, r, 1.5, -.12, .5, seed); s.grow(A, 2.6, .44, .27, (0, 0, .10), .45, .10).finish(.24, .0042, 2, tr[-1]); c = (1.35, 1.5, 1.7); s.wood(n, bark_zelkova, c, 1.25, .6, roots=(7, .62), foot=.45)
    s.mass = partial(cloudy, seed); A, B, C = shoots(s, 9, 3850, r, 44, .12, .30, .58, .16, mass=s.mass); ribbons(n, A, B, C, .0028, (1.2, 1.1, 1.0), near_eye(C, r, .06)); P, D, S, N, t = on_twigs(A, B, C, 13, r); v = thin(P, .33, r); P, D, S, N, t = [x[v] for x in (P, D, S, N, t)]; m = len(P); Y = nrm(D * .62 + S * .8 + r.normal(0, .16, (m, 3)) - UP * .15); N = nrm(N + r.normal(0, .30, (m, 3))); L = r.uniform(.110, .166, m) * (.72 + .5 * np.sin(np.pi * t[:, 0]) ** .7); C = tint(r, m, (.98, 1.32, .92)) * (1 + .25 * np.clip(noise(P / 1.1, seed), -1, 1))[:, None]; e = near_eye(P, r, .045); g = e & (r.random(m) < .13); e = e & ~g; shiny(n, WET, LEAF6, P[g], Y[g], N[g], L[g], L[g] * .50, C[g]); mixed(n, GREEN, .42, LEAF6, P[e], Y[e], N[e], L[e], L[e] * .50, C[e], r); e = ~(e | g); mixed(n, GREEN, .42, LEAF2, P[e], Y[e], N[e], L[e], L[e] * .50, C[e], r)
    lo = n + "_lo"; k = s.lo(lo, 330 if seed == 1 else 280, tint=c); far(n, lo, ((350, .52, .66, 2.5, .72), (500, .27, .62, 1, 1), (1145 - k, .17, .48, .7, 1)), seed, np.array([1.33, 1.16, .74]) * (.98 if seed == 1 else .90), axis=along(s), blend=(GREEN[1], .57)); s.mid(n + "_md"); middle(n, n + "_md", 27500, LEAF2, seed, GAIN["a"], 1.12, close=LEAF6, share=.11); return s
# ---------------------------------------------------------------- b: black pine, trained by a gardener into clouds. b1 leans out, and one long arm rests on a crutch.
def pine(n, seed, lean):
    s = Tree(seed); r = s.r; H = 8.3; tr = s.limb([[0, 0, 0], [.25, .05, 1.0], [-.12 + .1 * lean, .18, 2.4], [.34 + .35 * lean, -.05, 4.0], [.02 + .75 * lean, -.16, 5.7], [.26 + 1.0 * lean, .06, 7.1], [.12 + 1.15 * lean, 0, H]], step=.16); pads = [(s.P[tr[-1]] + [0, 0, .22], .85)]; k = 11
    for i in range(k):
        f = (i + .4) / k; z = 2.1 + 5.6 * f; q = s.near(s.P[tr][np.argmin(abs(s.P[tr][:, 2] - z))]); a = i * 2.4 + .7 + r.normal(0, .2); l = (2.9 * (1 - f) ** .8 + .75) * r.uniform(.85, 1.12)
        if lean and i == 0: a, l = .12, 4.7
        d = np.array([np.cos(a), np.sin(a), 0]); w = np.array([-d[1], d[0], 0]); o = s.P[q]; b = r.uniform(-.13, .13) * l; path = [o, o + d * l * .13 + w * b * .2 + UP * (.05 + .04 * l), o + d * l * .34 + w * b + UP * (.13 + .05 * l), o + d * l * .66 - w * b * .5 + UP * .02, o + d * l + UP * (.10 + .06 * r.random())]; j = s.limb(path, q, .16); pads.append((s.P[j[-1]] + UP * .10, .62 + .16 * l * r.uniform(.8, 1.1)))
        for h in range(int(l / .85)): g = r.uniform(.45, .85); e = s.P[j[int(g * (len(j) - 1))]]; sd = (1 if (h + i) % 2 else -1) * r.uniform(.55, .95) * (.5 + .22 * l); c = e + w * sd + d * r.uniform(0, .3) + UP * r.uniform(.05, .22); s.limb([e, (e + c) / 2 + UP * .06, c], s.near(e), .14); pads.append((c + UP * .08, r.uniform(.42, .62)))
    frm = tr[-1]; W = np.array([p[1] ** 2 for p in pads]); W = W / W.sum(); A, S, X = [], [], []
    for (c, R), w in zip(pads, W):
        m = int(520 * w) + 6; a = r.uniform(0, TAU, m); u = np.sqrt(r.random(m)) * R * .92; A.append(np.stack([c[0] + np.cos(a) * u, c[1] + np.sin(a) * u, c[2] + .30 * R * (1 - (u / R) ** 2) - .06 + r.normal(0, .03, m)], 1))
        m = int(1392 * w) + 10; k_ = np.arange(m) + .5; a = k_ * 2.39996 + r.uniform(0, TAU) + r.normal(0, .15, m); u = np.sqrt(k_ / m) * (1 + .10 * np.sin(a * 3 + r.uniform(0, 6)) + .07 * np.sin(a * 5 + r.uniform(0, 6))); S.append(np.stack([c[0] + np.cos(a) * u * R, c[1] + np.sin(a) * u * R, c[2] + .42 * R * np.sqrt(np.maximum(1 - u * u * .82, 0)) - .14 * R + r.normal(0, .02, m)], 1)); X.append(nrm(np.stack([np.cos(a) * u * .75, np.sin(a) * u * .75, 1.05 - .55 * u * u], 1) + r.normal(0, .13, (m, 3))))
    s.grow(np.concatenate(A), 1.0, .17, .13, (0, 0, .02), .3, .1).finish(.23, .0045, 1, frm); s.wood(n, bark_pine, (1.5, 1.3, 1.2), 1.2, .5, roots=(6, .70), foot=.40); S, X = np.concatenate(S), np.concatenate(X); s.sh = (S, X); m = len(S); d, j = cKDTree(s.P[frm:]).query(S - UP * .05); q = s.P[j + frm]; ribbons(n, q, (q + S) / 2 - UP * (.18 * d)[:, None], S + X * .05, .0046, (1.5, 1.2, .95), near_eye(S, r, .35))
    K = 47; ph = (np.arange(K)[None] * 2.39996 + r.uniform(0, TAU, (m, 1))) + r.normal(0, .2, (m, K)); up = (np.arange(K)[None] + r.random((m, K))) / K; th = np.radians(82 - 58 * up + r.normal(0, 6, (m, K))); x = perp(X); y = np.cross(X, x); E = x[:, None] * np.cos(ph)[..., None] + y[:, None] * np.sin(ph)[..., None]; D = nrm(X[:, None] * np.cos(th)[..., None] + E * np.sin(th)[..., None] - UP * .06); O = S[:, None] + X[:, None] * (.10 * up - .02)[..., None]; N = np.cross(D, np.cross(X[:, None], D)); C = tint(r, m)[:, None] * (.75 + .5 * up)[..., None] * np.array([2.30, 1.66, 2.05]); fl = lambda v: v.reshape(-1, 3); needles(n, DARK, .3, fl(O), fl(D), fl(N) + r.normal(0, .5, (m * K, 3)), np.repeat(np.where(z0 := near_eye(S, r, .15), .105, .128), K) * r.uniform(.82, 1.12, m * K), np.repeat(np.where(z0, .0058, .0100), K), fl(C), r); v = r.random(m) < .5; leaves(n, "cedar", NEEDLE, (S + X * .07)[v], X[v], x[v], .055, .012, np.array([1.3, 1.5, 1.6]), False)
    if lean: j0 = min(np.flatnonzero(s.rad > .045), key=lambda i: np.linalg.norm(s.P[i] - [3.1, .2, 2.35])); s.extra = partial(crutch, p=s.P[j0], rad=s.rd[j0] * 1.06 + .004); s.extra(n)
    lo = n + "_lo"; k = s.lo(lo, 420, tint=(1.6, 1.4, 1.3)); far(n, lo, ((500, .22, .26, 2, .7), (5600, .085, .19, .7, 1)), seed, .9); q = geo.PARTS[(lo, "trees_bark")][0][0].reshape(-1, 5, 3); c_ = q.mean(1); z = np.array([1.30, 1.38, 1.54, 1.70, 1.78]); skin(lo, "trees_straw", np.stack([np.interp(z, c_[:, 2], c_[:, i]) for i in range(3)], 1), np.interp(z, c_[:, 2], np.linalg.norm(q - c_[:, None], axis=2).mean(1)) * [1.10, 1.22, 1.13, 1.22, 1.10], 7, None, (.95, .92, .86)); e = s.extra.keywords["p"] if lean else 0; lean and tube(lo, "cedar", [e + [.28, .05, -e[2]], e + [.01, 0, .07]], .056, 5, C=(.8, .85, .95)); s.mid(n + "_md"); lean and s.extra(n + "_md"); belt(n + "_md", s.sheets[0], 0); middle(n, n + "_md", 68000, NEEDLE, seed, GAIN["b"], 1.38, 14.0); return s
NEEDLE = template([[-.5, 0, 0], [.5, 0, 0], [0, 1, 0]], [[0, 1, 2]], [.7, .7, 1.35])
def needles(n, mats, share, O, Y, N, L, W, C, r): mixed(n, mats, share, NEEDLE, O, Y, N, L, W, C, r)
def crutch(n, p, rad):
    """A cedar post with a head piece under the pine's long arm, bound with dark palm rope, a straw mat between wood and bark."""
    z = p[2] - rad - .03; tube(n, "cedar", [[p[0] + .28, p[1] + .05, 0], [p[0] + .02, p[1], z - .07]], .052, 26, C=(.8, .85, .95)); tube(n, "cedar", [[p[0] + .01, p[1] - .27, z - .035], [p[0] + .01, p[1] + .27, z - .035]], .045, 24, C=(.85, .9, 1.0), caps=True)
    a = np.linspace(0, TAU * 9, 9 * 18); tube(n, "bark", np.stack([p[0] + np.linspace(-.09, .09, len(a)), p[1] + np.cos(a) * (rad + .016), p[2] + np.sin(a) * (rad + .016)], 1), .010, 5, C=(1.7, 1.9, 2.0), up=np.array([1, 0, 0.])); a = np.linspace(0, TAU * 6, 6 * 18); tube(n, "black", np.stack([p[0] + .025 * np.sin(a * .5 + .5), p[1] + np.cos(a) * (rad + .05), p[2] - .045 + np.sin(a) * (rad + .058)], 1), .007, 5, up=np.array([1, 0, 0.]))
# ---------------------------------------------------------------- the winter belt of a pine (komomaki): a straw mat round the trunk at chest height, bound with two ropes of twisted straw
material("trees_straw", kind="diel", color=(.38, .27, .135), rough=.80, ior=1.45)
def belt(obj, sh, form=2, z0=1.30, z1=1.78, seed=5):
    """form 2: 700 straws and laid ropes; 1: 130 broad straws; 0: a ruffled band for the middle version."""
    g = np.random.default_rng(seed); S = Skin(sh); c = S.P[S.base[:-1], 2]; i = np.flatnonzero((c > z0 - .2) & (c < z1 + .2))
    if len(i) < 4: return
    ulo, uhi = np.interp([z0, z1], c[i], S.u[i]); n, G = {2: (760, 9), 1: (120, 5), 0: (30, 3)}[form]; rows = 4 if form == 2 else 2 if form == 1 else 1; m = n // rows; a = (np.tile(np.arange(m), rows) + np.repeat(np.arange(rows), m) * .37 + g.uniform(-.4, .4, n) * (form > 0)) / m * TAU; lay = np.repeat(np.arange(rows), m); t = np.linspace(0, 1, G); H = uhi - ulo; e0, e1 = g.normal(0, .016, n) * (form > 0), g.normal(0, .022, n) * (form > 0); U = ulo + e0[:, None] + t * (H + e1 - e0)[:, None]; A = a[:, None] + g.normal(0, .035, (n, 1)) * (t - .5) + .010 * np.sin(t * 5 + g.uniform(0, TAU, (n, 1))); smooth = Skin(sh)
    base = S.at(U, A, ("P",))[0]; near_ = [S.at(U + d, A + e, ("P",))[0] for d in (-.035, -.015, .015, .035) for e in (-.10, 0, .10)]; r0 = float(np.interp((ulo + uhi) / 2, S.u, S.r)); cen = np.stack([np.interp(U, S.u[i], S.P[S.base[i]].reshape(-1, 3)[:, q] * 0 + np.array([S.P[S.base[k]:S.base[k + 1], q].mean() for k in i])) for q in range(3)], -1); out = nrm((base - cen) * [1, 1, .1]); rope = np.array([.21, .79]); squeeze = np.exp(-((t[:, None] - rope) / .085) ** 2).max(1); flare_ = np.clip((np.abs(t - .5) - .36) / .14, 0, 1); lift = .012 + .0042 * lay[:, None] + .010 * (1 - squeeze) + flare_ * g.uniform(.0, .030, (n, 1)) * (form > 0) + .006 * flare_; R = np.max([np.linalg.norm((b_ - cen) * [1, 1, .1], axis=-1) for b_ in [base] + near_], 0); R = np.maximum(R, np.median(R) * .97) + .004 * (form > 0); P = cen + out * (R + lift)[..., None]; w = {2: g.uniform(.0016, .0029, n), 1: np.full(n, .0095), 0: np.full(n, TAU * r0 / 30 * .62)}[form]; ax = nrm(np.gradient(P, axis=1)); sd = nrm(np.cross(out, ax)); k = {2: 3, 1: 3, 0: 2}[form]; x = np.linspace(-1, 1, k); bulge = (1 - x ** 2) * {2: 1.0, 1: .35, 0: 0}[form]; V = P[:, :, None] + (sd[:, :, None] * x[None, None, :, None] + out[:, :, None] * bulge[None, None, :, None]) * w[:, None, None, None]; nn = nrm(out[:, :, None] + sd[:, :, None] * x[None, None, :, None] * (.8 if form else .2)); C = tint(g, n, (1, 1, 1), .20, .06)[:, None, None] * (1 - .28 * squeeze[None, :, None, None]) * (1 - .10 * g.random((n, 1, 1, 1))); pieces(obj, "trees_straw", V.reshape(n, -1, 3), grid_tris(G, k), nn.reshape(n, -1, 3), np.broadcast_to(C, V.shape).reshape(n, -1, 3), np.zeros((n, G * k, 2)))
    for q in rope:      # each rope: two strands laid round each other, twice about the trunk, a knot in front with two loose ends
        turns = 2 if form == 2 else 1; m = {2: 150, 1: 40, 0: 16}[form] * turns; b = np.linspace(0, TAU * turns, m); uu = ulo + q * H + (b / TAU - .5 * turns) * .017 * (form == 2); p = S.at(uu, b, ("P",))[0]; ce = np.stack([np.interp(uu, S.u[i], np.array([S.P[S.base[k]:S.base[k + 1], x_].mean() for k in i])) for x_ in range(3)], -1); o = nrm((p - ce) * [1, 1, .1]); R = np.max([np.linalg.norm((S.at(uu + d, b + e, ("P",))[0] - ce) * [1, 1, .1], axis=-1) for d in (-.03, 0, .03) for e in (-.10, 0, .10)], 0); q_ = ce + o * (np.convolve(np.pad(R, 6, mode="edge"), np.ones(13) / 13, "valid") + {2: .034, 1: .024, 0: .018}[form])[:, None]; tn = nrm(np.gradient(q_, axis=0)); sn = np.cross(tn, o)
        if form < 2: tube(obj, "trees_straw", q_, .0085 if form else .011, 5 if form else 3, C=(.62, .60, .56)); continue
        for h in (0, np.pi): f = b * r0 / .0125 + h; tube(obj, "trees_straw", q_ + (o * np.cos(f)[:, None] + sn * np.sin(f)[:, None]) * .0048, .0056, 6, C=(.66, .62, .56))
        j = int(np.argmin((o[:m // 2] @ np.array([.25, -1, 0])) * -1)); K0, no, sx = q_[j] + o[j] * .012, o[j], tn[j]; f = np.linspace(0, TAU * 1.25, 26); tube(obj, "trees_straw", K0 + sx * (np.cos(f) * .017)[:, None] + UP * (np.sin(f) * .013)[:, None] + no * (np.sin(f * 1.6) * .008)[:, None], .0078, 7, C=(.70, .66, .58))
        for sg, l in ((-1, .11), (1, .085)):
            v = np.linspace(0, 1, 9)[:, None]; e = K0 + sx * sg * (.012 + .030 * v) - UP * (l * v ** 1.2) + no * (.012 * np.sin(v * 3) + .004); tube(obj, "trees_straw", e, .0056, 7, C=(.72, .67, .58)); m_ = 16; D = nrm(-UP + r_dir(g, m_) * .55 + no * .2); ribbons(obj, np.repeat(e[-1:], m_, 0), e[-1] + D * .02, e[-1] + D * g.uniform(.03, .05, m_)[:, None], .0011, (2.1, 1.75, 1.0))
def r_dir(g, n): return nrm(g.normal(0, 1, (n, 3)))
def snowropes(n, tree, count=40, seed=9):
    """Yukitsuri, the winter ropes of a garden pine: a cedar pole beside the trunk, taller than the tree, and straw ropes from its head to the tips of the boughs, a cone of fine lines that carries the snow. In every direction the rope goes to the bough that stands out furthest as seen from the head of the pole, so it touches nothing on its way."""
    g = np.random.default_rng(seed); S, X = tree.sh; top = S[:, 2].max() + 1.45; foot = np.array([.10, .46, 0]); A = np.array([S[S[:, 2] > S[:, 2].max() - .3][:, 0].mean() * .5 + .05, .30, top]); u = np.linspace(-.2, 1.018, 24)[:, None]; P = foot * (1 - u) + A * u; tube(n, "cedar", P, .038, 12, C=(1.5, 1.35, 1.15), caps=True)
    d = S - A; an = np.arctan2(d[:, 1], d[:, 0]); sl = np.linalg.norm(d[:, :2], axis=1) / -d[:, 2]; hd = A - UP * .13; e0 = (np.arange(count) + g.uniform(-.25, .25, count)) / count * TAU - np.pi; t = np.linspace(0, 1, 9)[:, None]
    for i, w in enumerate(e0):
        q = abs((an - w + np.pi) % TAU - np.pi) < np.pi / count * 1.5
        if not q.any(): continue
        j = np.flatnonzero(q)[np.argmax(sl[q])]; o = np.array([np.cos(an[j]), np.sin(an[j]), 0]); E = S[j] + o * .05 - UP * .015; B = hd + o * .045 - UP * .012 * (i % 3); L = np.linalg.norm(E - B); c = (1.75, 1.72, 1.62) if i % 2 else (1.50, 1.46, 1.38); tube(n, "trees_straw", B * (1 - t) + E * t - UP * (.028 * L * t * (1 - t)), .0064, 6, C=c)
        a = np.linspace(0, TAU * 1.5, 15); sd = np.cross(o, UP); tube(n, "trees_straw", E + sd * (np.cos(a) * .014)[:, None] + UP * (np.sin(a) * .014)[:, None] + o * ((a / TAU - .7) * .012)[:, None], .0050, 5, C=c)      # tied with a turn and a half, one end hangs
        l = g.uniform(.07, .16); v = np.linspace(0, 1, 5)[:, None]; tube(n, "trees_straw", E + sd * .012 + o * (.02 * v * (1 - v) * 4 + .012) - UP * l * v, .0044, 5, C=c)
    for k in range(5): a = np.linspace(0, TAU, 25); z = -.105 - .0125 * k; tube(n, "trees_straw", A + np.stack([np.cos(a) * .0465, np.sin(a) * .0465, z + 0 * a + .002 * np.sin(a)], 1), .0068, 6, C=(.80, .76, .70))
    m = 260; a = g.uniform(0, TAU, m); o = np.stack([np.cos(a), np.sin(a), 0 * a], 1); f = g.random(m)[:, None]; l = g.uniform(.12, .22, m)[:, None]; F = A + o * .036 - UP * .10; M = F + o * (.012 + .05 * f) + UP * l * .55; T_ = F + o * (.03 + .16 * f) + UP * l * (1 - .35 * f); twigs(n, "trees_straw", F, M, T_, .0026, (1.05, 1.0, .9)); a = np.linspace(0, TAU, 25); tube(n, "trees_straw", A + np.stack([np.cos(a) * .053, np.sin(a) * .053, -.045 + 0 * a], 1), .0075, 6, C=(.72, .68, .62))      # its head: a tuft of straw, bound twice
# ---------------------------------------------------------------- c: cherry in full blossom. c0 a broad umbrella, c1 a weeping cherry whose strands fall like rain.
def blossom(n, P, X, r, seed, cheap, mid, near, hero, pink=(1, 1, 1), size=.054):
    """Flowers at spurs P with outward directions X: the nearest to the eye with rounded petals, then plain ones, then folded pairs of petals."""
    m = len(P); D = nrm(X * .55 + r.normal(0, .8, (m, 3)) - UP * .10); O = P + D * r.uniform(.02, .055, (m, 1)); C = tint(r, m, pink, .12, .03) * np.where(r.random((m, 1)) < .3, np.array([[1.0, .86, .92]]), 1.0) * (1 + .10 * noise(P / .5, seed))[:, None]; Y = nrm(r.normal(0, 1, (m, 3))); L = size * r.uniform(.82, 1.12, m); T0 = hero + near + mid + cheap; k = r.permutation(m)[:T0]; k = k[np.argsort((O[:, 2] - .45 * np.linalg.norm(O[:, :2], axis=1) + r.normal(0, .35, m))[k])]; h, w, v, c = np.split(k, np.cumsum([hero, near, mid]))
    for q, T_, z in ((h, FLOWER3, .92), (w, FLOWER1, .92), (v, FLOWER0, 1.05), (c, PETAL2, 1.42)): mixed(n, PETAL, .42, T_, O[q], Y[q], D[q], L[q] * z, L[q] * z, C[q], r)
    leaves(n, "bark", NEEDLE, P[h], O[h] - P[h], Y[h], np.linalg.norm(O[h] - P[h], axis=1), .003, (3.2, 3.6, 1.6), False)
def cherry(n, seed):
    s = Tree(seed); r = s.r; tr = s.limb([[0, 0, 0], [.10, .04, .8], [.05, .12, 1.65]], step=.15); k = 5; a0 = r.uniform(0, TAU)
    for i in range(k): a = a0 + i * TAU / k + r.normal(0, .2); d = np.array([np.cos(a), np.sin(a), 0]); w = np.array([-d[1], d[0], 0]); q = tr[-1 - [0, 2, 1, 4, 3][i]]; o = s.P[q]; b = r.uniform(-.35, .35); s.limb([o, o + d * .55 + UP * .55, o + d * 1.3 + w * b + UP * 1.15, o + d * 2.3 + w * b * .3 + UP * (1.9 + .5 * r.random())], q, .2)
    A = inside([(2.0, 2.4), (2.9, 3.6), (4.1, 4.0), (5.3, 3.4), (6.3, 2.1), (6.9, .6)], 1700, r, 1.15, -.10, .55, seed); s.grow(A, 2.2, .40, .22, (0, 0, .05), .4, .14).finish(.21, .0042, 2, tr[-1]); c = (1.05, 1.0, 1.2); s.wood(n, bark_cherry, c, 1.22, .4, roots=(6, .52), foot=.45)
    s.mass = partial(cloudy_c, seed); A, B, C = shoots(s, 7, 2500, r, 48, .10, .20, .44, .05, mass=s.mass); ribbons(n, A, B, C, .0030, (1.3, 1.0, 1.1), near_eye(C, r, .12)); P, D, S, N, t = on_twigs(A, B, C, 5, r); P = np.repeat(P, 7, 0); X = np.repeat(nrm(S + r.normal(0, .5, S.shape)), 7, 0); i = r.choice(np.flatnonzero((s.rad < .03) & (s.par >= 0)), 380); s.spur = s.P[i] + r.uniform(0, 1, (380, 1)) * (s.P[s.par[i]] - s.P[i]); Q = np.repeat(s.spur, 5, 0); X = np.r_[X, np.repeat(nrm(r.normal(0, 1, (380, 3))), 5, 0)]; blossom(n, np.r_[P, Q], X, r, seed, 13000, 13500, 2000, 130, (1.18, 1.15, 1.14))
    lo = n + "_lo"; k = s.lo(lo, 260, tint=c, seg=.9); far(n, lo, ((250, .20, .22, 2.5, .8), (5900, .105, .115, .8, 1)), seed, .96); s.mid(n + "_md"); far(n, n + "_md", ((12000, .066, None, .5, 1),), seed, np.multiply(GAIN["c"], (1.22, 1.10, 1.09)), .02, tpl=POSY); return s
def weeping(n, seed):
    s = Tree(seed); r = s.r; tr = s.limb([[0, 0, 0], [.16, 0, 1.1], [-.02, .12, 2.5], [.10, .02, 4.2]], step=.18); k = 9; a0 = r.uniform(0, TAU)
    for i in range(k): a = a0 + i * 2.4 + r.normal(0, .15); d = np.array([np.cos(a), np.sin(a), 0]); q = tr[-1 - i * 1]; o = s.P[q]; l = r.uniform(1.3, 2.3); h = r.uniform(1.2, 2.3) * (1 - .04 * i); s.limb([o, o + d * l * .22 + UP * h * .62, o + d * l * .60 + UP * h, o + d * l + UP * h * .82], q, .18)
    A = inside([(3.6, 1.2), (4.6, 2.5), (5.7, 2.6), (6.5, 1.7), (6.95, .5)], 700, r, 1.0, -.2, .5, seed); s.grow(A, 1.6, .42, .2, (0, 0, .0), .4, .14).finish(.20, .005, 2, tr[-1]); c = (1.05, 1.0, 1.2); s.wood(n, bark_cherry, c, 1.22, .4, roots=(6, .52), foot=.45)
    i = np.flatnonzero((s.P[:, 2] > 3.9) & (s.rad < .03)); M = 235; i = r.choice(i, M, False); o = s.P[i]; d = np.stack([o[:, 0], o[:, 1], 0 * o[:, 0]], 1); d = nrm(nrm(d) + r.normal(0, .35, (M, 3)) * [1, 1, 0]); out = r.uniform(.25, .85, M); rise = r.uniform(.02, .22, M); end = np.maximum(.55 + 1.5 * (.5 + .5 * noise(o * .9, seed + 4)) + r.normal(0, .18, M), .35); G = 11; t = np.linspace(0, 1, G)[None]; h = (o[:, 2] - end)[:, None]; wv = r.uniform(0, TAU, (M, 1)); x = out[:, None] * (1 - np.exp(-5 * t)); Z = o[:, 2:3] + rise[:, None] * np.sin(np.minimum(t * 9, np.pi)) - h * np.maximum(t - .06, 0) ** 1.12 / .94 ** 1.12; q = np.stack([o[:, :1] + d[:, :1] * x + .035 * np.sin(t * 7 + wv), o[:, 1:2] + d[:, 1:2] * x + .035 * np.cos(t * 6 + wv), Z], -1); s.q = q; strands(n, "bark", q, .0045, .0012, (1.5, 1.05, 1.0))
    L = h[:, 0]; m = 6900; j = r.choice(M, m, True, L / L.sum()); u = np.clip(r.random(m) ** .85, 0, .999) * (G - 1); a = u.astype(int); f = (u - a)[:, None]; P = q[j, a] * (1 - f) + q[j, a + 1] * f; X = nrm(r.normal(0, 1, (m, 3)) * [1, 1, .5] - UP * .35); i = np.flatnonzero((s.P[:, 2] > 4.1) & (s.rad < .020) & (s.par >= 0)); s.top = (s.P[s.par[i]], s.P[i]); j = r.choice(len(i), 1900); f = r.random((1900, 1)); P = np.r_[P, s.top[0][j] * (1 - f) + s.top[1][j] * f]; X = np.r_[X, nrm(r.normal(0, 1, (1900, 3)))]; blossom(n, np.repeat(P, 5, 0), np.repeat(X, 5, 0), r, seed, 15500, 9200, 3500, 240, (1.04, .87, .92), .048)
    s.mid(n + "_md"); md = n + "_md"; strands(md, "bark", q[:, ::2], .0060, .0025, (1.5, 1.05, 1.0)); far(n, md, ((10000, .064, None, .5, 1),), seed, np.multiply(GAIN["w"], (1.24, 1.16, 1.14)), .02, tpl=POSY)
    lo = n + "_lo"; k = s.lo(lo, 170, tint=c, seg=1.2); mix = lambda P: P[:, 2] + .8 * np.sin(P[:, 0] * 37 + P[:, 1] * 53) < 5.1; far(n, lo, ((3300, .058, .36, .7, .95),), seed, .89, axis=lambda P: np.stack([.10 * np.sin(P[:, 1] * 9), .10 * np.cos(P[:, 0] * 9), -1 + 0 * P[:, 0]], 1), only=mix); far(n, lo, ((1200, .12, .14, .8, 1),), seed + 1, .83, only=lambda P: ~mix(P)); return s      # the falling strands stay strands: slim cards, tip down
# ---------------------------------------------------------------- d: cypress, a dark flame made of flames: upright tongues of foliage that stand 8 to 20 cm proud of a dark heart, gaps of shadow between them, one leading shoot that leans, and a few that try to follow it
FLAME = np.array([(.28, .30), (.8, .62), (2, .92), (4, 1.08), (6.5, 1.06), (9, .86), (11, .58), (12.6, .30), (13.4, .12), (14, .02)])
def _lob(seed, a, z): return 1 + .10 * noise(np.stack([np.cos(a) * 2.4, np.sin(a) * 2.4, z * .32], -1), seed) + .05 * noise(np.stack([np.cos(a) * 5.5, np.sin(a) * 5.5, z * .8], -1), seed + 1)
def heart(seed, a, z, k=.70): return np.interp(z, FLAME[:, 0], FLAME[:, 1]) * _lob(seed, a, z) * k
def tongues(seed, r):
    """The flames: heading, foot, length, half width, depth, sideways lean, how far the tip stands off. Laid in rows round the tree like tiles, no two alike; at the top the leading shoot and three that follow it."""
    out = []; z = .30; row = 0
    while z < 11.6:
        R = np.interp(z + .5, FLAME[:, 0], FLAME[:, 1]); w = .105 + .085 * min(R, 1); k = max(int(round(TAU * R * .92 / (2 * w * .92))), 3); a = (np.arange(k) + .5 * (row % 2) + r.uniform(-.22, .22, k)) * TAU / k; L = r.uniform(.85, 1.95, k) * (.62 + .38 * min(R, 1)); out.append(np.stack([a, z + r.uniform(-.28, .28, k), L, w * r.uniform(.72, 1.22, k), r.uniform(.75, 1.15, k), r.normal(0, .05, k), r.uniform(.00, .11, k) * (r.random(k) < .75) + .015], 1)); z += .62 + .12 * r.random(); row += 1
    return np.concatenate(out + [np.array([[.6, 12.25, 1.95, .085, 1, .07, .0], [2.4, 11.9, 1.45, .080, 1, -.05, .06], [4.3, 11.7, 1.60, .085, 1, .06, .05], [5.6, 12.1, 1.15, .070, 1, -.08, .09]])])
def on_tongues(T_, m, seed, r):
    """m places for sprays on the tongues: foot, direction, face, how deep in the shadow (0) or out in the light (1)."""
    share = T_[:, 2] * T_[:, 3]; i = r.choice(len(T_), m, True, share / share.sum()); a, z0, L, W, Dp, lean, off = T_[i].T; t = np.clip(r.beta(1.25, 1.15, m) * 1.0, 0, .985); w = W * (np.sin(np.pi * np.clip(t, 0, 1) ** .68) ** .8 * (1 - .18 * t) + .06); z = z0 + L * t; top = np.clip((z - 12) / 2, 0, 1); aa = a + lean * t / np.maximum(np.interp(z, FLAME[:, 0], FLAME[:, 1]), .3) * L; R = np.interp(z, FLAME[:, 0], FLAME[:, 1]) * _lob(seed, a, z0 + .5 * L); rad = R * (.70 + .24 * sst(t * 2.6)) - .5 * W * Dp * (1 - top) + off * t ** 3 + .06 * top * t; ph = np.radians(r.uniform(-104, 104, m)); dp = r.random(m) ** .45
    o = np.stack([np.cos(aa), np.sin(aa), 0 * aa], 1); tn = np.stack([-o[:, 1], o[:, 0], 0 * aa], 1); n = tn * np.sin(ph)[:, None] + o * np.cos(ph)[:, None]; P = o * rad[:, None] + (tn * np.sin(ph)[:, None] + o * (np.cos(ph) * Dp)[:, None]) * (w * dp)[:, None] + UP * (z - .10)[:, None]; tip = t[:, None] ** 2; Y = nrm(UP * (1 + .6 * tip) + n * (r.uniform(.10, .46, m)[:, None] * (1 - .75 * tip)) + tn * (lean * .8 + r.normal(0, .09, m))[:, None]); N = nrm(n + r.normal(0, .26, (m, 3))); light = np.clip(dp * (.55 + .45 * np.cos(ph)) * (.55 + .45 * t), 0, 1); return P, Y, N, light, W
material("trees_plume", kind="diel", color=(.024, .066, .016), rough=1.0, ior=1.04)
def flames(obj, mat, T_, seed, size, G, K, tint_):
    """The tongues as solid bodies, ragged, dark at the foot and in the clefts: what one sees of a cypress from afar."""
    t = np.linspace(0, .985, G)[None, :, None]; ph = np.radians(np.linspace(-96, 96, K))[None, None]; a, z0, L, W, Dp, lean, off = [x[:, None, None] for x in T_.T]; w = W * size * (np.sin(np.pi * t ** .68) ** .8 * (1 - .18 * t) + .05); z = z0 + L * t; top = np.clip((z - 12) / 2, 0, 1); q = np.interp(z, FLAME[:, 0], FLAME[:, 1]); aa = a + lean * t / np.maximum(q, .3) * L; rad = q * _lob(seed, a, z0 + .5 * L) * (.70 + .24 * sst(t * 2.6)) - .5 * W * Dp * (1 - top) + off * t ** 3 + .06 * top * t
    o = np.stack([np.cos(aa), np.sin(aa), 0 * aa], -1); tn = np.stack([-o[..., 1], o[..., 0], 0 * aa], -1); P = o * rad[..., None] + UP * (z - .06)[..., None]; q = P + 0 * ph[..., None]; w = w * (1 + .34 * noise(q.reshape(-1, 3) * 5 + ph.repeat(len(T_), 0).repeat(G, 1).reshape(-1, 1) * .9, seed + 3).reshape(q.shape[:3])); n = tn * np.sin(ph)[..., None] + o * np.cos(ph)[..., None]; V = P + (tn * np.sin(ph)[..., None] + o * (np.cos(ph) * Dp)[..., None]) * w[..., None]; m = len(T_); li = (.42 + .58 * np.maximum(np.cos(ph), 0)) * (.50 + .75 * t) * (1 + .25 * noise(V.reshape(-1, 3) * 6, seed + 4).reshape(V.shape[:3])); pieces(obj, mat, V.reshape(m, -1, 3), grid_tris(G, K), (n * .55 + o + UP * .25 * t[..., None]).reshape(m, -1, 3), (li[..., None] * np.asarray(tint_)).reshape(m, -1, 3), np.zeros((m, G * K, 2)))
def cypress(n, seed):
    r = np.random.default_rng(seed); s = Tree(seed); s.limb([[0, 0, 0], [.02, 0, 2], [0, .02, 5]], step=.2); s.finish(.17, .1); s.wood(n, bark_fibre, (1.5, 1.4, 1.4), 1.3, .35, roots=(5, .30), foot=.3)
    def body_(obj, mat, rows, k, f, C): z = np.linspace(.36, 13.2, rows); a = np.arange(k) / k * TAU; Z, A_ = np.meshgrid(z, a, indexing="ij"); q = heart(seed, A_, Z, f); q[0] *= .1; q[-1] *= .1; grid(obj, mat, np.stack([np.cos(A_) * q, np.sin(A_) * q, Z], -1), wv=True, flip=True, C=C)
    s.heart = body_; body_(n, "trees_shade", 60, 26, .66, None); T_ = tongues(seed, r); s.tongue = T_; flames(n, "trees_plume", T_, seed, .84, 8, 6, (1.40, 1.05, 1.45)); m = 14500; P, Y, N, li, W = on_tongues(T_, m, seed, r); s.sp = (P, Y, N, li); L = r.uniform(.19, .34, m) * np.clip(.62 + 2.0 * W, .5, 1.05); C = tint(r, m, (1.50, 1.75, 2.1), .16, .08) * (.40 + 1.05 * li)[:, None] * (1 + .18 * noise(P * 1.1, seed + 7))[:, None]; mixed(n, DARK, .22, SPRAY, P, Y, N, L, L * .36, C, r)
    lo = n + "_lo"; z = np.r_[.40, .401, .75, 1.3, np.linspace(2.2, 12.6, 8), 13.2]; a = np.arange(10) / 10 * TAU; Z, A_ = np.meshgrid(z, a, indexing="ij"); q = heart(seed, A_, Z, .74); q[0] *= .02; q[1] *= 1.15; q[-1] *= .1; grid(lo, "trees_plume", np.stack([np.cos(A_) * q, np.sin(A_) * q, Z], -1), wv=True, flip=True, C=(.60, .48, .60)); z = np.array([-.2, 0, .12, .45, .9]); skin(lo, "trees_bark", s.at(z) * [1, 1, 0] + UP * z[:, None], np.array([.25, .235, .19, .17, .15]), 7, None, MEAN[bark_fibre] / BARK * .9)      # it stands on a trunk, and its skirt ends .4 m above the ground
    flames(lo, "trees_plume", T_, seed, .92, 4, 3, np.array([1.55, 1.18, 1.6])); far(n, lo, ((1700, .075, .26, .7, 1),), seed, .78); md = n + "_md"; body_(md, "trees_plume", 40, 18, .66, (.45, .45, .45)); s.mid(md); flames(md, "trees_plume", T_, seed, .86, 7, 5, np.array([1.55, 1.18, 1.6]) * GAIN["d"]); middle(n, md, 9000, SPRAY, seed, GAIN["d"], .74, 2.6, top=2.6); s.heart = None; return s
def _spray():
    """A flat fan of green cords: a middle one and five to the sides, pale at the tips."""
    V, F, S = [], [], []
    for x, y, an, l, w in ((0, .10, .50, .56, .042), (0, .18, -.50, .54, .042), (0, .34, .44, .46, .038), (0, .44, -.44, .42, .038), (0, .60, .38, .30, .034)):
        i = len(V); d = np.array([np.sin(an), np.cos(an)]); w_ = np.array([d[1], -d[0]]) * w; b = np.array([x, y]); V += [[*(b - w_), 0], [*(b + w_), 0], [*(b + d * l), .04]]; F += [[i, i + 1, i + 2]]; S += [.55, .55, 1.5]
    i = len(V); V += [[0, 0, 0], [-.055, .38, .02], [.055, .38, .02], [0, 1, -.04]]; F += [[i, i + 1, i + 2], [i + 1, i + 3, i + 2]]; S += [.45, .85, .85, 1.55]
    return template(V, F, S)
SPRAY = _spray()
# ---------------------------------------------------------------- e: Japanese maple, several stems and flat tiers of leaves. e0 red, e1 gold.
def maple(n, seed, gold):
    s = Tree(seed); r = s.r; tr = s.limb([[0, 0, 0], [.03, .02, .35], [-.02, .03, .75]], step=.12); k = 5; a0 = r.uniform(0, TAU); tiers = []
    for i in range(k):
        a = a0 + i * TAU / k + r.normal(0, .22); d = np.array([np.cos(a), np.sin(a), 0]); w = np.array([-d[1], d[0], 0]); q = tr[-1 - [0, 1, 2, 0, 1][i]]; o = s.P[q]; h = [4.4, 2.9, 3.7, 2.5, 3.3][i]; l = [.7, 1.9, 1.3, 2.1, 1.7][i]; b = r.uniform(.12, .30) * r.choice([-1, 1]); s.limb([o, o + d * l * .24 + w * b + UP * h * .26, o + d * l * .50 - w * b * .8 + UP * h * .55, o + d * l * .78 + w * b * .4 + UP * h * .8, o + d * l + UP * h], q, .15)
    m = 26; f = (np.arange(m) + .5) / m; z = 1.75 + 3.95 * f; Rz = np.interp(z, [1.6, 2.6, 3.8, 5.0, 5.8], [2.3, 2.75, 2.45, 1.45, .3]); a = np.arange(m) * 2.39996 + r.normal(0, .25, m); T_ = np.stack([np.cos(a) * Rz, np.sin(a) * Rz, z + r.normal(0, .08, m)], 1); tr_ = np.interp(z, [1.6, 4, 5.8], [1.05, .95, .55]) * r.uniform(.85, 1.15, m); A = []
    for c, R in zip(T_, tr_): j = int(105 * R * R); b = r.uniform(0, TAU, j); u = np.sqrt(r.random(j)) * R; A.append(np.stack([c[0] + np.cos(b) * u, c[1] + np.sin(b) * u, c[2] - .28 * (u / R) ** 2 * R + r.normal(0, .035, j)], 1))
    s.grow(np.concatenate(A), 2.4, .24, .16, (0, 0, .0), .4, .13).finish(.155, .0034, 2, tr[-1]); c = (1.5, 1.9, 1.9); s.wood(n, bark_maple, c, 1.25, .3, roots=(6, .42), foot=.40)
    A, B, C = shoots(s, 5, 1540, r, 42, .02, .20, .38, .10, .25); ribbons(n, A, B, C, .0022, (2.4, 1.3, .9), near_eye(C, r, .2)); P, D, S, N, t = on_twigs(A, B, C, 9, r, .2, 2); m = len(P); Y = nrm(D * .55 + S * .85 + r.normal(0, .22, (m, 3)) - UP * .22); N = nrm(UP + .25 * N + r.normal(0, .26, (m, 3))); L = r.uniform(.078, .118, m); g = np.clip((P[:, 2] - 1.6) / 4.2 + .32 * noise(P / .9, seed) + r.normal(0, .12, m), 0, 1)[:, None]
    lo_, hi_ = ((np.array([1.30, 5.2, 1.5]), np.array([.80, .62, .8])) if not gold else (np.array([.72, 1.18, 1.0]), np.array([1.18, .78, .7]))); C = tint(r, m, (1.18, 1.13, .90) if gold else (1.28, .92, 1.08), .16, .06) * (lo_ * (1 - g) ** 1.4 + hi_ * (1 - (1 - g) ** 1.4)); mt = GOLD if gold else RED; e, v = near_eye(P, r, .045), near_eye(P, r, .40)
    for q, T1 in ((e, MAPLE7), (v & ~e, MAPLE8), (~v & ~e, MAPLE5)): O = P[q] + Y[q] * (L[q] * .35)[:, None]; mixed(n, mt, .5, T1, O, Y[q], N[q], L[q] * (1.05 if T1 is MAPLE7 else 1), L[q] * (1.05 if T1 is MAPLE7 else 1), C[q], r)
    lo = n + "_lo"; k = s.lo(lo, 330, tint=c, seg=.7); far(n, lo, ((400, .25, .27, 2, .75), (6000, .12, .13, .7, 1)), seed, 1.10 if seed == 8 else .97); s.mid(n + "_md", seg=.35, rmin=.005); middle(n, n + "_md", 10500, MAPLE5, seed, GAIN["e"], aspect=1.0); return s
# ---------------------------------------------------------------- f: date palm. The trunk is built from what old fronds left behind: stubs with a cut face, ribs, split ends, brown fibre between them, worn flat near the ground.
def r_uv(n): return np.random.default_rng(n).random((n, 2)) * 3      # every copy takes another piece of the scanned grain
def stamp(obj, mat, tpl, O, X, Y, Z, S, C):
    """Copies of a small closed body (points, normals, triangles, colour), each stretched by S along its own axes."""
    V, N, F, c = tpl; n = len(O); S = np.broadcast_to(np.asarray(S, float), (n, 3)); f = lambda A: X[:, None] * A[..., :1] + Y[:, None] * A[..., 1:2] + Z[:, None] * A[..., 2:]; P = O[:, None] + f(V[None] * S[:, None]); Q = nrm(f(N[None] / S[:, None])); add(obj, mat, P, Q, ((V[None, :, :2] * S[:, None, :2]) * [1, .35] + r_uv(n)[:, None]).reshape(-1, 2), (F[None] + (np.arange(n) * len(V))[:, None, None]).reshape(-1, 3), np.clip(np.asarray(C, float)[:, None] * c[None], 0, 2.5).reshape(-1, 3))
def body(P, c, cap=None, capc=None):
    """A closed tube through rings P (m, k, 3) with smooth sides; cap: the cut end, a face of its own with a darker heart."""
    m, k = P.shape[:2]; F = grid_tris(m, k, False, True); N = np.zeros((m * k, 3)); Q = P.reshape(-1, 3); f = np.cross(Q[F[:, 1]] - Q[F[:, 0]], Q[F[:, 2]] - Q[F[:, 0]]); [np.add.at(N, F[:, i], f) for i in range(3)]; o = Q - P.mean(1).repeat(k, 0); N = nrm(N * np.sign((N * o).sum())); V, C = [Q], [c.reshape(-1, 3)]
    if cap is not None: e = P[-1]; M = e.mean(0); inn = M + (e - M) * .55 + cap * .004; nn = nrm(cap); V += [e, inn, (M - cap * .006)[None]]; N = np.r_[N, np.tile(nn, (2 * k + 1, 1))]; C += [np.tile(capc[0], (k, 1)), np.tile(capc[1], (k, 1)), np.array([capc[2]])]; a = m * k; b = a + k; j = np.arange(k); j1 = (j + 1) % k; F = np.concatenate([F, np.stack([a + j, a + j1, b + j1], 1), np.stack([a + j, b + j1, b + j], 1), np.stack([b + j, b + j1, 0 * j + b + k], 1)])
    return np.concatenate(V), N, F, np.concatenate(C)
def stub(seed, k=10, m=4, worn=0.0, L=1.0):
    """One old leaf base: x across, y along the trunk (upwards), z out of it. Width at the root 1, length L."""
    r = np.random.default_rng(seed); t = np.linspace(0, 1, m) ** 1.1; a = np.arange(k) / k * TAU; R = []; c = []; tl, ro = r.uniform(-.26, .26), r.uniform(-.10, .10); wave = lambda lo, hi, n: sum(r.normal(0, 1) * np.sin(j * a + r.uniform(0, 6)) for j in r.integers(lo, hi, n)) / n ** .5
    jag = .075 * wave(1, 4, 3) + (.035 * wave(5, 12, 4) if k > 16 else .03 * r.normal(0, 1, k)); jag -= sum(r.uniform(.12, .34) * np.exp(-(((a - q + np.pi) % TAU - np.pi) / .16) ** 2) for q in r.uniform(.4, 2.7, 2 if k > 16 else 1)); rib = .012 * np.cos(9 * a + seed) + (.013 * wave(12, 15, 3) if k > 16 else 0); st = 1 + .20 * np.cos(9 * a + seed) + (.30 * wave(5, 15, 5) if k > 16 else .16 * r.normal(0, 1, k)); ca, sa = np.cos(a), np.sin(a)
    for q in t: w = .56 * (1 - .50 * q ** .8); h = .23 * (1 - .30 * q) * (1 - .55 * worn); x = w * np.sign(ca) * abs(ca) ** .8; z = h * np.where(sa > 0, abs(sa) ** .75 * (1 + .22 * np.cos(a - np.pi / 2) ** 8), -.55 * abs(sa)) - .10 * abs(ca) ** 2 * (1 - q); y = q * L + (tl * ca * .5 + jag) * q ** 2.5; R.append(np.stack([x + ro * q, y, z + rib * (sa > 0) * (1 + q) - .26 * (1 - q) ** 2 + (.30 - .16 * worn) * q ** 1.3 * L + r.normal(0, .004, k)], 1)); c.append(np.outer(np.where(sa > 0, st, .45).clip(.3, 1.8) * (.42 + .75 * q ** .8 - .25 * (q > .97)) * (1 + r.normal(0, .06, k)), [1, 1, 1]) * np.array([1 + .10 * q, 1, 1 - .10 * q]))
    R = np.array(R); return body(R, np.array(c), np.array([tl * .5, 1.0, .35]), ([1.75, 1.55, 1.25], [1.15, .98, .80], [.42, .33, .27]))
def ball(k=6, m=4):      # a small round body, long axis y, for fruit and drops
    u = np.linspace(0, np.pi, m + 1); a = np.arange(k) / k * TAU; V = [[0, -.5, 0]] + [[.5 * np.sin(q) * np.cos(b), -.5 * np.cos(q), .5 * np.sin(q) * np.sin(b)] for q in u[1:-1] for b in a] + [[0, .5, 0]]; V = np.array(V); F = []; n = len(V) - 1
    for i in range(k): j = (i + 1) % k; F += [[0, 1 + i, 1 + j], [n, n - k + j, n - k + i]]; F += [t for q in range(m - 2) for t in ([1 + q * k + i, 1 + (q + 1) * k + i, 1 + (q + 1) * k + j], [1 + q * k + i, 1 + (q + 1) * k + j, 1 + q * k + j])]
    return V, nrm(V), np.array(F), np.ones_like(V)
BALL, BEAD = ball(), ball(9, 7)
def _stump():
    """An old leaf base from afar, six triangles: a face that leans out of the trunk, its two sides, the cut on top."""
    V = np.array([[-.46, 0, .06], [.46, 0, .06], [.27, 1.05, .32], [-.27, 1.05, .32], [.27, 1.05, 0], [-.27, 1.05, 0]]); F = np.array([[0, 1, 2], [0, 2, 3], [3, 2, 4], [3, 4, 5], [1, 4, 2], [0, 3, 5]]); q = V[F]; n = nrm(np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0])); return q.reshape(-1, 3), np.repeat(n, 3, 0), np.arange(18).reshape(6, 3), np.repeat(np.array([1.0, 1.0, 1.35, 1.35, .75, .75]), 3)[:, None] * np.where(q.reshape(-1, 3)[:, 1:2] > .5, 1.12, .62) * np.ones(3)
STUMP = _stump()
def frond_axis(el, G=15, L=1.0):
    """The bent rib of a frond that leaves the crown at the angle el: (distance out, height)."""
    t = np.linspace(0, 1, G); e = el - np.radians(62 + 25 * np.cos(el)) * t ** 1.5; return np.r_[np.zeros((1, 2)), np.cumsum(np.stack([np.cos(e), np.sin(e)], 1)[1:] * L / (G - 1), 0)]
def leaflets(obj, q, sd, K, r, shade, fine=False, w=.036):
    """Two rows of leaflets on the ribs q (fronds, points, 3); sd: sideways. Slim, folded only a little, so light slides over them."""
    F_, G = q.shape[:2]; u = .13 + .86 * np.linspace(0, 1, K) ** .93; v = u * (G - 1); j = np.minimum(v.astype(int), G - 2); h = (v - j)[None, :, None]; P = q[:, j] * (1 - h) + q[:, j + 1] * h; T_ = nrm(q[:, j + 1] - q[:, j]); S_ = np.broadcast_to(sd[:, None], P.shape); nu = np.cross(T_, S_); nu = nu * np.sign((nu * np.cross(T_[:, :1], S_[:, :1])).sum(-1, keepdims=True)); nu = nu * np.where((nu[:, :1] @ UP)[..., None] < 0, -1, 1)
    for sg in (-1, 1):
        m = F_ * K; an = np.radians(64 - 38 * u ** 1.6)[None, :, None] + r.normal(0, .045, (F_, K, 1)); lift = np.tile([.12, .42], K)[:K][None, :, None] + r.normal(0, .06, (F_, K, 1)); Y = nrm(T_ * np.cos(an) + S_ * sg * np.sin(an) + nu * lift); l = (.52 * np.sin(np.pi * np.clip(u * .86 + .13, 0, 1)) ** .7 + .07)[None] * r.uniform(.88, 1.1, (F_, K)); N = nrm(nu - Y * (nu * Y).sum(-1, keepdims=True) + S_ * sg * -.15); C = tint(r, m, (.92, .98, .95), .12, .05).reshape(F_, K, 3) * shade[:, None, None]; a = lambda A: np.broadcast_to(A, (F_, K, 3)).reshape(-1, 3)
        if fine: shiny(obj, GREEN[0], FROND8, a(P), a(Y), a(N), l.ravel(), w, C.reshape(-1, 3))
        else: mixed(obj, GREEN, .30, FROND, a(P), a(Y), a(N), l.ravel(), w, C.reshape(-1, 3), r)
def dates(n, m, tpl, top, seed):
    r = np.random.default_rng(seed + 3)
    for i in range(6):      # ripe dates on orange stalks
        a = i * TAU / 6 + .4; o_ = np.array([np.cos(a), np.sin(a), 0]); b = curve([top - UP * .25 + o_ * .12, top + o_ * .55 + UP * .05, top + o_ * .95 - UP * .45], .15); tube(n, "leaf_gold", b, .014, 6, C=(1.6, 1.3, 1)); e = b[-1]; d = nrm(r.normal(0, 1, (m, 3)) * [.5, .5, .3] - UP); st = np.stack([e + 0 * d, e + d * .22, e + d * .42 - UP * .06], 1); strands(n, "leaf_gold", st, .004, .003, (1.5, 1.2, 1)); w = r.uniform(.25, 1, (m, 7)); X = (st[:, :1] * (1 - w)[..., None] + st[:, 2:] * w[..., None] + r.normal(0, .014, (m, 7, 3))).reshape(-1, 3); Y = nrm(-UP + r.normal(0, .3, X.shape)); x = perp(Y); stamp(n, "trees_date", tpl, X, x, Y, np.cross(x, Y), np.array([.025, .040, .025]) * r.uniform(.85, 1.15, (len(X), 1)), tint(r, len(X), (1, 1, 1), .25, .10))
def palm(n, seed):
    r = np.random.default_rng(seed); s = Tree(seed); H = 8.95; s.limb([[0, 0, 0], [.10, .03, 2.5], [.16, 0, 5.2], [.10, -.02, H]], step=.2); s.finish(.2, .2); s.rad[:] = np.interp(s.P[:, 2], [0, .10, .30, .8, 3, 7, H], [.262, .255, .240, .215, .19, .195, .17]); s.coarse = 2.0; s.wood(n, bark_fibre, (1.9, 1.8, 1.7), 1.0, .5, roots=None, foot=.16); s.coarse = 1.0; s.rootlets(n, 330, 3, 6)
    m = 720; z = .30 + (H - .38) * (np.arange(m) + .5) / m; a = np.arange(m) * 2.39996 + r.normal(0, .05, m); c = s.at(z); R = np.interp(z, s.P[:, 2], s.rad); o = np.stack([np.cos(a), np.sin(a), 0 * a], 1); old = 1 - sst((z - 1.3 + .3 * r.normal(0, 1, m)) / 2.2); top_ = sst((z - 7.2) / 1.2); ln = np.exp(r.normal(0, .30, m)) * np.where(r.random(m) < .14, .55, 1) * (1 - .22 * old + .55 * top_); X = np.stack([-o[:, 1], o[:, 0], 0 * a], 1); lean = .30 + .55 * top_ + r.normal(0, .07, m); Y = nrm(UP + o * lean[:, None] * (1 - .6 * old)[:, None] + X * r.normal(0, .15, (m, 1))); Z = nrm(np.cross(X, Y)); sg = np.sign((Z * o).sum(1, keepdims=True)); X = X * sg; Z = Z * sg; w = (.135 + .020 * old) * r.uniform(.85, 1.15, m); s.boots = (c + o * (R * (.90 + .05 * old))[:, None] - UP * .05, X, Y, Z, np.stack([w, w * ln, w * (1 - .45 * old)], 1), old, r.integers(0, 5, m)); C = tint(r, m, (1, 1, 1), .30, .07) * (1 - .30 * old)[:, None]; s.bootC = C
    for v in range(5): i = s.boots[6] == v; stamp(n, "trees_boot", stub(60 + v, 9), *[b[i] for b in s.boots[:4]], s.boots[4][i], C[i])
    m = 2600; z = r.uniform(.3, H, m); a = r.uniform(0, TAU, m); o = np.stack([np.cos(a), np.sin(a), 0 * a], 1); t_ = np.stack([-o[:, 1], o[:, 0], 0 * a], 1); A = s.at(z) + o * (np.interp(z, s.P[:, 2], s.rad) * 1.02)[:, None]; D = nrm(UP * r.uniform(-.4, 1, (m, 1)) + t_ * r.normal(0, .8, (m, 1)) + o * r.uniform(.1, .6, (m, 1))); l = r.uniform(.05, .16, (m, 1)) * (.6 + .6 * (z[:, None] > 6)); s.hair = (A, A + D * l * .5 + o * .012, A + D * l + o * .004 - UP * l * .25); ribbons(n, *s.hair, .0020, (1.9, 1.25, .75))      # brown fibre
    top = s.at(np.array([H]))[0] + UP * .10; F = 58; G = 15; i = np.arange(F); f = (i + .5) / F; a = i * 2.39996 + r.normal(0, .08, F); el = np.radians(86 - 118 * f ** 1.05 + r.normal(0, 5, F)); L = r.uniform(3.0, 3.5, F) * (1 - .22 * (1 - f) ** 3) * (1 - .12 * f); o = np.stack([np.cos(a), np.sin(a), 0 * a], 1); q = np.zeros((F, G, 3))
    for j in range(F): x = frond_axis(el[j], G, L[j]); q[j] = top + o[j] * .10 - UP * .34 * f[j] + o[j] * x[:, :1] + UP * x[:, 1:]
    s.fronds = (q, a, el, L, f, top); strands(n, "trees_leaf", q, .019, .003, (1.7, 1.25, 1.2), 5); sd = np.stack([-np.sin(a), np.cos(a), 0 * a], 1); leaflets(n, q, sd, 74, r, 1.05 - .42 * f)
    s.dates = partial(dates, top=top, seed=seed)
    s.dates(n, 10, BALL)
    md, lo = n + "_md", n + "_lo"; s.rootlets(md, 60, 3, 4); z = np.r_[-.2, 0, .3, np.linspace(.9, H, 16)]; skin(md, "trees_husk", s.at(z) * [1, 1, 0] + UP * z[:, None], np.interp(z, s.P[:, 2], s.rad) * 1.10, 12, None, np.repeat(np.linspace(.62, .92, len(z)) * (1 + .15 * r.normal(0, 1, len(z))), 12)[:, None] * [1, 1, 1]); i = r.random(len(s.boots[6])) < .55; stamp(md, "trees_husk", body(np.stack([np.array([[-.5, q, .02], [.5, q, .02], [.34, q + .1, .30], [-.34, q + .1, .30]]) * [1 - .4 * q, 1, 1] for q in (0, 1)]), np.ones((2, 4, 3)), np.array([0, 1, .3]), ([1.4, 1.3, 1.1],) * 3), *[b[i] for b in s.boots[:4]], s.boots[4][i] * 1.25, C[i] * .9); strands(md, "trees_leaf", q[:, ::2], .022, .005, (1.7, 1.25, 1.2), 3); leaflets(md, q, sd, 46, r, (1.0 - .42 * f) * .97, w=.054); s.dates(md, 9, ball(4, 2))
    z = np.linspace(0, H, 8); skin(lo, "trees_husk", s.at(z), np.interp(z, s.P[:, 2], s.rad) * 1.04, 7, None, (.60, .60, .60), foot=True); i = np.arange(1, 720, 3); stamp(lo, "trees_husk", STUMP, *[b[i] for b in s.boots[:4]], s.boots[4][i] * [2.0, 1.75, 1.5], C[i] * .9); K_ = 27; u_ = np.linspace(.10, .99, K_) * (G - 1); j = np.minimum(u_.astype(int), G - 2); h = (u_ - j)[None, :, None]; c = q[:, j] * (1 - h) + q[:, j + 1] * h; t_ = nrm(q[:, j + 1] - q[:, j]); w = (.52 * np.sin(np.pi * np.clip(np.linspace(.2, .97, K_), 0, 1)) ** .7 + .07)[None, :, None]; m = F * K_      # each frond: a rib, and 54 slim leaflets of one triangle
    strands(lo, "trees_leaf", q[:, [0, 4, 9, 14]], .026, .010, (1.6, 1.3, 1.1), 3)
    for g in (-1, 1): d = nrm(g * sd[:, None] * .85 + t_ * .60 - UP * .20 + r.normal(0, .07, (F, K_, 3))); d = d * w * r.uniform(.85, 1.12, (F, K_, 1)); V = np.stack([c - t_ * .055, c + t_ * .055, c + d], 2).reshape(m, 3, 3); nn = np.cross(V[:, 1] - V[:, 0], V[:, 2] - V[:, 0]); nn = nrm(nn * np.where(nn[:, 2:] < 0, -1, 1)); C_ = (tint(r, m, (.61, .62, .64), .14, .05) * np.repeat(1.05 - .42 * f, K_)[:, None])[:, None] * np.array([.80, .80, 1.15])[None, :, None]; k = r.random(m) < .30; [add(lo, GREEN[i], V[e], np.repeat(nn[e], 3, 0), np.zeros((3 * e.sum(), 2)), np.arange(3 * e.sum()), C_[e].reshape(-1, 3)) for i, e in ((0, ~k), (1, k))]
    a_ = np.repeat(np.arange(6) * TAU / 6 + .4, 16); o_ = np.stack([np.cos(a_), np.sin(a_), 0 * a_], 1); P = top + o_ * .95 - UP * .62 + r.normal(0, 1, (96, 3)) * [.11, .11, .13]; d = nrm(r.normal(0, .5, (96, 3)) - UP); x = perp(d); add(lo, "trees_date", np.stack([P - x * .05, P + x * .05, P + d * .13], 1), np.repeat(nrm(np.cross(x, d)), 3, 0), np.zeros((288, 2)), np.arange(288), (1.0, 1.0, 1.0))      # the dates
    return s
material("trees_husk", kind="diel", color=(.135, .098, .068), rough=.80, ior=1.4); material("trees_boot", kind="diel", color=tuple(float(v) for v in np.array([.150, .106, .072]) * 1.5 / _tx), rough=.92, ior=1.42); material("trees_date", kind="diel", color=(.26, .070, .022), rough=.30, ior=1.45)
FROND = template([[-.5, .04, .0], [.5, .04, .0], [-.40, .55, -.015], [.40, .55, -.015], [0, 1, -.085], [0, .30, -.012]], [[0, 1, 5], [0, 5, 2], [1, 3, 5], [2, 5, 3], [2, 3, 4]], [.75, .75, 1.0, 1.0, 1.15, .82]); _y = np.array([.0, .06, .28, .52, .76, 1.0]); _w = np.array([.22, .42, .50, .44, .27, .02]); FROND8 = template([[x * w, y, -.10 * y * y - (.014 if x == 0 else 0)] for y, w in zip(_y, _w) for x in (-1, 0, 1)], [t for i in range(5) for c in (0, 1) for t in ([3 * i + c, 3 * i + c + 1, 3 * i + c + 4], [3 * i + c, 3 * i + c + 4, 3 * i + c + 3])], np.repeat([.7, .8, .95, 1.02, 1.08, 1.15], 3)); DATE = template([[-.5, .4, 0], [.5, .4, 0], [0, .4, .5], [0, 0, 0], [0, 1, 0], [0, .4, -.5]], [[3, 1, 2], [3, 2, 0], [4, 2, 1], [4, 0, 2], [3, 5, 1], [3, 0, 5], [4, 1, 5], [4, 5, 0]])
# ---------------------------------------------------------------- g: clipped hedge
def hedge(n, seed):
    r = np.random.default_rng(seed); X, Y_, H = 1.5, .5, 1.0; n_ = 37500; f = np.array([3 * .9, 3 * .9, 1 * .9, 1 * .9, 3 * 1.]); w = r.choice(5, n_, p=f / f.sum()); u, v = r.uniform(-1, 1, n_), r.uniform(-1, 1, n_); z = .10 + (H - .10) * (v * .5 + .5); o = np.zeros((n_, 3)); P = np.zeros((n_, 3))
    for i, (a, s) in enumerate(((1, -1), (1, 1), (0, -1), (0, 1), (2, 1))): k = w == i; o[k, a] = s; P[k] = np.stack([u[k] * X, s * Y_ + 0 * u[k], z[k]] if a == 1 else [s * X + 0 * u[k], u[k] * Y_, z[k]] if a == 0 else [u[k] * X, v[k] * Y_, H + 0 * u[k]], 1)
    e = np.array([X, Y_, 0]); dp = r.random(n_) ** 1.5 * .10; P = P - o * (dp + .035 + .022 * noise(P * [3.2, 3.2, 3.2], seed))[:, None]; c = np.maximum(abs(P) - np.array([X, Y_, H]) + .09, 0) * [1, 1, 1]; P -= np.sign(P) * c * .35; Y = nrm(o * .75 + UP * .55 + r.normal(0, .55, (n_, 3))); N = nrm(o * .6 + UP * .5 + r.normal(0, .55, (n_, 3))); L = r.uniform(.030, .048, n_); C = tint(r, n_, (1.70, 1.60, 1.95), .20, .10) * (1.15 - 6.5 * dp)[:, None] * (1 + .18 * noise(P * 2.4, seed + 3))[:, None]; q = r.random(n_) < .055; shiny(n, WET, LEAF4, P[q], Y[q], N[q], L[q], L[q] * .56, C[q]); q = ~q; mixed(n, GREEN, .35, LEAF2, P[q], Y[q], N[q], L[q], L[q] * .58, C[q], r)
    SK["g0"] = (P, o); box(n, "trees_shade", [0, 0, .53], [1.35, .36, .37], bevel=.05); m = 260; x = r.uniform(-1.42, 1.42, m); y = r.uniform(-.40, .40, m); A = np.stack([x, y, 0 * x], 1); twigs(n, "bark", A, A + [0, 0, .12] + r.normal(0, .02, (m, 3)), A + [0, 0, .30] + r.normal(0, .07, (m, 3)), r.uniform(.004, .009, m), (1.2, 1.2, 1.2))
    m = 640; k = r.choice(n_, m); A = P[k]; D = nrm(o[k] + UP * .8 + r.normal(0, .25, (m, 3))); l = r.uniform(.05, .11, m); B = A + D * l[:, None]; twigs(n, "bark", A, (A + B) / 2, B, .0012, (1.5, 2.2, 1.0)); A_, D_, S, N_, t = on_twigs(A, (A + B) / 2, B, 6, r); j = len(A_); mixed(n, GREEN, .5, LEAF2, A_, nrm(D_ + S * .6 + r.normal(0, .15, (j, 3))), N_ + r.normal(0, .3, (j, 3)), r.uniform(.024, .036, j), .016, tint(r, j, (2.0, 1.75, 1.3), .15), r)
    lo = n + "_lo"; box(lo, DARK[0], [0, 0, .50], [1.42, .43, .43], C=(.45, .53, .4), bevel=.06); far(n, lo, ((4400, .062, .085, 1.2, 1),), seed, .91, .02); md = n + "_md"; box(md, DARK[0], [0, 0, .51], [1.40, .41, .42], C=(.35, .42, .32), bevel=.06); middle(n, md, 15000, LEAF2, seed, GAIN["g"], .80)
# ---------------------------------------------------------------- h: hanging garden for a balcony edge
def hanging(n, seed):
    r = np.random.default_rng(seed); w = .74
    def fall(M, lo, hi, G=16, out=.10):
        x = np.sort(r.uniform(-w, w, M)); L = lo + (hi - lo) * np.clip(.5 + .55 * noise(np.stack([x * 2.1, 0 * x, 0 * x], 1), seed + M) + r.normal(0, .16, M), 0, 1); y0 = r.uniform(.05, .22, M); t = np.linspace(0, 1, G)[None]; s = t * (L + y0 + .06)[:, None]; p = np.minimum(s / (y0 + .06)[:, None], 1); y = y0[:, None] - (y0 + r.uniform(.02, out, M))[:, None] * np.sin(p * np.pi / 2); z = .05 + .05 * np.sin(p * np.pi) - np.maximum(s - (y0 + .02)[:, None], 0); a = r.uniform(0, TAU, (M, 1)); k = np.maximum(-z, 0); return np.stack([x[:, None] + .030 * k * np.sin(s * 9 + a) + .10 * k * r.normal(0, 1, (M, 1)), y + .035 * k * np.cos(s * 8 + a) - .05 * k * (1 - k * .5), z], -1), L
    def along(q, L, step):
        M, G = q.shape[:2]; m = int(L.sum() / step); j = r.choice(M, m, True, L / L.sum()); u = r.random(m) * (G - 1.001); a = u.astype(int); f = (u - a)[:, None]; return q[j, a] * (1 - f) + q[j, a + 1] * f, nrm(q[j, a + 1] - q[j, a]), j
    u = np.linspace(-1, 1, 40); v = np.linspace(0, 1, 9); U, V = np.meshgrid(u, v, indexing="ij"); grid(n, "moss", np.stack([U * .75, .30 * V, (.045 + .02 * noise(np.stack([U * 6, V * 2, 0 * U], -1), 5)) * np.sin(np.pi * V) ** .5 * (1 - U ** 8)], -1), C=(1, 1, 1))
    q, L = fall(74, .35, 1.30); strands(n, "bark", q, .0022, .0009, (1.4, 1.5, 1.0)); P, T_, j = along(q, L, .0165); m = len(P); a = r.uniform(0, TAU, m); o = np.stack([np.cos(a), np.sin(a) * .8 - .45, 0 * a], 1); Y = nrm(o * .75 + T_ * .25 - UP * .45); N = nrm(o * .5 + UP * .55 - np.array([0, .35, 0]) + r.normal(0, .25, (m, 3))); L_ = r.uniform(.034, .062, m); C = tint(r, m, (1, 1, 1), .2, .1) * (1 + .3 * noise(P * 4, seed))[:, None]; O = P + Y * (L_ * .5)[:, None]; e = r.random(m) < .40; shiny(n, WET, IVY, O[e], Y[e], N[e], L_[e], L_[e], C[e]); e = ~e; mixed(n, GREEN, .6, IVY, O[e], Y[e], N[e], L_[e], L_[e], C[e], r)      # ivy
    q, L = fall(46, .20, .95, 14, .14); q[..., 1] -= .03; strands(n, "leaf", q, .0014, .0007, (2.0, 2.0, 2.2)); P, T_, j = along(q, L, .0062); m = len(P); a = r.uniform(0, TAU, m); o = np.stack([np.cos(a), np.sin(a) - .5, 0 * a], 1); mixed(n, ("trees_silver", "trees_silver_thru"), .3, LEAF2, P, nrm(o + r.normal(0, .3, (m, 3))), nrm(UP + o * .4), r.uniform(.013, .021, m), .018, tint(r, m, (1, 1, 1), .12, .04), r)      # silver threads
    m = 620; x = r.uniform(-w, w, m); A = np.stack([x, r.uniform(.03, .25, m), 0 * x], 1); a = r.uniform(0, TAU, m); D = nrm(np.stack([np.cos(a), np.sin(a) - .35, 1.1 + 0 * a], 1)); l = r.uniform(.12, .30, m) * (.75 + .4 * noise(np.c_[x * 2.6, 0 * x, 0 * x], seed)); B = A + D * (l * .55)[:, None]; E = A + D * l[:, None] - UP * (l * .28)[:, None]; twigs(n, "leaf", A, B, E, .0014, (1.4, 1.4, 1.2)); P, D_, S, N_, t = on_twigs(A, B, E, 22, r, .3, 2); k = len(P); L_ = (.050 * np.sin(np.pi * np.clip(t[:, 0] * .8 + .18, 0, 1)) + .006); mixed(n, GREEN, .5, LEAF2, P, nrm(D_ * .35 + S), N_ + r.normal(0, .12, (k, 3)), L_, .011, tint(r, k, (1.15, 1.25, 1.1), .1) * np.repeat(tint(r, m, (1, 1, 1), .22, .12), 22, 0), r)      # ferns
    m = 210; x = r.uniform(-w, w, m); O = np.stack([x, r.uniform(-.06, .20, m), .10 + .13 * r.random(m)], 1); D = nrm(np.stack([r.normal(0, .5, m), -.6 + r.normal(0, .4, m), .7 + 0 * x], 1)); O += D * .05; twigs(n, "leaf", O - D * .13 - UP * .05, O - D * .06, O, .0009, (1.6, 1.5, 1)); leaves(n, PETAL[0], FLOWER3, O, r.normal(0, 1, (m, 3)), D, .034, .034, (1.15, 1.5, 1.4)); leaves(n, "leaf_gold", PETAL2, O + D * .003, r.normal(0, 1, (m, 3)), D, .009, .009, (2.2, 2.2, 1), False)      # small white flowers
    far(n, n + "_lo", ((3200, .032, .056, 2.0, 1),), seed, 1.08, .012); middle(n, n + "_md", 15000, LEAF2, seed, 1.0, .95)
IVY = lobes([-105, -52, 0, 52, 105], [.50, .72, 1.0, .72, .50], None, .46, -.12)
# ---------------------------------------------------------------- light and what falls to the ground
from palette import kelvin
for _k, _c, _s in ((27, 2700, 17.0), (35, 3500, 15.5), (22, 2200, 17.0)):
    material(f"trees_heart{_k}", kind="emit", color=kelvin(_c), strength=_s * 17.0)
    for _x, _f in zip("abcd", (.60, .85, 1.12, 1.45)): material(f"trees_opal{_k}{_x}", kind="emit", color=kelvin(_c), strength=_s * _f * .23)
    material(f"trees_fork{_k}", kind="emit", color=kelvin(_c), strength=115.0)      # the hidden lamps of the far version, in the lanterns' own colour
    material(f"trees_opal{_k}e", kind="emit", color=kelvin(_c - 500), strength=_s * .075)
material("trees_globe", kind="pane", color=(.97, .94, .89), rough=.10, ior=1.5, thru=.62); material("trees_frost", kind="pane", color=(.93, .88, .81), rough=.6, ior=1.2, thru=.14); material("trees_opal_off", kind="diel", color=(.42, .39, .34), rough=.35, ior=1.5); material("trees_baffle", kind="diel", color=(.003, .003, .003), rough=.95, ior=1.3)
material("trees_spot", kind="emit", color=kelvin(3000), strength=46000.0); material("trees_spot_rim", kind="emit", color=kelvin(2900), strength=3000.0); material("trees_beam", kind="emit", color=kelvin(3000), strength=90000.0); material("trees_high", kind="emit", color=kelvin(3000), strength=260000.0); material("trees_white", kind="emit", color=kelvin(4300), strength=46000.0); material("trees_white_rim", kind="emit", color=kelvin(4100), strength=3000.0); material("trees_glow", kind="emit", color=kelvin(2700), strength=420.0); material("trees_earth", kind="diel", color=tuple(float(v) for v in np.array([.040, .031, .024]) * 1.5 / _tx), rough=1.0, ior=1.35); material("trees_crumb", kind="diel", color=(.050, .038, .028), rough=.95, ior=1.35); material("trees_sett", kind="diel", color=tuple(float(v) for v in np.array([.080, .080, .084]) / _tx), rough=.55, ior=1.5)
LAMP = {}; SK = {}; FORKS = 3
def _round():
    """A ball of 80 even faces: an icosahedron, every face cut in four."""
    g = (1 + 5 ** .5) / 2; V = nrm(np.array([[-1, g, 0], [1, g, 0], [-1, -g, 0], [1, -g, 0], [0, -1, g], [0, 1, g], [0, -1, -g], [0, 1, -g], [g, 0, -1], [g, 0, 1], [-g, 0, -1], [-g, 0, 1]])); F = np.array([[0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11], [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8], [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9], [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1]]); m = nrm(V[F] + V[np.roll(F, -1, 1)]); q = np.concatenate([np.stack([V[F[:, 0]], m[:, 0], m[:, 2]], 1), np.stack([V[F[:, 1]], m[:, 1], m[:, 0]], 1), np.stack([V[F[:, 2]], m[:, 2], m[:, 1]], 1), m]).reshape(-1, 3); _, i, j = np.unique(np.round(q, 6), axis=0, return_index=True, return_inverse=True); return q[i], j.reshape(-1, 3)
ROUND = _round()
DROP = lambda u: np.stack([.0555 * np.sin(u) ** .86, -.025 - .067 * np.cos(u)], -1)      # the outline of the glass, tip (0) to neck (pi)
def lantern(n, lamp):
    """One glass lantern, hung at (0, 0, 0): a clear drop, in it a frosted sleeve, in that a flame of 8 x 22 mm; six bronze ribs from the cap to a ring at the tip."""
    lathe(n, "trees_globe", DROP(np.linspace(.10, np.pi - .30, 34)), 60, crease=80); u = np.linspace(.02, np.pi - .55, 22); a = np.arange(40) / 40 * TAU; q = np.stack([.0275 * np.sin(u) ** .8, -.024 - .046 * np.cos(u)], 1); c = .14 + .86 * np.exp(-((u - 1.62) / .62) ** 2)      # the sleeve is clearest beside the flame, milky and dim above and below it
    grid(n, "trees_frost", np.stack([q[:, :1] * np.cos(a), q[:, :1] * np.sin(a), q[:, 1:] + 0 * a], -1), wv=True, flip=True, C=np.repeat(c[:, None, None], 40, 1) * np.array([1, .97, .92]))
    if lamp: u = np.linspace(0, np.pi, 9); lathe(n, lamp, np.stack([.0043 * np.sin(u) ** .8, -.022 - .0115 * np.cos(u) + .0025 * np.sin(u)], 1), 10, crease=80)
    else: lathe(n, "trees_opal_off", [(0, -.034), (.0040, -.030), (.0044, -.022), (.0036, -.012), (0, -.010)], 10, crease=80)
    tube(n, "bronze_dark", [[0, 0, .036], [0, 0, -.0085]], .0032, 8, caps=True); v = np.linspace(.16, np.pi - .16, 20)
    for j in range(6): a = j * TAU / 6; w = np.array([np.cos(a), np.sin(a), 0]); q = DROP(v); tube(n, "bronze_dark", w * (q[:, :1] + .0011) + UP * q[:, 1:], .00155, 5, up=np.cross(w, UP))
    for v_, t in ((.16, .0022), (np.pi - .50, .0018)): q = DROP(np.array(v_)); a = np.arange(24) / 24 * TAU; tube(n, "bronze_dark", np.stack([np.cos(a) * (q[0] + .0010), np.sin(a) * (q[0] + .0010), 0 * a + q[1]], 1), t, 6, closed=True)
    lathe(n, "bronze_dark", [(0, -.112), (.0030, -.110), (.0048, -.1055), (.0030, -.1015), (.0058, -.0985), (.0150, -.0925), (.0158, -.0895), (0, -.0895)], 16); lathe(n, "bronze_dark", [(0, .0335), (.0375, .0325), (.0390, .0345), (.0385, .0380), (.0350, .0465), (.0225, .0540), (.0165, .0600), (.0150, .0700), (.0165, .0715), (.0165, .0745), (.0120, .0790), (.0060, .0815), (0, .0820)], 24); a = np.arange(16) / 16 * TAU; tube(n, "bronze_dark", np.stack([.0075 * np.cos(a), 0 * a, .0875 + .0075 * np.sin(a)], 1), .0014, 5, closed=True, up=np.array([0, 1., 0]))
def lanterns(n, tree, glass, count, seed, zmin):
    """Glass drops on cables under the thin branches, hung in loose groups of two to five at different heights, no two groups alike, dark crown between them; four brightnesses, one in ten switched off. One light each. Also makes <n>_md (all of them as plain drops with cap and cable) and <n>_lo (about a quarter of the lit ones as round balls, 1.4 to 1.65 times as wide, and FORKS lamps hidden in the forks; together about as bright)."""
    r = np.random.default_rng(seed); c = np.flatnonzero((tree.rad < .034) & (tree.rad > .005) & (tree.P[:, 2] > zmin)); P = tree.P[c]; R_ = tree.rad[c]; d = np.full(len(P), 1e9); leaf = cKDTree(np.concatenate([x[1] for x in REC[n[:-6]]])); O, H, Q, B = [], [], [], []; j = int(np.argmin(P[:, 2])); tries = 0
    while len(O) < count and tries < 400:
        tries += 1; g = int(r.choice([2, 3, 3, 4, 5])); near = np.flatnonzero(np.linalg.norm(P - P[j], axis=1) < .85); near = np.r_[j, r.permutation(near)]; made = 0
        for i in near:
            if made >= g or len(O) >= count: break
            h = r.uniform(.16, .50, 9) + .16 * made * r.uniform(.5, 1.3); room = leaf.query(P[i] - UP * h[:, None])[0]; h = h[np.argmax(room)]; o = P[i] - UP * h
            if o[2] < zmin - .75 or (room.max() < .105 and tries < 250) or (O and np.min(np.linalg.norm(np.array(O) - o, axis=1)) < .24): continue
            O.append(o); H.append(h); Q.append(P[i]); B.append(c[i]); made += 1
        d = np.minimum(d, np.linalg.norm((P - P[j]) * [1, 1, 1.2], axis=1)); j = int(np.argmax(d * r.uniform(.45, 1, len(d))))
    O, H, Q, B = np.array(O), np.array(H), np.array(Q), np.array(B); m = len(O); lv = r.permutation(np.arange(m) % 10); lv = np.where(lv == 9, 9, np.array([0, 0, 1, 1, 1, 2, 2, 2, 3, 9])[lv]); size = r.choice([.92, 1.08, 1.30], m); on = lv < 9; LAMP[n] = O[on]; LAMP[n + "_all"] = O; k_ = glass[-2:]
    for l in np.unique(lv): i = lv == l; put(n, f"trees.lantern{k_}" if l < 9 else "trees.lantern_off", place(O[i], r.uniform(0, 360, i.sum()), size[i], r.normal(0, 1.6, i.sum())), mood([.60, .85, 1.12, 1.45][l]) if l < 9 else None)
    br = tree.rad[B] * 1.02 + .003; ax = tree.d[B]
    for i in range(m):
        o, q, h, md = O[i], size[i], H[i], n + "_md"; e = Q[i] - UP * br[i]; tube(n + "_cable", "black", [o + UP * .094 * q, o + UP * (h * .5) + [.003, 0, 0], e], .0025, 5); x = nrm(np.cross(ax[i], UP) + 1e-6); y = np.cross(x, nrm(ax[i])); a = np.arange(14) / 14 * TAU
        for g in (-.0035, .0035): tube(n + "_cable", "black", Q[i] + nrm(ax[i]) * g + (x * np.cos(a)[:, None] + y * np.sin(a)[:, None]) * br[i], .0024, 4, closed=True, up=nrm(ax[i]))      # tied round the branch, twice
        g = DROP(np.linspace(0, np.pi - .30, 9)) * q; [lathe(md, (glass + ("abcd"[lv[i]] if w_ else "e")) if on[i] else "trees_opal_off", g_, 12, T(*o), 80) for g_, w_ in ((g[:3], 0), (g[2:7], 1), (g[6:], 0))]; [tube(md, "bronze_dark", np.stack([g[1:, 0] * 1.03 * np.cos(b_), g[1:, 0] * 1.03 * np.sin(b_), g[1:, 1]], 1) + o, .0026 * q, 3) for b_ in np.arange(5) / 5 * TAU + i]; lathe(md, "bronze_dark", np.array([(.040, .030), (.036, .046), (.015, .060), (.012, .080), (0, .082)]) * q, 8, T(*o)); lathe(md, "bronze_dark", np.array([(0, -.112), (.014, -.0905)]) * q, 6, T(*o)); tube(md, "black", [o + UP * .08 * q, e], .0045, 3)
    put(n, n + "_cable"); k = max(m // 5, 1); A, z = O[on], size[on]; e = [int(np.argmin(A[:, 2]))]; d = np.linalg.norm(A - A[e[0]], axis=1); lo = n + "_lo"
    while len(e) < k: j = int(np.argmax(d)); e.append(j); d = np.minimum(d, np.linalg.norm(A - A[j], axis=1))
    for i in e: q = 1.52 * (z[i] / 1.1) ** .5; o = A[i]; add(lo, glass + "d", o + ROUND[0] * [.055 * q, .055 * q, .064 * q] - UP * .025 * q, ROUND[0], np.zeros((len(ROUND[0]), 2)), ROUND[1]); lathe(lo, "bronze_dark", np.array([(.045, .030), (0, .075)]) * q, 6, T(*o))
    c = np.flatnonzero((tree.rad > .045) & (tree.rad < .12) & (tree.P[:, 2] > zmin + .4)); P = tree.P[c] + UP * (tree.rad[c] + .05)[:, None]; h = np.quantile(P[:, 2], .35); e = [int(np.argmin(np.linalg.norm(P - [P[:, 0].mean(), P[:, 1].mean(), h], axis=1)))]; d = np.linalg.norm(P - P[e[0]], axis=1)
    for _ in range(FORKS - 1): j = int(np.argmax(np.minimum(d, 2.2) - .5 * abs(P[:, 2] - h - .8))); e.append(j); d = np.minimum(d, np.linalg.norm(P - P[j], axis=1))
    for j in e: a = np.arange(8) / 8 * TAU; g = np.stack([np.cos(a), np.sin(a), 0 * a], 1); lathe(lo, "bronze_dark", [(0, -.05), (.062, .022)], 8, T(*P[j])); add(lo, f"trees_fork{k_}", np.r_[P[j][None], P[j] + g * .050], np.tile(UP, (9, 1)), np.zeros((9, 2)), np.stack([0 * a, 1 + np.arange(8), 1 + (np.arange(8) + 1) % 8], 1).astype(int))      # a lamp in a dark cup, face up in a fork: nobody sees it from the street, but the leaves above it catch its light
def fallen(n, mats, tpl, m, R, size, col, seed, flat=.16):
    """What lies on the ground under the crown, thinning out beyond it."""
    r = np.random.default_rng(seed); a = r.uniform(0, TAU, 3 * m); q = R * r.random(3 * m) ** .6 * np.exp(r.normal(0, .18, 3 * m)); P = np.stack([np.cos(a) * q, np.sin(a) * q, 0 * a], 1); P = P[noise(P * 1.3, seed) + r.normal(0, .3, 3 * m) > -.05][:m]; m = len(P); P[:, 2] = r.uniform(.001, .004, m) + size * .15; a = r.uniform(0, TAU, m); leaves(n, mats[0], tpl, P, np.stack([np.cos(a), np.sin(a), 0 * a], 1), -UP + r.normal(0, flat, (m, 3)) * [1, 1, 0], size * r.uniform(.8, 1.15, m), size * r.uniform(.8, 1.15, m), tint(r, m, col, .2, .08), False)
def sett(seed=3, k=56, m=32):
    """A granite sett split by hand: a worn top, one or two corners knocked off, rough faces, and the grain of the stone in it: grey, black and a little white, each grain as large as a cell."""
    r = np.random.default_rng(seed); V, _, F, c = ball(k, m); V = V / (abs(V / .5) ** 9).sum(1, keepdims=True) ** (1 / 9); u = V * [5, 5, 4]
    for _ in range(9): d = nrm(r.normal(0, 1, 3) * [1, 1, .55]); h = (abs(d) * .5).sum() * r.uniform(.80, .97) - .02; t = V @ d - h; V = V - np.outer(np.maximum(t, 0), d)      # chips
    dn = nrm(np.sign(V) * abs(V) ** 5); V = V + dn * (.022 * fnoise(u, seed) + .016 * fnoise(u * 2.7, seed + 1) + .013 * fnoise(u * 6.5, seed + 2) + .008 * r.normal(0, 1, len(V)))[:, None] * np.where(V[:, 2:] > .42, .55, 1); f = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]); N = np.zeros_like(V); [np.add.at(N, F[:, i], f) for i in range(3)]; N = nrm(N); N = N * np.sign((N * V).sum()); g = r.random((len(V), 1)); return V, N, F, c * np.where(g < .22, .30, np.where(g > .86, 1.85, 1.0)) * (1 + .30 * fnoise(u * 3, seed + 5))[:, None]
def outline(half, p):
    """A rounded outline (p = 2 an ellipse, 9 nearly a rectangle): its length, a function that walks round it (0 to 1), and a measure that is 1 on it."""
    b = np.linspace(0, TAU, 2001); E = np.stack([half[0] * np.sign(np.cos(b)) * abs(np.cos(b)) ** (2 / p), half[1] * np.sign(np.sin(b)) * abs(np.sin(b)) ** (2 / p)], 1); l = np.r_[0, np.cumsum(np.linalg.norm(np.diff(E, axis=0), axis=1))]; return l, lambda t: np.stack([np.interp(t % 1 * l[-1], l, E[:, i]) for i in (0, 1)], -1), lambda X: ((abs(X[..., :2]) / half) ** p).sum(-1) ** (1 / p)
def ring(n, seed, half=(1.16, 1.16), p=2):
    """The kerb of a tree's bed, an assembly: granite setts of six kinds, laid by hand, earth and a little moss in the joints."""
    r = np.random.default_rng(seed); l, around, _ = outline(half, p)
    k = int(round(l[-1] * 1.10 / .172)); t = (np.arange(k) + r.uniform(-.06, .06, k)) / k; X = around(t); T_ = nrm(np.c_[around(t + .004) - around(t - .004), 0 * t]); o = np.stack([T_[:, 1], -T_[:, 0], 0 * t], 1); T_ = turn(T_, np.tile(UP, (k, 1)), r.normal(0, .035, k)); Y = np.cross(UP[None], T_); S = np.stack([l[-1] * 1.085 / k * r.uniform(.91, .975, k), r.uniform(.128, .146, k), .17 * np.ones(k)], 1); up = nrm(UP + r.normal(0, .03, (k, 3))); Y = nrm(np.cross(up, T_)); O = np.c_[X, 0 * t] + o * .076 + UP * (-.050 + r.normal(0, .004, k))[:, None]; C = tint(r, k, (1, 1, 1), .22, .05); v = r.permutation(np.arange(k) % 6)
    j_ = n + "_joints"; put(n, j_); X_ = nrm(np.cross(Y, up)); sg = r.choice([-1., 1.], k)[:, None]; [put(n, f"trees.sett{j}", np.stack([(X_ * sg * S[:, :1])[v == j], (Y * sg * S[:, 1:2])[v == j], (up * S[:, 2:])[v == j], O[v == j]], -1)) for j in range(6)]; n = j_
    m = int(l[-1] * 1.12 / .03); t = np.arange(m) / m; E = around(t); T_ = nrm(np.c_[around(t + .004) - around(t - .004), 0 * t]); o = np.stack([T_[:, 1], -T_[:, 0], 0 * t], 1); w = np.array([.012, .030, .076, .122, .140]); z = np.array([-.10, .004, .009, .004, -.10]); P = np.c_[E, 0 * t][:, None] + o[:, None] * w[None, :, None] + UP * z[None, :, None]; P[:, 1:4, 2] += .004 * fnoise(P[:, 1:4] * 40, seed); grid(n, "trees_crumb", P, wu=True, C=(1.35, 1.35, 1.35), flip=True)
    m = int(l[-1] * 190); i = r.integers(0, k, m); a = (i + .5 + r.normal(0, .045, m)) / k; e = np.c_[around(a), 0 * a]; T_ = nrm(np.c_[around(a + .004) - around(a - .004), 0 * a]); o = np.stack([T_[:, 1], -T_[:, 0], 0 * a], 1); g = fnoise(np.stack([i * .37, 0 * a, 0 * a], 1), seed + 9) + .25 > 0; X = (e + o * r.uniform(.012, .14, m)[:, None] + UP * r.uniform(.002, .016, m)[:, None])[g]; m = len(X); mixed(n, GREEN, .4, NEEDLE, X, nrm(UP + r.normal(0, .55, (m, 3))), r.normal(0, 1, (m, 3)), r.uniform(.008, .016, m), .0032, tint(r, m, (1.9, 1.7, .9), .28, .1), r)
def moss(n, seed, R=.045, shoots_=420):
    """A cushion of moss: a low dome that nobody sees, on it hundreds of upright shoots 8 to 15 mm long, dark at the foot, fresh at the tip."""
    r = np.random.default_rng(seed); H = .30 * R; q = lambda x, y: H * np.sqrt(np.maximum(1 - (x * x + y * y) / (R * R * 1.1), 0)) * (1 + .22 * fnoise(np.stack([x * 60, y * 60, 0 * x], -1), seed)); a = np.arange(16) / 16 * TAU; f = np.linspace(0, 1.02, 6); x, y = np.cos(a)[:, None] * f * R, np.sin(a)[:, None] * f * R; P = np.stack([x, y, q(x, y) - .004 - .02 * (f > 1)], -1); grid(n, "trees_moss", P, wu=True, C=(.42, .42, .38)); k = np.arange(shoots_) + .5; a = k * 2.39996; f = np.sqrt(k / shoots_) * R * 1.0; x, y = np.cos(a) * f + r.normal(0, .0012, shoots_), np.sin(a) * f + r.normal(0, .0012, shoots_)
    O = np.stack([x, y, q(x, y) - .005], 1); D = nrm(np.stack([x, y, 0 * x], 1) / R * .85 + UP + r.normal(0, .20, (shoots_, 3))); L = r.uniform(.009, .0165, shoots_); C = tint(r, shoots_, (2.0, 1.75, .95), .22, .10) * (1 + .30 * fnoise(O * 70, seed + 1))[:, None]; e = r.normal(0, 1, (shoots_, 3)); mixed(n, GREEN, .45, SHOOT, O, D, e, L, .0046, C, r)
def crumbs(n, seed, R=.085, m=150):
    """A handful of loose earth: crumbs of 1.5 to 7 mm."""
    r = np.random.default_rng(seed); a = r.uniform(0, TAU, m); f = np.sqrt(r.random(m)) * R; w = np.exp(r.normal(-5.75, .42, m)).clip(.0012, .0075); X = np.stack([np.cos(a) * f, np.sin(a) * f, w * .25 + r.uniform(0, .0015, m)], 1); V, N, F, c = ball(5, 3); b = r.uniform(0, TAU, m)
    for j in range(3): i = np.arange(m) % 3 == j; x = np.stack([np.cos(b), np.sin(b), 0 * b], 1)[i]; stamp(n, "trees_crumb", (V * (1 + .25 * r.normal(0, 1, (len(V), 1))), N, F, c), X[i], x, np.cross(UP, x), np.tile(UP, (i.sum(), 1)), np.stack([w * 1.3, w, w * .9], 1)[i], tint(r, int(i.sum()), (.80, .76, .72), .40, .06))
SHOOT = template([[-.12, 0, 0], [.12, 0, 0], [0, 1, 0], [-.10, .35, 0], [-.62, .78, .10], [-.06, .58, 0], [.10, .45, 0], [.62, .88, -.10], [.06, .68, 0]], [[0, 1, 2], [3, 4, 5], [6, 7, 8]], [.18, .18, 1.5, .55, 1.25, .75, .6, 1.3, .8])      # stem and two leaflets
def bed(n, seed, litter=None, half=(1.16, 1.16), p=2, near=False):
    """The earth a tree stands in: a low mound of dark crumbs with moss in cushions, short grass, clumps of lily turf, pebbles, bark, needles, and what fell from the tree. half and p: half sizes and squareness of its outline. near: an assembly for a camera within 6 m, the cushions placed as copies of eight, 1,500 crumbs."""
    out = n; n = n + "_soil" if near else n; near and put(out, n); r = np.random.default_rng(seed); l, around, Q = outline(half, p)
    mossy = lambda X: 1.1 * fnoise(X * [3.1, 3.1, 0], seed + 4) + .5 * fnoise(X * [11, 11, 0], seed + 5) + .22 * fnoise(X * [27, 27, 0], seed + 14) + .28
    def h(P): X = np.concatenate([P[..., :2], 0 * P[..., :1]], -1).reshape(-1, 3); q = Q(X); g = sst(mossy(X) * 1.6) * np.clip((q - .28) / .2, 0, 1); return q.reshape(P.shape[:-1]), (.036 * (1 - q ** 3) - .30 * np.maximum(q - 1.03, 0) + .014 * fnoise(X * 5, seed + 1) + .008 * fnoise(X * 17, seed + 2) + .005 * fnoise(X * 47, seed + 3) + (.0035 * fnoise(X * 100, seed + 13) if near else 0) + g * .006).reshape(P.shape[:-1])
    m = int(l[-1] / (.026 if near else .062)); G = 86 if near else 34; t = np.linspace(.004, 1.22, G); B = around(np.arange(m) / m); P = np.concatenate([B[None] * t[:, None, None], np.zeros((G, m, 1))], -1); q, z = h(P); P[..., 2] = z + (r.normal(0, .0022, z.shape) if near else 0); X = P.reshape(-1, 3); C = np.array([.72, .70, .68]) * (1 + .55 * fnoise(X * 30, seed + 6) + .35 * fnoise(X * 78, seed + 16))[:, None]; C = C * (1 - .35 * sst(mossy(X) * 2)[:, None] * np.array([1, .55, 1])); grid(n, "trees_earth", P, P[..., :2], wv=True, C=C.clip(.05, 2.5).reshape(*P.shape))
    def on(m, k=0, lim=.97, soft=.2): X = np.c_[around(r.random(4 * m)) * np.sqrt(r.random(4 * m))[:, None], np.zeros(4 * m)]; q, z = h(X); w = mossy(X) + r.normal(0, soft, 4 * m); X[:, 2] = z; return X[(q < lim) & (w * k >= 0)][:m]
    X = on(3600 if near else 1500, 1, .95, .07); X = X[Q(X) > .20]; sc = np.exp(r.normal(-.10, .26, len(X))).clip(.55, 1.35); gap = .046 if near else .062; T_ = cKDTree(X[:, :2]); keep = np.ones(len(X), bool)
    for i, w in enumerate(T_.query_ball_point(X[:, :2], gap * 1.1)):      # one after the other: whoever stands first keeps the others away
        if keep[i]: w = np.array(w); w = w[w > i]; w = w[np.linalg.norm(X[w, :2] - X[i, :2], axis=1) < gap * (sc[i] + sc[w]) / 2]; keep[w] = False
    X, sc = X[keep], sc[keep]; e = .02; nx = np.stack([-(h(X + [e, 0, 0])[1] - h(X - [e, 0, 0])[1]) / (2 * e), -(h(X + [0, e, 0])[1] - h(X - [0, e, 0])[1]) / (2 * e), np.ones(len(X))], 1); nx = nrm(nx * [.8, .8, 1]); a = r.uniform(0, TAU, len(X)); x = nrm(np.cross(np.stack([np.cos(a), np.sin(a), 0 * a], 1), nx)); y = np.cross(nx, x)
    if near: v = r.integers(0, 8, len(X)); [put(out, f"trees.moss{j}", frames(X[v == j] - UP * .003, x[v == j], y[v == j], nx[v == j], sc[v == j])) for j in range(8) if (v == j).any()]
    else:
        dome = ball(6, 4); stamp(n, "trees_moss", dome, X - UP * .004, x, nx, np.cross(x, nx), np.stack([.088 * sc, .030 * sc, .088 * sc], 1), tint(r, len(X), (.62, .62, .5), .2, .06)); K = 62; k = np.arange(K) + .5; a = k * 2.39996 + r.uniform(0, TAU, (len(X), 1)); f = np.sqrt(k / K) * .046; R_ = f[None] * sc[:, None]; O = X[:, None] + (x[:, None] * np.cos(a)[..., None] + y[:, None] * np.sin(a)[..., None]) * R_[..., None] + nx[:, None] * (.0145 * np.sqrt(np.maximum(1 - (f / .0475) ** 2, 0))[None] * sc[:, None] - .006)[..., None]; D = nrm(nx[:, None] + (O - X[:, None]) / .05 * .8 + r.normal(0, .22, O.shape)); m = O.shape[0] * K; mixed(n, GREEN, .45, NEEDLE, O.reshape(-1, 3), D.reshape(-1, 3), r.normal(0, 1, (m, 3)), r.uniform(.010, .018, m), .0062, tint(r, m, (2.0, 1.8, 1.0), .28, .12), r)
    X = on(520, 1); m = len(X); D = nrm(UP + r.normal(0, .5, (m, 3))); mixed(n, GREEN, .4, NEEDLE, X - UP * .004, D, r.normal(0, 1, (m, 3)), r.uniform(.04, .10, m), .0036, tint(r, m, (1.5, 1.4, .9), .2, .1), r)
    X = on(400); X = X[Q(X) > .52][:13]; m = len(X); k = 40 if near else 34; j = np.repeat(np.arange(m), k); a = r.uniform(0, TAU, len(j)); d = np.stack([np.cos(a), np.sin(a), 0 * a], 1); th = r.uniform(.15, 1.10, len(j)); w = r.uniform(.12, .23, len(j)); O = X[j] + d * r.uniform(0, .022, (len(j), 1)) - UP * .01; C = tint(r, len(j), (.85, .95, 1.0), .18, .08); G = 7 if near else 4; t = np.linspace(0, 1, G); bend = th[:, None] + (1.25 + .5 * r.random((len(j), 1))) * t[None] ** 1.7; dl = np.stack([np.sin(bend), np.cos(bend)], -1) * (w[:, None] / (G - 1))[..., None]; q = np.cumsum(np.concatenate([np.zeros((len(j), 1, 2)), (dl[:, 1:] + dl[:, :-1]) / 2], 1), 1); M_ = O[:, None] + d[:, None] * q[..., :1] + UP * q[..., 1:]; sd = np.cross(d, UP)[:, None] * (.0032 * np.sqrt(np.sin(np.pi * np.clip(.12 + .88 * t, 0, .985))) + .0002)[None, :, None]; nn = nrm(np.cross(np.gradient(M_, axis=1), sd)); nn = nn * np.where(nn[..., 2:] < 0, -1, 1); P = np.stack([M_ - sd, M_ - nn * .0009, M_ + sd], 2); Nn = np.stack([nn + nrm(sd) * -.35, nn, nn + nrm(sd) * .35], 2); pieces(n, GREEN[0], P.reshape(len(j), -1, 3), grid_tris(G, 3), nrm(Nn).reshape(len(j), -1, 3), (C[:, None, None] * (.5 + .85 * t)[None, :, None, None] * np.array([1, 1.22, 1])[None, None, :, None] * np.ones(P.shape)).reshape(len(j), -1, 3), np.zeros((len(j), 3 * G, 2)))      # lily turf
    m = 520 if near else 420; X = on(m, -1, .98, .35); m = len(X); w = np.exp(r.normal(-5.35, .42, m)).clip(.002, .011) * (1 if near else 1.35); a = r.uniform(0, TAU, m); x = np.stack([np.cos(a), np.sin(a), 0 * a], 1); y = np.stack([-np.sin(a), np.cos(a), 0 * a], 1); V, N, F, c = ball(5, 4); V = V * (1 + .22 * r.normal(0, 1, (len(V), 1))); stamp(n, "trees_crumb", (V, N, F, c), X + UP * (w * .22)[:, None], x, y, np.tile(UP, (m, 1)), np.stack([w * 1.25, w, w * .85], 1), tint(r, m, (.92, .88, .84), .38, .06))      # crumbs of earth
    X = on(60, -1); m = len(X); w = np.exp(r.normal(-4.35, .40, m)); a = r.uniform(0, TAU, m); x = np.stack([np.cos(a), np.sin(a), 0 * a], 1); y = np.stack([-np.sin(a), np.cos(a), 0 * a], 1); stamp(n, "trees_sett", BEAD7, X + UP * (w * .15)[:, None], x, y, np.tile(UP, (m, 1)), np.stack([w * 1.3, w, w * .7], 1), tint(r, m, (1.3, 1.25, 1.15), .35, .08))
    if near: X = on(230, -1, .96, .10); m = len(X); a = r.uniform(0, 360, m); v = r.integers(0, 4, m); [put(out, f"trees.crumbs{j}", place(X[v == j] + UP * .001, a[v == j], r.uniform(.8, 1.15, (v == j).sum()))) for j in range(4) if (v == j).any()]
    m = 330 if near else 90; X = on(m, 0, .96); m = len(X); K = 7; t = (np.arange(K) + r.uniform(-.3, .3, (m, K))) / K * TAU; w = np.exp(r.normal(-4.75, .38, m)).clip(.004, .022)[:, None] * r.uniform(.6, 1.1, (m, K)); nx = nrm(UP + r.normal(0, .20, (m, 3))); a = r.uniform(0, TAU, m); x = nrm(np.cross(np.stack([np.cos(a), np.sin(a), 0 * a], 1), nx)); y = np.cross(nx, x); E = x[:, None] * (w * np.cos(t) * 1.6)[..., None] + y[:, None] * (w * np.sin(t) * .72)[..., None]; O = X[:, None] + nx[:, None] * .0045; th = nx[:, None] * r.uniform(.0012, .0030, (m, 1, 1)); V = np.concatenate([O + th, O + E + th, O + E + th, O + E - th], 1); j = np.arange(K); l_ = (j + 1) % K; F = np.concatenate([fan(K, 1), np.stack([1 + K + j, 1 + 2 * K + j, 1 + 2 * K + l_], 1), np.stack([1 + K + j, 1 + 2 * K + l_, 1 + K + l_], 1)]); up = np.repeat(nx[:, None], 1 + K, 1); pieces(n, "trees_curl", V, F, np.concatenate([up, nrm(E), nrm(E)], 1), np.repeat(tint(r, m, (.95, .78, .66), .30, .08)[:, None], 1 + 3 * K, 1) * np.r_[np.ones(1 + K), np.full(2 * K, .55)][None, :, None], np.zeros((m, 1 + 3 * K, 2)))      # chips of bark
    m = 420 if near else 110; X = on(m, 0, .97); m = len(X); a = r.uniform(0, TAU, m); d = np.stack([np.cos(a), np.sin(a), r.normal(0, .06, m)], 1); leaves(n, "trees_twig", NEEDLE, X + UP * .005, d, -UP + r.normal(0, .3, (m, 3)), r.uniform(.05, .10, m), .0016, tint(r, m, (2.3, 1.55, .95), .25, .08), False)      # brown needles and thin twigs
    if litter: mats, tpl, m, size, col = litter; X = on(m); m = len(X); a = r.uniform(0, TAU, m); leaves(n, mats[0], tpl, X + UP * (size * .16 + .008), np.stack([np.cos(a), np.sin(a), 0 * a], 1), -UP + r.normal(0, .3, (m, 3)) * [1, 1, 0], size * r.uniform(.8, 1.15, m), size * r.uniform(.8, 1.15, m), tint(r, m, col, .2, .08), False)
def drift(n, mats, m, seed, col):
    """Petals on the wind under a cherry: each hangs at its own angle, more of them low down and to the lee side (+X)."""
    r = np.random.default_rng(seed); z = .15 + 4.6 * r.random(m) ** 1.25; a = r.uniform(0, TAU, m); q = 4.2 * np.sqrt(r.random(m)); P = np.stack([np.cos(a) * q + .42 * (4.4 - z) * r.uniform(.3, 1.2, m), np.sin(a) * q, z], 1); mixed(n, mats, .42, PETAL7, P, r.normal(0, 1, (m, 3)), r.normal(0, 1, (m, 3)), .023, .023, tint(r, m, col, .1, .03), r)
def glow(n):
    """A low garden light, 46 cm: a bronze stem and a shallow hat. The lamp sits up inside the hat, so one sees the pool of light on the ground, not the lamp."""
    tube(n, "bronze_dark", [[0, 0, -.05], [0, 0, .42]], .0095, 16); lathe(n, "bronze_dark", [(.052, -.02), (.052, .006), (.049, .009), (.030, .011), (.0145, .017), (.0135, .030), (0, .030)], 40); lathe(n, "bronze_dark", [(0, .474), (.006, .473), (.0085, .468), (.0065, .463), (.012, .461), (.024, .458), (.050, .4505), (.080, .4385), (.104, .4240), (.119, .4085), (.1245, .3960), (.1240, .3925), (.1205, .3925), (.108, .404), (.066, .424), (.012, .432), (.012, .400), (0, .400)], 64); lathe(n, "trees_glow", [(.016, .408), (.058, .408), (.058, .4135), (.016, .4135), (.016, .408)], 32)
    for a in (0, TAU / 3, 2 * TAU / 3): box(n, "steel_dark", [.040 * np.cos(a), .040 * np.sin(a), .0115], [.0035, .0035, .0016])
def cowl(n, X, r1, sh, far_, near_):
    """The hood of a lamp, cut at a slant: long on the side people come from, short on the side of the tree (+Y), black ribs inside. So the trunk is lit from its foot on and nobody is blinded."""
    k = 48; a = np.arange(k) / k * TAU; zt = (far_ + near_) / 2 - (far_ - near_) / 2 * np.sin(a); ring = lambda r, z: np.stack([r * np.cos(a), r * np.sin(a), z + 0 * a], -1)
    grid(n, "bronze_dark", apply(X, np.stack([ring(r1, .016), ring(r1, zt - .010), ring(r1 * 1.045, zt - .0075), ring(r1 * 1.05, zt - .001), ring(r1 * 1.02, zt + .0015), ring(sh + .001, zt + .001), ring(sh, zt - .003)])), wv=True, flip=True)
    rows = [ring(sh, zt - .003)] + [q for f in np.linspace(.92, .12, 7) for q in (ring(sh, .030 + (zt - .030) * f + .006), ring(sh - .0045, .030 + (zt - .030) * f), ring(sh, .030 + (zt - .030) * f - .002))] + [ring(sh, .028), ring(.001, .028)]; grid(n, "trees_baffle", apply(X, np.stack(rows)), wv=True, flip=True)
def _lampbody(n, X, z1, r1=.066, sh=.060, near_=None):
    """What all garden lamps here share: pin with foot plate and screws, a yoke with two knobs, cooling ribs, a cable that goes into the ground, a black baffled tube in front of the lamp. Mouth at z1 (in the lamp's own frame)."""
    k = r1 / .066; lathe(n, "bronze_dark", [(0, -.066), (.030 * k, -.066), (.046 * k, -.062), (.052 * k, -.055)] + [q for i in range(4) for q in ((.052 * k, -.050 + .013 * i), (.063 * k, -.0485 + .013 * i), (.063 * k, -.0435 + .013 * i), (.052 * k, -.0420 + .013 * i))] + ([(.062 * k, .012), (r1, .018), (r1, z1 - .016), (r1 * 1.05, z1 - .013), (r1 * 1.05, z1 - .001), (r1 * 1.02, z1 + .002), (sh, z1 + .001), (sh, z1 - .004)] if near_ is None else [(.062 * k, .012), (r1, .018)]), 40, X); cowl(n, X, r1, sh, z1, near_) if near_ else lathe(n, "trees_baffle", [(sh, z1 - .004)] + [q for z in np.arange(z1 - .018, .052, -.022) for q in ((sh, z + .008), (sh - .0045, z), (sh, z - .002))] + [(sh, .028), (0, .028)], 32, X)
    a = np.linspace(0, np.pi, 13); tube(n, "bronze_dark", apply(X, np.stack([np.cos(a) * (r1 + .010), 0 * a, -np.sin(a) * (.074 + .010 * k) + .012], 1)), .0042, 8, caps=True)
    for sg in (-1, 1): tube(n, "steel_dark", apply(X, np.array([[sg * (r1 - .002), 0, .012], [sg * (r1 + .016), 0, .012]])), .0060, 10, caps=True); tube(n, "bronze_dark", apply(X, np.array([[sg * (r1 + .016), 0, .012], [sg * (r1 + .024), 0, .012]])), .0095, 12, caps=True)
    e = apply(X, np.array([[0, 0, -.074 - .010 * k + .012]]))[0]; tube(n, "bronze_dark", [[0, 0, -.02], [e[0], e[1] * .3, .5 * e[2]], e], .0085, 12); lathe(n, "steel_dark", [(.066, -.01), (.066, .0045), (.063, .0065), (.022, .0085), (.014, .016), (0, .016)], 28); b = apply(X, np.array([[0, -.030, -.058], [0, -.034, -.085]])); tube(n, "rubber", curve([b[0], b[1], [.018, b[1][1] * .8 - .02, .045], [.030, b[1][1] * .5 - .03, .008], [.040, b[1][1] * .3 - .03, -.02]], .02), .0032, 7)
    for a in (.5, .5 + TAU / 3, .5 + 2 * TAU / 3): box(n, "steel_dark", [.050 * np.cos(a), .050 * np.sin(a), .0075], [.0038, .0038, .0018])
def spot_narrow(n, lean=20, lamp="trees_beam"):
    """The same lamp with a deep snoot, for slim trees: a cone of 11 degrees to either side, `lean` degrees off the vertical."""
    X = chain(T(0, 0, .16), R("x", -lean)); _lampbody(n, X, .235, .050, .042); lathe(n, lamp, [(.024, .0295), (.023, .0335), (0, .0345)], 24, X)
def spot(n, lamp="trees_spot", lean=24, near_=.100):
    """A small bronze spotlight on a pin, 36 cm high. It shines up and towards +Y, `lean` degrees off the vertical (trees.spot_low: 46, for the foot of a trunk). The lamp is a point of 25 mm in a dim lens, deep in a black hood that is cut at a slant, short towards the tree and long towards people: they see a dark lamp and a tree that is lit from the foot of its trunk to the crown."""
    X = chain(T(0, 0, .16), R("x", -lean)); _lampbody(n, X, .195, .066, .058, near_); lathe(n, lamp + "_rim", [(.046, .0300), (.0455, .0325), (.0135, .0335), (.0135, .0300)], 28, X); lathe(n, lamp, [(.0125, .0310), (.0122, .0350), (0, .0362)], 16, X)
# ---------------------------------------------------------------- the same trees for a camera within ten metres: the leafy twigs are placed as copies, so every leaf has teeth, every flower stamens
def toothed(k=8):
    """An elm-like leaf: saw teeth, pressed side veins, a pale midrib."""
    w = lambda y: .5 * np.sin(np.pi * np.clip(y, 0, 1) ** .82) ** .8; z = lambda x, y: .16 * abs(x) - .17 * y * y; V, F, S = [], [], []
    for i in range(k + 1): y = i / k; V.append([0, y, z(0, y)]); S.append(1.45)
    for g in (-1, 1):
        o = len(V)
        for i in range(k + 1): y = min(i / k + .05, 1); V.append([g * w(y) * .90, y, z(w(y), y) - .012]); S.append(.92)
        for i in range(k): y = (i + .95) / k + .05; x = w(min(y - .02, 1)) + .035; V.append([g * x, min(y, 1.02), z(x, y) + .010]); S.append(1.05)
        for i in range(k): a, b, c, d, e = i, i + 1, o + i, o + i + 1, o + k + 1 + i; F += [[a, b, d], [a, d, c], [c, d, e]]
    return template(V, F, S)
def palmate():
    """A maple leaf: seven lobes with stepped edges, veins to every point."""
    V, F, S = [[0, 0, .02]], [], [1.3]; an = np.radians([-118, -78, -39, 0, 39, 78, 118]); ln = [.42, .74, .95, 1.0, .95, .74, .42]; m = np.r_[an[0] - .42, (an[1:] + an[:-1]) / 2, an[-1] + .42]; sr = np.r_[.12, .23, .29, .32, .32, .29, .23, .12]; o = 1
    for a, q in zip(m, sr): V.append([np.sin(a) * q, np.cos(a) * q, -.012]); S.append(.95)
    for i, (a, l) in enumerate(zip(an, ln)):
        d, e = np.array([np.sin(a), np.cos(a)]), np.array([np.cos(a), -np.sin(a)]); n0 = len(V); V.append([*(d * l * .5), -.18 * (l * .5) ** 2 + .012]); S.append(1.25); V.append([*(d * l), -.20 * l * l]); S.append(1.2); side = ((.46, .105), (.52, .075), (.68, .072), (.73, .046), (.86, .036))
        for g in (-1, 1): V += [[*(d * l * t + e * g * w * (.55 + .45 * l)), -.18 * (l * t) ** 2 - .008] for t, w in side]; S += [1.0] * 5
        for g, s0 in ((0, o + i), (1, o + i + 1)): r_ = [0, s0] + [n0 + 2 + g * 5 + j for j in range(5)] + [n0 + 1]; F += [[n0, r_[j], r_[j + 1]] for j in range(len(r_) - 1)]
    return template(V, F, S)
def bloom(state=0):
    """A cherry flower: broad round petals that lie over each other like the blades of a shutter, notched, cupped, the rim rolled, deeper pink at the heart and along the edge. 0 open, 1 half open, 2 tired: petals flung back, limp, one of them gone."""
    r = np.random.default_rng(70 + state); V, F, S = [], [], []; t = np.linspace(0, 1, 5); wd = np.array([.022, .138, .228, .236, .120]); u = np.array([-1, -.55, 0, .55, 1.0]); lift = np.radians([[6, 14, 20, 20, 12], [38, 56, 66, 72, 80], [10, 6, -8, -24, -38]][state])
    for i in range(5):
        if state == 2 and i == 3: continue
        a = i * TAU / 5 + r.normal(0, .02 if state < 2 else .10); o = len(V); ds = .118; rho = .030 + np.r_[0, np.cumsum(np.cos((lift[1:] + lift[:-1]) / 2) * ds)]; z = np.r_[0, np.cumsum(np.sin((lift[1:] + lift[:-1]) / 2) * ds)]; d, e = np.array([np.cos(a), np.sin(a), 0]), np.array([-np.sin(a), np.cos(a), 0]); w = wd * (1.0 if state != 1 else .82) * r.uniform(.94, 1.05)
        for j in range(5):
            for q, x in enumerate(u):
                back = .090 * x * x * t[j] ** 3 + (.072 if j == 4 and q == 2 else 0); roll = (.050 * x * x * t[j] - .022 * (j == 4) + .026 * x * (t[j] > .1)) * (1 if state < 2 else .5) + (r.normal(0, .016) if state == 2 else r.normal(0, .004)); V.append(d * (rho[j] - back) + e * (x * w[j]) + np.array([0, 0, z[j] + roll])); p = t[j]; S.append(np.array([1.0, .55 + .43 * min(p * 1.9, 1), .66 + .33 * min(p * 1.9, 1)]) * (1.0 + .06 * p + .05 * (abs(x) == .55)) * np.where(j == 4 or abs(x) == 1, [1.02, .90, .94], 1.0) * (1 if state < 2 else .93))
        F += [[o + 5 * k + j + p, o + 5 * k + j + s_, o + 5 * k + j + t_] for k in range(4) for j in range(4) for p, s_, t_ in ((0, 5, 6), (0, 6, 1))]
    return template(V, F, S)
TOOTH, PALMATE, BLOOMS = toothed(), palmate(), [bloom(0), bloom(1), bloom(2)]; WETR, WETY = blade("wet_red", (.25, .028, .014), .3, 1.42), blade("wet_gold", (.38, .19, .022), .3, 1.42)
PETAL7 = template([[0, -.5, 0], [.30, -.20, .05], [.42, .16, .07], [.20, .5, .02], [0, .40, .0], [-.20, .5, .02], [-.42, .16, .07], [-.30, -.20, .05], [0, 0, -.03]], [[8, 0, 1], [8, 1, 2], [8, 2, 3], [8, 3, 4], [8, 4, 5], [8, 5, 6], [8, 6, 7], [8, 7, 0]], [.72, .9, 1.05, 1.1, 1.05, 1.1, 1.05, .9, .95])
def drops(n, P, D, r, share=.35, size=.0026):
    """Rain water that hangs at the tips."""
    i = np.flatnonzero(r.random(len(P)) < share)
    if len(i): q = size * r.uniform(.6, 1.25, len(i))[:, None]; X = np.tile([1., 0, 0], (len(i), 1)); Y = np.tile([0, 0, 1.], (len(i), 1)); stamp(n, "trees_drop", BEAD7, P[i] - UP * q * .75, X, Y, np.cross(X, Y), q * [1.7, 2.1, 1.7], np.ones((len(i), 3)))
BEAD7 = ball(7, 5)
def florets(n, P, X, k, r, pink, size=.040):
    """Umbels of k flowers and a few buds at the spurs P. Most flowers are open, some still opening, some past it."""
    P, X = np.repeat(P, k, 0), np.repeat(X, k, 0); m = len(P); D = nrm(X * .65 + r.normal(0, .62, (m, 3)) - UP * .18); l = r.uniform(.026, .044, m); O = P + D * l[:, None]; Y = nrm(r.normal(0, 1, (m, 3))); u = r.random(m); bud = u < .13; tube_ = lambda A, B, q, c: twigs(n, "bark", A, (A + B) / 2 - UP * .002, B, q, c); tube_(P, O + D * .004, .0011, (1.9, 1.5, .9)); leaves(n, "bark", DATE, O - D * .0095, D, Y, .0125, .0052, (2.5, 1.15, .85), False)
    q = np.flatnonzero(bud); z = perp(D[q]); stamp(n, PETAL[0], BALL, O[q] + D[q] * .005, z, D[q], np.cross(z, D[q]), np.array([.0115, .017, .0115]), np.tile([1.05, .66, .76], (len(q), 1))); C = tint(r, m, pink, .07, .02); L = size * r.uniform(.88, 1.12, m); half = ~bud & (u < .27); old = u > .86; q = np.flatnonzero(~bud)
    for b, w in ((BLOOMS[0], ~(bud | half | old)), (BLOOMS[1], half), (BLOOMS[2], old)): mixed(n, PETAL, .42, b, O[w], Y[w], D[w], L[w], L[w], C[w] * np.where(old[w], .93, 1)[:, None], r)
    K = 17; j = np.repeat(q, K); e = nrm(D[j] + r.normal(0, .34, (len(j), 3)) * np.where(half[j], .45, 1)[:, None]); h = r.uniform(.006, .0125, len(j)); leaves(n, PETAL[0], NEEDLE, O[j], e, Y[j], h, .0006, (1.1, .88, .90), False); leaves(n, "leaf_gold", PETAL2, O[j] + e * h[:, None], e, Y[j], .0019, .0016, (2.4, 2.1, 1.0), False)
OVAL = template([[0, 0, 0], [0, .5, -.02], [0, 1, -.06], [-.36, .22, .06], [-.5, .55, .06], [-.30, .86, .01], [.36, .22, .06], [.5, .55, .06], [.30, .86, .01]], [[0, 1, 3], [3, 1, 4], [4, 1, 5], [5, 1, 2], [0, 6, 1], [6, 7, 1], [7, 8, 1], [8, 2, 1]], [1.1, 1.25, 1.0, .95, .95, .95, .95, .95, .95])
def cords(n, A, B, r0, c):
    """Short green cords, blunt, three sides, pale at the end."""
    m = len(A); t = nrm(B - A); x = perp(t); y = np.cross(t, x); a = np.arange(3) * TAU / 3; d = x[:, None] * np.cos(a)[None, :, None] + y[:, None] * np.sin(a)[None, :, None]; P = np.concatenate([A[:, None] + d * r0 * .8, (A * .3 + B * .7)[:, None] + d * r0, B[:, None]], 1); N = np.concatenate([d, d, t[:, None]], 1); F = np.array([[0, 1, 4], [0, 4, 3], [1, 2, 5], [1, 5, 4], [2, 0, 3], [2, 3, 5], [3, 4, 6], [4, 5, 6], [5, 3, 6]]); C = np.asarray(c, float) * np.array([.45, .45, .45, 1.0, 1.0, 1.0, 1.35])[:, None]; add(n, DARK[0], P, N, np.zeros((7 * m, 2)), (F[None] + (np.arange(m) * 7)[:, None, None]).reshape(-1, 3), np.tile(C, (m, 1)).clip(0, 2.5))
def mossy_foot(out, s, r):
    """Cushions of moss on the roots and in the hollows between them."""
    for sh in s.sheets:
        S = Skin(sh)
        if s.P[:, 2].min() > .3 or S.P[:, 2].min() > .10: continue
        u, a, _ = S.spread(34, r, .022, lambda P: (P[:, 2] < .17) * (P[:, 2] > -.02) * sst(1.6 * fnoise(P * 5, 44) + .75 - 3.5 * P[:, 2]), .012, -.02)
        if not len(u): continue
        P, N = S.at(u, a); k = N[:, 2] > .28; P, N = P[k], N[k]; m = len(P); t = turn(perp(N), N, r.uniform(0, TAU, m)); v = r.integers(0, 8, m); sc = r.uniform(.38, .80, m); [put(out, f"trees.moss{j}", frames(P[v == j] - N[v == j] * .006, t[v == j], np.cross(N[v == j], t[v == j]), N[v == j], sc[v == j])) for j in range(8) if (v == j).any()]
def clear(k, X, gap):
    """Which of the rows of points X (n, m, 3) keep their distance from every lantern of the tree k."""
    O = LAMP.get(f"trees.{k}_bulbs_all"); return np.ones(len(X), bool) if O is None else (cKDTree(O - UP * .03).query(X.reshape(-1, 3))[0].reshape(X.shape[:2]) > gap).all(1)
def fine(k):
    """trees.<k>_fine, for a0, a1, b0, b1, c0, c1, d0, e0, e1, g0: the same skeleton and outline as trees.<k> with real leaves. For c0, e0, a0 also trees.<k>_lit_fine. Returns the assembly's name."""
    out = f"trees.{k}_fine"
    if out in ASM: return out
    if k == "g0":      # the hedge as 6,400 sprigs in two layers
        P, o = SK[k]; r = np.random.default_rng(77); n = "trees.g0_heart"; box(n, "trees_shade", [0, 0, .50], [1.34, .33, .36], bevel=.05); m = 160; A = np.stack([r.uniform(-1.42, 1.42, m), r.uniform(-.38, .38, m), np.zeros(m)], 1); twigs(n, "bark", A, A + [0, 0, .10], A + [0, 0, .24] + r.normal(0, .05, (m, 3)), r.uniform(.004, .009, m), (1.2, 1.2, 1.2)); put(out, n); i = r.choice(len(P), 6400, False); P, o = P[i], o[i]; P[4300:] = (P[4300:] - [0, 0, .53]) * [.94, .82, .86] + [0, 0, .53]; y = nrm(o * .9 + UP * .55 + r.normal(0, .30, P.shape)); x = turn(perp(y), y, r.uniform(0, TAU, len(y))); v = r.integers(0, 6, len(y))
        for j in range(6): n = f"trees.g0_sprig{j}"; h = .085 + .01 * j; A, B, C_ = np.zeros((1, 3)), np.array([[0, h * .5, .004]]), np.array([[0, h, 0]]); twigs(n, "bark", A, B, C_, .0013, (1.5, 2.0, 1.0)); p, D, S, N, t = on_twigs(A, B, C_, 12, r, 0, 2); m = len(p); a = np.repeat(np.arange(m // 2) * np.pi / 2, 2); S = turn(S, D, a); l = r.uniform(.020, .031, m) * (1.1 - .3 * t[:, 0]); C = tint(r, m) * (.8 + .75 * t); shiny(n, WET, OVAL, p, nrm(D * .55 + S), nrm(D - S * .4 + r.normal(0, .2, (m, 3))), l, l * .62, C); w = v == j; put(out, n, frames((P - y * h * .55)[w], x[w], y[w], np.cross(x[w], y[w]), r.uniform(.85, 1.15, w.sum())))
        return out
    if k == "f0":
        s = SK[k]; r = np.random.default_rng(78); w = "trees.f0_wood"; q, a, el, L, f, top = s.fronds; s.coarse = 1.4; s.wood(w, bark_fibre, (1.9, 1.8, 1.7), 1.0, .5, 1.0, None, .16); s.coarse = 2.0; s.rootlets(w, 560, 7, 10); put(out, w); strands(w, "trees_leaf", q, .019, .003, (1.7, 1.25, 1.2), 8); sd = np.stack([-np.sin(a), np.cos(a), 0 * a], 1); leaflets(w, q, sd, 84, r, 1.05 - .42 * f, True, .034); O, X, Y, Z, S, _, v = s.boots; v = r.integers(0, 6, len(v))
        for j in range(6): n = f"trees.f0_stub{j}"; b = stub(160 + j, 30, 11); add(n, "trees_boot", b[0] * .1, b[1], b[0][:, :2] * [.135, .05] + j * .7, b[2], b[3]); i = v == j; put(out, n, frames(O[i], X[i], Y[i], Z[i], S[i, 0] * 10))
        A, B, C_ = s.hair; ribbons(w, *[np.concatenate([x, x + r.normal(0, .012, x.shape)]) for x in s.hair], .0012, (1.9, 1.25, .75)); s.dates(w, 14, BEAD); return out
    s = SK[k]; r = np.random.default_rng(900 + ord(k[0]) * 7 + int(k[1])); w = f"trees.{k}_wood"; b, c, fl, fh, _, ro, fo = s.wa; s.coarse = 1.0; s.wood(w, b, c, fl, fh, 1.0 if k == "d0" else 1.8, ro, fo); put(out, w); k[0] in "abce" and mossy_foot(out, s, r); hasattr(s, "extra") and s.extra(w); sort = k[0]; zero = np.zeros((1, 3))
    if hasattr(s, "tw") and k != "c1":
        tw = s.tw; more = dict(a=(9, 2900, r, 44, .12, .30, .58, .16), c=(7, 2300, r, 48, .10, .20, .44, .05)).get(sort)
        if more: shoots(s, *more, mass=s.mass); tw = (*[np.concatenate(v) for v in zip(tw[:3], s.tw[:3])], tw[3])      # copies are cheap: a fuller crown
        A, d, L, droop = tw; ok = clear(k, A[:, None] + d[:, None] * L[:, None, None] * np.linspace(0, 1, 5)[None, :, None], .15); A, d, L = A[ok], d[ok], L[ok]; V = 6; q = np.quantile(L, (np.arange(V) + .5) / V); x = perp(d); z = np.cross(x, d); x = turn(x, d, r.normal(0, .35 if sort != "e" else .15, len(A))); z = np.cross(x, d); j = np.argmin(abs(L[:, None] - q[None]), 1)
        for v in range(V):
            n = f"trees.{k}_twig{v}"; C_ = np.array([[0, q[v], -droop * q[v]]]); B = np.array([[0, q[v] * .5, q[v] * .04]]); twigs(n, "bark", zero, B, C_, .0030 if sort != "e" else .0022, dict(a=(1.2, 1.1, 1.0), c=(1.3, 1.0, 1.1), e=(2.4, 1.3, .9))[sort])
            if sort == "a": P, D, S, N, t = on_twigs(zero, B, C_, 14, r, 0); m = len(P); Y = nrm(D * .62 + S * .8 + r.normal(0, .16, (m, 3)) - UP * .15); N = nrm(N + r.normal(0, .26, (m, 3))); l = r.uniform(.088, .128, m) * (.72 + .5 * np.sin(np.pi * t[:, 0]) ** .7); C = tint(r, m, (1.16, 1.18, 1.1)); g = r.random(m) < .62; shiny(n, WET, TOOTH, P[g], Y[g], N[g], l[g], l[g] * .50, C[g]); g = ~g; leaves(n, GREEN[1], TOOTH, P[g], Y[g], N[g], l[g], l[g] * .50, C[g], False); drops(n, P + Y * (l * .97)[:, None] - UP * (l * .16)[:, None], Y, r)
            if sort == "e":
                P, D, S, N, t = on_twigs(zero, B, C_, 9, r, 0, 2); m = len(P); Y = nrm(D * .55 + S * .85 + r.normal(0, .22, (m, 3)) - UP * .22); N = nrm(UP + .25 * N + r.normal(0, .24, (m, 3))); l = r.uniform(.062, .100, m); O = P + Y * (l * .42)[:, None]; twigs(n, "bark", P, (P + O) / 2 + UP * .003, O, .0009, (2.5, 1.0, .9)); g = v / (V - 1); C = tint(r, m, ((1.15, 2.6, 1.2), (.95, .85, .9)) [int(g > .4)] if k == "e0" else ((.8, 1.1, 1), (1.12, .82, .8))[int(g > .5)], .16, .08); h = r.random(m) < .45; shiny(n, WETR if k == "e0" else WETY, PALMATE, O[h], Y[h], N[h], l[h], l[h], C[h]); h = ~h; leaves(n, (RED if k == "e0" else GOLD)[1], PALMATE, O[h], Y[h], N[h], l[h], l[h], C[h], False); drops(n, O + Y * (l * .97)[:, None] - UP * (l * .20)[:, None], Y, r, .45)
            if sort == "c": P, D, S, N, t = on_twigs(zero, B, C_, 5, r, 0); florets(n, P, nrm(S + r.normal(0, .5, S.shape)), 6, r, (1.05, 1.18, 1.14))
            i = j == v
            if i.any(): put(out, n, frames(A[i], x[i], d[i], z[i], np.clip(L[i] / q[v], .8, 1.2)))
    if k == "c0":
        for v in range(3): n = f"trees.{k}_spur{v}"; florets(n, zero, UP[None] * 1.0, 6, r, (1.05, 1.18, 1.14)); i = (np.arange(len(s.spur)) % 3 == v) & clear(k, s.spur[:, None], .16); m = i.sum(); y = nrm(r.normal(0, 1, (m, 3))); x = perp(y); put(out, n, frames(s.spur[i], x, y, np.cross(x, y)))
    if k == "c1":      # strands: lengths of flowering thread, end to end
        q = s.q; strands(w, "bark", q, .0045, .0012, (1.5, 1.05, 1.0)); h = .40; sg = np.linalg.norm(np.diff(q, axis=1), axis=2); cu = np.c_[np.zeros(len(q)), sg.cumsum(1)]; E0, E1 = [], []
        for i in range(len(q)): m = max(int(round(cu[i, -1] / h)), 1); e = np.linspace(0, cu[i, -1], m + 1); p = np.stack([np.interp(e, cu[i], q[i, :, a]) for a in range(3)], 1); E0.append(p[:-1]); E1.append(p[1:])
        E0, E1 = np.concatenate(E0 + [s.top[0]]), np.concatenate(E1 + [s.top[1]]); D = E1 - E0; l = np.linalg.norm(D, axis=1); y = D / l[:, None]; x = turn(perp(y, np.array([1., .02, .03])), y, r.uniform(0, TAU, len(y))); j = r.integers(0, 5, len(y))
        for v in range(5): n = f"trees.{k}_thread{v}"; m = 9; P = np.stack([0 * np.arange(m), (np.arange(m) + r.uniform(.1, .9, m)) / m * h, 0 * np.arange(m)], 1); a = r.uniform(0, TAU, m); florets(n, P, np.stack([np.cos(a), .4 + 0 * a, np.sin(a)], 1), 4, r, (1.03, .98, 1.02), .036); i = j == v; put(out, n, frames(E0[i], x[i], y[i], np.cross(x[i], y[i]), np.clip(l[i] / h, .62, 1.25)))
    if sort == "b":
        S, X = s.sh; i = r.choice(len(S), 1150, False); e = r.normal(0, .085, (1150, 3)); S = np.r_[S, S[i] + e - X[i] * ((e * X[i]).sum(1, keepdims=True) + .035)]; X = np.r_[X, nrm(X[i] + r.normal(0, .16, (1150, 3)))]; d, j = cKDTree(s.P).query(S - UP * .05); q = s.P[j]; twigs(w, "bark", q, (q + S) / 2 - UP * (.18 * d)[:, None], S + X * .05, .0046, (1.5, 1.2, .95)); x = turn(perp(X), X, r.uniform(0, TAU, len(X))); j = r.integers(0, 4, len(X))
        for v in range(4):
            n = f"trees.{k}_shoot{v}"; m = 84; a = np.repeat(np.arange(m) * 2.39996, 2) + np.tile([-.05, .05], m) + r.normal(0, .06, 2 * m); up = np.repeat((np.arange(m) + r.random(m)) / m, 2); th = np.radians(80 - 58 * up) + np.repeat(r.normal(0, .10, m), 2); D = np.stack([np.cos(a) * np.sin(th), np.sin(a) * np.sin(th), np.cos(th)], 1); O = np.stack([.005 * np.cos(a), .005 * np.sin(a), .13 * up - .03], 1); l = np.repeat(r.uniform(.090, .125, m), 2); E = O + D * l[:, None] - UP * .006; M = O + D * (l * .5)[:, None] + UP * .004; twigs(n, DARK[0], O, M, E, .0011, (1.5, 1.45, 1.3)); drops(n, E, D, r, .07, .0021); leaves(n, "cedar", NEEDLE, O[::2], D[::2], x[:1] + 0 * D[::2], .012, .004, (1.3, 1.4, 1.4), False); tube(n, "bark", [[0, 0, -.05], [0, 0, .06], [0, 0, .112]], .0055, 6, C=(2.0, 1.5, 1.1)); lathe(n, "cedar", [(.0055, .108), (.0075, .118), (.006, .132), (0, .150)], 7, C=(1.6, 1.7, 1.7)); i = j == v; put(out, n, frames(S[i], x[i], np.cross(X[i], x[i]), X[i], r.uniform(.92, 1.1, i.sum())))
    if k == "d0":      # flat plumes of round green cords, branching three times
        P, Y, N, li = s.sp; i = r.choice(len(P), 12500, False); P, Y, N, li = P[i], Y[i], N[i], li[i]; s.heart = None; x = nrm(np.cross(Y, N)); z = np.cross(x, Y); v = r.integers(0, 5, len(P)); q = np.linspace(.36, 13.2, 60); a = np.arange(26) / 26 * TAU; Z, A_ = np.meshgrid(q, a, indexing="ij"); R = heart(s.seed, A_, Z, .67); R[0] *= .1; R[-1] *= .1; grid(w, "trees_shade", np.stack([np.cos(A_) * R, np.sin(A_) * R, Z], -1), wv=True, flip=True)
        for j in range(5):
            n = f"trees.d0_plume{j}"; H = .33 + .02 * j; ax = lambda t: np.stack([.012 * np.sin(t * 5 + j), t * H, -.05 * t * t], -1); tube(n, DARK[0], ax(np.linspace(0, 1, 9)), .0026, 5, C=(.8, .75, .7)); m = 24; t = np.linspace(.05, .97, m); az = np.arange(m) * 2.4; sg = np.where(np.arange(m) % 2, 1., -1.); A = ax(t); an = np.radians(34 - 16 * t) + r.normal(0, .06, m); D = np.stack([np.cos(az) * np.sin(an), np.cos(an), np.sin(az) * np.sin(an) * .75], 1); l = .088 * np.sin(np.pi * np.clip(t * .8 + .2, 0, 1)) ** .6 + .02; E = A + D * l[:, None]; twigs(n, DARK[0], A, (A + E) / 2 + UP * .003, E, .0024, (1.0, .98, .92)); K = 8; u = np.linspace(.18, .96, K); A2 = (A[:, None] + D[:, None] * (l[:, None] * u)[..., None]).reshape(-1, 3); g = np.where(np.arange(K) % 2, 1., -1.)[None, :, None]; D2 = np.repeat(D, K, 0).reshape(m, K, 3); X2 = np.repeat(perp(D), K, 0).reshape(m, K, 3); X2 = turn(X2.reshape(-1, 3), D2.reshape(-1, 3), np.tile(np.arange(K) * 1.9, m)).reshape(m, K, 3); l2 = (l[:, None] * (.42 - .26 * u))[..., None] + .006; E2 = (A2.reshape(m, K, 3) + (D2 * .90 + X2 * .42 + r.normal(0, .07, (m, K, 3))) * l2 * 1.2).reshape(-1, 3); cords(n, A2, E2, .0030, (1.5, 1.42, 1.30)); w_ = v == j; put(out, n, frames(P[w_], x[w_], Y[w_], z[w_], r.uniform(.85, 1.15, w_.sum())))
    if k in ("a0", "c0", "e0"): put(f"trees.{k}_lit_fine", out); put(f"trees.{k}_lit_fine", f"trees.{k}_bulbs")
    return out
# ---------------------------------------------------------------- lamps for every kind of tree, so that each scene gets the same good light: put("x", "trees.a0_lights", the placement of the tree)
def perch(s, n, z0, z1, k, rad=(.034, .11), seed=0):
    """Forks in which a lamp can sit: well apart from each other, with free air above them. Returns the points on top of the wood."""
    e = np.flatnonzero((s.rad > rad[0]) & (s.rad < rad[1]) & (s.P[:, 2] > z0) & (s.P[:, 2] < z1))
    if not len(e): return np.zeros((0, 3))
    P = s.P[e] + UP * (s.rad[e] + .002)[:, None]; leaf = cKDTree(np.concatenate([x[1] for x in REC[n]])); q = -nrm(P * [1, 1, 0]) * .35 + UP; room = np.min([leaf.query(P + q * h)[0] / (.10 + .10 * h) for h in (.25, .5, .8)], 0).clip(0, 1); flat = 1 - .5 * abs(s.d[e, 2]); w = .25 + room + .4 * flat; out = [int(np.argmax(w * np.hypot(P[:, 0], P[:, 1]).clip(.2, 1)))]
    while len(out) < min(k, len(e)): d = np.min([np.linalg.norm((P - P[o]) * [1, 1, .5], axis=1) for o in out], 0); out.append(int(np.argmax(w * d.clip(0, 1.6))))
    return P[out]
def lights(k, s):
    """trees.<k>_lights: ground spots round the foot, lamps in the forks for the inside and the top of the crown, path lights for bed and trunk. All of it in the tree's own coordinates."""
    n, out = f"trees.{k}", f"trees.{k}_lights"; kind = k[0]
    def lamp(d, an, size, gain, child="trees.spot", face=0): a = np.radians(np.atleast_1d(an).astype(float)); put(out, child, place(np.stack([d * np.cos(a), d * np.sin(a), 0 * a], 1), np.degrees(a) + 90 + face, size), mood(gain))
    def forks(z0, z1, m, size, gain, child="trees.spot", inward=.7, rad=(.034, .11)): P = perch(s, n, z0, z1, m, rad); a = np.degrees(np.arctan2(P[:, 1], P[:, 0])); len(P) and put(out, child, place(P, np.where(np.arange(len(P)) < inward * len(P), a + 90, a - 90), size), mood(gain))
    if kind == "a": lamp(2.7, [-125, -40, 95], 1.6, 1.7); forks(4.4, 7.2, 6, .75, 5.6, inward=.6); lamp(1.04, [-100, 25, 140], .55, .26, "trees.spot_low")
    elif kind == "b": lamp(3.0, [-60, -165, 60], 1.4, 2.5); forks(3.9, 6.4, 3, .75, 1.5, inward=1.0, rad=(.03, .12)); k == "b1" and lamp(1.55, -82, .8, .5); k == "b0" and lamp(3.7, [-88, 35, 158], 1.35, .34, "trees.spot_narrow"); lamp(1.04, [-110, 40], .55, .26, "trees.spot_low")
    elif k == "c0": lamp(1.9, [-125, 60, -30], 1.1, 1.15, "trees.spot_white"); lamp(3.1, [-80, 170, 50], 1.0, 1.1, "trees.spot_white"); forks(2.5, 4.3, 4, .7, 2.5, "trees.spot_white", .7); lamp(1.04, [-95, 35, 155], .55, .20, "trees.spot_low_white")
    elif k == "c1": lamp(1.45, [-60, -165, 60], 1.0, .95, "trees.spot_white"); lamp(.92, [-100, -30, 40, 110, 180], .85, 1.5, "trees.spot_white", 180); forks(3.7, 5.2, 3, .65, .55, "trees.spot_white", 0)
    elif kind == "d": lamp(2.75, [-52, -128, 96], 1.5, .60, "trees.spot_narrow"); lamp(2.6, [-88, 40], 1.4, .55, "trees.spot_high"); lamp(2.3, [-90, 30, 150], 1.0, .75); lamp(3.3, [-70, 170, 50], .9, 1.1)
    elif k == "e0": lamp(1.8, [-125, 55, -20], 1.1, 1.25); forks(1.7, 3.4, 2, .6, .55, inward=.5, rad=(.022, .07))
    elif k == "e1": lamp(2.2, [-60, -165, 60], 1.1, 1.7); forks(1.7, 3.4, 2, .6, .55, inward=.5, rad=(.022, .07))
    elif kind == "f": lamp(3.0, [-45, -100, -160, 80], 2.0, 1.9); lamp(1.3, -75, .7, .6); lamp(1.15, [-130, -20, 100], .60, .34, "trees.spot_low")
    if kind in "abcdef": q = .86 * (.75 if kind in "de" else 1); a = np.radians(dict(b1=[-118, 20], c0=[-62, 170], a1=[-70, 150]).get(k, [-75, 165])); put(out, "trees.glow", place(np.stack([q * np.cos(a), q * np.sin(a), .03 + 0 * a], 1)))
    if kind == "g": put(out, "trees.spot", place([[q, -1.15, 0] for q in (-1, 0, 1)], 0, .5), mood(1.0)); put(out, "trees.glow", place([[-.72, -.60, .02], [.95, -.60, .02]]))
    if kind == "h": lamp(1.2, -90, 1, .6)
# ---------------------------------------------------------------- every kind is made in a process of its own: 12 kinds in the time of the slowest
GROW = dict(a0=partial(zelkova, "trees.a0", 1), a1=partial(zelkova, "trees.a1", 12), b0=partial(pine, "trees.b0", 3, 0), b1=partial(pine, "trees.b1", 4, 1), c0=partial(cherry, "trees.c0", 5), c1=partial(weeping, "trees.c1", 6), d0=partial(cypress, "trees.d0", 7), e0=partial(maple, "trees.e0", 8, False), e1=partial(maple, "trees.e1", 9, True), f0=partial(palm, "trees.f0", 10), g0=partial(hedge, "trees.g0", 11), h0=partial(hanging, "trees.h0", 13))
BULBS = dict(a0=("trees_opal27", 56, 3.6), c0=("trees_opal35", 46, 2.2), e0=("trees_opal22", 38, 1.7)); FINE = ("a0", "b1", "c0", "c1", "d0", "e0", "f0", "g0")
def wanted():
    """Whoever looks at one tree alone (./city.sh trees --root trees.show_c0) waits for that one only."""
    v = sys.argv; q = v[v.index("--root") + 1] if "--root" in v[:-1] and "trees" in v[1:2] else ""; k = [x for x in re.findall(r"_([a-h][01])", q) if x in GROW]; return k or list(GROW)      # trees.pair: all of them, but only _md and _lo
def one(job):
    k, close = job; [t.clear() for t in (geo.PARTS, ASM, MOOD, REC, CROWN, LAMP, SK)]; s = GROW[k](); SK[k] = s if s is not None else SK.get(k)
    if k in BULBS:
        gl, c, z = BULBS[k]; lanterns(f"trees.{k}_bulbs", s, gl, c, 20 + ord(k[0]), z)
        for l in ("", "_md", "_lo"): put(f"trees.{k}_lit{l}", f"trees.{k}{l}"); put(f"trees.{k}_lit{l}", f"trees.{k}_bulbs{l}")
    lights(k, s); k == "b0" and snowropes("trees.b0_ropes", s); close and fine(k)
    if s is not None and hasattr(s, "sheets"): s.sheets = None
    return dict(parts=dict(geo.PARTS), asm=dict(ASM), mood=dict(MOOD), sk=dict(SK), lamp=dict(LAMP))
def grow_all(kinds, close):
    jobs = [(k, k in close) for k in sorted(kinds, key=lambda k: "cb a e d f h g".replace(" ", "").index(k[0]))]; keep = [(t, dict(t)) for t in (geo.PARTS, ASM, MOOD)]
    if sys.platform.startswith("linux") and len(jobs) > 1:
        from multiprocessing import get_context
        with get_context("fork").Pool(min(6, len(jobs), os.cpu_count() or 1)) as pool: got = pool.map(one, jobs, chunksize=1)
    else: got = [one(j) for j in jobs]
    for t, old in keep: t.clear(); t.update(old)
    [t.clear() for t in (REC, CROWN, LAMP, SK)]
    for g in got: [geo.PARTS[q].extend(v) for q, v in g["parts"].items()]; [ASM[q].extend(v) for q, v in g["asm"].items()]; MOOD.update(g["mood"]); SK.update(g["sk"]); LAMP.update(g["lamp"])
def build():
    make_(); REC.clear(); CROWN.clear()
def make_():
    kinds = wanted(); alone = next(iter(SEEN), "trees") == "trees"; pair = "trees.pair" in " ".join(sys.argv); alone = alone and not pair; close = [k for k in FINE if k in kinds] if alone else []; whole = len(kinds) == len(GROW); grow_all(kinds, close if whole else [k for k in kinds if k != "h0"] if alone else [])      # the leafy copies are only made for the line-up itself, or when somebody calls fine()
    spot("trees.spot"); spot("trees.spot_white", "trees_white"); spot("trees.spot_low", lean=46, near_=.105); spot("trees.spot_low_white", "trees_white", 46, .105); spot_narrow("trees.spot_narrow"); spot_narrow("trees.spot_high", 13, "trees_high"); glow("trees.glow")
    for k_ in ("27", "35", "22"): lantern(f"trees.lantern{k_}", f"trees_heart{k_}")
    lantern("trees.lantern_off", None); [moss(f"trees.moss{j}", 300 + j, .040 + .002 * j) for j in range(8)]; [crumbs(f"trees.crumbs{j}", 330 + j) for j in range(4)]; [stamp(f"trees.sett{j}", "trees_sett", sett(3 + 10 * j), np.zeros((1, 3)), np.eye(3)[:1], np.eye(3)[1:2], np.eye(3)[2:], np.ones((1, 3)), np.ones((1, 3))) for j in range(6)]
    fallen("trees.c_fall", PETAL, PETAL7, 3600, 4.6, .022, (1.0, 1.05, 1.05), 31); fallen("trees.e0_fall", RED, MAPLE8, 620, 3.9, .085, (.9, .9, 1), 32); fallen("trees.e1_fall", GOLD, MAPLE8, 620, 3.9, .085, (.95, .9, 1), 33)
    for x, near in (("", False), ("_fine", True)): bed("trees.bed" + x, 40, near=near); bed("trees.bed_c" + x, 41, (PETAL, PETAL7, 520, .022, (1.0, 1.05, 1.05)), near=near); bed("trees.bed_e0" + x, 42, (RED, MAPLE8, 70, .085, (.9, .9, 1)), near=near); bed("trees.bed_e1" + x, 43, (GOLD, MAPLE8, 70, .085, (.95, .9, 1)), near=near); bed("trees.bed_long" + x, 44, None, (1.62, .66), 9, near)
    ring("trees.ring", 46); ring("trees.ring_long", 47, (1.62, .66), 9); drift("trees.c_drift", PETAL, 330, 45, (1.0, 1.05, 1.05)); box("trees.wall", "pale", [0, .25, .69], [.80, .24, .69], bevel=.012)
    X, Y_ = np.meshgrid(np.linspace(-170, 170, 69), np.linspace(-100, 330, 87), indexing="ij"); grid("trees.floor", "wetstone", np.stack([X, Y_, 0 * X], -1)); bedof = lambda k, x="": {"c": "trees.bed_c", "e": f"trees.bed_{k}", "g": "trees.bed_long"}.get(k[0], "trees.bed") + x; small = lambda k: .75 if k in ("e0", "e1", "d0") else 1; lit = lambda k: "_lit" if k in BULBS else ""
    def stand(asm, k, form, at, near=False):
        """One tree as it should stand anywhere: tree, lamps, bed, kerb, and what lies under it."""
        c, y = at; z = 1.38 if k == "h0" else 0; put(asm, f"trees.{k}{lit(k)}{form}", place([c, y, z])); put(asm, f"trees.{k}_lights", place([c, y, 0]))
        if k != "h0": M = place([c, y, 0], 0 if k == "g0" else 67, small(k)); put(asm, bedof(k, "_fine" if near else ""), M); put(asm, "trees.ring_long" if k == "g0" else "trees.ring", M)
        else: put(asm, "trees.wall", place([c, y, 0]))
        if k == "b0" and form != "_lo": put(asm, "trees.b0_ropes", place([c, y, 0]))
        if near and k in ("c0", "c1"): put(asm, "trees.c_drift", place([c, y, 0], 90 * (k == "c1")))
        if near and k[0] in "ce": put(asm, "trees.c_fall" if k[0] == "c" else f"trees.{k}_fall", place([c, y, 0]))
    if pair:      # ./city.sh trees --root trees.pair --views n120a,n120b,n300,n900 (or trees.pair_a0_c0): of every kind _md on the left and _lo on the right, in one row at 120, 300 and 900 m, lens 30; t0 to t11: two of them from 120 m, lens 200. trees.pairdim: without the ground lamps
        q = sys.argv[sys.argv.index("--root") + 1]; m = len(kinds); c = lambda i: (i - m + .5) * 11.0
        for i, k in enumerate(kinds):
            for j, v in enumerate(("_md", "_lo")): z = 1.38 if k == "h0" else 0; put(q, f"trees.{k}{lit(k)}{v}", place([c(2 * i + j), 0, z])); "dim" in q or put(q, f"trees.{k}_lights", place([c(2 * i + j), 0, 0])); z and put(q, "trees.wall", place([c(2 * i + j), 0, 0]))
            view(f"t{i}", [c(2 * i + .5), -120, 6], [c(2 * i + .5), 0, 5.2], 200)
        for n, d in (("n120", 120), ("n300", 300), ("n900", 900)): view(n, [0, -d, 7], [0, 0, 9], 30)
        view("n120a", [c(m * .5 - .5), -120, 7], [c(m * .5 - .5), 0, 9], 30); view("n120b", [c(m * 1.5 - .5), -120, 7], [c(m * 1.5 - .5), 0, 9], 30); put("trees", "trees.floor"); return
    if not whole:      # ./city.sh trees --root trees.show_c0_b1 --views c0_bark,b1_foot,…: only these trees, close version in front, middle version 26 m behind. trees.four_c0: the four versions side by side without lamps, to compare their colours in daylight
        q = sys.argv[sys.argv.index("--root") + 1]
        for i, k in enumerate(kinds):
            x = 15.0 * i; z = {"g": .9, "h": 1.9, "e": 2.6, "f": 7}.get(k[0], 5.0); d = {"g": 4.5, "h": 4.5, "e": 9, "f": 15}.get(k[0], 13.5)
            if "four" in q: box("trees.dark", material("trees_dark", kind="diel", color=(.003, .003, .003), rough=1.0), [60.0 * i + 19.5, 7.5, 14], [34, .2, 15]); put(q, "trees.dark"); [put(q, f"trees.{k}{v}", place([60.0 * i + 13.0 * j, 0, 0])) for j, v in enumerate(("" if k == "h0" else "_fine", "", "_md", "_lo"))]; view(k, [60.0 * i + 19.5, -58, 7], [60.0 * i + 19.5, 0, 5.2], 38); continue
            stand(q, k, "" if k == "h0" else "_fine", (x, 0), True); stand(q, k, "_md", (x, 26)); view(k, [x - 2, -d, 1.7], [x, 0, z], 26); view(k + "_bark", [x + .55, -1.75, 1.45], [x, 0, 1.35], 35); view(k + "_hand", [x + .25, -.95, 1.25], [x, 0, 1.2], 40); view(k + "_foot", [x - .9, -2.3, .95], [x, -.1, .22], 32); view(k + "_up", [x + .9, -2.6, 1.5], [x, .5, 6], 20); view(k + "_mid", [x - 1, 8, 1.7], [x, 26, 4.5], 28)
        put(q, "trees.floor"); put("trees", "trees.floor"); return
    put("trees", "trees.floor"); x = 0; ROWS = (0, 25, 250)
    for k, w in (("a0", 11), ("a1", 11), ("b0", 8), ("b1", 9), ("c0", 9), ("c1", 7), ("d0", 5), ("e0", 8), ("e1", 8), ("f0", 8), ("g0", 4), ("h0", 3)): x += w / 2; c = x - 45; x += w / 2; [stand("trees", k, ("_fine" if k in FINE and alone else "", "_md", "_lo")[i], (c, y), i == 0) for i, y in enumerate(ROWS)]
    for k, c, v in (("c0", -1.5, "blossom"), ("e0", 19, "maple")): q = np.array(LAMP[f"trees.{k}_bulbs"]); o = q[np.argmin(q[:, 1] + abs(q[:, 2] - 3) * .8)] + [c, 0, 0]; view(v, o + [.7, -1.5, -.35], o + [.1, 0, .05], 40)
    view("far", [0, -75, 9], [0, 0, 5], 28); view("grove", [-7.5, -9.5, 1.6], [4.5, 0, 3.5], 26); view("above", [12, -26, 20], [6, 4, 2], 28); view("bark", [-11.0, -1.9, 1.3], [-10.5, 0, 1.35], 32); view("fork", [-.8, -2.3, 1.45], [-1.45, 0, 1.75], 35)
    view("foot", [-11.6, -3.0, 1.0], [-10.4, 0, .45], 32); view("pine", [-20.5, -13.5, 1.7], [-19, 0, 5.3], 26); view("palm", [36.1, -3.4, 1.5], [35.0, 0, 1.3], 30); view("avenue", [-37.5, -14, 1.7], [-38.5, 0, 6.6], 22); view("rain", [7.0, -5, 1.7], [6.5, 0, 3.0], 26); view("middle", [-6, 1.5, 1.7], [-4, 25, 4.0], 24); view("cypress", [16.6, -11.5, 1.7], [12.6, 0, 6.6], 24); view("hedge", [42.5, -5.0, 1.7], [42.0, 0, 1.05], 26); view("zelkova", [-38.9, -1.9, 1.55], [-39.45, 0, 1.75], 32); view("row", [-34, -9, 3.5], [-34, 25, 6], 40)
