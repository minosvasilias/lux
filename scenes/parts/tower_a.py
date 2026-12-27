"""tower_a: slim residential towers of white ceramic. Contract:
  assemblies  tower_a.v0 (roof of the lantern 214 m, open corner loggias, wind gardens three storeys high, the shafts climb in pairs), tower_a.v1 (239 m, a glass-block corner on every tip, one turn of the spiral), tower_a.v2 (183 m, the glass-block corner changes sides from block to block, the spiral turns the other way); a thin mast adds 3 m. tower_a lines the three up along X, 48 m apart.
  Each stands on z = 0 around its own origin, body 30 x 30 m, plinth 38 x 38 m, and is finished on all four sides; turn copies by 90 degrees for more variety. Under 1,200 copies per tower, trees (trees.*) and people (crowd.*) included.
The idea: four porcelain shafts, each only 9 m thin, turn like a pinwheel round a lantern of glass blocks. The deep slots between them bring daylight to the lift lobby. The stair winds round the lift inside the lantern, and the line of light on its string climbs the whole tower as a spiral.
  Every loggia is one glazed ceramic vessel, 3.0 x 3.1 m, fired in one piece: thin at the lip, thicker towards the room. A lamp in the foot of the rail shines up into it; in a block that is awake one unit of the front, one of the narrow side and one of the corner burn, each on another level, so they never stack up to a ladder. The glaze runs: cool and dark where it pooled at the foot of a piece, light at its head, and no two pieces mirror quite alike (fired, WOB, pane).
  White is what the tower shows to the town; where it is cut, in the slots, its flutes wear a dark celadon glaze (SMOKE), and the lantern shines between them.
  Three orders: the vessel (3 m); piers every second bay and a cornice every fourth floor (6 x 12.4 m), which turns into the slot with a quarter round and dies into the fluted wall there; the block between two gardens, one of them per shaft with loggias two storeys high. A fluted round column runs down every open corner from the crown to the foot.
  Light by block: the word awake in tower() says for every block whether it sleeps (hardly a lamp, no light on the porcelain), dozes, or is up. Only the gardens, the brim above each of them, the foot and the lantern are always lit, so from afar the tower reads as dark blocks between bright gardens. Every copy of a room pack has a mood of its own (temper): strength, warmth and who is at home. The lantern grows brighter towards its head. People stand at some lit windows, lean on rails, and two of them have taken the lift to the pavilion.
  What belongs to one flat is a cup; what belongs to everybody is an arch: the arcade at the foot, the wind gardens (they climb round the tower in a spiral, which also breaks up the vortices behind a slim tower) and the roof gardens, where the spiral ends in four steps. The lantern ends in a pavilion of eight arches under a groin vault of thin porcelain, lit from within through four lunettes and a round light at the foot of the mast.
Pieces: every facade piece faces -Y, one unit is 4 floors (12.4 m) high. The pieces of one shaft are modelled in the shaft's own place: x 0 to 15, y 0 to 9, open sides -Y, -X and the first 3 m of +Y; the slots lie at x = 15 and y = 9 (WALLS).
  flat4, flatd: the long front, single and double storeys; side: the narrow front with both slot walls; slit0 to slit2: the windows of one slot wall (0, 1, 2 lit); corner, gcorner: the open and the glass-block corner; r2_, r1_, rd_, rc_, rg_: rooms for these; garden, hull, still, collar, crown, arc2, arc3, roof0 to roof2: the gardens; core, core2, lobby, cap, cap1: the lantern.
To see the towers with the lamps as the city burns them: ./city.sh tower_a --root tower_a.town"""
from citykit import *
A = "tower_a."; W, H, U = 3.0, 3.1, 12.4
CER = "ceramic"; BLOCK = material("tower_a_block", kind="pane", color=(.84, .91, .89), rough=.125, ior=1.5, thru=.30); SHEER = material("tower_a_sheer", kind="pane", color=(.84, .82, .77), rough=.7, ior=1.35, thru=.22); LINEN = material("tower_a_linen", kind="pane", color=(.88, .87, .84), rough=.7, ior=1.3, thru=.10)
SATIN = material("tower_a_satin", kind="diel", color=(.78, .77, .74), rough=.45, ior=1.5)      # the vaults: they take the light of the lamp rings and do not mirror them
WASH, SOFT = "L35g", "L35f"      # the light of the house is a shade whiter than that of the flats; only the lantern is neutral white
# In the city every lamp whose area is more than .6 r2 counts as a window and is switched on and off with the flats; long thin ones (width under .15 of the length, rings under .09 of their radius) are architecture and stay on.
# So whatever belongs to the house is long and thin here, and whatever belongs to a flat is compact.

# ---- small mesh helpers: everything ends in quads with chosen faces, so no triangle is spent where nobody can look
def Q(n, m, P, C=None, N=None):
    """Many flat quads P (k, 4, 3), each facing the side from which its corners run anticlockwise."""
    P = np.asarray(P, float).reshape(-1, 4, 3); k = len(P); g = nrm(np.cross(P[:, 1] - P[:, 0], P[:, 3] - P[:, 0])); N = np.repeat(g[:, None], 4, 1) if N is None else N; e = nrm(P[:, 1] - P[:, 0]); f = np.cross(g, e); d = P - P[:, :1]
    if C is not None: C = np.asarray(C, float); C = np.repeat(C, 4, 0) if C.ndim == 2 and len(C) == k and k > 1 else C.reshape(-1, C.shape[-1]) if C.ndim == 3 else C
    i = np.arange(k)[:, None] * 4; add(n, m, P.reshape(-1, 3), N.reshape(-1, 3), np.stack([(d * e[:, None]).sum(2), (d * f[:, None]).sum(2)], 2).reshape(-1, 2), np.concatenate([i + [0, 1, 2], i + [0, 2, 3]]), C)
FACE = dict(x=[0, 4, 7, 3], X=[1, 2, 6, 5], y=[0, 1, 5, 4], Y=[2, 3, 7, 6], z=[0, 3, 2, 1], Z=[4, 5, 6, 7])
def bx(n, m, x0, x1, y0, y1, z0, z1, f="xXyZ", C=None):
    """A box of which only the named faces exist (capital = positive side)."""
    v = np.array([[x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0], [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1]], float); Q(n, m, [v[FACE[c]] for c in f], C)
def pillow(n, m, x0, x1, y0, y1, z0, z1, b=.05, C=None):
    """A cushion: a box with soft upper edges."""
    lo = np.array([[x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0]], float); mid = lo + [0, 0, z1 - z0 - b]; top = np.array([[x0 + b, y0 + b, z1], [x1 - b, y0 + b, z1], [x1 - b, y1 - b, z1], [x0 + b, y1 - b, z1]], float); s = np.array([[0, -1, 0], [1, 0, 0], [0, 1, 0], [-1, 0, 0]], float); up = np.array([0, 0, 1.])
    P, N = [top], [np.tile(up, (4, 1))]
    for i in range(4): j = (i + 1) % 4; a = nrm(s[i] + s[i - 1] + up * .8); c = nrm(s[i] + s[j] + up * .8); P += [[lo[i], lo[j], mid[j], mid[i]], [mid[i], mid[j], top[j], top[i]]]; N += [[s[i], s[i], nrm(s[i] * 2 + c), nrm(s[i] * 2 + a)], [nrm(s[i] * 2 + a), nrm(s[i] * 2 + c), nrm(up * 2 + c), nrm(up * 2 + a)]]
    Q(n, m, P, C, np.array(N, float))
WOB = [np.random.default_rng(88)]
def pane(n, x0, x1, y, z0, z1, m="f_clear", tilt=.0045, belly=.006):
    """A sheet of glass that faces -Y. It leans by a quarter of a degree and bellies like a real double pane, so no two mirror the same piece of the city."""
    a, b = WOB[0].normal(0, tilt, 2); c = belly * WOB[0].uniform(.3, 1.4); Q(n, m, [[[x0, y, z0], [x1, y, z0], [x1, y, z1], [x0, y, z1]]], None, nrm(np.array([[[a + i * c, -1, b + j * c] for i, j in ((-1, -1), (1, -1), (1, 1), (-1, 1))]])))
def with_xf(n, xf, f):
    """Build with f(name) and move the result."""
    g = Group(n)
    with g: f(n)
    g.stamp((np.eye(3), np.zeros(3)) if xf is None else xf)
def outline(l, r, b, t, rb, rt, w, h, kb, kt):
    """Rounded opening seen from the front, anticlockwise from the lower left; returns points (x, z) and the outward directions."""
    o = []
    for cx, cz, R, a0, k in ((l + rb, b + rb, rb, 180, kb), (w - r - rb, b + rb, rb, 270, kb), (w - r - rt, h - t - rt, rt, 0, kt), (l + rt, h - t - rt, rt, 90, kt)): a = np.radians(a0 + np.linspace(0, 90, k + 1)); o.append(np.stack([cx + R * np.cos(a), cz + R * np.sin(a), np.cos(a), np.sin(a)], 1))
    o = np.concatenate(o); return o[:, :2], o[:, 2:]
LIP = np.array([.30, .165, .095, 2.2]); GROUT = np.array([.10, .10, .10, 2.2])
def vessel(n, m, at, st, w=W, h=H, kb=2, kt=4, C=None, xf=None, lip=None):
    """The ceramic vessel: rings st = (left, right, bottom, top inset, lower radius, upper radius, depth y) joined to a skin, copied to every origin in at. lip: the strip that wears the iron-brown rim of old porcelain."""
    R = [outline(*s[:6], w, h, kb, kt) for s in st]; P = np.stack([np.stack([p[:, 0], np.full(len(p), s[6]), p[:, 1]], 1) for (p, _), s in zip(R, st)]); D = R[-1][1]; D3 = np.stack([D[:, 0], 0 * D[:, 0], D[:, 1]], 1); k = P.shape[1]
    d = P[1:] - P[:-1]; dr = -(d * D3).sum(2); sn = nrm(-D3[None] * d[:, :, 1:2] + np.array([0, -1., 0]) * dr[:, :, None]); a, b = sn.copy(), sn.copy()
    for s in range(1, len(sn)): j = (sn[s] * sn[s - 1]).sum(1) > .62; q = nrm(sn[s] + sn[s - 1]); a[s][j] = q[j]; b[s - 1][j] = q[j]
    V = np.stack([P[:-1], P[1:]], 1).reshape(-1, 3); N = np.stack([a, b], 1).reshape(-1, 3); i = np.arange(k); j = (i + 1) % k; o = (np.arange(len(sn)) * 2 * k)[:, None]; T_ = np.concatenate([np.stack([o + i, o + j, o + k + j], 2).reshape(-1, 3), np.stack([o + i, o + k + j, o + k + i], 2).reshape(-1, 3)])
    at = np.atleast_2d(np.asarray(at, float)); nc, nv = len(at), len(V); V = (V[None] + at[:, None]).reshape(-1, 3); N = np.tile(N, (nc, 1)); T_ = (T_[None] + np.arange(nc)[:, None, None] * nv).reshape(-1, 3); C = np.repeat(np.ones((nc, 4)) if C is None else np.asarray(C, float), nv, 0)
    j = WOB[0].normal(0, .011, (nc, len(st), k, 3)); N = N + np.stack([j[:, :-1], j[:, 1:]], 2).reshape(-1, 3)      # the skin of a fired cup is never quite true
    if lip == 2: C.reshape(nc, len(sn), 2 * k, 4)[:, 0] *= GROUT
    if lip is not None: C.reshape(nc, len(sn), 2 * k, 4)[:, lip] *= LIP
    u = V - np.repeat(at, nv, 0); C[:, :3] *= 1.02 - (np.clip(1.1 - u[:, 2] / h, 0, 1) * np.clip(.25 + u[:, 1] / .6, 0, 1))[:, None] * POOL * 1.15      # the glaze pools at the foot of the vessel and towards its back
    if xf is not None: V, N = apply(xf, V, N)
    add(n, m, V, N, V[:, [0, 2]], T_, C)
POOL = np.array([.20, .085, .10])      # how much darker the pooled glaze at the foot of a piece is, per colour
def fired(C, f):
    """The colour C (k, 4) of flat pieces at their corners (k, c, 4), f (k, c) or (c,) = height of the corner in its piece, 0 at the foot, 1 at the head."""
    C = np.atleast_2d(np.asarray(C, float)); f = np.asarray(f, float); q = np.repeat(C[:, None], f.shape[-1], 1).copy(); q[..., :3] *= 1.02 - np.broadcast_to(1 - f, q.shape[:2])[..., None] * POOL; return q
def glaze(r, k): v = 1 + r.normal(0, .045, k); t = r.normal(0, 1, k); return np.stack([v * (1 + .012 * t), v, v * (1 - .022 * t), r.uniform(.6, 1.7, k)], 1)      # no two firings alike

# ---- mouldings: a profile (distance from the wall, height) drawn along a line on the plan. Joints are grooves, so no light can leak through them
def seam(p, o, J, w=.014, g=.012):
    """Turn every point marked in J into a groove 2w wide and g deep. Returns points, outward directions, depths."""
    p, o = np.asarray(p, float), np.asarray(o, float); P, O, G = [], [], []; e = len(p) - 1
    for i in range(len(p)):
        if J[i] and i > 0: P.append(p[i] + nrm(p[i - 1] - p[i]) * w); O.append(o[i]); G.append(0)
        P.append(p[i]); O.append(o[i]); G.append(g if J[i] else 0)
        if J[i] and i < e: P.append(p[i] + nrm(p[i + 1] - p[i]) * w); O.append(o[i]); G.append(0)
    return np.array(P), np.array(O), np.array(G)
def run(n, m, way, prof, C=None, crease=.62):
    p, o, g = way; prof = np.asarray(prof, float); t = np.diff(prof, axis=0); s = nrm(np.stack([t[:, 1], -t[:, 0]], 1)); a, b = s.copy(), s.copy(); k, q = len(p) - 1, len(s)
    for i in range(1, q):
        if s[i] @ s[i - 1] > crease: v = nrm(s[i] + s[i - 1]); a[i] = v; b[i - 1] = v
    X = lambda i, j: np.concatenate([(p[i][:, None] + o[i][:, None] * (prof[j, 0][None] - g[i][:, None])[..., None]), np.broadcast_to(prof[j, 1][None, :, None], (len(i), len(j), 1))], 2); Y = lambda i, s: np.concatenate([o[i][:, None] * s[None, :, :1], np.broadcast_to(s[None, :, 1:], (len(i), q, 1))], 2)
    i0, i1, j0, j1 = np.arange(k), np.arange(1, k + 1), np.arange(q), np.arange(1, q + 1); P = np.stack([X(i0, j0), X(i1, j0), X(i1, j1), X(i0, j1)], 2).reshape(-1, 4, 3); N = np.stack([Y(i0, a), Y(i1, a), Y(i1, b), Y(i0, b)], 2).reshape(-1, 4, 3)
    c = np.where(g > 0, .16, 1.)[:, None] * np.ones((1, 3)); c = np.c_[c, np.ones(len(c))] * (np.ones(4) if C is None else np.r_[C, 1][:4]); c = np.stack([c[i0], c[i1], c[i1], c[i0]], 1); Q(n, m, P, np.repeat(c[:, None], q, 1).reshape(-1, 4, 4), nrm(N))
def end(n, m, p, o, prof, d):
    """Close the end of a moulding: the profile as a flat plate that looks along d."""
    P = np.array([[p[0] + o[0] * x, p[1] + o[1] * x, z] for x, z in prof]); k = len(P); add(n, m, P, np.tile([d[0], d[1], 0.], (k, 1)), np.asarray(prof, float), [[0, i, i + 1] for i in range(1, k - 1)])
def tape(n, K, p, o, a, b):
    """A strip of light that lies in a moulding between a = (distance, height) on the outside and b on the wall side; it shines upwards. One connected piece is one lamp."""
    p, o = np.asarray(p, float), np.asarray(o, float); a, b = np.array(a, float), np.array(b, float); c = lambda q, h=0: np.c_[p + o * q[0], np.full(len(p), q[1] + h)]; w = nrm(np.array([b[1] - a[1], a[0] - b[0]])); N = np.c_[o * w[0], np.full(len(p), w[1])]
    for m, h, s in ((K, 0, 1), ("black", -.012, -1)): x, y = c(a, h), c(b, h); Q(n, m, np.stack([x[:-1], x[1:], y[1:], y[:-1]], 1), None, s * np.stack([N[:-1], N[1:], N[1:], N[:-1]], 1))
def arc(c, a0, a1, k, at=(0, 0)): a = np.radians(np.linspace(a0, a1, k + 1)); d = np.c_[np.cos(a), np.sin(a)]; return np.array(at) + d * c, d
RC = .34      # radius of the round corners in the plane of the wall
def around(c=RC, k=4, L=3.0, joint=True):
    """Plan of a corner piece: from (0, L) down to the corner and on to (L, 0)."""
    q, d = arc(c, 180, 270, k, (c, c)); return seam(np.r_[[[0, L]], q, [[L, 0]]], np.r_[[[-1, 0]], d, [[0, -1]]], [joint] + [False] * (k + 1) + [joint])
TR = .17      # radius of the round corner where a moulding turns into a slot
def turn_in(): return arc(TR, 270, 360, 3, (15 - TR, TR))
def drawn(p, o, s, J=()): p, o = np.asarray(p, float), np.asarray(o, float); return seam(p - o * np.asarray(s, float)[:, None], o, [i in J for i in range(len(p))])
def ring(S=0.0, T_=1.0):
    """Plan of a shaft's three open sides, with a joint every 3 m. At both ends the moulding turns into the slot and dies into its wall: over the length T_ it draws back by S."""
    q, d = arc(RC, 90, 180, 4, (RC, 9 - RC)); e, f = arc(RC, 180, 270, 4, (RC, RC)); g, h = turn_in(); return drawn(np.r_[[[3 + T_, 9], [3, 9]], q, [[0, 6], [0, 3]], e, [[3, 0], [6, 0], [9, 0], [12, 0]], g, [[15, TR + T_]]], np.r_[[[0, 1]] * 2, d, [[-1, 0]] * 2, f, [[0, -1]] * 4, h, [[1, 0]]], [S] + [0] * 21 + [S], (1, 7, 8, 14, 15, 16, 17))
line = lambda a, b, o, J=(), k=1: seam(np.linspace(a, b, k + 1), np.tile(np.array(o, float), (k + 1, 1)), [i in J for i in range(k + 1)])
BAND = [(0, -.185), (.29, -.13), (.385, -.08), (.42, -.015), (.42, .17), (.405, .20), (.325, .20), (.375, .165), (.375, -.045), (0, -.045)]; BT = ((.335, -.015), (.245, -.03))
BRIM = [(0, -.28), (.69, -.09), (.785, -.055), (.80, -.015), (.80, .175), (.785, .20), (.70, .20), (.76, .165), (.76, -.02)]; BRIM_END = BRIM[:6] + [(0, .20)]; CT = ((.735, .015), (.61, .0))
SH = .14; LEDGE = [(x - SH, z) for x, z in BAND]; LT = tuple((x - SH, z) for x, z in BT)      # the ledge of a slot wall is the cornice of the front, drawn back
def slot_lamps(n, K, K2):
    """Lamps on the ledges of the two slot walls, only on the half next to the lantern, so a slot is dark at the street and brightens towards its light. The lip hides them from below."""
    tape(n, K, [[15, 5.1], [15, 8.8]], [[1, 0]] * 2, *LT); tape(n, K2, [[8.1, 9], [11.7, 9]], [[0, 1]] * 2, *LT)
def front_lamps(n, t, K=WASH, z=0.0, stop=.34, bays=None):
    """Lamps in a moulding along the straight parts of the open sides."""
    t = [(d, h + z) for d, h in t]
    for a, b in bays or ((1.05, 5.1), (5.2, 9.7), (9.8, 15 - stop)): tape(n, K, [[a, 0], [b, 0]], [[0, -1]] * 2, *t)
    for a, b in ((1.05, 4.45), (4.55, 7.95)): tape(n, K, [[0, a], [0, b]], [[-1, 0]] * 2, *t)
    tape(n, K, [[1.05, 9], [3 - stop, 9]], [[0, 1]] * 2, *t)
def corner_lamp(n, t, K, xf=None, z=0.0): q, d = arc(RC, 180, 270, 4, (RC, RC)); with_xf(n, xf, lambda m: tape(m, K, np.r_[[[0, .98]], q, [[.98, 0]]], np.r_[[[-1, 0]], d, [[0, -1]]], *[(a, h + z) for a, h in t]))
def pier(n, x, z0, z1, xf=None, C=(1, 1, 1, 1), d=.16, w=.15, flank=""):
    """A pier in drums, one per floor. flank "X": the last pier of a wall, flush with its end."""
    s = [(x - w, .01), (x - w, -d + .03), (x - w + .03, -d), (x + w - .03, -d), (x + w, -d + .03), (x + w, .01)] if not flank else [(x - w, .01), (x - w, -d + .03), (x - w + .03, -d), (x + .13 - .03, -d), (x + .13, -d + .03), (x + .13, .10), (x - .055, .10)]; k = max(int(round((z1 - z0) / H)), 1); e = np.linspace(z0, z1, k + 1); s = np.array(s, float); t = np.diff(s, axis=0); f = nrm(np.stack([t[:, 1], -t[:, 0], 0 * t[:, 0]], 1)); a, b = f.copy(), f.copy()
    for i in (1, 2, 3, 4): v = nrm(f[i] + f[i - 1]) if i in (2, 3) else None; v is None or (a.__setitem__(i, v), b.__setitem__(i - 1, v))
    with_xf(n, xf, lambda m: [Q(m, CER, np.stack([np.c_[s[:-1], np.full(len(t), u + .007)], np.c_[s[1:], np.full(len(t), u + .007)], np.c_[s[1:], np.full(len(t), v - .007)], np.c_[s[:-1], np.full(len(t), v - .007)]], 1), fired(np.tile(C, (len(t), 1)), [0, 0, 1, 1]), np.stack([a, b, b, a], 1) + WOB[0].normal(0, .010, 3)) for u, v in zip(e[:-1], e[1:])]); flank and with_xf(n, xf, lambda m: bx(m, "black", x - w + .02, x + .11, -d + .02, .09, z0, z1, "xXy"))      # a dark core, so that no light shines through the joints
def column(n, z0, z1, r, xf=None, fl=5, seg=4):
    """The round corner column with flutes, in drums one floor high, for the corner at (0, 0)."""
    t = np.linspace(0, 1, seg + 1); a = np.radians(270 - 90 * (np.arange(fl)[:, None] + t[None]) / fl); R = .50 - .022 * (1 - (2 * t - 1) ** 2) ** .7; p = np.stack([RC + R * np.cos(a), RC + R * np.sin(a)], 2); g = np.gradient(p, axis=1); N = nrm(np.stack([-g[..., 1], g[..., 0]], 2)); out = np.stack([np.cos(a), np.sin(a)], 2); N = np.where((N * out).sum(2, keepdims=True) < 0, -N, N)
    e = np.array([[[.50, .01], [.50, -.13]], [[.50, -.13], [.47, -.16]], [[.47, -.16], [RC, -.16]]]); e = np.concatenate([e, e[:, ::-1, ::-1]]); A0, A1 = np.concatenate([p[:, :-1].reshape(-1, 2), e[:, 0]]), np.concatenate([p[:, 1:].reshape(-1, 2), e[:, 1]]); ne = nrm(np.stack([e[:, 1, 1] - e[:, 0, 1], e[:, 0, 0] - e[:, 1, 0]], 1)); ne = np.where((ne * (e.mean(1) - RC)).sum(1, keepdims=True) < 0, -ne, ne); N0, N1 = np.concatenate([N[:, :-1].reshape(-1, 2), ne]), np.concatenate([N[:, 1:].reshape(-1, 2), ne]); k = len(A0); m = max(int(round((z1 - z0) / H)), 1); zs = np.linspace(z0, z1, m + 1); v3 = lambda q, z: np.c_[q, np.full(k, z)]
    with_xf(n, xf, lambda o: [Q(o, CER, np.stack([v3(A0, u + .007), v3(A1, u + .007), v3(A1, v - .007), v3(A0, v - .007)], 1), fired(np.tile(glaze(r, 1), (k, 1)), [0, 0, 1, 1]), np.stack([v3(N0, 0), v3(N1, 0), v3(N1, 0), v3(N0, 0)], 1) + WOB[0].normal(0, .010, 3)) for u, v in zip(zs[:-1], zs[1:])])
    q, d = arc(.45, 180, 270, 3, (RC, RC)); q = np.r_[[[-.11, .47]], q, [[.47, -.11]]]; with_xf(n, xf, lambda o: Q(o, "black", np.stack([np.c_[q[:-1], np.full(5, z0)], np.c_[q[1:], np.full(5, z0)], np.c_[q[1:], np.full(5, z1)], np.c_[q[:-1], np.full(5, z1)]], 1)))

# ---- green and furniture
def rosette(n, m, at, r, k, L, w, el=(20, 75), droop=.35, C=(1, 1, 1), sink=0):
    """Plants whose leaves spring from the points at: k leaves each, folded along the middle, two triangles a leaf. sink: how far the middle of a leaf follows its tip down; 0 gives broad, arched blades, .4 narrow ones."""
    at = np.repeat(np.atleast_2d(np.asarray(at, float)), k, 0); q = len(at); a = np.arange(q) * 2.39996 + r.uniform(0, .7, q); e = np.radians(r.uniform(*el, q)); l = L * r.uniform(.65, 1.2, q)[:, None]; u = np.c_[np.cos(a), np.sin(a), 0 * a]; d = u * np.cos(e)[:, None] + np.c_[0 * a, 0 * a, np.sin(e)]; s = np.c_[-np.sin(a), np.cos(a), 0 * a]; up = nrm(np.cross(d, s) * np.where(np.cross(d, s)[:, 2:] < 0, -1, 1)); f = np.cos(e)[:, None]
    tip = at + d * l - [0, 0, 1] * l * droop * f; mid = at + d * l * .52 - [0, 0, 1] * l * droop * f * sink; A_, B_ = mid + s * l * w * .5 + up * l * w * .16, mid - s * l * w * .5 + up * l * w * .16; V = np.stack([at, A_, tip, at, tip, B_], 1).reshape(-1, 3); n0, n1 = [nrm(np.cross(x - at, y - at)) for x, y in ((A_, tip), (tip, B_))]; n0, n1 = [v * np.where((v * up).sum(1, keepdims=True) < 0, -1, 1) for v in (n0, n1)]
    g = r.uniform(.6, 1.5, q)[:, None] * np.array(C) * np.stack([r.uniform(.85, 1.3, q), np.ones(q), r.uniform(.7, 1.1, q)], 1); c = np.stack([g * .45, g, g * 1.25, g * .45, g * 1.25, g], 1).reshape(-1, 3); i = np.arange(q)[:, None] * 6; add(n, m, V, np.stack([n0] * 3 + [n1] * 3, 1).reshape(-1, 3), V[:, :2], np.concatenate([i + [0, 1, 2], i + [3, 4, 5]]), c)
def green():
    """The planting of one bed, 5.4 x 1.2 m, soil at z = 0: broad leaves, low cushions and grass, all rooted, and three low lamps under hats."""
    r = np.random.default_rng(60); n = A + "green"; P = lambda k: np.c_[r.uniform(-2.65, 2.65, k), r.uniform(-.55, .55, k), np.full(k, -.02)]
    rosette(n, "leaf_dark", P(18), r, 9, .46, .42, (25, 70), .45); rosette(n, "leaf", P(19), r, 9, .28, .58, (15, 80), .2, (1.1, 1, .9)); rosette(n, "leaf", P(17), r, 12, .62, .055, (48, 86), .30, (1.7, 1.25, 1.0)); rosette(n, "moss", P(13), r, 6, .26, .75, (5, 60), .1)
    for x, y in ((-1.8, .3), (.1, -.25), (1.9, .28)): bx(n, "bronze_dark", x - .012, x + .012, y - .012, y + .012, 0, .42, "xXyY"); lathe(n, "bronze_dark", [(.115, .405), (.10, .43), (.0, .455)], 8, T(x, y, 0), crease=80); a = np.arange(8) / 8 * TAU; add(n, "L27g", np.r_[np.c_[x + .085 * np.cos(a), y + .085 * np.sin(a), np.full(8, .40)], [[x, y, .40]]], np.tile([0, 0, -1.], (9, 1)), np.zeros((9, 2)), [[(s + 1) % 8, s, 8] for s in range(8)])
def bed(n, x0, x1, y0, y1, z0, z1, k=.14):
    """A raised bed: stone sides, a kerb one can sit on, soil a hand below it."""
    bx(n, "pale", x0, x1, y0, y1, z0, z1, "xXyY"); [bx(n, "pale", *b, z1, z1, "Z") for b in ((x0, x1, y0, y0 + k), (x0, x1, y1 - k, y1), (x0, x0 + k, y0 + k, y1 - k), (x1 - k, x1, y0 + k, y1 - k))]; bx(n, "soil", x0 + k, x1 - k, y0 + k, y1 - k, z1 - .06, z1 - .06, "Z")
def tub(n, x, y, z, r, s=1.0):
    """A dragon tree in a stone tub: three bare stems of different height, each with a tuft of narrow, arching leaves."""
    c, b = ("blackstone", "charcoal") if r.random() < .4 else ("pale", "soil"); q = .19 * s; lathe(n, c, [(q * .80, z), (q * 1.05, z + .40 * s)], 8, T(x, y, 0)); lathe(n, "soil", [(q * 1.04, z + .39 * s), (0, z + .37 * s)], 8, T(x, y, 0)); a0 = r.uniform(0, TAU); m = "leaf" if r.random() < .6 else "leaf_dark"
    for i, h in enumerate((r.uniform(1.12, 1.30), r.uniform(.84, .98), r.uniform(.60, .72))): a = a0 + i * 2.1 + r.uniform(-.3, .3); d = np.array([np.cos(a), np.sin(a), 0]); p = np.array([[0, 0, .34], [0, 0, .34 + (h - .34) * .5], [0, 0, h]]) * s + np.outer([.02, .07, .13], d) * s + [x, y, z]; tube(n, "bark", p, .012 * s, 3); rosette(n, m, p[2:], r, 18 - 2 * i, .37 * s, .105, (-25, 84), .45, sink=.43)
def slabs(n, m, x0, x1, y0, y1, z, s, r, C=(1, 1, 1), holes=(), ro=1):
    """A stone floor laid in slabs with dark joints; holes: rectangles that are left out because something stands there; ro: under 1 the stone is honed or polished, every slab a little differently."""
    i, j = max(int(round((x1 - x0) / s)), 1), max(int(round((y1 - y0) / s)), 1); a, b = (x1 - x0) / i, (y1 - y0) / j; u, v = [w.ravel() for w in np.meshgrid(x0 + np.arange(i) * a, y0 + np.arange(j) * b, indexing="ij")]; k = np.ones(len(u), bool)
    for h in holes: k &= ~((u >= h[0] - .01) & (u + a <= h[1] + .01) & (v >= h[2] - .01) & (v + b <= h[3] + .01))
    u, v = u[k], v[k]; g = .004; t = r.uniform(.90, 1.09, (len(u), 1)) * np.array(C); Q(n, m, np.stack([np.c_[u + g, v + g, 0 * u + z], np.c_[u + a - g, v + g, 0 * u + z], np.c_[u + a - g, v + b - g, 0 * u + z], np.c_[u + g, v + b - g, 0 * u + z]], 1), np.c_[t, r.uniform(.7, 1.3, len(u)) * ro]); bx(n, "charcoal", x0, x1, y0, y1, z - .008, z - .008, "Z")
def chair(n, x, y, z, yaw, C=(1, 1, 1)):
    """A low cedar armchair on slim legs, seat and back cushioned, the back raked; it looks to -Y."""
    def make(m):
        [bx(m, "cedar", a - .022, a + .022, b - .022, b + .022, 0, h, "xXyY") for a in (-.30, .30) for b, h in ((-.27, .56), (.27, .56))]; [bx(m, "cedar", a - .032, a + .032, -.30, .32, .56, .585, "xXyYZ") for a in (-.30, .30)]; bx(m, "cedar", -.28, .28, -.27, .29, .27, .31, "yYXx"); pillow(m, "fabric_warm", -.265, .265, -.29, .24, .31, .44, .045, C); with_xf(m, chain(T(0, .25, .40), R("x", 80)), lambda q: pillow(q, "fabric_warm", -.265, .265, 0, .44, -.02, .10, .04, C)); with_xf(m, chain(T(0, .27, .34), R("x", 80)), lambda q: bx(q, "cedar", -.28, .28, 0, .48, -.05, -.022, "zXxY"))
    with_xf(n, chain(T(x, y, z), R("z", yaw)), make)
def globe(n, m, c, r, k=12, h=6): a = np.linspace(-np.pi / 2, np.pi / 2, h); lathe(n, m, np.c_[r * np.cos(a), r * np.sin(a)], k, T(*c), crease=80)

# ---- the loggia: ceramic vessel, cedar floor, glass rail with bronze handrail, bronze sliding doors
def cup(l=.075, r=.075, b=.20, t=.075, rt=.34):
    """Rings of one vessel: a joint 24 mm wide, a soft edge, the face, the thin lip, the flank that grows thicker towards the room."""
    f = lambda e, *q: [max(e + d, v) for d, v in q]; L, R_, T_ = f(l, (.095, .17), (.14, .235), (.16, .275)), f(r, (.095, .17), (.14, .235), (.16, .275)), f(t, (.02, .148), (.03, .168), (.035, .180))
    return [(.012, .012, .012, .012, .006, .006, .035), (.028, .028, .028, .028, .014, .014, 0), (l, r, b, t, .085, rt, 0), (l + .019, r + .019, b + .022, t + .012, .080, rt, .026), (L[0], R_[0], b + .025, T_[0], .075, rt + .09, .18), (L[1], R_[1], b + .028, T_[1], .07, rt + .12, .55), (L[2], R_[2], b + .030, T_[2], .06, rt + .08, 1.70)]
def rail(n, x0, x1, y=.16, z=.255):
    pane(n, x0 + .02, x1 - .02, y, z + .02, z + 1.0); bx(n, "bronze", x0, x1, y - .025, y + .025, z + 1.06, z + 1.10, "yYzZ"); bx(n, "bronze_dark", x0, x1, y - .02, y + .02, z, z + .055, "yYZ")
    for x in (x0 + (x1 - x0) * .22, x1 - (x1 - x0) * .22): bx(n, "bronze", x - .008, x + .008, y - .01, y + .01, z + .98, z + 1.07, "yxX")
def doors(n, x0, x1, y, z0=.255, z1=2.90, bays=2):
    e = np.linspace(x0, x1, bays + 1); [pane(n, a, b, y + .02, z0, z1) for a, b in zip(e[:-1], e[1:])]
    for i, x in enumerate(e): w = .035 if 0 < i < bays else .03; c = np.clip(x, x0 + w, x1 - w); bx(n, "bronze_dark", c - w, c + w, y - .06, y + .01, z0, z1, "yxX")
    bx(n, "bronze_dark", x0, x1, y - .06, y + .01, z1 - .06, z1, "yz"); bx(n, "bronze_dark", x0, x1, y - .06, y + .01, z0, z0 + .05, "yZ")
P_, T4 = .17, .19      # how far the ceramic face reaches beside a pier, and under a cornice
def backing(n, x, z0, z1, xf=None): with_xf(n, xf, lambda m: bx(m, "black", x - .03, x + .03, .055, .055, z0, z1, "y"))
def flat(n, nx, r, tall=False):
    """Loggias for a wall nx bays wide and four floors high, with piers every second bay and the cornice at its foot. tall: two storeys to a loggia."""
    h = 2 * H if tall else H; nz = 2 if tall else 4; rt = .62 if tall else .34; kt = 6 if tall else 4; one = nx == 1
    for left in (True, False):
        if one and not left: break
        xs = [0] if one else np.arange(0 if left else 1, nx, 2); l, q = (P_, P_) if one else (P_, .075) if left else (.075, P_)
        for top in (False, True): at = [[i * W, 0, j * h] for i in xs for j in ([nz - 1] if top else range(nz - 1))]; c = cup(l, q, t=T4 if top else .075, rt=rt); vessel(n, CER, at, c[:5] + c[6:], h=h, kt=kt, C=glaze(r, len(at)), lip=2)
    for i in range(1, nx): backing(n, i * W, 0, U)
    for j in range(1, nz): bx(n, "black", 0, nx * W, .057, .057, j * h - .03, j * h + .03, "y")
    for i in range(nx):
        for j in range(nz):
            x, z = i * W, j * h; bx(n, "cedar", x + .1, x + (2.9 if one or i < nx - 1 else 2.81), .06, 1.72, z + .2, z + .255, "yZ", [r.uniform(.8, 1.15)] * 3); rail(n, x + .155, x + 2.845, .16, z + .255); doors(n, x + .27, x + 2.73, 1.72, z + .255, z + h - .175 - (.03 if j == nz - 1 else 0))
            if tall: bx(n, "bronze_dark", x + .27, x + 2.73, 1.64, 1.73, z + H - .10, z + H + .10, "yzZ")
    run(n, CER, line([0, 0], [W, 0], [0, -1], range(2), 1) if one else seam([[0, 0], [3, 0], [6, 0], [9, 0], [12 - TR, 0]], [[0, -1]] * 5, [True] * 5), BAND, glaze(r, 1)[0][:3])
    for x in ([0, 3] if one else np.arange(0, nx * W, 6)): pier(n, x, -.04, U - .10, C=glaze(r, 1)[0])
    if not one: pier(n, nx * W, -.04, U - .10, C=glaze(r, 1)[0], flank="X")
def glow(n, x0, x1, z, K=WASH):
    """The lamp in the foot of the rail: it shines up into the vessel, a bronze plate hides it from outside."""
    f = z + .255; Q(n, K, [[[x0, .205, f + .075], [x1, .205, f + .075], [x1, .275, f + .030], [x0, .275, f + .030]]]); bx(n, "bronze_dark", x0 - .02, x1 + .02, .188, .198, f, f + .10, "yY"); bx(n, "bronze_dark", x0 - .02, x1 + .02, .188, .258, f + .088, f + .10, "yYzZ"); bx(n, "black", x0, x1, .20, .28, f + .022, f + .022, "z")

# ---- rooms: real walls, floors, furniture and lamps one can point at; nothing glows but the lamps
WALL = [("white", None), ("pale", None), ("white", (1, .95, .88)), ("white", (.80, .86, .92)), ("celadon", (.9, .9, .9)), ("cedar", None)]
TURNS = {}; HOME = {}; FREE = {}      # pack -> places in its loggias where nothing stands: somebody may lean on the rail there
def lamp_down(n, m, x, y, z, w, d): Q(n, m, [[[x - w, y - d, z], [x - w, y + d, z], [x + w, y + d, z], [x + w, y - d, z]]])
def kelv(r): return int(r.choice([27, 30, 35], p=[.08, .36, .56]))
def drape(n, r, a, b, y, f, c, s, m, C=None):
    """A pleated curtain over the share s of the doors."""
    side = r.random() < .5; e0, e1 = (a, a + s * (b - a)) if side else (b - s * (b - a), b); k = max(int((e1 - e0) / .165), 4); u = np.linspace(e0, e1, k + 1); v = y + .035 * (-1.) ** np.arange(k + 1); o = np.full(k, f); t = np.full(k, c); Q(n, m, np.stack([np.stack([u[:-1], v[:-1], o], 1), np.stack([u[1:], v[1:], o], 1), np.stack([u[1:], v[1:], t], 1), np.stack([u[:-1], v[:-1], t], 1)], 1), C)
def outfit(n, r, a, b, z, white):
    """What stands in a loggia between x = a and x = b."""
    q = z + .255; m = (a + b) / 2; TURNS.setdefault(n, r.random()); t = TURNS[n] = (TURNS[n] + .618) % 1; t = .17 + .83 * t if white else t
    if t < .17 and not white: bx(n, "pale" if r.random() < .6 else "charcoal", a + .1, b - .1, .28, .56, q, q + .40, "xXyYZ"); p = np.c_[np.linspace(a + .30, b - .30, 6), r.uniform(.36, .46, 6), np.full(6, q + .40)]; rosette(n, "leaf", p[::2], r, 9, .38, .44, (10, 75), .5); rosette(n, "leaf_dark", p[1::2], r, 8, .50, .11, (40, 85), .4, (1.4, 1.2, 1))
    elif t < .33: tub(n, a + .42 if r.random() < .5 else b - .42, 1.0, q, r, r.uniform(1.15, 1.45))
    elif t < .47: x = m + r.uniform(-.4, .4); c = [r.uniform(.5, 1.3)] * 3; [chair(n, x + s, 1.0, q, 25 * np.sign(s) + r.uniform(-12, 12), c) for s in (-.62, .62)]; bx(n, "white", x - .19, x + .19, .60, .98, q + .42, q + .45, "xXyYzZ"); bx(n, "cedar", x - .02, x + .02, .77, .81, q, q + .42, "xXyY")
    elif t < .59: s = a + .05 if r.random() < .5 else b - 1.30; k = 15; zs = np.linspace(q + .1, z + 2.70, k); [bx(n, "cedar_dark", s + u, s + u + .05, .30, .36, q + .03, z + 2.78, "xXy") for u in (0, 1.2)]; Q(n, "cedar", np.stack([np.tile([s + .05, .305, 0], (k, 1)), np.tile([s + 1.2, .305, 0], (k, 1)), np.tile([s + 1.2, .33, .10], (k, 1)), np.tile([s + .05, .33, .10], (k, 1))], 1) + zs[:, None, None] * np.array([0, 0, 1.]))      # a sliding screen of cedar slats
    else: FREE.setdefault(n, []).append((m, q))
    if white: glow(n, a + .40, b - .40, z)
def sofa(n, r, x, y, f, h):
    """A sofa that looks to the window: a low base, seat and back cushions."""
    m = ["fabric_warm", "fabric_dark", "pale", "fabric_red"][r.choice(4, p=[.4, .3, .26, .04])]; bx(n, m, x - h, x + h, y - .4, y + .42, f + .08, f + .27, "xXy"); k = 2 if h < 1 else 3; e = np.linspace(x - h, x + h, k + 1); [(pillow(n, m, a + .01, b - .01, y - .42, y + .22, f + .27, f + .45), pillow(n, m, a + .01, b - .01, y + .22, y + .42, f + .27, f + .84, .06)) for a, b in zip(e[:-1], e[1:])]
def pendant(n, m, x, y, z, c, s=1.0): lathe(n, m, [(0, z - .11 * s), (.15 * s, z - .07 * s), (.17 * s, z + .03 * s), (.03, z + .11 * s)], 10, T(x, y, 0), crease=80); bx(n, "black", x - .006, x + .006, y, y, z + .11 * s, c, "y")
def books(n, r, a, b, y, zs):
    [bx(n, "cedar_dark", a, b, y - .3, y, h, h + .03, "yZz") for h in zs]
    for h in zs[:-1]: e = np.sort(r.uniform(a, b, 6)); [bx(n, ["redclay", "white", "celadon", "charcoal", "fabric_warm"][r.integers(5)], u, v - .01, y - .24, y - .24, h + .03, h + .03 + r.uniform(.2, .34), "y") for u, v in zip(e[:-1:2], e[1::2])]
def picture(n, r, a, y, f): bx(n, "black", a - .53, a + .53, y - .04, y - .005, f + 1.12, f + 1.98, "xXyz"); Q(n, ["redclay", "celadon", "ceramic_blue", "gold", "charcoal"][r.integers(5)], [[[a - .48, y - .045, f + 1.17], [a + .48, y - .045, f + 1.17], [a + .48, y - .045, f + 1.93], [a - .48, y - .045, f + 1.93]]])
def room(n, r, x0, w, y0, y1, z, lit, K=27, white=(), dim=False, calm=False):
    """One room behind the doors, x0 to x0 + w; lit or dark, with what stands in its loggia. white: bays whose loggia lamp burns. calm: people are asleep, most curtains are drawn and nothing is spent on what lies behind them."""
    xa, xb, f, c = x0 + .05, x0 + w - (.155 if x0 + w > 3 else .05), z + .25, z + 2.92; shut = calm and not lit and r.random() < .78; wm, wc = WALL[r.choice(5 if lit else 6, p=[.46, .17, .17, .12, .08] if lit else [.36, .16, .16, .12, .08, .12])]; bm, bc = WALL[r.integers(5)] if r.random() < .3 else (wm, wc)
    if white: wm, wc, bm, bc = [(q, c_) if q in ("white", "pale") else ("white", (1, .96, .90)) for q, c_ in ((wm, wc), (bm, bc))][0] + [(q, c_) if q in ("white", "pale", "cedar") else ("pale", None) for q, c_ in ((bm, bc),)][0]      # behind a lit loggia no coloured wall: it is the mark by which one knows the copy again
    Q(n, ["oak", "pale", "cedar", "cedar_dark"][r.choice(4, p=[.42, .34, .10, .14])], [[[xa, y0, f], [xb, y0, f], [xb, y1, f], [xa, y1, f]]]); Q(n, "white", [[[xa, y0, c], [xa, y1, c], [xb, y1, c], [xb, y0, c]]]); Q(n, wm, [[[xa, y0, f], [xa, y1, f], [xa, y1, c], [xa, y0, c]], [[xb, y1, f], [xb, y0, f], [xb, y0, c], [xb, y1, c]]], wc); Q(n, bm, [[[xa, y1, f], [xb, y1, f], [xb, y1, c], [xa, y1, c]]], bc)
    if not lit and not calm and r.random() < .20: u = r.uniform(xa + .1, xb - 1.0); bx(n, light(K, "b"), u, u + .85, y1 - .012, y1 - .012, f + .01, f + 2.1, "y")
    if lit and not white and not calm and r.random() < .5: HOME.setdefault(n, []).append((x0 + (1.5 if w < 4 else r.choice([1.6, 4.4])) + r.uniform(-.35, .35), f))      # somebody may stand by this window
    D = y1 - y0; hi = r.random() < .62; L = lambda l: light(K, "g" if hi else "f"); cx = (xa + xb) / 2; kind = -1 if not lit else 3 if dim else r.choice(6, p=[.24, .24, .18, .14, .10, .10]); hi = hi and not dim
    if kind in (0, 4): [lamp_down(n, L("g"), cx + dx, y0 + D * .45, c - .012, .24, .24) for dx in ((-1.4, 1.4) if w > 4 else (0,))]
    if kind == 1: p = [cx + r.uniform(-.4, .4), y0 + D * .5, f + 1.62]; pendant(n, L("g"), *p, c); bx(n, "cedar", p[0] - .8, p[0] + .8, p[1] - .42, p[1] + .42, f + .70, f + .74, "xXyYzZ"); [bx(n, "cedar_dark", p[0] + s - .03, p[0] + s + .03, p[1] - .3, p[1] + .3, f, f + .70, "xXyY") for s in (-.6, .6)]; [(bx(n, "fabric_dark", p[0] + s, p[0] + s + .4, p[1] - .85, p[1] - .45, f + .42, f + .46, "xXyZ"), bx(n, "fabric_dark", p[0] + s, p[0] + s + .4, p[1] - .87, p[1] - .84, f + .46, f + .82, "xXyYZ")) for s in (-.65, .25)]
    if kind == 2: [lamp_down(n, L("g"), cx + a * (xb - xa) * .3, y1 - .17, c - .02, .27, .045) for a in (-1, 0, 1)]      # a wall washed from above
    if kind == 3: x = xa + .45 if r.random() < .5 else xb - .45; y = y0 + D * .55; lathe(n, L("g"), [(.19, f + 1.32), (.13, f + 1.60)], 12, T(x, y, 0), crease=80); lathe(n, L("g"), [(0, f + 1.33), (.185, f + 1.33)], 12, T(x, y, 0)); bx(n, "brass", x - .01, x + .01, y, y + .02, f, f + 1.33, "yxX")
    if kind == 5: [bx(n, "white", xa, xb, y1 - .40, y1, f + a, f + b, "yzZ") for a, b in ((1.5, 2.25), (0, .9))]; [lamp_down(n, light(35, "g"), cx + a * (xb - xa) * .25, y1 - .20, f + 1.485, .16, .026) for a in (-1, 0, 1)]; lamp_down(n, L("f"), cx, y0 + D * .35, c - .012, .3, .08)
    elif (kind != 1 or w > 4) and not shut:
        q = min(y0 + D * .74, y1 - .5); sofa(n, r, cx + r.uniform(-.25, .25) * w / 3, q, f, .85 if w < 4 else 1.2)
        if r.random() < .55: picture(n, r, cx + r.uniform(-.4, .3) * w / 3, y1, f)
        else: books(n, r, *((xa + .1, xa + 1.3) if r.random() < .5 else (xb - 1.3, xb - .1)), y1, f + np.array([.5, .95, 1.4, 1.85]))
    for i in range(int(round(w / W))):      # curtains and blinds, door by door
        a, b = x0 + i * W + .28, x0 + i * W + 2.72; t = r.random(); v = i in white
        if shut: drape(n, r, a, b, y0 + .10, f, c, 1.0, LINEN if (i + int(z)) % 3 else SHEER, [r.uniform(.8, 1.05)] * 3)
        elif v: t < .86 and drape(n, r, a, b, y0 + .10, f, c, r.choice([.55, .8, 1.0], p=[.2, .3, .5]), LINEN)
        elif t < (.34 if lit else .55): drape(n, r, a, b, y0 + .10, f, c, r.choice([.25, .35, .5, 1.0], p=[.3, .3, .2, .2]), SHEER, [r.uniform(.75, 1.05)] * 3)
        elif t < (.46 if lit else .8): d = r.choice([.35, .6, 1.1, 1.9]); bx(n, "paper", a, b, y0 + .04, y0 + .04, c - d, c, "y"); bx(n, "bronze_dark", a, b, y0 + .03, y0 + .05, c - d - .03, c - d, "yz")
        outfit(n, r, a, b, z, v)
def duplex(n, r, x0, z, lit, K, white, glim=True):
    """A flat on two floors behind a loggia two storeys high: a gallery with books and a glass rail, under it the sofa, over the table three lamps on long cords."""
    xa, xb, f, c, g = x0 + .05, x0 + 2.95 - .09 * (x0 > 0), z + .25, z + 5.95, z + 3.05; y0, y1, yg = 1.78, 5.6, 3.7; wm, wc = WALL[r.choice(4, p=[.5, .2, .2, .1])]
    Q(n, "oak" if r.random() < .6 else "pale", [[[xa, y0, f], [xb, y0, f], [xb, y1, f], [xa, y1, f]]]); Q(n, "white", [[[xa, y0, c], [xa, y1, c], [xb, y1, c], [xb, y0, c]]]); Q(n, wm, [[[xa, y0, f], [xa, y1, f], [xa, y1, c], [xa, y0, c]], [[xb, y1, f], [xb, y0, f], [xb, y0, c], [xb, y1, c]], [[xa, y1, f], [xb, y1, f], [xb, y1, c], [xa, y1, c]]], wc)
    bx(n, "white", xa, xb, yg, y1, g - .22, g - .02, "yz"); bx(n, "oak", xa, xb, yg - .02, y1, g - .02, g, "yZ"); bx(n, "f_clear", xa, xb, yg + .03, yg + .03, g, g + 1.0, "y"); bx(n, "bronze", xa, xb, yg + .005, yg + .055, g + 1.05, g + 1.09, "yYzZ"); books(n, r, xa + .15, xb - .15, y1, g + np.array([.3, .75, 1.2, 1.65, 2.1])); sofa(n, r, (xa + xb) / 2 + r.uniform(-.1, .1), y1 - .75, f, .95); picture(n, r, (xa + xb) / 2 + r.uniform(-.5, .5), y1, f)
    L = light(K, "g"); cx = (xa + xb) / 2
    if lit: s = r.random() < .5; [pendant(n, L, cx + dx * (1 if s else -1), y0 + .95 + dy, f + h, c, .82) for dx, dy, h in ((-.42, 0, 2.0), (.05, .12, 2.65), (.45, -.06, 3.4))]; [lamp_down(n, light(K, "f"), cx + a, y1 - .20, g - .235, .3, .055) for a in (-.75, 0, .75)]; r.random() < .6 and lamp_down(n, light(K, "f"), cx, y1 - .55, c - .012, .4, .075)
    elif glim and r.random() < .4: lamp_down(n, light(K, "f"), cx, y1 - .20, g - .235, .4, .075)
    s = r.choice([.3, .5, 1.0], p=[.4, .3, .3]) if not white else r.choice([.5, 1.0], p=[.4, .6]); (white or r.random() < .7) and drape(n, r, x0 + .28, x0 + 2.72, y0 + .10, f, c, s, LINEN if white else SHEER); outfit(n, r, x0 + .28, x0 + 2.72, z, white)
def on_(k, v, p): return (k * .618034 + v * .377) % 1 < p      # who is at home: spread evenly, so that no pack is lit or dark by accident
N2, N1, NC, NG, ND = 8, 3, 4, 3, 3
BURN2 = {1: ((3, 1),), 6: ((1, 0), (2, 0), (2, 1)), 7: ((0, 1), (1, 1), (1, 0), (3, 1))}      # pack -> (floor, bay) of the loggias whose own lamp burns: never a full column, or the eye finds the copies
BURN1 = {2: (1, 2)}; BURNC = {2: (0, 1), 3: (1, 2, 3)}      # floors, for the single bays and the open corners
LIT1, LITC = ((0, 1, 3), (), (1,)), ((0, 2, 3), (), (1,), (0,))      # floors with a lamp in the room, single bays and open corners. Three of four: the dice of every copy (temper) then put some out. With every second floor the narrow fronts became ladders
def packs():
    """Rooms for 2 bays by 4 floors: 0 to 2 awake, 3 to 5 asleep (one lamp still burns in two of them), in 6 and 7 the lamps of some loggias burn, see BURN2. The same for the single bays (0 awake, 1 asleep, 2 with loggia lamps) and for the tall loggias (0 awake, 1 with loggia lamps, 2 asleep)."""
    for v in range(N2):
        r = np.random.default_rng(400 + v); n = f"{A}r2_{v}"; burn = BURN2.get(v, ()); calm = 3 <= v < 6; on = {3: (), 4: ((2, 1),), 5: ((0, 0),)}.get(v)
        for j in range(4):
            if r.random() < .40 and not calm: room(n, r, 0, 2 * W, 1.76, 5.4, j * H, on_(2 * j, v, .56), kelv(r), tuple(i for i in (0, 1) if (j, i) in burn))
            else: [room(n, r, i * W, W, 1.76, 4.9, j * H, (j, i) in on if calm else on_(2 * j + i, v, .30 if (j, i) in burn else .56), kelv(r), (0,) if (j, i) in burn else (), calm, calm) for i in (0, 1)]
    for v in range(N1): r = np.random.default_rng(500 + v); n = f"{A}r1_{v}"; [room(n, r, 0, W, 1.76, 2.94, j * H, j in LIT1[v], kelv(r), (0,) if j in BURN1.get(v, ()) else (), v == 1, v == 1) for j in range(4)]
    for v in range(ND): r = np.random.default_rng(540 + v); n = f"{A}rd_{v}"; [duplex(n, r, i * W, j * 2 * H, on_(2 * j + i, v, (.75, .25, 0)[v]), 35 if (i + j + v) % 3 == 0 else 30, v == 1 and i == 0, v != 2) for j in range(2) for i in range(2)]
# ---- corners. The piece fills x 0 to 3, y 0 to 3 and faces -Y and -X
TURN = chain(T(0, 3, 0), R("z", -90))      # from a piece that faces -Y to the same piece on the -X side
GC = 1.25
def corner_open(r):
    n = A + "corner"; g = glaze(r, 4); q = .50
    def rings(t): c = cup(q, P_, t=t); return c[:4] + [(q + .02, c[4][1], *c[4][2:5], .42, .16), (q + .02, c[5][1], *c[5][2:4], .07, .45, q + .02)]
    for t, js in ((.075, (0, 1, 2)), (T4, (3,))):
        at = [[0, 0, j * H] for j in js]; S_ = rings(t); vessel(n, CER, at, S_, C=g[list(js)], lip=2); vessel(n, CER, at, [(s[1], s[0], *s[2:]) for s in S_], C=g[list(js)], xf=TURN, lip=2)
    def lintel(m, sw):
        for j in range(4):
            q_ = rings(T4 if j == 3 else .075)[-1]; l, r_ = (q_[1], q_[0]) if sw else q_[:2]; o, _ = outline(l, r_, *q_[2:6], W, H, 2, 4); top = o[6:]; y = q_[6]; zt = H - q_[3]      # the points 6 to 10 and 11 to 15 are the two upper corners
            for c, i in ((W - r_, range(0, 4)), (l, range(5, 9))): V = np.array([[c, y, zt]] + [[o_[0], y, o_[1]] for o_ in top[list(i) + [i[-1] + 1]]]) + [0, 0, j * H]; add(m, CER, V, np.tile([0, 1., 0], (len(V), 1)), V[:, [0, 2]], [[0, a, a + 1] for a in range(1, len(V) - 1)], np.tile(g[j], (len(V), 1)))
    for xf in (None, TURN):
        with_xf(n, xf, lambda m: lintel(m, xf is not None))
        with_xf(n, xf, lambda m: [bx(m, "black", 0, 3, .057, .057, j * H - .03, j * H + .03, "y") for j in (1, 2, 3)])
        for j in range(4): with_xf(n, xf, lambda m: rail(m, .50, 2.85, .16, j * H + .255) if xf is None else rail(m, .15, 2.50, .16, j * H + .255))
    for j in range(4):
        z = j * H; e = 2.79; c = z + (2.879 if j == 3 else 2.931); Q(n, CER, [[[.5, .5, c], [.5, 2.95, c], [2.95, 2.95, c], [2.95, .5, c]], [[e, GC, z + .2], [e, .25, z + .2], [e, .25, z + 3], [e, GC, z + 3]], [[.25, e, z + .2], [GC, e, z + .2], [GC, e, z + 3], [.25, e, z + 3]]], g[j]); bx(n, "cedar", .08, 2.95, .08, 2.95, z + .2, z + .255, "Zxy", [r.uniform(.8, 1.15)] * 3)
        f = z + .255; pane(n, GC, 2.93, GC, f, c); with_xf(n, TURN, lambda m: pane(m, 3 - 2.93, 3 - GC, GC, f, c))      # panes that meet edge to edge, a slim door in one of them, tracks sunk into floor and soffit
        for m, a, b in (("bronze_dark", f, f + .03), (CER, c - .03, c)): bx(n, m, GC - .02, 2.93, GC - .02, GC + .02, a, b, "yzZ"); bx(n, m, GC - .02, GC + .02, GC, 2.93, a, b, "xzZ")
        [bx(n, "bronze_dark", x - .02, x + .02, GC - .03, GC + .01, f, c, "yxX") for x in (2.0, 2.81)]; bx(n, "bronze", 2.055, 2.075, GC - .06, GC - .045, f + .85, f + 1.35, "xXyzZ")
    column(n, -.04, U - .10, r); run(n, CER, around(), BAND, g[0][:3])
def corner_rooms():
    """Open corners. 0 awake, 1 asleep; in 2 and 3 the loggia lamps burn on all four floors. The rooms are lit from their back wall; a single globe hangs in one of eight."""
    for v in range(NC):
        r = np.random.default_rng(600 + v); n = f"{A}rc_{v}"
        for j in range(4):
            z = j * H; f, c = z + .26, z + 2.885; lit = j in LITC[v]; K = kelv(r); m, C = WALL[r.integers(3)]; a, b = GC + .02, 2.93; burn = j in BURNC.get(v, ()); Q(n, m, [[[b, b, f], [b, a, f], [b, a, c], [b, b, c]], [[a, b, f], [b, b, f], [b, b, c], [a, b, c]]], C); hang = (v == 0 and j == 0) or (v == 2 and j == 2)
            if lit and hang: globe(n, light(K, "f"), [2.0, 2.1, f + 1.72], .16, 16, 8); bx(n, "black", 1.996, 2.004, 2.1, 2.1, f + 1.88, c, "y")
            elif lit: [lamp_down(n, light(K, "g"), x, 2.80, c - .012, .22, .04) for x in (1.75, 2.45)]
            shut = (3 if v == 1 and j % 2 else 1 if j % 2 else 2) if v == 1 or (v > 1 and not lit) else 1 if v == 2 or (v == 0 and j == 3) else 0; C_ = [r.uniform(.8, 1.05)] * 3      # curtains: 1 on one side, 2 on the other, 3 on both
            if shut & 1: drape(n, r, GC + .06, 2.88, GC + .10, f, c, 1.0, LINEN, C_)
            if shut & 2: with_xf(n, TURN, lambda m_: drape(m_, r, .12, 3 - GC - .06, GC + .10, f, c, 1.0, LINEN, C_))
            if shut != 3: C_ = [r.uniform(.5, 1.2)] * 3; q = ["fabric_warm", "pale", "fabric_dark"][r.integers(3)]; bx(n, "cedar", 1.36, 2.92, 2.12, 2.92, f, f + .22, "xXyY"); pillow(n, q, 1.36, 2.92, 2.12, 2.92, f + .22, f + .44, .05, C_); [pillow(n, "white" if k else q, x, x + .46, 2.64, 2.88, f + .44, f + .84, .07, C_) for k, x in enumerate((1.42, 1.94, 2.44))]      # a daybed along the back wall
            if shut != 3 and r.random() < .7: q = r.uniform(.45, .8); g = f + 1.62; bx(n, "black", 1.62, 1.65 + q, 2.905, 2.93, g - .38, g + .38, "xXyz"); bx(n, ["celadon", "fabric_red", "white", "ceramic_blue"][r.integers(4)], 1.66, 1.61 + q, 2.90, 2.90, g - .34, g + .34, "y")
            t = (j * .618 + v * .31 + .2) % 1
            if t < .45: tub(n, .98, .98, f, r, r.uniform(1.2, 1.5))
            elif t < .85: chair(n, .92, .98, f, r.uniform(-65, -25), [r.uniform(.5, 1.3)] * 3); t < .65 and chair(n, 2.15, .80, f, r.uniform(-30, 20), [r.uniform(.5, 1.3)] * 3)
            else: FREE.setdefault(n, []).append((1.7, f))
            if burn and j == 0: corner_lamp(n, BT, SOFT)
            if burn: glow(n, .98, 2.40, z); with_xf(n, TURN, lambda m: glow(m, .60, 2.02, z))
def blocks(n, p, o, z0, rows, h, gap=.013, tilt=.45, r=None):
    """A wall of glass blocks in a pale net. p: column edges (c + 1, 2), o: outward directions there. Each block is two triangles whose normals bulge like a cushion."""
    p, o = np.asarray(p, float), np.asarray(o, float); c = len(p) - 1; e = nrm(p[1:] - p[:-1]); i, j = [v.ravel() for v in np.meshgrid(np.arange(c), np.arange(rows), indexing="ij")]; t = np.c_[e, np.zeros(c)][i]; oz = np.zeros(len(i)); up = np.array([0, 0, 1.]); a, b = np.c_[p[i], z0 + j * h] + t * gap, np.c_[p[i + 1], z0 + j * h] - t * gap; na, nb = np.c_[o[i], oz], np.c_[o[i + 1], oz]; lo, hi = up * gap, up * (h - gap)
    V = np.stack([a + lo, b + lo, b + hi, a + hi], 1); N = np.stack([na - t * tilt - up * tilt, nb + t * tilt - up * tilt, nb + t * tilt + up * tilt, na - t * tilt + up * tilt], 1); k = len(i); q = np.arange(k)[:, None] * 4; g = 1 + r.normal(0, .06, (k, 1)); add(n, BLOCK, V.reshape(-1, 3), nrm(N.reshape(-1, 3)), V.reshape(-1, 3)[:, [0, 2]], np.concatenate([q + [0, 1, 2], q + [0, 2, 3]]), np.repeat(np.c_[np.clip(g, .8, 1.15) * [1, 1, 1], r.uniform(.4, 2.0, k)], 4, 0))
    w = gap + .006; bk = -.015; pp = p + o * bk; tt = nrm(np.gradient(p, axis=0)); l3, r3 = pp - tt * w, pp + tt * w; z1 = z0 + rows * h; col = lambda u, z: np.c_[u, np.full(len(u), z)]; Q(n, "pale", np.stack([col(l3, z0), col(r3, z0), col(r3, z1), col(l3, z1)], 1))
    s = np.r_[0, 1 + np.flatnonzero((np.abs(np.diff(o, axis=0)).sum(1)[1:] > 1e-6) | (np.abs(np.diff(o, axis=0)).sum(1)[:-1] > 1e-6)), c]; s = np.unique(s); [Q(n, "pale", np.stack([col(pp[s[:-1]] - o[s[:-1]] * .001, z - w), col(pp[s[1:]] - o[s[1:]] * .001, z - w), col(pp[s[1:]] - o[s[1:]] * .001, z + w), col(pp[s[:-1]] - o[s[:-1]] * .001, z + w)], 1)) for z in z0 + np.arange(rows + 1) * h]
def round_corner(d, R_=.9, nl=7, na=4):
    """Column edges and outward directions of the rounded corner, set back by d: from the -X side round to the -Y side (anticlockwise from above)."""
    s = np.linspace(3 - .07, R_, nl + 1); a = np.radians(np.linspace(180, 270, na + 1)); p = np.concatenate([np.c_[np.full(nl, d), s[:-1]], np.c_[R_ + (R_ - d) * np.cos(a), R_ + (R_ - d) * np.sin(a)], np.c_[s[:-1][::-1], np.full(nl, d)]]); o = np.concatenate([np.tile([-1., 0], (nl, 1)), np.c_[np.cos(a), np.sin(a)], np.tile([0, -1.], (nl, 1))]); return p, o
def corner_glass(r):
    n = A + "gcorner"; p, o = round_corner(.09); pb, ob = round_corner(0.0, na=6); pb[0, 1] = pb[-1, 0] = 3 - .012; s = np.r_[0, np.arange(7, 14), len(pb) - 1]; pb, ob = pb[s], ob[s]; pr = [(.12, .012), (.014, .012), (0, .028), (0, .264), (.014, .282), (.12, .295)]
    for j in range(4):
        z = j * H; blocks(n, p, o, z + .30, 9, (H - .30 - .02) / 9, r=r); g = glaze(r, 1)[0]
        for (d0, z0), (d1, z1) in zip(pr[:-1], pr[1:]): a, b = pb - ob * d0, pb - ob * d1; k = len(pb); dz, dd = z1 - z0, d1 - d0; q = nrm(np.c_[ob * dz, np.full(k, dd)]); c3 = lambda u, h: np.c_[u, np.full(k, z + h)]; P = np.stack([c3(a, z0)[:-1], c3(a, z0)[1:], c3(b, z1)[1:], c3(b, z1)[:-1]], 1); Q(n, CER, P, g, np.stack([q[:-1], q[1:], q[1:], q[:-1]], 1))
        for xf in (None, TURN): with_xf(n, xf, lambda m: bx(m, CER, *((2.83, 2.988) if xf is None else (.012, .17)), 0, .12, z + .29, z + 3.10, "xXy", g))
    run(n, CER, around(.9, 6), BAND, g[:3])
def glass_rooms():
    """Baths and winter gardens behind the glass blocks. Lit floors come in runs with dark ones between them: 0 has two, 1 none, 2 one. The light comes from behind a round mirror or from a shelf, never from a bare globe in the middle."""
    for v, on in enumerate(({0: 30, 1: 27}, {}, {2: 30})):
        r = np.random.default_rng(700 + v); n = f"{A}rg_{v}"
        for j in range(4):
            z = j * H; f, c = z + .27, z + 3.0; m, C = WALL[r.integers(4)]; a, b = .25, 2.95; Q(n, m, [[[b, b, f], [b, a, f], [b, a, c], [b, b, c]], [[a, b, f], [b, b, f], [b, b, c], [a, b, c]]], C); o = [[.9, .16], [b, .16], [b, b], [.16, b], [.16, .9], [.38, .38]]; pts = np.array(o, float)
            for h, m_, s in ((f, "pale", 1), (c, "white", -1)): add(n, m_, np.c_[pts, np.full(6, h)], np.tile([0, 0, float(s)], (6, 1)), pts, [[0, 1, 2], [0, 2, 3], [0, 3, 4], [0, 4, 5]])
            if j in on:
                K = light(on[j], "f"); u, h = r.uniform(1.0, 1.9), f + r.uniform(1.3, 1.6)      # a mirror with its lamp behind it, and a shelf with a lamp under it on the other wall
                bx(n, "chrome", u - .42, u + .42, 2.80, 2.83, h - .5, h + .5, "xXyzZ"); Q(n, K, [[[u + .36, 2.835, h - .44], [u - .36, 2.835, h - .44], [u - .36, 2.835, h + .44], [u + .36, 2.835, h + .44]]]); with_xf(n, chain(T(3.12, 0, 0), R("z", 90)), lambda q: (bx(q, "white", 1.1, 2.6, .17, .45, f + 1.72, f + 1.78, "YzZxX"), [lamp_down(q, K, x, .27, f + 1.715, .24, .045) for x in (1.5, 2.2)]))
            if r.random() < .6: tub(n, r.uniform(.95, 1.25), r.uniform(.95, 1.2), f, r, 1.75)
            else: pillow(n, "white", 1.0, 2.7, 1.15, 1.95, f, f + .58, .06); bx(n, "water", 1.09, 2.61, 1.24, 1.86, f + .585, f + .585, "Z")
# ---- fluted ceramic for the walls that face the slots, 9 m wide
WALLS = (chain(T(15, 0, 0), R("z", 90)), chain(T(12, 9, 0), R("z", 180)))      # both slot walls of a shaft: a piece that faces -Y from x = 0 to 9 goes there
FL = .45; HOLES = ((5.4, 6.3, .80, 2.60), (6.75, 8.55, 1.10, 2.60))      # a flute with its fillet; the windows stand on two axes, a narrow and a wide one. On one wall they lie beside the lantern, on the other near the street, so no window looks into another
SMOKE = (.40, .455, .445)      # the glaze of the slot walls: white is what the tower shows to the town, dark and green what one sees where it is cut
def flutes(n, r, nz, holes=(), seg=3, x1=9.0, h=H, fillet=.04, dp=.13, C=(1, 1, 1)):
    """Round flutes 13 cm deep with a flat fillet between them, one length of tile per floor, dark joints."""
    tint = np.r_[C, 1]; w = FL - fillet; R_ = (w * w / 4 + dp * dp) / (2 * dp); am = np.arcsin(w / 2 / R_); t = np.linspace(-am, am, seg + 1); px, py, nn = fillet + w / 2 + R_ * np.sin(t), R_ * np.cos(t) - (R_ - dp), np.c_[-np.sin(t), -np.cos(t), 0 * t]; q0, q1 = np.r_[[[0, 0]], np.c_[px, py][:-1]], np.r_[[[fillet, 0]], np.c_[px, py][1:]]; n0, n1 = np.r_[[[0, -1, 0]], nn[:-1]], np.r_[[[0, -1, 0]], nn[1:]]; P, N, D = [], [], []; k = int(round(x1 / FL))
    for j in range(nz):
        g = glaze(r, k)
        for i in range(k):
            a, m = i * FL, (i + .5) * FL; cut = [(z0 + j * h, z1 + j * h) for u0, u1, z0, z1 in holes if u0 < m < u1]; zs = [j * h + .007] + [z for c in cut for z in c] + [(j + 1) * h - .007]
            for z0, z1 in zip(zs[::2], zs[1::2]): c3 = lambda q, z: np.c_[q[:, 0] + a, q[:, 1], np.full(len(q), z)]; P.append(np.stack([c3(q0, z0), c3(q1, z0), c3(q1, z1), c3(q0, z1)], 1)); v = r.normal(0, .017, 2); e = np.array([v[0], 0, v[1]]); o = np.array([0, 0, .012]); N.append(np.stack([n0 + e - o, n1 + e - o, n1 + e + o, n0 + e + o], 1)); D.append(fired(np.repeat(g[i:i + 1] * tint, len(q0), 0), (np.array([z0, z0, z1, z1]) - j * h) / h))
    Q(n, CER, np.concatenate(P), np.concatenate(D), np.concatenate(N)); [bx(n, "black", 0, x1, dp + .006, dp + .006, max(j * h - .16, 0), min(j * h + .16, nz * h), "y") for j in range(nz + 1)]
def side(r):
    """What every unit has on its other sides: the single bay on the west, both fluted walls, and the cornice that turns into the slots and runs on there as a ledge."""
    n = A + "side"; with_xf(n, chain(T(0, 6, 0), R("z", -90)), lambda m: flat(m, 1, r)); [with_xf(n, xf, lambda m: flutes(m, r, 4, HOLES, C=SMOKE)) for xf in WALLS]; q, d = turn_in()
    run(n, CER, drawn(np.r_[q, [[15, 1.1], [15, 3], [15, 6], [15, 9]]], np.r_[d, [[1, 0]] * 4], [0] * 4 + [SH] * 4, (0, 5, 6)), BAND); run(n, CER, drawn([[12, 9], [9, 9], [6, 9], [4, 9], [3, 9]], [[0, 1]] * 5, [SH] * 4 + [0], (1, 2, 4)), BAND); pier(n, 0, -.04, U - .10, xf=chain(T(3, 9, 0), R("z", 180), T(.15, 0, 0)), w=.15)
def slits():
    """Bathroom and kitchen windows for one slot wall, four floors: a flat porcelain surround on the flutes, a bronze frame set back in it, glass behind that, and half a metre of a real room: tiles, a sill with somebody's things, a lamp above. 0 is dark, in 1 one window is lit, in 2 two."""
    for v, on in enumerate(((), ((2, 0),), ((0, 1), (3, 0)))):
        r = np.random.default_rng(800 + v); n = f"{A}slit{v}"
        for j in range(4):
            for i, (x0, x1, a, b) in enumerate(HOLES):
                z0, z1 = a + j * H, b + j * H; f, y0, ys, yg, y1 = .04, -.03, .05, .10, .62; c = np.array([[x0, z0], [x1, z0], [x1, z1], [x0, z1]]); s = np.array([[1, 1], [-1, 1], [-1, -1], [1, -1]]) * f; p3 = lambda q, y: np.c_[q[:, 0], np.full(4, y), q[:, 1]]; k, l = np.arange(4), np.roll(np.arange(4), -1); ou, in_ = c - s * 1.75, c + s
                loop = lambda A_, B_: np.stack([A_[k], A_[l], B_[l], B_[k]], 1); Q(n, CER, np.r_[loop(p3(ou, y0), p3(c, y0)), loop(p3(ou, .13), p3(ou, y0)), loop(p3(c, y0), p3(c, ys))], glaze(r, 1)[0]); Q(n, "bronze_dark", np.r_[loop(p3(c, ys), p3(in_, ys)), loop(p3(in_, ys), p3(in_, yg + .01))]); pane(n, x0 + f, x1 - f, yg, z0 + f, z1 - f); lit = (j, i) in on; K = int(r.choice([27, 30]))
                m, C = [("white", None), ("celadon", (1.7, 1.4, 1.5)), ("pale", None), ("white", (1, .92, .82))][r.integers(4)]; Q(n, m, np.r_[loop(p3(in_, yg + .012), p3(in_, y1)), [p3(in_, y1)]], C); xa, xb, zs, zc = x0 + f, x1 - f, z0 + f, z1 - f; cx = (xa + xb) / 2
                if i: x = xa + (xb - xa) * (.36 if r.random() < .5 else .64); bx(n, "bronze_dark", x - .018, x + .018, ys, yg + .012, zs, zc, "xXy")
                if lit: w = .30 if i else .16; lamp_down(n, light(K, "f"), cx + r.uniform(-.1, .1), .33, zc - .015, w, .07)
                t = r.random()      # what stands on the sill or hangs before the glass
                if t < .30: d = r.uniform(.35, .75) * (zc - zs); bx(n, "paper", xa + .01, xb - .01, yg + .05, yg + .05, zc - d, zc, "y"); bx(n, "bronze_dark", xa + .01, xb - .01, yg + .042, yg + .058, zc - d - .02, zc - d, "yz")
                elif t < .55: [bx(n, ["celadon", "white", "redclay", "ceramic_blue"][r.integers(4)], u - .035, u + .035, .30, .37, zs, zs + h_, "xXyZ") for u, h_ in zip(np.linspace(xa + .12, xb - .12, 3 + 2 * i) + r.uniform(-.03, .03, 3 + 2 * i), r.uniform(.12, .34, 3 + 2 * i))]
                elif t < .80: u = r.uniform(xa + .2, xb - .2); bx(n, "pale", u - .08, u + .08, .26, .42, zs, zs + .15, "xXyZ"); rosette(n, "leaf" if r.random() < .5 else "leaf_dark", [[u, .34, zs + .15]], r, 12, .34, .32, (5, 80), .5, sink=.2)
                else: u = r.uniform(xa + .22, xb - .22); bx(n, "bronze", xa, xb, .505, .52, zc - .47, zc - .45, "yz"); bx(n, "fabric_warm" if r.random() < .5 else "white", u - .17, u + .17, .50, .50, zc - 1.05, zc - .45, "y", [r.uniform(.6, 1.1)] * 3)
# ---- the lantern in the middle: lift lobbies behind glass blocks, and two stairs that wind round them like the threads of a screw
def core(r):
    """core and core2: a wall of glass blocks 3 m wide, four and two floors high. lobby0 and 1: the inside of the whole 6 x 6 m lantern, lit from a bronze cove round the lift, which hides its lamps from everybody below, and so softly that the stair's line of light leads; lobby2 and lobby_top (two floors): the bright ones for its end."""
    p = np.c_[np.linspace(0, 3, 11), np.zeros(11)]; o = np.tile([0, -1.], (11, 1)); blocks(A + "core", p, o, 0, 40, H / 10, r=r); blocks(A + "core2", p, o, 0, 20, H / 10, r=r)
    for n, nz, wall, lv, d in (("lobby0", 4, "cedar", "L40e", .08), ("lobby1", 4, "bronze", "L40e", .078), ("lobby2", 4, "white", "L40f", .085), ("lobby_top", 2, "white", "L40f", .085)):
        n = A + n
        def strip(Rz, z, d, high):
            """One side of the lift: a quarter of a square ring of light in the ceiling, for the bright end, which one also sees from above; or a lamp in a bronze cove, which nobody sees from below."""
            if high: Q(n, lv, apply(Rz, np.array([[-2.1 - d, -2.1 - d, z + 2.94], [-2.1 + d, -2.1 + d, z + 2.94], [2.1 - d, -2.1 + d, z + 2.94], [2.1 + d, -2.1 - d, z + 2.94]]))[None]); return
            y_ = -1.46; Q(n, lv, apply(Rz, np.array([[-1.2, y_ - d, z + 2.58], [1.2, y_ - d, z + 2.58], [1.2, y_ + d, z + 2.58], [-1.2, y_ + d, z + 2.58]]))[None]); Q(n, "bronze", apply(Rz, np.array([[[-1.56, -1.56, z + 2.52], [1.56, -1.56, z + 2.52], [1.56, -1.56, z + 2.68], [-1.56, -1.56, z + 2.68]], [[-1.3, -1.3, z + 2.52], [1.3, -1.3, z + 2.52], [1.56, -1.56, z + 2.52], [-1.56, -1.56, z + 2.52]]]).reshape(-1, 3)).reshape(2, 4, 3))
        for j in range(nz):
            z = j * H; bx(n, "pale", -2.68, 2.68, -2.68, 2.68, z - .14, z + .14, "xXyYzZ"); bx(n, wall, -1.3, 1.3, -1.3, 1.3, z + .14, z + 2.96, "xXyY")
            for a in range(4):
                Rz = R("z", 90 * a); strip(Rz, z, d, wall == "white"); Q(n, "bronze_dark", apply(Rz, np.array([[-.95, -1.32, z + .16], [.95, -1.32, z + .16], [.95, -1.32, z + 2.45], [-.95, -1.32, z + 2.45]]))[None])
                if (a - j) % 2 == 0: u = lambda x, y, h: [x, y, z + .14 + h + H * (x + 2.72) / 5.44]; e = 2.72; Q(n, "bronze_dark", apply(Rz, np.array([u(-e, -2.74, -.12), u(e, -2.74, -.12), u(e, -2.74, .16), u(-e, -2.74, .16)]))[None]); Q(n, "black", apply(Rz, np.array([u(-e, -2.745, .04), u(e, -2.745, .04), u(e, -2.745, .13), u(-e, -2.745, .13)]))[None]); Q(n, "L40f", apply(Rz, np.array([u(-e, -2.76, .05), u(e, -2.76, .05), u(e, -2.76, .12), u(-e, -2.76, .12)]))[None])      # one flight per floor and side, a line of light runs along its string
        [bx(n, CER, a - .16, a + .16, b - .16, b + .16, 0, nz * H, "xXyY") for a in (-2.98, 2.98) for b in (-2.98, 2.98)]
def belvedere(r):
    """The end of the lantern: a white pavilion of eight arches, open to the wind, and on it a groin vault of thin porcelain, lit from within: four low lunettes, one for each quarter of the sky, and a round light at the top, where the mast stands on its bronze foot. cap1 is one side of the pavilion."""
    n = A + "cap1"; h = 2 * H; q = .46; g = glaze(r, 1); F_ = T(-3, -3, 0); [vessel(n, CER, [x, 0, 0], arch(**k), C=g, xf=F_, h=h, kb=1, kt=12, lip=1) for x, k in ((0, dict(l=q, d=q)), (3, dict(r=q, d=q)))]; with_xf(n, F_, lambda m: (rail(m, .5, 2.9, .12, .32), rail(m, 3.1, 5.5, .12, .32)))
    bx(n, "bronze_dark", -1.26, 1.26, -2.40, -2.24, .32, .66, "xXyYZ"[:4]); tape(n, "L40h", [[-1.2, -2.32], [1.2, -2.32]], [[0, 1]] * 2, (.045, .40), (-.045, .40)); backing(n, 3, 0, h, F_)      # a floor lamp behind each parapet, for the vault
    n = A + "cap"; slabs(n, "pale", -2.55, 2.55, -2.55, 2.55, .32, 1.02, r, (.78, .76, .73), (), .30); k = 9; t = np.linspace(0, 1, k); u, v = np.meshgrid(t, t, indexing="ij"); grid(n, SATIN, np.stack([-2.98 + u * 5.96, -2.98 + v * 5.96, 5.93 + .50 * (np.sin(np.pi * u) * np.sin(np.pi * v)) ** .6], 2), flip=True)
    for a in range(4): with_xf(n, R("z", 90 * a), lambda m: bx(m, CER, -2.985, -2.90, -2.985, -2.90, 0, 2 * H, "xy"))      # a bead behind each corner joint
    q_, e_ = arc(.04, 180, 270, 2, (-2.96, -2.96)); w_ = [np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]]) for a in np.radians([0, 90, 180, 270])]; q_, e_ = [np.concatenate([v @ w for w in w_]) for v in (q_, e_)]; run(n, CER, drawn(np.r_[q_, q_[:1]], np.r_[e_, e_[:1]], np.zeros(13)), [(-.03, -.17), (.11, -.12), (.165, -.07), (.18, -.02), (.175, .02), (.155, .036), (-.04, .058)])      # the plate on which the pavilion stands; it closes the posts of the shaft below
    c, d = arc(.17, 180, 270, 2, (-2.83, -2.83)); c = np.r_[c, [[0, -3]]]; d = np.r_[d, [[0, -1]]]; P, D = [np.concatenate([w @ np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]]) for a in np.radians([0, 90, 180, 270])]) for w in (c, d)]; P, D = np.r_[P, P[:1]], np.r_[D, D[:1]]
    run(n, "black", drawn(P, D, np.zeros(len(P))), [(.10, 6.19), (.10, 6.26)]); run(n, CER, drawn(P, D, np.zeros(len(P)), (3, 7, 11, 15)), [(.06, 6.25), (.22, 6.29), (.34, 6.35), (.40, 6.43), (.40, 6.54), (.38, 6.57), (.26, 6.57), (.26, 6.52), (-.30, 6.52)])      # the coping: a shadow gap below, a round lip, a gutter behind it
    a_, rise, z0, ro = 2.66, .90, 6.50, .80; Rb = (a_ * a_ + rise * rise) / (2 * rise); x = np.array([2.66, 2.12, 1.58, 1.04, .5657, .29]); x = np.r_[-x, 0, x[::-1]]; zx = z0 + np.sqrt(Rb * Rb - x * x) - (Rb - rise); nx = np.c_[x / Rb, 0 * x, np.sqrt(1 - (x / Rb) ** 2)]; ye = -np.maximum(np.abs(x), np.sqrt(np.maximum(ro * ro - x * x, 0)))
    for a in (0, 90, 180, 270):
        def web(m):
            top = np.c_[x, ye, zx]; low = np.c_[x, np.full(13, -a_ - .06), zx]; Q(m, CER, np.stack([low[:-1], low[1:], top[1:], top[:-1]], 1), g[0], np.stack([nx[:-1], nx[1:], nx[1:], nx[:-1]], 1)); s = 1 - .085 / a_; xi, zi = x * s, z0 + (zx - z0) * (1 - .085 / rise); y = -a_ - .06; f3 = lambda X, Z, Y: np.c_[X, np.full(13, Y), Z]
            Q(m, CER, np.r_[np.stack([f3(x, zx, y)[:-1], f3(xi, zi, y)[:-1], f3(xi, zi, y)[1:], f3(x, zx, y)[1:]], 1), np.stack([f3(xi, zi, y)[:-1], f3(xi, zi, y + .16)[:-1], f3(xi, zi, y + .16)[1:], f3(xi, zi, y)[1:]], 1)], g[0]); V = np.r_[f3(xi, zi, y + .10), [[0, y + .10, z0]]]; add(m, "f_frost", V, np.tile([0, -1., 0], (14, 1)), V[:, [0, 2]], [[13, i, i + 1] for i in range(12)])
            [bx(m, "bronze", b - .02, b + .02, y + .05, y + .10, z0, z0 + rise * (1 - (b / a_) ** 2) - .08, "xXy") for b in (-1.33, 0, 1.33)]; tape(m, "L40f", [[-1.5, -1.62], [1.5, -1.62]], [[0, -1]] * 2, (.12, z0 + .06), (-.12, z0 + .06))
        with_xf(n, R("z", a), web)
    bx(n, "white", -2.6, 2.6, -2.6, 2.6, z0 + .03, z0 + .03, "Z"); zc = z0 + rise; lathe(n, "bronze", [(ro + .05, zc - .12), (ro + .05, zc + .10), (ro + .01, zc + .13), (ro - .05, zc + .13), (ro - .05, zc + .02)], 20, crease=30); w = np.arange(20) / 20 * TAU; V = np.r_[np.c_[(ro - .04) * np.cos(w), (ro - .04) * np.sin(w), np.full(20, zc + .07)], [[0, 0, zc + .10]]]; add(n, "f_frost", V, np.tile([0, 0, 1.], (21, 1)), V[:, :2], [[i, (i + 1) % 20, 20] for i in range(20)])
    for a in (0, 60, 120): with_xf(n, R("z", a), lambda m: bx(m, "bronze", -ro, ro, -.025, .025, zc + .12, zc + .17, "yYZ"))
    lathe(n, "bronze", [(.175, zc + .15), (.175, zc + .23), (.12, zc + .29), (.075, zc + .55), (.05, zc + 1.0), (.03, zc + 1.35)], 10, crease=30); tube(n, "steel", [[0, 0, zc + 1.35], [0, 0, 9.40]], .022, 5); lathe(n, "bronze_dark", [(.02, 9.38), (.20, 9.41), (.0, 9.425)], 10, crease=80); globe(n, "Lred_f", [0, 0, 9.5], .07, 10, 6)
# ---- arches: the foot, the wind gardens, the roof gardens
def arch(l=.09, r=.09, b=.30, t=.30, d=.5): R_ = min(1.24, (W - l - r) / 2 - .01); return [(.012, .012, .012, .012, .006, .006, 0), (l, r, b, t, .03, R_, 0), (l + .022, r + .022, b, t + .022, .03, R_ - .022, .028), (l + .04, r + .04, b, t + .05, .03, R_ - .05, d), (.012, .012, .012, .012, .006, .006, d)]
COLS = ((14.77, 2.9), (14.77, 5.85), (14.77, 8.77), (11.8, 8.77), (8.87, 8.77), (5.93, 8.77))
def arcade(n, h, r, b=.30, d=.5):
    """A complete ring: arches on the three open sides of a shaft (15 m along -Y, 9 m along -X, 3 m along +Y), slender columns with a ceramic beam along the slots."""
    q = .50; k = dict(h=h, kb=1, kt=12, lip=1); S_ = lambda **a: arch(b=b, d=d, **a); vessel(n, CER, [[x, 0, 0] for x in (3, 6, 9)], S_(), C=glaze(r, 3), **k); vessel(n, CER, [12, 0, 0], S_(r=q), C=glaze(r, 1), **k); vessel(n, CER, [0, 0, 0], S_(l=q), C=glaze(r, 1), **k); W_ = chain(T(0, 9, 0), R("z", -90))
    vessel(n, CER, [0, 0, 0], S_(l=q), C=glaze(r, 1), xf=W_, **k); vessel(n, CER, [3, 0, 0], S_(), C=glaze(r, 1), xf=W_, **k); vessel(n, CER, [6, 0, 0], S_(r=q), C=glaze(r, 1), xf=W_, **k); vessel(n, CER, [0, 0, 0], S_(l=q, r=q), C=glaze(r, 1), xf=chain(T(3, 9, 0), R("z", 180)), **k)
    [backing(n, x, 0, h) for x in (3, 6, 9, 12)]; [backing(n, x, 0, h, W_) for x in (3, 6)]; column(n, -.04, h - .04, r); column(n, -.04, h - .04, r, W_)      # they end inside the brim or the coping above
    bx(n, CER, 14.62, 14.92, .5, 8.92, h - .62, h, "xXzYy"); bx(n, CER, 3.0, 14.62, 8.62, 8.92, h - .62, h, "yYz"); [lathe(n, CER, [(.11, .3), (.11, h - 1.35), (.15, h - 1.0), (.28, h - .62)], 10, T(x, y, 0), crease=80) for x, y in COLS]
def garden(r):
    """What every garden has, under a vault or under the sky: slabs, three beds at the arches, rails, the door from the lift lobby, the cornice below with its lamps."""
    n = A + "garden"; z = .32; slabs(n, "pale", .45, 15, .45, 9, z, .9, r, (.76, .74, .71), ((.45, 6.4, .45, 2.3), (8.1, 14.3, .45, 2.1), (.45, 2.2, 3.4, 8.3)), .30); bx(n, CER, 14.9, 15, 0, 9, 0, .34, "Xz"); bx(n, CER, 3, 15, 8.9, 9, 0, .34, "Yz"); bx(n, CER, 14.8, 15, 0, 9, .34, .34, "Z"); bx(n, CER, 3, 15, 8.8, 9, .34, .34, "Z")
    [bed(n, *b, z, z + .45) for b in ((.7, 6.4, .7, 2.3), (8.0, 14.3, .7, 2.1), (.7, 2.2, 3.4, 8.3))]; run(n, CER, ring(.44), BAND); front_lamps(n, BT, WASH, stop=.4); corner_lamp(n, BT, WASH); corner_lamp(n, BT, WASH, chain(T(0, 9, 0), R("z", -90)))
    for p, q, o in ((.95, 6.15, 0), (8.25, 14.05, 0), (3.65, 8.05, 1)): c = [(p + q) / 2, .605][::1 - 2 * o]; e = [(q - p) / 2, .045][::1 - 2 * o]; bx(n, "bronze_dark", c[0] - e[0] - .02, c[0] + e[0] + .02, c[1] - e[1] - .02, c[1] + e[1] + .02, z, z + .40, "xXyY"); [tape(n, WASH, [[a, .605], [b, .605]] if not o else [[.605, a], [.605, b]], [[0, 1]] * 2 if not o else [[1, 0]] * 2, (.04, z + .34), (-.04, z + .34)) for a, b in ((p, (p + q) / 2 - .03), ((p + q) / 2 + .03, q))]      # lamps before the beds: they light the trees, the inside of the arches and the vault
    [rail(n, i * 3 + (.55 if i == 0 else .1), i * 3 + (2.55 if i == 4 else 2.9), .12, z) for i in range(5)]; with_xf(n, chain(T(0, 9, 0), R("z", -90)), lambda m: [rail(m, i * 3 + (.55 if i == 0 else .1), i * 3 + (2.45 if i == 2 else 2.9), .12, z) for i in range(3)]); with_xf(n, chain(T(3, 9, 0), R("z", 180)), lambda m: rail(m, .55, 2.45, .12, z)); with_xf(n, WALLS[0], lambda m: rail(m, .5, 8.9, .1, z)); with_xf(n, chain(T(15, 9, 0), R("z", 180)), lambda m: rail(m, 3, 12, .1, z))
    bx(n, "bronze_dark", 12.55, 14.35, 8.90, 8.98, z, z + 2.55, "xXyZ"); [bx(n, "bronze", a, a + .74, 8.885, 8.885, z + .03, z + 2.32, "y") for a in (12.70, 13.46)]; [bx(n, "f_clear", a, a + .14, 8.875, 8.875, z + .25, z + 2.12, "y") for a in (13.22, 13.54)]; bx(n, "bronze_dark", 12.45, 14.45, 8.55, 8.90, z + 2.55, z + 2.63, "xXyzZ"); lamp_down(n, "L30g", 13.45, 8.70, z + 2.54, .6, .05)      # the lift lobby's door
def hull(r):
    """A wind garden's vault, one shallow ceramic dome per bay; the lamp rings on the columns that light it, a bench and a table of still water. z = 0 is one garden height (6.2 m) below the floor above."""
    n = A + "hull"; k = 7; t = np.linspace(0, 1, k); u, v = np.meshgrid(t, t, indexing="ij"); d = (np.sin(np.pi * u) * np.sin(np.pi * v)) ** .6
    for i in range(5):
        for j in range(3): grid(n, SATIN, np.stack([i * 3 + .006 + u * 2.988, j * 3 + .006 + v * 2.988, 5.93 + .24 * d], 2), C=glaze(r, 1)[0] * [1, 1, 1, 4], flip=True)
    bx(n, "black", 0, 15, 0, 9, 6.19, 6.19, "z")
    def rib(m, L, d): c = np.array([(-.075, 5.955), (-.06, 5.93 - d + .02), (-.04, 5.93 - d), (.04, 5.93 - d), (.06, 5.93 - d + .02), (.075, 5.955)]); g = (c[:-1] + c[1:]) / 2 - [0, 5.99]; o = nrm(np.c_[c[1:, 1] - c[:-1, 1], c[:-1, 0] - c[1:, 0]]); o = o * np.sign((o * g).sum(1, keepdims=True)); P = [[[p[0], .30, p[1]], [q[0], .30, q[1]], [q[0], L, q[1]], [p[0], L, p[1]]] for p, q in zip(c[:-1], c[1:])]; Q(m, CER, P, None, np.repeat(np.c_[o[:, 0], 0 * o[:, 0], o[:, 1]][:, None], 4, 1))
    for x in (3, 6, 9, 12): with_xf(n, T(x, 0, 0), lambda m: rib(m, 8.7, .10))
    for y in (3, 6): with_xf(n, chain(T(0, y, 0), R("z", -90)), lambda m: rib(m, 14.7, .085))
    for x, y in COLS:      # a bronze cup round every column, in it two thin rings of light
        a = np.linspace(0, TAU, 17); c, s = np.cos(a), np.sin(a); lathe(n, "bronze", [(.11, 3.00), (.20, 3.03), (.262, 3.095), (.285, 3.19), (.25, 3.125)], 16, T(x, y, 0), crease=50); w = lambda q: np.c_[x + q * c, y + q * s, np.full(17, 3.135)]; [Q(n, "L35i", np.stack([w(b)[:-1], w(b)[1:], w(e)[1:], w(e)[:-1]], 1)) for b, e in ((.236, .216), (.186, .170))]
def still(r):
    n = A + "still"; z = .32; bx(n, "blackstone", 6.4, 11.4, 5.0, 6.7, z, z + .46, "xXyY"); [bx(n, "blackstone", *b, z + .46, z + .46, "Z") for b in ((6.4, 11.4, 5.0, 5.12), (6.4, 11.4, 6.58, 6.7), (6.4, 6.52, 5.12, 6.58), (11.28, 11.4, 5.12, 6.58))]; bx(n, "sea", 6.52, 11.28, 5.12, 6.58, z + .43, z + .43, "Z"); bench(n, 2.9, 5.1, 3.0, z)
def bench(n, x0, x1, y, z): [bx(n, "cedar", x0, x1, y + i * .075, y + i * .075 + .065, z + .405, z + .45, "xXyYZz") for i in range(6)]; [bx(n, "bronze_dark", x, x + .06, y + .03, y + .42, z, z + .405, "xXyY") for x in (x0 + .25, x1 - .31)]
def collar(r):
    """A thin ceramic brim at the foot of every block. It turns the downdraught away from the garden below, and behind its lip lies the light that grazes the white wall above."""
    n = A + "collar"; S = .51; w = ring(S, 1.6); run(n, CER, w, BRIM); run(n, "charcoal", w, [BRIM[-1], (-.02, -.02)]); y = TR + 1.6; end(n, CER, [15 - S, y], [1, 0], BRIM_END, [0, 1]); end(n, CER, [4.6, 9 - S], [0, 1], BRIM_END, [1, 0]); front_lamps(n, CT, WASH, stop=.8); corner_lamp(n, CT, WASH); corner_lamp(n, CT, WASH, chain(T(0, 9, 0), R("z", -90))); slot_lamps(n, "L35e", "L40e")
def crown(r):
    """The coping that closes the ring of a roof garden, and small lamps at the feet of its arches."""
    n = A + "crown"; h = 2 * H; run(n, CER, ring(.205, 1.2), [(-.33, h - .05), (0, h - .05), (.175, h - .05), (.20, h - .02), (.20, h + .08), (.18, h + .10), (-.33, h + .10)])
    for b, f in (((.3, 15, .3, .55), "YzZ"), ((.3, .55, .55, 8.45), "XzZ"), ((.3, 4.2, 8.45, 8.7), "yzZ"), ((14.56, 15.0, 1.36, 8.98), "xXyzZ"), ((4.19, 14.56, 8.56, 8.98), "xyYzZ")): bx(n, CER, *b, h - .002, h + .098, f)
    for x in (6, 9): sconce(n, x, .5, 3.3, 0)      # none beside a tree
    sconce(n, .5, 3, 3.3, -90)
def sconce(n, x, y, z, yaw):
    """An uplighter on a pier: its lamp faces the soffit of the arches, a lip hides it."""
    with_xf(n, chain(T(x, y, z), R("z", yaw)), lambda m: (bx(m, "bronze", -.17, .17, 0, .20, -.14, .07, "xXYz"), bx(m, "bronze", -.155, .155, .0, .185, .03, .07, "Y"), Q(m, "L35h", [[[-.15, .07, .02], [.15, .07, .02], [.15, .112, .02], [-.15, .112, .02]]])))
def roofs(r):
    """Three furnishings for the roof gardens: a lit pool with loungers, a pergola with a long table, a plant room with cooling units and the crane of the window cleaners."""
    z = .32; n = A + "roof0"; x0, x1, y0, y1 = 5.0, 13.6, 3.3, 6.0; bx(n, CER, x0, x1, y0, y1, z, z + .5, "xXyY"); [bx(n, CER, *b, z + .5, z + .5, "Z") for b in ((x0, x1, y0, y0 + .3), (x0, x1, y1 - .3, y1), (x0, x0 + .3, y0 + .3, y1 - .3), (x1 - .3, x1, y0 + .3, y1 - .3))]; bx(n, "water", x0 + .3, x1 - .3, y0 + .3, y1 - .3, z + .43, z + .43, "Z"); bx(n, "celadon", x0 + .3, x1 - .3, y0 + .3, y1 - .3, .36, .36, "Z"); [bx(n, "celadon", *b, .36, z + .5, f) for b, f in (((x0 + .3, x1 - .3, y0 + .3, y0 + .3), "Y"), ((x0 + .3, x1 - .3, y1 - .3, y1 - .3), "y"), ((x0 + .3, x0 + .3, y0 + .3, y1 - .3), "X"), ((x1 - .3, x1 - .3, y0 + .3, y1 - .3), "x"))]; [Q(n, "L35g", [[[x - .8, y, .50], [x + .8, y, .50], [x + .8, y, .56], [x - .8, y, .56]][::s]]) for x in (7.0, 9.3, 11.6) for y, s in ((y0 + .32, -1), (y1 - .32, 1))]
    for x in np.arange(6, 13.5, 1.5): [bx(n, "cedar", x + s, x + s + .05, 6.7, 8.2, z + .22, z + .28, "xXyYZ") for s in (-.33, .28)]; [bx(n, "cedar", x + s, x + s + .05, y, y + .05, z, z + .22, "xXyY") for s in (-.33, .28) for y in (6.8, 8.05)]; pillow(n, "white", x - .28, x + .28, 6.7, 7.62, z + .25, z + .35, .03); with_xf(n, chain(T(x, 7.62, z + .27), R("x", 32)), lambda m: pillow(m, "white", -.28, .28, 0, .70, 0, .09, .03))
    n = A + "roof1"; [bx(n, "bronze_dark", x - .05, x + .05, y - .05, y + .05, z, z + 2.8, "xXyY") for x in (5, 8, 11, 14) for y in (3.2, 7.4)]; [bx(n, "bronze_dark", 4.6, 14.4, y - .05, y + .05, z + 2.8, z + 2.98, "xXyYz") for y in (3.2, 7.4)]; [bx(n, "cedar", x - .03, x + .03, 2.8, 7.8, z + 2.98, z + 3.12, "xXyYzZ") for x in np.arange(4.7, 14.4, .56)]; bx(n, "marble", 6.0, 12.6, 4.75, 5.75, z + .70, z + .75, "xXyYzZ"); [bx(n, "bronze_dark", x, x + .08, 4.85, 5.65, z, z + .70, "xXyY") for x in (6.8, 11.8)]; [pendant(n, "L27g", x, 5.25, z + 1.95, z + 2.9, .62) for x in np.arange(6.9, 12.4, 1.2)]
    for x in np.arange(6.6, 12.4, 1.12): [(bx(n, "cedar_dark", x - .22, x + .22, y - .21, y + .21, z + .42, z + .46, "xXyYZ"), bx(n, "cedar_dark", x - .22, x + .22, y + q - .02, y + q + .02, z + .46, z + .84, "xXyYZ"), [bx(n, "cedar_dark", x + a - .018, x + a + .018, y - .19, y + .19, z, z + .42, "xX") for a in (-.19, .19)]) for y, q in ((4.35, -.2), (6.15, .2))]
    lathe(n, "white", [(.0, z + .755), (.13, z + .76), (.15, z + .80)], 12, T(8.1, 5.25, 0)); rosette(n, "leaf", [[9.4, 5.25, z + .76], [10.9, 5.3, z + .76]], r, 16, .26, .3, (30, 80), .2)
    n = A + "roof2"; bx(n, "alu", 5.2, 13.8, 3.2, 7.6, z, z + .2, "xXyY"); [Q(n, "alu", [[[5.2, 3.2, u], [13.8, 3.2, u], [13.8, 3.32, u + .11], [5.2, 3.32, u + .11]], [[13.8, 7.6, u], [5.2, 7.6, u], [5.2, 7.48, u + .11], [13.8, 7.48, u + .11]], [[5.2, 7.6, u], [5.2, 3.2, u], [5.32, 3.2, u + .11], [5.32, 7.6, u + .11]], [[13.8, 3.2, u], [13.8, 7.6, u], [13.68, 7.6, u + .11], [13.68, 3.2, u + .11]]]) for u in z + np.arange(.2, 2.7, .17)]; bx(n, "charcoal", 5.3, 13.7, 3.3, 7.5, z + 2.45, z + 2.45, "Z")
    [(lathe(n, "steel_dark", [(.8, z + 2.45), (.8, z + 2.95), (.72, z + 3.0), (.7, z + 2.8)], 18, T(x, 5.8, 0)), [Q(n, "steel", apply(chain(T(x, 5.8, z + 2.85), R("z", a)), np.array([[0, -.08, 0], [.7, -.10, -.03], [.7, .10, .03], [0, .08, 0]]))[None]) for a in range(0, 360, 72)]) for x in (8.6, 10.8, 13.0)]
    bx(n, "steel_dark", 5.9, 7.3, 4.6, 6.2, z + 2.46, z + 2.9, "xXyYZ"); bx(n, "white", 6.35, 6.85, 5.15, 5.65, z + 2.9, z + 5.6, "xXyYZ"); with_xf(n, chain(T(6.6, 5.4, z + 5.6), R("z", 205), R("y", -9)), lambda m: (bx(m, "white", -2.2, 7.2, -.17, .17, -.17, .17, "xXyYzZ"), bx(m, "steel_dark", -2.6, -1.2, -.32, .32, -.36, .24, "xXyYzZ"), bx(m, "steel_dark", 6.6, 7.4, -.6, .6, -.34, -.20, "xXyYzZ")))

# ---- the foot: three storeys of tall arches, a lobby 8 m high behind them, the plinth
def foot(r):
    n = A + "foot"; h = 3 * H; fl = .16; slabs(n, "marble", 0, 15, 0, 6.4, fl, 1.2, r, (.62, .60, .57)); bx(n, "marble", 0, 4, 6.4, 9, fl, fl, "Z", (.62, .60, .57)); bx(n, "cedar", .4, 15, .4, 9, h - .32, h - .32, "z", (.8, .84, .9)); bx(n, "black", 0, 15, 0, 9, h - .05, h - .05, "z"); g = 2.6      # lobby glass, set back
    for x in np.arange(g, 15.01, 1.55): bx(n, "bronze", x - .035, x + .035, g - .10, g + .10, fl, h - .32, "xXyY")
    for y in np.arange(g, 6.5, 1.55)[1:]: bx(n, "bronze", g - .10, g + .10, y - .035, y + .035, fl, h - .32, "xXyY")
    bx(n, "f_clear", g, 15, g, g, fl, h - .32, "y"); bx(n, "f_clear", g, g, g, 9, fl, h - .32, "x"); bx(n, "bronze_dark", g, 15, g - .06, g + .06, 3.0, 3.12, "yYzZ"); bx(n, "bronze_dark", g - .06, g + .06, g, 9, 3.0, 3.12, "xXzZ")
    bx(n, "cedar", 4.0, 14.95, 6.4, 6.4, fl, 5.2, "y"); bx(n, "marble", 4.0, 14.95, 6.4, 6.4, 5.5, h - .32, "y"); bx(n, "marble", g, 4.0, 8.9, 8.9, fl, h - .32, "y"); bx(n, "marble", 4.0, 4.0, 6.4, 8.9, fl, h - .32, "x"); bx(n, "white", 14.95, 14.95, g, 6.4, fl, h - .32, "x")
    for x in np.arange(4.3, 14.9, .48): bx(n, "cedar_dark", x, x + .05, 6.28, 6.4, fl, 5.2, "xXy")      # battens on the back wall
    bx(n, "white", 4.0, 14.9, 5.2, 6.4, 5.2, 5.5, "yzZ"); bx(n, "f_clear", 4.0, 14.9, 5.25, 5.25, 5.5, 6.5, "y"); [Q(n, "L30g", [[[x - 1.2, 6.2, 5.18], [x - 1.2, 6.27, 5.18], [x + 1.2, 6.27, 5.18], [x + 1.2, 6.2, 5.18]]]) for x in (5.6, 8.2, 10.8, 13.4)]
    a = 7.25; [bx(n, "bronze", x, x + .10, g - .45, g + .12, fl, 2.86, "xXyY") for x in (a - .1, a + 2.4)]; bx(n, "bronze", a - .1, a + 2.5, g - .45, g + .12, 2.86, 3.0, "xXyYzZ"); lamp_down(n, "L30g", a + 1.2, g - .20, 2.85, .8, .06); [bx(n, "bronze_dark", x - .025, x + .025, g - .04, g + .02, fl, 2.86, "xXy") for x in (a + .6, a + 1.2, a + 1.8)]; [bx(n, "brass", x - .012, x + .012, g - .10, g - .076, 1.0, 1.6, "xXyzZ") for x in (a + 1.12, a + 1.28)]      # the entrance
    q = np.random.default_rng(5)
    for i in range(12): x, y, z = 5 + i * .8, q.uniform(3.4, 4.7), q.uniform(3.9, 6.4); lathe(n, "L35h", [(0, z - .02), (.10, z - .02)], 8, T(x, y, 0)); lathe(n, CER, [(.11, z - .05), (.13, z + .05), (.03, z + .22)], 8, T(x, y, 0), crease=80); bx(n, "black", x - .005, x + .005, y, y, z + .22, h - .32, "y")
    for x, y in [(x, 1.5) for x in np.arange(1.5, 15, 3)] + [(1.5, 4.5), (1.5, 7.5)]: Q(n, "L30h", [[[x - .21, y - .029, h - .335], [x - .21, y + .029, h - .335], [x + .21, y + .029, h - .335], [x + .21, y - .029, h - .335]]])
    bx(n, "marble", 9.6, 12.2, 4.9, 5.5, fl, fl + 1.05, "xXyYZ"); bx(n, "brass", 9.55, 12.25, 4.85, 5.5, fl + 1.05, fl + 1.09, "xXyYzZ")
    for x in (4.4, 12.9): pillow(n, "fabric_warm", x, x + 1.8, 3.5, 4.35, fl + .1, fl + .46, .06); pillow(n, "fabric_warm", x, x + 1.8, 4.35, 4.6, fl + .1, fl + .85, .07)
    [bed(n, x0, x1, -2.7, -1.3, .12, .60) for x0, x1 in ((.2, 5.2), (10.5, 15.6))]
    def up(m, s):      # a lamp in the ground before every pier, behind a bronze lip
        bx(m, "bronze_dark", s - .16, s + .16, -.52, -.50, .12, .20, "xXyYZ"); bx(m, "bronze_dark", s - .16, s + .16, -.50, -.36, .125, .125, "Z"); tape(m, WASH, [[s - .14, 0], [s + .14, 0]], [[0, -1]] * 2, (.49, .185), (.39, .145))
    [up(n, x) for x in (3, 6, 9, 12)]; with_xf(n, chain(T(0, 9, 0), R("z", -90)), lambda m: [up(m, x) for x in (3, 6)]); corner_lamp(n, ((.50, .190), (.40, .150)), SOFT); corner_lamp(n, ((.50, .190), (.40, .150)), SOFT, chain(T(0, 9, 0), R("z", -90)))
    m = A + "plinth"; bx(m, "cedar", -1.3, 1.3, -1.3, 1.3, .12, 3.1, "xXyY"); bx(m, "white", -2.9, 2.9, -2.9, 2.9, 2.95, 2.95, "z")
    for a in range(4): with_xf(m, R("z", 90 * a), lambda m: (bx(m, "f_clear", -2.9, 2.9, -2.9, -2.9, .12, 2.95, "y"), [bx(m, "bronze", x - .03, x + .03, -2.96, -2.86, .12, 2.95, "xXy") for x in (-2.9, -1.45, 0, 1.45)], lamp_down(m, "L30g", .75, -2.1, 2.93, .6, .07), lamp_down(m, "L30g", -.75, -2.1, 2.93, .6, .07), [bx(m, "bronze_dark", x - .16, x + .16, y - .05, y + .05, .12, .66, "xXyYZ") for x in (.45, 2.55) for y in (-5, -8, -11)], [tape(m, WASH, [[x + s * .175, y - .9], [x + s * .175, y + .9]], [[-s, 0]] * 2, (.0, .16), (-.10, .16)) for x, s in ((.45, -1), (2.55, 1)) for y in (-5, -8, -11)]))
    e = 19.0; bx(m, "conc_dark", -e, e, -e, e, 0, .10, "xXyYZ"); k = 13; s = 2 * e / k; i, j = [v.ravel() for v in np.meshgrid(np.arange(k), np.arange(k), indexing="ij")]; x, y = -e + i * s + .006, -e + j * s + .006; b = s - .012; g = r.uniform(.9, 2.2, k * k); Q(m, "wetstone", np.stack([np.c_[x, y, 0 * x + .12], np.c_[x + b, y, 0 * x + .12], np.c_[x + b, y + b, 0 * x + .12], np.c_[x, y + b, 0 * x + .12]], 1), np.stack([g, g, g * .97, r.uniform(.5, 1.9, k * k)], 1))
    flutes(A + "flutes3", r, 3); bx(A + "flutes3", "white", 0, 9, .16, .16, 0, 3 * H, "Y")
def edges():
    """The lamps on the slot ledges of one unit, for the blocks where people are awake."""
    slot_lamps(A + "edge", "L35e", "L40e")
# ---- one tower
SPOTS = [(7.2, .46, 0, "rail"), (4.0, 3.55, 180, "bench"), (5.6, 4.3, 120, "stand"), (12.6, 4.6, 40, "stand"), (12.4, 7.2, 200, "walk"), (4.4, 7.0, 250, "walk"), (9.4, 3.4, 300, "stand")]
ROOF_SPOTS = {0: [(7.2, .46, 0, "rail"), (3.6, 6.6, 70, "stand"), (4.0, 3.2, 210, "walk")], 1: [(7.2, .46, 0, "rail"), (4.0, 4.7, 90, "stand"), (3.9, 5.6, 60, "stand"), (13.4, 5.3, 270, "stand")], 2: [(7.2, .46, 0, "rail"), (3.6, 4.6, 200, "stand")]}
WHO = dict(rail=(12, 13), bench=(15, 16, 17), stand=(0, 1, 7, 18, 19, 20), walk=(9, 21, 22, 8), foot=(0, 1, 2, 3, 6, 9, 10, 21, 22, 4))
def tower(v, first, turns, rank, corners, seed, hall=2, trees=(), tall=lambda s, b: False, awake=()):
    """rank: the order in which the four shafts climb. first: units below the first garden of the lowest shaft; turns: how often the gardens climb round; corners(shaft, block) -> which of the two corners are glass; hall: storeys of a wind garden; tall(shaft, block) -> loggias of two storeys; awake: a word per shaft, one number per block from the ground up: 0 asleep, 1 a few people still up, 2 awake."""
    name = A + v; r = np.random.default_rng(seed); rd = np.random.default_rng(seed + 900); at = defaultdict(list); free = []
    def on(s, n, x, y, z, yaw=0.0, sc=1.0): a = np.radians(90 * s); x, y = x - 15, y - 12; at[n].append([x * np.cos(a) - y * np.sin(a), x * np.sin(a) + y * np.cos(a), z, yaw + 90 * s, *np.broadcast_to(sc, 3)])
    def who(s, k, x, y, z, yaw): on(s, f"crowd.p{r.choice(WHO[k])}", x, y, z, yaw + (r.uniform(-15, 15) if k in ("stand", "walk", "foot") else 0), r.uniform(.97, 1.03) if k in ("stand", "walk", "foot") else 1)
    def plant(s, x, y, z, h):
        t, full, lo, hi = trees[r.integers(len(trees))]; on(s, t, x, y, z, r.uniform(0, 360), min(r.uniform(lo, hi) * h, 1.0))
    top = []; open_ = []; home = []; Mo = defaultdict(dict)
    def temper(n, lo=.75, hi=1.55, lit=.75):
        """The copy just placed gets lamps of its own: strength, warmth, and who is at home. The renderer throws dice room by room (cells of 7 x 7 x 3.5 m) for the share lit, so no two copies show the same pattern."""
        t = r.uniform(-1, 1); Mo[n][len(at[n]) - 1] = mood(np.exp(r.uniform(np.log(lo), np.log(hi))), (1 + .07 * t, 1, 1 - .12 * t), lit)[0]
    for s in range(4):
        z = 3 * H; on(s, A + "foot", 0, 0, 0); on(s, A + "arc3", 0, 0, -.14); on(s, A + "collar", 0, 0, z); on(s, A + "flutes3", 15, 0, 0, 90); on(s, A + "flutes3", 12, 9, 0, 180); [on(s, A + "green", x, -2.0, .54, a, .86) for x, a in ((2.7, 0), (13.05, 180))]; [plant(s, x, -2.0, .54, 1.25) for x in (2.6, 13.0)]; [who(s, "foot", *p) for p in ((7.9, 1.2, .16, 180), (r.uniform(6, 10), -3.4, .12, r.choice([90, 270])))]; s % 2 or who(s, "stand", 10.9, 5.85, .16, 0)
        for b in range(turns + 1):
            g = corners(s, b); nu = first + rank[s] if b == 0 else 4; duo = tall(s, b); below = {}; wc = (s + b) % 2; stack = r.choice([3, 9]); up = int(awake[s][b]); last_g = 1; share = (.04, .42, .92)[up]; uf, k0 = (r.integers(0, nu), r.integers(1, 3)) if up == 2 else (-9, 0); us, uc = (uf + k0) % max(nu, 1) if nu > 1 else -9, (uf + (1 if stack == 3 else 2)) % nu if nu > 1 else uf      # a front, a side bay and a corner have lit loggias, each on another level: a stair of light, not a ladder
            for u in range(nu):
                on(s, A + ("flatd" if duo else "flat4"), 3, 0, z); on(s, A + "side", 0, 0, z); last = -1
                if u and up == 2: on(s, A + "edge", 0, 0, z)
                for x in (3, 9):
                    if duo: k = "rd_%d" % (2 if r.random() > share * .8 else rd.integers(2))
                    elif u == uf and x == stack: k = f"r2_{N2 - 1 - (x == 3)}"
                    else: k = r.choice([i for i in (range(3) if r.random() < share else range(3, 6)) if i not in (last, below.get(x))] or [4]); last = below[x] = k; k = f"r2_{k}"
                    on(s, A + k, x, 0, z); temper(A + k, *((.45, 1.9, .55) if duo else ())); home += [(s, x + a, 2.42, z + q, 0) for a, q in HOME.get(A + k, [])]; free += [(s, x + a, .51, z + q, 0) for a, q in FREE.get(A + k, [])]
                k = f"{A}r1_{2 if u == us and up == 2 else int(r.random() > share * .85)}"; on(s, k, 0, 6, z, -90); temper(k, .6, 1.7, .6); free += [(s, .51, 6 - a, z + q, -90) for a, q in FREE.get(k, [])]
                for c, (y, yaw) in enumerate(((0, 0), (9, -90))):
                    on(s, A + ("gcorner" if g[c] else "corner"), 0, y, z, yaw); lamps = up == 2 and u == uc and (c == wc if not any(g) else (s // 2 + b) % 2 == 0)
                    if g[c]: last_g = 1 if r.random() > (.12, .45, .8)[up] else 2 if last_g == 0 else 0; on(s, f"{A}rg_{last_g}", 0, y, z, yaw); temper(f"{A}rg_{last_g}", .6, 1.3, 1)
                    else: k = f"{A}rc_{2 + (s + b + int(v[1])) % 2 if lamps else int(r.random() > share * .85)}"; on(s, k, 0, y, z, yaw); temper(k, .55, 1.6, .6)
                [(on(s, k, *p), temper(k, .5, 1.3, .8)) for p in ((15, 0, z, 90), (12, 9, z, 180)) for k in [A + "slit%d" % (r.integers(1, 3) if r.random() < share else 0)]]; z += U
            last_ = b == turns; h = 2 if last_ else hall; kind = (s + seed) % 3; on(s, A + "garden", 0, 0, z); on(s, A + f"arc{h}", 0, 0, z); open_.append((s, z, h)); [on(s, A + "green", p[0], p[1], z + .71, p[2], p[3]) for p in ((3.55, 1.5, 0, 1.0), (11.15, 1.4, 180, 1.0), (1.45, 5.85, 90, .86))]
            [plant(s, x, y, z + .70, h / 2) for x, y in (((3.4, 1.5), (12.4, 1.45), (1.5, 6.7)) if last_ else ((4.5, 1.55), (10.5, 1.45), (1.5, 5.9 if r.random() < .5 else 4.6))) if r.random() < .93]
            for _ in range(5): u, i = 4 * r.integers(0, nu) + r.integers(1, 4), r.integers(0, 3); duo or on(s, "trees.h0_md", 4.5 + 3 * i, -.02, z - nu * U + u * H + .24, 0, r.uniform(.85, 1.1))
            for x in (7.5, 13.4): on(s, "trees.h0_md", x + r.uniform(-.2, .2), -.42, z + .20, 0, r.uniform(.9, 1.15))
            sp = ROOF_SPOTS[kind] if last_ else SPOTS; [who(s, q, x, y, z + .32, a) for x, y, a, q in [sp[i] for i in r.permutation(len(sp))[:3 if last_ else 2 + (r.random() < .5)]]]
            if not last_: on(s, A + "hull", 0, 0, z + (h - 2) * H); on(s, A + "still", 0, 0, z); z += h * H; on(s, A + "collar", 0, 0, z)
        on(s, f"{A}roof{kind}", 0, 0, z); on(s, A + "crown", 0, 0, z); top.append(z)
    for i in r.permutation(len(home))[:max(6, min(24, 1100 - sum(map(len, at.values()))))]: s, x, y, z, yaw = home[i]; on(s, f"crowd.p{r.choice(WHO['stand'])}", x, y, z, yaw + r.choice([0, 0, 35, -40, 160]))
    for i in r.permutation(len(free))[:max(12, min(26, 1170 - sum(map(len, at.values()))))]: s, x, y, z, yaw = free[i]; who(s, "rail", x, y, z, yaw)
    nh = int(round((max(top) / H + 1) / 2)); zt = (2 * nh + 1) * H      # the lantern starts one floor above the ground and ends level with the highest arches
    k = nh // 2; parts = [("core", f"lobby{r.integers(2) if u < k - 2 + nh % 2 else 2}", U, H + u * U) for u in range(k)] + [("core2", "lobby_top", U / 2, H + k * U)] * (nh % 2)
    for i, (c, inside, h, z) in enumerate(parts):
        at[A + inside].append([0, 0, z, 0, 1, 1, 1]); g = (z / zt); Mo[A + inside][len(at[A + inside]) - 1] = mood((.55 + .75 * g) if inside in ("lobby0", "lobby1") else .55 if inside == "lobby2" and parts[i - 1][1] != "lobby2" else 1.0)[0]      # the lantern brightens towards its head
        for s in range(4):
            for x in (15, 12):
                if x == 15 or z + h > top[s] or any(q == s and g < z + h and g + d * H > z for q, g, d in open_): on(s, A + c, x, 9, z)
    at[A + "cap"].append([0, 0, zt, 0, 1, 1, 1]); [at[f"crowd.p{p}"].append([*np.array([[c, -q], [q, c]]) @ [x, -2.53], zt + .33, a, 1, 1, 1]) for a, x, p in (((0, -1.85, 12), (90, 1.8, 13)) if v != "v1" else ((90, -1.8, 13), (0, 1.9, 12))) for c, q in [(np.cos(np.radians(a)), np.sin(np.radians(a)))]]; at[A + "cap1"] += [[0, 0, zt, 90 * i, 1, 1, 1] for i in range(4)]; at[A + "plinth"].append([0, 0, 0, 0, 1, 1, 1])
    # (two people who took the lift to the top lean on the rail of the pavilion)
    for k, q in at.items(): q = np.array(q, float); put(name, k, place(q[:, :3], q[:, 3], q[:, 4:]), np.array([Mo[k].get(i, 0) for i in range(len(q))], np.uint32) if k in Mo else None)
    return zt
def build():
    asset("trees"); asset("crowd"); r = np.random.default_rng(7); FREE.clear(); HOME.clear(); TURNS.clear(); WOB[0] = np.random.default_rng(88); flat(A + "flat4", 4, r); flat(A + "flatd", 4, r, True); side(r); packs(); corner_open(r); corner_rooms(); corner_glass(r); glass_rooms(); slits(); core(r); belvedere(r); arcade(A + "arc2", 2 * H, r); arcade(A + "arc3", 3 * H, r); garden(r); hull(r); still(r); collar(r); crown(r); roofs(r); foot(r); green(); edges()
    zel, che, map_, pin, cyp = ("trees.a0_md", 11.9, .34, .40), ("trees.c0_md", 7.2, .52, .62), ("trees.e0_md", 5.9, .60, .72), ("trees.b0_md", 9.1, .40, .47), ("trees.d0_md", 13.9, .28, .34)
    tower("v0", 3, 2, (1, 3, 0, 2), lambda s, b: (False, False), 1, 3, (che, cyp, zel), lambda s, b: b == 1 + s % 2, ("102", "020", "201", "010")); tower("v1", 1, 3, (0, 1, 2, 3), lambda s, b: (False, True), 2, 2, (zel, zel, pin), lambda s, b: b == 1 + s % 3, ("2010", "0020", "1200", "0102")); tower("v2", 1, 2, (3, 2, 1, 0), lambda s, b: ((s + b) % 2 == 0, (s + b) % 2 == 1), 3, 2, (map_, zel, cyp), lambda s, b: b == 2 - s % 2, ("020", "102", "010", "201"))
    for i, v in enumerate(("v0", "v1", "v2")): put("tower_a", A + v, place([48 * (i - 1), 0, 0]))
    put("tower_a.town", "tower_a.v0", place([-48, 0, 0]), mood(.9, (1.0, .97, .95), .40)); put("tower_a.town", "tower_a.v1", place([0, 0, 0]), mood(.7, (1.06, .95, .85), .30)); put("tower_a.town", "tower_a.v2", place([48, 0, 0]), mood(.6, (1.08, .95, .82), .08))      # as the city burns them: ./city.sh tower_a --root tower_a.town
    view("far", [260, -760, 90], [0, 0, 116], 58); view("mid", [70, -150, 62], [2, 0, 74], 32); view("close", [-32, -30, 90], [-44, -10, 92], 40); view("foot", [-30, -27, 1.75], [-48, -6, 9], 24); view("crown", [40, -46, 252], [2, 0, 221], 30)
