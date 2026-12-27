"""The Great Bloom: a hanging glass flower about 320 m wide and 193 m high, a lotus whose great petals are themselves made of petals.
Idea: ONE STEM, ONE LEAF, ONE LAMP. Every glass leaf sits in a bronze calyx at the end of its own stem, carries a blown-glass lamp at its throat and veins of light cast into the glass, like the nectar guides of a real flower.
The fluted glass bends the veins into streaks, the outer half is calm and clear, and what light is left leaves the glass at the rolled lip: a cord 9 cm thick and very dim, so that the outline of a leaf stays a line and does not break into dots from 700 m away. Warm (2700 K) and bright at the heart, blush in the middle, clear, cool and dim at the tips; every petal has patches that stay dark.
  100 m   a lotus: four tiers of twelve great petals open like a bowl around a dahlia, twelve sepals hang below, and water falls out of the middle to -110 m: thirty stems of clear glass that fork three times, strung with lamps, through five loose rings of drops, into 233 glass spears (fountain, rings). No two petals stand alike (poses): each turns, opens and grows by its own amount, and the two low petals in front (A8, A9) lie over each other at the root and close the view into the ring
  10-30 m each great petal is a hand of 15 to 30 glass leaves (1,812 in the whole flower, with the heart and the spears), laid over each other like feathers, on branches that part like leaf veins. Every branch finds its own way through an open mesh of the woven coronet (roots, lead): none of them touches a cord
          the dahlia in the middle: 199 single leaves by the golden angle around a dark bronze seed head with 300 small lamps and sixty glass stamens, in whirls of honey, ruby and clear prism glass; the last rows droop
  3 m     the leaf: claw, fluted blade, clear outer half, rolled wavy lip; walkway bays, people, the bench around the column, the column's 24 flutes in drums three metres high, each with its own hidden lamp at the foot, the cords of the coronet
  cm      calyx with five fitted prongs and screws, lamp with cap, glass drop and core, cast forks where a twig leaves its branch, couplings, collars and buds on every stem, split clamps with four bolts, forks, pins and turnbuckles
How it is carried: the cables of the pylons take the four anchors, two arms lead from each anchor to the coronet, and the heart hangs in the coronet like the hub of a bicycle wheel, by 48 laced rods between two forged collars on its column and the coronet's hoops (wheel).
Contract: assembly "bloom", origin = centre of the coronet ring (z = 0), outermost radius 163 m, z from -110 to +84. Front to -Y, finished all round.
  Anchor nodes for the pylons' cables: radius 150 m, azimuth 45, 135, 225, 315 degrees, z = +60 (ANCHORS): a fan of nine cast double ribs on a barrel hub, with nine fork lugs 0.98 m apart (tangentially) that point along the line to the pylon's cable head.
  Legs of the arms (arm_lines): from 80.5 m from the axis outwards their line is fixed, because the landings and stairs of `cables` stand on them at azimuth 225 and 315.
  Walkway: radius 60 m, floor z = +1.0, 3.2 m wide. Four bridges (azimuth 0, 90, 180, 270) lead from it to a round landing about the column (floor z = +1.0, radius 2.2 to 4.45 m).
Where every leaf stands is settled by a small solver (settle, route, graft, then breathe for the whole flower, which also keeps clear of the chains and cars of `cables`) and kept in bloom_data.npz next to this file. If you change SHAPES, the rows in TIERS or poses(), the next build calculates it again (5 to 15 minutes, once); glass, veins, lamps and lips are free to change.
Light: the city burns this flower far more strongly than a preview does (LOOK 3.4 times HOT in city.py: about 8 times with HOT 2.4, 17 times with HOT 5), so everything here looks quiet in a preview, and has to. Judge it with --root bloom.city --ev .3, which shows it in its place and at full strength (as_in_city).
People: some 130 visitors, all of the fine kind of `crowd`, dealt out so that no two neighbours are seen together twice (people, cast).
Reusable: bloom.u_<shape>_<glass>_<vein>_<lamp> (a leaf with calyx and lamp, base at the origin, along +Y; _<edge> at the end adds the light at the lip), bloom.great_A0…E1 (the stems of a great petal over the +X axis, without glass), bloom.bay (glass-floored walkway bay), bloom.landing (a quarter of the round deck), bloom.rod + bloom.rodend (tie rod with fork and turnbuckle), bloom.clamp (split clamp), bloom.lug (fork lug with pin, cheek rings, locking plates and a small lamp between its cheeks, pin 1.15 m above its foot), bloom.column (one of 24 flutes), bloom.cane0…9 (4 m of glass stem with a polished core), bloom.bob and bloom.knob (what joins two canes, with and without a lamp), bloom.fork, bloom.drip (hanging prism drop with a lamp), bloom.bend0…13 and bloom.band (a stem of the coronet as copies)."""
from citykit import *
from scipy.spatial import cKDTree; from scipy.interpolate import CubicSpline; import hashlib
GA = np.pi * (3 - np.sqrt(5)); ANCHOR_AZ = (45, 135, 225, 315); ANCHORS = [(150 * np.cos(np.radians(a)), 150 * np.sin(np.radians(a)), 60.0) for a in ANCHOR_AZ]
sm = lambda x, a=0., b=1.: (lambda t: t * t * (3 - 2 * t))(np.clip((np.asarray(x, float) - a) / (b - a), 0, 1))
def mix(a, b, t): return a + (b - a) * t
CW, CH = .56, .24      # half width and half thickness of every leaf's claw: one calyx fits all

# ------------------------------------------------------------------ the glass leaf
# length, width, thickness, where it is widest, how pointed, cup, bend (degrees, + curls to the inner side), curl of the last third, twist, sickle, flutes, wave of the lip (m), waves, seed, height of the rolled lip (m);
# R depth of the flutes (m), fe where along the leaf the flutes run out, T2 thickness of the outer third as a share of T
SHAPES = dict(
    broad =dict(L=22, W=9.0, T=.70, um=.60, tip=.66, cup=.13, bend=28, curl=-28, twist=7, sick=0, ribs=5, wave=.38, nw=2.6, seed=1, lip=.100, R=.150, fe=(.36, .74), T2=.48),
    fan   =dict(L=20, W=10., T=.68, um=.66, tip=.56, cup=.15, bend=30, curl=-24, twist=-8, sick=0, ribs=5, wave=.42, nw=2.7, seed=2, lip=.100, R=.150, fe=(.36, .74), T2=.48),
    long_l=dict(L=26, W=7.6, T=.66, um=.50, tip=.92, cup=.13, bend=28, curl=-34, twist=14, sick=1.8, ribs=5, wave=.26, nw=2.3, seed=3, lip=.095, R=.110, fe=(.24, .48)),
    long_r=dict(L=26, W=7.6, T=.66, um=.50, tip=.92, cup=.13, bend=28, curl=-34, twist=-14, sick=-1.8, ribs=5, wave=.26, nw=2.3, seed=4, lip=.095, R=.110, fe=(.24, .48)),
    covert=dict(L=13, W=5.8, T=.56, um=.60, tip=.62, cup=.15, bend=32, curl=-20, twist=5, sick=0, ribs=5, wave=.22, nw=2.2, seed=5, lip=.075, R=.110, fe=(.36, .74), T2=.48),
    # pane: how far the outer half is a flat pane (1) or still a lens (0) that gathers the light of the lamps behind it
    # the low petals are looked through edge on, five and more leaves deep: calm thin panes that lie flat, with a breath of flutes at the foot
    pane_c=dict(L=13.5, W=6.8, T=.36, um=.60, tip=.60, cup=.12, bend=17, curl=-12, twist=4, sick=0, ribs=5, wave=.18, nw=1.9, seed=11, lip=.075, R=.055, fe=(.22, .44), T2=.60, pane=.75),
    pane_f=dict(L=21, W=11.6, T=.38, um=.64, tip=.54, cup=.12, bend=15, curl=-15, twist=-6, sick=0, ribs=5, wave=.32, nw=2.2, seed=12, lip=.100, R=.060, fe=(.22, .44), T2=.60, pane=.75),
    pane_b=dict(L=23, W=10.6, T=.38, um=.58, tip=.64, cup=.11, bend=16, curl=-17, twist=6, sick=0, ribs=5, wave=.28, nw=2.1, seed=13, lip=.100, R=.060, fe=(.22, .44), T2=.60, pane=.75),
    # the hanging sepals: a heavy drop and a slim turning blade
    drop  =dict(L=13, W=6.0, T=.52, um=.68, tip=.52, cup=.20, bend=20, curl=6, twist=6, sick=0, ribs=3, wave=.10, nw=1.6, seed=14, lip=.080, R=.080, fe=(.26, .62), T2=.60),
    willow=dict(L=16, W=3.6, T=.50, um=.46, tip=.90, cup=.14, bend=22, curl=-16, twist=46, sick=.6, ribs=3, wave=.10, nw=1.7, seed=15, lip=.060, R=.070, fe=(.26, .62), T2=.55),
    # the heart: slim cups on top, long boats around them, wide single petals below, which visitors look up at
    bud   =dict(L=11, W=4.4, T=.42, um=.58, tip=.66, cup=.30, bend=46, curl=8, twist=0, sick=0, ribs=1, wave=.08, nw=2.0, seed=7, lip=.055, R=.060, fe=(.22, .46), T2=.60),
    boat  =dict(L=16, W=5.4, T=.46, um=.58, tip=.70, cup=.25, bend=44, curl=-6, twist=0, sick=0, ribs=3, wave=.16, nw=2.1, seed=6, lip=.065, R=.075, fe=(.24, .48), T2=.55),
    skiff =dict(L=17.5, W=6.6, T=.37, um=.60, tip=.64, cup=.20, bend=34, curl=-14, twist=0, sick=0, ribs=1, wave=.20, nw=2.0, seed=16, lip=.075, R=.050, fe=(.22, .44), T2=.62),
    spear =dict(L=8.5, W=2.0, T=.80, um=.42, tip=.95, cup=.10, bend=10, curl=0, twist=38, sick=0, ribs=3, wave=.0, nw=1, seed=8, lip=.035, R=.194, fe=(.40, .70)))
class Leaf:
    """The surface of one leaf: at(u, v, k) with u along the leaf 0…1, v across -1…1, k = 1 inner side, 0 middle, -1 outer side."""
    def __init__(s, L, W, T, um, tip, cup, bend, curl, twist, sick, ribs, wave, nw, seed, lip, R=.17, fe=(.40, .70), T2=.40, pane=.45):
        s.__dict__.update(L=L, W=W, T=T, um=um, tip=tip, cup=cup, ribs=ribs, wave=wave, nw=nw, sick=sick, lip=lip, R=R, fe=fe, T2=T2, pane=pane); r = np.random.default_rng(seed); s.ph = r.uniform(0, TAU, 8)
        s.u = np.linspace(0, 1, 801); th = np.radians(bend) * (s.u ** 1.15) + np.radians(curl) * sm(s.u, .62, 1.02) ** 1.3; y, z = [np.concatenate([[0], np.cumsum((f[1:] + f[:-1]) / 2 / 800)]) * L for f in (np.cos(th), np.sin(th))]
        a = np.arctan2(z[-1], y[-1]); c, d = np.cos(a), np.sin(a); s.y, s.z, s.th, s.tw = y * c + z * d, z * c - y * d, th - a, np.radians(twist) * s.u ** 1.5; s.reach = float(s.y[-1]); s.base = np.array([0, np.cos(s.th[0]), np.sin(s.th[0])])
        q = 1 - np.linspace(0, 1, 9001) ** 2; o = np.stack([s.width(q), q * L], 1); s.line = o; s.edge = cKDTree(o); s.k = min(1.0, W / 6.5); s.inset = .30 * s.k      # the outline of one half, dense at the tip; the rolled lip runs `inset` metres inside it, all the way round
    def width(s, u):
        q = np.clip((u - s.um) / (1 - s.um), 0, 1); g = sm(u * s.L, 1.1, s.um * s.L) ** .85; return (CW + (s.W / 2 - CW) * g) * (1 - q ** 2.1) ** s.tip * np.sqrt(np.clip(1 - (1 - np.clip(u * s.L / .30, 0, 1)) ** 2, 0, 1))
    def rimward(s, u, v): u, v = np.broadcast_arrays(u, v); return s.edge.query(np.stack([np.abs(v) * s.width(u), np.clip(u, 0, 1) * s.L], -1).reshape(-1, 2))[0].reshape(u.shape)      # metres to the outline
    def at(s, u, v, k):
        u, v = np.broadcast_arrays(np.asarray(u, float), np.asarray(v, float)); w = s.width(u); g = sm(u * s.L, 1.2, 4.5); a = np.abs(v); y = u * s.L; ph = s.ph
        cap = np.sqrt(np.clip(1 - (1 - np.clip(y / .30, 0, 1)) ** 2, 0, 1)); far = s.pane * sm(u, s.fe[0], s.fe[1] + .10); h = mix(CH, s.T / 2, sm(y, 1, s.L * .3)) * mix(1, s.T2, sm(u, .38, .80)) * cap; d = s.rimward(u, v)
        lens = mix(np.sqrt(np.clip(1 - a ** 2.8, 0, 1)) * mix(1, .52 + .48 * (1 - v * v), g), np.sqrt(np.clip(1 - (1 - np.clip(d / (.55 * s.k), 0, 1)) ** 2, 0, 1)), far); full = np.clip(w / (s.W * .5), 0, 1); env = g * full * (1 - sm(a, .62, .93)) * (1 - sm(u, *s.fe)); lip = s.lip * np.exp(-((d - s.inset) / (.15 * s.k)) ** 2) * sm(y, 3, 7)      # behind the flutes the leaf is calm, clear glass with one highlight; the rim is rolled like a hot-worked lip and draws the outline, the tip included
        c = np.cos(np.pi * s.ribs * v); top = np.sqrt(c * c + .035) - .60; bot = np.cos(TAU * 1.5 * v)      # flutes: rounded ribs with narrow valleys that run together in the claw
        rip = (.006 * np.sin(y * 2.3 + ph[0] + 2.1 * v) + .003 * np.sin(y * 3.7 + ph[1] - 3 * v)) * min(1, s.R / .12); mid = -.10 * np.exp(-(v / .05) ** 2) * g * (1 - u) * min(1, s.R / .12)
        off = np.where(k > 0, h * lens + env * (s.R * top + rip) + lip, np.where(k < 0, -h * lens - env * (s.R * .30 * bot + rip) + mid - lip, 0))
        side = np.where(v > 0, 1., -1.); wav = s.wave * a ** 3 * g * (np.sin(TAU * s.nw * u + ph[2] + side * ph[3]) + .45 * np.sin(TAU * s.nw * 2.3 * u + ph[4] + side * ph[5])) * sm(u, .12, .5); cup = s.cup * s.W * .5 * (w / (s.W * .5)) * v * v * 2 * g + .05 * s.W * sm(u, .55, 1) * v * v
        x, n = v * w, off + wav + cup; t = np.interp(u, s.u, s.tw); X, Z = x * np.cos(t) - n * np.sin(t), x * np.sin(t) + n * np.cos(t); b = np.interp(u, s.u, s.th); return np.stack([X + s.sick * np.sin(np.pi * np.clip(u, 0, 1)) ** 1.0 * sm(u, 0, .5), np.interp(u, s.u, s.y) - Z * np.sin(b), np.interp(u, s.u, s.z) + Z * np.cos(b)], -1)
LEAF = {k: Leaf(**d) for k, d in SHAPES.items()}
def loft(f, nu, nt, nb):
    """Closed body of a leaf: positions and exact normals. The inner side gets nt columns, the outer nb."""
    t = np.linspace(0, 1, nu); u = mix(t, .5 - .5 * np.cos(np.pi * t), .62); a, b = np.linspace(-np.pi / 2, np.pi / 2, nt + 1), np.linspace(np.pi / 2, 1.5 * np.pi, nb + 1); warp = lambda q: mix(q, np.pi / 2 * np.sin(q), 0)
    ang = np.r_[warp(a[:-1]), b[:-1]]; e = 2e-3; go = lambda uu, an: f.at(uu, np.sin(an), np.where(np.cos(an) >= 0, 1, -1)); U, A = np.meshgrid(u, ang, indexing="ij"); P = go(U, A); lo, hi = np.clip(U - 1.5e-3, 0, 1), np.clip(U + 1.5e-3, 0, 1); dn = go(hi, A) - go(lo, A); da = go(U, A + e) - go(U, A - e); N = np.cross(da, dn)
    P[0], P[-1] = P[0].mean(0), P[-1].mean(0); N = nrm(N); N[0] = -f.base; N[-1] = nrm(P[-1] - P[-2].mean(0)); return P, N
def leaf_mesh(name, mat, shape, nu, nt, nb): P, N = loft(LEAF[shape], nu, nt, nb); grid(name, mat, P, N=N, wv=True)
def tubes(name, mat, paths, r, k=6, C=None, flat=1.0, ends=True):
    """Many smooth tubes at once: paths (n, m, 3), radius (n, m) or less. Ends are closed to a point."""
    p = np.asarray(paths, float); p = p[None] if p.ndim == 2 else p; n, m = p.shape[:2]; r = np.broadcast_to(np.asarray(r, float), (n, m)).copy(); t = nrm(np.gradient(p, axis=1)); s = np.zeros_like(p); ref = np.where(np.abs(t[:, :1, 2:]) < .8, [[[0, 0, 1.]]], [[[1., 0, 0]]])[:, 0]; s[:, 0] = nrm(np.cross(t[:, 0], ref))
    for i in range(1, m): q = s[:, i - 1] - t[:, i] * (s[:, i - 1] * t[:, i]).sum(1, keepdims=True); s[:, i] = nrm(q)
    b = np.cross(t, s); a = np.arange(k) / k * TAU; N = np.cos(a)[:, None] * s[:, :, None] + np.sin(a)[:, None] * b[:, :, None]; V = p[:, :, None] + r[:, :, None, None] * (np.cos(a)[:, None] * s[:, :, None] + flat * np.sin(a)[:, None] * b[:, :, None])
    T = (grid_tris(m, k, False, True)[None] + (np.arange(n) * m * k)[:, None, None]).reshape(-1, 3); T = [T]; P, Q = V.reshape(-1, 3), N.reshape(-1, 3)
    if ends:
        o = len(P); P = np.concatenate([P, p[:, 0], p[:, -1]]); Q = np.concatenate([Q, -t[:, 0], t[:, -1]]); j = np.arange(k); j1 = (j + 1) % k
        for e, row in ((0, 0), (1, m - 1)): g = (np.arange(n) * m * k + row * k)[:, None]; T.append(np.stack([np.broadcast_to(g + j, (n, k)), np.broadcast_to(g + j1, (n, k)), np.broadcast_to((o + e * n + np.arange(n))[:, None], (n, k))], -1).reshape(-1, 3))
    add(name, mat, P, Q, np.zeros((len(P), 2)), np.concatenate(T), C)
def pipes(name, mat, lines, radii, deg=5.0, far=5.0, cut=.15):
    """Thick pipes that taper: along each line (n, 3) a ring only where the pipe has turned by `deg` degrees or run `far` metres, 24 sides as long as its radius is over `cut`, 12 beyond. Open ends: they sit inside fittings."""
    for p, r in zip(lines, radii):
        p = np.asarray(p, float); r = np.broadcast_to(np.asarray(r, float), (len(p),)); t = nrm(np.gradient(p, axis=0)); c = np.cos(np.radians(deg)); at = [0]
        for i in range(1, len(p) - 1):
            if t[at[-1]] @ t[i + 1] < c or np.linalg.norm(p[i + 1] - p[at[-1]]) > far: at.append(i)
        at.append(len(p) - 1); p, r, t = p[at], r[at], t[at]; m = len(p); s = np.zeros_like(p); s[0] = nrm(np.cross(t[0], [0, 0, 1.] if abs(t[0, 2]) < .8 else [1., 0, 0]))
        for i in range(1, m): s[i] = nrm(s[i - 1] - t[i] * (s[i - 1] @ t[i]))
        b = np.cross(t, s); thick = r > cut; k0 = m if thick.all() else int(np.argmin(thick)); parts = ([(0, min(k0 + 1, m), 24)] if k0 else []) + ([(k0, m, 12)] if k0 < m - 1 else [])
        for i0, i1, k in parts:
            a = np.arange(k) / k * TAU; N = np.cos(a)[:, None] * s[i0:i1, None] + np.sin(a)[:, None] * b[i0:i1, None]; V = p[i0:i1, None] + r[i0:i1, None, None] * N
            if k == 24 and k0 < m - 1: V[-1, 1::2] = (V[-1, ::2] + np.roll(V[-1, ::2], -1, 0)) / 2      # where 24 sides meet 12 no gap stays open
            add(name, mat, V, N, np.zeros((V.size // 3, 2)), grid_tris(i1 - i0, k, False, True))
BEND, BR, BL = (0, .010, .021, .033, .046, .060, .076, .094, .115, .140, .170, .205, .25, .31), .30, 1.6      # how far a pipe bend of 1.6 m bows in its middle; its radius and length
def bends():
    """bloom.bend0 … 13: lengths of round pipe along +Y, bowed towards +Z, 24 sides; bloom.band: the slim turned ring over the joint of two. Every pipe that finds its own way is laid from these."""
    a = np.arange(24) / 24 * TAU; y = np.linspace(0, BL, 9)
    for k, b in enumerate(BEND): sweep(f"bloom.bend{k}", "bloom_stem", np.stack([np.cos(a), np.sin(a)], 1) * BR, np.stack([0 * y, y, 4 * b * (y / BL) * (1 - y / BL)], 1), up=[0, 0, 1.], crease=80)
    lathe("bloom.band", "bronze", [(.290, -.085), (.314, -.085), (.324, -.075), (.324, -.030), (.317, -.022), (.317, .022), (.324, .030), (.324, .075), (.314, .085), (.290, .085)], 32, xf=R("x", -90))
def laid(asm, lines, radii, deg=24.0, far=2.3):
    """Pipes along the dense lines (n, 3) as copies: cut where a line has turned `deg` degrees or run `far` metres, a bend for every piece, a band over every joint."""
    M, B = defaultdict(list), []
    for p, r in zip(lines, radii):
        p = np.asarray(p, float); t = nrm(np.gradient(p, axis=0)); l = np.r_[0, np.linalg.norm(np.diff(p, axis=0), axis=1).cumsum()]; turn = np.r_[0, np.degrees(np.arccos(np.clip((t[1:] * t[:-1]).sum(1), -1, 1))).cumsum()]; n = max(int(np.ceil(max(turn[-1] / deg, l[-1] / far))), 1); f = turn / deg + l / far; at = np.interp(np.arange(n + 1) / n * f[-1], f, l); q = lambda x: np.stack([np.interp(x, l, p[:, a]) for a in range(3)], -1); w = r / BR
        A = q(at); d = np.diff(A, axis=0); c = np.linalg.norm(d, axis=1); y = d / c[:, None]; h = q((at[1:] + at[:-1]) / 2) - (A[1:] + A[:-1]) / 2; h -= y * (h * y).sum(1, keepdims=True); sag = np.linalg.norm(h, axis=1); x, y, z = basis(y, np.where(sag[:, None] > 1e-4, h, nrm(np.cross(y, [.31, .17, .93])))); k = np.abs(np.array(BEND)[None] - (sag / w)[:, None]).argmin(1)
        for i in range(n): M[f"bloom.bend{k[i]}"].append(frames(A[i], x[i], y[i], z[i], np.array([[w, c[i] / BL, w]])))
        if n > 1: j = np.stack([np.interp(at[1:-1], l, t[:, a]) for a in range(3)], 1); B.append(frames(A[1:-1], *basis(j, np.tile([.31, .17, .93], (n - 1, 1))), w))
    [put(asm, m, np.concatenate(v)) for m, v in M.items()]; B and put(asm, "bloom.band", np.concatenate(B))
LV = "abcdefghi"
def dim(name, k):
    """A light k levels weaker: dim("30d", 1) is "30c"; nothing is left below level a."""
    i = LV.index(name[2]) - k; return name[:2] + LV[i] + name[3:] if i >= 0 else "-"
def veins(name, level, shape, vs, ends, r0=.030):
    """Threads of light in the middle of the glass, like the nectar guides of a flower. They spring apart from the claw, never touch, grow thinner and fade in three lengths."""
    f = LEAF[shape]; u0 = min(2.5, .17 * f.L) / f.L
    for v, e in zip(vs, ends):
        c = mix(u0 * (1 + .25 * abs(v)), e, np.array([0, .26, .58, 1.]))
        for k in range(3):
            if (l := dim(level, k)) == "-": continue
            u = np.linspace(c[k] + (.05 / f.L if k else 0), c[k + 1] - .05 / f.L, 6); q = (u - c[0]) / (c[3] - c[0]); tubes(name, light(int(l[:2]), l[2]), f.at(u, v * sm(u * f.L, -1.0, 3.2), 0), (.008 + (r0 - .008) * (1 - q) ** 1.2)[None], 5)
def rim(name, mat, shape):
    """Light that travels inside the glass and leaves it at the rolled lip: one thread around the leaf, in the middle of the lip, that begins a third of the way up. It is as thick as the lip allows (9 cm) and very dim:
    a hair of light a kilometre away is an eighth of a pixel and flickers, the same light spread over a soft cord draws a steady line, and from close by the lip glows like the edge of a sheet of glass."""
    f = LEAF[shape]; o = f.line[f.line[:, 1] > .05 * f.L]; q = Polygon(np.r_[o * [1, 1], (o * [-1, 1])[::-1]]).buffer(-f.inset, 12); c = np.array(q.exterior.coords)[:-1]; c = np.roll(c, -int(np.argmin(c[:, 1] + 1e-3 * c[:, 0])), 0); c = c if c[len(c) // 4, 0] > c[-(len(c) // 4), 0] else c[::-1]; c = c[c[:, 1] > .30 * f.L]
    l = np.r_[0, np.linalg.norm(np.diff(c, axis=0), axis=1).cumsum()]; m = 84; t = np.linspace(0, l[-1], m); c = np.stack([np.interp(t, l, c[:, 0]), np.interp(t, l, c[:, 1])], 1); u = c[:, 1] / f.L; p = f.at(u, c[:, 0] / f.width(u), 0); e = np.minimum(t, l[-1] - t) / f.L; tubes(name, mat, p, (.045 * min(1, f.lip / .075) * (.12 + .88 * sm(e, 0, .28)))[None], 5)
# ------------------------------------------------------------------ calyx and lamp
def calyx():
    """Bronze socket: the stem flares into an oval cup, five prongs with pads hold the claw, a gooseneck carries the lamp on the inner side. Base of the leaf at the origin, leaf along +Y, inner side +Z."""
    n = "bloom.calyx"; toY = R("x", -90); ov = (np.diag([1.0, 1, .56]), np.zeros(3)); pr = [(.17, -2.1), (.17, -1.75), (.235, -1.72), (.25, -1.66), (.235, -1.60), (.20, -1.56), (.215, -1.2), (.30, -.75), (.46, -.38), (.58, -.16), (.635, .06), (.655, .30), (.645, .34), (.615, .34), (.60, .06), (.52, -.16), (.0, -.20)]; lathe(n, "bronze", pr, 40, xf=chain(ov, toY))
    lathe(n, "brass", [(.655, .10), (.685, .11), (.685, .17), (.655, .18)], 40, xf=chain(ov, toY))
    for v, k, l in ((-.55, 1, 1.9), (.55, 1, 1.9), (0, -1, 2.3), (-.72, -1, 1.6), (.72, -1, 1.6)):      # prongs lie 2 cm off the glass, whichever leaf sits in the cup
        y = np.linspace(.05, l, 12); zs, xs = [], []
        for m, f in LEAF.items():
            u = np.linspace(0, 3.2 / f.L, 60); q = f.at(u, v, k); yy, zz = q @ f.base, q @ np.cross([1., 0, 0], f.base); zs.append(np.interp(y, yy, zz)); m == "covert" and xs.append(np.interp(y, yy, q[:, 0]))
        z = np.max(np.array(zs) * k, 0) * k; p = np.stack([xs[0], y, z + k * (.055 + .03 * (1 - np.linspace(0, 1, 12)))], 1); tubes(n, "bronze", p, .062 * (1 - .55 * np.linspace(0, 1, 12) ** 2), 8, flat=.55); sphere(n, "steel", .055, 12, 8, xf=(np.eye(3), p[-1] + [0, 0, k * .015]), squash=.8)
    for i in range(8): a = i * TAU / 8 + .2; c = np.array([.60 * np.cos(a), -.10, .60 * .56 * np.sin(a)]); d = nrm(np.array([np.cos(a), -.25, np.sin(a) / .56])); lathe(n, "steel", [(.036, 0), (.036, .03), (.026, .042), (0, .042)], 10, xf=(np.stack([nrm(np.cross(d, [0, 1, 0.1])), np.cross(d, nrm(np.cross(d, [0, 1, 0.1]))), d], 1), c * [1.03, 1, 1.03]))
def lamp(name, core, r=.42):
    """A blown drop of clear glass (thin) with a glowing core, on a gooseneck from the calyx. r: radius of the drop."""
    c = np.array([0, 1.55, .42 + r * 1.35]); t = np.linspace(0, 1, 14)[:, None]; a, b = np.array([0, -.28, .22]), c + [0, -r * .55, r * 1.35]; q = np.array([0, -.55, c[2] + r * 1.4]); m = c + [0, -r * .1, r * 2.1]; p = (1 - t) ** 3 * a + 3 * t * (1 - t) ** 2 * q + 3 * t * t * (1 - t) * m + t ** 3 * (c + [0, 0, r * 1.32]); tubes(name, "bronze", p, .045, 7)
    xf = T(*c); lathe(name, "bronze", [(0, 1.42 * r), (.13 * r, 1.42 * r), (.20 * r, 1.34 * r), (.34 * r, 1.16 * r), (.40 * r, .98 * r), (.40 * r, .93 * r), (.0, .93 * r)][::-1], 20, xf=xf); s = np.linspace(.08, 1, 12) * np.pi; lathe(name, "f_clear", np.stack([r * np.sin(s[::-1]) * (1 - .12 * np.cos(s[::-1])), r * 1.02 * np.cos(s[::-1])], 1), 24, xf=xf)
    lathe(name, core, [(0, -.62 * r), (.16 * r, -.55 * r), (.30 * r, -.30 * r), (.33 * r, 0), (.26 * r, .35 * r), (.12 * r, .70 * r), (0, .74 * r)], 14, xf=xf)

# ------------------------------------------------------------------ great petals
class Great:
    """The surface a great petal's leaves are laid on. u from the coronet to the tip, v across. It stands over the +X axis; the inner side is where the flower's axis is."""
    def __init__(s, r0, z0, a0, a1, L, wb, W, um=.56, cup=.16, p=1.0, tip=.80): s.u = np.linspace(0, 1, 401); a = np.radians(a0 + (a1 - a0) * s.u ** p); f = lambda g: np.concatenate([[0], np.cumsum((g[1:] + g[:-1]) / 2 / 400)]) * L; s.r, s.z, s.a = r0 + f(np.cos(a)), z0 + f(np.sin(a)), a; s.L, s.wb, s.W, s.um, s.cup, s.tip = L, wb, W, um, cup, tip
    def w(s, u): q = np.clip((u - s.um) / (1 - s.um), 0, 1); return mix(s.wb, s.W, sm(u, 0, s.um)) * (1 - q ** 1.9) ** s.tip
    def at(s, u, v, d=0.0): u, v, d = np.broadcast_arrays(*[np.asarray(x, float) for x in (u, v, d)]); w = s.w(u); a = np.interp(u, s.u, s.a); h = d + s.cup * w * v * v * sm(u, 0, .3); return np.stack([np.interp(u, s.u, s.r) - np.sin(a) * h, w * v, np.interp(u, s.u, s.z) + np.cos(a) * h], -1)
    def normal(s, u, v): e = 1e-3; return nrm(np.cross(s.at(u + e, v) - s.at(u - e, v), s.at(u, v + e) - s.at(u, v - e)))
TIERS = dict(      # the tiers of great petals, a bowl that opens like a lotus. rows: base, leaf shape, scale, leaves across; then glass, veins and lamp of each row; lift: how far the leaves stand off the petal's surface, foot below and tip above
    A=dict(g=Great(77, -3, -13, 22, 87, 7.0, 26, cup=.15, p=1.0), a0=15, K=7, hoop=(3.9, 0), lift=2.2, loose="turned", rows=[(.105, "pane_c", 1.12, 4), (.215, "pane_c", 1.40, 5), (.335, "pane_f", .98, 5), (.465, "pane_b", 1.04, 5), (.59, "pane_f", 1.02, 5), (.695, "long", .94, 3), (.77, "long", .86, 1)], glass=["blush", "blush", "blush", "ice", "opal", "ice", "ice"], vein=["30d", "30d", "35c", "35b", "35b", "40a", "40a"], lamp=["30f", "30f", "30e", "35d", "35d", "40c", "40c"]),
    B=dict(g=Great(75, 4, 20, 44, 82, 6.4, 23.0, cup=.20, p=1.0), a0=0, K=6, hoop=(1.5, 5.2), lift=1.6, rows=[(.11, "covert", 1.10, 4), (.215, "covert", 1.26, 5), (.335, "fan", .82, 6), (.46, "broad", .92, 6), (.585, "fan", .92, 5), (.69, "long", .88, 3), (.775, "long", .80, 1)], glass=["amber", "rose", "rose", "opal", "ice", "ice", "ice"], vein=["30d", "30d", "35c", "35b", "40b", "50a", "50a"], lamp=["27f", "30f", "30e", "35d", "40d", "40c", "40c"]),
    C=dict(g=Great(70, 8, 46, 66, 78, 5.8, 19.5, cup=.24, p=1.0), a0=15, K=5, hoop=(0, 5.2), lift=1.5, rows=[(.115, "covert", 1.10, 3), (.225, "covert", 1.22, 5), (.355, "fan", .80, 5), (.49, "broad", .86, 5), (.62, "long", .80, 3), (.725, "long", .80, 1)], glass=["amber", "amber", "rose", "opal", "ice", "ice"], vein=["27d", "30d", "30c", "35b", "40b", "50a"], lamp=["27f", "27f", "30e", "35e", "35d", "40c"]),
    D=dict(g=Great(66.5, 9, 72, 98, 70, 4.8, 15.0, cup=.30, p=1.2), a0=0, K=4, hoop=(-1.5, 5.2), lift=1.4, rows=[(.125, "covert", 1.05, 3), (.265, "broad", .70, 4), (.42, "broad", .74, 4), (.56, "long", .68, 3), (.70, "long", .72, 1)], glass=["amber", "rose", "rose", "ice", "ice"], vein=["27d", "27d", "30c", "35b", "40a"], lamp=["27f", "27f", "30e", "30d", "35c"]),
    E=dict(g=Great(71, -9, -105, -35, 67, 5.8, 15.0, um=.48, cup=-.20, p=1.1), a0=0, K=5, hoop=(0, -5.2), lift=1.5, loose=True, rows=[(.125, "drop", .92, 3), (.255, "drop", 1.02, 4), (.40, "drop", 1.12, 5), (.555, "drop", 1.05, 4), (.68, "willow", 1.10, 3), (.775, "willow", 1.10, 1)], glass=["opal", "rose", "rose", "opal", "ice", "ice"], vein=["30d", "30d", "35c", "40b", "50a", "50a"], lamp=["30f", "30e", "35e", "35d", "40d", "40c"]))
def basis(y, z): y = nrm(y); x = nrm(np.cross(y, z)); return x, y, np.cross(x, y)
def lay(g, rows, seed, lift=1.35, loose=False):
    """Where the leaves of one great petal go: list of (row, shape, scale, base point, axes). loose "turned": the leaves of a row stand a metre apart in depth and turn left and right in turn, so that a petal seen from its edge is no row of ribbons. True: hanging petals; no row hangs level, no two drops are alike, every third one is a slim blade."""
    r = np.random.default_rng(seed); out = []
    for i, (ub, shp, sc, n) in enumerate(rows):
        v = np.linspace(-1, 1, n) if n > 1 else np.zeros(1); lf = LEAF[shp if shp != "long" else "long_l"]; um, ut = ub + lf.reach * sc * .55 / g.L, ub + lf.reach * sc / g.L; edge = 1 - lf.W * sc * .40 / g.w(um); v = v * max(edge, .0); q0 = r.permutation(n); q1 = r.permutation(n)
        for j, q in enumerate(v):
            s = sc * r.uniform(.96, 1.04); sh = shp if shp != "long" else ("long_l" if q < 0 or (n == 1 and seed % 2) else "long_r"); k = (j % 2 - .5) * .5; ub_ = ub; roll = r.uniform(-4, 4)
            if loose == "turned": roll = r.uniform(4, 13) * (1 if (j + i) % 2 else -1); ub_ = max(ub + ((j % 2) - .5) * .034 + r.uniform(-.006, .006), .105)
            elif loose: s = sc * mix(.76, 1.18, (q0[j] + r.uniform(.2, .8)) / n) if n > 1 else sc; ub_ = max(ub + (mix(-.045, .045, (q1[j] + .5) / n) + r.uniform(-.008, .008) if n > 1 else 0), .115); sh = ("willow" if shp == "drop" else shp) if (i + j + seed) % 3 == 0 and i else shp; roll = r.uniform(10, 25) * (1 if r.random() < .5 else -1); f = LEAF[sh]; ut = ub_ + f.reach * s / g.L
            vb, vt = q * (.86 if i else .95), q * mix(1.0, .92, max(ut - .8, 0) / .2); B = g.at(ub_, vb, -lift + k); E_ = g.at(min(ut, 1.0), vt, lift * .9 + k + r.uniform(-.25, .25))
            if ut > 1: E_ = E_ + (ut - 1) * g.L * nrm(g.at(1.0, 0) - g.at(.97, 0))
            z = g.normal(um, q); x, y, z = basis(E_ - B, z); a = np.radians(roll); x, z = x * np.cos(a) + z * np.sin(a), z * np.cos(a) - x * np.sin(a); out.append((i, sh, s, B, np.stack([x, y, z], 1)))
    return out
class Touch:
    """Keeps glass off glass: finds leaves that touch and pushes them apart, so that they lie over each other as real petals do."""
    def __init__(s):
        s.sh = {}
        for k, f in LEAF.items():
            def pts(nu, nv): u, v = np.meshgrid(np.linspace(.008, .995, nu), np.sin(np.linspace(-1.56, 1.56, nv)), indexing="ij"); m = f.at(u, v, 0); a, b = f.at(u, v, 1), f.at(u, v, -1); n = nrm(np.cross(np.gradient(m, axis=0), np.gradient(m, axis=1))); return ((a + b) / 2).reshape(-1, 3), n.reshape(-1, 3), (np.linalg.norm(a - b, axis=-1) / 2).ravel()
            m, n, t = pts(110, 41); q, _, tq = pts(34, 13); b = f.base; z = np.cross([1, 0, 0], b); q = np.r_[q, (b * 1.55 + z * 1.0)[None], (b * -.6)[None], (b * -1.6)[None]]; tq = np.r_[tq, .52, .36, .2]; s.sh[k] = (m, n, t, cKDTree(m), q, tq, f.reach, m.min(0) - 1.1, m.max(0) + 1.1)      # leaf, and the samples tested against others: leaf, lamp, calyx
    def pair(s, na, nb, Ma, Mb, sa, sb, gap):
        """How deep leaf a sits in leaf b (below zero: free), the push on a, and where."""
        q, tq = s.sh[na][4:6]; m, n, t, tree, *_, lo, hi = s.sh[nb]; A = Mb[:, :3]; w = q @ Ma[:, :3].T + Ma[:, 3]; loc = (w - Mb[:, 3]) @ A / sb ** 2; k = np.flatnonzero(((loc > lo) & (loc < hi)).all(1))
        if not len(k): return None
        dd, i = tree.query(loc[k], distance_upper_bound=1.6); ok = np.isfinite(dd)
        if not ok.any(): return None
        k, i = k[ok], i[ok]; r = loc[k] - m[i]; h = (r * n[i]).sum(1); lat = np.linalg.norm(r - n[i] * h[:, None], axis=1); d = np.where(lat < .16, t[i] + tq[k] * sa / sb + gap - np.abs(h), -9); j = int(np.argmax(d)); return float(d[j]) * sb, (A @ n[i[j]]) / sb * (1 if h[j] >= 0 else -1), w[k[j]]
    def hits(s, names, M, first, gap, pairs=None):
        """Pairs (a, b, push on a, depth, place) among placements M; a runs over the first ones only. pairs: look only at these. s.near then lists the pairs less than 40 cm apart."""
        reach = np.array([s.sh[n][6] for n in names]); sc = np.linalg.norm(M[:, :, 1], axis=1); out, near = [], []
        if pairs is None: mid = M[:, :, 3] + M[:, :, 1] * (reach * .5)[:, None]; rad = reach * sc * .60; tr = cKDTree(mid); pairs = [(a, b) for a in range(first) for b in tr.query_ball_point(mid[a], rad[a] + rad.max()) if b != a and np.linalg.norm(mid[a] - mid[b]) < rad[a] + rad[b]]; full = True
        else: full = False
        for a, b in pairs:
            q = s.pair(names[a], names[b], M[a], M[b], sc[a], sc[b], gap)
            if q is None: continue
            if q[0] > -.4: near.append((a, b))
            if q[0] > 0: out.append((a, b, q[1], q[0], q[2]))
        if full: s.near = near
        return out
def settle(names, M, turns, steps=60, gap=.06, keep=None, log=False):
    """Move and tilt the leaves M (n, 3, 4) until none touch; those that cannot get free shrink a little. turns: rotations about Z (degrees) under which the whole set repeats. keep: function that returns extra pushes (n, 3)."""
    s = Touch(); M = M.copy(); M0 = M.copy(); n = len(M); R_ = [np.eye(3)] + [R("z", a)[0] for a in turns]; reach = np.array([s.sh[k][6] for k in names]); size0 = np.linalg.norm(M[:, :, 1], axis=1); size = size0.copy()
    for k in range(steps):
        W = np.concatenate([r @ M for r in R_]); H = s.hits(list(names) * len(R_), W, n, gap, None if k % 6 == 0 else s.near); D, Q = np.zeros((n, 3)), np.zeros((n, 3)); mid = M[:, :, 3] + M[:, :, 1] * (reach * .5)[:, None]; L2 = (reach * size) ** 2 / 7; busy = np.zeros(n)
        for a, b, d, x, w in H:
            x = min(x, .7) * .5; r = R_[b // n].T; c = b % n; D[a] += d * x; Q[a] += np.cross(w - mid[a], d) * x / L2[a]; D[c] -= r @ d * x; Q[c] -= np.cross(r @ w - mid[c], r @ d) * x / L2[c]; busy[a] += 1; busy[c] += 1
        l = np.linalg.norm(D, axis=1, keepdims=True); D *= np.minimum(1, .5 / np.maximum(l, 1e-9)); l = np.linalg.norm(Q, axis=1, keepdims=True); Q *= .6 * np.minimum(1, .03 / np.maximum(l, 1e-9)); D += 0 if keep is None else keep(M); g = np.where((busy > 0) & (k > steps * .45) & (size > .80 * size0), .992, 1); size *= g
        for i in range(n):
            if busy[i]: th = np.linalg.norm(Q[i]); rot = R(Q[i] / th, np.degrees(th))[0] if th > 1e-7 else np.eye(3); M[i, :, :3] = rot @ M[i, :, :3] * g[i]; M[i, :, 3] = mid[i] - M[i, :, 1] * reach[i] * .5
        M[:, :, 3] += D + ((M0[:, :, 3] - M[:, :, 3]) * .02 if k < steps * .6 else 0)
        if log and k % 10 == 9: print("settle", k, len(H), round(max([h[3] for h in H], default=0), 2), "moved", round(float(np.abs(M - M0)[:, :, 3].max()), 2), "smallest", round(float((size / size0).min()), 2), flush=True)
        if not H and k > 5: break
    return M, sorted({h[0] for h in H})
DATA = os.environ.get("BLOOM_DATA") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "bloom_data.npz"); KEEP = {}
def stored(key, config, make):
    """The result of a slow calculation, kept in bloom_data.npz as long as its settings (config) don't change."""
    h = hashlib.md5(repr(config).encode()).hexdigest()[:12]
    if not KEEP and os.path.exists(DATA): KEEP.update({k: v for k, v in np.load(DATA).items()})
    if f"{key}_{h}" not in KEEP:
        print("bloom: calculating", key, flush=True); v = make(); [KEEP.pop(k) for k in list(KEEP) if k.startswith(key + "_")]; KEEP[f"{key}_{h}"] = np.asarray(v); np.savez_compressed(DATA, **KEEP)
    return KEEP[f"{key}_{h}"]
def arms_push(M):
    """The four arms run between the petals: leaves keep clear of them."""
    P = np.concatenate([(R("z", a)[0] @ q.T).T for a in (15, 45) for q in arm_lines()]); c = M[:, :, 3][:, None] + M[:, :, 1][:, None] * np.linspace(1, 21, 9)[None, :, None]; d = c[:, :, None] - P[None, None]; l = np.linalg.norm(d, axis=-1); i = l.reshape(len(M), -1).argmin(1); m = l.reshape(len(M), -1)[np.arange(len(M)), i]; v = d.reshape(len(M), -1, 3)[np.arange(len(M)), i]; return nrm(v * [1, 1, .3]) * np.clip(5.2 - m, 0, .3)[:, None]
def places():
    """Every leaf of the great petals: {(tier, variant): [(row, shape, scale, base point, axes)]}, two variants per tier, settled together."""
    L = {(t, k): lay(q["g"], q["rows"], 40 + k + 10 * ord(t), q["lift"], q.get("loose", False)) for t, q in TIERS.items() for k in (0, 1)}; W = {t: np.radians(TIERS[t]["a0"]) for t in TIERS}; names, M = [], []; turn = {(t, k): R("z", TIERS[t]["a0"] + 30 * k)[0] for t, k in L}
    for t, l in L.items():
        for i, sh, s, B, ax in l: names.append(sh); M.append(turn[t] @ np.c_[ax * s, B])
    def make(): m, left = settle(names, np.array(M), (60, -60), 54, keep=arms_push, log=True); print("still touching:", len(left), [names[i] for i in left]); return m
    X = stored("petals", (TIERS_KEY(), LEAVES_KEY(), 6), make); n = 0
    for t, l in L.items():
        for j, (i, sh, s, B, ax) in enumerate(l): m = turn[t].T @ X[n]; s = float(np.linalg.norm(m[:, 1])); m[:, :3] /= s; l[j] = (i, sh, s, m[:, 3], m[:, :3]); n += 1
    return L
def piercing(names, M):
    """A test for stems: how many of 34 points along the curve p0 p1 p2 p3 lie in a leaf, or nearer than 20 cm to one."""
    s = Touch(); tr = cKDTree(M[:, :, 3] + M[:, :, 1] * 8); sc = np.linalg.norm(M[:, :, 1], axis=1)
    def test(*p):
        q = bez(*[c[None] for c in p], 40)[0][3:-3]; bad = 0
        for b in tr.query_ball_point(q.mean(0), 20):
            m, n, t, tree = s.sh[names[b]][:4]; A = M[b, :, :3]; loc = (q - M[b, :, 3]) @ A / sc[b] ** 2; dd, j = tree.query(loc, distance_upper_bound=.9); f = np.isfinite(dd)
            if f.any(): r = loc[f] - m[j[f]]; h = (r * n[j[f]]).sum(1); lat = np.linalg.norm(r - n[j[f]] * h[:, None], axis=1); bad += int(((np.abs(h) < t[j[f]] + .20) & (lat < .2)).sum())
        return bad
    return test
def around(p0, p3, r): d = nrm(p3 - p0); x = nrm(np.cross(d, [.3, .2, 1.])); y = np.cross(d, x); return [(x * np.cos(a) + y * np.sin(a)) * r for a in np.arange(8) * TAU / 8 + r] if r else [np.zeros(3)]
def route(p0, p1, p2, p3, names, M, ok):
    """Small sideways bends that lead the heart's stems past the leaves in their way (n, 3)."""
    test = piercing(names, M); out = np.zeros((len(p0), 3)); left = 0
    for i in np.flatnonzero(ok):
        best = (99, 0, out[i])
        for r in (0, .8, 1.6, 2.6, 3.8):
            if best[0]: best = min([best] + [(test(p0[i], p1[i] + o, p2[i] + o, p3[i]), r, o) for o in around(p0[i], p3[i], r)], key=lambda q: q[:2])
        out[i] = best[2]; left += best[0] > 0
    print("stems still in the way:", left); return out
def graft(P, twig, E, names, M):
    """Where each twig springs from: branch, point on it and a slight bend (n, 5). The nearest point, unless a leaf is in the way or the twig would have to turn back in a hook; then the nearest one with a free and direct path."""
    test = piercing(names, M); out = []; left = 0; m = P.shape[1]; tg = nrm(np.gradient(P, axis=1))
    for i, (e, d) in enumerate(E):
        l = np.linalg.norm(P - e, axis=-1); q = bez(P.reshape(-1, 3), (P + tg * l[..., None] * .42).reshape(-1, 3), (e - d * l[..., None] * .42).reshape(-1, 3), np.broadcast_to(e, (len(P) * m, 3)), 12); way = np.linalg.norm(np.diff(q, axis=1), axis=-1).sum(1).reshape(l.shape) / np.maximum(l, .5)
        far = np.linalg.norm(P - (e - d * 6), axis=-1); far[:, :J0] = 1e9; far += 60 * np.clip(way - 1.10, 0, .6) + 30 * (l < 1.6); k0 = int(np.argmin([np.min(np.linalg.norm(p[2:] - (e - d * 5), axis=1)) for p in P])); j0 = int(np.argmin(far[k0])); k0, j0 = (k0, j0) if far[k0, j0] < far.min() + 4 else divmod(int(far.argmin()), m); far = far - far[k0, j0]; far[k0, j0] = -99; best = (99, 0)
        for c in np.argsort(far, axis=None)[:70:3] if test(*twig(k0, j0, e, d)) else [k0 * m + j0]:
            k, j = divmod(int(c), m); q = twig(k, j, e, d); z = 3 * max(far[k, j] - 6, 0) / 6
            for r in (0, .5, 1.0):
                if not best[0]: break
                best = min([best] + [(test(q[0], q[1] + o, q[2] + o, q[3]) + z, len(out), k, j, *o) for o in around(q[0], q[3], r)], key=lambda z: z[0])
        out.append(best[2:]); left += best[0] > 0
    print("twigs still in the way:", left); return np.array(out, float)
def TIERS_KEY(): return [(t, sorted((k, v) for k, v in q["g"].__dict__.items() if np.ndim(v) == 0), round(float(q["g"].r[-1]), 3), round(float(q["g"].z[-1]), 3), q["rows"], q["a0"], q["lift"]) for t, q in sorted(TIERS.items())]
def LEAVES_KEY(): u = {n for q in TIERS.values() for _, n, *_ in q["rows"]} | {"long_l", "long_r", "willow"}; return [(k, sorted((a, b) for a, b in SHAPES[k].items() if a not in ("lip", "R", "fe"))) for k in sorted(SHAPES) if k in u] + [(t, str(q.get("loose", False))) for t, q in sorted(TIERS.items())]      # what decides whether two leaves touch
def bez(p0, p1, p2, p3, m): t = np.linspace(0, 1, m)[None, :, None]; p0, p1, p2, p3 = [np.asarray(p, float)[:, None] for p in (p0, p1, p2, p3)]; return (1 - t) ** 3 * p0 + 3 * t * (1 - t) ** 2 * p1 + 3 * t * t * (1 - t) * p2 + t ** 3 * p3
TWIG = 10     # sides of a twig
J0 = 4      # a branch belongs to its petal from its fifth point on, some six metres out; the piece before that is led through the weave for every petal by itself (roots)
def branch_lines(q):
    """The K branches of a great petal: centre lines (K, 44, 3) from the coronet's hoop outwards, a few metres behind the leaves, and their radius."""
    g, K = q["g"], q["K"]; m = 44; t = np.linspace(0, 1, m); vk = np.linspace(-.80, .80, K); end = .80 - .16 * np.abs(vk / .8) ** 2; dep = lambda u: -(q["lift"] + 1.15 + 1.0 * np.sin(np.pi * np.clip(u / .85, 0, 1)) ** .8); hr, hz = q["hoop"]; P = []
    for v, e in zip(vk, end): u = e * t; p = g.at(u, v * mix(.95, 1, sm(u, 0, .2)), dep(u)); y = v * g.wb * .9; h = np.array([np.sqrt((RR + hr) ** 2 - y * y), y, hz]); w = (1 - sm(np.arange(m), 0, 5))[:, None]; p = p * (1 - w) + (h + (p - p[0]) * .8) * w; P.append(p)
    return np.array(P), np.array([mix(.36 if K % 2 and i == K // 2 else .28, .07, t ** 1.2) for i in range(K)])
YS = 16      # sides of a cast Y-piece
def crotch(name, B, rb, Q, rt):
    """Cast Y-piece where a twig leaves its branch. B: branch as a dense line with radius rb, Q: twig, dense, with radius rt. Its section is the band around both pipes, a circle at the foot that opens to an egg; both pipes come out of its end."""
    d, k = cKDTree(B).query(Q); go = np.flatnonzero(d > rb[k] + rt * .72); t1 = int(go[0]) if len(go) else len(Q) - 1; on = np.flatnonzero(d > .22 * rb[k]); t0 = min(int(on[0]) if len(on) else 0, t1 - 1); L = np.r_[0, np.linalg.norm(np.diff(Q, axis=0), axis=1).cumsum()]; Lb = np.r_[0, np.linalg.norm(np.diff(B, axis=0), axis=1).cumsum()]; tb = nrm(np.gradient(B, axis=0))
    e1 = Q[t1] - B[k[t1]]; a0, a1 = L[t0], L[t1]; a0 = min(max(a0, a1 - .85), a1 - .40); s = np.r_[a0 - .20, a0 - .17, a0 - .10, mix(a0, a1, np.array([.10, .38, .66, .90])), a1 + .05, a1 + .07]; grow = np.array([1.02, 1.17, 1.20, 1.20, 1.20, 1.21, 1.22, 1.20, 1.08]); P, N = [], []; f = np.arange(YS) / YS * TAU
    for x, g in zip(s, grow):
        q = np.array([np.interp(x, L, Q[:, a]) for a in range(3)]); j = int(np.argmin(np.linalg.norm(B - (q if x >= 0 else B[max(k[0], 0)]), axis=1))); xb = Lb[j] + min(x, 0); c = np.array([np.interp(xb, Lb, B[:, a]) for a in range(3)]); t = tb[j]; o = q - c if x > 0 else 0 * c; e = nrm(e1 - t * (e1 @ t)); w = np.cross(t, e); y = max(float(o @ e), 0); r1, r2 = float(np.interp(xb, Lb, rb)) * g, float(np.interp(x, L, rt)) * (g + .06)
        n = np.stack([np.cos(f), np.sin(f)], 1); far = n[:, 0] * y + r2 > r1; u = np.where(far[:, None], [y, 0], [0, 0]) + n * np.where(far, r2, r1)[:, None]; P.append(c + u[:, :1] * e + u[:, 1:] * w); N.append(n[:, :1] * e + n[:, 1:] * w)
    P, N = np.array(P), np.array(N); T_ = grid_tris(len(s), YS, False, True); n = len(s) * YS; c = P[-1].mean(0); j = np.arange(YS); T_ = np.concatenate([T_, np.stack([n + j, n + (j + 1) % YS, np.full(YS, n + YS)], 1)]); t = nrm(P[-1].mean(0) - P[-3].mean(0)); add(name, "bronze", np.r_[P.reshape(-1, 3), P[-1], c[None]], np.r_[N.reshape(-1, 3), np.tile(t, (YS + 1, 1))], np.zeros((n + YS + 1, 2)), T_)
def branches(name, q, leaves):
    """The veins of a great petal: K tapering branches, and every leaf's twig springs from the nearest one out of a cast Y-piece. A branch ends in a cast bud where its last twig leaves it. Adds the fittings to assembly `name`; returns the lines of all stems with their radius and the leaf they carry (-1: none), and the branches' lines."""
    K = q["K"]; m = 44; P, rr = branch_lines(q); key = (TIERS_KEY(), LEAVES_KEY()); nms, Ms = [l[1] for l in leaves], np.array([np.c_[l[4] * l[2], l[3]] for l in leaves]); mesh = name + "_stems"; put(name, mesh)
    def twig(k, j, e, d): tg = nrm(P[k][min(j + 1, m - 1)] - P[k][max(j - 1, 0)]); l = np.linalg.norm(e - P[k][j]); return P[k][j], P[k][j] + tg * l * .42, e - d * l * .42, e
    E = [(B - ax @ LEAF[sh].base * 1.95 * s, ax @ LEAF[sh].base) for i, sh, s, B, ax in leaves]; Q, S0 = [], []; C = stored("twigs_" + name[-2:], (key, 20), lambda: graft(P, twig, E, nms, Ms))
    for (k, j, *o), (e, d), l in zip(C, E, leaves): k, j = int(k), int(j); q_ = twig(k, j, e, d); Q.append((q_[0], q_[1] + o, q_[2] + o, e + d * .12 * l[2])); S0.append(rr[k][j])
    last = np.array([max([int(c[1]) for c in C if int(c[0]) == k] + [16]) for k in range(K)]) + .9; sp = [CubicSpline(np.arange(m), P[k]) for k in range(K)]; L = [J0 + (min(e, m - 1) - J0) * np.linspace(0, 1, 34) ** 1.35 for e in last]; pb, rb = np.array([sp[k](x) for k, x in enumerate(L)]), np.array([np.interp(x, np.arange(m), rr[k]) for k, x in enumerate(L)]); x_ = [np.linspace(J0, l[-1], 240) for l in L]; pipes(mesh, "bloom_stem", [sp[k](x) for k, x in enumerate(x_)], [np.interp(x, np.arange(m), rr[k]) for k, x in enumerate(x_)])
    e, d = pb[:, -1], nrm(pb[:, -1] - pb[:, -2]); x, y, z = basis(d, np.array([[0, .13, 1.]])); put(name, "bloom.tip", frames(e - d * .03, x, y, z, rb[:, -1] / .10))      # the bud at the end of a branch
    d = np.array([sp[k](J0, 1) for k in range(K)]); x, y, z = basis(d, np.array([[0, .13, 1.]])); put(name, "bloom.sleeve", frames(pb[:, 0], x, y, z, rb[:, 0] / .28))      # the cast coupling where the branch meets its root
    a0, a1, a2, a3 = np.array(Q).transpose(1, 0, 2); tw = bez(a0, a1, a2, a3, 12); rt = np.array([np.interp(np.linspace(0, 1, 12), [0, .25, 1], [min(.149, .8 * s0), .105, .149 * l[2]]) for l, s0 in zip(leaves, S0)]); tubes(mesh, "bloom_stem", tw, rt, TWIG, ends=False); dt = bez(a0, a1, a2, a3, 70); x = np.linspace(J0, m - 1, 700)
    for i, c in enumerate(C): k = int(c[0]); crotch(mesh, sp[k](x), np.interp(x, np.arange(m), rr[k]), dt[i], np.interp(np.linspace(0, 1, 70), np.linspace(0, 1, 12), rt[i]))
    cj, cd, cs = [], [], []
    for w in (11, 19, 27, 34):      # slender hoops tie the branches together, with a collar at every crossing
        on = np.flatnonzero(last > w)
        if len(on) < 2 or (np.diff(on) > 1).any(): continue
        p = P[on, w]; s = np.linspace(0, len(on) - 1, 5 * len(on)); c = np.stack([np.interp(s, np.arange(len(on)), p[:, a]) for a in range(3)], 1); c = np.apply_along_axis(lambda f: np.convolve(np.pad(f, 3, mode="reflect", reflect_type="odd"), np.ones(7) / 7, "valid"), 0, c); tubes(mesh, "bloom_stem", c, .055, 6); cj += list(P[on, w]); cd += list(nrm(P[on, w + 1] - P[on, w - 1])); cs += list(rr[on, w])
    x, y, z = basis(np.array(cd), np.array([[0, .13, 1.]])); put(name, "bloom.collar", frames(np.array(cj), x, y, z, np.array(cs) / .19 * .97)); return [(p, r, -1) for p, r in zip(pb, rb)] + [(p, r, i) for i, (p, r) in enumerate(zip(tw, rt))]
def cord(sg, t):
    """One cord of the weave at azimuth 0: centre, sideways, outwards and forwards directions at t = 0…1 (one turn around the ring's section in 30 degrees)."""
    f = t * TAU; th = sg * t * TAU / 12; o = .40 * sg * np.cos(4 * f); C_ = np.stack([np.cos(th), np.sin(th), 0 * th], 1); nv = nrm(np.stack([np.cos(f) / RA, np.sin(f) / RB], 1)); c = C_ * (RR + RA * np.cos(f) + o * nv[:, 0])[:, None]; c[:, 2] = RB * np.sin(f) + o * nv[:, 1]; N = C_ * nv[:, :1]; N[:, 2] = nv[:, 1]; tg = nrm(np.gradient(c, axis=0)); return c, np.cross(tg, N), N, tg
CORDS = ((0, .30, 0), (-.52, .20, -.05), (.52, .20, -.05))      # the three pipes of a cord: how far to the side, radius, outwards
def weave():
    """The coronet as something to keep clear of: [(points, radius, name)], pipes of the cords first, then the hoops and struts inside."""
    out = []; Z = [R("z", 7.5 * k)[0] for k in range(48)]
    for dx, r, dn in CORDS: out.append((np.concatenate([(c + s_ * dx + N * dn) @ z.T for sg in (1, -1) for c, s_, N, _ in [cord(sg, np.linspace(0, 1, 420))] for z in Z]), r, "cord"))
    a = np.arange(3600) * TAU / 3600; ring = lambda r, z: np.stack([r * np.cos(a), r * np.sin(a), np.full(3600, z)], 1)
    for r_, z_, w_ in ((RR, 5.2, .34), (RR + 1.5, 5.2, .30), (RR - 1.5, 5.2, .30), (RR, -5.2, .34), (RR + 3.9, 0, .34), (RR - 3.9, 0, .34), (RR, 0, .55)): out.append((ring(r_, z_), w_, f"hoop {r_ - RR:g} {z_:g}"))
    c = [np.array([r_, 0, z_]) for r_, z_ in ((RR, 5.2), (RR + 3.9, 0), (RR, -5.2), (RR - 3.9, 0))]; q = np.concatenate([np.linspace(c[i], c[(i + 1) % 4], 60) for i in range(4)]); out.append((np.concatenate([q @ z.T for z in Z]), .14, "strut")); q = np.linspace([RR - 1.5, 0, 5.2], [RR + 1.5, 0, 5.2], 30); out.append((np.concatenate([q @ R("z", 3.75 * k + 1.875)[0].T for k in range(96)]), .10, "tie"))
    b = np.radians(3.75 + 7.5 * np.arange(48)); g = np.concatenate([np.stack([(RR - 3.9 - e) * np.cos(b), (RR - 3.9 - e) * np.sin(b), 0 * b], 1) for e in (0, .5)]); out.append((g, .45, "lug")); b = np.radians(HUB_AZ(1)); out.append((np.stack([RR * np.cos(b), RR * np.sin(b), np.full(24, -5.2)], 1), .50, "lug")); return out
def HUB_AZ(h): k = np.arange(24); s = np.where(k % 2, -1, 1); z0, r0, rc, r1, z1, az0, off = HUBS[h]; return az0 + 15 * (k + s) + s * off      # where the rods of hub h reach the coronet
def lead(ends):
    """Leads the root of every branch from its hoop out through an open mesh of the weave. ends: rows of (end point, direction there, radius, first azimuth, hoop radius, hoop height, way out). Returns (n, 6): metres along the hoop, bends of the two handles (sideways and across), room left to the nearest pipe."""
    W = [(cKDTree(p), r, n) for p, r, n in weave()]; T_ = np.linspace(0, 1, 30); r = np.random.default_rng(3); weigh = np.array([1, .6, .6, .5, .5]); n = len(ends); line, best = [None] * n, [(1e9, None, -9)] * n
    def search(i, tries, wide):
        e, d, r_, az, hr, hz, go = ends[i]; own = f"hoop {hr - RR:g} {hz:g}"; js = [j for j in range(n) if j != i and line[j] is not None and np.linalg.norm(line[j][-1] - e) < 13]; tr0 = cKDTree(np.concatenate([line[j] for j in js])) if js else None; nr = np.repeat([ends[j][2] for j in js], 30); feet = np.array([line[j][0] for j in js])
        def judge(X):
            q = root_line(e, d, az, hr, hz, go, X, T_); f = q.reshape(-1, 3); room = np.full(len(f), 9.); s0 = q[:, 0]; foot = np.full(len(X), 9.)
            for tr, w, m in W:
                dd = np.minimum(tr.query(f, distance_upper_bound=1.2)[0], 1.2) - w - r_; room = np.minimum(room, np.where(np.tile(T_ < .3, len(X)), 9, dd) if m == own else dd)
                if m != own: foot = np.minimum(foot, np.minimum(tr.query(s0, distance_upper_bound=2)[0], 2) - w - .44)      # the shoe on the hoop is wider than the pipe
            if js: dd, j = tr0.query(f, distance_upper_bound=1.2); room = np.minimum(room, np.where(np.isfinite(dd), dd - nr[np.minimum(j, len(nr) - 1)], 1.2) - r_); foot = np.minimum(foot, np.linalg.norm(feet[None] - s0[:, None], axis=2).min(1) - .74)
            room = np.minimum(room.reshape(len(X), -1).min(1), foot); return np.abs(X) @ weigh + 60 * np.clip(.075 - room, 0, None), room
        for _ in range(tries):
            X = np.zeros((1, 5)); c, m = judge(X); b = (c[0], X[0], m[0])
            if b[2] < .075:
                for k, (nn, w) in enumerate(((90, 1.0), (120, 1.0), (120, .5), (90, .25), (60, .12), (60, .06))):      # looks around, then closer and closer to the best way found
                    X = np.clip((b[1] if k > 1 else 0) + r.normal(0, w * (wide if k < 3 else 1), (nn, 5)) * [.85, .6, .5, .45, .35], -2.6, 2.6); c, m = judge(X); q = int(np.argmin(c)); b = (c[q], X[q], m[q]) if c[q] < b[0] else b
            if b[0] < best[i][0]: best[i] = b
        line[i] = root_line(e, d, az, hr, hz, go, best[i][1][None], T_)[0]
    for i in range(n): search(i, 1, 1)
    for k in range(4):
        left = [i for i in range(n) if best[i][2] < .05]; print("roots without room:", len(left), flush=True)
        for i in left: best[i] = (1e9, None, -9); search(i, 4, 1.4)
        for i in [j for i in left if best[i][2] < .05 for j in range(n) if j != i and np.linalg.norm(line[j][0] - line[i][0]) < 2.2]: best[i] = (1e9, None, -9); search(i, 2, 1.2)      # its neighbours move over
    o = np.array([(*b[1], b[2]) for b in best]); print("roots:", n, "tightest", round(float(o[:, 5].min()), 3), "touching", int((o[:, 5] < 0).sum()), "under 5 cm", int((o[:, 5] < .05).sum()), "furthest slide", round(float(np.abs(o[:, 0]).max()), 2), "mean", round(float(np.abs(o[:, 0]).mean()), 2), flush=True); return o
def root_line(e, d, az, hr, hz, go, X, t):
    """Curves (n, len(t), 3) from the hoop to the end e, where they arrive along d. go: the way out in the plane of the radius (outwards, up). X: rows of metres along the hoop, bends of the first and the second handle."""
    X = np.atleast_2d(X)[:, :5]; a = az + X[:, 0] / hr; c, s_ = np.cos(a), np.sin(a); S_ = np.stack([hr * c, hr * s_, np.full(len(a), hz)], 1); out = np.stack([c * go[0], s_ * go[0], np.full(len(a), go[1])], 1); side = np.stack([-s_, c, 0 * c], 1); up = np.cross(out, side); l = np.linalg.norm(e - S_, axis=1)[:, None]; u = t[None, :, None]
    p1, p2 = S_ + out * l * .36 + side * X[:, 1:2] + up * X[:, 2:3], e - d * l * .36 + side * X[:, 3:4] * .8 + up * X[:, 4:5] * .8; return (1 - u) ** 3 * S_[:, None] + 3 * u * (1 - u) ** 2 * p1[:, None] + 3 * u * u * (1 - u) * p2[:, None] + u ** 3 * e
def roots():
    """The first six metres of all 324 branches: from a cast shoe on the coronet's hoop through an open mesh of the weave to the coupling where the petal's own branch begins. Every one finds its way by itself, so nothing cuts through a cord."""
    ends = []; LN = {t: branch_lines(q) for t, q in TIERS.items()}
    for t, i, k, G in poses():
        P, rr = LN[t]; hr, hz = TIERS[t]["hoop"]; z = float(np.cbrt(np.linalg.det(G[:, :3]))); a = np.radians({"A": -6, "B": 38, "C": 66, "D": 84, "E": -88}[t])
        for p, r in zip(P, rr): sp = CubicSpline(np.arange(44), p); at = lambda x: G[:, :3] @ x + G[:, 3]; h = at(p[0]); ends.append((at(p[J0]), nrm(G[:, :3] @ sp(J0, 1)), float(r[J0]) * z, float(np.arctan2(h[1], h[0])), RR + hr, hz, (np.cos(a), np.sin(a))))
    o = stored("roots", (TIERS_KEY(), [(a, b, c, np.round(d, 3).tolist()) for a, b, c, d in poses()], J0, 7), lambda: lead(ends)); go = lambda m: np.array([root_line(e, d, az, hr, hz, w, q, np.linspace(0, 1, m))[0] for (e, d, r, az, hr, hz, w), q in zip(ends, o)]); L = go(9); r1 = np.array([e[2] for e in ends]); rad = (r1 - np.clip(.05 - o[:, 5], 0, .09))[:, None] * np.ones((1, 9))      # the one or two that squeeze through are a little slimmer
    bends(); laid("bloom.roots", go(60), rad[:, 0]); put("bloom", "bloom.roots"); S_ = L[:, 0]; y = nrm(np.stack([-S_[:, 1], S_[:, 0], 0 * S_[:, 0]], 1)); d = nrm(L[:, 1] - S_); x = nrm(d - y * (d * y).sum(1, keepdims=True)); put("bloom", "bloom.shoe", frames(S_, x, y, np.cross(x, y), 1.0)); return list(zip(go(24), r1))
# ------------------------------------------------------------------ growth: sixty great petals, no two alike
FORM = dict(A="011010010110", B="001011010011", C="101001101001", D="010011011010", E="011001010011")      # which of the two sets of branches each petal has
def poses():
    """[(tier, number, form, placement)]: every great petal turns, opens and grows a little differently, as if the flower had grown towards the terrace. turn: degrees about the axis; open: degrees about its root, + towards the axis; size."""
    r = np.random.default_rng(77); out = []; whole = dict(A=0, B=0, C=1.0, D=11.0, E=14.0)
    own = {("A", 8): (5.5, .5, 1.02), ("A", 9): (-4.5, 6.0, .97), ("A", 7): (3.0, -1.0, 1.0), ("E", 7): (-5, 1, 1.02), ("E", 8): (-9, 3.0, .92), ("E", 9): (10, 4.0, .90), ("E", 10): (4, 0, 1.0), ("A", 0): (3, -2.5, 1.02), ("A", 5): (-3.5, 3, .97), ("B", 9): (-4.5, -3.0, 1.04), ("B", 8): (2.4, 3.0, .94), ("B", 11): (3.0, 2.5, .95), ("B", 10): (-1.5, 3.2, .98), ("A", 10): (-3.5, -1.5, .95), ("A", 1): (1.2, -2.0, .97), ("C", 10): (-3, 2.0, .98), ("C", 8): (3, -2.0, 1.03), ("C", 9): (4, 9.0, .95), ("C", 3): (-3, 10.0, .95), ("D", 6): (0, 9.0, .96), ("D", 11): (2, 8.0, .95)}
    for t, q in TIERS.items():
        y, o, s = r.uniform(-2.4, 2.4, 12), r.uniform(-3.2, 3.2, 12), r.uniform(.95, 1.035, 12); hr, hz = q["hoop"]; root = np.array([RR + hr, 0, hz])
        for i in range(12):
            az = q["a0"] + 30 * i; near = min((az - 45) % 90, (45 - az) % 90) < 16; yy, oo, ss = y[i], o[i] - 1.5 * np.cos(np.radians(az - 262)) * (t in "AB"), s[i]      # beside the arms and the cable cars there is little room
            if near and t in "ABC": yy, oo = yy * (.35 if t != "B" else .5), (min(oo, 0) if t == "A" else max(oo, 0) if t == "C" else oo * .6)
            yy, oo, ss = own.get((t, i), (yy, oo, ss)); G = chain(R("z", az + yy + whole[t]), T(*root), R("y", -oo), S(ss), T(*-root)); out.append((t, i, int(FORM[t][i]), np.c_[G[0], G[1]]))
    return out
def breathe(names, M, J, O, group=None, steps=90, gap=.03):
    """The whole flower settles: every leaf hangs in the joint J at the end of its twig and turns there until it touches neither another leaf nor a stem. O: stems and neighbours (n, 5): point, radius, number of the leaf it belongs to. A leaf that finds no room becomes a little smaller."""
    s = Touch(); r = np.random.default_rng(9); n = len(M); M = M.copy(); reach = np.array([s.sh[k][6] for k in names]); size0 = np.linalg.norm(M[:, :, 1], axis=1); size = size0.copy(); tree = cKDTree(O[:, :3]); moved = np.zeros((n, 3))
    def turn(i, q):
        th = np.linalg.norm(q)
        if th > 1e-7: rot = R(q / th, np.degrees(th))[0]; M[i, :, :3] = rot @ M[i, :, :3]; M[i, :, 3] = J[i] + rot @ (M[i, :, 3] - J[i])
    for i in range(n): turn(i, r.normal(0, np.radians(.25), 3))
    for k in range(steps):
        H = s.hits(names, M, n, gap, None if k % 7 == 0 or k == steps - 1 else s.near); Q, D = np.zeros((n, 3)), np.zeros((n, 3)); busy = np.zeros(n); mid = M[:, :, 3] + M[:, :, 1] * (reach * .5)[:, None]; sc = np.linalg.norm(M[:, :, 1], axis=1); far = 0; lst = []
        for a, b, d, x, w in H: lst += [(a, d, x * .5, w), (b, -d, x * .5, w)]
        full = k % 7 == 0 or k == steps - 1
        if full: ball, foot, live, liveF = tree.query_ball_point(mid, reach * sc * .62 + .3), tree.query_ball_point(M[:, :, 3] - M[:, :, 1] * .7, 2.1 * sc), range(n), range(n)
        go, goF = [], []; stuck = []
        for a in live:      # the blade
            near = np.asarray(ball[a], int); near = near[O[near, 4] != a]
            if not len(near): continue
            m, nn, th, tr, *_, lo, hi = s.sh[names[a]]; A = M[a, :, :3]; loc = (O[near, :3] - M[a, :, 3]) @ A / sc[a] ** 2; ib = ((loc > lo - .5) & (loc < hi + .5)).all(1)
            if not ib.any(): continue
            near, loc = near[ib], loc[ib]; dd, j = tr.query(loc, distance_upper_bound=1.7); ok = np.isfinite(dd)
            if not ok.any(): continue
            near, loc, j = near[ok], loc[ok], j[ok]; q = loc - m[j]; h = (q * nn[j]).sum(1); lat = np.linalg.norm(q - nn[j] * h[:, None], axis=1); pen = np.where(lat < .25, th[j] + (O[near, 3] + gap) / sc[a] - np.abs(h), -1); e = int(np.argmax(pen)); go.append(a)
            if pen[e] > 0: far += 1; stuck.append((a, "blade", round(float(pen[e] * sc[a]), 2), int(O[near[e], 4]))); lst.append((a, -(A @ nn[j[e]]) / sc[a] * (1 if h[e] >= 0 else -1), float(pen[e] * sc[a]), O[near[e], :3]))
        for a in liveF:      # the calyx: a capsule 2 m long around the leaf's foot
            near = np.asarray(foot[a], int); near = near[O[near, 4] != a]
            if not len(near): continue
            b_ = M[a, :, :3] @ LEAF[names[a]].base; w = O[near, :3] - M[a, :, 3]; x = np.clip(w @ b_ / sc[a] ** 2, -1.9, .4); v = w - x[:, None] * b_; l = np.linalg.norm(v, axis=1); pen = np.interp(x, [-1.9, -1.3, -.4, .4], [.24, .24, .58, .70]) * sc[a] + O[near, 3] + .04 - l; e = int(np.argmax(pen)); pen[e] > -.35 and goF.append(a)
            if pen[e] > 0: far += 1; stuck.append((a, "calyx", round(float(pen[e]), 2), int(O[near[e], 4]))); lst.append((a, -v[e] / max(l[e], 1e-6), float(pen[e]), M[a, :, 3] + x[e] * b_))
        if full: live, liveF = go, goF
        for a, d, x, w in lst:
            x = min(x, .5); arm = w - J[a]; Q[a] += np.cross(arm, d) * x / max(arm @ arm, 9); busy[a] = max(busy[a], x)
            if arm @ arm < 20: D[a] += d * x * .3
        l = np.linalg.norm(Q, axis=1, keepdims=True); Q *= .7 * np.minimum(1, .035 / np.maximum(l, 1e-9)); new = moved + D; new *= np.minimum(1, .12 / np.maximum(np.linalg.norm(new, axis=1, keepdims=True), 1e-9)); M[:, :, 3] += new - moved; moved = new
        for i in np.flatnonzero(busy): turn(i, Q[i])
        g = np.where((busy > .02) & (k > steps * .4) & (size > .78 * size0), .992, 1.); size *= g; M[:, :, :3] *= g[:, None, None]; M[:, :, 3] = J + (M[:, :, 3] - J) * g[:, None]
        if k == 0 or k == steps - 1: c = defaultdict(int); [c.__setitem__(q_, c[q_] + 1) for q_ in (tuple(sorted((names[h[0]], names[h[1]]))) + (group is not None and group[h[0]] == group[h[1]],) for h in H)]; print(sorted(c.items(), key=lambda q_: -q_[1])[:12])
        if k % 10 == 9 or k == 0: print("breathe", k, "leaves", len(H) // 2, "deepest", round(max([h[3] for h in H], default=0), 2), "stems", far, "smallest", round(float((size / size0).min()), 2), [(names[q[0]], group[q[0]] if group else "") + q[1:] for q in stuck[:6]], flush=True)
        if not lst or (k % 7 == 0 and k > 6 and max([h[3] for h in H] + [q[2] for q in stuck], default=0) < gap * .8): break      # nothing touches; a few leaves lie a centimetre apart
    return M, sorted({h[0] for h in H})
def neighbours():
    """Points of what hangs close to the Bloom and belongs to `cables`: chains, the two landings with their stairs, and the way of the cable cars. Kept in bloom_data.npz (n, 3); measured on 24 December."""
    if not KEEP and os.path.exists(DATA): KEEP.update({k: v for k, v in np.load(DATA).items()})
    return KEEP.get("near_cables", np.zeros((0, 3), np.float32)).astype(float)

# ------------------------------------------------------------------ units
GLASS = dict(honey="bloom_honey", ruby="bloom_ruby", blush="bloom_blush", prism="bloom_prism", ice="bloom_ice", rose="bloom_rose", amber="bloom_amber", opal="bloom_opal", cobalt="bloom_cobalt"); UNITS = set(); HQ = dict(broad=(56, 72, 36), fan=(54, 72, 36), long_l=(56, 54, 30), long_r=(56, 54, 30), covert=(42, 56, 28), pane_c=(40, 48, 26), pane_f=(48, 56, 30), pane_b=(48, 56, 30), drop=(42, 44, 26), willow=(44, 36, 24), boat=(46, 46, 26), bud=(38, 36, 22), skiff=(46, 42, 26), spear=(36, 38, 30))
def unit(shape, glass, vein, bulb, edge="-"):
    """Assembly: a leaf of a glass, with its veins, calyx and lamp. Made once per combination."""
    n = f"bloom.u_{shape}_{glass}_{vein}_{bulb}" + ("" if edge == "-" else "_" + edge)
    if n in UNITS: return n
    UNITS.add(n); g = f"bloom.leaf_{shape}_{glass}"
    if g not in UNITS: UNITS.add(g); leaf_mesh(g, GLASS[glass], shape, *HQ[shape])
    v = f"bloom.vein_{shape}_{vein}"
    if v not in UNITS and vein != "-": UNITS.add(v); vs = dict(spear=[0], bud=[0, .3, -.3], boat=[.02, .34, -.34], skiff=[.02, .30, -.30], covert=[.02, .36, -.34], pane_c=[.02, .36, -.34], drop=[.02, .34, -.34], willow=[.02, .40, -.40]).get(shape, [.02, .25, -.23, .49, -.47]); veins(v, vein, shape, vs, np.array([.78, .70, .66, .55, .50])[:len(vs)])
    l = f"bloom.lamp_{bulb}"
    if l not in UNITS: UNITS.add(l); lamp(l, light(int(bulb[:2]), bulb[2]), dict(s=.30, m=.42, l=.62)[bulb[3]])
    b = LEAF[shape].base; ax = frames([0, 0, 0], [1, 0, 0], b, np.cross([1, 0, 0], b)); put(n, g); vein != "-" and put(n, v); e = f"bloom.rim_{shape}_{edge}"; edge != "-" and e not in UNITS and (UNITS.add(e), rim(e, "bloom_lip" + edge, shape)); edge != "-" and put(n, e); put(n, "bloom.calyx", ax); put(n, l, ax); return n
def dusk(t, i, L, g):
    """How weakly each leaf of a petal burns: 0 full, 2 dim. Two or three soft patches per petal stay dark, whole leaves at a time, so that parts of the flower are drawn by reflections alone; the four low petals in front have only one."""
    r = np.random.default_rng(1000 * ord(t) + i); p = np.array([[(l[3] - L[0][3])[0], l[3][1] + l[4][1, 1] * 6, l[3][2]] for l in L]); u = np.linalg.norm(p[:, [0, 2]] - p[:3, [0, 2]].mean(0), axis=1) / g.L; v = p[:, 1] / g.W; k = 1 if t == "A" and i in (7, 8, 9, 10) else dict(A=2, B=3, C=2, D=1, E=2)[t]; q = np.stack([r.uniform(.15, .8, k), r.uniform(-.9, .9, k)], 1); d = np.min([np.hypot((u - a) / .19, (v - b) / .52) for a, b in q], 0); return np.where(d + r.normal(0, .12, len(L)) < 1, 2, 0)
def collar():
    lathe("bloom.collar", "brass", [(.19, -.22), (.27, -.20), (.27, -.12), (.245, -.10), (.245, .10), (.27, .12), (.27, .20), (.19, .22)], 32, xf=R("x", -90)); n = "bloom.sleeve"      # and the coupling between a branch (radius .28) and its root: two flanges, six bolts through them
    lathe(n, "bronze", [(.285, -.40), (.325, -.385), (.335, -.10), (.41, -.085), (.42, -.07), (.42, -.02), (.41, -.010), (.35, -.008), (.35, .008), (.41, .010), (.42, .02), (.42, .07), (.41, .085), (.335, .10), (.325, .385), (.285, .40)], 32, xf=R("x", -90))
    for a in np.arange(6) * 60.: [lathe(n, "steel", [(.032, .080), (.032, .115), (.022, .128), (0, .128)], 6, xf=chain(R("y", a), T(.377, 0, 0), R("x", -90 * s))) for s in (-1, 1)]
def tips():
    """Bud at the end of a branch (branch radius 0.10, along +Y) and the cast shoe that clamps a branch to the coronet's hoop (hoop along Y, branch along X)."""
    lathe("bloom.tip", "bronze", [(.10, -.06), (.135, -.05), (.135, .02), (.112, .04), (.128, .10), (.13, .16), (.105, .25), (.06, .335), (.02, .37), (0, .375)], 18, xf=R("x", -90)); n = "bloom.shoe"
    for s in (-1, 1): lathe(n, "bronze", [(.335, .015), (.43, .015), (.445, .03), (.445, .24), (.43, .255), (.385, .27), (.38, .33), (.335, .335)], 32, xf=compose(R("x", -90 * s), S(1)))
    lathe(n, "bronze", [(.43, .28), (.42, .42), (.375, .52), (.355, .70), (.385, .72), (.385, .80), (.355, .82), (.29, .86)], 32, xf=R("y", 90)); [lathe(n, "steel", [(.045, 0), (.045, .03), (.03, .042), (0, .042)], 6, xf=chain(R("y", a), T(0, s * .135, .44))) for a in (0, 180) for s in (-1, 1)]
def EDGE(t, row, dk, front=False):
    """Light at the lip of a leaf: warm on the inner tiers, cool towards the tips, weak where the petal lies in the dark."""
    u = row / (len(TIERS[t]["rows"]) - 1); k = 30 if u + "EABCD".index(t) * -.12 < .30 else 40 if u < .72 or t == "A" else 50; return f"{k}{'c' if front and row > 1 else 'a' if dk else 'b'}"
def tiers():
    """The five tiers: stems by petal, leaves one by one in the world."""
    RT = roots(); P = places(); ST = {k: branches(f"bloom.great_{k[0]}{k[1]}", TIERS[k[0]], l) for k, l in P.items()}; names, M, J, who, O, pet = [], [], [], [], [], []; at = lambda G, p: p @ G[:, :3].T + G[:, 3]
    for t, i, k, G in poses():
        put("bloom", f"bloom.great_{t}{k}", G); o = len(names); z = float(np.cbrt(np.linalg.det(G[:, :3]))); L = P[t, k]
        for p, r, j in ST[t, k]: q = at(G, p); O.append(np.c_[q, np.broadcast_to(r * z, len(q)), np.full(len(q), o + j if j >= 0 else -1)])
        for (row, sh, s, B, ax), dk in zip(L, dusk(t, i, L, TIERS[t]["g"])): names.append(sh); M.append(np.c_[G[:, :3] @ ax * s, at(G, B)]); J.append(at(G, B - ax @ LEAF[sh].base * 1.95 * s)); who.append((t, row, int(dk))); pet.append((t, i))
    for a in ANCHOR_AZ:
        for q in arm_lines(): O.append(np.c_[q @ R("z", a)[0].T, mix(1.0, .55, sm(np.linspace(0, 1, 40))), np.full(40, -1)])
    O += [np.c_[l, np.full(len(l), r), np.full(len(l), -1)] for l, r in RT] + [np.c_[p[::4], np.full(len(p[::4]), r + .02), np.full(len(p[::4]), -1)] for p, r, n in weave() if n == "cord"]
    if len(c := neighbours()): O.append(np.c_[c, np.full(len(c), .7), np.full(len(c), -1)])
    M = stored("world", (TIERS_KEY(), [(a, b, c, np.round(d, 3).tolist()) for a, b, c, d in poses()], LEAVES_KEY(), 11), lambda: breathe(names, np.array(M), np.array(J), np.concatenate(O), pet)[0].astype(np.float32)).astype(float); by = defaultdict(list)
    for sh, m, (t, row, dk), (_, pt) in zip(names, M, who, pet): q = TIERS[t]; by[(sh, q["glass"][row], dim(q["vein"][row], dk - (t == "A" and pt in (7, 8, 9, 10) and row > 2)), dim(q["lamp"][row], dk) + ("m" if row < 3 else "s"), EDGE(t, row, dk, t == "A" and pt in (7, 8, 9, 10)))].append(m)
    for (sh, gl, ve, bu, ed), m in by.items(): put("bloom.leaves", unit(sh, gl, ve, bu, ed), np.array(m))
    put("bloom", "bloom.leaves")

# ------------------------------------------------------------------ heart, stamens, coronet, walkway
HZ = 24.0
def heart():
    """A dahlia on a bronze seed head: single petals by the golden angle, small upright cups on top, wide boats below that spread like the last row of an open flower. They stand far enough apart that every one is seen against the dark bronze.
    The colour turns with the growth: seven whirls of amber, rose and clear glass."""
    N = 216; i = np.arange(N); c = 1 - 1.52 * (i + .5) / N; ps = np.arccos(np.clip(c, -1, 1)); ph = i * GA; d = np.stack([np.sin(ps) * np.cos(ph), np.sin(ps) * np.sin(ph), c], 1); r = np.random.default_rng(11); low = sm(ps, 1.2, 2.05); shell = 13.9 + 1.2 * (i % 2) + 4.5 * low + r.uniform(-.25, .25, N); B = d * shell[:, None] * [1, 1, .92] + [0, 0, HZ]
    up = np.array([0, 0, 1.]); th = .10 + .60 * ps + .10 * low + .34 * sm(ps, 1.5, 2.1); h = np.stack([np.cos(ph), np.sin(ph), 0 * ph], 1); y = h * np.sin(th)[:, None] + up * np.cos(th)[:, None]; x, y, z = basis(y, up - y * (y @ up)[:, None]); s = np.where(ps < .85, mix(.82, 1.08, sm(ps, .5, .85)), np.where(ps < 1.45, mix(.88, 1.06, sm(ps, .85, 1.45)), mix(1.0, 1.24, sm(ps, 1.45, 2.05)))); ax = np.stack([x, y, z], 2)
    tip = B + y * 16 * s[:, None]; mid = B + y * 8 * s[:, None]; ok = np.ones(N, bool)
    for p in (B, mid, tip): ok &= ~((p[:, 2] < 8) & (p[:, 2] > -5) & (np.minimum(np.abs(p[:, 0]), np.abs(p[:, 1])) < 4.2))
    ax, s, B, ps, i = ax[ok], s[ok], B[ok], ps[ok], i[ok]; sh = np.where(ps < .85, "bud", np.where(ps < 1.45, "boat", "skiff")); M = np.concatenate([ax * s[:, None, None], B[:, :, None]], 2)
    def clear(M): c = M[:, :, 3][:, None] + M[:, :, 1][:, None] * np.linspace(0, 17, 9)[None, :, None]; a = np.minimum(np.abs(c[..., 0]), np.abs(c[..., 1])); q = ((c[..., 2] < 6.5) & (c[..., 2] > -3.5) & (a < 3.8)).any(1); w = np.abs(M[:, 0, 3]) < np.abs(M[:, 1, 3]); sx = np.where(w, np.sign(M[:, 0, 3]), 0); sy = np.where(w, 0, np.sign(M[:, 1, 3])); return np.stack([sx, sy, 0 * sx], 1) * .12 * q[:, None]
    M = stored("heart", (N, HZ, [(k, sorted(SHAPES[k].items())) for k in ("boat", "bud", "skiff")], 8), lambda: settle(list(sh), M, (), 80, keep=clear, log=True)[0]); B = M[:, :, 3]; s = np.linalg.norm(M[:, :, 1], axis=1); ax = M[:, :, :3] / s[:, None, None]; ok = ps > .50; d = nrm((B - [0, 0, HZ]))      # the middle stays open for the stamens
    n = "bloom.heart"; whirl = i * 8 % 21 % 3; gl = np.where(whirl == 0, "honey", np.where(whirl == 1, "ruby", np.where(ps < 1.15, "honey", "prism")))      # only the lower petals split light into colours
    for a in np.unique(sh):
        for b in np.unique(gl):
            if (q := ok & (sh == a) & (gl == b)).any(): put(n, unit(a, b, dict(bud="27b", boat="27b", skiff="27b")[a], dict(bud="27ds", boat="27dm", skiff="27dm")[a], "30b"), np.concatenate([ax[q] * s[q][:, None, None], B[q][:, :, None]], 2))
    bs = np.array([LEAF[k].base for k in sh]); dr = np.einsum("nij,nj->ni", ax, bs); e = B - dr * (1.95 * s)[:, None]; o = d * 9 * [1, 1, .92] + [0, 0, HZ]; l = np.linalg.norm(e - o, axis=1)[:, None]; c1, c2 = o + d * l * .35, e - dr * np.minimum(l * .4, 3.5)
    off = stored("heartstems", (N, HZ, [(k, sorted(SHAPES[k].items())) for k in ("boat", "bud", "skiff")], 8), lambda: route(o, c1, c2, e, list(sh[ok]), M[ok], ok)); laid(n + "_stems", bez(o, c1 + off, c2 + off, e + dr * .12, 60)[ok], np.full(ok.sum(), .14), 16.0, 4.0); put(n, n + "_stems")
    gore(); put(n, "bloom.gore", place(np.zeros((16, 3)), np.arange(16) * 22.5)); put(n, "bloom.core"); K_ = 300; k = np.arange(K_); c = 1 - 1.70 * (k + .5) / K_; q = np.sqrt(1 - c * c); d = np.stack([q * np.cos(k * GA), q * np.sin(k * GA), c], 1); h = np.where(c > 0, 12.4, 13.2); e = d * [12.35, 12.35, 0] + np.stack([0 * c, 0 * c, HZ + c * h], 1); x, y, z = basis(nrm(np.cross(d, [0, 0, 1.]) + 1e-6), d); [put(n, m_, frames(e[g], x[g], y[g], z[g])) for m_, g in (("bloom.seed", c < .30), ("bloom.seed_dim", c >= .30))]      # the seed head glows from 300 cells, more quietly on top
    M = 60; j = np.arange(M); a = j * GA; rr = 9.5 * np.sqrt((j + .5) / M); top = HZ + 12; b = np.stack([rr * np.cos(a) * .42, rr * np.sin(a) * .42, np.full(M, top - 1.5) - rr * .3], 1); hgt = 52 - 14 * (rr / 9.5) ** 2 + r.uniform(-3, 3, M); out = rr * 2.9; t = np.linspace(0, 1, 40)[None, :, None]; dirr = np.stack([np.cos(a), np.sin(a), 0 * a], 1)[:, None]
    p = b[:, None] + dirr * (out[:, None, None] * t ** 2.6) + up * (hgt[:, None, None] * (t - .10 * t ** 3)); K_ = defaultdict(list); [strand(K_, q, .052, .026, 6.0, (0, .10), "bloom.knob", .55, 300 + k) for k, q in enumerate(p)]; [put(n, k, np.concatenate(v)) for k, v in K_.items()]      # sixty stamens of glass with pale gold joints and a lamp at the end
    e = p[:, -1]; x, y, z = basis(p[:, -1] - p[:, -2], np.array([[.1, .2, 0.]]) + 0 * e); put(n, "bloom.bead", frames(e, x, y, z, r.uniform(1.0, 1.5, M))); put("bloom", n)
def gore():
    """The seed head: sixteen spun bronze gores with folded edges, 2 cm apart, over a dark inner shell; a turned collar closes the rim of the column."""
    n = "bloom.gore"; e = np.radians(11.25); g = np.concatenate([[-1, -1], np.linspace(-1, 1, 9), [1, 1]]) * (e - .014 / 12.28); d = np.array([-.09, -.02] + [0.] * 9 + [-.02, -.09]); q = np.linspace(np.pi * .935, .03, 30)[:, None]; R_, H = (12.28 + d) * np.sin(q), np.cos(q) * (np.where(q > np.pi / 2, 13.13, 12.33) + d); g = g + np.where(d < -.05, 0, np.where(d < 0, 0, -np.sign(g) * .0008 * (np.abs(g) > .19))); grid(n, "bronze_dark", np.stack([R_ * np.cos(g), R_ * np.sin(g), HZ + H], -1), flip=True)
    q = np.linspace(np.pi, 0, 15); lathe("bloom.core", "black", np.stack([12.17 * np.sin(q), HZ + np.cos(q) * np.where(q > np.pi / 2, 13.02, 12.22)], 1), 32); lathe("bloom.core", "bronze", [(4.70, 11.46), (4.74, 11.36), (5.60, 11.30), (6.02, 11.22), (6.16, 11.32), (6.20, 11.62), (6.34, 11.70), (6.44, 11.95), (6.44, 12.28), (6.34, 12.52), (6.16, 12.60), (6.16, 12.86), (6.05, 12.92), (5.9, 12.80)], 96)
    [lathe("bloom.core", "steel", [(.05, 0), (.05, .035), (.035, .05), (0, .05)], 6, xf=chain(R("z", a), T(6.44, 0, 12.11), R("y", 90))) for a in np.arange(24) * 15.]
def seed():
    a = np.linspace(0, np.pi / 2, 6)
    for n, l in (("bloom.seed", "L27d"), ("bloom.seed_dim", "L27c"), ("bloom.seed_root", "L27c")): lathe(n, "gold", [(.62, -.10), (.62, .06), (.56, .12), (.44, .10), (.40, .02)], 18); lathe(n, l, np.stack([.36 * np.cos(a), .02 + .20 * np.sin(a)], 1), 14)
def bead(): xf = R("x", -90); lathe("bloom.bead", "gold", [(.05, -.12), (.10, -.10), (.17, .02), (.20, .12), (.10, .14), (.045, .16), (.045, .34), (0, .35)], 14, xf=xf); lathe("bloom.bead", "L27e", [(0, .37), (.075, .40), (.115, .52), (.10, .66), (.05, .78), (0, .80)], 12, xf=xf); s = np.linspace(.12, np.pi, 15); lathe("bloom.bead", "f_clear", np.stack([.42 * np.sin(s), .62 - .57 * np.cos(s)], 1), 20, xf=xf)      # a clear drop with a slim burning core
# ---- glass canes: the stems of the fountain and of the stamens. Straight and gently bowed lengths of one glass rod, joined every few metres by a turned joint, so that every stem is made of the same few pieces
CANE, CR = (0, .03, .065, .105, .15, .20, .26, .33, .42, .54), .05      # how far a cane of 4 m bows in its middle; its radius
def canes():
    """bloom.cane0 … 9: clear glass, 4 m long and 10 cm thick along +Y, bowed towards +Z, with a thin polished core. bloom.bob: the joint in the fountain, a cup, a small lamp and a drop of solid glass that takes the lamp's light, threaded on the core. bloom.fork: the same with two feet. bloom.knob: a joint without a lamp. bloom.thread: 1 m of wire along +Y."""
    toY = R("x", -90); y = np.linspace(0, 4, 9)
    for k, b in enumerate(CANE): p = np.stack([0 * y, y, 4 * b * (y / 4) * (1 - y / 4)], 1); n = f"bloom.cane{k}"; tube(n, "bloom_ice", p, CR, 14, up=[0, 0, 1.], caps=True); tubes(n, "bloom_pale", p, .008, 6, ends=False)
    cup = [(0, -.150), (.058, -.150), (.060, -.232), (.066, -.240), (.074, -.232), (.080, -.150), (.098, -.108), (.100, -.096), (.094, -.088), (0, -.088)]; lens = [(0, -.082), (.052, -.082), (.070, -.070), (.070, -.062), (.052, -.050), (0, -.050)]; foot = [(0, .335), (.030, .335), (.052, .350), (.066, .372), (.070, .440), (.066, .447), (.060, .440), (.058, .372), (0, .372)]
    t = np.linspace(0, 1, 15); drop = np.stack([.128 * np.sin(np.pi * t ** 1.45) ** .80, -.040 + .365 * t], 1); drop[[0, -1], 0] = 0
    n = "bloom.bob"; lathe(n, "bloom_pale", cup, 20, xf=toY); lathe(n, "L40f", lens, 14, xf=toY); lathe(n, "bloom_ice", drop, 20, xf=toY, crease=60); lathe(n, "bloom_pale", foot, 20, xf=toY); lathe(n, "bloom_pale", [(.013, -.088), (.013, .336)], 6, xf=toY)
    n = "bloom.knob"; lathe(n, "bloom_pale", [(0, -.05), (.058, -.05), (.060, -.13), (.066, -.138), (.074, -.13), (.082, -.05), (.098, -.02), (.098, .02), (.082, .05), (.074, .13), (.066, .138), (.060, .13), (.058, .05), (0, .05)], 16, xf=toY)
    n = "bloom.fork"; lathe(n, "bloom_pale", cup, 20, xf=toY); lathe(n, "L40f", lens, 14, xf=toY)      # below the lamp the two feet part from a flat turned shoulder
    lathe(n, "bloom_pale", [(0, -.040), (.050, -.040), (.085, -.020), (.108, .030), (.120, .100), (.118, .170), (.090, .225), (.045, .250), (0, .255)], 24, xf=compose(toY, (np.diag([1.25, .72, 1.]), np.zeros(3))))
    for q in (-1, 1): lathe(n, "bloom_pale", [(0, -.140), (.062, -.140), (.074, -.06), (.076, .060), (.070, .067), (.060, .060), (.058, -.02), (0, -.02)], 18, xf=chain(T(q * .100, .300, 0), R("z", -FORKA * q), toY))
    lathe("bloom.thread", "bloom_pale", [(.012, 0), (.012, 1)], 6, xf=toY)
FORKA = 13.0      # degrees between a fork and each of its two feet
def strand(asm, P, r0, r1, step=4.0, ends=(.36, .20), joint="bloom.bob", big=.95, seed=0, grow=0.0, lux=None):
    """One stem along the dense line P (n, 3): canes of about `step` metres with joints between them, radius r0 at its start and r1 at its end. ends: room left free for the fittings at both ends. grow: how much longer the last canes are than the first, as drops of falling water draw apart. Returns the places in `asm`'s table of pieces."""
    P = np.asarray(P, float); s = np.r_[0, np.linalg.norm(np.diff(P, axis=0), axis=1).cumsum()]; L = s[-1]; at = lambda x: np.stack([np.interp(x, s, P[:, a]) for a in range(3)], -1); r = np.random.default_rng(seed); n = max(int(round(L / step)), 1); u = np.arange(n + 1) / n; u = (u + .5 * grow * u * u) / (1 + .5 * grow); u[1:-1] += r.uniform(-.09, .09, n - 1) / n; x = u * L; rad = mix(r0, r1, u); q = np.maximum(rad / CR, big); c = at(x)
    tg = nrm(at(np.minimum(x + .15, L)) - at(np.maximum(x - .15, 0)))
    if n > 1: e = tg[1:-1]; a, b, d = basis(e, np.tile([.31, .17, .93], (n - 1, 1))); asm[joint].append(frames(c[1:-1], a, b, d, q[1:-1])); lux is None or lux.append(np.column_stack([c[1:-1], np.full(n - 1, L), x[1:-1]]))
    lo = np.r_[ends[0], .385 * q[1:-1] if joint == "bloom.bob" else .06 * q[1:-1]]; hi = np.r_[.160 * q[1:-1] if joint == "bloom.bob" else .06 * q[1:-1], ends[1]]; A, B, m = at(x[:-1] + lo), at(x[1:] - hi), at((x[:-1] + lo + x[1:] - hi) / 2); d = B - A; l = np.linalg.norm(d, axis=1); w = (rad[1:] + rad[:-1]) / 2 / CR; y = d / l[:, None]; h = m - (A + B) / 2; h -= y * (h * y).sum(1, keepdims=True); sag = np.linalg.norm(h, axis=1); z = np.where(sag[:, None] > 1e-4, h, nrm(np.cross(y, [.31, .17, .93]))); a, b, z = basis(y, z)
    for i in range(n): asm[f"bloom.cane{int(np.argmin(np.abs(np.array(CANE) - sag[i] / w[i])))}"].append(frames(A[i], a[i], y[i], z[i], np.array([[w[i], l[i] / 4, w[i]]])))
def drip():
    """A drop of the rings, 1.7 m long (placed 10 to 75 % larger), hanging down from its hook at the origin: a turned cap with a lamp under its lip and solid prism glass below, which gathers the light. bloom.clip: the little clamp that holds a ring's wire on a stem, stem along +Y."""
    n = "bloom.drip"; lathe(n, "bloom_pale", [(0, -.165), (.104, -.165), (.112, -.158), (.110, -.145), (.085, -.120), (.050, -.090), (.034, -.050), (.040, -.040), (.034, -.030), (.012, -.022), (.012, 0), (0, 0)], 20); lathe(n, "L40f", [(0, -.212), (.055, -.212), (.080, -.198), (.080, -.188), (.055, -.174), (0, -.174)], 14)
    t = np.linspace(0, 1, 22); q = np.stack([.335 * np.sin(np.pi * t ** .62) ** .95, -1.72 + 1.495 * t], 1); q[[0, -1], 0] = 0; lathe(n, "bloom_prism", q, 28, crease=60); lathe("bloom.clip", "bloom_pale", [(.052, -.05), (.082, -.05), (.088, -.04), (.088, .04), (.082, .05), (.052, .05)], 14, xf=R("x", -90))
def spout():
    """Where a stem of the fountain leaves the collar: a ball joint at the origin and a turned bell along +Y, with a ring of light inside its mouth that shines down along the glass. bloom.can: a small lamp in a can that shines down (-Z) from under the collar."""
    n = "bloom.spout"; toY = R("x", -90); sphere(n, "bloom_pale", .125, 20, 12); lathe(n, "bloom_pale", [(.045, .08), (.070, .115), (.075, .18), (.120, .30), (.165, .44), (.180, .56), (.180, .60), (.172, .608), (.162, .600), (.155, .50), (.150, .44)], 28, xf=toY); lathe(n, "bloom_pale", [(.150, .425), (.155, .430), (.155, .50), (.085, .50), (.085, .425)][::-1], 28, xf=toY); lathe(n, "L30f", [(.148, .512), (.140, .520), (.098, .520), (.090, .512), (.090, .506), (.148, .506)], 24, xf=toY, closed=True)
    n = "bloom.can"; lathe(n, "bloom_pale", [(.100, -.13), (.108, -.17), (.120, -.17), (.124, -.16), (.120, .0), (.0, .0)], 22); lathe(n, "bloom_pale", [(0, -.115), (.105, -.115), (.105, -.13)][::-1], 22, crease=20) ; lathe(n, "L30f", [(0, -.140), (.070, -.140), (.085, -.130), (.085, -.124), (0, -.124)], 16)
def fall():
    """The 233 spears of the fountain: where each hangs (point, direction, outwards), and the smooth curve on which its water would fall."""
    N = 233; j = np.arange(N); a = j * GA; R0 = 31; rr = R0 * np.sqrt((j + .5) / N); r = np.random.default_rng(5); zt = -101.5 + 46 * (rr / R0) ** 1.7 + r.uniform(-1.5, 1.5, N); o = np.stack([np.cos(a), np.sin(a), 0 * a], 1); b = np.array([0, 0, -13.4]) + o * (1.2 + rr * .085)[:, None]
    f = lambda i, t: b[i, None] + o[i, None] * ((rr[i] * .915 - 1.2)[:, None] * (1 - (1 - t) ** 2.6))[..., None] + np.array([0, 0, 1.]) * ((zt[i] + 13.4)[:, None] * t ** 1.05)[..., None]; level = lambda i, z: f(i, np.clip((z + 13.4) / (zt[i] + 13.4), 1e-4, 1)[:, None] ** (1 / 1.05))[:, 0]
    p = f(j, np.broadcast_to(np.linspace(0, 1, 10) ** 1.25, (N, 10))); return p[:, -1], nrm(p[:, -1] - p[:, -2]), o, rr, a, level, r
def fountain():
    """Water that falls out of the flower. Thirty stems of clear glass leave a turned collar at the foot of the column and fork three times, near -22, -34 and -46 m, until each of the 233 glass spears has its own; their lengths lie on a smooth bowl down to -110 m.
    Every stem is a string of glass canes with a lamp and a drop between two of them, farther apart the deeper the water has fallen. Five loose rings of heavier drops hang on wires between the outer stems, and one great drop gathers at the end of the column."""
    n = "bloom.fountain"; E, D, out, rr, az, level, r = fall(); N = len(E); j = np.arange(N); x, y, z = basis(D, out); gl = np.where(j % 8 == 3, "cobalt", np.where(j % 3 == 0, "ice", "prism"))
    big = np.ones(N)
    for g in np.unique(gl): q = gl == g; big[q] = r.uniform(.85, 1.05, q.sum()); put(n, unit("spear", g, "40d", "30fs"), frames(E[q] + D[q] * .8, x[q], y[q], z[q], big[q]), mood(.45))      # .45: the city burns the flower twice as strongly as when the spears were made, and flat white they would lose their facets
    b = LEAF["spear"].base; ax = nrm(y * b[1] + z * b[2]); neck = E + D * .8 - ax * (2.145 * big)[:, None]      # the calyx leans with the foot of its leaf, 4.7 degrees: here its neck begins, and a stem has to arrive in it and along it
    canes(); drip(); spout(); K_ = defaultdict(list); lux = []; lines = []; r = np.random.default_rng(12); o = np.argsort(rr); ground = []; c0 = 0
    for m, k, ring in ((3, 24, 2), (9, 69, 1), (18, 140, 0)):      # three rounds of stems: the inner ones carry the long spears in the middle, the outer ones the short spears around it
        i = o[c0:c0 + k]; c0 += k; i = i[np.argsort(az[i] % TAU)]; ground += [(ring, g) for g in np.array_split(i, m)]
    def half(g):      # a group of spears in two halves, cut across its longer side
        if len(g) < 2: return [g]
        c = E[g] - E[g].mean(0); c[:, 2] = 0; v = np.linalg.svd(c, full_matrices=False)[2][0]; q = np.argsort(c @ v); h = (len(g) + 1) // 2; return [g[q[:h]], g[q[h:]]]
    way = lambda g, z: (lambda p, q: (p, nrm(q - p)))(level(g, z).mean(0), level(g, z - .6).mean(0)); radii = (.070, .058, .048, .040, .030)
    def grow(g, S0, d0, lev, first, seed):
        """From the point S0 with direction d0 down to the next fork, and on from there."""
        if lev == 3 or len(g) == 1: i = int(g[0]); e, d = neck[i], ax[i]; last = 0.0; two = None
        else: e, d = way(g, (-22, -34, -46)[lev] + r.uniform(-1.6, 1.6)); last = .16 * max(radii[lev + 1] / CR, .95); two = half(g)
        l = np.linalg.norm(e - S0); P = bez([S0], [S0 + d0 * l * .36], [e - d * l * .36], [e], 60)[0]; lines.append(P); end = lev == 3 or two is None; strand(K_, P, radii[lev], radii[lev + 1], 4.95 if end else 4.0, (first, last), seed=seed, grow=.55 if end else 0.0, lux=lux)
        if two is None: K_["bloom.root_cap"].append(frames(e, x[i], d, np.cross(x[i], d), big[i])); return
        k = max(radii[lev + 1] / CR, .95); c = [E[h].mean(0) for h in two]; X = c[0] - c[1]; X = nrm(X - d * (X @ d)); K_["bloom.fork"].append(frames(e, X, d, np.cross(X, d), k)); lux.append(np.r_[e, 9, 0][None])
        for s_, h in ((1, two[0]), (-1, two[1])): t = np.radians(FORKA) * s_; v = d * np.cos(t) + X * np.sin(t); grow(h, e + (d * .300 + X * .100 * s_) * k, v, lev + 1, .02, seed * 2 + (s_ > 0))
    for a_, (ring, g) in enumerate(ground):
        rc, zc = ((4.80, -12.10), (3.02, -14.72), (1.86, -16.72))[ring]; m = level(g, -20.0).mean(0); u = nrm(m * [1, 1, 0]); S0 = u * rc + [0, 0, zc]; p, q = level(g, -13.8).mean(0), level(g, -16.5).mean(0); d = nrm(q - p); d = nrm(u * min(d @ u, .74) + [0, 0, d[2]]); K_["bloom.spout"].append(frames(S0, *basis(d, u), 1.0)); grow(g, S0, d, 0, .50, 100 + a_)
        if ring < 2: b_ = np.arctan2(u[1], u[0]) + np.pi / (18, 9)[ring]; K_["bloom.can"].append(place([rc * np.cos(b_), rc * np.sin(b_), zc + .10]))
    rings(K_, lines, r); lathe("bloom.root_cap", "bloom_pale", [(0, -.085), (.044, -.085), (.050, -.078), (.052, -.040), (.066, -.018), (.120, .006), (.168, .026), (.186, .050), (.186, .150), (.179, .160), (0, .160)], 24, xf=R("x", -90)); P, M = geo.PARTS[("bloom.root_cap", "bloom_pale")][-1][:2]; k = mix(1, .565, sm(P[:, 1], -.030, .030)); P[:, 2] *= k; M[:, 2] /= k; M /= np.linalg.norm(M, axis=1, keepdims=True)      # closes the calyx where a stem ends in it: a round socket for the glass that widens to the oval of the neck
    lamps = ("bloom.bob", "bloom.fork", "bloom.drip")
    for k, m in K_.items():      # brightest and warmest where the water leaves the flower, cooler and calmer on the way down; the city's own 3.4 leaves room for a gain of 1.15 at most
        m = np.concatenate([as34(q) for q in m]); z = m[:, 2, 3]; g = np.exp(r.normal(0, .25, len(m))) * np.interp(z, [-95, -60, -34, -18], [.10, .12, .22, .42]) * (1.9 if k == "bloom.drip" else 1); c = np.stack([np.interp(z, [-60, -16], a) for a in ((.94, 1.0), (1.0, .88), (1.0, .66))], 1); put(n, k, m, mood(np.clip(g, .06, 1.1), c) if k in lamps else None)
    column(); put(n, "bloom.column", place(np.zeros((24, 3)), np.arange(24) * 15.)); q = n + "_root"
    for r0, r1, z0 in ((4.36, 5.02, -11.80), (2.30, 3.24, -14.42), (1.38, 2.06, -16.42)): lathe(q, "bloom_pale", [(r0 - .25, z0 - .20), (r1 - .22, z0 - .20), (r1 - .18, z0 - .16), (r1 - .05, z0 - .12), (r1, z0 - .07), (r1, z0 + .02), (r1 - .04, z0 + .06), (r1 - .16, z0 + .08), (r1 - .20, z0 + .12), (r0 + .16, z0 + .26), (r0 + .08, z0 + .40), (r0 - .25, z0 + .46)], 72)      # the collar: three turned dishes, one below the other
    lathe(q, "black", [(max(float(trunk(z)) - .42, .02), z) for z in np.linspace(-18.6, 11.4, 25)], 24); lathe(q, "bloom_pale", [(0, -19.42), (.50, -19.42), (.56, -19.38), (.57, -19.30), (.50, -19.12), (.42, -18.92), (.46, -18.84), (.46, -18.74), (.60, -18.62), (.62, -18.50), (.30, -18.45)], 40); lathe(q, "L30f", [(0, -19.56), (.26, -19.56), (.36, -19.52), (.36, -19.47), (.26, -19.44), (0, -19.44)], 32)      # and the great drop under the column, with a lamp in its cap
    t = np.linspace(0, 1, 30); d = np.stack([1.02 * np.sin(np.pi * t ** .60) ** .95, -23.70 + 4.08 * t], 1); d[[0, -1], 0] = 0; lathe(q, "bloom_ice", d, 48, crease=60); put(n, q)
    k = 24; b_ = np.arange(k) * TAU / k; d = nrm(np.stack([np.cos(b_), np.sin(b_), 0 * b_ - .75], 1)); e = np.stack([4.2 * np.cos(b_), 4.2 * np.sin(b_), np.full(k, -12.5)], 1); x, y, z = basis(nrm(np.cross(d, [0, 0, 1.])), d); put(n, "bloom.seed_root", frames(e, x, y, z, .55)); put("bloom", n)
def rings(K_, lines, r):
    """Five loose rings of drops: a wire runs from outer stem to outer stem, hangs a little between them and bends at every drop, as a light wire under weights does."""
    near = cKDTree(np.concatenate(lines))      # the lines have a point every 50 cm or less
    for z0, m, count, tilt in ((-19.6, 12, 28, .5), (-27.5, 15, 38, .9), (-35.8, 18, 44, 1.1), (-43.8, 20, 46, 1.2), (-51.0, 20, 44, .8)):
        f0, f1 = r.uniform(0, TAU, 2); X = []
        for P in lines:
            a = np.arctan2(P[:, 1], P[:, 0]); h = P[:, 2] - (z0 + tilt * np.cos(a - f0) + .5 * tilt * np.cos(2 * a + f1)); k = np.flatnonzero((h[:-1] > 0) & (h[1:] <= 0))
            if len(k): k = k[0]; t = h[k] / (h[k] - h[k + 1]); X.append((*mix(P[k], P[k + 1], t), *nrm(P[k + 1] - P[k])))
        X = np.array(X); a = np.arctan2(X[:, 1], X[:, 0]) % TAU; rad = np.hypot(X[:, 0], X[:, 1]); cell = (a / TAU * m).astype(int); keep = [np.flatnonzero(cell == c)[np.argmax(rad[cell == c])] for c in np.unique(cell)]; keep = [k for k in keep if rad[k] > .72 * np.percentile(rad, 92)]; A = X[sorted(keep, key=lambda k: a[k])]; B = np.roll(A, -1, 0); span = np.linalg.norm(B[:, :3] - A[:, :3], axis=1); each = span.sum() / count
        K_["bloom.clip"].append(frames(A[:, :3], *basis(A[:, 3:], np.tile([.31, .17, .93], (len(A), 1))), .95))
        for p, q, l in zip(A[:, :3], B[:, :3], span):
            c = max(int(round(l / each)), 1); t = (np.arange(c) + .5 + r.uniform(-.13, .13, c)) / c; sag = r.uniform(.07, .15) * l; mid = lambda t: mix(p, q, np.asarray(t)[:, None]) - np.array([0, 0, 1.]) * (4 * sag * np.asarray(t) * (1 - np.asarray(t)))[:, None]; V = mid(np.r_[0, t, 1]); d = np.diff(V, axis=0); w = np.linalg.norm(d, axis=1); K_["bloom.thread"].append(frames(V[:-1], *basis(d, np.tile([.05, .08, 1.], (len(d), 1))), np.stack([0 * w + 1, w, 0 * w + 1], 1)))
            h = r.uniform(.10, 1.0, c) ** 1.4 * 1.5; g = V[1:-1]; K_["bloom.thread"].append(frames(g, [1., 0, 0], [0, 0, -1.], [0, 1., 0], np.stack([0 * h + 1, h, 0 * h + 1], 1))); o = g - np.stack([0 * h, 0 * h, h], 1); room = near.query(o - [0, 0, 1.7])[0]; K_["bloom.drip"].append(place(o, r.uniform(0, 360, c), np.minimum(r.uniform(1.10, 1.75, c), np.maximum((room - .32) / .335, .6))))      # no drop touches a stem
TRUNK = CubicSpline([-19, -18.4, -17, -15.4, -14.2, -13, -11.6, -10, -8.6, -7, -4, -1, 3, 7, 9.5, 11.6], [.05, .8, 1.35, 1.75, 2.6, 3.8, 4.45, 4.2, 3.4, 2.66, 2.10, 1.95, 2.12, 2.95, 4.25, 6.0]); trunk = lambda z: np.maximum(TRUNK(z), .05)      # radius of the column at the arrises
def column():
    """One of the 24 flutes of the column: turned drums three metres high with a 2 cm shadow joint between them, cut hollows with a crisp 3.6 cm arris between, in a pale satin lacquer that shows the light of the lamps at its foot. Azimuth 0 is the middle of the hollow."""
    n = "bloom.column"; h = np.pi / 24; J = [-18.9] + list(np.arange(-14.2, 10.5, 3.0)) + [11.6]; a = np.linspace(-np.pi / 2, np.pi / 2, 17)
    for z0, z1 in zip(J[:-1], J[1:]):
        lo, hi = z0 + (.010 if z0 > -18 else 0), z1 - (.010 if z1 < 11 else 0); m = max(int(np.ceil((hi - lo) / .40)), 4); z = np.r_[lo, lo + .012, np.linspace(lo, hi, m + 1)[1:-1], hi - .012, hi]; r = trunk(z) - np.r_[.012, 0 * z[2:], .012]; e = .018 / np.maximum(r, .2); dp = .22 * np.clip(r / 2.0, .5, 1.45) * sm(z, -17.6, -13.5); f = (h - e)[:, None] * np.sin(a); R_ = r[:, None] - dp[:, None] * np.cos(a) ** 1.7; Z = np.broadcast_to(z[:, None], f.shape)
        grid(n, "bloom_shaft", np.stack([R_ * np.cos(f), R_ * np.sin(f), Z], -1), flip=True); f = h + e[:, None] * np.array([-1, 1.]); grid(n, "bloom_shaft", np.stack([r[:, None] * np.cos(f), r[:, None] * np.sin(f), np.broadcast_to(z[:, None], f.shape)], -1), flip=True)
        for k, up in ((0, -1.), (-1, 1.)): q = np.stack([R_[k] * np.cos((h - e[k]) * np.sin(a)), R_[k] * np.sin((h - e[k]) * np.sin(a)), np.full(17, z[k])], 1); w = np.stack([(r[k] - .40) * np.cos((h - e[k]) * np.sin(a)), (r[k] - .40) * np.sin((h - e[k]) * np.sin(a)), np.full(17, z[k])], 1); r[k] > 1 and grid(n, "bronze_dark", np.stack([q, w], 1), N=np.broadcast_to([0, 0, up], (17, 2, 3)))
RR, RA, RB = 73.0, 6.0, 7.6      # coronet: radius, half width, half height of the woven tube
def coronet():
    """Woven like a basket: 48 + 48 cords, each turns once around the ring's section in 30 degrees and passes over and under the others."""
    m = 97
    for sg, nm in ((1, "a"), (-1, "b")):
        n = f"bloom.cord_{nm}"; c, s, N, tg = cord(sg, np.linspace(0, 1, m))
        a = np.arange(24) / 24 * TAU; h = cord(sg, np.linspace(0, .5, 37))      # a cord looks the same turned upside down: one half is modelled, with 24 sides, and put 96 times
        for k, (dx, rr, dn) in enumerate(CORDS): sweep(n, "bloom_stem" if k == 0 else "steel", np.stack([np.cos(a), np.sin(a)], 1) * rr, h[0] + h[1] * dx + h[2] * dn, frames=(h[1], h[2]), crease=80)
        j = np.arange(6, 96, 12); a = place(np.zeros((48, 3)), np.arange(48) * 7.5); put("bloom.coronet", n, np.concatenate([a, mul(a, as34(R("x", 180)))])); put("bloom.coronet", "bloom.clamp", mul(a, frames(c[j], -s[j], N[j], tg[j])))
    n = "bloom.ringseg"; th = np.linspace(-np.pi / 48, np.pi / 48, 5)      # hoop beams inside, with the strips that light the weave
    arc = lambda r, z: np.stack([r * np.cos(th), r * np.sin(th), np.full(5, z)], 1)
    for r_, z_, w_ in ((RR, 5.2, .34), (RR + 1.5, 5.2, .30), (RR - 1.5, 5.2, .30), (RR, -5.2, .34), (RR + 3.9, 0, .34), (RR - 3.9, 0, .34)): tubes(n, "steel_dark", arc(r_, z_), w_, 24, ends=False)
    for a_ in (-np.pi / 96, np.pi / 96): tubes(n, "steel_dark", np.array([[r_ * np.cos(a_), r_ * np.sin(a_), 5.2] for r_ in (RR - 1.5, RR, RR + 1.5)]), .10, 7)
    c = [np.array([r_, 0, z_]) for r_, z_ in ((RR, 5.2), (RR + 3.9, 0), (RR, -5.2), (RR - 3.9, 0))]
    for i in range(4): tubes(n, "steel_dark", np.linspace(c[i], c[(i + 1) % 4], 3), .14, 8)
    for sg in (1, -1): q = np.stack([(RR + sg * .75) * np.cos(th[1:4]), (RR + sg * .75) * np.sin(th[1:4]), np.full(3, 0)], 1); tubes(n, "L27c", q, .05, 8)
    tubes(n, "steel_dark", arc(RR, 0), .55, 24, ends=False); put("bloom.coronet", n, place(np.zeros((48, 3)), np.arange(48) * 7.5)); put("bloom", "bloom.coronet")
def clamp():
    """Clamp of a triple cord, in two half shells with rounded edges, 2 cm apart, held by four bolts. x across the cord, y outwards, z along it."""
    n = "bloom.clamp"; body = unary_union([Point(0, 0).buffer(.375, 6), Point(-.52, -.05).buffer(.275, 6), Point(.52, -.05).buffer(.275, 6)]).buffer(.16, 4).buffer(-.16, 4).union(sbox(-1.02, -.12, 1.02, .06)).buffer(.05, 2).buffer(-.05, 2).simplify(.012)
    for s in (-1, 1): plate(n, "bronze_dark", body.intersection(sbox(-2, -.02, 2, 2) if s > 0 else sbox(-2, -2, 2, -.04)), -.23, .23, .03, crease=50)
    for x in (-.92, .92):
        for z in (-.12, .12): lathe(n, "steel", [(.062, .06), (.062, .115), (.045, .13), (0, .13)], 6, xf=chain(T(x, 0, z), R("x", -90))); lathe(n, "steel", [(.062, .12), (.062, .18), (0, .18)], 6, xf=chain(T(x, 0, z), R("x", 90)))
def rodend():
    """The end of a tension rod: fork with its pin (origin, axis z), cone, turnbuckle with the bare thread showing. The rod runs along +Y and starts at y = 2.0."""
    n = "bloom.rodend"; eye = unary_union([Point(0, 0).buffer(.17, 7), Polygon([(-.17, 0), (.17, 0), (.11, .50), (-.11, .50)])])
    for s in (-1, 1): plate(n, "steel_sat", eye, s * .075 - .022, s * .075 + .022, .010)
    toY = R("x", -90); lathe(n, "steel_sat", [(0, .44), (.10, .44), (.125, .47), (.125, .56), (.085, .72), (.052, .76), (.052, .90)], 14, xf=toY); lathe(n, "steel", [(.045, .88), (.045, 1.78)], 10, xf=toY); lathe(n, "bronze", [(.05, .88), (.115, .90), (.125, .93), (.125, 1.04), (.11, 1.07), (.05, 1.08)], 14, xf=toY); lathe(n, "bronze", [(.05, 1.60), (.11, 1.61), (.125, 1.64), (.125, 1.76), (.10, 1.80), (.082, 1.84), (.082, 2.02)], 14, xf=toY)
    [box(n, "bronze", [s * .098, 1.34, 0], [.020, .32, .045], bevel=.008) for s in (-1, 1)]; lathe(n, "bronze", [(0, -.13), (.075, -.13), (.085, -.12), (.085, -.10), (.055, -.10), (.055, .10), (.085, .10), (.085, .12), (.075, .13), (0, .13)], 14)
def hooplug():
    """Split band on one of the coronet's hoops (along Y) with an eye plate towards -X, its hole 0.62 m from the hoop's middle, pin axis Z."""
    n = "bloom.hooplug"; a = R("x", -90); [lathe(n, "bronze", [(.335, -.24), (.40, -.24), (.415, -.225), (.415, .225), (.40, .24), (.335, .24)], 11, xf=a, a0=b + .03, a1=b + np.pi - .03) for b in (0, np.pi)]
    plate(n, "steel_sat", unary_union([Point(-.62, 0).buffer(.16, 7), Polygon([(-.62, -.16), (-.36, -.22), (-.36, .22), (-.62, .16)])]).difference(Point(-.62, 0).buffer(.055, 5)), -.045, .045, .010); [[box(n, "bronze", [0, y, s * .455], [.10, .05, .055], bevel=.01), lathe(n, "steel", [(.032, .10), (.032, .13), (0, .13)], 6, xf=chain(T(0, y, s * .455), R("y", 90)))] for s in (-1, 1) for y in (-.13, .13)]
HUBS = ((-3.0, 2.80, 2.02, 69.1, 0.0, 3.75, 1.3), (-7.4, 3.60, 2.75, 73.0, -5.2, 7.5, .8))      # height and pin circle of the two hubs on the column, column's radius there; hoop they pull at; first azimuth; how far beside the middle of a mesh of the weave
def wheel():
    """What carries the heart: like the hub of a bicycle wheel it hangs in the coronet by 48 rods of 16 cm, laced crosswise, and each has its fork, pin and turnbuckle."""
    A = "bloom.wheel"; rodend(); hooplug(); lathe("bloom.bolt", "steel", [(.045, 0), (.045, .03), (.03, .042), (0, .042)], 6); L = 1.0; a = np.arange(10) / 10 * TAU; tubes("bloom.rod", "bloom_stem", [[0, 0, 0], [0, .5, 0], [0, 1., 0]], .08, 10, ends=False); lathe("bloom.dew", "bronze", [(.082, -.05), (.105, -.045), (.105, .045), (.082, .05)], 12, xf=R("x", -90)); lathe("bloom.dew", "bronze", [(.012, -.20), (.012, -.08)], 5); lathe("bloom.dew", "f_clear", [(.0, -.62), (.07, -.60), (.125, -.53), (.14, -.45), (.115, -.35), (.055, -.26), (.02, -.20)], 14); lathe("bloom.dew", "L27f", [(0, -.52), (.025, -.50), (.032, -.45), (.022, -.38), (0, -.36)], 8)
    for h, (z0, r0, rc, r1, z1, az0, off) in enumerate(HUBS):
        n = f"bloom.hub{h}"; lathe(n, "bronze", [(rc - .1, z0 - .62), (rc + .16, z0 - .60), (rc + .20, z0 - .55), (rc + .20, z0 - .34), (rc + .30, z0 - .24), (rc + .34, z0 - .12), (rc + .34, z0 + .12), (rc + .30, z0 + .24), (rc + .20, z0 + .34), (rc + .20, z0 + .55), (rc + .16, z0 + .60), (rc - .1, z0 + .62)], 64)
        lob = unary_union([ringp(rc + .1, r0 - .10, 96)] + [Point(r0 * np.cos(b), r0 * np.sin(b)).buffer(.17, 4) for b in np.arange(24) * TAU / 24]).buffer(.06, 2).buffer(-.06, 2).simplify(.008); plate(n, "bronze", lob, z0 - .045, z0 + .045, .012); put(A, n)
        [put(A, "bloom.bolt", as34(chain(R("z", 15 * k + 7.5), T(rc + .20, 0, z0 + s * .45), R("y", 90)))) for k in range(24) for s in (-1, 1)]
        k = np.arange(24); s = np.where(k % 2, -1, 1); b0 = np.radians(az0 + 15 * k); b1 = np.radians(az0 + 15 * (k + s) + s * off); p = np.stack([r0 * np.cos(b0), r0 * np.sin(b0), np.full(24, z0)], 1); rl = r1 - .62; q = np.stack([rl * np.cos(b1), rl * np.sin(b1), np.full(24, z1)], 1); c = np.stack([np.cos(b1), np.sin(b1), 0 * b1], 1); put(A, "bloom.hooplug", frames(c * r1 + [0, 0, z1], c, np.stack([-c[:, 1], c[:, 0], 0 * b1], 1), [0, 0, 1.]))
        d = nrm(q - p); L = np.linalg.norm(q - p, axis=1); up = np.array([0, 0, 1.]); x = nrm(np.cross(d, up)); z = np.cross(x, d); put(A, "bloom.rodend", frames(p, x, d, z)); put(A, "bloom.rodend", frames(q, -x, -d, z)); put(A, "bloom.rod", frames(p + d * 2.0, x, d, z, np.stack([np.ones(24), L - 4.0, np.ones(24)], 1)))
        u = (np.arange(7) + .5) / 7; g = (p[:, None] + (q - p)[:, None] * (.10 + .80 * u + .02 * np.sin(k * 2.4)[:, None])[:, :, None]).reshape(-1, 3); y = np.repeat(nrm(d * [1, 1, 0]), 7, 0); h or put(A, "bloom.dew", frames(g, np.cross(y, up), y, up))      # dew on the web: seven small drops of light on every upper rod
    put("bloom", A)
def landing():
    """Where the four bridges meet: a round glass-floored deck about the column (radius 2.2 to 4.45 m, floor z = +1.0) with a bench that looks outwards. From under the bench hidden lamps wash the flutes of the column up to the heart. One quarter, four copies."""
    n = "bloom.landing"; ro = lambda a: np.minimum(4.43, 4.25 / np.maximum(np.cos(a), np.sin(a))); arc = lambda r, z, a0, a1, m: (lambda q: np.stack([(r(q) if callable(r) else r) * np.cos(q), (r(q) if callable(r) else r) * np.sin(q), np.full(m, z)], 1))(np.linspace(a0, a1, m)); H = np.pi / 2; g = np.arcsin(1.30 / 4.43); rect = lambda a, b, c, d: [(a, b), (c, b), (c, d), (a, d)]; up = [0, 0, 1.]
    sweep(n, "bronze", rect(-.05, -.16, .05, .06), arc(ro, 0, 0, H, 25), up=up); sweep(n, "bloom_stem", rect(-.04, -.34, .04, -.17), arc(lambda q: ro(q) - .02, 0, 0, H, 25), up=up); sweep(n, "bronze", rect(-.04, -.16, .04, .06), arc(2.20, 0, 0, H, 13), up=up); sweep(n, "bronze", rect(-.03, -.10, .03, .11), arc(2.44, 0, 0, H, 13), up=up)
    for k in range(6):      # brackets that carry the deck: from the column's collar to the edge
        a = (k + .5) * H / 6; e = ro(a) - .05; xf = compose(R("z", np.degrees(a)), (np.stack([[1., 0, 0], [0, 0, 1.], [0, -1., 0]], 1), np.zeros(3))); plate(n, "steel_dark", Polygon([(2.05, -.12), (e, -.12), (e, -.22), (3.3, -.40), (2.5, -.78), (2.05, -.95)]).buffer(-.05).buffer(.05, 2).difference(unary_union([Point(2.42, -.42).buffer(.13, 5), Point(2.85, -.32).buffer(.08, 5)])), -.02, .02, .006, xf=xf); quad(n, "L30d", *[R("z", np.degrees(a + H / 12))[0] @ np.array(p) for p in ([3.0, -.03, -.20], [3.0, .03, -.20], [3.6, .03, -.20], [3.6, -.03, -.20])]) if k < 5 else None
    for r_ in (3.1, 3.75): sweep(n, "steel_dark", rect(-.02, -.12, .02, .002), arc(r_, 0, 0, H, 13), up=up)
    for k in range(12):
        a0, a1 = k * H / 12 + .003, (k + 1) * H / 12 - .003; q = np.linspace(a0, a1, 3)
        for i, (r0, r1) in enumerate(((2.48, 3.09), (3.11, 3.74), (3.76, None))): r1_ = ro(q) - .06 if r1 is None else np.full(3, r1); r0_ = np.full(3, r0); c = np.stack([np.cos(q), np.sin(q)], 1); grid(n, "f_frost" if i == 1 and k % 3 == 1 else "f_neutral", np.stack([np.c_[c * r0_[:, None], np.full(3, .012)], np.c_[c * r1_[:, None], np.full(3, .012)]], 1), N=np.broadcast_to([0, 0, 1.], (3, 2, 3)))
    sweep(n, "bronze", rect(-.06, -.012, .06, .012), arc(2.415, .122, 0, H, 13), up=up); b0, b1 = g + .06, H - g - .06      # the lip that hides the lamps from everybody on the deck
    for k in range(6): a = 7.5 + 15 * k; xf = chain(R("z", a), T(2.285, 0, -.10), R("y", -7)); lathe(n, "bronze_dark", [(.0, -.08), (.062, -.08), (.066, -.07), (.066, .035), (.058, .035), (.054, .0)], 16, xf=xf); lathe(n, "L27g", [(.053, 0), (.045, .006), (0, .008)], 14, xf=xf)      # one small lamp in a can for every flute of the column
    sweep(n, "bronze_dark", rect(-.07, -.02, .10, 0), arc(2.30, -.19, 0, H, 13), up=up)
    for r_ in (2.72, 2.86, 3.00): sweep(n, "cedar", rect(-.062, -.018, .062, .018), arc(r_, .442, b0, b1, 13), up=up, caps=True)
    sweep(n, "cedar", rect(-.018, -.05, .018, .05), arc(2.60, .80, b0, b1, 13), up=up, caps=True); sweep(n, "cedar", rect(-.018, -.05, .018, .05), arc(2.62, .64, b0, b1, 13), up=up, caps=True)
    for a in np.linspace(b0 + .06, b1 - .06, 4): xf = R("z", np.degrees(a)); box(n, "bronze_dark", [2.86, 0, .405], [.20, .02, .018], xf); box(n, "bronze_dark", [2.90, 0, .20], [.02, .02, .19], xf); box(n, "bronze_dark", [2.655, 0, .43], [.016, .02, .42], xf)
    tubes(n, "bronze", arc(4.43, 1.10, g, H - g, 17), .026, 12); grid(n, "f_clear", np.stack([arc(4.43, .09, g + .01, H - g - .01, 17), arc(4.43, 1.02, g + .01, H - g - .01, 17)], 1)); handrail(n, arc(4.43, 1.10, g, H - g, 17)); railight(n, arc(4.43, 1.10, g + .03, H / 2 - .03, 9)); e = np.linspace(g, H - g, 5); [box(n, "bronze", [4.43, 0, .57], [.024, .009, .51], R("z", np.degrees(a)), bevel=.003) for a in e]; [box(n, "bronze", [4.42, 0, .066], [.055, .045, .006], R("z", np.degrees(a))) for a in e]
    put("bloom.walk", n, place([[0, 0, 1.0]] * 4, np.arange(4) * 90))
def arm_lines(t=None):
    """The centre lines of an arm's two legs, in the frame of its azimuth. From x = 80.5 m outwards they are a joint with `cables`: its landing stands on them with three stems (90, 8.25, 7.3), (96.6, 7.55, 9.6), (97.2, -7.4, 10) and its stair with a post (80.4, 8.75, 4.7).
    Only the foot inside the weave is shifted, .4 m sideways and .6 m up, so that it leaves the coronet through the middle of an open mesh."""
    t = (np.linspace(0, 1, 40) if t is None else np.asarray(t))[:, None]; A = np.array([150., 0, 60]); out = []
    for sg in (1, -1):
        b = np.array([RR + 3.2, sg * 9.0, 3.4]); p1, p2 = b + [30, -sg * 2.0, 5], A + [-14, 0, -30]; q = (1 - t) ** 3 * b + 3 * t * (1 - t) ** 2 * p1 + 3 * t * t * (1 - t) * p2 + t ** 3 * (A - [.9, 0, 1.8]); q[:, 1] = q[:, 1] * (1 - .5 * sm(t[:, 0], .2, .6)) + sg * .75 * sm(t[:, 0], .3, .7) * (1 - sm(t[:, 0], .88, 1))
        out.append(q + (1 - sm(q[:, :1], RR + 3.2, 80.5)) * [0, sg * .4, .6])
    return out
def anchor():
    """An arm: two legs from the coronet that sweep out between the petals and carry the anchor node like a flower stalk its umbel: from one pin nine open double ribs fan out, bend upright and end in the nine fork lugs of the pylon's cables."""
    n = "bloom.arm"; A = np.array([150., 0, 60]); cable = nrm(np.array([np.hypot(230, 230) - 150, 0, 410 - 60.])); qa, qb = arm_lines(); t = np.r_[np.linspace(0, .055, 11), np.linspace(.055, 1, 38)[1:]]; Yv = np.array([0, 1., 0])
    a = np.linspace(0, TAU, 49)[:-1]; prof = np.stack([.92 * np.sign(np.cos(a)) * np.abs(np.cos(a)) ** .55, .50 * np.sign(np.sin(a)) * np.abs(np.sin(a)) ** .75], 1); prof[:, 1] *= 1 - .22 * np.exp(-(prof[:, 0] / .16) ** 2)      # an oval beam with a groove along each side
    for q in arm_lines(t):
        sweep(n, "bloom_leg", prof[::-1], q, up=Yv, scale=mix(1.0, .52, sm(t)), crease=50); s = np.r_[0, np.linalg.norm(np.diff(q, axis=0), axis=1).cumsum()]; at = lambda x: np.stack([np.interp(x, s, q[:, k]) for k in range(3)], -1)
        # each leg stands in a cast knee inside the coronet, clamped to two of its hoops; from there it leaves the weave through an open mesh, clear of every cord
        r0, a0 = np.hypot(*q[0, :2]), np.arctan2(q[0, 1], q[0, 0]); er, et = np.array([np.cos(a0), np.sin(a0), 0]), np.array([-np.sin(a0), np.cos(a0), 0]); hoops = ((RR + 3.9, 0.), (RR + 1.5, 5.2)); disc = lambda c, r: Point(*c).buffer(r, 10); arms = [unary_union([disc(h, .56), disc((r0 - .20, q[0, 2]), .78)]).convex_hull for h in hoops]; knee = unary_union(arms).buffer(.35, 8).buffer(-.35, 8)
        knee = knee.difference(unary_union([disc((RR + 3.9, 1.30), .24), disc((RR + 3.78, 2.30), .30)]).convex_hull); plate(n, "bronze", knee, -.30, .30, .05, xf=(np.stack([er, [0, 0, 1.], -et], 1), np.zeros(3)))
        for h in hoops:
            c = er * h[0] + np.array([0, 0, h[1]]); f = (np.stack([er, [0, 0, 1.], -et], 1), c); lathe(n, "bronze", [(.36, -.78), (.50, -.78), (.52, -.76), (.52, -.60), (.46, -.56), (.46, .56), (.52, .60), (.52, .76), (.50, .78), (.36, .78)], 32, xf=f); [lathe(n, "steel", [(.045, .50), (.045, .545), (.032, .56), (0, .56)], 6, xf=chain(f, T(0, 0, z_), R("z", b), R("y", 90))) for z_ in (-.68, .68) for b in (45, 135, 225, 315)]
        x_ = np.array([-.35, .0, .55, 1.15, 1.30]); c = np.stack([np.interp(np.clip(x_, 0, None), s, q[:, k]) for k in range(3)], 1) + nrm(q[1] - q[0]) * np.minimum(x_, 0)[:, None]; sweep(n, "bronze", (prof[::2] * 1.18)[::-1], c, up=Yv, scale=np.array([.92, 1, 1, 1, .95]), crease=50, caps=True)
        for x in np.arange(5.5, s[-1] - 6, 6.0):      # every six metres a cast collar; a hooded lamp in each groove grazes the leg from there upwards
            c = at(x); d = nrm(at(x + .3) - at(x - .3)); k = mix(1.0, .52, float(sm(np.interp(x, s, t)))); u = nrm(Yv - d * (Yv @ d)); w = np.cross(u, d)
            for z0, z1, g in ((-.17, .17, 1.08), (-.10, .10, 1.15)): sweep(n, "bronze", (prof[::2] * g)[::-1], c + np.outer([z0, z1], d), up=u, scale=[k, k], crease=50, caps=True)
            for sg in (-1, 1): F = lambda y, z: (np.stack([w * sg, u * sg, d], 1), c + u * sg * (.39 * k + y) + d * z); put("bloom.arms_lamps", "bloom.graze", as34(F(.0, .16)))
    for i in range(4, 37, 3): c = np.stack([mix(qa[i], qb[i], w) + np.array([0, 0, .10 * np.sin(np.pi * w)]) for w in np.linspace(0, 1, 7)]); tubes(n, "steel", c, .06, 8); tubes(n, "steel", np.linspace(qa[i], qb[min(i + 3, 39)], 3), .035, 6); tubes(n, "steel", np.linspace(qb[i], qa[min(i + 3, 39)], 3), .035, 6); put("bloom.arms_lamps", "bloom.armlamp", place(c[3]))
    F = (np.stack([Yv, nrm(np.cross(cable, Yv)), cable], 1), A); W = lambda p: np.asarray(p, float) @ F[0].T + F[1]; top = lambda x: .75 - x * x / 15; hub = np.array([0, -2.0])      # node frame: x along the row of lugs, z towards the pylon
    turn = (np.stack([[0, 1., 0], [0, 0, 1.], [1., 0, 0]], 1), np.zeros(3)); foot = lambda c, r: [(c + r - r * np.sin(b), -.03 + r - r * np.cos(b)) for b in np.linspace(0, np.pi / 2, 7)]; side = foot(.24, .10) + [(.16, .84)]; ear = Polygon(side + [(-x, y) for x, y in side[::-1]]).union(Point(0, 1.15).buffer(.33, 10)).buffer(.16, 8).buffer(-.16, 8).difference(Point(0, 1.15).buffer(.11, 6)); side = foot(.047, .085); toe = Polygon(side + [(-x, y) for x, y in side[::-1]]); alongY = (np.stack([[1., 0, 0], [0, 0, 1.], [0, -1., 0]], 1), np.zeros(3)); bar = np.array([(-.5, -.36), (-.36, -.5), (.36, -.5), (.5, -.36), (.5, .36), (.36, .5), (-.36, .5), (-.5, .36)]); mids = []
    Q = (np.eye(3), np.zeros(3)); box("bloom.lug", "bronze", [0, 0, -.17], [.38, .37, .14], xf=Q, bevel=.04); [plate("bloom.lug", "steel_sat", toe, -.235, .235, .006, xf=compose(Q, compose(T(s2 * .235, 0, 0), alongY))) for s2 in (-1, 1)]; [lathe("bloom.lug", "steel", [(.034, 0), (.034, .026), (.024, .036), (0, .036)], 6, xf=chain(Q, T(dx, s2 * .37, -.17), R("x", -90 * s2))) for s2 in (-1, 1) for dx in (-.24, 0, .24)]
    [plate("bloom.lug", "steel_sat", ear, -.045, .045, .012, xf=compose(Q, compose(T(s2 * .235, 0, 0), turn))) for s2 in (-1, 1)]; pin = compose(Q, compose(T(0, 0, 1.15), turn)); lathe("bloom.lug", "bronze", [(0, -.40), (.10, -.40), (.10, .40), (0, .40)], 18, xf=pin); lock = sbox(-.125, -.238, .125, -.152)
    lathe("bloom.lug", "bronze", [(.062, -.034), (.062, .012), (.050, .012), (.050, -.022)], 14, xf=Q); lathe("bloom.lug", "L27g", [(0, -.012), (.047, -.012), (.047, -.006), (.030, .004), (0, .006)], 12, xf=Q)      # a small lamp sunk between the two cheeks lights the fork from inside, up to the pin
    for s2 in (1, -1):      # cheek ring around the pin's hole, nut, and a locking plate with two bolts on one flat of the nut
        e2 = compose(pin, (np.diag([1., s2, s2]), np.zeros(3))); lathe("bloom.lug", "steel_sat", [(.25, .282), (.25, .322), (.242, .330), (.12, .330)], 26, xf=e2); lathe("bloom.lug", "steel", [(.17, .335), (.17, .41), (.14, .43), (0, .43)], 6, xf=compose(e2, R("z", 30))); plate("bloom.lug", "bronze", lock, .331, .352, .004, xf=e2); [lathe("bloom.lug", "steel", [(.020, .352), (.020, .366), (.014, .372), (0, .372)], 6, xf=compose(e2, T(dx, -.206, 0))) for dx in (-.085, .085)]
    for k in range(-4, 5):
        x = k * .98; b = np.radians(k * 1.6); th = np.radians(k * 16.5); u = np.array([np.sin(th), np.cos(th)]); v = np.array([np.sin(b), np.cos(b)]); p0, p3 = hub + u * .78, np.array([x, float(top(x)) + .02]) - v * .12; l = np.linalg.norm(p3 - p0); q = bez([p0], [p0 + u * l * .46], [p3 - v * l * .46], [p3], 15)[0]; wd = mix(.40, .24, sm(np.linspace(0, 1, 15)))
        for s2 in (-1, 1): sweep(n, "steel_sat", bar * [1, .24], W(np.c_[q[:, 0], np.full(15, s2 * .25), q[:, 1]]), up=F[0][:, 1], scale=wd, crease=30, caps=True)      # a pair of ribs, half a metre apart
        for j in (4, 8, 12): tubes(n, "bronze", W([[q[j, 0], y, q[j, 1]] for y in (-.31, 0, .31)]), .045, 8)
        mids.append([q[5], q[10]]); Q = compose(F, compose(T(x, 0, float(top(x)) + .02), R("y", np.degrees(b)))); put("bloom.arms_lamps", "bloom.lug", as34(Q))
        for s2 in (-1, 1): f2 = compose(F, (np.stack([[u[1], 0, -u[0]], [0, 1., 0], [u[0], 0, u[1]]], 1), np.array([hub[0] + u[0] * .90, s2 * .47, hub[1] + u[1] * .90]))); lathe(n, "bronze", [(0, -.13), (.05, -.13), (.062, -.10), (.062, .0)], 10, xf=f2); lathe(n, "L27g", [(0, -.03), (.042, -.03), (.042, .01), (.025, .035), (0, .04)], 10, xf=f2)      # behind the rim of the barrel a small lamp at the foot of each rib grazes it upwards
    for j, r_ in ((0, .075), (1, .05)):      # two slender arcs tie the ribs
        m = np.array([q[j] for q in mids]); s = np.linspace(0, 8, 41); c = np.stack([np.interp(s, np.arange(9), m[:, a]) for a in range(2)], 1); c = np.apply_along_axis(lambda f: np.convolve(np.pad(f, 3, mode="reflect", reflect_type="odd"), np.ones(7) / 7, "valid"), 0, c); [tubes(n, "bronze", W(np.c_[c[:, 0], np.full(41, y), c[:, 1]]), r_, 8) for y in ((-.36, .36) if j == 0 else (0,))]
    H = compose(F, compose((np.stack([[1., 0, 0], [0, 0, 1.], [0, -1., 0]], 1), np.zeros(3)), T(0, -2.0, 0))); up_ = [(.74, .40), (.74, .57), (1.02, .59), (1.06, .62), (1.06, .70), (1.02, .73), (.92, .735), (.905, .765), (.76, .77), (.745, .80), (.47, .80), (.47, .835), (.53, .84), (.53, .875), (.51, .895), (.34, .90), (.34, .97), (.30, 1.0), (0, 1.0)]; lathe(n, "bronze", [(r_, -z_) for r_, z_ in up_[::-1]] + [(.80, -.36), (.80, .36)] + up_, 48, xf=H)      # the pin in its barrel, with a cover of three turned steps
    for sg in (1, -1): h = compose(H, (np.diag([1., sg, sg]), np.zeros(3))); lathe(n, "L30e", [(.486, .805), (.486, .830)], 48, xf=h); [lathe(n, "steel", [(.045, .80), (.045, .84), (.032, .855), (0, .855)], 6, xf=compose(h, T(.66 * np.cos(b), .66 * np.sin(b), 0))) for b in np.arange(8) * TAU / 8]; [lathe(n, "steel", [(.022, .767), (.022, .785), (0, .79)], 6, xf=compose(h, T(.83 * np.cos(b), .83 * np.sin(b), 0))) for b in (np.arange(16) + .5) * TAU / 16]      # a ring lamp under the lip of the cap grazes the steps
    sphere("bloom.armlamp", "L30e", .13, 18, 12, xf=T(0, 0, -.21)); lathe("bloom.armlamp", "bronze", [(0, .02), (.09, .02), (.10, -.05), (.05, -.09)][::-1], 18)
    g = "bloom.graze"; box(g, "bronze", [0, .27, .075], [.18, .011, .115], xf=R("x", -9), bevel=.004); box(g, "bronze", [0, .13, -.02], [.18, .15, .012], bevel=.004); [box(g, "bronze", [s * .174, .14, .05], [.007, .13, .07], bevel=.003) for s in (-1, 1)]; tubes(g, "L30h", [[-.13, .16, .045], [0, .16, .045], [.13, .16, .045]], .024, 8); put("bloom.arms", n, place(np.zeros((4, 3)), ANCHOR_AZ)); put("bloom.arms", "bloom.arms_lamps", place(np.zeros((4, 3)), ANCHOR_AZ)); put("bloom", "bloom.arms")      # the hood opens upwards, so that each lamp washes three to four metres of the leg
def handrail(n, p): [sweep(n, "bronze", [(x - .0025, -.060), (x + .0025, -.060), (x + .0025, -.014), (x - .0025, -.014)], p, up=[0, 0, 1.]) for x in (-.0195, .0195)]      # two lips under the rail; between them, out of sight, lies the strip of light
def railight(n, p): t = nrm(np.gradient(p, axis=0)); q = np.cross(t, [0, 0, 1.]) * .014; p = p - [0, 0, .030]; grid(n, "L27c", np.stack([p - q, p + q], 1), N=np.broadcast_to([0, 0, -1.], (len(p), 2, 3)))
def bay(n, w, L, curved, inner=True, end=False, lamps=(-1, 1)):
    """One bay of a glass-floored walkway: x across (width w), y along (length L), floor top at z = 0. curved: radius of the path, or 0. inner: rail on the -x side; end: a rail across the -y end."""
    def arc(x, z, m=5):
        y = np.linspace(-L / 2, L / 2, m)
        if not curved: return np.stack([np.full(m, x), y, np.full(m, z)], 1)
        a = y / curved; return np.stack([(curved + x) * np.cos(a) - curved, (curved + x) * np.sin(a), np.full(m, z)], 1)
    rect = lambda a, b, c, d: [(a, b), (c, b), (c, d), (a, d)]; sides = (-1, 1) if inner else (1,); at = lambda y: (np.eye(3), np.array([0, y, 0.])) if not curved else compose((np.eye(3), np.array([-curved, 0, 0.])), compose(R("z", np.degrees(y / curved)), T(curved, 0, 0)))
    soft = lambda a, b, c, d, e=.012: [(a + e, b), (c - e, b), (c, b + e), (c, d - e), (c - e, d), (a + e, d), (a, d - e), (a, b + e)]      # a bar with bevelled edges
    for s in (-1, 1): e = s * (w / 2 + .01); sweep(n, "bronze", soft(-.07, -.05, .07, .06), arc(e, 0), up=[0, 0, 1.]); sweep(n, "bloom_stem", rect(-.05, -.30, .05, -.065), arc(e, 0), up=[0, 0, 1.]); sweep(n, "bronze", soft(-.07, -.36, .07, -.305), arc(e, 0), up=[0, 0, 1.])
    tubes(n, "bloom_stem", arc(0, -1.05), .075, 16, ends=False)      # a triangular truss: one chord below, two at the floor's edges
    for y0 in (-L / 2, 0):
        for s in (-1, 1): f0, f1 = at(y0 + L / 4), at(y0 if y0 else 0.); [tubes(n, "bloom_stem", np.stack([f[0] @ np.array([0, 0, -1.05]) + f[1], f0[0] @ np.array([s * (w / 2 - .02), 0, -.33]) + f0[1]]), .032, 7) for f in (at(y0), at(y0 + L / 2))]; q = f0[1] + f0[0] @ np.array([s * (w / 2 - .02), 0, -.33]); sphere(n, "bronze", .06, 10, 6, xf=T(*q))
        lathe(n, "bronze", [(.078, -.10), (.105, -.09), (.105, .09), (.078, .10)], 14, xf=compose(at(y0 + (.12 if y0 else .12)), compose(T(0, 0, -1.05), R("x", -90))))
    for s in sides:
        tubes(n, "bronze", arc(s * (w / 2), 1.10), .026, 12, ends=False); handrail(n, arc(s * (w / 2), 1.10)); q = arc(s * (w / 2), 1.10); m = len(q) // 2; railight(n + "_light", mix(q[m], q, .93)) if s in lamps else None; a, b = arc(s * w / 2, .09), arc(s * w / 2, 1.02); grid(n, "f_clear", np.stack([a, b], 1))
    for y in (-L / 4, L / 4):
        xf = at(y); box(n, "steel_dark", [0, 0, -.16], [w / 2 - .06, .03, .12], xf); quad(n, "L30d" if curved else "L30c", *[xf[0] @ np.array(p) + xf[1] for p in ([-.3, .05, -.262], [-.3, .11, -.262], [.3, .11, -.262], [.3, .05, -.262])])
        for s in sides: box(n, "bronze", [s * w / 2, 0, .57], [.024, .009, .51], xf, bevel=.003); [box(n, "steel", [s * (w / 2 - .02), 0, z], [.03, .028, .018], xf, bevel=.004) for z in (.2, .9)]; box(n, "bronze", [s * (w / 2 + .01), 0, .066], [.055, .045, .006], xf); [lathe(n, "steel", [(.009, .07), (.009, .078), (0, .078)], 6, xf=compose(xf, T(s * (w / 2 + .01) + dx, dy, 0))) for dx in (-.038, .038) for dy in (-.028, .028)]
    if end: tubes(n, "bronze", [[-w / 2, -L / 2 + .03, 1.10], [w / 2, -L / 2 + .03, 1.10]], .026, 12);  quad(n, "f_clear", [-w / 2, -L / 2 + .03, .09], [w / 2, -L / 2 + .03, .09], [w / 2, -L / 2 + .03, 1.02], [-w / 2, -L / 2 + .03, 1.02]); box(n, "bronze", [0, -L / 2 + .03, 0], [w / 2 + .06, .07, .06]); [box(n, "bronze", [x, -L / 2 + .03, .57], [.009, .024, .51], bevel=.003) for x in (-w / 2, -w / 6, w / 6, w / 2)]
    k = 6
    for i in range(k):      # floor panes across, joints 2 cm
        x0, x1 = -w / 2 + .10 + i * (w - .2) / k + .01, -w / 2 + .10 + (i + 1) * (w - .2) / k - .01; a, b = arc(x0, .012), arc(x1, .012); grid(n, "f_frost" if i in (0, k - 1) else "f_neutral", np.stack([a, b], 1), N=np.broadcast_to([0, 0, 1.], (5, 2, 3)))
    for i in range(1, k): sweep(n, "steel_dark", rect(-.02, -.10, .02, .002), arc(-w / 2 + .10 + i * (w - .2) / k, 0), up=[0, 0, 1.])
def walkway():
    N = 120; bay("bloom.bay", 3.2, 60 * TAU / N, 60.0); bay("bloom.bay_gate", 3.2, 60 * TAU / N, 60.0, inner=False, lamps=()); a = np.arange(N) * 360 / N; ar = np.radians(a); M = place(np.stack([60 * np.cos(ar), 60 * np.sin(ar), np.full(N, 1.)], 1), a); g = np.arange(N) % 30 == 0; put("bloom.walk", "bloom.bay", M[~g]); put("bloom.walk", "bloom.bay_light", M[(np.arange(N) % 2 == 1) & ~g]); put("bloom.walk", "bloom.bay_gate", M[g])      # only every second bay of the ring has light under its rails
    hanger(); put("bloom.walk", "bloom.hanger", place(np.zeros((48, 3)), np.arange(48) * 7.5 + 3.75)); b = np.radians(np.arange(48) * 7.5 + 3.75); c = np.stack([np.cos(b), np.sin(b), 0 * b], 1); put("bloom.walk", "bloom.hooplug", frames(c * (RR - 3.9), c, np.stack([-c[:, 1], c[:, 0], 0 * b], 1), [0, 0, 1.]))
    bay("bloom.bridge", 2.4, 3.0, 0, lamps=(1,)); x = 58.27 - 1.5 - np.arange(18) * 3.0; landing()
    for s in range(4): b = np.radians(90 * s); M = place(np.stack([x * np.cos(b), x * np.sin(b), np.full(18, 1.)], 1), 90 * s - 90); put("bloom.walk", "bloom.bridge", M); put("bloom.walk", "bloom.bridge_light", M)
    people(); put("bloom", "bloom.walk")
def hanger():
    """What holds the walkway to the coronet: a strut to the inner hoop with fork and pin, and two stays to bosses that are bolted through the crossings of the weave. One at azimuth 0, 48 copies."""
    n = "bloom.hanger"; e = RR - 3.9 - .62; p = np.array([[61.66, 0, .72], [64.4, 0, .30], [e - .5, 0, 0]]); tubes(n, "bronze", bez([p[0]], [p[0] + [1.4, 0, -.15]], [p[2] - [1.8, 0, 0]], [p[2]], 12)[0], mix(.06, .11, np.sin(np.linspace(0, np.pi, 12))), 10); eye = unary_union([Point(0, 0).buffer(.17, 6), sbox(-.42, -.11, 0, .11)]); [plate(n, "bronze", eye, s * .075 - .02, s * .075 + .02, .008, xf=T(e, 0, 0)) for s in (-1, 1)]; lathe(n, "bronze", [(0, -.56), (.10, -.55), (.125, -.52), (.125, -.42), (.09, -.36), (0, -.36)], 12, xf=compose(T(e, 0, 0), R("y", 90))); lathe(n, "steel", [(0, -.12), (.07, -.12), (.07, -.10), (.05, -.10), (.05, .10), (.07, .10), (.07, .12), (0, .12)], 12, xf=T(e, 0, 0))
    box(n, "bronze", [61.68, 0, .74], [.05, .16, .13], bevel=.015)
    for s, a in ((1, [61.70, 0, .86]), (-1, [60.0, 0, -.12])):      # the bosses sit outside on the crossings at 135 and 225 degrees of the section
        f = np.radians(180 - 45 * s); nv = nrm(np.array([np.cos(f) / RA, 0, np.sin(f) / RB])); c = np.array([RR + RA * np.cos(f), 0, RB * np.sin(f)]) + nv * .70; X = (np.stack([[0, 1., 0], np.cross(nv, [0, 1., 0]), nv], 1), c); lathe(n, "bronze", [(.34, 0), (.36, .02), (.36, .09), (.30, .13), (.13, .15), (.11, .24), (0, .25)], 18, xf=X); [lathe(n, "steel", [(.04, .10), (.04, .16), (0, .165)], 6, xf=compose(X, T(.24 * np.cos(b), .24 * np.sin(b), 0))) for b in np.arange(4) * TAU / 4 + .78]
        k = c + nv * .33; plate(n, "steel_sat", unary_union([Point(0, .33).buffer(.09, 5), sbox(-.07, .1, .07, .33)]), -.02, .02, .005, xf=compose(X, (np.stack([[0, 1., 0], [0, 0, 1.], [1., 0, 0]], 1), np.zeros(3)))); d = nrm(np.array(a) - k); L = np.linalg.norm(np.array(a) - k); tubes(n, "steel", [k + d * .55, k + d * L * .5, a], .030, 7); tubes(n, "bronze", [k + d * .12, k + d * .2, k + d * .5, k + d * .75], [[.05, .075, .06, .035]], 9); [tubes(n, "bronze", [k - d * .06 + [0, w * .045, 0], k + d * .1 + [0, w * .045, 0], k + d * .22 + [0, w * .045, 0]], .028, 6) for w in (-1, 1)]; sphere(n, "bronze", .075, 10, 7, xf=T(*a))
def people():
    """Visitors, from the finished asset `crowd`, all of the fine kind: they lean on the rails and look into the heart, stand beside them, sit on the bench around the column, stroll and take pictures. Who stands where is dealt out at the end (cast), so that nobody meets his double and no two neighbours are seen together twice; then those who stand too close step apart (apart). The bench covers 21 to 69 degrees of each quarter, the rail of the landing 17 to 73."""
    asset("crowd"); W = "bloom.walk"; r = np.random.default_rng(21); Z = 1.013; S_ = []; pol = lambda rd, az: np.stack([rd * np.cos(np.radians(az)), rd * np.sin(np.radians(az)), np.full(np.shape(az), Z)], 1); free = lambda az: ~(((az % 360 > 230) & (az % 360 < 251)) | ((az % 360 > 320) & (az % 360 < 341))) & (np.abs((az + 45) % 90 - 45) > 2.2)      # the stairs of the cable railway come down along the outer edge
    def add_(kind, P, yaw, alone=False): [S_.append((kind + "1" * bool(alone), *p, float(y))) for p, y in zip(np.atleast_2d(P), np.broadcast_to(yaw, (len(np.atleast_2d(P)),))) if np.hypot(p[0] - 12, p[1] + 58.1) > 2.4]      # nobody inside the camera of the view "walk"
    def rail(az, rd, way, k):      # groups of one to three at a rail; k: how many stand together at each azimuth
        for a, n in zip(az, k): q = a + np.arange(n) * r.uniform(.66, 1.0); q = q[free(q) & (np.abs(q % 360 - 281.7) > 2.4)]; len(q) and add_("rail", pol(rd, q), q + way + r.uniform(-14, 14, len(q)), len(q) == 1)
    def walk(path, n, wide):      # strollers keep to the right
        path = np.asarray(path, float); l = np.r_[0, np.linalg.norm(np.diff(path, axis=0), axis=1).cumsum()]; t = (np.arange(n) + r.uniform(.1, .9, n)) / n * l[-1]; at = lambda t: np.stack([np.interp(t, l, path[:, i]) for i in range(3)], 1); d = nrm((at(np.minimum(t + .2, l[-1])) - at(np.maximum(t - .2, 0))) * [1, 1, 0]) * np.where(r.random(n) < .5, -1, 1)[:, None]; add_("walk", at(t) + np.stack([d[:, 1], -d[:, 0], 0 * t], 1) * r.uniform(.08, .46, n)[:, None] * wide, np.degrees(np.arctan2(d[:, 0], -d[:, 1])) + r.uniform(-7, 7, n))
    c = np.r_[r.uniform(0, 360, 15), 257.5, 262, 276, 283.5, 297]; rail(c, 58.42, -90, r.integers(1, 4, len(c))); c = r.uniform(0, 360, 9); rail(c, 61.58, 90, r.integers(1, 3, len(c)))
    a = np.radians(np.linspace(252, 319, 60)); walk(np.stack([60 * np.cos(a), 60 * np.sin(a), np.full(60, Z)], 1), 9, 1.5); a = np.radians(np.linspace(342, 589, 200)); walk(np.stack([60 * np.cos(a), 60 * np.sin(a), np.full(200, Z)], 1), 17, 1.5)
    az = r.uniform(0, 360, 12); az = az[free(az)]; add_("stand", pol(60 + r.uniform(-.5, .5, len(az)), az), az - 90 + r.uniform(-60, 60, len(az)))
    for s in range(4): b = np.radians(90 * s); d = np.array([np.cos(b), np.sin(b), 0]); w = np.array([-d[1], d[0], 0]); walk([d * 7 + [0, 0, Z], d * 55 + [0, 0, Z]], (5, 4, 4, 6)[s], .9); x = r.uniform(8, 50, 3); e = np.where(r.random(3) < .5, -1, 1); add_("rail", d * x[:, None] + w * (e * 1.2)[:, None] + [0, 0, Z], 90 * s + 90 + 90 * e)
    az = np.array([36, 56, 128, 214, 238, 318]); add_("seat", pol(3.06, az), az + 90 + r.uniform(-8, 8, len(az))); az = np.array([26, 118, 140, 205, 248, 303, 327]); add_("rail", pol(4.41, az), az + 90); az = np.array([8, 73, 165, 188, 262, 283, 345]); add_("stand", pol(np.full(7, 3.62), az), az + 90 + r.uniform(-90, 90, 7)); cast(W, S_)
def cast(asm, S_):
    """Deals the 24 figures of `crowd` out to the places S_ (kind, x, y, z, the way they look): the figure whose double stands farthest away, and never the same two side by side a second time."""
    WHO = dict(rail=(12, 13, 14, 0, 1, 18, 19, 20), rail1=(12, 13, 14, 7, 20, 8), walk=(2, 3, 9, 21, 22, 6), stand=(0, 1, 5, 7, 8, 18, 19, 20), seat=(15, 16, 17)); ALSO = dict(walk=(0, 1, 5, 20, 8), stand=(22, 21, 3), rail=(5, 22)); X = np.array([q[1:4] for q in S_]); D = np.linalg.norm(X[:, None] - X, axis=2); order = np.argsort(np.arctan2(X[:, 1], X[:, 0]) + 10 * (np.hypot(X[:, 0], X[:, 1]) < 57)); best = None; out = defaultdict(list)
    for seed in range(60):      # the deal with the fewest repeated pairs
        r = np.random.default_rng(seed); who = np.full(len(S_), -1); seen = set(); twice = 0
        for i in order:
            near = [int(who[j]) for j in np.flatnonzero((D[i] < 2.2) & (who >= 0))]; q = [(-sum((min(w, n), max(w, n)) in seen for n in near) - 3 * (w in near), min(D[i][who == w].min(initial=60.), 60.) + r.uniform(0, 12) + 9 * (w in (12, 13)) - 6 * (w in (6, 7, 8)) - 30 * (w in ALSO.get(S_[i][0], ())), w) for w in WHO[S_[i][0]] + ALSO.get(S_[i][0], ())]; b, _, w = max(q); who[i] = w; twice -= b; [seen.add((min(w, n), max(w, n))) for n in near]
        if best is None or twice < best[0]: best = (twice, who)
        if not twice: break
    who = best[1]; I, J = np.nonzero(np.triu(D < 2.2, 1)); far = lambda i, w: D[i][(who == w) & (np.arange(len(who)) != i)].min(initial=60.)
    def clash():
        key = [(min(a, b), max(a, b)) for a, b in zip(who[I], who[J])]; n = defaultdict(int); [n.__setitem__(k, n[k] + 1) for k in key]; return sum(v - 1 for v in n.values()) + 3 * sum(a == b for a, b in key), [i for k, (i, j) in zip(key, zip(I, J)) if n[k] > 1 or k[0] == k[1] for i in (i, j)]
    for turn in range(12):      # what is left over is dealt anew, one person at a time, until no pair comes twice; then everybody takes his place, those who stand too close step apart, and if that makes new neighbours it goes round again
        r = np.random.default_rng(8 + turn)
        for _ in range(400):
            c, L = clash()
            if not c: break
            i = int(r.choice(L)); q = []
            for w in WHO[S_[i][0]] + ALSO.get(S_[i][0], ()): who[i] = w; q.append((clash()[0], -far(i, w) + r.uniform(0, 6), w))
            who[i] = min(q)[2]
        r = np.random.default_rng(5); Q = []
        for (k, *p, yaw), w in zip(S_, who):
            a = np.radians(yaw); look = np.array([np.sin(a), -np.cos(a), 0]); p = np.array(p)
            if k[:4] == "rail": p, yaw = (p - look * .35, yaw) if w in (12, 13) else (p - look * .405, yaw + 180) if w == 14 else (p - look * r.uniform(.46, .66), yaw + r.uniform(-32, 32))      # the leaning ones touch the rail, the others stand half a step away from it
            if k == "seat": p = p + look * .10
            Q.append((*p, yaw, 1 + r.uniform(-.03, .03)))
        Q = apart(np.array(Q), who); D = np.linalg.norm(Q[:, None, :2] - Q[None, :, :2], axis=2); I, J = np.nonzero(np.triu(D < 2.2, 1)); best = (clash()[0], who)
        if not best[0]: break
    for q, w in zip(Q, who): out[int(w)].append(place(q[:3], q[3], q[4]))
    [put(asm, f"crowd.p{w}_hi", np.concatenate(m)) for w, m in sorted(out.items())]; print("bloom: people", len(S_), "pairs seen twice", best[0], "of each figure", {w: len(m) for w, m in sorted(out.items())})
ROOM = {2: .42, 3: .40, 5: .50, 6: .62, 7: .52, 8: .42, 9: .60, 13: .42, 14: .56, 21: .72}      # how much room a figure takes, as a radius; the others .38
def apart(Q, who):
    """Nobody stands in anybody else: who is too close to his neighbour steps aside along the ring, or along his bridge, and keeps his distance to the rail. Q: x, y, z, yaw, size."""
    R_ = np.array([ROOM.get(int(w), .38) for w in who]); rd = np.hypot(Q[:, 0], Q[:, 1]); ring, arm = rd > 57, (rd < 57) & (rd > 5); a = np.arctan2(Q[:, 1], Q[:, 0]); s = np.round(a / (np.pi / 2)) * np.pi / 2; way = np.where(ring[:, None], 0, np.stack([np.cos(s), np.sin(s)], 1) * arm[:, None])
    for _ in range(200):
        d = Q[:, None, :2] - Q[None, :, :2]; gap = R_[:, None] + R_ - np.linalg.norm(d, axis=2); I, J = np.nonzero(np.triu(gap > .002, 1))
        if not len(I): break
        for i, j in zip(I, J):
            for k, o in ((i, j), (j, i)):
                e = np.array([-Q[k, 1], Q[k, 0]]) / rd[k] if ring[k] else way[k]; f = (Q[k, :2] - Q[o, :2]) @ e; l = (np.sign(f) or (1 if k < o else -1)) * gap[i, j] * .3; Q[k, :2] += e * l
                if ring[k]: Q[k, :2] *= rd[k] / np.hypot(*Q[k, :2]); Q[k, 3] += np.degrees(l / rd[k])
    return Q
def as_in_city():
    """Only when asked for: ./city.sh bloom --root bloom.city --ev .3 --cam=0,-.6,92.05,0,700,185,150 shows the flower in its place and as strongly as the city burns it (LOOK 3.4, HOT 5), under the city's sky, with the city's cameras. bloom.city_now: at the old strength, HOT 2.4."""
    for root, hot in (("bloom.city", 5.0), ("bloom.city_now", 2.4)):
        if root in sys.argv:
            SKY.update(horizon=[.004, .0065, .014], zenith=[.0008, .0014, .0034], ground=[.003, .005, .010])
            for (o, m) in [k for k in geo.PARTS if k[0].startswith("bloom.") and MAT[k[1]]["kind"] == "emit"]: material(m + "_hot", **dict(MAT[m], strength=MAT[m]["strength"] * hot)); geo.PARTS[(o, m + "_hot")] = geo.PARTS.pop((o, m))
            put(root, "bloom", place([0, 700, 230]), mood(3.4, (1, .99, 1.04), 1))
def build():
    material("bloom_shaft", kind="diel", color=(.36, .305, .245), rough=.34, ior=1.5)
    material("bloom_leg", kind="metal", color=(.40, .335, .27), rough=.52, edge=(.95, .90, .83))      # blasted, so that the lamps in the grooves are seen on it
    material("bloom_pale", kind="metal", color=(.93, .83, .66), rough=.16, edge=(1, .97, .90))      # pale gold: the fittings and cores of the glass stems
    material("bloom_stem", kind="metal", color=(.34, .285, .235), rough=.27, edge=(.98, .93, .86))      # bronze-steel: paler and cooler than the bronze of the fittings
    # Glass as thick as this is clear to look through and deeply coloured along its edges, where light has run through metres of it: absorb is what one metre keeps of red, green and blue
    for k, ior, keep, ab in (("prism", 1.52, (.940, .930, .945), 59), ("ice", 1.50, (.962, .967, .970), 0), ("opal", 1.46, (.945, .945, .925), 0), ("rose", 1.52, (.985, .940, .950), 0), ("blush", 1.52, (.990, .964, .969), 0), ("amber", 1.53, (.980, .930, .855), 0), ("honey", 1.53, (.965, .845, .640), 0), ("ruby", 1.53, (.955, .775, .800), 0), ("cobalt", 1.53, (.60, .72, .93), 0)):
        material("bloom_" + k, kind="glass", ior=ior, absorb=tuple(1 + np.log(np.array(keep))), dens=1.0, **(dict(abbe=ab, disp=(ior - 1) / ab / (1 / .4861 ** 2 - 1 / .6563 ** 2)) if ab else {}))
    for k in (30, 40, 50): [material(f"bloom_lip{k}{l}", kind="emit", color=MAT[f"L{k}a"]["color"], strength=v) for l, v in (("a", .028), ("b", .075), ("c", .12))]      # the light that leaves a leaf at its rim: far below the weakest lamp, on a cord 9 cm thick
    calyx(); collar(); tips(); clamp(); bead(); seed(); tiers(); heart(); fountain(); coronet(); wheel(); anchor(); walkway(); as_in_city()
    view("far", [0, -800, -100], [0, 0, -8], 72); view("mid", [150, -330, -60], [0, -20, 0], 34); view("close", [40, -155, 20], [36, -125, 26], 35); view("heart", [22, -62, 92], [0, -4, 38], 30); view("walk", [12, -58.1, 3.0], [-30, -36, 5.5], 20); view("below", [10, -60, -108], [0, 0, 0], 15); view("under", [0, -50, -226], [0, -16, 0], 13); view("fall", [9, -32, -30], [0, -4, -34], 35); view("coronet", [-28, -92, 6], [-24, -78, 9], 20); view("landing", [3, -8, 2.7], [-6, 6, 4.5], 20); view("anchor", [-113, -124, 57.5], [-107, -107, 60.5], 30)
