"""Midday at a small tiled pool: sunlight bent by the water and by coloured glass. No lamps at all. Metres, Z up."""
from citykit import *
X, Y, Z = np.eye(3); HX, Y0, Y1, DEEP = 2.25, -2.5, 3.5, .95      # half width, front, back, depth
def tiles(obj, o, u, v, nu, nv, tint, w=.05, gap=.0032, bev=.0016, h=.0022, seed=1):
    """A field of glazed tiles, each its own small bevelled piece, set a little unevenly. tint(i, j) gives the colours."""
    q = np.random.default_rng(seed); n = nrm(np.cross(u, v)); i, j = [a.ravel() for a in np.meshgrid(np.arange(nu), np.arange(nv), indexing="ij")]; k = len(i); a = w / 2 - gap / 2; b = a - bev
    c = np.asarray(o) + ((i + .5) * w)[:, None] * u + ((j + .5) * w)[:, None] * v + n * (h + q.normal(0, .00025, k))[:, None]; tilt = q.normal(0, .010, (k, 2)); col = np.c_[tint(i, j) * np.exp(q.normal(0, .10, (k, 1))), q.uniform(.7, 1.3, k)].astype(np.float32)
    def face(x, y, z, d):      # the same four corners on every tile, facing d
        x, y, z = [np.asarray(e, float) for e in (x, y, z)]; h_ = z[None] + tilt[:, :1] * x + tilt[:, 1:] * y; p = c[:, None] + x[None, :, None] * u + y[None, :, None] * v + h_[..., None] * n
        nn = nrm(d[0] * u + d[1] * v + d[2] * n - (tilt[:, :1] * u + tilt[:, 1:] * v) * d[2]); f = np.arange(k)[:, None] * 4; add(obj, "tile", p.reshape(-1, 3), np.repeat(nn, 4, 0), np.zeros((k * 4, 2)), np.concatenate([f + [0, 1, 2], f + [0, 2, 3]]), np.repeat(col, 4, 0))
    face([-b, b, b, -b], [-b, -b, b, b], [0] * 4, (0, 0, 1))
    for x, y in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        s, f = np.array([-b, b, a, -a]), np.array([b, b, a, a]); face(f * x - s * y, f * y + s * x, [0, 0, -bev, -bev], (x, y, 1)); s = np.array([-a, a, a, -a]); face(a * x - s * y, a * y + s * x, [-bev, -bev, -h * 2.2, -h * 2.2], (x, y, .02))
def stones(obj, x0, x1, y0, y1, top, h, w, l, bev=.006, seed=3, mat="limestone"):
    """Rows of stones with open joints, each a little higher or lower than the next."""
    q = np.random.default_rng(seed); y = y0
    while y < y1 - 1e-6:
        d = min(w, y1 - y); x = x0 - (q.uniform(0, l) if x1 - x0 > l * 1.5 else 0)
        while x < x1 - 1e-6:
            e = l * q.uniform(.75, 1.2); a, b = max(x, x0), min(x + e, x1); g = q.uniform(.84, 1.1); x += e
            if b - a > .03: box(obj, mat, [(a + b) / 2, y + d / 2, top - h / 2 + q.normal(0, .0015)], [(b - a) / 2 - .003, d / 2 - .003, h / 2], bevel=bev, C=np.array([g, g * q.uniform(.97, 1.01), g * q.uniform(.92, 1.0), 1], np.float32))
        y += d
def pattern(i, j, nu, nv, seed=1):
    """The floor: mixed blues, two pale lines and a gold braid around the edge, a star in the middle."""
    deep = np.array([[.022, .20, .31], [.035, .29, .39], [.07, .40, .46], [.014, .12, .25], [.14, .50, .52]]); pale, gold = np.array([.52, .72, .70]), np.array([.60, .42, .09]); c = deep[np.random.default_rng(seed).choice(5, len(i), p=[.28, .30, .22, .10, .10])]
    a, b = np.minimum(i, nu - 1 - i), np.minimum(j, nv - 1 - j); e, s = np.minimum(a, b), np.where(a < b, j, i); g = (e > 5) & (e < 11); c[(e == 5) | (e == 11)] = pale; c[g & ((s + e) % 6 < 3)] = pale * .95; c[g & ((s - e) % 12 == 0)] = gold
    x, y = i - (nu - 1) / 2, j - (nv - 1) / 2; r = np.hypot(x, y); k = r + 5 * np.abs(np.sin(4 * np.arctan2(y, x))); c[(r < 30) & (k % 10 < 2.2)] = pale; c[(r < 30) & (k % 10 > 8.6)] = gold; return c
def water():
    """One closed body of water: a rippled top from 46 long waves and one ring of small ones, its sides just behind the tiles."""
    e = .012; q = np.random.default_rng(8); ax, ay = np.linspace(-HX - e, HX + e, 640), np.linspace(Y0 - e, Y1 + e, 860); x, y = np.meshgrid(ax, ay, indexing="ij"); z, zx, zy = np.zeros((3, *x.shape))
    for _ in range(46): k = TAU / (.13 * 9 ** q.random()); a = q.normal(.9, .75); s = .118 / np.sqrt(23) * q.uniform(.5, 1.4); f = k * (np.cos(a) * x + np.sin(a) * y) + q.uniform(0, TAU); z += s / k * np.sin(f); zx += s * np.cos(a) * np.cos(f); zy += s * np.sin(a) * np.cos(f)
    r = np.hypot(x, y - 1); a = .0045 * np.exp(-r / 1.3); z += a * np.sin(40 * r) - .05; zx += a * 40 * np.cos(40 * r) * x / np.maximum(r, .05); zy += a * 40 * np.cos(40 * r) * (y - 1) / np.maximum(r, .05)
    grid("pool.water", "pool_water", np.stack([x, y, z], -1), np.stack([x, y], -1), N=nrm(np.stack([-zx, -zy, np.ones_like(z)], -1))); b = -DEEP - e
    for px, py, pz, n in ((ax, 0 * ax + ay[0], z[:, 0], -Y), (ax, 0 * ax + ay[-1], z[:, -1], Y), (0 * ay + ax[0], ay, z[0], -X), (0 * ay + ax[-1], ay, z[-1], X)): P = np.stack([np.c_[px, py, pz], np.c_[px, py, 0 * pz + b]]); grid("pool.water", "pool_water", P, np.zeros((*P.shape[:2], 2)), N=np.broadcast_to(n, P.shape))
    add("pool.water", "pool_water", [[ax[0], ay[0], b], [ax[-1], ay[0], b], [ax[-1], ay[-1], b], [ax[0], ay[-1], b]], [-Z] * 4, np.zeros((4, 2)), [[0, 1, 2], [0, 2, 3]])
def build():
    el, az = np.radians(54), np.radians(-141); d = [-np.cos(el) * np.cos(az), -np.cos(el) * np.sin(az), -np.sin(el)]; SUN.update(dir=d, irr=[13.5, 12.2, 10.2], angle=1.0); LOOK.update(ev=-1.0, white=[1, 1, 1])
    SKY.update(horizon=[.80, .98, 1.22], zenith=[.18, .40, .98], ground=[.25, .22, .18], glow=[-v for v in d], glow_k=1.6, glow_p=8.0); HAZE.update(density=0.0, lo=[-7.05, -7.05, -1.05], hi=[7.05, 7.15, 3.6])
    view("hero", [-1.30, -3.95, 1.62], [.12, 1.10, -.12], 26); view("glass", [-3.75, -1.45, .95], [-2.2, .25, .05], 40)
    material("tile", kind="diel", color=(1, 1, 1), rough=.10, ior=1.52); material("grout", kind="diel", color=(.25, .35, .36), rough=.9, ior=1.4); material("limestone", kind="diel", color=(.50, .45, .37), rough=.85, ior=1.45); material("paving", kind="diel", color=(.40, .36, .30), rough=.8, ior=1.45)
    material("hedge", kind="diel", color=(.035, .06, .02), rough=.8, ior=1.4); material("pool_water", kind="glass", ior=1.333, absorb=(1, 1, 1), dens=0.0)
    for n, c, k in (("teal", (.10, .74, .68), 5.0), ("amber", (.95, .52, .06), 7.0), ("cobalt", (.05, .22, .88), 9.0), ("ruby", (.80, .04, .06), 7.0)): material("float_" + n, kind="glass", ior=1.52, absorb=c, dens=k)
    # the basin: tiles on floor and walls, grout behind them
    deep, pale = np.array([[.022, .20, .31], [.035, .29, .39], [.07, .40, .46], [.014, .12, .25], [.14, .50, .52]]), np.array([.52, .72, .70]); wall = lambda i, j: np.where((j >= 14)[:, None], np.where((((i // 2) + j) % 4 < 2)[:, None], pale, deep[0]), deep[np.random.default_rng(int(j.sum()) % 97).choice(5, len(i), p=[.3, .3, .25, .1, .05])])
    tiles("pool.basin", [-HX, Y0, -DEEP], X, Y, 90, 120, lambda i, j: pattern(i, j, 90, 120))
    for k, (o, u, n) in enumerate((([-HX, Y1], X, 90), ([HX, Y0], -X, 90), ([HX, Y1], -Y, 120), ([-HX, Y0], Y, 120))): tiles("pool.basin", [*o, -DEEP], u, Z, n, 20, wall, seed=k + 1)
    t = .055; quad("pool.basin", "grout", [-HX, Y0, -DEEP], [HX, Y0, -DEEP], [HX, Y1, -DEEP], [-HX, Y1, -DEEP])
    for a, b in (((HX, Y1), (-HX, Y1)), ((-HX, Y0), (HX, Y0)), ((HX, Y0), (HX, Y1)), ((-HX, Y1), (-HX, Y0))): quad("pool.basin", "grout", [*a, -DEEP], [*b, -DEEP], [*b, t], [*a, t])
    water()
    # stone rim, terrace and walls
    c, o = .42, .035
    for y0, y1, s in ((Y0 - c, Y0 + o, 3), (Y1 - o, Y1 + c, 4)): stones("pool.rim", -HX - c, HX + c, y0, y1, .115, .10, c + o, 1.05, .012, s)
    q = np.random.default_rng(5)
    for s in (-1, 1):
        for y in np.linspace(Y0 + o, Y1 - o, 7)[:-1]: l = (Y1 - Y0 - 2 * o) / 6; g = q.uniform(.86, 1.08); box("pool.rim", "limestone", [s * (HX + (c - o) / 2), y + l / 2, .065 + q.normal(0, .001)], [(c + o) / 2, l / 2 - .003, .05], bevel=.012, C=np.array([g, g, g * .97, 1], np.float32))
    for k, a in enumerate(((-7, 7, Y1 + c, 6.4), (-7, 7, -7, Y0 - c), (-7, -HX - c, Y0 - c, Y1 + c), (HX + c, 7, Y0 - c, Y1 + c))): stones("pool.terrace", *a, .08, .08, .62, .95, .005, 20 + k, "paving")
    z = .08
    for k, h in enumerate([.38, .30, .34, .27] * 2 + [.38, .30]):
        stones("pool.wall", -7, 7, 6.4 + .012 * (k % 2), 7.0, z + h, h, .6, .8, .010, 60 + k); z += h
        for y in np.arange(-6.6 + .4 * (k % 2), 6.3, .8): g = q.uniform(.84, 1.08); box("pool.wall", "limestone", [5.6 + .012 * (k % 2), y, z - h / 2], [.3, .3965, h / 2 - .003], bevel=.010, C=np.array([g, g, g * .96, 1], np.float32))
    stones("pool.wall", -7, 7, 6.28, 7.1, z + .14, .14, .82, 1.3, .02, 90); box("pool.wall", "limestone", [5.58, -.4, z + .07], [.42, 6.7, .07], bevel=.02)
    # two urns, a glass ball on a pillar in the water, a hand rail, five coloured glass floats
    leaf = lambda c0, n, R: (lambda d, s: (np.asarray(c0) + d * q.uniform(.25, 1, (n, 1)) ** .4 * R, d, s))(nrm(q.normal(size=(n, 3)) * [1, 1, .8] + [0, 0, .35]), q.uniform(.022, .042, (n, 1)))
    for y in (-.6, 3.0):
        lathe("pool.urn", "limestone", [(0, .08), (.20, .08), (.20, .13), (.17, .15), (.09, .19), (.075, .24), (.10, .28), (.22, .36), (.31, .50), (.33, .62), (.31, .72), (.33, .75), (.36, .77), (.36, .80), (.31, .80), (.29, .77), (.28, .66), (0, .64)], 96, xf=T(4.55, y, 0)); n = 1400; p, d, s = leaf([4.55, y, .98], n, [.36, .36, .42])
        u = nrm(np.cross(d + q.normal(size=(n, 3)) * .5, q.normal(size=(n, 3)))); v = nrm(np.cross(d + q.normal(size=(n, 3)) * .4, u)); g = q.uniform(.6, 1.5, n); add("pool.urn", "hedge", np.stack([p - u * s, p + v * s * .45, p + u * s, p - v * s * .45], 1).reshape(-1, 3), np.repeat(nrm(np.cross(u, v)), 4, 0), np.zeros((n * 4, 2)), (np.arange(n)[:, None, None] * 4 + np.array([[0, 1, 2], [0, 2, 3]])).reshape(-1, 3), np.repeat(np.c_[g * .9, g, g * .7, 0 * g + 1], 4, 0))
    lathe("pool.pillar", "limestone", [(0, -DEEP), (.62, -DEEP), (.62, -.66), (.60, -.64), (.46, -.62), (.44, -.56), (.42, -.2), (.44, -.14), (.50, -.10), (.52, .02), (.50, .07), (.44, .09), (0, .09)], 128, xf=T(0, 1, 0)); lathe("pool.pillar", "brass", [(.25, .0905), (.30, .0905), (.30, .13), (.265, .15), (.235, .15), (.235, .0905)], 128, xf=T(0, 1, 0)); sphere("pool.ball", "g_clear", .46, 256, 128, T(0, 1, .5445))
    a = np.linspace(0, 1, 60); p = np.concatenate([np.c_[np.linspace(-.55, 0, 30), np.linspace(-.92, .72, 30)][:-1], np.c_[.495 * a, .72 + .16 * np.sin(np.pi * a)], np.c_[np.full(20, .495), np.linspace(.70, .10, 20)]])
    for s in (-1, 1): tube("pool.rail", "chrome", np.c_[HX + .02 + p[:, 0], np.full(len(p), -.75 + .30 * s), p[:, 1]], .019, 24)
    for n, r, x, y in (("amber", .115, -HX - .15, -.65), ("teal", .15, -HX - .20, -.34), ("cobalt", .085, -HX - .06, -.42), ("ruby", .10, -HX - .20, .62), ("teal", .07, HX + .16, .35)): sphere("pool.floats", "float_" + n, r, 128, 64, T(x, y, .1155 + r))
    for o in ("basin", "water", "rim", "terrace", "wall", "urn", "pillar", "ball", "rail", "floats"): put("pool", "pool." + o)
