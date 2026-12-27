"""Night on a lake: a glass flower 320 m wide hangs over still water, a bow with a waterfall of glass stands in it, houses all around. Metres, Z up, the water lies at 0.
Everything is modelled in Python (scenes/parts/). The parts come from a much larger night city; this is a small piece of it that packs in a minute or two."""
from citykit import *
from kit import _tri
from shapely.geometry import Polygon
HOT = 6.6      # the flower's lamps burn this much hotter than modelled
def around(shore, off, step):
    """Points along the shore, `off` metres inland and `step` metres apart, each with the heading that faces the water."""
    l = shore.buffer(off).exterior; n = int(l.length / step); d = (np.arange(n) + .5) * l.length / n; p, q = [np.array([l.interpolate((v + e) % l.length).coords[0] for v in d]) for e in (-1, 1)]; t = (q - p) / np.linalg.norm(q - p, axis=1, keepdims=True); c = (p + q) / 2
    out = np.stack([t[:, 1], -t[:, 0]], 1); out *= np.sign((out * (c - [0, 700])).sum(1, keepdims=True)); return c, np.degrees(np.arctan2(out[:, 0], -out[:, 1]))      # a house's front looks to -Y
def hills(r):
    """Snowy hills 5 to 13 km away against the last light, with villages at their feet."""
    a = np.linspace(0, TAU, 1441); d = np.linspace(4600, 13000, 220); waves = [(k, m, r.uniform(0, TAU), r.uniform(.6, 1) / np.hypot(k, m) ** .85) for k in (3, 5, 8, 13, 21, 34, 55, 89, 144) for m in (-.8 * k, .3 * k, 1.1 * k)]; w = lambda a, d: sum(s * np.sin(k * a + p + m * d / 7000) for k, m, p, s in waves)
    high = lambda a, d: 2.5 + np.clip((d - 4600) / 6500, 0, 1) ** 1.6 * np.clip(620 + 620 * w(a, d), 40, None); A, R = np.meshgrid(a, d, indexing="ij"); spot = lambda a, d: np.stack([d * np.sin(a), 700 + d * np.cos(a), high(a, d)], -1)
    grid("lake.hills", "hill", spot(A, R), np.stack([A * 9000, R], -1)); put("lake", "lake.hills")
    c = r.uniform(0, TAU, 150), r.uniform(3600, 7600, 150); n = r.integers(12, 90, 150); v = np.repeat(np.arange(150), n); s = r.normal(0, 1, (2, len(v))) * 170; q = spot(c[0][v] + s[0] / c[1][v], c[1][v] + s[1] * 1.6)
    sphere("lake.window", "L27i", .45, 8, 4); put("lake", "lake.window", place(q + [0, 0, 5]), mood(r.uniform(.25, 1.1, len(q)), 1 + r.uniform(-1, 1, len(q))[:, None] * [.1, 0, -.2]))
def build():
    material("hill", kind="diel", color=(.50, .53, .58), rough=.95, ior=1.35); material("street", kind="diel", color=(.075, .072, .068), rough=.6, ior=1.45)
    HAZE.update(top=900.0); SKY.update(horizon=[.004, .0065, .014], zenith=[.0008, .0014, .0034], ground=[.002, .002, .0025], glow=[.35, .9, .12], glow_k=1.0, glow_p=5.0)      # the last blue of the evening
    V = dict(hero=([400, 180, 9], [100, 922, 105], 24), close=([-90, 400, 12], [20, 760, 150], 20), petals=([0, 560, 330], [0, 1100, 262], 28), falls=([-40, 830, 34], [330, 1330, 140], 30), shore=([560, 180, 60], [-60, 760, 130], 24))
    for n, v in V.items(): view(n, *v)
    r = np.random.default_rng(5); [asset(n) for n in ("trees", "waves", "bloom", "falls", "tower_a", "tower_d", "tower_g", "tower_h", "block_a", "block_c")]; W = SEEN["waves"]; shore = W.basin(off=1.0)
    # the water: as fine as the nearest camera can see
    W.lay("lake.water", shore, [(*p, *q, l, 1.5) for p, q, l in V.values()], lee=[(330, 1330, 70)], weather=dict(still=[(0, 700, 215)]), stand=()); put("lake", "lake.water"); W.drift("lake.lanterns", "lake.water"); put("lake", "lake.lanterns")
    # the flower and the falls
    for o, m in [k for k in geo.PARTS if k[0].startswith("bloom.") and MAT[k[1]]["kind"] == "emit"]: material(m + "_hot", **dict(MAT[m], strength=MAT[m]["strength"] * HOT)); geo.PARTS[(o, m + "_hot")] = geo.PARTS.pop((o, m))
    put("lake", "bloom", place([0, 700, 230]), mood(3.4, (1, .99, 1.04))); put("lake", "falls", place([330, 1330, 0], -14), mood(.45))
    # the land: a quay wall, asphalt, and hills all around that close the view (without them one looks over the edge of the ground into nothing)
    q = np.asarray(shore.exterior.coords)[:, :2]; q = q if Polygon(q).exterior.is_ccw else q[::-1]; n = len(q); a, b = q[:-1], q[1:]; e = nrm(b - a); out = np.stack([e[:, 1], -e[:, 0]], 1); z = lambda p, h: np.c_[p, np.full(len(p), h)]
    for i in range(n - 1): quad("lake.quay", "conc_dark", [*b[i], -2], [*a[i], -2], [*a[i], 3], [*b[i], 3])
    ring = Polygon(shore.buffer(9000, 8).exterior, [shore.exterior.coords]); P, tri = _tri(ring); add("lake.land", "street", z(P, 3.0), np.tile([0, 0, 1.], (len(P), 1)), P, tri); put("lake", "lake.quay"); put("lake", "lake.land")
    # the houses: blocks along the water, towers behind them, taller towards the back
    def row(kinds, off, step, gain, lit, skip=0.0, jitter=0.0):
        c, yaw = around(shore, off, step); keep = (r.random(len(c)) >= skip) & (np.hypot(c[:, 0] - 330, c[:, 1] - 1330) > 150) & (np.hypot(c[:, 0], c[:, 1] + 60) > 90); c, yaw = c[keep] + r.uniform(-jitter, jitter, (keep.sum(), 2)), yaw[keep]; k = r.integers(len(kinds), size=len(c))
        for j, name in enumerate(kinds):
            m = k == j
            if m.any(): warm = r.uniform(-1, 1, m.sum())[:, None]; put("lake", name, place(np.c_[c[m], np.full(m.sum(), 3.0)], yaw[m]), mood(gain * r.uniform(.7, 1.3, m.sum()), 1 + warm * [.12, 0, -.16], r.uniform(*lit, m.sum())))
    row([f"block_{b}.v{i}" for b in "ac" for i in range(3)], 62, 96, 1.0, (.3, .6)); row([f"tower_h.v{i}" for i in range(3)] + [f"tower_d.v{i}" for i in range(3)], 160, 100, .8, (.3, .55), .1, 6)
    for off, skip in ((260, .15), (380, .2), (520, .25), (700, .3), (920, .35), (1200, .4), (1600, .45), (2100, .5)): row([f"tower_{t}.v{i}" for t in "adg" for i in range(3)], off, 100, .8, (.25, .5), skip, 14)
    sphere("lake.post", "L27h", .16, 12, 6, xf=T(0, 0, 7.2)); tube("lake.post", "steel_dark", [[0, 0, 3], [0, 0, 7.0]], .05, 6); put("lake", "lake.post", place(np.c_[around(shore, 4, 13)[0], np.zeros(len(around(shore, 4, 13)[0]))]))      # lamps along the quay
    for off in (30, 111, 210, 320, 450, 610, 810, 1060, 1400, 1850): c = around(shore, off, 24)[0]; put("lake", "lake.post", place(np.c_[c, np.zeros(len(c))]), mood(3.0))      # and along the streets between the houses
    hills(r)

