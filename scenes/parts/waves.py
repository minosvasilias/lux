"""The skin of the lake: one continuous sheet of small waves, so that every lamp on the far shore draws a long trembling streak.

THE IDEA  Water at night is a record of the air above it. A breath of wind roughens a lane of the lake and the lamps run down it in long broken bars; beside it the water lies like oil and only bends them; under the Bloom it holds its breath and
shows the flower whole. All of this is one function of the place, sea(x, y): nowhere does one kind of water end and another begin, and nothing in it repeats.
  still    mean slope about .1 degrees round (0, 700); it turns into calm water over 130 m, with tongues along the lanes; three thin cat's paws cross it, so that no two towers change at the same height
  calm     .3 to .8 degrees: a long slow swell of 7 to 20 m that bends the towers, on it slicks as smooth as glass and fields of ripples, which reach into each other with fingers 20 to 45 m long, along the wind; a little more before the lamps of the quay
  wind     up to 4 degrees in six lanes 66 to 110 m wide and 330 to 900 m long, and in three small paws on the near water (PAWS): chop of 1.2 to 5 m. A lane has no edge: over about 50 m on either side the wind falls first in single fingers 20 to 40 m long, then in more and more of them, so that nothing long and level crosses a low view. It falls in puffs 8 to 34 m deep with smooth water between them. Where the air is still there is no chop at all
What stands in the water is answered by it: rings and a lee round every pier and isle, along the quay the waves that come back from the wall, flat water under the wakes of the boats. Before the lowest cameras single drops have just fallen from the cables.

CONTRACT  Everything lies round z = 0. Crests stay within +-4 cm (calm), +-10 cm (wind), +-5 mm (still).
  lay(assembly, shore, cams, ...)   lays a lake: any outline, any cameras, whatever stands in it. Water that no camera looks at closely is smooth.
  drift(assembly, lake)             paper lanterns with candles that float on it, clear of everything that stands in the water.
HOW       The mesh is a tree of squares: each is as fine as the nearest camera can see (waves shorter than about 5 pixels of a 4K picture are left out), and neighbours share their border points, so there is no crack and no step.
What the mesh leaves out is carried, corner by corner, by the roughness, but only up to a limit (CAP, CAPW): above it, windows in the water turn into grey slabs. So the water sends a little less light astray than it would, and stays water.
MATERIAL  "sea" of the palette if its roughness allows it (.14 or more), else "waves_sea": the same water with a base roughness of .17, from which each corner takes its share."""
from citykit import *
import functools
A = "waves."; ROUGH = .17; DEG = np.pi / 180
WIND = 112.0      # where the waves run to, degrees from +X; crests stand across it
FLOOR = .0030      # alpha of the finest ripples in the squares of the contract, which know no camera
CAP = .0022      # what calm water may lose to the roughness at most: .13 degrees. The rest is left out, so that water which no camera asked for is smooth and oily, and never frosted glass
CAPW = .013      # the same in the wind: .75 degrees, and less where the wind is weak. More would turn a lane seen from the terrace into smoke, and a tower in it into a grey slab; so the waves of the mesh break the lights, and the roughness only softens them
FINE = .0018     # shortest wave a camera asks for, per metre of distance (5 pixels in 4K with a 25 mm lens; more where it looks along the water)
SHORT, LONG = .05, 6.2      # the shortest wave anywhere, and the coarsest the mesh ever gets (3 in the wind)
# rms slope in degrees of each octave of waves, by its middle wavelength in metres
SWELL = ((12.0, .42),)
CALM = ((4.8, .16), (2.4, .26), (1.2, .30), (.6, .24), (.3, .12), (.15, .09), (.075, .06))
CHOP = ((4.8, .85), (2.4, 1.70), (1.2, 1.90), (.6, 1.60), (.3, .95), (.15, .70), (.075, .50))
SPREAD = dict(swell=(3, .35), calm=(1.6, .15), chop=(5, .0), gust=(0, 0))      # how narrow the directions are, share that comes back from the shores at an angle
def sstep(t): t = np.clip(t, 0, 1); return t * t * (3 - 2 * t)
def sea_mat():
    base = MAT["sea"]
    if .14 <= base["rough"] <= .30: return "sea", base["rough"]
    if "waves_sea" not in MAT: material("waves_sea", **dict(base, rough=ROUGH))
    return "waves_sea", ROUGH
# ---------------------------------------------------------------- random seas: square tiles of one octave each, looked up at any place
G = 640
def spectrum(kind, lam, k, th):
    """Strength of the slopes over wave number and direction. An octave is a soft window two octaves wide; neighbours add up to an even sea."""
    n, back = SPREAD[kind]; x = np.log2(np.where(k > 0, TAU / np.maximum(k, 1e-9), 1e9) / lam); band = np.where(np.abs(x) < 1, np.cos(np.pi / 2 * np.clip(x, -1, 1)) ** 2, 0)
    if n and lam < 1: n = max(n * lam ** .7, 1.0)      # the short ones run in all directions
    return band * ((1 - back) * np.abs(np.cos(th)) ** n + back * np.abs(np.cos(th - 1.15)) ** 8 + .02) / np.maximum(k, 1e-9) ** 2
@functools.lru_cache(None)
def tile(kind, lam, layer, L=None, n=G):
    """(n * n, 3): height and both slopes of a random sea, mean square slope 1, that repeats after L metres; its own axes are turned a little against the wind. Two layers with other turns laid over each other never repeat."""
    L = L or lam * n / 14; turn = 0.0 if layer < 0 else (.33, -.47)[layer]; kx, ky = np.meshgrid(np.fft.fftfreq(n, L / n / TAU), np.fft.rfftfreq(n, L / n / TAU), indexing="ij"); k = np.hypot(kx, ky); p = np.sqrt(sum(spectrum(kind, l, k, np.arctan2(ky, kx) + turn) * w ** 2 for l, w in (lam if isinstance(lam, tuple) else ((lam, 1.0),))))
    g = np.random.default_rng([sum(map(ord, kind)), int(1000 * (lam if np.isscalar(lam) else 1)), layer + 2]).normal(size=(2,) + k.shape); h = p * (g[0] + 1j * g[1]); q = [np.fft.irfft2(h * m, (n, n)) for m in (1, 1j * kx, 1j * ky)]; s = np.sqrt((q[1] ** 2 + q[2] ** 2).mean()) if kind != "gust" else q[0].std(); return np.stack([v.ravel() / s for v in q], 1).astype(np.float32)
@functools.lru_cache(None)
def gusts(): return tile("gust", 16.0, 0)[:, :1].copy()
def fetch(t, L, u, v, n=G):
    x, y = u / L * n, v / L * n; i, j = np.floor(x), np.floor(y); f, g = (x - i).astype(np.float32)[:, None], (y - j).astype(np.float32)[:, None]; i, j = i.astype(np.int32) % n, j.astype(np.int32) % n; i1, j1 = (i + 1) % n * n, (j + 1) % n; i = i * n; q = lambda k: t.take(k, 0)
    a, b = q(i + j), q(i + j1); a += (q(i1 + j) - a) * f; b += (q(i1 + j1) - b) * f; b -= a; b *= g; a += b; return a
def random_sea(kind, lam, u, v, shift=0.0):
    """Height and slopes (n, 3) at places in the wind's own frame."""
    o = 0; L = lam * G / 14
    for i, a in enumerate((.33, -.47)): c, s = np.cos(a), np.sin(a); q = fetch(tile(kind, lam, i), L, c * u + s * v + 31.7 * i + shift, c * v - s * u); o = o + np.stack([q[:, 0], c * q[:, 1] - s * q[:, 2], s * q[:, 1] + c * q[:, 2]], 1)
    return o * np.float32(np.sqrt(.5))
def surface(u, v, need, amp, sea_=random_sea):
    """The water at places u (along the wind), v. need: shortest wave the mesh carries there. amp: how strong swell, calm ripples and wind chop are (n, 3). Returns height and slopes (n, 3) and the mean square slope that is left to the roughness."""
    out, lost = np.zeros((len(u), 3), np.float32), dict.fromkeys(("swell", "chop", "calm"), 0.0); ride = np.zeros(len(u), np.float32); gust = fetch(gusts(), 16.0 * G / 14, u * .8, v * 1.3)[:, 0]
    for kind, octaves, a in (("swell", SWELL, amp[:, 0]), ("chop", CHOP, amp[:, 2]), ("calm", CALM, amp[:, 1])):
        for lam, deg in octaves:
            w = 1 - sstep((need / lam - .55) / .6); s = {"swell": 0.0, "chop": .30 + .1 * np.log2(2.4 / lam), "calm": .30 + .11 * np.log2(4.8 / lam)}[kind]; e = np.exp(s * gust * (1 if kind == "chop" else -1) - s * s)      # mean square 1, so gusts move the slopes about but don't add any
            if kind == "chop": e = np.power(np.maximum(a, 0), 1.0 if lam > .4 else 1.5) * e      # at the edge of a lane come the waves of 1 to 2 m, which the mesh carries, and the finest last: they would only blur
            else: e = a * e
            m = {.6: .25, .3: .5, .15: .8, .075: .9}.get(lam, 0) * (kind == "chop" or lam < .5); e = e * np.exp(m * ride - m * m / 2 * (ride != 0)) if m else e; e = (e * deg * DEG).astype(np.float32); lost[kind] = lost[kind] + (1 - w * w) * e * e; i = np.flatnonzero((w > 0) & (e > 2e-5))
            if not len(i): continue
            q = sea_(kind, lam, u[i], v[i]); out[i] += q * (e[i] * w[i])[:, None]
            if kind == "chop" and lam > 1: ride[i] += (.55 * q[:, 0] * TAU / lam * 1.1 - .75 * q[:, 1]) * .8 * sstep(a[i] * 4) * w[i]      # ripples ride on the crests and on their lee side
        if kind == "chop": ride = np.clip(ride, -2.2, 2.2)
    soft = lambda q, c: q * c * c / (c * c + q); return out, (soft(lost["chop"], CAPW) * np.clip(1.5 * amp[:, 2], .05, 1) ** 3 + soft(lost["swell"] + lost["calm"], CAP)).astype(np.float32)
# ---------------------------------------------------------------- the air over the Basin
LANES = ((-278, 446, 162, 330, 78, 22, .5), (158, 338, 152, 330, 78, 22, .5), (40, 1318, 157, 900, 110, -70, 1.2), (545, 690, 116, 520, 72, 30, 1.2), (-470, 905, 171, 460, 85, 30, 1.1), (305, 462, 170, 500, 66, -14, 1.3),      # centre x, y, heading, length, width, how far it bends, strength
         (-20, 812, 161, 360, 20, 18, .20), (70, 655, 167, 280, 14, -12, .16), (-75, 575, 155, 260, 24, 14, .22))      # three cat's paws in the still water, so that no two towers change at the same height
PAWS = ((-128, 232, 130, 110, 16, 8, .40), (176, 226, 205, 140, 22, -10, .5), (-228, 318, 140, 130, 19, 8, .45))      # small ones on the near water, left and right of the Bloom's image: nothing long and level lies across the low views
def noise(x, y, lx, ly, seed):
    """Smooth random numbers (mean 0, spread 1) that change over about lx along x and ly along y."""
    return fetch(gusts(), G, 7.0 * x / lx + 71.3 * seed, 7.0 * y / ly + 133.7 * seed)[:, 0]
def turned(x, y, deg): c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg)); return x * c + y * s, y * c - x * s
def air(x, y, still=((0, 700, 215),), glass=((0, 146, 62, 40),), lanes=LANES + PAWS, seed=6, base=1.0):
    """What the air makes of the water at places of the city: strength of swell, ripples and chop (n, 3). still: (x, y, radius) of still water; glass: (x, y, half length, half width) of slicks one can count on; lanes: see LANES; base: how rippled the rest is."""
    l, m = turned(x, y, 162); a, b = turned(x, y, WIND); k, w = np.ones(len(x)), np.zeros(len(x)); puffs = .05 + 1.12 * sstep(.62 + .75 * noise(a, b, 8, 17, seed + 9) + .60 * noise(a, b, 34, 30, seed + 10))      # the wind falls on a lane in puffs, wide and short, with smooth water between them: they tear a column of light into bars
    torn = .80 * noise(a, b, 34, 9, seed + 3) + .60 * noise(a, b, 21, 15, seed + 12)      # fingers of wind, 20 to 40 m long and 6 to 15 m wide
    reach = .5 + .42 * noise(l, m, 120, 60, seed + 1); claw = .80 * noise(a, b, 46, 8, seed + 3) + .60 * noise(a, b, 24, 5.5, seed + 12); slick = sstep((reach + .42 * claw - .5) / .95 + .5)      # slicks as smooth as glass and fields of ripples, their borders drawn out along the wind
    for X, Y, p, q in glass: u, v = turned(x - X, y - Y, 166); slick *= sstep((np.hypot(u / p, v / q) - .85 - .16 * noise(l, m, 26, 9, seed + 4)) / .5)
    for X, Y, r in still: d = np.hypot(x - X, y - Y) - r - .22 * r * noise(l, m, 88, 30, seed + 5); k = np.minimum(k, (d + 34 * claw * sstep(d / 50)) / 130)
    k = sstep(k)
    paw = np.zeros(len(x))
    for i, (X, Y, h, L, W, bend, q) in enumerate(lanes):
        u, v = turned(x - X, y - Y, h); t = 2 * u / L; v = v - bend * (t * t - .33) - .30 * W * noise(u, u * 0, 130, 1, seed + 20 + i); e = min(1.0, W / 60); W_ = W / 2 * np.sqrt(np.clip(1.15 - np.abs(t) ** 3, .02, None))
        g = sstep((W_ - v) / (52 * e) + .75) * sstep((W_ + v) / (46 * e) + .75) * sstep((1.12 - np.abs(t)) / .55)      # how sure the wind is of this place: it grows over about 50 m from both sides
        r = torn if W > 30 else .85 * noise(u, v, 1.9 * W, .45 * W, seed + 40 + i) + .5 * noise(u, v, .8 * W, .30 * W, seed + 60 + i) + (2.0 * noise(u + 1.2 * v, v, 20, 60, seed + 80 + i) - .60 if q < .3 else 0); g = sstep((g + .36 * r - .52) / .36 + .5) * sstep(g / .14) * (.40 + .60 * g)      # there it falls first in single fingers, then everywhere: a lane has no edge, only fewer and fewer of them
        if q < .3: paw = np.maximum(paw, g * q * 9)      # a cat's paw: only ripples of .6 to 2.4 m, in puffs 10 to 30 m long with still water between them, so that it is no line across the hero view
        else: w = np.maximum(w, g * q)
    s = np.exp(np.log(.13) * (1 - k)); swell = np.maximum(s * (.85 + .15 * slick) if base else s * 0, .13); return np.stack([swell, np.maximum(np.maximum(base * s * (.16 + .4 * max(base - 1, 0) + .94 * slick), .10), paw), w * puffs * k], 1)      # still water has no chop at all
# ---------------------------------------------------------------- the mesh: a tree of squares, as fine as the cameras see
ROOT, DEEP = 120.0, 8      # side of the largest squares, how often they may be halved
def wanted(P, cams, fine=FINE):
    """Shortest wave (metres) that somebody could see at each place P (n, 2). cams: (x, y, z) looks all round, (x, y, z, tx, ty, tz, lens) only where it looks; an eighth number > 1 asks for less, a ninth (metres) for a view that matters only that far."""
    o = np.full(len(P), 99.0)
    for c in cams:
        x, y, z = c[:3]; r = np.hypot(P[:, 0] - x, P[:, 1] - y); d = np.maximum(np.hypot(r, z), .3); l = fine * (c[7] if len(c) > 7 else 1) * d * np.maximum(d / z, 1) ** .7
        if len(c) > 8: l = np.maximum(l * (1 + (r / c[8]) ** 2), .11)
        if len(c) > 6:
            f = nrm(np.array(c[3:6], float) - c[:3]); s = nrm(np.cross(f, [0, 0, 1.])); t = np.cross(s, f); D = np.c_[P - [x, y], np.full(len(P), -z)]; a, b, e = D @ f, D @ s, D @ t; h = 18 / c[6]; off = np.maximum(np.abs(np.arctan2(b, a)) - np.arctan(h), np.abs(np.arctan2(e, np.hypot(a, b))) - np.arctan(h * .5625)) - .03; l = l * (1 + 3 * sstep(off / .2) + 14 * sstep(off / .7))
        o = np.minimum(o, l)
    return o
def grain(need, amp):
    """What the mesh has to carry: where the water is smooth there are no short waves to show, and it can do with fewer triangles."""
    t = sstep((.46 * amp[:, 1] + 3 * amp[:, 2]) / .5); w = sstep(amp[:, 2] * 2.5); return np.clip(need * (2.6 - 1.6 * t) * (1 - .35 * w), SHORT, LONG - 3.0 * w)
def zipper(a, b, ta, tb):
    """Triangles between two rows of points with different spacing (numbers a, b, places ta, tb along the row)."""
    ma, mb = (ta[1:] + ta[:-1]) / 2, (tb[1:] + tb[:-1]) / 2; i = np.searchsorted(mb, ma); j = np.searchsorted(ma, mb, side="right"); return np.concatenate([np.stack([a[:-1], a[1:], b[i]], 1), np.stack([b[1:], b[:-1], a[j]], 1)])
def tree(lo, n, need, touches):
    """Squares (i, j, size, cells along, cells across), in steps of ROOT / 2^DEEP from the corner lo. need(P): shortest wave wanted; touches(boxes): is there water in them?"""
    one = 2 ** DEEP; Q = np.stack([v.ravel() for v in np.meshgrid(np.arange(n[0]) * one, np.arange(n[1]) * one, indexing="ij")], 1); s = one; done = []; e = ROOT / one; g = np.stack([v.ravel() for v in np.meshgrid(np.linspace(0, 1, 6), np.linspace(0, 1, 6), indexing="ij")], 1)
    while len(Q):
        Q = Q[touches(lo + Q * e, lo + (Q + s) * e)]; l = need((lo + (Q[:, None] + g[None] * s) * e).reshape(-1, 2)).reshape(len(Q), -1); m = np.sqrt((1 / l ** 2).mean(1)); k = l.min(1) * m; c = 2.1 * s * e * m * (.45 + .55 / k); ok = (c <= 34) & ((c <= 20) | (k > .65)) | (s <= one >> DEEP); nx = np.clip(np.ceil(c[ok]), 5, 90).astype(int); done.append(np.c_[Q[ok], np.full(ok.sum(), s), nx, np.maximum(np.ceil(nx / 1.45), 4).astype(int)]); Q = Q[~ok]; s //= 2; Q = (Q[:, None] + np.array([[0, 0], [1, 0], [0, 1], [1, 1]]) * s).reshape(-1, 2)      # cut up what is too fine for one square, and what is fine in one corner only
    return np.concatenate(done)
def net(L):
    """Points (in steps of the tree) and the triangles of every square. Points on a border belong to all squares that touch it, as many as the finest of them needs: no cracks."""
    lines = defaultdict(list); P, count = [], 0; corner, seg, cuts = {}, {}, {}
    for i, j, s, nx, ny in L.tolist(): lines["h", j].append((i, i + s, nx)); lines["h", j + s].append((i, i + s, nx)); lines["v", i].append((j, j + s, ny)); lines["v", i + s].append((j, j + s, ny))
    def point(o, k, a):
        nonlocal count; c = (a, k) if o == "h" else (k, a)
        if c not in corner: corner[c] = count; P.append(np.array([c], float)); count += 1
        return corner[c]
    for (o, k), E in lines.items():
        E = np.array(E); B = np.unique(E[:, :2]); cuts[o, k] = B; a, b = B[:-1], B[1:]; on = (E[:, None, 0] <= a) & (E[:, None, 1] >= b); m = np.where(on, np.ceil(E[:, None, 2] * (b - a) / (E[:, 1] - E[:, 0])[:, None] - 1e-9), 0).max(0).astype(int)
        for a_, b_, m_ in zip(a.tolist(), b.tolist(), m.tolist()):
            if not m_: continue
            i0, i1 = point(o, k, a_), point(o, k, b_); t = a_ + (b_ - a_) * np.arange(1, m_) / m_; kk = np.full(m_ - 1, float(k)); P.append(np.stack([t, kk] if o == "h" else [kk, t], 1)); seg[o, k, a_] = np.r_[i0, count + np.arange(m_ - 1), i1], np.r_[a_, t, b_]; count += m_ - 1
    T = []
    def side(o, k, a, b): B = cuts[o, k]; q = [seg[o, k, int(c)] for c in B[np.searchsorted(B, a):np.searchsorted(B, b)]]; return np.concatenate([q[0][0][:1]] + [v[0][1:] for v in q]), (np.concatenate([q[0][1][:1]] + [v[1][1:] for v in q]) - a) / (b - a)
    for i, j, s, nx, ny in L.tolist():
        gx, gy = np.arange(1, nx) / nx, np.arange(1, ny) / ny; X, Y = np.meshgrid(i + s * gx, j + s * gy, indexing="ij"); num = count + np.arange((nx - 1) * (ny - 1)).reshape(nx - 1, ny - 1); P.append(np.stack([X.ravel(), Y.ravel()], 1)); t = [count + grid_tris(nx - 1, ny - 1)]; count += num.size
        for o, k, a, inner, g in (("h", j, i, num[:, 0], gx), ("h", j + s, i, num[:, -1], gx), ("v", i, j, num[0], gy), ("v", i + s, j, num[-1], gy)): b, tb = side(o, k, a, a + s); t.append(zipper(b, inner, tb, g))
        T.append(np.concatenate(t))
    return np.concatenate(P), T
def cut(V, T_, d):
    """Keep the part of a mesh where d > 0; V holds everything a corner has, one row each."""
    D = d[T_]; k = (D > 0).sum(1); keep = [T_[k == 3]]; new = [V]; at = len(V)
    for want in (1, 2):
        i = np.flatnonzero(k == want)
        if not len(i): continue
        odd = np.argmax((D[i] > 0) == (want == 1), 1); t = np.stack([T_[i, (odd + e) % 3] for e in range(3)], 1); g = lambda e: V[t[:, 0]] + (V[t[:, e]] - V[t[:, 0]]) * (d[t[:, 0]] / (d[t[:, 0]] - d[t[:, e]]))[:, None]; new += [g(1), g(2)]; p, q = at + np.arange(len(i)), at + len(i) + np.arange(len(i)); at += 2 * len(i)
        keep += [np.stack([t[:, 0], p, q], 1)] if want == 1 else [np.stack([p, t[:, 1], t[:, 2]], 1), np.stack([p, t[:, 2], q], 1)]
    return np.concatenate(new), np.concatenate(keep)
LAID, SHEET = {}, {}      # what stands in each lake, its lanes and its shore, for drift(); the finished water of every lake laid in this run: corners and normals of its triangles (n, 18), for what floats on it
def drops(cams, shore, seed=4):
    """Where a drop has just fallen from the cables, or a fish has risen: (x, y, radius of the ring now, mean slope of its waves in degrees). A few before every camera that is low enough to see them."""
    import shapely; r = np.random.default_rng(seed); o = []
    for c in cams:
        if c[2] > 4 or len(c) < 7: continue
        a = np.arctan2(c[4] - c[1], c[3] - c[0]); d = c[2] * np.array([2.6, 4.4, 7.5, 12.0]) * r.uniform(.85, 1.2, 4) + 1.2; b = a + np.arctan(18 / c[6]) * np.array([.45, -.55, .10, -.25]) * r.uniform(.8, 1.2, 4); R_ = np.clip(d * np.array([.10, .055, .11, .05]) * r.uniform(.8, 1.3, 4), .20, .80); k = (0, 1, 2) if c[2] < 1.6 else (1, 2)      # each costs about ten thousand triangles, so they stay small and few
        o += [(c[0] + d[i] * np.cos(b[i]), c[1] + d[i] * np.sin(b[i]), R_[i], 3.2 * (.35 / max(R_[i], .35)) ** .55) for i in k]
    return [q for q in o if shapely.contains_xy(shore.buffer(-3), q[0], q[1])]
def wave_of(R_): return .085 * np.maximum(R_ / .5, .6) ** .55      # how long the waves of a ring are when it has reached the radius R_: the longer ones run ahead
def lay(asm, shore, cams, piers=(), lee=(), quiet=(), fine=FINE, weather=None, z=0.0, name=None, stand=None, falls=None, shore_wind=.6):
    """Lay a lake into an assembly, in the frame of the assembly. shore: shapely outline of the water; the mesh ends exactly there. cams: see wanted(). piers: (x, y, radius) of round things that stand in the water: rings and a lee; lee: the same without rings;
    quiet: (x, y, radius) where something flat lies on the water (the wake of a boat): there it stays within 4 mm and 5 mm below z. weather: arguments for air(). stand: places where a film would stand (STAND, if the lake is the Basin); falls: rings of single drops, see drops(). Returns the number of triangles."""
    import shapely, time; t0 = time.time(); w_ = dict(weather or {}); own = "lanes" not in w_ or set(LANES[6:]) <= set(w_["lanes"])      # the Basin: its standing places are kept here, and its lanes, unless the city names its own
    if "lanes" not in w_ or any(l[:2] == (70, 232) for l in w_["lanes"]): w_["lanes"] = LANES + PAWS      # (70, 232): the city's plan of the morning of 25 December, whose edge lay across the low view like a carpet's
    cams = [*cams, *((STAND if own else ()) if stand is None else stand)]; falls = drops(cams, shore) if falls is None else falls; F_ = np.reshape(falls, (-1, 4))
    def rings(P):      # the mesh the rings of the drops need, and only there
        l = np.full(len(P), 99.0)
        for X, Y, R0, _ in F_: h = np.abs(np.hypot(P[:, 0] - X, P[:, 1] - Y) - .80 * R0); l = np.where(h < .38 * R0 + .05, np.minimum(l, .9 * wave_of(R0)), l)
        return l
    a = np.radians(WIND); R_ = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]); q = np.asarray(shore.exterior.coords)[:, :2] @ R_; lo = np.floor(q.min(0) / ROOT) * ROOT - 7.3; n = np.ceil((q.max(0) - lo) / ROOT).astype(int); e = ROOT / 2 ** DEEP; shapely.prepare(shore)
    def touches(p, q): return shapely.intersects(shore, shapely.polygons(np.stack([p, np.c_[q[:, 0], p[:, 1]], q, np.c_[p[:, 0], q[:, 1]]], 1) @ R_.T))
    def asked(W, amp): return np.minimum(grain(wanted(W, cams, fine), amp), np.maximum(rings(W), SHORT))
    L = tree(lo, n, lambda P: asked(P @ R_.T, air(*(P @ R_.T).T, **w_)), touches); P, T_ = net(L); P = lo + P * e; W = P @ R_.T; x, y = W.T
    # how far from the shore: exactly beside it, else from a grid of 4 m
    b = shore.bounds; gx, gy = np.arange(b[0] - 130, b[2] + 134, 4.0), np.arange(b[1] - 130, b[3] + 134, 4.0); X, Y = np.meshgrid(gx, gy, indexing="ij"); far = lambda x, y: shapely.distance(shore.exterior, shapely.points(x, y)) * np.where(shapely.contains_xy(shore, x, y), 1, -1); D = far(X.ravel(), Y.ravel()).reshape(X.shape); from scipy.ndimage import map_coordinates; at = lambda F, x, y: map_coordinates(F, [(x - gx[0]) / 4, (y - gy[0]) / 4], order=1, mode="nearest"); d = at(D, x, y); near = np.abs(d) < 6; d[near] = far(x[near], y[near])
    amp = np.zeros((len(P), 3)); wet = d > -3
    for i in np.array_split(np.flatnonzero(wet), max(1, len(P) // 400000)): amp[i] = air(x[i], y[i], **w_)
    need = asked(W, amp); amp[:, 2] *= .25 + .75 * sstep((d - 2) / 26); amp[:, 1] *= 1 + shore_wind * sstep((110 - d) / 80) * sstep((amp[:, 1] - .12) / .3); ring = np.zeros((len(P), 3), np.float32); extra = np.zeros(len(P), np.float32); sink = np.zeros(len(P), np.float32); u, v = P.T
    for i, (X, Y, r) in enumerate([*piers, *lee]):
        U, V = np.array([X, Y]) @ R_; du, dv = u - U, v - V; h = np.hypot(du, dv); k = np.flatnonzero(h < 9 * r + 40); s = du[k] + .6 * r; plume = sstep(1.25 - np.abs(dv[k]) / (r + .10 * np.maximum(s, 0))) * np.where(s > 0, np.exp(-np.maximum(s - r, 0) / (4.5 * r)), 0); amp[k, 2] *= 1 - .8 * np.maximum(plume, sstep((r + 24 - h[k]) / 18)); amp[k, 1] *= 1 - .35 * plume
        if i >= len(piers): continue
        k = k[(h[k] > r - 1) & (h[k] < r + 18)]; q_, th = h[k] - r, np.arctan2(dv[k], du[k])
        for j, (lam, deg) in enumerate(((1.25, .85), (.78, .8), (.46, .65))): K = TAU / lam; w = 1 - sstep((need[k] / lam - .55) / .6); g = deg * DEG * 1.41 * np.exp(-np.maximum(q_, 0) / (6.5 - 1.5 * j)) * sstep((18 - q_) / 5) * (.72 + .28 * np.sin(th * (3 + j) + 1.7 * i + j)) * (1 + .5 * np.cos(th)); f = K * q_ + .9 * np.sin(2 * th + i + j) + .5 * np.sin(5 * th + 2 * i); s = g * w * np.cos(f); ring[k] += np.stack([g * w * np.sin(f) / K, s * du[k] / h[k], s * dv[k] / h[k]], 1); extra[k] += g * g / 2 * (1 - w * w)
    for j, (X, Y, R0, deg) in enumerate(F_):      # the ring of one drop: four or five waves, shorter towards the middle, and smooth water inside
        h = np.hypot(x - X, y - Y); k = np.flatnonzero(h < 1.6 * R0 + .3); q_ = h[k] / R0; lam = wave_of(R0) * np.clip(.45 + .55 * q_, .4, 1.2); K = TAU / lam; g = deg * DEG * 1.41 * np.exp(-((q_ - .86) / .19) ** 2 * np.where(q_ > .86, 3.0, .8)) * (1 + .18 * np.sin(2 * np.arctan2(y[k] - Y, x[k] - X) + j)); f = K * (h[k] - R0); w = 1 - sstep((need[k] / lam - .7) / .8)
        a, b = np.array([X, Y]) @ R_; s = g * w * np.cos(f); hh = np.maximum(h[k], 1e-3); ring[k] += np.stack([g * w * np.sin(f) / K, s * (u[k] - a) / hh, s * (v[k] - b) / hh], 1)
    for X, Y, r in quiet: h = np.hypot(x - X, y - Y); k = np.flatnonzero(h < r + 46); s = 1 - sstep((h[k] - r) / (28 * np.clip(1 + .5 * noise(x[k], y[k], 15, 15, 31), .35, 1.6))); amp[k, 2] *= 1 - s; amp[k, :2] = amp[k, :2] * (1 - s)[:, None] + np.array([.10, .10]) * s[:, None]; sink[k] = np.maximum(sink[k], .005 * s)
    Z = np.zeros((len(P), 3), np.float32); lost = np.zeros(len(P), np.float32); ok = np.flatnonzero(wet)
    for i in np.array_split(ok, max(1, len(ok) // 400000)): Z[i], lost[i] = surface(u[i], v[i], need[i], amp[i])
    k = np.flatnonzero(wet & (d < 20)); g = np.stack([at(f, x[k], y[k]) for f in np.gradient(D, 4.0)], 1); g = nrm(g) @ R_; f = (.62 * np.exp(-np.maximum(d[k], 0) / 9) * sstep((20 - d[k]) / 8)).astype(np.float32); M = P[k] - 2 * d[k][:, None] * g      # the waves that come back from the quay: the same sea, seen in the mirror of the wall
    q, l = surface(M[:, 0], M[:, 1], need[k], amp[k]); s = q[:, 1:] - 2 * (q[:, 1:] * g).sum(1, keepdims=True) * g; Z[k] += np.c_[q[:, 0], s] * f[:, None]; lost[k] += l * f * f
    Z += ring; h = np.abs(Z[:, 0]); k = np.flatnonzero(h > .08); t = np.tanh((h[k] - .08) / .018); Z[k, 0] = np.sign(Z[k, 0]) * (.08 + .018 * t); Z[k, 1:] *= (1 - t * t)[:, None]      # the few highest crests and deepest troughs stay within 10 cm
    part = (amp ** 2) * np.array([[sum(g * g for _, g in o) for o in (SWELL, CALM, CHOP)]]); calm = part.sum(1); al = np.sqrt(.0006 ** 2 + lost + extra * CAP ** 2 / (CAP ** 2 + extra))
    mat, base = sea_mat(); N = nrm(np.c_[-(Z[:, 1:] @ R_.T), np.ones(len(P))]); V = np.c_[W, Z[:, 0] + z - sink, N, np.clip(np.sqrt(al) / base, 0, 2)]; name = name or asm + ".sheet"; by = defaultdict(list); [by[int(i) // 2 ** (DEEP + 1), int(j) // 2 ** (DEEP + 1)].append(t) for (i, j), t in zip(L[:, :2], T_)]; total = 0; skin = []
    for i, t in enumerate(by[k] for k in sorted(by)):
        t = np.concatenate(t); w, t = np.unique(t, return_inverse=True); q, t = cut(V[w], t.reshape(-1, 3), d[w])
        if not len(t): continue
        w, t = np.unique(t, return_inverse=True); q = q[w]; t = t.reshape(-1, 3); a, b, c = (q[t[:, e], :2] for e in range(3)); under = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) < (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0]); t[under] = t[under][:, ::-1]; c = np.r_[np.round((q[:, :2].min(0) + q[:, :2].max(0)) / 2), 0.0]; p = q[:, :3] - c; add(f"{name}{i}", mat, p, nrm(q[:, 3:6]), p[:, :2], t.reshape(-1, 3), np.c_[np.ones((len(p), 3)), q[:, 6]]); put(asm, f"{name}{i}", place(c)); total += t.size // 3; skin.append(np.c_[q[:, :6][t.reshape(-1, 3)].reshape(-1, 18)].astype(np.float32))      # every triangle looks up, also those of the borders and the shore
    SHEET[asm] = np.concatenate(skin); LAID[asm] = [(x, y, r + 2) for x, y, r in (*piers, *lee)] + [(x, y, r + 9) for x, y, r in quiet], w_.get("lanes", LANES), shore, cams; print(f"{asm}: {total:,} triangles in {i + 1} pieces, {len(L)} squares from {L[:, 2].min() * e:.1f} to {L[:, 2].max() * e:.0f} m, {time.time() - t0:.0f} s; slopes of the water in degrees, tenths of the area:", np.round(np.quantile(np.sqrt(calm[wet]), np.linspace(0, 1, 11)), 2)); return total
# ---------------------------------------------------------------- what floats on it
def onto(Q, P):
    """Set places (n, 2) on the water Q (a SHEET): points and normals (n, 3)."""
    from scipy.spatial import cKDTree; P = np.asarray(P, float); j = cKDTree((Q[:, :2] + Q[:, 6:8] + Q[:, 12:14]) / 3).query(P, k=16)[1]; a, b, c = [Q[j, o:o + 2].astype(float) for o in (0, 6, 12)]; f = lambda p, q: p[..., 0] * q[..., 1] - p[..., 1] * q[..., 0]
    e, g, h = b - a, c - a, P[:, None] - a; D = f(e, g); D = np.where(np.abs(D) < 1e-12, 1e-12, D); u, v = f(h, g) / D, f(e, h) / D; k = np.argmax(np.minimum(np.minimum(u, v), 1 - u - v), 1); i = np.arange(len(P)); q, u, v = Q[j[i, k]], np.clip(u[i, k], 0, 1)[:, None], np.clip(v[i, k], 0, 1)[:, None]; X, N = [q[:, o:o + 3] * (1 - u - v) + q[:, 6 + o:9 + o] * u + q[:, 12 + o:15 + o] * v for o in (0, 3)]
    X[:, :2] = P; return X, nrm(N)
# ---------------------------------------------------------------- paper lanterns
STEPS, DIM, UP = 34, .16, 1.085      # how many steps of brightness the paper has, the darkest (in units of 60 cd/m2), and how much brighter each is than the one before
def paper_mat(k):
    from palette import kelvin; m = f"waves_paper{k}"; t = k / (STEPS - 1)
    if m not in MAT: material(m, kind="emit", color=kelvin(1780 + 420 * t ** 1.3), strength=6.0 * DIM * UP ** (k + .5))
    return m
def glowing(n, P, N, B, T_):
    """A sheet that shines with the brightness B of its corners: cut along the lines of equal brightness, so there are fine even steps instead of facets."""
    V = np.c_[P, N, B]; b = B[T_]; lo, hi = np.floor(np.log(np.maximum(b.min(1), DIM) / DIM) / np.log(UP)), np.floor(np.log(np.maximum(b.max(1), DIM) / DIM) / np.log(UP))
    for k in range(STEPS):
        t = T_[(lo <= k) & (hi >= k)]
        if not len(t): continue
        v, i = V, t
        if k: v, i = cut(v, i, v[:, 6] - DIM * UP ** k)
        if k < STEPS - 1 and len(i): v, i = cut(v, i, DIM * UP ** (k + 1) - v[:, 6])
        if not len(i): continue
        w, i = np.unique(i, return_inverse=True); v = v[w]; i = i.reshape(-1, 3); q = np.round(v[:, :3][i] / 5e-5) * 5e-5; i = i[np.linalg.norm(np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]), axis=1) > 2e-9]      # splinters thinner than .05 mm would lie on each other
        if len(i): add(n, paper_mat(k), v[:, :3], nrm(v[:, 3:6]), v[:, :2], i)
def lantern(n, sides, w, h, lean, outside=False, fine=True, seed=0, grass=(), candle=(.004, -.003)):
    """A paper lantern on a cedar board, 5 mm deep in the water, with a candle in it. w: half its width, h: height, lean: how much wider it is at the top; outside: the paper goes round the posts, which show through it as shadows (else it is glued between them); grass: panels on which somebody has brushed a few blades of grass."""
    r = np.random.default_rng([77, seed]); a0 = np.pi / sides; Z0 = .014; k = 1 / np.cos(a0); half = lambda z: w * (1 + lean * (z - Z0) / h); corner = lambda i, z, o=0.0: np.array([np.cos(TAU * i / sides + a0), np.sin(TAU * i / sides + a0), 0]) * ((half(z) + o) * k) + [0, 0, z]; c = np.array([*candle, .088]); drum = sides > 8
    def bright(p, m, i, s, t, z):      # light of the flame on the paper, light that has bounced about inside, the flame itself showing through
        d = p - c; q = np.linalg.norm(d, axis=1); D = np.abs((d * m).sum(1)); e = (w / q) ** 2 * (D / q); off = np.sqrt(np.maximum(q * q - D * D, 0)); b = .15 + .62 * e + .75 * np.exp(-(off / .021) ** 2) + .30 * np.exp(-(off / .045) ** 2)
        fib = lambda lx, ly, o: noise(s * w * np.cos(o) + z * np.sin(o) + 3.1 * i, z * np.cos(o) - s * w * np.sin(o) + 1.7 * seed, lx, ly, 60 + seed); b = b * np.exp(.040 * fib(.030, .0035, .5) + .040 * fib(.026, .0030, -.7) + .045 * fib(.045, .045, 0))      # long fibres, crossing, and cloudy pulp
        wet = Z0 + .017 + .006 * noise(s * w + 5.0 * i, z * 0, .03, 1, 70 + seed); b = b * (1 - .30 * sstep((wet - z) / .004 + .5) + .10 * np.exp(-((z - wet) / .0028) ** 2)) * (1 - .55 * sstep((Z0 + .012 - z) / .012)); b = b * (1 + .06 * np.tanh((s * np.cos(1.1 + i) + (t - .55) * 2 * np.sin(1.1 + i) - .25 * np.sin(2.3 * i + seed)) / .03))      # it has drawn up water; a fold, whose two halves face the flame differently
        if outside and not drum: b = b * (1 - .52 * sstep((np.abs(s) - .925) / .05)) * (1 - .40 * sstep((t - .955) / .025))      # the posts and the upper rail behind it
        if not outside: b = b * (1 - .35 * sstep((np.abs(s) - .90) / .10))
        if i == seed % sides and not drum: b = b * (1 - .36 * (s > .80 - .02 * outside))      # where the sheet is glued it lies double
        return b * (1 + .07 * np.sin(2.1 * i + 1.3 * seed))
    nu, nv = ((26 if sides == 4 else 18, 30 if sides == 4 else 24) if fine else (1, 5)) if not drum else ((8, 48) if fine else (1, 5)); panels = range(sides); sm = sorted({*np.linspace(-1, 1, nu + 1), *((.798, .802) if fine and not drum else ())}); tm = np.linspace(0, 1, nv + 1); S_, T2 = [q.ravel() for q in np.meshgrid(sm, tm, indexing="ij")]
    if drum and fine: panels = range(8)
    for i in panels:
        z = Z0 + .003 + (h - .003) * T2
        if drum and fine: ang = TAU * (i + (S_ + 1) / 2) / 8; rad = half(z) * (.94 + .06 * np.abs(np.sin(np.pi * 7 * T2)) ** .6); m = np.stack([np.cos(ang), np.sin(ang), 0 * ang], 1); P = m * rad[:, None] + [0, 0, 1] * z[:, None]; B = bright(P, m, 0, ang * 1.0, T2, z) * (1 - .52 * np.exp(-((T2 * 7 - np.round(T2 * 7)) / .10) ** 2)) * (1 - .3 * (np.abs(ang - 2.0) < .06)); N = m
        else:
            A_, B_ = np.array([corner(i, v, -.0025 * (not outside)) for v in (Z0, Z0 + h)]), np.array([corner(i + 1, v, -.0025 * (not outside)) for v in (Z0, Z0 + h)]); tz = ((z - Z0) / h)[:, None]; L, Q = A_[0] * (1 - tz) + A_[1] * tz, B_[0] * (1 - tz) + B_[1] * tz; m = nrm(np.cross(B_[0] - A_[0], A_[1] - A_[0])); P = L + (Q - L) * ((S_ + 1) / 2)[:, None]; P = P - m * ((.0042 if fine else 0) * (1 - S_ ** 2) * (4 * T2 * (1 - T2)) ** .6 * (1 + .25 * np.sin(5 * T2 + i)))[:, None]; N = np.tile(m, (len(P), 1)); B = bright(P, N, i, S_, T2, z)
        T_ = grid_tris(len(sm), len(tm)); q = P[T_]; 
        if (np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]) * N[T_[:, 0]]).sum() < 0: T_ = T_[:, ::-1]
        if fine: glowing(n, P, N, B, T_)
        else:      # from afar: five even rings of light, each of them one lamp
            row = (T_ % len(tm)).min(1); zm = Z0 + h * (tm[1:] + tm[:-1]) / 2; e = (w / np.hypot(half(zm), zm - c[2])) ** 3; b = .13 + .56 * e + .42 * np.exp(-((zm - c[2]) / .045) ** 2)
            for j in range(len(tm) - 1): add(n, paper_mat(int(np.clip(np.log(b[j] / DIM) / np.log(UP), 0, STEPS - 1))), P, N, P[:, :2], T_[row == j])
        if fine: j = np.arange(len(P)).reshape(len(sm), len(tm))[::max(1, len(sm) // 6)][:, ::6]; I = P[j] - (.0085 if drum else .0020) * N[j]; f = grid_tris(*j.shape); J = I.reshape(-1, 3); q = J[f]; f = f if (np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]) * N[0]).sum() < 0 else f[:, ::-1]; add(n, "white", J, -N[j].reshape(-1, 3), J[:, :2], f, np.tile([1.0, .88, .70, 1.0], (len(J), 1)))      # the inside of the paper, lit by the candle
        if fine and i in grass:      # blades of grass, brushed on in ink
            for b in range(5):
                x0, top, bend, wd = r.uniform(-.45, .35), r.uniform(.45, .88), r.uniform(-.55, .75), r.uniform(.0011, .0021); t = np.linspace(0, 1, 15); sx, ty = x0 + bend * t ** 2.2, .02 + top * t * (1 - .12 * t); g = lambda s_, t_: (corner(i, Z0) * (1 - t_[:, None]) + corner(i, Z0 + h) * t_[:, None]) * (1 - (s_[:, None] + 1) / 2) + (corner(i + 1, Z0) * (1 - t_[:, None]) + corner(i + 1, Z0 + h) * t_[:, None]) * ((s_[:, None] + 1) / 2) + m * (.0011 + .00015 * b); C_ = g(sx, ty); e = nrm(np.gradient(C_, axis=0)); o = np.cross(m, e); q = (wd * (1 - t) ** .6 * (.55 + .45 * np.sin(np.pi * np.minimum(t * 2.2, 1))) + .0002)[:, None]; G = np.stack([C_ - o * q, C_ + o * q], 1); f = grid_tris(15, 2); J = G.reshape(-1, 3); y = J[f]; f = f if (np.cross(y[:, 1] - y[:, 0], y[:, 2] - y[:, 0]) * m).sum() > 0 else f[:, ::-1]; add(n, "charcoal", J, np.tile(m, (30, 1)), J[:, :2], f)
    # the frame: planed cedar, and the board it stands on
    def stick(a, b, s_, o):
        d = nrm(b - a); x = nrm(np.cross(d, o)); y = np.cross(d, x)
        if fine: box(n, "cedar", [0, 0, 0], [s_ / 2, s_ / 2, np.linalg.norm(b - a) / 2], bevel=.0007, xf=(np.stack([x, y, d], 1), (a + b) / 2), C=(.95, .9, .85))
        else: tube(n, "cedar", np.stack([a, b]), s_ * .55, 4)
    if not drum:
        o = -.0045 if outside else 0.0
        for i in range(sides): a, b = corner(i, .008, o), corner(i, Z0 + h + (.009 if not outside else -.001), o); stick(a, b, .0072, a * [1, 1, 0]); a, b = corner(i, Z0 + h - .003, o), corner(i + 1, Z0 + h - .003, o); stick(a, b, .0060, a + b); a, b = corner(i, Z0 + .001, o), corner(i + 1, Z0 + .001, o); stick(a, b, .0060, a + b)
        W_ = w * 1.42; box(n, "cedar", [0, 0, .001], [W_, W_, .0095], bevel=.0022 if fine else 0) if sides == 4 else lathe(n, "cedar", [(0, -.0085), (W_ - .003, -.0085), (W_, -.0055), (W_, .0075), (W_ - .003, .0105), (0, .0105)], 40 if fine else 12)
    else:
        W_ = w * 1.42; lathe(n, "cedar", [(0, -.0085), (W_ - .003, -.0085), (W_, -.0055), (W_, .0075), (W_ - .003, .0105), (0, .0105)], 48 if fine else 12)
        for z, q in ((Z0 + .001, .0036), (Z0 + h, .0042)): th = np.linspace(0, TAU, 41 if fine else 11); p = np.stack([(half(z) + .001) * np.cos(th), (half(z) + .001) * np.sin(th), np.full(len(th), z)], 1)[:-1]; tube(n, "cedar", p, q, 8 if fine else 4, closed=True)
    if fine: lathe(n, "white", [(.019, .0100), (.019, .058), (.0165, .061), (.006, .0585), (0, .058)], 20, xf=T(c[0], c[1], 0)); tube(n, "charcoal", [[c[0], c[1], .058], [c[0] + .0006, c[1], .069]], .0008, 5)
    lathe(n, "L20h", [(0, .070), (.0042, .075), (.0054, .082), (.0036, .094), (.0012, .104), (0, .107)], 12 if fine else 5, xf=T(c[0], c[1], 0))
KINDS = ((4, .080, .205, .16, False, (1,)), (4, .070, .165, .0, True, (0, 2)), (6, .085, .185, .08, True, ()), (16, .080, .150, -.06, True, ()))      # sides, half width, height, lean, paper outside, brushed panels
# where they were set afloat, and the way they took: from a landing, along the current, thinning out. Metres of open water between two groups at the start and at the end
TRAINS = (((206, 444), (158, 440), (100, 418), (54, 378), (26, 326), (22, 276), (40, 234), (70, 204)), 10.0, 22.0), (((3, 1492), (-4, 1462), (14, 1424), (38, 1380), (30, 1330), (2, 1290), (-10, 1250)), 9.0, 19.0), (((-92, 380), (-116, 364), (-140, 340), (-138, 312), (-158, 286), (-186, 262)), 10.0, 20.0)
NEAR = [(68.9, 198.3), (70.6, 199.9), (72.9, 201.4), (71.2, 204.4), (70.1, 207.8), (75.4, 200.1), (66.4, 216.9),      # the last ones of the first procession, set by hand beside the flight over the water
    (-20.8, 165.6), (-17.6, 163.9), (-23.1, 167.0), (-18.9, 168.4), (-22.1, 161.8), (-15.2, 166.7), (-26.2, 163.9), (-21.9, 171.3), (-17.2, 159.4), (-14.9, 170.6), (-26.1, 169.4)]      # one loose group left of the Bloom's image, before the city's low camera
def trail(way, gap0, gap1, r):
    """Places along a way: groups of 3 to 9 on a front of 9 to 12 m, open water between them, and one in seven that has strayed up to 20 m to the side."""
    from scipy.interpolate import CubicSpline; w = np.array(way, float); t = np.r_[0, np.linalg.norm(np.diff(w, axis=0), axis=1).cumsum()]; f = CubicSpline(t, w); s = np.linspace(0, t[-1], 2000); p = f(s); l = np.r_[0, np.linalg.norm(np.diff(p, axis=0), axis=1).cumsum()]; at, A_, B_ = 0.0, [], []
    while at < l[-1]:
        n = int(r.integers(3, 10)); long, wide = 1.9 * n ** .75 * r.uniform(.8, 1.3), r.uniform(9, 12); c = (r.beta(1.6, 1.6, (24 * n, 2)) - .5) * [long, wide]; q = c[:1]; c[:, 0] += .35 * c[:, 1] * r.uniform(-1, 1)
        for e in c[1:]:
            if len(q) < n and np.hypot(*(q - e).T).min() > 1.7: q = np.r_[q, e[None]]      # nobody sets his lantern down on another one
        far = r.random(len(q)) < .15; q[far, 1] += np.where(r.random(far.sum()) < .5, -1, 1) * r.uniform(7, 15, far.sum()); q[far, 0] += r.uniform(-6, 6, far.sum()); A_.append(at + long / 2 + q[:, 0]); B_.append(q[:, 1]); at += long + np.clip(gap0 + (gap1 - gap0) * at / l[-1] + r.normal(0, 3.5), 10, 25)
    a, b = np.concatenate(A_), np.concatenate(B_); k = (a > 0) & (a < l[-1] + 6); a, b = np.minimum(a[k], l[-1]), b[k]; q = np.stack([np.interp(a, l, p[:, k]) for k in (0, 1)], 1); e = np.stack([np.interp(a, l, np.gradient(p[:, k], l)) for k in (0, 1)], 1); return q + np.c_[-e[:, 1], e[:, 0]] * b[:, None]
def lanterns(asm, sheet, clear=(), seed=8, near=NEAR, shore=None, cams=(), trains=TRAINS):
    """Paper lanterns set afloat on the last night of the Bon festival: three processions, each from a landing out along the current on a front of 9 to 12 m, in groups of 3 to 9 with open water between them. Only those within 30 m of a low camera are the finely made ones. Returns their places."""
    from scipy.spatial import cKDTree; r = np.random.default_rng(seed + 1); n = A + "lantern"; r2 = np.random.default_rng(seed + 2)
    for i, (sd, w, h, lean, out, grass) in enumerate(KINDS): lantern(f"{n}{i}", sd, w, h, lean, out, True, i, grass, (.004 * (-1) ** i, .003)); lantern(f"{n}{i}_lo", min(sd, 10), w, h, lean, out, False, i)
    P = np.concatenate([np.reshape(near, (-1, 2)), *[trail(*t, r) for t in trains]]); k = len(near); keep = np.ones(len(P), bool)
    for X, Y, R0 in clear: keep[k:] &= np.hypot(P[k:, 0] - X, P[k:, 1] - Y) > R0
    for i, j in sorted(cKDTree(P).query_pairs(.62)): keep[j] = keep[j] and not keep[i]
    if shore is not None: import shapely; keep &= shapely.contains_xy(shore.buffer(-2), *P.T)      # clear of the quay
    P = P[keep]; m = len(P); X, N = onto(SHEET[sheet], P); a, b = r2.uniform(.6, 2.6, m), r2.uniform(0, TAU, m); N = nrm(N + np.c_[np.sin(np.radians(a)) * np.cos(b), np.sin(np.radians(a)) * np.sin(b), np.zeros(m)])      # none stands quite upright
    s, h = r2.uniform(.9, 1.22, m), r2.uniform(0, TAU, m); e = np.c_[np.cos(h), np.sin(h), np.zeros(m)]; e = nrm(e - (e * N).sum(1, keepdims=True) * N); f = np.cross(N, e); j = r2.choice(4, m, p=(.38, .28, .22, .12)); g = r2.lognormal(0, .26, m); t = r2.normal(0, 1, m); col = np.c_[np.ones(m), 1 + .05 * t, 1 + .11 * t]; low = [c[:2] for c in cams if c[2] < 16]; close = cKDTree(np.array(low)).query(P)[0] < 30 if low else np.zeros(m, bool)
    for i in range(4):
        for tail, k in (("", close), ("_lo", ~close)): k = k & (j == i); k.any() and put(asm, f"{n}{i}{tail}", frames(X[k], e[k], f[k], N[k], s[k]), mood(g[k], col[k]))
    print(f"{asm}: {m:,} lanterns, {close.sum()} of them finely made"); return P
# ---------------------------------------------------------------- the squares of the contract
def flat_tile(name, state, fine_, kinds=3):
    """One seamless square of 120 m from copies of a few pieces of 30 m. On its edge every piece has the same waves, an even function that half a turn does not change; towards its middle its own ones."""
    S, k = 30.0, 4; nx = int(round(2.4 * S / fine_)); ny = int(round(nx / 1.45)); u, v = np.linspace(0, 1, nx + 1), np.linspace(0, 1, ny + 1); X, Y = [q.ravel() for q in np.meshgrid(S * (u - .5), S * (v - .5), indexing="ij")]; rim = lambda t: sstep(t * S / 7) * sstep((1 - t) * S / 7); q = np.outer(rim(u), rim(v)).ravel(); com, own = np.cos(np.pi / 2 * q)[:, None], np.sin(np.pi / 2 * q)[:, None]
    def even(kind, lam, x, y): L = 30.0; t = tile(kind, lam, -1, L, G); a, b = fetch(t, L, x, y), fetch(t, L, -x, -y); return (a + b * [1, -1, -1]) * np.float32(np.sqrt(.5))      # the same after half a turn, and it closes after 30 m
    def piece(n, W, var):
        amp = np.stack([np.full(len(X), .13 if state == 0 else .5), np.full(len(X), .10 if state == 0 else 1.95), W], 1).astype(np.float32); a, l = surface(X, Y, np.full(len(X), fine_), amp, lambda kind, lam, x, y: even(kind, lam, x, y)); b, _ = surface(X + 977. * var + 13, Y + 1331. * var, np.full(len(X), fine_), amp); h = a * com + b * own; al = np.sqrt(.0006 ** 2 + l + FLOOR ** 2 * (state > 0)); mat, base = sea_mat()
        add(n, mat, np.c_[X, Y, h[:, 0]], nrm(np.c_[-h[:, 1:], np.ones(len(X))]), np.c_[X, Y], grid_tris(nx + 1, ny + 1), np.c_[np.ones((len(X), 3)), np.clip(np.sqrt(al) / base, 0, 2)])
    wind = state == 2; U, V = np.meshgrid(u, v, indexing="ij"); r = np.random.default_rng([5, state]); at = (np.arange(k) - (k - 1) / 2) * S; zero = np.zeros(len(X)); up = lambda t: sstep(t * 1.1 - .05)
    pieces = {f"m{i}": (lambda i=i: piece(f"{name}.m{i}", zero + 1.0 * wind, i)) for i in range(1 if wind else kinds)}
    if wind: pieces.update({"x": lambda: piece(name + ".x", up(U).ravel(), 5), "y": lambda: piece(name + ".y", up(V).ravel(), 6), "c": lambda: piece(name + ".c", up(np.minimum(U, V)).ravel(), 7), "d": lambda: piece(name + ".d", up(np.minimum(1 - U, V)).ravel(), 8)})
    [f() for f in pieces.values()]; by = defaultdict(list); last = {}
    for i in range(k):
        for j in range(k):
            ei, ej = (i == 0) - (i == k - 1), (j == 0) - (j == k - 1)
            if not wind or not (ei or ej): p = f"m{(i + 2 * j) % len([q for q in pieces if q[0] == 'm'])}"; t = 180.0 * r.integers(0, 2)
            elif ei and ej: p, t = ("c", 0 if ei > 0 else 180) if ei == ej else ("d", 0 if ej > 0 else 180)
            elif ei: p, t = "x", 0 if ei > 0 else 180
            else: p, t = "y", 0 if ej > 0 else 180
            by[p].append((at[i], at[j], 0.0, float(t)))
    [put(name, f"{name}.{p}", place(np.array(q)[:, :3], np.array(q)[:, 3])) for p, q in by.items()]
# ---------------------------------------------------------------- the lake of the city
def basin(off=0.0, n=720):      # the shore line, as in city.py
    from shapely.geometry import Polygon; a = np.linspace(0, TAU, n, endpoint=False); c, s = np.cos(a), np.sin(a); e = 2 / 2.6; p = Polygon(np.stack([720 * np.sign(c) * np.abs(c) ** e, 800 + 700 * np.sign(s) * np.abs(s) ** e], 1)); return p.buffer(off, quad_segs=32) if off else p
WAKES = dict(a=(15, 26), b=(41, 72), c=(16, 32), d=(5, 11), e=(22, 48), f=(19, 38), g=(16, 29), h=(16, 28), i=(7, 16))      # how far astern the middle of each boat's wake lies, and its radius
PLACES = dict(piers=[(-230, 470, 29), (230, 470, 29), (230, 930, 29), (-230, 930, 29), (530, 1280, 9), (130, 1380, 9), (-330, 640, 26), (-330, 1120, 25), (420, 700, 35), (360, 980, 14), (545, 865, 40), (110, 1260, 28), (520, 1080, 25), (-60, 390, 32), (250, 330, 18), (-470, 420, 17), (-560, 360, 14)],
    lee=[(330, 1330, 70), (-560, 360, 30), (-170, 1137, 62), (560, 520, 45)], weather=dict(still=[(0, 700, 215), (400, 544, 120), (202, 1084, 120), (0, 133, 45)]))      # as water() in city.py has them on 25 December: masts, feet of the Veil, isles a to j, lighthouse; its pool, the biosphere's feet, the lily pads; no boats
CAMS = [(0, -.6, 91.1, 0, 60, 91.1, 26, 1), (1.2, .1, 91.0, -4.4, -.2, 92.05, 32, 2), (660, 800, 9, 374, 1388, 90, 24, 1.7), (870, 700, 120, -400, 700, 150, 45, 1.6), (440, 1545, 230, 15, 720, 190, 25, 1.6), (0, 112, 9, 0, 700, 9, 18, 1.3), (0, 610, 350, 0, 1700, 255, 28, 2),
    (-190, -420, 520, 60, 1500, 120, 24, 1.8), (130, 230, 7, -30, 700, 170, 22, 2), (95, 300, 9, -25, 720, 185, 22, 2), (50, 372, 13, -10, 760, 200, 22, 2), (0, 440, 20, 10, 800, 215, 22, 2)]      # the cameras of city.py, then its flight low over the water
STAND = [(-186, 437, 1.9, -228, 462, -1.5, 28, 2.3, 16), *[(x + 24 * a, y + 24 * b, 2.9, x + 24 * a + 60 * c, y + 24 * b + 60 * d, -4, 26, 3.5, 17) for x, y, a, b, c, d in ((-230, 470, .7, .7, .9, .5), (230, 470, -.7, .7, -.9, .5), (230, 930, -.7, -.7, -.9, -.5), (-230, 930, .7, -.7, .9, -.5))],
    (-262, 1424, 6, -280, 1480, 0, 24, 3.0, 24), (66, 196, 1.45, 10, 420, -24, 30, 1.7, 30), (67.0, 195.4, .62, 72.6, 203.6, -.55, 32, 1.8, 16)]      # places where a film would stand and which no list of the city names: beside a pylon, on the four landings, at the steps of the goblet, among the lanterns. The last number: how far the water before them is made fine
SHOW = [(60, 180, 3.2, -20, 700, 130, 22, 1.4)]      # a camera of the preview only (the city does not pay for it)
def lake(asm="waves.lake", extra=()): return lay(asm, basin(1.0), CAMS + list(extra), **PLACES)      # extra: more cameras, for example of a flight close to a pylon
def drift(asm="waves.drift", sheet="waves.lake", clear=()):
    """Lanterns on a lake that lay() has laid under the name sheet, clear of all that stands in it. clear: more places to leave free, (x, y, radius), for example boats at the quay."""
    c, l, shore, cams = LAID[sheet]; lanterns(asm, sheet, c + list(clear), shore=shore, cams=cams)
def build(): pass      # the scene calls lay() and drift() itself, with its own cameras
