"""Precision parts for the machine: bevelled plates cut from 2D shapes, clock wheels, engraved scales, screws, turned columns. Metres."""
import numpy as np, os
import mapbox_earcut as earcut, shapely
from shapely.geometry import Polygon, MultiPolygon, LineString, Point, box as sbox
from shapely.geometry.polygon import orient
from shapely.ops import unary_union
from shapely import affinity
from PIL import Image, ImageDraw, ImageFont
from geo import *
import geo

def _ring(co):
    p = np.asarray(co, float)[:-1]; keep = np.linalg.norm(p - np.roll(p, 1, 0), axis=1) > 1e-7; return p[keep]

def _inset(p, bev):
    d = np.roll(p, -1, 0) - p; d = d / np.linalg.norm(d, axis=1)[:, None]; n = np.stack([d[:, 1], -d[:, 0]], 1); pn = np.roll(n, 1, 0); return p - bev * (pn + n) / np.maximum(1 + (pn * n).sum(1), .35)[:, None]
def _tri(g):
    r = [_ring(g.exterior.coords)] + [_ring(h.coords) for h in g.interiors]; r = [x for x in r if len(x) >= 3]; v = np.concatenate(r); return v, earcut.triangulate_float64(v, np.cumsum([len(x) for x in r]).astype(np.uint32)).reshape(-1, 3).astype(int)
def _parts(g): return [orient(e, 1.0) for e in (g.geoms if hasattr(g, "geoms") else [g]) if e.geom_type == "Polygon" and e.area > 1e-10]
def _chamfer(g, z0, z1, bev, caps, put):
    """Caps and chamfers for lace-like shapes whose outline cannot simply shrink by the bevel: the flat top is a true inset, the chamfer is what is left over."""
    top = g.buffer(-bev, quad_segs=3); edge = g.boundary; shapely.prepare(edge); flat = [_tri(e) for e in _parts(top)]; band = [_tri(e) for e in _parts(g.difference(top))]
    for z, zb, s, on in ((z1, z1 - bev, 1, caps[1]), (z0, z0 + bev, -1, caps[0])):
        if on:
            for v, t in flat: put(np.c_[v, np.full(len(v), z)], np.tile([0, 0, float(s)], (len(v), 1)), v, t)
        for v, t in band:
            pt = shapely.points(v); L = shapely.shortest_line(pt, edge); w = shapely.get_coordinates(L).reshape(-1, 2, 2); d = w[:, 1] - w[:, 0]; k = np.linalg.norm(d, axis=1); out = k < bev * .5
            if out.any() and (~out).any():      # an outer vertex takes the direction of the inner ones it shares triangles with
                acc = np.zeros_like(v); u = np.where(out[:, None], 0, d / np.maximum(k, 1e-12)[:, None])
                for a in range(3):
                    for b in range(3): np.add.at(acc, t[:, a], u[t[:, b]])
                d = np.where(out[:, None], acc, d)
            n = d / np.maximum(np.linalg.norm(d, axis=1), 1e-12)[:, None] * .707; put(np.c_[v, np.where(out, zb, z)], np.c_[n, np.full(len(v), .707 * s)], v, t)

def plate(obj, mat, poly, z0, z1, bev=.0015, xf=None, C=None, crease=38, caps=(True, True)):
    """Extrude a shapely shape between z0 and z1 with chamfered edges; holes and islands are fine."""
    geoms = poly.geoms if hasattr(poly, "geoms") else [poly]
    P, N, U, T_ = [], [], [], []; o = 0
    def put(p, n, u, t):
        nonlocal o; P.append(p); N.append(n); U.append(u); T_.append(np.asarray(t) + o); o += len(p)
    for g in geoms:
        if g.is_empty or g.area < 1e-9: continue
        g = orient(g, 1.0); rings = [_ring(g.exterior.coords)] + [_ring(h.coords) for h in g.interiors]; rings = [r for r in rings if len(r) >= 3]; ins = []
        safe = bev <= 0 or Polygon(*(lambda q: (q[0], q[1:]))([_inset(p, bev) for p in rings])).is_valid
        for p in rings:
            m = len(p); d = np.roll(p, -1, 0) - p; L = np.linalg.norm(d, axis=1); d = d / L[:, None]; n = np.stack([d[:, 1], -d[:, 0]], 1); pn = np.roll(n, 1, 0); c = (pn * n).sum(1)
            q = _inset(p, bev); ins.append(q); sm = c > np.cos(np.radians(crease)); av = nrm(pn + n); ns = np.where(sm[:, None], av, n); ne = np.where(np.roll(sm, -1)[:, None], np.roll(av, -1, 0), n); s = np.concatenate([[0], np.cumsum(L)])
            i = np.arange(m); j = (i + 1) % m; tri = np.concatenate([np.stack([i * 4, i * 4 + 1, i * 4 + 2], 1), np.stack([i * 4, i * 4 + 2, i * 4 + 3], 1)])
            def wall(a0, a1, za, b0, b1, zb, nz):
                V = np.stack([np.c_[a0, np.full(m, za)], np.c_[a1, np.full(m, za)], np.c_[b1, np.full(m, zb)], np.c_[b0, np.full(m, zb)]], 1).reshape(-1, 3); k = np.sqrt(1 - nz * nz)
                Q = np.stack([np.c_[ns * k, np.full(m, nz)], np.c_[ne * k, np.full(m, nz)], np.c_[ne * k, np.full(m, nz)], np.c_[ns * k, np.full(m, nz)]], 1).reshape(-1, 3)
                put(V, Q, np.stack([np.stack([s[:-1], np.full(m, za)], 1), np.stack([s[1:], np.full(m, za)], 1), np.stack([s[1:], np.full(m, zb)], 1), np.stack([s[:-1], np.full(m, zb)], 1)], 1).reshape(-1, 2), tri)
            wall(p[i], p[j], z0 + bev, p[i], p[j], z1 - bev, 0.)
            if bev > 0 and safe: wall(p[i], p[j], z1 - bev, q[i], q[j], z1, .707); wall(q[i], q[j], z0, p[i], p[j], z0 + bev, -.707)
        if not safe: _chamfer(g, z0, z1, bev, caps, put); continue
        v = np.concatenate(ins); ends = np.cumsum([len(r) for r in ins]).astype(np.uint32); t = earcut.triangulate_float64(v, ends).reshape(-1, 3).astype(int)
        for z, nz, on in ((z1, 1., caps[1]), (z0, -1., caps[0])):
            if on: put(np.c_[v, np.full(len(v), z)], np.tile([0, 0, nz], (len(v), 1)), v, t)
    P, N, U, T_ = map(np.concatenate, (P, N, U, T_))
    if xf is not None: P, N = apply(xf, P, N)
    add(obj, mat, P, N, U, T_, C)

def circ(r, n=None, x=0, y=0):
    n = n or int(np.clip(r * TAU / .006, 24, 720)); a = np.arange(n) / n * TAU; return Polygon(np.stack([x + r * np.cos(a), y + r * np.sin(a)], 1))
def ringp(r0, r1, n=None): return circ(r1, n).difference(circ(r0, n))
def rot(s, deg): return affinity.rotate(s, deg, origin=(0, 0))

def teeth(r, n, m, inner=False):
    """Outline of a toothed rim, pitch radius r, n teeth, module m. inner: teeth point inwards."""
    s = -1 if inner else 1; p = TAU / n; prof = [(-.31, -1.15), (-.245, 0), (-.19, .55), (-.12, .92), (-.06, 1.0), (.06, 1.0), (.12, .92), (.19, .55), (.245, 0), (.31, -1.15)]
    k = np.arange(n)[:, None]; f = np.array(prof); a = (k + f[None, :, 0]) * p; q = r + s * m * f[None, :, 1]; q = np.broadcast_to(q, a.shape); return Polygon(np.stack([q * np.cos(a), q * np.sin(a)], -1).reshape(-1, 2))

def spokes(r0, r1, k, style="curve", w=.012, fil=.008):
    """Holes that leave k spokes between hub radius r0 and rim radius r1."""
    t = np.linspace(0, 1, 24); L = []
    for i in range(k):
        a = i * TAU / k; rr = r0 * .8 + (r1 * 1.05 - r0 * .8) * t
        if style == "curve": an = a + .75 * np.sin(t * np.pi) * (.55 if k > 5 else .8) * (1 - .3 * t)
        elif style == "ess": an = a + .42 * np.sin(t * TAU)
        else: an = a + 0 * t
        pt = np.stack([rr * np.cos(an), rr * np.sin(an)], 1); wd = w * (1.25 - .55 * np.sin(t * np.pi)); L += [Point(*q).buffer(b, 6) for q, b in zip(pt, wd)] + [LineString(pt[j:j + 2]).buffer((wd[j] + wd[j + 1]) / 2, cap_style=2) for j in range(len(pt) - 1)]
        if style == "ring": q = (r0 + r1) / 2; L.append(Point(q * np.cos(a), q * np.sin(a)).buffer((r1 - r0) * .24, 16).difference(Point(q * np.cos(a), q * np.sin(a)).buffer((r1 - r0) * .24 - w * 1.4, 16)))
    h = ringp(r0, r1).difference(unary_union(L)); h = h.buffer(-fil, 6).buffer(fil, 6); return h

def wheel(obj, r, n, th, k=6, style="curve", mat="brass", hub="steel", rim=None, xf=None, arbor=0, screws=True, m=None):
    """A clock wheel: teeth, crossings, turned hub, collet screws. Axis Z, centred."""
    m = m or 2 * r / n; rim = rim or max(.10 * r, 3.0 * m); r1 = r - 1.15 * m - rim; r0 = max(.20 * r, .016); s = teeth(r, n, m)
    if k and r1 > r0 * 1.5: s = s.difference(spokes(r0, r1, k, style, w=max(.030 * r, .0045), fil=max(.02 * r, .003)))
    plate(obj, mat, s, -th / 2, th / 2, min(.0016, th * .15), xf)
    if k and r1 > r0 * 1.5: plate(obj, mat, ringp(r1 + .25 * rim, r1 + .62 * rim), th / 2 - .0005, th / 2 + .0022, .0010, xf)      # turned fillet on the rim
    h = max(r0 * .62, .010); lathe(obj, hub, [(0, -th * 1.6), (h * .8, -th * 1.6), (h, -th * 1.4), (h, th * 1.4), (h * .8, th * 1.6), (h * .45, th * 1.6), (h * .45, th * 1.9), (0, th * 1.9)], 40, xf=xf)
    if screws and r0 > .022:
        for i in range(max(3, min(k or 4, 6))): a = (i + .5) * TAU / max(3, min(k or 4, 6)); screw(obj, r0 * .16, chain(xf or T(0, 0, 0), T(r0 * .80 * np.cos(a), r0 * .80 * np.sin(a), th / 2), R("z", 47 * i)))
    if arbor: lathe(obj, "steel", [(h * .30, -arbor), (h * .30, arbor)], 20, xf=xf)

_SCREW = {}
def screw(obj, r, xf, mat="bluesteel"):
    """Slotted cheese-head screw, seat at z = 0."""
    key = (obj, mat)
    if key not in _SCREW:
        g = Group(obj)
        with g:
            lathe(obj, "brass", [(1.55, 0), (1.55, .10), (1.42, .22), (1.0, .22)], 28); lathe(obj, mat, [(1, .15), (1, .55), (0, .55)], 28)
            top = circ(1.0, 36).difference(sbox(-1.2, -.13, 1.2, .13)); plate(obj, mat, top, .5, 1.05, .10)
        _SCREW[key] = g
    _SCREW[key].stamp(compose(xf, S(r)))

def bolt(obj, r, xf, mat="brass"):
    a = np.arange(6) / 6 * TAU; lathe(obj, mat, [(1.5 * r, 0), (1.5 * r, .16 * r), (1.0 * r, .3 * r)], 24, xf=xf); plate(obj, mat, Polygon(np.stack([r * 1.15 * np.cos(a), r * 1.15 * np.sin(a)], 1)), .2 * r, .95 * r, .10 * r, xf); lathe(obj, "steel", [(.55 * r, .9 * r), (.55 * r, 1.35 * r), (.4 * r, 1.5 * r), (0, 1.5 * r)], 16, xf=xf)

def turned(obj, mat, pts, xf=None, n=56, C=None):
    """Lathe through (r, z) stations: 'o' beads, 'c' coves and straight pieces. pts: list of (kind, r, z)."""
    out = []
    for i, (k, r, z) in enumerate(pts):
        if k == "-" or i == 0: out.append((r, z)); continue
        r0, z0 = pts[i - 1][1], pts[i - 1][2]; t = np.linspace(0, np.pi, 11)[1:]; h = (z - z0) / 2
        if k == "o": b = r0 + (r - r0) * (1 - np.cos(t)) / 2 + abs(h) * np.sin(t) * .95
        else: b = r0 + (r - r0) * (1 - np.cos(t)) / 2 - abs(h) * np.sin(t) * .55
        out += [(max(x, 0), z0 + h * (1 - np.cos(u))) for x, u in zip(b, t)]
    lathe(obj, mat, out, n, xf=xf, C=C)

def pillar(obj, h, r, xf, mat="brass"):
    """Turned movement pillar standing on z = 0, with nuts at both ends."""
    turned(obj, mat, [("-", r * 1.5, 0), ("-", r * 1.5, h * .05), ("o", r * 1.5, h * .10), ("c", r * .9, h * .20), ("-", r * .82, h * .40), ("o", r * .95, h * .46), ("o", r * 1.35, h * .54), ("o", r * .95, h * .60), ("-", r * .82, h * .66), ("-", r * .9, h * .80), ("c", r * 1.5, h * .90), ("o", r * 1.5, h * .95), ("-", r * 1.5, h)], xf, 32)

# ---------------------------------------------------------------- engraving
FONT = next((p for p in ("/usr/share/fonts/opentype/ebgaramond/EBGaramond12-Regular.otf", "/usr/share/fonts/truetype/ebgaramond/EBGaramond12-Regular.ttf") if os.path.exists(p)), None)
class Strip:
    """Drawing along a scale: x in metres along it, y in metres across (0 = lower edge). 1 = cut away."""
    def __init__(s, length, width, res=.0022, ss=4):
        s.L, s.W, s.ss = length, width, ss; s.nx = int(round(length / res)); s.ny = max(int(round(width / res)), 4); s.im = Image.new("L", (s.nx * ss, s.ny * ss), 0); s.d = ImageDraw.Draw(s.im); s.k = s.nx * ss / length; s.ky = s.ny * ss / width
    def px(s, x, y): return x * s.k, (s.W - y) * s.ky
    def line(s, x0, y0, x1, y1, w=.002): s.d.line([s.px(x0, y0), s.px(x1, y1)], fill=255, width=max(int(round(w * s.k)), 1))
    def ticks(s, n, y0, h, w, skip=None):
        for i in range(n):
            if skip and i % skip == 0: continue
            x = (i + .5 / n) * s.L / n; s.line(x, y0, x, y0 + h, w)
    def text(s, x, y, t, h, stretch=1.0):
        f = ImageFont.truetype(FONT, int(h * s.ky * 1.5)); b = f.getbbox(t); im = Image.new("L", (b[2] - b[0] + 4, b[3] - b[1] + 4), 0); ImageDraw.Draw(im).text((2 - b[0], 2 - b[1]), t, font=f, fill=255); q = h * s.ky / im.height if len(t) > 0 else 1; im = im.resize((max(int(im.width * q * s.k / s.ky * stretch), 1), max(int(im.height * q), 1)), Image.LANCZOS); u, v = s.px(x, y); s.im.paste(255, (int(u - im.width / 2), int(v - im.height / 2)), im)
    def art(s, x, y, im, h, w=None):
        """Paste line art (white = cut), centred."""
        hh = int(h * s.ky); ww = int((w or h * im.width / im.height) * s.k); a = im.resize((ww, hh), Image.LANCZOS); u, v = s.px(x, y); s.im.paste(255, (int(u - ww / 2), int(v - hh / 2)), a)
    def rule(s, y, w=.0016): s.line(0, y, s.L, y, w)
    def get(s): return np.asarray(s.im.resize((s.nx, s.ny), Image.BOX), np.float32)[::-1].T / 255     # [along, across], across grows with y

def _cut(a, dark, rough=1.0): t = 1 - (1 - dark) * np.clip(a * 1.15, 0, 1); return np.stack([t, t * .98, t * .95, 1 + .6 * np.clip(a, 0, 1)], -1)
def scale_flat(obj, mat, r0, r1, z, img, xf=None, depth=.0022, lift=.0025, dark=.10, flip=False):
    """Engraved annulus standing `lift` proud of the plane z, facing +z. img from Strip.get(); across runs from r0 to r1."""
    a = (img[:, ::-1] if flip else img)[::-1]; n, k = a.shape; th = np.arange(n) / n * TAU; r = np.linspace(r0, r1, k); P = np.stack([np.cos(th)[:, None] * r, np.sin(th)[:, None] * r, z + lift - depth * a], -1); C = _cut(a, dark)
    UV = np.stack(np.broadcast_arrays((th * (r0 + r1) / 2)[:, None], r[None]), -1); grid(obj, mat, P, UV, wu=True, C=C, N=_gridn(P, True, (0, 0, 1)), xf=xf); lathe(obj, mat, [(r1, z - .001), (r1, z + lift)], 720, xf=xf); lathe(obj, mat, [(r0, z + lift), (r0, z - .001)], 720, xf=xf)
def scale_band(obj, mat, R0_, w, img, xf=None, depth=.0022, lift=.0025, dark=.10, inside=False):
    """Engraved cylinder band of half width w around Z at radius R0_, facing out (or in)."""
    s = -1 if inside else 1; a = img[::-1] if inside else img; n, k = a.shape; th = np.arange(n) / n * TAU; z = np.linspace(-w, w, k); r = R0_ + s * (lift - depth * a); P = np.stack([np.cos(th)[:, None] * r, np.sin(th)[:, None] * r, np.broadcast_to(z, a.shape)], -1)
    UV = np.stack(np.broadcast_arrays((th * R0_)[:, None], z[None]), -1); rad = np.stack([np.cos(th), np.sin(th), 0 * th], 1)[:, None] * s; grid(obj, mat, P, UV, wu=True, C=_cut(a, dark), N=_gridn(P, True, rad), xf=xf)
    for e in (-1, 1): lathe(obj, mat, [(R0_ + s * lift, e * w), (R0_ - s * .001, e * w)], 720, xf=xf)
def _gridn(P, wu, ref):
    du = np.roll(P, -1, 0) - np.roll(P, 1, 0) if wu else np.gradient(P, axis=0); N = nrm(np.cross(du, np.gradient(P, axis=1))); s = np.sign((N * ref).sum(-1, keepdims=True)); return N * np.where(s == 0, 1, s)
