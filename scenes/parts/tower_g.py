"""tower_g: "The Folded Strip". Three diagrid towers folded from one sheet: steel outside, gold inside.
The idea: origami knows two folds, mountains and valleys. Take a strip of equal triangles, close it to a ring and stack the rings, each turned by half a corner. Folded on four, six or three corners the same strip
  becomes three towers with three characters. The mountain folds carry the building: steel blades, washed by lamps hidden under a cap on their ridge. In a valley the sheet is cut open to a diamond, and there one sees its other side:
  gold leaf in pleats, a hanging garden, a tree. At the top the sheet stays open like a flower, gold inside. The glass follows the facet: smoky where it leans to the street, blue where it leans to the sky.
  silhouette  tower_g.v0  homes on four corners, 11 folds of 18.6 m. Lived in are the facets that lean out, those that lean back stay dark and hold the sky; golden gardens climb in two spirals
              tower_g.v1  offices on six corners, 18 folds of 15.6 m, a bellows: the rings step out and in. White zones and black ones, and across them one strip of gold winds from the lobby to the roof: gardens, linked by a public stair
              tower_g.v2  homes on three corners, 7 folds of 24.8 m: stacked octahedra, black, with eighteen golden halls eight storeys high; a flock of folded paper cranes rises in each, and only the homes around a hall are awake
  structure   mountain blades with sleeves over their joints, cast nodes with six bolted arms, a ring beam in every valley, bands of louvres (plant rooms), a lobby under a ceiling folded like a paper parasol, a golden gate
  floor       every window is one triangle, 9 m wide and two storeys high (homes 3.1 m, offices 3.9 m, 1.5 m bays), with the edge of the slab between them. Point up it is a tent, point down a boat with a creased bow
  hand        bevelled frames with a joint through the middle of every bar, stars and saddles where bars meet, bolts, rails, folded paper lanterns, books, pictures, people, curtains
Contract: tower_g.v0 / .v1 / .v2 stand on z = 0 around the origin, gate to -Y, everything inside 40 x 40 m (plinth 39.6 m). tower_g lines them up at x = -56, 0, 56. Heights 226, 309 and 202 m; about 1,000, 1,050
  and 730 copies of their own plus 460, 730 and 200 people; about 2,750, 5,350 and 1,970 lamps; 62,300 unique triangles for all three (32,100, 28,700 and 33,400 for one alone). Uses assets/trees.py and assets/crowd.py.
Parts others can use: tower_g.garden0 / .garden1 (gallery with doors or books, bench, lanterns), .hall (galleries and paper cranes), .bed (one side of a square: beds, light, lanterns), .roof (pavilion and garden), .star, .tip;
  fold(name, up) a half diamond of gold, petal(name, up), parasol(name, corners, z) a ceiling folded over any ground plan, crane(name, place, yaw, size) one paper crane, pleat(name, material, four corners, nu, nv, h, towards) a Miura fold.
How it is made: rings of three, four or six points at levels a fold apart. The faces between them are flat triangles, cut into N x N small ones. A small one is one copy: a cell facing -Y, 9 m wide and 6.2 or 7.8 m high,
  placed sheared, so that the glass leans while floors stay level. One corner of a ring with its node, two blades and a ring beam is one copy too (spine). Light that has to stay on in the city (blades, gold, crown, offices) is made of long thin strips."""
from citykit import *
from shapely.geometry import Polygon, box as sbox
from shapely.ops import unary_union
A = "tower_g."; HW = 4.5; Z0 = .20; PT = .50; F, H = 3.1, 6.2; HM = 6.2      # half the width of a window, foot of the lattice, top of the plinth, height of a floor and of a window (two floors), height at which shared pieces are drawn
def storey(f): global F, H; F, H = f, 2 * f      # homes 3.1 m, offices 3.9 m
M_ = lambda n, **k: material("tower_g_" + n, **k)
GOLD = M_("gold", kind="metal", color=(.94, .82, .60), rough=.30, edge=(1, .97, .90)); GILT = M_("gilt", kind="metal", color=(.94, .81, .58), rough=.52, edge=(1, .97, .90)); STEEL = M_("sheet", kind="diel", color=(.70, .70, .69), rough=.32, ior=1.5); ASH = M_("ash", kind="diel", color=(.54, .41, .28), rough=.42, ior=1.5); NUT = M_("walnut", kind="diel", color=(.30, .195, .12), rough=.42, ior=1.5)
STREET = M_("street", kind="pane", color=(.62, .64, .62), rough=0.0, ior=1.9, thru=.95); SKYG = M_("skyglass", kind="pane", color=(.36, .50, .64), rough=0.0, ior=2.9, thru=.95); SHEER = M_("sheer", kind="pane", color=(.90, .84, .74), rough=0.0, ior=1.12, thru=.40); GREEN = M_("green", kind="pane", color=(.17, .38, .04), rough=.6, ior=1.0, thru=0.0)
UP3 = np.array([0, 0, 1.])
# ---------------------------------------------------------------- meshes from flat faces
def Q(n, m, P, C=None, to=None, dr=None):
    """Flat faces P (k, 4, 3); repeat the last corner for a triangle. They face the point `to`, or the direction `dr`, or the side from which they run anticlockwise."""
    P = np.array(P, float).reshape(-1, 4, 3); k = len(P); g = np.cross(P[:, 2] - P[:, 0], P[:, 3] - P[:, 1]); s = np.linalg.norm(g, axis=1); g2 = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]); g = nrm(np.where(s[:, None] > 1e-9, g, g2))
    if to is not None or dr is not None: w = np.broadcast_to(dr, (k, 3)) if dr is not None else np.asarray(to, float) - P.mean(1); f = (g * w).sum(1) < 0; P[f] = P[f][:, ::-1]; g[f] *= -1
    e = nrm(np.cross(np.where(np.abs(g[:, 2:]) < .9, [[0, 0, 1.]], [[0, 1., 0]]), g)); f = np.cross(g, e); uv = np.stack([(P * e[:, None]).sum(2), (P * f[:, None]).sum(2)], 2)
    if C is not None: C = np.asarray(C, float); C = np.repeat(C, 4, 0) if C.ndim == 2 else C
    i = np.arange(k)[:, None] * 4; add(n, m, P.reshape(-1, 3), np.repeat(g, 4, 0), uv.reshape(-1, 2), np.concatenate([i + [0, 1, 2], i + [0, 2, 3]]), C)
FACE = dict(x=[0, 4, 7, 3], X=[1, 2, 6, 5], y=[0, 1, 5, 4], Y=[2, 3, 7, 6], z=[0, 3, 2, 1], Z=[4, 5, 6, 7])
def bx(n, m, x0, x1, y0, y1, z0, z1, f="xXyZ", C=None):
    """A box of which only the named faces exist (capital = the positive side)."""
    v = np.array([[x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0], [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1]], float); Q(n, m, [v[FACE[c]] for c in f], None if C is None else [C] * len(f))
def soft(n, m, x0, x1, y0, y1, z0, z1, b=.02, C=None):      # with chamfered edges; the kit's box leaves its eight corners open, the four upper ones are closed here
    c, h = np.array([x0 + x1, y0 + y1, z0 + z1]) / 2, np.array([x1 - x0, y1 - y0, z1 - z0]) / 2; box(n, m, c, h, bevel=b, C=C); s = np.array([[-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1.]]); P = c + s[:, None] * (h - b * (1 - np.eye(3)))[None]; Q(n, m, P[:, [0, 1, 2, 2]], None if C is None else [C] * 4, None, s)
def moved(n, xf, f):
    g = Group(n)
    with g: f(n)
    g.stamp(xf)
def bolts(n, P, D, r=.026, h=.030, m="steel_dark"):
    """Hexagon heads on the points P, axes D."""
    P = np.atleast_2d(np.asarray(P, float)); D = nrm(np.broadcast_to(np.atleast_2d(np.asarray(D, float)), P.shape)); x = nrm(np.cross(D, np.where(abs(D[:, 2:]) < .9, [[0, 0, 1.]], [[1., 0, 0]]))); y = np.cross(D, x); a = np.arange(6) / 6 * TAU; c = P[:, None] + r * (np.cos(a)[None, :, None] * x[:, None] + np.sin(a)[None, :, None] * y[:, None]); d = c + D[:, None] * h; j = (np.arange(6) + 1) % 6
    Q(n, m, np.concatenate([np.stack([c, c[:, j], d[:, j], d], 2).reshape(-1, 4, 3), d[:, [0, 1, 2, 3]], d[:, [0, 3, 4, 5]]]), None, None, np.concatenate([((c + c[:, j]) / 2 - P[:, None]).reshape(-1, 3), D, D]))
def strips(n, m, a0, a1, b0, b1, k, r=None, gap=.010, v=.12, to=(0, 1, 3), back=True):
    """A wall between the edges a0-a1 and b0-b1, laid in k boards with open joints, no two of the same tone."""
    a0, a1, b0, b1 = [np.asarray(q, float) for q in (a0, a1, b0, b1)]; w = max(np.linalg.norm(b0 - a0), np.linalg.norm(b1 - a1)); t = np.linspace(0, 1, k + 1); g = gap / w / 2; P = [[a0 + (b0 - a0) * s, a1 + (b1 - a1) * s, a1 + (b1 - a1) * e, a0 + (b0 - a0) * e] for s, e in zip(t[:-1] + g, t[1:] - g)]
    if back: o = np.cross(a1 - a0, b0 - a0); o = nrm(o) * -.03 * np.sign(o @ (np.asarray(to) - a0)); Q(n, "charcoal", [[a0 + o, a1 + o, b1 + o, b0 + o]], None, to)
    c = np.ones(k) if r is None else 1 + r.normal(0, v, k); Q(n, m, P, np.stack([c, c * (1 - .1 * (c - 1)), c * (1 - .25 * (c - 1)), np.ones(k)], 1), to)
def octa(n, m, c, r, h=None, C=None):
    """A folded paper lantern: eight triangles."""
    c = np.asarray(c, float); h = h or r * 1.3; e = [c + [r, 0, 0], c + [0, r, 0], c - [r, 0, 0], c - [0, r, 0]]; Q(n, m, [[e[i], e[(i + 1) % 4], p, p] for p in (c + [0, 0, h], c - [0, 0, h]) for i in range(4)], C, None, np.array([nrm((e[i] + e[(i + 1) % 4]) / 2 - c + [0, 0, s * r]) for s in (1, -1) for i in range(4)]))
def pend(n, K, x, y, z, zt, r=.15, l="g"): octa(n, light(K, l), [x, y, z], r); bx(n, "black", x - .006, x + .006, y, y, z + r * 1.3, zt, "y")
def lamp(n, K, x, y, z, h, r=.13, l="g", m="brass"): bx(n, m, x - .012, x + .012, y - .012, y + .012, z, z + h - r, "xXy"); octa(n, light(K, l), [x, y, z + h + r * .3], r)      # on a stick: floor lamp, table lamp
def line(n, K, x0, x1, y, z, l="g", d=.025, board="white"):
    """A long lamp that shines down, behind a board so that nobody outside looks into it."""
    Q(n, light(K, l), [[[x0, y - d, z], [x1, y - d, z], [x1, y + d, z], [x0, y + d, z]]], None, None, [0, 0, -1])
    if board: bx(n, board, x0 - .05, x1 + .05, y - d - .06, y - d - .045, z - .07, z + .03, "yYz")
def tuft(n, x, y, z, h, k, r, w=.045, lean=.75, seg=2, share=.4, m="leaf", y0=None):
    """Leaves that grow from one root and bend over under their own weight."""
    a = np.arange(k) * 2.4 + r.uniform(-.4, .4, k); l = h * r.uniform(.7, 1.15, k); s = lean * r.uniform(.45, 1.25, k); d = np.stack([np.cos(a), np.sin(a), 0 * a], 1); u = np.stack([-np.sin(a), np.cos(a), 0 * a], 1); t = np.linspace(0, 1, seg + 1)[None, :, None]; o = np.array([x, y, z]) + d * r.uniform(0, .06, (k, 1)); L = l[:, None, None]; p = o[:, None] + d[:, None] * (L * s[:, None, None] * t ** 1.7) + UP3 * (L * (1.25 * t - .55 * s[:, None, None] * t ** 2.6)); p[..., 1] = p[..., 1] if y0 is None else np.maximum(p[..., 1], y0 + .02 * np.arange(k)[:, None]); q = np.array([.45, 1.0, 0] if seg == 2 else [.25, 1.0, .75, 0])[None, :, None] * w * (l / h)[:, None, None]; A_, B_ = p + u[:, None] * q, p - u[:, None] * q
    P = np.stack([A_[:, :-1], B_[:, :-1], B_[:, 1:], A_[:, 1:]], 2).reshape(-1, 4, 3); g = np.repeat(r.uniform(.6, 1.5, k), seg); C = np.stack([g * np.repeat(r.uniform(.8, 1.4, k), seg), g, g * .8], 1); i = np.repeat(np.arange(k) < share * k, seg); [Q(n, mm, P[j], c, None, [0, -.35, 1.]) for mm, j, c in (("tower_g_green", i, np.minimum(C[i], 1.6)), (m, ~i, C[~i])) if j.any()]
def pot(n, x, y, z, s, r, k=12): lathe(n, "ceramic" if r.random() < .5 else "charcoal", [(.13 * s, z), (.20 * s, z + .36 * s), (.16 * s, z + .36 * s)], 8, T(x, y, 0)); tuft(n, x, y, z + .32 * s, .95 * s, k, r, .070 * s, .8, 3, y0=.15)
# ---------------------------------------------------------------- people in the rooms: noted here, placed by tower() as copies of the figures of assets/crowd.py
PEOPLE = defaultdict(list)
def person(n, who, x, y, z, yaw=0, r=None):
    """p0 p1 p18 p19 p20 stand, p15 p16 p17 sit on something .45 m high that begins .10 m behind the origin."""
    PEOPLE[n].append(("crowd." + who, place([x, y, z], yaw)[0]))
# ---------------------------------------------------------------- the frame of one window: a bevelled steel section on each side, half of the joint that runs through every bar
def hw(up, z): return HW * (1 - z / H) if up else HW * z / H
def tri(up, d=0.0):
    """Corners of the window inset by d, as (left, right, tip)."""
    p = np.array([[-HW, 0], [HW, 0], [0, H]] if up else [[-HW, H], [HW, H], [0, 0]], float); a, b, c = p; l = np.array([np.linalg.norm(b - c), np.linalg.norm(c - a), np.linalg.norm(a - b)]); i = (p * l[:, None]).sum(0) / l.sum(); rad = HW * 2 * H / l.sum(); return i + (p - i) * (1 - d / rad)
LOOP = [(.007, .12), (.007, -.215), (.030, -.235), (.165, -.055), (.165, .16)]
def frame_(n, up, m=STEEL, sides=(0, 1, 2), loop=LOOP, inner="charcoal"):
    c = tri(up).mean(0)
    for q, (l0, l1) in enumerate(zip(loop[:-1], loop[1:])):
        a, b = tri(up, l0[0]), tri(up, l1[0]); P = []; dr = []
        for s in sides: i, j = s, (s + 1) % 3; P.append([[a[i][0], l0[1], a[i][1]], [a[j][0], l0[1], a[j][1]], [b[j][0], l1[1], b[j][1]], [b[i][0], l1[1], b[i][1]]]); o = nrm((tri(up)[i] + tri(up)[j]) / 2 - c); dr.append([o[0], 0, o[1]] if q == 0 else [0, -1, 0] if abs(l1[0] - l0[0]) > .01 else [-o[0], 0, -o[1]])
        Q(n, inner if q == 3 else m, P, None, None, np.array(dr))
def glaze(n, up, m, seed, slab=True, zmin=0.0, tilt=.0035, rails=True, both=""):
    """Mullions every 1.5 m, panes that each sit a hair out of line, as real ones do, and at the upper floor the edge of a real slab: 28 cm of pale steel, a shadow gap below, a rail above. Without slab the room is two floors high."""
    r = np.random.default_rng(seed); t = Polygon(tri(up, .150)); xs = [-4.5, -3, -1.5, 0, 1.5, 3, 4.5]; zs = [(0, F - .16), (F + .12, H)] if slab else [(0, F), (F, H)]; P = []
    for x0, x1 in zip(xs[:-1], xs[1:]):
        for z0, z1 in zs:
            g = t.intersection(sbox(x0, z0, x1, z1))
            if g.is_empty or g.area < .02 or g.geom_type != "Polygon" or g.centroid.y < zmin - .3: continue
            c = np.asarray(g.exterior.coords)[:-1]; a, b = r.normal(0, tilt, 2); q = np.stack([c[:, 0], (c[:, 0] - c[:, 0].mean()) * a + (c[:, 1] - c[:, 1].mean()) * b, c[:, 1]], 1); [P.append([q[0], q[i], q[min(i + 1, len(q) - 1)], q[min(i + 2, len(q) - 1)]]) for i in range(1, len(q) - 1, 2)]
    Q(n, m, P, None, None, [0, -1, 0])
    for x in xs[1:-1]:
        e = H * (1 - abs(x) / HW) if up else H * abs(x) / HW; z0, z1 = (.15, e - .22) if up else (max(e + .22, zmin), H - .15); w = .026 if x else .034; bx(n, "steel_dark", x - w, x + w, -.075, .11, z0, z1, "xXy" + both)
    if slab:
        w0, w1 = hw(up, F - .15) - .155, hw(up, F + .13) - .155; y = -.135; g = .006; Q(n, STEEL, [q for s in (-1, 1) for q in ([[s * g, y, F - .15], [s * w0, y, F - .15], [s * w1, y, F + .13], [s * g, y, F + .13]], [[s * g, y, F + .13], [s * w1, y, F + .13], [s * w1, .05, F + .13], [s * g, .05, F + .13]], [[s * g, y, F - .15], [s * w0, y, F - .15], [s * w0, -.02, F - .15], [s * g, -.02, F - .15]])], None, None, np.tile([[0, -1, 0], [0, 0, 1], [0, 0, -1]], (2, 1))); w = hw(up, F - .2) - .16; bx(n, "black", -w, w, -.085, .0, F - .215, F - .15, "y")
    else: w = hw(up, F) - .16; bx(n, "steel_dark", -w, w, -.075, .11, F - .03, F + .05, "yzZ" + both)
    if rails:
        for z in ((1.20, F + 1.21) if up else (F + 1.21,)): w = hw(up, z) - .19; bx(n, STEEL, -w, w, .17, .21, z, z + .04, "yzZ")
# ---------------------------------------------------------------- rooms: tents (point up) and boats (point down)
Y0, D, TAP, IN = .16, 2.35, .66, .185
def edges(up, y0, d, tap, i=IN, z0=.13, z1=None):
    """The room behind a triangle narrows inwards, so that rooms of two facets never meet. Returns front and back corners: level edge left and right, tip."""
    z1 = H - .32 if z1 is None else z1; s = (d - y0) * tap
    if up: a = hw(1, z0) - i; return np.array([[-a, y0, z0], [a, y0, z0], [0, y0, H * (1 - i / HW)]]), np.array([[-a + s, d, z0], [a - s, d, z0], [0, d, H * (1 - (i + s) / HW)]])
    a = hw(0, z1) - i; return np.array([[-a, y0, z1], [a, y0, z1], [0, y0, H * i / HW]]), np.array([[-a + s, d, z1], [a - s, d, z1], [0, d, H * (i + s) / HW]])
def wid(up, z, y, tap=TAP, i=IN): return max(hw(up, z) - i - (y - Y0) * tap, .02)      # half the clear width of a room at height z, depth y
def shell(n, up, wall, floor, back, r, k=(4, 6), bc=(1, 1, 1)):
    f, b = edges(up, Y0, D, TAP); to = (0, 1.2, .3 * H if up else .7 * H)
    for s in (0, 1):
        if wall == "white": Q(n, wall, [[f[s], b[s], b[2], f[2]]], None, to)
        elif up: strips(n, wall, f[s], b[s], f[2], b[2], k[0], r, .012, .035, to)
        else: strips(n, wall, f[s], f[2], b[s], b[2], k[1], r, .012, .13, to)
    if not up: bx(n, "charcoal", f[0][0] - .05, f[1][0] + .05, Y0 - .004, Y0 + .02, H - .34, H - .12, "yz")
    Q(n, back, [[b[0], b[1], b[2], b[2]]], [bc], to); Q(n, floor, [[f[0], f[1], b[1], b[0]]], None, None, [0, 0, 1 if up else -1])
def deck(n, up, fl="oak", under="white"):
    """The upper floor, from the glass to the back wall."""
    z = F + .13; a = [wid(up, z - .02, .05) + .04, wid(up, z - .02, D) + .03]; b = [wid(up, z - .28, .05) + .04, wid(up, z - .28, D) + .03]; Q(n, fl, [[[-a[0], .05, z], [a[0], .05, z], [a[1], D, z], [-a[1], D, z]]], None, None, [0, 0, 1]); Q(n, under, [[[-b[0], 0, z - .28], [b[0], 0, z - .28], [b[1], D, z - .28], [-b[1], D, z - .28]]], None, None, [0, 0, -1])
def table(n, m, x, y, z, w, d, h=.74): soft(n, m, x - w, x + w, y - d, y + d, z + h - .04, z + h, .012); [bx(n, "steel_dark", x + s * (w - .14) - .02, x + s * (w - .14) + .02, y - d + .06, y + d - .06, z, z + h - .04, "xXy") for s in (-1, 1)]
def chair(n, m, x, y, z, s=1): bx(n, m, x - .21, x + .21, y - .21, y + .21, z + .41, z + .45, "xXyYZ"); q = y + s * .20; Q(n, m, [[[x - .21, q, z + .50], [x + .21, q, z + .50], [x + .18, q + s * .06, z + .86], [x - .18, q + s * .06, z + .86]]], None, None, [0, -s, 0]); [bx(n, "steel_dark", x + a - .012, x + a + .012, y - .19, y + .19, z, z + .41, "xXy") for a in (-.19, .19)]
def sofa(n, m, x, y, z, w, turn=0):
    def f(q): soft(q, m, -w, w, -.44, .42, .10, .43, .04); soft(q, m, -w, w, .20, .44, .36, .80, .05); [soft(q, m, s * w - .10, s * w + .10, -.45, .44, .10, .60, .04) for s in (-1, 1)]; soft(q, "fabric_warm" if m != "fabric_warm" else "fabric_dark", -w * .72, -w * .72 + .42, .04, .20, .43, .80, .05)
    moved(n, chain(T(x, y, z), R("z", turn)), f)
SPINES = np.array([(1, .9, .72), (.9, .35, .22), (.3, .42, .5), (.35, .45, .3), (.9, .7, .35), (.2, .2, .22), (.75, .72, .68), (.5, .16, .12)])
def shelf(n, x0, x1, y, z0, z1, r, m="cedar_dark", pitch=.36, full=.72):
    """A wall of books: boards, and books 2 to 5 cm thick in runs, some lying, some gaps with a bowl or nothing at all."""
    P, C = [], []; f = lambda a, b, yy, za, zb, g: (P.append([[a, yy, za], [b, yy, za], [b, yy, zb], [a, yy, zb]]), C.append(g))
    for z in np.arange(z0, z1 - .2, pitch):
        bx(n, m, x0, x1, y - .27, y, z - .025, z, "yzZ"); x = x0 + r.uniform(.0, .2)
        while x < x1 - .1:
            if r.random() > full: x += r.uniform(.12, .5); continue
            c = SPINES[r.integers(len(SPINES))]; run = min(r.integers(4, 13), int((x1 - x) / .04))
            if r.random() < .16: [f(x, min(x + r.uniform(.20, .27), x1), y - .24, z + i * .035, z + i * .035 + .031, SPINES[r.integers(len(SPINES))] * r.uniform(.3, 1.1)) for i in range(r.integers(2, 6))]; x += .30; continue
            h = r.uniform(.19, .29); same = r.random() < .4
            for _ in range(run): w = r.uniform(.020, .050); hh = h if same else h * r.uniform(.8, 1.1); f(x, x + w, y - (.23 if same else r.uniform(.20, .25)), z, z + min(hh, pitch - .05), (c if same else SPINES[r.integers(len(SPINES))]) * r.uniform(.35, 1.1)); x += w + .002
            x += r.uniform(.01, .06)
    Q(n, "white", P, C, None, [0, -1, 0]); bx(n, m, x0 - .03, x0, y - .28, y, z0 - .05, z1, "xXy"); bx(n, m, x1, x1 + .03, y - .28, y, z0 - .05, z1, "xXy")
ART = (("marble", "ceramic_blue", "redclay", "gold"), ("charcoal", "gold", "pale", "redclay"), ("celadon", "marble", "charcoal", "ceramic_blue"), ("redclay", "pale", "charcoal", "gold"), ("pale", "fabric_red", "ceramic_blue", "charcoal"))
def picture(n, x, y, z, w, h, r):
    """A painting: a ground, a horizon, two or three shapes."""
    p = ART[r.integers(len(ART))]; q = lambda m, d, *c: Q(n, m, [[[x + u * w, y - .026 - d, z + v * h] for u, v in c]], None, None, [0, -1, 0]); s = r.choice([-1, 1]); a, b, e = r.uniform(-.5, .1), r.uniform(-.2, .2), r.uniform(.3, .6); q(p[0], 0, (-1, -1), (1, -1), (1, 1), (-1, 1)); q(p[1], .002, (-1, -1), (1, -1), (1, a + b), (-1, a)); q(p[2], .004, (s * .1, a - .3), (s * .1 + e, a - .3), (s * .1 + e * .8, a + .8), (s * .1 + e * .2, a + .65)); q(p[3], .004, (-s * .55 - .16, .45), (-s * .55, .27), (-s * .55 + .16, .45), (-s * .55, .63)); bx(n, "charcoal", x - w - .03, x + w + .03, y - .024, y, z - h - .03, z + h + .03, "xXyzZ")
def screen(n, P, l="c"):
    """A lit screen shows a picture, not one white: sky, land, something warm in front. P(u, v): the point at u, v from 0 to 1."""
    [Q(n, light(K, e), [[P(*c) for c in q]], None, None, P(0, 0, 1)) for K, e, q in ((65, l, ((0, .58), (1, .46), (1, 1), (0, 1))), (40, chr(ord(l) - 1), ((0, 0), (1, 0), (1, .45), (0, .57))), (27, l, ((.52, .10), (.72, .10), (.70, .74), (.56, .70))))]
def door(n, x, y, z, w=.45, h=2.1): bx(n, "charcoal", x - w - .05, x + w + .05, y - .05, y - .01, z, z + h + .05, "xXyZ"); Q(n, "cedar_dark", [[[x - w, y - .058, z + .01], [x + w, y - .058, z + .01], [x + w, y - .058, z + h], [x - w, y - .058, z + h]]], None, None, [0, -1, 0]); bx(n, "brass", x + w - .12, x + w - .09, y - .09, y - .06, z + .98, z + 1.12, "xXyZz")
def telly(n, x, y, z, s, w=.62):
    """Someone watches a film: the set stands across the room, so one sees its thin edge and its light on the faces. s: the way it shines, +1 to the right."""
    c, q = np.cos(.25), np.sin(.25); xf = (np.array([[c, -s * -q, 0], [s * -q, c, 0], [0, 0, 1.]]), np.array([x, y, z])); moved(n, xf, lambda m: (bx(m, "charcoal", -.02, .02, -w, w, .52, 1.26, "xXyYZz"), screen(m, lambda u, v, d=0: np.array([s, 0, 0]) if d else np.array([s * (.026 + .004 * (.51 < u < .73 and .09 < v < .75)), -w + .02 + u * (2 * w - .04), .54 + v * .70]), "d"), soft(m, "cedar_dark", -.2, .2, -w - .15, w + .15, 0, .44, .015)))
def curtain(n, up, x0, x1, z0, z1, r, y=.27, m=SHEER):
    """Cloth in soft folds."""
    k = max(int(abs(x1 - x0) / .11), 4); x = np.linspace(x0, x1, k + 1); x[1:-1] += r.uniform(-.02, .02, k - 1); yy = y + .05 * np.sin(np.arange(k + 1) * 1.9 + r.uniform(0, 6)); e = H * (1 - (np.abs(x) + .24) / HW) if up else np.full(k + 1, 99.); zt = np.minimum(e, z1); zb = np.full(k + 1, z0) if up else np.maximum(H * (np.abs(x) + .26) / HW, z0); ok = zt > zb + .05; Q(n, m, [[[x[i], yy[i], zb[i]], [x[i + 1], yy[i + 1], zb[i + 1]], [x[i + 1], yy[i + 1], max(zt[i + 1], zb[i + 1])], [x[i], yy[i], max(zt[i], zb[i])]] for i in range(k) if ok[i] or ok[i + 1]], None, None, [0, -1, 0])
def bow(n, z, i=.17):
    """The closed point of a boat, creased like the bow of a ship: sheets with open joints and folded edges, a drip edge, a row of fixings."""
    w = hw(0, z) - i; tip = H * i / HW; j = tip + (z - tip) * .56; wj = hw(0, j) - i; y = lambda x, wz: -.17 * (1 - abs(x) / max(wz, .01)) - .0; g = .006; P = []; dr = []
    Q(n, "charcoal", [[[-w, .045, z], [w, .045, z], [0, .045, tip], [0, .045, tip]]], None, None, [0, -1, 0])
    for s in (-1, 1):
        a, b, c, d, e = [s * g, y(g, w), z], [s * w, .0, z], [s * (wj + .004), .0, j + g], [s * g, y(g, w) * wj / w, j + g], [s * g, y(g, w) * wj / w, j - g]; f = [s * (wj - .004), 0., j - g]; t = [s * g, -.0, tip + .02]; P += [[a, b, c, d], [e, f, t, t]]; dr += [[0, -1, 0]] * 2; k = lambda p, dy=.035: [p[0], p[1] + dy, p[2]]; P += [[a, d, k(d), k(a)], [d, c, k(c), k(d)], [e, f, k(f), k(e)]]; dr += [[-s, 0, 0], [0, 0, -1], [0, 0, 1]]
    Q(n, STEEL, P, None, None, np.array(dr)); c = [0, -.195, z + .006]; Q(n, STEEL, [q for s in (-1, 1) for q in ([[s * w, -.03, z + .006], c, [0, .30, z + .012], [s * w, .30, z + .012]], [[s * w, -.03, z + .006], c, [0, -.195, z - .03], [s * w, -.03, z - .03]])], None, None, np.tile([[0, 0, 1], [0, -1, 0]], (2, 1)))
    bolts(n, [[s * w * q, y(w * q, w) - .001, z - .08] for s in (-1, 1) for q in (.22, .55, .86)], [0, -1, 0], .013, .010)
def keel(n, r, zs, kind=0):
    """What lies in the point of a boat, under the floor: ferns (0), steps with cushions (1), a chest and a lamp (2)."""
    w = wid(0, zs, Y0) + .02; b = wid(0, zs, D); bow(n, zs + .03); top = F - .15
    Q(n, "soil" if kind == 0 else "cedar", [[[-w, Y0, zs], [w, Y0, zs], [b, D, zs], [-b, D, zs]]], None, None, [0, 0, 1])
    if kind == 0: [tuft(n, x, r.uniform(.3, .6), zs, r.uniform(.6, .95), 9, r, .040, .8, y0=.15) for x in np.linspace(-w * .8, w * .8, 4)]
    if kind == 1:
        for i, z in enumerate((zs + .02, zs + .44, zs + .86)): a = wid(0, z, Y0) + .02; bx(n, "cedar", -a, a, Y0 + .02 + .42 * i, D, z - .08, z, "yZ"); soft(n, ["fabric_warm", "fabric_red", "fabric_dark"][i], -a * .7 + .5 * i, -a * .7 + .5 * i + .5, Y0 + .08 + .42 * i, Y0 + .48 + .42 * i, z, z + .12, .03)
        octa(n, light(27, "f"), [w * .5, .7, zs + .75], .09)
    if kind == 2: soft(n, "cedar", -w * .7, w * .5, .5, 1.1, zs, zs + .5, .02); lamp(n, 27, w * .72, .55, zs, .7, .10, "f"); tuft(n, -w * .3, .8, zs + .5, .5, 8, r, .04, y0=.15)
def loft(n, kind, r, K=30):      # under the ridge
    z = F + .13
    if kind == 0: soft(n, "white", -1.1, .55, .75, 1.65, z + .12, z + .36, .05); bx(n, "fabric_dark", -1.12, .2, .73, 1.67, z + .361, z + .37, "xXyZ"); soft(n, "white", .15, .52, .85, 1.5, z + .36, z + .48, .05); lamp(n, 27, .95, .9, z, .55, .10, "f")      # a bed, a small lamp
    if kind == 1: table(n, "cedar", -.1, .8, z, .62, .30); person(n, "p16", -.1, .86, z, 0, r); chair(n, "fabric_dark", -.1, 1.21, z); lamp(n, K, .38, .8, z + .74, .34, .09); shelf(n, -.75, .75, D - .55, z + .05, z + .8, r)      # a desk
    if kind == 2: tuft(n, -.7, .7, z + .3, .9, 11, r, .065, .8, 3, y0=.15); soft(n, "ceramic", -.86, -.54, .54, .86, z, z + .3, .03); soft(n, "cedar_dark", .1, 1.0, .9, 1.4, z, z + .45, .02)      # nobody up there
    if kind == 3: soft(n, "fabric_red", -.9, .3, .8, 1.5, z, z + .30, .06); person(n, "p15", -.35, .62, z - .14, 20, r); line(n, K, -.55, .55, 1.72, z + 1.55, "g", .025)      # a cushion and a book
def tent(n, kind, seed, glass=STREET):
    r = np.random.default_rng(seed); z = .13; top = F - .15; dbl = kind in (1, 2); wb = wid(1, z, D); K = {1: 27}.get(kind, 30)
    frame_(n, True); glaze(n, True, glass, seed, not dbl); shell(n, True, "white", {1: "cedar", 2: "oak", 4: "cedar_dark"}.get(kind, "oak"), {0: "white", 1: NUT, 3: "pale", 5: "pale", 8: "redclay"}.get(kind, "white"), r); dbl or deck(n, True)
    if kind == 0:      # a long table under three lanterns, the kitchen behind
        table(n, "cedar", -.35, .95, z, 1.35, .40); [chair(n, "fabric_dark", x, 1.55, z) for x in (-1.25, -.35, .55)]; [pend(n, K, x, .95, z + 1.55, top, .13) for x in (-1.2, -.35, .5)]; person(n, "p16", -1.25, 1.20, z, 6, r); person(n, "p1", 1.75, 1.0, z, 60, r); soft(n, "ceramic", -.9, 1.7, D - .55, D - .04, z, z + .90, .02); line(n, K, -.8, 1.0, D - .22, z + 1.62, "g", .02, "cedar_dark"); bx(n, "cedar_dark", -.85, 1.05, D - .30, D - .02, z + 1.64, z + 1.68, "yzZ"); loft(n, 0, r)
    if kind == 1:      # the reader: books up to the ridge, a ladder, one lamp
        shelf(n, -wb + .22, wb - .22, D - .02, z + .06, 1.60, r); shelf(n, -1.75, 1.75, D - .02, 1.60, 2.65, r); shelf(n, -.88, .88, D - .02, 2.65, 4.0, r); sofa(n, "fabric_dark", -.7, 1.35, z, .9); person(n, "p15", -.75, .95, z, 8, r); pend(n, K, .75, .95, z + 1.6, 4.6, .18); soft(n, "marble", .55, 1.1, .75, 1.2, z, z + .36); line(n, K, -1.6, 1.6, D - .34, 2.64, "g", .02, "cedar_dark"); pot(n, 2.9, .6, z, 1.1, r); [bx(n, "cedar_dark", -2.1 + s, -2.06 + s, 1.9, 1.94, z, 3.6, "xXy") for s in (0, .42)]; [bx(n, "cedar_dark", -2.1, -1.64, 1.9, 1.93, q, q + .03, "yZ") for q in np.arange(.5, 3.5, .34)]
    if kind == 2:      # the painter: two floors high, one great canvas
        table(n, "cedar", 2.0, .8, z, .5, .35); bx(n, "charcoal", -1.35, 1.35, 1.92, 1.98, .60, 3.1, "xXyZ"); q = r.uniform(size=(16, 4)); [Q(n, ["ceramic_blue", "redclay", "gold", "celadon", "marble", "fabric_red"][i % 6], [[[-1.25 + a * 1.8, 1.905 - .001 * i, .7 + b * 1.5], [-1.25 + a * 1.8 + .25 + c * .5, 1.905 - .001 * i, .7 + b * 1.5 + e * .3], [-1.25 + a * 1.8 + .25 + c * .4, 1.905 - .001 * i, .7 + b * 1.5 + .3 + e * .5], [-1.25 + a * 1.8, 1.905 - .001 * i, .7 + b * 1.5 + .35]]], None, None, [0, -1, 0]) for i, (a, b, c, e) in enumerate(q)]; person(n, "p0", .6, 1.35, z, 170, r); person(n, "p18", -2.4, .75, z, 220, r); line(n, 35, -1.0, 1.0, 1.15, 3.55, "g", .07, "charcoal"); [bx(n, "black", x - .004, x + .004, 1.15, 1.15, 3.55, 4.4, "y") for x in (-.7, .7)]; lamp(n, 30, 2.55, 1.0, z, 1.5, .17); pend(n, 30, -2.0, 1.2, z + 1.9, 3.0, .15); [lathe(n, m, [(.05, z + .74), (.05, z + .88), (0, z + .88)], 6, T(x, .8, 0)) for x, m in ((1.75, "redclay"), (1.95, "ceramic_blue"), (2.2, "gold"))]
    if kind == 3:      # curtains, a soft evening; someone still works upstairs
        curtain(n, True, -4.1, -1.3, z + .02, top - .06, r); curtain(n, True, 2.5, 4.1, z + .02, top - .06, r); sofa(n, "fabric_warm", .6, 1.5, z, .85); pend(n, K, -.7, 1.1, z + 1.55, top, .19); person(n, "p17", .75, 1.12, z, -8, r); person(n, "p19", -1.6, 1.3, z, 40, r); picture(n, .5, D, 1.75, .5, .35, r); soft(n, "marble", .1, .9, .55, .85, z, z + .34); line(n, K, -1.0, 1.0, D - .12, top - .02, "f", .03, None); loft(n, 1, r)
    if kind == 4:      # the pianist and one listener
        Q(n, "paint_dark", [[[-1.7, .7, z + .93], [-.3, 1.9, z + .93], [-.5, 1.9, z + 1.75], [-1.9, .8, z + 1.75]]], None, None, [1, -1, 0]); [soft(n, "paint_dark", x0, x1, y0, y1, z + .64, z + .92, .025) for y0, y1, x0, x1 in ((.7, 1.1, -1.7, -.1), (1.1, 1.5, -1.6, -.3), (1.5, 1.9, -1.4, -.6))]; [lathe(n, "paint_dark", [(.025, z), (.05, z + .62)], 6, T(x, y, 0)) for x, y in ((-1.6, .8), (-.25, .8), (-1.0, 1.75))]; bx(n, "ceramic", -.1, .08, .74, 1.06, z + .70, z + .735, "xyzZX"); person(n, "p16", .30, .9, z, -90, r); soft(n, "fabric_dark", .42, .86, .68, 1.12, z + .36, z + .45, .03); sofa(n, "fabric_red", 1.9, 1.35, z, .55); person(n, "p15", 1.85, .98, z, 30, r); pend(n, K, -.5, 1.2, z + 1.85, top, .20); lamp(n, 27, 2.75, .9, z, 1.35, .12); picture(n, .1, D, 1.75, .4, .5, r); loft(n, 2, r)
    if kind == 5: telly(n, -2.35, .95, z, 1); sofa(n, "fabric_dark", .0, 1.5, z, .95, 14); person(n, "p17", -.35, 1.05, z, -28, r); person(n, "p16", .55, 1.2, z, -34, r); lamp(n, 27, 1.75, 1.25, z, 1.4, .13); door(n, .9, D, z); pot(n, 2.9, .6, z, .9, r); curtain(n, True, 2.2, 4.1, z + .02, top - .06, r); loft(n, 2, r)
    if kind == 8: telly(n, 2.3, 1.0, z, -1, .55); sofa(n, "fabric_warm", -.3, 1.45, z, .8, -14); person(n, "p15", -.2, 1.0, z, 26, r); table(n, "cedar", -2.2, .9, z, .5, .4); chair(n, "fabric_red", -2.2, 1.5, z); pend(n, 27, -2.2, .9, z + 1.4, 2.3, .14); picture(n, -.9, D, 1.7, .35, .45, r); shelf(n, .2, 1.5, D - .02, z + .5, 1.7, r); loft(n, 3, r)
    if kind == 6: curtain(n, True, -4.1, 1.2, z + .02, top - .06, r); sofa(n, "fabric_dark", .8, 1.5, z, .8); loft(n, 1 if glass == STREET else 0, r, 27)
    if kind == 7: curtain(n, True, *((-4.1, -2.0) if glass == STREET else (.8, 4.1)), z + .02, top - .06, r); table(n, "white", -.8, 1.1, z, 1.0, .4); [chair(n, "fabric_dark", x, 1.65, z) for x in (-1.3, -.4)]; pot(n, 2.7, .7, z, 1.2, r); loft(n, 2, r)
def boat(n, kind, seed, glass=STREET):
    r = np.random.default_rng(seed); K = {1: 27, 4: 27}.get(kind, 30); z = F + .13; zk = 1.30; top = H - .33; b = wid(0, z, D)
    frame_(n, False); glaze(n, False, glass, seed, True, zk + .05); shell(n, False, "white" if kind in (3, 8) else ASH, "white", {0: "white", 1: NUT, 2: "pale", 3: "pale", 5: ASH, 8: "celadon"}.get(kind, ASH), r); deck(n, False); keel(n, r, zk, {1: 1, 5: 1, 0: 2, 4: 2}.get(kind, 0))
    if kind == 0:      # dinner
        table(n, "cedar", 0, 1.10, z, .95, .40); [chair(n, "fabric_dark", x, 1.75, z) for x in (-.5, .45)]; [pend(n, K, x, 1.10, z + 1.45, top, .14) for x in (-.55, .55)]; person(n, "p16", -.5, 1.40, z, 0, r); person(n, "p17", .45, 1.40, z, 10, r); picture(n, -1.2, D, z + 1.75, .35, .45, r); person(n, "p19", 1.65, .85, z, 70, r); shelf(n, .9, 1.9, D - .02, z + 1.45, z + 2.3, r)
    if kind == 1:      # the cabin full of books
        shelf(n, -b - .1, b + .1, D - .02, z + .1, z + 1.2, r); shelf(n, -b - .75, b + .75, D - .02, z + 1.25, z + 2.45, r); pend(n, K, -.55, 1.1, z + 1.55, top, .17); sofa(n, "fabric_warm", .45, 1.45, z, .65); person(n, "p15", .4, 1.05, z, 12, r); line(n, K, -1.5, 1.5, D - .36, top - .02, "f", .03, "cedar_dark")
    if kind == 2:      # the winter garden
        [pot(n, x, y, z, s, r, k) for x, y, s, k in ((-1.3, .9, 1.5, 15), (.9, 1.5, 1.8, 17), (-.2, 1.9, 1.2, 12), (1.75, .7, 1.0, 12))]; [pend(n, K, x, y, q, top, .12) for x, y, q in ((-.6, 1.5, z + 1.9), (.5, 1.1, z + 1.55), (1.6, 1.6, z + 2.1))]; person(n, "p20", .15, .85, z, 150, r); [tuft(n, x, .5, top - .25, .8, 10, r, .045, 1.7, y0=.15) for x in (-2.6, -1.4, 2.4)]
    if kind == 3:      # the lounge, half a curtain
        sofa(n, "fabric_red", -.2, 1.5, z, .9); curtain(n, False, .8, 3.9, F + .2, top - .02, r); lamp(n, K, -1.55, .95, z, 1.3, .17); person(n, "p17", -.45, 1.12, z, 0, r); line(n, K, -1.5, 1.5, D - .12, top - .02, "g", .03, None); picture(n, .1, D, z + 1.65, .7, .40, r); soft(n, "marble", -.5, .35, .45, .80, z, z + .34)
    if kind == 4:      # a bed in the bow, someone still reading
        soft(n, "cedar", -1.25, .35, .95, D - .05, z, z + .30, .02); soft(n, "white", -1.2, .3, .97, D - .1, z + .30, z + .50, .05); bx(n, "fabric_dark", -1.22, .32, .95, 1.6, z + .505, z + .515, "xXyZ"); [soft(n, "white", x, x + .62, D - .5, D - .14, z + .5, z + .66, .05) for x in (-1.15, -.4)]; lamp(n, K, .85, 1.6, z + .5, .42, .13); soft(n, "cedar_dark", .6, 1.1, 1.4, 1.85, z, z + .5); person(n, "p15", -.55, .92, z + .06, 8, r); curtain(n, False, 1.5, 4.0, F + .2, top - .02, r); picture(n, -.4, D, z + 1.85, .9, .35, r); lamp(n, K, -1.75, 1.3, z, 1.35, .12)
    if kind == 5:      # tea before a paper screen
        w = 1.5; qs = (z + .35, z + 1.05, z + 1.75); Q(n, light(K, "c"), [[[x + .02, D - .09, q + .02], [x + .73, D - .09, q + .02], [x + .73, D - .09, q + .68], [x + .02, D - .09, q + .68]] for x in np.arange(-w, w - .1, .75) for q in qs], None, None, [0, -1, 0]); [bx(n, "cedar_dark", x - .015, x + .015, D - .13, D - .06, z, z + 2.45, "xXy") for x in np.arange(-w, w + .1, .75)]; [bx(n, "cedar_dark", -w, w, D - .13, D - .06, q - .015, q + .015, "yzZ") for q in (*qs, z + 2.45)]; soft(n, "cedar", -.6, .6, .85, 1.35, z, z + .34); pend(n, 27, 0, 1.1, z + 1.55, top, .14); person(n, "p16", -1.15, 1.1, z - .12, 82, r); person(n, "p15", 1.15, 1.15, z - .12, -82, r); [soft(n, "fabric_dark", x - .3, x + .3, .8, 1.4, z, z + .32, .05) for x in (-1.45, 1.45)]; pot(n, 2.0, .8, z, .7, r)
    if kind == 8: telly(n, -1.55, .95, z, 1, .55); sofa(n, "fabric_dark", .3, 1.45, z, .8, 12); person(n, "p16", .1, 1.08, z, -25, r); lamp(n, 27, 1.5, 1.3, z, 1.35, .13); pot(n, 1.9, .7, z, .9, r); curtain(n, False, 1.6, 4.0, F + .2, top - .02, r); picture(n, .2, D, z + 1.7, .5, .35, r)
    if kind == 6: curtain(n, False, -3.9, .8, F + .2, top - .02, r); table(n, "cedar", .8, 1.3, z, .6, .4); lamp(n, 27, .9, 1.2, z + .74, .36, .11, "f")
    if kind == 7: shelf(n, -.9, .9, D - .02, z + .1, z + 2.0, r, full=.5); table(n, "cedar", .4, 1.2, z, .8, .4); [chair(n, "fabric_dark", x, 1.75, z) for x in (0, .8)]; curtain(n, False, *((2.0, 3.9) if glass == STREET else (-3.9, -1.2)), F + .2, top - .02, r)
# offices: 3.9 m floors, neutral white, long lamps under the ceiling
def desk(n, x, y, z, w=.72, m="white"): table(n, m, x, y, z, w, .38); bx(n, "blackstone", x - .30, x + .28, y + .02, y + .045, z + .84, z + 1.20, "xXyYZ"); bx(n, "steel_dark", x - .03, x + .01, y + .045, y + .07, z + .74, z + 1.0, "xXY")
def rows(n, K, xs, y0, y1, z, l="g"): Q(n, light(K, l), [[[x - .028, y0, z], [x + .028, y0, z], [x + .028, y1, z], [x - .028, y1, z]] for x in xs], None, None, [0, 0, -1]); [bx(n, "steel_dark", x - .04, x + .04, y0 - .02, y1 + .02, z + .004, z + .06, "xXy") for x in xs]
def studio(n, kind, seed, glass=STREET):      # an office behind a tent
    r = np.random.default_rng(seed); z = .13; zl = F + .13; top = F - .15; dbl = kind in (2, 4); frame_(n, True); glaze(n, True, glass, seed, not dbl); shell(n, True, "white", "conc" if kind != 4 else "oak", ["white", "pale", "white", "white", "white", "pale", "white"][kind], r); dbl or deck(n, True, "conc")
    if kind == 0: [desk(n, x, .95, z) for x in (-1.75, 0, 1.75)]; [chair(n, "fabric_dark", x, 1.6, z) for x in (-1.75, 0, 1.75)]; person(n, "p16", -1.75, 1.25, z, 4, r); person(n, "p19", .85, 1.8, z, 200, r); rows(n, 50, (-1.5, 0, 1.5), .35, 2.1, top - .10); picture(n, -.4, D, 1.9, .8, .5, r); door(n, 1.5, D, z); table(n, "white", 0, 1.0, zl, .8, .4); [chair(n, "fabric_dark", x, 1.6, zl) for x in (-.4, .4)]; person(n, "p0", .95, .8, zl, 30, r); line(n, 50, -.9, .9, 1.0, zl + 1.9, "g", .03, None)
    if kind == 1: [desk(n, x, 1.0, z, .7, "cedar") for x in (-2.0, .3)]; [chair(n, "fabric_red", x, 1.6, z) for x in (-2.0, .3)]; person(n, "p16", .3, 1.25, z, -6, r); shelf(n, -2.0, .2, D - .02, z + .1, 2.4, r, "white"); rows(n, 50, (-1.9, -.65, .6, 1.85), .5, 2.0, top - .10); pot(n, 2.9, .6, z, 1.3, r); person(n, "p20", 1.7, 1.2, z, 60, r); desk(n, -.2, .9, zl, .6); lamp(n, 35, .25, .9, zl + .74, .36, .10)
    if kind == 2:      # the library of the house, two floors high
        shelf(n, -2.4, 2.4, D - .02, z + .1, 2.3, r, "white"); shelf(n, -1.35, 1.35, D - .02, 2.65, 4.1, r, "white"); table(n, "cedar", 0, .95, z, 2.0, .42); [chair(n, "fabric_dark", x, 1.6, z) for x in (-1.4, -.3, .8)]; person(n, "p15", -1.4, 1.25, z, 6, r); person(n, "p1", 2.2, 1.35, z, 150, r); [pend(n, 35, x, .95, 3.0 + abs(x) * -.25, 5.6 - abs(x), .17) for x in (-1.3, 0, 1.3)]; line(n, 50, -2.2, 2.2, D - .34, 2.42, "g", .025, "white")
    if kind == 3:      # models on the tables
        table(n, "white", -.7, 1.0, z, 1.5, .5); [soft(n, "cedar", x - w, x + w, 1.0 - w, 1.0 + w, z + .74, z + .74 + h, .004) for x, w, h in ((-1.7, .10, .55), (-1.35, .12, .30), (-.9, .08, .75), (-.5, .14, .22), (0, .10, .45))]; person(n, "p0", .95, 1.3, z, 80, r); person(n, "p18", -2.35, 1.25, z, -70, r); rows(n, 50, (-1.8, -.6, .6, 1.8), .4, 2.1, top - .10); picture(n, .1, D, 1.9, 1.1, .6, r); soft(n, "fabric_dark", -.8, .5, .9, 1.6, zl, zl + .42, .05); line(n, 50, -.9, .9, 1.7, zl + 1.7, "g", .025, None); person(n, "p16", -.2, .82, zl, 0, r)
    if kind == 4:      # the practice room: dancers before a mirror
        wb = wid(1, z, D); Q(n, "mirror_sat", [[[-wb + .2, D - .04, z + .1], [wb - .2, D - .04, z + .1], [wb - .2 - 1.2, D - .04, z + 2.3], [-wb + .2 + 1.2, D - .04, z + 2.3]]], None, None, [0, -1, 0]); bx(n, "cedar", -wb + .5, wb - .5, D - .22, D - .17, z + 1.0, z + 1.05, "yzZ"); [person(n, w, x, y, z, a, r) for w, x, y, a in (("p18", -1.7, 1.0, 150), ("p18", -.2, 1.5, 215), ("p18", 1.5, .9, 170))]; rows(n, 50, (-1.4, 0, 1.4), .5, 2.1, 3.7); [bx(n, "steel_dark", -2.3 + a, 2.3 - a, y, y + .05, 3.77, 3.82, "yzZ") for y, a in ((.6, 0), (2.0, .9))]
    if kind in (5, 6): [desk(n, x, .95, z) for x in (-1.2, 1.2)]; [chair(n, "fabric_dark", x, 1.6, z) for x in (-1.2, 1.2)]; soft(n, "charcoal", -.4, .4, 1.9, 2.3, z, z + 1.5, .01); kind == 5 and curtain(n, True, -4.1, -1.6, z + .02, top - .06, r)
def office(n, kind, seed, glass=STREET):      # and behind a boat
    r = np.random.default_rng(seed); z = F + .13; zk = 1.65; top = H - .33; frame_(n, False); glaze(n, False, glass, seed, True, zk + .05); shell(n, False, "white", "white", ["white", "pale", "white", "white", ASH, "pale", "white"][kind], r); deck(n, False, "conc"); keel(n, r, zk, 0 if kind in (0, 2, 4, 5) else 2)
    if kind == 0: [desk(n, x, .95, z) for x in (-.9, .9)]; [chair(n, "fabric_dark", x, 1.6, z) for x in (-.9, .9)]; person(n, "p16", -.9, 1.25, z, 4, r); person(n, "p1", 2.0, 1.1, z, 60, r); rows(n, 50, (-1.8, -.6, .6, 1.8), .4, 2.1, top - .10); shelf(n, -1.6, .6, D - .02, z + 1.5, z + 2.5, r, "white")
    if kind == 1: table(n, "cedar", 0, 1.1, z, 1.5, .45); [chair(n, "fabric_dark", x, 1.8, z) for x in (-1.0, 0, 1.0)]; person(n, "p17", -1.0, 1.45, z, 10, r); person(n, "p19", 1.9, 1.3, z, 90, r); rows(n, 50, (-1.2, 0, 1.2), .4, 2.1, top - .10); screen(n, lambda u, v, d=0: np.array([0, -1, 0]) if d else np.array([-.75 + 1.5 * u, D - .05 - .004 * (.51 < u < .73 and .09 < v < .75), z + 1.2 + .85 * v])); bx(n, "charcoal", -.79, .79, D - .045, D, z + 1.16, z + 2.09, "xXyzZ")
    if kind == 2: desk(n, -.6, 1.0, z, .8, "cedar"); person(n, "p16", -.6, 1.25, z, 0, r); chair(n, "fabric_dark", -.6, 1.6, z); lamp(n, 35, .0, 1.0, z + .74, .42, .11); line(n, 50, -2.6, 2.6, D - .14, top - .02, "g", .03, None); pot(n, 1.7, .8, z, 1.2, r); picture(n, .9, D, z + 1.8, .6, .4, r)
    if kind == 3: [desk(n, x, 1.0, z, .62, "cedar") for x in (-1.5, 0, 1.5)]; [chair(n, "fabric_red", x, 1.6, z) for x in (-1.5, 0, 1.5)]; person(n, "p20", .75, 1.7, z, 190, r); rows(n, 50, (-2.1, -.7, .7, 2.1), .4, 2.1, top - .10); picture(n, -.5, D, z + 1.9, 1.0, .5, r)
    if kind == 4: sofa(n, "fabric_warm", -.6, 1.55, z, .9); person(n, "p15", -.8, 1.15, z, 10, r); soft(n, "marble", -.9, .1, .5, .9, z, z + .35); pot(n, 1.5, 1.2, z, 1.6, r, 12); line(n, 50, -2.4, 2.4, D - .14, top - .02, "g", .035, None); lamp(n, 30, .9, 1.6, z, 1.5, .15); picture(n, -.5, D, z + 1.75, .7, .45, r)
    if kind in (5, 6): [desk(n, x, .95, z) for x in (-1.0, .9)]; shelf(n, -1.2, 1.2, D - .02, z + .1, z + 1.9, r, "white", full=.4); kind == 6 and curtain(n, False, 1.2, 4.0, F + .2, top - .02, r)
def louvre(n, up):
    """Plant rooms: steel blades, black behind."""
    frame_(n, up); z = np.arange(.28, H - .25, .24); w = hw(up, z) - .16; k = w > .12; z, w = z[k], w[k]; o = np.ones(len(z)); Q(n, "steel_dark", np.stack([np.c_[-w, .0 * o, z + .02], np.c_[w, 0 * o, z + .02], np.c_[w, .15 * o, z + .16], np.c_[-w, .15 * o, z + .16]], 1), None, None, [0, -.5, 1]); Q(n, STEEL, np.stack([np.c_[-w, 0 * o, z - .01], np.c_[w, 0 * o, z - .01], np.c_[w, 0 * o, z + .02], np.c_[-w, 0 * o, z + .02]], 1), None, None, [0, -1, 0]); t = tri(up, .13); Q(n, "black", [[[*q] for q in np.c_[t[:, 0], np.full(3, .157), t[:, 1]][[0, 1, 2, 2]]]], None, None, [0, -1, 0])
    for x in (-1.5, 1.5): e = H * (1 - abs(x) / HW) if up else H * abs(x) / HW; bx(n, "steel_dark", x - .035, x + .035, -.06, .02, *((.16, e - .2) if up else (e + .2, H - .16)), "xXy")
def ring3(n, m, up, y, d0, d1, dr): a, b = tri(up, d0), tri(up, d1); Q(n, m, [[[a[i][0], y, a[i][1]], [a[j][0], y, a[j][1]], [b[j][0], y, b[j][1]], [b[i][0], y, b[i][1]]] for i, j in ((0, 1), (1, 2), (2, 0))], None, None, dr)
def petal(n, up):
    """The open crown: a star folded from the sheet, white outside, gold inside, closed to the frame all round; its lamps lie in a trough on the lower bar, one looks into them from nowhere."""
    frame_(n, up, loop=LOOP[:4] + [(.165, .20)], inner=STEEL); ring3(n, GILT, up, .20 if up else .212, -.03, .165, [0, 1, 0]); ring3(n, STEEL, up, .13, .16, .33, [0, -1, 0]); ring3(n, GILT, up, .22, .16, .33, [0, 1, 0])
    t = tri(up, .325); m3 = (t + np.roll(t, -1, 0)) / 2; c = t.mean(0); v = lambda q, y: np.array([q[0], y, q[1]]); P = []
    for i in range(3): P += [[v(c, .62), v(t[i], .14), v(m3[i], .30), v(m3[i], .30)], [v(c, .62), v(m3[i], .30), v(t[(i + 1) % 3], .14), v(t[(i + 1) % 3], .14)]]
    for i in range(3): e = [v(t[i], .14), v(m3[i], .30), v(t[(i + 1) % 3], .14)]; P.append([*e, e[2]])
    P = np.array(P); Q(n, GILT, P + [0, .08, 0], None, None, [0, 1, 0]); Q(n, STEEL, P - [0, .02, 0], None, None, [0, -1, 0])
    z, w = (.16, 2.95) if up else (1.35, .60); a, b = .44, .80; bx(n, GILT, -w - .1, w + .1, .14, b, z, z + .05, "xXyYzZ"); bx(n, GILT, -w - .1, w + .1, b - .02, b, z + .05, z + .34, "yY"); bx(n, GILT, -w - .1, w + .1, b - .22, b, z + .34, z + .36, "yYzZ"); bx(n, GILT, -w - .1, w + .1, a - .02, a, z + .05, z + .13, "yYZ"); [bx(n, GILT, x - .012, x + .012, a, b, z, z + .355, "xXy") for x in (-w - .09, w + .09)]; k = max(round(2 * w / 1.45), 1); e = np.linspace(-w, w, k + 1); Q(n, light(30, "g"), [[[x0 + .03, a + .06, z + .06], [x1 - .03, a + .06, z + .06], [x1 - .03, a + .24, z + .12], [x0 + .03, a + .24, z + .12]] for x0, x1 in zip(e[:-1], e[1:])], None, None, [0, -.4, 1])
# ---------------------------------------------------------------- the valley: gold leaf in pleats
def pleat(n, m, p00, p01, p10, p11, nu, nv, h, to):
    """A wall folded like a map (Miura): u runs from p0. to p1., v from p.0 to p.1. Flat facets, each with its own tone."""
    p00, p01, p10, p11 = [np.asarray(q, float) for q in (p00, p01, p10, p11)]; to = np.asarray(to, float); u, v = np.linspace(0, 1, nu + 1), np.linspace(0, 1, nv + 1); i, j = np.meshgrid(np.arange(nu + 1), np.arange(nv + 1), indexing="ij"); ins = (i > 0) & (i < nu); U = u[i] + ins * ((j % 2) - .5) * .80 / nu; V = v[j]; P = (p00 * ((1 - U) * (1 - V))[..., None] + p10 * (U * (1 - V))[..., None] + p01 * ((1 - U) * V)[..., None] + p11 * (U * V)[..., None]); g = nrm(np.cross(p10 - p00, p01 - p00)); g = g if g @ (to - P.mean((0, 1))) > 0 else -g; P = P + g * (h * (i % 2) * ins * np.minimum(j, 1))[..., None]
    q = np.stack([P[:-1, :-1], P[1:, :-1], P[1:, 1:], P[:-1, 1:]], 2).reshape(-1, 4, 3); r = np.random.default_rng(5); t = r.uniform(.90, 1.08, len(q)); Q(n, m, q, np.stack([t, t * .99, t * .97, r.uniform(.8, 1.2, len(q))], 1), to)
def fold(n, up, d=5.6, tap=.36, lip=.18, nu=12, nv=5, K=35, l="g", keel_=1.9):
    """One half of an open diamond: point up above the valley, point down below it. The frame turns inwards as a white lip of steel; 18 cm behind it lie the lamps, and they shine along the gold."""
    frame_(n, up, sides=(1, 2), loop=LOOP[:4] + [(.165, .06)], inner=STEEL); f, b = edges(up, .10, d, tap, .17, 0.0, H); c = np.array([0, 1.5, H * (.35 if up else .65)]); m = tri(up).mean(0)
    for s in (0, 1): pleat(n, GOLD, f[s], b[s], f[2], b[2], nu, nv, .15, c)
    pleat(n, GOLD, b[0], b[1], [-.02, d, b[2][2]], [.02, d, b[2][2]], 10, 6, .11, c)
    p = lambda i, j, t, e, y: (lambda q: np.array([q[0], y, q[1]]))(tri(up, e)[i] * (1 - t) + tri(up, e)[j] * t)
    for i, j in ((1, 2), (0, 2)):
        o = nrm(m - (tri(up)[i] + tri(up)[j]) / 2); Q(n, STEEL, [[p(i, j, 0, .165, .06), p(i, j, 1, .165, .06), p(i, j, 1, .165 + lip, .06), p(i, j, 0, .165 + lip, .06)], [p(i, j, 0, .165 + lip, .06), p(i, j, 1, .165 + lip, .06), p(i, j, 1, .165 + lip, .09), p(i, j, 0, .165 + lip, .09)]], None, None, np.array([[0, -1, 0], [o[0], 0, o[1]]]))
        Q(n, light(K, l), [[p(i, j, t0, .27, .24), p(i, j, t1, .27, .24), p(i, j, t1, .315, .24), p(i, j, t0, .315, .24)] for t0, t1 in ((.10, .46), (.48, .84))], None, None, [0, 1, 0]); Q(n, STEEL, [[p(i, j, .09, .25, .215), p(i, j, .85, .25, .215), p(i, j, .85, .335, .215), p(i, j, .09, .335, .215)], [p(i, j, 0, -.03, .135 if up else .147), p(i, j, 1, -.03, .135 if up else .147), p(i, j, 1, .17, .135 if up else .147), p(i, j, 0, .17, .135 if up else .147)]], None, None, [0, -1, 0])
    if not up:
        zs = keel_; w = hw(0, zs) - .17; r = np.random.default_rng(8); bow(n, zs + .05); a = max(w - (d - .1) * tap, .02); Q(n, "soil", [[[-w + .05, .28, zs], [w - .05, .28, zs], [a, d, zs], [-a, d, zs]]], None, None, [0, 0, 1]); [tuft(n, x, y, zs, .55 * h_, 11, r, .034, .9) for x, y, h_ in ((-.8, .5, 1.0), (-.3, .95, 1.3), (.45, .6, 1.1), (.85, 1.0, .9), (.1, 1.5, 1.5))]; Q(n, light(K, "g"), [[[-.75, .34, zs + .03], [.75, .34, zs + .03], [.75, .38, zs + .03], [-.75, .38, zs + .03]]], None, None, [0, .3, 1])
def gallery(n, y0, y1, z, w, tap, r, doors=3, lamps=True):
    """A cedar gallery across the back of the opening, glass rail, lit doors of paper. w: half its width at the front."""
    a, b = w, w - (y1 - y0) * tap; Q(n, "cedar", [[[-a, y0, z], [a, y0, z], [b, y1, z], [-b, y1, z]]], None, None, [0, 0, 1]); Q(n, "cedar_dark", [[[-a, y0, z - .26], [a, y0, z - .26], [b, y1, z - .26], [-b, y1, z - .26]]], None, None, [0, 0, -1]); bx(n, STEEL, -a, a, y0 - .02, y0, z - .28, z + .03, "yzZ"); Q(n, "f_clear", [[[-a, y0 + .05, z + .05], [a, y0 + .05, z + .05], [a, y0 + .05, z + 1.02], [-a, y0 + .05, z + 1.02]]], None, None, [0, -1, 0]); bx(n, STEEL, -a, a, y0 + .025, y0 + .075, z + 1.05, z + 1.09, "yYzZ"); [bx(n, STEEL, x - .012, x + .012, y0 + .03, y0 + .07, z, z + 1.05, "xXyY") for x in np.linspace(-a + .1, a - .1, max(3, int(a / .6)))]
    if lamps: Q(n, light(27, "g"), [[[x - .9, y0 + .35, z - .27], [x + .9, y0 + .35, z - .27], [x + .9, y0 + .40, z - .27], [x - .9, y0 + .40, z - .27]] for x in ((-a * .5, a * .5) if a > 2.2 else (0,))], None, None, [0, 0, -1])
    if doors:
        k = doors; w = k * .60; bx(n, "charcoal", -w - .08, w + .08, y1 - .14, y1 - .02, z, z + 2.3, "xXyZ"); X = (np.arange(k) - (k - 1) / 2) * 1.2; Q(n, "L27c", [[[x - .54, y1 - .146, z + .06], [x + .54, y1 - .146, z + .06], [x + .54, y1 - .146, z + 2.22], [x - .54, y1 - .146, z + 2.22]] for x in X], None, None, [0, -1, 0]); [bx(n, "charcoal", x + e - .012, x + e + .012, y1 - .17, y1 - .147, z + .06, z + 2.22, "xXy") for x in X for e in (-.18, .18)]; [bx(n, "charcoal", -w, w, y1 - .168, y1 - .147, z + q, z + q + .024, "yzZ") for q in (.57, 1.12, 1.67)]
def bench(n, x, y, z, w=.8): [soft(n, "cedar", x - w, x + w, y + i * .14 - .06, y + i * .14 + .06, z + .41, z + .45, .008) for i in range(3)]; [bx(n, "steel_dark", x + s * (w - .2) - .03, x + s * (w - .2) + .03, y - .04, y + .32, z, z + .41, "xXyY") for s in (-1, 1)]
def garden(n, kind):      # what happens in an open diamond; origin in the middle of the valley, level
    r = np.random.default_rng(kind + 1); gallery(n, 3.55, 5.5, .06, 2.85, .36, r, 3 if kind == 0 else 0); bench(n, -1.3 if kind == 0 else .9, 4.6, .06, .7)
    if kind: shelf(n, -1.7, 1.7, 5.42, .12, 2.2, r); line(n, 27, -1.5, 1.5, 5.05, 2.34, "g", .025, "cedar_dark")
    [pend(n, 27, x, 1.9 + .3 * i, q, 5.2 - abs(x), .17) for i, (x, q) in enumerate(((-.95, 2.35), (.15, 3.3), (.95, 2.0)) if kind == 0 else ((-.6, 3.0), (.75, 2.5)))]
def stair(n):
    """Offices tower, between two gardens of the golden strip: the public stair, four flights, a landing at every half floor."""
    q = 3.9 / 2; k = 11; X0, X1 = -1.45, 1.6; g = lambda i: (X0, X1) if i % 2 == 0 else (X1, X0)
    for i in range(4):
        z0 = -3.9 + i * q; xa, xb = g(i); y0 = 1.75 + 1.15 * (i % 2); y1 = y0 + 1.05; x = np.linspace(xa, xb, k + 1); z = z0 + np.arange(k + 1) * q / k; s = np.sign(xb - xa)
        Q(n, "cedar", [[[x[j], y0, z[j + 1]], [x[j + 1], y0, z[j + 1]], [x[j + 1], y1, z[j + 1]], [x[j], y1, z[j + 1]]] for j in range(k)], None, None, [0, 0, 1]); Q(n, "cedar_dark", [[[x[j], y0, z[j]], [x[j], y1, z[j]], [x[j], y1, z[j + 1]], [x[j], y0, z[j + 1]]] for j in range(k)], None, None, [-s, 0, 0]); Q(n, "white", [[[xa, y0, z0 - .22], [xb, y0, z0 + q - .22], [xb, y1, z0 + q - .22], [xa, y1, z0 - .22]]], None, None, [0, 0, -1])
        for y, e in ((y0, -1), (y1, 1)): Q(n, STEEL, [[[xa, y + e * .03, z0 - .24], [xb, y + e * .03, z0 + q - .24], [xb, y + e * .03, z0 + q + .20], [xa, y + e * .03, z0 + .20]]], None, None, [0, e, 0])
        Q(n, "f_clear", [[[xa, y0 - .02, z0 + .24], [xb, y0 - .02, z0 + q + .24], [xb, y0 - .02, z0 + q + 1.0], [xa, y0 - .02, z0 + 1.0]]], None, None, [0, -1, 0]); tube(n, STEEL, [[xa, y0 - .02, z0 + 1.04], [xb, y0 - .02, z0 + q + 1.04]], .025, 5); Q(n, light(27, "g"), [[[xa + s * .3, y0 + .20, z0 - .235 + .3 * q / abs(xb - xa)], [xb - s * .3, y0 + .20, z0 + q - .235 - .3 * q / abs(xb - xa)], [xb - s * .3, y0 + .24, z0 + q - .235 - .3 * q / abs(xb - xa)], [xa + s * .3, y0 + .24, z0 - .235 + .3 * q / abs(xb - xa)]]], None, None, [0, 0, -1])
    for i in range(5): z0 = -3.9 + i * q; x0, x1 = (X0 - 1.0, X0) if i % 2 == 0 else (X1, X1 + 1.0); bx(n, "cedar", x0, x1, 1.75, 3.95, z0 - .02, z0 + .001, "Z"); bx(n, STEEL, x0, x1, 1.72, 3.98, z0 - .22, z0, "xXyYz"); Q(n, "f_clear", [[[x0, 1.74, z0 + .05], [x1, 1.74, z0 + .05], [x1, 1.74, z0 + 1.0], [x0, 1.74, z0 + 1.0]]], None, None, [0, -1, 0]); bx(n, STEEL, x0, x1, 1.72, 1.76, z0 + 1.02, z0 + 1.06, "yYzZ")
    [pend(n, 27, x, y, z, 6.5 - abs(x) * 1.5, .16) for x, y, z in ((-.3, 1.2, 4.6), (.45, 1.5, 5.3))]
def crane(n, P, yaw, s):
    """Folded paper birds, nine triangles each."""
    v = np.array([[0, -.17, .02], [0, .17, .02], [.62, .10, .24], [-.62, .10, .24], [.07, 0, -.11], [-.07, 0, -.11], [0, -.60, .30], [0, .62, .34], [0, -.03, .05], [0, .03, .05], [0, -.74, .18]]); F_ = [(0, 1, 2), (1, 0, 3), (0, 4, 1), (1, 5, 0), (0, 6, 8), (1, 9, 7), (6, 10, 0), (4, 0, 5), (5, 1, 4)]; T_ = v[np.array(F_)][:, [0, 1, 2, 2]]
    for p, a, q in zip(P, np.radians(yaw), s): c, d = np.cos(a), np.sin(a); Q(n, "paper", T_ * q @ np.array([[c, d, 0], [-d, c, 0], [0, 0, 1.]]) + p)
def hall(n):
    """The great diamonds of the three-cornered tower, eight storeys: three galleries, a flock of paper cranes rising to the ridge. Level, origin in the middle of the valley, 8.2 m to either side."""
    r = np.random.default_rng(31); gallery(n, 3.6, 6.2, .06, 6.3, .45, r, 5); gallery(n, 3.4, 5.6, 6.2, 2.75, .5, r, 2); gallery(n, 3.2, 5.8, -6.2, 2.9, .5, r, 2); bench(n, -2.6, 4.9, .06, .9); bench(n, 3.0, 5.0, .06, .9)
    for x0, x1 in ((-6.9, -2.6), (2.6, 6.9)): soft(n, STEEL, x0, x1, 1.5, 2.9, -.6, .40, .02); Q(n, "soil", [[[x0 + .05, 1.55, .41], [x1 - .05, 1.55, .41], [x1 - .05, 2.85, .41], [x0 + .05, 2.85, .41]]], None, None, [0, 0, 1]); [tuft(n, x, r.uniform(1.8, 2.6), .4, r.uniform(.5, .9), 11, r, .036, .9) for x in np.linspace(x0 + .4, x1 - .4, 6)]; Q(n, light(30, "g"), [[[(x0 + x1) / 2 - .8, 1.62, .43], [(x0 + x1) / 2 + .8, 1.62, .43], [(x0 + x1) / 2 + .8, 1.66, .43], [(x0 + x1) / 2 - .8, 1.66, .43]]], None, None, [0, 0, 1])
    k = 40; t = (np.arange(k) + r.uniform(-.3, .3, k)) / k; a = t * 12.5 + 1; R_ = 2.7 * (1 - t) ** .7 + .35; crane(n, np.stack([np.cos(a) * R_ * 1.1, 2.7 + np.sin(a) * R_ * .62, -3.0 + 12.5 * t], 1), np.degrees(a) + 180 + r.uniform(-15, 15, k), r.uniform(.55, .95, k)); [pend(n, 27, x, 2.7, q, 9.5 - abs(x) * 1.3, .24) for x, q in ((-2.3, 3.6), (.2, 8.6), (2.0, 5.2), (-.9, 5.9))]
# ---------------------------------------------------------------- the mountains: blades of steel under a cap that hides their light, cast nodes with bolted joints, ring beams
BL = np.array([(-.50, -.22), (-.47, .03), (-.10, .31), (.10, .31), (.47, .03), (.50, -.22)]); BM = np.array([(-.40, -.30), (-.40, .14), (-.30, .33), (.30, .33), (.40, .14), (.40, -.30)]); GROOVE = np.array([(-.40, -.30), (-.40, .14), (-.30, .33), (-.045, .33), (-.045, .285), (.045, .285), (.045, .33), (.30, .33), (.40, .14), (.40, -.30)]); CORE = np.array([(-.30, -.20), (-.30, .18), (.30, .18), (.30, -.20)]); CAP = np.array([(-.18, .385), (-.18, .455), (-.155, .48), (.155, .48), (.18, .455), (.18, .385)])
def axes(d, out): d = nrm(d); v = nrm(out - (out @ d) * d); return d, np.cross(v, d), v
def fnorm(s): m = np.diff(s, axis=0); return nrm(np.stack([-m[:, 1], m[:, 0]], 1))
def bar(n, m, o, ax, sec, t0, t1, ch=.03, shrink=.95, ends=(True, True), back=False, C=None):
    """A length of a rolled section from t0 to t1 along ax[0], its ends chamfered; closed end faces if ch is 0."""
    d, u, v = ax; pt = lambda t, s=1.0: o + d * t + (sec[:, :1] * u + sec[:, 1:] * v) * s; f = fnorm(sec); fw = f[:, :1] * u + f[:, 1:] * v; R_ = [(pt(t0, shrink), 0)] * (ch > 0) + [(pt(t0 + ch), -.6), (pt(t1 - ch), 0)] + [(pt(t1, shrink), .6)] * (ch > 0); P, N_ = [], []
    for (a, _), (b, e) in zip(R_[:-1], R_[1:]): P.append(np.stack([a[:-1], a[1:], b[1:], b[:-1]], 1)); N_.append(fw + d * e)
    Q(n, m, np.concatenate(P), None if C is None else [C] * sum(len(q) for q in P), None, np.concatenate(N_))
    if back: a, b = pt(t0), pt(t1); Q(n, m, [[a[0], a[-1], b[-1], b[0]]], None, None, -v)
def off(sec, e): f = fnorm(sec); f = np.concatenate([f[:1], f, f[-1:]]); return sec + e * (f[:-1] + f[1:]) / (1 + (f[:-1] * f[1:]).sum(1))[:, None]
def flange(n, o, ax, sec, t, s, bolted=True):
    """An end plate 6 cm thick round a section; s: the side (-1 or 1 along the bar) of the joint at t on which it sits. Bolt heads on the side away from the joint."""
    d, u, v = ax; O = off(sec, .065); a, b = sorted((t + s * .007, t + s * .067)); bar(n, STEEL, o, ax, O, a, b, .008, .985); q = t + s * .067; w = lambda k, z=q: o + d * z + k[:, :1] * u + k[:, 1:] * v; i, e = w(sec), w(O); Q(n, STEEL, np.stack([i[:-1], i[1:], e[1:], e[:-1]], 1), None, None, d * s); j = w(sec * .98, t); k = w(O * .97, t); Q(n, "black", np.stack([j[:-1], j[1:], k[1:], k[:-1]], 1), None, None, d * s)
    if bolted: c = off(sec, .034); p = np.array([c[0] * .5 + c[1] * .5, *[c[1] * (1 - f) + c[2] * f for f in (.12, .5, .88)], *[c[4] * (1 - f) + c[3] * f for f in (.88, .5, .12)], c[4] * .5 + c[5] * .5]); bolts(n, w(p), d * s, .024, .030)
def curve2(a, da, b, db, tmax, m):
    """From a to b, leaving a along -da and arriving at b along db: the soft inner corner between two arms."""
    q = np.linalg.lstsq(np.stack([-da, db], 1), b - a, rcond=None)[0].clip(.1 * tmax, .9 * tmax); x = (a - da * q[0] + b - db * q[1]) / 2; u = np.linspace(0, 1, m + 1)[:, None]; return (1 - u) ** 2 * a + 2 * u * (1 - u) * x + u ** 2 * b
def skin(n, m, P, core, C=None):
    N_ = nrm(np.cross(np.gradient(P, axis=0), np.gradient(P, axis=1))); s = np.sign((N_ * (P - core)).sum()); grid(n, m, P, flip=s < 0, C=C)
def hub(n, arms, out, t0, rd=.34, vd=.52, m=6):
    """The casting: from every arm the section runs in, the edges flow into each other in soft corners, and all rise to one round face with a turned cover. arms: (axes, section)."""
    X = nrm(np.cross(UP3, out)); ang = [np.arctan2(a[0] @ UP3, a[0] @ X) % TAU for a, _ in arms]; arms = [arms[i] for i in np.argsort(ang)]; ang = np.sort(ang); k = len(arms); core = -out * .3; pt = lambda a, s, i: a[0] * t0 + a[1] * s[i, 0] + a[2] * s[i, 1]; circ_ = lambda t, r, h: out * h + r * (np.cos(t)[:, None] * X + np.sin(t)[:, None] * UP3); de = .20; r1 = rd + .06; edge = {}
    for i in range(k):
        (a, s), (b, q) = arms[i], arms[(i + 1) % k]; t = np.linspace(ang[i] + de, ang[(i + 1) % k] + TAU * (i == k - 1) - de, m + 1); R0, R1, R2 = [curve2(pt(a, s, e), a[0], pt(b, q, f), b[0], t0, m) for e, f in ((5, 0), (4, 1), (3, 2))]; R4 = circ_(t, r1, vd - .06); R3 = (R2 + R4) / 2 + out * .035; skin(n, STEEL, np.stack([R0, R1], 1), core); skin(n, STEEL, np.stack([R1, (R1 + R2) / 2 + nrm((R1 + R2) / 2 - core) * .012, R2], 1), core); skin(n, STEEL, np.stack([R2, R3, R4], 1), core); edge[i, 0] = (R2[0], R3[0], R4[0]); edge[(i + 1) % k, 1] = (R2[-1], R3[-1], R4[-1])
    for i in range(k): l, r_ = edge[i, 0], edge[i, 1]; Q(n, STEEL, [[l[e], r_[e], r_[e + 1], l[e + 1]] for e in (0, 1)], None, None, np.array([arms[i][0][2], arms[i][0][2] + out]))
    xf = frame([0, 0, 0], X, np.cross(out, X), out); lathe(n, STEEL, [(r1, vd - .06), (rd, vd), (.225, vd)], 20, xf); lathe(n, "steel_dark", [(.225, vd - .03), (.205, vd - .03)], 20, xf); lathe(n, STEEL, [(.205, vd - .03), (.205, vd + .035), (.185, vd + .055), (.05, vd + .062), (.045, vd + .05), (0, vd + .05)], 20, xf); t = np.arange(8) / 8 * TAU + .39; bolts(n, circ_(t, .285, vd), out, .020, .026)
def saddle(n, p, v, up, dn, s0=.36):
    """Where window bars meet a ring beam: a boss on the beam and four plates that fold onto the bars. up, dn: (two directions, normal) of the facet above and below."""
    for (ds, nn) in (up, dn):
        for d in ds: ax = axes(d, nn); w = lambda t, x, y: p + d * t + ax[1] * x + ax[2] * y; a, b, c, e = .16, .15, .275, .31; P = [[w(.30, -a, e), w(.30, a, e), w(.98, b - .03, e), w(.98, -b + .03, e)]]; D_ = [ax[2]]; [(P.append([w(.30, s * a, e), w(.98, s * (b - .03), e), w(.98, s * b, c - .06), w(.30, s * (a + .03), c - .06)]), D_.append(ax[1] * s)) for s in (-1, 1)]; P.append([w(.98, -b + .03, e), w(.98, b - .03, e), w(1.0, b, c - .06), w(1.0, -b, c - .06)]); D_.append(d); Q(n, STEEL, P, [[1.05, 1.05, 1.05, .9]] * 4, None, np.array(D_)); bolts(n, [w(t, 0, e) for t in (.58, .82)], ax[2], .024, .026)
    X = nrm(np.cross(UP3, v)); Y = np.cross(v, X); xf = frame(p, X, Y, v); lathe(n, STEEL, [(.44, .30), (.40, .39), (.27, .48), (.105, .48)], 8, xf, crease=20, a0=TAU / 16, a1=TAU * 17 / 16); lathe(n, STEEL, [(.10, .47), (.10, .515), (.08, .53), (0, .53)], 12, xf)
def collar(n, o, ax, sec, t): bar(n, STEEL, o, ax, off(sec, .022), t - .26, t + .26, .02, .985); d, u, v = ax; c = off(sec, .022); m0, m1 = (c[1] + c[2]) / 2, (c[3] + c[4]) / 2; f = fnorm(c); bolts(n, [o + d * (t + e) + u * q[0] + v * q[1] for e in (-.15, .15) for q in (m0, m1)], [u * f[i][0] + v * f[i][1] for _ in range(2) for i in (1, 3)], .024, .026)
def mountain(n, p, q, out, w, N, t0, K=40, wash=11.0):
    """A blade from node p up to node q: lengths with sleeves over the joints, end plates, and along the ridge a cap; under it, turned towards the steel, the lamps that wash the first 11 m."""
    L = np.linalg.norm(q - p); ax = axes(q - p, out); d, u, v = ax; sec = BL * [w, 1]; cut = [t0 + .067, *(L * np.arange(1, N) / N), L - t0 - .067]; bar(n, "black", p, ax, sec * [.84, .80], cut[0], cut[-1], 0)
    for i, (a, b) in enumerate(zip(cut[:-1], cut[1:])): bar(n, STEEL, p, ax, sec, a + (.006 if i else 0), b - (.006 if i < N - 1 else 0), .02, .98, back=True)
    for t in cut[1:-1]: collar(n, p, ax, sec, t)
    flange(n, p, ax, sec, t0, 1); flange(n, p, ax, sec, L - t0, -1); e = [t0 + .10, *cut[1:-1], L - t0 - .10]
    for a, b in zip(e[:-1], e[1:]):
        a, b = a + .012, b - .012; bar(n, STEEL, p, ax, CAP, a, b, .012, .99); g = lambda t, s, y: p + d * t + u * s + v * y; Q(n, "white", [[g(a, -.155, .45), g(a, .155, .45), g(b, .155, .45), g(b, -.155, .45)]], None, None, -v); Q(n, STEEL, [[g(a, s * .155, .385), g(b, s * .155, .385), g(b, s * .155, .45), g(a, s * .155, .45)] for s in (-1, 1)] + [[g(a, s * .155, .385), g(b, s * .155, .385), g(b, s * .18, .385), g(a, s * .18, .385)] for s in (-1, 1)], None, None, np.array([u, -u, -v, -v])); Q(n, STEEL, [[g(e_, -.155, .386), g(e_, .155, .386), g(e_, .155, .45), g(e_, -.155, .45)] for e_ in (a + .002, b - .002)], None, None, np.array([d, -d]))
    cuts = lambda a, b, h0, h1, k, l: [(a + (b - a) * i / k, a + (b - a) * (i + 1) / k - .02, h0 + (h1 - h0) * i / k, h0 + (h1 - h0) * (i + 1) / k, l) for i in range(k)]
    for a, b, h0, h1, l in cuts(t0 + .25, wash * .5, .034, .020, 3, "g") + cuts(wash * .5 + .05, wash, .040, .012, 3, "f"): Q(n, light(K, l), [[g(a, s * .10 - h0 / 2, .43), g(a, s * .10 + h0 / 2, .43), g(b, s * .10 + h1 / 2, .43), g(b, s * .10 - h1 / 2, .43)] for s in (-1, 1)], None, None, -v)
def rings(n, R_, fold_, crown=1.0):
    """Corner points of every ring, one ring more than there are full folds: the last one holds the tips of the crown. On four corners every other ring is turned a hair more, or its walls would stand at exactly 45 degrees, where the renderer cannot decide between two grids and speckles."""
    R_ = np.asarray(R_, float); K = len(R_); lv = np.arange(K) * 1.0; lv[-1] += crown - 1; j = np.arange(n); a = np.radians(-90 + ((j[None] + .5) + np.arange(K)[:, None] / 2) * 360 / n + (.7 if n == 4 else 0) * (np.arange(K)[:, None] % 2)); return np.stack([np.cos(a) * R_[:, None], np.sin(a) * R_[:, None], np.broadcast_to((Z0 + lv * fold_)[:, None], a.shape)], 2)
def spine(n, corners, N, R3, h, w=1.0, t0=1.45, foot=False):
    """One corner of a ring: the node, the two blades that rise from it, the ring beam to the next corner. Returns the three directions it was made for."""
    P = rings(corners, R3, N * h); p, a, b, c = P[1, 0], P[2, 0], P[2, -1], P[1, 1]; e = np.array([a - p, b - p, c - p]); o = np.zeros(3); W = lambda q: nrm(np.array([q[0], q[1], 0])); out = W(p); sec = BL * [w, 1]
    for q in (a, b): mountain(n, o, q - p, W((p + q) / 2), w, N, t0 + .25 * foot)
    if foot:
        s = np.cross(UP3, out)
        for q in (a, b): ax = axes(q - p, W((p + q) / 2)); bar(n, STEEL, o, ax, sec, .35, t0 + .19, 0); flange(n, o, ax, sec, t0 + .25, -1)
        hexa = lambda x, y: Polygon([(x, y - .35), (x - .35, y), (-x + .35, y), (-x, y - .35), (-x, -y + .2), (-x + .2, -y), (x - .2, -y), (x, -y + .2)]); xf = frame([0, 0, PT - Z0], -s, -out, UP3); xf = frame([0, 0, PT - Z0], s, -out, UP3) if np.linalg.det(xf[0]) < 0 else xf; plate(n, "blackstone", hexa(1.35, .80), 0, .22, .03, xf); plate(n, STEEL, hexa(1.12, .62), .22, .30, .015, xf); q = [(x, y) for x in (-.95, -.48, 0, .48, .95) for y in (-.50, .50) if abs(x) < .9 or y < 0]; bolts(n, [apply(xf, np.array([[x, y, .30]]))[0] for x, y in q], UP3, .034, .05); return e
    arms = [(axes(q - p, W(p + q)), sec) for q in (a, b, P[0, 0], P[0, 1])] + [(axes(q - p, W(p + q)), BM) for q in (c, P[1, -1])]
    for ax, s in arms: bar(n, STEEL, o, ax, s, t0 - .36, t0 - .067, 0); flange(n, o, ax, s, t0, -1)
    hub(n, arms, out, t0 - .36); ax = axes(c - p, W(p + c)); L = np.linalg.norm(c - p); bar(n, "black", o, ax, CORE, t0, L - t0, 0); cut = [t0 + .067, *(L * np.arange(1, N) / N), L - t0 - .067]; [bar(n, STEEL, o, ax, GROOVE, u0 + (.006 if i else 0), u1 - (.006 if i < N - 1 else 0), .02, .98, back=True) for i, (u0, u1) in enumerate(zip(cut[:-1], cut[1:]))]; flange(n, o, ax, BM, t0, 1); flange(n, o, ax, BM, L - t0, -1)
    A2, D2 = P[2, 0], P[0, 1]; nf = lambda x, y, z: (lambda g: g * np.sign(g @ W((x + y) / 2)))(nrm(np.cross(y - x, z - x))); up = ([nrm(A2 - p), nrm(A2 - c)], nf(p, c, A2)); dn = ([nrm(D2 - p), nrm(D2 - c)], nf(p, c, D2)); [saddle(n, (c - p) * i / N, ax[2], up, dn) for i in range(1, N) if not (corners == 3 and i == 2)]; return e
def star(n):
    """Six bars meet in the middle of a facet: one plate with soft corners, three bolts on every arm, a turned cap."""
    an = [0, np.pi, *[s * np.arctan2(HM, HW) + (np.pi if q else 0) for s in (-1, 1) for q in (0, 1)]]; g = unary_union([Polygon([(np.cos(a) * t - np.sin(a) * x, np.sin(a) * t + np.cos(a) * x) for t, x in ((-.1, -.16), (.74, -.15), (.78, -.11), (.78, .11), (.74, .15), (-.1, .16))]) for a in an]).buffer(.16, quad_segs=2).buffer(-.16, quad_segs=2).simplify(.004); xf = frame([0, 0, 0], [1, 0, 0], [0, 0, 1], [0, -1, 0]); plate(n, STEEL, g, .240, .285, .012, xf, C=(1.05, 1.05, 1.05, .9), caps=(True, True)); bolts(n, [[np.cos(a) * t, -.285, np.sin(a) * t] for a in an for t in (.42, .64)], [0, -1, 0], .024, .026); lathe(n, STEEL, [(.115, .285), (.115, .325), (.095, .345), (.03, .35), (0, .335)], 14, xf)
def tip(n):
    """The point of a petal: a steel spearhead over the ends of the blades (z along the petal, x along its foot), a needle, one small red lamp."""
    from scipy.spatial import ConvexHull; h = ConvexHull(np.array([(x * sx, y * sy, z) for x, y, z in ((1.24, .20, -1.72), (1.05, .46, -1.72), (1.16, .20, -1.45), (.97, .50, -1.45), (.36, .30, .10), (.13, .13, .95)) for sx in (1, -1) for sy in (1, -1)])); T_ = h.points[h.simplices]; Q(n, STEEL, np.stack([T_[:, 0], T_[:, 1], T_[:, 2], T_[:, 2]], 1), None, None, h.equations[:, :3]); lathe(n, STEEL, [(.15, .90), (.14, 1.03), (.10, 1.05), (.045, 2.8), (.085, 2.84), (.085, 2.90), (0, 2.90)], 8); octa(n, "Lred_f", [0, 0, 3.10], .12)
# ---------------------------------------------------------------- foot and roof
def poly(n, m, p, z, up=1, C=None): p = np.asarray(p, float); c = p.mean(0); k = len(p); Q(n, m, [[[*c, z], [*p[i], z], [*p[(i + 1) % k], z], [*p[(i + 1) % k], z]] for i in range(k)], None if C is None else [C] * k, None, [0, 0, up])
def parasol(n, p, z, k=14, r0=4.2):
    """A ceiling folded like a paper parasol: flat at the glass, deep pleats at the core."""
    m = len(p); t = (np.arange(m * k) % k / k)[:, None]; i = np.arange(m * k) // k; o = p[i] * (1 - t) + p[(i + 1) % m] * t; a = np.arctan2(o[:, 1], o[:, 0]); h = np.where(np.arange(m * k) % 2, .0, -.62); c = np.c_[np.cos(a) * r0, np.sin(a) * r0, z + .15 + h]; o = np.c_[o, np.full(len(o), z)]; j = (np.arange(m * k) + 1) % (m * k); Q(n, "white", np.concatenate([np.stack([o, o[j], c[j], c[j]], 1), np.stack([o, c[j], c, c], 1)]), None, None, [0, 0, -1])
def lobby(n):
    r = np.random.default_rng(12); z = PT; c = 4.6; h = H - .1; p = lambda t: np.array([np.cos(t), np.sin(t)]) * c
    for t in np.arange(6) * TAU / 6:      # the core: cedar boards, lift doors of gold, washed from above
        a, b = p(t + TAU / 12), p(t + TAU / 4); strips(n, NUT, [*a, z], [*a, h], [*b, z], [*b, h], 9, r, .02, .14, np.array([*(a + b), 4.0]))
        def bay(m): bx(m, STEEL, -.95, .95, -c * .866 - .12, -c * .866 - .04, z, z + 2.32, "xXyZ"); [bx(m, GOLD, *x, -c * .866 - .10, -c * .866 - .125, z + .02, z + 2.12, "y") for x in ((-.72, -.006), (.006, .72))]; Q(m, "L27g", [[[-1.6, -5.0, h - .02], [1.6, -5.0, h - .02], [1.6, -4.94, h - .02], [-1.6, -4.94, h - .02]]], None, None, [0, 0, -1])
        moved(n, R("z", np.degrees(t)), bay)
    q = r.uniform(size=(48, 3)); a = q[:, 0] * TAU; d = 6.0 + q[:, 1] * 2.6; [pend(n, 27, np.cos(t) * s, np.sin(t) * s, 3.2 + w * 2.0, h, .12 + .07 * w, "g") for t, s, w in zip(a, d, q[:, 2])]
def lounge(n): soft(n, "marble", -2.4, 2.4, -7.2, -6.5, PT, PT + 1.05, .03); Q(n, "L27f", [[[x, -7.24, PT + .05], [x + 1.4, -7.24, PT + .05], [x + 1.4, -7.24, PT + .08], [x, -7.24, PT + .08]] for x in (-2.2, -.7, .8)], None, None, [0, -1, 0]); [sofa(n, m, x, y, PT, 1.0, a) for m, x, y, a in (("fabric_warm", -6.6, -1.6, 70), ("fabric_warm", 6.8, -2.4, -60), ("fabric_dark", 2.0, 7.4, 180))]
def gate(n):
    """The way in: one triangle of the foot folded inwards, golden."""
    z = PT - Z0; d = 2.6; frame_(n, True, sides=(1, 2), loop=LOOP[:4] + [(.165, .06)], inner=STEEL); f, b = edges(True, .10, d, .30, .17, 0.0); c = np.array([0, 1., 2.7]); [pleat(n, GOLD, f[s], b[s], f[2], b[2], 10, 3, .11, c) for s in (0, 1)]
    P = lambda i, t, e, y: (lambda q: np.array([q[0], y, q[1]]))(tri(True, e)[i] * (1 - t) + tri(True, e)[2] * t)
    for i, s in ((0, 1), (1, -1)):      # one steel cover from the floor to the tip, the lamps in a recess behind it, one unbroken line
        Q(n, STEEL, [[P(i, 0, .165, .06), P(i, 1, .165, .06), P(i, 1, .37, .06), P(i, 0, .37, .06)], [P(i, 0, .37, .06), P(i, 1, .37, .06), P(i, 1, .37, .12), P(i, 0, .37, .12)]], None, None, np.array([[0, -1, 0], [s, 0, -.3]])); Q(n, light(27, "g"), [[P(i, t0, .275, .24), P(i, t1, .275, .24), P(i, t1, .325, .24), P(i, t0, .325, .24)] for t0, t1 in ((.05, .45), (.452, .84))], None, None, [0, 1, 0])
    hood(n); [pend(n, 30, x, 1.3, q, H * (1 - (abs(x) + .8) / HW), w_) for x, q, w_ in ((0, 3.75, .24), (-.62, 3.1, .16), (.55, 3.35, .16))]; w = lambda q: hw(1, q) - .17 - (d - .12) * .30; Q(n, "f_clear", [[[-w(z), d - .02, z], [w(z), d - .02, z], [0, d - .02, b[2][2]], [0, d - .02, b[2][2]]]], None, None, [0, -1, 0]); h = 2.2; bx(n, "steel_dark", -w(z + h), w(z + h), d - .10, d + .02, z + h, z + h + .10, "yYzZ"); [bx(n, "steel_dark", x - .03, x + .03, d - .10, d + .02, z, z + (h if abs(x) > .1 else H * .5), "xXyY") for x in (-2.1, -1.05, 0, 1.05, 2.1)]; [tube(n, "brass", [[x, d - .16, z + .7], [x, d - .16, z + 1.5]], .018, 6) for x in (-.12, .12)]
def hood(n):
    """Over the door: two wings folded like a paper plane, steel above, gold below, a line of light under the ridge."""
    A_, B = np.array([0, -.30, 5.0]), np.array([0, -3.3, 4.45]); k = 6
    for s in (-1, 1):
        C = np.array([s * 2.35, -.28, 2.98]); t = np.linspace(0, 1, k + 1)[:, None]; e = B * (1 - t) + C * t + UP3 * np.where(np.arange(k + 1) % 2, -.10, .03)[:, None] * np.minimum(1, 6 * (1 - t)); o = UP3 * .06; a = np.tile(A_, (k, 1)); Q(n, GILT, np.stack([a, e[:-1], e[1:], e[1:]], 1), None, None, [0, 0, -1]); Q(n, STEEL, np.stack([a, e[:-1], e[1:], e[1:]], 1) + o, None, None, [0, 0, 1]); Q(n, STEEL, np.stack([e[:-1], e[1:], e[1:] + o, e[:-1] + o], 1), None, None, [0, -1, .2])
    g = lambda t, x, z: A_ * (1 - t) + B * t + [x, 0, z]; Q(n, light(27, "g"), [[g(.10, -.02, -.13), g(.10, .02, -.13), g(.86, .02, -.13), g(.86, -.02, -.13)]], None, None, [0, 0, -1]); Q(n, "brass", [[g(.08, s * .035, -.12), g(.88, s * .035, -.12), g(.88, s * .035, -.02), g(.08, s * .035, -.02)] for s in (-1, 1)], None, None, np.array([[-1, 0, 0], [1, 0, 0]]))
def plinth(n):
    e = 19.8; r = np.random.default_rng(4); [bx(n, "blackstone", -e + s, e - s, -e + s, e - s, z - .17 if z > .2 else 0, z, "xXyYZ" if z < PT else "xXyY") for s, z in ((0, .17), (.36, .33), (.72, PT))]; k = 25; b = e - .72; s = 2 * b / k; i, j = [v.ravel() for v in np.meshgrid(np.arange(k), np.arange(k), indexing="ij")]; x, y = -b + i * s + .005, -b + j * s + .005; w = s - .010; o = np.full(k * k, PT); q = np.maximum(np.abs(x + w / 2), np.abs(y + w / 2)) > 6; x, y, o = x[q], y[q], o[q]; g = r.uniform(.8, 2.0, len(x)); Q(n, "wetstone", np.stack([np.c_[x, y, o], np.c_[x + w, y, o], np.c_[x + w, y + w, o], np.c_[x, y + w, o]], 1), np.stack([g, g, g * .97, r.uniform(.5, 1.8, len(x))], 1), None, [0, 0, 1])
def bed(n):      # one side of the square: two beds with a line of light at their foot, two lanterns; four copies
    r = np.random.default_rng(6)
    for x0, x1 in ((-15.5, -8.6), (8.6, 15.5)): soft(n, "blackstone", x0, x1, -18.4, -16.9, PT + .09, PT + .50, .025); bx(n, "charcoal", x0 + .12, x1 - .12, -18.28, -17.02, PT, PT + .09, "xXyY"); Q(n, "soil", [[[x0 + .1, -18.3, PT + .505], [x1 - .1, -18.3, PT + .505], [x1 - .1, -17.0, PT + .505], [x0 + .1, -17.0, PT + .505]]], None, None, [0, 0, 1]); [tuft(n, x, y, PT + .5, r.uniform(.40, .85), 13, r, .026, 1.05, 3 if y < -17.75 else 2) for x, y in zip(np.linspace(x0 + .4, x1 - .4, 16) + r.uniform(-.2, .2, 16), r.uniform(-18.1, -17.3, 16))]; Q(n, "L27f", [[[x0 + .3 + d, -18.33, PT + .080], [x0 + 3.2 + d, -18.33, PT + .080], [x0 + 3.2 + d, -18.29, PT + .080], [x0 + .3 + d, -18.29, PT + .080]] for d in (0, 3.4)], None, None, [0, 0, -1])
    for x in (-6.4, 6.4): bx(n, "steel_dark", x - .05, x + .05, -17.7, -17.6, PT, PT + .85, "xXyY"); octa(n, "L27g", [x, -17.65, PT + 1.02], .12)
def rooftop(n):
    """A round garden under the crown: a glazed room for everybody, the lift machine above it, beds and benches."""
    r = np.random.default_rng(23); z = .16; m = 6; c = 3.4
    for t in np.arange(m) * 60:
        def bay(q): w = c * np.tan(np.pi / m); bx(q, "f_clear", -w, w, -c, -c, z, z + 3.0, "y"); bx(q, STEEL, -w - .30, w + .30, -c - .55, -c + .1, z + 3.0, z + 3.22, "yzZ"); [bx(q, "steel_dark", x - .03, x + .03, -c - .05, -c + .08, z, z + 3.0, "xXy") for x in (-w, 0)]; [bx(q, "steel_dark", -w * .8, w * .8, -c * .82, -c * .82 + .12, y, y + .03, "yzZ") for y in np.arange(z + 3.4, z + 5.4, .24)]; Q(q, "black", [[[-w * .8, -c * .78, z + 3.2], [w * .8, -c * .78, z + 3.2], [w * .8, -c * .78, z + 5.5], [-w * .8, -c * .78, z + 5.5]]], None, None, [0, -1, 0]); Q(q, "L27f", [[[-w * .8, -c + .3, z + 2.98], [w * .8, -c + .3, z + 2.98], [w * .8, -c + .34, z + 2.98], [-w * .8, -c + .34, z + 2.98]]], None, None, [0, 0, -1])
        moved(n, R("z", t), bay)
    p = np.stack([np.cos(np.arange(6) * TAU / 6 + TAU / 12), np.sin(np.arange(6) * TAU / 6 + TAU / 12)], 1); poly(n, "white", p * 3.6, z + 3.0, -1); poly(n, STEEL, p * 3.2, z + 5.5); poly(n, "cedar", p * 3.8, z + .01); [(bx(n, "steel_dark", x - .03, x + .03, y - .03, y + .03, z - .02, z + .42, "xXyY"), octa(n, "L27f", [x, y, z + .55], .10)) for x, y in ((np.cos(t) * q, np.sin(t) * q) for t, q in zip(np.arange(9) * TAU / 9 + .2, (5.2, 7.2, 5.6, 7.4, 5.2, 7.0, 5.5, 7.3, 5.1)))]; [bx(n, "cedar", *b, z, z + 3.0, "xXyY") for b in ((-1.3, 1.3, -1.3, 1.3),)]; [pend(n, 27, np.cos(a) * 2.4, np.sin(a) * 2.4, z + 2.1, z + 3.0, .15) for a in np.arange(5) * TAU / 5 + .3]
    for a in (30, 150, 270): moved(n, R("z", a), lambda q: (soft(q, "pale", -2.0, 2.0, -7.2, -5.8, z + .06, z + .5, .025), bx(q, "charcoal", -1.9, 1.9, -7.1, -5.9, z, z + .07, "xXyY"), Q(q, "soil", [[[-1.9, -7.1, z + .505], [1.9, -7.1, z + .505], [1.9, -5.9, z + .505], [-1.9, -5.9, z + .505]]], None, None, [0, 0, 1]), [tuft(q, x, r.uniform(-6.9, -6.1), z + .5, r.uniform(.4, .8), 11, r, .030, 1.0) for x in np.linspace(-1.7, 1.7, 7)], Q(q, "L27f", [[[-1.7, -5.86, z + .05], [1.7, -5.86, z + .05], [1.7, -5.83, z + .05], [-1.7, -5.83, z + .05]]], None, None, [0, 0, -1])))
    bx(n, "steel_dark", -.6, .6, -.4, .4, z + 5.5, z + 6.4, "xXyYZ"); tube(n, STEEL, [[0, 0, z + 6.2], [2.2, 0, z + 7.4], [4.4, 0, z + 7.0]], .12, 6)
# ---------------------------------------------------------------- one tower
COUNT = {}; GATE = {4: (1,), 6: (0, 1), 3: (1, 2)}
def tower(v, n, N, R_, h, gold, paint, seed, spines, plant=(), crown=1.0):
    """n corners, N windows along a fold, ring radii R_, h the height of a window.  gold(P) -> ({(fold, side, facet, up, row, i): mesh or None}, [(assembly part, its place)]): what replaces windows.
    paint(fold, side, facet, up, row, i, row of the tower, random numbers) -> the room behind a window. facet 0 stands on its base and leans out to the street, facet 1 stands on its point and leans back to the sky."""
    name = A + v; r = np.random.default_rng(seed); P = rings(n, R_, N * h, crown); K = len(R_) - 2; at = defaultdict(list); pt = lambda a, b, c, i, j: a * ((N - i - j) / N) + b * (i / N) + c * (j / N); swap, extra = gold(P, pt); used = defaultdict(int); last = []
    def cell(kind, a, b, c, up, t=1.0):
        """a, b: the level edge from left to right, c: the tip."""
        m = (a + b) / 2; hh = 7.8 if kind[len(A)] in "op" and kind != A + "plinth" else HM; x = (b - a) / 9; z = (c - m) / hh if up else (m - c) / hh; at[kind].append(np.stack([x, nrm(np.cross(UP3, x)) * t, z, m if up else c], 1))
    def fill(k, j, s, up, q, i, a, b, c):
        key = (k, j, s, up, q, i); row = k * N + (q if s == 0 else N - 1 - q)
        if key in swap: return swap[key] and cell(A + swap[key], a, b, c, up)
        if row == 0: return cell(A + ("gate" if up and j == n - 1 and s == 0 and i in GATE[n] else "lu" if up else "lv"), a, b, c, up)
        if row in plant: return cell(A + ("mu" if up else "mv"), a, b, c, up)
        for _ in range(12):
            w = paint(k, j, s, up, q, i, row, r)
            if w not in last[-3:] and used[w] < (12 if w in ("t5", "t8", "b8") else 9999): break
        last.append(w); used[w] += 1; cell(A + w, a, b, c, up, .76 if n == 3 and i in (0, N - q - (1 if up == (s == 0) else 2)) else 1.0)
    for k in range(K + 1):
        for j in range(n):
            a, b, c = P[k, j], P[k, (j + 1) % n], P[k + 1, j]
            for q in range(N):
                for i in range(N - q): t = (pt(a, b, c, i, q), pt(a, b, c, i + 1, q), pt(a, b, c, i, q + 1)); fill(k, j, 0, 1, q, i, *t) if k < K else cell(A + ("cu" if q else "lu"), *t, True)
                for i in range(N - q - 1): t = (pt(a, b, c, i, q + 1), pt(a, b, c, i + 1, q + 1), pt(a, b, c, i + 1, q)); fill(k, j, 0, 0, q, i, *t) if k < K else cell(A + ("cv" if q else "lv"), *t, False)
            if k < K:      # the facet that stands on its point, rows counted from the top
                a, b, c = P[k + 1, j], P[k + 1, (j + 1) % n], P[k, (j + 1) % n]
                for q in range(N):
                    for i in range(N - q): fill(k, j, 1, 0, q, i, pt(a, b, c, i, q), pt(a, b, c, i + 1, q), pt(a, b, c, i, q + 1))
                    for i in range(N - q - 1): fill(k, j, 1, 1, q, i, pt(a, b, c, i, q + 1), pt(a, b, c, i + 1, q + 1), pt(a, b, c, i + 1, q))
            for s, (a, b, c) in enumerate(((P[k, j], P[k, (j + 1) % n], P[k + 1, j]), (P[k + 1, j], P[k + 1, (j + 1) % n], P[k, (j + 1) % n]))[:2 if k < K else 1]):      # stars where six bars meet
                for i in range(1, N):
                    for q in range(1, N - i):
                        if (k, j, s, "star", q, i) not in swap: x = (b - a) / 9 / N; z = (c - (a + b) / 2) * (1 if s == 0 else -1) / HM / N; at[A + "star"].append(np.stack([x, nrm(np.cross(UP3, x)), z, pt(a, b, c, i, q)], 1))
            sp, e0 = spines[(k == 0) * 2 + k % 2 if len(spines) > 2 else int(k == 0)]; E = np.array([P[k + 1, j] - P[k, j], P[k + 1, (j - 1) % n] - P[k, j], P[k, (j + 1) % n] - P[k, j]]).T @ np.linalg.inv(np.asarray(e0).T); at[A + sp].append(np.c_[E, P[k, j]])
    for part, M in extra: at[part if "." in part else A + part].append(M)
    top = P[K, 0, 2]; [at[A + "tip"].append(np.stack([x_ := nrm(P[K, (j + 1) % n] - P[K, j]), np.cross(z_ := nrm(P[K + 1, j] - (P[K, j] + P[K, (j + 1) % n]) / 2), x_), z_, P[K + 1, j]], 1)) for j in range(n)]; inner = lambda p, d: p[:, :2] * (1 - d / np.linalg.norm(p[:, :2], axis=1).min()); m = A + "floor" + v; poly(m, "wetstone", inner(P[0], .5), PT + .004, 1, (1.6, 1.5, 1.4)); q = np.concatenate([[P[0, j] + (P[1, (j - 1) % n] - P[0, j]) / N, P[0, j] + (P[1, j] - P[0, j]) / N] for j in range(n)]); parasol(m, inner(q, .35), Z0 + h - .28); poly(m, "wetstone", inner(P[K], .35), top + .15, 1, (1.8, 1.7, 1.6)); I = np.eye(4)[:3]
    at[m].append(I); at[A + "lobby"].append(np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, h / HM, PT * (1 - h / HM)]])); at[A + "lounge"].append(I); at[A + "plinth"].append(I); at[A + "roof"].append(np.c_[np.eye(3), [0, 0, top]]); at[A + "bed"] += list(place([[0, 0, 0]] * 4, np.arange(4) * 90))
    for i, (x, y) in enumerate(((-12.2, -17.1), (12.2, -17.1), (-12.2, 17.1), (12.2, 17.1), (-17.1, 12), (17.1, 12), (-17.1, -12), (17.1, -12))): at["trees." + ("e1", "e0")[(i + i // 2) % 2]].append(place([x, y, PT + .38], r.uniform(0, 360), r.uniform(.54, .64))[0])
    for t, w in ((30, "e0"), (150, "e1"), (270, "e0")): p = np.radians(t - 90); at["trees." + w].append(place([np.cos(p) * 6.5, np.sin(p) * 6.5, top + .6], r.uniform(0, 360), r.uniform(.68, .78))[0])
    # people: at the gate in loose groups beside the middle, along the water, in the lobby, on the roof
    f = -R_[0] * np.cos(np.pi / n); G = np.array([(-3.4, f - 1.6, PT, 30, 0), (-4.2, f - 2.5, PT, 120, 1), (-2.9, f - 2.9, PT, 200, 5), (3.7, f - 1.2, PT, -20, 7), (6.9, f - 2.6, PT, 65, 3), (1.7, f - 3.3, PT, 175, 2), (-7.6, -16.2, PT, 90, 9), (-17.6, 3.0, PT, 80, 6), (17.5, -5.2, PT, 5, 22), (16.9, 5.6, PT, 175, 4), (-5.5, 17.2, PT, -80, 8), (5.6, 16.9, PT, 170, 20), (-1.2, -5.9, PT, 0, 19), (.9, -7.95, PT, 190, 1), (-2.9, -8.1, PT, 160, 0), (3.6, -7.2, PT, 40, 18), (6.4, 4.2, PT, 240, 5),
                                              (2.2, -4.6, top + .16, 25, 18), (3.0, -4.3, top + .16, -60, 19), (-4.4, -3.2, top + .16, 150, 7), (-1.6, -7.5 if n > 3 else -6.0, top + .16, 5, 20), (5.0, 2.9, top + .16, 120, 1)])
    [at[f"crowd.p{int(w)}"].append(place([x, y, z], a)[0]) for x, y, z, a, w in G]
    rp = np.random.default_rng(seed + 70); folk = defaultdict(list)      # not everybody is at home, those who stand turn a little, and nobody meets himself in one room
    for k, q in at.items():
        for m in q if k in PEOPLE else ():
            seen = set()
            for who, M in PEOPLE[k]:
                w = int(who[7:]); sit = w in (15, 16, 17); p = np.array((.22, .22, .06, .20, .22, .08) if k[len(A)] in "op" else (.14, .14, .24, .24, .20, .04)) * [x not in seen for x in (0, 1, 18, 19, 20, 22)]; w = w if sit or k in (A + "o4", A + "t2") else int(rp.choice((0, 1, 18, 19, 20, 22), p=p / p.sum())); seen.add(w)
                if rp.random() < .85: folk[f"crowd.p{w}"].append(inside(np.asarray(m)[:3], M[:, 3], yaw=np.degrees(np.arctan2(M[1, 0], M[0, 0])) + (0 if sit else rp.uniform(-14, 14))))
    for k, q in [*at.items(), *folk.items()]: put(name, k, np.array(q))
    COUNT[v] = (round(float(top + (P[K + 1, 0, 2] - top) + 3), 1), sum(len(q) for k, q in at.items() if k.startswith(A)), sum(len(q) for q in folk.values())), {k: used[k] for k in sorted(used)}
def level(m0, m1, w=1.0): x = nrm(m1 - m0); return np.stack([x * w, np.cross(UP3, x), UP3, (m0 + m1) / 2], 1)      # an upright place in the middle of an edge, x along it, y into the house
def inside(M, p, s=(1, 1, 1), yaw=0.0): p = np.asarray(p, float); return np.c_[M[:, :3] @ np.diag(s) @ R("z", yaw)[0], M[:, :3] @ p + M[:, 3]]
def pick(r, names, p): p = np.array(p, float); return names[r.choice(len(names), p=p / p.sum())]
def build():
    asset("trees"); asset("crowd"); PEOPLE.clear(); storey(3.1)
    for k in (0, 1, 2, 3, 4, 5, 8, 6, 7): tent(f"{A}t{k}", k, 40 + k); boat(f"{A}b{k}", k, 60 + k)
    for k in (6, 7): tent(f"{A}T{k}", k, 80 + k, SKYG); boat(f"{A}B{k}", k, 90 + k, SKYG)      # the same in blue glass, for the facets that lean back to the sky
    [louvre(A + n, u) for n, u in (("mu", True), ("mv", False))]; [petal(A + n, u) for n, u in (("cu", True), ("cv", False))]; [(frame_(A + n, u), ring3(A + n, STEEL, u, .16, .007, .165, [0, 1, 0]), glaze(A + n, u, "f_clear", 9, False, both="Y")) for n, u in (("lu", True), ("lv", False))]
    [fold(A + n, u, K=40) for n, u in (("gu", True), ("gv", False))]; [fold(A + n, u, 6.4, .225, .14, 14, 6, l="g") for n, u in (("hu", True), ("hv", False))]; garden(A + "garden0", 0); garden(A + "garden1", 1); hall(A + "hall"); stair(A + "stair"); star(A + "star"); tip(A + "tip"); lobby(A + "lobby"); lounge(A + "lounge"); gate(A + "gate"); plinth(A + "plinth"); bed(A + "bed"); rooftop(A + "roof")
    storey(3.9)
    for k in range(7): studio(f"{A}o{k}", k, 20 + k, SKYG if k in (3, 4, 6) else STREET); office(f"{A}p{k}", k, 30 + k, SKYG if k in (3, 4, 6) else STREET)
    storey(3.1)
    swell = lambda K, foot, belly, top, at: np.where(np.arange(K + 2) < at, belly - (belly - foot) * (1 - np.arange(K + 2) / at) ** 2, belly - (belly - top) * np.clip((np.arange(K + 2) - at) / (K - at), 0, 1.1) ** 1.7)
    # ---- v0, homes on four corners. Every facet that leans out over the street is lived in, every one that leans back is dark and holds the sky; two spirals of golden gardens hang from the seams
    K0 = 11; R0 = swell(K0, 18.4, 19.05, 16.0, 2); s4 = [("s4", spine(A + "s4", 4, 3, [19.0] * 3, 6.2)), ("s4f", spine(A + "s4f", 4, 3, [18.4, 18.4, 18.7], 6.2, foot=True))]; mood0 = {}; bag = []
    def gold0(P, pt):
        S, X = {}, []
        for m in range(1, K0):
            for j in (0, 2):
                S[m, j, 0, 1, 0, 1] = "gu"; S[m - 1, j, 1, 0, 0, 1] = "gv"; a, b = P[m, j], P[m, (j + 1) % 4]; M = level(pt(a, b, a, 1, 0), pt(a, b, a, 2, 0)); X += [(f"garden{(m + j // 2) % 2}", M), ("trees.e0" if (m + j // 2) % 3 else "trees.e1", inside(M, [0, 2.15, -4.32], (.84, .46, .92), m * 77 + j * 40)), ("crowd.p12" if m % 2 else "crowd.p13", inside(M, [(-1.1, .9, .2)[m % 3], 3.95, .07])), (f"crowd.p{(7, 19, 1, 18)[(m + j) % 4]}", inside(M, [(1.2, -1.4)[m % 2], 4.5, .07], yaw=30 * (-1) ** m))]
        return S, X
    def paint0(k, j, s, up, q, i, row, r):
        if (k, j, s) not in mood0:
            if not bag: bag.extend(r.permutation([.97, .95, .92, .88, .84, .74, .55, .30]))
            mood0[k, j, s] = bag.pop() if s == 0 else r.choice([.0, .04, .10])
        lit = r.random() < mood0[k, j, s]
        if s: return ("T6" if up else "B6") if lit else ("T7" if up else "B7")
        if not lit: return pick(r, ["t6", "t7"], [1, 1]) if up else pick(r, ["b6", "b7"], [1, 1])
        return pick(r, ["t0", "t1", "t2", "t3", "t4", "t5", "t8"], [.24, .15, .12, .22, .15, .06, .06]) if up else pick(r, ["b0", "b1", "b2", "b3", "b4", "b5", "b8"], [.20, .16, .16, .17, .12, .13, .06])
    tower("v0", 4, 3, R0, 6.2, gold0, paint0, 1, s4, (17,))
    # ---- v1, offices on six corners, a bellows: the rings step out and in. White in zones, black between them, and one strip of gold that winds up from the gate to the roof: gardens and, between them, the public stair
    K1 = 18; b_ = np.linspace(0, 1, K1 + 2) ** 1.5; R1 = np.where(np.arange(K1 + 2) % 2 == 0, 18.95 - 1.9 * b_, 15.7 - 1.1 * b_); big, small = [15.7, 18.9, 15.7], [18.9, 15.7, 18.9]; s6 = [("s6", spine(A + "s6", 6, 2, big, 7.8, .84, 1.42)), ("s6n", spine(A + "s6n", 6, 2, small, 7.8, .84, 1.42)), ("s6f", spine(A + "s6f", 6, 2, [18.9, 18.9, 15.7], 7.8, .84, 1.42, True))]; R1[0] = 18.9
    ZONE = [1, 1, 1, 0, 0, 1, 1, 1, 0, 0, 0, 1, 1, 0, 0, 1, 1, 1]; J1 = 4
    def gold1(P, pt):
        S, X = {}, []
        for m in range(1, K1):
            j = J1; S[m, j, 0, 1, 0, 1] = "gu"; S[m - 1, j, 1, 0, 0, 1] = "gv"; a, b = P[m, j], P[m, (j + 1) % 6]; M = level(pt(a, b, a, 1, 0), b, np.linalg.norm(b - a) / 18); X += [(f"garden{m % 2}", M), ("trees.a0" if m % 2 else "trees.a1", inside(M, [0, 2.2, -5.45], (.64, .42, .68), m * 77)), ("crowd.p13" if m % 2 else "crowd.p12", inside(M, [(-1.1, .9, .2)[m % 3], 3.95, .07]))]
            S[m, j, 1, 0, 1, 0] = "gv"; S[m, j, 1, 1, 0, 0] = "gu"; a, b, c = P[m + 1, j], P[m + 1, (j + 1) % 6], P[m, (j + 1) % 6]; M = level(pt(a, b, c, 0, 1), pt(a, b, c, 1, 1), np.linalg.norm(b - a) / 18); X += [("stair", M), (f"crowd.p{(2, 3, 22, 20)[m % 4]}", inside(M, [(-1.95, 2.05)[m % 2], 2.8, (.0, -1.95)[m % 2]], yaw=(60, -70)[m % 2]))]
        return S, X
    def paint1(k, j, s, up, q, i, row, r):
        sky = k % 2 == 0; lit = r.random() < ((.96 if s == 0 else .86) if ZONE[k] else .0); lit = lit or (not ZONE[k] and r.random() < .012)      # odd folds lean out, even ones lean back
        if not lit: return ("o6" if sky else "o5") if up else ("p6" if sky else "p5")
        if up: return pick(r, ["o3", "o4", "o1"], [.6, .2, .2]) if sky else pick(r, ["o0", "o1", "o2"], [.42, .36, .22])
        return pick(r, ["p3", "p4", "p0"], [.45, .35, .2]) if sky else pick(r, ["p0", "p1", "p2"], [.4, .3, .3])
    tower("v1", 6, 2, R1, 7.8, gold1, paint1, 2, s6, (8, 9, 27, 28), 1.6)
    # ---- v2, homes on three corners: stacked octahedra, black, with eighteen great golden halls; only the homes around a hall are awake
    K2 = 7; R2 = swell(K2, 18.7, 19.0, 16.6, 1); s3 = [("s3", spine(A + "s3", 3, 4, [18.9] * 3, 6.2)), ("s3f", spine(A + "s3f", 3, 4, [18.7, 18.7, 19.0], 6.2, foot=True))]
    def gold2(P, pt):
        S, X = {}, []
        for m in range(1, K2):
            for j in range(3):
                for key in ((m, j, 0, 1, 0, 1), (m, j, 0, 1, 0, 2), (m, j, 0, 1, 1, 1), (m, j, 0, 0, 0, 1), (m - 1, j, 1, 0, 0, 1), (m - 1, j, 1, 0, 0, 2), (m - 1, j, 1, 0, 1, 1), (m - 1, j, 1, 1, 0, 1), (m, j, 0, "star", 1, 1), (m, j, 0, "star", 1, 2), (m - 1, j, 1, "star", 1, 1), (m - 1, j, 1, "star", 1, 2)): S[key] = None
                a, b, c, d = P[m, j], P[m, (j + 1) % 3], P[m + 1, j], P[m - 1, (j + 1) % 3]; m0, m1 = pt(a, b, c, 1, 0), pt(a, b, c, 3, 0); mid = (m0 + m1) / 2; x = (m1 - m0) / 9; y = nrm(np.cross(UP3, x)); X += [("hu", np.stack([x, y, (pt(a, b, c, 1, 2) - mid) / HM, mid], 1)), ("hv", np.stack([x, y, (mid - pt(a, b, d, 1, 2)) / HM, pt(a, b, d, 1, 2)], 1))]; M = level(m0, m1, np.linalg.norm(m1 - m0) / 16.6)
                X += [("hall", M), ("trees.a0" if (m + j) % 2 else "trees.a1", inside(M, [.2, 2.6, -8.45], (.92, .50, .98), m * 50 + j * 120)), ("trees.e1", inside(M, [-4.9, 2.4, .35], (.50, .36, .55), m * 90)), ("trees.e0", inside(M, [4.9, 2.4, .35], (.50, .36, .55), m * 40 + 100))]; X += [(f"crowd.p{w}", inside(M, p, yaw=yw)) for w, p, yw in ((12, [-3.6, 4.02, .07], 0), (13, [2.0 + m % 2, 4.02, .07], 0), ((7, 18, 19)[m % 3], [-1.0, 4.7, .07], 25), (12 if m % 2 else 13, [.7, 3.82, 6.27], 0), (13 if m % 2 else 12, [-1.4, 3.62, -6.13], 0))]
        return S, X
    def paint2(k, j, s, up, q, i, row, r):
        near = (s == 0 and k > 0 and (q, i, up) in ((0, 0, 0), (0, 2, 0), (1, 0, 0), (1, 1, 0), (0, 0, 1), (0, 3, 1), (2, 1, 1))) or (s == 1 and k < K2 - 1 and (q, i, up) in ((0, 0, 1), (0, 2, 1), (1, 0, 1), (1, 1, 1), (0, 0, 0), (0, 3, 0), (2, 1, 0))); lit = r.random() < ((.70 if s == 0 else .16) if near else (.34 if k == 0 and s == 0 else .07 if s == 0 else .02))
        if s: return ("T6" if up else "B6") if lit else ("T7" if up else "B7")
        if not lit: return pick(r, ["t6", "t7"], [1, 6]) if up else pick(r, ["b6", "b7"], [1, 6])
        return pick(r, ["t0", "t1", "t2", "t3", "t4", "t5", "t8"], [.2, .2, .1, .2, .2, .05, .05]) if up else pick(r, ["b0", "b1", "b2", "b3", "b4", "b5", "b8"], [.18, .18, .16, .16, .12, .15, .05])
    tower("v2", 3, 4, R2, 6.2, gold2, paint2, 3, s3, (14,))
    for i, v in enumerate(("v0", "v1", "v2")): put("tower_g", A + v, place([56 * (i - 1), 0, 0]))
    print("height, copies, rooms:", *COUNT.items(), sep="\n  ")
    view("far", [230, -780, 92], [0, 0, 150], 44); view("mid", [-20, -150, 80], [-52, 0, 96], 32); view("close", [-66, -44, 84], [-56, -12, 90], 40); view("gate", [-62, -50, 2.4], [-56, -12, 11], 26); view("crown", [-20, -62, 218], [-56, 0, 206], 28); view("hall", [38, -46, 60], [55, -8, 65], 24)
    view("i1", [0, -1130, 91.6], [0, 0, 150], 40); view("node", [-61.5, -30, 95.5], [-56, -19, 93.0], 55); view("cranes", [50, -34, 64], [56, -8, 66], 34); view("lobby", [-66, -30, 2.2], [-56, 0, 3.6], 28); view("stair", [-14, -52, 80], [-3, -17, 84], 40); view("back", [60, 260, 40], [0, 0, 110], 30); view("ribbon", [20, -150, 60], [4, 0, 62], 40); view("keel", [-52, -30, 72], [-55, -14, 73.5], 45); view("roof", [-72, -26, 214], [-56, 0, 206], 28)
    view("above", [22, -52, 216], [56, 0, 176], 30); view("hand", [-60.5, -25, 96.6], [-55.6, -13, 94.6], 32); view("street", [-24, -44, 3.4], [6, 0, 62], 20)
