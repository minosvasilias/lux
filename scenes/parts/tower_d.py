"""tower_d: brick-red towers of glazed clay, stepped like New York around 1930. Contract:
  assemblies  tower_d.v0 (wings and a middle shaft), tower_d.v1 (tall slab that steps up from both sides), tower_d.v2 (one base, two towers); tower_d lines the three up along X, 50 m apart.
  Each stands on z = 0 around its own origin, footprint at most 38 x 40 m, and is finished on all four sides and on top. Every building uses under 60,000 unique triangles and under 1,200 copies (all three together 68,000);
  people come from the asset crowd, trees, hedges and hanging gardens from the asset trees (their triangles are not counted).
The idea: the piers never end. In 1930 every pier stopped at every setback. Here each clay pier leaves the wall, bends over the terrace like a reed and runs on in the plane behind, from the pavement to the crown,
  where all of them stand free around a lantern and end as slim blades. Under the bent piers lie the garden terraces.
  Two glazes: oxblood on the round front of every reed, paler clay on the flanks that look at the windows, so every lit room draws a thin line up its piers. The glaze pales from the street to the top, as Ralph Walker did with nineteen bricks on the Western Union building.
How it is built: plans are drawings on a 3 m grid, one drawing per 15.5 m (five floors). outline() walks round them and sets pieces: infill (one flat wide, five floors, windows and rooms), piers in three shades (pier0 to pier2), corner bundles, inner corners, bent piers, parapets.
  clay() makes every pier from single glazed pieces: matt lime mortar in the joints, one piece in four glossy, glaze that pools dark at the foot of a piece and thins out at its head.
Light, in this order: the crown, the garden floors, the flats. One motif runs through the house: the luminous reed, a long thin rod of milk glass (rod). A sheaf of them burns in the lantern on top, groups hang in the garden rooms, a wave of them in the entrance hall.
  Every other lamp is hidden: a slot in the ceiling of the garden rooms and a deep trough before them; two lines behind the reed of every bent pier (thread) and behind the middle reed of every corner bundle (vein), bright at the foot and fading upwards, each behind a black blade, so one sees the lit clay and never the lamp;
  a bronze shell (sconce) at the foot of the corner bundles only; light sills under a few windows, most of them just below a garden floor (sill, and the dimmer sill1); a deep box at the foot of every inner corner (well); black fins across the troughs where one could look along them; hoods on the rims of the tree tubs; a line under every bench; lines in the pavement beside every pier (strip).
  The crown (core): a sheaf of reeds in four storeys, cream below and amber above, behind milk glass, with a gallery, people and a stair that draw soft shadows, and three rings of light under the hats of its roof; the lines behind the piers run on into the blades around it (thread in q0 to q2).
  In the city every compact lamp is switched off at random with the room it stands in; long thin ones (more than 6.5 times as long as wide) always burn. So whatever belongs to the architecture is long and thin here: crown, garden rooms, piers, cups, the hall. tower_d.night shows a building as the city does, with four rooms in ten at home (./city.sh tower_d --root tower_d.night).
Between the two towers of v2 lies a garden 40 m up (passage): cherry trees, a lit basin with a bronze plank, red and golden maples, benches; view "passage" looks along it.
For other files: tower(name, plans, seed, crown, skip, piers) makes a further building from new drawings; the pieces tower_d.canopy, .seat, .planter, .tub, .pool, .sill, .louv can be placed on their own (canopy brings the side walls and lifts of a hall three bays wide).
Pieces face -Y; x = 0 is the middle of a 3 m bay, y = 0 the plane of the facade, z = 0 the floor of the lowest storey."""
from citykit import *
import kit
from shapely.geometry import Polygon, box as sbox
from shapely.ops import unary_union
A = "tower_d."; M, H, U, BZ = 3.0, 3.1, 15.5, 9.3; G = 3; BEND = 9.3
CB = np.array([.40, .28, .22]); CLAY = material("tower_d_clay", kind="diel", color=tuple(map(float, CB)), rough=.45, ior=1.48); PALE = material("tower_d_pale", kind="diel", color=(.58, .42, .29), rough=.62, ior=1.45); WALL = material("tower_d_wall", kind="diel", color=(.74, .74, .74), rough=.8, ior=1.35); SHEER = material("tower_d_sheer", kind="pane", color=(.90, .84, .74), rough=0.0, ior=1.12, thru=.40)      # the roughness of the clay is a middle value: the fourth number of the tint can only halve or double it, and glaze needs .12, mortar .85
GLASS = material("tower_d_glass", kind="pane", color=(.84, .86, .84), rough=0.0, ior=1.95, thru=.95); FR = "bronze_dark"; FAN = material("tower_d_fan", kind="metal", color=(.34, .200, .102), rough=.34, edge=(.95, .82, .66)); INK = material("tower_d_ink", kind="diel", color=(.040, .034, .029), rough=1.0, ior=1.15)
SHADES = np.array([[.185, .039, .017], [.268, .059, .024], [.350, .080, .031]]) / CB      # the glaze from the street to the top
BUFF = np.array([.41, .158, .072]) / CB; MORTAR = np.r_[np.array([.21, .155, .110]) / CB, 1.85]      # the pale glaze of the flanks, and the lime mortar in the joints: matt, so that a joint never draws a bright line
SG = (.65, 1.1, 1.6); SP = (.80, 1.15, 1.50)      # the shade of the versions of every bundle, and of the three versions of the common pier: a tenth apart, no more, or the wall turns into a plaid
def shade(g): g = np.asarray(g, float); return np.stack([np.interp(g, np.arange(3), SHADES[:, i]) for i in range(3)], -1)
# ---------------------------------------------------------------- mesh helpers
def Q(n, m, P, C=None):
    """Many flat quads (k, 4, 3), each facing the side from which its corners run anticlockwise. C: one colour or one per quad."""
    P = np.asarray(P, float).reshape(-1, 4, 3); k = len(P)
    if not k: return
    g = nrm(np.cross(P[:, 1] - P[:, 0], P[:, 3] - P[:, 0])); e = nrm(P[:, 1] - P[:, 0]); f = np.cross(g, e); d = P - P[:, :1]
    if C is not None: C = np.repeat(np.broadcast_to(np.atleast_2d(np.asarray(C, float)), (k, 3)), 4, 0)
    add(n, m, P.reshape(-1, 3), np.repeat(g, 4, 0), np.stack([(d * e[:, None]).sum(2), (d * f[:, None]).sum(2)], 2).reshape(-1, 2), (np.arange(k) * 4)[:, None, None] + np.array([[0, 1, 2], [0, 2, 3]]), C)
FACE = dict(x=[0, 4, 7, 3], X=[1, 2, 6, 5], y=[0, 1, 5, 4], Y=[2, 3, 7, 6], z=[0, 3, 2, 1], Z=[4, 5, 6, 7])
def bx(n, m, x0, x1, y0, y1, z0, z1, f="xXyZ", C=None):
    v = np.array([[x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0], [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1]], float); Q(n, m, [v[FACE[c]] for c in f], C)
def fr(n, m, x0, x1, z0, z1, w, y0, y1):
    """Window frame: four mitred faces and the four inner sides."""
    o = np.array([[x0, z0], [x1, z0], [x1, z1], [x0, z1]], float); i = o + np.array([[w, w], [-w, w], [-w, -w], [w, -w]]); v = lambda p, y: np.array([p[0], y, p[1]]); q = []
    for a in range(4): b = (a + 1) % 4; q += [[v(o[a], y0), v(o[b], y0), v(i[b], y0), v(i[a], y0)], [v(i[a], y0), v(i[b], y0), v(i[b], y1), v(i[a], y1)]]
    Q(n, m, q)
def fan(n, x0, x1, z0, z1, y, d=.055, m=FAN, C=None):
    """Spandrel: a bronze sheet folded into rays that start at the middle of the lower edge, which hides behind the head of the window frame below."""
    c = (x0 + x1) / 2; z0 = z0 - .012; s = [(x0, z0), (x0, z0 + (z1 - z0) * .45), (x0, z1), (x0 + (x1 - x0) * .27, z1), (c, z1), (x1 - (x1 - x0) * .27, z1), (x1, z1), (x1, z0 + (z1 - z0) * .45), (x1, z0)]; P = np.array([[c, y - .012, z0]] + [[a, y - (d if i % 2 else 0), b] for i, (a, b) in enumerate(s)]); V = P[np.array([[0, i + 1, i] for i in range(1, 9)])].reshape(-1, 3); N = np.repeat(nrm(np.cross(V[1::3] - V[::3], V[2::3] - V[::3])), 3, 0); N *= -np.sign(N[:, 1:2]); add(n, m, V, N, V[:, ::2], np.arange(24).reshape(-1, 3), C)
def disc(n, m, x, y, z, r, k=8, up=False, C=None):
    a = np.arange(k) / k * TAU + .39; P = np.c_[x + r * np.cos(a), y + r * np.sin(a), np.full(k, z)]; add(n, m, P, np.tile([0, 0, 1. if up else -1.], (k, 1)), P[:, :2], [[0, i, i + 1] if up else [0, i + 1, i] for i in range(1, k - 1)], C)
def shade_lamp(n, k, x, y, z, r, h, s=8, K=27): lathe(n, light(K, k), [(r, z - h / 2), (r * .62, z + h / 2)], s, T(x, y, 0)); disc(n, light(K, k), x, y, z + h / 2, r * .62, s, True)
def rod(n, k, x, y, z, top, h=1.25, r=.029):
    """A luminous reed: a long thin tube of milk glass in a bronze cap, on a cord. The same reeds stand in the lantern on top, hang in the garden rooms and in the entrance hall. z: its middle."""
    lathe(n, light(27, k), [(0, -h / 2), (r, -h / 2), (r, h / 2)], 10, T(x, y, z), crease=70); lathe(n, FR, [(r * 1.25, h / 2 - .05), (r * 1.25, h / 2 + .03), (0, h / 2 + .05)], 8, T(x, y, z), crease=60); Q(n, FR, [[[x - .006, y, z + h / 2], [x + .006, y, z + h / 2], [x + .006, y, top], [x - .006, y, top]]]); disc(n, FR, x, y, top - .012, .05, 6)
# ---------------------------------------------------------------- clay: every member is a stack of glazed pieces
def outline_of(prof, closed, crease):
    p = np.asarray(prof, float); k = len(p); s, q = (p, np.roll(p, -1, 0)) if closed else (p[:-1], p[1:]); w = nrm(q - s); w = np.stack([w[:, 1], -w[:, 0]], 1); a, b = (np.roll(w, 1, 0), w) if closed else (np.vstack([w[:1], w]), np.vstack([w, w[-1:]])); dot = (a * b).sum(1); mit = (a + b) / np.maximum(1 + dot, .4)[:, None]; sm = (dot > np.cos(np.radians(crease)))[:, None]; av = nrm(a + b); i = np.arange(len(s)); j = (i + 1) % k; return p, i, j, np.where(sm, av, b)[i], np.where(sm, av, a)[j], mit
def stack(n, m, prof, Z, O, lo, hi, bias, C, path=None, sc=None, piv=(0., 0.), closed=False, crease=40, cut=None, eps=None, pin=False):
    """A plan outline carried up through rings (heights Z, outward offsets O). Bands join the rings lo and hi; bias (b, 2) tips their shading normals down (-) or up (+) at the lower and the upper ring. path, sc: where the outline sits and how large it is at a height. cut: slope of a ring. pin: the two ends of an open outline stay where they are, so that no light leaks past a joint. C: colours (bands, edges, 4)."""
    p, i, j, n0, n1, mit = outline_of(prof, closed, crease); Z = np.asarray(Z, float); mit = mit * (1 - np.isin(np.arange(len(p)), (0, len(p) - 1)) * (pin and not closed))[:, None]; piv = np.asarray(piv, float); F = (lambda z: np.zeros((len(z), 2))) if path is None else path; S_ = (lambda z: np.ones(len(z))) if sc is None else sc; q = p - piv; h = .02; at = lambda z: q[None] * S_(z)[:, None, None] + F(z)[:, None]; D = (at(Z + h) - at(Z - h)) / (2 * h); V = at(Z) + piv + mit[None] * np.asarray(O, float)[:, None, None]; z = np.repeat(Z[:, None], len(p), 1)
    if cut is not None: z = z + np.asarray(cut, float)[:, None] * (V[:, :, 1] - F(Z)[:, 1:2] - piv[1])
    V = np.concatenate([V, z[:, :, None]], 2); lo, hi = np.asarray(lo), np.asarray(hi); B, E = len(lo), len(i); P = np.stack([V[lo][:, i], V[lo][:, j], V[hi][:, j], V[hi][:, i]], 2); g = lambda nn, ring, v, b: nrm(np.concatenate([np.broadcast_to(nn[None], (B, E, 2)), (np.asarray(b)[:, None] - (nn[None] * D[ring][:, v]).sum(-1))[..., None]], -1)); bias = np.asarray(bias, float)
    N = np.stack([g(n0, lo, i, bias[:, 0]), g(n1, lo, j, bias[:, 0]), g(n1, hi, j, bias[:, 1]), g(n0, hi, i, bias[:, 1])], 2); N = N if eps is None else nrm(N + np.asarray(eps)[:, None, None]); uv = np.stack([np.broadcast_to(np.array([0, .1, .1, 0.]), (B, E, 4)), P[..., 2]], -1)
    C = np.asarray(C, float); C = C if C.ndim == 4 else np.broadcast_to(C, (B, E, 4))[:, :, None]      # one colour per quad, or one per corner: glaze that runs
    add(n, m, P.reshape(-1, 3), N.reshape(-1, 3), uv.reshape(-1, 2), (np.arange(B * E) * 4)[:, None, None] + np.array([[0, 1, 2], [0, 2, 3]]), np.broadcast_to(C, (B, E, 4, 4)).reshape(-1, 4))
def clay(n, prof, zs, g, r, deep=False, j=.009, d=.014, W=0., m=CLAY, tone=1.0, dull=0., **k):
    """A stack of glazed pieces between the heights zs, laid in lime mortar. Only the round of a reed is glossy, every flat flank is satin (.50), and near the street nothing is smoother than dull. The pieces differ by a few hundredths in brightness, never in hue; one in fifteen came darker out of the kiln. Each leans a little, so a highlight ends at a joint.
    The glaze behaves as in the kiln: it runs down and pools dark at the foot of a piece and in the hollows, and thins to buff at its head and on the arrises. deep: open V-joints for what one can walk up to; else the piece above stands a little proud. W: how pale each point of the outline is (0 oxblood, 1 buff)."""
    z = np.asarray(zs, float); K = len(z) - 1; p = np.asarray(prof, float); V = len(p); cl = bool(k.get("closed")); a, b = nrm(p - np.roll(p, 1, 0)), nrm(np.roll(p, -1, 0) - p); t = np.degrees(np.arctan2(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0], (a * b).sum(1))) / 60; t[[0, -1]] *= cl; w = np.clip(np.asarray(W, float) + .20 * np.clip(t, 0, 1), 0, 1) * np.ones(V); nose = ((t > .2) & (t < .95)).astype(float); w, q = w[None, :, None], (1 - .32 * np.clip(-t, 0, 1))[None, :, None]
    c = shade(np.full(K, float(g))) * r.uniform(.94, 1.06, (K, 1)) * tone; dk = np.where(r.random((K, 1)) < 1 / 15, .74, 1.0); c = (c * dk)[:, None]; f = (BUFF * (np.interp(g, [0, 2], [.66, 1.05]) * r.uniform(.95, 1.05, K))[:, None] * (.5 + .5 * dk))[:, None]; v = (c * (1 - w) + f * w) * q; u = r.uniform(.3, 1, (K, 1, 1)); ro = np.maximum(np.where(r.random(K) < .25, r.uniform(.225, .25, K), r.uniform(.26, .33, K))[:, None] * nose + .50 * (1 - nose), dull) / .45
    full = lambda x: np.concatenate([np.clip(x, 0, 2.5), np.broadcast_to(ro[:, :, None], (K, V, 1))], 2); A0, A1, Mo = full(v * (1 - .22 * u)), full((v * (1 - .18 * u) + f * .18 * u) * 1.05), np.broadcast_to(MORTAR, (K, V, 4)); i = np.arange(V if cl else V - 1); j_ = (i + 1) % V; qd = lambda x, y: np.stack([x[:, i], x[:, j_], y[:, j_], y[:, i]], 2); e = np.clip(r.normal(0, .020, (K, 3)), -.04, .04); I = np.arange(K)
    if deep: Z = np.r_[np.c_[z[:-1], z[:-1] + j, z[1:] - j].ravel(), z[-1]]; O = np.r_[np.tile([-d, 0, 0], K), -d]; lo = np.arange(3 * K); b = np.tile([[-.5, -.5], [-.05, .05], [.5, .5]], (K, 1)); C = [qd(Mo, A0), qd(A0, A1), qd(A1, Mo)]
    else: Z = np.r_[np.c_[z[:-1], z[:-1] + 2 * j].ravel(), z[-1]]; O = np.r_[np.tile([-d * .8, 0], K), -d * .8]; lo = np.arange(2 * K); b = np.tile([[-.3, -.3], [-.05, .05]], (K, 1)); C = [qd(Mo, Mo), qd(A0, A1)]
    stack(n, m, prof, Z, O, lo, lo + 1, b, np.stack(C, 1).reshape(len(lo), len(i), 4, 4), eps=np.repeat(e, len(C), 0), pin=True, **k)
def lid(n, m, prof, z, C=None, s=1.0, piv=(0., 0.), dx=0., dy=0., cut=0.0, b=0.0):
    """The flat or slanting top of a member; b: drawn in by a bevel."""
    q = Polygon((np.asarray(prof, float) - piv) * s); q = q.buffer(-b) if b else q; v, t = zip(*[kit._tri(g) for g in kit._parts(q)]); [add(n, m, np.c_[a + np.asarray(piv) + [dx, dy], z + cut * a[:, 1]], np.tile(nrm(np.array([0, -cut, 1.])), (len(a), 1)), a, u, C) for a, u in zip(v, t)]
def capped(n, prof, zs, g, r, bev=.05, deep=False, **k):
    """A pier that ends: pieces, a bevelled block, a flat top."""
    clay(n, prof, zs, g, r, deep=deep, closed=True, **k); z = zs[-1]; c = np.r_[shade(g) * 1.12, .8]; stack(n, CLAY, prof, [z, z + .012, z + .012, z + .10, z + .10 + bev], [-.010, -.010, .022, .022, .022 - bev], [0, 1, 2, 3], [1, 2, 3, 4], [[0, 0], [-1, -1], [0, 0], [1, 1]], np.stack([MORTAR, c * .7, c, c * [1.12, 1.16, 1.2, 1]])[:, None], closed=True); q = outline_of(prof, True, 40); lid(n, CLAY, q[0] + q[-1] * (.022 - bev), z + .10 + bev, c)      # the same mitred outline as the bevel, so no gap between them
def bend(sx, sy, z1=BEND, z0=.6): return lambda z: np.array([sx, sy])[None] * ((1 + np.cos(np.pi * np.clip((np.asarray(z) - z0) / (z1 - z0), 0, 1))) / 2)[:, None]      # from the plane below into the plane above
# ---------------------------------------------------------------- outlines, seen from above, front below; from left to right
def arc(x, y, r, k, a0=0, a1=180): a = np.radians(np.linspace(a0, a1, k)); return [(x - r * np.cos(t), y - r * np.sin(t)) for t in a]
_m = [(-.21, .14), (-.21, -.145), (-.152, -.185), (-.095, -.262), (-.060, -.37), (-.050, -.50)]; MAJOR = _m + arc(0, -.595, .105, 8, -35, 215) + [(-x, y) for x, y in _m[::-1]]      # a round reed on a thin neck; behind it a hollow, where a line of light can hide
_n = [(-.11, .14), (-.11, -.10)]; MINOR = _n + arc(0, -.295, .078, 7) + [(-x, y) for x, y in _n[::-1]]; STUB = [(-.21, .14), (-.21, -.12), (-.175, -.165), (-.112, -.27), (-.105, -.52)]; STUB = STUB + arc(0, -.595, .105, 8) + [(-x, y) for x, y in STUB[::-1]]      # the same pier without its hollow, for the stone foot
mir = lambda a, m: np.array(list(a) + list(m) + list(a)[::-1], float); WM = mir([.9, .9, .85, .6, .3, .1], [0] * 8); WN = mir([.9, .75], [.25, .05, 0, 0, 0, .05, .25])      # how pale the glaze is at every point of an outline: the flanks that look at the windows, fading into the red of the reed
uo = lambda u, o: (.75 + (u + o) * .70711, .75 + (u - o) * .70711)      # the cut corner: u along it, o outwards
def _reed(c, o, r, k): return [(u, -y) for u, y in arc(c, -o, r, k)]
_b = [(-.84, .03), (-.615, .03)] + _reed(-.50, .37, .115, 6) + [(-.385, .03), (-.11, .03), (-.11, .49), (-.19, .50)]; BUO = _b + _reed(0, .585, .19, 8) + [(-u, o) for u, o in _b[::-1]]; BUND = [uo(*q) for q in BUO]; BUNB = BUND + [uo(.84, -.09), uo(-.84, -.09)]; WB = mir([.5, .5, .15, .03, 0, 0, .05, .3, .8, .95, .9, .2], [0] * 8); WBB = np.r_[WB, .5, .5]
MID = [uo(*q) for q in [(-.19, .44), (-.19, .50)] + _reed(0, .585, .19, 8) + [(.19, .50), (.19, .44)]]      # the middle reed alone
_a = [(-3.03, -1.49), (-2.34, -1.49)] + arc(-2.22, -1.67, .12, 7) + [(-2.10, -1.49), (-1.49, -1.49)]; INNER = _a + [(y, x) for x, y in _a[:-1][::-1]]
def move(p, x=0, y=0): return [(a + x, b + y) for a, b in p]
ZV = np.linspace(.6, BEND, 11)      # where the pieces of a bent bundle meet
def vein(n, path=None, zs=((.30, 2.9, "e"), (3.0, 6.9, "d"), (7.0, 11.2, "c"), (11.3, 15.2, "b"))):
    """Lines of light behind the middle reed of a corner bundle. They look at the building, so one sees the lit clay between the reeds, never the lamp. Bright at the foot, fading in three steps."""
    F = path or (lambda z: np.zeros((len(z), 2)))
    for z0, z1, l in zs:
        z = np.r_[z0, [q for q in ZV if z0 + .05 < q < z1 - .05], z1] if path else np.array([z0, z1]); s = F(z)
        for a, b in ((-.182, -.122), (.122, .182)): p, q = [np.c_[np.array(uo(u, .465)) + s, z] for u in (a, b)]; Q(n, light(35, l), np.stack([q[:-1], p[:-1], p[1:], q[1:]], 1)); p, q = [np.c_[np.array(uo(u, .474)) + s, z] for u in (a, b)]; path and Q(n, CLAY, np.stack([p[:-1], q[:-1], q[1:], p[1:]], 1), shade(1.3))
    if path is None:      # one plate behind each line, so that from the side one sees clay and not the back of a lamp
        for a, b in ((-.182, -.122), (.122, .182)): z0, z1 = zs[0][0], zs[-1][1]; p, q = uo(a, .474), uo(b, .474); Q(n, CLAY, [[[*p, z0], [*q, z0], [*q, z1], [*p, z1]]], shade(1.3))
def thread(n, path, zs=((.28, 3.0, "e"), (3.1, 6.0, "e"), (6.1, 8.8, "d")), zb=None, sc=None, piv=(0., 0.), tip=None):
    """What draws the bends at night: two lines of light in the hollow behind the reed of a bent pier, bright at the terrace and fading upwards. They are turned towards the flank of their own pier, and a long blade of bronze stands beside each: one sees the lit pale clay, never the lamp, not even mirrored in the windows behind."""
    zb = ZB if zb is None else zb; at = lambda p, z: np.c_[(np.array(p) - piv)[None] * (np.ones(len(z)) if sc is None else sc(z))[:, None] + piv + path(z), z]; cut = lambda a, b: np.r_[a, [q for q in zb if a + .05 < q < b - .05], b]
    for z0, z1, l in zs:
        z = cut(z0, z1)
        for sg in (-1, 1): a, b = [at((sg * x, y), z) for x, y in ((.0635, -.4825), (.0885, -.4575))][::sg]; Q(n, light(35, l), np.stack([b[:-1], a[:-1], a[1:], b[1:]], 1))
    lo, hi = zs[0][0] - .06, zs[-1][1] + .06; z = cut(lo, hi + .9) if tip is None else cut(0., tip); k = np.interp(z, [hi, hi + .9], [0, 1]) if tip is None else np.interp(z, [0, .6], [1, 0]) * 0
    for c in (-.100, .100): u = at((c * .80, -.585), z); v = u + (at((c, -.372), z) - u) * (1 - k)[:, None]; Q(n, INK, np.stack([u[:-1], v[:-1], v[1:], u[1:]], 1)[:, ::1 if c > 0 else -1])
def sconce(n, xf, w=.27, d=.38, h=.74, k=10):
    """A pleated cup of bronze at the foot of a corner bundle, dark on the outside. The lamp inside leans towards the clay, so from the street, from the side and from other towers one sees the clay glow and not the lamp. Origin: its lowest point on the wall, the wall behind it (+Y)."""
    t = np.linspace(0, np.pi, k + 1); f = np.where(np.arange(k + 1) % 2, .91, 1.0); ring = lambda q, v, e=0.: np.c_[-(w * q - e) * np.cos(t) * np.where(np.arange(k + 1) % k, f, 1), -(d * q - e) * np.sin(t) * f, np.full(k + 1, h * v)]; W = lambda P: apply(xf, np.asarray(P, float).reshape(-1, 3)).reshape(-1, 4, 3); band = lambda p, q: np.stack([p[:-1], p[1:], q[1:], q[:-1]], 1)
    s = [ring(q, v) for q, v in ((.16, 0), (.46, .30), (.74, .62), (.90, .865), (.915, .905), (.96, .905), (1.0, 1.0))]; ci = ring(1.0, 1.0, .016); cb = ring(.70, .62, .012); Q(n, FAN, W(np.concatenate([band(s[0], s[1]), band(s[1], s[2]), band(s[2], s[3]), band(s[3], s[4]), band(s[4], s[5]), band(s[5], s[6]), band(s[6], ci)]))); Q(n, INK, W(band(cb, ci)[:, ::-1]))
    for P, z, u, m in ((s[0], 0, -1., FAN), (cb, h * .62, 1., INK)): V, N = apply(xf, P, np.tile([0, 0, u], (k + 1, 1))); add(n, m, V, N, V[:, :2], [[0, i, i + 1] for i in range(1, k)])
    a, b, o = np.array([0, -.150, h * .655]), np.array([0, -.184, h * .685]), np.array([0, -.004, -.006]); x = np.array([.14, 0, 0]); Q(n, light(30, "h"), W([[a - x, b - x, b + x, a + x][::-1]])); Q(n, FR, W([[a - x + o, b - x + o, b + x + o, a + x + o]])); Q(n, FR, W([[[-w, .004, h], [w, .004, h], [w, .004, 0], [-w, .004, 0]]]))
# ---------------------------------------------------------------- rooms behind the glass, lit by real lamps: 4.4 m deep, beside a corner 1.4 m so that two walls can share a cell
DEEP, FLAT = 4.40, 1.42
TONES = np.array([[.80, .74, .64], [.74, .70, .64], [.62, .42, .30], [.86, .83, .77], [.56, .61, .55], [.76, .60, .44], [.48, .39, .32]]); WOOD = np.array([.24, .13, .08])
def _figures():
    """Four people as outlines, 1.7 m tall, seen from the front: legs, coat or shirt, arms, head, hair, each a flat shape of its own."""
    from shapely.geometry import Point, MultiPoint
    def limb(*q): c = [Point(x, z).buffer(a, 3) for x, z, a in q]; return unary_union([unary_union([a, b]).convex_hull for a, b in zip(c[:-1], c[1:])])
    def head(x, z, lean=0., long=False): o = affine(Point(0, 0).buffer(1, 4), x, z, .074, .108, lean); h = o.difference(affine(Point(0, 0).buffer(1, 4), x - .030, z - .045, .078, .105, lean)); return [(unary_union([o, limb((x, z - .08, .046), (x * .6, z - .19, .055))]), "skin"), (unary_union([h, limb((x + .05, z, .035), (x + .075, z - .19, .030))]) if long else h, "hair")]
    from shapely.affinity import scale as sc_, translate as tr_, rotate as ro_
    affine = lambda g, x, z, a, b, lean: tr_(ro_(sc_(g, a, b, origin=(0, 0)), lean, origin=(0, 0)), x, z)
    hull = lambda *q: MultiPoint([p for x, z, a in q for p in Point(x, z).buffer(a, 3).exterior.coords]).convex_hull
    shirt = hull((-.155, 1.40, .055), (.155, 1.40, .055), (.0, 1.08, .130), (0, .93, .150)); shoe = lambda x: hull((x - .02, .035, .035), (x + .05, .03, .03))
    legs = lambda a, b: unary_union([limb((-.075, .90, .085), (a, .48, .062), (a - .01, .10, .045)), limb((.080, .90, .085), (b, .48, .062), (b + .02, .10, .045)), shoe(a - .01), shoe(b + .02)])
    dress = hull((-.12, 1.38, .05), (.12, 1.38, .05), (0, 1.12, .100)).union(hull((0, 1.10, .100), (-.02, .92, .150), (-.09, .42, .10), (.11, .42, .10)))
    F = [[(legs(-.10, .12), "low"), (shirt, "top"), (limb((.185, 1.38, .050), (.265, 1.12, .042), (.13, 1.18, .036)), "arm"), (limb((-.185, 1.38, .050), (-.225, 1.10, .042), (-.200, .86, .036)), "arm"), *head(.005, 1.615, 4)],      # a cup in the hand
        [(unary_union([limb((-.06, .45, .05), (-.07, .10, .036)), limb((.06, .45, .05), (.075, .10, .036)), shoe(-.07), shoe(.075)]), "skin"), (dress, "top"), (limb((.155, 1.36, .042), (.29, 1.13, .034), (.145, .99, .032)), "arm"), (limb((-.155, 1.36, .042), (-.20, 1.10, .034), (-.215, .87, .030)), "arm"), *head(-.01, 1.585, -5, True)],      # a dress, one hand on the hip
        [(legs(-.055, .15), "low"), (shirt, "top"), (limb((.185, 1.38, .050), (.275, 1.18, .042), (.115, 1.55, .034)), "arm"), (limb((-.185, 1.38, .050), (-.215, 1.12, .042), (-.13, .92, .036)), "arm"), *head(.02, 1.62, -9)],      # on the telephone, the other hand in his pocket
        [(legs(-.08, .085), "low"), (hull((-.13, 1.37, .05), (.13, 1.37, .05), (0, 1.10, .115), (-.02, .78, .155), (.03, .78, .15)), "top"), (limb((.165, 1.36, .044), (.215, 1.12, .038), (.03, 1.17, .034)), "arm"), (limb((-.165, 1.36, .044), (-.215, 1.12, .038), (-.03, 1.15, .034)), "arm"), (hull((-.10, 1.17, .008), (.11, 1.19, .008), (.09, 1.31, .008), (-.09, 1.29, .008)), "book"), *head(-.005, 1.59, 6, True)]]      # reading
    return [[(np.asarray(v, float), t, k, i) for i, (g, k) in enumerate(f) for q in kit._parts(g.simplify(.006)) for v, t in [kit._tri(q)]] for f in F]
FIGURES = _figures()
def body(n, x, y, z, r):
    """Somebody a good step behind the window, half turned away: a flat figure whose shading is bent as on a round body."""
    c, l = TONES[r.integers(7)] * r.uniform(.30, .55), np.array([[.10, .11, .15], [.20, .17, .13], [.07, .07, .08], [.26, .20, .15]][r.integers(4)]); col = dict(low=l, top=c, arm=c * .82, skin=np.array([.42, .25, .17]), hair=np.array([.06, .04, .03]), book=np.array([.8, .76, .66])); a = np.radians(r.uniform(20, 40) * r.choice([-1, 1])); s = r.uniform(.96, 1.06)
    for v, t, k, i in FIGURES[r.integers(4)]: u, w = v[:, 0] * s, v[:, 1] * s; b = np.clip((v[:, 0] - v[:, 0].mean()) / max(np.ptp(v[:, 0]) / 2, .05), -1, 1) * .62; N = np.c_[b, -np.ones(len(v)), 0 * b + .1]; d = -.012 * i; add(n, WALL, np.c_[x + u * np.cos(a) - d * np.sin(a), y + u * np.sin(a) + d * np.cos(a), z + w], np.c_[N[:, 0] * np.cos(a) - N[:, 1] * np.sin(a), N[:, 0] * np.sin(a) + N[:, 1] * np.cos(a), N[:, 2]], v, t, col[k])
def sofa(n, x, y, z, w, c):
    """Low, with arms and loose cushions; it looks at the window."""
    c = np.asarray(c, float); q = lambda x0, x1, y0, y1, z0, z1, f="xXyZ", t=1.: bx(n, WALL, x0, x1, y0, y1, z + z0, z + z1, f, c * t); q(x - w, x + w, y + .03, y + .78, .10, .38, "yZ", .8); q(x - w, x + w, y + .60, y + .78, .38, .78, "yZ", .9); [q(x + s * w - .08, x + s * w + .08, y, y + .80, .06, .60) for s in (-1, 1)]
    for a, b in ((-w + .09, -.01), (.01, w - .09)): q(x + a, x + b, y, y + .60, .39, .52, "xXyZ", 1.15); Q(n, WALL, [[[x + a, y + .44, z + .52], [x + b, y + .44, z + .52], [x + b, y + .58, z + .92], [x + a, y + .58, z + .92]], [[x + a, y + .58, z + .92], [x + b, y + .58, z + .92], [x + b, y + .74, z + .90], [x + a, y + .74, z + .90]]], c * 1.1)
def plant(n, x, y, z, r, h=1.2, k=8):
    """A house plant in a pot: long leaves that arch over."""
    lathe(n, WALL, [(.11, z), (.15, z + .30), (.12, z + .30)], 7, T(x, y, 0), C=[.62, .56, .48]); P = []
    for a in np.arange(k) / k * TAU + r.uniform(0, 1): u, w, l, t = np.array([np.cos(a), np.sin(a), 0]), np.array([-np.sin(a), np.cos(a), 0]), h * r.uniform(.7, 1.1), r.uniform(.25, .5); o = np.array([x, y, z + .28]); m, e = o + u * l * t * .5 + [0, 0, l * .72], o + u * l * t * 1.15 + [0, 0, l * r.uniform(.6, .95)]; b = .055; P += [[o - w * .02, o + w * .02, m + w * b, m - w * b], [m - w * b, m + w * b, e + w * .008, e - w * .008]]
    P = np.clip(np.array(P), [-1.42, -99, -99], [1.42, 99, 999]); Q(n, WALL, P, np.array([.10, .19, .07]) * np.repeat(r.uniform(.6, 1.3, k), 2)[:, None])
def kitchen(n, z, f0, d, sg, r):
    """A row of cupboards along the back wall: doors with dark joints, a stone top, shelves above, a tap, a kettle, bowls."""
    y, c, t = d - .56, TONES[r.integers(7)] * .62, np.array([.30, .17, .10]) * r.uniform(.8, 1.3); e = np.linspace(-1.34, 1.34, 5); f = lambda a, b, y, u, v: [[a + .007, y, u], [b - .007, y, u], [b - .007, y, v], [a + .007, y, v]]; bx(n, WALL, -1.34, 1.34, y + .02, d, f0, z + .92, "xXy", [.05, .045, .04]); bx(n, WALL, -1.38, 1.38, y - .03, d, z + .92, z + .96, "xXyZ", [.60, .57, .51]); bx(n, WALL, -1.34, 1.34, d - .34, d, z + 1.64, z + 2.36, "xXyz", t * .35)
    P = [f(a, b, y, f0 + .10, z + .90) for a, b in zip(e[:-1], e[1:])] + [f(a, b, d - .352, z + 1.63, z + 2.36) for a, b in zip(e[:-1], e[1:])]; Q(n, WALL, P, np.r_[c * r.uniform(.92, 1.06, (4, 1)), t * r.uniform(.85, 1.15, (4, 1))]); x = -sg * .55; bx(n, FR, x - .012, x + .012, d - .16, d - .136, z + .96, z + 1.24, "xXy"); bx(n, FR, x - .012, x + .012, d - .34, d - .136, z + 1.22, z + 1.244, "xXyzZ")
    lathe(n, WALL, [(.085, z + .96), (.095, z + 1.02), (.045, z + 1.15), (0, z + 1.17)], 8, T(sg * .85, d - .25, 0), C=[.42, .09, .06]); lathe(n, WALL, [(.05, z + .96), (.13, z + 1.04), (.11, z + 1.04), (0, z + .99)], 8, T(sg * .30, d - .28, 0), C=[.72, .68, .60]); bx(n, WALL, -sg * .05 - .15, -sg * .05 + .15, d - .05, d - .02, z + .97, z + 1.33, "xXyZ", [.34, .20, .12])
def room(n, z, h, kind, r, d=FLAT, x0=-1.44, x1=1.44):
    """kind: 0 dark, -1 dark with a door left ajar at the back, 1 ceiling lamps, 2 hanging globe, 3 closed sheer curtains, 4 table lamp, 5 kitchen, 6 one small lamp."""
    w = TONES[r.integers(len(TONES))] * (1.0 if kind > 0 else .55); f0, c = z + .10, z + h - .28; y0 = .15; K = [27, 27, 30, 22, 30, 27, 35][r.integers(7)]; far = d > 2; ym = 1.9 if far else .66
    v = np.array([[x0, y0, f0], [x1, y0, f0], [x1, d, f0], [x0, d, f0], [x0, y0, c], [x1, y0, c], [x1, d, c], [x0, d, c]]); Q(n, WALL, [v[[0, 1, 2, 3]], v[[4, 7, 6, 5]], v[[0, 3, 7, 4]], v[[1, 5, 6, 2]], v[[3, 2, 6, 7]]], [[.30, .17, .09], [.95, .92, .86], w, w * .92, w * r.uniform(.6, 1)])
    dark = [.05, .045, .045]; sg = 1 if r.random() < .5 else -1; big = 1.75 if far else 1.0; L = lambda k, x, y, s: disc(n, light(K, k), x, y, c - .015, s * 1.06, 14)
    if kind == 1:
        q, m = r.uniform(.8, 1.15), r.integers(3) if far else 0
        if m == 0: [L("g", x, ym, .085 * q * (1.45 if far else 1)) for x in (-.72, .72)]
        if m == 1: lathe(n, light(K, "e"), [(0, c - .20), (.17, c - .185), (.29, c - .11), (.32, c - .02)], 18, T(sg * .15, ym, 0)); [L("g", x, d - .6, .095 * q) for x in (-.8, .8)]
        if m == 2: [L("g", x, d - .5, .10 * q) for x in (-.9, 0, .9)]; bx(n, WALL, -1.43, 1.43, d - .84, d - .81, c - .16, c, "yYz", w * .9)
    if kind == 2: s = .20 * (1.3 if far else 1); lathe(n, light(K, "e"), [(0, -.11), (s, -.11), (s * .92, .13)], 18, T(sg * .62, ym, z + 2.0), crease=60); disc(n, WALL, sg * .62, ym, z + 2.12, s * .92, 9, True, dark); L("f", -sg * .80, ym + .3, .17 * big); Q(n, WALL, [[[sg * .62 - .008, ym, z + 2.12], [sg * .62 + .008, ym, z + 2.12], [sg * .62 + .008, ym, c], [sg * .62 - .008, ym, c]]], [dark])
    if kind == 3:
        L("g", 0, 1.9 if far else .85, .17)
        for a, b in ((-1.36, -.08), (.08, 1.36)): x = np.linspace(a, b, 10); y = .24 + .05 * (np.arange(10) % 2); P = np.stack([np.c_[x, y, 0 * x + f0], np.c_[x, y, 0 * x + c]], 1); q = np.stack([P[:-1, 0], P[1:, 0], P[1:, 1], P[:-1, 1]], 1); Q(n, SHEER, q)
    if kind == 4: shade_lamp(n, "f", sg * .95, d - .45, z + 1.12, .19, .24, 8, 22); lathe(n, FR, [(.07, z + .85), (.018, z + .88), (.018, z + 1.0)], 6, T(sg * .95, d - .45, 0)); L("f", -sg * .7, ym, .10 * big); bx(n, WALL, sg * .95 - .3, sg * .95 + .3, d - .65, d - .25, f0, z + .85, "xXyZ", [.20, .11, .06])
    if kind == 5: Q(n, light(30, "g"), [[[sg * .3 - .75, d - .30, z + 1.62], [sg * .3 - .75, d - .24, z + 1.62], [sg * .3 + .75, d - .24, z + 1.62], [sg * .3 + .75, d - .30, z + 1.62]]]); L("f", -sg * .6, ym, .11 * big); kitchen(n, z, f0, d, sg, r)
    if kind == 6: shade_lamp(n, "f", sg * .8, d - .5, z + 1.48, .17, .26, 8, 22); bx(n, WALL, sg * .8 - .015, sg * .8 + .015, d - .515, d - .485, f0, z + 1.36, "xXy", dark); L("f", -sg * .7, ym, .06)
    if kind in (1, 2, 4, 6):
        a = -sg * r.uniform(.3, .8); q = r.uniform(.35, .62); Q(n, WALL, [[[a - q, d - .01, z + 1.25], [a + q, d - .01, z + 1.25], [a + q, d - .01, z + 1.95], [a - q, d - .01, z + 1.95]]], [TONES[r.integers(7)] * r.uniform(.2, .9)])
        a = sg * r.uniform(.1, .4); y = d - .82 if not far else r.uniform(2.0, d - .9)
        if kind == 4 and far: bx(n, WALL, a - .7, a + .7, y, y + .7, z + .80, z + .84, "xXyYzZ", WOOD); [bx(n, WALL, a + s - .03, a + s + .03, y + .05, y + .65, f0, z + .80, "xXy", WOOD) for s in (-.62, .62)]; chair(n, a + .1, y - .15, -1, z=f0)
        elif far or r.random() < .5: sofa(n, a, y, f0, .92, TONES[r.integers(7)] * r.uniform(.30, .60))
        if r.random() < .5: plant(n, -sg * 1.05, ym + .25 if far else .95, f0, r)
    if far and kind in (1, 2): bx(n, WALL, -sg * 1.285 - .15, -sg * 1.285 + .15, .9, 2.4, f0, z + (.75 if kind == 1 else 2.1), "xXyZ", TONES[r.integers(7)] * .5)      # a sideboard or a bookcase along the side wall
    if kind > 0 and kind != 3 and r.random() < .16: body(n, r.choice([-.7, .7]) + r.uniform(-.2, .2), r.uniform(1.3, 2.0) if far else 1.12, f0, r)
    if kind != 3:
        for a, b in ((-1.36, -.10), (.10, 1.36)):
            u = r.random()
            if u < (.30 if kind > 0 else .55): h1 = r.choice([.35, .6, .9, 1.4, 2.3]) if kind <= 0 else r.choice([.35, .5, .8]); Q(n, WALL, [[[a, .19, c - h1], [b, .19, c - h1], [b, .19, c], [a, .19, c]]], [np.array([.75, .72, .66]) * r.uniform(.6, 1)])
            elif u < .72: q = r.uniform(.18, .36); l, m = (a, a + q) if r.random() < .5 else (b - q, b); Q(n, WALL, [[[l, .20, f0], [m, .24, f0], [m, .24, c], [l, .20, c]]], [TONES[r.integers(7)] * .8])
    if kind < 0: x, w = r.choice([-.95, 0, .95]), r.uniform(.04, .12); Q(n, light(27, "a"), [[[x - w, d - .012, f0], [x + w, d - .012, f0], [x + w, d - .012, z + 2.2], [x - w, d - .012, z + 2.2]]]); Q(n, light(27, "a"), [[[x - w, d - .9, f0 + .006], [x + w, d - .9, f0 + .006], [x + w, d - .02, f0 + .006], [x - w, d - .02, f0 + .006]]])      # a door left ajar, and its light on the floor
def seal(n, a, b, y, z0, z1): Q(n, FR, [[[a - .02, y, z0 - .004], [a - .02, .165, z1], [b + .02, .165, z1], [b + .02, y, z0 - .004]]])      # from the head of the frame to the ceiling: no room light behind the fans
def windows(n, z, r, h=H, sill=.42, head=2.76):
    for a, b in ((-1.29, -.11), (.11, 1.29)):
        fr(n, FR, a, b, z + sill, z + head, .055, .03, .13); Q(n, GLASS, [[[a + .05, .11, z + sill + .05], [b - .05, .11, z + sill + .05], [b - .05, .11, z + head - .05], [a + .05, .11, z + head - .05]]]); t = z + 2.12; Q(n, FR, [[[a + .05, .05, t], [b - .05, .05, t], [b - .05, .05, t + .045], [a + .05, .05, t + .045]], [[a + .05, .05, t + .045], [b - .05, .05, t + .045], [b - .05, .11, t + .045], [a + .05, .11, t + .045]]]); bx(n, FR, a - .02, b + .02, -.075, .10, z + sill - .045, z + sill, "yzZ"); seal(n, a, b, .12, z + head, z + h - .277)
def spandrels(n, zs):
    for z0, z1 in zs: [fan(n, a, b, z0, z1, .07) for a, b in ((-1.30, -.10), (.10, 1.30))]
LIT = [[0, 0, 0, 0, 0], [0, 0, 6, 0, 0], [3, 0, 0, -1, 0], [0, 0, 0, 4, 0], [1, 0, 6, 0, 2], [0, 2, 0, 3, 5], [4, 1, 6, 0, 3], [2, 0, 1, 4, 1], [5, 1, 0, 1, 2], [1, 2, 1, 3, 6], [6, 1, 1, 1, 0]]; NEAR = [[0, 0, 1, 0, 0], [1, 0, -1, 3, 0], [0, 4, 2, 0, 1], [0, 0, 0, 0, 2]]      # which rooms are lit, from the darkest pattern to the brightest
def infill():
    """The unit of the wall: one flat of 3 m, five floors, two windows each. in0…10 with deep rooms, nr0…3 for the bay beside a corner."""
    for t, d, P in (("in", DEEP, LIT), ("nr", FLAT, NEAR)):
        for i, k in enumerate(P): n, r = f"{A}{t}{i}", np.random.default_rng((100 if t == "in" else 160) + i); [(room(n, f * H, H, q, r, d), windows(n, f * H, r)) for f, q in enumerate(k)]; spandrels(n, [(f * H - .34, f * H + .375) for f in range(5)])
    z = 4 * H + .44 + np.arange(16) * .145      # the fifth floor of some drawers holds machines: louvres before the windows. louv: a dim lamp behind them, louvd: dark
    for n, a, b in ((f"{A}{q}", *w) for q in ("louv", "louvd") for w in ((-1.29, -.11), (.11, 1.29))): Q(n, FR, [[[a, -.075, q], [b, -.075, q], [b, .0, q + .10], [a, .0, q + .10]] for q in z] + [[[c, -.08, z[0] - .02], [c, .025, z[0] - .02], [c, .025, z[-1] + .13], [c, -.08, z[-1] + .13]][::s] for c in (a, b) for s in (1, -1)] + [[[a, -.08, z[-1] + .13], [b, -.08, z[-1] + .13], [b, .03, z[-1] + .13], [a, .03, z[-1] + .13]]]); n == f"{A}louv" and Q(n, light(27, "a"), [[[a + .01, .022, z[0]], [b - .01, .022, z[0]], [b - .01, .022, z[-1] + .12], [a + .01, .022, z[-1] + .12]]])
    for n, l in ((f"{A}sill", "f"), (f"{A}sill1", "e")):      # light under two windows of one storey: a bronze lip hangs from the window sill, the lamp on its back looks at the building and washes the folded bronze below, fading downwards. From in front and from below one never sees it
        for a, b in ((-1.27, -.13), (.13, 1.27)):
            Q(n, FAN, [[[a, -.175, .345], [b, -.175, .345], [b, .03, .372], [a, .03, .372]], [[a, -.175, .215], [b, -.175, .215], [b, -.175, .345], [a, -.175, .345]], [[a, -.160, .215], [b, -.160, .215], [b, -.175, .215], [a, -.175, .215]]]); Q(n, INK, [[[b, -.160, .215], [a, -.160, .215], [a, -.160, .340], [b, -.160, .340]], [[a, -.160, .340], [a, .03, .366], [b, .03, .366], [b, -.160, .340]]] + [[[x, -.175, .215], [x, -.175, .345], [x, .03, .372], [x, .03, .30]][::s] for x in (a, b) for s in (1, -1)]); Q(n, light(30, l), [[[b - .05, -.154, .240], [a + .05, -.154, .240], [a + .05, -.154, .322], [b - .05, -.154, .322]]])
BOOK = np.array([[.42, .10, .07], [.10, .14, .24], [.60, .52, .38], [.09, .20, .14], [.72, .66, .56], [.30, .17, .09], [.50, .34, .12], [.16, .13, .13], [.55, .20, .12], [.34, .38, .40]])
def books(n, r, x0, x1, y, zs, n1=1.0, gap=.12):
    """Rows of spines on shelves whose tops are at the heights zs: groups, gaps, some lying in piles."""
    P, C = [], []
    for z in zs:
        x = x0 + .02
        while x < x1 - .06:
            if r.random() < gap * .5: x += r.uniform(.05, .22); continue
            if r.random() < .05 and x < x1 - .28: h = 0; w = r.uniform(.20, .26); [P.append([[x, y, z + .035 * i], [x + w, y, z + .035 * i], [x + w, y, z + .035 * i + .031], [x, y, z + .035 * i + .031]]) or C.append(BOOK[r.integers(10)] * r.uniform(.4, .8)) for i in range(r.integers(2, 5))]; x += w + .03; continue
            c = BOOK[r.integers(10)]; h0 = r.uniform(.20, .32)
            for _ in range(r.integers(1, 5)):
                w, h, t = r.uniform(.028, .066) * n1, h0 * r.uniform(.80, 1.08), r.uniform(-.006, .006)
                if x + w > x1: break
                P.append([[x, y, z], [x + w - .004, y, z], [x + w - .004 + t, y, z + h], [x + t, y, z + h]]); C.append(c * r.uniform(.45, .90)); x += w
    Q(n, WALL, P, np.array(C))
def chair(n, x, y, b=1, c=WOOD, z=.06): z -= .06; bx(n, WALL, x - .21, x + .21, y - .21, y + .21, z + .44, z + .49, "xXyYZ", c); bx(n, WALL, x - .20, x + .20, y + b * .20 - .015, y + b * .20 + .015, z + .62, z + .92, "yYZz", c); bx(n, WALL, x - .02, x + .02, y + b * .20 - .01, y + b * .20 + .01, z + .49, z + .62, "yY", c); Q(n, WALL, [[[x + s * .19 - .015, y + b_ * .19, z + .06], [x + s * .19 + .015, y + b_ * .19, z + .06], [x + s * .19 + .015, y + b_ * .19, z + .44], [x + s * .19 - .015, y + b_ * .19, z + .44]] for s in (-1, 1) for b_ in (-1, 1)], c)
def boards(n, sg, y0, y1, z0, z1, c, r, w=.90, x=1.492, gap=.02):
    """Timber panels on a side wall (sg: -1 left, 1 right), one bay wide, with open joints."""
    m = max(1, round((y1 - y0) / w)); e = np.linspace(y0, y1, m + 1); Q(n, WALL, [[[sg * x, a + gap / 2, z0], [sg * x, b - gap / 2, z0], [sg * x, b - gap / 2, z1], [sg * x, a + gap / 2, z1]][::-sg] for a, b in zip(e[:-1], e[1:])], np.asarray(c)[None] * r.uniform(.82, 1.12, (m, 1)))
def drape(n, sg, y0, y1, z0, z1, c, k=9, x=1.40):
    """A curtain drawn aside, hanging along a side wall in deep folds."""
    y = np.linspace(y0, y1, k + 1); x_ = sg * (x - .10 * (np.arange(k + 1) % 2)); P = lambda z: np.c_[x_, y, 0 * y + z]; a, b = P(z0), P(z1); Q(n, WALL, np.stack([a[:-1], a[1:], b[1:], b[:-1]], 1)[:, ::-sg], np.asarray(c)[None] * np.where(np.arange(k) % 2, .80, 1.05)[:, None])
def beams(n, d, c, k=3): [bx(n, WALL, -1.49, 1.49, y - .07, y + .07, c - .20, c - .003, "yYz", [.24, .13, .075]) for y in np.linspace(.75, d - .75, k)]
def salon(n, r, k, d=FLAT, top=6.2):
    """The garden room behind a terrace: two floors high, glass to the ground, a deep trough of light in front of it. k: 0 library with a gallery half-way up, 1 dining room with panelling and a long curtain, 2 winter garden with trellis and tall plants. Every wall has something as wide as a door or a person on it, so one reads how high the room is."""
    big = d > 2; w = [np.array([.17, .095, .055]), np.array([.72, .64, .52]), np.array([.50, .44, .33])][k]; y0, f0, c = .16, .06, top - .28; ym = 1.8 if big else .8; s_ = 1.4985; v = np.array([[-s_, y0, f0], [s_, y0, f0], [s_, d, f0], [-s_, d, f0], [-s_, y0, c], [s_, y0, c], [s_, d, c], [-s_, d, c]]); Q(n, WALL, [v[[0, 1, 2, 3]], v[[4, 7, 6, 5]], v[[3, 2, 6, 7]], v[[0, 3, 7, 4]], v[[1, 5, 6, 2]]], [[.27, .155, .085], [.84, .78, .68], w, w * [.42, 1, 1][k], w * [.42, 1, 1][k]]); oak = np.array([.36, .205, .115])
    if k == 0:
        lo, hi, g = np.arange(.86, 2.9, .41), np.arange(3.55, 5.5, .42), 3.12; [bx(n, WALL, -1.42, 1.42, d - .28, d, z - .03, z, "yZz", oak * .8) for z in [*lo, *hi]]; bx(n, WALL, -1.42, 1.42, d - .34, d, f0, .60, "yZ", oak * .7); [bx(n, WALL, *sorted((q * 1.46, q * 1.42)), d - .30, d, f0, 5.6, "Xy" if q < 0 else "xy", oak * .7) for q in (-1, 1)]; books(n, r, -1.41, 1.41, d - .20, lo[:5], 1.0); books(n, r, -1.41, 1.41, d - .20, hi, 1.55, .2)
        for q in (-1, 1): boards(n, q, .22, d - .32, .16, 2.96, oak, r); boards(n, q, .22, d - .32, 3.02, 5.62, oak * .9, r)
        if big:      # the gallery: floor, rail, a lamp under its edge for the lower shelves; under it a reading table with two chairs
            ye = d - 1.12; bx(n, WALL, -1.48, 1.48, ye, d - .28, g - .10, g, "yzZ", oak); bx(n, FR, -1.48, 1.48, ye + .02, ye + .06, g + 1.02, g + 1.07, "yYzZ"); bx(n, FR, -1.48, 1.48, ye + .03, ye + .05, g + .10, g + .13, "yZ"); x = np.linspace(-1.42, 1.42, 18); Q(n, FR, np.stack([np.c_[x + a, 0 * x + ye + .035, 0 * x + b] for a, b in ((-.009, g), (.009, g), (.009, g + 1.03), (-.009, g + 1.03))], 1)); Q(n, light(30, "f"), [[[-1.3, ye + .10, g - .108], [-1.3, ye + .13, g - .108], [1.3, ye + .13, g - .108], [1.3, ye + .10, g - .108]]]); beams(n, d - 1.2, c, 2)
            Q(n, WALL, [[[-1.2, .75, .066], [1.2, .75, .066], [1.2, 2.75, .066], [-1.2, 2.75, .066]], [[-1.1, .85, .070], [1.1, .85, .070], [1.1, 2.65, .070], [-1.1, 2.65, .070]]], [[.10, .03, .025], [.26, .07, .045]]); bx(n, WALL, -1.0, 1.0, 1.5, 2.3, .72, .77, "xXyYzZ", WOOD); [bx(n, WALL, x - .04, x + .04, 1.6, 2.2, f0, .72, "xXy", WOOD) for x in (-.85, .85)]; [shade_lamp(n, "e", x, 1.9, 1.06, .13, .14, 7) for x in (-.45, .55)]; [bx(n, FR, x - .012, x + .012, 1.888, 1.912, .77, 1.0, "xXy") for x in (-.45, .55)]; chair(n, -.5, 1.25, -1); chair(n, .45, 1.3, -1); books(n, r, -.25, .30, 1.72, [.775], 1.2, .5)
        else: disc(n, light(30, "f"), 0, .55, c - .02, .22, 14)
        [rod(n, "e", x, ym + y, z, c) for x, y, z in (((-.78, 0, 3.75), (-.62, .12, 4.35), (.62, -.05, 4.15), (.80, .10, 3.55)) if big else ((-.70, 0, 3.6), (-.56, .06, 4.1)))]
    if k == 1:
        Q(n, WALL, [[[a, d - .02, 1.3], [b, d - .02, 1.3], [b, d - .02, 4.0], [a, d - .02, 4.0]] for a, b in ((-1.15, -.42), (-.36, .36), (.42, 1.15))], [[.10, .16, .20], [.34, .36, .32], [.62, .52, .36]]); Q(n, WALL, [[[-1.0, d - .03, 1.6], [-.42, d - .03, 1.9], [-.42, d - .03, 2.7], [-1.0, d - .03, 2.3]], [[-.36, d - .03, 1.95], [.36, d - .03, 2.6], [.36, d - .03, 3.3], [-.36, d - .03, 2.75]], [[.42, d - .03, 2.65], [1.0, d - .03, 2.4], [1.0, d - .03, 3.5], [.42, d - .03, 3.35]]], [.70, .62, .48]); [disc(n, light(30, "f"), x, d - .5, c - .02, .17, 14) for x in (-.6, .6)]
        ya = 1.55 if big else .75; drape(n, -1, .20, ya, f0, c, [.30, .085, .055], 11 if big else 6); drape(n, 1, .20, .20 + (ya - .2) * .5, f0, c, [.30, .085, .055], 6 if big else 4); bx(n, FR, -1.49, 1.49, .23, .26, c - .10, c - .06, "yz")      # wine-red curtains on both sides, drawn back
        [boards(n, q, a, d - .06, z0, z1, np.array(t), r, .90, x) for q, a in ((-1, ya + .1), (1, ya * .6 + .15)) for z0, z1, t, x in ((.10, .98, (.34, .20, .12), 1.488), (1.10, 4.10, (.86, .77, .63), 1.488), (4.22, c - .15, (.80, .71, .58), 1.488))]; [bx(n, WALL, *sorted((q * 1.4985, q * 1.455)), .3, d, .99, 1.06, "yZ" + "Xx"[q > 0], [.34, .20, .12]) for q in (-1, 1)]; bx(n, WALL, -1.49, 1.49, d - .05, d, f0, 1.06, "yZ", [.34, .20, .12])
        [rod(n, "e", x, ym, z, c) for x, z in (((-.90, 2.45), (-.45, 2.75), (0, 2.5), (.45, 2.8), (.90, 2.45)) if big else ((-.45, 2.9), (-.25, 3.4), (.5, 3.2)))]
        if big: bx(n, WALL, -1.2, 1.2, 1.4, 2.25, .72, .77, "xXyYzZ", [.50, .46, .40]); [bx(n, WALL, x - .05, x + .05, 1.5, 2.15, f0, .72, "xXy", WOOD) for x in (-.9, .9)]; [chair(n, x, y, b) for x in (-.8, 0, .8) for y, b in ((1.12, -1), (2.52, 1))]; [disc(n, WALL, x, y, .776, .12, 8, True, (1.1, 1.08, 1.0)) for x in (-.8, 0, .8) for y in (1.58, 2.07)]; bx(n, WALL, -.95, .95, d - .50, d - .06, f0 + .12, .86, "xXyZ", WOOD); shade_lamp(n, "e", -.70, d - .28, 1.18, .16, .22); bx(n, FR, -.712, -.688, d - .292, d - .268, .86, 1.08, "xXy"); plant(n, .62, d - .30, .80, r, .7, 6)
        else: bx(n, WALL, -1.0, 1.0, d - .45, d - .05, f0, .82, "xXyZ", WOOD); [disc(n, WALL, x, d - .06, 1.0 + .02 * i, .13, 8, False, (.9, .88, .8)) for i, x in enumerate((-.6, .1, .7))]
    if k == 2:
        x = np.linspace(-1.48, 1.37, 11); [bx(n, WALL, a, a + .12, d - .09, d, f0, c, "xXy", [.42, .26, .16]) for a in x]; [disc(n, light(30, "f"), x, y, .075, .11, 12, True) for x, y in ((-.9, d - .35), (0.1, d - .30), (1.15, d - .35))]; [rod(n, "e", x, ym + y, z, c) for x, y, z in ((-.62, 0, 3.1), (-.48, .10, 3.6), (-.36, -.06, 2.8))]; [disc(n, light(30, "f"), x, y, c - .02, .18, 14) for x, y in ((-.75, d - .9), (.75, d - .9))]
        for q in (-1, 1):      # a trellis of bronze rods, a hand from the wall, bays of 60 cm
            ys = np.arange(.45, d - .2, .60); zt = np.arange(.70, c - .3, .75); Q(n, FR, [[[q * 1.44, y - .014, f0], [q * 1.44, y + .014, f0], [q * 1.44, y + .014, c], [q * 1.44, y - .014, c]][::-q] for y in ys] + [[[q * 1.445, .3, z - .012], [q * 1.445, d - .1, z - .012], [q * 1.445, d - .1, z + .012], [q * 1.445, .3, z + .012]][::-q] for z in zt])
        plant(n, 1.08, d - .75 if big else .72, f0, r, 2.3, 9); plant(n, -1.10, 3.1 if big else .95, f0, r, 1.7, 7)
        if big: beams(n, d, c); bx(n, WALL, .15, 1.2, 1.95, 2.95, f0, .55, "xXyYZ", [.20, .11, .08]); lathe(n, WALL, [(.05, .06), (.05, .72), (.42, .72), (.42, .75), (0, .75)], 8, T(-.6, 1.5, 0), C=[.55, .50, .42]); chair(n, -1.1, 1.6, 1); chair(n, -.2, 1.25, -1)
    Q(n, light(30, "f"), [[[-1.36, d - .34, c - .012], [-1.36, d - .24, c - .012], [1.36, d - .24, c - .012], [1.36, d - .34, c - .012]]]); bx(n, FR, -1.38, 1.38, d - .36, d - .345, c - .12, c, "yYz"); seal(n, -1.42, 1.42, .12, top - .30, c)      # a slot in the ceiling that washes the back wall: the garden rooms are the brightest rooms of the house
    bx(n, FR, -.125, .125, .015, .16, .06, 6.60, "xXyY")      # the post in the middle: a real one, 25 x 15 cm, that overlaps both frames
    for a, b in ((-1.42, -.12), (.12, 1.42)):      # the frames run 3 cm into the clay of the slim piers beside them
        fr(n, FR, a, b, .06, top - .30, .06, .02, .13); Q(n, "f_clear", [[[a + .05, .11, .12], [b - .05, .11, .12], [b - .05, .11, top - .36], [a + .05, .11, top - .36]]])
        for t in (2.35, 4.2): bx(n, FR, a + .05, b - .05, .04, .11, t, t + .06, "yzZ")
    # the trough: 44 cm deep, the garden side leans over the lamp at its bottom: hidden from everything that does not stand right above it
    a, b = -1.25, 1.25; Q(n, FR, [[[a, -.76, .02], [b, -.76, .02], [b, -.68, .50], [a, -.68, .50]], [[a, -.68, .50], [b, -.68, .50], [b, -.655, .50], [a, -.655, .50]], [[b, -.40, .02], [a, -.40, .02], [a, -.40, .24], [b, -.40, .24]], [[a, -.42, .24], [b, -.42, .24], [b, -.40, .24], [a, -.40, .24]], [[a, -.40, .02], [a, -.76, .02], [a, -.68, .50], [a, -.40, .24]], [[b, -.76, .02], [b, -.40, .02], [b, -.40, .24], [b, -.68, .50]]])
    Q(n, INK, [[[b, -.735, .05], [a, -.735, .05], [a, -.655, .50], [b, -.655, .50]], [[a, -.42, .05], [b, -.42, .05], [b, -.42, .24], [a, -.42, .24]], [[a, -.735, .05], [b, -.735, .05], [b, -.42, .05], [a, -.42, .05]]]); Q(n, light(30, "f"), [[[a + .05, -.722, .075], [b - .05, -.722, .075], [b - .05, -.662, .075], [a + .05, -.662, .075]]])
    fan(n, -1.41, -.10, top - .34, top + .375, .07); fan(n, .10, 1.41, top - .34, top + .375, .07)
def soffit(n, m, prof, z, C=None): [add(n, m, np.c_[v, np.full(len(v), z)], np.tile([0, 0, -1.], (len(v), 1)), v, t, C) for g in kit._parts(Polygon(prof).buffer(0)) for v, t in [kit._tri(g)]]
def upper(n, g, r, z1=U, k=6):
    """The slim pier above the garden doors: it stands on a corbel of three steps, closed below, with a gilded drop."""
    o, z = [-.060, -.040, -.020, 0], [5.86, 6.02, 6.16, 6.30]; q = outline_of(MINOR, True, 40); c = np.r_[shade(g), .8]; soffit(n, CLAY, q[0] + q[-1] * o[0], z[0], c * [.9, .9, .9, 1]); lathe(n, "gold", [(0, 5.70), (.036, 5.765), (.018, 5.82), (.044, 5.862)], 7, T(0, -.17, 0), crease=60)
    stack(n, CLAY, MINOR, np.repeat(z, 2)[1:-1], np.repeat(o[:3], 2), [0, 1, 2, 3, 4], [1, 2, 3, 4, 5], [[0, 0], [-30, -30], [0, 0], [-30, -30], [0, 0]], c * np.array([[1.06, 1.08, 1.1, 1], [.8, .8, .8, 1], [1, 1, 1, 1], [.8, .8, .8, 1], [.95, .95, .95, 1]])[:, None], closed=True); clay(n, MINOR, np.r_[z[-1], np.linspace(7.75, z1, k)], g, r, W=WN)
def gardens():
    """The first five floors above a terrace: a garden room two floors high, then three floors of flats. gd0 library, gd1 dining room, gd2 winter garden; gd3 and gd4 for the bay beside a corner: library, dining room."""
    for i, (k, f3) in enumerate(((0, (0, 0, 2)), (1, (0, 4, 0)), (2, (0, 0, 6)), (0, (0, 1, 0)), (1, (4, 0, 0)))): n, r, d = f"{A}gd{i}", np.random.default_rng(140 + i), DEEP if i < 3 else FLAT; salon(n, r, k, d); [(room(n, f * H, H, q, r, d), windows(n, f * H, r)) for f, q in zip((2, 3, 4), f3)]; spandrels(n, [(f * H - .34, f * H + .375) for f in (3, 4)]); upper(n, 1.5, r)
def corner(n, c=0.0, e=.50):
    """The deep trough in front of a cut corner; c: how far along it, e: half its length."""
    q = lambda a, o: np.array([.80 + a + c + o, .70 + a + c - o]); f = lambda a0, o0, z0, a1, o1, z1: [[*q(a0, o0), z0], [*q(a1, o0), z0], [*q(a1, o1), z1], [*q(a0, o1), z1]]; w = e - .04
    Q(n, FR, [f(-e, .80, 0, e, .73, .42), [[*q(e, .56), 0], [*q(-e, .56), 0], [*q(-e, .56), .42], [*q(e, .56), .42]], f(-e, .73, .42, e, .71, .42), f(-e, .58, .42, e, .56, .42)] + [[[*q(a, o), z] for o, z in ((.56, 0), (.80, 0), (.73, .42), (.56, .42))][::s] for a, s in ((e, 1), (-e, -1))]); Q(n, INK, [[[*q(a, o), z] for o, z in ((.56, 0), (.80, 0), (.73, .42), (.56, .42))][::s] for a, s in ((e - .006, -1), (.006 - e, 1))] + [[[*q(e, .78), .03], [*q(-e, .78), .03], [*q(-e, .71), .42], [*q(e, .71), .42]], [[*q(-e, .58), .03], [*q(e, .58), .03], [*q(e, .58), .42], [*q(-e, .58), .42]], [[*q(-e, .78), .03], [*q(e, .78), .03], [*q(e, .58), .03], [*q(-e, .58), .03]]]); Q(n, INK, [[[*q(a, o), z] for o, z in ((.58, .06), (.775, .06), (.71, .415), (.58, .415))][::s] for a in np.linspace(-e, e, 7)[1:-1] for s in (1, -1)]); Q(n, light(30, "g"), [[[*q(-w, .765), .05], [*q(w, .765), .05], [*q(w, .715), .05], [*q(-w, .715), .05]]])
def well(n, k="g", o=-1.49, w=.42, h=.40):
    """A deep bronze box with a lamp at its bottom, in the corner of a recess: it washes the reeds that nothing else reaches."""
    a = o - w; v = lambda x, y, z: [x, y, z]; f = lambda c, q, z0: [[v(c, q, z0), v(c, o, z0), v(c, o, h), v(c, q, h)], [v(o, c, z0), v(q, c, z0), v(q, c, h), v(o, c, h)]]
    Q(n, FR, [p[::-1] for p in f(a, a, .02)] + [[v(a, a, .02), v(a, o, .02), v(o, o, .02), v(o, a, .02)]]); Q(n, INK, f(a + .008, a + .008, .03) + [[v(a, a, .03), v(o, a, .03), v(o, o, .03), v(a, o, .03)]]); m = o - w / 2
    Q(n, INK, [[v(a, o, .07), v(o, a, .07), v(o, a, h - .04), v(a, o, h - .04)][::i] for i in (1, -1)]); Q(n, light(35, k), [[v(m + .11 + c, m - .13 + c, .055), v(m + .14 + c, m - .10 + c, .055), v(m - .10 + c, m + .14 + c, .055), v(m - .13 + c, m + .11 + c, .055)] for c in (-.08, .06)])
ZB = np.r_[0, np.linspace(.6, BEND, 11), np.linspace(BEND, U, 4)[1:]]      # joints of a bent pier: pieces of 0.87 m where it bends
def piers():
    sconce(f"{A}cup", chain(T(*uo(0, .773), -1.02), R("z", 45)))
    S = np.linspace(0, U, 11)
    for g in range(G):
        r = np.random.default_rng(200 + g); clay(f"{A}maj{g}", MAJOR, S, SG[g], r, W=WM); n = f"{A}bun{g}"; clay(n, BUND, S, SG[g], r, W=WB); vein(n); g != 1 and (clay(f"{A}inn{g}", INNER, S[::2], SG[g], r, crease=65), [lid(f"{A}inn{g}", CLAY, [(x, y)[::i] for x, y in _a[1:10]][::i], U - .004, np.r_[shade(g), 1.0]) for i in (1, -1)], well(f"{A}inn{g}"))
    for i, g in enumerate(SP): r = np.random.default_rng(270 + i); n = f"{A}pier{i}"; clay(n, move(MAJOR, -1.5), S, g, r, W=WM); clay(n, MINOR, S, g, r, W=WN)
    for g in (1, 2):
        r = np.random.default_rng(220 + g); n = f"{A}ribm{g}"; clay(n, MAJOR, ZB, 1.15 + .25 * g, r, W=WM, closed=True, path=bend(0, -M)); clay(n, MINOR, np.linspace(0, 9.0, 5), 1.2 + .2 * g, r, W=WN); thread(n, bend(0, -M)); stack(n, "gold", MAJOR, [.13, .135, .21, .215], [0, .013, .013, 0], [0, 1, 2], [1, 2, 3], [[-1, -1], [0, 0], [1, 1]], np.ones(4), closed=True, path=bend(0, -M))      # a gilded collar at the foot of the bend
        for z in (4.4, 6.35): bx(n, FR, -.03, .03, bend(0, -M)([z])[0, 1] + .1, .0, z - .05, z + .05, "xXzZ")      # a bar holds the bent pier to the wall
    fl = [(.0, .10)] + [uo(u0 + a, o) for u0 in (-.85, -.425, 0, .425) for a, o in ((.02, .07), (.11, .0), (.315, .0), (.405, .07))] + [(1.4, 1.5)]      # the wall behind a bent bundle, with four flutes
    for i, (s, (sx, sy)) in enumerate(dict(f=(0, -M), s=(M, 0), b=(M, -M)).items()): r = np.random.default_rng(230 + i); n = f"{A}bun{s}"; z = np.r_[0, ZV, U - 3.1, U]; F = bend(sx, sy); clay(n, BUNB, z, 1.5, r, W=WBB, closed=True, path=F); vein(n, F, ((.30, ZV[3] - .04, "e"), (ZV[3] + .04, ZV[7] - .04, "d"), (ZV[7] + .04, 11.2, "d"), (11.3, 15.2, "c"))); clay(n, fl, np.linspace(0, 9.0, 4), 1.7, r, crease=50); corner(n, *dict(f=(-.56, .28), s=(.56, .28), b=(0., .50))[s])
    for g in (1.45,):      # parapets, and how piers end that do not run on
        r = np.random.default_rng(241); c = shade(g); n = f"{A}pin"; capped(n, MAJOR, [0, 1.25], g, r, W=WM); n = f"{A}pinc"; capped(n, BUNB, [0, 1.02], g, r, W=WBB)
        for s, (a, b) in dict(par=(-1.5, 1.5), parl=(-1.5, 0.), parr=(0., 1.5)).items():
            n = f"{A}{s}"; bx(n, CLAY, a, b, -.045, .20, 0, .60, "yYZ", c * .9); bx(n, CLAY, a, b, -.10, .26, .62, .72, "yYzZ", c * 1.15); bx(n, FR, a, b, .05, .09, 1.06, 1.10, "yYzZ"); [bx(n, FR, x - .012, x + .012, .058, .082, .72, 1.06, "xXyY") for x in np.arange(a + .25, b, .5)]; s == "par" and (capped(n, MINOR, [0, .84], g, r, .03, W=WN), spandrels(n, [(-.34, 0)]))
        n = f"{A}parc"; e = lambda o, u: uo(u, o); q = [e(.012, -1.10), e(.012, 1.10)]; i_ = [e(-.24, 1.05), e(-.24, -1.05)]; o_ = [e(-.29, 1.0), e(-.29, -1.0)]      # behind the corner bundle, never through it
        for p, z0, z1, k in ((q, 0, .712, .9), (i_, 0, .60, .9), (o_, .628, .712, 1.15), ((q[1], o_[0]), .628, .712, 1.15), ((o_[1], q[0]), .628, .712, 1.15)): (x0, y0), (x1, y1) = p; Q(n, CLAY, [[[x0, y0, z0], [x1, y1, z0], [x1, y1, z1], [x0, y0, z1]]], c * k)
        Q(n, CLAY, [[[*q[0], .712], [*q[1], .712], [*o_[0], .712], [*o_[1], .712]]], c * 1.15); Q(n, CLAY, [[[*o_[1], .628], [*o_[0], .628], [*i_[0], .628], [*i_[1], .628]]], c * .6); tube(n, FR, [[*e(-.14, -.98), 1.08], [*e(-.14, .98), 1.08]], .022, 4); [bx(n, FR, e(-.14, u)[0] - .012, e(-.14, u)[0] + .012, e(-.14, u)[1] - .012, e(-.14, u)[1] + .012, .72, 1.07, "xXyY") for u in (-.6, 0, .6)]
# ---------------------------------------------------------------- the foot of the tower: 9.3 m, shops and an entrance hall behind the piers
def stone(n, p, x=0): stack(n, "blackstone", move(p, x), [0, .93, .96, 1.07, 1.10], [.085, .085, .055, .055, .0], [0, 1, 2, 3], [1, 2, 3, 4], [[0, 0], [1, 1], [0, 0], [1, 1]], np.ones(4))
def strip(n, p, q, w=.036, k="e"):
    """A line of light set flush in the pavement: it washes the stone foot of a pier from below."""
    p, q = np.array(p, float), np.array(q, float); u = nrm(q - p); v = np.array([-u[1], u[0]]); f = lambda a, e, z: [[*(p - u * e - v * a), z], [*(q + u * e - v * a), z], [*(q + u * e + v * a), z], [*(p - u * e + v * a), z]]; Q(n, FR, [f(w / 2 + .03, .03, .038)]); Q(n, light(30, k), [f(w / 2, 0, .040)])
def foot():
    r = np.random.default_rng(300); Z = np.linspace(1.1, BZ, 6); n = f"{A}fpier"; [(clay(q, move(MAJOR, x), Z, .35, r, deep=True, W=WM, dull=.39), stone(q, STUB, x)) for q, x in ((n, -1.5), (f"{A}fmaj", 0))]; clay(n, MINOR, [6.4, 7.85, BZ], .35, r, W=WN)
    n = f"{A}fbun"; clay(n, BUND, Z, .35, r, W=WB, dull=.39); stone(n, BUND); n = f"{A}finn"; clay(n, INNER, [1.1, 3.8, 6.5, BZ], .35, r, crease=65, dull=.39); stone(n, INNER)
    vein(f"{A}fbun", None, ((1.3, 3.6, "e"), (3.7, 6.4, "d"), (6.5, 9.0, "c"))); strip(f"{A}fbun", uo(-.62, .84), uo(.62, .84)); strip(f"{A}finn", (-2.05, -1.72), (-1.72, -2.05))
    for i in range(5):      # 0 pots, 1 cloth, 2 books, 3 the entrance hall, 4 the shop beside a corner
        n, r = f"{A}shop{i}", np.random.default_rng(310 + i); w = np.array([[.62, .50, .38], [.74, .69, .60], [.46, .27, .18], [.66, .46, .32], [.74, .69, .60]][i]); y0, d, f0, c = .16, DEEP if i < 4 else FLAT, .04, 5.5; v = np.array([[-1.5, y0, f0], [1.5, y0, f0], [1.5, d, f0], [-1.5, d, f0], [-1.5, y0, c], [1.5, y0, c], [1.5, d, c], [-1.5, d, c]]); Q(n, WALL, [v[[0, 1, 2, 3]], v[[4, 7, 6, 5]], v[[3, 2, 6, 7]]] + ([v[[0, 3, 7, 4]], v[[1, 5, 6, 2]]] if i != 3 else []), [[.20, .18, .16], [.80, .76, .70], w] + ([w * .9] * 2 if i != 3 else []))
        [disc(n, light(30, "g"), x, y, c - .02, .065, 14) for x in (-.75, .75) for y in ((1.0,) if d > 2 else (.6,))]; Q(n, light(30, "f"), [[[-1.4, d - .62, c - .012], [-1.4, d - .54, c - .012], [1.4, d - .54, c - .012], [1.4, d - .62, c - .012]]]); bx(n, FR, -1.42, 1.42, d - .66, d - .64, c - .12, c, "yYz"); seal(n, -1.27, 1.27, .12, 5.55, c); zs = np.arange(.82, 3.9, .50)
        if i != 3:
            [bx(n, WALL, -1.42, 1.42, d - .34, d, z - .035, z, "yZz", [.28, .16, .10]) for z in zs]; bx(n, WALL, -1.42, 1.42, d - .40, d, f0, .55, "yZ", [.22, .12, .08]); Q(n, light(30, "f"), [[[-1.35, d - .30, z - .040], [-1.35, d - .27, z - .040], [1.35, d - .27, z - .040], [1.35, d - .30, z - .040]] for z in zs[2:4]])
        if i in (0, 4):
            for z in zs[:3 + (i == 0)]:
                for x in np.linspace(-1.05, 1.05, 4) + r.uniform(-.14, .14, 4):
                    u = r.random(); g_ = [(.62, .64, .58), (.10, .16, .20), (.72, .68, .60), (.34, .13, .08), (.22, .30, .24)][r.integers(5)]
                    if u < .52: h, q = r.uniform(.16, .34), r.uniform(.07, .12); lathe(n, "ceramic", [(q * .55, z), (q, z + h * .42), (q * .38, z + h * .80), (q * .55, z + h)], 6, T(x, d - .17, 0), crease=80, C=np.array(g_) / .78)
                    elif u < .80: a = np.arange(16) / 16 * TAU; q = .14; P = np.c_[x + q * np.cos(a), np.full(16, d - .12) + .05 * np.sin(a), z + q + q * np.sin(a)]; add(n, "ceramic", P, np.tile(nrm(np.array([0, -1., .33])), (16, 1)), P[:, ::2], [[0, j, j + 1] for j in range(1, 15)], np.array(g_) / .78)
                    elif u < .92: lathe(n, "ceramic", [(.04, z), (.15, z + .09), (.13, z + .09), (.03, z + .02)], 8, T(x, d - .17, 0), crease=50, C=np.array(g_) / .78)
        if i == 1:
            P, C = [], []
            for z in zs[:5]:
                for x in np.arange(-1.34, 1.1, .39):
                    if r.random() < .15: continue
                    c_ = np.array([[.30, .10, .07], [.12, .16, .26], [.62, .56, .46], [.18, .22, .18], [.55, .38, .20], [.40, .40, .42]][r.integers(6)])
                    for j in range(r.integers(3, 8)): z_ = z + j * .052; P += [[[x, d - .30, z_], [x + .33, d - .30, z_], [x + .33, d - .305, z_ + .046], [x, d - .305, z_ + .046]]]; C += [c_ * r.uniform(.75, 1.2)]
            Q(n, WALL, P, np.array(C)); bx(n, FR, -1.25, .05, 1.38, 1.41, 1.72, 1.75, "yYzZ"); [bx(n, FR, x - .012, x + .012, 1.385, 1.405, f0, 1.75, "xXy") for x in (-1.22, .02)]      # a rail with coats
            for x in np.linspace(-1.1, -.1, 6): c_ = BOOK[r.integers(10)] * .8; Q(n, WALL, [[[x - .02, 1.18, .72], [x + .05, 1.62, .72], [x + .04, 1.56, 1.66], [x - .01, 1.24, 1.66]], [[x + .05, 1.62, .72], [x - .02, 1.18, .72], [x - .01, 1.24, 1.66], [x + .04, 1.56, 1.66]]], c_)
        if i == 2: books(n, r, -1.40, 1.40, d - .24, zs[:5], 1.3); bx(n, WALL, -.9, .5, 1.9, 2.5, f0, .80, "xXyYZ", [.24, .13, .08]); Q(n, WALL, [[[x, y, .81], [x + .20, y, .81], [x + .20, y + .15, .81], [x, y + .15, .81]] for x in (-.82, -.5, -.18, .14) for y in (1.98, 2.24)], BOOK[r.integers(0, 10, 8)])
        if i in (0, 1): bx(n, WALL, -.2, 1.0, 1.7, 2.2, f0, .92, "xXyYZ", [.24, .13, .08])
        if i == 0: [lathe(n, "ceramic", [(.05, z), (.11, z + .12), (.05, z + .26), (.07, z + .32)], 8, T(x, 1.95, 0), crease=80, C=np.array(q) / .78) for x, z, q in ((.05, .92, (.10, .16, .20)), (.42, .92, (.66, .62, .54)), (.8, .92, (.34, .13, .08)))]
        if i == 4: bx(n, WALL, -1.0, .2, .45, .80, f0, .62, "xXyYZ", [.24, .13, .08]); lathe(n, "ceramic", [(.08, .62), (.17, .82), (.07, 1.12), (.10, 1.22)], 9, T(-.55, .62, 0), crease=80, C=np.array([.10, .16, .20]) / .78)
        if i != 3: [rod(n, "e", x, .75, z, c) for x, z in ((-.70, 3.3), (-.56, 3.7), (.62, 3.45))]
        else: [bx(n, WALL, a, a + .14, d - .10, d, f0, c, "xXy", [.40, .22, .13]) for a in np.linspace(-1.45, 1.25, 9)]; [rod(n, "e", x, 1.75 + .45 * np.cos(x * TAU / 3 + 1), 3.75 + .55 * np.sin(x * TAU / 3), c) for x in np.arange(8) * .375 - 1.3125]; bx(n, "blackstone", -.75, .75, 2.9, 3.4, f0, .40, "xXyZ"); bx(n, WALL, -.72, .72, 2.93, 3.37, .40, .47, "xXyZ", [.36, .10, .06])
        fr(n, FR, -1.27, 1.27, .04, 5.55, .07, 0, .13); [bx(n, FR, x - .025, x + .025, .03, .12, .04, 5.5, "xXy") for x in ((-.62, .62) if i != 3 else (-.62, 0, .62))]; bx(n, FR, -1.2, 1.2, .0, .12, 3.05, 3.17, "yzZ"); Q(n, "f_clear", [[[-1.22, .10, .09], [1.22, .10, .09], [1.22, .10, 5.5], [-1.22, .10, 5.5]]])
        if i == 3: [bx(n, "brass", x - .012, x + .012, -.06, -.035, .95, 1.75, "xXyYzZ") for x in (-.12, .12)]
        [fan(n, a, b, 5.55, 6.58, .05, .09) for a, b in ((-1.29, 0), (0, 1.29))]; r = np.random.default_rng(320 + i); room(n, 6.2, H, [1, 0, 2, 4, 6][i], r, d); windows(n, 6.2, r)
        bx(n, "blackstone", -1.29, 1.29, -.02, .16, 0, .04, "yZ"); [strip(n, (x, -.70), (x, -.10)) for x in (-1.13, 1.13)]
    n = f"{A}canopy"      # over the entrance: a thin bronze leaf with small lamps set in short collars
    bx(n, FR, -4.3, 4.3, -2.86, -.72, 3.64, 3.78, "xXyYzZ"); bx(n, FAN, -4.38, 4.38, -2.94, -.80, 3.78, 3.84, "xXyYzZ"); r = np.random.default_rng(330); [(boards(n, q, .17, 4.40, .04, 5.5, [.40, .22, .13], r, .30, 4.46), Q(n, WALL, [[[q * 4.48, .16, .04], [q * 4.48, 4.41, .04], [q * 4.48, 4.41, 5.5], [q * 4.48, .16, 5.5]][::-q]], [.10, .05, .03]), Q(n, "brass", [[[q * 4.44, a, .05], [q * 4.44, a + .62, .05], [q * 4.44, a + .62, 2.55], [q * 4.44, a, 2.55]][::-q] for a in (1.75, 2.38)]), Q(n, light(27, "e"), [[[q * 4.43, 1.80, 2.66], [q * 4.43, 2.95, 2.66], [q * 4.43, 2.95, 2.70], [q * 4.43, 1.80, 2.70]][::-q]])) for q in (-1, 1)]; [bx(n, FR, x - .03, x + .03, -2.7, -2.64, 0, 3.6, "xXyY") for x in (-4.1, 4.1)]
    for x in np.linspace(-3.5, 3.5, 5): lathe(n, FR, [(.095, 3.64), (.095, 3.57), (.080, 3.57)][::-1], 14, T(x, -1.8, 0)); lathe(n, INK, [(.080, 3.57), (.080, 3.638)][::-1], 14, T(x, -1.8, 0)); disc(n, light(30, "h"), x, -1.8, 3.632, .066, 14)
# ---------------------------------------------------------------- what stands on the terraces
def furniture():
    n = f"{A}tub"; bx(n, FR, -.55, .55, -.55, .55, 0, .55, "xXyY"); bx(n, FR, -.55, .55, -.55, .55, .55, .551, "Z"); bx(n, "soil", -.48, .48, -.48, .48, .4, .556, "Z"); [(bx(n, FR, x - .17, x + .17, *sorted((q * .47, q * .53)), .55, .72, "xXyYZ"), Q(n, FR, [[[x - .17, q * .47, .72], [x + .17, q * .47, .72], [x + .17, q * .435, .71], [x - .17, q * .435, .71]][::int(-q)]]), Q(n, light(30, "f"), [[[x - .155, q * .385, .585], [x + .155, q * .385, .585], [x + .155, q * .468, .695], [x - .155, q * .468, .695]][::int(-q)]])) for x, q in ((-.18, -1), (.18, 1))]      # two lamps on the rim, under hoods, look at the trunk: earth, trunk and the lower boughs glow, and no lamp shows from above
    n = f"{A}planter"; bx(n, FR, -1.2, 1.2, .32, .86, 0, .46, "xXyY"); bx(n, "soil", -1.17, 1.17, .35, .83, .3, .44, "Z")
    n = f"{A}seat"; Q(n, light(27, "c"), [[[-.70, .02, .364], [-.70, .05, .364], [.70, .05, .364], [.70, .02, .364]]]); bx(n, "cedar", -.95, .95, -.36, .30, .37, .45, "xXyYzZ"); bx(n, "cedar", -.95, .95, .26, .32, .45, .84, "xXyYZ"); [bx(n, FR, x - .03, x + .03, -.30, .24, .0, .37, "xXyY") for x in (-.75, .75)]; bx(n, "fabric_warm", -.93, -.45, -.34, .25, .45, .51, "xXyZ"); lathe(n, FR, [(.17, .0), (.17, .02), (.025, .03), (.025, .60), (.30, .60), (.30, .63), (0, .63)], 8, T(.1, -.95, 0)); shade_lamp(n, "e", .12, -.93, .71, .055, .13, 6, 22)
    # a long shallow basin for the wide roof between two towers: still water in a rim of black stone, a pale green floor, a line of light under the lip of each long edge, looking down, so that one sees the green floor and not the lamp, a bronze plank across the middle
    n = f"{A}pool"; w, l, h = 1.30, 6.6, .42; [bx(n, "blackstone", *b, 0, h, f) for b, f in (((-w, -w + .22, -l, l), "xXyYZ"), ((w - .22, w, -l, l), "xXyYZ"), ((-w + .22, w - .22, -l, -l + .22), "yYZ"), ((-w + .22, w - .22, l - .22, l), "yYZ"))]
    a, b = w - .22, l - .22; Q(n, WALL, [[[-a, -b, .05], [a, -b, .05], [a, b, .05], [-a, b, .05]]], [.15, .30, .27]); [bx(n, "blackstone", *sorted((s * a, s * (a - .06))), -b, b, .345, h, "xXzZ") for s in (1, -1)]; Q(n, light(40, "d"), [[[s * a - .018 - s * .034, y0, .338], [s * a - .018 - s * .034, y1, .338], [s * a + .018 - s * .034, y1, .338], [s * a + .018 - s * .034, y0, .338]] for s in (1, -1) for y0, y1 in ((-b + .2, -.1), (.1, b - .2))])
    x, y = np.meshgrid(np.linspace(-a, a, 9), np.linspace(-b, b, 33), indexing="ij"); r = np.random.default_rng(88); q = [(r.uniform(1.5, 5), r.uniform(-4, 4), r.uniform(0, TAU)) for _ in range(5)]; dx, dy = [sum(.0045 * c[i] * np.cos(c[0] * x + c[1] * y + c[2]) for c in q) for i in (0, 1)]; v = np.arange(9 * 33).reshape(9, 33); t = np.stack([v[:-1, :-1], v[1:, :-1], v[1:, 1:], v[:-1, 1:]], -1).reshape(-1, 4)      # a breath of wind: only the normals move
    add(n, "water", np.stack([x, y, 0 * x + .36], -1).reshape(-1, 3), nrm(np.stack([-dx, -dy, 1 + 0 * x], -1).reshape(-1, 3)), np.stack([x, y], -1).reshape(-1, 2), np.concatenate([t[:, [0, 1, 2]], t[:, [0, 2, 3]]])); bx(n, FAN, -1.62, 1.62, -.55, .55, h + .02, h + .07, "xXyYzZ"); [bx(n, FR, s * 1.55 - .05, s * 1.55 + .05, -.5, .5, 0, h + .02, "xXyY") for s in (1, -1)]
# ---------------------------------------------------------------- crown pieces
def fluted_wall(n, z0, z1, k):
    Q(n, PALE, [[[1.44, 1.054, z0], [1.56, 1.054, z0], [1.56, 1.054, z1], [1.44, 1.054, z1]]], [.5, .5, .5])      # behind the joint between two bays
    x = np.linspace(-1.5, 1.5, 11); p = []
    for a, b in zip(x[:-1], x[1:]): t = np.linspace(0, np.pi, 5)[:-1]; p += [((a + b) / 2 - .15 * np.cos(q), 1.05 - .13 * np.sin(q)) for q in t]
    r = np.random.default_rng(77); z = np.linspace(z0, z1, k + 1); c = r.uniform(.86, 1.12, k); stack(n, PALE, p + [(1.5, 1.05)], np.r_[np.c_[z[:-1], z[:-1] + .02].ravel(), z[-1]], np.r_[np.tile([-.012, 0], k), -.012], np.arange(2 * k), np.arange(2 * k) + 1, np.tile([[-.3, -.3], [-.04, .04]], (k, 1)), np.concatenate([(np.repeat(c, 2) * np.tile([.55, 1], k))[:, None, None] * np.ones(3), (np.repeat(r.uniform(.7, 1.4, k), 2) * np.tile([1.6, 1], k))[:, None, None]], 2), crease=60, pin=True)
def crowns():
    n, r = f"{A}lan", np.random.default_rng(500); salon(n, r, 2); fluted_wall(n, 6.55, U, 6); upper(n, 2, r)      # above the garden room a fluted wall of pale clay, washed from a deep trough at its foot
    bx(n, FR, -1.5, 1.5, .14, 1.2, 6.45, 6.55, "yZ"); Q(n, FR, [[[-1.5, .22, 6.55], [1.5, .22, 6.55], [1.5, .28, 6.93], [-1.5, .28, 6.93]]]); Q(n, INK, [[[1.5, .24, 6.56], [-1.5, .24, 6.56], [-1.5, .325, 6.92], [1.5, .325, 6.92]]]); Q(n, FR, [[[-1.5, .28, 6.93], [1.5, .28, 6.93], [1.5, .325, 6.93], [-1.5, .325, 6.93]]]); Q(n, light(35, "g"), [[[-1.40, .262, 6.572], [1.40, .262, 6.572], [1.40, .330, 6.572], [-1.40, .330, 6.572]]]); Q(n, INK, [[[x, y, z] for y, z in ((.245, 6.56), (.50, 6.56), (.345, 6.88), (.316, 6.88))][::i] for x in np.arange(-1.5, 1.3, .3) for i in (1, -1)])      # black fins, one at every joint of the flutes: nobody sees the lamp from the side
    bx(n, FR, -1.5, 1.5, .84, 1.3, U - .32, U + .05, "yYzZ"); bx(n, FR, -1.5, 1.5, .84, .90, U + 1.02, U + 1.08, "yYzZ"); [bx(n, FR, x - .015, x + .015, .855, .885, U + .05, U + 1.02, "xXyY") for x in (-1.2, -.6, 0, .6, 1.2)]
    [bx(n, FR, x - w, x + w, .10, .86, q - .06, q + .06, "xXzZ") for q in (10.6, U - .16) for x, w in ((-1.5, .05), (0, .03))]      # the piers stand free, held by bars
    for i, h in enumerate(TALL):      # above the last roof the piers bend once more, towards the lantern, thin out evenly and end in blades cut at a slant, the last hand's breadths gilded
        n = f"{A}q{i}"; r = np.random.default_rng(510 + i); z = np.r_[np.linspace(0, 6.2, 7), np.linspace(6.2, h - .42, int(round((h - 6.6) / 1.75)) + 1)[1:]]; F = lambda q: np.c_[0 * q, LEAN(q)]; s = lambda q, h=h: 1 - .66 * np.clip((q - 2.2) / (h - 2.2), 0, 1); quill(n, MAJOR, z, h, F, s, (0, -.28), r, WM); q_ = [.30, 2.0, 4.4, .56 * h + .5, h - .5]; thread(n, F, [(a + .05, b - .05, l) for a, b, l in zip(q_[:-1], q_[1:], "feed")], z, s, (0, -.28), h - .43)
    n = f"{A}qc"; r = np.random.default_rng(520); capped(n, BUNB, [0, 1.02], 2, r, W=WBB); z = np.r_[1.15, np.linspace(1.9, 5.4, 5)]; quill(n, MID, z, 5.8, lambda q: LEAN(q)[:, None] * np.array([[-1., 1.]]), lambda q: 1 - .55 * np.clip((q - 1.2) / 4.6, 0, 1), uo(0, .56), r, 0.)      # the corner: the bundle ends at a man's chest, its middle reed goes on
TALL = (7.75, 10.85, 13.95)
def quill(n, p, z, h, F, s, piv, r, W, slant=2.0):
    k = len(z) - 1; c = np.zeros(2 * k + 1); c[-1] = -slant; clay(n, p, z, G - 1, r, W=W, closed=True, path=F, sc=s, piv=piv, cut=c); e = np.array([z[-1], h]); stack(n, "gold", p, e, [.0, .0], [0], [1], [[0, 0]], np.ones(4), path=F, sc=s, piv=piv, cut=[-slant, -slant], closed=True); q = np.array([h]); lid(n, "gold", p, h, s=s(q)[0], piv=piv, dx=F(q)[0, 0], dy=F(q)[0, 1], cut=-slant)
LEAN = lambda z: 1.25 * (1 - np.cos(np.pi * np.clip(np.asarray(z, float) / 6.2, 0, 1))) / 2
def hoop(n, X, Y, z, blades):
    """A bronze ring of eight sides that ties the free piers: it runs through the hollow behind every reed, its short sides follow the corners, a small collar holds each blade and a stay the reed of the corner."""
    L = float(LEAN(z)); a, b, q = X - 1.5, Y - 1.5, .40 - L; tube(n, FAN, [[*p, z] for p in ((-a, -Y - q), (a, -Y - q), (X + q, -b), (X + q, b), (a, Y + q), (-a, Y + q), (-X - q, b), (-X - q, -b))], .030, 4, closed=True, up=[0, 0, 1])
    for sg in (-1, 1):
        for w, o, ax in ((a, Y, 0), (b, X, 1)): [bx(n, FAN, *((u - .085, u + .085, sg * (o + q) - .05, sg * (o + q) + .05) if ax == 0 else (sg * (o + q) - .05, sg * (o + q) + .05, u - .085, u + .085)), z - .04, z + .04, ("xXZ" + "yY"[sg > 0]) if ax == 0 else ("yYZ" + "xX"[sg > 0])) for u in np.arange(-w, w + .1, 1.5) if blades(u, w)]
        for s2 in (-1, 1): m = np.array([sg * (X - .75 + (q - 0) / 2), s2 * (Y - .75 + q / 2)]); e = np.array([sg, s2]) / np.sqrt(2); c = np.array([sg * (X - .75), s2 * (Y - .75)]) + e * .56 - np.array([sg, s2]) * L; tube(n, FAN, [[*m, z], [*c, z]], .022, 4)
def lancorner():      # closes the pale wall where two sides meet
    n = f"{A}lanc"; one = np.ones(4); stack(n, FR, [(0, .84), (.09, .84), (.66, 1.41), (.66, 1.5)], [U - .32, U + .05, U + .05], [0, 0, -.3], [0, 1], [1, 2], [[0, 0], [1, 1]], one); Q(n, FR, [[[0, .84, U - .32], [0, 1.05, U - .32], [.45, 1.5, U - .32], [.66, 1.5, U - .32]]]); tube(n, FR, [[0, .87, U + 1.05], [.08, .87, U + 1.05], [.63, 1.42, U + 1.05], [.63, 1.5, U + 1.05]], .030, 4); Q(n, PALE, [[[0, 1.05, 6.2], [.45, 1.5, 6.2], [.45, 1.5, U], [0, 1.05, U]]]); Q(n, FR, [[[0, .14, 6.55], [.3, .10, 6.55], [1.4, 1.2, 6.55], [0, 1.2, 6.55]], [[1.4, 1.2, 6.55], [1.36, 1.5, 6.55], [.3, 1.5, 6.55], [0, 1.2, 6.55]]]); Q(n, INK, [[[*uo(u, o), z] for o, z in ((-.225, 6.58), (-.50, 6.58), (-.33, 6.88), (-.285, 6.88))][::s] for u in (-.27, -.135, 0, .135, .27) for s in (1, -1)]); Q(n, light(30, "g"), [[[*uo(-.36, -.235), 6.572], [*uo(.36, -.235), 6.572], [*uo(.36, -.30), 6.572], [*uo(-.36, -.30), 6.572]]])
    q = [[[0, .22, 6.55], [0, 1.05, 6.55], [0, 1.05, 6.93], [0, .28, 6.93]], [[-.35, .28, 6.93], [0, .28, 6.93], [0, .93, 6.93], [-.35, .93, 6.93]]]; Q(n, INK, q + [[[1.5 - y, 1.5 - x, z] for x, y, z in p][::-1] for p in q]); L = lambda u, o, z: [*uo(u, o), z]; w = .42      # a trough round this lamp too: lip and cheeks
    Q(n, FR, [[L(-w, -.20, 6.55), L(w, -.20, 6.55), L(w, -.27, 6.93), L(-w, -.27, 6.93)], [L(-w, -.27, 6.93), L(w, -.27, 6.93), L(w, -.30, 6.93), L(-w, -.30, 6.93)]] + [[L(u, -.20, 6.55), L(u, -.72, 6.55), L(u, -.72, 6.93), L(u, -.27, 6.93)][::i] for u in (-w, w) for i in (1, -1)])
    Q(n, INK, [[L(w, -.22, 6.56), L(-w, -.22, 6.56), L(-w, -.30, 6.92), L(w, -.30, 6.92)]])
STEPS = ((1.00, .972), (.925, .892), (.840, .796), (.735, .680))      # the four storeys of the lantern: size of its outline at the foot and at the head of each. Every storey leans in, and the next one stands a step further back
ROOF = ((.640, .24, .735, .10, .34, .520, "d"), (.500, .24, .585, .09, .44, .350, "c"), (.325, .24, .405, .08, .98, .045, "b"))      # the three hats: size and height of the lit reveal, size of the eaves, height of the drip edge, rise of the slope, its upper size, the lamp
def core(n, w, d, h, r, X, Y):
    """The lantern in the middle of the crown, closing like a bud. A fluted foot of pale clay, washed from below; on it four storeys of milk glass, each leaning in and a step further back than the one below, so its outline follows the blades around it; three bronze hats that float on rings of light, each ring smaller and dimmer.
    Inside stands a sheaf of luminous reeds, bright at its foot and paler with every storey, a gallery half-way up and a stair that winds to it: the milk glass shows them as soft bars and shadows. All its lamps are long and thin: such lamps stay lit in the city whoever is at home. X, Y: half sizes of the roof."""
    zf = h * .40; a, b = w, d; p = []; k, l = max(3, round(2 * a / .75)), max(3, round(2 * b / .75))
    for (x0, y0), (x1, y1), m in (((-a, -b), (a, -b), k), ((a, -b), (a, b), l), ((a, b), (-a, b), k), ((-a, b), (-a, -b), l)):
        e = np.array([x1 - x0, y1 - y0]) / m; nn = np.array([e[1], -e[0]]) / np.linalg.norm(e)
        for j in range(m): c = np.array([x0, y0]) + e * j; p += [tuple(c + e * .10), tuple(c + e * .32 + nn * .14), tuple(c + e * .68 + nn * .14), tuple(c + e * .90)]
    stack(n, PALE, p, [0, zf], [0, 0], [0], [1], [[0, 0]], np.ones(4), closed=True, crease=50); bx(n, FR, -a - .35, a + .35, -b - .35, b + .35, zf, zf + .18, "xXyYzZ")
    for sg in (-1, 1):      # the trough at its foot: the outer cheek leans over the lamp
        for (u0, u1), ax in (((-a, a), 0), ((-b, b), 1)):
            m = max(1, int(np.ceil((u1 - u0) / 3.2))); e = np.linspace(u0, u1, m + 1); o0 = b if ax == 0 else a; V = lambda u, o, z: [u * (sg if ax == 0 else 1) * (-1 if ax == 0 else 1), sg * o, z] if ax == 0 else [sg * o, u * sg, z]
            Q(n, FR, [[V(u, o0 + o, z) for o, z in ((.02, .03), (.64, .03), (.53, .46), (.02, .46))][::i] for u in (u0, u1) for i in (1, -1)] + [[V(u, o0 + .02, .46), V(u, o0 + .53, .46), V(u + q_, o0 + .53, .46), V(u + q_, o0 + .02, .46)] for u, q_ in ((u0, .2 * min(4.5, u1 - u0)), (u1, -.2 * min(4.5, u1 - u0)))])      # cheeks at both ends, and a lid over the last hand's breadths
            for c0, c1 in zip(e[:-1], e[1:]): f = lambda oa, za, ob, zb, i=0.: [V(c0 + i, oa, za), V(c1 - i, oa, za), V(c1 - i, ob, zb), V(c0 + i, ob, zb)]; Q(n, FR, [f(o0 + .64, .03, o0 + .53, .46), f(o0 + .53, .46, o0 + .50, .46)]); Q(n, INK, [f(o0 + .62, .04, o0 + .50, .45)[::-1], f(o0 + .62, .04, o0 + .20, .04)]); q_ = .22 * min(4.5, u1 - u0); l0, l1 = c0 + (.08 if c0 > u0 else q_), c1 - (.08 if c1 < u1 else q_); Q(n, light(35, "g"), [[V(l0, o0 + .585, .06), V(l1, o0 + .585, .06), V(l1, o0 + .515, .06), V(l0, o0 + .515, .06)]])
    a, b = w - .45, d - .45; z0, z1 = zf + .18, h; q = min(a, b) * .42; oc = np.array([(-a + q, -b), (a - q, -b), (a, -b + q), (a, b - q), (a - q, b), (-a + q, b), (-a, b - q), (-a, -b + q)]); zz = np.linspace(z0, z1, 5); nx = np.roll(oc, -1, 0); cum = np.r_[0, np.cumsum(np.linalg.norm(nx - oc, axis=1))]
    def at(v, s, z): v = np.asarray(v, float) % 1 * cum[-1]; z = np.broadcast_to(z, v.shape); i = np.clip(np.searchsorted(cum, v, "right") - 1, 0, 7); return np.c_[(oc[i] + (nx[i] - oc[i]) * ((v - cum[i]) / (cum[i + 1] - cum[i]))[:, None]) * s, z]      # a point part of the way round, on the outline shrunk by s
    ring = lambda s0, za, s1, zb: [[[*oc[i] * s0, za], [*nx[i] * s0, za], [*nx[i] * s1, zb], [*oc[i] * s1, zb]] for i in range(8)]
    # the skin: posts with a sharp nose, one pane between two of them; a bronze sill round every storey
    sd = nrm(nx - oc); nn = np.stack([sd[:, 1], -sd[:, 0]], 1); posts, panes = [], []
    for i in range(8):
        m = max(1, round(np.linalg.norm(nx[i] - oc[i]) / 1.25)); nose = nrm(nn[i] + nn[i - 1])
        for j in range(m): posts.append((oc[i] + (nx[i] - oc[i]) * j / m, nrm(sd[i] + sd[i - 1]) if j == 0 else sd[i], nose if j == 0 else nn[i])); panes.append((oc[i] + (nx[i] - oc[i]) * (j / m + 1e-9), oc[i] + (nx[i] - oc[i]) * (j + 1) / m, sd[i]))
    c, e, o = [np.array(v) for v in zip(*posts)]; c0, c1, ep = [np.array(v) for v in zip(*panes)]; up3 = lambda p, z: np.c_[p, np.full(len(p), z)]
    for l, (s0, s1) in enumerate(STEPS):
        za, zb = zz[l] + (.10 if l else .02), zz[l + 1] - .04; L, N_, R_ = [[up3(c * s_ + e * u + o * v, z) for s_, z in ((s0, za), (s1, zb))] for u, v in ((-.045, -.02), (0, .085), (.045, -.02))]
        Q(n, FR, np.concatenate([np.stack([L[0], N_[0], N_[1], L[1]], 1), np.stack([N_[0], R_[0], R_[1], N_[1]], 1)])); Q(n, "f_frost", np.stack([up3(c0 * s0 + ep * .04, za), up3(c1 * s0 - ep * .04, za), up3(c1 * s1 - ep * .04, zb), up3(c0 * s1 + ep * .04, zb)], 1))
        Q(n, FR, ring(s1 - .01, zb, s1 + .040, zb - .03) + ring(s1 + .040, zb - .03, s1 + .040, zb + .07) + ring(s1 + .040, zb + .07, (STEPS[l + 1][0] if l < 3 else ROOF[0][0]) - .01, zb + .15))
    # the hats: drip edge, slope with standing seams, and under each a ring of light in four pieces that turn the corners
    z = z1
    for s_, hr, se, hd, up_, st, lv in ROOF:
        for i in (1, 3, 5, 7):      # one corner side and the halves of its two neighbours
            v = [(oc[i - 1] + nx[i - 1]) / 2 + sd[i - 1] * .03, oc[i], nx[i], (oc[(i + 1) % 8] + nx[(i + 1) % 8]) / 2 - sd[(i + 1) % 8] * .03]; Q(n, light(27, lv), [[[*p0 * s_, z + .003], [*p1 * s_, z + .003], [*p1 * s_, z + hr - .01], [*p0 * s_, z + hr - .01]] for p0, p1 in zip(v[:-1], v[1:])])
        Q(n, FR, [q_[::-1] for q_ in ring(s_ - .02, z + hr, se, z + hr)]); z += hr; Q(n, FAN, ring(se, z, se + .008, z + hd * .6) + ring(se + .008, z + hd * .6, se - .012, z + hd)); za, zb = z + hd, z + hd + up_; nx_ = {.520: .500, .350: .325}.get(st); Q(n, FAN, ring(se - .012, za, st, zb) + (ring(st, zb, nx_ - .02, zb) if nx_ else [])); sm = []
        for i in range(8):
            m = max(1, round(np.linalg.norm(nx[i] - oc[i]) * se / .75)); t = np.arange(1, m) / m if m > 1 else np.array([.5]); t = np.r_[0, t] if i % 2 == 0 or m > 1 else t; p0 = oc[i] + (nx[i] - oc[i]) * t[:, None]; A0, A1 = up3(p0 * (se - .012), za), up3(p0 * st, zb); rise = np.array([*nn[i] * .02, .045]); E3 = np.array([*sd[i] * .014, 0]); sm += [np.stack([A0 - E3, A0 + rise, A1 + rise * .2, A1 - E3], 1), np.stack([A0 + rise, A0 + E3, A1 + E3, A1 + rise * .2], 1)]
        Q(n, FAN, np.concatenate(sm)); z = zb
    lathe(n, FAN, [(.20, z - .12), (.15, z + .10), (.115, z + 1.5), (.05, z + 1.62), (.03, h + 7.5)], 8); lathe(n, "Lred_f", [(0, h + 7.5), (.08, h + 7.58), (0, h + 7.70)], 6)
    # inside: the sheaf of light
    k = max(9, int(round(cum[-1] * .29 / .42))); v = (np.arange(k) + .5) / k
    for l, (s0, s1) in enumerate(STEPS): t = (.060, .042, .030, .022)[l] / (.29 * cum[-1]); m = .29 * (s0 + s1) / 2; za, zb = zz[l] + .05, zz[l + 1] - .05; B_ = np.stack([at(v - t, m, za), at(v + t, m, za), at(v + t, m, zb), at(v - t, m, zb)], 1); [Q(n, light(K, "f"), B_[a::2]) for a, K in enumerate(((27, 27), (27, 22), (22, 22), (22, 22))[l])]; Q(n, FR, ring(m - .02, zz[l] + .02, m - .02, zz[l + 1] - .02))
    warm = [.80, .72, .60]; g = zz[2]; e1 = STEPS[2][0] - .01; Q(n, WALL, ring(.96, z0 + .012, .28, z0 + .012) + ring(e1, g + .10, .52, g + .10) + [q_[::-1] for q_ in ring(e1, g - .12, .52, g - .12)] + ring(.52, g - .12, .52, g + .10), warm); Q(n, FR, ring(.53, g + 1.10, .53, g + 1.16)); v = np.arange(32) / 32; p = at(v, .53, g + .1); u = at(v + .0016, .53, g + .1); Q(n, FR, np.stack([p, u, u + [0, 0, 1.0], p + [0, 0, 1.0]], 1))
    k = int(round((g + .10 - z0) / .17)); v = .06 + np.arange(k + 1) * .0225; z = z0 + (g + .10 - z0) * np.arange(k + 1) / k; i, j = np.arange(k), np.arange(1, k + 1); s0, s1 = .30, .47; Q(n, FR, np.concatenate([np.stack([at(v[i], s0, z[j]), at(v[i], s1, z[j]), at(v[j], s1, z[j]), at(v[j], s0, z[j])], 1), np.stack([at(v[i], s0, z[i]), at(v[i], s1, z[i]), at(v[i], s1, z[j]), at(v[i], s0, z[j])], 1)]))
    i, j = np.arange(0, k - 1, 2), np.arange(2, k + 1, 2); [Q(n, FR, np.stack([at(v[i], s1 + .005, z[i] + lo), at(v[j], s1 + .005, z[j] + lo), at(v[j], s1 + .005, z[j] + hi), at(v[i], s1 + .005, z[i] + hi)], 1)) for lo, hi in ((-.16, .20), (1.06, 1.12))]; Q(n, FR, np.stack([at(v[i], s1 + .005, z[i] + .1), at(v[i] + .0016, s1 + .005, z[i] + .1), at(v[i] + .0016, s1 + .005, z[i] + 1.08), at(v[i], s1 + .005, z[i] + 1.08)], 1))
    # ties: one ring at the foot of the lantern; and from the sill under its last storey a stay to every tall blade, each end in a small collar
    tall = lambda u, w: abs(u) <= .52 * w + .1; hoop(n, X, Y, zf + .09, lambda u, w: True); z = zz[3] - .02; ss = STEPS[2][1] + .040; o = .40 - 1.25
    for sg in (-1, 1):
        for W_, o_, r_, m_, ax in ((X - 1.5, Y, b, a, 0), (Y - 1.5, X, a, b, 1)):
            us = [u for u in np.arange(-W_, W_ + .1, 1.5) if tall(u, W_)]; f = lambda u, v: [u, sg * v, z] if ax == 0 else [sg * v, u, z]; tube(n, FAN, [f(us[0], o_ + o), f(us[-1], o_ + o)], .028, 4)
            for u in us: p0, p1 = f(np.clip(u, -(m_ - q) * ss + .06, (m_ - q) * ss - .06), r_ * ss + .02), f(u, o_ + o); tube(n, FAN, [p0, p1], .022, 4); [bx(n, FAN, p[0] - e_, p[0] + e_, p[1] - e_, p[1] + e_, z - .04, z + .04, "xXyYzZ") for p, e_ in ((p0, .055), (p1, .075))]
# ---------------------------------------------------------------- plans and assembly
DIRS = [((1, 0), (0, -1), (0, 0)), ((0, 1), (1, 0), (1, 0)), ((-1, 0), (0, 1), (1, 1)), ((0, -1), (-1, 0), (0, 1))]      # along, outward, first corner of the cell
def rects(*R_): O = np.zeros((13, 13), bool); [O.__setitem__((slice(a + 1, b + 1), slice(c + 1, d + 1)), True) for a, b, c, d in R_]; return O      # on an 11 x 11 grid with a rim of nothing
def outline(O):
    E = []
    for i, j in zip(*np.nonzero(O)):
        for t, n, s in DIRS:
            if O[i + n[0], j + n[1]]: continue
            at = lambda a, b: O[i + a * t[0] + b * n[0], j + a * t[1] + b * n[1]]; E.append(dict(c=(i, j), t=t, n=n, s=(i + s[0], j + s[1]), e=(i + s[0] + t[0], j + s[1] + t[1]), end="in" if at(1, 1) else "on" if at(1, 0) else "out", start="in" if at(-1, 1) else "on" if at(-1, 0) else "out"))
    return E
STAND = (0, 1, 7, 18, 19, 20, 8); RAIL = (12, 13); STREET = (2, 3, 4, 6, 9, 10, 21, 22, 23, 11); BENCH = (15, 16, 17)
GREEN = (("trees.e0", .50, 7.8), ("trees.a1", .40, 9.6), ("trees.c0", .50, 8.0), ("trees.b0", .42, 9.0), ("trees.e1", .47, 7.8)) * 2 + (("trees.d0", .34, 2.5),)
class Tower:
    def __init__(self, name): self.n = name; self.P = defaultdict(list); self.w = {}; self.seen = []
    def at(self, piece, v, e, z, off=1.5, mid=0.0, yaw=0.0, s=1.0):      # v: grid corner, e: edge whose frame counts, off: how far outside the grid line, mid: how far along
        t, n = np.array(e["t"], float), np.array(e["n"], float); p = (np.array(v, float) - 6.5) * M + n * off + t * mid; a = np.radians(yaw); F = np.array([[t[0], -n[0], 0], [t[1], -n[1], 0], [0, 0, 1.]]) @ np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]]) * np.broadcast_to(np.asarray(s, float), (3,)); self.P[piece if "." in piece else A + piece].append(np.c_[F, [p[0], p[1], z]])
    def who(self, L, v, e, z, off, mid, yaw):      # each list has its own counter, and nobody stands within 14 m of his double: then somebody else comes, or nobody
        p = np.r_[(np.array(v, float) - 6.5) * M + np.array(e["n"], float) * off + np.array(e["t"], float) * mid, z]; self.w[L] = w = self.w.get(L, -1) + 1
        for q in [L[(w + i) % len(L)] for i in range(len(L))]:
            if all(np.linalg.norm(p - o) > 14 for f, o in self.seen if f == q): self.seen.append((q, p)); self.at(f"crowd.p{q}", v, e, z, off, mid, yaw); return True
        return False
    def free(self, piece, x, y, z, yaw=0.0, s=1.0): self.P[piece if "." in piece else A + piece].append(place([x, y, z], yaw, s)[0])
    def someone(self, L, x, y, z, yaw):
        p = np.array([x, y, z], float); q = next((q for q in L if all(np.linalg.norm(p - o) > 14 for f, o in self.seen if f == q)), None); q is None or (self.seen.append((q, p)), self.free(f"crowd.p{q}", x, y, z, yaw))
    def passage(self, z, r):
        """The garden between two towers, 9 m wide: a cherry tree in the middle of the entrance with a bench on either side, then a long basin between red and golden maples, a second place to sit at the far end."""
        self.free("pool", 0, 0, z); tree = lambda k, x, y, q: (self.free("tub", x, y, z), self.free(f"trees.{k}", x, y, z + .49, r.uniform(0, 360), q))
        for k, x, y, q in (("c0", 0, -10.6, .66), ("e0", -2.9, -6.2, .46), ("e1", 2.9, -4.6, .42), ("e0", -2.9, -1.4, .40), ("e1", 2.9, 1.2, .46), ("e0", -2.9, 3.8, .44), ("e1", 2.9, 6.2, .40), ("c0", 0, 10.8, .58)): tree(k, x, y, q)
        for x, y, a in ((-3.1, -10.9, 90), (3.1, -9.6, -90), (-2.9, 9.6, 90), (3.0, 11.4, -90)): self.free("seat", x, y, z, a)
        self.free("crowd.p16", 3.38, -9.1, z, -90); [self.free(f"crowd.p{q}", x, y, z, a) for q, x, y, a in ((18, 1.95, -7.6, 100), (0, 1.9, 8.7, 40))]
    def done(self): [put(self.n, k, np.array(v), mood(.55) if k == f"{A}louv" else None) for k, v in self.P.items()]
def floorplan(O):
    """Outer edge of a storey, with the corners cut where the bundles stand."""
    P = unary_union([sbox((i - 6.5) * M - 1.5, (j - 6.5) * M - 1.5, (i - 5.5) * M + 1.5, (j - 5.5) * M + 1.5) for i, j in zip(*np.nonzero(O))]); cut = []
    for e in outline(O):
        if e["end"] == "out": t, n = np.array(e["t"], float), np.array(e["n"], float); o = (np.array(e["e"], float) - 6.5) * M + n * 1.5; cut.append(Polygon([o + t * a - n * b for a, b in ((-.48, -.5), (2, -.5), (2, 1.98))]))
    return P.difference(unary_union(cut))
def slabs(n, m, R_, z, r, s=1.5, gap=.010, up=.03, bed="conc_dark", tone=(1, .98, .95)):
    """Paving: slabs with open joints over a dark bed."""
    if bed: [add(n, bed, np.c_[v, np.full(len(v), z)], np.tile([0, 0, 1.], (len(v), 1)), v, t) for v, t in [kit._tri(g) for g in kit._parts(R_)]]
    a, b, c, d = R_.bounds
    for x in np.arange(np.floor(a / s) * s, c, s):
        for y in np.arange(np.floor(b / s) * s, d, s):
            for g in kit._parts(R_.intersection(sbox(x + gap, y + gap, x + s - gap, y + s - gap))):
                if g.area > .05: v, t = kit._tri(g); add(n, m, np.c_[v, np.full(len(v), z + up)], np.tile([0, 0, 1.], (len(v), 1)), v, t, np.r_[np.array(tone) * r.uniform(.72, 1.12), r.uniform(.8, 1.3)])
def tower(name, plans, seed, crown, skip=(), piers=(0, 1, 2), pool=None):
    """plans: one occupancy grid per five floors, from below; the last is the crown. skip: patterns of lit rooms this building does not use; piers: the versions of the common pier it uses; pool: the drawing on whose wide roof a basin lies in the middle."""
    t = Tower(name); r = np.random.default_rng(seed); K = len(plans); deck = name + "_decks"; last = {}; mood = r.uniform(.25, .75, (K, 4)); phase = r.uniform(0, TAU, 4); level = lambda k: 0 if k < 2 else 1 if k < 2 + (K - 2) / 2 else 2; NP = len(piers); mixp = lambda k: int(np.clip(np.floor((NP - 1) * k / (K - 1) + r.uniform(-.4, 1.4)), 0, NP - 1)); lit_ = [i for i in range(len(LIT)) if i not in skip]; mix = lambda k: int(np.clip(np.floor(2 * k / (K - 1) + r.uniform(-.15, 1.15)), 0, 2))      # two or three shades of glaze side by side, paler with the height
    rib = lambda e, k, o=0: f"ribm{1 + (int(np.dot(e['c'], np.abs(e['t']))) + k + o) % 2}"; sills = set(); up = defaultdict(set)
    def fresh(q, k, side, at, m):      # never what stands beside it or below it
        for _ in range(m):
            if q not in (last.get((k, side, at - 1)), last.get((k - 1, side, at)), last.get((k, side, at + 1)), last.get((k, side, at - 2)) if m > 4 else None): break
            q = (q + 1) % m
        last[k, side, at] = q; return q
    F0 = outline(plans[0]); tree = lambda v, e, z, off, mid, q=1.0: (lambda g: (t.at("tub", v, e, z, off, mid, 0, .9), t.at(g[0], v, e, z + .49, off, mid, r.uniform(0, 360), g[1] * q * r.uniform(.9, 1.1))))(GREEN[r.integers(len(GREEN))])
    for e in F0:      # the foot
        z = 0.0; hall = e["n"] == (0, -1) and e["c"][1] == np.nonzero(plans[0][6])[0].min() and abs(e["c"][0] - 6) <= 1
        if e["start"] != "in" and e["end"] != "in": t.at("fpier", e["s"], e, z, mid=1.5); t.at("shop3" if hall else "shop4" if len([f for f in F0 if f["c"] == e["c"]]) > 1 else f"shop{fresh(int(r.integers(3)), -9, DIRS.index((e['t'], e['n'], next(d[2] for d in DIRS if d[1] == e['n']))), int(np.dot(e['c'], np.abs(e['t']))), 3)}", e["s"], e, z, mid=1.5)
        elif e["start"] != "in": t.at("fmaj", e["s"], e, z)
        if e["end"] == "out": t.at("fbun", e["e"], e, z); t.at("fmaj", e["e"], e, z)
        if e["end"] == "in": t.at("finn", e["e"], e, z, off=0)
        if hall and e["c"][0] == 6: t.at("canopy", e["s"], e, z, mid=1.5); [t.who((q,), e["s"], e, .035 * (o < 2.5), o, 1.5 + x, a) for q, o, x, a in ((4, 3.4, -3.1, 80), (19, -1.0, -2.3, 20), (18, -1.3, -1.7, -40), (1, 2.35, 1.9, -20), (21, 2.55, 3.3, -130))]
        elif e["start"] != "in" and r.random() < .17: L = STREET if r.random() < .75 else STAND; t.who(L, e["s"], e, .035 * (not hall), r.uniform(2.9, 3.7) if hall else 2.1, r.uniform(.5, 2.5), r.choice([90, -90]) + r.uniform(-12, 12) if L is STREET else r.choice([180, 150, 20]))
    base = floorplan(plans[0]); kit.plate(deck, "black", base.buffer(1.0, join_style=2), 0, .022, 0, caps=(False, True)); slabs(deck, "blackstone", base.buffer(1.0, join_style=2).difference(base.buffer(-.1, join_style=2)), .022, r, 3.0, .006, .012, None, (1.6, 1.6, 1.6))
    for k in range(1, K):      # in which directions the building steps back, and at which of its drawings
        for e in outline(plans[k]):
            if not plans[k - 1][tuple(np.array(e["c"]) + e["n"])]: continue
            up[e["n"]].add(k)
    for k, O in enumerate(plans):
        z = BZ + U * k; g = level(k); low = plans[k - 1] if k else None; E = outline(O); kept = set(); keptc = set(); by = {(e["c"], e["n"]): e for e in E}
        def back(e): c, n = np.array(e["c"]), np.array(e["n"]); a, b = (tuple(c + n), tuple(c + 2 * n)); return 0 if low is None or not low[a] else 1 if not low[b] else 2      # 0 flush, 1 steps back by one bay, 2 stands on a wider roof
        for e in E:
            b = back(e); plain = e["start"] != "in" and e["end"] != "in"; n = np.array(e["n"])
            if e["start"] != "in": kept.add((tuple(np.array(e["s"]) + n * (b == 1)), e["n"]))
            if plain:
                t.at(rib(e, k), e["s"], e, z) if b == 1 else t.at(f"maj{mix(k)}", e["s"], e, z) if b == 2 else None
                near = len([f for f in E if f["c"] == e["c"]]) > 1; side = DIRS.index((e["t"], e["n"], next(d[2] for d in DIRS if d[1] == e["n"]))); at = int(np.dot(e["c"], np.abs(e["t"])))
                if not b: t.at(f"pier{piers[fresh(mixp(k), k, side + 20, at, NP)]}", e["s"], e, z, mid=1.5)
                above = [q for q in up[e["n"]] if q > k]; near_top = bool(above) and min(above) == k + 1; quiet = .62 if near_top or k - 1 in up[e["n"]] or k in up[e["n"]] else 1.0      # the flats next to a garden floor keep their lights low
                if k == K - 1: q = "lan"
                elif b: u = r.random(); q = f"gd{fresh(int(u * 3), k, side, at, 3)}" if not near else f"gd{3 + fresh(int(u * 7) % 2, k, side + 10, at, 2)}"
                elif near: q = f"nr{fresh(int(r.integers(len(NEAR))), k, side + 10, at, len(NEAR))}"
                else: u = mood[k, side] + .28 * np.sin(phase[side] + e["c"][0] * .9 + e["c"][1] * .9 + k * 1.7) + r.normal(0, .34); q = f"in{lit_[fresh(int(np.clip(u, 0, .999) * quiet * len(lit_)), k, side, at, len(lit_))]}"
                t.at(q, e["s"], e, z, mid=1.5); mach = k == K // 2 and K > 5 and not b
                if mach: t.at("louv" if (at * 5 + side * 3) % 8 in (0, 5) else "louvd", e["s"], e, z, mid=1.5)
                if not b and k < K - 1:      # the lights under the windows: many below a garden floor, fewer with every storey down, never two side by side or one above the other
                    n_ = 0
                    for f in (4, 3, 2, 1, 0):
                        F_ = 5 * k + f; far = 5 * min(above) - F_ if above else 99; s_ = (e["n"], tuple(np.array(e["c"]) * np.abs(n)))
                        if n_ < 2 and not (mach and f == 4) and r.random() < .15 * np.exp(-(far - 1) / 4) + .008 and not any((s_, at + i, F_ + j) in sills for i, j in ((-1, 0), (1, 0), (0, 1), (0, -1), (0, 2))): n_ += 1; sills.add((s_, at, F_)); t.at("sill" if far <= 3 else "sill1", e["s"], e, z + f * H, mid=1.5)
                if q == "gd2": t.at(("trees.e0", "trees.a1", "trees.c1", "trees.d0")[r.integers(4)], e["s"], e, z + .50, 1.5 - 2.45, 1.5 + .68, r.uniform(0, 360), r.uniform(.30, .36))
                if q[:2] == "gd" and not near and r.random() < .5: t.who(STAND, e["s"], e, z + .06, 1.5 - r.uniform(.55, .95), 1.5 + r.choice([-.7, .1, .75]), r.choice([0, 25, -30, 160]))
            elif e["start"] != "in": t.at(rib(e, k) if b == 1 else f"maj{mix(k)}", e["s"], e, z)
            if e["end"] == "in": t.at(f"inn{2 * (mix(k) > 0)}", e["e"], e, z, off=0)
            if e["end"] == "out":
                f = by[(e["c"], e["t"])]; b2 = back(f); w = "bunb" if b == 1 and b2 == 1 else "bunf" if b == 1 else "buns" if b2 == 1 else f"bun{mix(k)}"; t.at(w, e["e"], e, z); k == K - 1 and (t.at("lanc", e["e"], e, z), t.at("cup", e["e"], e, z + 9.92)); (k == 0 or b == 1 or b2 == 1) and t.at("cup", tuple(np.array(e["e"]) + n * (b == 1) + np.array(e["t"]) * (b2 == 1)), e, z); t.at(rib(e, k, 1) if b == 1 else f"maj{mix(k)}", e["e"], e, z); kept.add((tuple(np.array(e["e"]) + n * (b == 1)), e["n"])); keptc.add(tuple(np.array(e["e"]) + n * (b == 1) + np.array(e["t"]) * (b2 == 1)))
        if k:
            L_ = outline(low); roof = floorplan(low).difference(floorplan(O).buffer(-.02)).buffer(-.05, join_style=2).buffer(.05, join_style=2); roof.is_empty or slabs(deck, "pale", roof, z, r); wide = low & ~O
            for e in L_:
                if O[e["c"]]: continue
                e["start"] != "in" and t.at("parl" if e["end"] == "in" else "par", e["s"], e, z, mid=1.5); e["start"] == "in" and e["end"] != "in" and t.at("parr", e["s"], e, z, mid=1.5)
                if e["start"] == e["end"] == "in": continue
                pl = e["start"] != "in" and e["end"] != "in"; end = lambda v: t.at("pin", v, e, z, s=(1, 1, .62 if v in keptc else 1.0))
                if e["start"] != "in" and (e["s"], e["n"]) not in kept: end(e["s"])
                if e["end"] == "out" and (e["e"], e["n"]) not in kept: end(e["e"])
                if e["end"] == "out": t.at("parc", e["e"], e, z)
                if e["end"] == "out" and e["e"] not in keptc: t.at("pinc", e["e"], e, z)
                u = r.random(); p = r.uniform(-.25, .25)
                if pl and u < .17: [t.at("trees.h0", e["s"], e, z + .72, 1.60, 1.5 + x, 0, (.74, .9, r.uniform(.45, .85))) for x in ((-.72, .72) if u < .03 else (r.choice([-.72, .72]),))]      # green spills over the wall
                elif pl and u < .35: t.at("planter", e["s"], e, z + .03, mid=1.5); t.at("trees.g0", e["s"], e, z + .45, .91, 1.5, 0, (.78, .46, r.uniform(.40, .62)))
                u = r.random()
                if u < .08: t.who(RAIL, e["s"], e, z + .03, 1.5 - .42, 1.5 + r.choice([-.75, .75]) + p, 0)
                elif u < .15: t.who(STAND, e["s"], e, z + .03, 1.5 - .62, 1.5 + r.choice([-.6, .6]) + p, r.uniform(150, 210))      # with his back to the view, talking into the garden
                elif u < .27: t.at("seat", e["s"], e, z + .03, .1, 1.5, 180); r.random() < .5 and t.who(BENCH, e["s"], e, z + .03, .1 + .28, 1.5 + r.choice([-.5, .5]), 180)
                elif u < .34: t.who(STAND, e["s"], e, z + .03, .2, 1.5 + p, r.choice([0, 40, -50, 170]))
                elif pl and u < .52: tree(e["s"], e, z + .03, .15, 1.5 + p)
            if pool == k: t.passage(z + .03, r)
            for i, j in zip(*np.nonzero(wide if pool != k else 0 * wide)):      # the wide roofs are gardens too
                near = O[max(i - 1, 0):i + 2, max(j - 1, 0):j + 2].any(); edge = not low[i - 1:i + 2, j - 1:j + 2].all(); x, y = (i - 6) * M, (j - 6) * M; u = r.random()
                if near and edge: continue
                if u < .50: g_ = GREEN[r.integers(len(GREEN))]; t.free("tub", x, y, z + .03); t.free(g_[0], x, y, z + .52, r.uniform(0, 360), g_[1] * r.uniform(1.0, 1.25))
                elif u < .75: a = 90 * r.integers(4); t.free("seat", x, y, z + .03, a)
                else: t.someone(np.roll(STAND, r.integers(len(STAND))), x, y, z + .03, r.uniform(0, 360))
    O = plans[-1]; z = BZ + U * K; E = outline(O); roof = floorplan(O).buffer(-1.02, join_style=2); slabs(deck, "pale", roof, z, r, 3.0); crown(t, E, O, z, r); t.done(); put(name, deck); return t.P
def quills(t, E, z):
    """The free piers of the crown: every side is a gable, tallest in the middle, in an even line; the piers between are slimmer."""
    side = defaultdict(list)
    for e in E:
        o = np.array(e["n"]) * 1.5; T_, N_ = np.array(e["t"], float), np.array(e["n"], float); w = ((np.array(e["c"]) - 6.0) * M) @ N_
        for v, m, s in [(e["s"], 0, 1.)] * (e["start"] != "in") + [(e["s"], 1.5, .62)] * (e["start"] != "in" and e["end"] != "in") + [(e["e"], 0, 1.)] * (e["end"] == "out"): p = (np.array(v) - 6.5) * M + o + T_ * m; side[(e["n"], round(w), e["grp"])].append((p @ T_, s, p, T_, N_))
        if e["end"] == "out": t.at("qc", e["e"], e, z)
    for q in side.values():
        u = np.array([a[0] for a in q]); mid, half = (u.min() + u.max()) / 2, (u.max() - u.min()) / 2
        for a, s, p, T_, N_ in q: h = 7.3 + 6.9 * (.5 + .5 * np.cos(np.pi * min(abs(a - mid) / half, 1))) ** .9 - .5 * (s < 1); i = int(np.argmin(np.abs(np.array(TALL) - h))); t.P[f"{A}q{i}"].append(np.array([[T_[0] * s, -N_[0] * s, 0, p[0]], [T_[1] * s, -N_[1] * s, 0, p[1]], [0, 0, h / TALL[i], z]]))
def build():
    asset("trees"); asset("crowd"); infill(); gardens(); piers(); foot(); furniture(); crowns(); lancorner()
    def crown(i, w, d, h, X, Y, at=((0, 0),)):
        def f(t, E, O, z, r):
            for e in E: e["grp"] = min(range(len(at)), key=lambda q: abs((e["c"][0] - 6.0) * M - at[q][0]))
            quills(t, E, z); i == 1 or core(f"{A}core{i}", w, d, h, r, X, Y); [t.free(f"core{0 if i < 2 else 2}", x, y, z, 90 * (i == 1)) for x, y in at]
            for q, (x, y) in enumerate(at): g_ = z + (h * .40 + .18 + h) / 2 + .10; a_ = np.radians(90 * (i == 1)); [t.free(f"crowd.p{p}", x + u * np.cos(a_) - v * np.sin(a_), y + u * np.sin(a_) + v * np.cos(a_), g_, yaw + 90 * (i == 1)) for p, u, v, yaw in ((((20, -.35, -(d - .45) * .62, 25), (7, .45, -(d - .45) * .60, -40), (19, (w - .45) * .61, 1.2, 75)) if i < 2 else ((19, .20, -(d - .45) * .61, 20),) if q else ((1, -.20, -(d - .45) * .61, -30),)))]      # somebody at the gallery of the lantern: a soft shadow on the milk glass
        return f
    c0, c1, c2 = crown(0, 2.9, 5.4, 11.5, 6.0, 9.0), crown(1, 5.4, 2.9, 11.5, 9.0, 6.0), crown(2, 2.0, 3.0, 10.0, 4.5, 6.0, ((-10.5, 0), (10.5, 0)))
    P0 = [rects((0, 11, 1, 10), (3, 8, 0, 11))] * 2 + [rects((1, 10, 2, 9), (3, 8, 0, 11))] * 2 + [rects((2, 9, 3, 8), (3, 8, 1, 10)), rects((3, 8, 1, 10)), rects((3, 8, 2, 9)), rects((4, 7, 3, 8))]
    P1 = [rects((0, 11, 2, 9), (2, 9, 0, 11))] * 2 + [rects((0, 11, 3, 8)), rects((1, 11, 3, 8)), rects((1, 10, 3, 8)), rects((2, 10, 3, 8)), rects((2, 9, 3, 8)), rects((2, 9, 3, 8)), rects((3, 8, 4, 7))]
    P2 = [rects((0, 11, 1, 10))] * 2 + [rects((0, 4, 2, 9), (7, 11, 2, 9)), rects((0, 4, 3, 8), (7, 11, 3, 8)), rects((1, 3, 4, 7), (8, 10, 4, 7))]
    set_ = [tower(f"{A}v{i}", p, 20 + i, c, s, q, 2 if i == 2 else None) for i, (p, c, s, q) in enumerate(((P0, c0, (1, 3, 7, 9), (0, 1, 2)), (P1, c1, (2, 4, 7, 9), (0, 1, 2)), (P2, c2, (0, 5, 6), (0, 1, 2))))]; [put(q, f"{A}v{i}", place([(i - 1) * 50.0, 0, 0]), l) for i in range(3) for q, l in (("tower_d", None), (f"{A}night", mood(1.0, (1, 1, 1), .4)))]
    view("far", [-260, -620, 90], [0, 0, 78], 60); view("mid", [-105, -120, 92], [-42, 0, 84], 30); view("close", [-57.5, -29, 73.6], [-50.4, -13, 73.4], 32); view("street", [-30, -52, 1.7], [-46, -10, 9], 26); view("top", [-90, -60, 178], [-20, 0, 135], 32); view("crown", [28, -44, 92], [48, 0, 92], 35)
    near = sorted(m[0, 3] - 50 for q, l in set_[0].items() if q.startswith("trees.") and q != "trees.h0" for m in l if abs(m[1, 3] + 16.6) < 2 and 71 < m[2, 3] < 74); x = max((-56.9, -53.9, -50.9, -47.9), key=lambda x: min([a - x for a in near if a > x - 1.2] + [9])); view("hand", [x, -16.75, 72.95], [x + 9.9, -16.2, 73.4], 24); view("door", [-46.5, -27.5, 1.65], [-51, -16, 2.6], 26); view("yard", [60, -40, 70], [50, 0, 42], 28)
    view("passage", [50, -15, 50], [50, 0, 41], 24); view("front", [60, -300, 95], [10, 0, 95], 50); view("corner", [-63.5, -21.5, 74.6], [-55.6, -12.6, 73.4], 26); view("back", [-20, 52, 66], [-48, 6, 52], 24)
