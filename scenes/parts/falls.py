"""The Veil: a slender bow 300 m high and 420 m wide that stands on two pins in the water and lets a waterfall of glass hang from its belly.
Idea: GLASS THAT FALLS LIKE WATER. A sheet of falling water does the same thing at every size: it leaves the lip as ropes, the ropes neck, the necks tear into drops, the drops drift apart as they get faster, and thick streams live longer than thin ones.
Every line of the veil follows that law on its way down (long rods, necked rods with beads, drops and lenses, single drops), so the veil thins out towards the bottom by itself; and in the opening two real falls break up by the same law.
Both carry light like Colladon's jet of 1841: fed from a lamp at the lip, seen as drawn-out bubbles inside the glass and inside the water, full for 45 m, about an eighth half way down. Below that only single drops shine. Cool white, 4700 to 5000 K (213 and 200 mired: the concert knows the veil by lamps below 230).
  100 m   the bow: two thin limbs like a drawn yumi, thick at the grip, thin at the tips. Its curve is the exact line of thrust for its own weight and the uneven veil (solve()), so it leans. The veil parts like a stage curtain, right of the middle, and the air moves it: neighbouring lines swing out of plumb together, up to three metres at their ends (sway())
  10-30 m folds: the curtain is gathered into six folds with 16 to 25 m of open air between them, so the city shows through it. In each fold the rail under the belly runs in a meander and the lines follow it, so the folds are real. Limbs spread towards the feet like an A, tied by struts at every binding
  3 m     bindings with hidden light, a wrapped grip in the middle, ribs that carry the rail, a stair with people on the crest between the limbs, two cabins on the back of the bow, hatches with portholes, spirals that let the water go in bundles round a column of glass, decks, landing stages
  cm      strakes of ceramic panels laid in bond, open joints with a brass rod behind them, lugs, forks, pins and turnbuckles, wrapped bronze, ferrules, air twists, nozzles, rings on the water, screwed boards with deck prisms, paving
Contract: assembly "falls", origin on the water (z = 0) under the middle of the arch, front to -Y, x from -212 to 212, y from -72 to 72, top at z = 301. Finished all round.
Reusable: falls.R0…2, falls.N0…2, falls.D0…1, falls.S0…1 (9 m of a line, hanging down from the origin: cut rods, necked rods, drops, last drops), falls.T/U/E/F… (the light in them; set how bright with mood()), falls.jet0…2 (11.6 m of water that leaves a nozzle), falls.rain00…22 (5 m of drops, first digit the age), falls.splash0…2, falls.riser (2.4 m of the column of glass), falls.deck (6 m of walkway along X, floor at z = 1.25), falls.ripple (three rings of light that float on a lake, 4.5 m radius), falls.buoy (floating lamp with a glass lens)."""
from citykit import *
import kit
from shapely.geometry import Polygon, Point, box as sbox
from scipy.interpolate import PchipInterpolator
PEOPLE = []      # (place, heading, what they do), collected by the parts, placed by people()
N_ = "falls."; UP = np.array([0, 0, 1.]); EY = np.array([0, 1., 0]); GA = np.pi * (3 - np.sqrt(5))
sm = lambda x, a=0., b=1.: (lambda t: t * t * (3 - 2 * t))(np.clip((np.asarray(x, float) - a) / (b - a), 0, 1))
def mix(a, b, t): return a + (b - a) * t
def noise(x, scale, seed):      # smooth random curve, about -1 to 1
    g = np.random.default_rng(seed).normal(0, .6, 4096); u = np.asarray(x, float) / scale + 2000; i = np.floor(u).astype(int); t = u - i; t = t * t * (3 - 2 * t); return g[i % 4096] * (1 - t) + g[(i + 1) % 4096] * t

# ------------------------------------------------------------------ the bow
XF, ZF, ZT = 201.5, 3.6, 297.0      # pins at x = ±XF, z = ZF; highest point of the axis
VA, VB = -186., 187.                 # the veil hangs between these x
hem = PchipInterpolator([-215, -188, -150, -95, -45, -12, 18, 46, 74, 104, 135, 165, 188, 215], [60, 24, 9, 8, 13, 34, 110, 176, 160, 92, 42, 26, 40, 80])
class Bow: pass
def solve():
    """The axis: z'' = -(own weight per metre of span + veil per metre of span) / H, H so that the top is at ZT. The veil weighs with its length, so the curve depends on itself: a few rounds settle it."""
    x = np.linspace(-XF, XF, 4001); dx = x[1] - x[0]; z = ZF + (ZT - ZF) * (1 - (x / XF) ** 2)
    ci = lambda f: np.concatenate([[0], np.cumsum((f[1:] + f[:-1]) / 2)]) * dx
    for _ in range(80):
        w = np.sqrt(1 + np.gradient(z, x) ** 2) + .018 * np.clip(z - hem(x), 0, None) * ((x > VA) & (x < VB)); g = ci(ci(w)); g = (x + XF) / (2 * XF) * g[-1] - g; z = .5 * z + .5 * (ZF + (ZT - ZF) * g / g.max())
    s = np.concatenate([[0], np.cumsum(np.hypot(np.diff(x), np.diff(z)))]); B = Bow(); B.L = s[-1]; B.s = np.linspace(0, B.L, int(B.L / .5) + 1); B.x = np.interp(B.s, s, x); B.z = np.interp(B.s, s, z); return B
B = None
def dims(s):
    """Depth (radial) and width of one limb, and how far its axis lies from the middle plane."""
    s = np.asarray(s, float); u = np.sin(np.pi * np.clip(s / B.L, 0, 1)); tip = .62 + .38 * sm(np.minimum(s, B.L - s), 1, 16); z = np.interp(s, B.s, B.z); f = 1 - (z - ZF) / (ZT - ZF); return (3.0 + 2.7 * u ** 1.2) * tip, (1.7 + .65 * u) * tip, 3.05 + 12.5 * f ** 1.45
def axis(s):
    """Point, tangent and outward normal of the middle line."""
    s = np.atleast_1d(np.asarray(s, float)); h = .4; p = lambda q: np.stack([np.interp(q, B.s, B.x), 0 * q, np.interp(q, B.s, B.z)], 1); a, b = np.clip(s - h, 0, B.L), np.clip(s + h, 0, B.L); t = nrm(p(b) - p(a)); return p(s), t, np.stack([-t[:, 2], 0 * s, t[:, 0]], 1)
def limb(g, s):
    """Frame of limb g (-1 front, 1 back): point, tangent, outward side, outward normal, depth, width."""
    s = np.atleast_1d(np.asarray(s, float)); f = lambda q: axis(q)[0] + g * dims(q)[2][:, None] * EY; e = .4; a, b = np.clip(s - e, 0, B.L), np.clip(s + e, 0, B.L); t = nrm(f(b) - f(a)); A = g * EY - t * (g * t[:, 1:2]); A = nrm(A); n = axis(s)[2]; C = nrm(np.cross(t, A)); C = C * np.sign((C * n).sum(1))[:, None]; h, w, _ = dims(s); return f(s), t, A, C, h, w
def almond(q, w, h):      # half width of a limb at height q (in metres from its middle)
    return w / 2 * np.clip(1 - (2 * q / h) ** 2, 0, 1) ** .80
def loft(obj, mat, P, N, pairs, UV, C=None):
    """Rings P (rings, points, 3) joined where pairs says so."""
    m, k = P.shape[:2]; a, b = np.asarray(pairs).T; j = np.arange(k - 1); i00, i01, i10, i11 = [(r[:, None] * k + j + o).ravel() for r, o in ((a, 0), (a, 1), (b, 0), (b, 1))]
    add(obj, mat, P.reshape(-1, 3), N.reshape(-1, 3), UV.reshape(-1, 2), np.concatenate([np.stack([i00, i10, i11], 1), np.stack([i00, i11, i01], 1)]), None if C is None else np.repeat(C, k, 0))
FOOT = 2.45      # the shoes hold the limbs up to here
def rings(a, b, tol=.009, most=6.3):
    """Places along the bow from a to b, as close as its curve needs: a straight piece between two of them never leaves the curve by more than tol."""
    q = np.linspace(0, B.L, 741); x, z = [np.convolve(np.pad(np.interp(q, B.s, v), 8, "reflect", reflect_type="odd"), np.ones(17) / 17, "valid") for v in (B.x, B.z)]; dx, dz = np.gradient(x, q), np.gradient(z, q); k = np.abs(dx * np.gradient(dz, q) - dz * np.gradient(dx, q)); step = np.clip(np.sqrt(8 * tol / np.maximum(k, 1e-6)), .8, most); u = np.r_[0, np.cumsum(np.diff(q) / ((step[1:] + step[:-1]) / 2))]; ua, ub = np.interp([a, b], q, u); return np.interp(np.linspace(ua, ub, max(int(np.ceil(ub - ua)), 1) + 1), u, q)
def limb_face(g, s, qa, qb, n):
    """Points on one face of a limb between two edges (metres from its middle, one pair per ring), evenly spread along the curve: returns a function off -> points (rings, n, 3) for the outer (side 1) or inner face (-1), and its normals."""
    o, t, A, C, h, w = limb(g, s); a, b = [np.arcsin(np.clip(2 * np.broadcast_to(v, h.shape) / h, -1, 1)) for v in (qa, qb)]; th = a[:, None] + (b - a)[:, None] * np.linspace(0, 1, n); u = np.sin(th); y = u * h[:, None] / 2; p = w[:, None] / 2 * (1 - u * u) ** .80; dp = -w[:, None] / 2 * 3.2 * u / h[:, None] * (1 - u * u) ** -.20; m = nrm(np.stack([np.ones_like(p), -dp], -1))
    pos = lambda side, off=0.0: o[:, None] + side * A[:, None] * (p + off * m[..., 0])[..., None] + C[:, None] * (y + off * m[..., 1])[..., None]; return pos, lambda side: side * A[:, None] * m[..., :1] + C[:, None] * m[..., 1:], y, t, lambda side: nrm(side * A[:, None] * -m[..., 1:] + C[:, None] * m[..., :1])
def planks(obj, mat, g, side, edge, joints, segs, gap=.025, seam=.05, depth=.04, seed=0, tone=.06, rr=.20, ret=True):
    """The skin of a limb: strakes that run along it like the staves of a laminated bow, each cut into panels a man can carry, laid in bond. Joints are open, every panel is depth thick at its edges and differs a little from its neighbours in tone and gloss."""
    r = np.random.default_rng(seed); K = len(joints)
    for k, (s0, s1) in enumerate(joints):
        m, n = len(s0), segs[k] + 1; s = np.stack([s0 + gap / 2, s1 - gap / 2], 1).ravel(); h = dims(s)[0]; pos, nor, y, t, up = limb_face(g, s, edge[k] * h + (seam / 2 if k else 0), edge[k + 1] * h - (seam / 2 if k < K - 1 else 0), n); P, D, N, V = pos(side), pos(side, -depth), nor(side), up(side); i = np.arange(m) * 2; UV = np.stack(np.broadcast_arrays(y, s[:, None]), -1)
        c = 1 + tone * r.uniform(-1, 1, m); C4 = np.repeat(np.stack([c, c, c * (1 + .3 * (c - 1)), 1 + rr * r.uniform(-1, 1, m)], 1), 2, 0); loft(obj, mat, P, N, np.stack([i, i + 1], 1), UV, C4)
        if not ret: continue
        zz = np.interp((s0 + s1) / 2, B.s, B.z); near = (zz < 45) | (zz > 268); i = i[near]; e = np.stack([P, D], 1).reshape(-1, n, 3); j = (np.arange(2 * m) * 2)[np.repeat(near, 2)]; T_ = t * np.tile([-1., 1], m)[:, None]; loft(obj, mat, e, np.repeat(np.repeat(T_, 2, 0)[:, None], n, 1), np.stack([j, j + 1], 1), np.repeat(UV, 2, 0), np.repeat(C4, 2, 0))
        for q, sg in ((0, -1), (-1, 1)):
            if (k == 0 and q == 0) or (k == K - 1 and q == -1): continue
            loft(obj, mat, np.stack([P[:, q], D[:, q]], 1), np.repeat(sg * V[:, q][:, None], 2, 1), np.stack([i, i + 1], 1), np.repeat(UV[:, q][:, None], 2, 1), C4)
def bond(S_, L, a0, first=0.0):
    """Joints of one strake: every bay between two bindings is cut into equal lengths of about L; first = .5 starts the bay with half a panel."""
    e = np.r_[FOOT, S_, B.L - FOOT]; out = []
    for i, (a, b) in enumerate(zip(e[:-1], e[1:])):
        a, b = a + (a0 if i else 0), b - (a0 if i < len(e) - 2 else 0)
        if b - a < .4: continue
        m = max(int(round((b - a) / L)), 1); u = np.arange(m + 1) / m if first == 0 or m < 2 else np.r_[0, (np.arange(m) + .5) / m, 1]; out.append(np.stack([a + (b - a) * u[:-1], a + (b - a) * u[1:]], 1))
    q = np.concatenate(out); return q[:, 0], q[:, 1]
def bow(S_):
    """Two limbs, skinned with strakes of white ceramic outside and bronze sheet inside. In the three seams of the outer face lies a thin bronze rod, the line a bow maker leaves between his staves."""
    n = N_ + "bow"; L = B.L; J = [bond(S_, 1.5, .58, f) for f in (0, .5)]; I = [bond(S_, 3.0, .58, f) for f in (0, .5)]; EDGE = (-.458, -.238, 0, .238, .458); q = rings(FOOT, L - FOOT)
    for g in (-1, 1):
        planks(n, "falls_ivory", g, 1, EDGE, [J[0], J[1], J[0], J[1]], (3, 2, 2, 3), seed=5 + g); planks(n, "falls_belly", g, -1, (-.458, 0, .458), I, (4, 4), seed=8 + g, tone=.09, seam=.03, ret=False); h = dims(q)[0]; i = np.stack([np.arange(len(q) - 1), np.arange(1, len(q))], 1)
        for side, off, k in ((1, -.040, 11), (-1, -.055, 9)): pos, nor, y, *_ = limb_face(g, q, -.455 * h, .455 * h, k); loft(n, "steel_dark", pos(side, off), nor(side), i, np.stack(np.broadcast_arrays(y, q[:, None]), -1))      # the dark ground behind the joints
        for v in EDGE[1:-1]: pos, nor, y, *_ = limb_face(g, q, v * h - .011, v * h + .011, 2); loft(n, "brass", pos(1, -.010), nor(1), i, np.stack(np.broadcast_arrays(y, q[:, None]), -1))
        s = q; o, t, A, C, h, w = limb(g, s); m = len(s)
        for e in (-1, 1):      # the two edges: a bronze nosing that covers the joint between the faces, with a shadow gap beside it
            a = lambda q: almond(q * h, w, h); pts = [(-a(.452) + .02, .452 * h), (a(.452) - .02, .452 * h), (a(.462) * .92, .468 * h + .01), (.055, .5 * h + .05), (-.055, .5 * h + .05), (-a(.462) * .92, .468 * h + .01)]; P = np.stack([o + A * (np.broadcast_to(x, h.shape))[:, None] + e * C * y[:, None] for x, y in pts], 1); P = np.concatenate([P, P[:, :1]], 1)
            for k in range(6): q_ = P[:, k:k + 2]; f = nrm(np.cross(q_[:, 1] - q_[:, 0], t)); mid = q_.mean(1) - o - e * C * (.47 * h)[:, None]; f = f * np.sign((f * mid).sum(1))[:, None]; loft(n, "bronze", q_, np.repeat(f[:, None], 2, 1), np.stack([np.arange(m - 1), np.arange(1, m)], 1), np.stack(np.broadcast_arrays(np.array([0, .3])[None], s[:, None]), -1))
    put("falls", n)
def hatches(S_):
    """One hatch per bay, as high as a child, with a lamp behind its porthole; on the crown a row of rungs leads from it to the crest. They are there for the size of a person as much as for the people who look after the bow."""
    n = N_ + "hatch"; rr = lambda x, y, q: sbox(-x + q, -y + q, x - q, y - q).buffer(q, 5); plate(n, "bronze", rr(.36, .51, .08).difference(rr(.302, .452, .05)), -.032, .10, .008, xf=XZ); plate(n, "falls_ivory", rr(.290, .440, .045).difference(circ(.128, 24, 0, .17)), -.012, .06, .006, xf=XZ); X_ = chain(T(0, 0, .17), R("x", -90)); lathe(n, "brass", [(.100, -.02), (.100, .022), (.112, .034), (.140, .030), (.146, .012)][::-1], 24, xf=X_); lathe(n, "L27_port", [(.100, -.012), (0, -.012)], 16, xf=X_); lathe(n, "f_clear", [(.100, .010), (.06, .020), (0, .024)], 16, xf=X_)
    tube(n, "steel", [[-.10, .012, -.16], [-.10, .062, -.16], [.10, .062, -.16], [.10, .012, -.16]], .013, 6, up=[0, 0, 1.]); [lathe(n, "bronze", [(.020, -.07), (.020, .07)], 8, xf=T(-.305, .030, z)) for z in (-.28, .28)]; [lathe(n, "steel", [(.013, 0), (.011, .006), (0, .006)], 6, xf=chain(T(x, .032, z), R("x", -90))) for x in (-.331, .331) for z in (-.42, -.14, .14, .42)]
    n = N_ + "rung"; tube(n, "bronze", [[-.20, -.01, 0], [-.20, .10, 0], [-.17, .125, 0], [.17, .125, 0], [.20, .10, 0], [.20, -.01, 0]], .013, 6, up=[0, 0, 1.]); [lathe(n, "bronze", [(.030, 0), (.030, .008), (.014, .012)], 8, xf=chain(T(x, 0, 0), R("x", -90))) for x in (-.20, .20)]
    e = (S_[1:] - S_[:-1]) > 6; s = ((S_[1:] + S_[:-1]) / 2)[e]
    for g in (-1, 1):
        h = dims(s)[0]; pos, nor, y, t, up = limb_face(g, s, .125 * h - .01, .125 * h + .01, 3); p, N, V = pos(1)[:, 1], nor(1)[:, 1], up(1)[:, 1]; steep = np.abs(t[:, 2]) > .72; z = np.where(steep[:, None], t * np.sign(t[:, 2:]), V); put("falls", N_ + "hatch", frames(p, np.cross(N, z), N, z))
        k = np.flatnonzero(~steep)
        for f in np.linspace(0, 1, 6): q = s[k]; h = dims(q)[0]; a = .125 * h + .72 + (.440 * h - .125 * h - .72) * f; pos, nor, y, t, up = limb_face(g, q, a - .01, a + .01, 3); N, V = nor(1)[:, 1], up(1)[:, 1]; put("falls", N_ + "rung", frames(pos(1)[:, 1], np.cross(N, V), N, V))
def run(n, mat, g, s, pts):
    """A folded strip along a limb: pts(h, w) gives (across, height) points of its section; the lit or outer side lies to the right of travel."""
    o, t, A, C, h, w = limb(g, s); q = pts(h, w); Q = np.stack([np.stack(np.broadcast_arrays(a, b, h)[:2], -1) for a, b in q], 1)
    for k in range(len(q) - 1): a, b = Q[:, k], Q[:, k + 1]; d = nrm(b - a); f = A * d[:, 1:2] - C * d[:, :1]; loft(n, mat, np.stack([o + A * v[:, :1] + C * v[:, 1:2] for v in (a, b)], 1), np.repeat(f[:, None], 2, 1), np.stack([np.arange(len(s) - 1), np.arange(1, len(s))], 1), np.stack(np.broadcast_arrays(np.array([0, .3])[None], np.asarray(s)[:, None]), -1))
def crescent(S_):
    """A bronze trough runs along the lower edge of each limb, a sixth of the limb's height out from the ceramic, on thin arms. Its outer wall is higher than the inner one and thin blades stand across it, so nobody beside or below the bow looks into the line of light in it. The light goes up the face: bright at the lower edge, a quarter of that at the upper one, so the bow stands in the night like a new moon. It ends eight metres above the paving."""
    n = N_ + "gutter"; half = B.z.argmax(); lo, hi = float(np.interp(9.25, B.z[:half], B.s[:half])), float(np.interp(-9.25, -B.z[half:], B.s[half:])); e = np.r_[lo, S_, hi]; arm = N_ + "arm"; lathe(arm, "bronze", [(.030, 0), (.021, .4), (.021, 1)], 8)
    U = [(-.055, -.085), (.215, -.085), (.215, -.075), (-.043, -.075), (-.043, .073), (.040, .073), (.040, .085), (-.055, .085), (-.055, -.085)]      # the channel, open upwards, its high wall on the side of the lake
    def axes(h, w): c = np.stack([almond(.455 * h, w, h) + .16 * h + .28 * np.clip((4.2 - h) / 2.2, 0, 1), -.47 * h], 1); u = nrm(np.stack([almond(.16 * h, w, h), .16 * h], 1) - c); return c, u, np.stack([-u[:, 1], u[:, 0]], 1)
    def at(h, w, pts): c, u, v = axes(h, w); return [tuple((c + a * u + b * v).T) for a, b in pts]
    bl = N_ + "blades"
    for z in (-.45, -.15, .15, .45): a, b, c, d = (-.074, -.030), (.072, -.030), (.072, .026), (-.074, .180); [quad(bl, "bronze_dark", *[[x, y, z + sg * .002] for x, y in ((a, b, c, d) if sg > 0 else (d, c, b, a))]) for sg in (-1, 1)]; quad(bl, "bronze_dark", [*d, z + .002], [*c, z + .002], [*c, z - .002], [*d, z - .002])
    for g in (-1, 1):
        for a, b in zip(e[:-1] + .02, e[1:] - .02):
            if b - a < .5: continue
            run(n, "bronze", g, rings(a, b), lambda h, w: at(h, w, U)); m = max(int(np.ceil((b - a) / 5.6)), 1); c = np.linspace(a, b, m + 1)
            for u, v in zip(c[:-1], c[1:]): hm = dims((u + v) / 2)[0]; low = hm < 3.25; w_ = .066 if low else min(.0095 * hm * (1 + .7 * np.clip((5.2 - hm) / 1.6, 0, 1)), .066); run(n, "L35_low" if low else "L35_" + "abcd"[int(np.digitize(np.interp((u + v) / 2, B.s, B.z), [95, 175, 245]))], g, rings(u + .10, v - .10), lambda h, w, b=w_: at(h, w, [(-.034, -b), (-.034, b)]))      # near the feet, where people pass, a wide soft lamp instead of a fine bright one
            k = max(int(round((b - a - .1) / 1.2)), 1); st = (b - a - .1) / k; s = a + .05 + (np.arange(k) + .5) * st; o, t, A, C, h, w = limb(g, s); c, u, v = axes(h, w); X3, Y3 = [A * q[:, :1] + C * q[:, 1:] for q in (v, u)]; put("falls", bl, frames(o + A * c[:, :1] + C * c[:, 1:], X3, Y3, np.cross(X3, Y3), np.tile([1, 1, st / 1.2], (k, 1))))
        for s_, sg in ((lo + .02, 1), (hi - .02, -1)): o, t, A, C, h, w = limb(g, [s_]); c4 = [(o + A * a + C * b)[0] for a, b in at(h, w, [(-.055, -.085), (.215, -.085), (.040, .085), (-.055, .085)])]; quad(n, "bronze", *(c4 if np.cross(c4[1] - c4[0], c4[3] - c4[0]) @ t[0] * sg < 0 else c4[::-1]))      # its closed ends
        s = np.concatenate([np.linspace(a, b, max(int((b - a) / 2.9), 1) + 1)[:-1] + .35 for a, b in zip(e[:-1], e[1:]) if b - a > 1.5]); o, t, A, C, h, w = limb(g, s); q, = at(h, w, [(-.054, 0)]); rod_between(arm, o + A * (almond(.462 * h, w, h) - .01)[:, None] - C * (.468 * h)[:, None], o + A * q[0][:, None] + C * q[1][:, None])
    put("falls", n)
def ring_pts(h, w, off, k=36):
    """Closed outline of a limb's section, off metres outside it."""
    a = np.arange(k) / k * TAU; q = np.sin(a) * h / 2; p = np.sign(np.cos(a)) * np.maximum(almond(q, w, h), .03 * np.abs(np.cos(a))); P = np.stack([p, q], 1); d = nrm(np.roll(P, -1, 0) - np.roll(P, 1, 0)); return P + off * np.stack([d[:, 1], -d[:, 0]], 1), np.stack([d[:, 1], -d[:, 0]], 1)
def bindings(S_, name="bind", mat="bronze"):
    """Wrapped bindings like the rattan on a yumi, with a flange at each end; the upper one carries a line of light on the inner side. Built in nine sizes, stretched by a few per cent to fit."""
    u, W_, cl = sizes(S_); cl = cl if len(S_) > 9 else 0 * cl + 8
    for c in np.unique(cl):
        n = f"{N_}{name}{c}"; H, W = u[c], W_[c]
        def tubeR(mat, y, off, r, k=5, K=28): q, d = ring_pts(H, W, off, K); a = np.arange(k) / k * TAU; P = np.stack([q[:, None, 0] + d[:, None, 0] * r * np.cos(a), np.broadcast_to(y + r * np.sin(a), (K, k)), q[:, None, 1] + d[:, None, 1] * r * np.cos(a)], -1); Nn = np.stack([d[:, None, 0] * np.cos(a), np.broadcast_to(np.sin(a), (K, k)), d[:, None, 1] * np.cos(a)], -1); grid(n, mat, P, N=Nn, wu=True, wv=True)
        def band(mat, o0, y0, o1, y1, nn, K=36, a0=0, a1=1, close=True):      # a strip round the limb between two offsets
            q0, d = ring_pts(H, W, o0, K); q1, _ = ring_pts(H, W, o1, K); i = np.arange(K + 1) % K if close else np.arange(int(a0 * K), int(a1 * K) + 1) % K; P = np.stack([np.c_[q0[i, 0], np.full(len(i), y0), q0[i, 1]], np.c_[q1[i, 0], np.full(len(i), y1), q1[i, 1]]], 1); Nn = np.stack([d[i, 0] * nn[0], np.full(len(i), float(nn[1])), d[i, 1] * nn[0]], 1); grid(n, mat, P, N=np.repeat(nrm(Nn)[:, None], 2, 1))
        band("bronze_dark", .03, -.62, .03, .62, (1, 0)); [tubeR(mat, y, .07, .052) for y in np.linspace(-.52, .52, 9)]
        for sg in (-1, 1): band("bronze", .0, sg * .60, .17, sg * .60, (0, -sg)); band("bronze", .0, sg * .65, .17, sg * .65, (0, sg)); band("bronze", .17, sg * .60, .17, sg * .65, (1, 0)); tubeR("brass", sg * .625, .175, .014, 4)
        band("L30_bind", .06, .656, .13, .656, (0, 1), a0=.36, a1=.64, close=False)
        k = cl == c
        for g in (-1, 1): o, t, A, C, hh, ww = limb(g, S_[k]); y = np.where(o[:, :1] < B.x[B.z.argmax()], 1, -1) * t; put("falls", n, frames(o, A, y, np.cross(A, y), np.stack([ww / W, np.ones(k.sum()), hh / H], 1)))      # its lamps look uphill
def sizes(S_): h, w, _ = dims(S_); u = np.linspace(h.min() * .999, h.max(), 9); return u, [float(np.interp(H, np.sort(h), np.sort(w))) for H in u], np.abs(h[:, None] - u).argmin(1)      # nine sizes of binding: height, width, and which one each place gets
def rod_between(mesh, a, b):      # copies of a unit rod (along +Z, length 1) from points a to points b
    d = b - a; l = np.linalg.norm(d, axis=1); z = d / l[:, None]; x = nrm(np.cross(np.where(np.abs(z[:, 2:]) > .9, [[1., 0, 0]], [[0, 0, 1.]]), z)); put("falls", mesh, frames(a, x, np.cross(z, x), z, np.stack([np.ones(len(l)), np.ones(len(l)), l], 1)))
def ties(S_):
    """Struts between the limbs at every binding, on cast saddles that follow its curve; crossed steel rods between them, each with a fork and a pin at both ends and a turnbuckle to tighten it."""
    n = N_ + "strut"; z = np.linspace(0, 1, 9); lathe(n, "bronze", np.stack([.15 + .09 * np.sin(np.pi * z) ** .7, z], 1), 14); n = N_ + "strutend"; lathe(n, "bronze", [(.15, 1.00), (.195, .95), (.195, .86), (.235, .80), (.30, .56), (.36, .40), (.375, .34), (.375, -.10)], 20); u, W_, cl = sizes(S_)
    for c in np.unique(cl):      # local axes: X out of the limb, Z its height; the saddle sits on the inner side, 24 % above the middle
        n = f"{N_}saddle{c}"; H, W = u[c], W_[c]; qc = .24 * H
        def on(q, y, off): v = np.clip(2 * q / H, -.96, .96); p = W / 2 * (1 - v * v) ** .8; dp = -W / 2 * 3.2 * v / H * (1 - v * v) ** -.2; m = nrm(np.stack([np.ones_like(p), -dp], -1)); return np.stack([-(p + off * m[..., 0]), np.broadcast_to(y, p.shape), q + off * m[..., 1]], -1), np.stack([-m[..., 0], 0 * p, m[..., 1]], -1)
        a = np.arange(28) / 28 * TAU; sq = lambda v: np.sign(v) * np.abs(v) ** .55; q, y = .52 * sq(np.sin(a)), .43 * sq(np.cos(a)); loops = [(1.0, .05), (1.0, .150), (.955, .172), (.5, .172), (.02, .172)]; R_ = [on(qc + f * q, f * y, o) for f, o in loops]; side = nrm(np.stack([0 * a, .52 * sq(np.cos(a)), .43 * sq(np.sin(a))], 1))
        for (P0, N0), (P1, N1), s_ in ((R_[0], R_[1], 1), (R_[1], R_[2], .5), (R_[2], R_[3], 0), (R_[3], R_[4], 0)): grid(n, "falls_cast", np.stack([P0, P1], 1), N=np.stack([nrm(s_ * side + (1 - s_) * v) for v in (N0, N1)], 1), wu=True)
        for x in np.arange(8) * TAU / 8 + .39: (p,), (m,) = on(np.array([qc + .44 * np.sin(x)]), np.array([.36 * np.cos(x)]), .172); e = nrm(np.cross(m, [0, 1., 0])); lathe(n, "steel", [(.040, -.01), (.040, .030), (.030, .036), (.018, .036), (.018, .055), (0, .057)], 6, xf=frame(p, e, np.cross(m, e), m))
        k = cl == c
        for q_ in (-1, 1):
            s = S_[k]; s = s if q_ < 0 else s[(s <= B.L * .30) | (s >= B.L * .72)]
            for g in (-1, 1):
                if len(s): o, t, A, C, hh, ww = limb(g, s); put("falls", n, frames(o, A, np.cross(q_ * C, A), q_ * C, np.stack([ww / W, np.ones(len(s)), hh / H], 1)))
    n = N_ + "xrod"; lathe(n, "steel", [(.036, 0), (.036, 1)], 8); n = N_ + "lug"; plate(n, "falls_cast", unary_union([sbox(-.12, -.44, .02, .44), unary_union([circ(.115, 20, -.40, y) for y in (-.25, .25)] + [sbox(-.12, -.42, -.10, .42)]).convex_hull]).difference(unary_union([circ(.034, 16, -.40, y) for y in (-.25, .25)] + [circ(.10, 20, -.30, 0)])), -.022, .022, .005); box(n, "falls_cast", [-.135, 0, 0], [.028, .46, .11], bevel=.012); [lathe(n, "steel", [(.028, 0), (.028, .02), (.012, .024), (0, .024)], 6, xf=chain(T(-.163, y, z), R("y", -90))) for y in (-.38, -.13, .13, .38) for z in (-.07, .07)]
    n = N_ + "fork"; [box(n, "steel", [0, y, .085], [.058, .015, .175], bevel=.006) for y in (-.043, .043)]; box(n, "steel", [0, 0, .275], [.058, .058, .035], bevel=.008); lathe(n, "steel", [(.055, .30), (.052, .40), (.040, .44), (.036, .46)], 12); lathe(n, "bronze", [(0, -.092), (.050, -.092), (.050, -.066), (.031, -.062), (.031, .062), (.050, .066), (.050, .092), (0, .092)], 12, xf=R("x", -90))
    n = N_ + "turnbuckle"; [box(n, "bronze", [x, 0, 0], [.013, .026, .27], bevel=.005) for x in (-.058, .058)]; [lathe(n, "bronze", [(.030, z - .055), (.080, z - .055), (.086, z - .04), (.086, z + .04), (.080, z + .055), (.030, z + .055)], 8) for z in (-.29, .29)]; [lathe(n, "brass", [(.05, z - .02), (.058, z - .02), (.058, z + .02), (.05, z + .02)], 6) for z in (-.38, .38)]
    o, t, N = axis(S_); h, w, d = dims(S_)
    for q in (-.24, .24):
        y = d - almond(q * h, w, h) + .02; c = o + N * (q * h)[:, None]; e = (S_ > B.L * .30) & (S_ < B.L * .72) & (q > 0); a, b = (c - EY * y[:, None])[~e], (c + EY * y[:, None])[~e]; rod_between(N_ + "strut", a, b); [put("falls", N_ + "strutend", frames(p, N[~e], sg * np.cross(EY, N[~e]), np.broadcast_to(sg * EY, p.shape))) for p, sg in ((a, 1), (b, -1))]
    F_ = {g: limb(g, S_) for g in (-1, 1)}; [put("falls", N_ + "lug", frames(o_ - A * (ww / 2)[:, None], A, np.cross(C, A), C)) for o_, t_, A, C, hh, ww in F_.values()]; eye = lambda g, sg: F_[g][0] - F_[g][2] * (F_[g][5] / 2 + .40)[:, None] + sg * .25 * F_[g][1]
    for g in (-1, 1):
        a, b, C = eye(g, 1)[:-1], eye(-g, -1)[1:], F_[g][3][:-1]; l = np.linalg.norm(b - a, axis=1)[:, None]; z = (b - a) / l; y = nrm(C - z * (C * z).sum(1)[:, None]); x = np.cross(y, z); put("falls", N_ + "fork", np.concatenate([frames(a, x, y, z), frames(b, np.cross(y, -z), y, -z)])); rod_between(N_ + "xrod", a + z * .40, b - z * .40); low = np.where(a[:, 2:] < b[:, 2:], a + z * 1.25, b - z * 1.25); put("falls", N_ + "turnbuckle", frames(low, x, y, z))

# ------------------------------------------------------------------ the rail: a meander under the belly
QR = 1.55      # the rail runs this far below the belly
class Rail: pass

FOLD = ((-178, -146, .55, 1.1), (-127, -86, .48, 1.05), (-64, -12, .85, 1.0), (13, 39, 1.3, 1.5), (65, 99, .90, 1.45), (121, 168, .60, 1.2))      # the curtain is gathered into six folds with open air between them: from x to x, how bright, how far down it reaches
def meander():
    """Plan of the rail: straight in the gaps, and in every fold a curve like a river's, whose direction swings as a sine of the way along it, almost to a right angle, so the glass hangs in deep loops like gathered cloth. Then the rail's height from the belly above it."""
    R_ = Rail(); r = np.random.default_rng(3); X, Y, x = [], [], float(VA)
    for a, b, *_ in FOLD:
        X.append(np.linspace(x, a, int((a - x) / .1) + 2)[:-1]); Y.append(0 * X[-1]); m = max(int(round((b - a) / 11.6)), 2); u = np.linspace(0, m, 400 * m + 1); e = np.minimum(u, m - u); c = np.arange(m) + .5
        om = np.radians(np.interp(u, c, r.uniform(79, 87, m))) * (.5 + .5 * sm(e, 0, .7)); lam = np.interp(u, c, r.uniform(.62, 1.38, m)); t = om * np.sin(TAU * u); dx, dy = [np.r_[0, np.cumsum((f[1:] + f[:-1]) / 2)] / 400 for f in (np.cos(t) * lam, np.sin(t) * lam)]; q = (b - a) / dx[-1]; dy = dy - dy[-1] * u / m; dy = dy - np.median(dy) * sm(e, 0, .45); X.append(a + q * dx[:-1]); Y.append(q * dy[:-1]); x = b
    X.append(np.linspace(x, VB, int((VB - x) / .1) + 2)); Y.append(0 * X[-1]); X, Y = np.concatenate(X), np.concatenate(Y); l = np.r_[0, np.hypot(np.diff(X), np.diff(Y)).cumsum()]; R_.s = np.arange(0, l[-1], .1); R_.x, R_.y = np.interp(R_.s, l, X), np.interp(R_.s, l, Y)
    f = np.linspace(8, B.L - 8, 3000); o, t, N = axis(f); q = o - N * (dims(f)[0] / 2 + QR)[:, None]; R_.sx, R_.sz, R_.ss = q[:, 0], q[:, 2], f; R_.z = np.interp(R_.x, R_.sx, R_.sz); return R_
def ribs(R_):
    """Bronze ribs grow out of a spine under the belly and hold the rail; between them, lamps that look down along the glass."""
    sa, sb = [float(np.interp(v, R_.sx, R_.ss)) for v in (VA - .5, VB + .5)]; s = np.linspace(sa, sb, int((sb - sa) / 1.5)); o, t, N = axis(s); h = dims(s)[0]; sp = o - N * (h / 2 + .75)[:, None]; n = N_ + "spine"; tube(n, "bronze_dark", sp, .20, 9, up=EY, caps=True); tube(n, "steel", np.stack([R_.x, R_.y, R_.z], 1)[::9], .075, 5); put("falls", n)
    s = np.linspace(sa + .4, sb - .4, int((sb - sa) / 2.9)); o, t, N = axis(s); h = dims(s)[0]; c = o - N * (h / 2 + .75)[:, None]; xr = (o - N * (h / 2 + QR)[:, None])[:, 0]; y = np.interp(xr, R_.x, R_.y); l = np.maximum(np.abs(y), .35); sg = np.where(y >= 0, 1., -1.)
    n = N_ + "rib"; v = np.linspace(0, 1, 9); top = .26 - .20 * v ** 1.5; low = -.30 - .42 * v ** 1.2; P = np.concatenate([np.stack([v, top - .72 * v ** 2], 1), np.stack([v, low - .16 * v ** 2][:2], 1)[::-1]]); plate(n, "bronze", Polygon(P), -.028, .028, .008, xf=(np.array([[0, 0, 1.], [1, 0, 0], [0, 1, 0]]), np.zeros(3)))
    put("falls", n, frames(c, np.cross(sg[:, None] * EY, N), sg[:, None] * EY, N, np.stack([np.ones(len(s)), l, np.ones(len(s))], 1)))
    n = N_ + "eye"; tube(n, "bronze", circle(.125, 14)[:, [0, 2, 1]], .04, 6, closed=True, up=EY); lathe(n, "brass", [(.05, .10), (.05, .30), (.02, .32), (0, .32)], 10); rr = np.stack([xr, y, np.interp(xr, R_.sx, R_.sz)], 1); tg = nrm(np.stack([np.interp(xr + .1, R_.x, R_.x) - xr + .05, np.interp(xr + .1, R_.x, R_.y) - np.interp(xr - .1, R_.x, R_.y), np.interp(xr + .1, R_.sx, R_.sz) - np.interp(xr - .1, R_.sx, R_.sz)], 1)); zz = nrm(N - tg * (N * tg).sum(1)[:, None]); put("falls", n, frames(rr, np.cross(tg, zz), tg, zz))
    n = N_ + "hanger"; lathe(n, "bronze", [(.07, 0), (.07, 1)], 10); m = np.arange(0, len(s), 4); rod_between(n, c[m], (c + N * .75)[m] + N[m] * .45); n = N_ + "yoke"; box(n, "bronze", [0, 0, 0], [.10, 1, .14], bevel=.02); w = dims(s[m])[1]; d = dims(s[m])[2]; put("falls", n, frames((c + N * 1.12)[m], np.cross(EY, N[m]), EY, N[m], np.stack([np.ones(len(m)), d - .1, np.ones(len(m))], 1)))
    n = N_ + "spot"; lathe(n, "bronze_dark", [(.12, .10), (.12, -.38), (.108, -.38), (.108, -.15)][::-1], 16); lathe(n, "bronze_dark", [(.12, .10), (.05, .14), (0, .14)], 16); lathe(n, "bronze", [(.120, -.30), (.128, -.30), (.128, -.24), (.120, -.24)], 16); lathe(n, "L40g", [(0, -.152), (.104, -.152)], 14); [box(n, "bronze_dark", [0, 0, -.28], [.106, .004, .09], R("z", a)) for a in (20, 110)]; u = (s[:-1] + s[1:]) / 2; o, t, N = axis(u); p = o - N * (dims(u)[0] / 2 + .78)[:, None]
    for g in (-1, 1): z = nrm(N * .92 + np.array([0, -g * .38, 0])); put("falls", n, frames(p + g * EY * .34, nrm(np.cross(EY, z)), np.cross(z, nrm(np.cross(EY, z))), z))

# ------------------------------------------------------------------ the glass: nine metres of a line, four ages

LV = "bce"; JOINT = .0375      # half the gap between two rods
LIT = dict(b=3.2, c=8.0, e=34.0); DROPLIT = dict(d=9.0, e=28.0, f=80.0)      # brightness of the filigree and of the seeds in the drops
AIR = dict(b=[(.40, 1.9, 0., 1.0)], c=[(.46, 1.7, 0., .9), (.46, 1.7, np.pi, .9)], e=[(.52, 1.6, k * TAU / 3, 1.1) for k in range(3)])      # air twists by brightness: how far out the chain runs (share of the radius), metres per turn, where it starts, how big its bubbles are
def cap(n, z, r, up=1, k=16):      # a slim collar on the end of a rod: 3 cm tall, 6 mm wider than the glass, 4 mm of air below it
    p = [(r * .60, .004), (r + .005, .004), (r + .006, .006), (r + .006, .030), (r + .003, .034), (.017, .0345), (.013, .038)]; lathe(n, "alu", [(a, z + b) for a, b in p] if up > 0 else [(a, z - b) for a, b in p][::-1], k)
def wire(n, z0, z1, r=.0045): lathe(n, "steel", [(r, z0), (r, z1)], 5)
def pin(n, z, up):      # half of the joint between two rods, a pin with an eye in the middle; the other half comes from the neighbour, whichever way up it hangs
    p = [(.0065, -JOINT), (.0065, -.011), (.0115, -.007), (.0115, 0)]; lathe(n, "steel", [(a, z + b) for a, b in p] if up else [(a, z - b) for a, b in p][::-1], 8)

def airtwist(n, mat, z0, z1, r, pitch, ph, big, seed, fine=False):
    """A chain of air bubbles drawn out into a screw inside the rod, like the air twist in the stem of an old wine glass: every bubble shines, a hair of light joins them. One connected piece, so one lamp."""
    g = np.random.default_rng(seed); z = [z0 + .03]
    while z[-1] < z1 - .05: z.append(z[-1] + g.uniform(.055, .165) * (.80 if fine else big ** .5))
    z = np.array(z[1:-1]); m = len(z); q = .0042 * big * g.lognormal(0, .32, m); h = q * g.uniform(1.8, 3.6, m); h = np.minimum(h, .045) if fine else h; pr = ((-1, 0), (-.72, .69), (-.25, .97), (.25, .97), (.72, .69), (1, 0)) if fine else ((-1, 0), (-.4, 1), (.4, 1), (1, 0)); zz = np.r_[z0, np.stack([z + a_ * h for a_, _ in pr], 1).ravel(), z1]; w = np.r_[.0012, np.stack([np.maximum(b_ * q, .0012) for _, b_ in pr], 1).ravel(), .0012]; o = np.maximum.accumulate(zz + 1e-5 * np.arange(len(zz))); u = (o - z0) / (z1 - z0); a = ph + TAU * (o - z0) / pitch; R_ = r * sm(u, 0, .03) * sm(1 - u, 0, .03)
    c = np.stack([R_ * np.cos(a), R_ * np.sin(a), o], 1); k = 6 if fine else 4 if big > 1.1 else 3; b = np.arange(k) / k * TAU + .4; e = np.stack([np.cos(b), np.sin(b), 0 * b], 1); P = c[:, None] + w[:, None, None] * e; P = np.concatenate([np.broadcast_to(c[0] - [0, 0, .002], (1, k, 3)), P, np.broadcast_to(c[-1] + [0, 0, .002], (1, k, 3))]); grid(n, mat, P, N=np.broadcast_to(e, P.shape), wv=True)
def glassrod(n, mat, z0, z1, r, k=16, f=None, m=44):
    u = np.linspace(0, 1, m); z = z0 + .012 + (z1 - z0 - .024) * u; q = r * (np.ones(m) if f is None else f(u)); lathe(n, mat, [(0, z0), (q[0] * .72, z0), *zip(q, z), (q[-1] * .72, z1), (0, z1)], k, crease=50)
def cutrod(n, mat, z0, z1, r, f, flutes=12, m=50, turn=.4, depth=.036):
    """A rod cut like crystal: hollow flutes (or, at the right depth, flat facets) with sharp edges between them, which turn a part of a turn round the rod from end to end. Every flute has its own row of points, so the edges stay sharp and the outline stays smooth."""
    u = np.linspace(0, 1, m); z = z0 + .010 + (z1 - z0 - .020) * u; R_ = r * f(u); dR = np.gradient(R_, z); t = np.linspace(0, 1, 5); a = ((np.arange(flutes)[:, None] + t) / flutes * TAU).ravel(); t = np.tile(t, flutes); g = 1 - depth * 4 * t * (1 - t); dg = -depth * 4 * (1 - 2 * t) * flutes / TAU; w = turn * TAU / (z1 - z0)
    th = a + w * (z - z0)[:, None]; e = np.stack([np.cos(th), np.sin(th)], -1); f_ = np.stack([-e[..., 1], e[..., 0]], -1); q = R_[:, None] * g; P = np.concatenate([e * q[..., None], np.broadcast_to(z[:, None, None], (*q.shape, 1))], -1); n2 = nrm(e - f_ * (dg / g)[None, :, None]); dz = e * (dR[:, None] * g)[..., None] + f_ * (q * w)[..., None]; N = nrm(np.concatenate([n2, -(n2 * dz).sum(-1, keepdims=True)], -1))
    c = lambda i, zz, s: (np.concatenate([P[i, :, :2] * .80, np.full((len(a), 1), zz)], 1), nrm(np.concatenate([n2[i], np.full((len(a), 1), s)], 1))); lo, hi = c(0, z0, -1.), c(-1, z1, 1.); k = len(a); j = np.flatnonzero(np.arange(k) % 5 < 4)      # the four strips of every flute
    def strip(A, NA, B, NB): i = np.concatenate([j, j]); add(n, mat, np.concatenate([A, B]), np.concatenate([NA, NB]), np.zeros((2 * k, 2)), np.concatenate([np.stack([j, j + 1, j + 1 + k], 1), np.stack([j, j + 1 + k, j + k], 1)]))
    i = (np.arange(m - 1)[:, None] * k + j).ravel(); add(n, mat, P.reshape(-1, 3), N.reshape(-1, 3), np.zeros((m * k, 2)), np.concatenate([np.stack([i, i + 1, i + 1 + k], 1), np.stack([i, i + 1 + k, i + k], 1)])); strip(*lo, P[0], lo[1]); strip(P[-1], hi[1], *hi)
    for (q_, _), zz, s in ((lo, z0, -1.), (hi, z1, 1.)): add(n, mat, np.concatenate([q_, [[0, 0, zz]]]), np.tile([0, 0, s], (k + 1, 1)), np.zeros((k + 1, 2)), np.stack([j, j + 1, np.full(len(j), k)], 1))
ROPE = ((-4.5 + JOINT, -JOINT, .060), (-9.0 + JOINT, -4.5 - JOINT, .053)); NECK = ((-2.42, -JOINT, .050), (-5.42, -2.98, .046), (-8.42, -5.98, .042)); BEAD = (-2.70, -5.70, -8.71)
DZ, SZ = (-.75, -2.15, -3.75, -5.55, -7.65), (-2.4, -6.6)
def drop_at(z, big):      # outline of a drop with its foot at z - .31 big
    t = np.linspace(0, np.pi, 19); return .125 * big * np.sin(t) * (.74 + .42 * np.cos(t)), z - .31 * big * np.cos(t)
def lines():
    """Nine metres of a line, hanging down from the origin. Glass and light are separate meshes, so every cut can burn at every level.
    R<cut> two rods (0 twelve hollow flutes, 1 eight flat facets in heavy crystal, 2 sixteen fine flutes in pale glass), T<0 or 2><level> the light in them; N<cut> three necked rods with beads, U<0 or 2><level> their light; D<colour> drops and burning glasses, S<colour> a last pair of drops, E<colour><level>, F<colour><level> the seeds of light in them."""
    CUT = (dict(flutes=12, turn=.40, depth=.040), dict(flutes=8, turn=.16, depth=.076), dict(flutes=16, turn=-.55, depth=.030, m=56))
    for g, gl in enumerate(("g_clear", "falls_crystal", "falls_pale")):
        n = f"{N_}R{g}"; pin(n, 0, 1); pin(n, -9, 0); pin(n, -4.5, 1); pin(n, -4.5, 0)
        for i, (a, b, r) in enumerate(ROPE): cutrod(n, gl, a, b, r, lambda u: 1 + .05 * np.sin(9 * u + g + i) + .03 * np.sin(23 * u + 2 * i), **CUT[g]); cap(n, b, r); cap(n, a, r, -1)
        n = f"{N_}N{g}"; pin(n, 0, 1)
        for i, (a, b, r) in enumerate(NECK):
            f = lambda u: 1 + (.10 + .34 * u) * np.sin(TAU * (3.5 + i * .5) * u + i); glassrod(n, gl, a, b, r, 16, f, 44); cap(n, b, r * f(1)); cap(n, a, r * f(0), -1); z = BEAD[i]; t = np.linspace(0, np.pi, 15); lathe(n, "g_prism", np.stack([.108 * np.sin(t), z - .142 * np.cos(t)], 1), 18); wire(n, z + .150, a - .03); lathe(n, "alu", [(.022, z + .146), (.022, z + .152), (.006, z + .160)], 10); wire(n, NECK[i + 1][1] + .03 if i < 2 else -9.0, z - .150); lathe(n, "alu", [(.006, z - .160), (.022, z - .152), (.022, z - .146)], 10)
        for lv in LV if g != 1 else "":      # cut 1 burns with the light of cut 0
            for i, (a, b, r) in enumerate(ROPE): [airtwist(f"{N_}T{g}{lv}", f"Lv{g // 2}{lv}", a + .02, b - .02, r * q, p, ph + 2 * i, big, 1000 * g + 100 * i + 10 * LV.index(lv) + j) for j, (q, p, ph, big) in enumerate(AIR[lv])]
            for i, (a, b, r) in enumerate(NECK): airtwist(f"{N_}U{g}{lv}", f"Lv{g // 2}{lv}", a + .02, b - .02, .010, .75, i, .9 if lv != "e" else 1.15, 5000 + 100 * g + 10 * i + LV.index(lv))
    for g, gl in enumerate(("g_prism", "falls_pale")):
        for age, zs, big in (("D", DZ, 1.0), ("S", SZ, 1.25)):
            n = f"{N_}{age}{g}"; last = 0.0
            for i, z in enumerate(zs):
                if i % 2 == 0 or age == "S": q, zz = drop_at(z, big); lathe(n, gl, np.stack([q, zz], 1), 22); top = z + .31 * big; wire(n, top + .062, last); lathe(n, "brass", [(.026, top - .040), (.032, top - .040), (.032, top + .016), (.024, top + .030), (.007, top + .062)], 12); last = z - .31 * big - .012
                else:      # a burning glass in a bronze hoop, with its lamp in the clip above
                    R0 = .21; a = np.linspace(0, 1, 9); prof = [(R0 * v, .010 + .052 * (1 - v * v)) for v in a]; X_ = chain(T(0, 0, z), R("x", 90)); lathe(n, gl, [(r_, -q_) for r_, q_ in prof] + [(r_, q_) for r_, q_ in prof[::-1]], 28, xf=X_, crease=40); tube(n, "brass", circle(R0 + .022, 28) @ R("x", 90)[0].T + [0, 0, z], .009, 6, closed=True, up=EY); wire(n, z + R0 + .15, last); last = z - R0 - .030; lathe(n, "bronze", [(.026, z + R0 + .03), (.026, z + R0 + .10), (.007, z + R0 + .15)], 12)
            wire(n, -9.0, last)
            for lv in "def":
                m = f"{N_}{'EF'[age == 'S']}{g}{lv}"; only = dict(D=dict(d=(0, 3), e=(2,), f=(1, 4)), S=dict(d=(0, 1), e=(1,), f=(0,)))[age][lv]      # not every drop: single ones catch the light
                for i, z in enumerate(zs):
                    if i in only: sphere(m, f"Ld{g}{lv}", .017 * big, 10, 8, xf=T(0, 0, z - .06 * big), squash=4.0) if i % 2 == 0 or age == "S" else sphere(m, f"Ld{g}{lv}", .019, 10, 7, xf=T(0, -.05, z + .265))
    n = N_ + "lead"; lathe(n, "steel", [(.0055, -1), (.0055, 0)], 5)
    n = N_ + "clamp"; lathe(n, "bronze", [(.036, -.26), (.036, -.345), (.044, -.345), (.044, -.16), (.028, -.12), (.07, -.10), (.07, .10), (.04, .12), (0, .12)], 12); lathe(n, "L30e", [(0, -.262), (.034, -.262)], 10)      # the lamp sits 8 cm up in its cup: it lights the heads of the rods, not the eye

def fold_of(x): e = np.array([(a - .01, b + .01) for a, b, *_ in FOLD]); return np.where((np.asarray(x)[:, None] > e[:, 0]) & (np.asarray(x)[:, None] < e[:, 1]), np.arange(len(FOLD)) + 1, 0).max(1) - 1      # which fold a place on the rail belongs to, -1: none
def fade(f): return 1 / (1 + (np.maximum(f, 0) / .19) ** 1.35) + .75 * sm(f, .70, .95)      # the light along a line, f = 0 at the lip and 1 at the water: half is left after 40 m, a fifth half way down, and near the water it gathers again
def sway(x, z, d):
    """The air over the lake moves the curtain a little: how far a line stands out of plumb d metres below its rail, in x and y. Neighbours move together, so the folds billow as cloth does; 0.6 m after 50 m, up to three metres at the ends."""
    a = 4.6 * (np.maximum(d, 0) / 200) ** 1.5; return a * noise(x + .55 * z, 62, 301) + .35 * a * noise(x - .4 * z, 21, 302), a * (.35 + noise(x + .8 * z, 74, 303)) + .4 * a * noise(x + .3 * z, 26, 304)
def veil(R_):
    """Hang the lines. Every one gets a length, an age along its way, a cut and a light. The light comes from the lip and fades: half way down a fifth is left, there the dark body of the glass shows; the last quarter above the water shines again."""
    r = np.random.default_rng(12); step = .17; s = np.arange(.2, R_.s[-1], step); s = s + r.uniform(-.06, .06, len(s)); x, y, z = [np.interp(s, R_.s, v) for v in (R_.x, R_.y, R_.z)]; z = z - .08; fo = fold_of(x); q = np.array(FOLD)[:, :2]; q = 1 - np.abs(x - q.mean(1)[fo]) / ((q[:, 1] - q[:, 0]) / 2)[fo]; back = sm(y, -1.5, 3.0); k = (fo >= 0) & (r.random(len(s)) < mix(.45, .95, sm(q, 0, .22)) * (1 - .38 * back)); s, x, y, z = [v[k] for v in (s, x, y, z)]; m = len(s); fo = fold_of(x); fa, fb, gain, deep = np.array(FOLD).T[:, fo]      # fewer lines at the back of a loop, so the sky shows between the pleats
    c = (x - (fa + fb) / 2) / ((fb - fa) / 2); body = np.sqrt(np.clip(1 - np.abs(c) ** 2.6, 0, 1)); L = z - hem(x); front = np.clip(.5 - y / 8.6, 0, 1); wisp = np.clip(.5 + .45 * noise(s, 4.2, 21) + .45 * noise(s, 1.3, 22), 0, 1); life = .30 * front + .30 * body + .45 * wisp      # what lives long: the middle of a fold, the front of a loop, and here and there a strand of its own
    end = (.33 + .80 * r.random(m) ** (2.8 - 2.4 * np.clip(life, 0, 1))) * (.26 + .74 * body ** 1.2) * (.92 + .26 * noise(x, 7.5, 74)) * deep; far = (r.random(m) < .07) & (body > .75); end[far] = r.uniform(.78, 1.04, far.sum()); lead = r.uniform(.45, 4.2, m); st = r.uniform(.88, 1.12, m); n = np.maximum(np.floor((np.minimum(end * L, z - 2.5) - lead) / (9 * st)), 1).astype(int); put("falls", N_ + "clamp", place(np.c_[x, y, z], r.uniform(0, 360, m)))
    at = lambda i, d: (lambda u: np.c_[x[i] + u[0], y[i] + u[1], z[i] - d])(sway(x[i], z[i] - d, d)); a = np.arange(m); top, bot = np.c_[x, y, z - .26], at(a, lead); l = np.linalg.norm(top - bot, axis=1); Z = (top - bot) / l[:, None]; X = nrm(np.cross(EY, Z)); put("falls", N_ + "lead", frames(top, X, np.cross(Z, X), Z, np.stack([np.ones(m), np.ones(m), l], 1)))
    i = np.repeat(np.arange(m), n); j = np.arange(len(i)) - np.repeat(np.cumsum(n) - n, n); d = lead[i] + (j + .5) * 9 * st[i]; f = d / L[i]; u = (j + .5) / n[i]; v = .36 * u + .66 * f + r.normal(0, .045, len(i)) + r.normal(0, .11, m)[i]; age = np.digitize(v, [.46, .66, .84]); age = np.where((j == n[i] - 1) & (age < 2), 2, age)
    loop = (.86 + .42 * noise(x, 6.0, 78) + .15 * noise(x, 2.4, 72)).clip(.35, 1.5) * (.30 + .70 * body); B_ = 62 * fade(f) * mix(.34, 1, sm(z, 120, 262))[i] * (.022 + 1.10 * front[i] ** 2.5) * (gain * loop)[i] * np.exp(r.normal(0, .5, m))[i] * np.exp(.35 * noise(d + 40 * i, 25, 31)); B_ = np.where((r.random(m) < .22)[i], .10 * B_, B_)
    cool = .30 * front[i] + .45 * noise(x[i] * 1.0, 28, 40) + .75 * f + r.normal(0, .25, len(i)); g = np.where(cool > .62, 2, (r.random(m) < .5)[i].astype(int)); yaw = np.radians(r.uniform(0, 360, len(i))); one = np.ones(len(i)); top, bot = at(i, d - 4.5 * st[i]), at(i, d + 4.5 * st[i]); l = np.linalg.norm(top - bot, axis=1); Z = (top - bot) / l[:, None]; X = np.stack([np.cos(yaw), np.sin(yaw), 0 * yaw], 1); X = nrm(X - Z * (X * Z).sum(1)[:, None]); S3 = np.stack([one, one, l / 9], 1); M = frames(top, X, np.cross(Z, X), Z, S3)
    turn = (r.random(len(i)) < .5) & (age == 0); M[turn] = frames(bot, X, np.cross(-Z, X), -Z, S3)[turn]      # every other rope upside down: twice the variety
    B_ = np.maximum(B_, 1e-3) * np.where(age == 1, 1.8, 1) * np.exp(r.normal(0, .25, len(i))); lt = np.digitize(B_, [.55, 6.0, 19.0]); lt = np.where((front[i] > .55) & (age < 2), np.maximum(lt, 1), lt); Gm = np.clip(B_ / np.array([1, 2.6, 9.8, 62.0])[lt], .12, np.array([1, 2.4, 2.0, 1.15])[lt])
    p = (mix(.62, .22, sm(f, .30, .60)) + .55 * sm(f, .68, .90)) * np.clip(.35 + 1.0 * front[i], 0, 1) * np.clip(.55 + .45 * gain[i], .5, 1.15); ld = np.where(r.random(len(i)) < p, np.digitize(r.random(len(i)) * np.clip(.55 + .5 * gain[i], .6, 1.2), [.42, .80]) + 1, 0)
    for a in range(4):
        q = g if a < 2 else np.minimum(g, 1); l = lt if a < 2 else ld; mo = mood(Gm) if a < 2 else mood(np.clip(np.exp(r.normal(0, .35, len(i))), .4, 2.2) * mix(.35, 1.5, np.maximum(1 - sm(f, .05, .5), sm(f, .66, .94))))
        for c in range(3): e = (age == a) & (q == c); e.any() and put("falls", f"{N_}{'RNDS'[a]}{c}", M[e]); [put("falls", f"{N_}{'TUEF'[a]}{c // 2 * 2 if a < 2 else c}{(LV if a < 2 else 'def')[w - 1]}", M[e & (l == w)], mo[e & (l == w)]) for w in range(1, 4) if (e & (l == w)).any()]
    print(f"veil: {m} lines, {len(i)} pieces, {int((age == 0).sum() * 2 + (age == 1).sum() * 3)} rods, {int((age == 1).sum() * 3 + (age == 2).sum() * 5 + (age == 3).sum() * 2)} drops; rods by level {[int(((lt == w) & (age < 2)).sum()) for w in range(6)]}, lit drops {[int(((ld == w) & (age > 1)).sum()) for w in range(4)]}")
# ------------------------------------------------------------------ the crest, the cabins
def crest():
    """A stair over the top, between the limbs, whose edges are its parapets."""
    o, t, N = axis(B.s); sl = np.degrees(np.arctan2(np.abs(t[:, 2]), np.abs(t[:, 0]))); ok = B.s[sl < 33]; a, b = ok.min(), ok.max(); n = N_ + "tread"; box(n, "pale", [0, 0, -.03], [.165, 1.55, .03], bevel=.006); box(n, "bronze", [0, 0, -.115], [.012, 1.5, .055]); box(n, "bronze", [.150, 0, -.066], [.012, 1.55, .006]); s = np.arange(a, b, .315); o, t, N = axis(s); h = dims(s)[0]; fl = o + N * (h / 2 - .72)[:, None]; put("falls", n, place(fl, 0))
    n = N_ + "noselight"; box(n, "L27d", [0, 0, 0], [.006, .22, .008]); e = np.arange(0, len(s), 3); [put("falls", n, place(fl[e] + [0, y, -.075] + np.array([[.175, 0, 0]]) * np.where(t[e, 2:] < 0, 1, -1), 0)) for y in (-1.1, 1.1)]
    n = N_ + "crest"; q = np.linspace(a - 1, b + 1, 160); o, t, N = axis(q); h = dims(q)[0]
    for g in (-1, 1): p = o + N * (h / 2 - .72 - .30)[:, None] + g * EY * 1.45; tube(n, "bronze_dark", p, .09, 6, up=EY); p = o + N * (h / 2 - .72)[:, None] + UP * 1.1 + g * EY * 1.72; tube(n, "bronze", p, .032, 8, up=EY); tube(n, "steel", p - UP * .42, .010, 5, up=EY)
    s = np.arange(a, b, 1.8); o, t, N = axis(s); h = dims(s)[0]; f = o + N * (h / 2 - .72)[:, None]; put("falls", n); n = N_ + "crestpost"; box(n, "bronze", [0, 0, .5], [.025, .012, .60], bevel=.004); box(n, "bronze_dark", [0, -.02, 1.045], [.5, .012, .012]); quad(n, "L27e", [-.5, -.02, 1.03], [-.5, .0, 1.03], [.5, .0, 1.03], [.5, -.02, 1.03]); [put("falls", n, place(f + g * EY * 1.70, 0 if g > 0 else 180)) for g in (-1, 1)]
    r = np.random.default_rng(4); i = np.sort(r.choice(np.arange(8, len(fl) - 8), 34, replace=False)); slope = np.degrees(np.arcsin(np.abs(axis(a + .315 * i)[1][:, 2])))
    for j, q in enumerate(i): g = r.choice([-1, 1]); k = "rail" if j % 3 == 0 else "stand" if slope[j] > 8 or j % 3 == 1 else "walk"; PEOPLE.append((fl[q] + [0, dict(rail=1.37, stand=1.05, walk=.45)[k] * g, 0], dict(rail=0 if g < 0 else 180, stand=(0 if g < 0 else 180) + r.normal(0, 35), walk=90 * g)[k], k))
    return a, b
RD, ZF_ = 1.62, -1.0      # the cabins are glass drums: radius, height of the floor under the axle
def way(end, l):
    """The cabins' track: point on its top, direction uphill, outward normal, l metres from the left (end 0) or right (end 1) pin. Below the pin it runs on straight into the pit."""
    l = np.atleast_1d(np.asarray(l, float)); s = np.maximum(l, .5); s = s if end == 0 else B.L - s; o, t, N = axis(s); t = t if end == 0 else -t; return o + N * (dims(s)[0] / 2 + .10)[:, None] + t * np.minimum(l - .5, 0)[:, None], t, N
def dock(end): p, t, N = way(end, .5); return .5 + float((ZD - ZF_ - p[0, 2] - 2 * N[0, 2]) / t[0, 2])      # where a cabin's floor is level with the paving
def track_end(end): p, t, N = way(end, .5); return .5 - float((p[0, 2] - .75) / t[0, 2])
def cabins(a, b, S_):
    """Glass drums that climb the back of the bow. Each one turns in a bronze cradle, so its floor stays level on every slope. One waits at each foot, one is on its way on each side."""
    n = N_ + "track"
    for end, top in ((0, a - 1), (1, B.L - b - 1)):
        l = np.r_[track_end(end), dock(end), np.linspace(.5, top, 150)]; p, t, N = way(end, l); Y = np.broadcast_to(EY, p.shape); sweep(n, "bronze_dark", np.array([[-.22, -.50], [.22, -.50], [.22, 0], [-.22, 0]]), p, frames=(Y, N), caps=True); [tube(n, "steel", p + g * EY * .18 + N * .03, .035, 8, up=EY, caps=True) for g in (-1, 1)]; box(n, "bronze_dark", p[0] + [.12 * (1 if end == 0 else -1), 0, -.315], [.62, .45, .185], bevel=.02)
        [put("falls", N_ + "sleeper", frames(p_, t_, np.cross(N_n, t_), N_n)) for p_, t_, N_n in (way(end, np.arange(3, top, 2.95)),)]
    put("falls", n); k = S_[(S_ < a - 2) | (S_ > b + 2)]; o, t, N = axis(k); h, w, d = dims(k); f = o + N * (h / 2 - .42)[:, None]; [rod_between(N_ + "hanger", o + N * (.24 * h)[:, None] + g * EY * np.minimum(.9, .6 * d)[:, None], f + g * EY * .12) for g in (-1, 1)]; n = N_ + "sleeper"; box(n, "bronze", [0, 0, -.32], [.07, .30, .30], bevel=.015); box(n, "bronze", [0, 0, -.02], [.09, .30, .025], bevel=.008)
    for g in (-1, 1): box(n, "bronze", [0, g * .56, -.03], [.022, .28, .014], bevel=.004); box(n, "bronze", [0, g * .84, .01], [.055, .030, .075], bevel=.008); q = [[g * .042, g * .8745, -.045], [-g * .042, g * .8745, -.045], [-g * .042, g * .8745, .065], [g * .042, g * .8745, .065]]; quad(n, "L27e", *q[::-1])      # a little lamp on either side of every sleeper: one storey from lamp to lamp, a ruler for the eye all the way up the bow
    # the drum, its axle along Y, origin on the axle
    n = N_ + "cabin"; W = 1.22; a0 = np.degrees(np.arcsin(-ZF_ / RD)); c = lambda r, a: np.stack([r * np.cos(np.radians(a)), 0 * np.asarray(a, float), r * np.sin(np.radians(a))], -1); seg = np.linspace(-a0, 180 + a0, 9)
    for g in (-1, 1): q = np.arange(56) * 360 / 56; sweep(n, "bronze", np.array([[-.045, -.045], [.045, -.045], [.045, .045], [-.045, .045]]), c(RD + .01, q) + g * W * EY, up=EY, closed_path=True, crease=20); tube(n, "brass", c(RD - .06, np.linspace(-a0, 180 + a0, 40)) + g * (W - .02) * EY, .012, 5, up=EY)
    for u, v in zip(seg[:-1], seg[1:]): q = np.linspace(u + .7, v - .7, 7); P = np.stack([c(RD, q) + g * (W - .05) * EY for g in (-1, 1)], 1); grid(n, "f_clear", P, N=np.repeat(c(1, q)[:, None], 2, 1))
    for u in seg: X_ = R([0, -1, 0], u); box(n, "bronze", [RD, 0, 0], [.035, W - .04, .022], X_, bevel=.006)
    q = np.linspace(180 + a0, 360 - a0, 15); P = np.stack([c(RD + .02, q) + g * (W - .04) * EY for g in (-1, 1)], 1); grid(n, "bronze_dark", P, N=np.repeat(c(1, q)[:, None], 2, 1)); lo = Polygon([(RD * np.cos(np.radians(v)), RD * np.sin(np.radians(v))) for v in q]); XZ = (np.array([[1., 0, 0], [0, 0, -1], [0, 1, 0]]), np.zeros(3)); [plate(n, "bronze_dark", lo, g * (W - .06) - .02, g * (W - .06) + .02, .005, xf=XZ) for g in (-1, 1)]; hw = RD * np.cos(np.radians(a0)) - .03
    for i in range(9): box(n, "cedar", [0, (i - 4) * 2 * (W - .06) / 9, ZF_ + .012], [hw, (W - .06) / 9 - .003, .012], C=(1 - .05 * (i % 3), 1 - .06 * (i % 3), 1))
    up = Polygon([(( RD - .05) * np.cos(np.radians(v)), (RD - .05) * np.sin(np.radians(v))) for v in np.linspace(-a0 + 1.5, 180 + a0 - 1.5, 60)]); door = sbox(-.50, ZF_ - .1, .50, ZF_ + 2.13)      # the round ends: glass with a door in the middle
    for g in (-1, 1):
        for e in kit._parts(up.difference(door)): v, t = kit._tri(e); add(n, "f_clear", np.c_[v[:, 0], np.full(len(v), g * W), v[:, 1]], np.tile([0, float(g), 0], (len(v), 1)), v, t)
        for x in (-.52, .52): box(n, "bronze", [x, g * W, ZF_ + 1.05], [.022, .035, 1.07], bevel=.005)
        box(n, "bronze", [0, g * W, ZF_ + 2.13], [.54, .035, .022], bevel=.005); [quad(n, "f_clear", *[[x_, g * (W - .012 * (1 + k)), z_] for x_, z_ in ((x0, ZF_ + .03), (x0 + .49, ZF_ + .03), (x0 + .49, ZF_ + 2.10), (x0, ZF_ + 2.10))]) for k, x0 in enumerate((-.495, .005))]; [tube(n, "steel", [[x, g * (W + .035), ZF_ + .85], [x, g * (W + .035), ZF_ + 1.25]], .011, 8, caps=True) for x in (-.05, .05)]
    for x in (-1, 1): box(n, "cedar", [x * 1.02, 0, ZF_ + .44], [.20, .95, .022], bevel=.008); [box(n, "bronze", [x * 1.02, y, ZF_ + .22], [.16, .015, .20], bevel=.004) for y in (-.75, .75)]; tube(n, "brass", [[x * 1.30, -W + .08, ZF_ + 1.0], [x * 1.30, W - .08, ZF_ + 1.0]], .016, 8, caps=True)
    box(n, "bronze_dark", [0, 0, RD - .085], [.13, W - .10, .035], bevel=.008); [quad(n, "L30f", [-.05, y - .26, RD - .124], [-.05, y + .26, RD - .124], [.05, y + .26, RD - .124], [.05, y - .26, RD - .124]) for y in (-.7, 0, .7)]; box(n, "L27d", [0, 0, ZF_ - .10], [.9, W + .004, .008])
    # its cradle: X uphill, Z away from the bow, origin on the axle too
    n = N_ + "cradle"; q = np.linspace(-198, 18, 40)
    for y in (-.66, .66): sweep(n, "bronze", np.array([[-.05, -.04], [.05, -.04], [.05, .04], [-.05, .04]]), c(RD + .19, q) + y * EY, up=EY, crease=20, caps=True); [lathe(n, "steel", [(.02, -.045), (.062, -.045), (.066, -.035), (.066, .035), (.062, .045), (.02, .045)], 14, xf=chain(T(*(c(RD + .10, w) + y * EY)), R("x", 90))) for w in (-190, -150, -115, -65, -30, 10)]
    box(n, "bronze_dark", [0, 0, -1.72], [1.05, .36, .13], bevel=.03); box(n, "bronze_dark", [0, 0, -1.80], [.30, .74, .08], bevel=.02); [lathe(n, "steel", [(.03, -.04), (.10, -.04), (.105, -.03), (.105, .03), (.10, .04), (.03, .04)], 18, xf=chain(T(x, y, -1.83), R("x", 90))) for x in (-.82, -.55, .55, .82) for y in (-.18, .18)]; box(n, "Lred_d", [-1.056, 0, -1.70], [.004, .10, .012]); box(n, "L40e", [1.056, 0, -1.70], [.004, .10, .012])
    for end in (0, 1):
        for l in (dock(end), B.L * (.205, .245)[end]): p, t, N = way(end, l); c_ = p + 2 * N; put("falls", N_ + "cabin", place(c_)); put("falls", N_ + "cradle", frames(c_, t, np.cross(N, t), N)); f = c_[0] + [0, 0, ZF_ + .03]; [PEOPLE.append((f + [x, y, 0], w, k)) for x, y, w, k in (((-.55, .1, -75, "stand"), (.45, -.55, 20, "stand")) if l > 9 else ((.35, .35, -100, "stand"),))]

# ------------------------------------------------------------------ the water
BC = np.array([58., -10.]); RB = 33.0; ZW = 1.0; DROP = [(43.0, -5.0), (74.0, -5.0)]; SPIR = [(40.0, 26.5, 5.9, 3.1, 1.45, 200, 1), (31.0, 19.5, 4.6, 2.4, 1.35, 340, -1)]      # the two falls: place; height and radius at the start and the end of the spiral, turns, where it starts, sense
JET, RAIN, V0 = 11.6, 5.0, 2.2; speed = lambda d: np.sqrt(V0 ** 2 + 19.62 * np.maximum(d, 0))
def streaks(n, mat, c, r, l, k=5, seed=0):
    """Drops as the eye sees them: each one drawn out by its own speed into a spindle, blunt below, fine above. c: middles, r: half thickness, l: length."""
    m = len(c); g = np.random.default_rng(seed); t = np.array([-.42, -.33, .10, .58]); q = np.array([0, 1., .72, 0]); nz = np.array([-.55, -.12, .02, .05]); a = np.arange(k) / k * TAU + g.uniform(0, TAU, m)[:, None]; e = np.stack([np.cos(a), np.sin(a)], -1); lean = g.normal(0, .012, (m, 2))
    P = np.empty((m, 4, k, 3)); P[..., :2] = c[:, None, None, :2] + e[:, None] * (r[:, None] * q)[..., None, None] + (lean[:, None] * (l[:, None] * t)[..., None])[:, :, None]; P[..., 2] = c[:, None, None, 2] + (l[:, None] * t)[..., None]; N = np.empty_like(P); N[..., :2] = e[:, None]; N[..., 2] = nz[:, None]; j = np.arange(k); T_ = np.concatenate([np.stack([a_ * k + j, a_ * k + (j + 1) % k, (a_ + 1) * k + (j + 1) % k], 1) for a_ in (1, 2)] + [np.stack([a_ * k + j, (a_ + 1) * k + (j + 1) % k, (a_ + 1) * k + j], 1) for a_ in (0, 1)])
    add(n, mat, P.reshape(-1, 3), nrm(N).reshape(-1, 3), np.zeros((m * 4 * k, 2)), (T_[None] + (np.arange(m) * 4 * k)[:, None, None]).reshape(-1, 3))
def spray(n, c, q, l, r, seed):
    """The streaks of one piece. Most are clear water, which shows the lamps behind it as single glints; some are full of air and glow; a few are froth."""
    f = r.random(len(c)); [e.any() and streaks(n, m, c[e], w * q[e], l[e], k, seed + i) for i, (m, w, e, k) in enumerate((("falls_froth", .9, f < .08, 4), ("falls_foam", 1.0, (f >= .08) & (f < .28), 4), ("falls_water", 1.15, f >= .28, 6)))]
def beads(n, mat, c, r, stretch):      # small drops of eight faces, shaded round
    o = np.array([[1, 0, 0], [0, 1, 0], [-1, 0, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1.]]); T_ = np.array([[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4], [1, 0, 5], [2, 1, 5], [3, 2, 5], [0, 3, 5]]); m = len(c); s = np.stack([r, r, r * stretch], 1); add(n, mat, (c[:, None] + o * s[:, None]).reshape(-1, 3), np.tile(o, (m, 1)), np.zeros((6 * m, 2)), (T_[None] + (np.arange(m) * 6)[:, None, None]).reshape(-1, 3))
def pearls(n, mat, c, r, stretch, seed=0):
    """Clear drops of twenty faces, shaded round, longer than wide by stretch along the way they fall (or along v)."""
    p = (1 + 5 ** .5) / 2; V = nrm(np.array([[-1, p, 0], [1, p, 0], [-1, -p, 0], [1, -p, 0], [0, -1, p], [0, 1, p], [0, -1, -p], [0, 1, -p], [p, 0, -1], [p, 0, 1], [-p, 0, -1], [-p, 0, 1]], float)); T_ = np.array([[0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11], [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8], [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9], [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1]])
    m = len(c); s = np.asarray(stretch, float); v = s if s.ndim == 2 else np.stack([0 * r, 0 * r, 0 * r + 1], 1); k = np.linalg.norm(v, axis=1) if s.ndim == 2 else np.broadcast_to(s, (m,)); d = nrm(v); u = V @ d.T; P = c[:, None] + r[:, None, None] * (V[None] + (u.T * (k - 1)[:, None])[..., None] * d[:, None]); N = nrm(V[None] + (u.T * (1 / k - 1)[:, None])[..., None] * d[:, None]); add(n, mat, P.reshape(-1, 3), N.reshape(-1, 3), np.zeros((12 * m, 2)), (T_[None] + (np.arange(m) * 12)[:, None, None]).reshape(-1, 3))
def core(n, mat, way, d0, d1, thick, seed, gap=(.09, .26), hair=.06, big_=.30, long=(.018, .042)):
    """The light a rope of water carries inside, as in Colladon's jet: a hair of light along the way(d) of the rope that swells wherever a bubble rides in it. One connected piece, so one lamp."""
    g = np.random.default_rng(seed); z = [d0 + .04]
    while z[-1] < d1 - .12: z.append(z[-1] + g.uniform(*gap))
    z = np.array(z[1:-1]); m = len(z); h = g.uniform(*long, m); d = np.r_[d0, np.stack([z - h, z - .4 * h, z + .4 * h, z + h], 1).ravel(), d1]; big = np.r_[0, np.stack([0 * z, 0 * z + 1, 0 * z + 1, 0 * z], 1).ravel(), 0] * np.interp(d, z, g.lognormal(-.15, .35, m)).clip(.4, 1.5); w = thick(d) * (hair + big_ * big); c = np.c_[way(d), -d]; b = np.arange(3) / 3 * TAU; e = np.stack([np.cos(b), np.sin(b), 0 * b], 1); P = c[:, None] + w[:, None, None] * e; P = np.concatenate([np.broadcast_to(c[0] + [0, 0, .002], (1, 3, 3)), P, np.broadcast_to(c[-1] - [0, 0, .002], (1, 3, 3))]); grid(n, mat, P, N=np.broadcast_to(e, P.shape), wv=True)
def water():
    """Water that falls. A nozzle lets go a bundle of clear ropes as thick as a finger; they get thinner as they get faster, turn, sway, neck and tear after 9 to 11 m. From there on they are strings of drops, some still drawn out by the tearing, 6 to 14 mm thick.
    jet0…2: the first 11.6 m. rain<age><variant>: 5 m of drops each, older ones finer and further apart. splash0…2: where it lands. All hang down from their origin (the splash stands on the water)."""
    for v in range(3):
        n = f"{N_}jet{v}"; r = np.random.default_rng(50 + v); S = (5, 4, 6)[v]; C_, R_, L_ = [], [], []
        for j in range(S):
            a0 = (j + r.uniform(-.2, .2)) / S * TAU; tear = r.uniform(8.8, 11.2); lam = lambda d: .10 + .020 * speed(d); fine = np.arange(0, JET + .5, .01); ph = np.cumsum(.01 / lam(fine)); way_ = lambda d: np.stack([.050 * f_(a0) * (1 - .45 * sm(d, 0, 1.2)) + .085 * (d / 5) ** 1.25 * (noise(d, 2.3, 400 + 40 * v + 2 * j + i) + .22 * noise(d, .62, 700 + 40 * v + 2 * j + i)) + .06 * (d / 5) * noise(d, 4.1, 900 + 2 * v + i) for i, f_ in enumerate((np.cos, np.sin))], -1)
            r0 = r.uniform(.0135, .0205); d = np.r_[np.arange(0, 4.4, .17), np.arange(4.4, tear, .068)]; q = r0 * np.sqrt(V0 / speed(d)) * np.sqrt(np.clip(1 + np.minimum(.94, .012 * np.exp(4.5 * d / tear)) * np.cos(TAU * np.interp(d, fine, ph)), .04, 3)); w = way_(d); a = np.arange(6) / 6 * TAU; tw = TAU * d / r.uniform(1.3, 2.2) + r.uniform(0, 6); flat = .34 * np.exp(-d / 6); q = q[:, None] * (1 + flat[:, None] * np.cos(2 * (a - tw[:, None]))); P = np.stack([w[:, None, 0] + q * np.cos(a), w[:, None, 1] + q * np.sin(a), np.broadcast_to(-d[:, None], (len(d), 6))], -1); end = lambda i, dz: np.broadcast_to(np.r_[w[i], -d[i] + dz], (1, 6, 3)); grid(n, "falls_water", np.concatenate([end(0, .0), P, end(-1, -.03)]), wv=True); thick = lambda d: r0 * np.sqrt(V0 / speed(d)); [core(n, f"L50_rope{k_}", way_, a_, b_, thick, 6000 + 100 * v + 10 * j + k_) for k_, (a_, b_) in enumerate(((.06, 4.9), (4.95, tear * .86)))]
            k = int((JET + .3 - tear) / .13); z = tear + .06 + (np.arange(k) + r.uniform(0, .8, k)) * .13; C_.append(np.c_[way_(z) + r.normal(0, .008, (k, 2)), -z]); R_.append(r.uniform(.0035, .0062, k)); L_.append(r.uniform(.05, .20, k))
        c, q, l = map(np.concatenate, (C_, R_, L_)); spray(n, c, q, l, r, 3 * v); k = 46; z = 4 + (JET - 4) * r.random(k) ** .6; a = r.uniform(0, TAU, k); b = (.05 + .018 * z) * np.sqrt(r.random(k)); pearls(n, "falls_water", np.c_[b * np.cos(a), b * np.sin(a), -z], r.uniform(.0018, .0036, k), r.uniform(1, 2, k))
    for age, (wide, gap_, specks, q0, q1, long_) in enumerate(((.085, .062, 26, .0040, .0074, .42), (.120, .074, 40, .0036, .0068, .34), (.170, .090, 60, .0030, .0060, .26))):
        for v in range(3):
            n = f"{N_}rain{age}{v}"; r = np.random.default_rng(100 + 10 * age + v); C_ = []
            for q in range(3):      # the ropes of the bundle are still there, as strings of drops, and the pump's pulse as thicker and thinner places. A few of the drops have kept their light
                m = int(RAIN / gap_); z = (np.arange(m) + r.uniform(-.38, .38, m) + .5) * gap_; z = z + .10 * np.sin(z * TAU / RAIN * r.integers(4, 8) + r.uniform(0, 6)); a0, b0 = r.uniform(0, TAU), wide * r.uniform(.25, 1) ** .5; way_ = lambda z_: np.stack([b0 * f_(a0) + .42 * wide * noise(z_, 2.3, 1500 + 100 * age + 20 * v + 2 * q + i) + .10 * wide * noise(z_, .5, 1700 + 100 * age + 20 * v + 2 * q + i) for i, f_ in enumerate((np.cos, np.sin))], -1); C_.append(np.c_[way_(z) + r.normal(0, .0035 + .004 * age, (m, 2)), -z]); core(n, "L50_drop", way_, .02, RAIN - .02, lambda d: 0 * d + (.0062, .0056, .0050)[age], 6600 + 100 * age + 10 * v + q, ((.20, .65), (.30, .95), (.45, 1.4))[age], .015, .50, ((.015, .055), (.020, .085), (.030, .120))[age])
            c = np.concatenate(C_); m = len(c); q = r.uniform(q0, q1, m); f = r.random(m); long = f < long_; spray(n, c[long], q[long] * .8, r.uniform(.05, .20, long.sum()), r, 50 + 10 * age + 3 * v); e = ~long; pearls(n, "falls_water", c[e], q[e], r.uniform(1.0, 1.9, e.sum()))
            z = r.uniform(0, RAIN, specks); a = r.uniform(0, TAU, specks); b = wide * 1.9 * r.random(specks) ** .7; beads(n, "falls_foam", np.c_[b * np.cos(a), b * np.sin(a), -z], r.uniform(.0014, .0032, specks), r.uniform(1.5, 5, specks))
    for v in range(3):
        n = f"{N_}splash{v}"; r = np.random.default_rng(140 + v); m = 150; a = r.uniform(0, TAU, m); el = np.radians(r.uniform(42, 84, m)); u = r.uniform(.8, 2.9, m) * r.random(m) ** .4; t = r.uniform(.02, .50, m); b = .20 * np.sqrt(r.random(m)); h = u * np.cos(el); z = u * np.sin(el) * t - 4.9 * t * t; k = z > .008
        c = np.stack([(b + h * t) * np.cos(a), (b + h * t) * np.sin(a), z], 1)[k]; V = np.stack([h * np.cos(a), h * np.sin(a), u * np.sin(el) - 9.81 * t], 1)[k]; q = (r.uniform(.0015, .0040, m) * (1 - .3 * t))[k]; pearls(n, "falls_water", c, q, nrm(V) * (1 + .35 * np.linalg.norm(V, axis=1, keepdims=True)).clip(1, 2))      # drops thrown up: every one lies on the curve it flies
        m = 90; a = r.uniform(0, TAU, m); b = .42 * r.random(m) ** .7; z = .015 + .40 * r.random(m) ** 2.2; beads(n, "falls_foam", np.c_[b * np.cos(a), b * np.sin(a), z], r.uniform(.0007, .0014, m), np.ones(m))      # a breath of mist
def spiral(i):
    """The bronze pipe of fall i, a spiral that comes down and closes like a shell; and the places of its nozzles, in eleven bundles with a metre of clear air between them."""
    (x, y), (z0, z1, r0, r1, turns, a0, sense) = DROP[i], SPIR[i]; u = np.linspace(0, 1, 400); a = np.radians(a0) + sense * TAU * turns * u; q = mix(r0, r1, u ** .85); P = np.stack([x + q * np.cos(a), y + q * np.sin(a), mix(z0, z1, u ** 1.25)], 1); l = np.r_[0, np.linalg.norm(np.diff(P, axis=0), axis=1).cumsum()]; r = np.random.default_rng(31 + i); k = (11, 9)[i]; e = np.linspace(.2, l[-1] - .2, k + 1); s = []
    for p, q in zip(e[:-1], e[1:]): p, q = p + r.uniform(.40, .75), q - r.uniform(.40, .75); m = max(int(round((q - p) / .255)), 2); s.append(np.linspace(p, q, m) + r.uniform(-.05, .05, m))
    s = np.concatenate(s); Q = np.stack([np.interp(s, l, P[:, k]) for k in range(3)], 1); v = Q[:, :2] - [x, y]; dry = (i == 0) & (v @ WAY < 0) & (np.abs(v[:, 0] * WAY[1] - v[:, 1] * WAY[0]) < 1.0); return P, Q[~dry], l
def riser():
    """In the middle of each fall the water goes up before it comes down: a column of clear glass as thick as a thigh, in lengths of 2.4 m, with the same screw of air bubbles in it as the rods of the veil, forty times as big. It is the lamp of the fall: every rope and every drop round it shows it once more, upside down. Origin at its lower end; a bronze collar covers each joint."""
    n = N_ + "riser"; glassrod(n, "g_clear", .065, 2.335, .150, 36, None, 2); lathe(n, "falls_cast", [(0, -.050), (.15, -.050), (.168, -.105), (.180, -.105), (.186, -.095), (.186, .095), (.180, .105), (.168, .105), (.150, .050), (0, .050)], 36); [lathe(n, "brass", [(.186, z - .008), (.191, z - .004), (.191, z + .004), (.186, z + .008)], 36) for z in (-.055, .055)]
    [airtwist(n, "L50_riser", .12, 2.28, q, p, k * TAU / m + o, b, 8100 + 10 * j + k, True) for j, (q, p, m, o, b) in enumerate(((.095, 1.15, 5, 0, 1.9), (.042, .80, 2, .5, 1.5))) for k in range(m)]
def spouts(R_):
    r = np.random.default_rng(9); n = N_ + "nozzle"; lathe(n, "brass", [(.040, -.10), (.040, -.24), (.062, -.27), (.070, -.31)][::-1], 14); lathe(n, "bronze", [(0, -.315), (.070, -.315)], 14); [lathe(n, "brass", [(.013, -.316), (.017, -.316), (.017, -.335), (.012, -.335)][::-1], 8, xf=T(.045 * np.cos(a), .045 * np.sin(a), 0)) for a in np.arange(6) * TAU / 6]      # a rose with six mouths
    water(); riser(); n = N_ + "hub"; lathe(n, "bronze", [(.160, -.07), (.215, -.07), (.225, -.06), (.225, .06), (.215, .07), (.160, .07), (.160, -.07)], 28); box(n, "bronze", [.26, 0, 0], [.05, .045, .045], bevel=.008); n = N_ + "spoke"; lathe(n, "steel", [(.024, 0), (.024, 1)], 8); n = N_ + "stay"; lathe(n, "steel", [(.015, 0), (.015, 1)], 6)
    n = N_ + "gather"; tube(n, "bronze", circle(.36, 32), .05, 8, closed=True); [box(n, "falls_cast", [.36, 0, 0], [.09, .03, .085], R("z", a), bevel=.012) for a in np.arange(4) * 90 + 45]; [tube(n, "steel", [[.33 * np.cos(a), .33 * np.sin(a), .05], [.05 * np.cos(a), .05 * np.sin(a), 1.10]], .014, 6, up=[-np.sin(a), np.cos(a), 0]) for a in np.arange(4) * TAU / 4]; lathe(n, "bronze", [(0, 1.0), (.07, 1.0), (.09, 1.05), (.09, 1.25), (.04, 1.45), (.026, 1.60), (0, 1.60)], 16)
    for i, (x, y) in enumerate(DROP):
        P, Q, l = spiral(i); c = np.array([x, y]); n = f"{N_}pipe{i}"; zt = float(P[:, 2].max()); tube(n, "bronze", P[::5], .12, 12, caps=True); tube(n, "steel", P[::4] + [0, 0, .19], .030, 6, caps=True)
        # the nozzles sit in a bronze trough; on either side of them a line of light that looks straight down along the water, 20 cm up inside, so nobody on the decks sees it
        tg = nrm(np.gradient(P, axis=0)); sd = nrm(np.cross(tg, UP)); un = np.cross(sd, tg); sweep(n, "bronze", np.array([(-.17, -.385), (-.157, -.385), (-.157, -.165), (.157, -.165), (.157, -.385), (.17, -.385), (.17, -.055), (-.17, -.055)]), P[::4], frames=(sd[::4], un[::4]), caps=False)
        [tube(n, "brass", P[::4] + sd[::4] * g * .172 + un[::4] * b_, .013, 4) for g in (-1, 1) for b_ in (-.374, -.066)]      # brass beads on the four edges of the trough
        for e, g in ((0, -1), (-1, 1)): c4 = [P[e] + sd[e] * a_ + un[e] * b_ + tg[e] * .004 * g for a_, b_ in ((-.17, -.385), (.17, -.385), (.17, -.055), (-.17, -.055))]; quad(n, "bronze", *(c4 if np.cross(c4[1] - c4[0], c4[3] - c4[0]) @ tg[e] * g > 0 else c4[::-1]))
        ml = int(l[-1] / 1.2); el = np.linspace(.03, l[-1] - .03, ml + 1); at = lambda A_, q_: np.stack([np.interp(q_, l, A_[:, k_]) for k_ in range(3)], 1)
        for u0, u1 in zip(el[:-1], el[1:]):
            q_ = np.linspace(u0 + .02, u1 - .02, 4); p_, s_, n_ = at(P, q_), at(sd, q_), at(un, q_)
            for g in (-1, 1): grid(n, "L50_line", np.stack([p_ + s_ * g * .088 - n_ * .170, p_ + s_ * g * .142 - n_ * .170], 1), N=np.repeat(-n_[:, None], 2, 1))
        # the column of glass, the spokes that keep pipe and column apart, and at the top the bronze bend through which the water reaches the pipe
        ks = np.arange(8, 400, 28); base = ZW + .50; m = int(round((zt + .9 - base) / 2.4)); st = (zt + .9 - base) / m; put("falls", N_ + "riser", place(np.c_[np.full(m, x), np.full(m, y), base + st * np.arange(m)], 77.0 * np.arange(m), np.tile([1, 1, st / 2.4], (m, 1))), mood(1.5 * (.30) ** np.linspace(0, 1, m))); top = base + st * m; lathe(n, "falls_cast", [(.168, -.105), (.186, -.095), (.186, .10), (.17, .16), (.12, .20), (.11, .30), (.05, .34), (.02, .36), (0, .36)], 32, xf=T(x, y, top))
        a, d = np.r_[x, y, top + .20], P[0] - np.r_[x, y, top]; u = np.linspace(0, 1, 15)[:, None]; out = np.r_[nrm(d[:2]), 0]; b0, b1, b2, b3 = a, a + out * 1.2 + UP * .75, P[0] - tg[0] * 1.6 + UP * .5, P[0]; tube(n, "bronze", b0 * (1 - u) ** 3 + 3 * b1 * u * (1 - u) ** 2 + 3 * b2 * u * u * (1 - u) + b3 * u ** 3, .085, 14, caps=True)
        for k in ks: p = P[k]; e = nrm(np.r_[p[:2] - c, 0]); h = np.r_[c, p[2] + .55]; put("falls", N_ + "hub", frames(h, e, np.cross(UP, e), UP)); rod_between(N_ + "spoke", (h + e * .28)[None], (p + UP * .17 - e * .02)[None]); lathe(n, "bronze", [(.15, -.06), (.18, -.05), (.18, .05), (.15, .06)], 14, xf=chain(T(*p), (np.stack([nrm(np.cross(P[k + 1] - P[k], UP)), nrm(np.cross(np.cross(P[k + 1] - P[k], UP), P[k + 1] - P[k])), nrm(P[k + 1] - P[k])], 1), np.zeros(3))))
        # what holds it: four stays rise from the pipe to a ring, one cable goes on to the belly. Glass drops are strung along the stays, fewer and fewer towards the ring
        G_ = np.r_[c, zt + 27.5]; f = P[ks[[0, 2, 5, 7]]] + UP * .16; b = nrm(np.c_[f[:, :2] - c, np.zeros(4)]); g_ = G_ + b * .36; put("falls", N_ + "gather", place(G_, float(np.degrees(np.arctan2(b[0, 1], b[0, 0]))) - 45)); rod_between(N_ + "stay", f, g_); zr = float(np.interp(x, R_.sx, R_.sz)) - .08; rod_between(N_ + "spoke", (G_ + UP * 1.5)[None], np.r_[c, zr - .3][None]); put("falls", N_ + "clamp", place(np.r_[c, zr])); rod_between(N_ + "stay", np.r_[c, top + .3][None], (G_ + UP * 1.0)[None])
        o, t, N = axis(np.interp([x], R_.sx, R_.ss)); cc = o - N * (dims(np.interp([x], R_.sx, R_.ss))[0] / 2 + .75)[:, None]; sg = 1. if y >= 0 else -1.; put("falls", N_ + "rib", frames(cc, np.cross(sg * EY, N), sg * EY, N, np.array([[2.0, abs(y), 1]])))
        for q, (p0, p1) in enumerate(zip(f, g_)):
            ll = np.linalg.norm(p1 - p0); Z = (p1 - p0) / ll; X = nrm(np.cross(EY, Z)); Y = np.cross(Z, X); side = nrm(np.cross(Z, UP)) * .11; k = int(ll // 9)
            for j in range(k):
                if (q + 2 * j) % 4 >= 4 - j: continue      # all four at the pipe, three above, two at the ring
                a_ = "DDS"[min(j, 2)]; M = frames(p0 + Z * (9 * (j + 1) + .25) + side, X, Y, Z); put("falls", f"{N_}{a_}{q % 2}", M); lv = (2, 1, 0)[j] if q % 2 else (1, 1, 1)[j]; lv and put("falls", f"{N_}{dict(D='E', S='F')[a_]}{q % 2}{'de'[lv - 1]}", M)
        put("falls", n); m = len(Q); put("falls", N_ + "nozzle", place(Q, r.uniform(0, 360, m))); top = Q[:, 2] - .325; v = r.integers(0, 3, m); sc = r.uniform(.86, 1.06, m); one = np.ones(m); yaw = lambda: r.uniform(0, 360, m)
        for j in range(3): e = v == j; put("falls", f"{N_}jet{j}", place(np.c_[Q[:, :2], top][e], yaw()[e], np.stack([one, one, sc], 1)[e]), mood(np.clip(.55 * np.exp(r.normal(-.1, .5, m)), .15, 1.6))[e])
        z = top - (JET - .15) * sc; left = z - ZW; k = np.maximum(np.round(left / RAIN), 1).astype(int)      # what is left is filled with lengths of rain of unequal height, so no two columns break at the same place
        for j in range(k.max()):
            e = j < k; last = j == k - 1; h = np.where(last, z - ZW + .02, (z - ZW) / np.maximum(k - j, 1) * r.uniform(.84, 1.16, m)); age = np.minimum(np.round(2.2 * (j + r.uniform(-.3, .5, m)) / np.maximum(k - 1, 2)), 2).clip(0).astype(int); w = r.integers(0, 3, m); wide = r.uniform(.85, 1.2, m); gl = (1.1 * np.exp(-3.0 * (top - z) / 24) + .45 * np.exp(-(z - ZW) / 3.5)) * np.exp(r.normal(0, .45, m)); [put("falls", f"{N_}rain{a}{(b + t_) % 3}", place(np.c_[Q[:, :2], z], yaw(), np.stack([wide, wide, np.maximum(h, .1) / RAIN], 1))[e & (age == a) & (w == b)], mood(np.clip(gl * (.75 + .5 * t_), .05, 3.9))[e & (age == a) & (w == b)]) for a in range(3) for b in range(3) for t_ in (0, 1) if (e & (age == a) & (w == b)).any()]; z = z - h
        w = r.integers(0, 3, m); S_ = place(np.c_[Q[:, :2], np.full(m, ZW + .01)], yaw(), r.uniform(.8, 1.35, m)); [put("falls", f"{N_}splash{b}", S_[w == b]) for b in range(3)]
def surface():
    """The skin of the pool, one closed net of triangles: short choppy waves among the falling water, a small dent with its rings wherever a string of drops strikes, long rings that run out to the rim, 0.45 m from crest to crest at first and 1.3 m later, and the rings that come back from it."""
    from scipy.spatial import Delaunay, cKDTree
    C_ = np.array(DROP) - BC; mid = C_[:, 0].mean(); step = lambda d: np.clip(.185 + .0165 * (d - 3), .185, .44); pts = []
    for i, c in enumerate(C_):
        d = .10
        while d < 48:
            s = float(step(d)); m = max(int(TAU * d / (s * (1.05 + .35 * sm(d, 7, 14)))), 6); a = (np.arange(m) + .5 * (len(pts) % 2)) / m * TAU; p = c + d * np.stack([np.cos(a), np.sin(a)], 1); p = p[(np.hypot(*p.T) < RB - .10) & ((p[:, 0] < mid - .06) if i == 0 else (p[:, 0] > mid + .06))]; pts.append(p); d += s
    r = np.random.default_rng(23); hit = np.concatenate([spiral(i)[1][:, :2] - BC for i in (0, 1)]); hit = np.repeat(hit, 3, 0) + r.normal(0, .15, (3 * len(hit), 2)); ring = []; keep = []; tr = []
    for q in hit:      # dents that would run into each other are left out
        if all(np.hypot(*(q - k)) > .24 for k in keep): keep.append(q); tr.append(r.uniform(.060, .115))
    hit, lam_ = np.array(keep), np.array(tr); fine = [(0., 1), (.22, 6), (.42, 8), (.66, 9), (.95, 10), (1.3, 10)]; P = np.concatenate(pts); P = P[cKDTree(hit).query(P)[0] > .155]; P = np.concatenate([P] + [hit + (f * lam_)[:, None] * np.stack([np.cos(a), np.sin(a)]) for f, m in fine for a in np.arange(m) / m * TAU + f * 3])
    a = np.arange(480) / 480 * TAU; P = np.concatenate([P[np.hypot(*P.T) < RB - .08], (RB + .01) * np.stack([np.cos(a), np.sin(a)], 1)]); H = np.zeros(len(P)); G = np.zeros((len(P), 2)); lam = lambda d: .45 + .85 * sm(d, 3, 22); dd = np.arange(0, 120, .02); ph = np.cumsum(.02 / lam(dd)) * TAU; ang = np.arange(360) / 360 * TAU; rim = RB * np.stack([np.cos(ang), np.sin(ang)], 1)
    def wave(l, u, slope, seed, k0):      # l: way run so far, u: which way it runs, slope: how steep
        f = np.interp(l, dd, ph) + k0; s = slope * (.72 + .38 * noise(f / TAU, 1.7, seed)); G[:] += (s * np.cos(f))[:, None] * u; H[:] += s * lam(l) / TAU * np.sin(f)
    for i, c in enumerate(C_):
        v = P - c; l = np.hypot(*v.T) + 1e-6; rf = SPIR[i][2]; wave(l, v / l[:, None], .205 * sm(l, .4 * rf, 1.1 * rf) * np.sqrt(5 / np.maximum(l, 5)) * np.exp(-np.maximum(l - 6, 0) / 26), 61 + i, i * 2.0)
        best = np.full(len(P), 1e9); Qr = np.zeros_like(P)
        for q in rim: w = np.hypot(*(q - c)) + np.hypot(P[:, 0] - q[0], P[:, 1] - q[1]); e = w < best; best[e] = w[e]; Qr[e] = q
        v = P - Qr; b = np.hypot(*v.T) + 1e-6; wave(best, v / b[:, None], .115 * np.exp(-b / 10) * sm(b, 0, .5), 71 + i, i * 2.0)
        S_ = spiral(i)[1][:, :2] - BC; r = np.random.default_rng(17 + i); near = np.flatnonzero(l < rf + 4); X = P[near]; h, g = np.zeros(len(X)), np.zeros_like(X)
        for q in S_: v = X - q; l = np.sqrt((v ** 2).sum(1) + .004); L_ = r.uniform(.42, .66); f = TAU * l / L_ + r.uniform(0, TAU); s = .080 * np.exp(-l / 1.7) / np.sqrt(l + .15); g += (s * np.cos(f) / l)[:, None] * v; h += s * L_ / TAU * np.sin(f)
        k = np.minimum(1, .36 / np.maximum(np.hypot(*g.T), 1e-6)); H[near] += h * k; G[near] += g * k[:, None]
    d, i = cKDTree(hit).query(P); e = d < .17; x = d[e] / lam_[i[e]]; k = lam_[i[e]]; A_ = .42 * np.exp(-1.15 * x); H[e] += -A_ * k / TAU * np.cos(TAU * x); G[e] += (A_ * np.sin(TAU * x) / np.maximum(d[e], 1e-5))[:, None] * (P[e] - hit[i[e]])
    T_ = Delaunay(P).simplices; n = N_ + "surface"; add(n, "water", np.c_[P + BC, ZW + H], nrm(np.c_[-G, np.ones(len(P))]), P, T_); put("falls", n); print(f"pool: {len(T_)} triangles, {len(hit)} dents, mean slope {np.hypot(*G.T).mean():.3f}")
GATE = BC + [-RB, 0]; WAY = (np.array(DROP[0]) - GATE) / np.linalg.norm(np.array(DROP[0]) - GATE)      # from the rim of the pool to the middle of the first fall
def inside():
    """Stepping stones lead from the ring deck over the pool, through a gap in the falling water, to a round of stone where one stands dry inside the fall, beside the lamps."""
    Q = np.array(DROP[0]); L = np.linalg.norm(Q - GATE); R1, m = 2.75, 11; left = np.array([-WAY[1], WAY[0]]); st = (L - R1 - .05) / m; r = np.random.default_rng(33); n = N_ + "stone"; zt = ZW + .12
    plate(n, "falls_step", sbox(-st / 2 + .12, -.56, st / 2 - .12, .56).buffer(-.10).buffer(.10, 6), ZW - .10, zt, .014); box(n, "conc_dark", [0, 0, ZW - .46], [.36, .30, .355])
    for y in (-.40, .40): X_ = T(0, y, zt); lathe(n, "bronze", [(.040, -.004), (.038, .004), (.028, .005), (.028, -.004)], 14, xf=X_); lathe(n, "L30e", [(.027, .001), (0, .001)], 12, xf=X_)
    k = np.arange(m); p = GATE + WAY * (.05 + (k + .5) * st)[:, None] + left * r.uniform(-.07, .07, m)[:, None]; w = np.degrees(np.arctan2(WAY[1], WAY[0])); put("falls", n, place(np.c_[p, np.zeros(m)], w + r.uniform(-3, 3, m)))
    n = N_ + "dais"
    for j in range(14): t = (j + np.linspace(0, 1, 6)) * TAU / 14 + .1; e = .005; q = np.concatenate([np.stack([R1 * np.cos(t), R1 * np.sin(t)], 1), np.stack([1.48 * np.cos(t), 1.48 * np.sin(t)], 1)[::-1]]); c = 1 + r.normal(0, .07); plate(n, "falls_step", Polygon(q).buffer(-e), ZW - .06, zt, .010, C=(c, c, c))
    lathe(n, "bronze_dark", [(2.52, ZW - .50), (2.56, ZW - .14), (2.74, ZW - .06)], 64); lathe(n, "bronze_dark", [(1.50, ZW - .06), (1.56, ZW - .50), (2.52, ZW - .50)][::-1], 64); [lathe(n, "bronze_dark", [(.05, ZW - .82), (.05, ZW - .5)], 10, xf=T(2.1 * np.cos(a), 2.1 * np.sin(a), 0)) for a in np.arange(7) * TAU / 7]
    for j in range(12): t = (j + np.linspace(.03, .97, 5)) * TAU / 12; e = np.stack([np.cos(t), np.sin(t), 0 * t], 1); grid(n, "L50_dais", np.stack([e * 2.30 + UP * (ZW - .512), e * 2.47 + UP * (ZW - .512)], 1), N=np.tile(-UP, (5, 2, 1)))      # under its edge, below the water, looking down: a glow on the floor, the lamp itself hidden
    lathe(n, "bronze_dark", [(2.545, ZW - .60), (2.565, ZW - .60), (2.565, ZW - .14), (2.545, ZW - .14), (2.545, ZW - .60)], 64)
    put("falls", n, place([*Q, 0])); hd = lambda v: float(np.degrees(np.arctan2(v[0], -v[1])))
    for t, d, k_ in ((118, 2.2, "stand"), (232, 2.15, "stand"), (-8, 2.2, "photo"), (62, 2.25, "stand")): v = np.array([np.cos(np.radians(t)), np.sin(np.radians(t))]); PEOPLE.append((np.r_[Q + d * v, zt], hd(v) + r.normal(0, 14), k_))
    for j, sg, k_ in ((3, 1, "walk"), (7, -1, "walk")): PEOPLE.append((np.r_[p[j] + left * .12 * sg, zt], hd(sg * WAY), k_))
    n = N_ + "sill"; box(n, "bronze", [BC[0] - RB - 1.12, BC[1], ZW + .133], [.68, 1.0, .010], bevel=.004); put("falls", n)
def pool():
    """The round basin: black stone, a floor of jade stones laid in rings, lamps along the wall and round the falls."""
    n = N_ + "pool"; X_ = T(BC[0], BC[1], 0); Y0 = ZW - .82
    lathe(n, "charcoal", [(RB, Y0), (RB, ZW + .06), (RB + .06, ZW + .12), (RB + 1.5, ZW + .12), (RB + 1.62, ZW + .06), (RB + 1.62, ZW - .20), (RB + 1.1, ZW - .30), (RB + 1.1, 0)][::-1], 160, xf=X_); r = np.random.default_rng(8)
    # the floor: jade stones and narrow pale ones, laid in rings round each fall, so the ripples are there a second time, in stone. The two sets of rings meet on a line in the middle
    C_ = np.array(DROP) - BC; mid = C_[:, 0].mean(); disc = circ(RB - .02, 240)
    for i, c in enumerate(C_):
        zone = disc.intersection(sbox(-RB, -RB, mid - .006, RB) if i == 0 else sbox(mid + .006, -RB, RB, RB)); d, k = 0.0, 0
        while d < 49:
            w = .30 if k % 2 else 1.05 + .018 * min(d, 20); r0, r1 = d + .006, d + w - .006; m = max(int(TAU * r1 / (2.6 if k % 2 else 2.1)), 7); f = r.uniform(0, 1); e = .006 / r1
            for j in range(m):
                t = np.linspace((j + f) * TAU / m + e, (j + 1 + f) * TAU / m - e, int(np.clip(np.ceil(TAU * r1 / m / np.sqrt(8 * .004 * r1)) + 1, 5, 14))); cs = np.stack([np.cos(t), np.sin(t)], 1); v = np.concatenate([cs * r1, cs[::-1] * max(r0, .02)]) + c; h = np.hypot(*v.T)
                if h.min() > RB or ((v[:, 0] > mid).all() if i == 0 else (v[:, 0] < mid).all()): continue
                g = 1 + r.normal(0, .05 if k % 2 else .17); T3 = (g, g * .98, g * .93) if k % 2 else (g, g * r.uniform(.97, 1.03), g); mat, z = ("falls_ring" if k % 2 else "falls_floor"), Y0; q = len(t)
                if h.max() < RB - .02 and ((v[:, 0] < mid - .006).all() if i == 0 else (v[:, 0] > mid + .006).all()): a_ = np.arange(q - 1); add(n, mat, np.c_[v + BC, np.full(2 * q, z)], np.tile([0, 0, 1.], (2 * q, 1)), v, np.concatenate([np.stack([a_, a_ + 1, 2 * q - 2 - a_], 1), np.stack([a_, 2 * q - 2 - a_, 2 * q - 1 - a_], 1)]), T3)
                else:
                    for e_ in kit._parts(Polygon(v).buffer(0).intersection(zone)): v_, t_ = kit._tri(e_); add(n, mat, np.c_[v_ + BC, np.full(len(v_), z)], np.tile([0, 0, 1.], (len(v_), 1)), v_, t_, T3)
            d += w; k += 1
    lathe(n, "black", [(0, Y0 - .006), (RB, Y0 - .006)][::-1], 96, xf=X_); lathe(n, "bronze", [(RB, Y0 + .62), (RB - .20, Y0 + .62), (RB - .20, Y0 + .54)], 160, xf=X_)
    put("falls", n); n = N_ + "rimlight"; box(n, "L27e", [0, 0, 0], [1.30, .012, .02]); a = np.arange(72) * 5.0; put("falls", n, place(np.c_[BC[0] + (RB + 1.55) * np.cos(np.radians(a)), BC[1] + (RB + 1.55) * np.sin(np.radians(a)), np.full(72, ZW - .27)], a + 90))
    n = N_ + "poollight"; quad(n, "L50e", [1.30, -.10, .03], [-1.30, -.10, .03], [-1.30, .0, -.05], [1.30, 0, -.05]); a = np.arange(72) * 5.0; put("falls", n, place(np.c_[BC[0] + (RB - .10) * np.cos(np.radians(a)), BC[1] + (RB - .10) * np.sin(np.radians(a)), np.full(72, Y0 + .585)], a - 90))      # under the inner lip, below the water, looking down and in
    n = N_ + "kerblight"; a = np.radians(np.linspace(-2.42, 2.42, 6)); e = np.stack([np.cos(a), np.sin(a), 0 * a], 1); grid(n, "L27e", np.stack([e * (RB - .014) + UP * .036, e * (RB - .014) + UP * .054], 1), N=np.repeat(-e[:, None], 2, 1)); put("falls", n, place(np.tile([*BC, ZW], (72, 1)), np.arange(72) * 5.0))      # a hair of warm light a hand above the water, all round: the rings on the surface break it into gold
    # in the dry middle of each fall stands a lotus pod of bronze with the column of glass growing out of it. In its eighteen cells sit lamps, sunk under crossed blades: they light the ropes from below and nobody's eyes
    n = N_ + "pod"; zt = ZW + .42; lathe(n, "falls_cast", [(.34, Y0 + .02), (.32, Y0 + .06), (.15, Y0 + .12), (.13, ZW - .30), (.20, ZW - .10), (.55, ZW + .06), (.88, ZW + .20), (.90, ZW + .26), (1.13, ZW + .26), (1.13, ZW + .16), (1.17, ZW + .15), (1.24, ZW + .22), (1.27, ZW + .32), (1.25, zt + .01), (1.215, zt + .02), (1.20, zt)], 64); ce = [(rr * np.cos(a), rr * np.sin(a)) for rr, k, o in ((.44, 6, 0), (.86, 12, .13)) for a in np.arange(k) * TAU / k + o]
    plate(n, "falls_cast", circ(1.205, 64).difference(unary_union([circ(.160, 20, *q) for q in ce])), zt - .02, zt, .006); lathe(n, "falls_cast", [(.262, zt - .002), (.250, zt + .03), (.215, zt + .06), (.205, zt + .085), (.168, zt + .085), (.166, zt + .040), (0, zt + .040)], 36)
    for j, q in enumerate(ce):
        X_ = T(*q, zt); lathe(n, "brass", [(.148, -.135), (.160, -.014), (.170, .002), (.176, .008), (.170, .012), (.162, .006)][::-1], 20, xf=X_); lathe(n, "L50_pod", [(.140, -.130), (0, -.130)], 16, xf=X_); w = np.degrees(np.arctan2(q[1], q[0]))
        for v in (-.09, -.03, .03, .09): l = np.sqrt(.153 ** 2 - v * v) - .002; box(n, "bronze_dark", [v, 0, -.038], [.0025, l, .034], chain(X_, R("z", w + 45)))
    for j in range(8): a = (j + np.linspace(.03, .97, 5)) * TAU / 8; e = np.stack([np.cos(a), np.sin(a), 0 * a], 1); grid(n, "L50_brim", np.stack([e * .93 + UP * (ZW + .250), e * 1.10 + UP * (ZW + .250)], 1), N=np.tile([0, 0, -1.], (5, 2, 1)))
    # and round it, outside the falling water, a bronze gutter a hand above the pool. Its lamp hides under the inner lip and shines on the hollow of the bronze: from above one sees a fine warm-white line, from the decks only the edge
    for i, (x, y) in enumerate(DROP):
        put("falls", N_ + "pod", place([x, y, 0], 40 * i)); n = f"{N_}collar{i}"; rc = SPIR[i][2] + 1.15; X_ = T(x, y, ZW); gap = np.arcsin(.85 / rc) if i == 0 else 0; g0 = np.arctan2(-WAY[1], -WAY[0]) + gap; g1 = g0 + TAU - 2 * gap; U = [(rc - .115, .170), (rc - .102, .126), (rc - .062, .094), (rc, .082), (rc + .062, .094), (rc + .102, .126), (rc + .115, .170), (rc + .115, .305), (rc + .108, .313), (rc + .100, .305), (rc + .096, .200), (rc + .070, .148), (rc + .020, .122), (rc - .040, .120), (rc - .078, .142), (rc - .096, .180), (rc - .096, .222), (rc + .046, .222), (rc + .050, .228), (rc + .046, .234), (rc - .108, .234), (rc - .115, .226)]
        lathe(n, "bronze", U + U[:1], 128, xf=X_, a0=g0, a1=g1); m = int((g1 - g0) * rc / 1.4)
        for a, sg in ((g0, -1), (g1, 1)) if i == 0 else (): v_, t_ = kit._tri(Polygon(U)); e = np.array([np.cos(a), np.sin(a), 0]); add(n, "bronze", v_[:, :1] * e + v_[:, 1:] * UP + [x, y, ZW], np.tile(sg * np.array([-e[1], e[0], 0]), (len(v_), 1)), v_, t_)
        for j in range(m): a = g0 + (j + np.linspace(.015, .985, 6)) * (g1 - g0) / m; e = np.stack([np.cos(a), np.sin(a), 0 * a], 1); g = nrm(np.array([[-.022, .070]])); grid(n, "L50_ring", np.stack([e * (rc - .078) + UP * .194, e * (rc - .010) + UP * .215], 1) + [x, y, ZW], N=np.tile([[[0, 0, -1.]]], (6, 2, 1)))
        for a in np.arange(9) * TAU / 9: lathe(n, "bronze_dark", [(.022, Y0), (.022, ZW + .11)], 8, xf=T(x + rc * np.cos(a), y + rc * np.sin(a), 0)); lathe(n, "bronze_dark", [(.07, Y0 + .01), (.07, Y0 + .025), (.02, Y0 + .035)], 12, xf=T(x + rc * np.cos(a), y + rc * np.sin(a), 0))
        put("falls", n)
    inside()
    surface()

# ------------------------------------------------------------------ decks and feet
ZD = 1.25; RI, RO = RB + 1.95, RB + 6.65
def rail_unit(n, L, y, s, per=1.5):      # balustrade along X at y, its lamp under the handrail shines inwards (s: +1 when the deck lies towards +y)
    k = int(round(L / per)); xs = (np.arange(k) + .5) * L / k - L / 2
    for x in xs: box(n, "bronze", [x, y, ZD + .50], [.010, .022, .56], bevel=.003); box(n, "bronze", [x, y, ZD + .02], [.05, .05, .02], bevel=.006)
    tube(n, "bronze", [[-L / 2, y, ZD + 1.10], [0, y, ZD + 1.10], [L / 2, y, ZD + 1.10]], .028, 10); [tube(n, "bronze_dark", [[-L / 2, y, ZD + q], [L / 2, y, ZD + q]], .005, 4) for q in (.22, .40, .58, .76, .92)]
    for e in np.arange(int(L / 1.5)): x = (e + .5) * L / int(L / 1.5) - L / 2; d = L / int(L / 1.5) / 2 - .06; quad(n, "L35f", [x - d, y - .006, ZD + 1.069], [x - d, y + .006, ZD + 1.069], [x + d, y + .006, ZD + 1.069], [x + d, y - .006, ZD + 1.069])
def deck():
    n = N_ + "deck"; L, w = 6.0, 2.3; r = np.random.default_rng(1); m = 42; x = (np.arange(m) + .5) * L / m - L / 2
    for i, v in enumerate(x):
        cut = [-w + .12, *([-1.2] if i % 3 == 0 else [1.2] if i % 3 == 1 else []), w - .12]
        for a, b in zip(cut[:-1], cut[1:]): c = 1 + r.normal(0, .13); box(n, "cedar", [v, (a + b) / 2, ZD - .02 - r.uniform(0, .0015)], [L / m / 2 - .004, (b - a) / 2 - .003, .02], C=(c * .80, c * r.uniform(.94, 1.0), c * 1.14))
        for y in (-1.2, 1.2): [lathe(n, "bronze", [(.0065, ZD - .001), (.0065, ZD + .0012), (0, ZD + .002)], 6, xf=T(v + q, y + g, 0)) for q in (-.045, .045) for g in ((-.03, .03) if i % 3 == (0 if y < 0 else 1) else (0,))]
    for v in (-2.25, -.75, .75, 2.25): X_ = T(v, 0, 0); lathe(n, "bronze", [(.082, ZD - .001), (.078, ZD + .010), (.056, ZD + .013), (.056, ZD + .001)], 20, xf=X_); lathe(n, "L35d", [(.054, ZD + .004), (0, ZD + .004)], 14, xf=X_); lathe(n, "g_clear", [(0, ZD + .009), (.050, ZD + .009), (.050, ZD + .012), (.036, ZD + .020), (.018, ZD + .024), (0, ZD + .025)], 18, xf=X_)
    for y in (-w, w): box(n, "bronze", [0, y, ZD - .13], [L / 2 - .006, .11, .15], bevel=.02); rail_unit(n, L, y, -np.sign(y)); box(n, "L27d", [0, y * 1.0 - np.sign(y) * .14, ZD - .275], [L / 2 - .3, .02, .008])
    for y in (-1.2, 1.2): box(n, "steel_dark", [0, y, ZD - .16], [L / 2, .08, .11])
    box(n, "steel_dark", [0, 0, ZD - .22], [.12, w - .1, .10]); [tube(n, "steel_dark", [[0, y, ZD - .2], [0, y * 1.25, -.01]], .11, 10) for y in (-1.4, 1.4)]
def ringdeck():
    M = 40; da = TAU / M; r = np.random.default_rng(6)
    for kind in "abc":      # b: a bay with an opening in the outer rail, where a path arrives; c: open on both sides, where the stones begin
        n = N_ + "ring_" + kind; xf = T(0, 0, 0); m = 40; e = np.linspace(-da / 2, da / 2, m + 1)
        for i in range(m):
            c = 1 + r.normal(0, .09); g = .004 / 37; q = np.array([[rr * np.sin(a), -rr * np.cos(a)] for rr, a in ((RI + .1, e[i] + g), (RO - .1, e[i] + g), (RO - .1, e[i + 1] - g), (RI + .1, e[i + 1] - g))]); plate(n, "cedar", Polygon(q), ZD - .04, ZD, .003, C=(c * .80, c * r.uniform(.94, 1.0), c * 1.14))
        for q in (RI, RO): a = np.linspace(-da / 2 + 1e-4, da / 2 - 1e-4, 7); sweep(n, "bronze", np.array([[-.11, -.15], [.11, -.15], [.11, .14], [-.11, .14]]), np.stack([q * np.sin(a), -q * np.cos(a), np.full(7, ZD - .13)], 1), up=[0, 0, 1], crease=20)
        for q, s in ((RI, -1), (RO, 1)):
            if q == RO and kind != "a": continue
            L = 2 * q * np.sin(da / 2)
            G_ = Group(n)
            half = kind == "c"
            with G_: rail_unit("g", L / 2 - 1.0 if half else L, 0, s)
            [G_.stamp(T(x, -q * np.cos(da / 2) - (q - q * np.cos(da / 2)) * .66, 0)) for x in ((-L / 4 - .5, L / 4 + .5) if half else (0,))]
        a = np.linspace(-da / 2 + .012, da / 2 - .012, 5); tube(n, "L27d", np.stack([(RO - .16) * np.sin(a), -(RO - .16) * np.cos(a), np.full(5, ZD - .285)], 1), .014, 4, caps=True); box(n, "steel_dark", [0, -(RI + RO) / 2, ZD - .2], [.12, (RO - RI) / 2 - .1, .10]); [tube(n, "steel_dark", [[0, -q, ZD - .2], [0, -q, -.01]], .12, 10) for q in (RI + .9, RO - .9)]
    a = np.arange(M) * 360 / M; op = np.isin(np.round(a).astype(int), (0, 90, 180, 270)); c = np.tile([*BC, 0], (M, 1)); put("falls", N_ + "ring_a", place(c[~op], a[~op])); w = np.round(a).astype(int) == 270; put("falls", N_ + "ring_b", place(c[op & ~w], a[op & ~w])); put("falls", N_ + "ring_c", place(c[w], a[w]))
def railing(n, P, lamp=True):
    """The balustrade of the decks along any line P (k, 3) at floor level: posts every 1.5 m, five wires, a round handrail with a lamp under it."""
    P = np.asarray(P, float); L = np.r_[0, np.linalg.norm(np.diff(P, axis=0), axis=1).cumsum()]; at = lambda l: np.stack([np.interp(l, L, P[:, i]) for i in range(3)], -1); k = max(int(np.ceil(L[-1] / 1.5)), 1); l = np.linspace(.03, L[-1] - .03, k + 1); w = np.degrees(np.arctan2(*(at(l + .02) - at(l - .02))[:, [1, 0]].T))
    for p, a in zip(at(l), w): X_ = chain(T(*p), R("z", a)); box(n, "bronze", [0, 0, .50], [.010, .022, .56], X_, bevel=.003); box(n, "bronze", [0, 0, .02], [.05, .05, .02], X_, bevel=.006)
    tube(n, "bronze", P + UP * 1.10, .028, 10, caps=True, up=UP); [tube(n, "bronze_dark", P + UP * q, .005, 4, up=UP) for q in (.22, .40, .58, .76, .92)]
    if lamp: [quad(n, "L35f", *[v + UP * 1.069 for v in (a - o, a + o, b + o, b - o)]) for a, b in zip(at(l[:-1] + .06), at(l[1:] - .06)) for o in (nrm(np.cross(UP, b - a)) * .006,)]
def deckend(end, u1):
    """The last bay before an island (its own plan: the basin lies towards +x, the way comes in at y = -10): boards sawn to the curve of the kerb, a bronze plate over the joint, and handrails that turn a metre out onto the stone."""
    n = N_ + ("deckend_l", "deckend_r")[end]; g = 1 if end == 0 else -1; W = lambda p: onto(end, np.asarray(p, float)[:, 0], np.asarray(p, float)[:, 1])[0]; yc = BC[1] * g; w = 2.3; r = np.random.default_rng(21 + end); rim = isle(.05, 384); PL = lambda q: Polygon(W(np.asarray(q.exterior.coords)[:-1])[:, :2]); m = int(round((u1 - 8.0) / (6 / 42))); e = np.linspace(8.0, u1, m + 1)
    for i in range(m):
        cut = [-w + .12, *([-1.2] if i % 3 == 0 else [1.2] if i % 3 == 1 else []), w - .12]
        for a, b in zip(cut[:-1], cut[1:]):
            c = 1 + r.normal(0, .13); q = sbox(e[i] + .004, yc + a + .003, e[i + 1] - .004, yc + b - .003); d = q.difference(rim)
            for q_ in kit._parts(d):
                if q_.area > .01: plate(n, "cedar", PL(q_), ZD - .04, ZD - r.uniform(0, .0015), 0, C=(c * .80, c * r.uniform(.94, 1.0), c * 1.14), caps=(False, True))
    for s in (-1, 1):
        y = yc + s * w; x = float(isle_x(y, .07)); box(n, "bronze", [*W([[(x + u1) / 2, y]])[0, :2], ZD - .13], [(u1 - x) / 2 - .003, .11, .15], bevel=.02); [box(n, "L27d", [*W([[(p + q) / 2, y - s * .14]])[0, :2], ZD - .275], [(q - p) / 2 - .15, .02, .008]) for p, q in ((x + .1, (x + u1) / 2), ((x + u1) / 2, u1))]
        a = np.linspace(0, np.pi / 2, 9); x0 = float(isle_x(y, 0)) - .30; turn = np.stack([x0 - .75 * np.sin(a), y + s * .75 * (1 - np.cos(a))], 1); railing(n, np.c_[W(np.concatenate([[[u1, y]], [[(u1 + x0) / 2, y]], turn]))[:, :2], np.full(len(a) + 2, ZD)])
    for y in (-1.2, 1.2): x = float(isle_x(yc + y, .10)); box(n, "steel_dark", [*W([[(x + u1) / 2, yc + y]])[0, :2], ZD - .16], [(u1 - x) / 2, .08, .11])
    x = (u1 + 10.2) / 2; box(n, "steel_dark", [*W([[x, yc]])[0, :2], ZD - .22], [.12, w - .1, .10]); [tube(n, "steel_dark", [[*W([[x, yc + y]])[0, :2], ZD - .2], [*W([[x, yc + y * 1.25]])[0, :2], -.01]], .11, 10) for y in (-1.4, 1.4)]
    th = isle(.16, 384).difference(isle(-.05, 384)).intersection(sbox(5, yc - 2.17, 10, yc + 2.17)); [plate(n, "bronze", PL(q), ZD + .003, ZD + .013, .003) for q in kit._parts(th)]
    for y in np.linspace(yc - 2.0, yc + 2.0, 8): [lathe(n, "steel", [(.011, ZD + .013), (.010, ZD + .0155), (0, ZD + .0155)], 8, xf=T(*W([[float(isle_x(y, o)), y]])[0, :2], 0)) for o in (-.02, .13)]
    put("falls", n)
def paths():
    """The walk through the arch: from island to island, round the basin, and out to the landing stages."""
    U1 = 8.4 + 5.0
    for end, (x0, x1) in enumerate(((-XF + U1, BC[0] - RO - .05), (BC[0] + RO + .05, XF - U1))): k = int(round((x1 - x0) / 6)); st = (x1 - x0) / k / 6; put("falls", N_ + "deck", place([(x0 + (i + .5) * 6 * st, BC[1], 0) for i in range(k)], 0, np.array([[st, 1, 1]] * k))); deckend(end, U1)
    y0 = BC[1] - RO - .05; m = 2; put("falls", N_ + "deck", place([(BC[0], y0 - 3 - 6 * i, 0) for i in range(m)], 90)); y1 = BC[1] + RO + .05; mb = 4; put("falls", N_ + "deck", place([(BC[0], y1 + 3 + 6 * i, 0) for i in range(mb)], 90)); landing(y0 - 6 * m, -1); landing(y1 + 6 * mb, 1)
def bench():
    n = N_ + "bench"; [box(n, "cedar", [0, .10 + .035 + i * .0715, .435], [1.05, .031, .015], bevel=.004) for i in range(7)]; [box(n, "bronze_dark", [x, .35, .21], [.03, .22, .21], bevel=.006) for x in (-.75, .75)]; box(n, "L27d", [0, .35, .405], [.65, .012, .006])      # its lamp lights the boards below
    b = np.radians(np.array([22, 62, 118, 158, 202, 238, 302, 338])); d = RO - .95; q = np.stack([BC[0] + d * np.cos(b), BC[1] + d * np.sin(b), np.full(len(b), ZD)], 1); w = np.degrees(b) - 90; put("falls", n, place(q, w)); ax = np.stack([-np.sin(b), np.cos(b), 0 * b], 1)
    for i, s in ((0, -.5), (1, .4), (2, 0), (3, -.45), (3, .45), (4, .3), (5, -.4), (6, .45), (6, -.45), (7, 0)): PEOPLE.append((q[i] + ax[i] * s, w[i], "seat"))

def landing(y, s):
    """A stage where the boats arrive: a wide low deck, two lanterns on masts, a bench, bollards."""
    n = N_ + ("landing_f" if s < 0 else "landing_b"); X_ = chain(T(BC[0], y, 0), R("z", 0 if s < 0 else 180)); w, d = 9.0, 3.4; r = np.random.default_rng(5 + s)
    for i in range(48): c = 1 + r.normal(0, .09); v = -d * 2 + (i + .5) * 2 * d / 48; box(n, "cedar", [0, v, ZD - .02], [w - .12, d / 48 - .004, .02], X_, C=(c * .80, c * .97, c * 1.14))
    [box(n, "bronze", [0, v, ZD - .15], [w, .11, .17], X_, bevel=.02) for v in (-2 * d, 0)]; [box(n, "bronze", [u, -d, ZD - .15], [.11, d, .17], X_, bevel=.02) for u in (-w, w)]; box(n, "steel_dark", [0, -d, ZD - .45], [w - .6, d - .5, .16], X_); [tube(n, "steel_dark", [[u, v, ZD - .3], [u, v, -.01]], .16, 12, xf=X_) for u in (-w + 1.4, 0, w - 1.4) for v in (-2 * d + 1, -1)]
    [box(n, "L27d", [u, -2 * d - .125, ZD - .20], [1.35, .008, .012], X_) for u in np.arange(-3, 4) * 2.8 if abs(u) < w - 1]
    for u in (-w + .7, w - .7): lathe(n, "bronze", [(.10, ZD), (.10, ZD + .05), (.05, ZD + .10), (.035, ZD + 3.0), (.09, ZD + 3.05), (.09, ZD + 3.08), (0, ZD + 3.08)], 14, xf=chain(X_, T(u, -.8, 0))); lathe(n, "L27f", [(0, ZD + 3.10), (.05, ZD + 3.10), (.075, ZD + 3.25), (.05, ZD + 3.42), (0, ZD + 3.44)], 14, xf=chain(X_, T(u, -.8, 0))); lathe(n, "f_frost", [(.10, ZD + 3.08), (.15, ZD + 3.26), (.11, ZD + 3.48)], 18, xf=chain(X_, T(u, -.8, 0))); lathe(n, "bronze", [(.12, ZD + 3.48), (.14, ZD + 3.50), (.02, ZD + 3.62), (0, ZD + 3.70)], 14, xf=chain(X_, T(u, -.8, 0)))
    for u in (-6, -2.5, 2.5, 6): lathe(n, "bronze_dark", [(.17, ZD), (.13, ZD + .06), (.09, ZD + .25), (.18, ZD + .36), (.18, ZD + .42), (0, ZD + .44)], 14, xf=chain(X_, T(u, -2 * d + .45, 0)))
    for u in (-5.2, 5.2): box(n, "cedar", [u, -.9, ZD + .43], [1.5, .24, .03], X_, bevel=.01); [box(n, "bronze", [u + v, -.9, ZD + .20], [.03, .20, .20], X_, bevel=.008) for v in (-1.1, 1.1)]
    put("falls", n)
YZ = (np.array([[0, 0, 1.], [1, 0, 0], [0, 1, 0]]), np.zeros(3)); XZ = (np.array([[1., 0, 0], [0, 0, -1], [0, 1, 0]]), np.zeros(3))      # plates drawn in y, z or in x, z
def isle(o=0.0, k=96): return Polygon([((8.8 + o) * np.sign(np.cos(a)) * abs(np.cos(a)) ** .7, (22.5 + o) * np.sign(np.sin(a)) * abs(np.sin(a)) ** .8) for a in np.linspace(0, TAU, k, endpoint=False)])
def isle_x(y, o=0.0): c = (abs(y) / (22.5 + o)) ** (2 / .8); return (8.8 + o) * (1 - c) ** .35      # half width of an island at y
def onto(end, x, y, z=None, yaw=0.0):      # from an island's own plan (the basin lies towards +x) to the world: position and heading
    g = 1 if end == 0 else -1; x, y = np.atleast_1d(np.asarray(x, float)), np.atleast_1d(np.asarray(y, float)); return np.stack(np.broadcast_arrays(-g * XF + g * x, g * y, ZD if z is None else z), 1), np.asarray(yaw, float) + (0 if end == 0 else 180)
def tint(name, f):
    """Multiply the tint of everything modelled so far under a name: f(points) gives one number each. For the dark that gathers in corners of old bronze."""
    for (o, m), l in geo.PARTS.items():
        if o == name and not m.startswith("L"):
            for q in l: q[3][:, :3] *= np.asarray(f(q[0]), np.float32)[:, None]
TREES = ((-2.2, 8.4, "b0", .86, 40), (4.3, 4.9, "e0", .84, 200))
def feet():
    """An island, black granite steps and pale paving. Here the whole bow stands on two bronze shafts as thick as a man. Two trees, a bench, and the station of the cabins."""
    xl = [(way(e, dock(e))[0] + 2 * way(e, dock(e))[2])[0, 0] * (1 if e == 0 else -1) + XF for e in (0, 1)]; pit = sbox(min(xl) - 2.0, -1.32, -1.05, 1.32); holes = unary_union([pit] + [circ(1.16, 40, x, y) for x, y, *_ in TREES]); n = N_ + "isle"
    for i, z in enumerate((.35, .65, .95, 1.25)): o = 1.35 - .45 * i; plate(n, "blackstone", isle(o - .045, 128).difference(pit), 0 if i == 0 else z - .30, z - (.05 if i < 3 else .03), 0, caps=(False, i == 3)); i < 3 and plate(n, "falls_step", isle(o, 128).difference(isle(o - .62, 128)), z - .05, z, .008)      # risers set back under treads of grey granite, 5 cm thick
    plate(n, "falls_step", isle(0, 128).difference(isle(-.30, 128)).difference(pit), 1.20, 1.25, .008)
    x0, _, x1, _ = pit.bounds; box(n, "conc_dark", [(x0 + x1) / 2, 0, .245], [(x1 - x0) / 2, 1.32, .012]); [box(n, "bronze", [(x0 + x1) / 2, g * 1.345, 1.243], [(x1 - x0) / 2 + .05, .025, .012]) for g in (-1, 1)]; [box(n, "bronze", [x, 0, 1.243], [.025, 1.32, .012]) for x in (x0 - .025, x1 + .025)]; [box(n, "L27d", [x, g * 1.31, .95], [.9, .008, .015]) for x in np.linspace(x0 + 1, x1 - 1, 3) for g in (-1, 1)]
    r = np.random.default_rng(41); top = isle(-.306, 128).difference(holes.buffer(.05, join_style=2))      # paving: pale slabs in running bond, sawn to the curb
    for j in range(47):
        v = -23.0 + j * 1.0; x = -10.5 - r.uniform(0, 1.9)
        while x < 10.5:
            l = r.uniform(1.5, 2.4); q = sbox(x + .004, v + .004, x + l - .004, v + .996).intersection(top); x += l; c = 1 + r.normal(0, .10)
            for e in kit._parts(q):
                if e.area > .02: plate(n, "stone_fine", e, 1.215, 1.25 + r.uniform(-.0015, .0015), .004, C=(c, c * r.uniform(.96, 1.0), c * r.uniform(.92, .98)))
    for i in range(3):      # light under the nosing of every step
        o, z = 1.35 - .45 * (i + 1), .65 + .30 * i; q = np.asarray(isle(o - .030, 128).exterior.coords); [tube(n, "L30e", np.c_[np.r_[[mix(q[a], q[a + 1], .06)], q[a + 1:a + 8], [mix(q[a + 7], q[a + 8], .94)]], np.full(9, z - .061)], .009, 5, up=[0, 0, 1], caps=True) for a in range(0, 128, 8)]
        plate(n, "bronze_dark", isle(o - .003, 128).difference(isle(o - .009, 128)), z - .074, z - .049, 0)
    for e in (0, 1): p, w = onto(e, 0, 0, 0); put("falls", n, place(p, w))
    bearing(); shoe()
    for g in (-1, 1):
        for s in (0.0, B.L): o, t, A, C, h, w = limb(g, s); up = t[0] if s == 0 else -t[0]; x = nrm(np.cross(A[0], up)); put("falls", N_ + "shoe", frames(o, x, np.cross(up, x), up)); put("falls", N_ + "bearing", place([o[0][0], o[0][1], ZF]))
    station(x0, x1, float(np.mean(xl))); asset("trees")
    for e in (0, 1):
        r = np.random.default_rng(51 + e); gx, gy = [v.ravel() for v in np.meshgrid(np.linspace(-5.72, -2.08, 4), np.linspace(-7.30, -3.10, 5))]; q, w = onto(e, gx + r.uniform(-.15, .15, 20), gy + r.uniform(-.15, .15, 20), ZD + 3.27); sc = r.uniform(.62, .80, 20); put("falls", "trees.bed", place(q, r.uniform(0, 360, 20), np.stack([sc, sc, r.uniform(.9, 1.5, 20)], 1)))
        put("falls", N_ + "station", place(*onto(e, 0, 0, 0)))
        for x, y, k, sc, w in TREES:
            q = lambda dx, dy, dz=0.0, yaw=0.0: place(*onto(e, x + dx, y + dy, ZD + dz, yaw)); put("falls", f"trees.{k}_md", place(*onto(e, x, y, ZD - .02, w), sc)); put("falls", "trees.bed" + "_e0" * (k == "e0"), q(0, 0, -.02)); put("falls", "trees.ring", q(0, 0, -.01, 30)); [put("falls", "trees.spot", q(1.9 * np.sin(np.radians(a)), -1.9 * np.cos(np.radians(a)), .02, a), mood(.8)) for a in ((-35, 75) if k == "b0" else (15, 140))]
        put("falls", N_ + "bench", place(*onto(e, [6.6, 6.6, -6.9], [-2.6, 9.6, 5.2], None, [90, 90, -90]))); [PEOPLE.append((onto(e, x, y)[0][0], w + 180 * e, "seat")) for x, y, w in ((6.6, -3.1 - .3 * e, 90), (6.6, 9.9, 90), (6.6, 9.1, 90) if e else (-6.9, 5.4, -90))]
        for x, y, w, k in ((4.2, -10.6, 95, "walk"), (5.3, -9.3, -80, "walk"), (1.2, -11.2, 60, "walk"), (-1.5, -4.6, 20, "stand"), (-3.0, -4.0, -140, "stand"), (-2.35, -4.35, 120, "stand"), (-5.1, -3.0, 170, "stand"), (1.6, -1.2, 30, "stand"), (6.9, 1.4, 90, "stand"), (6.8, .5, 70, "stand"), (.8, 13.0, -160, "stand"), (.2, 12.3, 30, "stand"), (1.9, 2.4, 10, "walk"), (2.9, -13.0, 15, "stand"), (3.4, -13.6, -70, "stand"), (-6.7, -13.6, -100, "photo")): PEOPLE.append((onto(e, x, y)[0][0], w + 180 * e, k))
def bearing():
    """The pin the bow stands on. Origin on its axis (along Y), base 2.35 m below."""
    n = N_ + "bearing"; f = lambda z: 1.12 + 1.15 * np.clip(-z / 2.2, 0, 1) ** 2.2; zz = np.linspace(-2.2, 0, 13); a = np.linspace(0, np.pi, 26); cheek = Polygon([(-f(-2.2), -2.2), (f(-2.2), -2.2), *[(f(z), z) for z in zz[1:]], *[(1.12 * np.cos(v), 1.12 * np.sin(v)) for v in a[1:-1]], *[(-f(z), z) for z in zz[1:][::-1]]])
    for g in (-1, 1):
        plate(n, "falls_cast", cheek, g * .91 - .15, g * .91 + .15, .035, xf=XZ); X_ = R("x", -90 * g); lathe(n, "brass", [(.47, .575), (.80, .575), (.80, .765), (.47, .765)], 40, xf=X_)      # cheek, and the disc that keeps the shoe in the middle
        lathe(n, "bronze_dark", [(.80, 1.055), (.80, 1.12), (.77, 1.15), (.60, 1.15), (.58, 1.13), (.58, 1.08), (.47, 1.08)], 40, xf=X_); lathe(n, "steel", [(.46, 1.0), (.46, 1.24), (.42, 1.28), (.16, 1.28), (.14, 1.26), (0, 1.26)], 40, xf=X_)
        for v in np.arange(12) * TAU / 12: lathe(n, "steel", [(.042, 1.15), (.042, 1.185), (.030, 1.192), (0, 1.192)], 6, xf=chain(X_, T(.69 * np.cos(v), .69 * np.sin(v), 0)))
        gus = Polygon([(1.05, -2.21), (1.86, -2.21), (1.86, -2.10), *[(1.86 - .76 * u, -2.10 + .98 * u ** 1.9) for u in np.linspace(.15, 1, 8)], (1.05, -1.12)]); G_ = R("z", 0 if g > 0 else 180)
        for x in (-1.36, -.68, 0, .68, 1.36):      # gussets, welded to cheek and base
            plate(n, "falls_cast", gus, x - .032, x + .032, .008, xf=chain(G_, YZ))
            for e in (-1, 1): h = .024; p = lambda y, z, u, w: apply(G_, np.array([[x + e * (.032 + u), y + w, z]]))[0]; c_ = [p(1.06, -2.19, h, 0), p(1.06, -2.19, 0, h), p(1.06, -1.16, 0, h), p(1.06, -1.16, h, 0)]; quad(n, "bronze_dark", *(c_ if (e > 0) else c_[::-1])); c_ = [p(1.08, -2.20, h, 0), p(1.84, -2.20, h, 0), p(1.84, -2.20 + h, 0, 0), p(1.08, -2.20 + h, 0, 0)]; quad(n, "bronze_dark", *(c_ if e < 0 else c_[::-1]))
        for u, v in ((-2.25, -1.40), (-1.32, -.72), (-.64, -.04), (.04, .64), (.72, 1.32), (1.40, 2.25)): c_ = [apply(G_, np.array(q, float)) for q in ([u, 1.06, -2.172], [v, 1.06, -2.172], [v, 1.088, -2.2], [u, 1.088, -2.2])]; quad(n, "bronze_dark", *c_[::-1])
    for g in (-1, 1):      # a low lamp in the paving along the front and the back of the plate grazes the cheek and its gussets
        G_ = chain(T(0, 0, -2.35), R("z", 0 if g > 0 else 180), YZ); plate(n, "bronze", Polygon([(2.44, 0), (2.68, 0), (2.68, .15), (2.665, .15), (2.665, .02), (2.515, .02), (2.455, .112), (2.44, .112)]), -1.55, 1.55, .003, xf=G_)
        for x in (-1.02, 0, 1.02): c_ = [apply(G_, np.array([q], float))[0] for q in ((2.535, .024, x - .49), (2.535, .024, x + .49), (2.655, .066, x + .49), (2.655, .066, x - .49))]; quad(n, "L30g", *(c_ if np.cross(c_[1] - c_[0], c_[3] - c_[0])[2] > 0 else c_[::-1]))
        for x in np.linspace(-1.53, 1.53, 16): quad(n, "bronze_dark", *[apply(G_, np.array([q], float))[0] for q in ((2.47, .10, x), (2.52, .022, x), (2.66, .022, x), (2.66, .145, x))])      # blades: nobody on the island looks into the lamp
    box(n, "bronze_dark", [0, 0, -2.26], [2.85, 2.24, .06], bevel=.018); box(n, "conc_dark", [0, 0, -2.33], [3.0, 2.39, .025], bevel=.01)
    for x, y in [(x, g * 2.04) for x in np.linspace(-2.62, 2.62, 8) for g in (-1, 1)] + [(g * 2.62, y) for y in (-1.25, -.42, .42, 1.25) for g in (-1, 1)]: X_ = T(x, y, -2.20); lathe(n, "steel", [(.105, 0), (.105, .014), (.06, .014)], 16, xf=X_); lathe(n, "steel", [(.074, .014), (.074, .075), (.062, .084), (.036, .084), (.036, .135), (.028, .142), (0, .142)], 6, xf=X_)
    tint(n, lambda p: mix(.52, 1, sm(p[:, 2], -2.25, -.9)) * mix(.55, 1, sm(np.abs(p[:, 1]), .74, .80)))
def shoe():
    """The cast bronze foot of a limb: an eye round the pin that opens into a socket. Origin on the pin, Y along it, Z up the limb. A bolted ring closes the mouth round the ceramic."""
    n = N_ + "shoe"; Z1 = 2.75; h, w, _ = [float(v) for v in dims(Z1)]; K = 72; a = np.arange(K) / K * TAU; sq = lambda v, e: np.sign(v) * np.abs(v) ** e; top, d = ring_pts(h, w, .13, K); P = []; zs = np.r_[-.02, .15, np.linspace(.35, Z1 - .02, 12)]
    for z in zs: t = float(sm(z, .1, Z1 - .15)); e = mix(.16, .5, t); low = np.stack([.55 * sq(np.cos(a), e), .95 * sq(np.sin(a), e)], 1); q = mix(low, top, t) * (1 - .035 * np.sin(np.pi * np.clip(z / Z1, 0, 1))); P.append(np.c_[q[:, 1], q[:, 0], np.full(K, z)])
    grid(n, "falls_cast", np.array(P), wv=True); b = np.linspace(np.pi, TAU, 30); plate(n, "falls_cast", Polygon([*[(.95 * np.cos(v), .95 * np.sin(v)) for v in b], (.95, .06), (-.95, .06)]), -.55, .55, .05, xf=XZ); [lathe(n, "bronze", [(.80, .54), (.80, .56), (.46, .56)], 40, xf=R("x", -90 * g)) for g in (-1, 1)]
    def band(mat, o0, z0, o1, z1, nn): q0, d0 = ring_pts(h, w, o0, K); q1, _ = ring_pts(h, w, o1, K); i = np.arange(K + 1) % K; A_ = np.stack([np.c_[q0[i, 1], q0[i, 0], np.full(K + 1, z0)], np.c_[q1[i, 1], q1[i, 0], np.full(K + 1, z1)]], 1); grid(n, mat, A_, N=np.repeat(nrm(np.stack([d0[i, 1] * nn[0], d0[i, 0] * nn[0], np.full(K + 1, float(nn[1]))], 1))[:, None], 2, 1))
    band("bronze", .13, Z1 - .16, .245, Z1 - .16, (0, -1)); band("bronze", .245, Z1 - .16, .245, Z1 - .085, (1, 0)); band("bronze_dark", .12, Z1 - .085, .245, Z1 - .085, (0, 1)); band("brass", .235, Z1 - .080, .235, Z1 - .012, (1, 0)); band("brass", .235, Z1 - .012, .225, Z1 - .002, (.7, .7)); band("brass", .07, Z1 - .002, .225, Z1 - .002, (0, 1)); band("rubber", -.06, Z1 + .012, .07, Z1 - .004, (.1, 1))
    q, _ = ring_pts(h, w, .155, 18); [lathe(n, "steel", [(.040, 0), (.040, .032), (.030, .040), (.020, .040), (.020, .062), (0, .066)], 6, xf=T(y, x, Z1 - .002)) for x, y in q]
    tint(n, lambda p: mix(.60, 1, sm(p[:, 2], .9, 2.0)))
def station(x0, x1, xd):
    """Where the cabins leave, in an island's own plan: a bronze roof with a moss garden on it, cedar ceiling, glass on three sides, and a glass screen with a gate in front of the cabin's door (at x = xd)."""
    n = N_ + "station"; Z = ZD; X0, X1, Y0, Y1 = -6.9, -.9, -8.1, -1.50; H = 3.0; r = np.random.default_rng(3); cx, cy, hx, hy = (X0 + X1) / 2, (Y0 + Y1) / 2, (X1 - X0) / 2, (Y1 - Y0) / 2
    for i in range(6):
        for j in range(5): c = 1 + r.normal(0, .06); u = X0 + (i + .5) * 2 * hx / 6; v = Y0 + (j + .5) * (2 * hy - .02) / 5; box(n, "marble", [u, v, Z + .010], [hx / 6 - .004, hy / 5 - .004, .008], C=(.62 * c, .60 * c, .56 * c))
    out = sbox(X0 - .75, Y0 - .75, X1 + .55, Y1 + .12); out = out.buffer(-.35).buffer(.35, 8); inn = out.buffer(-.14); plate(n, "bronze", out.difference(inn), Z + H, Z + H + .35, .012); plate(n, "bronze_dark", inn.buffer(.01), Z + H + .10, Z + H + .16, 0, caps=(True, True))
    gx, gy = np.meshgrid(np.linspace(*np.array(inn.bounds)[[0, 2]], 44), np.linspace(*np.array(inn.bounds)[[1, 3]], 46), indexing="ij"); hz = Z + H + .235 + .035 * noise(gx * 1.0 + 7 * gy, .9, 5) + .03 * noise(gy * 1.3 - 3 * gx, .7, 6) + .012 * r.normal(0, 1, gx.shape); grid(n, "moss", np.stack([gx, gy, hz], -1), C=np.stack([1 + .5 * noise(gx + 5 * gy, 1.3, 8), 1 + .3 * noise(gx + 5 * gy, 1.3, 8), np.full(gx.shape, .9)], -1)); X_ = T(X1 - .2, Y0 + .3, 0); lathe(n, "bronze", [(.15, Z + H + .2), (.15, Z + H + .36), (.13, Z + H + .36), (.12, Z + H + .30), (0, Z + H + .30)], 20, xf=X_); [box(n, "bronze_dark", [X1 - .2 + q, Y0 + .3, Z + H + .335], [.006, .11, .01]) for q in (-.08, -.04, 0, .04, .08)]
    m = 34      # ceiling: cedar slats, three lines of light between them
    for i in range(m):
        v = X0 + .1 + (i + .5) * (2 * hx - .2) / m; lit = i in (7, 16, 25)
        if lit: [quad(n, "L30f", [v - .042, y - .60, Z + H - .012], [v - .042, y + .60, Z + H - .012], [v + .042, y + .60, Z + H - .012], [v + .042, y - .60, Z + H - .012]) for y in (cy - 2.2, cy - .75, cy + .75, cy + 2.2)]; box(n, "bronze_dark", [v, cy, Z + H + .0], [.045, hy - .08, .008])
        else: c = 1 + r.normal(0, .10); box(n, "cedar", [v, cy, Z + H - .035], [.062, hy - .08, .034], C=(c, .96 * c, c))
    box(n, "bronze_dark", [cx, cy, Z + H + .05], [hx + .02, hy + .02, .045])
    for x in (X0 + .15, cx, X1 - .15):
        for y in (Y0 + .15, Y1 - .25): lathe(n, "bronze", [(.13, Z), (.13, Z + .03), (.065, Z + .06), (.052, Z + 1.4), (.065, Z + H - .12), (.14, Z + H - .02), (.14, Z + H + .02)], 18, xf=T(x, y, 0))
    def glass(p, q, open_=()):      # a run of panes between bronze fins; open_: bays left out
        p, q = np.array(p, float), np.array(q, float); k = int(round(np.linalg.norm(q - p) / 1.5)); u = (q - p) / k; t = u / np.linalg.norm(u); c_ = np.degrees(np.arctan2(t[1], t[0]))
        for i in range(k + 1): box(n, "bronze", [0, 0, Z + H / 2], [.018, .055, H / 2 - .01], chain(T(*(p + u * i), 0), R("z", c_)), bevel=.004)
        for i in range(k):
            a, b = p + u * i + t * .022, p + u * (i + 1) - t * .022
            if i in open_: continue
            quad(n, "f_clear", [*a, Z + .05], [*b, Z + .05], [*b, Z + H - .07], [*a, Z + H - .07]); m_ = (a + b) / 2; box(n, "bronze", [0, 0, Z + .035], [np.linalg.norm(b - a) / 2, .025, .022], chain(T(*m_, 0), R("z", c_)))
    glass((X0, Y0), (X1, Y0)); glass((X0, Y1 - .4), (X0, Y0)); glass((X1, Y0), (X1, Y1 - .4), open_=(1, 2))
    # the screen along the pit: glass 2.2 m high, a bronze head with a light in it, the gate standing open
    for a, b in ((x0 - .1, xd - 1.62), (xd + 1.62, x1 + .1)): quad(n, "f_clear", [b, Y1, Z + .04], [a, Y1, Z + .04], [a, Y1, Z + 2.2], [b, Y1, Z + 2.2]); box(n, "bronze", [(a + b) / 2, Y1, Z + .03], [(b - a) / 2, .025, .02])
    for g in (-1, 1): quad(n, "f_clear", *[[xd + g * 1.08 + s_ * .53, Y1 - .045, z] for s_, z in ((1, Z + .04), (-1, Z + .04), (-1, Z + 2.18), (1, Z + 2.18))]); [box(n, "bronze", [xd + g * q, Y1, Z + 1.13], [.022, .04, 1.11], bevel=.004) for q in (.53, 1.62)]; box(n, "steel", [xd + g * .575, Y1 - .075, Z + 1.05], [.008, .012, .25], bevel=.003)
    for q in (x0 - .1, x1 + .1): box(n, "bronze", [q, Y1, Z + 1.13], [.022, .04, 1.11], bevel=.004)
    box(n, "bronze", [(x0 + x1) / 2, Y1, Z + 2.27], [(x1 - x0) / 2 + .14, .07, .06], bevel=.008); [box(n, "L30d", [x0 + (i + .5) * (x1 - x0) / 4, Y1, Z + 2.205], [(x1 - x0) / 8 - .05, .015, .006]) for i in range(4)]
    for p, q in (((x0 - .1, 1.50), (x1 + .1, 1.50)), ((x0 - .1, -1.50), (x0 - .1, 1.50)), ((x1 + .1, -1.50), (x1 + .1, 1.50))): balustrade(n, np.array([[*p, Z], [*q, Z]], float))
    box(n, "cedar", [cx - .8, Y0 + .55, Z + .44], [1.6, .22, .025], bevel=.008); box(n, "cedar", [cx - .8, Y0 + .30, Z + .72], [1.6, .015, .10], bevel=.006); [box(n, "bronze", [cx - .8 + x, Y0 + .42, Z + .40], [.02, .14, .40], bevel=.004) for x in (-1.2, 0, 1.2)]
    tint(n, lambda p: mix(.75, 1, sm(p[:, 2], Z, Z + .5)))
def balustrade(n, P, post=True, lamp=True):
    """Glass balustrade with a bronze handrail along the points P (floor level)."""
    for a, b in zip(P[:-1], P[1:]):
        l = np.linalg.norm(b - a); k = max(int(np.ceil(l / 1.5)), 1); u = (b - a) / k; t = u / np.linalg.norm(u); w = np.degrees(np.arctan2(t[1], t[0]))
        for i in range(k): p, q = a + u * i + t * .02, a + u * (i + 1) - t * .02; quad(n, "f_clear", p + UP * .05, q + UP * .05, q + UP * 1.02, p + UP * 1.02); box(n, "bronze", [0, 0, .035], [np.linalg.norm(q - p) / 2, .02, .02], chain(T(*((p + q) / 2)), R("z", w)))
        for i in range(k + 1): box(n, "bronze", [0, 0, .53], [.008, .022, .53], chain(T(*(a + u * i)), R("z", w)), bevel=.003)
        tube(n, "bronze", np.stack([a, (a + b) / 2, b]) + UP * 1.08, .024, 10, caps=True)

RINGS = ((-161, 2.4, .92, 0), (-116, 3.4, 1.0, 1), (-98, .8, .74, 0), (-52, 2.2, .86, 1), (-35, 4.0, 1.12, 0), (-21, 1.0, .66, 1), (131, 3.2, .80, 1), (149, 2.0, 1.0, 0))      # under the long ends of the folds: x, y, size, kind
def ripples():
    """Where the last glass drops would strike the lake lie the rings they would make: three closed rings each, a low bead of opal glass on a bronze float that lies in the water up to its rim. Each ring has half the light of the one inside it."""
    n = N_ + "ripple"
    for k, q in enumerate((.90, 2.30, 4.4)):
        m = int(np.ceil(TAU * q / .22 / 4 + 2)) * 4; c = circle(q, m); sweep(n, "bronze_dark", np.array([(-.060, -.03), (.060, -.03), (.066, .040), (.054, .056), (.040, .056), (.040, .046), (-.040, .046), (-.040, .056), (-.054, .056), (-.066, .040)]), c, up=UP, closed_path=True, crease=20); j = int(np.ceil(TAU * q / 1.4)); w = np.radians([180, 140, 90, 40, 0])
        for a in range(j):
            b = (a + np.linspace(.004, .996, max(int(TAU * q / j / .22), 4))) * TAU / j; e = np.stack([np.cos(b), np.sin(b), 0 * b], 1); P = np.stack([e * (q + .037 * np.cos(v)) + UP * (.050 + .034 * np.sin(v)) for v in w[::-1]], 1); N = np.stack([e * np.cos(v) + UP * np.sin(v) for v in w[::-1]], 1); f = np.cross(P[0, 1] - P[0, 0], P[1, 0] - P[0, 0]) @ N[0, 0]; grid(n, f"L50_rip{k}", P if f < 0 else P[:, ::-1], N=N if f < 0 else N[:, ::-1])
    P = np.array(RINGS); put("falls", n, place(np.c_[P[:, :2], np.full(len(P), .02)], 137.5 * np.arange(len(P)), np.c_[P[:, 2], P[:, 2], np.ones(len(P))]))
def buoys():
    """The row of lamps at the water line: heavy glass lenses in bronze, half a metre wide, on either side of the veil, looking up into it."""
    n = N_ + "buoy"; lathe(n, "bronze", [(.50, 0), (.58, .07), (.58, .15), (.46, .23), (.37, .25), (.37, .21)], 28); lathe(n, "bronze_dark", [(.37, .21), (.33, .18), (0, .18)], 20); lathe(n, "L40e", [(.20, .195), (0, .195)], 16); sphere(n, "L40e", .055, 12, 8, xf=T(0, 0, .345)); lathe(n, "g_clear", [(0, .225), (.33, .225), *[(.345 * np.cos(a), .25 + .27 * np.sin(a)) for a in np.linspace(0, np.pi / 2, 10)]], 28); tube(n, "brass", circle(.365, 28, .262), .012, 5, closed=True)
    x = np.arange(-178, 4, 9.0); x2 = np.arange(110, 180, 9.0); p = np.array([(v + 4.5, 8.6, 0) for v in x] + [(v, 8.6, 0) for v in x2] + [(v + 4.5, -1.5, 0) for v in np.r_[x, x2]]); d = np.hypot(p[:, None, 0] - np.array(RINGS)[None, :, 0], p[:, None, 1] - np.array(RINGS)[None, :, 1]) - 5.9 * np.array(RINGS)[None, :, 2]; put("falls", n, place(p[(d > .9).all(1)]))
KIND = dict(walk=(2, 3, 4, 6, 9, 10, 21, 22), stand=(0, 1, 5, 7, 8, 18, 19), rail=(12, 13), back=(14,), seat=(15, 16, 17), photo=(20,), quick=(23,))
def people():
    """The people of asset("crowd"), in pairs and small groups. Nobody appears twice within 25 m."""
    asset("crowd"); r = np.random.default_rng(77); add_ = lambda x, y, w, k, z=ZD: PEOPLE.append((np.array([x, y, z], float), w, k))
    def pair(x, y, w, k="stand"): a = np.radians(w); add_(x - .38 * np.cos(a), y - .38 * np.sin(a), w + r.uniform(35, 65), k); add_(x + .38 * np.cos(a), y + .38 * np.sin(a), w - r.uniform(35, 65), k)
    # along the inner rail of the ring: they lean and look at the water
    for i, a in enumerate(np.arange(0, 360, 19.0) + r.uniform(-4, 4, 19)):
        q = np.radians(a); c, s = np.cos(q), np.sin(q); d = RI - .06 + .35; abs(a - 180) > 4 and add_(BC[0] + d * c, BC[1] + d * s, a - 90, "rail")
        if i % 3 == 0: d = RI + .62; q = q + .82 / RI; add_(BC[0] + d * np.cos(q), BC[1] + d * np.sin(q), a - 90 + r.uniform(-40, 40), "stand")
    for a in np.arange(8, 368, 24.0) + r.uniform(-5, 5, 15): q = np.radians(a); d = r.uniform(RI + 1.6, RO - 1.7); add_(BC[0] + d * np.cos(q), BC[1] + d * np.sin(q), a + r.choice([0, 180]) + r.normal(0, 6), "walk")
    for a in (75, 205, 290): q = np.radians(a); d = RI + 1.9; pair(BC[0] + d * np.cos(q), BC[1] + d * np.sin(q), a + 90)
    # on the way through the arch
    for i, x in enumerate(np.r_[np.arange(-184, 12, 12.5), np.arange(106, 186, 12.5)]):
        x += r.uniform(-3, 3); s = r.choice([-1, 1])
        if i % 4 == 0: add_(x, BC[1] + 1.2 * s, 90 * s, "walk"); add_(x + .35, BC[1] + 1.2 * s - .75, 90 * s, "walk")
        elif i % 4 == 2: add_(x, BC[1] + 2.3 - .35, 180, "rail"); add_(x + 1.0, BC[1] + 1.55, 150, "stand")
        else: add_(x, BC[1] + r.uniform(.4, 1.6) * s, 90 * s + r.normal(0, 5), "walk")
    add_(-122, BC[1] - 1.9, 90, "quick")
    # on the landing stages
    for s in (-1, 1): y = BC[1] + s * (RO + (12 if s < 0 else 24)); pair(BC[0] - 4.2, y + s * 3.4, 20); pair(BC[0] + 3.4, y + s * 4.6, 200); add_(BC[0] + 7.4, y + s * 5.6, 0 if s < 0 else 180, "photo"); add_(BC[0] - 7.0, y + s * 5.4, 40, "stand"); add_(BC[0] + .6, y + s * 1.6, 0, "walk")
    out, no = [], 0
    for p, w, k in PEOPLE:
        near = {f for q, _, f in out if np.linalg.norm(p - q) < 25}; close = any(np.linalg.norm(p - q) < .55 for q, _, _ in out); free = [f for f in KIND[k] if f not in near]
        if not free or close: no += 1; continue
        cnt = [sum(f == g for _, _, g in out) for f in free]; m = min(cnt); out.append((p, w, int(r.choice([f for f, c in zip(free, cnt) if c == m]))))
    for f in sorted({f for _, _, f in out}): put("falls", f"crowd.p{f}", place([p for p, _, g in out if g == f], [w for _, w, g in out if g == f]))
    print(f"people: {len(out)}, left out {no}")
def build():
    global B
    PEOPLE.clear()
    ab = lambda k: tuple(float(1 + np.log(v) / .1 / 10) for v in k)      # colour left after 10 cm of glass
    material("falls_pale", kind="glass", ior=1.52, absorb=ab((.92, .978, .988)), dens=10.0); material("falls_crystal", kind="glass", ior=1.60, absorb=(.99, .99, .985), dens=.02); material("falls_water", kind="glass", ior=1.333, absorb=(1, 1, 1), dens=0.0)
    material("falls_foam", kind="pane", color=(.93, .96, .97), rough=0.0, ior=1.333, thru=.38)      # a drop smeared by its own speed and full of air: part of the light goes through, part is scattered
    material("falls_froth", kind="diel", color=(.80, .84, .86), rough=.35, ior=1.333); material("falls_cast", kind="diel", color=(.235, .130, .062), rough=.40, ior=1.75); material("falls_step", kind="diel", color=(.24, .235, .225), rough=.32, ior=1.5); material("falls_ivory", kind="diel", color=(.66, .63, .57), rough=.32, ior=1.5); material("falls_belly", kind="metal", color=(.46, .29, .15), rough=.36, edge=(1, .88, .74)); material("falls_floor", kind="diel", color=(.30, .43, .40), rough=.5, ior=1.5); material("falls_ring", kind="diel", color=(.84, .82, .77), rough=.5, ior=1.5)
    from palette import kelvin
    for g, K_ in enumerate((4700, 5000)): [material(f"L{w}{g}{l}", kind="emit", color=kelvin(K_), strength=q) for w, t_ in (("v", LIT), ("d", DROPLIT)) for l, q in t_.items()]      # the light of the veil: 213 mired, a little cooler (200) in the pale glass. The concert knows it by a colour below 230 mired
    [material("L50_" + k, kind="emit", color=kelvin(5000), strength=q) for k, q in dict(pod=75.0, ring=20.0, line=46.0, riser=5.0, rope0=10.0, rope1=7.0, drop=11.0, brim=14.0, dais=7.0, rip0=2.0, rip1=1.0, rip2=.5).items()]      # the lamps of the two falls: in the pods, in the gutters on the water, in the troughs under the pipes, in the columns of glass; and the rings on the lake
    [material("L35_" + k, kind="emit", color=MAT["L35a"]["color"], strength=q) for k, q in dict(a=40.0, b=42.0, c=54.0, d=80.0, low=28.0).items()]; material("L30_bind", kind="emit", color=MAT["L30f"]["color"], strength=24.0); material("L27_port", kind="emit", color=MAT["L27a"]["color"], strength=6.0)      # the bow burns from its crown down
    B = solve(); R_ = meander(); k = np.linspace(-1, 1, 55); S_ = B.L / 2 + (B.L / 2 - 9) * (k * .80 + .20 * np.sign(k) * np.abs(k) ** 2.2); print(f"bow {B.L:.0f} m long, top at x = {B.x[B.z.argmax()]:.1f}, rail {R_.s[-1]:.0f} m")
    top = B.s[B.z.argmax()]; S_[np.abs(S_ - top).argmin()] = top; GRIP = np.sort(np.r_[S_, top + np.array([-2.6, -1.3, 1.3, 2.6])]); bow(GRIP); hatches(GRIP); crescent(GRIP); bindings(np.setdiff1d(S_, [top])); bindings(top + np.array([-2.6, -1.3, 0, 1.3, 2.6]), name="grip", mat="falls_ivory"); ties(S_); ribs(R_); lines(); veil(R_); a, b = crest(); cabins(a, b, S_); spouts(R_); pool(); deck(); ringdeck(); paths(); bench(); feet(); ripples(); buoys(); people()
    view("far", [1.6, -1370, 91.6], [6, 0, 146], 84); view("mid", [-40, -300, 30], [4, 0, 140], 24); view("belly", [-40, -16, 280], [-24, 2, 291], 26); view("macro", [-37, -11.5, 206], [-35.2, -3, 205.2], 28); view("basin", [98, -92, 19], [54, 0, 24], 26)
    view("water", [55.5, -17, 15.5], [44.5, -5, 19.6], 32); view("joint", [-158, -26, 103], [-160, -11, 100], 35); view("grip", [-26, -14, 291], [-13, -3, 296.5], 40); view("foot", [-219, -36, 8.5], [-201, -6, 6.5], 26); view("station", [-213, -14.5, 3.3], [-203.5, 0, 4.4], 26)
    # the art director's cameras, and close ones
    view("i1", [-330, -1330, 91.6], [0, 0, 150], 45); view("i30", [-685, -1186, 91.6], [0, 0, 150], 45); view("i2", [57, -24, 6.5], [58, 8, 1.5], 24); view("i4", [-215, -34, 7], [-198, 0, 8], 24); view("i7", [57, -52, 2.9], [57, -20, 9], 24); view("i9", [52, -7, 14], [43, -5, 13], 30)
    view("pod", [53, -30, 21], [45, -5, 3], 30); view("spout", [36, -17, 29], [43, -5, 31.5], 35); view("near", [47, -37, 3.2], [44, -5, 9], 24); view("splash", [47, -14.5, 2.4], [43.5, -9, 1.5], 40); view("cast", [-209, -24, 3.0], [-201.5, -15.5, 3.4], 30); view("steps", [-214, -20, 2.4], [-209, -6, 1.2], 35)
    view("ripple", [-12, -14, 5.2], [-38, 4, 0], 28); view("inside", [25.6, -10.4, 2.85], [43, -5, 4.6], 26); view("crown", [-75, -38, 318], [-20, 0, 292], 28); view("cabin", [-175, 30, 165], [-137, 0, 150], 40); view("back", [60, 260, 50], [0, 0, 135], 24); view("main", [0, -1370, 91.6], [0, 0, 150], 25)
    view("mirror", [497.4, -453.1, 14], [28.7, 66.9, 2], 21); view("veil", [46.2, 186.7, 260], [-216.5, -1115.5, 20], 22)      # the city's cameras of the same names
