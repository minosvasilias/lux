"""A scene in Blender: reads a scene folder of citykit.export (P N U C T I .bin, geo.json, conf.json) and builds a scene that Cycles renders like lux does.
blender -b --python compare/cycles.py -- <scene folder> [--blend out.blend] [--out prefix] [--ext f32|exr] [--res 1920 1080] [--spp 256 | --time seconds]
   [--cams "name:x,y,z,tx,ty,tz,lens[,shift];name2:…"]   other cameras than the one in conf.json; every one is a picture <prefix>_<name>.<ext>
   [--preset ref|typical] [--denoise optix|oidn] [--adaptive t] [--clamp x] [--threshold x] [--seed n | n1,n2 (a picture each, <prefix>_<name>_s<n>)]
   [--inst one|per|obj]    copies as one cloud of points (default), one cloud per mesh, or one object per copy
   [--absorb auto|ray|volume] [--volumes n]   tinted glass: as a volume (exact, also around metal set into the glass, but start-up grows with copies x glass copies), or by the length of the ray that
                           reaches the inner side of the glass (free, exact for bodies with nothing inside but lamps; other things inside, like wires, stay untinted on one of the two ways). auto: volumes for the bodies that matter most from the cameras, up to n copies
                           (default: as many as add some 25 s to the start, so all of them in a scene of a few 10,000 copies), rays for the rest
   [--plainlamps]          faster shader for lamps that are closed bodies; only right if nothing reaches into them
   [--fog d]               another density for the haze box of conf.json
   [--series "t2:time=2,denoise=oidn;s4096:spp=4096,preset=ref,seed=1,cams=hero+air;…"]   many pictures from one start: every entry sets preset, spp, time, denoise, adaptive, clamp, threshold, seed (joined with +) and which
                           cameras, and becomes <prefix>_<entry>_<camera>.<ext>. Printed: the time of the whole call, and "tracing": from the first sample to the end, denoiser included, without handing the scene over
   [--serve file]          after that, every new line of this file is one more entry of --series (from one start, without building again); "quit" ends. Two more keys there: res=960x540, at=x+y+z+tx+ty+tz+lens+shift (another camera, its name is the entry's)
   [--load x.blend]        render a saved scene instead of building it
   [--tests "black=mat,mat only=emit|sky|sun plainlight oldior nomoods nosoak oldcoat lift=0 bounces=n diffuse=n"]   for comparisons with lux's options of the same name
Moods (lux.bin.mood: brightness, colour and lit windows per copy) become a small picture with one texel per lamp of the world, holding the same three bytes that lux computes; see moods().
Units, axes and materials as in kit/citykit.py. Glowing faces are black from behind, tint attributes only where a part has them."""
import bpy, sys, os, json, time, argparse, numpy as np
from mathutils import Vector
T0 = time.time(); a = argparse.ArgumentParser(); a.add_argument("scene"); a.add_argument("--blend"); a.add_argument("--load"); a.add_argument("--out"); a.add_argument("--ext", default="f32"); a.add_argument("--res", type=int, nargs=2, default=[1920, 1080]); a.add_argument("--spp", type=int, default=0); a.add_argument("--time", type=float, default=0.); a.add_argument("--cams"); a.add_argument("--preset", default="ref"); a.add_argument("--denoise"); a.add_argument("--adaptive", type=float, default=0.); a.add_argument("--clamp", type=float, default=-1.); a.add_argument("--threshold", type=float, default=-1.); a.add_argument("--seed", default="0"); a.add_argument("--inst", default="one"); a.add_argument("--absorb", default="auto"); a.add_argument("--volumes", type=int, default=0); a.add_argument("--tests", default=""); a.add_argument("--warm", action="store_true"); a.add_argument("--maxcopies", type=int, default=0); a.add_argument("--notree", action="store_true"); a.add_argument("--fog", type=float, default=-1); a.add_argument("--plainlamps", action="store_true"); a.add_argument("--series", default=""); a.add_argument("--serve")
a = a.parse_args(sys.argv[sys.argv.index("--") + 1:]); S = a.scene.rstrip("/"); TEST = dict(q.split("=") if "=" in q else (q, "1") for q in a.tests.split()); conf = json.load(open(S + "/conf.json"))
def say(*x): print(f"[city {time.time() - T0:7.2f} s]", *x, flush=True)
def rss(): return f"{int(open('/proc/self/statm').read().split()[1]) * 4096 / 2 ** 30:.2f} GB"
W1 = (161 / 255) ** 2 * 2.5, 128 / 255 * 2      # what "no tint" becomes after citykit.quant: colour x 0.9966, roughness x 1.0039. lux sees the same numbers

# ---------------------------------------------------------------- materials
imgs = {}; BRIGHT = set()
def img(name, data):
    if name not in imgs: i = imgs[name] = bpy.data.images.load(os.path.realpath(f"{S}/tex/{name}.png")); i.colorspace_settings.name = "Non-Color" if data else "sRGB"; i.alpha_mode = "CHANNEL_PACKED"
    return imgs[name]
def coat():
    """The share of light that a coat, a sheet or a leaf reflects, as one group for all materials: lux's coatF() (engine/lamps/common.cuh), step by step. A rough coat is many small mirrors, and the viewer sees mostly those that face
    them; the index is therefore looked up at the cosine of these facets (from roughness and view), not at the one of the average normal, which on matt bumpy things went up to a full mirror at the edges."""
    g = bpy.data.node_groups.get("coat")
    if g: return g
    g = bpy.data.node_groups.new("coat", "ShaderNodeTree"); L = g.links.new; g.interface.new_socket(name="Fac", in_out="OUTPUT", socket_type="NodeSocketFloat")
    for n, t in (("Normal", "NodeSocketVector"), ("Roughness", "NodeSocketFloat"), ("IOR", "NodeSocketFloat")): g.interface.new_socket(name=n, in_out="INPUT", socket_type=t)
    gi, go, geo = g.nodes.new("NodeGroupInput"), g.nodes.new("NodeGroupOutput"), g.nodes.new("ShaderNodeNewGeometry")
    def put(n, v):
        for i, q in enumerate(v):
            if isinstance(q, (int, float)): n.inputs[i].default_value = q
            else: L(q, n.inputs[i])
    def f(op, *v): n = g.nodes.new("ShaderNodeMath"); n.operation = op; put(n, v); return n.outputs[0]
    def vec(op, *v): n = g.nodes.new("ShaderNodeVectorMath"); n.operation = op; put(n, v); return n.outputs["Value" if op == "DOT_PRODUCT" else "Vector"]
    def scale(v, k): n = g.nodes.new("ShaderNodeVectorMath"); n.operation = "SCALE"; L(v, n.inputs[0]); L(k, n.inputs["Scale"]); return n.outputs["Vector"]
    add, sub, mul = (lambda *v: f("ADD", *v)), (lambda *v: f("SUBTRACT", *v)), (lambda *v: f("MULTIPLY", *v)); N, I, G = gi.outputs["Normal"], geo.outputs["Incoming"], geo.outputs["True Normal"]
    # the normal, lifted until its mirror ray leaves the surface: validNormal() in lux, ensure_valid_specular_reflection() in Cycles, which does it for the glossy lobe but not for the Fresnel node. Only its cosine is needed
    d, z, nz = vec("DOT_PRODUCT", N, I), vec("DOT_PRODUCT", G, I), vec("DOT_PRODUCT", N, G); th = f("MINIMUM", mul(z, .9), .01); x = vec("DOT_PRODUCT", I, vec("NORMALIZE", vec("SUBTRACT", N, scale(G, nz))))
    a = add(mul(x, x), mul(z, z)); b = add(a, mul(z, th)); t = add(z, th); q = f("SQRT", f("MAXIMUM", sub(mul(b, b), mul(a, mul(t, t))), 0)); z2 = f("MAXIMUM", f("DIVIDE", sub(b, mul(q, f("SIGN", x))), mul(a, 2)), 0)
    c = add(mul(x, f("SQRT", f("MAXIMUM", sub(1, z2), 0))), mul(z, f("SQRT", z2))); al = mul(gi.outputs["Roughness"], gi.outputs["Roughness"]); lift = mul(f("LESS_THAN", sub(mul(2, mul(d, nz)), z), th), f("GREATER_THAN", al, 1e-5)); c = add(d, mul(lift, sub(c, d)))
    a2 = mul(al, al); C = f("MINIMUM", f("SQRT", add(mul(mul(c, c), f("EXPONENT", mul(al, -2.221))), f("DIVIDE", mul(a2, .6108), add(add(a2, mul(al, 1.2725)), .1285)))), 1)      # below 1e-5 this is the plain cosine
    # the node takes a normal, not a cosine: one that stands at this cosine to the view, turned towards the surface's own (straight from above that direction is nothing, and C times the view alone has the same cosine)
    side = vec("NORMALIZE", vec("SUBTRACT", N, scale(I, d))); fr = g.nodes.new("ShaderNodeFresnel"); L(gi.outputs["IOR"], fr.inputs["IOR"]); L(vec("ADD", scale(I, C), scale(side, f("SQRT", f("MAXIMUM", sub(1, mul(C, C)), 0)))), fr.inputs["Normal"]); L(fr.outputs[0], go.inputs[0]); return g
def material(name, m, tint, vol=False, soak=False):      # tint: the part carries its own colour and roughness factors (attributes tint, rgh); else they are the constants W1
    mt = bpy.data.materials.new(name + ("" if tint else ".plain") + ((".closed" if m["kind"] == "emit" else ".vol") if vol else "") + (".soak" if soak else "")); mt.use_nodes = True; nt = mt.node_tree; nt.nodes.clear(); L = nt.links.new; k = m["kind"]
    def nd(t, **kw):
        n = nt.nodes.new(t)
        for q, v in kw.items(): setattr(n, q, v)
        return n
    def math(op, x, y, clamp=False):
        n = nd("ShaderNodeMath", operation=op, use_clamp=clamp)
        for i, v in enumerate((x, y)):
            if isinstance(v, (int, float)): n.inputs[i].default_value = v
            else: L(v, n.inputs[i])
        return n.outputs[0]
    def put(sock, v):      # a constant or a link
        if hasattr(v, "node"): L(v, sock)
        else: sock.default_value = (*v, 1) if isinstance(v, (tuple, list)) and len(v) == 3 and len(sock.default_value) == 4 else v
    out = nd("ShaderNodeOutputMaterial"); col = tuple(m.get("color", (1, 1, 1))); rough = m.get("rough", 0.0); normal = None; tinted = k in ("diel", "metal", "pane")
    if "tex" in m:
        uv = nd("ShaderNodeUVMap", uv_map="UV"); t = nd("ShaderNodeTexImage", image=img(m["tex"], False)); L(uv.outputs[0], t.inputs[0]); base, col = col, t.outputs[0]      # lux: texture x color x tint
        if m.get("nrm"): tn = nd("ShaderNodeTexImage", image=img(m["nrm"], True)); L(uv.outputs[0], tn.inputs[0]); nm = nd("ShaderNodeNormalMap", uv_map="UV"); L(tn.outputs[0], nm.inputs["Color"]); normal = nm.outputs[0]
    if tinted and (tint or not isinstance(col, tuple)):
        c0 = (1, 1, 1) if isinstance(col, tuple) else tuple(q * (1 if tint else W1[0]) for q in base)      # the constant part of a textured colour
        if not isinstance(col, tuple) and (not tint or min(c0) != 1 or max(c0) != 1): mu = nd("ShaderNodeVectorMath", operation="MULTIPLY"); put(mu.inputs[0], col); mu.inputs[1].default_value = c0; col = mu.outputs[0]
        if tint: mu = nd("ShaderNodeVectorMath", operation="MULTIPLY"); put(mu.inputs[0], col); vc = nd("ShaderNodeAttribute", attribute_name="tint"); L(vc.outputs["Vector"], mu.inputs[1]); col = mu.outputs[0]
    elif tinted: col = tuple(c * W1[0] for c in col)
    if tinted and name in BRIGHT:      # nothing gives back more light than it gets (lux: surface()). Between faces that touch, light grew from bounce to bounce, up to single dots of 2,550,000,000
        if isinstance(col, tuple): col = tuple(min(c, 1.) for c in col)
        else: mn = nd("ShaderNodeVectorMath", operation="MINIMUM"); put(mn.inputs[0], col); mn.inputs[1].default_value = (1, 1, 1); col = mn.outputs[0]
    if tinted and k != "pane":
        if tint: va = nd("ShaderNodeAttribute", attribute_name="rgh"); rough = math("MULTIPLY", va.outputs["Fac"], rough, True)
        else: rough = min(rough * W1[1], 1.0)
        if "tex" in m: rough = math("MULTIPLY", rough, t.outputs[1])
    def wire(b, r):
        put(b.inputs["Roughness"], r); normal is not None and L(normal, b.inputs["Normal"]); return b
    def fres(ior, r=0.0):      # r: roughness of a coat. A sheet or a solid surface reflects the same from both sides. The node inverts the index on back faces by itself, so there it gets the inverse; only water keeps Cycles' way (lux: iorOf)
        if k == "water" or "oldcoat" in TEST or not hasattr(r, "node") and r * r < 1e-5: f = nd("ShaderNodeFresnel")
        else: f = nd("ShaderNodeGroup", node_tree=coat()); put(f.inputs["Roughness"], r); normal is None and L(nd("ShaderNodeNewGeometry").outputs["Normal"], f.inputs["Normal"])
        f.inputs["IOR"].default_value = ior
        if k != "water" and "oldior" not in TEST: ma = nd("ShaderNodeMath", operation="MULTIPLY_ADD"); L(nd("ShaderNodeNewGeometry").outputs["Backfacing"], ma.inputs[0]); ma.inputs[1].default_value = 1 / ior - ior; ma.inputs[2].default_value = ior; L(ma.outputs[0], f.inputs["IOR"])
        normal is not None and L(normal, f.inputs["Normal"]); return f.outputs[0]
    def mix(f, x, y):
        q = nd("ShaderNodeMixShader"); put(q.inputs[0], f); x is not None and L(x.outputs[0], q.inputs[1]); y is not None and L(y.outputs[0], q.inputs[2]); return q
    def gloss(r): g = wire(nd("ShaderNodeBsdfAnisotropic", distribution="GGX"), r); g.inputs["Color"].default_value = (1, 1, 1, 1); return g
    if k == "diel": d = wire(nd("ShaderNodeBsdfDiffuse"), 0.0); put(d.inputs["Color"], col); L(mix(fres(m.get("ior", 1.5), rough), d, gloss(rough)).outputs[0], out.inputs[0])
    elif k == "metal": g = wire(nd("ShaderNodeBsdfMetallic", distribution="GGX", fresnel_type="F82"), rough); put(g.inputs["Base Color"], col); g.inputs["Edge Tint"].default_value = (*m.get("edge", (1, 1, 1)), 1); L(g.outputs[0], out.inputs[0])
    elif k == "pane":
        tr = nd("ShaderNodeBsdfTransparent"); tl = nd("ShaderNodeBsdfTranslucent"); put(tr.inputs[0], col); put(tl.inputs[0], col); normal is not None and L(normal, tl.inputs["Normal"]); L(mix(fres(m.get("ior", 1.5), m["rough"]), mix(m.get("thru", 0), tl, tr), gloss(m["rough"])).outputs[0], out.inputs[0])
    elif k == "water": tr = nd("ShaderNodeBsdfTransparent"); put(tr.inputs[0], col); L(mix(fres(m.get("ior", 1.5)), tr, gloss(0.0)).outputs[0], out.inputs[0])
    elif k == "glass":      # tint: what is left after the way inside the body, from the length of the ray that arrives at its inner side (the same law as a volume, without one: see --absorb)
        sig = np.array([(1 - c) * m.get("dens", 0) for c in m.get("absorb", (1, 1, 1))]); vol = vol and sig.max() > 0; disp = bool(m.get("disp")); tone = (1, 1, 1)
        if sig.max() > 0 and not vol:
            way = math("MULTIPLY", nd("ShaderNodeLightPath").outputs["Ray Length"], nd("ShaderNodeNewGeometry").outputs["Backfacing"]); p_ = nd("ShaderNodeVectorMath", operation="POWER"); p_.inputs[0].default_value = np.exp(-sig * (2 if disp else 1)); L(way, p_.inputs[1]); tone = p_.outputs[0]      # Principled takes the square root of its colour, and tints only what leaves: exact for one way through, short by the reflections inside
        if disp:      # Cycles' own dispersion: one wavelength per path
            g = nd("ShaderNodeBsdfPrincipled", distribution="GGX"); put(g.inputs["Base Color"], tone)
            for q, v in {"Metallic": 0, "Roughness": 0, "IOR": m.get("ior", 1.5), "Transmission Weight": 1, "Transmission Dispersion Scale": 1, "Transmission Dispersion Abbe Number": m["abbe"]}.items(): g.inputs[q].default_value = v
        else: g = nd("ShaderNodeBsdfGlass", distribution="GGX"); put(g.inputs["Color"], tone); g.inputs["Roughness"].default_value = 0; g.inputs["IOR"].default_value = m.get("ior", 1.5)
        L(g.outputs[0], out.inputs[0])
        if vol: v = nd("ShaderNodeVolumeAbsorption"); v.inputs["Color"].default_value = (*m["absorb"], 1); v.inputs["Density"].default_value = m["dens"]; L(v.outputs[0], out.inputs[1])
    elif k == "emit":      # black from behind, also when a mirror looks at it. As a mix of shaders, so that Cycles still knows the strength when it builds its light tree.
        # But such a mix is run for every light sample (rooms: 5.75 s instead of 3.91 s for 256 samples), so --plainlamps gives closed lamps the plain shader (vol). Wrong wherever something stands inside or passes through a lamp: it is then lit by the lamp's back (columns through the ring lamp at the waist of `lantern`: three times too bright)
        e = nd("ShaderNodeEmission"); e.inputs[0].default_value = (*m["color"], 1); e.inputs[1].default_value = m["strength"]; mt.cycles.emission_sampling = "FRONT"
        if tint:      # copies whose lamps have moods: factor = (byte / 128)^2 of this lamp, from the table of moods(). Texel: the copy's first one (attribute of the copy) plus the number of the lamp (attribute of the face)
            at = nd("ShaderNodeSeparateXYZ"); L(nd("ShaderNodeAttribute", attribute_name="lamps", attribute_type="INSTANCER").outputs["Vector"], at.inputs[0]); H = table.size[1]; uv = nd("ShaderNodeCombineXYZ"); L(math("MULTIPLY", math("ADD", at.outputs[0], nd("ShaderNodeAttribute", attribute_name="lamp").outputs["Fac"]), 1 / table.size[0]), uv.inputs[0]); L(at.outputs[1], uv.inputs[1])
            t = nd("ShaderNodeTexImage", image=table, interpolation="Closest", extension="EXTEND"); L(uv.outputs[0], t.inputs[0]); mean = sum(m["color"]) / 3; sq = nd("ShaderNodeVectorMath", operation="MULTIPLY"); L(t.outputs[0], sq.inputs[0]); L(t.outputs[0], sq.inputs[1]); mu = nd("ShaderNodeVectorMath", operation="MULTIPLY"); L(sq.outputs[0], mu.inputs[0]); mu.inputs[1].default_value = [c / mean * (255 / 128) ** 2 for c in m["color"]]
            L(mu.outputs[0], e.inputs[0]); e.inputs[1].default_value = m["strength"] * mean      # Cycles' light tree takes a linked colour for 1, so the lamp's power goes into the strength
        if soak:      # a lamp inside tinted glass whose tint comes from the length of rays: the glass only tints rays that arrive at its own inner side, so the last stretch, from the glass to the lamp, is tinted here (threads of light in the waterfall's rods: 5 % too bright without, 15 % in red)
            mean = sum(m["color"]) / 3; w = nd("ShaderNodeVectorMath", operation="SCALE"); L(nd("ShaderNodeAttribute", attribute_name="soak").outputs["Vector"], w.inputs[0]); L(nd("ShaderNodeLightPath").outputs["Ray Length"], w.inputs["Scale"]); p_ = nd("ShaderNodeVectorMath", operation="POWER"); p_.inputs[0].default_value = [np.exp(-1.0)] * 3; L(w.outputs[0], p_.inputs[1]); q = nd("ShaderNodeVectorMath", operation="MULTIPLY"); L(p_.outputs[0], q.inputs[0])
            if tint: L(mu.outputs[0], q.inputs[1])
            else: q.inputs[1].default_value = [c / mean for c in m["color"]]; e.inputs[1].default_value = m["strength"] * mean
            L(q.outputs[0], e.inputs[0])
        L((e if vol or "plainlight" in TEST else mix(nd("ShaderNodeNewGeometry").outputs["Backfacing"], e, None)).outputs[0], out.inputs[0])
    return mt

# ---------------------------------------------------------------- who is at home: lux.bin.mood, one number per copy (kit/citykit.py mood(); same decisions as moods() in engine/lamps/inst.h)
table = None
def white(x, y, z):      # Blender's White Noise in 3D, value output
    U = np.uint32; u = [np.ascontiguousarray(v, np.float32).view(U) for v in (x, y, z)]; r = lambda v, k: v << U(k) | v >> U(32 - k); s = U(0xdeadbeef + (3 << 2) + 13); a, b, c = u[0] + s, u[1] + s, u[2] + s
    c ^= b; c -= r(b, 14); a ^= c; a -= r(c, 11); b ^= a; b -= r(a, 25); c ^= b; c -= r(b, 16); a ^= c; a -= r(c, 4); b ^= a; b -= r(a, 14); c ^= b; c -= r(b, 24); return c.astype(np.float32) / np.float32(0xffffffff)
def moods(geo, P, T, I):
    """A factor for every lamp of every copy, as the three bytes lux uses, in one picture. Returns {mesh: number of its lamp for every face} and, for every copy, the place of its first lamp in the picture."""
    global table; f = S + "/lux.bin.mood"
    if not os.path.exists(f) or "nomoods" in TEST: return {}, None
    mood = np.fromfile(f, np.uint32); assert len(mood) == len(I), f"{f}: {len(mood)} numbers for {len(I)} copies"; F = np.float32; W = 4096; dec = lambda b: (b & 255).astype(F) ** 2 / F(16384); faces, at, blocks = {}, np.zeros((len(I), 3), F), []; x = y = close = asked = off = 0
    for i, m in enumerate(geo["meshes"]):
        mo = mood[m["i0"]:m["i0"] + m["ni"]]; ps = [geo["parts"][j] for j in m["parts"]]
        if (mo == 0xff808080).all() or not any("lights" in q and conf["mats"][q["mat"]]["kind"] == "emit" for q in ps): continue
        num, lamps = [], []
        for q in ps:      # numbered like packi.py does; pieces without area are no lamps
            if conf["mats"][q["mat"]]["kind"] != "emit": num.append(np.zeros(q["nt"], F)); continue
            tr = np.asarray(P[q["v0"]:q["v0"] + q["nv"]], np.float64)[T[q["t0"]:q["t0"] + q["nt"]]]; ar = np.linalg.norm(np.cross(tr[:, 1] - tr[:, 0], tr[:, 2] - tr[:, 0]) / 2, axis=1); k = 0
            for n in q["lights"]:
                w = ar[k:k + n]; A = w.sum(); num.append(np.full(n, len(lamps), F))
                if A > 1e-10: c = (tr[k:k + n].mean(1) * w[:, None]).sum(0) / A; lamps.append((*c, A, np.linalg.norm(tr[k:k + n].reshape(-1, 3) - c, axis=1).max()))
                k += n
        nl = len(lamps); W = max(W, nl); faces[i] = np.concatenate(num); l = np.array(lamps, F).reshape(-1, 5); win = l[:, 3] > F(.6) * l[:, 4] ** 2; g = np.stack([dec(mo), dec(mo >> 8), dec(mo >> 16)], 1)[:, None].repeat(nl, 1); occ = mo >> 24
        if (occ < 255).any() and win.any():
            a = np.flatnonzero(occ < 255); X = np.asarray(I[m["i0"]:m["i0"] + m["ni"]]).reshape(-1, 3, 4)[a].astype(np.float64); L = l[win]; c = (X[:, None, :, 0] * L[None, :, None, 0]).astype(F)
            for d in (1, 2): c = (X[:, None, :, d] * L[None, :, None, d] + c).astype(F)      # rounded like lux's fused multiply-adds, for lamps that sit right on the border of two rooms
            c = c + X[:, None, :, 3].astype(F); q = c / np.array([7, 7, 3.5], F); r = np.floor(q); close += int((np.abs(q - np.round(q)) < 2e-5 + 3e-7 * np.abs(q)).any(-1).sum()); asked += q[..., 0].size
            out = white(*np.moveaxis(r, -1, 0)) >= (occ[a] / F(255))[:, None]; b = F(.45) + F(1.35) * white(r[..., 0] + 5000, r[..., 1], r[..., 2]); t = white(r[..., 0], r[..., 1] + 5000, r[..., 2]) - F(.5); off += int(out.sum())
            v = g[np.ix_(a, np.flatnonzero(win))]; g[np.ix_(a, np.flatnonzero(win))] = np.where(out[..., None], v * F(.02), v * np.stack([b * (1 - F(.30) * t), b, b * (1 + F(.7) * t)], -1))
        blocks.append((i, np.clip(F(128) * np.sqrt(g) + F(.5), 0, 255).astype(np.uint8)))
    if not blocks: return {}, None
    W = 1 << int(np.ceil(np.log2(W))); places = []
    for i, g in blocks:      # copy after copy, a copy always in one row
        n, nl = g.shape[:2]; j = np.arange(n); first = (W - x) // nl; per = W // nl; row = np.where(j < first, y, y + 1 + (j - first) // per); col = np.where(j < first, x + j * nl, (j - first) % per * nl); x, y = int(col[-1]) + nl, int(row[-1]); places.append((row, col))
    H = y + 1; px = np.ones((H, W, 4), F)
    for (i, g), (row, col) in zip(blocks, places): m = geo["meshes"][i]; px[row[:, None], col[:, None] + np.arange(g.shape[1]), :3] = g / F(255); at[m["i0"]:m["i0"] + m["ni"]] = np.stack([col + .5, (row + .5) / H, np.ones(len(row))], 1)
    table = bpy.data.images.new("moods", W, H, alpha=True, float_buffer=False); table.colorspace_settings.name = "Non-Color"; table.alpha_mode = "CHANNEL_PACKED"; table.pixels.foreach_set(px.ravel()); table.update(); table.pack()
    say(f"moods: {sum(g.shape[0] * g.shape[1] for _, g in blocks):,} lamps of {sum(len(g) for _, g in blocks):,} copies in a picture of {W} x {H}; {asked:,} windows asked, {off:,} dark, {close:,} right on the border of two rooms"); return faces, at

# ---------------------------------------------------------------- geometry and copies
def build(sc):
    geo = json.load(open(S + "/geo.json")); rd = lambda n, t, k: np.memmap(f"{S}/{n}.bin", t, "r").reshape(-1, k); P, N, U, C, T, I = rd("P", np.float32, 3), rd("N", np.float32, 3), rd("U", np.float32, 2), rd("C", np.float32, 4), rd("T", np.int32, 3), rd("I", np.float32, 12); lampno, lamps = moods(geo, P, T, I)
    for q in geo["parts"]:      # which materials could go over 1 somewhere: colour x largest tint (the brightest spot of a texture counts as white)
        c = conf["mats"][q["mat"]]
        if c["kind"] in ("diel", "metal", "pane") and q["nv"] and q["mat"] not in BRIGHT and (np.asarray(C[q["v0"]:q["v0"] + q["nv"], :3]).max(0) * np.array(c.get("color", (1, 1, 1)))).max() > 1: BRIGHT.add(q["mat"])
    mats = {}; objs = []; plain = np.array([W1[0]] * 3 + [W1[1]], np.float32)
    def mat(name, tint, vol, soak=False):
        if (name, tint, vol, soak) not in mats: mats[name, tint, vol, soak] = material(name, conf["mats"][name], tint, vol, soak)
        return mats[name, tint, vol, soak]
    turn = np.linalg.qr(np.random.default_rng(5).normal(size=(3, 3)))[0]
    def soaked(ps):      # for the lamps of a mesh: how much the tinted glass they stand in absorbs per metre, for every face; nothing where they stand in air. Inside is where a ray crosses the glass an odd number of times
        out = {}
        for b in ps:
            c = conf["mats"][b["mat"]]; sig = np.array([(1 - q) * c.get("dens", 0) for q in c.get("absorb", (1, 1, 1))], np.float32)
            if c["kind"] != "glass" or sig.max() <= 0: continue
            f = (np.asarray(P[b["v0"]:b["v0"] + b["nv"]], np.float64) @ turn)[T[b["t0"]:b["t0"] + b["nt"]]]; e1, e2 = f[:, 1] - f[:, 0], f[:, 2] - f[:, 0]; det = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]; k = abs(det) > 1e-18; f, e1, e2, det = f[k], e1[k], e2[k], det[k]; lo, hi = f.min(1), f.max(1); o = np.argsort(lo[:, 0]); f, e1, e2, det, lo, hi = [v[o] for v in (f, e1, e2, det, lo, hi)]
            for i, q in enumerate(ps):
                if conf["mats"][q["mat"]]["kind"] != "emit" or not q.get("lights"): continue
                n = np.array(q["lights"]); at = np.concatenate([[0], np.cumsum(n)[:-1]]); x = (np.asarray(P[q["v0"]:q["v0"] + q["nv"]], np.float64) @ turn)[T[q["t0"]:q["t0"] + q["nt"]]].mean(1); ask = np.stack([at, at + n // 3, at + 2 * n // 3], 1); odd = np.zeros(ask.shape, bool); near = ((x[ask] >= lo.min(0)) & (x[ask] <= hi.max(0))).all(-1)
                for u, v in zip(*np.nonzero(near)):
                    y = x[ask[u, v]]; j = np.flatnonzero((lo[:np.searchsorted(lo[:, 0], y[0], "right"), 0] <= y[0])); j = j[(hi[j, 0] >= y[0]) & (lo[j, 1] <= y[1]) & (hi[j, 1] >= y[1]) & (hi[j, 2] >= y[2])]; d = y - f[j, 0]; r = (d[:, 0] * e2[j, 1] - d[:, 1] * e2[j, 0]) / det[j]; s = (e1[j, 0] * d[:, 1] - e1[j, 1] * d[:, 0]) / det[j]; odd[u, v] = ((r >= 0) & (s >= 0) & (r + s <= 1) & (f[j, 0, 2] + r * e1[j, 2] + s * e2[j, 2] > y[2])).sum() % 2
                w = odd.sum(1) >= 2
                if w.any(): out.setdefault(i, np.zeros((q["nt"], 3), np.float32))[np.repeat(w, n)] += sig
        return out
    wet = [0, 0]
    eyes = np.array([[float(v) for v in q.split(":")[1].split(",")[:3]] for q in a.cams.split(";") if q] if a.cams else [conf["cam"]["pos"]], np.float32); deep = []      # how much a tinted glass body absorbs across its size, in its largest copy, times how large its copies look from the cameras, per copy
    for i, m in enumerate(geo["meshes"]):
        d = 0; k = 1
        for q in (geo["parts"][j] for j in m["parts"]):
            c = conf["mats"][q["mat"]]
            if c["kind"] == "glass" and c.get("dens", 0) and c.get("disp"): k = 20      # the Principled node leaves reflections inside the glass untinted: by ray length this kind comes out 3 to 13 % too bright, others up to 2 % where bodies touch
            if c["kind"] == "glass" and c.get("dens", 0) and q["nv"]: p = P[q["v0"]:q["v0"] + q["nv"]]; d = max(d, c["dens"] * (1 - min(c.get("absorb", (1, 1, 1)))) * float(np.linalg.norm(p.max(0) - p.min(0))) * float(np.linalg.norm(I[m["i0"]:m["i0"] + m["ni"]].reshape(-1, 3, 4)[:, :, :3], axis=1).max()))
        if d > 0: x = np.asarray(I[m["i0"]:m["i0"] + m["ni"]]).reshape(-1, 3, 4); r2 = np.abs(np.linalg.det(x[:, :, :3])) ** (2 / 3) * float((p.max(0) - p.min(0)).max()) ** 2; deep.append((k * min(d, 1) * max(float((r2 / (r2 + ((x[:, :, 3] - e) ** 2).sum(1))).mean()) for e in eyes), i, m["ni"], d))
    solid = set(); left = {"ray": 0, "volume": 1 << 60, "auto": a.volumes or max(1000, int(1e10 / len(I)))}[a.absorb]
    for _, i, n, d in sorted(deep, reverse=True):      # as long as the number of copies stays small: Cycles compares every copy with every copy that holds a volume (2.7 ns each)
        if n <= left and (d > .02 or a.absorb == "volume"): solid.add(i); left -= n
    if deep: say(f"tinted glass: {len(solid)} of {len(deep)} meshes as volumes, {sum(q[2] for q in deep if q[1] in solid):,} of {sum(q[2] for q in deep):,} copies")
    def closed(q):      # does every edge of the part have a second triangle on its other side?
        t = T[q["t0"]:q["t0"] + q["nt"]]; w = np.unique(np.round(P[q["v0"]:q["v0"] + q["nv"]] * 1e5).astype(np.int64), axis=0, return_inverse=True)[1].ravel()[t].astype(np.int64); e = np.stack([w, np.roll(w, -1, 1)], -1).reshape(-1, 2); n = w.max() + 1
        return np.array_equal(np.sort(e[:, 0] * n + e[:, 1]), np.sort(e[:, 1] * n + e[:, 0]))
    def data(me, name, kind, dom, prop, v): q = me.attributes.get(name) or me.attributes.new(name, kind, dom); q.data.foreach_set(prop, np.ascontiguousarray(v).ravel())
    for i, m in enumerate(geo["meshes"]):      # one Blender mesh each, one material slot per part
        ps = [geo["parts"][j] for j in m["parts"]]; nv, nt = sum(q["nv"] for q in ps), sum(q["nt"] for q in ps); me = bpy.data.meshes.new(f"m{i:06d}"); me["name"] = m["name"]; me.vertices.add(nv); me.loops.add(nt * 3); me.polygons.add(nt); cat = lambda x, k: np.concatenate([x[q["v0"]:q["v0"] + q["nv"]] for q in ps]) if len(ps) > 1 else x[ps[0]["v0"]:ps[0]["v0"] + nv]
        off = np.cumsum([0] + [q["nv"] for q in ps]); t = np.concatenate([T[q["t0"]:q["t0"] + q["nt"]] + o for q, o in zip(ps, off)]).astype(np.int32); data(me, "position", "FLOAT_VECTOR", "POINT", "vector", cat(P, 3)); data(me, ".corner_vert", "INT", "CORNER", "value", t); me.polygons.foreach_set("loop_start", np.arange(0, nt * 3, 3, dtype=np.int32))
        c = cat(C, 4); tint = [bool((conf["mats"][q["mat"]]["kind"] in ("diel", "metal", "pane")) and (np.abs(c[o:o + q["nv"]] - plain) > 1e-5).any()) for q, o in zip(ps, off)]; moody = [i in lampno and conf["mats"][q["mat"]]["kind"] == "emit" for q in ps]; soak = {} if i in solid or "nosoak" in TEST else soaked(ps); [me.materials.append(mat(q["mat"], t_ or l_, a.plainlamps and closed(q) if conf["mats"][q["mat"]]["kind"] == "emit" else i in solid and conf["mats"][q["mat"]]["kind"] == "glass", j in soak)) for j, (q, t_, l_) in enumerate(zip(ps, tint, moody))]
        if soak: data(me, "soak", "FLOAT_VECTOR", "FACE", "vector", np.concatenate([soak.get(j, np.zeros((q["nt"], 3), np.float32)) for j, q in enumerate(ps)])); wet[0] += 1; wet[1] += m["ni"]
        if i in lampno: data(me, "lamp", "FLOAT", "FACE", "value", lampno[i])
        if len(ps) > 1: data(me, "material_index", "INT", "FACE", "value", np.repeat(np.arange(len(ps), dtype=np.int32), [q["nt"] for q in ps]))
        if any(tint): data(me, "tint", "FLOAT_VECTOR", "POINT", "vector", c[:, :3]); data(me, "rgh", "FLOAT", "POINT", "value", c[:, 3])
        if any("tex" in conf["mats"][q["mat"]] for q in ps): u = np.concatenate([U[q["v0"]:q["v0"] + q["nv"]] / conf["mats"][q["mat"]].get("size", 1.0) for q in ps]).astype(np.float32); me.uv_layers.new(name="UV"); data(me, "UV", "FLOAT2", "CORNER", "vector", u[t.ravel()])
        data(me, "custom_normal", "FLOAT_VECTOR", "POINT", "vector", cat(N, 3))      # free normals per point: exact, and no edges needed
        objs.append(bpy.data.objects.new(me.name, me))
    if wet[0]: say(f"lamps inside tinted glass that is tinted by the length of rays: {wet[0]} meshes, {wet[1]:,} copies")
    say(f"{len(objs)} meshes, {len(T):,} triangles, {len(mats)} materials, memory {rss()}"); lib = bpy.data.collections.new("kit"); [lib.objects.link(o) for o in objs]; rng = [(m["i0"], m["ni"]) for m in geo["meshes"]]
    if a.inst == "obj":      # one object per copy
        from mathutils import Matrix; col = sc.collection.objects
        for o, (i0, n) in zip(objs, rng):
            for j, x in enumerate(I[i0:i0 + n].reshape(-1, 3, 4).tolist(), i0): q = bpy.data.objects.new(o.name, o.data); q.matrix_world = Matrix(x + [[0, 0, 0, 1]]); col.link(q); lamps is not None and q.__setitem__("lamps", lamps[j].tolist())
    else:
        M = np.zeros((len(I), 4, 4), np.float32); M[:, :, :3] = np.asarray(I).reshape(-1, 3, 4).transpose(0, 2, 1); M[:, 3, 3] = 1; which = np.repeat(np.arange(len(objs), dtype=np.int32), [n for _, n in rng])      # M: columns first, as Blender stores matrices
        def cloud(name, m, idx, src, la):
            me = bpy.data.meshes.new(name); me.vertices.add(len(m)); data(me, "position", "FLOAT_VECTOR", "POINT", "vector", m[:, 3, :3]); data(me, "place", "FLOAT4X4", "POINT", "value", m)
            if idx is not None: data(me, "which", "INT", "POINT", "value", idx)
            if la is not None: data(me, "lamps", "FLOAT_VECTOR", "POINT", "vector", la)
            o = bpy.data.objects.new(name, me); sc.collection.objects.link(o); g = bpy.data.node_groups.new(name, "GeometryNodeTree"); g.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry"); g.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry"); nn, L = g.nodes.new, g.links.new
            gi, go, ip, st, na = nn("NodeGroupInput"), nn("NodeGroupOutput"), nn("GeometryNodeInstanceOnPoints"), nn("GeometryNodeSetInstanceTransform"), nn("GeometryNodeInputNamedAttribute"); na.data_type = "FLOAT4X4"; na.inputs["Name"].default_value = "place"
            if idx is None: ob = nn("GeometryNodeObjectInfo"); ob.inputs["Object"].default_value = src; ob.inputs["As Instance"].default_value = True; L(ob.outputs["Geometry"], ip.inputs["Instance"])
            else: ci = nn("GeometryNodeCollectionInfo"); ci.inputs["Collection"].default_value = src; ci.inputs["Separate Children"].default_value = True; ci.inputs["Reset Children"].default_value = True; ip.inputs["Pick Instance"].default_value = True; ni = nn("GeometryNodeInputNamedAttribute"); ni.data_type = "INT"; ni.inputs["Name"].default_value = "which"; L(ci.outputs[0], ip.inputs["Instance"]); L(ni.outputs[0], ip.inputs["Instance Index"])
            L(gi.outputs[0], ip.inputs["Points"]); L(ip.outputs[0], st.inputs["Instances"]); L(na.outputs[0], st.inputs["Transform"]); L(st.outputs[0], go.inputs[0]); o.modifiers.new("copies", "NODES").node_group = g
        if a.inst == "one": cloud("copies", M, which, lib, lamps)
        else: [cloud("c" + o.name, M[i0:i0 + n], None, o, None if lamps is None else lamps[i0:i0 + n]) for o, (i0, n) in zip(objs, rng)]
    say(f"{len(I):,} copies ({a.inst}), memory {rss()}")

# ---------------------------------------------------------------- sky, sun, haze, camera
def surroundings(sc):
    f = conf["fog"]
    if a.fog >= 0: f["density"] = a.fog
    lo, hi = np.array(f["lo"]), np.array(f["hi"])
    if f["density"] > 0: bpy.ops.mesh.primitive_cube_add(size=1, location=(lo + hi) / 2); o = bpy.context.object; o.scale = hi - lo; o.name = "fog"; m = bpy.data.materials.new("fog"); m.use_nodes = True; nt = m.node_tree; nt.nodes.clear(); ou = nt.nodes.new("ShaderNodeOutputMaterial"); v = nt.nodes.new("ShaderNodeVolumeScatter"); v.inputs["Color"].default_value = (*f["color"], 1); v.inputs["Density"].default_value = f["density"]; v.inputs["Anisotropy"].default_value = 0; nt.links.new(v.outputs[0], ou.inputs[1]); o.data.materials.append(m)
    s = conf["sun"]; e = np.array(s["irr"], float)
    if e.max() > 0: l = bpy.data.lights.new("sun", "SUN"); l.energy = float(e.max()); l.color = e / e.max(); l.angle = np.radians(s["angle"]); o = bpy.data.objects.new("sun", l); o.rotation_euler = Vector(s["dir"]).to_track_quat("-Z", "Y").to_euler(); sc.collection.objects.link(o)
    w = bpy.data.worlds.new("sky"); sc.world = w; w.use_nodes = True; nt = w.node_tree; nt.nodes.clear(); L = nt.links.new; k = conf["sky"]
    def n(t, op=None, **ins):
        q = nt.nodes.new(t)
        if op: q.operation = op
        for i, v in ins.items(): i = int(i[1:]); (L(v, q.inputs[i]) if hasattr(v, "node") else setattr(q.inputs[i], "default_value", v))
        return q
    def vmix(fac, x, y):
        m = n("ShaderNodeMix"); m.data_type = "VECTOR"; m.clamp_factor = True; vs = [i for i in m.inputs if i.type == "VECTOR"]; L(fac, m.inputs[0])
        for i, v in zip(vs[1:3], (x, y)): (L(v, i) if hasattr(v, "node") else setattr(i, "default_value", v))      # vs[0] is the vector factor
        return [o for o in m.outputs if o.type == "VECTOR"][0]
    d = n("ShaderNodeTexCoord").outputs["Generated"]; z = n("ShaderNodeSeparateXYZ", _0=d).outputs[2]; r = n("ShaderNodeMath", "POWER", _0=n("ShaderNodeMath", "MAXIMUM", _0=z, _1=0.0).outputs[0], _1=.5).outputs[0]; c = vmix(n("ShaderNodeMath", "GREATER_THAN", _0=z, _1=0.0).outputs[0], k["ground"], vmix(r, k["horizon"], k["zenith"]))
    g = n("ShaderNodeVectorMath", "DOT_PRODUCT", _0=d, _1=k["glow"]).outputs["Value"]; g = n("ShaderNodeMath", "POWER", _0=n("ShaderNodeMath", "MAXIMUM", _0=g, _1=0.0).outputs[0], _1=k["glow_p"]).outputs[0]; g = n("ShaderNodeMath", "MULTIPLY_ADD", _0=g, _1=k["glow_k"], _2=1.0).outputs[0]; b = n("ShaderNodeBackground", _0=c, _1=g); L(b.outputs[0], n("ShaderNodeOutputWorld").inputs[0])
    cam = bpy.data.cameras.new("cam"); cam.sensor_width = 36; cam.sensor_fit = "HORIZONTAL"; cam.clip_start = .01; cam.clip_end = 60000; o = bpy.data.objects.new("cam", cam); sc.collection.objects.link(o); sc.camera = o; c = conf["cam"]; aim(sc, [*c["pos"], *c["target"], c["lens"], c["shift_y"]])
def aim(sc, c): o = sc.camera; o.location = c[:3]; o.rotation_euler = (Vector(c[3:6]) - Vector(c[:3])).to_track_quat("-Z", "Y").to_euler(); o.data.lens = c[6]; o.data.shift_y = c[7] if len(c) > 7 else 0.0

# ---------------------------------------------------------------- render settings
def settings(sc):
    if sc.render.engine != "CYCLES": sc.render.engine = "CYCLES"      # set again, it throws away the scene that Cycles keeps
    cy = sc.cycles; cy.device = "GPU"; ref = a.preset == "ref"; cy.samples = a.spp or (1 << 20 if a.time else 64); cy.time_limit = a.time; cy.use_adaptive_sampling = a.adaptive > 0; cy.adaptive_threshold = a.adaptive; cy.seed = int(a.seed.split(",")[0]); cy.use_light_tree = not a.notree
    n = 64 if ref else 16; cy.max_bounces = n; cy.diffuse_bounces = n if ref else 4; cy.glossy_bounces = n if ref else 6; cy.transmission_bounces = n; cy.volume_bounces = n if ref else 2; cy.transparent_max_bounces = 64 if ref else 32; cy.caustics_reflective = cy.caustics_refractive = True; cy.blur_glossy = 0 if ref else 1; cy.sample_clamp_direct = 0; cy.sample_clamp_indirect = a.clamp if a.clamp >= 0 else 0 if ref else 10
    cy.light_sampling_threshold = a.threshold if a.threshold >= 0 else 0 if ref else .01; cy.use_denoising = bool(a.denoise)
    if a.denoise: cy.denoiser = {"optix": "OPTIX", "oidn": "OPENIMAGEDENOISE"}[a.denoise]; cy.denoising_input_passes = "RGB_ALBEDO_NORMAL"; cy.denoising_use_gpu = True
    r = sc.render; r.resolution_x, r.resolution_y = a.res; r.resolution_percentage = 100; r.use_persistent_data = True; cy.use_auto_tile = False; cy.pixel_filter_type = "BLACKMAN_HARRIS"; cy.filter_width = 1.5; r.image_settings.media_type = "IMAGE"; r.image_settings.file_format = "OPEN_EXR"; r.image_settings.color_mode = "RGB"; r.image_settings.color_depth = "32"; r.image_settings.exr_codec = "ZIP"; sc.view_settings.view_transform = "Raw"
def tests(sc):
    for k in TEST.get("black", "").split(","):
        for m in bpy.data.materials:
            if k and m.name.split(".")[0] == k: t = m.node_tree; t.nodes.clear(); d = t.nodes.new("ShaderNodeBsdfDiffuse"); d.inputs[0].default_value = (0, 0, 0, 1); t.links.new(d.outputs[0], t.nodes.new("ShaderNodeOutputMaterial").inputs[0]); m.cycles.emission_sampling = "NONE"
    if "lift" in TEST:      # Cycles' lifting of shadow rays on curved, coarse shapes (0.1 is its default). lux moves the rays to lamps and sun in the same way (shadowFrom), so leave it alone at night; rays to the sky it does not move, so scenes with nothing but sky need lift=0
        for o in bpy.data.objects: o.shadow_terminator_geometry_offset = float(TEST["lift"])      # not the property of the same name under o.cycles: that one does nothing
    if "diffuse" in TEST: sc.cycles.diffuse_bounces = int(TEST["diffuse"])      # like lux's dmax
    if "bounces" in TEST: [setattr(sc.cycles, q, int(TEST["bounces"])) for q in ("max_bounces", "diffuse_bounces", "glossy_bounces", "transmission_bounces")]
    if TEST.get("only", "sky") != "sky": [t.links.remove(l) for t in [sc.world.node_tree] for q in t.nodes if q.type == "BACKGROUND" for l in list(q.inputs[1].links) + list(q.inputs[0].links)]; [setattr(q.inputs[1], "default_value", 0) for q in sc.world.node_tree.nodes if q.type == "BACKGROUND"]
    if TEST.get("only", "emit") != "emit":
        for m in bpy.data.materials:
            for q in m.node_tree.nodes if m.node_tree else []:
                if q.type == "EMISSION": q.inputs[1].default_value = 0; m.cycles.emission_sampling = "NONE"
    if TEST.get("only", "sun") != "sun" and "sun" in bpy.data.objects: bpy.data.objects["sun"].hide_render = True
def to_f32(exr, out):
    import OpenImageIO as oiio
    x = oiio.ImageBuf(exr).get_pixels(oiio.FLOAT)[..., :3]; h, w = x.shape[:2]; f = open(out, "wb"); np.array([w, h], np.float32).tofile(f); x.astype(np.float32).tofile(f); f.close(); os.remove(exr); return x
if a.load: bpy.ops.wm.open_mainfile(filepath=os.path.abspath(a.load)); sc = bpy.context.scene; say("loaded", a.load, f"{os.path.getsize(a.load) / 2 ** 30:.2f} GB, memory {rss()}")
else: bpy.ops.wm.read_factory_settings(use_empty=True); sc = bpy.context.scene; build(sc); surroundings(sc)
settings(sc); tests(sc)
if a.blend: bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath(a.blend), compress=False); say(f"saved {a.blend}, {os.path.getsize(a.blend) / 2 ** 30:.2f} GB")
if a.out:
    cams = [(q.split(":")[0], [float(v) for v in q.split(":")[1].split(",")]) for q in a.cams.split(";") if q] if a.cams else [("", None)]
    if a.warm: n, l = sc.cycles.samples, sc.cycles.time_limit; sc.cycles.samples = 1; sc.cycles.time_limit = 0; t = time.time(); bpy.ops.render.render(write_still=False); say(f"first picture with 1 sample, everything included: {time.time() - t:.2f} s, memory {rss()}"); sc.cycles.samples = n; sc.cycles.time_limit = l; sc.cycles.use_denoising = sc.cycles.use_denoising; sc.frame_set(sc.frame_current + 1)
    # Between pictures: update_tag() makes Cycles build the whole scene again (four minutes in the city). A new frame does not, and setting the denoiser switch, even to what it was, makes Blender look at the changed settings.
    # When the first sample starts, so that handing the scene over again does not count as rendering
    T1 = [0.0]; done = [0]; import re
    def stats(*x):
        for q in x:
            if isinstance(q, str) and "Sample" in q:
                if not T1[0]: T1[0] = time.time()
                m = re.search(r"Sample (\d+)", q); done[0] = int(m[1]) if m else done[0]
            if isinstance(q, str) and os.environ.get("RACELOG"): print(f"      {time.time() - T0:.3f}", q[-160:], flush=True)
    bpy.app.handlers.render_stats.append(stats); base = {k: getattr(a, k) for k in ("preset", "spp", "time", "denoise", "adaptive", "clamp", "threshold", "seed")}
    jobs = [(q.split(":")[0], dict(kv.split("=") for kv in q.split(":")[1].split(",") if kv)) for q in a.series.split(";") if q] or [("", {})]
    def more():
        yield from (jobs if a.series or not a.serve else [])
        at = 0
        while a.serve:
            q = open(a.serve).read() if os.path.exists(a.serve) else ""; e = q.rfind("\n") + 1; new = q[at:e]; at = max(at, e)
            for l in new.split("\n"):
                if l.strip() == "quit": return
                if l.strip(): yield l.split(":")[0], dict(kv.split("=") for kv in l.strip().split(":")[1].split(",") if kv)
            if not new: time.sleep(.3)
    def one(tag, kv):
        if "res" in kv: a.res = [int(q) for q in kv["res"].split("x")]
        for k, v in base.items(): setattr(a, k, type(v)(kv[k].replace("+", ",")) if k in kv and v is not None else kv.get(k, v))
        if a.denoise in ("", "none"): a.denoise = None
        if "time" in kv and "spp" not in kv: a.spp = 0
        settings(sc); seeds = [int(q) for q in a.seed.split(",")]
        for n, c in ([("", [float(q) for q in kv["at"].split("+")])] if "at" in kv else cams):
            if "cams" in kv and n not in kv["cams"].split("+"): continue
            if c: aim(sc, c)
            for e in seeds:
                sc.cycles.seed = e; f = os.path.abspath(a.out) + (f"_{tag}" if tag else "") + (f"_{n}" if n else "") + (f"_s{e}" if len(seeds) > 1 else ""); sc.render.filepath = f + ".exr"; sc.render.use_file_extension = False; sc.cycles.use_denoising = sc.cycles.use_denoising; sc.frame_set(sc.frame_current + 1); T1[0] = 0.0; done[0] = 0; t = time.time(); bpy.ops.render.render(write_still=False); t1 = time.time(); t = t1 - t; bpy.data.images["Render Result"].save_render(f + ".exr", scene=sc)      # writing the file is not rendering
                if a.ext == "f32": x = to_f32(f + ".exr", f + ".f32"); m = f"mean {x.mean():.5f}"
                else: m = ""
                say(f"{f}.{a.ext} {a.res[0]}x{a.res[1]} {sc.cycles.samples} spp {t:.2f} s, tracing {t1 - T1[0] if T1[0] else -1:.3f} s, last sample seen {done[0]}, memory {rss()} {m}")
    for tag, kv in more():
        try: one(tag, kv)
        except Exception as e:      # a slip in one order must not cost the loaded city
            if not a.serve: raise
            say("order failed:", tag, kv, repr(e))
