"""Shared display transform: linear EXR/PFM/NPY -> PNG, identical for every renderer. tone.py in out.png [--ev x] [--crop x y w h] [--scale k]"""
import sys, argparse, numpy as np, os
from PIL import Image
def load(p):
    if p.endswith(".npy"): return np.load(p).astype(np.float32)[..., :3]
    if p.endswith(".f32"):
        a = np.fromfile(p, np.float32); w, h = a[:2].astype(int); return a[2:].reshape(h, w, -1)[..., :3]
    import OpenEXR; f = OpenEXR.File(p); c = f.channels(); k = next(iter(c)); 
    if "RGB" in c or "RGBA" in c: return c.get("RGB", c.get("RGBA")).pixels[..., :3].astype(np.float32)
    g = lambda x: next(v.pixels for n, v in c.items() if n.split(".")[-1] == x); return np.dstack([g("R"), g("G"), g("B")]).astype(np.float32)
def agx(x, ev=0.0, look=1.22, sat=1.15):   # AgX (Troy Sobotka; polynomial fit by Benjamin Wrensch), punchy look
    x = np.maximum(x, 0) * 2.0 ** ev
    A = np.array([[.842479062253094, .0423282422610123, .0423756549057051], [.0784335999999992, .878468636469772, .0784336], [.0792237451477643, .0791661274605434, .879142973793104]]).T
    B = np.array([[1.19687900512017, -.0528968517574562, -.0529716355144438], [-.0980208811401368, 1.15190312990417, -.0980434501171241], [-.0990297440797205, -.0989611768448433, 1.15107367264116]]).T
    v = np.log2(np.maximum(x @ A.T, 1e-10)); v = np.clip((v + 12.47393) / (4.026069 + 12.47393), 0, 1); v2 = v * v; v4 = v2 * v2
    v = 15.5 * v4 * v2 - 40.14 * v4 * v + 31.96 * v4 - 6.868 * v2 * v + .4298 * v2 + .1191 * v - .00232
    v = np.maximum(v, 0) ** look; l = (v @ [.2126, .7152, .0722])[..., None]; v = l + (v - l) * sat; return np.clip(v @ B.T, 0, 1)
NIGHT = np.array([.74, 1.0, 1.62], np.float32); NIGHT = NIGHT / (NIGHT @ np.array([.2126, .7152, .0722], np.float32))      # white balance for lamplight, as a photographer sets it at night (about 3700 K): the city's pictures get it, whoever rendered them
def glare(x, k=.06, src=None, edge=False):   # what a real lens and eye add around bright things: k of the light spread by a few wide soft kernels (same for every renderer); src: the picture with its glints, if they are kept apart
    src = x if src is None else src
    h, w = x.shape[:2]; p = int(h * .36); q = np.pad(src, ((p, p), (p, p), (0, 0)), mode="edge" if edge else "constant")      # black around the picture: with its border repeated outwards, a lamp on the edge counted 6 times and one in a corner 100 times (edge=True: the old way, still in the live renderers of 25 December)
    F = np.fft.rfft2(q, axes=(0, 1)); fy = np.fft.fftfreq(q.shape[0])[:, None]; fx = np.fft.rfftfreq(q.shape[1])[None]; r2 = fy * fy + fx * fx
    K = sum(a * np.exp(-2 * np.pi ** 2 * r2 * (s * h) ** 2) for a, s in ((.45, .0022), (.30, .010), (.17, .035), (.08, .11))); return ((1 - k) * x + k * np.fft.irfft2(F * K[..., None], q.shape[:2], axes=(0, 1))[p:p + h, p:p + w]).astype(np.float32)
if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("i"); a.add_argument("o"); a.add_argument("--ev", type=float, default=0); a.add_argument("--crop", type=int, nargs=4); a.add_argument("--scale", type=float, default=1); a.add_argument("--glare", type=float, default=.06); a = a.parse_args(); im = np.nan_to_num(load(a.i)); g = os.path.splitext(a.i)[0] + ".glow" + os.path.splitext(a.i)[1]; im = glare(im, a.glare, load(g) if os.path.exists(g) else None) if a.glare else im
    if a.crop: x, y, w, h = a.crop; im = im[y:y + h, x:x + w]
    o = Image.fromarray((agx(im, a.ev) * 255 + .5).astype(np.uint8))
    if a.scale != 1: o = o.resize((int(o.width * a.scale), int(o.height * a.scale)), Image.LANCZOS if a.scale < 1 else Image.NEAREST)
    o.save(a.o); print(a.o, im.shape, "mean", im.mean((0, 1)), "p99.9", np.percentile(im, 99.9))
