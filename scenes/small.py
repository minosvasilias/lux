"""The smallest useful scene, to copy from: 400 glass balls and brass rods on a wet floor, with 400 small lamps. Metres, Z up."""
from citykit import *
def build():
    SKY.update(horizon=[.004, .0065, .014], zenith=[.0008, .0014, .0034], ground=[.002, .002, .0025]); view("hero", [0, -9, 1.6], [0, 2, .9], 28)
    # meshes: the first argument is the mesh's name, the second its material (kit/palette.py)
    box("floor", "wetstone", [0, 0, -.05], [20000, 20000, .05])
    sphere("ball", "g_clear", .22, 64, 32); sphere("lamp", "L27g", .03, 16, 8); tube("rod", "brass", [[0, 0, 0], [0, 0, 1.0]], .012, 12)
    # an assembly is a list of copies: a lamp on a rod, a glass ball over it
    put("flower", "rod"); put("flower", "lamp", place([0, 0, 1.03])); put("flower", "ball", place([0, 0, 1.34]))
    # and the scene, named like the file, places 400 of them, each with its own brightness and colour
    r = np.random.default_rng(1); i = np.arange(400); a = i * 2.39996; d = .55 * np.sqrt(i + 1.0); p = np.c_[d * np.cos(a), d * np.sin(a) + 4, r.uniform(-.55, 0, 400)]; warm = r.uniform(0, 1, 400)[:, None]
    put("small", "floor"); put("small", "flower", place(p, r.uniform(0, 360, 400)), mood(r.uniform(.6, 1.6, 400), 1 + warm * [.1, -.15, -.35]))
