"""Materials every part shares. Kinds: diel (matte body under a clear coat), metal, glass (solid, bends light), pane (a thin sheet: mirrors part of the light, lets the rest through), water (surface only), emit.
Colours are linear. rough is Blender's roughness. Glowing materials: L<kelvin/100><level>, for example L27d. One unit of brightness is 10 cd/m2."""
import numpy as np
D = lambda c, r=.5, ior=1.5, **k: dict(kind="diel", color=c, rough=r, ior=ior, **k)
M = lambda c, r=.3, e=(.95, .95, .95), **k: dict(kind="metal", color=c, rough=r, edge=e, **k)
P_ = lambda c, r=0.0, ior=1.5, thru=.95: dict(kind="pane", color=c, rough=r, ior=ior, thru=thru)
G = lambda ior=1.52, absorb=(1, 1, 1), dens=0.0, **k: dict(kind="glass", ior=ior, absorb=absorb, dens=dens, **k)
MAT = dict(
    # matte and polished
    white=D((.74, .73, .70), .45), pale=D((.55, .53, .49), .6), conc=D((.36, .35, .33), .75), conc_dark=D((.13, .13, .13), .7), slab=D((.30, .29, .28), .8), black=D((.012, .012, .013), .30, 1.6), charcoal=D((.035, .036, .040), .45),
    blackstone=D((.010, .011, .013), .06, 1.6), wetstone=D((.020, .021, .024), .12, 1.55), marble=D((.70, .68, .64), .12, 1.55), greenstone=D((.03, .075, .060), .10, 1.6), redclay=D((.30, .10, .055), .6), ceramic=D((.78, .77, .74), .10, 1.55), ceramic_blue=D((.03, .09, .16), .08, 1.55), celadon=D((.28, .42, .36), .09, 1.55),
    asphalt=D((.030, .030, .032), .55), asphalt_wet=D((.012, .012, .013), .14, 1.45), soil=D((.035, .024, .016), .9), moss=D((.030, .065, .014), .95, 1.35), leaf=D((.032, .085, .016), .42, 1.4), leaf_dark=D((.016, .050, .014), .38, 1.4), leaf_gold=D((.32, .17, .025), .5, 1.4), leaf_red=D((.24, .035, .018), .5, 1.4), blossom=D((.70, .42, .46), .6, 1.4), bark=D((.070, .050, .036), .85, 1.4),
    cedar=D((.30, .155, .070), .45), cedar_dark=D((.095, .046, .022), .4), fabric_warm=D((.42, .30, .20), .9, 1.35), fabric_dark=D((.030, .032, .042), .85, 1.35), fabric_red=D((.30, .025, .022), .85, 1.35), skin=D((.42, .24, .16), .45, 1.4), paint_white=D((.72, .72, .72), .12, 1.5), paint_dark=D((.018, .020, .026), .08, 1.5), paint_red=D((.32, .018, .014), .10, 1.5), rubber=D((.012, .012, .012), .7),
    # in the original city these are photographed surfaces (CC0 scans from Poly Haven); plain colours here, so that no pictures have to be downloaded
    oak=D((.30, .17, .085), .42), stone_fine=D((.36, .34, .31), .92, 1.45), floor_stone=D((.30, .28, .25), .55), brass_scan=M((.78, .57, .28), .36, (1, .93, .78)), copper_scan=M((.72, .40, .28), .34, (1, .85, .75)), plaster_scan=D((.62, .60, .56), .7, 1.45), stone_carve=D((.40, .38, .34), .92, 1.45),
    # metal
    steel=M((.56, .55, .54), .25), steel_sat=M((.50, .49, .48), .45), steel_dark=M((.12, .125, .135), .35, (.6, .6, .62)), alu=M((.80, .80, .81), .35), chrome=M((.93, .935, .95), 0.0, (.98, .98, .98)), mirror_sat=M((.90, .90, .92), .08, (.97, .97, .97)), bronze=M((.42, .24, .11), .32, (1, .86, .70)), bronze_dark=M((.14, .080, .042), .38, (.8, .66, .52)), brass=M((.78, .54, .22), .22, (1, .93, .78)), gold=M((1.0, .72, .30), .14, (1, .95, .82)), copper=M((.86, .42, .26), .24, (1, .85, .75)), rosegold=M((.90, .56, .44), .16, (1, .90, .84)),
    # facade glass: thin sheets. f_clear for shopfronts and rooms one looks into, f_neutral for offices, f_mirror and the tints for the great reflecting walls (about 14 to 30 % reflection head on)
    f_clear=P_((.93, .95, .94), 0, 1.5), f_neutral=P_((.60, .64, .64), 0, 2.2), f_mirror=P_((.30, .33, .34), 0, 3.0), f_blue=P_((.20, .34, .46), 0, 2.7), f_green=P_((.26, .46, .38), 0, 2.5), f_bronze=P_((.50, .34, .20), 0, 2.7), f_gold=P_((.62, .44, .14), 0, 3.2), f_rose=P_((.60, .30, .30), 0, 2.6), f_violet=P_((.36, .24, .55), 0, 2.6), f_black=P_((.050, .055, .060), 0, 2.4), f_frost=P_((.86, .88, .87), .25, 1.5, .25), f_milk=P_((.80, .79, .76), .3, 1.5, .03), paper=P_((.80, .72, .58), .7, 1.4, .02),
    # solid glass for the installations. g_prism, g_flint split light into colours
    g_clear=G(1.52), g_prism=G(1.52, (.99, .99, .985), .02, abbe=59), g_flint=G(1.66, (.99, .99, .985), .02, abbe=28), g_ice=G(1.50, (.72, .90, .96), .35), g_teal=G(1.52, (.08, .72, .68), 1.2), g_cobalt=G(1.53, (.05, .24, .88), 1.8), g_amber=G(1.53, (.95, .54, .06), 1.6), g_ruby=G(1.54, (.74, .03, .05), 1.4), g_rose=G(1.52, (.94, .46, .52), 1.0), g_violet=G(1.54, (.50, .20, .84), 1.4), g_emerald=G(1.58, (.05, .72, .30), 1.2), g_smoke=G(1.52, (.40, .40, .42), .8), g_opal=G(1.46, (.86, .92, 1.0), .5),
    water=dict(kind="water", color=(.55, .62, .60), rough=0.0, ior=1.333), sea=D((.0030, .0055, .0065), .015, 1.333))
# the same solid glass for things tens of metres across: absorption per metre far lower
for k in ("ice", "teal", "cobalt", "amber", "ruby", "rose", "violet", "emerald", "smoke", "opal"): MAT["big_" + k] = dict(MAT["g_" + k], dens=MAT["g_" + k]["dens"] * .12)
def kelvin(t):      # colour of a glowing body (CIE daylight-free Planck fit by Kim et al. 2002), linear sRGB, brightest channel 1
    t = float(t); x = (-.2661239e9 / t ** 3 - .2343589e6 / t ** 2 + .8776956e3 / t + .179910) if t < 4000 else (-3.0258469e9 / t ** 3 + 2.1070379e6 / t ** 2 + .2226347e3 / t + .240390); y = (-1.1063814 * x ** 3 - 1.34811020 * x ** 2 + 2.18555832 * x - .20219683) if t < 2222 else (-.9549476 * x ** 3 - 1.37418593 * x ** 2 + 2.09137015 * x - .16748867) if t < 4000 else (3.0817580 * x ** 3 - 5.87338670 * x ** 2 + 3.75112997 * x - .37001483)
    X = np.array([x / y, 1, (1 - x - y) / y]); c = np.array([[3.2406, -1.5372, -.4986], [-.9689, 1.8758, .0415], [.0557, -.2040, 1.0570]]) @ X; c = np.clip(c, .004, None); return tuple(float(v) for v in (c / c.max()).round(4))
LEVEL = dict(a=.3, b=.8, c=2.0, d=5.0, e=14.0, f=50.0, g=160.0, h=600.0, i=2500.0)      # a dim curtain, b lit wall, c bright home window, d office wall, e shop, f ceiling panel, g bright panel or sign, h lamp glass, i bare lamp
for K in (20, 22, 27, 30, 35, 40, 50, 65):
    for l, s in LEVEL.items(): MAT[f"L{K}{l}"] = dict(kind="emit", color=kelvin(K * 100), strength=s)
for n, c in dict(red=(1, .035, .012), amber=(1, .36, .03), rose=(1, .22, .30), teal=(.05, .85, .72), blue=(.06, .22, 1), violet=(.42, .10, 1), green=(.08, 1, .25)).items():
    for l, s in LEVEL.items(): MAT[f"L{n}_{l}"] = dict(kind="emit", color=c, strength=s)
for m in MAT.values():
    if "abbe" in m: m["disp"] = (m["ior"] - 1) / m["abbe"] / (1 / .4861 ** 2 - 1 / .6563 ** 2)
# six spectral bands (violet to red) for glass that splits light; each column sums to 1
BANDS = [[.06, 0, .38], [0, .08, .44], [0, .42, .16], [.10, .38, .02], [.42, .12, 0], [.42, 0, 0]]
