// Data of the rival renderer (wild=1; order of work in live_wild.h), shared by host, kernels and ray programs.
#pragma once
#include <stdint.h>
struct WWQ { float3 o, d, T; float path, cone, u; uint32_t r, fl, px; float lam, al, fd; uint32_t ix; uint32_t gv, gn, gs; float gp; };      // 88 bytes: a path that goes on after the first surface; gv to gp: the highlight it left by (WP)
struct WRec { float3 p; uint32_t cell, n, own, med; };      // 28 bytes (med in all of these: absorption of the coloured glass or water the place stands in, as rgbe; 0: air): a matte point a camera path ended on. It asks for light, and what it gets belongs to its cell
struct LGlow { float3 c; float ext; float3 n; float round; float3 e; float bulb; };      // a lamp as a cone sees it: middle, reach, area times normal, light; bulb: radius of the solid glass around it, 0: none (wbulb)
struct ZS { float3 o; float t; float3 d; uint32_t px; float3 f; float l; };      // 48 bytes: a shadow ray that waits (live_wildw.cuh)
struct ZD { float3 o; uint32_t px; float3 d; float pb; float3 T; uint32_t n, r, side; float lam; uint32_t med; };      // 64 bytes: a ray for the surroundings of a matte place
struct ZP { float3 p; uint32_t px; float3 T; float lam; uint32_t ng, ns, n, r, look, prim, inst; float u, v; uint32_t side, med; };      // 76 bytes: a matte place that waits for its lamp
struct ZG { float3 p; uint32_t px; float3 T; float lam; uint32_t ng, ns, nv, wo, r, look, prim, inst; float u, v, al; uint32_t mat; float3 col; uint32_t med; };      // 96 bytes: a highlight that waits for its lamp
struct ZK { float3 o; float t; float3 d; float rb; float3 T; float a; uint32_t n, px, r; float lam; };      // 64 bytes: a cone that is to collect lamps
struct ZH { float t; uint32_t prim, inst; float u, v; };      // 20 bytes: what a ray met, for the program that goes on from there
struct WLook { uint32_t px, pos; float3 v; };      // pos: place in the pixel's filter, two numbers of 10 bits into Params::bh
struct WildP { int gmis, bulbk; uint* nbulb; float bulbmax; int ltest, lmax; float lgo, leps, dark0;      // dark0: over ground darker than this the coat is looked at more often than it reflects (coatOdds)
 
  uint *lsee, *ln; uint2* ldraw; uint lcap; uint4* reach; uint2* sees; float reachlo, crb, wcoat; int level, hzmiss, count;      // how far light gets, per node of the lamp tree: live_ltree.cuh
 
  ZH* zh; int seen;
  ZG* zg; ZK* zk; uint32_t gcap, kcap; ZP* zp; uint32_t pcap; ZS* zs; ZD* zd; uint32_t *zm, *zn, zcap, dcap; float zdim, zlow, znear; int mlamp2, nl, nd, nlook, evenmost;      // lists of live_wildw.cuh; zn: how many are in zs, zd, zm
  LGlow* glow; OptixTraversableHandle fat[4]; uint32_t* fid[4]; float fr[4], mwide, mdot0, mdot1, fside, fgrow, bcone, rcone, gmin, curve, gshare, cshare, bshare, lampshare; int mlamp, mgloss, mpoint, clev, ser, gsplit; int fshade, cone;      // lamps in mirrors and behind glass, collected by cones (mwide: radius in pixels)
  WWQ* q; uint32_t* qn; uint32_t qcap;
  float4* lamp;      // the layer of small lamps, drawn from the list of lamps
  float4* bent;      // what comes by way of mirrors and glass, and what matte places looked for themselves: the noisy part, the only one that goes through the denoiser. Null: all in accum
  float4* over;      // what was cut off at lclamp, so that wildBack knows about it
  float hzsoft, nclamp;      // haze: inside this many cell widths of a lamp its glow is evened out, with nothing lost. nclamp: most light one aimed ray may bring to a cell or patch
  float4 *lcam, *half; uint32_t *plist, *done;      // half: every second look only (all its light), to see how noisy a pixel is. plist: which pixels get another P.spp looks (low 23 bits: pixel, high 9: which group of looks), done: looks they had before
  float spot;      // share of matte places that look for their light themselves (one lamp, one ray) instead of asking the patch; places without a patch always do
  float thin, tlong, trays;      // strips of light narrower than thin pixels and up to tlong pixels long to either side are drawn too, with trays rays for each pixel of their length
  int coat, coatrr, mgnear;      // mgnear: lamps looked at for a highlight on a coat nearer than coatfar (else mgloss): wet paving at a flat angle shines in so narrow a cone that two rarely hold one inside it
  float coatal, coatps, coatfar;      // coatrr: from which hit on faint rays that left rough metal end by chance.
      // what surroundings give back. 0: everything evenly; 1: evenly, but a rough coat only as much as in exact mode (coatK); 4: and rough metal throws light in its own direction; 3: coats too (zcoat); 2: coats, not metal. coatal: at least this wide
  WLook* zl; uint32_t *zln, zlcap;      // looks that saw a lamp straight, for wildSplat. No room (0): they count for their own pixel only
  float calmF;      // calm: the denoiser is told what a pane mirrors only when it mirrors more than this share, else the pane itself
  int calm;      // 1: what the denoiser is told about panes does not depend on chance (zsee)
  float farhit;      // from how far on hit points are made from the corners of the triangle (common.cuh)
  float small; int lrays; int apart;      // lamps whose extent looks smaller than this many pixels (radius) are drawn; rays per lamp (and per pixel it covers); apart: larger lamps seen straight go into a layer of their own, lcam, one sum per pixel like accum
  float gloss;      // rough metal and rough coats aim at lamps that look narrower than this many times their highlight's width (alpha); wider ones are left to the reflected ray. 0: all left to the ray
  float rspec, rspecF, go; int rr; float marchN;
  WRec* rec; uint32_t* rn; uint32_t rcap; uint32_t* cn;      // cn: how many records a cell has
  int dbg, even;      // even: the first surface chooses its lamp and its rays with numbers spread evenly over the looks of a pixel and its neighbours
  int light;      // 1: matte hits leave requests (WRec)
  float rough;      // for bounced light, metal at least this rough (alpha) reflects a blurred world
  uint32_t* clist;
  float* hzw; const uint32_t* hzlist;      // haze by need: how much of each haze cell the first looks see, and which cells get rays (cell: 20 bits, eight rays each, number of the eight: 6 bits, how many eights the cell gets - 1: 6 bits; a cell nobody saw gets hzfew rays)
  int hzfew;      // rays for haze cells out of view (0: as many as for the others)
  int visits;      // coarse cells one starting path visits
};
