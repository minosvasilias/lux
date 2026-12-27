// Data shared by the host and the GPU programs.
#pragma once
#define NLAY 17      // layers of light for the learned reconstruction (net_layers.cuh)
#include <optix.h>
#include <cuda_runtime.h>
#include <stdint.h>
// Material.pad on a glowing material: 1 if its surfaces are listed as lights (P.flames), so shadow rays look for them; 0 for a lamp that is only ever found by following light
enum Kind { DIEL = 0, METAL = 1, GLASS = 2, PANE = 3, WATER = 4, EMIT = 5 };
struct Material { int kind, tex, nrm, pad; float3 color; float rough; float3 edge; float ior; float3 sigma; float disp; float strength, thru, uvs, bumpK; };   // bumpK: share of diffuse light an average texel's tilted normal keeps
struct TriRec { uint32_t n[3]; float uv[6]; uint32_t tint[3]; uint32_t t[3]; uint32_t ng; };   // 64 bytes
struct Flame { float3 c; float area; int tri0, ntri; float3 Le; };      // a small light: any glowing piece of surface
struct Env { float3 sunDir; float sunCos; float3 sunIrr; float sunTan; float3 horizon; float glowK; float3 zenith; float glowP; float3 ground; float p0; float3 glow; float p1; };
struct Fog { float3 lo; float sigma; float3 hi; float p; };
struct Cam { float3 pos; float lens; float3 target; float shiftY; };
struct CamBasis { float3 o, r, u, f; };                      // d = f + r*x + u*y with x,y in image-plane units

// world-space irradiance cells
struct CellV { float3 vr; float n; float3 vg; float inv; float3 vb; float sun; };     // vector irradiance per colour channel; inv: mean 1/distance to what the cell sees; sun: did any test ray reach the sun, here or in a neighbour
#ifdef INST
struct CellP { float3 p; uint32_t n, inst; };      // a surface point that fell into the cell, oct normal, which copy it belongs to
#else
struct CellP { float3 p; uint32_t n; };                                                  // a surface point that fell into the cell, oct normal
#endif
struct CellE { float3 e; float n; float3 s; float pad; };                                // coarse scalar irradiance: s from the sun, e from everything else

struct Win { float3 c; float area; float3 u; float hu; float3 v; float hv; float3 n; float b; };     // a window as one rectangle: centre, half axes, normal, brightness
#define MAXWIN 64
#define NPAT 96
struct Patch { float3 c; float w; };     // a sunlit spot: centre and reflected power / pi
struct MPhot;
// Inherited rays: a light patch keeps the list of rays it asked. A pixel inside it picks a few of them, traces them again from its own position, and adds only the difference.
struct GRec { uint32_t d, e; float ip, dist; };          // a gather ray: direction, irradiance / pi it gave the patch, 1 / (pi x density), how far it went
#ifdef INST      // scenes made of placed copies: every mesh once, a list of placements, and a tree over all lights
#define NPT 4      // a patch is measured from up to four of its own points: a single one may lie in a crack or under an edge
struct LRec { uint32_t tri, uv; float w; uint32_t e, inst; float a; };      // a: the share of these rays that was traced at all (already in w)
struct Inst { float4 r[3]; };                                                                      // object to world
struct LBin { int8_t n[6][4]; uint16_t share[6], end[6]; };      // 48 bytes: the sides of a kind of lamp: which way they face (x, y, z, how much that varies), how large they are, where their triangles end. share[0] = 0: no sides worth telling apart
struct WLight { float3 c; float rad; uint32_t inst, tri0, ntri; float phi; };                         // one glowing piece in the world; rad: radius of a ball that looks as big from far away
struct TileL { uint32_t n; float tree; uint32_t id[32]; uint8_t m[32]; };      // the lights that matter most for the shiny surfaces a block of 8 x 8 pixels sees: their leaves in the light tree, and which of eight points spread over the block see them. tree: share of the shadow rays for everybody else
struct LNode { float3 c; float r; float3 ax; float phi; float cosO; int child, light, n; };      // a group of lights: middle, radius, main direction, power, spread of directions. child: first of two neighbours; light: which one, in a leaf; n: how many
#else
struct LRec { uint32_t tri, uv; float w; uint32_t e; };
#define NPT 1
#endif
      // a light sample: the point on a glowing triangle, one over its density, the irradiance it gave the patch
struct DReq { float3 p; uint32_t px, ng, ns, n, cell; float3 w; float fac; };      // a pixel's question: where, facing which way, in which patch, how much the answer counts, and the patch's own bump factor
#ifdef INST
#include "live_ltree_shared.h"
#include "live_cam_shared.h"
#include "live_wild_shared.h"
#else
struct LPack;
#endif
// Queues between the small ray programs of wave.cuh: a hit whose path goes on (64 bytes), and a lamp chosen for a highlight on the way (48 bytes). slot: portion of the list times rays per portion, plus the ray
struct WQ { float3 p; float t; float3 d; uint32_t prim; float T; uint32_t inst; float2 b; uint32_t slot, r, side, pad; }; struct WS { float3 o; float t; float3 f; uint32_t slot; float3 d; uint32_t w; }; struct WG { uint32_t prim, inst; float2 b; uint32_t nv, wo; uint16_t al, mat, T[3], col[3]; uint32_t slot, w; };      // WG: a highlight that asks for a lamp; al, T, col are halves; mat: highest bit: seen from behind
struct Params {
#ifdef INST
  WQ* wq; WS* ws; const WS* wss; uint32_t* wqn; uint32_t wqcap, wscap, wlcap, wat; int naim; float aimf; int wkind, wreg, wopt, wtn;      // wave.cuh: queues, how much is in them (wqn[0], wqn[1]), room, first portion of this batch, kind of cell, whether coarse cells asked for are to be registered
#endif
#ifdef CLK
  uint32_t* ckb;      // measuring only (-DCLK): cycles per thread and kind of work
#endif
#ifdef INST
  float4* lay; int nlay;      // the layers for the learned reconstruction (net_layers.cuh), or nothing; how many
  OptixTraversableHandle tlas; const Inst* inst; const uint16_t* triMat; const WLight* wl; const LNode* ln; const uint32_t *lpar, *lleaf, *il, *lg; TileL* tl; int tlw; float tlq, gaim, tlw2; cudaTextureObject_t hz; float4* hzb; float3 hzc; float hzcell, hzdz; int hzn, hznz, hzl; float far_, cdist, lavg; int cmost; uint32_t cown; int ctry; int photonsOn; WildP wd; const LBin* lbin; const uint32_t* ibin; int sides; const LPack* lp; const uint32_t *lpm, *lpl, *lpu;      /* the wide light tree (live_ltree.h); lpm: lamps by their place in it, lpl: where each lamp is, lpu: the way up */
  LQ* lq; uint32_t lqp, lqw; int lcopt; uint32_t *lqn, *lcn; uint32_t lqcap; float4 *lcd /* for studies: first part squared, later part, later part squared, kind of surface */, *lamps, *white; float* lcp; /* how many of a pixel's looks went on */ /* white: light split by glass, before it got its colour; w: sum of squares */ float3 lcz, lcax, lcay; float lcox, lcoy, lcpf, lcthr, lcrays, lcr, lcf, lcq, lcq0, lcgo, lcx; float lcgl, lcga, lcaim; int lcrr, lchz;      /* the camera of single pictures (live_cam.h) */
#endif
  float4* dlay;      // two layers of corrections to the smooth patches, from two halves of the patches (agree() in kernels.cu)
  int cmerge;      // from this size step on, coarse cells are shared between copies
  float glp;      // how often at least a gather ray asks the varnish of a matte surface
  int glm;      // rough highlights met by gather rays: lamps found by aiming and by luck, weighted
  int comb;      // marks on a path through glass (glassComb)
  OptixTraversableHandle all, opaque, clear;
  const Material* mats; const TriRec* tris; const float3* verts; const uint3* idx; const Flame* flames; const cudaTextureObject_t* tex; const float2* texInfo;
  int nflames, lampTri0, lampTris; int mode; int lampMat, clearBase, open; float flameR, unit, flamecut, qflat; int qfew;      // open: the sun is not only behind textured windows, photons start on a plane above the whole scene; unit: size of the scene, 1 for a church
 
  Env env; Fog fog; float bands[6][3]; float3 spec[81];
  CamBasis cam; int w, h; uint32_t frame; int spp; float pixAngle;
  float4* accum; float4* albedo; float4* normal; float4* extra;
  int maxDepth; int flags; float clampv; int sppBase;
  // flame selection grid
  int3 lgDim; float3 lgLo; float lgCell; const float* lgCdf;
  // caches
  uint64_t* fkey; CellV* fval; CellV* facc; CellP* fpos; uint32_t fcap;
  uint64_t* ckey; CellE* cval; CellE* cacc; CellP* cpos; uint32_t ccap; float ccell;
  uint64_t* qkey; float* qval; uint32_t qcap; float qcell;    // caustic cells, 6 floats each
  uint32_t* list; uint32_t* counters; int rays;
  float cellScale, cellMin, gclamp; int dmax; float ambK, qmin, lodk, nearK, varK, rspec, lclamp; const float* specLut; const uint32_t* plist; uint32_t nlist; float rspecF, foot2; int coatf; uint64_t* gkey; float* gacc; const float* gcdf; uint32_t gcap; float gcell, galpha; int gexp, dbg, sunTests; float nee, fnee; int fall; float* fwt; float4* qgl; float nearSun; int mirrorCam;
  // haze: in-scattered radiance per metre
  cudaTextureObject_t vol; cudaTextureObject_t volc; int3 vdim; float3 vlo; float vcell; int3 cdim; float3 clo; float cvcell; float* vsun; float* vcau; float* vamb;
  float photonScaleVol; int pad_k; int marchSteps; float qAreaScale;
  const Win* wins; int nwins; float winA; const Patch* pats; int npats; float glint, gcapK, qtint; float4 *split, *over, *sunx; int nband, even, qdims, hguide, pseed, regstep, hfog, gpass, tri3; float qchroma, gE0, gSize, gSat, qspread, lampR, qdot, qboost, lampSpread, vshare, qnorm, qfin, gnorm; uint32_t pn0, pn1, pper; float pscale[3]; int qw0, qw1, qwho, bake; float qwide, qsig, outer, sunWide; float3 qoff; int qjit; float3* fex; float patR; float4* patAcc; int3 patDim; float patCell; float* winCdf; int nwin; const int* winTri; float winArea; GRec* grec; LRec* lrec; uint32_t *rfirst, *dcnt; float* rcap; DReq* dreq; uint32_t dcap; float diff, dalpha, dgeo; int dk; uint32_t frec; float fjit, fjn, dnear, dwide; float3 foff; float2* bh; struct MPhot* mrec; uint32_t *mhead, *mcnt; uint32_t mcap, mmask; int qside;
};
// Reference only: every photon that lands on metal, with its own direction, in short linked lists per caustic cell (cache.cuh)
struct MPhot { float3 e; float lam; uint32_t d, next, slot; };
#define NMAT 1024
#define CKN 16      // kinds of work told apart by -DCLK
#define GZ 16   // directional histogram of a guiding region: equal-area bins, GZ heights x GP angles
#define GP 32
#define GB (GZ * GP)
