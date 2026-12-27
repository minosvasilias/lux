// Data shared by the host and the GPU programs.
#pragma once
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
struct CellP { float3 p; uint32_t n; };                                                  // a surface point that fell into the cell, oct normal
struct CellE { float3 e; float n; float3 s; float pad; };                                // coarse scalar irradiance: s from the sun, e from everything else

struct Win { float3 c; float area; float3 u; float hu; float3 v; float hv; float3 n; float b; };     // a window as one rectangle: centre, half axes, normal, brightness
#define MAXWIN 64
#define NPAT 96
struct Patch { float3 c; float w; };     // a sunlit spot: centre and reflected power / pi
struct MPhot;
// Inherited rays: a light patch keeps the list of rays it asked. A pixel inside it picks a few of them, traces them again from its own position, and adds only the difference.
struct GRec { uint32_t d, e; float ip, dist; };          // a gather ray: direction, irradiance / pi it gave the patch, 1 / (pi x density), how far it went
struct LRec { uint32_t tri, uv; float w; uint32_t e; };
#define NPT 1
      // a light sample: the point on a glowing triangle, one over its density, the irradiance it gave the patch
struct DReq { float3 p; uint32_t px, ng, ns, n, cell; float3 w; float fac; };      // a pixel's question: where, facing which way, in which patch, how much the answer counts, and the patch's own bump factor
struct LWide;
struct Params {
  float4* dlay;      // two layers of corrections to the smooth patches, from two halves of the patches (agree() in kernels.cu)
  int cmerge;      // from this size step on, coarse cells are shared between copies
  float4* fix;      // rounds: what each pixel's plain, unclamped mean has more than the calmer picture the denoiser is given (light above lclamp, the sun's true size, the colours of split light); w: sum of the squared brightness of the samples
  int half;      // which of the two halves of the samples is being drawn (rounds), -1: no such halves, corrections are split by patch
  int medium;    // open scenes: the side bit of all cells says whether the surface was reached inside glass or water. Light there counts 1/n² of the light in air (paths leave this out, it cancels), so no cell may mix both
  float cmove;      // rounds: how often a ray that lands in a coarse cell takes the cell's measuring point along
  int qpar;      // rounds: which size of caustic cell is read depends on the wide cell only
  uint32_t salt;      // from seed=: goes into every random number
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
  float cellScale, cellMin, gclamp; int dmax; float ambK, qmin, lodk, nearK, varK, rspec, lclamp; const float* specLut; const uint32_t* plist; uint32_t nlist; float rspecF, foot2; uint64_t* gkey; float* gacc; const float* gcdf; uint32_t gcap; float gcell, galpha; int gexp, dbg, sunTests; float nee, fnee; int fall; float* fwt; float4* qgl; float nearSun; int mirrorCam;
  // haze: in-scattered radiance per metre
  cudaTextureObject_t vol; cudaTextureObject_t volc; int3 vdim; float3 vlo; float vcell; int3 cdim; float3 clo; float cvcell; float* vsun; float* vcau; float* vamb;
  float photonScaleVol; int pad_k; int marchSteps; float qAreaScale;
  const Win* wins; int nwins; float winA; const Patch* pats; int npats; float glint, gcapK, qtint; float4 *split, *over, *sunx; int nband, even, qdims, hguide, pseed, regstep, hfog, gpass, tri3; float qchroma, gE0, gSize, gSat, qspread, lampR, qdot, qboost, lampSpread, vshare, qnorm, qfin, gnorm; uint32_t pn0, pn1, pper; float pscale[3]; int qw0, qw1, qwho, bake; float qwide, qsig, outer, sunWide; float3 qoff; int qjit; float3* fex; float patR; float4* patAcc; int3 patDim; float patCell; float* winCdf; int nwin; const int* winTri; float winArea; GRec* grec; LRec* lrec; uint32_t *rfirst, *dcnt; float* rcap; DReq* dreq; uint32_t dcap; float diff, dalpha, dgeo; int dk; uint32_t frec; float fjit, fjn, dnear, dwide; int npaper, fnear; float3 foff; float2* bh; struct MPhot* mrec; uint32_t *mhead, *mcnt; uint32_t mcap, mmask; int qside;
};
// Reference only: every photon that lands on metal, with its own direction, in short linked lists per caustic cell (cache.cuh)
struct MPhot { float3 e; float lam; uint32_t d, next, slot; };
#define NMAT 1024
#define GZ 16   // directional histogram of a guiding region: equal-area bins, GZ heights x GP angles
#define GP 32
#define GB (GZ * GP)
