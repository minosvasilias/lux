#include <random>
#ifdef INST
#define INSTANCED 1
#else
#define INSTANCED 0
#endif
void probe(cudaTextureObject_t, const char*);
// What to run: brute (reference path tracer) and fast (world-space caches + photons + haze volume + live camera pass).
uint32_t listCells(const uint64_t*, uint32_t, uint32_t*, uint32_t*); void commitCoarse(const uint32_t*, uint32_t, CellE*, CellE*, float); void spreadExcess(const uint64_t*, const uint32_t*, uint32_t, const CellP*, CellV*, const CellV*, const float3*, float4*, float3, float, int3); void commitFine(const uint32_t*, uint32_t, CellV*, const CellV*);
void hazeFill(cudaSurfaceObject_t, int, int, int, const float4*, float = 2); void hazeFillWide(cudaSurfaceObject_t, int, int, int, const float4*, float, float4*, float*); void agree(int, int, const float4*, float4*, const float4*, const float4*, int, float, float4*); void volCoarse(cudaSurfaceObject_t, int3, int3, int, const float*, const float*, const float*); void volFull(cudaSurfaceObject_t, int3, int3, int, const float*, const float*, const float*); void resolve(int, const float4*, const float4*, const float4*, float4*, float4*, float4*);
void smoothFine(const uint32_t*, uint32_t, const uint64_t*, uint32_t, const CellP*, const CellV*, CellV*, float, int, float, int, float3); void blurAmb(int3, const float*, float*);
void flowField(int, int, const float4*, CamBasis, CamBasis, float2*); void chroma(int, int, float4*, const float4*, float4*, int); void restoreLight(int, int, const float4*, float4*, void*, float, float, float, float, int, int); size_t restoreSize(int, int); void glare(int, int, const float4*, const float4*, float4*, float4*, float); void shareGlints(int, int, const float4*, const float4*, const float4*, const float4*, const float4*, float4*, float4*, float4*, const float2*, float, float, int); void tone(int, int, const float4*, float3, unsigned char*); uint32_t listNew(const uint64_t*, const CellV*, uint32_t, uint32_t*, uint32_t*); uint32_t listNewE(const uint64_t*, const CellE*, uint32_t, uint32_t*, uint32_t*);
uint32_t planList(int, const float*, float, uint32_t, uint32_t*, uint32_t, uint32_t*); uint32_t planExtra(int, int, const float4*, const float4*, float*, double*, uint32_t, int, uint32_t, uint32_t*, uint32_t, uint32_t*);
void guideCdf(const uint64_t*, uint32_t, const float*, float*, int);
#ifdef INST
void sortCells(uint32_t*, uint32_t, const CellP*, float); void countKinds(const WQ*, uint32_t, const uint16_t*, const Material*, double*);
#endif
uint32_t shareRays(const uint32_t*, uint32_t, const float*, const CellV*, float*, double*, uint32_t, uint32_t*, uint32_t, uint32_t*, uint32_t, int); uint32_t listSeen(const uint64_t*, const float*, const CellV*, float, uint32_t, uint32_t*, uint32_t*);
uint32_t listWide(const uint64_t*, const float*, uint32_t, uint32_t, uint32_t*, uint32_t*);
struct Vol { cudaSurfaceObject_t s; cudaTextureObject_t t; };
static Vol makeVol(int3 d) {
  cudaArray_t a; cudaChannelFormatDesc cd = cudaCreateChannelDescHalf4(); CU(cudaMalloc3DArray(&a, &cd, make_cudaExtent(d.x, d.y, d.z), cudaArraySurfaceLoadStore)); cudaResourceDesc r{}; r.resType = cudaResourceTypeArray; r.res.array.array = a; Vol v; CU(cudaCreateSurfaceObject(&v.s, &r));
  cudaTextureDesc t{}; t.addressMode[0] = t.addressMode[1] = t.addressMode[2] = cudaAddressModeClamp; t.filterMode = cudaFilterModeLinear; t.readMode = cudaReadModeElementType; t.normalizedCoords = 1; CU(cudaCreateTextureObject(&v.t, &r, &t, nullptr)); cleanup.push_back([=] { cudaDestroyTextureObject(v.t); cudaDestroySurfaceObject(v.s); cudaFreeArray(a); }); return v;
}
// OptiX denoiser with albedo and normal guides. mode 0: single image, 1: temporal (needs flow)
struct Denoiser {
  OptixDenoiser d{}; OptixDenoiserSizes sz; CUdeviceptr st = 0, sc = 0, inten = 0; int w, h; float4 *c, *a, *n, *o, *prev = nullptr; float2* flow = nullptr; void* guide[2] = {}; bool temporal, first = true; int up; OptixDeviceContext ctx;      // up = 2: the result has twice the width and height of what goes in
  Denoiser(OptixDeviceContext ctx, int w, int h, bool temporal = false, int up = 1) : w(w), h(h), temporal(temporal), up(up), ctx(ctx) {
    OptixDenoiserOptions op{}; op.guideAlbedo = op.guideNormal = 1; OX(optixDenoiserCreate(ctx, temporal ? (up == 2 ? OPTIX_DENOISER_MODEL_KIND_TEMPORAL_UPSCALE2X : OPTIX_DENOISER_MODEL_KIND_TEMPORAL_AOV) : OPTIX_DENOISER_MODEL_KIND_AOV, &op, &d)); OX(optixDenoiserComputeMemoryResources(d, w * up, h * up, &sz)); size_t s1 = std::max(sz.withoutOverlapScratchSizeInBytes, std::max(sz.computeIntensitySizeInBytes, sz.computeAverageColorSizeInBytes));
    sz.withoutOverlapScratchSizeInBytes = s1; st = (CUdeviceptr)gpu<char>(sz.stateSizeInBytes); sc = (CUdeviceptr)gpu<char>(s1); inten = (CUdeviceptr)gpu<float>(4); size_t N = (size_t)w * h, M = N * up * up; c = gpu<float4>(N); a = gpu<float4>(N); n = gpu<float4>(N); o = gpu<float4>(M);
    if (temporal) { prev = gpu<float4>(M); zero(prev, M); flow = gpu<float2>(N); zero(flow, N); for (auto& g : guide) { g = gpu<char>(M * sz.internalGuideLayerPixelSizeInBytes); zero((char*)g, M * sz.internalGuideLayerPixelSizeInBytes); } } OX(optixDenoiserSetup(d, 0, w, h, st, sz.stateSizeInBytes, sc, s1)); cleanup.push_back([d = d] { optixDenoiserDestroy(d); });
  }
  OptixImage2D im(void* p, int bytes, OptixPixelFormat f, int k = 1) { OptixImage2D i{}; i.data = (CUdeviceptr)p; i.width = w * k; i.height = h * k; i.pixelStrideInBytes = bytes; i.rowStrideInBytes = bytes * w * k; i.format = f; return i; }
  void run() {
    OptixDenoiserGuideLayer g{}; g.albedo = im(a, 16, OPTIX_PIXEL_FORMAT_FLOAT4); g.normal = im(n, 16, OPTIX_PIXEL_FORMAT_FLOAT4); OptixDenoiserLayer l{}; l.input = im(c, 16, OPTIX_PIXEL_FORMAT_FLOAT4); l.output = im(o, 16, OPTIX_PIXEL_FORMAT_FLOAT4, up); OptixDenoiserParams p{}; p.hdrAverageColor = inten; OX(optixDenoiserComputeAverageColor(d, 0, &l.input, inten, sc, sz.withoutOverlapScratchSizeInBytes));
    if (temporal) { int b = sz.internalGuideLayerPixelSizeInBytes; g.flow = im(flow, 8, OPTIX_PIXEL_FORMAT_FLOAT2); g.previousOutputInternalGuideLayer = im(guide[0], b, OPTIX_PIXEL_FORMAT_INTERNAL_GUIDE_LAYER, up); g.outputInternalGuideLayer = im(guide[1], b, OPTIX_PIXEL_FORMAT_INTERNAL_GUIDE_LAYER, up); l.previousOutput = im(first && up == 1 ? c : prev, 16, OPTIX_PIXEL_FORMAT_FLOAT4, first && up == 1 ? 1 : up); p.temporalModeUsePreviousLayers = !first; }
    OX(optixDenoiserInvoke(d, 0, &p, st, sz.stateSizeInBytes, &g, &l, 1, 0, 0, sc, sz.withoutOverlapScratchSizeInBytes)); first = false;
  }
  void swap() { std::swap(o, prev); std::swap(guide[0], guide[1]); }   // after the output has been used
};
// Open Image Denoise on the same GPU: the denoiser Cycles uses. quality: 4 fast, 5 balanced, 6 high.
#include <OpenImageDenoise/oidn.h>
struct Oidn {
  OIDNDevice dev; OIDNFilter f; float4 *c, *a, *n, *o; static inline float inputScale = 0;      // 0: found by itself
  void err(const char* w) { const char* m; if (oidnGetDeviceError(dev, &m) != OIDN_ERROR_NONE) { fprintf(stderr, "[oidn] %s: %s\n", w, m); exit(1); } }
  Oidn(int w, int h, int quality, bool clean) {
    size_t N = (size_t)w * h; c = gpu<float4>(N); a = gpu<float4>(N); n = gpu<float4>(N); o = gpu<float4>(N); zero(c, N); zero(a, N); zero(n, N); zero(o, N); int id = 0; CUstream_st* st = nullptr; dev = oidnNewCUDADevice(&id, &st, 1); oidnCommitDevice(dev); err("device"); f = oidnNewFilter(dev, "RT");
    auto im = [&](const char* k, float4* p) { oidnSetSharedFilterImage(f, k, p, OIDN_FORMAT_FLOAT3, w, h, 0, 16, (size_t)w * 16); }; im("color", c); im("albedo", a); im("normal", n); im("output", o); oidnSetFilterBool(f, "hdr", true); oidnSetFilterBool(f, "cleanAux", clean); oidnSetFilterInt(f, "quality", quality); if (inputScale > 0) oidnSetFilterFloat(f, "inputScale", inputScale); oidnCommitFilter(f); err("filter"); cleanup.push_back([f = f, dev = dev] { oidnReleaseFilter(f); oidnReleaseDevice(dev); }); run();
  }
  void run() { oidnExecuteFilter(f); err("run"); }
};
struct Timer { bool on; clk::time_point t; std::vector<std::pair<std::string, double>> v; void start() { CU(cudaDeviceSynchronize()); t = clk::now(); } void lap(const char* n) { if (!on) return; CU(cudaDeviceSynchronize()); auto q = clk::now(); v.push_back({n, ms(t, q)}); t = q; } };

// Share of light a white rough coat reflects (single scattering), by view angle and alpha: what sampling the lobe would give on average.
static std::vector<float> specTable() {
  std::vector<float> t(256); for (int j = 0; j < 16; j++) for (int i = 0; i < 16; i++) { double co = std::max(i / 15., .01), a = std::max(j / 15., .02), a2 = a * a, s = 0; auto lam = [&](double c) { return .5 * (sqrt(1 + a2 * (1 - c * c) / (c * c)) - 1); }; const int N = 64; for (int q = 0; q < N * N; q++) {
      double u = (q % N + .5) / N, v = (q / N + .5) / N, sx = sqrt(1 - co * co), vx = a * sx, vz = co, l = sqrt(vx * vx + vz * vz); vx /= l; vz /= l; double phi = 2 * M_PI * u, z = (1 - v) * (1 + vz) - vz, st = sqrt(std::max(1 - z * z, 0.)), cx = st * cos(phi) + vx, cy = st * sin(phi), cz = z + vz; double hx = a * cx, hy = a * cy, hz = std::max(cz, 1e-6), hl = sqrt(hx * hx + hy * hy + hz * hz); hx /= hl; hz /= hl; double d = sx * hx + co * hz, ci = 2 * d * hz - co; if (ci > 0) s += (1 + lam(co)) / (1 + lam(co) + lam(ci)); } t[j * 16 + i] = s / (N * N); }
  return t;
}
#ifdef INST
#include "live_cam.h"
#endif
#ifdef INST
uint32_t wildHaze(int, int, int, const float*, float*, double*, float, uint32_t*, uint32_t, uint32_t*, double*);
#endif
struct Fast {
#ifdef INST
  StillCam* cam = nullptr;      // the camera of single pictures, if it is used
#endif
  bool hazy = true;
  Lux& L; Args& a; Params& P; int W, H; Vol vol, volc; int R; size_t nv, nc; uint32_t *cnt, *clist; double* fsum; float *fwt, *few, *wc, *vtmp, *gacc = nullptr, *gcdf = nullptr; int nwin; CellV* ftmp; std::vector<double> warea; uint32_t nCoarse = 0, nFine = 0;
#ifdef INST
  bool hazeNeed = false;      // rays by how much of the picture lies behind a cell (wildHaze)
  bool hazeReg = true; Vol hazeVol{}; void haze(int rays, int frame) { if (!P.hz) return; zero(P.hzb, (size_t)P.hzn * P.hzn * P.hznz * P.hzl); P.rays = rays; P.frame = frame; if (waving()) { hazeReg = frame < 300; uint32_t m = P.hzn * P.hzn * P.hznz * P.hzl; P.wd.hzlist = nullptr; if (P.wd.hzw && hazeNeed) { static uint32_t* cn; const uint32_t cap = 8u << 20; uint32_t* list = gpu<uint32_t>(cap); double seen; cn = gpu<uint32_t>(4); const uint32_t c = wildHaze(P.hzn, P.hznz, P.hzl, P.wd.hzw, gpu<float>(m), gpu<double>(2), rays, list, cap, cn, &seen); printf("  haze: %.0f thousand cells seen, %.2f million times eight rays\n", seen / 1e3, c / 1e6); P.wd.hzlist = list; m = c; rays = 8; } wave(2, m, rays, false); P.wd.hzlist = nullptr; } else L.launch("haze", P.hzn, P.hzn, P.hznz * P.hzl); if (const float k = a.n("hzcut", a.n("wild", 0) ? 1 : 0)) hazeFillWide(hazeVol.s, P.hzn, P.hznz, P.hzl, P.hzb, k, gpu<float4>((size_t)P.hzn * P.hzn * P.hznz * P.hzl), gpu<float>((size_t)P.hzn * P.hzn * P.hznz * P.hzl)); else hazeFill(hazeVol.s, P.hzn, P.hznz, P.hzl, P.hzb, a.n("hzlim", 1e9)); }
#else
  void haze(int, int) {}
#endif
  Fast(Lux& l, Args& a, int w, int h) : L(l), a(a), P(l.P), W(w), H(h) {
    
#ifdef INST
    P.sides = a.n("sides", 1); P.wd.hzsoft = a.n("hzsoft", .5); P.wd.hzfew = a.n("hzfew", 4); P.lpm = L.lpLamp; P.lpl = L.lpLeaf; P.lpu = L.lpUp; P.lp = a.n("lwide", 1) ? L.lpMem : nullptr;
    P.cdist = a.n("cdist", 30); P.cmost = a.n("cmost", 12); P.cmerge = a.n("cmerge", 5); P.cown = a.n("cmat", 1) ? 0x1FFu : 3u; P.ctry = a.n("ctry", 4); P.gaim = a.n("gaim", 9); P.hz = 0; if (P.fog.sigma > 1e-7f && a.n("haze", 1)) { P.hzn = 64; P.hznz = 24; P.hzl = 8; P.hzcell = a.n("hzcell", 12); P.hzc = P.cam.o; P.hzdz = (P.fog.hi.z - P.fog.lo.z) / P.hznz; P.hzb = gpu<float4>((size_t)P.hzn * P.hzn * P.hznz * P.hzl); zero(P.hzb, (size_t)P.hzn * P.hzn * P.hznz * P.hzl);      /* the first light passes read this table before the haze is measured: without this they saw what the last picture had left in memory (camera1, 550d5e8) */ hazeVol = makeVol({P.hzn, P.hzn, P.hznz * P.hzl}); P.hz = hazeVol.t; hazeFill(hazeVol.s, P.hzn, P.hznz, P.hzl, P.hzb); } P.lavg = a.n("lavg", 0);
#endif
    P.fcap = 1u << (int)a.n("fbits", 22); P.fkey = gpu<uint64_t>(P.fcap); P.fval = gpu<CellV>(P.fcap); P.facc = gpu<CellV>(P.fcap); ftmp = gpu<CellV>(P.fcap); P.fex = gpu<float3>(P.fcap); exCell = a.n("excell", INSTANCED ? 0 : .3) * P.unit; if (exCell > 0) { const float3 e = P.fog.hi - P.fog.lo; exDim = {(int)(e.x / exCell) + 2, (int)(e.y / exCell) + 2, (int)(e.z / exCell) + 2}; exGrid = gpu<float4>((size_t)exDim.x * exDim.y * exDim.z * 12); } P.fpos = gpu<CellP>((size_t)P.fcap * NPT); P.fjn = a.n("fjn", INSTANCED ? .12 : 0); P.ccap = 1u << (int)a.n("cbits", INSTANCED ? 22 : 21); P.ckey = gpu<uint64_t>(P.ccap); P.cval = gpu<CellE>(P.ccap); P.cacc = gpu<CellE>(P.ccap); P.cpos = gpu<CellP>((size_t)P.ccap * NPT);
    P.qcap = 1u << (int)a.n("qbits", 24); P.qkey = gpu<uint64_t>(P.qcap); P.qval = gpu<float>((size_t)P.qcap * 8); P.qgl = gpu<float4>(P.qcap); P.nearSun = a.n("nearsun", 2); P.mirrorCam = a.n("tocam", 1); P.list = gpu<uint32_t>(std::max(P.qcap, std::max(P.fcap, P.ccap))); cnt = gpu<uint32_t>(1); fwt = gpu<float>(P.fcap); few = gpu<float>(P.fcap); clist = gpu<uint32_t>(P.fcap); fsum = gpu<double>(1); P.fnee = a.n("fnee", 1);
    P.diff = 0; P.dlay = nullptr; P.grec = nullptr; P.foff = {0, 0, 0}; keepDiff = a.s("mode", "") == "fast" ? a.n("diff", a.n("rounds", 0) > 0) : 0;      /* with fresh patches every round, inherited rays take out what the patches get wrong */ P.dalpha = a.n("dalpha", .5); P.dgeo = a.n("dgeo", 1); P.dk = a.n("dk", 6); P.fjit = a.n("fjit", 1); P.dnear = a.n("dnear", 6); P.dwide = a.n("dwide", .1); if (keepDiff > 0) { P.rfirst = gpu<uint32_t>(P.fcap); P.rcap = gpu<float>(P.fcap); P.dcnt = gpu<uint32_t>(1); zero(P.dcnt, 1); } hazy = !INSTANCED && P.fog.sigma > 1e-7f; P.ccell = a.n("ccell", INSTANCED ? .3 : .2) * P.unit; P.qcell = a.n("qcell", .02) * P.unit; P.cellMin = a.n("cellmin", .01) * P.unit; P.cellScale = a.n("cellscale", 4); { const float3 e = P.fog.hi - P.fog.lo; P.vcell = hazy ? a.n("vcell", .08) * P.unit : std::max(e.x, std::max(e.y, e.z)) / 8; } R = a.n("vratio", 4); P.cvcell = P.vcell * R; P.vlo = P.clo = P.fog.lo; float3 e = P.fog.hi - P.fog.lo;
    P.cdim = {(int)ceilf(e.x / P.cvcell), (int)ceilf(e.y / P.cvcell), (int)ceilf(e.z / P.cvcell)}; P.vdim = {P.cdim.x * R, P.cdim.y * R, P.cdim.z * R}; nv = (size_t)P.vdim.x * P.vdim.y * P.vdim.z; nc = (size_t)P.cdim.x * P.cdim.y * P.cdim.z; P.vsun = gpu<float>(nv * 3); P.vcau = gpu<float>(nv * 3); P.vamb = gpu<float>(nc * 4); vol = makeVol(P.vdim); volc = makeVol(P.cdim); P.vol = vol.t; P.volc = volc.t;
    std::vector<int> wt; for (size_t m = 0; m < L.mats.size(); m++) if (L.mats[m].kind == PANE && L.mats[m].tex >= 0) for (int i = L.ranges[m].x; i < L.ranges[m].x + L.ranges[m].y; i++) { auto& q = L.idx[i]; float3 g = cross(L.verts[q.y] - L.verts[q.x], L.verts[q.z] - L.verts[q.x]); double A = .5 * fabs(g.x * P.env.sunDir.x + g.y * P.env.sunDir.y + g.z * P.env.sunDir.z); if (A > 1e-7) { wt.push_back(i); warea.push_back(A); } }
    for (int i = L.portal0; i < L.portal0 + L.portalN; i++) { auto& q = L.idx[i]; const float3 g = cross(L.verts[q.y] - L.verts[q.x], L.verts[q.z] - L.verts[q.x]); wt.push_back(i); warea.push_back(.5 * fabs(dot(g, P.env.sunDir))); }
    nwin = wt.size(); P.nwin = nwin; winTris = wt; P.winTri = gpu(wt); wc = gpu<float>(nwin + 1); P.winCdf = wc; P.counters = gpu<uint32_t>(std::max(16 + 2 * nwin, 256)); std::vector<double> w1 = warea; setWin(w1); P.photonScaleVol = hazy ? P.fog.sigma / (4 * M_PI * pow(P.vcell, 3)) : 0; P.marchSteps = a.n("march", 8); P.clampv = a.n("gq", 2); P.gclamp = a.n("gclamp", INSTANCED ? 1e5 : 1000); P.ambK = a.n("ambk", 1); P.qmin = a.n("qmin", 20); P.lodk = a.n("lodk", 0); P.nearK = a.n("near", 0); P.varK = a.n("vark", 1); P.rspec = a.n("rspec", .6); P.rspecF = a.n("rspecf", .06); P.foot2 = a.n("foot2", 1); P.dbg = a.n("dbg", 0); P.qside = a.n("qside", a.s("mode", "brute") != "hybrid"); P.sunTests = a.n("suntests", 12); P.comb = a.n("comb", 0); P.glm = a.n("glm", 1); P.glp = a.n("glp", .1); P.nee = a.n("nee", .05); P.fall = a.n("fall", 1); if (a.n("gd", P.open)) { P.gcap = 1u << (int)a.n("gbits", 14); P.gcell = a.n("gcell", P.open ? 2.2 * P.unit : 1); P.galpha = a.n("ga", INSTANCED ? 1 : .5); P.gexp = a.n("gexp", 1); P.gkey = gpu<uint64_t>(P.gcap); gacc = gpu<float>((size_t)P.gcap * GB); gcdf = gpu<float>((size_t)P.gcap * GB); } P.lclamp = a.n("lclamp", 1000); P.specLut = gpu(specTable()); vtmp = gpu<float>(nc * 4);
    {   // windows as rectangles: triangles joined through shared corners, then pieces of one opening joined
      std::vector<int> up(L.verts.size(), -1); auto root = [&](int x) { while (up[x] != x) x = up[x] = up[up[x]]; return x; }; struct Bx { float3 n, lo, hi; double A, b; }; std::map<int, Bx> cm; std::vector<int> tr; std::vector<double> br;
      for (size_t m = 0; m < L.mats.size(); m++) if (L.mats[m].kind == PANE && L.mats[m].tex >= 0) for (int i = L.ranges[m].x; i < L.ranges[m].x + L.ranges[m].y; i++) { tr.push_back(i); auto& q = L.idx[i]; for (unsigned v : {q.x, q.y, q.z}) if (up[v] < 0) up[v] = v; int a = root(q.x); for (unsigned v : {q.y, q.z}) { int b = root(v); if (a != b) up[b] = a; } }
      const float skyb = (P.env.horizon.x + P.env.horizon.y + P.env.horizon.z) / 3, sunb = P.env.sunIrr.y * .1f / 3.14159f; for (int i : tr) { auto& q = L.idx[i]; const float3 p0 = L.verts[q.x], g = cross(L.verts[q.y] - p0, L.verts[q.z] - p0); const double A = .5 * sqrt(dot(g, g)); if (A < 1e-9) continue; auto it = cm.find(root(q.x)); if (it == cm.end()) it = cm.insert({root(q.x), {make_float3(0, 0, 0), p0, p0, 0, 0}}).first; Bx& b = it->second; b.n = b.n + (dot(b.n, g) < 0 ? g * -1.f : g); b.A += A; for (unsigned v : {q.x, q.y, q.z}) { const float3 p = L.verts[v]; b.lo = {std::min(b.lo.x, p.x), std::min(b.lo.y, p.y), std::min(b.lo.z, p.z)}; b.hi = {std::max(b.hi.x, p.x), std::max(b.hi.y, p.y), std::max(b.hi.z, p.z)}; } }
      std::vector<Bx> bx; for (auto& k : cm) bx.push_back(k.second); for (bool go = true; go;) { go = false; for (size_t i = 0; i < bx.size(); i++) for (size_t j = i + 1; j < bx.size();) { const float e = .22f; Bx &x = bx[i], &y = bx[j]; if (x.lo.x - e < y.hi.x && y.lo.x - e < x.hi.x && x.lo.y - e < y.hi.y && y.lo.y - e < x.hi.y && x.lo.z - e < y.hi.z && y.lo.z - e < x.hi.z) { x.n = x.n + (dot(x.n, y.n) < 0 ? y.n * -1.f : y.n); x.A += y.A; x.lo = {std::min(x.lo.x, y.lo.x), std::min(x.lo.y, y.lo.y), std::min(x.lo.z, y.lo.z)}; x.hi = {std::max(x.hi.x, y.hi.x), std::max(x.hi.y, y.hi.y), std::max(x.hi.z, y.hi.z)}; bx.erase(bx.begin() + j); go = true; } else j++; } }
      std::vector<Win> ws; for (auto& b : bx) { Win w; w.n = norm(b.n); w.c = (b.lo + b.hi) * .5f; const float3 e = (b.hi - b.lo) * .5f; w.u = norm(cross(make_float3(0, 0, 1), w.n)); w.v = cross(w.n, w.u); w.hu = fabsf(w.u.x) * e.x + fabsf(w.u.y) * e.y + fabsf(w.u.z) * e.z; w.hv = fabsf(w.v.x) * e.x + fabsf(w.v.y) * e.y + fabsf(w.v.z) * e.z; w.area = 4 * w.hu * w.hv; const float3 out = w.c.x * w.n.x + w.c.y * w.n.y < 0 ? w.n * -1.f : w.n; w.b = (float)(b.A / w.area) * (skyb + sunb * std::max(0.f, -dot(out, P.env.sunDir))); ws.push_back(w); }
      std::sort(ws.begin(), ws.end(), [](const Win& x, const Win& y) { return x.b * x.area > y.b * y.area; }); if (ws.size() > MAXWIN) ws.resize(MAXWIN); P.nwins = ws.size(); ws.resize(MAXWIN); P.wins = gpu(ws); P.winA = a.n("wina", P.open ? .2 : .5); P.glint = a.n("glint", .35); P.gcapK = a.n("gcap", INSTANCED ? 0 : 12); P.nband = a.n("bands", a.s("mode", "brute") == "hybrid" || a.s("mode", "brute") == "brute" ? 3 : 2); P.even = a.n("even", 1); P.qdims = a.n("qdims", 3); P.hguide = a.n("hguide", 0); P.hfog = a.n("hfog", 2); P.gpass = 0; P.tri3 = a.n("tri3", 1); P.qchroma = a.n("qchroma", 40); P.gE0 = a.n("ge0", 1); P.qspread = a.n("qspread", .7); P.qdot = a.n("qdot", .05); P.qwho = a.n("qwho", 1); P.bake = a.n("bake", 1); P.vshare = a.n("vshare", .25); P.qboost = 0; P.qnorm = P.qfin = P.gnorm = 1; P.lampSpread = a.n("lampspread", .4); P.qw0 = 9; P.qw1 = a.n("qw1", 14); { double A = 0; for (int i = P.lampTri0; i < P.lampTri0 + P.lampTris; i++) { const auto& q = L.idx[i]; const float3 g = cross(L.verts[q.y] - L.verts[q.x], L.verts[q.z] - L.verts[q.x]); A += .5 * sqrt(dot(g, g)); } P.lampR = sqrt(A / (4 * M_PI)); hasSun = nwin && P.env.sunIrr.x + P.env.sunIrr.y + P.env.sunIrr.z > 0; if (a.n("stats", 0)) printf("  lamp radius %.3f m\n", P.lampR); } P.gSize = a.n("gsize", .1) * P.unit; P.gSat = a.n("gsat", 4); P.sunWide = a.n("sunwide", 6); P.flamecut = a.n("flamecut", 1); P.pseed = a.n("seed", 0); P.regstep = 1; P.qwide = a.n("qwide", 1); P.qsig = a.n("qsig", 2); P.qfew = a.n("qfew", 1); P.qflat = a.n("qflat", P.open ? .75 : .95);      /* the narrow gap between two boards does not make an edge */  P.outer = a.n("outer", .3); P.sunWide = a.n("sunwide", 6); P.qoff = {0, 0, 0}; P.qjit = a.n("qjit", 2); P.qtint = a.n("qtint", 100); if (a.n("stats", 0)) for (auto& w : ws) printf("  window at %.1f %.1f %.1f, %.1f x %.1f m, brightness %.1f\n", w.c.x, w.c.y, w.c.z, 2 * w.hu, 2 * w.hv, w.b);
    }
    printf("[lux] haze %dx%dx%d, coarse %dx%dx%d, %d window triangles\n", P.vdim.x, P.vdim.y, P.vdim.z, P.cdim.x, P.cdim.y, P.cdim.z, nwin);
  }
  bool hasSun = true; void setWin(const std::vector<double>& w) { if (!nwin) return; std::vector<float> c(nwin); double s = 0, t = 0; for (double x : w) s += x; for (int i = 0; i < nwin; i++) { t += w[i]; c[i] = t / s; } c[nwin - 1] = 1; CU(cudaMemcpy(wc, c.data(), nwin * 4, cudaMemcpyHostToDevice)); }
  // n photons: the first n0 from the sun, up to n1 from the lamp, the rest from the flames. Each thread follows several, one after the other.
  void shoot(uint32_t n0, uint32_t n1, uint32_t n) { P.pn0 = n0; P.pn1 = n1; P.pper = std::min(a.n("pper", 2), std::max(1., n / 32768.)); L.launch("photon", (n + P.pper - 1) / P.pper, 1); }
  void photons(int kind, double millions, uint32_t frame) { if (kind == 0 ? !hasSun : kind == 1 ? !P.lampTris : !P.nflames) return; const uint32_t n = 1 << 20, all = ~0u; const int k = std::max(1, (int)(millions * 1e6 / n + .5)); P.pscale[kind] = 1.f / ((float)n * k); for (int i = 0; i < k; i++) { P.frame = frame * 1000 + i; shoot(kind == 0 ? all : 0, kind < 2 ? all : 0, n); } }
  // All photons of a picture, in eight equal rounds. The first one shows how bright each place is; the others use that to choose how wide to spread (spreadLevel).
  // Deposits are weighed per million photons and lookups divide by the total (qnorm), so films can keep adding small batches aimed at what the camera sees now.
  double shot = 0; void allPhotons(double millions, uint32_t frame, bool more = false) {
    double share[3] = {hasSun ? a.n("psun", .7) : 0, P.lampTris ? a.n("plamp", .2) : 0, P.nflames && !INSTANCED ? a.n("pflame", .1) : 0}; { const double s = share[0] + share[1] + share[2]; if (!(s > 0)) return; for (double& x : share) x /= s; } const int R = more ? 1 : 8; if (!more) shot = 0; const float keep = P.photonScaleVol; if (more) P.photonScaleVol = 0; else P.photonScaleVol = keep / millions;
    for (int i = 0; i < R; i++) { P.qboost = shot > 0 ? 1 / shot : 0; const double n = millions * 1e6 / R; for (int k = 0; k < 3; k++) P.pscale[k] = share[k] > 0 ? 1.f / (share[k] * 1e6) : 0; P.qfin = 1 / std::max(millions, shot); P.frame = frame * 1000 + i; { const uint32_t N = n, n0 = share[1] + share[2] > 0 ? (uint32_t)(n * share[0]) : ~0u, n1 = share[2] > 0 ? (uint32_t)(n * (share[0] + share[1])) : ~0u; shoot(n0, n1, N); } shot += millions / R; } P.qboost = 0; P.qnorm = 1 / shot; P.photonScaleVol = keep;
  }
  void tally(const char* n) { if (!a.n("stats", 0)) return; CU(cudaDeviceSynchronize()); uint32_t c[16]; CU(cudaMemcpy(c, P.counters, 64, cudaMemcpyDeviceToHost)); if (c[8] > 1000 && P.flags & 2) printf("  path steps: %.1fM from the camera, %.1fM after glass split the colours, %.1fM other; shadow rays to the sun %.1fM + %.1fM deeper, to flames %.1fM + %.1fM; focused light looked up %.1fM + %.1fM times\n", c[8] / 1e6, c[9] / 1e6, c[10] / 1e6, c[11] / 1e6, c[12] / 1e6, c[13] / 1e6, c[14] / 1e6, c[7] / 1e6, c[15] / 1e6); double t = c[0] + c[3]; printf("  %-16s coarse lookups %.2fM, no cell %.2f%%, empty cell %.2f%%   fine lookups %.2fM, missed %.2f%%\n", n, t / 1e6, 100. * c[1] / t, 100. * c[2] / t, c[4] / 1e6, 100. * c[5] / fmax(c[4], 1)); zero(P.counters, 16); P.flags |= 2; }
#ifdef INST
  // Gathering in small ray programs with queues in between (wave.cuh), a batch of the list at a time. The queues live in the tables for light focused by glass, which a scene without photons does not use.
  uint32_t* wqn = nullptr; uint64_t waves[4] = {0, 0, 0, 0}; double kinds[3][16] = {}; bool waving() { return a.n("wave", 1) > 0 && !(P.env.sunIrr.x + P.env.sunIrr.y + P.env.sunIrr.z > 0) && !P.lampTris && !(keepDiff > 0) && !P.nwins && !P.npats && !(P.galpha < 1 && P.gcdf) && !(P.gcapK > 0); }
  void queues() { if (!wqn) { wqn = gpu<uint32_t>(4); P.wqn = wqn; P.wq = (WQ*)P.qval; P.wqcap = (uint32_t)((size_t)P.qcap * 32 / sizeof(WQ)); P.ws = (WS*)P.qgl; P.wscap = (uint32_t)((size_t)P.qcap * 16 / sizeof(WS)); P.wlcap = (uint32_t)((size_t)P.qcap * 32 / sizeof(WS)); } }
  void wave(int kind, uint32_t m, int unit, bool reg) {      // kind 0: fine cells, 1: coarse ones, 2: haze
    queues(); P.rays = unit; P.naim = std::min(4 * unit, std::max(1, (int)lrint(unit * a.n(kind == 1 ? "aimsc" : "aims", 1)))); P.aimf = (float)P.naim / unit; P.wopt = a.n("wopt", 51); P.wkind = kind; P.wreg = reg || kind == 1 || kind == 2 && hazeReg; const uint32_t step = P.wqcap / unit;
    if (!reg && kind < 2) { const uint32_t some = P.wlcap / P.naim; for (uint32_t at = 0; at < m; at += some) { P.wat = at; CU(cudaMemsetAsync(wqn, 0, 16, 0)); L.launch(kind ? "wpickc" : "wpickf", std::min(some, m - at), 1); uint32_t c; CU(cudaMemcpy(&c, wqn, 4, cudaMemcpyDeviceToHost)); waves[3] += c; if (c) L.launch("wlamps", std::min(c, P.wlcap), 1); } }
    for (uint32_t at = 0; at < m; at += step) { const uint32_t n = std::min(step, m - at); P.wat = at; CU(cudaMemsetAsync(wqn, 0, 16, 0)); L.launch(reg ? "wfreer" : kind == 2 ? "whaze" : kind ? "wfreec" : "wfreef", n, 1);
      uint32_t c[3]; CU(cudaMemcpy(c, wqn, 12, cudaMemcpyDeviceToHost)); if (c[2] && !reg) L.launch("wlit", c[2], 1); waves[0] += (uint64_t)n * unit; waves[1] += c[0]; if (c[0]) { if (a.n("stats", 0) > 1) countKinds(P.wq, c[0], P.triMat, P.mats, kinds[kind]); L.launch("wnext", c[0], 1); } if (reg) continue; CU(cudaMemcpy(c, wqn, 8, cudaMemcpyDeviceToHost)); waves[2] += c[1]; if (c[1]) { P.wss = P.ws; uint32_t k = std::min(c[1], P.wscap); if (P.wopt & 32) { L.launch("wpickl", k, 1); CU(cudaMemcpy(&k, wqn + 3, 4, cudaMemcpyDeviceToHost)); P.wss = (const WS*)P.wq; } if (k) L.launch("wshadow", k, 1); } }
  }
#endif
  void coarse(int rays, uint32_t frame, float keep = 0) { nCoarse = listCells(P.ckey, P.ccap, P.list, cnt); if (!nCoarse) return; P.rays = rays; P.frame = frame;
#ifdef INST
    if (waving()) { if ((int)a.n("wopt", 51) & 1) sortCells(P.list, nCoarse, P.cpos, a.n("wsort", .5)); wave(1, nCoarse, rays, false); } else
#endif
      L.launch("coarse", nCoarse, 1); commitCoarse(P.list, nCoarse, P.cval, P.cacc, keep); }
  void occupancy() { uint32_t n; cudaMemset(cnt, 0, 4); n = listCells(P.qkey, P.qcap, P.list, cnt); printf("  caustic cells: %.1f%% of the table used\n", 100. * n / P.qcap); }
  void fineList() { nFine = listCells(P.fkey, P.fcap, P.list, cnt);
#ifdef INST
    if (nFine && waving() && (int)a.n("wopt", 51) & 1) sortCells(P.list, nFine, P.fpos, a.n("wsort", .5));      // in the order of a curve through space: rays of cells side by side meet the same things, and trace twice as fast
#endif
  }
  void stats() { std::vector<float> a(nv * 3), b(nv * 3), c(nc * 4); CU(cudaMemcpy(a.data(), P.vsun, nv * 12, cudaMemcpyDeviceToHost)); CU(cudaMemcpy(b.data(), P.vcau, nv * 12, cudaMemcpyDeviceToHost)); CU(cudaMemcpy(c.data(), P.vamb, nc * 16, cudaMemcpyDeviceToHost)); double s = 0, q = 0, m = 0, k = 0; for (size_t i = 0; i < nv; i++) s += a[i * 3], q += b[i * 3]; for (size_t i = 0; i < nc; i++) if (c[i * 4 + 3] > 0) m += c[i * 4] / c[i * 4 + 3], k++; printf("  haze mean red: sun %.5f  caustic %.5f  ambient %.5f (%.0f of %zu voxels)\n", s / nv, q / nv, m / std::max(k, 1.), k, nc); }
  std::vector<int> block, wide, winTris; int nblock = 0, nwide = 0; float4* exGrid = nullptr; float exCell = 0; int3 exDim{}; float4* patBuf = nullptr; Patch* patDev = nullptr;
  void patches() {      // the brightest spots the trial photons lit, strongest first
    size_t n = (size_t)P.patDim.x * P.patDim.y * P.patDim.z; std::vector<float4> g(n); CU(cudaMemcpy(g.data(), patBuf, n * 16, cudaMemcpyDeviceToHost)); std::vector<std::pair<float, int>> o; for (size_t i = 0; i < n; i++) if (g[i].w > 0) o.push_back({-g[i].w, (int)i}); int m = std::min((int)o.size(), std::min((int)a.n("npat", NPAT), NPAT)); std::partial_sort(o.begin(), o.begin() + m, o.end());
    std::vector<Patch> q(NPAT); double all = 0, got = 0; for (auto& x : o) all -= x.first; for (int i = 0; i < m; i++) { float4 v = g[o[i].second]; got += v.w; q[i] = {make_float3(v.x / v.w, v.y / v.w, v.z / v.w), v.w / 3.14159265f}; } CU(cudaMemcpy(patDev, q.data(), NPAT * sizeof(Patch), cudaMemcpyHostToDevice)); P.pats = patDev; P.npats = m; if (a.n("stats", 0)) printf("  %d sunlit spots hold %.0f%% of the light that sun leaves on matte surfaces\n", m, 100 * got / std::max(all, 1e-9));
  }
  // Where do photons land that the camera sees, and where are there too few of them? Best share of photons for a patch of window: square root of (noise it causes, times its present share). Every look
  // estimates it anew; looks that sent more photons there count for more, and in a film old looks are slowly forgotten.
  std::vector<double> aBase, aW, aB, aVA, aSum, aNeed; std::vector<uint32_t> aC;
  void look(bool plain, double millions, uint32_t frame, double keep) {
    const double see = a.n("gsee", .85), sw = a.n("gsoft", .3); if (!plain) setWin(aW); zero(P.counters + 8, 8 + 2 * nwin); const float vol = P.photonScaleVol; P.photonScaleVol = 0; P.gpass = 1; { const uint32_t n = millions * 1e6; P.pscale[0] = 1.f / n; P.frame = frame * 1000; shoot(~0u, ~0u, n); } P.gpass = 0; P.photonScaleVol = vol; CU(cudaDeviceSynchronize());
    aC.resize(16 + 2 * nwin); CU(cudaMemcpy(aC.data(), P.counters, aC.size() * 4, cudaMemcpyDeviceToHost)); const float* g = (const float*)aC.data() + 16 + nwin; std::vector<double> G(nblock), W0(nblock), V(nwide); double t = 0, A = 0, S = 0; for (int i = 0; i < nwin; i++) { A += warea[i]; S += aW[i]; }
    for (int i = 0; i < nwin; i++) { G[block[i]] += g[i]; W0[block[i]] += plain ? warea[i] / A : aW[i] / S; } for (int b = 0; b < nblock; b++) { aNeed[b] = aNeed[b] * keep + G[b] * W0[b] * W0[b]; aSum[b] = aSum[b] * keep + W0[b]; G[b] = aSum[b] > 0 ? sqrt(aNeed[b] / aSum[b]) : 0; t += G[b]; }
    if (a.n("stats", 0)) { std::vector<double> z(G); std::sort(z.rbegin(), z.rend()); double q = 0; int n = 0; while (n < nblock && q < .5 * t) q += z[n++]; printf("  look: %u photons land on matte or rough surfaces after glass, mirrors or water, %u of them (%.1f%%) in view; half of what the picture needs comes through %d of %d window patches\n", aC[9], aC[10], 100. * aC[10] / std::max(aC[9], 1u), n, nblock); }
    if (!(t > 0)) return; for (int i = 0; i < nwin; i++) { aW[i] = see * G[block[i]] / t * warea[i] / aB[block[i]]; V[wide[i]] += aW[i]; }
    for (int i = 0; i < nwin; i++) aW[i] = (1 - see) * aBase[i] + (1 - sw) * aW[i] + sw * V[wide[i]] / aVA[wide[i]] * warea[i];      // part of it evenly over the wider surroundings: what one patch does, its neighbours do too
  }
  // Films: a few more photons for every frame, aimed at what the camera sees by now. The light already there stays.
  int turn = 0;      // where to aim is worked out anew every few frames only: it takes the CPU longer than the photons take the GPU
  void follow(double millions, double trial, uint32_t frame) { if (block.empty() || millions <= 0) return; P.gnorm = 1 / shot; if (!(turn++ % (int)a.n("lookevery", 4))) { look(false, trial * std::min(a.n("lookevery", 4), 4.), 5000 + frame, a.n("gkeep", .75)); setWin(aW); } allPhotons(millions, 6000 + frame * 7, true); cover(true); }
  void aim() { if (!hasSun) { P.npats = 0; return; } P.patCell = a.n("patcell", .5) * P.unit; P.patR = P.patCell * .62f; const float3 e = P.fog.hi - P.fog.lo; P.patDim = {(int)(e.x / P.patCell) + 1, (int)(e.y / P.patCell) + 1, (int)(e.z / P.patCell) + 1}; const size_t pn = (size_t)P.patDim.x * P.patDim.y * P.patDim.z; if (!patBuf) { patBuf = gpu<float4>(pn); patDev = gpu<Patch>(NPAT); } zero(patBuf, pn); P.patAcc = patBuf;
    zero(P.counters, 16 + 2 * nwin); float keep = P.photonScaleVol; P.photonScaleVol = 0; photons(0, 2, 90); P.patAcc = nullptr; CU(cudaDeviceSynchronize()); patches(); std::vector<uint32_t> c(16 + 2 * nwin); auto get = [&] { CU(cudaMemcpy(c.data(), P.counters, c.size() * 4, cudaMemcpyDeviceToHost)); }; get();
    double A = 0, S = 0; for (int i = 0; i < nwin; i++) { A += warea[i]; S += c[16 + i]; } std::vector<double> base(nwin), w(nwin); for (int i = 0; i < nwin; i++) w[i] = base[i] = .15 * warea[i] / A + .85 * c[16 + i] / std::max(S, 1.);
    aBase = base; aW = w; if (P.fwt && P.fkey && a.n("gsee", .85) > 0) {
      if (block.empty()) {
        auto cut = [&](double size, std::vector<int>& to) { std::map<std::tuple<int, int, int>, int> id; for (int i : winTris) { const auto& q = L.idx[i]; const float3 p = (L.verts[q.x] + L.verts[q.y] + L.verts[q.z]) * (float)(1 / (3 * size)); to.push_back(id.insert({std::make_tuple((int)floorf(p.x), (int)floorf(p.y), (int)floorf(p.z)), (int)id.size()}).first->second); } return (int)id.size(); };
        nblock = cut(a.n("gblock", .08) * P.unit, block); nwide = cut(a.n("gwide", .4) * P.unit, wide); aB.assign(nblock, 0); aVA.assign(nwide, 0); for (int i = 0; i < nwin; i++) { aB[block[i]] += warea[i]; aVA[wide[i]] += warea[i]; }
      }
      aSum.assign(nblock, 0); aNeed.assign(nblock, 0); P.gnorm = 1; for (int k = 0; k < (int)a.n("looks", 2); k++) look(k == 0, a.n("gmil", 1), 91 + k, 1);
    } P.photonScaleVol = keep; setWin(aW); zero(P.qkey, P.qcap); zero(P.qval, (size_t)P.qcap * 8); zero(P.qgl, P.qcap);  }   // 2 million trial photons show which windows feed glass and water
  // Share a number of gather rays between the listed fine cells, then smooth them. facc keeps the plain sums, fval what the camera reads.
  void gatherFine(double rays, uint32_t frame) {
    if (!nFine) return; CU(cudaMemcpyAsync(clist, P.list, (size_t)nFine * 4, cudaMemcpyDeviceToDevice, 0)); int unit = 16; while (rays / unit + nFine > .9 * P.qcap) unit *= 2;      /* the list must hold all portions, or the last cells get nothing */ uint32_t m = shareRays(clist, nFine, P.fwt, P.facc, few, fsum, (uint32_t)(rays / unit), P.list, P.qcap, cnt, frame, unit); P.rays = unit; P.frame = frame; P.grec = nullptr; if (keepDiff > 0) { const size_t need = (size_t)m * unit; if (need > recCap) { recCap = need * 5 / 4; grec = gpu<GRec>(recCap); lrec = gpu<LRec>(recCap); } P.grec = grec; P.lrec = lrec; P.frec = frame; runit = unit; } 
#ifdef INST
    if (waving() && m) wave(0, m, unit, false); else
#endif
      if (m) L.launch("fine", m, 1);
    commitFine(clist, nFine, P.fval, P.facc);
    if (P.gcapK > 0 && exCell > 0) spreadExcess(P.fkey, clist, nFine, P.fpos, P.fval, P.facc, P.fex, exGrid, P.fog.lo, exCell, exDim);
  }
  // Inherited rays (__raygen__diff): the camera pass leaves questions, this answers them.
  double keepDiff = 0; size_t recCap = 0; GRec* grec = nullptr; LRec* lrec = nullptr; int runit = 16; uint64_t asked = 0;
  void diffs(uint32_t frame) { if (!(P.diff > 0)) return; uint32_t n; CU(cudaMemcpy(&n, P.dcnt, 4, cudaMemcpyDeviceToHost)); n = std::min(n, P.dcap); asked += n; if (n) { P.rays = runit; P.frame = frame; L.launch("diff", n, 1); } CU(cudaMemsetAsync(P.dcnt, 0, 4, 0)); }
  void diffOn(int spp) { P.diff = keepDiff; if (!(P.diff > 0)) return; P.dcap = (uint32_t)std::min((double)W * H * spp * std::min(P.diff * 1.5, 2.) + 65536, 6e7); P.dreq = gpu<DReq>(P.dcap); if (a.n("agree", 1)) { P.dlay = gpu<float4>((size_t)W * H * 2); zero(P.dlay, (size_t)W * H * 2); } }
  // Fresh patches: a new grid, a new set of rays. Pictures made with different patches average out what each of them got wrong.
  void renew(int k, double frays) {
    std::mt19937 g(977 * k + 13); std::uniform_real_distribution<float> u(0.f, 1.f); const float big = P.cellMin * 1024; P.foff = {u(g) * big, u(g) * big, u(g) * big};
    zero(P.fkey, P.fcap); zero(fwt, P.fcap); zero(P.fval, P.fcap); zero(P.facc, P.fcap); zero(P.fex, P.fcap); const float d = P.diff; P.diff = 0; P.flags = 1; P.spp = a.n("regspp", INSTANCED ? 16 : 4); P.frame = 7 + 131 * k; L.launch("camera", W, H); P.flags = 0; const int cr = a.n("crays", 4); if (cr) coarse(cr, 700 + k, 1); fineList(); gatherFine((double)nFine * frays, 400 + k); if (P.dlay || !(d > 0)) smooth(a.n("rreach", .35)); P.diff = d;
  }
  void tags() { CU(cudaDeviceSynchronize()); std::vector<float> c(256); CU(cudaMemcpy(c.data(), P.counters, 1024, cudaMemcpyDeviceToHost)); double t = 0; for (int i = 0; i < 32; i++) t += c[128 + i]; for (int i = 0; i < 32; i++) if (c[128 + i] > 0) printf("  tag %s%s%s%s%s: %.2f%% of light, cut %.2f%%\n", i & 1 ? "glass " : "", i & 2 ? "metal " : "", i & 4 ? "pane " : "", i & 8 ? "water " : "", i & 16 ? "matte" : "", 100 * c[128 + i] / t, 100 * c[64 + i] / t); }
  void smooth(float reach) { if (reach > 0 && nFine) { smoothFine(clist, nFine, P.fkey, P.fcap, P.fpos, P.fval, ftmp, P.cellMin, 1, reach, P.open, P.foff); smoothFine(clist, nFine, P.fkey, P.fcap, P.fpos, ftmp, P.fval, P.cellMin, 2, reach, P.open, P.foff); } }
  void cover(bool onlyNew = false) { int n = a.n("cover", 3); if (!n) return; uint32_t m = listWide(P.qkey, onlyNew ? P.qval : nullptr, P.qcap, a.n("covfrom", 1), P.list, cnt); P.rays = n; if (m) L.launch("cover", m, 1); if (a.n("stats", 0)) printf("  %u wide caustic cells\n", m); }
  void build(Timer& T) {
    zero(P.fkey, P.fcap); zero(fwt, P.fcap); P.fwt = fwt; zero(P.fval, P.fcap); zero(P.facc, P.fcap); zero(P.fex, P.fcap); zero(ftmp, P.fcap); zero(P.ckey, P.ccap); zero(P.cval, P.ccap); zero(P.cacc, P.ccap); zero(P.qkey, P.qcap); zero(P.qval, (size_t)P.qcap * 8); zero(P.qgl, P.qcap); zero(P.vcau, nv * 3); zero(P.vamb, nc * 4); T.lap("clear");
    P.flags = 1; P.spp = a.n("regspp", INSTANCED ? 16 : 4); P.frame = 7;
#ifdef INST
    if (cam && a.n("camreg", 1)) cam->find(P.spp); else
#endif
    L.launch("camera", W, H); P.flags = 0; T.lap("find cells");
    P.rays = a.n("sunrays", 2); P.frame = 1; if (hazy) L.launch("vsun", P.vdim.x, P.vdim.y, P.vdim.z); else zero(P.vsun, nv * 3); T.lap("sun in haze"); double pm = a.n("photons", 16);
    if (a.n("guide", 1)) { aim(); zero(P.qkey, P.qcap); zero(P.qval, (size_t)P.qcap * 8); zero(P.qgl, P.qcap); T.lap("aim photons"); }
    if (a.n("arrive", 0)) zero(P.counters, 16 + nwin); if (a.n("stats", 0)) { zero(P.counters, 16); P.flags |= 32; } allPhotons(pm, 1);  if (a.n("arrive", 0)) { CU(cudaDeviceSynchronize()); std::vector<float> c(256); CU(cudaMemcpy(c.data(), P.counters, 1024, cudaMemcpyDeviceToHost)); for (int i = 0; i < 40; i++) if (c[64 + i] != 0) printf("  material %d: sunlight arriving %.4g, leaving by reflection %.4g\n", i, c[64 + i], c[128 + i]); for (int i = 0; i < 6; i++) { printf("  hit %d:", i); for (int j = 0; j < 8; j++) printf(" %9.0f", c[192 + i * 8 + j]); printf("\n"); } printf("  invalid %.0f  zero or negative %.0f  huge %.0f  invalid at the start %.0f\n", c[240], c[241], c[242], c[243]); } T.lap("photons"); cover(); T.lap("cell coverage");
 volCoarse(volc.s, P.cdim, P.vdim, R, P.vsun, P.vcau, P.vamb);
    fineList(); P.rays = 2; P.frame = 50; 
#ifdef INST
    if (waving() && nFine) wave(0, nFine, 2, true); else
#endif
      { P.flags |= 8; if (nFine) L.launch("fine", nFine, 1); P.flags &= ~8; }
     std::vector<int> rs; { std::string q = a.s("rseq", P.open ? "1,1,2,4,8,16" : "1,1,2,4"); for (size_t i = 0; i < q.size();) { size_t e = q.find(',', i); if (e == std::string::npos) e = q.size(); rs.push_back(atoi(q.substr(i, e - i).c_str())); i = e + 1; } } int nr = rs.size(); int mid = a.n("midrays", 32);
    P.gcdf = nullptr; P.gacc = nullptr; if (gacc) { zero(P.gkey, P.gcap); zero(gacc, (size_t)P.gcap * GB); } int gfrom = a.n("gfrom", 3); for (int i = 0; i < nr; i++) { if (gacc && i >= 1) P.gacc = gacc; if (gacc && i >= gfrom) { guideCdf(P.gkey, P.gcap, gacc, gcdf, P.gexp); P.gcdf = gcdf; } coarse(rs[i], 100 + i); if (i == 1 || i == nr - 2) haze(i == 1 ? 4 : 8, 200 + i); if (i == 2 || i == nr - 2) { zero(P.vamb, nc * 4); P.rays = i == 2 ? 4 : mid; P.frame = 200 + i; if (hazy) L.launch("vamb", P.cdim.x, P.cdim.y, P.cdim.z); volCoarse(volc.s, P.cdim, P.vdim, R, P.vsun, P.vcau, P.vamb); } } P.gacc = nullptr; if (gacc) { guideCdf(P.gkey, P.gcap, gacc, gcdf, P.gexp); P.gcdf = gcdf; } T.lap("bounce light"); tally("coarse"); zero(P.counters, 256);
    haze(a.n("hzrays", 24), 300); if (!a.n("ambkeep", 0)) zero(P.vamb, nc * 4); P.rays = a.n("ambrays", 16); P.frame = 300; if (hazy) L.launch("vamb", P.cdim.x, P.cdim.y, P.cdim.z); tally("haze gather"); if (a.n("blur", 1)) { blurAmb(P.cdim, P.vamb, vtmp); if (a.n("blur", 1) > 1) { blurAmb(P.cdim, vtmp, P.vamb); blurAmb(P.cdim, P.vamb, vtmp); } volFull(vol.s, P.cdim, P.vdim, R, P.vsun, P.vcau, vtmp); } else volFull(vol.s, P.cdim, P.vdim, R, P.vsun, P.vcau, P.vamb); T.lap("haze light");
    fineList(); gatherFine((double)nFine * a.n("frays", P.open ? 64 : 32), 400); T.lap("surface light");
#ifdef INST
    if (a.n("stats", 0) && waves[0]) printf("  queues: %.1fM free rays, %.1fM of them go on, %.1fM lamps chosen for highlights, %.1fM rays to lamps chosen for cells\n", waves[0] / 1e6, waves[1] / 1e6, waves[2] / 1e6, waves[3] / 1e6); if (a.n("stats", 0) > 1) for (int k = 0; k < 3; k++) { printf("  %s: ", k == 0 ? "fine" : k == 1 ? "coarse" : "haze"); for (int i = 0; i < 8; i++) printf(" kind %d %.1fM (T %.2f)", i, kinds[k][i] / 1e6, kinds[k][8 + i] / std::max(kinds[k][i], 1.) / 1000); printf("\n"); }
#endif
    smooth(a.n("reach", keepDiff > 0 && !a.n("agree", 1) ? 0 : .35)); T.lap("smooth cells"); tally("fine gather"); if (a.n("tags", 0)) tags();
  }
};
// A camera path. Light found for one frame stays valid for the next, so every frame spends a fixed number of rays on the cells in view that need them most:
// first the ones no earlier frame has seen, then the ones with the fewest rays so far. Then the camera pass and the temporal denoiser.
static int movie(Lux& L, Args& a, int OW, int OH) {
  const int up = a.n("up", 1), W = OW / up, H = OH / up; Params& P = L.P; size_t N = (size_t)W * H, M = (size_t)OW * OH;      /* up=2: trace half the width and height, the denoiser fills in the rest from the frames before */ std::vector<Cam> path; { std::ifstream f(a.s("path", "scene/path.txt")); Cam c; while (f >> c.pos.x >> c.pos.y >> c.pos.z >> c.target.x >> c.target.y >> c.target.z >> c.lens >> c.shiftY) path.push_back(c); } if (path.empty()) { fprintf(stderr, "no path\n"); return 1; }
  Fast F(L, a, W, H); P.mirrorCam = 0; P.albedo = gpu<float4>(N); P.normal = gpu<float4>(N); P.extra = gpu<float4>(N); Denoiser dn(L.ctx, W, H, true, up); zero(dn.c, N); zero(dn.a, N); zero(dn.n, N); dn.run(); dn.first = true; const double extra = a.n("extra", 0); const uint32_t xcap = (uint32_t)(N * extra / 4 * 1.5) + 1024; uint32_t* xl = gpu<uint32_t>(xcap); float* xe = gpu<float>(N); double* xs = gpu<double>(1);      // extra samples for the noisiest pixels
  unsigned char* rgb = gpu<unsigned char>(M * 3); float4 *gout = gpu<float4>(M), *gtmp = gpu<float4>(M * 5); P.split = gpu<float4>(N); const float spread = a.n("pool", 8) * H / 1080, slow = a.n("poolnew", .12); P.over = gpu<float4>(N); float4 *phist = gpu<float4>(N / 4), *ptmp = gpu<float4>(N / 4), *lit = gpu<float4>(M); const int chr = a.n("chroma", 7); std::vector<unsigned char> host(M * 3);
  int spp = a.n("spp", 6), base = 0; const double target = a.n("target", 0); double rest = 0, each = 0;      /* target: milliseconds a frame may take. The samples per pixel follow from how long the last frames took */ const int from = a.n("from", 0), stop = std::min((int)path.size(), (int)a.n("frames", path.size())), dump = a.n("dump", -1); const float reach = a.n("reach", .35), most = a.n("fmost", 256); const double budget = a.n("mrays", 2) * 1e6; FILE* out = nullptr; std::string o = a.s("out", ""); if (o.size()) out = popen(o.c_str(), "w"); FILE* csv = fopen(a.s("csv", "renders/movie.csv").c_str(), "w"); fprintf(csv, "frame,cells_ms,camera_ms,denoise_ms,total_ms,lit_cells,spp\n"); CamBasis prev{}; std::vector<double> tot, tc, tr, td, sps; Timer Q{a.n("prof", 0) != 0}; std::map<std::string, std::vector<double>> prof;      // prof=1: where the time goes, step by step (waits for the GPU after each, so the total grows a little)
  std::vector<char> keep(path.size() + 1, 0); { std::stringstream ks(a.s("keep", "")); for (std::string q; std::getline(ks, q, ',');) if (atoi(q.c_str()) < (int)keep.size()) keep[atoi(q.c_str())] = 1; } const std::string kd = a.s("keepdir", "renders");      // keep=59,60: write these pictures as they are shown, outside the measured time
  for (int f = from; f < stop; f++) {
    if (f > from) { const float3 d = path[f].pos - path[f - 1].pos; if (dot(d, d) > a.n("cut", 100)) { dn.first = true; zero(phist, N / 4); } }      // a jump: nothing from before can be used again
    CU(cudaDeviceSynchronize()); auto t0 = clk::now(); L.setCam(path[f], W, H); const uint32_t fs = f * 10007u;
    if (f == from) { Timer T{false}; F.build(T); prev = P.cam; }
    else {
      Q.start(); zero(F.fwt, P.fcap); P.flags = 1; P.spp = a.n("mreg", 1); P.frame = 7 + fs; P.regstep = a.n("regstep", 2); L.launch("camera", W / P.regstep, H / P.regstep); P.regstep = 1; P.flags = 0; const uint32_t nn = listNew(P.fkey, P.fval, P.fcap, P.list, F.cnt); Q.lap("cells: find");
      if (nn) {   // new surface: find which coarse cells its light will be read from, and light those first
        P.rays = 2; P.frame = 50 + fs; P.flags = 8; L.launch("fine", nn, 1); P.flags = 0; F.nCoarse = listNewE(P.ckey, P.cval, P.ccap, P.list, F.cnt); const int rs[] = {4, 12}; if (F.nCoarse) for (int i = 0; i < 2; i++) { P.rays = rs[i]; P.frame = 100 + i + fs; L.launch("coarse", F.nCoarse, 1); commitCoarse(P.list, F.nCoarse, P.cval, P.cacc, 0); }
      }
      Q.lap("cells: light new"); F.nFine = listSeen(P.fkey, F.fwt, P.facc, most, P.fcap, P.list, F.cnt); F.gatherFine(budget, 400 + fs); Q.lap("cells: gather"); F.smooth(reach); Q.lap("cells: smooth"); F.follow(a.n("morephotons", .25), a.n("moretrial", .1), fs); Q.lap("photons");
    }
    CU(cudaDeviceSynchronize()); auto t1 = clk::now(); zero(P.accum, N); zero(P.albedo, N); zero(P.normal, N); zero(P.split, N); zero(P.over, N); if (target > 0 && each > 0) spp = std::min(std::max((int)((target * .97 - rest) / each), 2), 16); P.spp = spp; P.sppBase = base; base += spp; P.frame = 1000 + fs; Q.start(); L.launch("camera", W, H); Q.lap("camera");
    if (extra > 0) { P.plist = xl; const uint32_t m = planExtra(W, H, P.accum, P.normal, xe, xs, (uint32_t)(N * extra / 4), a.n("most", 32), 7 + fs, xl, xcap, F.cnt); P.frame = 90000 + fs; if (m) L.launch("extra", m, 1); Q.lap("extra samples"); }
    CU(cudaDeviceSynchronize()); auto t2 = clk::now();
    if (chr) chroma(W, H, P.accum, P.split, gout, chr); resolve(N, P.accum, P.albedo, P.normal, dn.c, dn.a, dn.n); flowField(W, H, P.extra, P.cam, prev, dn.flow); dn.run(); Q.lap("denoise"); shareGlints(W, H, P.over, P.sunx, P.accum, P.split, dn.o, lit, ptmp, phist, dn.flow, spread, f == from ? 1.f : slow, up); glare(OW, OH, dn.o, lit, gout, gtmp, a.n("glare", .06)); { const float e = powf(2.f, a.n("ev", 0)), l = 1 / (.2126f * .74f + .7152f + .0722f * 1.62f); tone(OW, OH, gout, a.n("night", 0) ? float3{e * l * .74f, e * l, e * l * 1.62f} : float3{e, e, e}, rgb); }      /* night=1: white balance for lamplight, NIGHT in kit/tone.py */ Q.lap("glare and tone"); for (auto& q : Q.v) prof[q.first].push_back(q.second); Q.v.clear(); CU(cudaDeviceSynchronize()); auto t3 = clk::now(); prev = P.cam; fprintf(csv, "%d,%.3f,%.3f,%.3f,%.3f,%u,%d\n", f, ms(t0, t1), ms(t1, t2), ms(t2, t3), ms(t0, t3), F.nFine, spp); if (f > from) { const double o = ms(t0, t1) + ms(t2, t3), e = ms(t1, t2) / spp, w = f < from + 4 ? 1 : .3; rest += (o - rest) * w; each += (e - each) * w; sps.push_back(spp); tot.push_back(ms(t0, t3)); tc.push_back(ms(t0, t1)); tr.push_back(ms(t1, t2)); td.push_back(ms(t2, t3)); } else printf("[lux] first frame %.1f ms\n", ms(t0, t3));
    if (keep[f]) { CU(cudaMemcpy(host.data(), rgb, M * 3, cudaMemcpyDeviceToHost)); FILE* fp = fopen((kd + "/f" + std::to_string(f) + ".rgb").c_str(), "wb"); fwrite(host.data(), 1, M * 3, fp); fclose(fp); }
    if (out) { CU(cudaMemcpy(host.data(), rgb, M * 3, cudaMemcpyDeviceToHost)); fwrite(host.data(), 1, M * 3, out); } if (dump == f) { writeF32("renders/dump.glow.f32", lit, OW, OH, false); writeF32("renders/dump.f32", dn.o, OW, OH, false); writeF32("renders/dump_raw.f32", dn.c, W, H, false); } dn.swap();
  }
  for (auto& q : prof) { std::sort(q.second.begin(), q.second.end()); printf("  %-18s %6.2f ms\n", q.first.c_str(), q.second[q.second.size() / 2]); }
  auto med = [](std::vector<double> v) { if (v.empty()) return 0.; std::sort(v.begin(), v.end()); return v[v.size() / 2]; }; auto w = tot; std::sort(w.begin(), w.end()); printf("[lux] movie %zu frames at %.0f spp: median %.1f ms a frame (cells %.1f, camera %.1f, denoise %.1f), slowest 1%% %.1f ms\n", tot.size(), med(sps), med(tot), med(tc), med(tr), med(td), w.empty() ? 0. : w[(size_t)(w.size() * .99)]);
  if (out) pclose(out); fclose(csv); return 0;
}
#ifdef INST
#include "live_wild.h"
#endif
static int runMode(Lux& L, Args& a, Cam cm, int W, int H) {
  Params& P = L.P; std::string mode = a.s("mode", "brute"); size_t N = (size_t)W * H; P.accum = gpu<float4>(N); zero(P.accum, N); P.maxDepth = a.n("depth", a.s("mode", "") == "brute" || a.s("mode", "") == "hybrid" ? 64 : 24); P.coatf = a.n("coatf", 1); P.dmax = a.n("dmax", 1000);
  auto M = L.mats; std::string only = a.s("only", ""), black = a.s("black", ""); if (only.size()) {   // keep one light source, for checking against Cycles
    if (only != "sun") P.env.sunIrr = {0, 0, 0}; if (only != "sky") P.env.horizon = P.env.zenith = P.env.ground = {0, 0, 0}; if (only != "lamp" && P.lampTris) M[P.lampMat].strength = 0; if (only != "flame") for (auto& q : M) if (q.kind == EMIT && q.pad) q.strength = 0;
  }
  if (black.size()) { std::stringstream q(black); std::string t; while (std::getline(q, t, ',')) { auto& k = M[atoi(t.c_str())]; k.kind = DIEL; k.color = {0, 0, 0}; k.rough = 1; k.ior = 1.0001f; k.nrm = -1; k.tex = -1; } }     // which surfaces carry a difference? Paint them black
#ifdef INST
  static const Fog fog0 = P.fog; P.fog = fog0; if (a.m.count("fog")) { P.fog.sigma = std::max(1e-9, (double)a.n("fog", 0)); P.fog.lo = {-3e4f, -3e4f, 0.f}; P.fog.hi = {3e4f, 3e4f, 900.f}; }      // fog=1e-4: try the city in another haze without packing it again
#endif
  const bool furnace = a.n("furnace", 0); if (furnace) { P.env.sunIrr = {0, 0, 0}; P.env.horizon = P.env.zenith = P.env.ground = {1, 1, 1}; P.env.glowK = 0; P.fog.sigma = 1e-9f; for (auto& q : M) if (q.kind == GLASS) q.sigma = {0, 0, 0}; else { q.kind = EMIT; q.color = {1, 1, 1}; q.strength = 1; } }      // white furnace: clear glass must vanish
  
  const bool nodisp = a.n("nodisp", 0); if (nodisp) for (auto& q : M) q.disp = 0;
  if (a.n("nonrm", 0)) for (auto& q : M) { q.nrm = -1; q.bumpK = 1; }
  if (only.size() || black.size() || furnace || nodisp || a.n("nonrm", 0)) {
#ifndef INST
    L.lights(M); P.flames = gpu(L.flames);
#endif
    P.mats = gpu(M); }
  if (a.n("nofog", 0)) P.fog.sigma = 1e-9f;
  if (mode == "brute") {
    P.tri3 = a.n("tri3", 1);
#ifdef INST
    P.wd.reach = nullptr; if (a.n("lreach", 0)) wildReach(L, a);      // exact pictures with lamps chosen by how far their light gets: the same light, less noise
#endif
    int spp = a.n("spp", 64), per = a.n("per", 4); P.spp = per; CU(cudaDeviceSynchronize()); auto t = clk::now(); for (int i = 0; i * per < spp; i++) { P.frame = i + 1 + (int)a.n("seed", 0) * 100000; L.launch("brute", W, H); if (i % 2) CU(cudaDeviceSynchronize()); } CU(cudaDeviceSynchronize()); double T = ms(t, clk::now()); printf("[lux] brute %dx%d %d spp %.1f ms  %.2f spp/s\n", W, H, spp, T, spp / T * 1000); writeF32(a.s("out", "renders/lux.f32"), P.accum, W, H, true); return 0;
  }
  if (mode == "hybrid") {   // low-noise reference: path tracing, with a fresh set of photons for every round
    Fast F(L, a, W, H); P.mirrorCam = 0; const bool shift = a.n("shift", 1); if (shift) P.qjit = 0; P.qspread = a.n("qspread", 0); int spp = a.n("spp", 1024), per = a.n("per", 2), rounds = a.n("sets", 16); double pm = a.n("photons", 64); P.spp = per; int seed = a.n("seed", 0) * 1000; zero(P.fkey, P.fcap); zero(F.fwt, P.fcap); P.fwt = F.fwt; P.flags = 1; P.spp = 4; P.frame = 7; L.launch("camera", W, H); P.flags = 0; P.spp = per; CU(cudaDeviceSynchronize()); auto t = clk::now(); int k = 0;
    float* share = nullptr; uint32_t* plist = nullptr; if (a.n("mphot", 1)) { P.mcap = (uint32_t)(a.n("mmil", 48) * 1e6); P.mmask = (1u << 24) - 1; P.mrec = gpu<MPhot>(P.mcap); P.mhead = gpu<uint32_t>(P.mmask + 1); P.mcnt = gpu<uint32_t>(1); } const std::string sf = a.s("share", ""); if (sf.size()) { std::vector<float> v(N); FILE* f = fopen(sf.c_str(), "rb"); if (!f || fread(v.data(), 4, N, f) != N) { fprintf(stderr, "no share map\n"); return 1; } fclose(f); share = gpu(v); plist = gpu<uint32_t>(2 * N); }      // which pixels deserve more samples, 1 on average
    for (int q = 0; q < rounds; q++) {
      P.plist = nullptr; auto clear = [&] { zero(P.qkey, P.qcap); zero(P.qval, (size_t)P.qcap * 8); zero(P.qgl, P.qcap); zero(P.vcau, F.nv * 3); if (P.mrec) { zero(P.mhead, P.mmask + 1); zero(P.mcnt, 1); } }; clear(); P.flags = 0; if (!q) F.aim(); clear(); if (shift) { std::mt19937 g(seed + q); std::uniform_real_distribution<float> u(0.f, 1.28f); P.qoff = {u(g), u(g), u(g)}; } F.photons(0, pm * .7, 1 + (seed + q) * 5); F.photons(1, pm * .2, 2 + (seed + q) * 5); F.photons(2, pm * .1, 3 + (seed + q) * 5); if (P.mrec && !q) { uint32_t c; CU(cudaDeviceSynchronize()); CU(cudaMemcpy(&c, P.mcnt, 4, cudaMemcpyDeviceToHost)); printf("  %.1f million photons on metal, room for %.0f\n", c / 1e6, P.mcap / 1e6); } F.cover(); P.flags = 16; P.plist = plist; if (!q) F.occupancy();
      for (; k * per < spp * (q + 1) / rounds; k++) { P.frame = k + 1 + seed * 1000; if (share) P.nlist = planList(N, share, .998f, seed * 1000 + k, plist, 2 * N, F.cnt); L.launch("brute", W, H); if (k % 2) CU(cudaDeviceSynchronize()); }
    } CU(cudaDeviceSynchronize()); double T = ms(t, clk::now()); printf("[lux] hybrid %dx%d %d spp %.1f ms\n", W, H, spp, T); writeF32(a.s("out", "renders/lux.f32"), P.accum, W, H, true); return 0;
  }
  if (mode == "leak") {   // is the building closed?
    P.albedo = gpu<float4>(N); L.launch("leak", W, H); std::vector<float4> o(N), d(N); CU(cudaMemcpy(o.data(), P.accum, N * 16, cudaMemcpyDeviceToHost)); CU(cudaMemcpy(d.data(), P.albedo, N * 16, cudaMemcpyDeviceToHost)); FILE* f = fopen(a.s("out", "renders/leaks.bin").c_str(), "wb"); size_t n = 0; for (size_t i = 0; i < N; i++) if (o[i].w > 0) { fwrite(&o[i], 12, 1, f); fwrite(&d[i], 12, 1, f); n++; } fclose(f); printf("[lux] %zu of %zu rays escape\n", n, N); return 0;
  }
  if (mode == "ao") {   // ageing input for scripts/weather.py: scene/N.bin in, scene/ao.bin out
    size_t n = L.realVerts; std::vector<float3> nn(n); FILE* f = fopen(a.s("normals", "scene/N.bin").c_str(), "rb"); if (!f || fread(nn.data(), 12, n, f) != n) { fprintf(stderr, "normals do not match the scene\n"); return 1; } fclose(f); std::vector<float4> v(n); for (size_t i = 0; i < n; i++) v[i] = make_float4(nn[i].x, nn[i].y, nn[i].z, 0);
    P.albedo = gpu(v); P.accum = gpu<float4>(n); zero(P.accum, n); P.w = 8192; P.h = n / 8192 + 1; P.rays = n; auto t = clk::now(); L.launch("ao", 8192, n / 8192 + 1, 1, true); CU(cudaDeviceSynchronize()); printf("[lux] openness of %zu points in %.0f ms\n", n, ms(t, clk::now())); CU(cudaMemcpy(v.data(), P.accum, n * 16, cudaMemcpyDeviceToHost)); std::vector<unsigned char> o(n * 4); for (size_t i = 0; i < n; i++) { const float q[4] = {v[i].x, v[i].y, v[i].z, v[i].w}; for (int k = 0; k < 4; k++) o[i * 4 + k] = (unsigned char)(255 * std::min(std::max(q[k], 0.f), 1.f) + .5f); } f = fopen(a.s("out", "scene/ao.bin").c_str(), "wb"); fwrite(o.data(), 4, n, f); fclose(f); return 0;
  }
  if (mode == "id") { L.launch("id", W, H); writeF32(a.s("out", "renders/id.f32"), P.accum, W, H, true); return 0; }
  if (mode == "movie") return movie(L, a, W, H);
#ifdef INST
  if (mode == "fast" && a.n("wild", 0)) return wild(L, a, W, H);
#endif
  if (mode == "fast") {
    Fast F(L, a, W, H);
#ifdef INST
    std::unique_ptr<StillCam> cam; if (a.n("lean", 1) && !(a.n("seconds", 0) > 0) && !(a.n("rounds", 0) > 0)) { cam.reset(new StillCam(L, a, W, H)); F.cam = cam.get(); }
#endif
    P.albedo = gpu<float4>(N); P.normal = gpu<float4>(N); zero(P.albedo, N); zero(P.normal, N); Denoiser* dn = a.n("dn", 0) ? new Denoiser(L.ctx, W, H) : nullptr; if (dn) { zero(dn->c, N); zero(dn->a, N); zero(dn->n, N); dn->run(); } Oidn* od = a.n("oidn", 6) ? new Oidn(W, H, a.n("oidn", 0), a.n("clean", 0)) : nullptr; Timer T{true}; T.start(); /* the denoiser loads its network on first use */ auto t0 = clk::now(); F.build(T); double tb = ms(t0, clk::now());
    // tries=file: for experiments with the camera alone. Every line of the file holds settings for one more picture from the same light patches; the pictures go to <out>_0.f32, <out>_1.f32 …
    std::vector<std::string> tries; { std::ifstream f(a.s("tries", "")); for (std::string l; f && std::getline(f, l);) tries.push_back(l); } const Params P1 = P; const auto m1 = a.m; const size_t held = pool.size(), laps = T.v.size();
    for (size_t it = 0; it < std::max(tries.size(), (size_t)1); it++) { if (tries.size()) { a.m = m1; P = P1; CU(cudaDeviceSynchronize()); while (pool.size() > held) { cudaFree(pool.back()); pool.pop_back(); } std::stringstream q(tries[it]); for (std::string w; q >> w;) { const size_t e = w.find('='); a.m[w.substr(0, e)] = w.substr(e + 1); } const std::string o = a.s("out", ""); a.m["out"] = o.substr(0, o.size() - 4) + "_" + std::to_string(it) + ".f32"; zero(P.albedo, N); zero(P.normal, N); zero(P.accum, N);
#ifdef INST
      F.cam = nullptr; cam.reset(); if (a.n("lean", 1)) { cam.reset(new StillCam(L, a, W, H)); F.cam = cam.get(); }
#endif
      CU(cudaDeviceSynchronize()); T.v.resize(laps); t0 = clk::now() - std::chrono::duration_cast<clk::duration>(std::chrono::duration<double, std::milli>(tb)); T.t = clk::now(); }
    if (a.n("stats", 0)) { F.occupancy(); F.stats(); probe(F.vol.t, "fine haze"); probe(F.volc.t, "coarse haze"); } int spp = a.n("spp", P.open ? 16 : 8), per = a.n("per", 32); const int chr = a.n("chroma", 4); float4* ctmp = gpu<float4>(N); P.split = gpu<float4>(N); zero(P.split, N); const float spread = a.n("pool", 8) * H / 1080; P.over = spread > 0 ? gpu<float4>(N) : nullptr; if (P.over) zero(P.over, N); P.sunx = P.over && a.n("sunx", 1) ? gpu<float4>(N) : nullptr; if (P.sunx) zero(P.sunx, N); if (a.n("live", 0)) P.flags |= a.n("live", 0) > 3 ? 452 : a.n("live", 0) > 2 ? 196 : a.n("live", 0) > 1 ? 68 : 4; const double limit = a.n("seconds", 0) * 1000, gt = a.n("rounds", 0) * 1000; const double keepD = F.keepDiff; F.diffOn(limit > 0 || gt > 0 ? 4 : std::min(spp, per));
#ifdef INST
    if (cam) { cam->lamps(); T.lap("lamps"); } else if (a.n("tiles", 1) && P.nflames) { P.tlw = (W + 7) / 8; P.tlq = a.n("tlq", 1); P.tlw2 = a.n("tlwide", 2); P.tl = gpu<TileL>((size_t)P.tlw * ((H + 7) / 8)); P.frame = 1 + 5000 * (int)a.n("seed", 0); 
#ifdef INST
      const int tn = P.tlw * ((H + 7) / 8); if (P.lp && a.n("wtiles", 1) && (size_t)tn * (8 * 48 + 512 * 8) <= (size_t)P.qcap * 32) { F.queues(); P.wtn = tn; zero((uint32_t*)P.wq + (size_t)tn * 8 * 12, (size_t)tn * 512); L.launch("tprobe", P.tlw, tn / P.tlw, 8); L.launch("tworth", 512, tn); L.launch("tbest", tn, 1); L.launch("tsee", 8, 32, tn); L.launch("tdone", tn, 1); } else
#endif
        L.launch("tiles", P.tlw, (H + 7) / 8);
      T.lap("light lists"); }
#endif
    const int part = keepD > 0 ? 4 : 16; auto sixteen = [&](int k) { for (int j = 0; j < 16; j += part) { P.spp = part; P.sppBase = spp + j; P.frame = 1000 + k * (16 / part) + j / part + 100000 * (int)a.n("seed", 0); L.launch("camera", W, H); F.diffs(P.frame); } CU(cudaDeviceSynchronize()); };      // sixteen looks through every pixel; with inherited rays in four portions, as the list of their questions takes 60 bytes each
#ifdef INST
    if (cam) { cam->shoot(spp); CU(cudaDeviceSynchronize()); if (a.n("say", 0)) printf("  %.1f looks a pixel, %.1f of them go on\n", cam->looks / N, cam->paths / N); } else
#endif
    if (gt > 0) { spp = 0; const double fr = a.n("frays", 64); double t1 = ms(t0, clk::now()), one = 0; int k = 0; do { if (k) F.renew(k, fr); sixteen(k); spp += 16; k++; const double t2 = ms(t0, clk::now()); one = t2 - t1; t1 = t2; } while (t1 + one + 40 < gt && spp < 65536); printf("  %d rounds of fresh patches\n", k); P.diff = 0; }
    else if (limit > 0) { spp = 0; double t1 = ms(t0, clk::now()), batch = 0; do { sixteen(spp / 16); spp += 16; const double t2 = ms(t0, clk::now()); batch = t2 - t1; t1 = t2; } while (t1 + batch + 40 < limit && spp < 4096); }      /* 40 ms are kept for the denoiser */
    else for (int i = 0; i * per < spp; i++) { P.spp = std::min(per, spp - i * per); P.sppBase = i * per; P.frame = 1000 + i + 5000 * (int)a.n("seed", 0); L.launch("camera", W, H); F.diffs(P.frame); } P.diff = 0; double ex = a.n("extra", P.open ? 0 : 12)      /* aiming more samples at noisy pixels pays inside the lens, not in the other scenes */ ; if (ex > 0) { uint32_t cap = (uint32_t)(N * ex / 4 * 1.5) + 1024; uint32_t* pl = gpu<uint32_t>(cap); P.plist = pl; uint32_t m = planExtra(W, H, P.accum, P.normal, gpu<float>(N), gpu<double>(1), (uint32_t)(N * ex / 4), a.n("most", 256), 7 + (int)a.n("seed", 0), pl, cap, F.cnt); P.sppBase = 0; P.frame = 90000 + (int)a.n("seed", 0); if (m) L.launch("extra", m, 1); } 
#ifdef INST
    if (cam) { if (chr) camChroma(W, H, P.accum, P.split, P.white, ctmp, chr, a.n("cneed", 4)); } else
#endif
    if (chr) chroma(W, H, P.accum, P.split, ctmp, chr); T.lap("camera"); if (P.dlay) { agree(W, H, P.dlay, P.accum, P.albedo, P.normal, a.n("aglev", 5), a.n("agneed", 0), gpu<float4>(N * 5)); T.lap("agree"); } F.tally("camera"); if (dn) { resolve(N, P.accum, P.albedo, P.normal, dn->c, dn->a, dn->n); dn->run(); T.lap("denoise"); } if (od) { resolve(N, P.accum, P.albedo, P.normal, od->c, od->a, od->n); od->run(); T.lap("denoise");
#ifdef INST
    if (cam && a.n("dump", 0)) { const std::string o = a.s("out", ""); cam->dump(o.substr(0, o.size() - 4) + ".dump", od->o); }
#endif
    if (a.n("restore", INSTANCED)) { restoreLight(W, H, od->c, od->o, gpu<char>(restoreSize(W, H)), 4, (float)a.n("rssure", .7), (float)a.n("rskeep", .03), (float)a.n("rslone", 12), a.n("rslow", 8), a.n("rslast", 64)); T.lap("light back"); } } float4* glow = nullptr; if (P.over) { float4 *o = od ? od->o : dn ? dn->o : nullptr, *t = gpu<float4>(N); glow = gpu<float4>(N); if (!o) { o = gpu<float4>(N); resolve(N, P.accum, P.albedo, P.normal, o, t, glow); } T.lap("-"); shareGlints(W, H, P.over, P.sunx, P.accum, P.split, o, glow, t, nullptr, nullptr, spread, 1, 1); T.lap("spread glints"); }
#ifdef INST
    if (P.lamps) { float4* o = od ? od->o : dn ? dn->o : P.accum; addLamps(N, P.lamps, o, !od && !dn); if (glow) addLamps(N, P.lamps, glow, 0); T.lap("add lamps"); }
#endif
    for (auto& q : T.v) printf("  %-14s %8.2f ms\n", q.first.c_str(), q.second);
    printf("[lux] fast %dx%d %d spp: build %.1f ms + camera %.1f ms = %.1f ms   cells: fine %u coarse %u\n", W, H, spp, tb, ms(t0, clk::now()) - tb, ms(t0, clk::now()), F.nFine, F.nCoarse); writeF32(a.s("out", "renders/lux.f32"), od ? od->o : dn ? dn->o : P.accum, W, H, !dn && !od); if (glow && a.n("glow", 0)) { std::string o = a.s("out", "renders/lux.f32"); writeF32(o.substr(0, o.size() - 4) + ".glow.f32", glow, W, H, false); }
    }
    return 0;
  }
  return 1;
}
