// lux: host side. Loads scene/lux.bin, builds the acceleration structures, runs the GPU passes, writes images and timings.
#include <malloc.h>
#include <algorithm>
#include <memory>
#include <optix.h>
#include <optix_stubs.h>
#include <optix_function_table_definition.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include "spectrum.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>
#include <string>
#include <map>
#include <iostream>
#include <functional>
#include <array>
#include <chrono>
#include <fstream>
#include <sstream>
#include <sys/stat.h>
#include <unistd.h>
#include <fcntl.h>
#include <sys/file.h>
#include <thread>
#include <mutex>
#include <condition_variable>
#include "shared.h"
#define CU(x) do { cudaError_t cu_err = (x); if (cu_err) { fprintf(stderr, "CUDA %s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(cu_err)); exit(1); } } while (0)
#define OX(x) do { OptixResult e = (x); if (e) { fprintf(stderr, "OptiX %s:%d %s\n", __FILE__, __LINE__, optixGetErrorName(e)); exit(1); } } while (0)
using clk = std::chrono::steady_clock;
static double ms(clk::time_point a, clk::time_point b) { return std::chrono::duration<double, std::milli>(b - a).count(); }
#ifdef INST
#define INSTANCED 1
#else
#define INSTANCED 0
#endif
static std::vector<void*> pool; static bool pooling = false;   // memory of one run, freed before the next in serve mode
static void take(void** p, size_t bytes) { static const int most = getenv("LUXGATE") ? 40 : 360; cudaError_t e; for (int i = 0; (e = cudaMalloc(p, bytes)) == cudaErrorMemoryAllocation && i < most; i++) { if (!i) { fprintf(stderr, "[lux] the card is full, waiting for %.0f MB\n", bytes / 1e6); cudaGetLastError(); } usleep(500000); } CU(e); }      // other programs share the card: wait up to three minutes for room, but only 20 s with the lock in hand: whoever has the room may be waiting for the lock
template <class T> static T* gpu(size_t n) { void* p; take(&p, n * sizeof(T)); if (pooling) pool.push_back(p); return (T*)p; }
template <class T> static T* gpu(const std::vector<T>& v) { T* p = gpu<T>(v.size()); CU(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice)); return p; }
template <class T> static void zero(T* p, size_t n) { CU(cudaMemsetAsync(p, 0, n * sizeof(T), 0)); }
static std::vector<std::function<void()>> cleanup;
static float3 operator+(float3 a, float3 b) { return make_float3(a.x + b.x, a.y + b.y, a.z + b.z); }
static float3 operator-(float3 a, float3 b) { return make_float3(a.x - b.x, a.y - b.y, a.z - b.z); }
static float3 operator*(float3 a, float s) { return make_float3(a.x * s, a.y * s, a.z * s); }
static float dot(float3 a, float3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
static float3 cross(float3 a, float3 b) { return make_float3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x); }
static float3 norm(float3 a) { return a * (1.f / sqrtf(a.x * a.x + a.y * a.y + a.z * a.z)); }

#ifdef INST
#include "live_boxes.h"
#endif
#ifdef CLK
void ckSum(const uint32_t*, size_t, double*, double*);
#endif
struct Lux {
  std::vector<Material> mats; std::vector<int2> ranges; std::vector<float3> verts; std::vector<uint3> idx; std::vector<TriRec> recs; std::vector<Flame> flames; Cam cam;
  std::vector<cudaTextureObject_t> tex; std::vector<float2> texInfo; int clearBase = 0;
  Params P{}; Params* dP; OptixDeviceContext ctx; OptixModule mod; OptixPipeline pipe; std::map<std::string, OptixShaderBindingTable> sbt;

#ifdef INST
#include "inst.h"
#else
  void load(const char* f) {
    FILE* fp = fopen(f, "rb"); if (!fp) { perror(f); exit(1); } int h[8]; auto rd = [&](void* p, size_t n) { if (fread(p, 1, n, fp) != n) { fprintf(stderr, "short read\n"); exit(1); } }; rd(h, 32); if (h[0] != 0x4C555831) exit(2);
    mats.resize(h[3]); ranges.resize(h[3]); verts.resize(h[1]); idx.resize(h[2]); recs.resize(h[2]); flames.resize(h[5]); static_assert(sizeof(Material) == 80 && sizeof(TriRec) == 64, "layout");
    rd(mats.data(), mats.size() * 80); rd(ranges.data(), ranges.size() * 8); rd(verts.data(), verts.size() * 12); rd(idx.data(), idx.size() * 12); rd(recs.data(), recs.size() * 64); { struct F24 { float3 c; float area; int tri0, ntri; }; std::vector<F24> q(flames.size()); static_assert(sizeof(F24) == 24, "layout"); rd(q.data(), q.size() * 24); for (size_t i = 0; i < q.size(); i++) flames[i] = {q[i].c, q[i].area, q[i].tri0, q[i].ntri, {0, 0, 0}}; } rd(&P.env, sizeof(Env)); rd(&P.fog, sizeof(Fog)); rd(P.bands, 72); for (int i = 0; i < 81; i++) P.spec[i] = {SPECTRUM[i][0], SPECTRUM[i][1], SPECTRUM[i][2]}; rd(&cam, sizeof(Cam));
    P.nflames = h[5]; P.lampTri0 = h[6]; P.lampTris = h[7]; clearBase = 0; while (clearBase < (int)mats.size() && !(mats[clearBase].kind == PANE || mats[clearBase].kind == WATER)) clearBase++; if (!(P.fog.sigma > 0)) P.fog.sigma = 1e-9f;
    { const float3 e = P.fog.hi - P.fog.lo; P.unit = cbrtf(e.x * e.y * e.z / 19566.f); if (fabsf(P.unit - 1) < .02f) P.unit = 1; }
    if (gate) gate(); textures(fp, h[4]);
    fclose(fp); realVerts = verts.size(); lights(mats); openSky();
  }
#endif
  std::function<void()> gate;      // called right before the first touch of the card
  void textures(FILE* fp, int n) {
    auto rd = [&](void* p, size_t n) { if (fread(p, 1, n, fp) != n) { fprintf(stderr, "short read\n"); exit(1); } };
    for (int i = 0; i < n; i++) {
      int t[3]; rd(t, 12); std::vector<uchar4> im((size_t)t[0] * t[1]); rd(im.data(), im.size() * 4); int L = 1; while ((t[0] >> L) > 0) L++;
      cudaMipmappedArray_t ma; cudaChannelFormatDesc cd = cudaCreateChannelDesc<uchar4>(); for (int k = 0; k < 1200 && cudaMallocMipmappedArray(&ma, &cd, make_cudaExtent(t[0], t[1], 0), L) == cudaErrorMemoryAllocation; k++) usleep(500000); int w = t[0], hh = t[1];
      if (!t[2]) {   // normal maps: average slopes, and keep the variance of what was averaged away in alpha, so far-off brushed metal stays rough
        std::vector<float4> s((size_t)w * hh); for (size_t i = 0; i < s.size(); i++) { float x = im[i].x / 127.5f - 1, y = im[i].y / 127.5f - 1, z = std::max(im[i].z / 127.5f - 1, .05f); s[i] = {x / z, y / z, .5f * (x * x + y * y) / (z * z), 0}; }
        for (int l = 0; l < L; l++) {
          std::vector<uchar4> e((size_t)w * hh); for (size_t i = 0; i < e.size(); i++) { float4 q = s[i]; float k = 1 / sqrtf(q.x * q.x + q.y * q.y + 1), v = sqrtf(std::max(q.z - .5f * (q.x * q.x + q.y * q.y), 0.f)); auto u = [](float f) { return (unsigned char)(std::min(std::max(f, 0.f), 1.f) * 255 + .5f); }; e[i] = l ? uchar4{u(q.x * k * .5f + .5f), u(q.y * k * .5f + .5f), u(k * .5f + .5f), u(v)} : uchar4{im[i].x, im[i].y, im[i].z, 0}; }
          cudaArray_t a; CU(cudaGetMipmappedArrayLevel(&a, ma, l)); CU(cudaMemcpy2DToArray(a, 0, 0, e.data(), w * 4, w * 4, hh, cudaMemcpyHostToDevice)); if (l == L - 1) break; int w2 = std::max(w / 2, 1), h2 = std::max(hh / 2, 1); std::vector<float4> o((size_t)w2 * h2);
          #pragma omp parallel for
          for (int y = 0; y < h2; y++) for (int x = 0; x < w2; x++) { float4 r{0, 0, 0, 0}; for (int k = 0; k < 4; k++) { float4 q = s[(size_t)std::min(2 * y + (k >> 1), hh - 1) * w + std::min(2 * x + (k & 1), w - 1)]; r.x += .25f * q.x; r.y += .25f * q.y; r.z += .25f * q.z; } o[(size_t)y * w2 + x] = r; }
          s.swap(o); w = w2; hh = h2;
        }
      } else for (int l = 0; l < L; l++) {
        cudaArray_t a; CU(cudaGetMipmappedArrayLevel(&a, ma, l)); CU(cudaMemcpy2DToArray(a, 0, 0, im.data(), w * 4, w * 4, hh, cudaMemcpyHostToDevice)); if (l == L - 1) break; int w2 = std::max(w / 2, 1), h2 = std::max(hh / 2, 1); std::vector<uchar4> o((size_t)w2 * h2);
        static float lin[256]; if (!lin[255]) for (int q = 0; q < 256; q++) { float x = q / 255.f; lin[q] = x <= .04045f ? x / 12.92f : powf((x + .055f) / 1.055f, 2.4f); } auto enc = [&](float x) { return (unsigned char)(255 * (x <= .0031308f ? 12.92f * x : 1.055f * powf(x, 1 / 2.4f) - .055f) + .5f); };
        #pragma omp parallel for
        for (int y = 0; y < h2; y++) for (int x = 0; x < w2; x++) { uchar4 c[4] = {im[(size_t)(2 * y) * w + 2 * x], im[(size_t)(2 * y) * w + 2 * x + 1], im[(size_t)(2 * y + 1) * w + 2 * x], im[(size_t)(2 * y + 1) * w + 2 * x + 1]}; float r = 0, g = 0, b = 0, q = 0; for (auto& k : c) { if (t[2]) { r += lin[k.x]; g += lin[k.y]; b += lin[k.z]; } else { r += k.x; g += k.y; b += k.z; } q += k.w; } o[(size_t)y * w2 + x] = t[2] ? uchar4{enc(r / 4), enc(g / 4), enc(b / 4), (unsigned char)(q / 4 + .5f)} : uchar4{(unsigned char)(r / 4 + .5f), (unsigned char)(g / 4 + .5f), (unsigned char)(b / 4 + .5f), (unsigned char)(q / 4 + .5f)}; }
        im.swap(o); w = w2; hh = h2;
      }
      cudaResourceDesc rdsc{}; rdsc.resType = cudaResourceTypeMipmappedArray; rdsc.res.mipmap.mipmap = ma; cudaTextureDesc td{}; td.addressMode[0] = td.addressMode[1] = cudaAddressModeWrap; td.filterMode = cudaFilterModeLinear; td.mipmapFilterMode = cudaFilterModeLinear; td.readMode = cudaReadModeNormalizedFloat; td.normalizedCoords = 1; td.sRGB = t[2]; td.maxAnisotropy = 1; td.maxMipmapLevelClamp = L - 1; cudaTextureObject_t o; CU(cudaCreateTextureObject(&o, &rdsc, &td, nullptr)); tex.push_back(o); texInfo.push_back({(float)t[0], (float)t[1]});
    }
  }
#ifndef INST
  size_t realVerts = 0; int portal0 = 0, portalN = 0;
  void lights(std::vector<Material>& m) {      // every listed light gets the colour and strength of the material it is made of
    for (auto& q : m) if (q.kind == EMIT) q.pad = 0; double A = 0; for (auto& f : flames) { size_t i = 0; while (!(f.tri0 >= ranges[i].x && f.tri0 < ranges[i].x + ranges[i].y)) i++; m[i].pad = 1; f.Le = m[i].color * m[i].strength; for (int t = f.tri0; t < f.tri0 + f.ntri; t++) recs[t].t[0] = (uint32_t)(&f - flames.data());      /* a glowing triangle knows its light */ A += f.area; } P.flameR = flames.empty() ? .006f : .57f * sqrtf(A / flames.size() / (4 * M_PI));
  }
  // No textured windows? Then sunlight may come from anywhere: photons start on a grid of triangles above the scene, square to the sun and as wide as the scene looks from there. Rays never see it.
  void openSky() {
    P.open = 0; for (auto& m : mats) if (m.kind == PANE && m.tex >= 0) return; P.open = 1; if (P.env.sunIrr.x + P.env.sunIrr.y + P.env.sunIrr.z <= 0) return; const float3 w = P.env.sunDir, u = norm(cross(w, fabsf(w.z) < .9f ? make_float3(0, 0, 1) : make_float3(1, 0, 0))), v = cross(w, u), c = (P.fog.lo + P.fog.hi) * .5f; const float3 h = (P.fog.hi - P.fog.lo) * .5f;
    auto half = [&](float3 a) { return fabsf(a.x) * h.x + fabsf(a.y) * h.y + fabsf(a.z) * h.z; }; const float U = half(u), V = half(v), D = half(w) + .5f * P.unit, s = .08f * P.unit; const int nu = std::min(std::max((int)ceilf(2 * U / s), 8), 256), nv = std::min(std::max((int)ceilf(2 * V / s), 8), 256); const unsigned b = verts.size(); portal0 = idx.size(); const float3 o = c - w * D;
    for (int j = 0; j <= nv; j++) for (int i = 0; i <= nu; i++) verts.push_back(o + u * (U * (2.f * i / nu - 1)) + v * (V * (2.f * j / nv - 1))); for (int j = 0; j < nv; j++) for (int i = 0; i < nu; i++) { const unsigned q = b + j * (nu + 1) + i; idx.push_back({q, q + 1, q + nu + 2}); idx.push_back({q, q + nu + 2, q + nu + 1}); } portalN = idx.size() - portal0; printf("[lux] no windows: sunlight starts on a plane of %.1f x %.1f m, %d triangles\n", 2 * U, 2 * V, portalN);
  }
  OptixTraversableHandle gas(int m0, int m1, bool compact = true) {
    if (m0 >= m1) return 0;      // nothing of this kind: rays miss an empty structure
    OptixAccelBuildOptions bo{}; bo.buildFlags = OPTIX_BUILD_FLAG_PREFER_FAST_TRACE | OPTIX_BUILD_FLAG_ALLOW_COMPACTION; bo.operation = OPTIX_BUILD_OPERATION_BUILD; int n = m1 - m0; std::vector<OptixBuildInput> in(n); static unsigned flag[1] = {OPTIX_GEOMETRY_FLAG_DISABLE_ANYHIT}; static CUdeviceptr vb; vb = (CUdeviceptr)P.verts;
    for (int i = 0; i < n; i++) { auto& b = in[i]; b = {}; b.type = OPTIX_BUILD_INPUT_TYPE_TRIANGLES; auto& t = b.triangleArray; t.vertexFormat = OPTIX_VERTEX_FORMAT_FLOAT3; t.vertexStrideInBytes = 12; t.numVertices = verts.size(); t.vertexBuffers = &vb; t.indexFormat = OPTIX_INDICES_FORMAT_UNSIGNED_INT3; t.indexStrideInBytes = 12; t.numIndexTriplets = ranges[m0 + i].y; t.indexBuffer = (CUdeviceptr)(P.idx + ranges[m0 + i].x); t.flags = flag; t.numSbtRecords = 1; t.primitiveIndexOffset = ranges[m0 + i].x; }
    OptixAccelBufferSizes sz; OX(optixAccelComputeMemoryUsage(ctx, &bo, in.data(), n, &sz)); char* tmp = gpu<char>(sz.tempSizeInBytes); char* out = gpu<char>(sz.outputSizeInBytes); size_t* cs = gpu<size_t>(1); OptixAccelEmitDesc ed{}; ed.type = OPTIX_PROPERTY_TYPE_COMPACTED_SIZE; ed.result = (CUdeviceptr)cs; OptixTraversableHandle h;
    OX(optixAccelBuild(ctx, 0, &bo, in.data(), n, (CUdeviceptr)tmp, sz.tempSizeInBytes, (CUdeviceptr)out, sz.outputSizeInBytes, &h, &ed, 1)); size_t c; CU(cudaMemcpy(&c, cs, 8, cudaMemcpyDeviceToHost)); CU(cudaFree(tmp)); char* cb = gpu<char>(c); OX(optixAccelCompact(ctx, 0, h, (CUdeviceptr)cb, c, &h)); CU(cudaDeviceSynchronize()); CU(cudaFree(out)); CU(cudaFree(cs)); gasBytes += c; gasMem.push_back(cb); return h;
  }
  size_t gasBytes = 0; std::vector<void*> gasMem;
  // Moving water: new places and normals for a run of vertices (file: first vertex, count, positions, normals), then the rays' search trees are built again.
  void move(const std::string& f) {
    FILE* fp = fopen(f.c_str(), "rb"); if (!fp) { perror(f.c_str()); exit(1); } int h[2]; if (fread(h, 4, 2, fp) != 2) exit(1); std::vector<float3> nn(h[1]); if (fread(&verts[h[0]], 12, h[1], fp) != (size_t)h[1] || fread(nn.data(), 12, h[1], fp) != (size_t)h[1]) exit(1); fclose(fp);
    auto enc = [](float3 n) { const float s = 1 / (fabsf(n.x) + fabsf(n.y) + fabsf(n.z)); float x = n.x * s, y = n.y * s; if (n.z < 0) { const float a = (1 - fabsf(y)) * (x >= 0 ? 1 : -1), b = (1 - fabsf(x)) * (y >= 0 ? 1 : -1); x = a; y = b; } auto q = [](float v) { return (uint32_t)std::min(std::max((v * .5f + .5f) * 65535.f + .5f, 0.f), 65535.f); }; return q(x) | q(y) << 16; };
    #pragma omp parallel for
    for (size_t i = 0; i < recs.size(); i++) { const uint3 t = idx[i]; const unsigned a = h[0], b = h[0] + h[1]; if (t.x < a || t.x >= b) continue; recs[i].n[0] = enc(nn[t.x - a]); recs[i].n[1] = enc(nn[t.y - a]); recs[i].n[2] = enc(nn[t.z - a]); recs[i].ng = enc(norm(cross(verts[t.y] - verts[t.x], verts[t.z] - verts[t.x]))); }
    CU(cudaMemcpy((void*)P.verts, verts.data(), verts.size() * 12, cudaMemcpyHostToDevice)); CU(cudaMemcpy((void*)P.tris, recs.data(), recs.size() * 64, cudaMemcpyHostToDevice)); const bool was = pooling; pooling = false; for (void* p : gasMem) cudaFree(p); gasMem.clear(); P.all = gas(0, mats.size()); P.opaque = gas(0, clearBase); P.clear = gas(clearBase, mats.size()); pooling = was;
  }
#else
  void move(const std::string&) {}
#endif
  void init(const std::string& ir) {
    for (int i = 0; i < 600 && cudaFree(0) == cudaErrorMemoryAllocation; i++) usleep(500000); CU(cudaFree(0)); OX(optixInit()); OptixDeviceContextOptions o{}; o.logCallbackFunction = [](unsigned l, const char* t, const char* m, void*) { if (l <= 3) fprintf(stderr, "[optix %s] %s\n", t, m); }; o.logCallbackLevel = 3; CUcontext cc = 0; OX(optixDeviceContextCreate(cc, &o, &ctx)); use(ir); dP = gpu<Params>(1);
    if (const char* q = getenv("LUX_PIPES")) { std::stringstream s(q); for (std::string t; std::getline(s, t, ';');) use(t); use(ir); }      // several versions of the ray programs in one run, made before the card is claimed: LUX_PIPES="file;file@registers"
  }
  // The ray programs of a file, name[@most registers per thread], compiled on first use and kept.
  bool tell = false;
  struct Pipe { OptixModule mod; OptixPipeline pipe; std::map<std::string, OptixShaderBindingTable> sbt; }; std::map<std::string, Pipe> pipes;
  void use(const std::string& name) {
    if (pipes.count(name)) { const Pipe& q = pipes[name]; mod = q.mod; pipe = q.pipe; sbt = q.sbt; return; } sbt.clear(); const size_t cut = name.rfind('@'); const std::string ir = name.substr(0, cut); const int regs = cut == std::string::npos ? 0 : atoi(name.c_str() + cut + 1); const bool keepPool = pooling; pooling = false;
    std::ifstream f(ir, std::ios::binary); std::string code((std::istreambuf_iterator<char>(f)), {}); if (code.empty()) { fprintf(stderr, "no ir\n"); exit(1); }
    OptixModuleCompileOptions mo{}; mo.optLevel = OPTIX_COMPILE_OPTIMIZATION_LEVEL_3; mo.debugLevel = OPTIX_COMPILE_DEBUG_LEVEL_NONE; mo.maxRegisterCount = regs; OptixPipelineCompileOptions po{}; po.traversableGraphFlags =
#ifdef INST
      OPTIX_TRAVERSABLE_GRAPH_FLAG_ALLOW_SINGLE_LEVEL_INSTANCING;
#else
      OPTIX_TRAVERSABLE_GRAPH_FLAG_ALLOW_SINGLE_GAS;
#endif
    po.numPayloadValues = INSTANCED ? 10 : 0; po.numAttributeValues = 2; po.pipelineLaunchParamsVariableName = "P"; po.pipelineLaunchParamsSizeInBytes = sizeof(Params); po.usesPrimitiveTypeFlags = OPTIX_PRIMITIVE_TYPE_FLAGS_TRIANGLE | (INSTANCED ? OPTIX_PRIMITIVE_TYPE_FLAGS_CUSTOM : 0);      // payload and custom shapes: the cones that collect lamps (live_wild.cuh)
    char log[8192]; size_t ln = sizeof log; OptixTask first; OptixResult r = optixModuleCreateWithTasks(ctx, &mo, &po, code.data(), code.size(), log, &ln, &mod, &first); if (r) { fprintf(stderr, "%s\n", log); exit(1); }
    {   // compile on many cores: every finished piece of work may bring new ones
      std::mutex m; std::condition_variable cv; std::vector<OptixTask> todo{first}; int busy = 0; auto work = [&] { std::unique_lock<std::mutex> k(m); for (;;) { cv.wait(k, [&] { return !todo.empty() || !busy; }); if (todo.empty()) return; OptixTask t = todo.back(); todo.pop_back(); busy++; k.unlock(); OptixTask more[32]; unsigned n = 0; OX(optixTaskExecute(t, more, 32, &n)); k.lock(); for (unsigned i = 0; i < n; i++) todo.push_back(more[i]); busy--; cv.notify_all(); } };
      std::vector<std::thread> th; for (int i = 0; i < 24; i++) th.emplace_back(work); for (auto& t : th) t.join(); OptixModuleCompileState st; OX(optixModuleGetCompilationState(mod, &st)); if (st != OPTIX_MODULE_COMPILE_STATE_COMPLETED) { fprintf(stderr, "compile failed: %s\n", log); exit(1); }
    }
    std::vector<OptixProgramGroup> pg; std::vector<std::string> names; std::vector<char*> hold; OptixProgramGroupOptions go{};
    auto add = [&](OptixProgramGroupDesc d) { OptixProgramGroup g; ln = sizeof log; OptixResult r = optixProgramGroupCreate(ctx, &d, 1, &go, log, &ln, &g); if (r) { fprintf(stderr, "pg %s\n", log); exit(1); } pg.push_back(g); };
    OptixProgramGroupDesc d{}; d.kind = OPTIX_PROGRAM_GROUP_KIND_MISS; d.miss.module = mod; d.miss.entryFunctionName = "__miss__none"; add(d); d = {}; d.kind = OPTIX_PROGRAM_GROUP_KIND_HITGROUP; add(d); const int hits = INSTANCED ? 2 : 1; if (INSTANCED) { d.hitgroup.moduleIS = mod; d.hitgroup.entryFunctionNameIS = "__intersection__lamp"; add(d); }
    std::ifstream rl(ir.substr(0, ir.rfind('/')) + "/raygens.txt"); for (std::string n; rl >> n;) { names.push_back(n); d = {}; d.kind = OPTIX_PROGRAM_GROUP_KIND_RAYGEN; d.raygen.module = mod; d.raygen.entryFunctionName = strdup(n.c_str()); add(d); }
    OptixPipelineLinkOptions lo{}; lo.maxTraceDepth = 1; ln = sizeof log; r = optixPipelineCreate(ctx, &po, &lo, pg.data(), pg.size(), log, &ln, &pipe); if (r) { fprintf(stderr, "pipe %s\n", log); exit(1); }
    if (tell) { printf("[lux] memory per thread outside the registers, bytes:"); for (size_t i = 0; i < names.size(); i++) { OptixStackSizes z{}; optixProgramGroupGetStackSize(pg[i + 1 + hits], &z, pipe); printf(" %s %u", names[i].c_str() + 10, z.cssRG); } printf("\n"); }
    char* rec = gpu<char>(pg.size() * 64); for (size_t i = 0; i < pg.size(); i++) { char b[64] = {}; OX(optixSbtRecordPackHeader(pg[i], b)); CU(cudaMemcpy(rec + i * 64, b, 64, cudaMemcpyHostToDevice)); }
    for (size_t i = 0; i < names.size(); i++) { OptixShaderBindingTable s{}; s.raygenRecord = (CUdeviceptr)(rec + (i + 1 + hits) * 64); s.missRecordBase = (CUdeviceptr)rec; s.missRecordStrideInBytes = 64; s.missRecordCount = 1; s.hitgroupRecordBase = (CUdeviceptr)(rec + 64); s.hitgroupRecordStrideInBytes = 64; s.hitgroupRecordCount = hits; sbt[names[i].substr(10)] = s; }
    pipes[name] = {mod, pipe, sbt}; pooling = keepPool;
  }
#ifndef INST
  void upload() {
    P.mats = gpu(mats); P.tris = gpu(recs); P.verts = gpu(verts); P.idx = gpu(idx); P.flames = gpu(flames); P.tex = gpu(tex); P.texInfo = gpu(texInfo); P.clearBase = clearBase; for (int i = 0; i < (int)mats.size(); i++) if (mats[i].kind == EMIT && P.lampTris && ranges[i].x == P.lampTri0) P.lampMat = i;
    auto t0 = clk::now(); P.all = gas(0, mats.size()); P.opaque = gas(0, clearBase); P.clear = gas(clearBase, mats.size()); CU(cudaDeviceSynchronize()); printf("[lux] %zu triangles, 3 acceleration structures in %.0f ms, %.0f MB\n", idx.size(), ms(t0, clk::now()), gasBytes / 1048576.0);
    std::vector<float2> bh(1024); { const int N = 1 << 16; std::vector<double> c(N + 1); for (int i = 0; i < N; i++) { double v = 2 * M_PI * (i + .5) / N; c[i + 1] = c[i] + .35875 - .48829 * cos(v) + .14128 * cos(2 * v) - .01168 * cos(3 * v); } int j = 0; for (int i = 0; i < 1024; i++) { double u = (i + .5) / 1024 * c[N]; while (c[j + 1] < u) j++; bh[i] = {(float)(((j + (u - c[j]) / (c[j + 1] - c[j])) / N - .5) * 3.0), 0}; } } P.bh = gpu(bh);
    P.lgCell = P.unit; P.lgLo = P.fog.lo; { const float3 e = P.fog.hi - P.fog.lo; P.lgDim = {(int)ceilf(e.x / P.lgCell), (int)ceilf(e.y / P.lgCell), (int)ceilf(e.z / P.lgCell)}; } int nf = flames.size(); const int gx = P.lgDim.x, gy = P.lgDim.y, gn = gx * gy * P.lgDim.z; std::vector<float> cdf(std::max((size_t)gn * nf, (size_t)1));
    #pragma omp parallel for
    for (int c = 0; c < gn; c++) if (nf) { const float3 p = P.lgLo + make_float3(c % gx + .5f, c / gx % gy + .5f, c / (gx * gy) + .5f) * P.lgCell; double s = 0; for (int i = 0; i < nf; i++) { float3 q = flames[i].c - p; s += flames[i].area * (flames[i].Le.x + flames[i].Le.y + flames[i].Le.z) / std::max(dot(q, q), .35f * P.lgCell * P.lgCell); cdf[(size_t)c * nf + i] = s; } for (int i = 0; i < nf; i++) cdf[(size_t)c * nf + i] /= s; cdf[(size_t)c * nf + nf - 1] = 1; }
    P.lgCdf = gpu(cdf);
  }
#endif
  void setCam(const Cam& c, int w, int h) {
#ifdef INST
    P.wd.farhit = 50;
#endif
    float3 f = norm(c.target - c.pos), r = norm(cross(f, make_float3(0, 0, 1))), u = cross(r, f); float k = 18.f / c.lens; P.cam = {c.pos, r * k, u * k, f + u * (k * 2 * c.shiftY)}; P.w = w; P.h = h; P.pixAngle = 2 * k / w; }
  bool timing = false; std::map<std::string, std::pair<double, double>> spent;      // ltime=1: time and threads of every ray program, one launch after the other
  void launch(const char* n, int w, int h, int d = 1, bool wait = false) { if (!sbt.count(n)) { fprintf(stderr, "no raygen %s\n", n); exit(1); } 
#ifdef CLK
    static uint32_t* ck = nullptr; static double* cs = nullptr; if (!ck) { const bool q = pooling; pooling = false; ck = gpu<uint32_t>((size_t)CKN * 2 << 24); cs = gpu<double>(2 * CKN); pooling = q; } P.ckb = ck; const size_t cn = std::min((size_t)w * h * d, (size_t)1 << 24); zero(ck, cn * 2 * CKN); CU(cudaDeviceSynchronize()); const auto ct = clk::now();
#endif
    const bool lt = timing; clk::time_point l0; if (lt) { CU(cudaDeviceSynchronize()); l0 = clk::now(); }
    CU(cudaMemcpyAsync(dP, &P, sizeof P, cudaMemcpyHostToDevice, 0)); OX(optixLaunch(pipe, 0, (CUdeviceptr)dP, sizeof P, &sbt[n], w, h, d)); if (lt) { CU(cudaDeviceSynchronize()); auto& q = spent[n]; q.first += ms(l0, clk::now()); q.second += (double)w * h * d; }
#ifdef CLK
    CU(cudaDeviceSynchronize()); const double cm = ms(ct, clk::now()); double cv[2 * CKN]; ckSum(ck, cn, cs, cv); printf("[clk] %s %zu threads flags %d rays %d spp %d: %.2f ms;", n, (size_t)w * h * d, P.flags, P.rays, P.spp, cm); static const char* nm[CKN] = {"all", "trace", "tr.solid", "tr.clear", "reorder", "surface", "coarseE", "pick", "prob", "wins", "fine", "march", "point", "shade", "setup", "x"}; for (int i = 0; i < CKN; i++) if (cv[2 * i + 1] > 0) printf(" %s %.1f%% x%.2fM %.0fcy |", nm[i], 100 * cv[2 * i] / std::max(cv[0], 1.), cv[2 * i + 1] / 1e6, 16 * cv[2 * i] / cv[2 * i + 1]); printf(" threads at work %.0f\n", 16 * cv[0] / (cm * 2.35e6));
#endif
    static const bool say = getenv("LUX_TRACE") != nullptr; if (say) { fprintf(stderr, "launch %s %d %d %d\n", n, w, h, d); wait = true; } if (wait) CU(cudaDeviceSynchronize()); }
};
static void writeF32(const std::string& f, const float4* dev, int w, int h, bool norm) {
  std::vector<float4> a((size_t)w * h); CU(cudaMemcpy(a.data(), dev, a.size() * 16, cudaMemcpyDeviceToHost)); std::vector<float> o((size_t)w * h * 3 + 2); o[0] = w; o[1] = h; for (int y = 0; y < h; y++) for (int x = 0; x < w; x++) { auto& q = a[(size_t)(h - 1 - y) * w + x]; float s = norm && q.w > 0 ? 1 / q.w : 1; float* p = &o[2 + 3 * ((size_t)y * w + x)]; p[0] = q.x * s; p[1] = q.y * s; p[2] = q.z * s; } FILE* fp = fopen(f.c_str(), "wb"); fwrite(o.data(), 4, o.size(), fp); fclose(fp);
}
struct Args { std::map<std::string, std::string> m; Args(int c, char** v) { for (int i = 1; i < c; i++) { std::string s = v[i]; size_t e = s.find('='); if (e != std::string::npos) m[s.substr(0, e)] = s.substr(e + 1); else m[s] = "1"; }
  // seconds=2: use this much time for the picture. More light particles and rays, patches as small as a pixel or two, and then samples until the time is up. Anything set by hand still wins.
  if (m.count("seconds")) { std::stringstream q("photons=64 frays=128 rseq=1,1,2,4,8,16,16 cellscale=1.4 cellmin=.0035 ccell=.05 fbits=24 cbits=24 regspp=16 suntests=48 sunrays=8 qsig=3"); for (std::string w; q >> w;) { const size_t e = w.find('='); m.emplace(w.substr(0, e), w.substr(e + 1)); } } } double n(const char* k, double d) { return m.count(k) ? atof(m[k].c_str()) : d; } std::string s(const char* k, const char* d) { return m.count(k) ? m[k] : d; } };
#include "passes.h"
int main(int c, char** v) {
  Args a(c, v); std::string dir = std::string(v[0]).substr(0, std::string(v[0]).rfind('/')); Lux L; auto t0 = clk::now();
  if (a.s("mode", "") == "warm") { L.tell = true; L.init(dir + "/device.optixir"); fclose(fopen((dir + "/warm").c_str(), "w")); printf("[lux] ray programs compiled in %.1f s\n", ms(t0, clk::now()) / 1e3); return 0; }      // compile the ray programs into OptiX's cache, without a scene and without the card's lock (build.sh)
  const char* q = getenv("LUXGATE"); const bool early = q && !access((dir + "/warm").c_str(), F_OK); auto lock = [&] { const int g = open(q, O_RDWR | O_CREAT, 0666); flock(g, LOCK_EX); };      // LUXGATE=file: several programs may load their scenes at the same time, but only one of them uses the card. Held until the program ends.
  // Whoever waits must not sit on the card's memory: a dozen waiting programs with 1 GB each once left no room for the one that had the lock, and everything stood still. So the wait comes before the first touch of the card, if the ray programs are compiled already (mode=warm)
  if (early) L.gate = lock; L.load(a.s("scene", "scene/lux.bin").c_str()); auto t1 = clk::now();
  L.init(dir + "/device.optixir"); auto t2 = clk::now(); if (q && !early) { lock(); t2 = clk::now(); }
#ifdef INST
  L.opt = a.m;
#endif
  L.upload(); printf("[lux] load %.0f ms, pipeline %.0f ms, upload+build %.0f ms\n", ms(t0, t1), ms(t1, t2), ms(t2, clk::now()));
  auto camOf = [](Args& q, Cam cm) { if (q.m.count("cam")) { std::stringstream ss(q.m["cam"]); char t; ss >> cm.pos.x >> t >> cm.pos.y >> t >> cm.pos.z >> t >> cm.target.x >> t >> cm.target.y >> t >> cm.target.z >> t >> cm.lens >> t >> cm.shiftY; } return cm; }; Cam cm = camOf(a, L.cam);
  int W = a.n("w", 1920), H = a.n("h", 1080); L.setCam(cm, W, H); if (a.s("mode", "") != "serve") return runMode(L, a, cm, W, H);
  pooling = true; const int W0 = W, H0 = H; Params P0 = L.P; for (std::string line; std::getline(std::cin, line);) {   // one run per line: "key=value key=value …"
    std::vector<std::string> w{"lux"}; std::stringstream ss(line); for (std::string q; ss >> q;) w.push_back(q); std::vector<char*> v2; for (auto& q : w) v2.push_back(q.data()); Args b(v2.size(), v2.data()); if (!b.m.count("mode")) b.m["mode"] = "fast"; L.P = P0; L.use(b.s("pipe", (dir + "/device.optixir").c_str())); if (b.m.count("water")) { L.move(b.m["water"]); P0 = L.P; } W = b.n("w", W0); H = b.n("h", H0); const Cam cb = camOf(b, cm); L.setCam(cb, W, H); for (int i = 0; i < (int)b.n("n", 1); i++) { L.P = P0; L.setCam(cb, W, H); L.timing = b.n("ltime", 0); L.spent.clear(); runMode(L, b, cb, W, H); CU(cudaDeviceSynchronize()); for (auto& q : L.spent) printf("  [launch] %-9s %8.1f ms %8.2fM threads\n", q.first.c_str(), q.second.first, q.second.second / 1e6); for (auto& f : cleanup) f(); cleanup.clear(); for (void* p : pool) cudaFree(p); pool.clear(); }      /* every repeat gives its memory back: three at 4K fill the card */
    printf("[done] %s\n", b.s("out", "").c_str()); fflush(stdout);
  }
  return 0;
}
