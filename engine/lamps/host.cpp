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
#include <filesystem>
#include "shared.h"
#define CU(x) do { cudaError_t cu_err = (x); if (cu_err) { fprintf(stderr, "CUDA %s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(cu_err)); exit(1); } } while (0)
#define OX(x) do { OptixResult e = (x); if (e) { fprintf(stderr, "OptiX %s:%d %s\n", __FILE__, __LINE__, optixGetErrorName(e)); exit(1); } } while (0)
using clk = std::chrono::steady_clock;
static double ms(clk::time_point a, clk::time_point b) { return std::chrono::duration<double, std::milli>(b - a).count(); }
#define INSTANCED 1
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

#include "live_boxes.h"
struct Lux {
  std::vector<Material> mats; std::vector<int2> ranges; std::vector<float3> verts; std::vector<uint3> idx; std::vector<TriRec> recs; std::vector<Flame> flames; Cam cam;
  std::vector<cudaTextureObject_t> tex; std::vector<float2> texInfo; int clearBase = 0;
  Params P{}; Params* dP; OptixDeviceContext ctx; OptixModule mod; OptixPipeline pipe; std::map<std::string, OptixShaderBindingTable> sbt;

#include "inst.h"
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
  void move(const std::string&) {}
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
      OPTIX_TRAVERSABLE_GRAPH_FLAG_ALLOW_SINGLE_LEVEL_INSTANCING;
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
  void setCam(const Cam& c, int w, int h) {
    P.wd.farhit = 50;
    float3 f = norm(c.target - c.pos), r = norm(cross(f, make_float3(0, 0, 1))), u = cross(r, f); float k = 18.f / c.lens; P.cam = {c.pos, r * k, u * k, f + u * (k * 2 * c.shiftY)}; P.w = w; P.h = h; P.pixAngle = 2 * k / w; }
  bool timing = false; std::map<std::string, std::pair<double, double>> spent;      // ltime=1: time and threads of every ray program, one launch after the other
  void launch(const char* n, int w, int h, int d = 1, bool wait = false) { if (!sbt.count(n)) { fprintf(stderr, "no raygen %s\n", n); exit(1); } 
    const bool lt = timing; clk::time_point l0; if (lt) { CU(cudaDeviceSynchronize()); l0 = clk::now(); }
    CU(cudaMemcpyAsync(dP, &P, sizeof P, cudaMemcpyHostToDevice, 0)); OX(optixLaunch(pipe, 0, (CUdeviceptr)dP, sizeof P, &sbt[n], w, h, d)); if (lt) { CU(cudaDeviceSynchronize()); auto& q = spent[n]; q.first += ms(l0, clk::now()); q.second += (double)w * h * d; }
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
  Args a(c, v); std::string dir = std::filesystem::canonical("/proc/self/exe").parent_path().string(); Lux L; auto t0 = clk::now();
  if (a.s("mode", "") == "warm") { L.tell = true; L.init(dir + "/device.optixir"); fclose(fopen((dir + "/warm").c_str(), "w")); printf("[lux] ray programs compiled in %.1f s\n", ms(t0, clk::now()) / 1e3); return 0; }      // compile the ray programs into OptiX's cache, without a scene and without the card's lock (build.sh)
  const char* q = getenv("LUXGATE"); const bool early = q && !access((dir + "/warm").c_str(), F_OK); auto lock = [&] { const int g = open(q, O_RDWR | O_CREAT, 0666); flock(g, LOCK_EX); };      // LUXGATE=file: several programs may load their scenes at the same time, but only one of them uses the card. Held until the program ends.
  // Whoever waits must not sit on the card's memory: a dozen waiting programs with 1 GB each once left no room for the one that had the lock, and everything stood still. So the wait comes before the first touch of the card, if the ray programs are compiled already (mode=warm)
  if (early) L.gate = lock; L.load(a.s("scene", "scene/lux.bin").c_str()); auto t1 = clk::now();
  L.init(dir + "/device.optixir"); auto t2 = clk::now(); if (q && !early) { lock(); t2 = clk::now(); }
  L.opt = a.m;
  L.upload(); printf("[lux] load %.0f ms, pipeline %.0f ms, upload+build %.0f ms\n", ms(t0, t1), ms(t1, t2), ms(t2, clk::now()));
  auto camOf = [](Args& q, Cam cm) { if (q.m.count("cam")) { std::stringstream ss(q.m["cam"]); char t; ss >> cm.pos.x >> t >> cm.pos.y >> t >> cm.pos.z >> t >> cm.target.x >> t >> cm.target.y >> t >> cm.target.z >> t >> cm.lens >> t >> cm.shiftY; } return cm; }; Cam cm = camOf(a, L.cam);
  int W = a.n("w", 1920), H = a.n("h", 1080); L.setCam(cm, W, H); if (a.s("mode", "") != "serve") return runMode(L, a, cm, W, H);
  pooling = true; const int W0 = W, H0 = H; Params P0 = L.P; for (std::string line; std::getline(std::cin, line);) {   // one run per line: "key=value key=value …"
    std::vector<std::string> w{"lux"}; std::stringstream ss(line); for (std::string q; ss >> q;) w.push_back(q); std::vector<char*> v2; for (auto& q : w) v2.push_back(q.data()); Args b(v2.size(), v2.data()); if (!b.m.count("mode")) b.m["mode"] = "fast"; L.P = P0; L.use(b.s("pipe", (dir + "/device.optixir").c_str())); if (b.m.count("water")) { L.move(b.m["water"]); P0 = L.P; } W = b.n("w", W0); H = b.n("h", H0); const Cam cb = camOf(b, cm); L.setCam(cb, W, H); for (int i = 0; i < (int)b.n("n", 1); i++) { L.P = P0; L.setCam(cb, W, H); L.timing = b.n("ltime", 0); L.spent.clear(); runMode(L, b, cb, W, H); CU(cudaDeviceSynchronize()); for (auto& q : L.spent) printf("  [launch] %-9s %8.1f ms %8.2fM threads\n", q.first.c_str(), q.second.first, q.second.second / 1e6); for (auto& f : cleanup) f(); cleanup.clear(); for (void* p : pool) cudaFree(p); pool.clear(); }      /* every repeat gives its memory back: three at 4K fill the card */
    printf("[done] %s\n", b.s("out", "").c_str()); fflush(stdout);
  }
  return 0;
}
