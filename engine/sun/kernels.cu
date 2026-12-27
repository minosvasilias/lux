// Small CUDA kernels between the ray passes: listing cells, averaging, building the haze textures, resolving.
#include "shared.h"
#include "hash.cuh"
#include <cuda_fp16.h>
#include <cstdio>
#define DEV __device__ __forceinline__
static DEV float3 f3(float a, float b, float c) { return make_float3(a, b, c); }
static DEV float3 operator+(float3 a, float3 b) { return f3(a.x + b.x, a.y + b.y, a.z + b.z); }
static DEV float3 operator*(float3 a, float b) { return f3(a.x * b, a.y * b, a.z * b); }
__global__ void kList(const uint64_t* K, uint32_t cap, uint32_t* list, uint32_t* n) { uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; if (i < cap && K[i]) list[atomicAdd(n, 1u)] = i; }
__global__ void kCoarse(const uint32_t* list, uint32_t n, CellE* val, CellE* acc, float keep) { uint32_t k = blockIdx.x * blockDim.x + threadIdx.x; if (k >= n) return; uint32_t i = list[k]; CellE a = acc[i]; if (a.n > 0) { float o = val[i].n * keep, s = 1 / (a.n + o); val[i].e = (a.e + val[i].e * o) * s; val[i].s = (a.s + val[i].s * o) * s; val[i].n = a.n + o; } acc[i].e = acc[i].s = f3(0, 0, 0); acc[i].n = 0; }
__global__ void kFine(const uint32_t* list, uint32_t n, CellV* val, const CellV* acc) { uint32_t k = blockIdx.x * blockDim.x + threadIdx.x; if (k >= n) return; uint32_t i = list[k]; CellV a = acc[i]; if (a.n <= 0) return; float s = 1 / a.n; a.vr = a.vr * s; a.vg = a.vg * s; a.vb = a.vb * s; a.inv *= s; val[i] = a; }
// Smooth the fine cells along their surface. Light on a surface changes over distances comparable to the distance of what lights it, so the reach is a share of the harmonic mean hit distance.
static DEV float dt(float3 a, float3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
static DEV float3 octD(uint32_t v) { float x = (v & 0xffff) * (2.f / 65535.f) - 1.f, y = (v >> 16) * (2.f / 65535.f) - 1.f, z = 1.f - fabsf(x) - fabsf(y), t = fmaxf(-z, 0.f); x += x >= 0 ? -t : t; y += y >= 0 ? -t : t; float l = 1 / sqrtf(x * x + y * y + z * z); return f3(x * l, y * l, z * l); }
__global__ void kSmooth(const uint32_t* list, uint32_t n, const uint64_t* K, uint32_t cap, const CellP* pos, const CellV* in, CellV* out, float cmin, int step, float reach, int split, float3 off) {      // off: where the grid of patches starts this round; without it no neighbour is ever found in a moved grid
  uint32_t k = blockIdx.x * blockDim.x + threadIdx.x; if (k >= n) return; uint32_t i = list[k]; const CellV c = in[i]; if (c.n <= 0) { out[i] = c; return; } u64 key = K[i]; int lv = (int)(key >> 57) & 31; unsigned side = ((unsigned)(key >> 62) & 1) | split << 1; float s = cmin * (1 << lv);
 
  float3 p = pos[(size_t)i * NPT].p, N = octD(pos[(size_t)i * NPT].n); float sg = copysignf(1.f, N.z), a = -1.f / (sg + N.z), b = N.x * N.y * a; float3 T = f3(1.f + sg * N.x * N.x * a, sg * b, -sg * N.x), B = f3(b, sg + N.y * N.y * a, -N.y); float r = reach / fmaxf(c.inv, 1e-3f), W = 1, I = c.inv; float3 R = c.vr, G = c.vg, Q = c.vb; int last[24], m = 0; float sun = c.sun;
  for (int y = -2; y <= 2; y++) for (int x = -2; x <= 2; x++) {
    if (!x && !y) continue; float h = s * step; const bool far = (x * x + y * y) * h * h > 4 * r * r; if (far && (abs(x) > 1 || abs(y) > 1 || step > 1)) continue; int j = find(K, cap, fineKey(p + T * (x * h) + B * (y * h) + off, N, lv, s, side)); if (j < 0 || j == (int)i) continue; bool dup = false; for (int q = 0; q < m; q++) dup |= last[q] == j; if (dup) continue; last[m++] = j;
    const CellV v = in[j]; if (v.n <= 0) continue; if (abs(x) <= 1 && abs(y) <= 1) sun = fmaxf(sun, v.sun); float3 e = pos[(size_t)j * NPT].p + p * -1.f, M = octD(pos[(size_t)j * NPT].n); float d2 = dt(e, e), rr = fminf(r, reach / fmaxf(v.inv, 1e-3f)), c1 = dt(N, M); if (far || c1 < .8f) continue; float w = v.n / fmaxf(c.n, 1.f) * expf(-2.f * d2 / (rr * rr) - (1 - c1) * 30.f - fabsf(dt(e, N)) / s); if (w < .01f) continue;
    W += w; I += w * v.inv; R = R + v.vr * w; G = G + v.vg * w; Q = Q + v.vb * w;
  }
  W = 1 / W; CellV o; o.vr = R * W; o.vg = G * W; o.vb = Q * W; o.inv = I * W; o.n = c.n; o.sun = step > 1 ? c.sun : sun; out[i] = o;
}
void smoothFine(const uint32_t* l, uint32_t n, const uint64_t* K, uint32_t cap, const CellP* p, const CellV* in, CellV* out, float cmin, int step, float reach, int split, float3 off) { if (n) kSmooth<<<(n + 255) / 256, 256>>>(l, n, K, cap, p, in, out, cmin, step, reach, split, off); }
// Haze lit by everything but sun and photons, blurred over neighbouring voxels unless they are far brighter or darker (a wall in between).
__global__ void kBlurAmb(int3 d, const float* in, float* out) {
  int3 p = {(int)(blockIdx.x * blockDim.x + threadIdx.x), (int)(blockIdx.y * blockDim.y + threadIdx.y), (int)(blockIdx.z * blockDim.z + threadIdx.z)}; if (p.x >= d.x || p.y >= d.y || p.z >= d.z) return; auto at = [&](int x, int y, int z) { return in + (((size_t)z * d.y + y) * d.x + x) * 4; };
  const float* c = at(p.x, p.y, p.z); float* o = out + (c - in); if (c[3] <= 0) { o[0] = o[1] = o[2] = o[3] = 0; return; } float3 s = f3(0, 0, 0); float W = 0, L = (c[0] + c[1] + c[2]) / c[3];
  for (int z = -1; z <= 1; z++) for (int y = -1; y <= 1; y++) for (int x = -1; x <= 1; x++) { int X = p.x + x, Y = p.y + y, Z = p.z + z; if (X < 0 || Y < 0 || Z < 0 || X >= d.x || Y >= d.y || Z >= d.z) continue; const float* q = at(X, Y, Z); if (q[3] <= 0) continue; float l = (q[0] + q[1] + q[2]) / q[3]; if (l > 4 * L || L > 4 * l) continue; float w = (float)((2 - abs(x)) * (2 - abs(y)) * (2 - abs(z))); W += w; s = s + f3(q[0], q[1], q[2]) * (w / q[3]); }
  W = W > 0 ? 1 / W : 0; o[0] = s.x * W; o[1] = s.y * W; o[2] = s.z * W; o[3] = 1;
}
static DEV unsigned short hb(float x) { __half h = __float2half_rn(x); return *(unsigned short*)&h; }   // the bits, not the value
static DEV void put(cudaSurfaceObject_t s, int3 p, float3 v) { surf3Dwrite(make_ushort4(hb(v.x), hb(v.y), hb(v.z), 0), s, p.x * 8, p.y, p.z); }
__global__ void kVolCoarse(cudaSurfaceObject_t s, int3 cd, int3 vd, int r, const float* sun, const float* cau, const float* amb) {
  int3 p = {(int)(blockIdx.x * blockDim.x + threadIdx.x), (int)(blockIdx.y * blockDim.y + threadIdx.y), (int)(blockIdx.z * blockDim.z + threadIdx.z)}; if (p.x >= cd.x || p.y >= cd.y || p.z >= cd.z) return; float3 a = f3(0, 0, 0);
  for (int z = 0; z < r; z++) for (int y = 0; y < r; y++) for (int x = 0; x < r; x++) { int X = min(p.x * r + x, vd.x - 1), Y = min(p.y * r + y, vd.y - 1), Z = min(p.z * r + z, vd.z - 1); size_t k = (((size_t)Z * vd.y + Y) * vd.x + X) * 3; a = a + f3(sun[k] + cau[k], sun[k + 1] + cau[k + 1], sun[k + 2] + cau[k + 2]); }
  a = a * (1.f / (r * r * r)); const float* q = amb + (((size_t)p.z * cd.y + p.y) * cd.x + p.x) * 4; if (q[3] > 0) a = a + f3(q[0], q[1], q[2]) * (1 / q[3]); put(s, p, a);
}
__global__ void kVolFull(cudaSurfaceObject_t s, int3 cd, int3 vd, int r, const float* sun, const float* cau, const float* amb) {
  int3 p = {(int)(blockIdx.x * blockDim.x + threadIdx.x), (int)(blockIdx.y * blockDim.y + threadIdx.y), (int)(blockIdx.z * blockDim.z + threadIdx.z)}; if (p.x >= vd.x || p.y >= vd.y || p.z >= vd.z) return;
  size_t k = (((size_t)p.z * vd.y + p.y) * vd.x + p.x) * 3; float3 a = f3(sun[k] + cau[k], sun[k + 1] + cau[k + 1], sun[k + 2] + cau[k + 2]); float x = (p.x + .5f) / r - .5f, y = (p.y + .5f) / r - .5f, z = (p.z + .5f) / r - .5f; int X = (int)floorf(x), Y = (int)floorf(y), Z = (int)floorf(z); x -= X; y -= Y; z -= Z; float3 b = f3(0, 0, 0); float w = 0;
  for (int i = 0; i < 8; i++) { int u = X + (i & 1), v = Y + (i >> 1 & 1), t = Z + (i >> 2); if (u < 0 || v < 0 || t < 0 || u >= cd.x || v >= cd.y || t >= cd.z) continue; const float* q = amb + (((size_t)t * cd.y + v) * cd.x + u) * 4; if (q[3] <= 0) continue; float g = (i & 1 ? x : 1 - x) * (i >> 1 & 1 ? y : 1 - y) * (i >> 2 ? z : 1 - z); w += g; b = b + f3(q[0], q[1], q[2]) * (g / q[3]); }
  if (w > 1e-4f) a = a + b * (1 / w); put(s, p, a);
}
__global__ void kResolve(int n, const float4* acc, const float4* alb, const float4* nrm, float4* oc, float4* oa, float4* on) {
  int i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= n) return; float4 a = acc[i]; float s = 1 / fmaxf(a.w, 1.f); oc[i] = make_float4(a.x * s, a.y * s, a.z * s, 1); if (!oa) return; a = alb[i]; oa[i] = make_float4(fminf(a.x * s, 1.f), fminf(a.y * s, 1.f), fminf(a.z * s, 1.f), 1); a = nrm[i]; float3 q = f3(a.x, a.y, a.z) * s; on[i] = make_float4(q.x, q.y, q.z, 0);
}
// Corrections that two halves of the patches agree on. a, b: the same layer measured twice, by different patches. Split into fine and coarse detail (a wavelet tree with holes), and of every detail only the share
// that both halves show in common is kept: product of the two over the square of their mean, as in a Wiener filter. A single stray sample is in one half only and vanishes; with more samples everything real comes through.
__global__ void kAgIn(int n, const float4* lay, const float4* acc, const float4* alb, float4* a, float4* b) { int i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= n) return; const float s = 1 / fmaxf(acc[i].w, 1.f); const float4 t = alb[i]; for (int h = 0; h < 2; h++) { const float4 v = lay[(size_t)h * n + i]; (h ? b : a)[i] = make_float4(2 * v.x * s / (t.x * s + .04f), 2 * v.y * s / (t.y * s + .04f), 2 * v.z * s / (t.z * s + .04f), 0); } }
static DEV float agW(const float4* alb, const float4* nrm, const float4* acc, int i, int j) { const float s = 1 / fmaxf(acc[i].w, 1.f), q = 1 / fmaxf(acc[j].w, 1.f); const float4 a = alb[i], b = alb[j], n = nrm[i], m = nrm[j]; const float da = fabsf(a.x * s - b.x * q) + fabsf(a.y * s - b.y * q) + fabsf(a.z * s - b.z * q), x = n.x * s - m.x * q, y = n.y * s - m.y * q, z = n.z * s - m.z * q; return expf(-4 * da - 12 * (x * x + y * y + z * z)); }
__global__ void kAgBlur(int w, int h, int step, const float4* alb, const float4* nrm, const float4* acc, const float4* a, const float4* b, float4* oa, float4* ob) {
  const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y; if (x >= w || y >= h) return; const int i = y * w + x; const float K[3] = {.375f, .25f, .0625f}; float4 A = make_float4(0, 0, 0, 0), B = A; float W = 0;
  for (int v = -2; v <= 2; v++) for (int u = -2; u <= 2; u++) { const int X = x + u * step, Y = y + v * step; if (X < 0 || Y < 0 || X >= w || Y >= h) continue; const int j = Y * w + X; const float k = K[abs(u)] * K[abs(v)] * (j == i ? 1.f : agW(alb, nrm, acc, i, j)); const float4 p = a[j], q = b[j]; A.x += k * p.x; A.y += k * p.y; A.z += k * p.z; B.x += k * q.x; B.y += k * q.y; B.z += k * q.z; W += k; }
  W = 1 / W; oa[i] = make_float4(A.x * W, A.y * W, A.z * W, 0); ob[i] = make_float4(B.x * W, B.y * W, B.z * W, 0);
}
__global__ void kAgKeep(int w, int h, int step, float need, const float4* a, const float4* b, const float4* la, const float4* lb, float4* out) {      // la, lb: the next coarser level, or nothing for the last
  const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y; if (x >= w || y >= h) return; const int i = y * w + x; float S = 0, T = 1e-20f;
  for (int v = -2; v <= 2; v++) for (int u = -2; u <= 2; u++) { const int X = x + u * step, Y = y + v * step; if (X < 0 || Y < 0 || X >= w || Y >= h) continue; const int j = Y * w + X; float4 p = a[j], q = b[j]; if (la) { const float4 c = la[j], d = lb[j]; p.x -= c.x; p.y -= c.y; p.z -= c.z; q.x -= d.x; q.y -= d.y; q.z -= d.z; }
    const float k = 1.f / (1 + u * u + v * v); S += k * (.3f * p.x * q.x + .6f * p.y * q.y + .1f * p.z * q.z); T += k * .25f * (.3f * (p.x + q.x) * (p.x + q.x) + .6f * (p.y + q.y) * (p.y + q.y) + .1f * (p.z + q.z) * (p.z + q.z)); }
  const float g = fminf(fmaxf((S / T - need) / (1 - need), 0.f), 1.f); float4 p = a[i], q = b[i]; if (la) { const float4 c = la[i], d = lb[i]; p.x -= c.x; p.y -= c.y; p.z -= c.z; q.x -= d.x; q.y -= d.y; q.z -= d.z; } float4 o = out[i]; out[i] = make_float4(o.x + g * .5f * (p.x + q.x), o.y + g * .5f * (p.y + q.y), o.z + g * .5f * (p.z + q.z), 0);
}
__global__ void kAgOut(int n, const float4* d, const float4* alb, float4* acc) { int i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= n) return; float4 a = acc[i]; const float w = fmaxf(a.w, 1.f), s = 1 / w; const float4 t = alb[i], v = d[i]; acc[i] = make_float4(fmaxf(a.x + v.x * (t.x * s + .04f) * w, 0.f), fmaxf(a.y + v.y * (t.y * s + .04f) * w, 0.f), fmaxf(a.z + v.z * (t.z * s + .04f) * w, 0.f), a.w); }
// The same for corrections to the denoised picture: no pixel may leave the range between what the denoiser and each of the two halves say about it. Where the fine detail of a glint is kept and its coarse
// detail is not, the pixels beside it would get less than nothing, and stood there as black dots.
__global__ void kAgBound(int n, const float4* d, const float4* alb, const float4* lay, const float4* in, float4* out) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= n) return; const float w = fmaxf(in[i].w, 1.f); const float *c = &in[i].x, *t = &alb[i].x, *e = &d[i].x, *p = &lay[i].x, *q = &lay[(size_t)n + i].x; float r[3];
  for (int k = 0; k < 3; k++) { const float a = 2 * p[k], b = 2 * q[k]; r[k] = fmaxf(c[k] + fminf(fmaxf(e[k] * (t[k] + .04f * w), fminf(fminf(a, b), 0.f)), fmaxf(fmaxf(a, b), 0.f)), 0.f); } out[i] = make_float4(r[0], r[1], r[2], in[i].w);
}
// A pixel that outshines its surroundings (their geometric mean, which a few bright ones hardly move) by more than "peak" says nothing about its neighbours: the sum over the window would be the sum of this one pixel, everything
// around it would count as agreed, and its light, spread over 70 pixels, would lift their raw noise. (A prism in the church did this at ten thousand times its surroundings; real glints on the table stay below a few hundred.) So what it has above that is judged on the spot: a, b go on without it, own gets the harmonic mean of both halves.
__global__ void kAgPeak(int w, int h, float peak, const float4* a, const float4* b, float4* oa, float4* ob, float4* own) {
  const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y; if (x >= w || y >= h) return; const int i = y * w + x; auto lum = [](const float4& p) { return .3f * fabsf(p.x) + .6f * fabsf(p.y) + .1f * fabsf(p.z); }; float s = 0; int n = 0;
  for (int v = -3; v <= 3; v++) for (int u = -3; u <= 3; u++) { const int X = x + u, Y = y + v; if ((!u && !v) || X < 0 || Y < 0 || X >= w || Y >= h) continue; const int j = Y * w + X; s += logf(.02f + .5f * (lum(a[j]) + lum(b[j]))); n++; }
  const float most = peak * expf(s / n); const float4 p = a[i], q = b[i]; const float f = fminf(1.f, most / fmaxf(lum(p), 1e-9f)), g = fminf(1.f, most / fmaxf(lum(q), 1e-9f)); oa[i] = make_float4(p.x * f, p.y * f, p.z * f, 0); ob[i] = make_float4(q.x * g, q.y * g, q.z * g, 0);
  auto both = [&](float c, float d) { c *= 1 - f; d *= 1 - g; return c * d > 0 ? 2 * c * d / (c + d) : 0.f; }; own[i] = make_float4(both(p.x, q.x), both(p.y, q.y), both(p.z, q.z), 0);
}
void agree(int w, int h, const float4* lay, float4* acc, const float4* alb, const float4* nrm, int levels, float need, float4* t, float4* bounded, float peak) {      // t: room for five pictures
  const int n = w * h; float4 *a = t, *b = t + n, *c = t + 2 * (size_t)n, *d = t + 3 * (size_t)n, *o = t + 4 * (size_t)n; const dim3 g((w + 15) / 16, (h + 15) / 16), k(16, 16); cudaMemsetAsync(o, 0, (size_t)n * 16, 0); kAgIn<<<(n + 255) / 256, 256>>>(n, lay, acc, alb, a, b); if (peak > 0) { kAgPeak<<<g, k>>>(w, h, peak, a, b, c, d, o); std::swap(a, c); std::swap(b, d); }
  for (int l = 0; l < levels; l++) { kAgBlur<<<g, k>>>(w, h, 1 << l, alb, nrm, acc, a, b, c, d); kAgKeep<<<g, k>>>(w, h, 1 << l, need, a, b, c, d, o); std::swap(a, c); std::swap(b, d); } kAgKeep<<<g, k>>>(w, h, 1 << levels, need, a, b, nullptr, nullptr, o); if (bounded) kAgBound<<<(n + 255) / 256, 256>>>(n, o, alb, lay, acc, bounded); else kAgOut<<<(n + 255) / 256, 256>>>(n, o, alb, acc);
}
// Two halves of the samples: their sum, and what each of them (plain mean, with its inherited rays) has more than the denoised picture. agree() then keeps what both have in common, so the denoiser's own errors
// (glints it takes for noise, soft edges) go away as the samples grow, instead of staying for good.
// The mean of both halves, whatever their numbers of samples: where a half looks more often is decided by the noise of the other one, so each half alone is right on average, and so is their plain mean. Weighted by the numbers
// of samples it would be too dark: a pixel that happened to catch a glint gets more samples, and these thin out the glint.
__global__ void kHalves(int n, const float4* a, const float4* b, float4* dlay, float4* o) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= n) return; const float4 p = a[i], q = b[i]; const float w = p.w + q.w, s = p.w > 0 ? (q.w > 0 ? .5f : 1.f) * w / p.w : 0.f, t = q.w > 0 ? (p.w > 0 ? .5f : 1.f) * w / q.w : 0.f; o[i] = make_float4(p.x * s + q.x * t, p.y * s + q.y * t, p.z * s + q.z * t, w);
  if (dlay) for (int h = 0; h < 2; h++) { float4& d = dlay[(size_t)h * n + i]; const float k = h ? t : s; d.x *= k; d.y *= k; d.z *= k; }
}
void joinHalves(int n, const float4* a, const float4* b, float4* dlay, float4* o) { kHalves<<<(n + 255) / 256, 256>>>(n, a, b, dlay, o); }
__global__ void kLeft(int n, const float4* a0, const float4* a1, const float4* f0, const float4* f1, const float4* dlay, const float4* den, float4* lay, float4* out) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= n) return; const float w = fmaxf(a0[i].w + a1[i].w, 1.f); const float4 d = den[i]; out[i] = make_float4(d.x * w, d.y * w, d.z * w, w);
  for (int h = 0; h < 2; h++) { const float4 a = (h ? a1 : a0)[i], f = (h ? f1 : f0)[i], q = dlay ? dlay[(size_t)h * n + i] : make_float4(0, 0, 0, 0); const float s = .5f * w / fmaxf(a.w, 1.f); lay[(size_t)h * n + i] = a.w > 0 ? make_float4((a.x + f.x) * s + q.x - .5f * w * d.x, (a.y + f.y) * s + q.y - .5f * w * d.y, (a.z + f.z) * s + q.z - .5f * w * d.z, 0) : make_float4(0, 0, 0, 0); }
}
void leftOver(int n, float4* const* acc, float4* const* fix, const float4* dlay, const float4* den, float4* lay, float4* out) { kLeft<<<(n + 255) / 256, 256>>>(n, acc[0], acc[1], fix[0], fix[1], dlay, den, lay, out); }
uint32_t listCells(const uint64_t* K, uint32_t cap, uint32_t* list, uint32_t* cnt) { cudaMemsetAsync(cnt, 0, 4); kList<<<(cap + 255) / 256, 256>>>(K, cap, list, cnt); uint32_t n = 0; cudaMemcpy(&n, cnt, 4, cudaMemcpyDeviceToHost); return n; }
void commitCoarse(const uint32_t* l, uint32_t n, CellE* v, CellE* a, float keep) { if (n) kCoarse<<<(n + 255) / 256, 256>>>(l, n, v, a, keep); }
void commitFine(const uint32_t* l, uint32_t n, CellV* v, const CellV* a) { if (n) kFine<<<(n + 255) / 256, 256>>>(l, n, v, a); }
static dim3 g3(int3 d) { return dim3((d.x + 7) / 8, (d.y + 7) / 8, (d.z + 3) / 4); }
void blurAmb(int3 d, const float* in, float* out) { kBlurAmb<<<g3(d), dim3(8, 8, 4)>>>(d, in, out); }
void volCoarse(cudaSurfaceObject_t s, int3 cd, int3 vd, int r, const float* a, const float* b, const float* c) { kVolCoarse<<<g3(cd), dim3(8, 8, 4)>>>(s, cd, vd, r, a, b, c); }
void volFull(cudaSurfaceObject_t s, int3 cd, int3 vd, int r, const float* a, const float* b, const float* c) { kVolFull<<<g3(vd), dim3(8, 8, 4)>>>(s, cd, vd, r, a, b, c); }
// Nested haze boxes: spread every cell a little over its neighbours of the same box and write the mean to the texture.
// One lucky ray makes a soft bright blob in the night sky: a cell counts at most twice as much as the brightest one around it. What that cuts off is light all the same, and a real lamp alone in the night is cut as well:
// left out, it made the haze 7 % too dark. So it is spread over the cells around, in blocks of 8 x 8 x 4 (ex): nobody sees it there, and nothing is lost.
#define HZB(n, x, y, z) ((((z) / 4) * ((n) / 8) + (y) / 8) * ((n) / 8) + (x) / 8)
__global__ void kHazeCut(int n, int nz, int nl, const float4* in, float4* out, float4* ex) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x; if (c >= n * n * nz * nl) return; const int x = c % n, y = c / n % n, z = c / (n * n), l = z / nz; const float4 v = in[c]; out[c] = v; if (!(v.w > 0)) return; float m = 0;
  for (int k = -1; k <= 1; k++) for (int j = -1; j <= 1; j++) for (int i = -1; i <= 1; i++) { const int X = x + i, Y = y + j, Z = z + k; if (!(i | j | k) || X < 0 || Y < 0 || X >= n || Y >= n || Z < l * nz || Z >= (l + 1) * nz) continue; const float4 q = in[((size_t)Z * n + Y) * n + X]; if (q.w > 0) m = fmaxf(m, (q.x + q.y + q.z) / q.w); }
  float4& b = ex[HZB(n, x, y, z)]; atomicAdd(&b.w, v.w); const float s = v.x + v.y + v.z; if (!(m > 0) || s <= 2 * m * v.w) return;
  const float u = 2 * m * v.w / s; out[c] = make_float4(v.x * u, v.y * u, v.z * u, v.w); atomicAdd(&b.x, v.x * (1 - u)); atomicAdd(&b.y, v.y * (1 - u)); atomicAdd(&b.z, v.z * (1 - u));
}
__global__ void kHaze(cudaSurfaceObject_t s, int n, int nz, int nl, const float4* in, const float4* ex) {
  const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y, z = blockIdx.z * blockDim.z + threadIdx.z; if (x >= n || y >= n || z >= nz * nl) return; const int l = z / nz; float4 a = make_float4(0, 0, 0, 0), b = a;
  for (int k = -1; k <= 1; k++) for (int j = -1; j <= 1; j++) for (int i = -1; i <= 1; i++) { const int X = x + i, Y = y + j, Z = z + k; if (X < 0 || Y < 0 || X >= n || Y >= n || Z < l * nz || Z >= (l + 1) * nz) continue; const float4 v = in[((size_t)Z * n + Y) * n + X]; const float w = (float)((2 - abs(i)) * (2 - abs(j)) * (2 - abs(k))); a.x += v.x * w; a.y += v.y * w; a.z += v.z * w; a.w += v.w * w; }
  const float fx = (x + .5f) / 8 - .5f, fy = (y + .5f) / 8 - .5f, fz = (z - l * nz + .5f) / 4 - .5f; const int x0 = (int)floorf(fx), y0 = (int)floorf(fy), z0 = (int)floorf(fz);      // between the middles of the blocks
  for (int k = 0; k < 2; k++) for (int j = 0; j < 2; j++) for (int i = 0; i < 2; i++) { const int X = x0 + i, Y = y0 + j, Z = z0 + k; if (X < 0 || Y < 0 || Z < 0 || X >= n / 8 || Y >= n / 8 || Z >= nz / 4) continue; const float4 v = ex[((size_t)(l * nz / 4 + Z) * (n / 8) + Y) * (n / 8) + X]; const float w = (1 - fabsf(fx - X)) * (1 - fabsf(fy - Y)) * (1 - fabsf(fz - Z)); b.x += v.x * w; b.y += v.y * w; b.z += v.z * w; b.w += v.w * w; }
  const float q = a.w > 0 ? 1 / a.w : 0, p = a.w > 0 && b.w > 0 ? 1 / b.w : 0; put(s, {x, y, z}, f3(a.x * q + b.x * p, a.y * q + b.y * p, a.z * q + b.z * p));
}
void hazeFill(cudaSurfaceObject_t s, int n, int nz, int nl, const float4* in, float4* cut, float4* ex) {      // cut: as large as in; ex: one for every 8 x 8 x 4 cells
  const int m = n * n * nz * nl; cudaMemsetAsync(ex, 0, sizeof(float4) * (m / 256)); kHazeCut<<<(m + 255) / 256, 256>>>(n, nz, nl, in, cut, ex); kHaze<<<g3({n, n, nz * nl}), dim3(8, 8, 4)>>>(s, n, nz, nl, cut, ex);
}
void resolve(int n, const float4* a, const float4* b, const float4* c, float4* x, float4* y, float4* z) { kResolve<<<(n + 255) / 256, 256>>>(n, a, b, c, x, y, z); }

// Where each pixel's surface was in the previous frame, for the temporal denoiser: pixel movement from previous to current.
static DEV float2 proj(const CamBasis& c, float3 p, int w, int h) { float3 v = p + c.o * -1.f, g = f3(c.u.y * c.r.z - c.u.z * c.r.y, c.u.z * c.r.x - c.u.x * c.r.z, c.u.x * c.r.y - c.u.y * c.r.x); float l = 1 / sqrtf(dt(g, g)); g = g * l; float s = dt(v, g); s = fabsf(s) > 1e-6f ? 1 / s : 0; float3 q = v * s + c.f * -1.f; return make_float2((dt(q, c.r) / dt(c.r, c.r) + 1) * .5f * w, (dt(q, c.u) / dt(c.u, c.u) + (float)h / w) * .5f * w); }
__global__ void kFlow(int w, int h, const float4* pos, CamBasis cur, CamBasis prev, float2* out) { int i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= w * h) return; float3 p = f3(pos[i].x, pos[i].y, pos[i].z); float2 a = proj(cur, p, w, h), b = proj(prev, p, w, h); out[i] = make_float2(a.x - b.x, a.y - b.y); }
void flowField(int w, int h, const float4* pos, CamBasis cur, CamBasis prev, float2* out) { kFlow<<<(w * h + 255) / 256, 256>>>(w, h, pos, cur, prev, out); }
// The display transform of kit/tone.py, top row first, 8 bit.
__global__ void kTone(int w, int h, const float4* in, float3 ev, unsigned char* out) {
  int i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= w * h) return; int x = i % w, y = i / w; float4 c = in[(size_t)(h - 1 - y) * w + x]; float r = fmaxf(c.x, 0.f) * ev.x, g = fmaxf(c.y, 0.f) * ev.y, b = fmaxf(c.z, 0.f) * ev.z;
  float v[3] = {.842479062253094f * r + .0784335999999992f * g + .0792237451477643f * b, .0423282422610123f * r + .878468636469772f * g + .0791661274605434f * b, .0423756549057051f * r + .0784336f * g + .879142973793104f * b};
  for (float& q : v) { q = log2f(fmaxf(q, 1e-10f)); q = fminf(fmaxf((q + 12.47393f) / (4.026069f + 12.47393f), 0.f), 1.f); float q2 = q * q, q4 = q2 * q2; q = 15.5f * q4 * q2 - 40.14f * q4 * q + 31.96f * q4 - 6.868f * q2 * q + .4298f * q2 + .1191f * q - .00232f; q = powf(fmaxf(q, 0.f), 1.22f); }
  float l = .2126f * v[0] + .7152f * v[1] + .0722f * v[2]; for (float& q : v) q = l + (q - l) * 1.15f;
  float o[3] = {1.19687900512017f * v[0] - .0980208811401368f * v[1] - .0990297440797205f * v[2], -.0528968517574562f * v[0] + 1.15190312990417f * v[1] - .0989611768448433f * v[2], -.0529716355144438f * v[0] - .0980434501171241f * v[1] + 1.15107367264116f * v[2]};
  for (int k = 0; k < 3; k++) out[i * 3 + k] = (unsigned char)(fminf(fmaxf(o[k], 0.f), 1.f) * 255 + .5f);
}
void tone(int w, int h, const float4* in, float3 ev, unsigned char* out) { kTone<<<(w * h + 255) / 256, 256>>>(w, h, in, ev, out); }
// Cells that have no light yet: the only ones a moving camera has to work on.
__global__ void kListNew(const uint64_t* K, const CellV* val, uint32_t cap, uint32_t* list, uint32_t* n) { uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; if (i < cap && K[i] && val[i].n <= 0) list[atomicAdd(n, 1u)] = i; }
__global__ void kListNewE(const uint64_t* K, const CellE* val, uint32_t cap, uint32_t* list, uint32_t* n) { uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; if (i < cap && K[i] && val[i].n <= 0) list[atomicAdd(n, 1u)] = i; }
uint32_t listNew(const uint64_t* K, const CellV* v, uint32_t cap, uint32_t* list, uint32_t* cnt) { cudaMemsetAsync(cnt, 0, 4); kListNew<<<(cap + 255) / 256, 256>>>(K, v, cap, list, cnt); uint32_t n = 0; cudaMemcpy(&n, cnt, 4, cudaMemcpyDeviceToHost); return n; }
uint32_t listNewE(const uint64_t* K, const CellE* v, uint32_t cap, uint32_t* list, uint32_t* cnt) { cudaMemsetAsync(cnt, 0, 4); kListNewE<<<(cap + 255) / 256, 256>>>(K, v, cap, list, cnt); uint32_t n = 0; cudaMemcpy(&n, cnt, 4, cudaMemcpyDeviceToHost); return n; }

// Where to put extra samples: relative variance of the pixel mean after the first pass, blurred over 3x3, turned into repeats of a pixel index.
__global__ void kNoise(int w, int h, const float4* acc, const float4* nrm, float* out) {
  int i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= w * h) return; int x = i % w, y = i / w; float s = 0;
  for (int b = -1; b <= 1; b++) for (int a = -1; a <= 1; a++) { int X = min(max(x + a, 0), w - 1), Y = min(max(y + b, 0), h - 1); float4 c = acc[Y * w + X]; float n = fmaxf(c.w, 1.f), l = (.2126f * c.x + .7152f * c.y + .0722f * c.z) / n, v = fmaxf(nrm[Y * w + X].w / n - l * l, 0.f); l = fminf(l, 20.f); s += fminf(v, 400.f) / ((l + .1f) * (l + .1f)) * (2 - abs(a)) * (2 - abs(b)); }
  out[i] = sqrtf(s / 16);
}
__global__ void kRepeat(int n, const float* e, float scale, int most, uint32_t seed, uint32_t* list, uint32_t cap, uint32_t* cnt) {
  uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= (uint32_t)n) return; uint32_t q = i * 747796405u + seed; q = ((q >> ((q >> 28) + 4)) ^ q) * 277803737u; q ^= q >> 22; int k = min((int)(e[i] * scale + (q >> 8) / 16777216.f), most); if (k <= 0) return; uint32_t at = atomicAdd(cnt, (uint32_t)k); for (int j = 0; j < k; j++) if (at + j < cap) list[at + j] = i;
}
__global__ void kSum(int n, const float* e, double* out) { int i = blockIdx.x * blockDim.x + threadIdx.x; double s = 0; for (int k = i; k < n; k += gridDim.x * blockDim.x) s += e[k]; atomicAdd(out, s); }
uint32_t planExtra(int w, int h, const float4* acc, const float4* nrm, float* e, double* sum, uint32_t budget, int most, uint32_t seed, uint32_t* list, uint32_t cap, uint32_t* cnt) {
  int n = w * h; kNoise<<<(n + 255) / 256, 256>>>(w, h, acc, nrm, e); cudaMemsetAsync(sum, 0, 8); kSum<<<64, 256>>>(n, e, sum); double s; cudaMemcpy(&s, sum, 8, cudaMemcpyDeviceToHost); if (s <= 0) return 0; cudaMemsetAsync(cnt, 0, 4);
  kRepeat<<<(n + 255) / 256, 256>>>(n, e, (float)(budget / s), most, seed, list, cap, cnt); uint32_t m; cudaMemcpy(&m, cnt, 4, cudaMemcpyDeviceToHost); return min(m, cap);
}

uint32_t planList(int n, const float* e, float scale, uint32_t seed, uint32_t* list, uint32_t cap, uint32_t* cnt) { cudaMemsetAsync(cnt, 0, 4); kRepeat<<<(n + 255) / 256, 256>>>(n, e, scale, 1000, seed, list, cap, cnt); uint32_t m; cudaMemcpy(&m, cnt, 4, cudaMemcpyDeviceToHost); return min(m, cap); }
__global__ void kGuide(const uint64_t* K, const float* acc, float* cdf, int gexp) {
  uint32_t i = blockIdx.x; if (threadIdx.x) return; float* o = cdf + (size_t)i * GB; const float* a = acc + (size_t)i * GB; o[GB - 1] = 0; if (!K[i]) return; float s = 0; for (int b = 0; b < GB; b++) s += gexp ? sqrtf(a[b]) : a[b]; if (s <= 0) return; float k = 1 / s, t = 0; for (int b = 0; b < GB; b++) { t += (gexp ? sqrtf(a[b]) : a[b]) * k; o[b] = t; } o[GB - 1] = 1;
}
void guideCdf(const uint64_t* K, uint32_t cap, const float* acc, float* cdf, int gexp) { kGuide<<<cap, 1>>>(K, acc, cdf, gexp); }

// Share gather rays between the fine cells: sixteen at a time, in proportion to the square root of how much of the picture a cell lights.
// A cell that already has rays asks for less, and may get none this time; one without light always gets some. The chunk number continues where the cell stopped.
__global__ void kCellWeight(const uint32_t* cells, uint32_t n, const float* wt, const CellV* acc, float* e) { uint32_t k = blockIdx.x * blockDim.x + threadIdx.x; if (k < n) e[k] = sqrtf(fmaxf(wt[cells[k]], 1e-4f)) / (1 + acc[cells[k]].n * (1 / 32.f)); }
__global__ void kShare(const uint32_t* cells, uint32_t n, const float* e, const CellV* acc, float scale, int most, uint32_t seed, uint32_t* list, uint32_t cap, uint32_t* cnt, int unit) {
  uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= n) return; uint32_t q = i * 747796405u + seed; q = ((q >> ((q >> 28) + 4)) ^ q) * 277803737u; q ^= q >> 22; const uint32_t c = cells[i], b = (uint32_t)(acc[c].n / unit); int k = max(b ? 0 : 1, min((int)(e[i] * scale + (q >> 8) / 16777216.f), most)); if (!k) return; uint32_t at = atomicAdd(cnt, (uint32_t)k); for (int j = 0; j < k; j++) if (at + j < cap) list[at + j] = c | (((b + j) & 255) << 24);
}
uint32_t shareRays(const uint32_t* cells, uint32_t n, const float* wt, const CellV* acc, float* e, double* sum, uint32_t budget, uint32_t* list, uint32_t cap, uint32_t* cnt, uint32_t seed, int unit) {
  if (!n) return 0; kCellWeight<<<(n + 255) / 256, 256>>>(cells, n, wt, acc, e); cudaMemsetAsync(sum, 0, 8); kSum<<<64, 256>>>(n, e, sum); double s; cudaMemcpy(&s, sum, 8, cudaMemcpyDeviceToHost); cudaMemsetAsync(cnt, 0, 4); kShare<<<(n + 255) / 256, 256>>>(cells, n, e, acc, (float)(budget / s), 64, seed, list, cap, cnt, unit); uint32_t m; cudaMemcpy(&m, cnt, 4, cudaMemcpyDeviceToHost); return min(m, cap);
}
__global__ void kListWide(const uint64_t* K, const float* val, uint32_t cap, uint32_t from, uint32_t* list, uint32_t* n) { uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; if (i < cap && K[i] && ((K[i] >> 57) & 15) >= from && (!val || val[(size_t)i * 8 + 7] <= 0)) list[atomicAdd(n, 1u)] = i; }
uint32_t listWide(const uint64_t* K, const float* val, uint32_t cap, uint32_t from, uint32_t* list, uint32_t* cnt) { cudaMemsetAsync(cnt, 0, 4); kListWide<<<(cap + 255) / 256, 256>>>(K, val, cap, from, list, cnt); uint32_t n = 0; cudaMemcpy(&n, cnt, 4, cudaMemcpyDeviceToHost); return n; }
__global__ void kListSeen(const uint64_t* K, const float* wt, const CellV* acc, float most, uint32_t cap, uint32_t* list, uint32_t* n) { uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; if (i < cap && K[i] && wt[i] > 0 && acc[i].n < most) list[atomicAdd(n, 1u)] = i; }
uint32_t listSeen(const uint64_t* K, const float* wt, const CellV* acc, float most, uint32_t cap, uint32_t* list, uint32_t* cnt) { cudaMemsetAsync(cnt, 0, 4); kListSeen<<<(cap + 255) / 256, 256>>>(K, wt, acc, most, cap, list, cnt); uint32_t n = 0; cudaMemcpy(&n, cnt, 4, cudaMemcpyDeviceToHost); return n; }

__global__ void kProbe(cudaTextureObject_t t, float4* o) { float4 v = tex3D<float4>(t, .5f, .5f, .3f), w = tex3D<float4>(t, .3f, .4f, .2f); o[0] = v; o[1] = w; }
void probe(cudaTextureObject_t t, const char* n) { cudaError_t e = cudaGetLastError(); float4* d; cudaMalloc((void**)&d, 32); kProbe<<<1, 1>>>(t, d); cudaError_t e2 = cudaGetLastError(); float4 h[2]; cudaMemcpy(h, d, 32, cudaMemcpyDeviceToHost); printf("  probe %s: %s / %s  %g %g %g | %g %g %g\n", n, cudaGetErrorString(e), cudaGetErrorString(e2), h[0].x, h[0].y, h[0].z, h[1].x, h[1].y, h[1].z); }
// Light cut from single gather rays, pooled over about a metre of wall facing the same way and handed back evenly: the total stays right and nothing sparkles.
template <class F> static DEV void corners(float3 p, float3 lo, float cell, int3 d, F f) {
  float x = fmaxf((p.x - lo.x) / cell - .5f, 0.f), y = fmaxf((p.y - lo.y) / cell - .5f, 0.f), z = fmaxf((p.z - lo.z) / cell - .5f, 0.f); int a = (int)x, b = (int)y, c = (int)z; x -= a; y -= b; z -= c;
  for (int i = 0; i < 8; i++) { int u = a + (i & 1), v = b + (i >> 1 & 1), w = c + (i >> 2); if (u >= d.x || v >= d.y || w >= d.z) continue; float k = (i & 1 ? x : 1 - x) * (i & 2 ? y : 1 - y) * (i & 4 ? z : 1 - z); if (k > 0) f((((size_t)w * d.y + v) * d.x + u) * 12, k); }
}
__global__ void kExSplat(const uint64_t* K, const uint32_t* list, uint32_t n, const CellP* pos, const CellV* acc, const float3* ex, float4* g, float3 lo, float cell, int3 d) {
  uint32_t k = blockIdx.x * blockDim.x + threadIdx.x; if (k >= n) return; uint32_t i = list[k]; float m = acc[i].n; if (m <= 0) return; float3 e = ex[i]; int ax = domAxis(octD(pos[(size_t)i * NPT].n)) + 6 * (int)(K[i] >> 62 & 1);      /* indoors and outdoors apart */
  corners(pos[(size_t)i * NPT].p, lo, cell, d, [&](size_t c, float w) { float* q = (float*)(g + c + ax); if (e.x + e.y + e.z > 0) { atomicAdd(q, e.x * w); atomicAdd(q + 1, e.y * w); atomicAdd(q + 2, e.z * w); } atomicAdd(q + 3, m * w); });
}
__global__ void kExRead(const uint64_t* K, const uint32_t* list, uint32_t n, const CellP* pos, CellV* val, const float4* g, float3 lo, float cell, int3 d) {
  uint32_t k = blockIdx.x * blockDim.x + threadIdx.x; if (k >= n) return; uint32_t i = list[k]; if (val[i].n <= 0) return; float3 N = octD(pos[(size_t)i * NPT].n); int ax = domAxis(N) + 6 * (int)(K[i] >> 62 & 1); float4 s = {};
  corners(pos[(size_t)i * NPT].p, lo, cell, d, [&](size_t c, float w) { float4 q = g[c + ax]; s.x += q.x * w; s.y += q.y * w; s.z += q.z * w; s.w += q.w * w; }); if (s.w <= 0) return; float r = 1 / s.w; val[i].vr = val[i].vr + N * (s.x * r); val[i].vg = val[i].vg + N * (s.y * r); val[i].vb = val[i].vb + N * (s.z * r);
}
void spreadExcess(const uint64_t* K, const uint32_t* l, uint32_t n, const CellP* pos, CellV* val, const CellV* acc, const float3* ex, float4* g, float3 lo, float cell, int3 d) {
  if (!n) return; cudaMemsetAsync(g, 0, (size_t)d.x * d.y * d.z * 12 * sizeof(float4)); kExSplat<<<(n + 255) / 256, 256>>>(K, l, n, pos, acc, ex, g, lo, cell, d); kExRead<<<(n + 255) / 256, 256>>>(K, l, n, pos, val, g, lo, cell, d);
}
// The glare of kit/tone.py (6% of the light in four soft kernels), from a pyramid of halved pictures: each kernel is a small blur at the size where it is a few pixels wide. Black around the picture: with the border repeated outwards, a lamp on the edge glowed 5 times too strongly, one in a corner over 100 times.
__global__ void kHalf(int w, int h, const float4* in, float4* out) { int i = blockIdx.x * blockDim.x + threadIdx.x, W = w / 2, H = h / 2; if (i >= W * H) return; int x = i % W * 2, y = i / W * 2; const float4 a = in[y * w + x], b = in[y * w + x + 1], c = in[(y + 1) * w + x], d = in[(y + 1) * w + x + 1]; out[i] = make_float4((a.x + b.x + c.x + d.x) * .25f, (a.y + b.y + c.y + d.y) * .25f, (a.z + b.z + c.z + d.z) * .25f, 1); }
__global__ void kSoft(int w, int h, const float4* in, float4* out, int dx, int dy, float s) {
  int i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= w * h) return; int x = i % w, y = i / w, R = min((int)ceilf(3 * s), 14); float4 a = {}; for (int k = -R; k <= R; k++) { const int u = x + k * dx, v = y + k * dy; const float g = expf(-.5f * k * k / (s * s)); a.w += g; if (u < 0 || v < 0 || u >= w || v >= h) continue; const float4 c = in[v * w + u]; a.x += c.x * g; a.y += c.y * g; a.z += c.z * g; } out[i] = make_float4(a.x / a.w, a.y / a.w, a.z / a.w, 1);
}
static DEV float4 bil(const float4* t, int w, int h, float x, float y) { x = fminf(fmaxf(x, 0.f), w - 1.001f); y = fminf(fmaxf(y, 0.f), h - 1.001f); int a = (int)x, b = (int)y; x -= a; y -= b; const float4 *p = t + b * w + a, *q = p + w; float4 o; o.x = (p[0].x * (1 - x) + p[1].x * x) * (1 - y) + (q[0].x * (1 - x) + q[1].x * x) * y; o.y = (p[0].y * (1 - x) + p[1].y * x) * (1 - y) + (q[0].y * (1 - x) + q[1].y * x) * y; o.z = (p[0].z * (1 - x) + p[1].z * x) * (1 - y) + (q[0].z * (1 - x) + q[1].z * x) * y; o.w = 0; return o; }
struct GlareSet { const float4* t[4]; int w[4], h[4]; };
__global__ void kGlare(int w, int h, const float4* in, float4* out, GlareSet G, float k) {
  int i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= w * h) return; const float a[4] = {.45f, .30f, .17f, .08f}; float x = i % w + .5f, y = i / w + .5f; float3 s = f3(0, 0, 0); for (int j = 0; j < 4; j++) { float4 c = bil(G.t[j], G.w[j], G.h[j], x * G.w[j] / w - .5f, y * G.h[j] / h - .5f); s = s + f3(c.x, c.y, c.z) * a[j]; } const float4 c = in[i]; out[i] = make_float4(c.x * (1 - k) + s.x * k, c.y * (1 - k) + s.y * k, c.z * (1 - k) + s.z * k, 1);
}
void glare(int w, int h, const float4* pic, const float4* in, float4* out, float4* tmp, float k) {      // the halo of `in` over the picture `pic`; tmp: 3 w h
  float4 *p = tmp, *lv[7]; int W[7], H[7]; W[0] = w; H[0] = h; lv[0] = (float4*)in; float4* t = tmp + (size_t)w * h; for (int i = 1; i < 7; i++) { W[i] = W[i - 1] / 2; H[i] = H[i - 1] / 2; lv[i] = t; t += W[i] * H[i]; kHalf<<<(W[i] * H[i] + 255) / 256, 256>>>(W[i - 1], H[i - 1], lv[i - 1], lv[i]); }
  const float S[4] = {.0022f, .010f, .035f, .11f}; GlareSet G; for (int j = 0; j < 4; j++) { float s = S[j] * h; int l = 0; while (s > 4 && l < 6) { s *= .5f; l++; } int n = W[l] * H[l]; kSoft<<<(n + 255) / 256, 256>>>(W[l], H[l], lv[l], p, 1, 0, s); kSoft<<<(n + 255) / 256, 256>>>(W[l], H[l], p, t, 0, 1, s); G.t[j] = t; G.w[j] = W[l]; G.h[j] = H[l]; t += n; }
  kGlare<<<(w * h + 255) / 256, 256>>>(w, h, pic, out, G, k);
}
// Light split into colours by glass arrives one wavelength per path, so a few samples give the right brightness long before the right colour. Each pixel keeps the
// brightness of its split light and takes the colour from the split light around it.
__global__ void kChroma(int w, int h, const float4* acc, const float4* sp, float4* out, int R) {
  int i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= w * h) return; float4 c = acc[i]; const float4 s = sp[i]; if (s.w == 0) { out[i] = c; return; } int x = i % w, y = i / w; float3 t = f3(0, 0, 0);
  float mean = 0, n = 0, tw = 0; for (int pass = 0; pass < 2; pass++) { for (int b = -R; b <= R; b++) for (int a = -R; a <= R; a++) { int X = x + a, Y = y + b; if (X < 0 || Y < 0 || X >= w || Y >= h || a * a + b * b > R * R + 1) continue; const float4 q = sp[Y * w + X]; if (q.w == 0) continue; float k = 1 / fmaxf(acc[Y * w + X].w, 1.f); if (!pass) { mean += q.w * k; n += 1; continue; }
    const float g = expf(-2.f * (a * a + b * b) / (R * R + .01f)) * k * fminf(1.f, 1.2f * mean / fmaxf(q.w * k, 1e-9f)); t = t + f3(q.x, q.y, q.z) * g; tw += q.w * g; } if (!pass) mean /= n; }      // only single outliers are held back
  if (!(tw > 0)) { out[i] = c; return; } t = t * (s.w / tw); c.x += t.x - s.x; c.y += t.y - s.y; c.z += t.z - s.z; out[i] = c;      // s.w: brightness before the split, so it carries no wavelength noise and the sum of all light stays right
}
void chroma(int w, int h, float4* acc, const float4* sp, float4* tmp, int R) { kChroma<<<(w * h + 255) / 256, 256>>>(w, h, acc, sp, tmp, R); cudaMemcpyAsync(acc, tmp, (size_t)w * h * 16, cudaMemcpyDeviceToDevice, 0); }
// The rare blinding samples (the sun, shrunk to less than a pixel by a prism) are cut off at P.lclamp in the picture, and what was cut is shared out here over the neighbouring pixels:
// glass keeps what glass lost, everything else what everything else lost. Only the glare sees the result: glints are too small to light up a pixel, but bright enough for a halo.
static DEV float4 bil4(const float4* t, int w, int h, float x, float y) { x = fminf(fmaxf(x, 0.f), w - 1.001f); y = fminf(fmaxf(y, 0.f), h - 1.001f); int a = (int)x, b = (int)y; x -= a; y -= b; const float4 *p = t + b * w + a, *q = p + w; const float k0 = (1 - x) * (1 - y), k1 = x * (1 - y), k2 = (1 - x) * y, k3 = x * y; return make_float4(p[0].x * k0 + p[1].x * k1 + q[0].x * k2 + q[1].x * k3, p[0].y * k0 + p[1].y * k1 + q[0].y * k2 + q[1].y * k3, p[0].z * k0 + p[1].z * k1 + q[0].z * k2 + q[1].z * k3, p[0].w * k0 + p[1].w * k1 + q[0].w * k2 + q[1].w * k3); }
__global__ void kPoolDown(int w, int h, const float4* over, const float4* sunx, float4* C, const float4* acc, const float4* sp, float4* A, float4* B) {
  int i = blockIdx.x * blockDim.x + threadIdx.x, W = w / 4, H = h / 4; if (i >= W * H) return; float4 a = {}, b = {}, c = {};
  for (int k = 0; k < 16; k++) { const size_t j = (size_t)(i / W * 4 + k / 4) * w + i % W * 4 + k % 4; const float n = 1 / fmaxf(acc[j].w, 1.f); const float4 o = over[j]; float4& q = sp[j].w > 0 ? a : b; q.x += o.x * n; q.y += o.y * n; q.z += o.z * n; q.w += 1; if (sunx) { const float4 e = sunx[j]; c.x += e.x * n; c.y += e.y * n; c.z += e.z * n; c.w += e.w; } } A[i] = a; B[i] = b; if (sunx) C[i] = c;
}
__global__ void kPoolBlur(int w, int h, const float4* in, float4* out, int dx, int dy, float s) {
  int i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= w * h) return; int x = i % w, y = i / w, R = min((int)ceilf(3 * s), 16); float4 a = {}; float g0 = 0; for (int k = -R; k <= R; k++) { const float g = expf(-.5f * k * k / (s * s)); g0 += g; const int u = x + k * dx, v = y + k * dy; if (u < 0 || v < 0 || u >= w || v >= h) continue; const float4 c = in[v * w + u]; a.x += c.x * g; a.y += c.y * g; a.z += c.z * g; a.w += c.w * g; } g0 = 1 / g0; out[i] = make_float4(a.x * g0, a.y * g0, a.z * g0, a.w * g0);
}
__global__ void kPoolHist(int w, int h, float4* cur, const float4* old, const float2* flow, float a) {   // old light follows the surfaces, new light comes in slowly
  int i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= w * h) return; const int x = i % w, y = i / w; const float2 f = flow[(size_t)(y * 4 + 2) * w * 4 + x * 4 + 2]; const float px = x - f.x * .25f, py = y - f.y * .25f; if (!(px >= 0 && py >= 0 && px <= w - 1 && py <= h - 1)) return; const float4 o = bil4(old, w, h, px, py); float4 c = cur[i]; if (!(o.w > .01f) || !(c.w > .01f)) return;
  const float k = c.w / o.w; c.x = c.x * a + o.x * k * (1 - a); c.y = c.y * a + o.y * k * (1 - a); c.z = c.z * a + o.z * k * (1 - a); cur[i] = c;
}
// Behind flat glass the sun keeps its true size, and the wider stand-in disc (sunwide) is cut off by the glass's edges. Where a neighbourhood has met the true sun often enough, its light replaces the stand-in's.
__global__ void kPoolSun(int n, const float4* C, float4* A, float area) { int i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= n) return; const float4 c = C[i]; const float k = fminf(fmaxf((c.w * area - 4) / 8, 0.f), 1.f); if (!(k > 0) || !(A[i].w > 1e-3f)) return; A[i].x += c.x * k; A[i].y += c.y * k; A[i].z += c.z * k; }
__global__ void kPoolAdd(int w, int h, int up, const float4* in, const float4* sp, const float4* A, const float4* B, float4* out) {      // up: the picture is this many times larger than what was traced
  int i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= w * h) return; const int x = i % w, y = i / w; const float k4 = .25f / up; float4 c = in[i]; const float4 q = bil4(sp[(size_t)(y / up) * (w / up) + x / up].w > 0 ? A : B, w / (4 * up), h / (4 * up), (x + .5f) * k4 - .5f, (y + .5f) * k4 - .5f); if (q.w > 1e-3f) { const float k = 1 / q.w; c.x += q.x * k; c.y += q.y * k; c.z += q.z * k; } out[i] = c;
}
// A denoiser takes small bright things for noise (a street of far lamps, a glittering facade) and what it takes away is gone: the night city came out 12 % too dark. So the light before and after it is compared
// in blocks of 64, 32, 16 and 8 pixels, and what is missing goes back as a factor, blended between block centres. How much of a block's difference is loss and how much is noise is judged from the 5 x 5 blocks around
// it (local shrinkage: Chang, Yu, Vetterli 2000): what their differences have beyond the noise their own scatter explains is loss, and the block gets that share back. Judged alone, every block a little above its
// own noise passed (one in three does by chance), and with few, strong looks each came out as a round pale or dark dot on calm cloth, boards and walls (25 December). Small blocks may moreover not
// claim more loss than the denoised picture has structure around them (keep): on an even surface there is no small light to lose, there an 8-pixel spot is always noise.
struct RBlock { float3 m, d, v, s; };      // means of the picture and of the difference; the difference's noise, relative to m; mean square of the picture
__global__ void kRsDown(int w, int h, int b, const float4* raw, const float4* x, RBlock* o) {
  const int W = (w + b - 1) / b, H = (h + b - 1) / b, i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= W * H) return; const int x0 = i % W * b, y0 = i / W * b, x1 = min(x0 + b, w), y1 = min(y0 + b, h); float3 m = f3(0, 0, 0), d = m, q = m, s = m;
  for (int v = y0; v < y1; v++) for (int u = x0; u < x1; u++) { const float4 r = raw[(size_t)v * w + u], a = x[(size_t)v * w + u]; const float3 e = f3(r.x - a.x, r.y - a.y, r.z - a.z), c = f3(a.x, a.y, a.z); m = m + c; d = d + e; q = q + f3(e.x * e.x, e.y * e.y, e.z * e.z); s = s + f3(c.x * c.x, c.y * c.y, c.z * c.z); }
  const float n = (float)((x1 - x0) * (y1 - y0)), k = 1 / n; m = m * k; d = d * k; q = q * k; auto rel = [&](float q, float d, float m) { m = fmaxf(m, 1e-4f); return fmaxf(q - d * d, 0.f) / (fmaxf(n - 1, 1.f) * m * m); }; o[i] = {f3(fmaxf(m.x, 1e-4f), fmaxf(m.y, 1e-4f), fmaxf(m.z, 1e-4f)), d, f3(rel(q.x, d.x, m.x), rel(q.y, d.y, m.y), rel(q.z, d.z, m.z)), s * k};
}
// sure: how much of the scatter counts as noise (.7: the looks are spread evenly, so their sum varies less than their scatter says). keep 0: no limit by structure. lone: a block with more than so many
// times the noise around it is judged by its own (one stray blue look had painted a violet patch 60 pixels wide).
__global__ void kRsGain(int W, int H, const RBlock* in, float4* g, float most, float sure, float keep, float lone) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= W * H) return; const int x = i % W, y = i / W; float n[3] = {}, l[3] = {}, m[3] = {}, s[3] = {}, f[3];
  for (int b = -2; b <= 2; b++) for (int a = -2; a <= 2; a++) { const RBlock& q = in[min(max(y + b, 0), H - 1) * W + min(max(x + a, 0), W - 1)]; const bool near = max(abs(a), abs(b)) < 2;
    for (int c = 0; c < 3; c++) { const float M = (&q.m.x)[c], r = (&q.d.x)[c] / M; n[c] += (&q.v.x)[c]; l[c] += fminf(r * r, 25.f); if (near) m[c] += M, s[c] += (&q.s.x)[c]; } }
  for (int c = 0; c < 3; c++) { const float A = n[c] / 25, own = (&in[i].v.x)[c], M = m[c] / 9, N = sure * (own > lone * A ? own : A); float loss = fmaxf(l[c] / 25 - sure * A, 0.f); if (keep > 0) loss = fminf(loss, keep * fmaxf(s[c] / 9 - M * M, 0.f) / (M * M)); f[c] = fminf(fmaxf(1 + loss / (loss + N + 1e-12f) * (&in[i].d.x)[c] / (&in[i].m.x)[c], 1 / most), most); }
  g[i] = make_float4(f[0], f[1], f[2], 1);
}
__global__ void kRsUse(int w, int h, int b, const float4* g, float4* x) { const int i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= w * h) return; const float4 q = bil4(g, (w + b - 1) / b, (h + b - 1) / b, (i % w + .5f) / b - .5f, (i / w + .5f) / b - .5f); x[i].x *= q.x; x[i].y *= q.y; x[i].z *= q.z; }
size_t restoreSize(int w, int h) { return (size_t)((w + 7) / 8) * ((h + 7) / 8) * (sizeof(RBlock) + 16); }
void restoreLight(int w, int h, const float4* raw, float4* x, void* tmp, float most, float sure, float keep, float lone, int low, int last) {      // raw: what the denoiser was given, x: what it made of it
  RBlock* B = (RBlock*)((char*)tmp + (size_t)((w + 7) / 8) * ((h + 7) / 8) * 16); float4* g = (float4*)tmp;
  auto pass = [&](int b) { const int W = (w + b - 1) / b, H = (h + b - 1) / b, n = (W * H + 255) / 256; if (W < 2 || H < 2) return; kRsDown<<<n, 256>>>(w, h, b, raw, x, B); kRsGain<<<n, 256>>>(W, H, B, g, most, sure, b < 32 ? keep : 0.f, lone); kRsUse<<<(w * h + 255) / 256, 256>>>(w, h, b, g, x); };
  for (int b = 64; b >= low; b /= 2) pass(b); if (last) pass(last);      // gains blended between block centres spill from a dark block into a bright one beside it: the last, widest pass takes that back
}
void shareGlints(int w, int h, const float4* over, const float4* sunx, const float4* acc, const float4* sp, const float4* in, float4* out, float4* tmp, float4* hist, const float2* flow, float s, float a, int up) {      // tmp: 4/16 w h, hist: 2/16 w h (or none)
  const int W = w / 4, H = h / 4, n = W * H, g = (n + 255) / 256; float4 *A = tmp, *B = tmp + n, *t = tmp + 2 * n, *C = tmp + 3 * n; kPoolDown<<<g, 256>>>(w, h, over, sunx, C, acc, sp, A, B);
  for (int j = 0; j < 2; j++) { float4* q = j ? B : A; kPoolBlur<<<g, 256>>>(W, H, q, t, 1, 0, s / 4); kPoolBlur<<<g, 256>>>(W, H, t, q, 0, 1, s / 4); if (hist) { if (a < 1) kPoolHist<<<g, 256>>>(W, H, q, hist + j * n, flow, a); cudaMemcpyAsync(hist + j * n, q, (size_t)n * 16, cudaMemcpyDeviceToDevice, 0); } }
  if (sunx) { kPoolBlur<<<g, 256>>>(W, H, C, t, 1, 0, s / 4); kPoolBlur<<<g, 256>>>(W, H, t, C, 0, 1, s / 4); kPoolSun<<<g, 256>>>(n, C, A, 4 * 3.14159f * (s / 4) * (s / 4)); }
  kPoolAdd<<<(w * h * up * up + 255) / 256, 256>>>(w * up, h * up, up, in, sp, A, B, out);
}
