// Small kernels of the rival renderer (wild=1).
#include "shared.h"
#include "hash.cuh"
static __device__ __forceinline__ float3 kv(float a, float b, float c) { return make_float3(a, b, c); }
#define KI uint32_t i = blockIdx.x * blockDim.x + threadIdx.x
__global__ void kwAdd(int n, float4* o, const float4* a, float k) { KI; if (i >= (uint32_t)n) return; o[i].x += a[i].x * k; o[i].y += a[i].y * k; o[i].z += a[i].z * k; }
void wildAdd(int n, float4* o, const float4* a, float k) { kwAdd<<<(n + 255) / 256, 256>>>(n, o, a, k); }
// Which requests get rays: a patch with c of them gets t = c * per rays, but at least lo and at most hi, shared evenly among them by chance. The list says who, and in its upper six bits how many rays more than one.
static __device__ __forceinline__ float kwRnd(uint32_t q) { q = q * 747796405u + 2891336453u; q = ((q >> ((q >> 28) + 4)) ^ q) * 277803737u; q ^= q >> 22; return (q >> 8) * (1 / 16777216.f); }
__global__ void kwPick(uint32_t n, const WRec* rec, const uint32_t* cn, float per, float lo, float hi, uint32_t seed, uint32_t* list, uint32_t cap, uint32_t* cnt) {
  KI; if (i >= n) return; const float c = (float)cn[rec[i].cell], t = fminf(fmaxf(c * per, lo), hi); int k = (int)(t / c + kwRnd(i * 2654435761u ^ seed)); if (k < 1) return; k = min(k, 64); atomicAdd(cnt + 1, (uint32_t)k); const uint32_t at = atomicAdd(cnt, 1u); if (at < cap) list[at] = i | (uint32_t)(k - 1) << 26;
}
uint32_t wildPick(uint32_t n, const WRec* rec, const uint32_t* cn, float per, float lo, float hi, uint32_t seed, uint32_t* list, uint32_t cap, uint32_t* cnt, uint32_t* rays) { cudaMemsetAsync(cnt, 0, 8); kwPick<<<(n + 255) / 256, 256>>>(n, rec, cn, per, lo, hi, seed, list, cap, cnt); uint32_t c[2]; cudaMemcpy(c, cnt, 8, cudaMemcpyDeviceToHost); *rays = c[1]; return min(c[0], cap); }
__global__ void kwSome(uint32_t n, float q, uint32_t seed, uint32_t* list, uint32_t cap, uint32_t* cnt) { KI; if (i >= n) return; if (kwRnd(i * 2654435761u ^ seed) >= q) return; const uint32_t at = atomicAdd(cnt, 1u); if (at < cap) list[at] = i; }
uint32_t wildSome(uint32_t n, float q, uint32_t seed, uint32_t* list, uint32_t cap, uint32_t* cnt) { cudaMemsetAsync(cnt, 0, 4); kwSome<<<(n + 255) / 256, 256>>>(n, q, seed, list, cap, cnt); uint32_t c; cudaMemcpy(&c, cnt, 4, cudaMemcpyDeviceToHost); return min(c, cap); }
// Which lamps are drawn from the list, of those that can lie on the picture (the same rule as lampDrawn in live_wild.cuh)
__global__ void kwLamps(uint32_t n, const WLight* wl, const LNode* ln, const uint32_t* lleaf, const LGlow* glow, CamBasis cam, int w, int h, float pix, float small, float thin, float tlong, uint32_t* list, uint32_t cap, uint32_t* cnt) {
  KI; if (i >= n) return; const WLight f = wl[i]; if (!(f.phi > 0)) return; auto dt = [](float3 a, float3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }; auto cr = [](float3 a, float3 b) { return kv(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x); };
  const float3 v = kv(f.c.x - cam.o.x, f.c.y - cam.o.y, f.c.z - cam.o.z); const float ik = 1 / dt(cam.r, cam.r), hw = .5f * w, z = dt(v, cr(cam.u, cam.r)) * ik; if (z <= 0) return; const float d2 = dt(v, v), r = ln[lleaf[i]].r, B = glow ? glow[i].bulb : 0.f, rp = fmaxf(r, B) / (pix * sqrtf(d2)), mg = 4 + (rp < small ? 2 * small : 3 * fminf(rp, tlong)), X = (dt(v, cam.r) * ik / z + 1) * hw, Y = (dt(v, cam.u) * ik / z - dt(cam.f, cam.u) * ik) * hw + .5f * h;
  if (X < -mg || Y < -mg || X > w + mg || Y > h + mg) return; if (rp >= small) { if (!(thin > 0) || !glow || B > 0 || rp >= tlong) return; const LGlow g = glow[i]; const float A = fabsf(dt(g.n, v)) + g.round * sqrtf(d2); if (A * A >= 4 * r * r * thin * thin * pix * pix * d2 * d2) return; }
  const uint32_t at = atomicAdd(cnt, 1u); if (at < cap) list[at] = i;
}
uint32_t wildLamps(const Params& P, uint32_t* list, uint32_t cap, uint32_t* cnt) { cudaMemsetAsync(cnt, 0, 8); const uint32_t n = P.nflames; kwLamps<<<(n + 255) / 256, 256>>>(n, P.wl, P.ln, P.lleaf, P.wd.glow, P.cam, P.w, P.h, P.pixAngle, P.wd.small, P.wd.thin, P.wd.tlong, list, cap, cnt); uint32_t c; cudaMemcpy(&c, cnt, 4, cudaMemcpyDeviceToHost); return min(c, cap); }
__global__ void kwHist(const uint64_t* K, const uint32_t* cn, uint32_t cap, uint32_t* o) { KI; if (i >= cap || !K[i]) return; const int b = cn[i] ? 32 - __clz(cn[i]) : 0; atomicAdd(o + min(b, 15), 1u); }
void wildHist(const uint64_t* K, const uint32_t* cn, uint32_t cap, uint32_t* o, uint32_t* host) { cudaMemsetAsync(o, 0, 64); kwHist<<<(cap + 255) / 256, 256>>>(K, cn, cap, o); cudaMemcpy(host, o, 64, cudaMemcpyDeviceToHost); }

__global__ void kGlow(uint32_t n, const WLight* wl, const Inst* inst, const uint3* idx, const float3* v, const uint16_t* tm, const Material* mats, const LNode* ln, const uint32_t* leaf, LGlow* out) {      // from the live renderer
  KI; const uint32_t k = i; if (k >= n) return; const WLight& w = wl[k]; const Inst& q = inst[w.inst]; const auto W = [&](float3 a) { return kv(q.r[0].x * a.x + q.r[0].y * a.y + q.r[0].z * a.z, q.r[1].x * a.x + q.r[1].y * a.y + q.r[1].z * a.z, q.r[2].x * a.x + q.r[2].y * a.y + q.r[2].z * a.z); }; float3 N = kv(0, 0, 0); float A = 0;
  const auto size = [](float3 a) { return sqrtf(a.x * a.x + a.y * a.y + a.z * a.z); };
  for (uint32_t j = 0; j < w.ntri; j++) { const uint3 t = idx[w.tri0 + j]; const float3 a = v[t.x], b = v[t.y], c = v[t.z], p = W(kv(b.x - a.x, b.y - a.y, b.z - a.z)), r = W(kv(c.x - a.x, c.y - a.y, c.z - a.z)), g = kv((p.y * r.z - p.z * r.y) * .5f, (p.z * r.x - p.x * r.z) * .5f, (p.x * r.y - p.y * r.x) * .5f); N = kv(N.x + g.x, N.y + g.y, N.z + g.z); A += size(g); }
  if (q.r[0].x * (q.r[1].y * q.r[2].z - q.r[1].z * q.r[2].y) - q.r[0].y * (q.r[1].x * q.r[2].z - q.r[1].z * q.r[2].x) + q.r[0].z * (q.r[1].x * q.r[2].y - q.r[1].y * q.r[2].x) < 0) N = kv(-N.x, -N.y, -N.z);      // mirrored copies: the corners run the other way round
  const Material& m = mats[tm[w.tri0]]; out[k] = {w.c, ln[leaf[k]].r, N, fmaxf(A - size(N), 0.f) * .25f, kv(m.color.x * m.strength, m.color.y * m.strength, m.color.z * m.strength), 0};
}
__global__ void kBoxes(uint32_t n, const LGlow* g, float r, float most, float* box, uint32_t* id, uint32_t* cnt) { KI; const uint32_t k = i; if (k >= n || g[k].ext >= most * r) return; const uint32_t j = atomicAdd(cnt, 1u); id[j] = k; const float3 c = g[k].c; float* b = box + (size_t)j * 6; b[0] = c.x - r; b[1] = c.y - r; b[2] = c.z - r; b[3] = c.x + r; b[4] = c.y + r; b[5] = c.z + r; }
void wildGlow(const Params& P, LGlow* g) { kGlow<<<(P.nflames + 255) / 256, 256>>>(P.nflames, P.wl, P.inst, P.idx, P.verts, P.triMat, P.mats, P.ln, P.lleaf, g); }
uint32_t wildBoxes(const Params& P, const LGlow* g, float r, float most, float* box, uint32_t* id, uint32_t* cnt) { cudaMemsetAsync(cnt, 0, 4); kBoxes<<<(P.nflames + 255) / 256, 256>>>(P.nflames, g, r, most, box, id, cnt); uint32_t n; cudaMemcpy(&n, cnt, 4, cudaMemcpyDeviceToHost); return n; }

// A lamp in view is hundreds of times brighter than what is beside it. A pixel that only the rim of its filter ties to the lamp has 0, 1 or 2 of its 64 looks there, and the lamp's edge got teeth. The pixels next to it have many more looks at
// the same place: every look counts for all pixels whose filter it lies under, by their filter there over the density of all looks there (the balance heuristic, Veach 1995). Nothing is added or lost. All pixels must have the same number of looks
static __device__ __forceinline__ float kwBh(float x) { if (fabsf(x) >= 1.5f) return 0; const float c = -cosf(2.0943951f * x), d = 2 * c * c - 1; return .35875f - .48829f * c + .14128f * d - .01168f * c * (2 * d - 1); }      // Blackman-Harris over 3 pixels, as in cameraRayAt
__global__ void kwSplat(uint32_t n, const WLook* l, const float2* bh, int w, int h, float4* o) {
  KI; if (i >= n) return; const WLook q = l[i]; const int x = q.px % w, y = q.px / w; const float jx = bh[q.pos & 1023].x, jy = bh[q.pos >> 10 & 1023].x; float u[5], v[5], su = 0, sv = 0;
  for (int a = 0; a < 5; a++) { const int X = x + a - 2, Y = y + a - 2; su += u[a] = X < 0 || X >= w ? 0.f : kwBh(jx - (a - 2)); sv += v[a] = Y < 0 || Y >= h ? 0.f : kwBh(jy - (a - 2)); } if (!(su * sv > 0)) return;
  for (int b = 0; b < 5; b++) for (int a = 0; a < 5; a++) { const float k = u[a] * v[b] / (su * sv); if (!(k > 1e-6f)) continue; float* f = (float*)(o + (size_t)(y + b - 2) * w + x + a - 2); atomicAdd(f, q.v.x * k); atomicAdd(f + 1, q.v.y * k); atomicAdd(f + 2, q.v.z * k); }
}
void wildSplat(uint32_t n, const WLook* l, const float2* bh, int w, int h, float4* o) { kwSplat<<<(n + 255) / 256, 256>>>(n, l, bh, w, h, o); }
__global__ void kwLamp(int n, float4* o, const float4* a, const float4* acc) { KI; if (i >= (uint32_t)n) return; const float k = 1 / fmaxf(acc[i].w, 1.f); o[i].x += a[i].x * k; o[i].y += a[i].y * k; o[i].z += a[i].z * k; }
void wildLamp(int n, float4* o, const float4* a, const float4* acc) { kwLamp<<<(n + 255) / 256, 256>>>(n, o, a, acc); }
// ---- where are more looks needed? The two halves of a pixel's looks differ by as much as it is noisy. In what the eye (and the tone curve) sees: relative to brightness, but not in the dark.
__global__ void kwNoise(int n, const float4* acc, const float4* bent, const float4* over, const float4* lcam, const float4* half, float dark, float* o) {
  KI; if (i >= (uint32_t)n) return; float4 a = acc[i]; const float4 l = lcam[i], h = half[i]; if (bent) { a.x += bent[i].x; a.y += bent[i].y; a.z += bent[i].z; } a.x += over[i].x; a.y += over[i].y; a.z += over[i].z; const float N = a.w; if (N < 2) { o[i] = 0; return; } const float k1 = 2 / N; float s = 0, m = 0; const float A[3] = {(a.x + l.x), (a.y + l.y), (a.z + l.z)}, H[3] = {h.x, h.y, h.z}; for (int c = 0; c < 3; c++) m += A[c] / (3 * N);
  for (int c = 0; c < 3; c++) { const float d = (2 * H[c] - A[c]) * k1 / (fmaxf(A[c] / N, 0.f) * .5f + m * .5f + dark); s += d * d; } o[i] = fminf(s, 4.f) * N;      // variance of one look
}
__global__ void kwBlur(int w, int h, const float* in, float* out, int dx, int dy, int R) { KI; if (i >= (uint32_t)(w * h)) return; const int x = i % w, y = i / w; float s = 0, n = 0; for (int k = -R; k <= R; k++) { const int u = x + k * dx, v = y + k * dy; if (u < 0 || v < 0 || u >= w || v >= h) continue; s += in[(size_t)v * w + u]; n += 1; } out[i] = s / n; }
__global__ void kwSum(int n, float* s, double* sum) { KI; if (i >= (uint32_t)n) return; s[i] = sqrtf(s[i]); atomicAdd(sum, (double)s[i]); }
// Eight by eight pixels at a time, so that neighbours stay together in the list
__global__ void kwPlan(int w, int h, const float* s, const float4* acc, float c, float base, float most, int chunk, uint32_t seed, uint32_t* list, uint32_t cap, uint32_t* cnt, uint32_t* done) {
  const int X = blockIdx.x * 8 + threadIdx.x, Y = blockIdx.y * 8 + threadIdx.y; __shared__ uint32_t at[64]; const int t = threadIdx.y * 8 + threadIdx.x; int m = 0; const uint32_t i = Y * w + X; if (X < w && Y < h) { const float have = acc[i].w, want = fminf(base + c * s[i], most) - have; done[i] = (uint32_t)(have + .5f); if (want > 0) m = min((int)(want / chunk + kwRnd(i * 2654435761u ^ seed)), 511); }
  at[t] = m; __syncthreads(); if (!t) { uint32_t n = 0; for (int k = 0; k < 64; k++) { const uint32_t q = at[k]; at[k] = n; n += q; } const uint32_t b = n ? atomicAdd(cnt, n) : 0; for (int k = 0; k < 64; k++) at[k] += b; } __syncthreads(); for (int k = 0; k < m; k++) if (at[t] + k < cap) list[at[t] + k] = i | (uint32_t)k << 23;
}
uint32_t wildPlan(int w, int h, const float4* acc, const float4* bent, const float4* over, const float4* lcam, const float4* half, float dark, int R, float mean, float even, float most, int chunk, uint32_t seed, float* s, float* t, double* sum, uint32_t* list, uint32_t cap, uint32_t* cnt, uint32_t* done) {      // mean: looks per pixel after this round, even: the share of them that every pixel gets
  const int n = w * h, g = (n + 255) / 256; kwNoise<<<g, 256>>>(n, acc, bent, over, lcam, half, dark, s); kwBlur<<<g, 256>>>(w, h, s, t, 1, 0, R); kwBlur<<<g, 256>>>(w, h, t, s, 0, 1, R); cudaMemsetAsync(sum, 0, 8); kwSum<<<g, 256>>>(n, s, sum); double S; cudaMemcpy(&S, sum, 8, cudaMemcpyDeviceToHost);
  cudaMemsetAsync(cnt, 0, 4); kwPlan<<<dim3((w + 7) / 8, (h + 7) / 8), dim3(8, 8)>>>(w, h, s, acc, (float)(mean * (1 - even) * n / fmax(S, 1e-9)), mean * even, most, chunk, seed, list, cap, cnt, done); uint32_t m; cudaMemcpy(&m, cnt, 4, cudaMemcpyDeviceToHost); return min(m, cap);
}

// The same question asked of the denoiser: the two halves of the first looks go through it one after the other (at half size), and where the two results still differ on the screen, the noise is of the kind that stays. (Two buffers to measure what a filter leaves:
// Rousselle, Knaus, Zwicker 2012, with their own filter.) Lamps, haze and everything else that is quiet gets few looks.
static __device__ __forceinline__ float3 kwShown(float4 c) {      // AgX, as in kTone of kernels.cu
  float v[3] = {.842479062253094f * c.x + .0784335999999992f * c.y + .0792237451477643f * c.z, .0423282422610123f * c.x + .878468636469772f * c.y + .0791661274605434f * c.z, .0423756549057051f * c.x + .0784336f * c.y + .879142973793104f * c.z};
  for (float& q : v) { q = log2f(fmaxf(q, 1e-10f)); q = fminf(fmaxf((q + 12.47393f) / (4.026069f + 12.47393f), 0.f), 1.f); const float q2 = q * q, q4 = q2 * q2; q = 15.5f * q4 * q2 - 40.14f * q4 * q + 31.96f * q4 - 6.868f * q2 * q + .4298f * q2 + .1191f * q - .00232f; q = powf(fmaxf(q, 0.f), 1.22f); } return kv(v[0], v[1], v[2]);
}
__global__ void kwHalf(int w, int h, const float4* acc, const float4* bent, const float4* over, const float4* lcam, const float4* half, const float4* alb, const float4* nrm, int which, float4* c, float4* a, float4* n) {
  KI; const int W = w / 2, H = h / 2; if (i >= (uint32_t)(W * H)) return; const int x = i % W * 2, y = i / W * 2; float3 C = kv(0, 0, 0), A = C, B = C; float N = 0;
  for (int k = 0; k < 4; k++) { const size_t j = (size_t)(y + (k >> 1)) * w + x + (k & 1); float4 q = acc[j]; N += q.w; const float4 h2 = half[j], l = lcam[j], o = over[j]; q.x += l.x + o.x; q.y += l.y + o.y; q.z += l.z + o.z; if (bent) { q.x += bent[j].x; q.y += bent[j].y; q.z += bent[j].z; } C = which ? kv(C.x + h2.x, C.y + h2.y, C.z + h2.z) : kv(C.x + q.x - h2.x, C.y + q.y - h2.y, C.z + q.z - h2.z); A = kv(A.x + alb[j].x, A.y + alb[j].y, A.z + alb[j].z); B = kv(B.x + nrm[j].x, B.y + nrm[j].y, B.z + nrm[j].z); }
  const float s = 1 / fmaxf(N, 1.f); c[i] = make_float4(fmaxf(C.x, 0.f) * 2 * s, fmaxf(C.y, 0.f) * 2 * s, fmaxf(C.z, 0.f) * 2 * s, 1); a[i] = make_float4(fminf(A.x * s, 1.f), fminf(A.y * s, 1.f), fminf(A.z * s, 1.f), 1); n[i] = make_float4(B.x * s, B.y * s, B.z * s, 0);
}
void wildHalf(int w, int h, const float4* acc, const float4* bent, const float4* over, const float4* lcam, const float4* half, const float4* alb, const float4* nrm, int which, float4* c, float4* a, float4* n) { kwHalf<<<(w / 2 * (h / 2) + 255) / 256, 256>>>(w, h, acc, bent, over, lcam, half, alb, nrm, which, c, a, n); }
__global__ void kwLeft(int n, const float4* p, const float4* q, float* s) { KI; if (i >= (uint32_t)n) return; const float3 a = kwShown(p[i]), b = kwShown(q[i]); s[i] = (a.x - b.x) * (a.x - b.x) + (a.y - b.y) * (a.y - b.y) + (a.z - b.z) * (a.z - b.z); }
__global__ void kwShare(int w, int h, const float* s, const float4* acc, float c, float base, float most, int chunk, uint32_t seed, uint32_t* list, uint32_t cap, uint32_t* cnt, uint32_t* done) {      // kwPlan with s at half size
  const int X = blockIdx.x * 8 + threadIdx.x, Y = blockIdx.y * 8 + threadIdx.y; __shared__ uint32_t at[64]; const int t = threadIdx.y * 8 + threadIdx.x; int m = 0; const uint32_t i = Y * w + X; if (X < w && Y < h) { const float have = acc[i].w, want = fminf(base + c * s[min(Y / 2, h / 2 - 1) * (w / 2) + min(X / 2, w / 2 - 1)], most) - have; done[i] = (uint32_t)(have + .5f); if (want > 0) m = min((int)(want / chunk + kwRnd(i * 2654435761u ^ seed)), 511); }
  at[t] = m; __syncthreads(); if (!t) { uint32_t n = 0; for (int k = 0; k < 64; k++) { const uint32_t q = at[k]; at[k] = n; n += q; } const uint32_t b = n ? atomicAdd(cnt, n) : 0; for (int k = 0; k < 64; k++) at[k] += b; } __syncthreads(); for (int k = 0; k < m; k++) if (at[t] + k < cap) list[at[t] + k] = i | (uint32_t)k << 23;
}
__global__ void kwRoot(int n, float* s, const float4* acc, int w, float mean, float base, float most, double* sum) { KI; if (i >= (uint32_t)n) return; s[i] = sqrtf(s[i]); atomicAdd(sum, (double)s[i]); }
__global__ void kwWant(int n, const float* s, float c, float base, float have, float most, double* sum) { KI; if (i < (uint32_t)n) atomicAdd(sum, (double)fmaxf(fminf(base + c * s[i], most), have)); }
uint32_t wildShare(int w, int h, const float4* acc, const float4* p, const float4* q, int R, float have, float mean, float even, float most, int chunk, uint32_t seed, float* s, float* t, double* sum, uint32_t* list, uint32_t cap, uint32_t* cnt, uint32_t* done) {      // p, q: the two denoised halves
  const int W = w / 2, H = h / 2, n = W * H, g = (n + 255) / 256; kwLeft<<<g, 256>>>(n, p, q, s); kwBlur<<<g, 256>>>(W, H, s, t, 1, 0, R); kwBlur<<<g, 256>>>(W, H, t, s, 0, 1, R); double S; auto rd = [&] { cudaMemcpy(&S, sum, 8, cudaMemcpyDeviceToHost); return S; };
  cudaMemsetAsync(sum, 0, 8); kwRoot<<<g, 256>>>(n, s, nullptr, 0, 0, 0, 0, sum); double c = mean * (1 - even) * n / fmax(rd(), 1e-12); const float base = mean * even;
  double lo = 0, hi = c * 4; for (int k = 0; k < 12; k++) { c = (lo + hi) / 2; cudaMemsetAsync(sum, 0, 8); kwWant<<<g, 256>>>(n, s, (float)c, base, have, most, sum); (rd() > (double)mean * n ? hi : lo) = c; }      // so that the mean comes out right although nobody can give back looks he has had
  cudaMemsetAsync(cnt, 0, 4); kwShare<<<dim3((w + 7) / 8, (h + 7) / 8), dim3(8, 8)>>>(w, h, s, acc, (float)c, base, most, chunk, seed, list, cap, cnt, done); uint32_t m; cudaMemcpy(&m, cnt, 4, cudaMemcpyDeviceToHost); return min(m, cap);
}

__global__ void kwCount(int n, float4* o, const float4* a) { KI; if (i < (uint32_t)n) o[i].w = a[i].w; }
void wildCount(int n, float4* o, const float4* a) { kwCount<<<(n + 255) / 256, 256>>>(n, o, a); }

// ---- light back after the denoiser (restoreLight in kernels.cu, but with the noise measured instead of guessed). x: the denoised layer, raw: what it was given, with everything that was cut off, dif: half the difference between the two halves of the looks, so its square is
// the variance of raw. In blocks of 64 pixels down to low: the part of raw - x that is larger than its noise goes back as a factor (James and Stein 1961).
struct WBlock { float3 m, d, v; };
__global__ void kwbDown(int w, int h, int b, const float4* raw, const float4* dif, const float4* x, WBlock* o) {
  const int W = (w + b - 1) / b, H = (h + b - 1) / b; KI; if (i >= (uint32_t)(W * H)) return; const int x0 = i % W * b, y0 = i / W * b, x1 = min(x0 + b, w), y1 = min(y0 + b, h); float m[3] = {}, d[3] = {}, v[3] = {};
  for (int q = y0; q < y1; q++) for (int u = x0; u < x1; u++) { const size_t k = (size_t)q * w + u; const float *r = (const float*)(raw + k), *a = (const float*)(x + k), *e = (const float*)(dif + k); for (int c = 0; c < 3; c++) m[c] += a[c], d[c] += r[c] - a[c], v[c] += e[c] * e[c]; }
  const float k = 1.f / ((x1 - x0) * (y1 - y0)); for (int c = 0; c < 3; c++) { m[c] *= k; d[c] *= k; v[c] *= k * k / (fmaxf(m[c], 1e-4f) * fmaxf(m[c], 1e-4f)); } o[i] = {kv(m[0], m[1], m[2]), kv(d[0], d[1], d[2]), kv(v[0], v[1], v[2])};
}
struct WTile { float3 m, d, v; float n; };
__global__ void kwbTile(int w, int h, const float4* raw, const float4* dif, const float4* x, WTile* o) {      // sums over 8 x 8 pixels
  const int W = (w + 7) / 8, H = (h + 7) / 8; KI; if (i >= (uint32_t)(W * H)) return; const int x0 = i % W * 8, y0 = i / W * 8, x1 = min(x0 + 8, w), y1 = min(y0 + 8, h); float m[3] = {}, d[3] = {}, v[3] = {};
  for (int q = y0; q < y1; q++) for (int u = x0; u < x1; u++) { const size_t k = (size_t)q * w + u; const float *r = (const float*)(raw + k), *a = (const float*)(x + k), *e = (const float*)(dif + k); for (int c = 0; c < 3; c++) m[c] += a[c], d[c] += r[c] - a[c], v[c] += e[c] * e[c]; }
  o[i] = {kv(m[0], m[1], m[2]), kv(d[0], d[1], d[2]), kv(v[0], v[1], v[2]), (float)((x1 - x0) * (y1 - y0))};
}
__global__ void kwbSum(int w, int h, int b, const WTile* t, WBlock* o) {
  const int W = (w + b - 1) / b, H = (h + b - 1) / b, tw = (w + 7) / 8, th = (h + 7) / 8, s = b / 8; KI; if (i >= (uint32_t)(W * H)) return; const int x0 = i % W * s, y0 = i / W * s, x1 = min(x0 + s, tw), y1 = min(y0 + s, th); float m[3] = {}, d[3] = {}, v[3] = {}, n = 0;
  for (int q = y0; q < y1; q++) for (int u = x0; u < x1; u++) { const WTile& p = t[q * tw + u]; n += p.n; for (int c = 0; c < 3; c++) m[c] += (&p.m.x)[c], d[c] += (&p.d.x)[c], v[c] += (&p.v.x)[c]; }
  const float k = 1 / n; for (int c = 0; c < 3; c++) { m[c] *= k; d[c] *= k; v[c] *= k * k / (fmaxf(m[c], 1e-4f) * fmaxf(m[c], 1e-4f)); } o[i] = {kv(m[0], m[1], m[2]), kv(d[0], d[1], d[2]), kv(v[0], v[1], v[2])};
}
static void wbDown(int w, int h, int b, const float4* raw, const float4* dif, const float4* x, WBlock* B, WTile* t) {
  const int W = (w + b - 1) / b, H = (h + b - 1) / b, n = (W * H + 255) / 256; if (b < 16) { kwbDown<<<n, 256>>>(w, h, b, raw, dif, x, B); return; }
  kwbTile<<<(((w + 7) / 8) * ((h + 7) / 8) + 255) / 256, 256>>>(w, h, raw, dif, x, t); kwbSum<<<n, 256>>>(w, h, b, t, B);
}
__global__ void kwbGain(int W, int H, const WBlock* in, float4* g, float most, float trust) {
  KI; if (i >= (uint32_t)(W * H)) return; const int x = i % W, y = i / W; float v[3] = {}; for (int b = -1; b <= 1; b++) for (int a = -1; a <= 1; a++) { const float* q = &in[min(max(y + b, 0), H - 1) * W + min(max(x + a, 0), W - 1)].v.x; for (int c = 0; c < 3; c++) v[c] += q[c] * (1 / 9.f); }
  const float *m = &in[i].m.x, *d = &in[i].d.x, *own = &in[i].v.x; float f[3]; for (int c = 0; c < 3; c++) { const float s = trust * fmaxf(v[c], own[c]) * fmaxf(m[c], 1e-4f) * fmaxf(m[c], 1e-4f), k = fmaxf(0.f, 1 - s / fmaxf(d[c] * d[c], 1e-20f)); f[c] = fminf(fmaxf(1 + k * d[c] / fmaxf(m[c], 1e-6f), 1 / most), most); } g[i] = make_float4(f[0], f[1], f[2], 1);
}
static __device__ float4 kwBil(const float4* g, int W, int H, float x, float y) { x = fminf(fmaxf(x, 0.f), W - 1.f); y = fminf(fmaxf(y, 0.f), H - 1.f); const int a = min((int)x, W - 2), b = min((int)y, H - 2); const float u = x - a, v = y - b; const float4 p = g[b * W + a], q = g[b * W + a + 1], r = g[(b + 1) * W + a], s = g[(b + 1) * W + a + 1]; const auto l = [&](float p, float q, float r, float s) { return (p * (1 - u) + q * u) * (1 - v) + (r * (1 - u) + s * u) * v; }; return make_float4(l(p.x, q.x, r.x, s.x), l(p.y, q.y, r.y, s.y), l(p.z, q.z, r.z, s.z), 1); }
__global__ void kwbUse(int w, int h, int b, const float4* g, float4* x) { KI; if (i >= (uint32_t)(w * h)) return; const float4 q = kwBil(g, (w + b - 1) / b, (h + b - 1) / b, (i % w + .5f) / b - .5f, (i / w + .5f) / b - .5f); x[i].x *= q.x; x[i].y *= q.y; x[i].z *= q.z; }
__global__ void kwbDif(int n, const float4* acc, const float4* bent, const float4* lcam, const float4* over, const float4* half, float4* dif) {
  KI; if (i >= (uint32_t)n) return; const float k = 1 / fmaxf(acc[i].w, 1.f); const float4 o = over[i], h = half[i], l = lcam ? lcam[i] : make_float4(0, 0, 0, 0); float4 t = acc[i]; if (bent) { t.x += bent[i].x; t.y += bent[i].y; t.z += bent[i].z; }
  dif[i] = make_float4((2 * h.x - t.x - o.x - l.x) * k, (2 * h.y - t.y - o.y - l.y) * k, (2 * h.z - t.z - o.z - l.z) * k, 1);
}
__global__ void kwbRaw(int n, const float4* col, const float4* acc, const float4* over, float4* raw) { KI; if (i >= (uint32_t)n) return; const float k = 1 / fmaxf(acc[i].w, 1.f); raw[i] = make_float4((col[i].x + over[i].x) * k, (col[i].y + over[i].y) * k, (col[i].z + over[i].z) * k, 1); }
void wildDif(int n, const float4* acc, const float4* bent, const float4* lcam, const float4* over, const float4* half, float4* dif) { kwbDif<<<(n + 255) / 256, 256>>>(n, acc, bent, lcam, over, half, dif); }
void wildRaw(int n, const float4* col, const float4* acc, const float4* over, float4* raw) { kwbRaw<<<(n + 255) / 256, 256>>>(n, col, acc, over, raw); }
// The same, but every finer step only moves light about within the block above it, which has already got its due; so going down to single pixels costs no light. How much of a difference is real is judged from the blocks around (local shrinkage: Chang, Yu, Vetterli 2000).
__global__ void kwbFine(int W, int H, const WBlock* in, float4* g, float most, float trust, bool top) {
  KI; if (i >= (uint32_t)(W * H)) return; const int x = i % W, y = i / W; float e[3] = {}, v[3] = {}, own[3] = {};
  for (int b = -1; b <= 1; b++) for (int a = -1; a <= 1; a++) { const int X = min(max(x + a, 0), W - 1), Y = min(max(y + b, 0), H - 1); const WBlock& q = in[Y * W + X]; float M[3] = {}, D[3] = {}; if (!top) for (int j = 0; j < 4; j++) { const WBlock& s = in[min((Y & ~1) + (j >> 1), H - 1) * W + min((X & ~1) + (j & 1), W - 1)]; for (int c = 0; c < 3; c++) M[c] += (&s.m.x)[c], D[c] += (&s.d.x)[c]; }
    for (int c = 0; c < 3; c++) { const float m = (&q.m.x)[c], d = (&q.d.x)[c] - (top ? 0.f : D[c] / fmaxf(M[c], 1e-6f) * m), n = fmaxf(m, 1e-4f), wt = a || b ? .5f : 1.f; e[c] += wt * d * d; v[c] += wt * (&q.v.x)[c] * n * n; if (!a && !b) own[c] = d; } }
  float f[3]; const float *m = &in[i].m.x; for (int c = 0; c < 3; c++) { const float s = fmaxf(0.f, 1 - trust * v[c] / fmaxf(e[c], 1e-20f)); f[c] = fminf(fmaxf(1 + s * own[c] / fmaxf(m[c], 1e-6f), 1 / most), most); } g[i] = make_float4(f[0], f[1], f[2], 1);
}
void wildFine(int w, int h, const float4* raw, const float4* dif, float4* x, void* tmp, float most, int low, float trust) {
  float4* g = (float4*)tmp; WBlock* B = (WBlock*)(g + (size_t)((w + low - 1) / low) * ((h + low - 1) / low)); for (int b = 64; b >= low; b /= 2) { const int W = (w + b - 1) / b, H = (h + b - 1) / b, n = (W * H + 255) / 256; if (W < 2 || H < 2) continue; wbDown(w, h, b, raw, dif, x, B, (WTile*)(B + (size_t)((w + low - 1) / low) * ((h + low - 1) / low))); kwbFine<<<n, 256>>>(W, H, B, g, most, trust, b == 64); kwbUse<<<(w * h + 255) / 256, 256>>>(w, h, b, g, x); }
}
// Every fine step loses a little light: a block that is too dark for want of rare glints is noisy, so little is given back there, while its quiet neighbours are taken down in full. So at the end the means of large blocks, which hardly have noise, are set right once more. But they do have noise: a single lucky dot in the haze became a glowing cloud 130 pixels wide in the sky (trust 0), so here too only what clearly exceeds the noise goes back.
void wildEven(int w, int h, const float4* raw, const float4* dif, float4* x, void* tmp, float most, int low, float trust, int last) {
  float4* g = (float4*)tmp; WBlock* B = (WBlock*)(g + (size_t)((w + low - 1) / low) * ((h + low - 1) / low)); for (int b = 256; b >= last; b /= 2) { const int W = (w + b - 1) / b, H = (h + b - 1) / b, n = (W * H + 255) / 256; if (W < 2 || H < 2) continue; wbDown(w, h, b, raw, dif, x, B, (WTile*)(B + (size_t)((w + low - 1) / low) * ((h + low - 1) / low))); kwbGain<<<n, 256>>>(W, H, B, g, most, trust); kwbUse<<<(w * h + 255) / 256, 256>>>(w, h, b, g, x); }
}
// What is still missing after the steps above is no accident: how much light the denoiser swallows depends on how noisy and how bright a place is. Blocks of 8 x 8 pixels alike in both (measured over 7 x 7 blocks, so that a single lucky dot does not count) form a class; the loss of a whole class is
// known well, and every member gets that share back (shrinking towards the mean of a group: Efron and Morris 1973). A lucky dot in the sky is spread over all of the sky's blocks, and does not pass the test for noise.
#define KN 24
#define KB 16
struct WKin { float m[3], d[3], v[3], n; };
static __device__ float kwLum(const float3& a) { return .2126f * a.x + .7152f * a.y + .0722f * a.z; }
// A block belongs to the four classes around it, by share, and its place among them comes from the mean logarithm of noise and brightness over 7 x 7 blocks: with hard classes, or a place that
// jumps with every lucky look, neighbours got different shares, and that showed as round dots on calm walls and cloth.
struct WMix { int c[4]; float u[4]; };
static __device__ WMix kwKin(const WTile* t, int W, int H, int x, int y) {
  float e = 0, l = 0; for (int b = -3; b <= 3; b++) for (int a = -3; a <= 3; a++) { const WTile& p = t[min(max(y + b, 0), H - 1) * W + min(max(x + a, 0), W - 1)]; const float m = fmaxf(kwLum(p.m), 0.f); e += log2f(fmaxf(kwLum(p.v) / fmaxf(m * m, 1e-12f), 1e-9f)); l += log2f(fmaxf(m / p.n, 1e-9f)); }
  const float a = fminf(fmaxf(e / 49 + 22, 0.f), KN - 1.001f), b = fminf(fmaxf(l / 49 + 10, 0.f), KB - 1.001f); const int A = (int)a, B = (int)b; WMix o; for (int k = 0; k < 4; k++) { const int i = k & 1, j = k >> 1; o.c[k] = (B + j) * KN + A + i; o.u[k] = (i ? a - A : 1 - (a - A)) * (j ? b - B : 1 - (b - B)); } return o;
}
__global__ void kwKinSum(int W, int H, const WTile* t, WKin* c) { KI; if (i >= (uint32_t)(W * H)) return; const WTile& o = t[i]; const WMix z = kwKin(t, W, H, i % W, i / W); for (int j = 0; j < 4; j++) { WKin* q = c + z.c[j]; const float u = z.u[j]; for (int k = 0; k < 3; k++) { atomicAdd(q->m + k, u * (&o.m.x)[k]); atomicAdd(q->d + k, u * (&o.d.x)[k]); atomicAdd(q->v + k, u * u * (&o.v.x)[k]); } atomicAdd(&q->n, u); } }
__global__ void kwKinGain(int W, int H, const WTile* t, const WKin* c, float4* g, float trust) {
  KI; if (i >= (uint32_t)(W * H)) return; const WMix z = kwKin(t, W, H, i % W, i / W); float f[3] = {}; for (int j = 0; j < 4; j++) { const WKin& q = c[z.c[j]]; for (int k = 0; k < 3; k++) f[k] += z.u[j] * fminf(fmaxf(1 + fmaxf(0.f, 1 - trust * q.v[k] / fmaxf(q.d[k] * q.d[k], 1e-20f)) * q.d[k] / fmaxf(q.m[k], 1e-6f), .8f), 1.5f); } g[i] = make_float4(f[0], f[1], f[2], 1);
}
void wildKin(int w, int h, const float4* raw, const float4* dif, float4* x, void* tmp, float trust) {
  const int W = (w + 7) / 8, H = (h + 7) / 8, n = (W * H + 255) / 256; float4* g = (float4*)tmp; WTile* t = (WTile*)(g + W * H); WKin* c = (WKin*)(t + W * H); cudaMemsetAsync(c, 0, sizeof(WKin) * KN * KB);
  kwbTile<<<n, 256>>>(w, h, raw, dif, x, t); kwKinSum<<<n, 256>>>(W, H, t, c); kwKinGain<<<n, 256>>>(W, H, t, c, g, trust); kwbUse<<<(w * h + 255) / 256, 256>>>(w, h, 8, g, x);
}
size_t wildBackSize(int w, int h, int low) { return (size_t)((w + low - 1) / low) * ((h + low - 1) / low) * (sizeof(WBlock) + 16) + (size_t)((w + 7) / 8) * ((h + 7) / 8) * sizeof(WTile) + sizeof(WKin) * KN * KB; }
// Small blocks need far clearer evidence: light that comes in rare bright rays leaves most of them without one, so they look calm and too bright (taken down: a dark dot), and a few with two or three (a pale dot). What they do not get here comes back through the larger blocks and the classes.
void wildBack(int w, int h, const float4* raw, const float4* dif, float4* x, void* tmp, float most, int low, float trust, float sure8, float sure16) {
  float4* g = (float4*)tmp; WBlock* B = (WBlock*)(g + (size_t)((w + low - 1) / low) * ((h + low - 1) / low)); for (int b = 64; b >= low; b /= 2) { const int W = (w + b - 1) / b, H = (h + b - 1) / b, n = (W * H + 255) / 256; if (W < 2 || H < 2) continue; wbDown(w, h, b, raw, dif, x, B, (WTile*)(B + (size_t)((w + low - 1) / low) * ((h + low - 1) / low))); kwbGain<<<n, 256>>>(W, H, B, g, most, trust * (b < 16 ? sure8 : b < 32 ? sure16 : 1.f)); kwbUse<<<(w * h + 255) / 256, 256>>>(w, h, b, g, x); }
}

// The network sees the picture mirrored as well: its mistakes differ, the average of all answers is better than each (self-ensemble, Timofte, Rothe, Van Gool 2016).
__global__ void kwFlip(int w, int h, const float4* a, float4* o, int m) { KI; if (i >= (uint32_t)(w * h)) return; const int x = i % w, y = i / w, X = m & 1 ? w - 1 - x : x, Y = m & 2 ? h - 1 - y : y; o[i] = a[(size_t)Y * w + X]; }
void wildFlip(int w, int h, const float4* a, float4* o, int m) { kwFlip<<<(w * h + 255) / 256, 256>>>(w, h, a, o, m); }
__global__ void kwMean(int w, int h, float4* o, const float4* a, int m, float k) { KI; if (i >= (uint32_t)(w * h)) return; const int x = i % w, y = i / w, X = m & 1 ? w - 1 - x : x, Y = m & 2 ? h - 1 - y : y; const float4 v = a[(size_t)Y * w + X]; o[i] = make_float4(o[i].x * k + v.x, o[i].y * k + v.y, o[i].z * k + v.z, 1); }
void wildMean(int w, int h, float4* o, const float4* a, int m, float k) { kwMean<<<(w * h + 255) / 256, 256>>>(w, h, o, a, m, k); }
__global__ void kwScale(int n, float4* o, float k) { KI; if (i >= (uint32_t)n) return; o[i].x *= k; o[i].y *= k; o[i].z *= k; }
void wildScale(int n, float4* o, float k) { kwScale<<<(n + 255) / 256, 256>>>(n, o, k); }
// Light divided by what the surface gives back is smoother than the picture; its own colour comes back afterwards, sharp.
__global__ void kwDemod(int n, float4* c, float4* a, bool back, float e) { KI; if (i >= (uint32_t)n) return; const float4 q = a[i]; const float x = q.x + e, y = q.y + e, z = q.z + e; if (back) { c[i].x *= x; c[i].y *= y; c[i].z *= z; } else { c[i].x /= x; c[i].y /= y; c[i].z /= z; } }
void wildDemod(int n, float4* c, float4* a, bool back, float e) { kwDemod<<<(n + 255) / 256, 256>>>(n, c, a, back, e); }
// ---- haze by need: rays for haze cells by how much of the picture lies behind them. A cell's error is spread over its neighbours when the haze is smoothed, so the neighbours count too
__global__ void kwHazeNeed(int n, int nz, int nl, const float* w, float* q, double* sum) {
  KI; if (i >= (uint32_t)(n * n * nz * nl)) return; const int x = i % n, y = i / n % n, z = i / (n * n), l = z / nz; float s = 0; for (int c = -1; c <= 1; c++) for (int b = -1; b <= 1; b++) for (int a = -1; a <= 1; a++) { const int X = x + a, Y = y + b, Z = z + c; if (X < 0 || Y < 0 || X >= n || Y >= n || Z < l * nz || Z >= (l + 1) * nz) continue; s += w[((size_t)Z * n + Y) * n + X] * ((2 - abs(a)) * (2 - abs(b)) * (2 - abs(c)) / 64.f); }
  q[i] = sqrtf(s); if (s > 0) { atomicAdd(sum, (double)q[i]); atomicAdd(sum + 1, 1.); }
}
__global__ void kwHazePlan(uint32_t n, const float* q, const double* sum, float rays, uint32_t* list, uint32_t cap, uint32_t* cnt) {
  KI; if (i >= n) return; uint32_t m = 1; const bool seen = q[i] > 0; if (seen) m = min(max((int)(rays * q[i] * sum[1] / sum[0] / 8 + kwRnd(i * 2654435761u)), 1), 63); const uint32_t at = atomicAdd(cnt, m); for (uint32_t k = 0; k < m; k++) if (at + k < cap) list[at + k] = i | (seen ? k : 63u) << 20 | (m - 1) << 26;
}
uint32_t wildHaze(int n, int nz, int nl, const float* w, float* q, double* sum, float rays, uint32_t* list, uint32_t cap, uint32_t* cnt, double* seen) {
  const int N = n * n * nz * nl; cudaMemsetAsync(sum, 0, 16); cudaMemsetAsync(cnt, 0, 4); kwHazeNeed<<<(N + 255) / 256, 256>>>(n, nz, nl, w, q, sum); kwHazePlan<<<(N + 255) / 256, 256>>>(N, q, sum, rays, list, cap, cnt); uint32_t c; cudaMemcpy(&c, cnt, 4, cudaMemcpyDeviceToHost); double s[2]; cudaMemcpy(s, sum, 16, cudaMemcpyDeviceToHost); *seen = s[1]; return c < cap ? c : cap;
}
