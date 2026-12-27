// Which lamps are drawn from the list, and which pixels get more looks (live_cam.cuh)
#include "shared.h"
#include <cstdio>
#define DEV static __device__ __forceinline__
DEV float dt(float3 a, float3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
__global__ void kLampList(Params P, uint32_t* list, uint32_t* n) {
  const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= (uint32_t)P.nflames) return; const WLight& w = P.wl[i]; if (!(w.phi > 0)) return; const float3 q = make_float3(w.c.x - P.cam.o.x, w.c.y - P.cam.o.y, w.c.z - P.cam.o.z); const float z = dt(q, P.lcz), e = P.ln[P.lleaf[i]].r * P.lcpf; if (!(z > 0 && e < P.lcthr * z)) return;
  const float x = dt(q, P.lcax) / z + P.lcox, y = dt(q, P.lcay) / z + P.lcoy, m = 2 + 2 * e / z; if (x < -m || y < -m || x > P.w + m || y > P.h + m) return; list[atomicAdd(n, 1u)] = i;
}
uint32_t lampList(const Params& P, uint32_t* list, uint32_t* cnt) { cudaMemsetAsync(cnt, 0, 4); kLampList<<<(P.nflames + 255) / 256, 256>>>(P, list, cnt); uint32_t n; cudaMemcpy(&n, cnt, 4, cudaMemcpyDeviceToHost); return n; }
// The display curve of kit/tone.py for grey, and how steep it is: an error counts as much as it can be seen
DEV float shown(float l) { float v = fminf(fmaxf((log2f(fmaxf(l, 1e-10f)) + 12.47393f) / 16.5f, 0.f), 1.f); const float v2 = v * v, v4 = v2 * v2; v = 15.5f * v4 * v2 - 40.14f * v4 * v + 31.96f * v4 - 6.868f * v2 * v + .4298f * v2 + .1191f * v - .00232f; return powf(fmaxf(v, 0.f), 1.22f); }
DEV float steep(float l) { l = fmaxf(l, 1e-4f); return (shown(l * 1.1f) - shown(l / 1.1f)) / (l * (1.1f - 1 / 1.1f)); }
// How much a pixel would gain from another look: how far its looks scatter, as seen on the screen. Taken from the pixels around it only and never from its own looks: a pixel that decides by its own luck when to stop would come out too dark.
__global__ void kNeed(int w, int h, const float4* acc, const float4* nrm, float* out, int R, float own, float lift, float pw, float cost, const float* went) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= w * h) return; const int x = i % w, y = i / w; float v = 0, m = 0, a = 0, go = 0; for (int c = -R; c <= R; c++) for (int b = -R; b <= R; b++) { const int X = x + b, Y = y + c; if (X < 0 || Y < 0 || X >= w || Y >= h) continue; const float4 q = acc[(size_t)Y * w + X]; const float n = q.w; if (!(n > 1)) continue; const float g = b || c ? expf(-(b * b + c * c) * 1.5f / (R * R)) : own, l = (.2126f * q.x + .7152f * q.y + .0722f * q.z) / n; v += g * fmaxf(nrm[(size_t)Y * w + X].w / n - l * l, 0.f) * n / (n - 1); m += g * l; a += g; go += g * went[(size_t)Y * w + X] / n; }
  if (!(a > 0)) { out[i] = 0; return; } v /= a; m /= a; const float q = steep(m + lift); out[i] = powf(v * q * q / (1 + cost * go / a), .5f * pw);      // cost: how much dearer a path that goes on is than a look
}
// want = scale x need, at least lo and at most hi looks in all. Sums for 32 scales at once, to find the one that spends the budget
__global__ void kWant(int n, const float* e, const float4* acc, float s0, float lo, float hi, double* sum) { const int i = blockIdx.x * blockDim.x + threadIdx.x; double s[32] = {}; for (int k = i; k < n; k += gridDim.x * blockDim.x) { float q = s0; const float have = acc[k].w; for (int j = 0; j < 32; j++, q *= 1.5f) s[j] += fmaxf(fminf(fmaxf(e[k] * q, lo), hi) - have, 0.f); } for (int j = 0; j < 32; j++) atomicAdd(sum + j, s[j]); }
__global__ void kPlan(int n, const float* e, const float4* acc, float s, float lo, float hi, int unit, uint32_t seed, uint32_t* list, uint32_t cap, uint32_t* cnt, uint32_t* have) {
  const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= (uint32_t)n) return; have[i] = (uint32_t)acc[i].w; uint32_t q = i * 747796405u + seed; q = ((q >> ((q >> 28) + 4)) ^ q) * 277803737u; q ^= q >> 22; const int k = min((int)(fmaxf(fminf(fmaxf(e[i] * s, lo), hi) - acc[i].w, 0.f) / unit + (q >> 8) / 16777216.f), 511); if (k <= 0) return; const uint32_t at = atomicAdd(cnt, (uint32_t)k); for (int j = 0; j < k; j++) if (at + j < cap) list[at + j] = i | (uint32_t)j << 23;
}
uint32_t camPlan(int w, int h, const float4* acc, const float4* nrm, float* e, double* sum, double looks, float lo, float hi, int R, float own, float lift, float pw, float cost, const float* went, int unit, uint32_t seed, uint32_t* list, uint32_t cap, uint32_t* cnt, uint32_t* have) {
  const int n = w * h, g = (n + 255) / 256; kNeed<<<g, 256>>>(w, h, acc, nrm, e, R, own, lift, pw, cost, went); double s[32]; float s0 = 1e-2f; cudaMemsetAsync(sum, 0, 256); kWant<<<64, 256>>>(n, e, acc, s0, lo, hi, sum); cudaMemcpy(s, sum, 256, cudaMemcpyDeviceToHost); if (!(s[31] > 0)) return 0; int j = 0; while (j < 31 && s[j] < looks) j++;
  float sc = s0; for (int i = 0; i < j; i++) sc *= 1.5f; if (j > 0 && s[j] > s[j - 1]) { const double f = (looks - s[j - 1]) / (s[j] - s[j - 1]); sc = sc / 1.5f * (1 + .5f * (float)fmin(fmax(f, 0.), 1.)); }
  cudaMemsetAsync(cnt, 0, 4); kPlan<<<g, 256>>>(n, e, acc, sc, lo, hi, unit, seed, list, cap, cnt, have); uint32_t m; cudaMemcpy(&m, cnt, 4, cudaMemcpyDeviceToHost); return m < cap ? m : cap;
}
// Light split into colours by glass arrives one wavelength per path, so a few looks give the right brightness long before the right colour. Each pixel keeps the brightness of its split light and takes the colour from the split light around it;
// and where only a few paths speak for the whole neighbourhood, their colour is luck: it then counts for less against the same light without the split (need: how many paths make the two count the same).
__global__ void kCamChroma(int w, int h, const float4* acc, const float4* sp, const float4* wt, float4* out, int R, float need) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= w * h) return; float4 c = acc[i]; const float4 s = sp[i]; out[i] = c; if (!(s.w > 0)) return; const int x = i % w, y = i / w; float t[3] = {}, u[3] = {}, tw = 0, q2 = 0, mean = 0, n = 0;
  for (int pass = 0; pass < 2; pass++) { for (int b = -R; b <= R; b++) for (int a = -R; a <= R; a++) { const int X = x + a, Y = y + b; if (X < 0 || Y < 0 || X >= w || Y >= h || a * a + b * b > R * R + 1) continue; const size_t j = (size_t)Y * w + X; const float4 q = sp[j]; if (!(q.w > 0)) continue; const float k = 1 / fmaxf(acc[j].w, 1.f); if (!pass) { mean += q.w * k; n += 1; continue; }
    const float g = expf(-2.f * (a * a + b * b) / (R * R + .01f)) * k * fminf(1.f, 1.2f * mean / fmaxf(q.w * k, 1e-9f)); const float4 v = wt[j]; t[0] += q.x * g; t[1] += q.y * g; t[2] += q.z * g; u[0] += v.x * g; u[1] += v.y * g; u[2] += v.z * g; tw += q.w * g; q2 += v.w * g * g; } if (!pass) mean /= n; }
  if (!(tw > 0)) return; const float many = tw * tw / fmaxf(q2, 1e-20f), m = many / (many + need), k = s.w / tw; c.x += (t[0] * m + u[0] * (1 - m)) * k - s.x; c.y += (t[1] * m + u[1] * (1 - m)) * k - s.y; c.z += (t[2] * m + u[2] * (1 - m)) * k - s.z; out[i] = c;
}
void camChroma(int w, int h, float4* acc, const float4* sp, const float4* wt, float4* tmp, int R, float need) { kCamChroma<<<(w * h + 255) / 256, 256>>>(w, h, acc, sp, wt, tmp, R, need); cudaMemcpyAsync(acc, tmp, (size_t)w * h * 16, cudaMemcpyDeviceToDevice, 0); }
__global__ void kAddLamps(int n, const float4* l, float4* x, int sums) { const int i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= n) return; const float k = sums ? x[i].w : 1.f; x[i].x += l[i].x * k; x[i].y += l[i].y * k; x[i].z += l[i].z * k; }
void addLamps(int n, const float4* l, float4* x, int sums) { kAddLamps<<<(n + 255) / 256, 256>>>(n, l, x, sums); }
