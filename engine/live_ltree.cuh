// The wide light tree, ray program side (live_ltree.h): included by common.cuh in place of the walk with two children.
// How much a group of lamps matters here: a cheap measure that is zero in exactly the same places as the exact one. cos(a - b) with sin b = su is bounded by cos a + su, which saves the roots. The way down (lwPick) and the way
// up (lwProb) use the same numbers, so the light stays right on average. Nothing is picked out of an array by a computed index: that would push the array out of the registers into slow memory.
// u0 >= 0: belongs to a set of evenly spread numbers; it is used until its digits run out, so that the evenness reaches down to single lamps.
// reach (wildReach in live_wild.h): how much of a group's light gets farther than 2, 8, 32, 128, 512, 2048 m before it meets something solid (from 128 m on: of what leaves nearly level, for that is where far places are), as powers of 2, thirds of a step, 5 bits each.
// Lamps in closed rooms, under ceilings, behind the next house count for little from afar. Only the choice uses it, and nobody's chance becomes zero.
FN float lpReach(uint e, float d) {
  const float x = fminf(fmaxf(__log2f(fmaxf(d, 1e-3f)) * .5f + .5f, 0.f), 5.999f); const int i = (int)x; const unsigned long long v = (unsigned long long)e << 5; const float a = (float)((uint)(v >> (5 * i)) & 31u), b = (float)((uint)(v >> (5 * i + 5)) & 31u); return exp2f((a + (b - a) * (x - i)) * (-1 / 3.f));
}
FN float lpWorth(const LPack& q, int i, float3 y, const float3* nn, const Lobe* lb, uint e) {
  if (!q.phi[i]) return 0; const float3 d = f3(q.c[i][0], q.c[i][1], q.c[i][2]) * q.step - y; const float R = q.c[i][3] * q.step, d2 = dot(d, d), rl = rsqrtf(fmaxf(d2, 1e-12f)), su = R * rl; float f = q.phi[i]; if (e != ~0u) f *= fmaxf(lpReach(e, fmaxf(d2 * rl - R, 0.f)), P.wd.reachlo);
  if (su < 1) {
    const float3 w = d * rl; if (q.ax[i][3] > -128) { const float co = q.ax[i][3] * (1.f / 127.f), c = -dot(f3(q.ax[i][0], q.ax[i][1], q.ax[i][2]), w) * (1.f / 127.f); if (c < co) { const float t = c * co + sqrtf(fmaxf((1 - c * c) * (1 - co * co), 0.f)) + su; if (t <= 0) return 0; f *= fminf(t, 1.f); } }
    if (nn) f *= fminf(fmaxf(dot(*nn, w) + su, .02f), 1.f);
    if (lb) { const float3 h = lb->wo + w; const float hz = dot(h, lb->n), dl = su * (1 + .4143f * su * su), zz = hz + dl; if (zz <= 0) return 0; const float t = fmaxf(sqrtf(fmaxf(dot(h, h) - hz * hz, 0.f)) - dl, 0.f), a2 = lb->al * lb->al * zz * zz, g = a2 / (a2 + t * t); f *= g * g + 1e-6f; }
  }
  return f / fmaxf(d2, R * R * .25f + 1e-6f);
}
FN uint4 lpReachOf(uint i) { return P.wd.reach ? P.wd.reach[i] : make_uint4(~0u, ~0u, ~0u, ~0u); }
#define RK(e, k) ((k) == 0 ? (e).x : (k) == 1 ? (e).y : (k) == 2 ? (e).z : (e).w)
FN LPack lpRead(uint i) { LPack q; const float4* a = (const float4*)(P.lp + i); float4* b = (float4*)&q; for (int k = 0; k < 4; k++) b[k] = a[k]; return q; }
FN int lwPick(float3 x, Rng& r, const float3* nn, float& pr, const Lobe* lb, float u0) {
  uint i = 0; pr = 1; const bool even = u0 >= 0; float u = even ? u0 : rnd(r), left = 1; for (int d = 0; d < 48; d++) {
    const LPack q = lpRead(i); const uint4 e = lpReachOf(i); const float3 y = x - q.o; float w[4], s = 0; for (int k = 0; k < 4; k++) s += w[k] = lpWorth(q, k, y, nn, lb, RK(e, k)); if (!(s > 0)) return -1;
    u *= s; int k = 0; float wk = 0; bool on = true; for (int j = 0; j < 4; j++) { const float v = w[j]; const bool here = on && v > 0; if (here) { k = j; wk = v; if (u < v) on = false; else if (j < 3) u -= v; } } if (on) u = wk; const float z = wk / s; u = fminf(fmaxf(u / wk, 0.f), .9999999f); pr *= z; const uint m = q.base >> 28, before = __popc(m & ((1u << k) - 1)); if (!(m >> k & 1)) return P.lpm[q.lbase + k - before]; i = (q.base & 0xfffffffu) + before; left *= z; if (left < 2e-4f) { u = rnd(r); left = 1; } }
  return -1;
}
FN float lwProb(uint light, float3 x, const float3* nn, const Lobe* lb) {
  uint i = P.lpl[light]; float pr = 1; for (int d = 0; i != ~0u && d < 48; d++) { const LPack q = lpRead(i >> 2); const uint4 e = lpReachOf(i >> 2); const float3 y = x - q.o; float s = 0, me = 0; for (int k = 0; k < 4; k++) { const float w = lpWorth(q, k, y, nn, lb, RK(e, k)); s += w; if (k == (int)(i & 3)) me = w; } if (!(s > 0)) return 0; pr *= me / s; i = P.lpu[i >> 2]; } return pr;
}
