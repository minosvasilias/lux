// The camera pass: everything view dependent, reading the world-space caches. One call of `segment` follows a path for one ray, so a thread
// can begin its next sample as soon as a path ends instead of waiting for its neighbours' long glass paths.
#pragma once
#include "fast.cuh"
// One branch of a path through glass that still has to be followed (see glassComb).
struct Branch { float3 o, d, T, sig; float path, cone, a, s, u, w; int depth, k; uint side; bool rough; };
#define NBRANCH 4
struct Path { float a, s, w; int k, nb; Branch* br; float fd, pb, u, uw, qt, lS; int tile; bool straight; float3 lx, ln; Lobe lb; float3 o, d, Lw, wl, L, T, sig, alb, nrm, X; float path, cone, t0, lam, fcut; float4 q; uint si, sd; int depth, dim; uint side, px; bool sunB, flameB, first, rough, hit, more; int mode; float3 so, sr, sf; float st, s0; };      // mode: 0 the path itself, 1 a shadow ray against everything solid, 2 the same ray through glass and water; so, sr, st: that ray, sf: the light it carries
FN float specAlb(float c, float a) { float x = sat(c) * 15, y = sat(a) * 15; int i = min((int)x, 14), j = min((int)y, 14); x -= i; y -= j; const float* t = P.specLut + j * 16 + i; return (t[0] * (1 - x) + t[1] * x) * (1 - y) + (t[16] * (1 - x) + t[17] * x) * y; }
// The samples of a pixel share out everything they choose evenly: place in the pixel, wavelength, then reflection or refraction at each surface, highlight and sun directions, in the order
// they come up. Sobol points, scrambled anew for every pixel and every four choices (Burley 2020); after P.qdims choices plain random numbers have to do.
FN uint scram(uint x, uint s) { x = __brev(x); x += s; x ^= x * 0x6c50b47cu; x ^= x * 0xb82f1e52u; x ^= x * 0xc7afe638u; x ^= x * 0x8d22f6e6u; return __brev(x); }
#ifndef SOB
#define SOB 1
#endif
#ifndef CUT
#define CUT 0      // profiling: leave out parts of the camera pass
#endif
#if SOB
// Two pairs instead of one set of four: the second coordinate of the Sobol sequence is the bit-reversed first one times Pascal's triangle, which five shifts can do (Ahmed 2024).
FN uint pascal(uint v) { v ^= v << 16; v ^= (v & 0x00ff00ffu) << 8; v ^= (v & 0x0f0f0f0fu) << 4; v ^= (v & 0x33333333u) << 2; v ^= (v & 0x55555555u) << 1; return v; }
FN4 float4 sobol4(uint i, uint s) {
  const uint a = scram(i, s) & 0xffffu, b = scram(i, s ^ 0x5bd1e995u) & 0xffffu; const float k = 1 / 16777216.f;
  return make_float4((scram(__brev(a), hashu(s)) >> 8) * k, (scram(pascal(__brev(a)), hashu(s + 1)) >> 8) * k, (scram(__brev(b), hashu(s + 2)) >> 8) * k, (scram(pascal(__brev(b)), hashu(s + 3)) >> 8) * k);
}
#else
FN4 float4 sobol4(uint i, uint s) {
  static const uint D[3][16] = {{0x80000000u, 0xc0000000u, 0xa0000000u, 0xf0000000u, 0x88000000u, 0xcc000000u, 0xaa000000u, 0xff000000u, 0x80800000u, 0xc0c00000u, 0xa0a00000u, 0xf0f00000u, 0x88880000u, 0xcccc0000u, 0xaaaa0000u, 0xffff0000u}, {0x80000000u, 0xc0000000u, 0x60000000u, 0x90000000u, 0xe8000000u, 0x5c000000u, 0x8e000000u, 0xc5000000u, 0x68800000u, 0x9cc00000u, 0xee600000u, 0x55900000u, 0x80680000u, 0xc09c0000u, 0x60ee0000u, 0x90550000u}, {0x80000000u, 0xc0000000u, 0x20000000u, 0x50000000u, 0xf8000000u, 0x74000000u, 0xa2000000u, 0x93000000u, 0xd8800000u, 0x25400000u, 0x59e00000u, 0xe6d00000u, 0x78080000u, 0xb40c0000u, 0x82020000u, 0xc3050000u}};
  i = scram(i, s) & 0xffffu; uint x[4] = {__brev(i), 0, 0, 0}; for (int b = 0; b < 16; b++) if (i >> b & 1) for (int d = 0; d < 3; d++) x[d + 1] ^= D[d][b];
  return make_float4((scram(x[0], hashu(s)) >> 8) / 16777216.f, (scram(x[1], hashu(s + 1)) >> 8) / 16777216.f, (scram(x[2], hashu(s + 2)) >> 8) / 16777216.f, (scram(x[3], hashu(s + 3)) >> 8) / 16777216.f);
}
#endif
FN float pick(Path& p, Rng& r) { if (p.dim >= P.qdims) return rnd(r); const int k = p.dim++ & 3; if (!k) p.q = sobol4(p.si, p.sd + (p.dim >> 2) * 0x9e3779b9u); return ((const float*)&p.q)[k]; }
FN bool fork(Path& p, Rng& r, float q) { return fork(p.u, p.uw, r, q); }
FN void begin(Path& p, uint x, uint y, Rng& r, uint sd, int i, float w) { p.si = i; p.sd = sd; p.dim = 3; p.q = sobol4(i, sd); const float u = p.q.z + w; p.lam = -(u - floorf(u)); p.u = p.q.w; p.uw = 1; p.tile = -1; p.straight = true; p.k = 0; p.nb = -1; p.w = 1; if (P.even) cameraRayAt(x, y, p.q.x, p.q.y, p.o, p.d); else cameraRay(x, y, r, p.o, p.d); p.mode = 0; p.L = p.sig = p.alb = p.nrm = f3(0.f); p.T = f3(1.f); p.path = p.fcut = p.fd = 0; p.cone = P.pixAngle; p.depth = 0; p.side = 0; p.px = y * P.w + x; p.sunB = p.flameB = p.first = true; p.rough = p.hit = false; p.X = f3(0.f); p.t0 = 0;
}
// Shadow rays that could only change the pixel by a small share of what it already has are traced at random and weighted up.
FN float worth(float3 f, float3 L) { float q = maxc(f) / (P.nee * maxc(L) + 1e-3f); return q > 1e-3f ? fminf(q, 1.f) : 0.f; }
// One ray per call, whatever it is for. The threads of a group must wait for each other at every trace instruction, so there is only this one: a few shadow rays traced from the middle of the
// shading code used to hold up everybody else (18 million of them cost as much as 80 million path steps).
FN void shadowRay(Path& p, Rng& r, float3 o, float3 d, float t, float3 f) {      // ask for a shadow ray. A second one replaces the first at even odds, and then counts double
  if (p.mode) { f *= 2; if (rnd(r) < .5f) { p.sf *= 2; return; } } p.mode = 1; p.so = o; p.sr = d; p.st = t; p.sf = f;
}
#ifdef INST
// Lights for the highlights of a block of pixels. Its pixels ask the same question, which few of a million lamps shine in this wet street, so it is answered once: 256 trips down the light tree from eight points
// of the block find the candidates, the 32 brightest are kept, and rays from the eight points test which of them can be seen at all. The pixels then choose from the list, knowing each lamp's highlight at their
// own place. Everything not on the list is still found by the tree and by reflected rays, so nothing is missing on average.
FN bool listed(const TileL& t, uint light) { const uint q = P.lleaf[light]; for (uint i = 0; i < t.n; i++) if (t.id[i] == q) return true; return false; }
FN float seen(uint m, float fx, float fy) { float a = 0, b = 0; for (int i = 0; i < 8; i++) { const float dx = fx - (2 * (i & 3) + 1), dy = fy - (4 * (i >> 2) + 2), w = 1 / (dx * dx + dy * dy + 1.5f); b += w; if (m >> i & 1) a += w; } return a / b; }
extern "C" __global__ void __raygen__tiles() {
  const uint3 li = optixGetLaunchIndex(); const uint ti = li.y * P.tlw + li.x; TileL& T = P.tl[ti]; T.n = 0; T.tree = 1; Rng r = seed(ti, P.frame, 77); float3 ap[8], ag[8]; Lobe al[8]; int who[8], m = 0;
  for (int i = 0; i < 8; i++) {
    float3 o, d; cameraRayAt(min(li.x * 8 + 2 * (i & 3) + 1, (uint)P.w - 1), min(li.y * 8 + 4 * (i >> 2) + 2, (uint)P.h - 1), 0.f, 0.f, o, d); float path = 0;
    for (int k = 0; k < 8; k++) { Hit h; if (!trace(0, o, d, 0.f, FARR, h, 0)) break; path += h.t; const Material& q = P.mats[h.mat]; Surf s; surface(h, o, d, q, P.pixAngle * path * P.lodk, s); if (q.kind == PANE || q.kind == WATER) { o = off(s, d); continue; }
      const float a0 = s.r0 * s.r0; if ((q.kind == METAL || q.kind == DIEL) && a0 > .005f) { ap[m] = s.p; ag[m] = s.ns; al[m] = {-d, s.nv, s.rough * s.rough, 0}; who[m++] = i; } break; }
  }
  if (!m) return; float w[32], total = 0; uint n = 0; const int N = 256;
  for (int i = 0; i < N; i++) {
    const int a = i % m; float pr; const int l = lightPick(ap[a], r, ag + a, pr, al + a); if (l < 0) continue; const uint id = P.lleaf[l]; const LNode& q = P.ln[id]; total += lnWorth(q, ap[a], ag + a, al + a) / (pr * N);
    bool old = false; for (uint j = 0; j < n && !old; j++) old = T.id[j] == id; if (old) continue; float e = 0; int wide = 0; for (int j = 0; j < m; j++) { e += lnWorth(q, ap[j], ag + j, al + j); if (P.wl[l].rad > P.tlw2 * al[j].al * len(q.c - ap[j])) wide++; } e /= m; if (2 * wide > m) continue;
    if (n < 32) { w[n] = e; T.id[n++] = id; } else { int lo = 0; for (int j = 1; j < 32; j++) if (w[j] < w[lo]) lo = j; if (e > w[lo]) { w[lo] = e; T.id[lo] = id; } }
  }
  float all = 0, vis = 0; for (uint j = 0; j < n; j++) all += w[j]; uint k = 0; const float rest = fmaxf(total - all, .02f * total);
  for (uint j = 0; j < n; j++) { if (w[j] < 1e-3f * all) { continue; } const LNode& q = P.ln[T.id[j]]; const float rad = P.wl[q.light].rad; uint b = 0; for (int i = 0; i < m; i++) { const float3 v = q.c - ap[i]; const float t = len(v), z = t - fminf(rad * 1.5f, .5f * t); if (!blocked(ap[i] + ag[i] * (lift(ap[i], ag[i]) + 2e-6f * t), v / t, TSTOP(z, ap[i]))) b |= 1u << i; } const float share = (float)__popc(b) / m;
    uint bm = 0; for (int i = 0; i < 8; i++) { int c = 0; for (int z = 1; z < m; z++) if (abs((who[z] & 3) - (i & 3)) + 2 * abs((who[z] >> 2) - (i >> 2)) < abs((who[c] & 3) - (i & 3)) + 2 * abs((who[c] >> 2) - (i >> 2))) c = z; if (b >> c & 1) bm |= 1u << i; }      // points that saw no shiny surface take over the answer of the nearest one that did
    vis += w[j] * share; T.id[k] = T.id[j]; T.m[k++] = bm; }
  T.n = k; T.tree = k ? fminf(fmaxf(P.tlq * rest / (P.tlq * rest + vis + 1e-20f), .1f), .9f) : 1.f;
}
// A shadow ray for the highlight, to a lamp from the block's list or, with probability qt, to one from the tree. pd: its density, to weigh it against the reflected ray. The samples of a pixel share out the
// list and the places on the lamps evenly (Sobol).
FN float tileWorth(const TileL& T, uint i, float fx, float fy, float3 x, const float3* nn, const Lobe* lb) { return lnWorth(P.ln[T.id[i]], x, nn, lb) * (seen(T.m[i], fx, fy) + .03f); }
FN bool tileSample(const TileL& T, uint px, float3 x, Rng& r, float4 u, float3& wi, float& t, float3& lw, const float3* nn, const Lobe* lb, float& pd, float& qt, float& S) {
  float s[32]; S = 0; const float fx = (px % P.w & 7) + .5f, fy = (px / P.w & 7) + .5f; const uint n = T.n; for (uint i = 0; i < n; i++) s[i] = S += tileWorth(T, i, fx, fy, x, nn, lb);
  qt = S > 0 ? T.tree : 1.f; const float3 at = f3(u.y, u.z, u.w); if (u.x < qt) { float pr; const int l = lightPick(x, r, nn, pr, lb); return l >= 0 && !listed(T, l) && lightPoint(l, pr * qt, x, r, wi, t, lw, nullptr, false, &pd, &at); }
  const float v = (u.x - qt) / (1 - qt) * S; uint i = 0; while (i < n - 1 && s[i] <= v) i++; const float pr = (s[i] - (i ? s[i - 1] : 0.f)) / S; if (!(pr > 0)) return false; return lightPoint(P.ln[T.id[i]].light, pr * (1 - qt), x, r, wi, t, lw, nullptr, false, &pd, &at);
}
FN float tileProb(const TileL& T, uint light, uint px, float3 x, const float3* nn, const Lobe* lb, float qt, float S) {      // how likely the above was to choose this light
  const uint q = P.lleaf[light]; for (uint i = 0; i < T.n; i++) if (T.id[i] == q) return S > 0 ? (1 - qt) * tileWorth(T, i, (px % P.w & 7) + .5f, (px / P.w & 7) + .5f, x, nn, lb) / S : 0.f; return qt * lightProb(light, x, nn, lb);
}
#endif
// A path that enters glass splits: k evenly spaced marks, moved by one random number, lie on a line from 0 to 1. Every surface divides its stretch of the line between reflection and refraction in proportion to
// their share of the light, and a branch is followed if a mark lies on it. So bright branches are always followed, weak ones now and then with more weight, and a pixel's samples do not all repeat the same choice.
// (The comb of neutron transport codes, Booth 1996, on the tree of reflections inside glass. On average exact.) As soon as only one mark can be left the branch goes on as an ordinary path.
FN void narrow(float& a, float& s, float& u, int& k) { if (k > 0 && s * k <= 1) { const float t = (ceilf(a * k - u) + u) / k; u = fminf(fmaxf((t - a) / fmaxf(s, 1e-12f), 0.f), .9999999f); k = 0; } }
FN bool glassComb(Path& p, const Material& m, const Surf& s, float3 wo, Rng& r) {
  float ior = m.ior; if (m.disp > 0) { float3 w = f3(1.f); const bool keep = p.lam <= 0; ior += m.disp * splitLight(p.lam, keep ? w : p.T); if (keep) p.wl = w; }
  const float eta = s.back ? 1.f / ior : ior, c = dot(s.nv, wo); if (c <= 0) return false; const float F = fresnel(c, eta), e = 1 / eta, z = 1 - e * e * (1 - c * c); const float3 R = norm(s.nv * (2 * c) - wo), B = norm(wo * -e + s.nv * (e * c - sqrtf(fmaxf(z, 0.f)))), sB = s.back ? f3(0.f) : m.sigma;
  if (p.nb < 0) { p.nb = 0; p.k = P.comb; p.a = 0; p.s = 1; p.uw = 1; }
  if (p.k <= 0) { if (fork(p, r, F)) { p.d = R; return dot(R, s.ng) > 0; } p.d = B; p.sig = sB; return dot(B, s.ng) < 0; }
  const float k = p.k, W = fmaxf(p.s, 1 / k), sr = p.s * F, m0 = p.a + sr, sb = p.s - sr, c0 = ceilf(p.a * k - p.u), c1 = ceilf(m0 * k - p.u), c2 = ceilf((p.a + p.s) * k - p.u); bool nr = c1 > c0 && dot(R, s.ng) > 0, nb = c2 > c1 && dot(B, s.ng) < 0;
  if (nr && nb && p.nb >= NBRANCH) { const float q = (c1 - c0) / (c2 - c0); if (rnd(r) < q) { nb = false; p.T *= 1 / q; } else { nr = false; p.T *= 1 / (1 - q); } }
  if (nr && nb) { Branch& b = p.br[p.nb++]; b.a = p.a; b.s = sr; b.u = p.u; b.k = p.k; const float w = fmaxf(sr, 1 / k); narrow(b.a, b.s, b.u, b.k); b.w = p.w * w / W; b.T = p.T * (w / W); b.o = off(s, R); b.d = R; b.sig = p.sig; b.path = p.path; b.cone = p.cone; b.depth = p.depth + 1; b.side = p.side; b.rough = p.rough; }
  if (nb) { const float w = fmaxf(sb, 1 / k) / W; p.a = m0; p.s = sb; p.d = B; p.sig = sB; p.T *= w; p.w *= w; } else if (nr) { const float w = fmaxf(sr, 1 / k) / W; p.s = sr; p.d = R; p.T *= w; p.w *= w; } else return false;
  narrow(p.a, p.s, p.u, p.k); return true;
}
FN bool nextBranch(Path& p) {
  if (p.nb <= 0) return false; const Branch& b = p.br[--p.nb]; p.o = b.o; p.d = b.d; p.T = b.T; p.sig = b.sig; p.path = b.path; p.cone = b.cone; p.a = b.a; p.s = b.s; p.u = b.u; p.uw = 1; p.k = b.k; p.w = b.w; p.depth = b.depth; p.side = b.side; p.rough = b.rough; p.mode = 0; p.fcut = 0; p.straight = false; p.sunB = p.flameB = SPECLIT || !p.rough; return p.depth < P.maxDepth;
}
FN bool shade(Path& p, Rng& r, const Hit& h, bool hit, bool reg) {   // false: the path is finished
  const float3 o = p.o, d = p.d, wo = -d; if (!p.depth) p.t0 = h.t; if (!reg) count(!p.depth ? 8 : p.lam > 0 ? 9 : 10);
  if (!(CUT & 1) && !reg && h.t > .15f && p.sig.x + p.sig.y + p.sig.z == 0) { float Tr; const int st = p.depth == 0 ? P.marchSteps : max(P.marchSteps >> 2, 4); p.L += p.T * march(P.vol, P.vlo, vinv(), o, d, h.t, st, rnd(r), Tr); p.T *= Tr; }
  if (!hit) { p.L += p.T * sky(d); if (p.sunB) { /* Curved glass shrinks the sun's image to a fraction of a pixel: a rare, blinding hit. Behind such glass the sun counts as a wider, equally strong but dimmer disc: found k * k times as often, still smaller than a pixel. */
    const float k = p.lam > 0 ? P.sunWide : 1.f, c = -dot(d, P.env.sunDir), t = k * P.env.sunTan; if (c > 0 && c * c * (1 + t * t) > 1) { const float3 S = p.T * sunRad(); p.L += S * (1 / (k * k)); if (P.sunx && k > 1) { p.hit = c > P.env.sunCos; p.X = S * ((p.hit ? 1.f : 0.f) - 1 / (k * k)); } } } if (p.first) p.alb = p.T; return false; }
  p.path += h.t; const Material& m = P.mats[h.mat]; p.T *= expv(p.sig * -h.t); Surf s; surface(h, o, d, m, p.cone * p.path * P.lodk, s);
#ifdef INST
  // fcut: alpha of the last shiny surface (0: none, or a mirror since), fd: way since then. Its lights are looked for twice, by aiming and by following the reflection, and each way counts in proportion to how likely it was to find them (Veach 1995).
  if (m.kind == EMIT) { if (p.flameB && !s.back) { float w = 1; if (p.fcut > 0) { float3 v0, e1, e2; worldTri(h.inst, h.prim, v0, e1, e2); const float t = p.fd + h.t, pr = p.tile >= 0 ? tileProb(P.tl[p.tile], s.light, p.px, p.lx, &p.ln, &p.lb, p.qt, p.lS) : lightProb(s.light, p.lx, &p.ln, &p.lb); w = p.pb / (p.pb + pr * t * t / (fmaxf(fabsf(dot(s.ng, d)), 1e-6f) * .5f * len(cross(e1, e2)) * P.wl[s.light].ntri)); } p.L += p.T * glowOf(m, s) * w; } if (p.first) p.alb = f3(1.f); return false; }
#endif
  if (m.kind == EMIT) { if (m.pad && p.fcut > 0 && h.t > p.fcut) return false; if (p.rough ? p.flameB && m.pad : p.flameB || !m.pad) p.L += p.T * m.color * m.strength; if (p.first) p.alb = f3(1.f); return false; }
  if (m.kind == GLASS) { if (p.lam <= 0) p.Lw = p.L; const bool on = P.comb > 1 ? glassComb(p, m, s, wo, r) : glassStep(m, s, wo, r, p.T, p.d, p.sig, p.lam, &p.wl, &p.u, &p.uw); p.straight = false; if (!on) return false; p.o = offGlass(s, p.d, p.sig, p.T); p.sunB = p.flameB = SPECLIT || !p.rough; p.fcut = 0; }
  else {
    const float al = s.rough * s.rough, a0 = s.r0 * s.r0, foot = p.path * p.cone * (p.depth ? P.foot2 : 1.f); const float F0 = coatF(m, s, wo);
    if (m.kind == WATER || m.kind == PANE) {
      if (fork(p, r, F0)) {
        float w = 1; float3 H, wi; if (al < 1e-5f) wi = mirror(s.nv, s.ng, wo); else { if (!ggxSample(s.nv, wo, al, pick(p, r), pick(p, r), wi, w, H)) return false; if (dot(wi, s.ng) <= 0) wi = norm(wi - s.ng * (2 * dot(wi, s.ng))); }
        p.T *= w; p.d = wi; p.o = off(s, wi); p.straight = false; p.sunB = p.flameB = SPECLIT || !p.rough; p.fcut = 0;
      } else {
#ifdef INST
        p.fd += h.t;
#else
        if (p.fcut > 0) p.fcut = fmaxf(p.fcut - h.t, 1e-6f);
#endif
             // straight on: the flames further away still belong to the last shiny surface's shadow rays
        p.T *= s.col; if (m.kind == WATER) p.o = off(s, d); else if (fork(p, r, m.thru)) { p.o = off(s, d); p.side ^= m.tex >= 0; }
        else {   // light diffused through the pane
          if (p.first) { p.alb = s.col; p.nrm = s.n; } const uint sd = p.side ^ (uint)(m.tex >= 0); if (reg) { fineReg(s.p, -s.ng, foot, OWN(sd, s), r, lum(p.T)); return false; }
          const int i = fineFind(s.p, -s.ng, foot, OWN(sd, s), r); float3 e = i < 0 && P.bake ? f3(0.f) : causticE(s.p, -s.ng, -s.nv, r, 0, sd);
          if (i < 0) e += coarseE(s.p, -s.ng, OWN(sd, s), r, false); else { e += cellE(P.fval[i], oct(P.fpos[(size_t)i * NPT].n), -s.ng, -s.nv); if (P.fval[i].sun > 0) { const float3 wi = sunSample(rnd(r), rnd(r)); const float c = -dot(s.nv, wi); if (c > 0) shadowRay(p, r, off(s, wi), wi, FARS, p.T * P.env.sunIrr * (c / PI)); } }
          p.L += p.T * e * (1 / PI); return false;
        }
      }
    } else {
      const bool dm = m.kind == METAL, gs = a0 > .005f, gf = a0 > .1f; 
#ifdef INST
      const float fcut = gs ? al : 0.f; const Lobe lb = {wo, s.nv, al, 0}; const float qs = dm ? 1.f : fminf(1.f, F0 * P.clampv); float qt = 1, lS = 0; const int tl = P.tl && p.straight && gs ? (int)((p.px / P.w >> 3) * P.tlw + (p.px % P.w >> 3)) : -1;
#else
      const float fcut = P.flamecut > 0 && gs && !gf && !p.rough ? P.flamecut * P.flameR / al : 0.f;
#endif
           /* a surface between mirror and rough: flames that look smaller than its highlight is wide are aimed at (further away than fcut), nearer ones are found by the reflected ray */
      const float F = dm ? 1.f : F0; const float3 kd = dm ? f3(0.f) : s.col * (1 - F); if (p.first) { p.alb = dm ? s.col : kd + f3(F); p.nrm = s.n; p.first = false; }
      const bool blur = !dm && s.r0 >= P.rspec && F < P.rspecF;   // a rough coat reflects a blurred world: take it from the light cell and stop there
      if (reg) { if (!dm) fineReg(s.p, s.ns, foot, OWN(p.side, s), r, lum(p.T * kd)); if (blur) return false; }
      else {
        Caus cq = {f3(0.f), f3(0.f), 0, f3(0.f)}; bool sunny = true; if (!dm || gf) count(p.depth ? 15 : 7); if (!(CUT & 2) && (!dm || gf)) cq = caustic(s.p, s.ns, r, 0, (uint)dm | p.side << 1); float3 H, wi; const bool direct = P.mirrorCam && p.depth == 0;
        if (direct && gs) p.L += p.T * cq.g;   // photons already know what they send to the camera
        else if (gf && !blur && maxc(cq.e) > 0) { wi = norm(cq.d); const float c = dot(s.ns, wi); if (c > .05f) { const float R = P.qwide ? fminf(len(cq.d) / fmaxf(cq.w, 1e-20f), .9999f) : 1.f, wide = P.qwide * (1 - R * R) / fmaxf(R * (3 - R * R), 1e-3f) * .5f;      // light from many directions makes a wider highlight: their spread is added to the roughness
          const float g = ggxEval(s.nv, wo, wi, fminf(sqrtf(al * al + wide), 1.f), H) / c; p.L += p.T * cq.e * (dm ? f82(s.col, m.edge, dot(wo, H)) * g : f3(F * g)); } }
        if (!dm) {
          float3 e = causticDiff(cq, s.ns, s.n), eb = f3(0.f), nb = s.n; const float co = fmaxf(dot(s.nv, wo), 0.f); if (blur) { nb = norm(s.nv + (s.nv * (2 * co) - wo) * (1 - al)); if (!direct) eb = causticDiff(cq, s.ns, nb); }
#ifdef LIVE
          if (P.flags & 4) {   // checking mode: one live gather ray instead of the fine cells
            float t; float3 lw; wi = cosDir(s.n, rnd(r), rnd(r)); if (!(P.flags & 64) && dot(wi, s.ng) > 0) { float dd; p.L += p.T * kd * gatherRay(off(s, wi), wi, p.side, r, dd) * bumpShadow(s.ns, s.n, wi); }
            if (flameSample(s.p, r, wi, t, lw)) { const float c = dot(s.n, wi); if (c > 0) p.L += p.T * kd * lw * (c / PI * bumpShadow(s.ns, s.n, wi)) * [&] { float3 d2; float t2 = t; const float3 o2 = lampFrom(s, wi, t2, d2); return segVis(o2, d2, t2); }(); }
          } else
#endif
          {
            const int i = fineFind(s.p, s.ns, foot, OWN(p.side, s), r); if (i < 0) { float3 sun; const float3 c = coarseE(s.p, s.ns, OWN(p.side, s), r, false, sun); e += c; eb += c; } else { const CellV& c = P.fval[i]; const float3 n0 = oct(P.fpos[(size_t)i * NPT].n); float fac = 1; e += cellE(c, n0, s.ns, s.n, &fac);
              if (P.diff > 0 && P.dlay) {      // the picture gets the smoothed patches; what this patch really measured, less that, goes to a layer of its own
                CellV w = P.facc[i]; if (w.n > 0) { const float z = 1 / w.n; w.vr = w.vr * z; w.vg = w.vg * z; w.vb = w.vb * z; w.inv *= z; const float3 re = p.T * kd * ((cellE(w, n0, s.ns, s.n, &fac) - cellE(c, n0, s.ns, s.n)) * (1 / PI)); if (finite3(re)) { float* o = (float*)&P.dlay[(size_t)((uint)i * 2654435761u >> 31) * P.w * P.h + p.px]; atomicAdd(o, re.x); atomicAdd(o + 1, re.y); atomicAdd(o + 2, re.z); } } }
              if (P.diff > 0) { const float q = P.diff * fminf(1.f, 4 * lum(p.T * kd) + .1f); if (rnd(r) < q) { const uint at = atomicAdd(P.dcnt, 1u); if (at < P.dcap) P.dreq[at] = {s.p, p.px, octEnc(s.ng), octEnc(s.ns), octEnc(s.n), (uint)i, p.T * kd * (1 / (PI * q)), fac}; } }
              if (blur) eb += tilt(n0, nb) * cellDir(c, nb); sunny = c.sun > 0; }
          }
          p.L += p.T * (1 / PI) * (kd * e + (F * specAlb(co, al)) * eb);
        }
        if (!(CUT & 4) && sunny) {
          wi = sunSample(pick(p, r), pick(p, r)); float3 f = f3(0.f); const float c = dot(s.n, wi); if (c > 0 && !dm) f = kd * (c / PI * bumpShadow(s.ns, s.n, wi)); if (gs) { const float g = ggxEval(s.nv, wo, wi, al, H) * glossSide(s.ns, s.nv, wi); f += dm ? f82(s.col, m.edge, dot(wo, H)) * g : f3(F * g); }
          f = p.T * f * P.env.sunIrr; const float q = worth(f, p.L); if (rnd(r) < q) count(p.depth ? 12 : 11), shadowRay(p, r, shadowFrom(s, wi), wi, FARS, f * (1 / q));
        }
        if (!(CUT & 8) && (gf || fcut > 0) && !blur) { float t; float3 lw;
#ifdef INST
          float pd; if (tl >= 0 ? tileSample(P.tl[tl], p.px, s.p, r, sobol4(p.si, p.sd ^ 0x2545f491u), wi, t, lw, &s.ns, &lb, pd, qt, lS) : flameSample(s.p, r, wi, t, lw, nullptr, false, &s.ns, &pd, &lb)) {
#else
          if (flameSample(s.p, r, wi, t, lw) && t > fcut) {
#endif
#ifdef INST
            float g = ggxEval(s.nv, wo, wi, al, H); if (g > 0) g *= pd / (pd + qs * ggxPdf(s.nv, wo, H, al)); if (dot(wi, s.ng) <= 0) g = 0;
#else
            const float g = ggxEval(s.nv, wo, wi, al, H) * glossSide(s.ns, s.nv, wi);
#endif
            const float3 f = p.T * lw * (dm ? f82(s.col, m.edge, dot(wo, H)) * g : f3(F * g)); const float q = worth(f, p.L); if (rnd(r) < q) { count(p.depth ? 14 : 13); float3 d2; const float3 o2 = lampFrom(s, wi, t, d2); shadowRay(p, r, o2, d2, t, f * (1 / q)); } } }
        if (blur) return false;
      }
      float w = 1; float3 wi, H = s.n; if (!dm) { const float q = fminf(1.f, F * P.clampv); if (!fork(p, r, q)) return false; p.T *= F / q; }
      if (al < 1e-5f) wi = mirror(s.nv, s.ng, wo); else if (!ggxSample(s.nv, wo, al, pick(p, r), pick(p, r), wi, w, H) || dot(wi, s.ng) <= 0) return false;
      if (dm) p.T *= f82(s.col, m.edge, dot(wo, H)); p.T *= w; p.d = wi; p.o = off(s, wi); p.sunB = !gs && !p.rough; p.flameB = SPECLIT || !gf && !p.rough; p.fcut = fcut;
#ifdef INST
      p.fd = 0; p.straight = false; p.tile = tl; p.qt = qt; p.lS = lS; if (gs) { p.pb = qs * ggxPdf(s.nv, wo, H, al); p.lx = s.p; p.ln = s.ns; p.lb = lb; }
#endif
      p.rough |= gf; p.cone += .25f * al;
    }
  }
  if (p.depth > 3) { const float q = fminf(maxc(f3(fabsf(p.T.x), fabsf(p.T.y), fabsf(p.T.z))) / p.w, .98f); if (rnd(r) >= q) return false; p.T *= 1 / q; }
  return ++p.depth < P.maxDepth;
}
FN32 bool segment(Path& p, Rng& r) {   // false: the path is finished
  const bool reg = P.flags & 1; const int md = p.mode; const float3 o = md ? p.so : p.o, d = md ? p.sr : p.d, wo = -d; Hit h;
  CK0(ct) TRAV(md, o, d, md == 0 ? 0.f : md == 1 ? 1e-5f : p.s0, md == 0 ? FARR : md == 1 ? fminf(TSTOP(p.st, o), FARS) : p.st, OPTIX_RAY_FLAG_DISABLE_ANYHIT | (md == 1 ? OPTIX_RAY_FLAG_TERMINATE_ON_FIRST_HIT : 0));
  const bool hit = optixHitObjectIsHit(); CK1(1 + md, ct)
#if SER & 4
  { uint k = 7; if (hit) k = P.mats[HITMAT(md)].kind; optixReorder(md ? 7 + md : k, 4); }
#endif
  if (md == 1) { if (!hit) { p.mode = 2; p.s0 = 1e-5f; p.sf *= fogT(o, d, p.st); return true; } p.mode = 0; return p.more; }
  if (hit) hitRead(h, md); else h.t = FARR;
  if (md == 2) {
    if (!hit) { p.L += p.sf; p.mode = 0; return p.more; }
    const Material& m = P.mats[h.mat]; Surf s; surface(h, o, d, m, 0, s); const float F = coatF(m, s, d); p.sf *= s.col * ((1 - F) * (m.kind == PANE ? m.thru : 1.f)); p.s0 = h.t + 1e-4f + (FARR > 1e3f ? 1e-6f * h.t : 0.f); if (maxc(p.sf) < 1e-5f) { p.mode = 0; return p.more; } return true;
  }
  CK0(cs) const bool on = shade(p, r, h, hit, reg); CK1(13, cs) if (p.mode) { p.more = on; return true; } return on;
}
struct Sum { float3 X; float hits; float3 L, alb, nrm, S, O; float s2; float3 pos; float sw; };
// A path that meets dispersive glass is followed in three wavelengths spread evenly over the spectrum, all with the same random numbers. The path itself stays white; its
// wavelength's colour is applied at the end. Where the three see the same thing the colours cancel exactly, so only real rainbows stay coloured, not the noise.
FN Sum pixel(uint x, uint y, int n, Rng r, uint sh, int i0) {
  Sum z = {f3(0.f), 0, f3(0.f), f3(0.f), f3(0.f), f3(0.f), f3(0.f), 0, f3(0.f), 0}; Path p; Branch br[NBRANCH]; p.br = br; Rng rs = r; begin(p, x, y, r, sh, i0, 0.f); float3 d0 = p.d, X = f3(0.f), Y = f3(0.f), W = f3(0.f), alb = f3(0.f), nrm = f3(0.f);
  for (int j = 0, k = 0;;) {
    if (segment(p, r) || nextBranch(p)) continue; float3 L;
    if (p.lam > 0 && p.lam < 9) {
      const float3 u = finite3(p.L) ? p.L - p.Lw : f3(0.f), v = clampf(u, P.lclamp); z.O += (u - v) * (1.f / P.nband); z.X += p.wl * p.X * (1.f / P.nband); z.hits += p.hit; X += v; Y += p.wl * v; W += p.wl; if (!k) { alb = p.alb; nrm = p.nrm; }
      if (++k < P.nband) { r = rs; begin(p, x, y, r, sh, i0 + j, (float)k / P.nband); continue; }
      const float q = 1.f / k; X *= q; const float3 S = Y * q + (f3(1.f) - W * q) * X; L = p.Lw + S; z.S += S; z.sw += fmaxf(lum(X), 0.f) + 1e-6f; k = 0; X = Y = W = f3(0.f);
    } else { const float3 u = finite3(p.L) ? p.L : f3(0.f); L = clampf(u, P.lclamp); z.O += u - L; alb = p.alb; nrm = p.nrm; }
    z.L += L; const float l = lum(L); z.s2 += l * l; z.alb += alb; z.nrm += nrm; if (!j) z.pos = P.cam.o + d0 * p.t0;
    if (++j >= n) break; rs = r; begin(p, x, y, r, sh, i0 + j, 0.f);
  }
  return z;
}
extern "C" __global__ void __raygen__camera() { CKF(0)
  uint3 i = optixGetLaunchIndex(); if ((P.flags & 1) && P.regstep > 1) { const uint q = P.regstep, f = hashu(P.frame); i.x = min(i.x * q + f % q, (uint)P.w - 1); i.y = min(i.y * q + (f >> 8) % q, (uint)P.h - 1); }      // films: one pixel in regstep^2 looks for cells, a different one every frame
  const uint k = i.y * P.w + i.x; Rng rw = seed(k, P.pseed, 98); const uint sh = rw.s; const Sum z = pixel(i.x, i.y, P.spp, seed(k, P.frame, 100), sh, P.sppBase & 0xffff); if (P.flags & 1) return; if (P.extra) P.extra[k] = make_float4(z.pos.x, z.pos.y, z.pos.z, 1);
  float4 a = P.accum[k]; P.accum[k] = make_float4(a.x + z.L.x, a.y + z.L.y, a.z + z.L.z, a.w + P.spp); if (!P.albedo) return; if (P.over) { a = P.over[k]; P.over[k] = make_float4(a.x + z.O.x, a.y + z.O.y, a.z + z.O.z, 0); } if (P.sunx) { a = P.sunx[k]; P.sunx[k] = make_float4(a.x + z.X.x, a.y + z.X.y, a.z + z.X.z, a.w + z.hits); } if (P.split && z.sw > 0) { a = P.split[k]; P.split[k] = make_float4(a.x + z.S.x, a.y + z.S.y, a.z + z.S.z, a.w + z.sw); }
  a = P.albedo[k]; P.albedo[k] = make_float4(a.x + z.alb.x, a.y + z.alb.y, a.z + z.alb.z, a.w + P.spp); a = P.normal[k]; P.normal[k] = make_float4(a.x + z.nrm.x, a.y + z.nrm.y, a.z + z.nrm.z, a.w + z.s2);
}
// Extra samples for the pixels that need them: each launch index is four samples of one listed pixel.
extern "C" __global__ void __raygen__extra() {
  const uint li = optixGetLaunchIndex().x, k = P.plist[li]; Rng r = seed(li, P.frame, 9), rw = seed(k, P.pseed, 98); const uint sh = rw.s; const Sum z = pixel(k % P.w, k / P.w, 4, r, sh, 1024 + (int)(rnd(r) * 4096) * 4);
  float* a = (float*)&P.accum[k]; atomicAdd(a, z.L.x); atomicAdd(a + 1, z.L.y); atomicAdd(a + 2, z.L.z); atomicAdd(a + 3, 4.f); if (P.over && z.O.x + z.O.y + z.O.z > 0) { a = (float*)&P.over[k]; atomicAdd(a, z.O.x); atomicAdd(a + 1, z.O.y); atomicAdd(a + 2, z.O.z); } if (P.sunx && z.X.x + z.X.y + z.X.z != 0) { a = (float*)&P.sunx[k]; atomicAdd(a, z.X.x); atomicAdd(a + 1, z.X.y); atomicAdd(a + 2, z.X.z); atomicAdd(a + 3, z.hits); } if (P.split && z.sw > 0) { a = (float*)&P.split[k]; atomicAdd(a, z.S.x); atomicAdd(a + 1, z.S.y); atomicAdd(a + 2, z.S.z); atomicAdd(a + 3, z.sw); } a = (float*)&P.albedo[k]; atomicAdd(a, z.alb.x); atomicAdd(a + 1, z.alb.y); atomicAdd(a + 2, z.alb.z); a = (float*)&P.normal[k]; atomicAdd(a, z.nrm.x); atomicAdd(a + 1, z.nrm.y); atomicAdd(a + 2, z.nrm.z); atomicAdd(a + 3, z.s2);
}
