// The camera of single pictures (cam=1, the default of mode=fast in scenes made of copies). It finds the same light as camera.cuh, with as little state and work per ray as possible. After live_paths.cuh of the live flight. Three programs:
// clamp  every lamp that looks small from here is drawn from the list of lamps: its exact place and size in the picture, a few rays ask whether it can be seen. Camera rays leave these lamps out where they look straight at them.
// cfirst looks along straight lines through a pixel (through panes and water too), lights one of the surfaces it meets, and puts paths that go on from there (mirrored, or into glass) on a list
// cnext  works through that list with one trace instruction in the loop; the card's threads are grouped anew after every ray by the kind of surface they hit
// The same two with the ending r only note which light patches the picture will ask for.
#pragma once
#include "camera.cuh"
#include <cuda_fp16.h>
#define LSIDE 0x100u
#define LSPLIT 0x200u
#define LFOUND 0x400u
FN uint cmorton(uint x) { x &= 63; x = (x | x << 4) & 0x30f; x = (x | x << 2) & 0x333; return (x | x << 1) & 0x555; }
// Choices shared out evenly over neighbouring pixels and over a pixel's samples at once: within a tile of 64 x 64 the pixels are numbered along a Z curve (Ahmed and Wonka 2020), and every sample moves the whole pattern by another point of the same kind of sequence.
struct CPat { uint m, t, s; };
FN CPat cpat(uint x, uint y, uint t) { return {cmorton(x) | cmorton(y) << 1, t, hashu(x >> 6 | (y >> 6) << 8 | (uint)P.pseed << 16)}; }
FN float2 cpat2(const CPat& q, uint k) { const uint s = hashu(q.s + k * 0x9e3779b9u), a = __brev(scram(q.m, s)), b = __brev(scram(q.t, hashu(k + 7919u))); return make_float2((scram(a ^ b, hashu(s + 1)) >> 8) * (1 / 16777216.f), (scram(pascal(a) ^ pascal(b), hashu(s + 2)) >> 8) * (1 / 16777216.f)); }
FN void cadd(float4* a, float3 v) { float* f = (float*)a; atomicAdd(f, v.x); atomicAdd(f + 1, v.y); atomicAdd(f + 2, v.z); }
FN float cstat(float3 v) { return fminf(lum(v), P.lcx); }      // brightness for the noise estimate: one blinding sample must not claim all the work
#ifndef LUX_HALVES
#define LUX_HALVES
FN uint hbits(float a) { const __half h = __float2half_rn(fminf(a, 6e4f)); return *(const unsigned short*)&h; }
FN float hun(uint v, int k) { const unsigned short q = (unsigned short)(k ? v >> 16 : v); return __half2float(*(const __half*)&q); }
#endif
FN uint hpack(float a, float b) { return hbits(a) | hbits(b) << 16; }
FN float3 splitTint(float lam) { const float a = 21.71348444564851f, N = .9707633294863183f, q = 1 / (1 + expf(-a * (lam - .5554867905834258f))), f = (lam - .38f) / .005f; const int i = (int)f; return lerp3(P.spec[i], P.spec[i + 1], f - i) * (N / (a * q * (1 - q) * .4f)); }      // the colour weight splitLight gave this wavelength
// Which lamps are drawn from the list: those that look smaller than lcthr pixels. The same question with the same numbers wherever it is asked, so every lamp is counted exactly once.
FN bool caimed(uint k) { if (!(P.lcthr > 0)) return false; const WLight& w = P.wl[k]; const float z = dot(w.c - P.cam.o, P.lcz); return z > 0 && P.ln[P.lleaf[k]].r * P.lcpf < P.lcthr * z; }
struct CP { float3 o, d, T, L; float path, cone, u, uw, lam; uint fl, px; Rng r; };      // fl: bits 0-7 surfaces met, 8 side of windows, 9 glass has split its colours (lam: which one it carries), 10 a first surface was found (albedo and normal for the denoiser), 16-31 material the ray is inside of
struct CG { float3 alb, nrm; float em; };
// What becomes of a path at a surface. ev: 0 leave it to chance, 1 it is mirrored by this pane or water, 2 it ends in light diffused by this pane (the choice was made, and paid for, by the caller). false: the path is finished.
template <bool REG> FN bool cshade(CP& p, CG& g, const Hit& h, bool hit, int ev) {
  const float3 o = p.o, d = p.d, wo = -d; const uint depth = p.fl & 255, in = p.fl >> 16; Rng& r = p.r;
  if (!REG && depth && !in && h.t > .15f) { float Tr; p.L += p.T * march(P.vol, P.vlo, f3(0.f), o, d, h.t, 2, rnd(r), Tr); p.T *= Tr; }      // (the first stretch of the way is the caller's)
  if (!hit) { p.L += p.T * sky(d); if (!(p.fl & LFOUND)) g.alb = f3(1.f); return false; }
  p.path += h.t; const Material& m = P.mats[h.mat]; if (in) p.T *= expv(P.mats[in - 1].sigma * -h.t); Surf s; surface(h, o, d, m, p.cone * p.path * P.lodk, s);
  if (m.kind == EMIT) { if (!s.back) { const float3 e = p.T * glowOf(m, s); p.L += e; g.em = lum(e); } if (!(p.fl & LFOUND)) g.alb = f3(1.f); return false; }
  if (m.kind == GLASS) {
    float ior = m.ior; if (m.disp > 0) { if (!(p.fl & LSPLIT)) { if (!REG && p.L.x + p.L.y + p.L.z > 0) cadd(P.accum + p.px, p.L); p.L = f3(0.f); p.fl |= LSPLIT; if (p.lam > 0) p.lam = -rnd(r); } float3 w; ior += m.disp * splitLight(p.lam, w); }
    const float eta = s.back ? 1.f / ior : ior, c = dot(s.nv, wo), Fr = fresnel(c, eta); if (c <= 0) return false; p.fl &= 0xffffu;
    if (fork(p.u, p.uw, r, Fr)) { p.d = norm(s.nv * (2 * c) - wo); if (dot(p.d, s.ng) <= 0) return false; if (in) p.fl |= in << 16; }
    else { const float e = 1 / eta, k = 1 - e * e * (1 - c * c); p.d = norm(wo * -e + s.nv * (e * c - sqrtf(fmaxf(k, 0.f)))); if (dot(p.d, s.ng) >= 0) return false; if (!s.back) p.fl |= (h.mat + 1) << 16; }
    p.o = off(s, p.d);
  } else {
    const float al = s.rough * s.rough, foot = p.path * p.cone, F0 = coatF(m, s, wo); const uint side = p.fl >> 8 & 1; float3 H = s.n, wi; float w = 1;
    if (m.kind == WATER || m.kind == PANE) {
      if (ev ? ev == 1 : fork(p.u, p.uw, r, F0)) { if (al < 1e-5f) wi = mirror(s.nv, s.ng, wo); else { if (!ggxSample(s.nv, wo, al, rnd(r), rnd(r), wi, w, H)) return false; if (dot(wi, s.ng) <= 0) wi = norm(wi - s.ng * (2 * dot(wi, s.ng))); } p.T *= w; p.d = wi; p.o = off(s, wi); }
      else { if (!ev) p.T *= s.col; if (!ev && (m.kind == WATER || fork(p.u, p.uw, r, m.thru))) { p.o = off(s, d); if (m.kind == PANE && m.tex >= 0) p.fl ^= LSIDE; }
        else { if (!(p.fl & LFOUND)) { g.alb = s.col; g.nrm = s.n; } const uint sd = side ^ (uint)(m.tex >= 0); if (REG) { fineReg(s.p, -s.ng, foot, OWN(sd, s), r, lum(p.T)); return false; }
          const int i = fineFind(s.p, -s.ng, foot, OWN(sd, s), r); p.L += p.T * (i < 0 ? coarseE(s.p, -s.ng, OWN(sd, s), r, false) : cellE(P.fval[i], oct(P.fpos[(size_t)i * NPT].n), -s.ng, -s.nv)) * (1 / PI); return false; } }
    } else {
      const bool dm = m.kind == METAL; const float Fr = dm ? 1.f : F0; const float3 kd = dm ? f3(0.f) : s.col * (1 - Fr); if (!(p.fl & LFOUND)) { g.alb = dm ? s.col : kd + f3(Fr); g.nrm = s.n; p.fl |= LFOUND; }
      if (!dm) {
        const bool blur = depth ? s.r0 >= P.lcr && Fr < P.lcf : s.r0 >= P.rspec && Fr < P.rspecF;      // a rough coat reflects a blurred world: take it from the light patch and stop there
        if (REG) { fineReg(s.p, s.ns, foot, OWN(side, s), r, lum(p.T * kd)); if (blur) return false; }
        else {
          const float co = fmaxf(dot(s.nv, wo), 0.f); float3 e, eb = f3(0.f), nb; if (blur) nb = norm(s.nv + (s.nv * (2 * co) - wo) * (1 - al)); const int i = fineFind(s.p, s.ns, foot, OWN(side, s), r);
          if (i < 0) { e = eb = coarseE(s.p, s.ns, OWN(side, s), r, false); } else { const CellV& c = P.fval[i]; const float3 n0 = oct(P.fpos[(size_t)i * NPT].n); e = cellE(c, n0, s.ns, s.n); if (blur) eb = tilt(n0, nb) * cellDir(c, nb); }
          p.L += p.T * (1 / PI) * (blur ? kd * e + (Fr * specAlb(co, al)) * eb : kd * e); if (blur) return false;
        }
        const float ps = fminf(1.f, Fr * (depth ? P.lcq : P.lcq0)); if (!fork(p.u, p.uw, r, ps)) return false; p.T *= Fr / ps;
      }
      if (al < 1e-5f) wi = mirror(s.nv, s.ng, wo); else if (!ggxSample(s.nv, wo, al, rnd(r), rnd(r), wi, w, H) || dot(wi, s.ng) <= 0) return false;
      if (dm) p.T *= f82(s.col, m.edge, dot(wo, H)); p.T *= w; p.d = wi; p.o = off(s, wi); p.cone += .25f * al;
    }
  }
  if ((int)depth >= P.lcrr) { const float k = fminf(maxc(p.T), .98f); if (rnd(r) >= k) return false; p.T *= 1 / k; }
  p.fl++; return (int)depth + 1 < P.maxDepth;
}
FN bool backOf(const Hit& h, float3 d) { return dot(nrmW(nMat(P.inst[h.inst]), oct(P.tris[h.prim].ng)), d) > 0; }
// spp looks through one pixel. A look goes on through panes and water to what lies behind. Lamps, sky and haze are cheap to read, so all of them count; everything else it meets (what panes mirror, light diffused in panes, the solid surface at the
// end) is a candidate, and one of them, chosen in proportion to its share, stands for all and is lit. With a list (P.plist) every launch index is a portion of looks through one listed pixel, and several threads may add to it.
// A place on the list of paths. Not one counter for all threads (it could hand out about one place per clock) but up to 64, each with its own part of the list; whoever finds a part full tries the next.
FN bool lqPlace(uint p, uint& at) { const uint room = P.lqcap / P.lqp; for (uint i = 0; i < P.lqp; i++, p++) { p &= P.lqp - 1; at = atomicAdd(P.lqn + p * 16, 1u); if (at < room) { at += p * room; return true; } } return false; }
template <bool REG> FN void cfirst() {
  const uint3 li = optixGetLaunchIndex(); const bool ls = P.plist != nullptr; const uint e0 = ls ? P.plist[li.x] : 0u, k = ls ? e0 & 0x7fffffu : li.y * P.w + li.x, x = k % P.w, y = k / P.w, base = P.sppBase + (ls ? P.lcn[k] + (e0 >> 23) * P.spp : 0u);
  float3 L = f3(0.f), alb = L, nrm = L, S = L; float s2 = 0; int gone = 0; Rng r = seed(k, base + (uint)P.pseed * 7919u, 100 + REG);
  for (int j = 0; j < P.spp; j++) {
    const CPat pt = cpat(x, y, base + j); const float2 q = cpat2(pt, 0), q2 = cpat2(pt, 1); float3 o, d, T = f3(1.f), Lj = f3(0.f); cameraRayAt(x, y, q.x, q.y, o, d); float W = 0, t0 = 0; int cev = 0; Hit ch = {}; float3 cT = f3(0.f); uint side = 0, cside = 0; float diagAl = 0;
    for (int n = 0; n < 16; n++) {
      Hit h; const bool hit = trace(0, o, d, t0, FARR, h);
      if (!REG && h.t - t0 > .15f) { float Tr; Lj += T * march(P.vol, P.vlo, f3(0.f), o + d * t0, d, h.t - t0, n ? 1 : P.lchz, n ? rnd(r) : q2.x, Tr); T *= Tr; }
      if (!hit) { Lj += T * sky(d); alb += T; break; } const Material& m = P.mats[h.mat];
      if (m.kind == EMIT) { alb += T; if (!REG && !backOf(h, d)) { const uint lt = P.il[h.inst] + P.tris[h.prim].t[1]; if (!caimed(lt)) Lj += T * m.color * moodOf(lt) * m.strength; } break; }
      auto offer = [&](float3 c, int ev) { const float w = maxc(c); W += w; if (rnd(r) * W < w) { ch = h; cT = c / fmaxf(w, 1e-20f); cev = ev; cside = side; } };
      if (m.kind != PANE && m.kind != WATER) { offer(T, 0); break; }
      Surf s; surface(h, o, d, m, 0, s); const float F0 = coatF(m, s, d); offer(T * F0, 1); T *= s.col * (1 - F0); if (m.kind == PANE) { offer(T * (1 - m.thru), 2); T *= m.thru; } if (maxc(T) < 1e-3f) break; if (m.kind == PANE && m.tex >= 0) side ^= 1; t0 = h.t + 1e-4f + 1e-6f * h.t;
    }
    if (W > 0) {
      CP p; p.r = r; p.o = P.cam.o; p.d = d; p.T = cT * W; p.L = f3(0.f); p.path = 0; p.cone = P.pixAngle; p.u = q2.y; p.uw = 1; p.lam = -cpat2(pt, 2).x; p.fl = cside << 8; p.px = k; CG g = {f3(0.f), f3(0.f), 0.f}; const bool on = cshade<REG>(p, g, ch, true, cev); if (P.lcd) { Surf s; surface(ch, P.cam.o, d, P.mats[ch.mat], 0, s); diagAl = s.rough * s.rough; } Lj += p.L; const float xs = cstat(Lj);
      if (on) { const float go = P.lcgo * maxc(p.T); if (go >= 1 || rnd(p.r) < go) { if (go < 1) p.T *= 1 / go; gone++; uint at; if (lqPlace(ls ? li.x >> 5 : (li.x >> 3) + (li.y >> 2) * 7, at)) P.lq[at] = {p.o, p.d, p.T, p.path, p.cone, p.u, p.lam, p.r.s, p.fl, k, hpack(xs, W)}; } }
      alb += g.alb * W; nrm += g.nrm * W; r = p.r; rnd(r);
    }
    if (finite3(Lj)) { const float3 c = clampf(Lj, P.lclamp); if (P.over) S += Lj - c; L += c; const float l = cstat(c); s2 += l * l; if (P.lcd) { float* q = (float*)(P.lcd + k); atomicAdd(q, l * l); if (!j) q[3] = W > 0 ? P.mats[ch.mat].kind + 1.f + 10 * (cev == 1) + 20 * (cev == 2) + 100 * min((int)(diagAl * 20), 9) : 0.f; } }
  }
  if (REG) return; if (gone) atomicAdd(P.lcp + k, (float)gone); float4 A = make_float4(alb.x, alb.y, alb.z, P.spp), N = make_float4(nrm.x, nrm.y, nrm.z, s2);
  if (ls) { cadd(P.accum + k, L); atomicAdd(&P.accum[k].w, (float)P.spp); cadd(P.albedo + k, alb); atomicAdd(&P.albedo[k].w, (float)P.spp); cadd(P.normal + k, nrm); atomicAdd(&P.normal[k].w, s2); if (P.over && S.x + S.y + S.z > 0) cadd(P.over + k, S); return; }
  float4 a = P.accum[k]; P.accum[k] = make_float4(a.x + L.x, a.y + L.y, a.z + L.z, a.w + P.spp); a = P.albedo[k]; P.albedo[k] = make_float4(a.x + A.x, a.y + A.y, a.z + A.z, a.w + A.w); a = P.normal[k]; P.normal[k] = make_float4(a.x + N.x, a.y + N.y, a.z + N.z, a.w + N.w); if (P.over) { a = P.over[k]; P.over[k] = make_float4(a.x + S.x, a.y + S.y, a.z + S.z, 0); }
}
template <bool REG> FN void cnext() {
  uint i = optixGetLaunchIndex().x; if (P.lqw) { const uint part = i / P.lqw; i -= part * P.lqw; if (i >= min(P.lqn[part * 16], P.lqcap / P.lqp)) return; i += part * (P.lqcap / P.lqp); }
  const LQ& q = P.lq[i]; CP p; p.o = q.o; p.d = q.d; p.T = q.T; p.L = f3(0.f); p.path = q.path; p.cone = q.cone; p.r.s = q.r; p.fl = q.fl; p.lam = q.lam; p.u = q.u; p.uw = 1; p.px = q.px; const uint k = q.px; const bool found = p.fl & LFOUND; const uint xw = q.xw; CG g = {f3(0.f), f3(0.f), 0.f};
  for (int n = 0;; n++) {
    Hit h; TRAV(0, p.o, p.d, 0.f, FARR, OPTIX_RAY_FLAG_DISABLE_ANYHIT); const bool hit = optixHitObjectIsHit(); if (n || !(P.lcopt & 64)) optixReorder(hit ? P.mats[HITMAT(0)].kind : 7u, 3); if (hit) hitRead(h, 0); else h.t = FARR; if (!cshade<REG>(p, g, h, hit, 0)) break;
  }
  if (REG) return; if (finite3(p.L)) { float3 c = clampf(p.L, P.lclamp); if (P.over && c.x + c.y + c.z != p.L.x + p.L.y + p.L.z) cadd(P.over + k, p.L - c); const float y = cstat(c), x = hun(xw, 0); if (p.fl & LSPLIT) { const float l = lum(c); const float3 c0 = c; c = c * splitTint(p.lam); if (P.split) { cadd(P.split + k, c); atomicAdd(&P.split[k].w, l); cadd(P.white + k, c0); atomicAdd(&P.white[k].w, l * l); } } cadd(P.accum + k, c); atomicAdd(&P.normal[k].w, y * (2 * x + y)); if (P.lcd) { const float e = fminf(g.em, P.lcx); atomicAdd(&P.lcd[k].y, e); atomicAdd(&P.lcd[k].z, e * e); } }
  if (!found) { const float w = hun(xw, 1); cadd(P.albedo + k, g.alb * w); cadd(P.normal + k, g.nrm * w); }
}
extern "C" __global__ void __raygen__cfirst() { cfirst<false>(); }
extern "C" __global__ void __raygen__cnext() { cnext<false>(); }
extern "C" __global__ void __raygen__cfirstr() { cfirst<true>(); }
extern "C" __global__ void __raygen__cnextr() { cnext<true>(); }
// Lamps from the list. How large a lamp looks and how much light that is follows from its triangles; places on it are chosen evenly over what can be seen of it, one ray each asks whether the way is free (panes and water dim it, glass bends the
// light, so what lies behind glass is left to the paths), and the light goes to the nine pixels around, each by its share of the filter that camera rays are drawn from (Blackman-Harris, three pixels wide).
FN float cbh(float x) { if (fabsf(x) >= 1.5f) return 0; const float c = cosf(2 * PI / 3 * x), c2 = 2 * c * c - 1, c3 = c * (2 * c2 - 1); return (.35875f + .48829f * c + .14128f * c2 + .01168f * c3) / 1.07625f; }
extern "C" __global__ void __raygen__clamp() {
  const uint k = P.plist[optixGetLaunchIndex().x]; const WLight& w = P.wl[k]; Rng r = seed(k, P.pseed, 104); const float3 mood = moodOf(k); if (!(maxc(mood) > 0)) return; const float way = turned(P.inst[w.inst]) ? -1.f : 1.f; float A = 0; int n = 0; float at = 0, got = 0;
  auto tri = [&](uint i, float3& q, float3& e1, float3& e2) { float3 v0; worldTri(w.inst, w.tri0 + i, v0, e1, e2); q = v0 - P.cam.o; const float c = way * -dot(cross(e1, e2), q); if (!(c > 0)) return 0.f; const float z = dot(q + (e1 + e2) * (1 / 3.f), P.lcz); return z > 0 ? .5f * c * P.lcpf * P.lcpf / (z * z * z) : 0.f; };      // size in pixels
  for (uint i = 0; i < w.ntri; i++) { float3 q, e1, e2; A += tri(i, q, e1, e2); } if (!(A > 0)) return; n = min((int)ceilf(P.lcrays * fmaxf(1.f, sqrtf(A))), 64); const float step = A / n; at = rnd(r) * step; int j = 0; const float2 jr = make_float2(rnd(r), rnd(r));
  for (uint i = 0; i < w.ntri && j < n; i++) {
    float3 q, e1, e2; const float a = tri(i, q, e1, e2); if (!(a > 0)) continue; const float3 E = triLe(w.tri0 + i) * mood * step; got += a;
    while (at < got && j < n) {
      float u = jr.x + j * .7548776662f, v = jr.y + j * .5698402910f; u = sqrtf(u - floorf(u)); v -= floorf(v); at += step; j++; const float3 p = q + e1 * (u * (1 - v)) + e2 * (u * v); const float z = dot(p, P.lcz); if (!(z > 0)) continue;
      const float X = dot(p, P.lcax) / z + P.lcox, Y = dot(p, P.lcay) / z + P.lcoy; const int x0 = (int)floorf(X), y0 = (int)floorf(Y); if (x0 < -1 || y0 < -1 || x0 > P.w || y0 > P.h) continue;
      const float t = len(p); const float3 d = p / t; float3 T = f3(1.f); float t0 = 0; const float tm = t * (1 - 2e-6f) - 1e-4f;
      for (int b = 0; b < 16; b++) { Hit h; if (!trace(0, P.cam.o, d, t0, tm, h)) break; const Material& m = P.mats[h.mat]; if (m.kind != PANE && m.kind != WATER) { T = f3(0.f); break; } Surf s; surface(h, P.cam.o, d, m, 0, s); T *= s.col * ((1 - coatF(m, s, d)) * (m.kind == PANE ? m.thru : 1.f)); if (maxc(T) < 1e-3f) { T = f3(0.f); break; } t0 = h.t + 1e-4f + 1e-6f * h.t; }
      if (!(maxc(T) > 0)) continue; const float3 e = E * T * fogT(P.cam.o, d, t);
      for (int b = -1; b <= 1; b++) for (int c = -1; c <= 1; c++) { const int px = x0 + c, py = y0 + b; if (px < 0 || py < 0 || px >= P.w || py >= P.h) continue; const float f = cbh(X - px - .5f) * cbh(Y - py - .5f); if (f > 0) cadd(P.lamps + (size_t)py * P.w + px, e * f); }
    }
  }
}
