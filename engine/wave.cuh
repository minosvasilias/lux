// Light gathering in four small ray programs instead of one large one (scenes made of copies, no sun). The large one (Gath in fast.cuh) keeps some sixty numbers per thread alive around its trace instruction, so only about
// ten groups of threads fit on a processor at a time, and in every group most threads wait for the few that do something else: the ray units of the card were idle nine tenths of the time.
// Here every program does one thing: waim chooses lamps and looks whether they are visible; wfree sends the free rays and reads the light where they end on something matte; the few that go on (glass, metal, a reflection in
// varnish) or found a lamp wait in a list, which wnext follows; the lamps chosen for highlights on the way wait in a second list for wshadow. (Wavefront path tracing, Laine, Karras, Aila 2013.)
// The same light on average as gatherShade(), term by term.
#pragma once
#include "camera.cuh"
#include <cuda_fp16.h>
#define WFINE 0
#define WCOARSE 1
FN float3 waveCell(int kind, uint li, uint i, uint& c, uint& chunk, float3& p) {      // where ray i of portion li starts, and which way its patch faces
  if (kind == WFINE) { const uint q = P.list[li]; c = q & 0xffffff; chunk = q >> 24; const CellP a = P.fpos[(size_t)c * NPT + i % NPT]; p = a.p; return oct(a.n); }
  c = P.list[li]; chunk = 0; const CellP a = P.cpos[(size_t)c * NPT + (i + P.frame) % NPT]; p = a.p; return oct(a.n);
}
#ifndef LUX_HALVES
#define LUX_HALVES
FN uint hbits(float a) { const __half h = __float2half_rn(fminf(a, 6e4f)); return *(const unsigned short*)&h; }
FN float hun(uint v, int k) { const unsigned short q = (unsigned short)(k ? v >> 16 : v); return __half2float(*(const __half*)&q); }
#endif
FN float3 hazeE(float3 p, float3 n, uint side, Rng& r);      // live_wild.cuh
struct WSum { float3 r, g, b; float inv; };
FN void waveAdd(WSum& v, int kind, float3 e, float3 w, float3 n) {      // e: irradiance for a surface facing n, coming from w
  if (kind != WFINE) { v.r += e; return; } const float k = dot(w, n); const float3 g = n + (w - n * k) / fmaxf(k, .12f); v.r += g * e.x; v.g += g * e.y; v.b += g * e.z;
}
FN void waveStore(int kind, uint c, const WSum& v, float n) {
  if (kind != WFINE) { float* a = (float*)&P.cacc[c]; atomicAdd(a, v.r.x); atomicAdd(a + 1, v.r.y); atomicAdd(a + 2, v.r.z); if (n > 0) atomicAdd(a + 3, n); return; }
  float* a = (float*)&P.facc[c]; atomicAdd(a, v.r.x); atomicAdd(a + 1, v.r.y); atomicAdd(a + 2, v.r.z); atomicAdd(a + 4, v.g.x); atomicAdd(a + 5, v.g.y); atomicAdd(a + 6, v.g.z); atomicAdd(a + 8, v.b.x); atomicAdd(a + 9, v.b.y); atomicAdd(a + 10, v.b.z); if (n > 0) { atomicAdd(a + 3, n); atomicAdd(a + 7, v.inv); }
}
FN void waveLate(uint slot, float3 l, float3 w) {      // light that arrives by way of a list
  if (!(maxc(l) > 0) || !finite3(l)) return; if (P.wkind == 2) { float* a = (float*)&P.hzb[slot / P.rays]; l *= 1 / PI; atomicAdd(a, l.x); atomicAdd(a + 1, l.y); atomicAdd(a + 2, l.z); return; } uint c, chunk; float3 p; const float3 n = waveCell(P.wkind, slot / P.rays, slot % P.rays, c, chunk, p); WSum v = {f3(0.f), f3(0.f), f3(0.f), 0}; waveAdd(v, P.wkind, l, w, n); waveStore(P.wkind, c, v, 0);
}
// How much of a lamp's light comes through panes, cups and water on the way
FN float3 waveClear(float3 o, float3 d, float t, float3 f) {
  float s0 = 1e-5f; for (int i = 0; i < 40; i++) { TRAV(2, o, d, s0, t, OPTIX_RAY_FLAG_DISABLE_ANYHIT); if (!optixHitObjectIsHit()) return f; Hit h; hitRead(h, 2); const Material& m = P.mats[h.mat]; Surf s; surface(h, o, d, m, 0, s); const float F = coatF(m, s, d); f *= s.col * ((1 - F) * (m.kind == PANE ? m.thru : 1.f)); s0 = h.t + 1e-4f + 1e-6f * h.t; if (maxc(f) < 1e-5f) break; } return f3(0.f);
}
// Only chosen here; the rays wait in a list of their own (in the room of the other queue, which is empty at that time) and wlamps traces them, one per thread. Those that the dice drop never take up a place.
template <int KIND> FN void waveAim() {
  const uint li = optixGetLaunchIndex().x + P.wat; uint c, chunk; float3 p; waveCell(KIND, li, 0, c, chunk, p); Rng r = seed(c, P.frame, 12 + chunk * 64);
  float el; if (KIND == WFINE) { const CellP q = P.fpos[(size_t)c * NPT]; el = P.fnee * maxc(coarseE(q.p, oct(q.n), OWNC((uint)(P.fkey[c] >> 62) & 1, q), r, false)) + 1e-4f; } else el = P.cval[c].n > 0 ? P.fnee * maxc(P.cval[c].e) + 1e-4f : 0.f;
  for (int i = 0; i < P.naim; i++) {      // naim rays to lamps for every P.rays free ones; both kinds weighed by how often each would have found the light (Veach 1995)
    const float3 n = waveCell(KIND, li, i, c, chunk, p); float t, pl = 1, pr; float3 w, lw; const int l = P.lp && P.wopt & 2 ? lwPick(p, r, &n, pr, nullptr, (i + rnd(r)) / P.naim) : lightPick(p, r, &n, pr);      // choice i takes the i-th part of the lamps, in the order of the tree: evener, and threads side by side (cells side by side) walk the same way and aim at lamps close together
    if (l < 0 || !lightPoint(l, pr, p, r, w, t, lw, nullptr, false, &pl)) continue; const float k = dot(w, n); if (k <= 0) continue; lw *= k * pl / (P.aimf * pl + k / PI); const float m = maxc(lw), a = el > 0 ? fminf(1.f, m / el) : 1.f; if (!(m > 0) || rnd(r) >= a) continue;
    const uint at = atomicAdd(P.wqn, 1u); if (at < P.wlcap) ((WS*)P.wq)[at] = {p, t, lw * (1 / a), li * P.rays + i % P.rays, w, 0};
  }
}
// what a free ray does at the first thing it meets: light from a matte surface is read at once, everything else goes on the list. REG: only register the coarse cells that will be asked
template <int KIND, bool REG> FN void waveFree() {
  const uint li = optixGetLaunchIndex().x + P.wat; uint c, chunk; float3 p; waveCell(KIND, li, 0, c, chunk, p); Rng r = seed(c, P.frame, 13 + chunk * 64); WSum v = {f3(0.f), f3(0.f), f3(0.f), 0}; float u0 = 0, v0 = 0; if (KIND == WFINE) { Rng ro = seed(c, 0, 12); u0 = rnd(ro); v0 = rnd(ro); } const uint side = (uint)((KIND == WFINE ? P.fkey[c] : P.ckey[c]) >> 62) & 1;
  for (int i = 0; i < P.rays; i++) {
    const float3 n = waveCell(KIND, li, i, c, chunk, p); float x, y; if (KIND == WFINE) { const float t = (float)(chunk * P.rays + i); x = u0 + t * .7548776662f; y = v0 + t * .5698402910f; x -= floorf(x); y -= floorf(y); } else { x = (i + rnd(r)) / P.rays; y = rnd(r); }
    const float3 d = cosDir(n, x, y); if (!(dot(d, n) > 0)) continue; TRAV(0, p, d, 0.f, FARR, OPTIX_RAY_FLAG_DISABLE_ANYHIT); Hit h; h.t = FARR; const bool hit = optixHitObjectIsHit(); if (hit) hitRead(h, 0);
    float3 L = f3(0.f); float T = 1; if (h.t > .15f) { float Tr; L = march(P.volc, P.clo, cinv(), p, d, h.t, 3, rnd(r), Tr); T = Tr; } bool on = false; if (!hit) L += sky(d) * T; else {
      const Material& m = P.mats[h.mat]; on = true; if (m.kind == DIEL) { Surf s; surface(h, p, d, m, .05f * h.t, s, P.dbg & 256); const float F = coatF(m, s, d), ps = fmaxf(P.glp, F); const float3 e = coarseE(s.p, s.ns, OWN(side, s), r, KIND == WCOARSE || REG); L += s.col * (m.bumpK * (1 - F)) * e * (T / PI); on = rnd(r) < ps; if (ps > F) T *= F / ps; } }
    if (on) { const bool lit = hit && (P.wopt & 16) && P.mats[h.mat].kind == EMIT; const uint at = lit ? P.wqcap - 1 - atomicAdd(P.wqn + 2, 1u) : atomicAdd(P.wqn, 1u); if (at < P.wqcap) P.wq[at] = {p, h.t, d, h.prim, T, h.inst, h.b, (uint)(li * P.rays + i), r.s ^ 0x5bd1e995u * (i + 1), side, 0}; }      // lamps met by chance wait at the other end of the list (wlit); both together never need more room than there are rays
    if (!REG) { waveAdd(v, KIND, clampf(L, P.gclamp) * PI, d, n); v.inv += 1 / fmaxf(h.t, .01f); }
  }
  if (!REG) waveStore(KIND, c, v, P.rays);
}
// The rest of a path, from the hit that wfree left. fl: bits 0-7 surfaces met, 8 side of windows, 9 lamps count in full when met, 16-31 material the ray is inside of
struct WPath { float3 o, d, T, L; float path, cone, fd, pb, la; uint fl, ln, lo; Rng r; };      // pb: density of this ray's direction where it left the last surface that also chose lamps; ln, lo, la: that surface; fd: way since then
FN void waveAsk(uint slot, float3 o, float3 d, float t, float3 f, uint w0) { const uint at = atomicAdd(P.wqn + 1, 1u); if (at < P.wscap) { P.ws[at] = {o, t, f, slot, d, w0}; return; }
  if (!blocked(o, d, fminf(TSTOP(t, o), FARS))) waveLate(slot, clampf(waveClear(o, d, t, f * fogT(o, d, t)), P.gclamp) * PI, oct(w0)); }      // no room: look at once
// A highlight that wants a lamp: the walk down the light tree waits for a program of its own (wpickl). false: no room, do it here
FN bool waveWant(WPath& g, const Surf& s, const Hit& h, float3 wo, float al, bool dm, uint slot, uint w0) {
  if (!(P.wopt & 32)) return false; const uint at = atomicAdd(P.wqn + 1, 1u); if (at >= P.wscap) return false; const float3 T = g.T;
  WG& a = ((WG*)P.ws)[at]; a.prim = h.prim; a.inst = h.inst; a.b = h.b; a.nv = octEnc(s.nv); a.wo = octEnc(wo); a.al = (uint16_t)hbits(al); a.mat = (uint16_t)(h.mat | (s.back ? 0x8000u : 0u)); a.T[0] = hbits(T.x); a.T[1] = hbits(T.y); a.T[2] = hbits(T.z); a.col[0] = hbits(s.col.x); a.col[1] = hbits(s.col.y); a.col[2] = hbits(s.col.z); a.slot = slot; a.w = w0; return true;
}
FN bool waveShade(WPath& g, const Hit& h, bool hit, bool begun, uint slot, uint w0) {      // begun: march, matte light and roulette of this hit are done already
  const float3 o = g.o, d = g.d, wo = -d; Rng& r = g.r; const uint in = g.fl >> 16, side = g.fl >> 8 & 1; const uint depth = g.fl & 255;
  if (!begun && h.t > .15f && !in) { float Tr; g.L += g.T * march(P.volc, P.clo, cinv(), o, d, h.t, 3, rnd(r), Tr); g.T *= Tr; }
  if (!hit) { g.L += g.T * sky(d); return false; } g.path += h.t; const Material& m = P.mats[h.mat]; if (in) g.T *= expv(P.mats[in - 1].sigma * -h.t); Surf s; surface(h, o, d, m, g.cone * g.path, s, P.dbg & 256);
  if (m.kind == EMIT) { if (!s.back && (g.fl & 512 || g.pb > 0)) { float w = 1; if (!(g.fl & 512)) { const float3 ln = oct(g.ln); const Lobe lb = {oct(g.lo), ln, g.la, 0}; w = g.pb / (g.pb + (g.la > 0 ? 1.f : P.aimf) * hitPdf(h, s, d, o - d * g.fd, g.fd + h.t, &ln, g.la > 0 ? &lb : nullptr)); } g.L += g.T * glowOf(m, s) * w; } return false; }
  if (m.kind == GLASS) {
    const float eta = s.back ? 1.f / m.ior : m.ior, c = dot(s.nv, wo), F = fresnel(c, eta); if (c <= 0) return false; if (rnd(r) < F) { g.d = norm(s.nv * (2 * c) - wo); if (dot(g.d, s.ng) <= 0) return false; }
    else { const float e = 1 / eta, k = 1 - e * e * (1 - c * c); g.d = norm(wo * -e + s.nv * (e * c - sqrtf(fmaxf(k, 0.f)))); if (dot(g.d, s.ng) >= 0) return false; g.fl = (g.fl & 0xffffu) | (s.back ? 0u : (h.mat + 1) << 16); } g.o = off(s, g.d); g.fl |= 512;
  } else if (m.kind == WATER || m.kind == PANE) {
    if (rnd(r) < coatF(m, s, wo)) { g.d = mirror(s.nv, s.ng, wo); g.o = off(s, g.d); g.fl |= 512; }
    else { g.T *= s.col; g.fd += h.t; if (m.kind == WATER) g.o = off(s, d); else if (rnd(r) < m.thru) { g.o = off(s, d); if (m.tex >= 0) g.fl ^= 256; } else { g.L += g.T * hazeE(s.p, -s.ng, OWN(side ^ (uint)(m.tex >= 0), s), r) * (m.bumpK / PI); return false; } }
  } else {
    const float al = s.rough * s.rough; const bool dm = m.kind == METAL;
    if (!dm && !begun) { const float F = coatF(m, s, wo), ps = fmaxf(P.glp, F); g.L += g.T * s.col * (m.bumpK * (1 - F)) * hazeE(s.p, s.ns, OWN(side, s), r) * (1 / PI); if (rnd(r) >= ps) return false; if (ps > F) g.T *= F / ps; }
    float w = 1; float3 H = s.n, wi; g.pb = 0; g.la = 0; if (al < 1e-5f) wi = mirror(s.nv, s.ng, wo); else {
      const bool aim = P.glm && al > .001f; if (aim && !waveWant(g, s, h, wo, al, dm, slot, w0)) { const Lobe lb = {wo, s.nv, al, 0}; float t, pl; float3 lw; if (flameSample(s.p, r, wi, t, lw, nullptr, false, &s.nv, &pl, &lb) && dot(wi, s.ng) > 0) { const float q = ggxEval(s.nv, wo, wi, al, H); if (q > 0) { const float3 f = g.T * (dm ? f82(s.col, m.edge, dot(wo, H)) : f3(1.f)) * lw * (q * pl / (pl + ggxPdf(s.nv, wo, H, al))); if (maxc(f) > 0) { float3 d2; const float3 o2 = lampFrom(s, wi, t, d2); waveAsk(slot, o2, d2, t, f, w0); } } } }
      if (!ggxSample(s.nv, wo, al, rnd(r), rnd(r), wi, w, H) || dot(wi, s.ng) <= 0) return false; if (aim) { g.pb = ggxPdf(s.nv, wo, H, al); g.ln = octEnc(s.nv); g.lo = octEnc(wo); g.la = al; } }
    g.T *= (dm ? f82(s.col, m.edge, dot(wo, H)) : f3(1.f)) * w; g.d = wi; g.o = off(s, wi); g.fd = 0; g.cone += .5f * al; g.fl = g.pb > 0 ? g.fl & ~512u : g.fl | 512;
  }
  const float q = fminf(maxc(g.T), 1.f); if (depth > 2) { if (rnd(r) >= q) return false; g.T *= 1 / q; } g.fl++; return depth + 1 < 24;
}
extern "C" __global__ void __raygen__wlit() {      // a free ray that ran straight into a lamp: counts by how likely it was to, against choosing that lamp (Veach 1995)
  const WQ q = P.wq[P.wqcap - 1 - optixGetLaunchIndex().x]; Hit h; h.t = q.t; h.prim = q.prim; h.inst = q.inst; h.b = q.b; h.mat = P.triMat[h.prim]; const Material& m = P.mats[h.mat]; Surf s; surface(h, q.p, q.d, m, .05f * h.t, s, P.dbg & 256); if (s.back) return;
  uint c, chunk; float3 p; const float3 n = waveCell(P.wkind, q.slot / P.rays, q.slot % P.rays, c, chunk, p); const float pb = fmaxf(dot(q.d, n), 1e-6f) / PI; waveLate(q.slot, clampf(glowOf(m, s) * (q.T * pb / (pb + P.aimf * hitPdf(h, s, q.d, q.p, h.t, &n, nullptr))), P.gclamp) * PI, q.d);
}
FN void waveBegin(WPath& g, Hit& h, const WQ& q) {
  g.o = q.p; g.d = q.d; g.T = f3(q.T); g.L = f3(0.f); g.path = 0; g.cone = .05f; g.fd = 0; g.la = 0; g.lo = 0; g.fl = q.side << 8; g.r.s = q.r; h.t = q.t; h.prim = q.prim; h.inst = q.inst; h.b = q.b; h.mat = P.triMat[h.prim];
  if (P.wkind == 2) g.pb = 0, g.ln = 0; else { uint c, chunk; float3 p; const float3 n = waveCell(P.wkind, q.slot / P.rays, q.slot % P.rays, c, chunk, p); g.pb = fmaxf(dot(q.d, n), 1e-6f) / PI; g.ln = octEnc(n); }
}
FN bool waveRay(WPath& g, uint slot, uint w0, bool sort) {      // the next ray, and what it brings
  TRAV(0, g.o, g.d, 0.f, FARR, OPTIX_RAY_FLAG_DISABLE_ANYHIT); const bool hit = optixHitObjectIsHit(); if (sort) optixReorder(hit ? P.mats[HITMAT(0)].kind : 7u, 3); Hit k; if (hit) hitRead(k, 0); else k.t = FARR; return waveShade(g, k, hit, false, slot, w0);
}
extern "C" __global__ void __raygen__wnext() {      // everything that is left of a path, threads grouped anew after every ray
  const WQ q = P.wq[optixGetLaunchIndex().x]; WPath g; Hit h; waveBegin(g, h, q); const uint w0 = octEnc(q.d); bool on = waveShade(g, h, true, true, q.slot, w0); for (int n = 0; on; n++) on = waveRay(g, q.slot, w0, !(P.wopt & 4) && (n || !(P.wopt & 64))); waveLate(q.slot, clampf(g.L, P.gclamp) * PI, q.d);
}
FN void wavePickL(uint li, Rng& r) {      // choose a lamp for a highlight; the rays go on a list where the paths were, which are all done by now
  const WG q = ((const WG*)P.ws)[li]; const uint mat = q.mat & 0x7fffu; const Material& m = P.mats[mat]; const TriRec& tr = P.tris[q.prim]; const NMat nm = nMat(P.inst[q.inst]); const uint3 ix = P.idx[q.prim]; const float u = q.b.x, v = q.b.y, k = 1 - u - v;
  Surf s; s.prim = q.prim; s.inst = q.inst; s.u = u; s.v = v; s.p = toW(q.inst, P.verts[ix.x] * k + P.verts[ix.y] * u + P.verts[ix.z] * v); s.ng = nrmW(nm, oct(tr.ng)); s.ns = nrmW(nm, norm(oct(tr.n[0]) * k + oct(tr.n[1]) * u + oct(tr.n[2]) * v)); s.e = liftI(P.inst[q.inst], s.p, s.ng, extent(P.verts[ix.y] - P.verts[ix.x], P.verts[ix.z] - P.verts[ix.x])); if (q.mat >> 15) { s.ng = -s.ng; s.ns = -s.ns; }
  const float3 nv = oct(q.nv), wo = oct(q.wo), T = f3(hun(q.T[0], 0), hun(q.T[1], 0), hun(q.T[2], 0)); const float al = hun(q.al, 0); const Lobe lb = {wo, nv, al, 0}; float t, pl; float3 lw, wi, H;
  float pr; const int l = lightPick(s.p, r, &nv, pr, &lb); if (l < 0 || !lightPoint(l, pr, s.p, r, wi, t, lw, nullptr, false, &pl) || !(dot(wi, s.ng) > 0)) return; const float g = ggxEval(nv, wo, wi, al, H); if (!(g > 0)) return;
  const float3 f = T * (m.kind == METAL ? f82(f3(hun(q.col[0], 0), hun(q.col[1], 0), hun(q.col[2], 0)), m.edge, dot(wo, H)) : f3(1.f)) * lw * (g * pl / (pl + ggxPdf(nv, wo, H, al))); if (!(maxc(f) > 0)) return; float3 d; const float3 o = lampFrom(s, wi, t, d); const uint at = atomicAdd(P.wqn + 3, 1u); if (at < P.wlcap) ((WS*)P.wq)[at] = {o, t, f, q.slot, d, q.w};
}
extern "C" __global__ void __raygen__wpickl() { const uint li = optixGetLaunchIndex().x; Rng r = seed(li, P.wat + 7919u * P.frame, 15 + P.wkind); wavePickL(li, r); }
extern "C" __global__ void __raygen__wshadow() {
  const WS* k = P.wss + optixGetLaunchIndex().x; { const float3 o = k->o, d = k->d; if (blocked(o, d, fminf(TSTOP(k->t, o), FARS))) return; } const WS q = *k; waveLate(q.slot, clampf(waveClear(q.o, q.d, q.t, q.f * fogT(q.o, q.d, q.t)), P.gclamp) * PI, oct(q.w));
}
extern "C" __global__ void __raygen__wpickf() { waveAim<WFINE>(); }
extern "C" __global__ void __raygen__wpickc() { waveAim<WCOARSE>(); }
extern "C" __global__ void __raygen__wlamps() {
  const WS* k = (const WS*)P.wq + optixGetLaunchIndex().x; { const float3 o = k->o, d = k->d; if (blocked(o, d, fminf(TSTOP(k->t, o), FARS))) return; } const WS q = *k; const float3 e = waveClear(q.o, q.d, q.t, q.f * fogT(q.o, q.d, q.t)); waveLate(q.slot, P.wkind == WFINE ? clampf(e, 4000.f) : e, q.d);
}
extern "C" __global__ void __raygen__wfreef() { waveFree<WFINE, false>(); }
extern "C" __global__ void __raygen__wfreec() { waveFree<WCOARSE, false>(); }
extern "C" __global__ void __raygen__wfreer() { waveFree<WFINE, true>(); }
// ---- haze: one cell of the nested boxes. The same split: lamps and the first free ray here, what goes on waits in the list.
#define WHAZE 2
extern "C" __global__ void __raygen__whaze() {
  uint li = optixGetLaunchIndex().x + P.wat, chunk = 0, chunks = 1; const bool byNeed = P.wd.hzlist; if (byNeed) { const uint e = P.wd.hzlist[li]; li = e & 0xfffffu; chunk = e >> 20 & 63; chunks = (e >> 26) + 1; } const uint3 i = make_uint3(li % P.hzn, li / P.hzn % P.hzn, li / (P.hzn * P.hzn)); const int l = i.z / P.hznz; const float c = P.hzcell * (1 << l), half = .5f * P.hzn; float* out = (float*)&P.hzb[li]; const float3 lo = f3(P.hzc.x + (i.x - half) * c, P.hzc.y + (i.y - half) * c, P.fog.lo.z + (i.z % P.hznz) * P.hzdz);
  if (l && fmaxf(fabsf(i.x + .5f - half), fabsf(i.y + .5f - half)) < half * .45f - 1.5f) return; Rng r = seed(i.x + i.y * 4099, i.z + chunk * 1024, P.frame + 9000); float3 s = f3(0.f), e = s; int n = 0, rays = P.rays; const float a2 = .15f * c * c, h2 = sq(P.wd.hzsoft * c);
  if (byNeed) { if (chunk == 63) { rays = P.wd.hzfew; chunk = 0; } } else if (P.wd.hzfew && hzUnseen(lo, c)) rays = min(rays, P.wd.hzfew);
  const float all = (float)rays * chunks; for (int k = 0; k < rays; k++) { const float kk = k + chunk * rays;
    const float3 p = lo + f3(rnd(r) * c, rnd(r) * c, rnd(r) * P.hzdz); if (blocked(p, f3(0, 0, 1), 6.f)) continue; n++; float t, pr; float3 w, lw; const int a = lwPick(p, r, nullptr, pr, nullptr, (kk + rnd(r)) / all);
    if (a >= 0 && lightPoint(a, pr, p, r, w, t, lw, nullptr, false, nullptr) && !blocked(p, w, fminf(TSTOP(t, p), FARS))) e += waveClear(p, w, t, lw * (fogT(p, w, t) * (h2 > 0 ? (t * t < h2 ? 3 * t * t / h2 : 1.f) : t * t / (t * t + a2))));      // hzsoft (wild1): the glow close to a lamp, 1/t2, spread evenly over a ball: the same light in all, no blinding samples
    const float3 d = sphDir((kk + rnd(r)) / all, rnd(r)); TRAV(0, p, d, 0.f, FARR, OPTIX_RAY_FLAG_DISABLE_ANYHIT); const bool hit = optixHitObjectIsHit(); Hit h; h.t = FARR; if (hit) hitRead(h, 0);
    float3 L = f3(0.f); float T = 1; if (h.t > .15f) { float Tr; L = march(P.volc, P.clo, cinv(), p, d, h.t, 3, rnd(r), Tr); T = Tr; } if (!hit) { s += clampf(L + sky(d) * T, P.gclamp); continue; }
    const Material& m = P.mats[h.mat]; bool on = m.kind != EMIT; if (m.kind == DIEL) { Surf f; surface(h, p, d, m, .05f * h.t, f, P.dbg & 256); const float F = coatF(m, f, d), ps = fmaxf(P.glp, F); L += f.col * (m.bumpK * (1 - F)) * hazeE(f.p, f.ns, OWN(0, f), r) * (T / PI); on = rnd(r) < ps; if (ps > F) T *= F / ps; }      // lamps met by chance do not count: choosing finds them all
    if (on) { const uint at = atomicAdd(P.wqn, 1u); if (at < P.wqcap) P.wq[at] = {p, h.t, d, h.prim, T, h.inst, h.b, (uint)(li * P.rays + k), r.s ^ 0x5bd1e995u * (k + 1), 0, 0}; } s += clampf(L, P.gclamp);
  }
  s += e * (1 / (4 * PI)); if (finite3(s)) { atomicAdd(out, s.x); atomicAdd(out + 1, s.y); atomicAdd(out + 2, s.z); } atomicAdd(out + 3, (float)n);
}
// ---- light lists for blocks of 8 x 8 pixels in five wide steps instead of one long one (__raygen__tiles): that one had 32,400 threads with 256 trips down the light tree each, one after the other, and most of the card had nothing to do.
struct TProbe { float3 p; uint n; float3 wo; float al; uint nv; float total; uint on, pad; };      // one of the eight points of a block: its surface and highlight; total: its estimate of all lamps' worth
#define TSLOT 512
FN TProbe* tProbes() { return (TProbe*)P.wq; }
FN uint* tIds() { return (uint*)P.wq + (size_t)P.wtn * 8 * (sizeof(TProbe) / 4); }      // per block: a small table of the lamps found, and what they are worth
FN float* tVal() { return (float*)tIds() + (size_t)P.wtn * TSLOT; }
extern "C" __global__ void __raygen__tprobe() {      // one point: find its surface, choose 32 lamps for it, evenly
  const uint3 li = optixGetLaunchIndex(); const uint ti = li.y * P.tlw + li.x, i = li.z; TProbe& T = tProbes()[(size_t)ti * 8 + i]; T.on = 0; T.total = 0; Rng r = seed(ti * 8 + i, P.frame, 77);
  float3 o, d; cameraRayAt(min(li.x * 8 + 2 * (i & 3) + 1, (uint)P.w - 1), min(li.y * 8 + 4 * (i >> 2) + 2, (uint)P.h - 1), 0.f, 0.f, o, d); float path = 0; float3 ap, ag; Lobe al; bool on = false;
  for (int k = 0; k < 8; k++) { TRAV(0, o, d, 0.f, FARR, OPTIX_RAY_FLAG_DISABLE_ANYHIT); if (!optixHitObjectIsHit()) break; Hit h; hitRead(h, 0); path += h.t; const Material& q = P.mats[h.mat]; Surf s; surface(h, o, d, q, P.pixAngle * path * P.lodk, s); if (q.kind == PANE || q.kind == WATER) { o = off(s, d); continue; }
    const float a0 = s.r0 * s.r0; if ((q.kind == METAL || q.kind == DIEL) && a0 > .005f) { ap = s.p; ag = s.ns; al = {-d, s.nv, s.rough * s.rough, 0}; on = true; } break; }
  if (!on) return; float total = 0; uint* id = tIds() + (size_t)ti * TSLOT;
  for (int k = 0; k < 32; k++) { float pr; const int l = lwPick(ap, r, &ag, pr, &al, (k + rnd(r)) / 32); if (l < 0) continue; const uint q = P.lleaf[l]; total += lnWorth(P.ln[q], ap, &ag, &al) / (pr * 32); for (uint h = hashu(q) & (TSLOT - 1);; h = (h + 1) & (TSLOT - 1)) { const uint was = atomicCAS(id + h, 0u, q + 1); if (!was || was == q + 1) break; } }
  T.p = ap; T.n = octEnc(ag); T.wo = al.wo; T.al = al.al; T.nv = octEnc(al.n); T.total = total; T.on = 1;
}
FN int tRead(uint ti, float3* ap, float3* ag, Lobe* al, int* who) { int m = 0; for (int i = 0; i < 8; i++) { const TProbe& T = tProbes()[(size_t)ti * 8 + i]; if (!T.on) continue; ap[m] = T.p; ag[m] = oct(T.n); al[m] = {T.wo, oct(T.nv), T.al, 0}; if (who) who[m] = i; m++; } return m; }
extern "C" __global__ void __raygen__tworth() {      // one lamp of one block: its worth for all of the block's points
  const uint3 li = optixGetLaunchIndex(); const uint ti = li.y, q1 = tIds()[(size_t)ti * TSLOT + li.x]; float e = 0; if (q1) { const LNode q = P.ln[q1 - 1]; const float rad = P.wl[q.light].rad; int m = 0, wide = 0; for (int i = 0; i < 8; i++) { const TProbe& T = tProbes()[(size_t)ti * 8 + i]; if (!T.on) continue; m++; const float3 g = oct(T.n); const Lobe lb = {T.wo, oct(T.nv), T.al, 0}; e += lnWorth(q, T.p, &g, &lb); if (rad > P.tlw2 * T.al * len(q.c - T.p)) wide++; } e = 2 * wide > m ? 0.f : e / m; }
  tVal()[(size_t)ti * TSLOT + li.x] = e;
}
extern "C" __global__ void __raygen__tbest() {      // the 32 most useful ones, strongest found by one pass over the table
  const uint ti = optixGetLaunchIndex().x; TileL& T = P.tl[ti]; const uint* id = tIds() + (size_t)ti * TSLOT; float* val = tVal() + (size_t)ti * TSLOT; float w[32]; uint n = 0, lo = 0, at[32];
  for (uint i = 0; i < TSLOT; i++) { const float e = val[i]; if (!(e > 0)) continue; if (n < 32) { w[n] = e; at[n++] = i; if (n == 32) { lo = 0; for (int j = 1; j < 32; j++) if (w[j] < w[lo]) lo = j; } } else if (e > w[lo]) { w[lo] = e; at[lo] = i; lo = 0; for (int j = 1; j < 32; j++) if (w[j] < w[lo]) lo = j; } }
  float all = 0; for (uint j = 0; j < n; j++) all += w[j]; uint k = 0; for (uint j = 0; j < n; j++) if (w[j] >= 1e-3f * all) { T.id[k] = id[at[j]] - 1; T.m[k] = 0; w[k++] = w[j]; } for (uint j = 0; j < k; j++) val[j] = w[j]; val[TSLOT - 1] = all; T.n = k; T.tree = 1;
}
extern "C" __global__ void __raygen__tsee() {      // can this point see this lamp?
  const uint3 li = optixGetLaunchIndex(); TileL& T = P.tl[li.z]; if (li.y >= T.n) return; const TProbe a = tProbes()[(size_t)li.z * 8 + li.x]; if (!a.on) return; const LNode& q = P.ln[T.id[li.y]]; const float rad = P.wl[q.light].rad; const float3 v = q.c - a.p; const float t = len(v), z = t - fminf(rad * 1.5f, .5f * t);
  if (!blocked(a.p + oct(a.n) * (lift(a.p, oct(a.n)) + 2e-6f * t), v / t, TSTOP(z, a.p))) atomicOr((uint*)T.m + (li.y >> 2), 1u << (li.x + 8 * (li.y & 3)));
}
extern "C" __global__ void __raygen__tdone() {
  const uint ti = optixGetLaunchIndex().x; TileL& T = P.tl[ti]; const float* val = tVal() + (size_t)ti * TSLOT; int who[8], m = 0; float total = 0; for (int i = 0; i < 8; i++) { const TProbe& q = tProbes()[(size_t)ti * 8 + i]; if (q.on) { who[m++] = i; total += q.total; } } if (!m) { T.n = 0; T.tree = 1; return; } total /= m;
  const float all = val[TSLOT - 1], rest = fmaxf(total - all, .02f * total); float vis = 0; for (uint j = 0; j < T.n; j++) { const uint b = T.m[j]; vis += val[j] * (float)__popc(b) / m;
    uint bm = 0; for (int i = 0; i < 8; i++) { int c = 0; for (int z = 1; z < m; z++) if (abs((who[z] & 3) - (i & 3)) + 2 * abs((who[z] >> 2) - (i >> 2)) < abs((who[c] & 3) - (i & 3)) + 2 * abs((who[c] >> 2) - (i >> 2))) c = z; if (b >> who[c] & 1) bm |= 1u << i; } T.m[j] = bm; }
  T.tree = T.n ? fminf(fmaxf(P.tlq * rest / (P.tlq * rest + vis + 1e-20f), .1f), .9f) : 1.f;
}
