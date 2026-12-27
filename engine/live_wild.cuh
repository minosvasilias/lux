// The rival renderer's ray programs (wild=1). Lamps too small for a pixel are drawn from the list of lamps, not found by luck (wlamp). The camera is lean: one launch looks along straight lines through every pixel and
// shades the first surface (wfirst), paths that go on wait in a list (wonward), regrouped after every ray by the kind of surface. The split into two launches, the straight looks and the sampling pattern come from the live
// renderer's camera of 24 December.
#pragma once
#include "camera.cuh"
#include "net_layers.cuh"
FN uint wmorton(uint x) { x &= 63; x = (x | x << 4) & 0x30f; x = (x | x << 2) & 0x333; return (x | x << 1) & 0x555; }
struct WPat { uint m, t, s; };
FN WPat wpat(uint x, uint y, uint t) { return {wmorton(x) | wmorton(y) << 1, t & 4095, hashu((x >> 6 | (y >> 6) << 8 | (uint)P.pseed << 16) + (t >> 12) * 0x2545f491u)}; }      // look t; from 4096 on: further sequences
// even=2: one Sobol sequence runs through all looks of a block of 64 x 64 pixels, pixel after pixel along a Z-curve, so that the numbers of any group of neighbours are spread evenly together (Ahmed, Wonka 2020; Keller, Waechter, Binder 2022).
// even=1: a point for the pixel joined with one for the look by exclusive or: even within a pixel and within one look, but only max(pixels, looks) different numbers for all of them
FN float2 wpat2(const WPat& q, uint k) {
  const uint s = hashu(q.s + k * 0x9e3779b9u); uint a, b; if (P.wd.even >= 2) { a = __brev(scram(q.m * P.wd.nlook + q.t, s)); b = pascal(a); } else { a = __brev(scram(q.m, s)); const uint c = __brev(scram(q.t, hashu(k + 7919u))); b = pascal(a) ^ pascal(c); a ^= c; }
  return make_float2((scram(a, hashu(s + 1)) >> 8) * (1 / 16777216.f), (scram(b, hashu(s + 2)) >> 8) * (1 / 16777216.f));
}
#define WSIDE 0x100u
#define WBENT 0x200u      // mirrored or refracted since the camera
#define WDIFF 0x800u      // the last surface was matte: this ray gathers light for it. u: density of its direction, cone: which way the surface faces
#define WGLOS 0x1000u     // it holds light from a lamp aimed at by chance
#define WSPLIT 0x2000u     // glass seen by the camera: to be followed several times
#define WCHAIN 0x800u      // met glass and nothing else since; p.fd: how long the path was there (bulbRay)
#define WCCAM 0x1000u     // that glass was the first thing the camera ray met
#define WFOUND 0x400u     // a first surface was found (what the denoiser is told)
struct WP { float3 o, d, T, L; float path, cone, u, uw, lam, al, fd; uint fl, gv, gn, gs; float gp; Rng r; float2 v[3]; bool even; };      // v: evenly spread numbers for the first surface (which lamp, where on it, which way), valid if even      // fl: bits 0-7 surfaces met, 16-31 material the ray is inside of
struct WGB { float3 alb, nrm, kd, n, re, rr; float rough, way; int kind; bool on; };      // from kd on: for the layers (net_layers.cuh): colour, normal and distance of the first matte surface (on: there was one), what the first surface should give back and gave back this time, its roughness and kind
FN WGB wg0() { WGB g; g.alb = g.nrm = g.kd = g.n = g.re = g.rr = f3(0.f); g.rough = 1; g.way = 0; g.kind = EMIT; g.on = false; return g; }
FN void wgMatte(WGB& g, const WP& p, const Surf& s, float3 a) { if (!g.on) { g.on = true; g.kd = p.T * a; g.n = s.n; g.way = p.path; } }
FN void addTo(float4* a, float3 v) { float* f = (float*)a; atomicAdd(f, v.x); atomicAdd(f + 1, v.y); atomicAdd(f + 2, v.z); }
// a look that sees a lamp straight waits for wildSplat, which shares it out among the pixels around. false: no room, it counts for its own pixel alone
FN bool lampLook(uint px, float2 q, float3 v) { if (!P.wd.zlcap) return false; const uint at = atomicAdd(P.wd.zln, 1u); if (at >= P.wd.zlcap) return false; P.wd.zl[at] = {px, (uint)(q.x * 1024) | (uint)(q.y * 1024) << 10, v}; return true; }
FN void wacc(uint px, float3 v) { if (!finite3(v)) return; const uint k = px & 0x7fffffffu; const float3 c = clampf(v, P.lclamp); addTo((P.wd.bent ? P.wd.bent : P.accum) + k, c); if (c.x != v.x || c.y != v.y || c.z != v.z) addTo(P.wd.over + k, v - c); if (px >> 31 && P.wd.half) addTo(P.wd.half + k, v); }      // px: highest bit set for every second look
// Notes how much of the picture's haze comes from which cell. Same steps as march()
FN void hazeMark(float3 o, float3 d, float tmax, float u, float w) {
  float a, b; if (!P.wd.hzw || !P.hz || !fogRange(o, d, tmax, a, b)) return; const float sg = P.fog.sigma, A = -expm1f(-sg * (b - a)); if (A < 2e-4f) return;
  for (int i = 0; i < 2; i++) { const float3 p = o + d * (a - log1pf(-(i + u) / 2 * A) / sg); const int l = hazeLevel(p); const float c = 1 / (P.hzcell * (1 << l)), h = .5f * P.hzn; const int x = (int)floorf((p.x - P.hzc.x) * c + h), y = (int)floorf((p.y - P.hzc.y) * c + h), z = min(max((int)((p.z - P.fog.lo.z) / P.hzdz), 0), P.hznz - 1); if (x < 0 || y < 0 || x >= P.hzn || y >= P.hzn) continue; atomicAdd(P.wd.hzw + ((size_t)(l * P.hznz + z) * P.hzn + y) * P.hzn + x, sq(w * A / 2)); }
}
// Coloured glass and water dim what lies in them, lamps in there as well (the lamp is chosen without regard to it, then dimmed: exact, and free of charge in air): a shadow ray does not leave the body it starts in (solid glass stops it), so all of its way counts. As in the exact pictures (02d0683 in the main renderer).
FN uint medOf(float3 sig) { return sig.x + sig.y + sig.z > 0 ? rgbeEnc(sig) : 0u; }
FN uint medIn(uint in) { return in ? medOf(P.mats[in - 1].sigma) : 0u; }      // in: as in WP::fl, number of the material + 1
FN float3 dim(uint med, float3 v, float t) { return med ? v * expv(rgbe(med) * -t) : v; }
#define OWNM(sd, s, med) (OWN(sd, s) ^ ((med) ? 0x154u : 0u))      // surfaces in there have coarse cells of their own
FN uint lampOf(const Hit& h) { return P.il[h.inst] + P.tris[h.prim].t[1]; }
// Is this lamp drawn from the list? The answer depends on lamp and camera only, so that both ways of finding lamps agree on who counts which.
// Strips of light thinner than a pixel are drawn as well: rays through the pixel hit them a few times in 64 or never, and up close a strip of light beside a stair became a dotted line.
FN bool lampDrawn(uint l) {
  if (!(P.wd.small > 0)) return false; const float3 v = P.wl[l].c - P.cam.o; const float e = P.ln[P.lleaf[l]].r, p2 = sq(P.pixAngle) * dot(v, v); if (P.wd.glow && P.wd.glow[l].bulb > 0) return sq(P.wd.glow[l].bulb) < sq(P.wd.small) * p2; if (e * e < sq(P.wd.small) * p2) return true;      // p2: a pixel's width there, squared
  if (!(P.wd.thin > 0) || !P.wd.glow || e * e >= sq(P.wd.tlong) * p2) return false; const LGlow& g = P.wd.glow[l]; const float A = fabsf(dot(g.n, v)) + g.round * len(v); return A * A < sq(2 * e * P.wd.thin) * p2 * dot(v, v);      // what it shows of itself from here, over its length
}
// Lamps in mirrors and behind bent glass: a ray finds one by luck, one time in hundreds. But a ray stands for a cone about a pixel wide (ray cones, Amanatides 1984). The lamps have search trees of their own, in which each is as fat as the cone gets; the ray collects every lamp whose
// middle lies in the cone, up to where it hits something. One of them, chosen by its share of the light, gets a shadow ray that speaks for all. Taken over from the live renderer.
FN float lSmall(float ext, float r) { return fminf(fmaxf((P.wd.mdot1 - ext / r) / (P.wd.mdot1 - P.wd.mdot0), 0.f), 1.f); }      // lamps narrower than mdot0 times the cone's radius are collected, wider than mdot1 left to the rays that hit them
extern "C" __global__ void __intersection__lamp() {
  const WildP& V = P.wd; const uint l = optixGetInstanceId(), k = V.fid[l][optixGetPrimitiveIndex()]; const LGlow& g = V.glow[k]; const float3 o = optixGetWorldRayOrigin(), d = optixGetWorldRayDirection(), v = g.c - o; const float t = dot(v, d), rb = __uint_as_float(optixGetPayload_3()), a = __uint_as_float(optixGetPayload_4()), far = __uint_as_float(optixGetPayload_5());
  if (!(t > 0) || g.bulb > 0 && dot(v, v) < g.bulb * g.bulb) return; float r = rb + a * t; if (l == V.clev - 1) r = fminf(r, V.fr[l]); if (r > V.fr[l] || l && r <= V.fr[l - 1] || t > far + r + g.ext) return; const float3 e = cross(v, d); if (dot(e, e) >= r * r) return; const float sh = lSmall(g.ext, r); if (!(sh > 0)) return;
  const uint n = optixGetPayload_6(); if (n && dot(v - d * far, oct(n)) < V.fside * g.ext) return;      /* behind the surface that ends the ray */
  const float3 L = g.e * (moodOf(k) * sh * (fmaxf(-dot(g.n, d), 0.f) + g.round) / (PI * r * r) * fogT(o, d, fminf(t, far)));
  optixSetPayload_0(__float_as_uint(__uint_as_float(optixGetPayload_0()) + L.x)); optixSetPayload_1(__float_as_uint(__uint_as_float(optixGetPayload_1()) + L.y)); optixSetPayload_2(__float_as_uint(__uint_as_float(optixGetPayload_2()) + L.z));
  const float w = lum(L), all = __uint_as_float(optixGetPayload_7()) + w; const uint z = optixGetPayload_8() * 747796405u + 2891336453u; optixSetPayload_7(__float_as_uint(all)); optixSetPayload_8(z); if (((z ^ z >> 15) >> 8) * (1 / 16777216.f) * all < w) optixSetPayload_9(k + 1);
}
FN float3 lCone(const float3& o, const float3& d, float t, float rb, float a, const float3* n, Rng& r) {      // rb: the cone's radius at o, a: how much it grows per metre; n: the surface at the end, if any
  const WildP& V = P.wd; uint x = 0, y = 0, z = 0, p3 = __float_as_uint(rb), p4 = __float_as_uint(a), p5 = __float_as_uint(t), p6 = n ? octEnc(*n) : 0, p7 = 0, p8 = (uint)(rnd(r) * 4294967040.f), p9 = 0;
  for (int l = 0; l < V.clev; l++) { const float t0 = l ? (V.fr[l - 1] - rb) / a : 0.f, t1 = l < V.clev - 1 ? (V.fr[l] - rb) / a : FARR; if (t1 <= 0 || t0 >= t) continue; optixTraverse(V.fat[l], o, d, fmaxf(t0 - 2 * V.fr[l], 0.f), fminf(t1, t) + 2 * V.fr[l], 0.f, 255, OPTIX_RAY_FLAG_NONE, 1, 0, 0, x, y, z, p3, p4, p5, p6, p7, p8, p9); }
  if (!p9) return f3(0.f); if (V.fshade) { float3 wi, lw; float l; bool ok = false; for (int i = 0; i < 4 && !ok; i++) ok = lightPoint(p9 - 1, 1.f, o, r, wi, l, lw, nullptr, false, nullptr); if (!ok || blocked(o, wi, TSTOP(l, o))) return f3(0.f); }      // to a point that shines this way: a lamp's middle may lie inside its own housing
  return f3(__uint_as_float(x), __uint_as_float(y), __uint_as_float(z));
}
FN float3 waveCol(float lam) { const float a = 21.71348444564851f, N = .9707633294863183f, q = 1 / (1 + expf(-a * (lam - .5554867905834258f))), f = (lam - .38f) / .005f; const int i = (int)f; return lerp3(P.spec[i], P.spec[i + 1], f - i) * (N / (a * q * (1 - q) * .4f)); }      // colour weight of a wavelength, as in splitLight
FN void wmatte(const Surf& s, float3 n, float foot, uint side, Rng& r, float w, uint med) {      // a camera path ends (or partly ends) on something matte: note the patch, and ask for light at this very point
  const uint own = OWN(side, s); if (!P.wd.light) { fineReg(s.p, n, foot, own, r, w); return; }
  float sz; const int l = fineLevel(foot, r, sz); bool fr = false; const int i = insert(P.fkey, P.fcap, fineKey(s.p + P.foff, n, l, sz, own | P.open << 1), &fr); if (i < 0) return;
  CellP q; q.p = s.p + n * lift(s.p, n); q.n = octEnc(n); q.inst = own >> 2; if (fr) putPoint(P.fpos, i, q, true, 0.f); atomicAdd(&P.wd.cn[i], 1u); uint at = atomicAdd(P.wd.rn, 1u);
  if (at >= P.wd.rcap) at = (uint)((unsigned long long)hashu(at * 0x9e3779b9u ^ P.frame) * (at + 1ull) >> 32);      // full: one chosen at random makes way or this one goes, so that all have the same chance (Vitter 1985). Else the places seen last would be missing, one corner of the picture
  if (at < P.wd.rcap) P.wd.rec[at] = {q.p, (uint)i, q.n, own, med};
}
// Aim at lamps. M times a lamp is chosen by the tree and a few points on it are tried (half of all points on a lamp shine the other way); of all these the one that gives most light, by chance in proportion, gets the only ray and speaks for all
// (resampled importance sampling, Talbot, Cline, Egbert 2005). worth(lamp, direction, distance, light, density): what the point gives here if nothing stands in between; zero: nothing.
template <class F> FN bool aim(float3 x, const float3* nn, const Lobe* lb, Rng& r, int M, int K, float u0, const float2* at, F worth, float3& wi, float& t, float3& c) {
  float S = 0, g0 = 0; const float u = u0 >= 0 ? u0 : rnd(r); for (int m = 0; m < M; m++) {
    float pr; const int l = lwPick(x, r, nn, pr, lb, (u + m) / M); if (l < 0) continue; const float b0 = at ? at->x : rnd(r), b1 = at ? at->y : rnd(r);
    for (int k = 0; k < K; k++) { const float y = b0 + (m * K + k) * .7548776662f, z = b1 + (m * K + k) * .5698402910f; const float3 q = f3((k + rnd(r)) / K, y - floorf(y), z - floorf(z)); float3 w, lw; float d, pl; if (!lightPoint(l, pr, x, r, w, d, lw, nullptr, false, &pl, &q)) continue; const float3 v = worth(l, w, d, lw, pl); const float g = v.x + v.y + v.z; if (!(g > 0)) continue; S += g; if (rnd(r) * S < g) { wi = w; t = d; c = v; g0 = g; } } }
  if (!(S > 0)) return false; c *= S / (g0 * (M * K)); return true;
}
// Light for this very place: one lamp now (weighed against the ray finding it, Veach 1995), and a ray on its way for everything else. n: with bumps; through: light from behind a pane
FN bool wspot(WP& p, const Surf& s, float3 ns, float3 n, uint side, bool through) {
  Rng& r = p.r; float3 wi, lw; float t; const float ls = P.wd.lampshare; if (!(P.wd.dbg & 8) && (ls >= 1 || rnd(r) < ls) && aim(s.p, &ns, nullptr, r, P.wd.mlamp, P.wd.mpoint, p.even ? p.v[0].x : -1.f, p.even ? &p.v[1] : nullptr, [&](int, float3 w, float, float3 l, float pl) { const float c = dot(n, w); if (!(c > 0)) return f3(0.f); pl *= P.wd.mlamp; return l * ((through ? 1.f : bumpShadow(ns, n, w)) * (c / PI * pl / (pl + c / PI))); }, wi, t, lw)) p.L += p.T * lampVis(s, wi, t, through) * lw * (1 / fminf(ls, 1.f));
  if (P.wd.dbg & 16) return false; if (P.wd.bshare < 1) { if (rnd(r) >= P.wd.bshare) return false; p.T *= 1 / P.wd.bshare; }
  const float3 d = p.even ? cosDir(n, p.v[2].x, p.v[2].y) : cosDir(n, rnd(r), rnd(r)); p.fl |= WDIFF; if ((dot(d, s.ng) <= 0) != through) return false; if (!through) p.T *= bumpShadow(ns, n, d); p.d = d; p.o = off(s, d); p.u = fmaxf(dot(d, n), 1e-6f) / PI; p.cone = __uint_as_float(octEnc(ns)); p.fl = (p.fl & 0xfeffu & ~WSIDE) | side << 8 | WDIFF; return true;
}
FN float wAimed(uint l, float3 x, float al) { return lSmall(P.ln[P.lleaf[l]].r, al * len(P.wl[l].c - x)); }      // share of lamp l that a highlight al wide looks for by aiming (from x)
// What a pixel sees by way of a curved surface spreads out (ray differentials, Igehy 1999; ray cones with curvature, Akenine-Moller and others 2021). path is kept so that cone x path stays the width of the bundle.
FN float sq3(float3 a) { return dot(a, a); }
FN float bentness(const Hit& h) { const TriRec& q = P.tris[h.prim]; const NMat m = nMat(P.inst[h.inst]); float3 v0, e1, e2; worldTri(h.inst, h.prim, v0, e1, e2); const float3 a = nrmW(m, oct(q.n[0])); return sqrtf(fmaxf(sq3(nrmW(m, oct(q.n[1])) - a) / fmaxf(sq3(e1), 1e-12f), sq3(nrmW(m, oct(q.n[2])) - a) / fmaxf(sq3(e2), 1e-12f))); }
FN void widen(WP& p, float by) { const float w = p.cone * p.path; p.cone = fminf(p.cone + by, .5f); p.path = w / p.cone; }
// What becomes of a path at a surface. ev: 0 leave it to chance, 1 it is mirrored by this pane or water, 2 it ends in light diffused by this pane (chosen and paid for by the caller). false: finished
FN bool wshade(WP& p, WGB& g, const Hit& h, bool hit, int ev, uint px) {
  const float3 o = p.o, d = p.d, wo = -d; const uint depth = p.fl & 255, in = p.fl >> 16; Rng& r = p.r; const bool reg = P.flags & 1;
  const bool cone = P.wd.cone && !reg && p.fl & WBENT && !in && !(p.al > 0); const float ca = fminf(p.cone, P.wd.fgrow) * P.wd.mwide, rb = p.cone * p.path * P.wd.mwide * P.wd.crb;
  if (cone) { float3 ne; if (hit) { ne = nrmW(nMat(P.inst[h.inst]), oct(P.tris[h.prim].ng)); if (dot(ne, d) > 0) ne = -ne; } if (P.wd.cshare >= 1 || rnd(r) < P.wd.cshare) p.L += p.T * lCone(o, d, h.t, rb, ca, hit ? &ne : nullptr, r) * (1 / fminf(P.wd.cshare, 1.f)); }
  if (depth && reg && !in && h.t > .15f) hazeMark(o, d, h.t, rnd(r), maxc(p.T));
  if (depth && !reg && !in && h.t > .15f) { float Tr; p.L += p.T * march(0, o, o, o, d, h.t, 2, rnd(r), Tr); p.T *= Tr; }
  if (!hit) { p.L += p.T * sky(d); if (!(p.fl & WFOUND)) g.alb = f3(1.f); return false; }
  p.path += h.t; const Material& m = P.mats[h.mat]; if (in) p.T *= expv(P.mats[in - 1].sigma * -h.t);
  if (m.kind == EMIT) { if (!reg && !backOf(h, d)) { const uint l = lampOf(h); if (p.fl & WBENT || !lampDrawn(l)) p.L += p.T * m.color * m.strength * moodOf(l) * (cone ? 1 - lSmall(P.wd.glow[l].ext, fminf(rb + ca * h.t, P.wd.fr[P.wd.clev - 1])) : p.al > 0 ? 1 - wAimed(l, o - d * p.fd, p.al) : 1.f); } if (!(p.fl & WFOUND)) g.alb = f3(1.f); return false; }
  Surf s; surface(h, o, d, m, p.cone * p.path * P.lodk, s);
  if (m.kind == GLASS) {
    float ior = m.ior; if (m.disp > 0 && p.lam < 9) { float3 w = f3(1.f); const bool first = p.lam <= 0; ior += m.disp * splitLight(p.lam, w); if (first && !reg) { if (finite3(p.L)) wacc(px, p.L); p.L = f3(0.f); } }      // the path stays white; its colour is applied at the end, to what was found after the split
    const float eta = s.back ? 1.f / ior : ior, c = dot(s.nv, wo), Fr = fresnel(c, eta); if (c <= 0) return false; p.fl = (p.fl & 0xffffu) | WBENT; const float bw = P.wd.curve > 0 ? P.wd.curve * bentness(h) * p.cone * p.path : 0.f;
    if (fork(p.u, p.uw, r, Fr)) { widen(p, 2 * bw); p.d = norm(s.nv * (2 * c) - wo); if (dot(p.d, s.ng) <= 0) return false; if (in) p.fl |= in << 16; }
    else { widen(p, fabsf(ior - 1) * bw); const float e = 1 / eta, k = 1 - e * e * (1 - c * c); p.d = norm(wo * -e + s.nv * (e * c - sqrtf(fmaxf(k, 0.f)))); if (dot(p.d, s.ng) >= 0) return false; if (!s.back) p.fl |= (h.mat + 1) << 16; }
    p.o = off(s, p.d); p.al = 0;
  } else {
    const float al = s.rough * s.rough, foot = p.path * p.cone, F0 = coatF(m, s, wo); const uint side = p.fl >> 8 & 1; float3 H = s.n, wi; float w = 1;
    if (m.kind == WATER || m.kind == PANE) {
      if (ev ? ev == 1 : fork(p.u, p.uw, r, F0)) { if (al < 1e-5f) wi = mirror(s.nv, s.ng, wo); else { if (!ggxSample(s.nv, wo, al, rnd(r), rnd(r), wi, w, H)) return false; if (dot(wi, s.ng) <= 0) wi = norm(wi - s.ng * (2 * dot(wi, s.ng))); } p.T *= w; p.d = wi; p.o = off(s, wi); p.fl |= WBENT; p.al = 0; }
      else { if (!ev) p.T *= s.col; if (!ev && (m.kind == WATER || fork(p.u, p.uw, r, m.thru))) { p.o = off(s, d); p.fd += h.t; if (m.tex >= 0) p.fl ^= WSIDE; }
        else { if (!(p.fl & WFOUND)) { g.alb = s.col; g.nrm = s.n; } const uint sd = side ^ (uint)(m.tex >= 0); if (reg) { wmatte(s, -s.ng, foot, sd, r, lum(p.T), medIn(in)); return false; } const int i = P.wd.spot > 0 && rnd(r) < P.wd.spot ? -1 : fineFind(s.p, -s.ng, foot, OWN(sd, s), r); if (i < 0) { if (P.wd.dbg & 2) { p.L += p.T * coarseE(s.p, -s.ng, OWN(sd, s), r, false) * (1 / PI); return false; } return wspot(p, s, -s.ng, -s.nv, sd, true); } p.L += p.T * (cellE(P.fval[i], oct(P.fpos[(size_t)i * NPT].n), -s.ng, -s.nv)) * (1 / PI); return false; } }
    } else {
      const bool dm = m.kind == METAL; const float Fr = dm ? 1.f : F0; const float3 kd = dm ? f3(0.f) : s.col * (1 - Fr); if (!(p.fl & WFOUND)) { g.alb = dm ? s.col : kd + f3(Fr); g.nrm = s.n; p.fl |= WFOUND; }
      if (!dm) {
        const bool blur = depth ? s.r0 >= P.wd.rspec && Fr < P.wd.rspecF : s.r0 >= P.rspec && Fr < P.rspecF; const float co = fmaxf(dot(s.nv, wo), 0.f);      // a rough coat, or any coat seen in a mirror or through glass, reflects a blurred world: take it from the light patch and stop there
        if (reg) { wmatte(s, s.ns, foot, side, r, lum(p.T * (kd + (blur ? f3(Fr) : f3(0.f)))), medIn(in)); if (blur) return false; }
        else {
          float3 e, eb = f3(0.f), nb; if (blur) nb = norm(s.nv + (s.nv * (2 * co) - wo) * (1 - al)); const int i = P.wd.spot > 0 && rnd(r) < P.wd.spot ? -1 : fineFind(s.p, s.ns, foot, OWN(side, s), r);
          if (i < 0 && P.wd.dbg & 2) { e = eb = coarseE(s.p, s.ns, OWN(side, s), r, false); } else if (i < 0) { if (blur) p.T *= kd + f3(Fr * specAlb(co, al)); else if (fork(p.u, p.uw, r, Fr)) goto coat; else p.T *= s.col; return wspot(p, s, s.ns, s.n, side, false); }
          else { const CellV& c = P.fval[i]; const float3 n0 = oct(P.fpos[(size_t)i * NPT].n); e = cellE(c, n0, s.ns, s.n); if (blur) eb = tilt(n0, nb) * cellDir(c, nb); }
          p.L += p.T * (1 / PI) * (blur ? kd * e + (Fr * specAlb(co, al)) * eb : kd * e); if (blur) return false;
        }
        if (!fork(p.u, p.uw, r, Fr)) return false;
      }
      coat: p.al = 0; if (!reg && P.wd.gloss > 0 && s.r0 * s.r0 > P.wd.gmin) {      // aim at one lamp that lies in the highlight (the tree of lamps knows its shape)
        const Lobe lb = {wo, s.nv, al, 0}; float t; float3 lw, v; p.al = P.wd.gloss * al; p.fd = 0; p.fl |= WGLOS;
        const float gs = P.wd.gshare; if ((gs >= 1 || rnd(r) < gs) && aim(s.p, &s.ns, &lb, r, P.wd.mgloss, P.wd.mpoint, p.even ? p.v[0].x : -1.f, p.even ? &p.v[1] : nullptr, [&](int l, float3 w, float, float3 e, float) { const float q = wAimed(l, s.p, p.al); float3 H2; if (!(q > 0) || dot(w, s.ng) <= 0) return f3(0.f); const float g = ggxEval(s.nv, wo, w, al, H2) * q; if (!(g > 0)) return f3(0.f); return p.T * e * (dm ? f82(s.col, m.edge, dot(wo, H2)) : f3(1.f)) * g; }, v, t, lw)) p.L += lw * lampVis(s, v, t) * (1 / fminf(gs, 1.f)); }
      if (al < 1e-5f) wi = mirror(s.nv, s.ng, wo); else if (!ggxSample(s.nv, wo, al, p.even ? p.v[2].x : rnd(r), p.even ? p.v[2].y : rnd(r), wi, w, H) || dot(wi, s.ng) <= 0) return false;
      if (dm) p.T *= f82(s.col, m.edge, dot(wo, H)); p.T *= w; p.d = wi; p.o = off(s, wi); widen(p, P.wd.rcone * al + (P.wd.curve > 0 ? 2 * P.wd.curve * bentness(h) * p.cone * p.path : 0.f)); p.fl |= WBENT;
    }
  }
  if (depth >= (uint)P.wd.rr && !(p.fl & WDIFF)) { const float k = fminf(maxc(p.T), .98f); if (rnd(r) >= k) return false; p.T *= 1 / k; }
  p.fl++; return (int)depth + 1 < P.maxDepth;
}
FN void wput(uint px, WP& p) {      // add what a path has found. Cut off while it is still white: cut after it got its colour, red loses more than green and a flower of glass in front of warm lamps turns green
  const uint k = px & 0x7fffffffu; if (!finite3(p.L)) return; float3 v = p.L, c = clampf(v, P.lclamp); if (p.lam > 0 && p.lam < 9) { const float3 S = waveCol(p.lam); const float w = fmaxf(lum(c), 0.f) + 1e-6f; v = S * v; c = S * c; float* a = (float*)&P.split[k]; atomicAdd(a, c.x); atomicAdd(a + 1, c.y); atomicAdd(a + 2, c.z); atomicAdd(a + 3, w); }
  addTo((P.wd.bent ? P.wd.bent : P.accum) + k, c); if (c.x != v.x || c.y != v.y || c.z != v.z) addTo(P.wd.over + k, v - c); if (px >> 31 && P.wd.half) addTo(P.wd.half + k, v);
}
FN bool wdrop(const WP& p, const Hit& h) {      // for measuring: which ways on are left out
  if (!(P.wd.dbg & 0xf00) || p.fl & WDIFF) return false; const uint k = P.mats[h.mat].kind; return P.wd.dbg & (p.al > 0 ? 256 : k == GLASS ? 512 : k == PANE || k == WATER ? 1024 : 2048);
}
// Straight looks: a look goes on through panes and water to what lies behind. Lamps, sky and haze are cheap to read, so every look counts them all; everything else it meets (what panes mirror, light diffused in panes,
// the solid surface at the end) is a candidate, and one of them, chosen in proportion to its share in the pixel, stands for all and is shaded.
extern "C" __global__ void __raygen__wfirst() {
  uint3 li = optixGetLaunchIndex(); uint base = P.sppBase, part = 0; if (P.wd.plist) { const uint e = P.wd.plist[li.x], q = e & 0x7fffffu; li.x = q % P.w; li.y = q / P.w; part = e >> 23; base = P.wd.done[q] + part * P.spp; } const uint k = li.y * P.w + li.x; float3 L = f3(0.f), Lh = L, Le = L, alb = L, nrm = L; Rng r = seed(k, P.frame + part * 7919, 100); const bool reg = P.flags & 1;
  for (int j = 0; j < P.spp; j++) {
    const WPat pt = wpat(li.x, li.y, base + j); const float2 q = wpat2(pt, 0), q2 = wpat2(pt, 1), q3 = wpat2(pt, 2); float W = 0; int cev = 0; Hit ch = {}; const uint kh = k | (base + j & 1) << 31; float3 cT = f3(0.f), Lj = f3(0.f), Lk = Lj, o, d, T = f3(1.f); uint cside = 0; cameraRayAt(li.x, li.y, q.x, q.y, o, d); float t0 = 0; uint side = 0;
    for (int n = 0; n < 8; n++) {
      Hit h; const bool hit = trace(0, o, d, t0, FARR, h);
      if (reg && h.t - t0 > .15f) hazeMark(o + d * t0, d, h.t - t0, q2.x, maxc(T));
      if (!reg && h.t - t0 > .15f) { float Tr; const float3 hz = march(0, o, o, o + d * t0, d, h.t - t0, n ? 1 : P.marchSteps, n ? rnd(r) : q2.x, Tr); if (!(P.wd.dbg & 64)) Lj += T * hz; T *= Tr; }
      if (!hit) { Lj += T * sky(d); alb += T; break; } const Material& m = P.mats[h.mat];
      if (m.kind == EMIT) { alb += T; if (!reg && !backOf(h, d)) { const uint l = lampOf(h); if (!lampDrawn(l)) { const float3 v = T * m.color * m.strength * moodOf(l); if (P.wd.apart) Lk = v; else Lj += v; } } break; }
      auto offer = [&](float3 c, int ev) { const float w = maxc(c); W += w; if (rnd(r) * W < w) { ch = h; cT = c / fmaxf(w, 1e-20f); cev = ev; cside = side; } };
      if (m.kind != PANE && m.kind != WATER) { offer(T, 0); break; }
      Surf s; surface(h, o, d, m, 0, s); const float F0 = coatF(m, s, d); offer(T * F0, 1); T *= s.col * (1 - F0); if (m.kind == PANE) { offer(T * (1 - m.thru), 2); T *= m.thru; } if (maxc(T) < 1e-3f) break; if (m.tex >= 0) side ^= 1; t0 = h.t + 1e-4f + 1e-6f * h.t;
    }
    if (Lk.x + Lk.y + Lk.z > 0 && lampLook(k, q, Lk)) Lk = f3(0.f); Le += Lk;
    if (P.wd.ser) optixReorder(W > 0 ? (cev == 1 ? 1u : cev == 2 ? 2u : P.mats[ch.mat].kind == GLASS ? 3u : P.mats[ch.mat].kind == METAL ? 4u : 5u) : 0u, 3);
    if (W > 0 && P.wd.gsplit > 1 && !cev && P.mats[ch.mat].kind == GLASS) {      // a bundle that meets glass falls apart into many: it is followed several times (wonward), each time with a colour and a side of its own
      const float tt = ch.t - fminf(.5f * ch.t, 1e-3f + 1e-5f * ch.t); const uint at = atomicAdd(P.wd.qn, 1u); if (at < P.wd.qcap) P.wd.q[at] = {o + d * tt, d, cT * W, tt, P.pixAngle, q2.y, r.s, cside << 8 | WSPLIT, kh, -q3.x, 0.f, 0.f, base + j}; rnd(r); rnd(r);
    } else if (W > 0 && !(P.wd.dbg & 32)) {
      WP p; p.r = r; p.o = o; p.d = d; p.T = cT * W; p.L = f3(0.f); p.path = 0; p.cone = P.pixAngle; p.u = q2.y; p.uw = 1; p.lam = -q3.x; p.al = p.fd = 0; p.even = P.wd.even; p.v[0] = wpat2(pt, 3); p.v[1] = wpat2(pt, 4); p.v[2] = wpat2(pt, 5); p.fl = cside << 8; WGB g = wg0();
      if (wshade(p, g, ch, true, cev, kh) && !(P.wd.dbg & 128 && p.fl & WBENT) && !wdrop(p, ch)) { const float go = P.wd.go * maxc(p.T); if (go >= 1 || rnd(p.r) < go) { if (go < 1) p.T *= 1 / go; const uint at = atomicAdd(P.wd.qn, 1u); if (at < P.wd.qcap) P.wd.q[at] = {p.o, p.d, p.T, p.path, p.cone, p.u, p.r.s, p.fl, kh, p.lam, p.al, p.fd, base + j}; } }
      if (P.wd.bent && p.fl & (WDIFF | WGLOS)) wacc(kh, p.L); else Lj += p.L; alb += g.alb * W; nrm += g.nrm * W; r = p.r; rnd(r);      /* L here is still white and before any split: light found after a split only exists in wonward */
    }
    if (!finite3(Lj)) Lj = f3(0.f); { const float3 c = clampf(Lj, P.lclamp); if (c.x != Lj.x || c.y != Lj.y || c.z != Lj.z) addTo(P.wd.over + k, Lj - c); L += c; } if (base + j & 1) Lh += P.wd.zlcap ? Lj : Lj + Lk;
  }
  if (reg) return; if (Le.x + Le.y + Le.z > 0) addTo(P.wd.lcam + k, Le); if (P.wd.half) addTo(P.wd.half + k, Lh);
  addTo(P.accum + k, L); atomicAdd((float*)&P.accum[k] + 3, (float)P.spp); addTo(P.albedo + k, alb); addTo(P.normal + k, nrm);
}
// Every lamp that looks smaller than a pixel or so: a few rays from the camera to points on it, and what gets through is laid over the pixels around, with the camera's own filter. No pixel has to find it by luck.
// (The path tracing literature's connection of a lamp's point straight to the lens, Veach 1997, used for all lamps of the list at once.)
FN float bhf(float x) { const float v = x * (1 / 3.f) + .5f; if (!(v > 0 && v < 1)) return 0; const float c = cosf(2 * PI * v), c2 = 2 * c * c - 1, c3 = (4 * c * c - 3) * c; return (.35875f - .48829f * c + .14128f * c2 - .01168f * c3) * (1 / (.35875f * 3)); }
// What comes through from a point of lamp l at distance t: panes and water dim it, anything else hides it. The ray goes all the way and has to meet that very lamp first (camera1, 86829dd, d056352): one that stops short of it does not notice a cover in the lamp's
// own plane, and of lamps that are stored several times on one spot only one may count.
FN bool wtwin(uint inst, uint a, uint b) { float3 p, q, e1, e2, g1, g2; worldTri(inst, a, p, e1, e2); worldTri(inst, b, q, g1, g2); const float3 m = p - q + (e1 + e2 - g1 - g2) * (1 / 3.f); return dot(m, m) < 1e-4f * len(cross(g1, g2)); }
FN float3 wseen(float3 o, float3 d, float t, uint l, uint tri) {
  float3 T = f3(1.f); float t0 = 0; const float near = t * (1 - 1e-3f) - 2e-3f, beyond = t * (1 + 1e-3f) + 2e-3f;
  for (int i = 0; i < 24; i++) {
    Hit h; if (!trace(0, o, d, t0, beyond, h)) break; const Material& m = P.mats[h.mat]; if (m.kind == EMIT && P.il[h.inst] + P.tris[h.prim].t[1] == l) { if (h.t < near || backOf(h, d) || (h.prim != tri && wtwin(h.inst, h.prim, tri))) return f3(0.f); break; }
    if (m.kind != PANE && m.kind != WATER) return f3(0.f); Surf s; surface(h, o, d, m, 0, s); T *= s.col * (1 - coatF(m, s, d)); if (m.kind == PANE) T *= m.thru; if (maxc(T) < 1e-3f) return f3(0.f); t0 = h.t + 1e-4f + 1e-6f * h.t;
  } return T * fogT(o, d, t);
}
// How far does the light of every lamp get? Rays from points on it, by the cosine: the share that gets farther than 2, 8 and 32 m; and rays that leave nearly level, for far places are never straight above: 128, 512, 2048 m. For the city, once, while loading (wildReach).
// Lamps inside solid glass (a filament in its bulb, a candle in a glass float). Aiming stops at glass, so their light came by luck alone: a filament a kilometre away, seen in the sea, is hit once in many thousand paths and then blinds its pixel. And where a cone had
// taken the lamp over from the rays, nobody counted it. But all of it leaves through a small ball: so aim at the ball, let the ray go on through the glass, and see whether it ends on the lamp. bulbRay does that; its mean over the ball's disc, times the disc, is what the lamp sends
// this way. Exactly the paths it stands for are taken out where they are found by luck: those that met the first glass, and nothing but glass from there on, less than BULBWAY radii of way before the lamp. After Hanika, Droske, Fascione 2015 and Zeltner, Georgiev, Jakob 2020, who search the way through
// the glass; here the ball is so small that chance finds it.
#define BULBWAY 4.f
#define BULBGAP 1.f      // glass, more air than this, glass: a new beginning
FN float3 bulbRay(float3 o, float3 d, uint l, float R, Rng& r) {
  float3 T = f3(1.f), sig = f3(0.f); bool in = false, begun = false; float way = 0;
  for (int i = 0; i < 24; i++) {
    Hit h; if (!trace(0, o, d, 0.f, FARR, h)) return f3(0.f); const Material& m = P.mats[h.mat]; if (begun) { way += h.t; if (way > BULBWAY * R || !in && h.t > BULBGAP) return f3(0.f); } if (in) T *= expv(sig * -h.t);
    if (m.kind == EMIT) return lampOf(h) == l && !backOf(h, d) ? T * m.color * m.strength * moodOf(l) : f3(0.f);
    Surf s; surface(h, o, d, m, 0, s); if (m.kind == GLASS) { begun = true; const float eta = s.back ? 1.f / m.ior : m.ior, c = -dot(s.nv, d), F = fresnel(c, eta); if (!(c > 0)) return f3(0.f);
      if (rnd(r) < F) { d = norm(d + s.nv * (2 * c)); if (dot(d, s.ng) <= 0) return f3(0.f); } else { const float e = 1 / eta, k = 1 - e * e * (1 - c * c); d = norm(d * e + s.nv * (e * c - sqrtf(fmaxf(k, 0.f)))); if (dot(d, s.ng) >= 0) return f3(0.f); in = !s.back; sig = in ? m.sigma : f3(0.f); } o = off(s, d); continue; }
    if (begun || m.kind != PANE && m.kind != WATER) return f3(0.f); T *= s.col * (1 - coatF(m, s, d)); if (m.kind == PANE) T *= m.thru; if (maxc(T) < 1e-3f) return f3(0.f); o = off(s, d);
  } return f3(0.f);
}
FN float bulbLit(const LGlow& g, float3 d) { return fmaxf(-dot(g.n, d), 0.f) + g.round; }      // what a cone takes the lamp for: light sent towards -d, by brightness
// Which lamps stand in solid glass, and how large is it? Rays from points on the lamp, through the glass to its last surface. Once, while loading
extern "C" __global__ void __raygen__wbulb() {
  const uint a = optixGetLaunchIndex().x; const WLight& f = P.wl[a]; LGlow& G = P.wd.glow[a]; Rng r = seed(a, 78, 5); const bool flip = turned(P.inst[f.inst]); int n = 0, glass = 0; float R2 = 0;
  for (int i = 0; i < P.spp; i++) {
    float3 v0, e1, e2; worldTri(f.inst, f.tri0 + min((uint)(rnd(r) * f.ntri), f.ntri - 1), v0, e1, e2); float3 g = cross(e1, e2); if (flip) g = -g; const float A = len(g); if (!(A > 1e-14f)) continue; g *= 1 / A; const float su = sqrtf(rnd(r)), v = rnd(r);
    const float3 p = v0 + e1 * (su * (1 - v)) + e2 * (su * v); float3 o = p + g * liftL(P.inst[f.inst], p, g, e1, e2), d = cosDir(g, rnd(r), rnd(r)); n++;
    for (int k = 0; k < 8; k++) { Hit h; if (!trace(0, o, d, 0.f, P.wd.bulbmax, h)) break; const Material& m = P.mats[h.mat]; if (m.kind != GLASS) break; if (!k) glass++; const float3 x = o + d * h.t - f.c; R2 = fmaxf(R2, dot(x, x)); Surf s; surface(h, o, d, m, 0, s); const float eta = s.back ? 1.f / m.ior : m.ior, c = -dot(s.nv, d), e = 1 / eta, q = 1 - e * e * (1 - c * c); if (!(c > 0) || !(q > 0)) break; d = norm(d * e + s.nv * (e * c - sqrtf(q))); o = off(s, d); }
    if (n == 6 && !glass) return;
  }
  if (glass * 4 < n || R2 > P.wd.bulbmax * P.wd.bulbmax) return; G.bulb = fmaxf(1.15f * sqrtf(R2), G.ext); G.ext = G.bulb; atomicAdd(P.wd.nbulb, 1u);
}
extern "C" __global__ void __raygen__wreach() {
  const uint a = optixGetLaunchIndex().x; const WLight& f = P.wl[a]; Rng r = seed(a, 77, 5); float n[6] = {}, S[2] = {}; const bool flip = turned(P.inst[f.inst]);
  for (int i = 0; i < P.spp; i++) {
    float3 v0, e1, e2; worldTri(f.inst, f.tri0 + min((uint)(rnd(r) * f.ntri), f.ntri - 1), v0, e1, e2); float3 g = cross(e1, e2); if (flip) g = -g; const float A = len(g); if (!(A > 1e-14f)) continue; g *= 1 / A;
    const float su = sqrtf(rnd(r)), v = rnd(r); const float3 p = v0 + e1 * (su * (1 - v)) + e2 * (su * v), o = p + g * (1e-4f + 1.5e-6f * (fabsf(p.x) + fabsf(p.y) + fabsf(p.z))); const bool level = P.wd.level && i & 1; float3 d; float w = A;
    if (level) { const float z = (rnd(r) - .5f) * .3f, ph = 2 * PI * rnd(r), c = sqrtf(1 - z * z); d = f3(c * cosf(ph), c * sinf(ph), z); float k = dot(d, g); if (k < 0) { d.x = -d.x; d.y = -d.y; k = dot(d, g); } if (!(k > 0)) continue; w *= k; } else d = cosDir(g, rnd(r), rnd(r));
    TRAV(1, o, d, 1e-5f, 3000.f, OPTIX_RAY_FLAG_DISABLE_ANYHIT); const float t = optixHitObjectIsHit() ? optixHitObjectGetRayTmax() : 1e9f; S[level] += w; if (level) { if (t > 128) n[3] += w; if (t > 512) n[4] += w; if (t > 2048) n[5] += w; } else { if (t > 2) n[0] += w; if (t > 8) n[1] += w; if (t > 32) n[2] += w; if (!P.wd.level) { if (t > 128) n[3] += w; if (t > 512) n[4] += w; if (t > 2048) n[5] += w; } }
  }
  float2 e = {0.f, 0.f}; for (int k = 0; k < 6; k++) { const float s = S[k > 2 && P.wd.level]; n[k] = s > 0 ? n[k] / s : 0.f; } uint q = 0; for (int k = 0; k < 5; k++) q |= (uint)(n[k] * 63 + .5f) << 6 * k; ((uint*)P.wd.reach)[a] = q; ((uint*)P.wd.sees)[a] = (uint)(n[5] * 65535 + .5f);
}
// The lamps drawn from the list, in three steps, each a dense list of its own (wildLamps): a kernel picks those in view that are drawn at all; most of them stand behind something, so a few rays find out (wlamp); the others are drawn in pieces of 64 rays (wdraw), so that no thread has to do a whole street of light alone.
FN int lampRays(const WLight& f, float rp, float d2) { return rp < P.wd.small ? min(max((int)(P.wd.lrays * f.rad * f.rad / (d2 * sq(P.pixAngle))), P.wd.lrays), 256) : max((int)(P.wd.trays * 2 * rp), P.wd.lrays); }
// The light lamp l would give here if nothing stood in between, in pixels of white.
FN float lampAll(uint l, float3 v) { const LGlow& g = P.wd.glow[l]; const float d2 = dot(v, v), hw = .5f * P.w; return maxc(g.e) * maxc(moodOf(l)) * (fmaxf(-dot(g.n, v) / sqrtf(d2), 0.f) + g.round) / d2 * hw * hw / dot(P.cam.r, P.cam.r); }
FN float lampSure(float all) { return fminf(fmaxf(all / P.wd.lgo, .15f), 1.f); }
// ltest rays estimate which part of a lamp can be seen. If none gets through, it is drawn only by chance, the likelier the more light it would give (surely from lgo pixels of white on), and its rays count for as much more: the mean stays right.
// The part that can be seen also says how many rays it needs: a lamp behind leaves or a railing is luck, and it is the same luck for any number of looks (seen first by camera1 and lamprays1). With K rays the scatter is all sqrt(f (1 - f) / K);
// against what the pixel shows, 1 + all f, it is to stay below leps.
extern "C" __global__ void __raygen__wlamp() {
  const uint l = P.wd.lsee[optixGetLaunchIndex().x]; const WLight f = P.wl[l]; const float3 o = P.cam.o, v = f.c - o; const float d2 = dot(v, v), way = turned(P.inst[f.inst]) ? -1.f : 1.f; Rng r = seed(l, P.frame, 91); uint chance = 0; int K = lampRays(f, P.ln[P.lleaf[l]].r / (P.pixAngle * sqrtf(d2)), d2);
  if (const float R = P.wd.glow ? P.wd.glow[l].bulb : 0.f; R > 0) {      // in glass: rays to the ball around it
    const float all = lampAll(l, v), p = lampSure(all), t = sqrtf(d2); const float3 w = v / t; float3 a, b; basis(w, a, b); float s1 = 0, s2 = 0; const int T = 32; const float big = PI * R * R / fmaxf(bulbLit(P.wd.glow[l], w), 1e-20f), to = big / fmaxf(maxc(P.wd.glow[l].e) * maxc(moodOf(l)), 1e-20f);      // big: ball over lamp, so one ray in big hits, and the scatter of a ray is about big whatever the few test rays say
    const auto rays = [&](float s1, float s2) { const float e = all / (1 + all * s1); return min(max((int)(e * e * fmaxf(s2, .5f * big) / sq(P.wd.leps > 0 ? P.wd.leps : .1f)), 64), P.wd.bulbk); }; for (int k = 0; k < T; k++) { const float q = R * sqrtf((k + rnd(r)) / T), u = 2 * PI * k * .6180339887f; const float x = maxc(bulbRay(o, norm(v + a * (q * cosf(u)) + b * (q * sinf(u))), l, R, r)) * to; s1 += x; s2 += x * x; if (k == 15 && !(s1 > 0) && p < 1) break; }
    if (!(s1 > 0)) { if (rnd(r) >= p) return; chance = 0x80000000u; K = rays(1, 0); } else { s1 /= T; s2 = fmaxf(s2 / T - s1 * s1, 0.f); K = rays(s1, s2); }
  } else
  if (P.wd.ltest > 0 && P.wd.glow) { const float all = lampAll(l, v), p = lampSure(all); const int T = p < 1 ? (P.wd.ltest + 1) / 2 : P.wd.ltest; int open = 0, n = 0; for (int k = 0; k < 4 * T && n < T && (p >= 1 || !open); k++) {
    const uint t = f.tri0 + min((uint)(rnd(r) * f.ntri), f.ntri - 1); float3 v0, e1, e2; worldTri(f.inst, t, v0, e1, e2); const float b = sqrtf(rnd(r)), c = rnd(r); const float3 q = v0 + e1 * (b * (1 - c)) + e2 * (b * c) - o; if (way * dot(cross(e1, e2), q) >= 0) continue; n++; const float s = len(q); open += P.wd.seen ? maxc(wseen(o, q / s, s, l, t)) > 0 : !blocked(o, q / s, TSTOP0(s, o)); }
    if (!open && p < 1) { if (rnd(r) >= p) return; chance = 0x80000000u; }
    if (p >= 1 && P.wd.leps > 0) { const float g = (open + .5f) / (n + 1), e = all / (1 + all * g); K = max(K, (int)fminf(e * e * g * (1 - g) / sq(P.wd.leps), (float)P.wd.lmax)); } }
  const int n = (K + 63) / 64; const uint at = atomicAdd(P.wd.ln + 1, (uint)n); for (int i = 0; i < n && at + i < P.wd.lcap; i++) P.wd.ldraw[at + i] = make_uint2(l | chance, (uint)i | (uint)K << 10);
}
extern "C" __global__ void __raygen__wdraw() {
  const uint2 job = P.wd.ldraw[optixGetLaunchIndex().x]; const uint l = job.x & 0x7fffffffu; const WLight f = P.wl[l]; const float3 v = f.c - P.cam.o; const float k2 = dot(P.cam.r, P.cam.r), ik = 1 / k2; const float3 F = cross(P.cam.u, P.cam.r) * ik; const float shift = dot(P.cam.f, P.cam.u) * ik, hw = .5f * P.w;
  if (const float R = P.wd.glow ? P.wd.glow[l].bulb : 0.f; R > 0) {      // in glass: rays to the ball around it
    Rng r = seed(l, P.frame, 55 + 16 * (job.y & 1023u)); const int K = job.y >> 10, part = job.y & 1023u; const float t = len(v), go = (job.x >> 31 ? 1 / lampSure(lampAll(l, v)) : 1.f) * PI * R * R / (t * t * K); const float3 w = v / t; float3 a, b; basis(w, a, b); const float u0 = rnd(r);
    for (int k = 64 * part; k < min(K, 64 * part + 64); k++) {
      const float q = R * sqrtf((k + rnd(r)) / K), u = 2 * PI * (k * .6180339887f + u0); const float3 wi = norm(v + a * (q * cosf(u)) + b * (q * sinf(u))); const float c = dot(wi, F); if (c <= 0) continue; const float iz = 1 / c, X = (dot(wi, P.cam.r) * ik * iz + 1) * hw, Y = (dot(wi, P.cam.u) * ik * iz - shift) * hw + .5f * P.h; if (X < -2 || Y < -2 || X > P.w + 2 || Y > P.h + 2) continue;
      const float3 e = bulbRay(P.cam.o, wi, l, R, r) * (fogT(P.cam.o, wi, t) * go * (iz * iz * iz * hw * hw * ik)); if (!(maxc(e) > 0) || !finite3(e)) continue;
      const int x0 = (int)floorf(X - 2.f) + 1, y0 = (int)floorf(Y - 2.f) + 1; for (int y = max(y0, 0); y < min(y0 + 4, P.h); y++) { const float fy = bhf(y + .5f - Y); if (fy > 0) for (int x = max(x0, 0); x < min(x0 + 4, P.w); x++) { const float fx = bhf(x + .5f - X); if (fx > 0) addTo(P.wd.lamp + (size_t)y * P.w + x, e * (fx * fy)); } }
    } return;
  }
  // How much each of its triangles shows of itself, summed up exactly; the rays then only have to find out what stands in between, and go to where the light is.
  Rng r = seed(l, P.frame, 55); const float3 o = P.cam.o; const int M = min((int)f.ntri, 128), K = job.y >> 10, part = job.y & 1023u; const float3 mood = moodOf(l); const float way = turned(P.inst[f.inst]) ? -1.f : 1.f; float w[128], S = 0; const float jt = rnd(r);
  auto tri = [&](int i) { return f.tri0 + (M == (int)f.ntri ? (uint)i : min((uint)((i + jt) * f.ntri / M), f.ntri - 1)); };
  for (int i = 0; i < M; i++) { const uint t = tri(i); float3 v0, e1, e2; worldTri(f.inst, t, v0, e1, e2); const float3 g = cross(e1, e2), c = v0 + (e1 + e2) * (1 / 3.f) - o; const float d2 = dot(c, c), k = way * -dot(g, c); w[i] = k > 0 ? .5f * k / (d2 * sqrtf(d2)) * maxc(triLe(t)) : 0.f; S += w[i]; }
  if (!(S > 0)) return;
  const float go = job.x >> 31 ? 1 / lampSure(lampAll(l, v)) : 1.f;
  float cum = 0; int i = -1; const float u0 = rnd(r), b0 = rnd(r), c0 = rnd(r);
  for (int k = 64 * part; k < min(K, 64 * part + 64); k++) {
    const float want = (k + u0) * S / K; while (i < M - 1 && (i < 0 || cum <= want)) cum += w[++i]; if (!(w[i] > 0)) continue; const uint ti = tri(i); float3 v0, e1, e2; worldTri(f.inst, ti, v0, e1, e2); const float3 g = cross(e1, e2);
    float b = b0 + k * .7548776662f, c = c0 + k * .5698402910f; b = sqrtf(b - floorf(b)); c -= floorf(c); const float3 q = v0 + e1 * (b * (1 - c)) + e2 * (b * c) - o; const float d2 = dot(q, q), t = sqrtf(d2), cl = way * -dot(g, q); if (cl <= 0) continue; const float3 wi = q / t;
    const float a = dot(wi, F); if (a <= 0) continue; const float iz = 1 / a, X = (dot(wi, P.cam.r) * ik * iz + 1) * hw, Y = (dot(wi, P.cam.u) * ik * iz - shift) * hw + .5f * P.h; if (X < -2 || Y < -2 || X > P.w + 2 || Y > P.h + 2) continue;
    const float3 e = (P.wd.seen ? wseen(o, wi, t, l, ti) : segVis(o, wi, t)) * mood * triLe(ti) * (go * .5f * cl / (d2 * t) * (S / (w[i] * K)) * ((float)f.ntri / M) * (iz * iz * iz * hw * hw * ik)); if (!(maxc(e) > 0) || !finite3(e)) continue;      // solid angle to area on the picture, in pixels
    const int x0 = (int)floorf(X - 2.f) + 1, y0 = (int)floorf(Y - 2.f) + 1; for (int y = max(y0, 0); y < min(y0 + 4, P.h); y++) { const float fy = bhf(y + .5f - Y); if (fy > 0) for (int x = max(x0, 0); x < min(x0 + 4, P.w); x++) { const float fx = bhf(x + .5f - X); if (fx > 0) addTo(P.wd.lamp + (size_t)y * P.w + x, e * (fx * fy)); } }
  }
}
// ---- light for the patches. Every matte point a camera path ended on may ask for light: one lamp chosen by the tree, one ray for what the surroundings send back. What it learns belongs to its whole patch. So the rays go
// where the picture looks, by themselves (path space filtering: Keller, Dahm, Binder 2014; Binder, Fricke, Keller 2019). Surroundings are read from coarse cells, which are lit by the same paths going on (as in GI-1.0, Boisse et al. 2023).
struct WEnd { float3 p, n, alb; uint own, med; bool on; };      // where a light-gathering ray came to rest: a matte place that reflects alb of what arrives there
// A ray for the surroundings meets something matte under a coat. Taking what the coat mirrors as if it came evenly from everywhere is right for its strength but not for what it shows: still water at a flat angle mirrors the lit skyline and not the dark sky, and white masts above it lost a tenth of their light.
// So a smooth coat that sends on more than wcoat of the light is followed like any mirror, as often as its share. Returns that share, 0: blurred as before.
FN float coatShare(const Material& m, const Surf& s, float F) { if (s.rough * s.rough > P.wd.rough) return 0; const float ps = F / (F + maxc(s.col) * m.bumpK * (1 - F) + 1e-6f); return ps > P.wd.wcoat ? ps : 0.f; }
FN bool coatStep(const Surf& s, float3 wo, float F, float ps, Rng& r, float3& T, float3& o, float3& d) { const float al = s.rough * s.rough; float w = 1; float3 H = s.n, wi; if (al < 1e-5f) wi = mirror(s.nv, s.ng, wo); else if (!ggxSample(s.nv, wo, al, rnd(r), rnd(r), wi, w, H) || dot(wi, s.ng) <= 0) return false; T *= F * w / ps; d = wi; o = off(s, wi); return true; }
// Follows a ray through glass, off mirrors, to the first matte surface. L: light found on the way. pb: density of its direction where it left (x, n), for lamps that aiming could have found as well (Veach 1995); 0: those are not counted
FN WEnd wfollow(float3 o, float3 d, float pb, float3 x, float3 xn, uint side, Rng& r, float3& L, float& dist, float mul = 1, uint med = 0) {
  WEnd z; z.on = false; z.med = 0; float3 T = f3(1.f), sig = med ? rgbe(med) : f3(0.f); L = f3(0.f); bool free = false; float fd = 0; dist = 1e3f;
  for (int depth = 0; depth < 64; depth++) {      // as many surfaces as in the exact pictures. A constant: with the bound read from P.maxDepth the same loop lost 2 % of the light (OptiX 9, 25 December; reason not found)
    Hit h; TRAV(0, o, d, 0.f, FARR, OPTIX_RAY_FLAG_DISABLE_ANYHIT); const bool hit = optixHitObjectIsHit(); optixReorder(hit ? P.mats[HITMAT(0)].kind : 7u, 3); if (hit) hitRead(h, 0); else h.t = FARR; if (!depth) dist = h.t;
    if (h.t > .15f && sig.x + sig.y + sig.z == 0) { float Tr; L += T * march(0, o, o, o, d, h.t, 2, rnd(r), Tr); T *= Tr; }
    const bool wide = free && P.wd.cone && P.wd.bcone > 0 && sig.x + sig.y + sig.z == 0;      // matte light by way of a mirror or glass: lamps are looked for in a cone a few degrees wide, so what they cast is a little blurred, but no longer found by luck (path space regularization, Kaplanyan and Dachsbacher 2013)
    if (wide) { float3 ne; if (hit) { ne = nrmW(nMat(P.inst[h.inst]), oct(P.tris[h.prim].ng)); if (dot(ne, d) > 0) ne = -ne; } L += T * lCone(o, d, h.t, .005f, P.wd.bcone, hit ? &ne : nullptr, r); }
    if (!hit) { L += T * sky(d); return z; } const Material& m = P.mats[h.mat]; T *= expv(sig * -h.t); Surf s; surface(h, o, d, m, 0, s, true); const float3 wo = -d;
    if (m.kind == EMIT) { if (!s.back && (free ? !(P.wd.dbg & 4096) : pb > 0 && !(P.wd.dbg & 8192))) L += T * glowOf(m, s) * (free ? (wide ? 1 - lSmall(P.wd.glow[lampOf(h)].ext, fminf(.005f + P.wd.bcone * h.t, P.wd.fr[P.wd.clev - 1])) : 1.f) : pb / (pb + mul * hitPdf(h, s, d, x, fd + h.t, &xn, nullptr))); return z; }
    if (m.kind == GLASS) { float white = 10; if (!glassStep(m, s, wo, r, T, d, sig, white)) return z; o = offGlass(s, d, sig, T); free = true; }
    else if (m.kind == WATER || m.kind == PANE) { const float F = coatF(m, s, wo); if (rnd(r) < F) { d = mirror(s.nv, s.ng, wo); o = off(s, d); free = true; } else { T *= s.col; fd += h.t; if (m.kind == WATER || rnd(r) < m.thru) { o = off(s, d); if (m.kind == PANE) side ^= m.tex >= 0; } else { z.on = true; z.p = s.p - s.ng * (lift(s.p, s.ng) + 4e-5f); z.n = -s.ng; z.alb = T * m.bumpK; z.med = medOf(sig); z.own = OWNM(side ^ (uint)(m.tex >= 0), s, z.med); return z; } } }
    else {
      const float al = s.rough * s.rough; const bool dm = m.kind == METAL; const float F = dm ? 1.f : coatF(m, s, wo), ps = dm ? 0.f : coatShare(m, s, F);
      if (ps > 0 && rnd(r) < ps) { if (!coatStep(s, wo, F, ps, r, T, o, d)) return z; free = true; if (depth > 2) { const float q = fminf(maxc(T), 1.f); if (rnd(r) >= q) return z; T *= 1 / q; } continue; }
      if (!dm || al > P.wd.rough) { z.on = true; z.p = s.p + s.ns * (lift(s.p, s.ns) + 4e-5f); z.n = s.ns; z.med = medOf(sig); z.own = OWNM(side, s, z.med); if (dm) z.alb = T * f82(s.col, m.edge, fmaxf(dot(wo, s.n), 0.f)); else z.alb = T * (ps > 0 ? s.col * (m.bumpK * (1 - F) / (1 - ps)) : s.col * (m.bumpK * (1 - F)) + f3(F)); return z; }      // what a coat or rough metal mirrors here is averaged over a whole hemisphere anyway: take the mean of its surroundings
      float w = 1; float3 H = s.n, wi; if (al < 1e-5f) wi = mirror(s.nv, s.ng, wo); else if (!ggxSample(s.nv, wo, al, rnd(r), rnd(r), wi, w, H) || dot(wi, s.ng) <= 0) return z; T *= f82(s.col, m.edge, dot(wo, H)) * w; d = wi; o = off(s, wi); free = true;
    }
    if (depth > 2) { const float q = fminf(maxc(T), 1.f); if (rnd(r) >= q) return z; T *= 1 / q; }
  } return z;
}
FN float3 wlamp(float3 p, float3 n, Rng& r, float3& w, uint med = 0) { float t; float3 lw; if (!aim(p, &n, nullptr, r, 1, P.wd.mpoint, -1.f, nullptr, [&](int, float3 d, float far, float3 l, float pl) { const float k = dot(d, n); return k > 0 ? l * (k * pl / (pl + k / PI)) : f3(0.f); }, w, t, lw)) return f3(0.f); return clampf(segVis(p, w, t) * dim(med, lw, t), P.wd.nclamp); }      // irradiance from one lamp, chosen by the tree
FN bool wread(float3 p, float3 n, uint side, Rng& r, float3& e) {      // light arriving at a place, from the coarse cells
  const int L0 = cLev(p, rnd(r)), L1 = L0 + 2; const float s = P.ccell * (1 << L0); int i = find(P.ckey, P.ccap, cellKey(jitterT(p, n, s, r), n, L0, s, CS(L0))); if (i < 0 || !(P.cval[i].n > 0)) i = find(P.ckey, P.ccap, cellKey(p, n, L0, s, CS(L0))); if (i < 0 || !(P.cval[i].n > 0)) i = find(P.ckey, P.ccap, cellKey(p, n, L1, s * 4, CS(L1)));
  if (i < 0 || !(P.cval[i].n > 0)) return false; e = P.cval[i].e; return true;
}
// Light arriving at a surface that a ray from the haze sees. Here the coarse patches are lit by paths that start where the camera looks, so many of these have none: they aim at one lamp instead of counting as black.
FN float3 hazeE(float3 p, float3 n, uint side, Rng& r) { if (!P.wd.light || !P.wd.hzmiss) return coarseE(p, n, side, r, P.wreg); const float3 q = p + n * (lift(p, n) + 4e-5f); float3 e, w; return wread(q, n, side, r, e) ? e : wlamp(q, n, r, w); }
FN void wleave(float3 p, float3 n, uint side, Rng& r, float3 e) {      // one visit's worth of light for the coarse cell of this place, and for the one four times as wide
  const int L0 = cLev(p, rnd(r)); for (int k = 0; k < 2; k++) { const int l = L0 + 2 * k; const float s = P.ccell * (1 << l); const int i = insert(P.ckey, P.ccap, cellKey(p, n, l, s, CS(l)), nullptr, k ? 24 : NARROW); if (i < 0) continue; float* a = (float*)&P.cacc[i]; atomicAdd(a, e.x); atomicAdd(a + 1, e.y); atomicAdd(a + 2, e.z); atomicAdd(a + 3, 1.f); }
}
// First the surroundings: from places the camera sees, rays go out and visit a few matte places one after the other. Each visit measures the light there and leaves it in the coarse cell.
extern "C" __global__ void __raygen__wboot() {
  const uint li = optixGetLaunchIndex().x; const WRec q = P.wd.rec[P.list[li] & 0x3ffffffu]; Rng r = seed(li, P.frame, 21); const float3 n0 = oct(q.n); float3 L, d = cosDir(n0, rnd(r), rnd(r)); float dist; WEnd a = wfollow(q.p, d, 0, q.p, n0, q.own & 1, r, L, dist, 1, q.med);
  for (int v = 0; v < P.wd.visits && a.on; v++) {
    float3 w; float3 e = wlamp(a.p, a.n, r, w, a.med); d = cosDir(a.n, rnd(r), rnd(r)); const WEnd b = wfollow(a.p, d, fmaxf(dot(a.n, d), 1e-6f) / PI, a.p, a.n, a.own & 1, r, L, dist, 1, a.med); float3 m = f3(0.f); if (b.on && !wread(b.p, b.n, b.own, r, m)) { float3 z; m = wlamp(b.p, b.n, r, z, b.med); } e += clampf(L * PI + b.alb * m, P.gclamp); if (finite3(e)) wleave(a.p, a.n, a.own, r, e); a = b;
  }
}
extern "C" __global__ void __raygen__wgath() {
  const uint li = optixGetLaunchIndex().x, id = P.list[li], M = (id >> 26) + 1; const WRec q = P.wd.rec[id & 0x3ffffffu]; Rng r = seed(li, P.frame, 22); const float3 n = oct(q.n); CellV v = {}; const float u0 = rnd(r), v0 = rnd(r);
  auto add = [&](float3 e, float3 w) { const float k = dot(w, n); const float3 g = n + (w - n * k) / fmaxf(k, .12f); v.vr += g * e.x; v.vg += g * e.y; v.vb += g * e.z; };
  for (uint j = 0; j < M; j++) {
    float3 w, e = wlamp(q.p, n, r, w); if (finite3(e) && maxc(e) > 0) add(e, w); const float x = u0 + j * .7548776662f, y = v0 + j * .5698402910f; w = cosDir(n, x - floorf(x), y - floorf(y)); float3 L; float dist; const WEnd a = wfollow(q.p, w, fmaxf(dot(n, w), 1e-6f) / PI, q.p, n, q.own & 1, r, L, dist);
    if (a.on) { float3 m; if (!wread(a.p, a.n, a.own, r, m)) { float3 z; m = wlamp(a.p, a.n, r, z); } L += a.alb * m * (1 / PI); } L = clampf(L, P.gclamp); if (finite3(L)) add(L * PI, w); v.inv += 1 / fmaxf(dist, .01f);
  }
  float* a = (float*)&P.facc[q.cell]; atomicAdd(a, v.vr.x); atomicAdd(a + 1, v.vr.y); atomicAdd(a + 2, v.vr.z); atomicAdd(a + 3, (float)M); atomicAdd(a + 4, v.vg.x); atomicAdd(a + 5, v.vg.y); atomicAdd(a + 6, v.vg.z); atomicAdd(a + 7, v.inv); atomicAdd(a + 8, v.vb.x); atomicAdd(a + 9, v.vb.y); atomicAdd(a + 10, v.vb.z);
}
extern "C" __global__ void __raygen__wonward() {
  const WWQ& q = P.wd.q[optixGetLaunchIndex().x]; const uint k = q.px, k0 = k & 0x7fffffffu; const int ns = q.fl & WSPLIT ? P.wd.gsplit : 1; Rng r; r.s = q.r;
  for (int i = 0; i < ns; i++) {
    WP p; p.o = q.o; p.d = q.d; p.T = q.T * (1.f / ns); p.L = f3(0.f); p.path = q.path; p.cone = q.cone; p.r = r; p.fl = q.fl & ~WSPLIT; p.u = q.u; p.uw = 1; p.lam = q.lam; p.al = q.al; p.fd = q.fd; p.even = false; p.v[0] = p.v[1] = p.v[2] = make_float2(0.f, 0.f); if (ns > 1) { p.u = (q.u + i) / ns; p.lam = -(-q.lam + i) / ns; }
    const bool found = p.fl & WFOUND; const float w0 = maxc(p.T); WGB g = wg0();
    for (;;) {
      if (p.fl & WDIFF) { float3 L, m; float dist; const WEnd a = wfollow(p.o, p.d, p.u, p.o, oct(__float_as_uint(p.cone)), p.fl >> 8 & 1, p.r, L, dist, P.wd.mlamp); if (a.on) { if (!wread(a.p, a.n, a.own, p.r, m)) { float3 z; m = wlamp(a.p, a.n, p.r, z); } L += a.alb * m * (1 / PI); } p.L += p.T * clampf(L, P.gclamp); break; }
      Hit h; TRAV(0, p.o, p.d, 0.f, FARR, OPTIX_RAY_FLAG_DISABLE_ANYHIT); const bool hit = optixHitObjectIsHit(); optixReorder(hit ? P.mats[HITMAT(0)].kind : 7u, 3); if (hit) hitRead(h, 0); else h.t = FARR; if (!wshade(p, g, h, hit, 0, k)) break;
    }
    r = p.r; if (P.flags & 1) continue; wput(k, p); if (!found) { addTo(P.albedo + k0, g.alb * w0); addTo(P.normal + k0, g.nrm * w0); }
  }
}
