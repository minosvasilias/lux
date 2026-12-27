// The camera of the rival renderer (live_wild.cuh) in small programs instead of two large ones (wsplit=1). The large ones trace six kinds of rays from one place in the code: shadow rays, cones that collect lamps, gathering rays,
// what they meet. Every thread keeps all it knows alive around each of them, and most threads of a group wait for the few that do something else. Here
//   zsee    sends straight looks and shades the first surface; nothing else is traced,
//   zspec   follows what was mirrored or refracted, one ray after the other, regrouped by the kind of surface,
//   zpick   chooses a lamp and a direction for every matte place met by the two before, and traces nothing,
//   zpickg  the same for the highlights of rough metal and coats,
//   zfind   collects the lamps in the cones of what was mirrored or refracted,
//   zround  sends the one ray for the surroundings that every matte place gets; most end on something matte and are done,
//   zmore   follows the few of them that met glass, metal or a coat,
//   zshade  asks whether the lamps chosen in all of the above can be seen.
// Rays wait in lists between them (wavefront path tracing, Laine, Karras, Aila 2013). The same light on average as wfirst and wonward, term by term.
#pragma once
#include "live_wild.cuh"
// Which evenly spread numbers does a place get? look: number of the look, bits 20 up: how many surfaces the path met before (15: a place of the second wave); ~0u: plain random ones
#define ZLATER (15u << 20)
#define ZNTH(look) ((look) >> 20)
#define ZPX 0x07ffffffu      // the pixel in px; above it: kind of light (ZTAG, 3 bits), ZHALF, every second look
FN void zeven(uint px, uint look, Rng& r, int n, float2* v) { if (look != ~0u) { const uint k = px & ZPX; const WPat pt = wpat(k % P.w, k / P.w, look & 0xfffffu); for (int i = 0; i < n; i++) v[i] = wpat2(pt, 3 + i + 3 * ZNTH(look)); } else for (int i = 0; i < n; i++) v[i] = make_float2(rnd(r), rnd(r)); }
#define ZHALF 0x40000000u      // in px of a shadow ray: its light was split into colours before (lum: how much that was)
// Layers for the learned reconstruction (P.lay, net_layers.cuh): px also says which kind of light a ray or a place is about
#define ZTAG(l) ((uint)(l) << 27)
enum { ZA = 0, ZG_ = 1, ZD_ = 2, ZHI = 3, ZC = 4 };      // lamp on a matte place seen straight; surroundings there; matte place seen in a mirror or through glass; highlight on a first coat or metal; the rest
FN uint ztag(uint px, int l) { return P.lay ? (px & ~ZTAG(7)) | ZTAG(l) : px; }
FN void zlay(uint px, float3 L, float lam) {      // L is still white
  if (!finite3(L)) return; const uint k = px & ZPX; const int t = px >> 27 & 7; if (t < 2) { const float l = lum(L); layAdd(k, t ? 13 : 0, L, l * l); return; }
  const float3 S = lam > 0 && lam < 9 ? waveCol(lam) : f3(1.f); layBent(k, L, t == ZC ? f3(0.f) : L, S, t == ZHI ? 15 : 14);
}
FN void zshadow(uint px, float3 o, float3 d, float t, float3 f, float lam) {      // a lamp was chosen: its ray waits
  float l = 0; if (P.lay) l = lam; else if (lam > 0 && lam < 9) { l = fmaxf(lum(f), 0.f) + 1e-9f; f = waveCol(lam) * f; } if (!finite3(f) || !(fmaxf(fabsf(f.x), fmaxf(fabsf(f.y), fabsf(f.z))) > 0)) return;
  if (P.wd.zdim > 0) { const uint k = px & ZPX; const float4 a = P.accum[k]; const float m = maxc(f), lim = P.wd.zdim * (maxc(f3(a.x, a.y, a.z)) / fmaxf(a.w, 1.f) + P.wd.zlow), q = m / lim; if (q < 1) { const uint h = hashu(__float_as_uint(t) ^ __float_as_uint(d.x) * 0x9e3779b9u ^ px); if ((h >> 8) * (1 / 16777216.f) >= q) return; f *= 1 / q; l *= 1 / q; } }      // what would hardly show is asked only with a chance
  const uint at = atomicAdd(P.wd.zn, 1u); if (at < P.wd.zcap) P.wd.zs[at] = {o, t, d, px | (l > 0 && !P.lay ? ZHALF : 0u), f, l};
}
FN void zlamp(const Surf& s, uint px, float3 wi, float t, float3 f, float lam, bool through) { float3 d, o; if (through) { o = off(s, wi); const float3 v = s.p + wi * t - o; t = len(v); d = v / t; } else o = lampFrom(s, wi, t, d); zshadow(px, o, d, t, f, lam); }      // lampVis, later
FN void zput(uint px, float3 L) { wacc(px, L); }
extern "C" __global__ void __raygen__zshade() {
  const ZS* k = P.wd.zs + optixGetLaunchIndex().x; { const float3 o = k->o, d = k->d; if (blocked(o, d, TSTOP(k->t, o))) return; if (P.wd.count) atomicAdd(P.wd.zn + 6, 1u); }
  const ZS q = *k; const float3 f = waveClear(q.o, q.d, q.t, q.f * fogT(q.o, q.d, q.t)); if (!(f.x + f.y + f.z != 0)) return; if (P.lay) { zlay(q.px, f, q.l); return; } const uint px = q.px & ~ZHALF; wacc(px, f);
  if (q.px & ZHALF) { float* a = (float*)&P.split[px & ZPX]; const float3 c = clampf(f, P.lclamp); atomicAdd(a, c.x); atomicAdd(a + 1, c.y); atomicAdd(a + 2, c.z); atomicAdd(a + 3, q.l * (maxc(f) / fmaxf(maxc(q.f), 1e-20f))); }
}
// A matte place on a camera path waits for its lamp and for the ray to its surroundings: the choice is made by a program that traces nothing (zpick), so that many more threads fit on the card. T: what the camera sees of the light arriving there, over pi. look: number of the look, for evenly spread numbers; ~0: random ones
FN void zmatte(const Surf& s, float3 ns, float3 n, float3 T, uint side, bool through, uint px, float lam, Rng& r, uint look, uint med) {
  if (!(maxc(T) > 0) || !finite3(T)) return; const uint at = atomicAdd(P.wd.zn + 3, 1u); rnd(r); if (at < P.wd.pcap) P.wd.zp[at] = {s.p, px, T, lam, octEnc(s.ng), octEnc(ns), octEnc(n), r.s, look, s.prim, s.inst, s.u, s.v, side & 1 | (through ? 2u : 0u), med};
}
FN void zpickAt(uint id) {
  const ZP q = P.wd.zp[id]; Surf s; s.p = q.p; s.ng = oct(q.ng); s.ns = oct(q.ns); s.prim = q.prim; s.inst = q.inst; s.u = q.u; s.v = q.v; s.e = liftI(P.inst[s.inst], s.p, s.ng, extOf(s.prim)); const float3 ns = s.ns, n = oct(q.n); const bool through = q.side & 2; Rng r; r.s = q.r; const int M = q.look != ~0u && ZNTH(q.look) == 15 ? P.wd.mlamp2 : P.wd.mlamp;
  float2 v[3]; zeven(q.px, q.look, r, 3, v);
  const int nl = P.wd.nl, nd = P.wd.nd; const float per = (float)(M * nl) / nd;      // several rays to lamps and to the surroundings for one place
  for (int k = 0; k < nl; k++) {
    float3 wi, lw; float t; const float2 b = make_float2(v[1].x + k * .7548776662f, v[1].y + k * .5698402910f);
    if (aim(s.p, &ns, nullptr, r, M, P.wd.mpoint, (v[0].x + k) / nl, &b, [&](int, float3 w, float far, float3 l, float pl) { const float c = dot(n, w); if (!(c > 0)) return f3(0.f); pl *= per; return l * ((through ? 1.f : bumpShadow(ns, n, w)) * (c / PI * pl / (pl + c / PI))); }, wi, t, lw)) zlamp(s, q.px, wi, t, q.T * dim(q.med, lw, t) * (1.f / nl), q.lam, through);
  }
  for (int k = 0; k < nd; k++) {
    const float x = v[2].x + k * .7548776662f, y = v[2].y + k * .5698402910f; const float3 d = cosDir(n, x - floorf(x), y - floorf(y)); float3 T = q.T * (1.f / nd); if ((dot(d, s.ng) <= 0) != through) continue; if (!through) T *= bumpShadow(ns, n, d); if (P.wd.bshare < 1) { if (rnd(r) >= P.wd.bshare) continue; T *= 1 / P.wd.bshare; }
    if (!(maxc(T) > 0)) continue; const uint at = atomicAdd(P.wd.zn + 1, 1u); if (at < P.wd.dcap) P.wd.zd[at] = {off(s, d), (q.px >> 27 & 7) == ZA ? ztag(q.px, ZG_) : q.px, d, fmaxf(dot(d, n), 1e-6f) / (PI * per), T, q.ns, r.s + k * 0x9e3779b9u, q.side & 1 | (q.look != ~0u ? (q.look & 0xfffffu) + 1 << 1 : 0u), q.lam, q.med};
  }
}
extern "C" __global__ void __raygen__zpick() { zpickAt(optixGetLaunchIndex().x); }
FN void zgloss(const Surf& s, const Hit& h, float3 wo, float al, float3 T, uint px, float lam, Rng& r, uint look, uint med) {      // a rough mirror aims at one lamp that lies in the highlight: waits for zpickg
  if (!(maxc(T) > 0) || !finite3(T)) return; const uint at = atomicAdd(P.wd.zn + 4, 1u); rnd(r); if (at < P.wd.gcap) P.wd.zg[at] = {s.p, px, T, lam, octEnc(s.ng), octEnc(s.ns), octEnc(s.nv), octEnc(wo), r.s, look, s.prim, s.inst, s.u, s.v, al, h.mat, s.col, med};
}
FN int gTries(bool dm, float3 p) { return !dm && len(p - P.cam.o) < P.wd.coatfar ? P.wd.mgnear : P.wd.mgloss; }      // how many lamps a highlight looks at
FN void zpickgAt(uint id) {
  const ZG q = P.wd.zg[id]; Surf s; s.p = q.p; s.ng = oct(q.ng); s.ns = oct(q.ns); s.nv = oct(q.nv); s.prim = q.prim; s.inst = q.inst; s.u = q.u; s.v = q.v; s.e = liftI(P.inst[s.inst], s.p, s.ng, extOf(s.prim)); const float3 wo = oct(q.wo); const float al = q.al, wide = P.wd.gloss * al; const Material& m = P.mats[q.mat]; const bool dm = m.kind == METAL; const float3 edge = m.edge; Rng r; r.s = q.r;
  float2 v[2]; zeven(q.px, q.look, r, 2, v);
  const Lobe lb = {wo, s.nv, al, 0}; float t; float3 lw, wi; const int M = gTries(dm, s.p); if (aim(s.p, &s.ns, &lb, r, M, P.wd.mpoint, v[0].x, &v[1], [&](int l, float3 w, float far, float3 e, float pl) { float k = P.wd.gmis ? 1.f : wAimed(l, s.p, wide); float3 H; if (!(k > 0) || dot(w, s.ng) <= 0) return f3(0.f); float g = ggxEval(s.nv, wo, w, al, H) * k; if (!(g > 0)) return f3(0.f); if (P.wd.gmis) { pl *= M; g *= pl / (pl + ggxPdf(s.nv, wo, H, al)); } return e * (dm ? f82(q.col, edge, dot(wo, H)) : f3(1.f)) * g; }, wi, t, lw)) zlamp(s, q.px, wi, t, q.T * dim(q.med, lw, t), q.lam, false);
}
extern "C" __global__ void __raygen__zpickg() { zpickgAt(optixGetLaunchIndex().x); }
FN void zgo(const WP& p, uint px, uint look) { const uint at = atomicAdd(P.wd.qn, 1u); if (at < P.wd.qcap) P.wd.q[at] = {p.o, p.d, p.T, p.path, p.cone, p.u, p.r.s, p.fl, px, p.lam, p.al, p.fd, look, p.gv, p.gn, p.gs, p.gp}; }
// Coat or ground? A coat that reflects F of the light used to get F of the paths. On black polished stone nearly all light comes from the coat, and it got one path in twenty. So the darker the ground, the more paths the coat gets, each counting for less.
FN float coatOdds(float F, float3 col) { const float g = P.wd.dark0 > 0 ? fminf(maxc(col) / P.wd.dark0, 1.f) : 1.f; return F / (F + (1 - F) * fmaxf(g, .02f) + 1e-9f); }
// A lamp in a highlight can be found by aiming or by the ray that goes on. Both are weighed by how likely each was to find it (Veach 1995). Before, lamps wider than the highlight were left to the ray (wAimed): a bronze post close under its own lamp has a wide lamp far out in the tail of its highlight, one ray in a hundred
// hits it, and the light of all such fittings was grain or, after the denoiser, gone. The path remembers the highlight: towards the eye gv, normals gn and gs, and gp: density of the direction it took over the number of lamps looked at.
FN void gNote(WP& p, const Surf& s, float3 wo, float3 H, float al, bool dm) { p.gv = octEnc(wo); p.gn = octEnc(s.nv); p.gs = octEnc(s.ns); p.gp = ggxPdf(s.nv, wo, H, al) / gTries(dm, s.p); }
FN float gFound(const WP& p, const Hit& h, float3 o, float3 d, const Material& m) { Surf s; surface(h, o, d, m, 0, s); const float3 ns = oct(p.gs); const Lobe lb = {oct(p.gv), oct(p.gn), p.al / P.wd.gloss, 0}; return p.gp / (p.gp + hitPdf(h, s, d, o - d * p.fd, p.fd + h.t, &ns, &lb) + 1e-20f); }      // share of the ray that ran into lamp h
// The first surface: wshade() for a path that comes straight from the camera
FN bool zface(WP& p, WGB& g, const Hit& h, int ev, uint px, const float2* v, uint look) {
  const float3 d = p.d, wo = -d; Rng& r = p.r; p.path = g.way = h.t; const Material& m = P.mats[h.mat]; Surf s; surface(h, p.o, d, m, p.cone * p.path * P.lodk, s); g.rough = s.rough; g.kind = m.kind; g.n = s.n; const uint side = p.fl >> 8 & 1;
  if (m.kind == GLASS) {
    float ior = m.ior; if (m.disp > 0) { float3 w = f3(1.f); ior += m.disp * splitLight(p.lam, w); } g.re = g.rr = p.T; p.fl |= WCHAIN | WCCAM; p.fd = p.path;
    const float eta = s.back ? 1.f / ior : ior, c = dot(s.nv, wo), Fr = fresnel(c, eta); if (c <= 0) return false; p.fl |= WBENT; const float bw = P.wd.curve > 0 ? P.wd.curve * bentness(h) * p.cone * p.path : 0.f;
    if (fork(p.u, p.uw, r, Fr)) { widen(p, 2 * bw); p.d = norm(s.nv * (2 * c) - wo); if (dot(p.d, s.ng) <= 0) return false; }
    else { widen(p, fabsf(ior - 1) * bw); const float e = 1 / eta, k = 1 - e * e * (1 - c * c); p.d = norm(wo * -e + s.nv * (e * c - sqrtf(fmaxf(k, 0.f)))); if (dot(p.d, s.ng) >= 0) return false; if (!s.back) p.fl |= (h.mat + 1) << 16; }
    p.o = offGlass(s, p.d, p.fl >> 16 ? P.mats[(p.fl >> 16) - 1].sigma : f3(0.f), p.T); p.fl++; return true;
  }
  const float al = s.rough * s.rough, F0 = coatF(m, s, wo); float3 H = s.n, wi; float w = 1; px = ztag(px, ZA);
  if (m.kind == WATER || m.kind == PANE) {
    if (ev != 1) { g.alb = s.col; g.nrm = s.n; wgMatte(g, p, s, f3(1.f)); zmatte(s, -s.ng, -s.nv, p.T, side ^ (uint)(m.tex >= 0), true, px, p.lam, r, look, 0u); return false; } g.rr = p.T;
    if (al < 1e-5f) wi = mirror(s.nv, s.ng, wo); else { if (!ggxSample(s.nv, wo, al, rnd(r), rnd(r), wi, w, H)) return false; if (dot(wi, s.ng) <= 0) wi = norm(wi - s.ng * (2 * dot(wi, s.ng))); } p.T *= w; p.d = wi; p.o = off(s, wi); p.fl = (p.fl | WBENT) + 1; return true;
  }
  const bool dm = m.kind == METAL; const float Fr = dm ? 1.f : F0; const float3 kd = dm ? f3(0.f) : s.col * (1 - Fr); g.alb = dm ? s.col : kd + f3(Fr); g.nrm = s.n; p.fl |= WFOUND;
  if (!dm) {
    const bool blur = s.r0 >= P.rspec && Fr < P.rspecF; const float co = fmaxf(dot(s.nv, wo), 0.f); if (!blur) g.re = p.T * Fr; wgMatte(g, p, s, blur ? kd + f3(Fr * specAlb(co, al)) : kd);
    const float ps = blur ? 0.f : coatOdds(Fr, s.col); if (blur || !fork(p.u, p.uw, r, ps)) { zmatte(s, s.ns, s.n, p.T * (blur ? kd + f3(Fr * specAlb(co, al)) : kd * (1 / (1 - ps))), side, false, px, p.lam, r, look, 0u); return false; } p.T *= Fr / ps;
  }
  g.rr = dm ? p.T * f82(s.col, m.edge, fmaxf(dot(s.nv, wo), 0.f)) : p.T; if (dm) g.re = g.rr;
  if (P.wd.gloss > 0 && s.r0 * s.r0 > P.wd.gmin) { p.al = P.wd.gloss * al; p.fd = 0; zgloss(s, h, wo, al, p.T, ztag(px, ZHI), p.lam, r, look, 0u); }
  if (al < 1e-5f) wi = mirror(s.nv, s.ng, wo); else if (!ggxSample(s.nv, wo, al, v ? v[2].x : rnd(r), v ? v[2].y : rnd(r), wi, w, H) || dot(wi, s.ng) <= 0) return false;
  if (p.al > 0 && P.wd.gmis) gNote(p, s, wo, H, al, dm); if (dm) p.T *= f82(s.col, m.edge, dot(wo, H)); p.T *= w; p.d = wi; p.o = off(s, wi); widen(p, P.wd.rcone * al + (P.wd.curve > 0 ? 2 * P.wd.curve * bentness(h) * p.cone * p.path : 0.f)); p.fl = (p.fl | WBENT) + 1; return true;
}
extern "C" __global__ void __raygen__zsee() {      // wfirst with zface instead of wshade
  uint3 li = optixGetLaunchIndex(); uint base = P.sppBase, part = 0; if (P.wd.plist) { const uint e = P.wd.plist[li.x], q = e & 0x7fffffu; li.x = q % P.w; li.y = q / P.w; part = e >> 23; base = P.wd.done[q] + part * P.spp; } const uint k = li.y * P.w + li.x; float3 L = f3(0.f), Lh = L, Le = L, alb = L, nrm = L; Rng r = seed(k, P.frame + part * 7919, 100);
  // What the denoiser is told (colour, normal) must not depend on which of its layers a look picks by chance: that grain passed for drawing and stayed on every pane with light behind it. A pane's own share and its faint reflection are known at once; the first solid thing behind counts with its whole share, by the mean of the looks that went there.
  float3 sa = f3(0.f), sn = sa; float SW = 0; int sc = 0; const bool calm = P.wd.calm;
  const bool lay = P.lay; float4 Y[7]; if (lay) for (auto& v : Y) v = make_float4(0, 0, 0, 0); auto put = [&](int i, float3 a, float w) { float4& v = Y[i]; v = make_float4(v.x + a.x, v.y + a.y, v.z + a.z, v.w + w); };      // layers for the learned reconstruction: 1 colour of matte places, 2 lamps, sky and haze, 3 what is given back on average, 4 this time, 5 normal, 6 kinds
  for (int j = 0; j < P.spp; j++) {
    const WPat pt = wpat(li.x, li.y, base + j); const float2 q = wpat2(pt, 0), q2 = wpat2(pt, 1); float W = 0; int cev = 0; bool told = false; Hit ch = {}; const uint kh = k | (base + j & 1) << 31; float3 cT = f3(0.f), Lj = f3(0.f), Lk = Lj, o, d, T = f3(1.f); uint cside = 0; cameraRayAt(li.x, li.y, q.x, q.y, o, d); float t0 = 0; uint side = 0;
    for (int n = 0; n < 8; n++) {
      Hit h; const bool hit = trace(0, o, d, t0, FARR, h);
      if (h.t - t0 > .15f) { float Tr; const float3 hz = march(0, o, o, o + d * t0, d, h.t - t0, n ? 1 : P.marchSteps, n ? rnd(r) : q2.x, Tr); Lj += T * hz; T *= Tr; }
      if (!hit) { Lj += T * sky(d); alb += T; break; } const Material& m = P.mats[h.mat];
      if (m.kind == EMIT) { alb += T; if (!backOf(h, d)) { const uint l = lampOf(h); if (!lampDrawn(l)) { const float3 v = T * m.color * m.strength * moodOf(l); if (P.wd.apart) Lk = v; else Lj += v; } if (lay) Y[3].w += 1; } break; }
      auto offer = [&](float3 c, int ev, const Surf* q) { const float w = maxc(c); W += w; if (q) { alb += q->col * w; nrm += q->n * w; } else if (!ev) SW += w; if (rnd(r) * W < w) { ch = h; cT = c / fmaxf(w, 1e-20f); cev = ev; cside = side; told = q; } };
      if (m.kind != PANE && m.kind != WATER) { offer(T, 0, nullptr); break; }
      Surf s; surface(h, o, d, m, 0, s); const float F0 = coatF(m, s, d); offer(T * F0, 1, calm && F0 < P.wd.calmF ? &s : nullptr); if (lay) put(3, T * F0, 0); T *= s.col * (1 - F0); if (m.kind == PANE) { offer(T * (1 - m.thru), 2, calm ? &s : nullptr); T *= m.thru; } if (maxc(T) < 1e-3f) break; if (m.tex >= 0) side ^= 1; t0 = h.t + 1e-4f + 1e-6f * h.t;
    }
    if (Lk.x + Lk.y + Lk.z > 0 && lampLook(k, q, Lk)) Lk = f3(0.f); Le += Lk;
    if (lay && finite3(Lj)) { const float l = lum(Lj); put(2, Lj, l * l); }
    if (W > 0) {
      WP p; p.r = r; p.o = o; p.d = d; p.T = cT * W; p.path = 0; p.cone = P.pixAngle; p.u = q2.y; p.uw = 1; p.lam = -wpat2(pt, 2).x; p.al = p.fd = 0; p.fl = cside << 8 | (told ? WFOUND : 0u); const float2 v[3] = {wpat2(pt, 3), wpat2(pt, 4), wpat2(pt, 5)}; WGB g = wg0();
      if (zface(p, g, ch, cev, kh, v, base + j)) { const float go = P.wd.go * maxc(p.T); if (go >= 1 || rnd(p.r) < go) { if (go < 1) p.T *= 1 / go; zgo(p, kh, base + j); } }
      if (lay) { if (g.on) put(1, g.kd, 1); if (cev != 1) put(3, g.re, 0); put(4, g.rr, 0); if (!cev) { put(5, g.n * W, W * log2f(1 + g.way)); put(6, f3(g.rough, g.kind == GLASS, g.kind == METAL) * W, g.kind == WATER ? W : 0.f); } else if (P.mats[ch.mat].kind == WATER) Y[6].w += W; }
      if (!told) { if (calm && !cev) { sa += g.alb; sn += g.nrm; sc++; } else { alb += g.alb * W; nrm += g.nrm * W; } } r = p.r; rnd(r);
    }
    if (!finite3(Lj)) Lj = f3(0.f); { const float3 c = clampf(Lj, P.lclamp); if (c.x != Lj.x || c.y != Lj.y || c.z != Lj.z) addTo(P.wd.over + k, Lj - c); L += c; } if (base + j & 1) Lh += P.wd.zlcap ? Lj : Lj + Lk;
  }
  if (sc) { const float w = SW / sc; alb += sa * w; nrm += sn * w; }
  if (Le.x + Le.y + Le.z > 0) addTo(P.wd.lcam + k, Le);
  if (lay) { const int to[7] = {0, 1, 2, 6, 7, 8, 11}; for (int i = 1; i < 7; i++) layAdd(k, to[i], f3(Y[i].x, Y[i].y, Y[i].z), Y[i].w); layAdd(k, 12, f3(0.f), P.spp); atomicAdd((float*)&P.accum[k] + 3, (float)P.spp); addTo(P.albedo + k, alb); addTo(P.normal + k, nrm); return; }
  if (P.wd.half) addTo(P.wd.half + k, Lh);
  addTo(P.accum + k, L); atomicAdd((float*)&P.accum[k] + 3, (float)P.spp); addTo(P.albedo + k, alb); addTo(P.normal + k, nrm);
}
FN void zend(uint px, float lam, float3 L) {      // light that such a ray brought
  if (!finite3(L)) return; if (P.lay) { zlay(px, L, lam); return; } if (lam > 0 && lam < 9) { const float l = fmaxf(lum(L), 0.f) + 1e-9f; const float3 c = waveCol(lam) * clampf(L, P.lclamp); wacc(px, c); float* a = (float*)&P.split[px & ZPX]; atomicAdd(a, c.x); atomicAdd(a + 1, c.y); atomicAdd(a + 2, c.z); atomicAdd(a + 3, l); } else wacc(px, L);
}
// lCone, later: a stretch of a path whose cone is to collect lamps waits for zcone, and what that finds waits in its turn for the answer whether the lamp chosen for all of them can be seen
FN void zcone(const float3& o, const float3& d, float t, float rb, float a, const float3* n, Rng& r, float3 T, uint px, float lam) { if (!(maxc(T) > 0) || !finite3(T)) return; const uint at = atomicAdd(P.wd.zn + 5, 1u); rnd(r); if (at < P.wd.kcap) P.wd.zk[at] = {o, t, d, rb, T, a, n ? octEnc(*n) : 0u, px, r.s, lam}; }
extern "C" __global__ void __raygen__zfind() {
  const WildP& V = P.wd; const ZK q = V.zk[optixGetLaunchIndex().x]; const float3 o = q.o, d = q.d; const float rb = q.rb, a = q.a, t = q.t; Rng r; r.s = q.r; uint x = 0, y = 0, z = 0, p3 = __float_as_uint(rb), p4 = __float_as_uint(a), p5 = __float_as_uint(t), p6 = q.n, p7 = 0, p8 = (uint)(rnd(r) * 4294967040.f), p9 = 0;
  for (int l = 0; l < V.clev; l++) { const float t0 = l ? (V.fr[l - 1] - rb) / a : 0.f, t1 = l < V.clev - 1 ? (V.fr[l] - rb) / a : FARR; if (t1 <= 0 || t0 >= t) continue; optixTraverse(V.fat[l], o, d, fmaxf(t0 - 2 * V.fr[l], 0.f), fminf(t1, t) + 2 * V.fr[l], 0.f, 255, OPTIX_RAY_FLAG_NONE, 1, 0, 0, x, y, z, p3, p4, p5, p6, p7, p8, p9); }
  if (!p9) return; const LGlow& G = V.glow[p9 - 1]; if (G.bulb > 0) {      // in glass: a few rays go through the glass, from close by; then one finds out whether anything stands before it
    const float R = G.bulb; const float3 v = G.c - o; const float D = len(v); if (D <= R) return; const float3 w = v / D; float3 A, B; basis(w, A, B); const int N = 8; float3 s = f3(0.f), at = o; const float lit = bulbLit(G, d); if (!(lit > 0)) return; const float back = fminf(1.3f * R, D); const float u0 = rnd(r); const int pick = (int)(rnd(r) * N);
    for (int k = 0; k < N; k++) { const float g = R * sqrtf((k + rnd(r)) / N), u = 2 * PI * (k * .6180339887f + u0); const float3 x = G.c + A * (g * cosf(u)) + B * (g * sinf(u)), e = norm(x - o), b = back < D ? x - e * (back + 1e-3f) : o; if (k == pick) at = b; s += bulbRay(b, e, p9 - 1, R, r); }
    if (!(maxc(s) > 0)) return; const float3 I = G.e * moodOf(p9 - 1) * lit, c = s * (PI * R * R / N), q3 = f3(c.x / fmaxf(I.x, 1e-20f), c.y / fmaxf(I.y, 1e-20f), c.z / fmaxf(I.z, 1e-20f)); const float3 go = at - o; const float tt = len(go); const float3 e = q.T * f3(__uint_as_float(x), __uint_as_float(y), __uint_as_float(z)) * q3; if (tt > 1e-3f) zshadow(q.px, o, go / tt, tt, e * (1 / fogT(o, go / tt, tt)), q.lam); else zend(q.px, q.lam, e); return;
  }
  float3 wi, lw; float l; bool ok = false; for (int i = 0; i < 4 && !ok; i++) ok = lightPoint(p9 - 1, 1.f, o, r, wi, l, lw, nullptr, false, nullptr); if (ok) zshadow(q.px, o, wi, l, q.T * f3(__uint_as_float(x), __uint_as_float(y), __uint_as_float(z)) * (1 / fogT(o, wi, l)), q.lam);      // the cone counted the haze already
}
// A step of a mirrored or refracted path: wshade() without patches, and lamps wait. false: finished
FN bool zstep(WP& p, WGB& g, const Hit& h, bool hit, uint px, uint look) {      // look: see zeven
  px = ztag(px, ZC); const uint pm = ztag(px, ZD_);
  const float3 o = p.o, d = p.d, wo = -d; const uint depth = p.fl & 255, in = p.fl >> 16; Rng& r = p.r; const bool cone = P.wd.cone && !in && !(p.al > 0); const float ca = fminf(p.cone, P.wd.fgrow) * P.wd.mwide, rb = p.cone * p.path * P.wd.mwide * P.wd.crb;
  if (cone) { float3 ne; if (hit) { ne = nrmW(nMat(P.inst[h.inst]), oct(P.tris[h.prim].ng)); if (dot(ne, d) > 0) ne = -ne; } if (P.wd.cshare >= 1 || rnd(r) < P.wd.cshare) zcone(o, d, h.t, rb, ca, hit ? &ne : nullptr, r, p.T * (1 / fminf(P.wd.cshare, 1.f)), px, p.lam); }
  if (!in && h.t > .15f) { float Tr; p.L += p.T * march(0, o, o, o, d, h.t, 2, rnd(r), Tr); p.T *= Tr; }
  if (!hit) { p.L += p.T * sky(d); if (!(p.fl & WFOUND)) g.alb = f3(1.f); return false; }
  p.path += h.t; const Material& m = P.mats[h.mat]; if (in) p.T *= expv(P.mats[in - 1].sigma * -h.t);
  if (m.kind == GLASS) { if (!in && !(p.fl & WCHAIN && h.t <= BULBGAP)) { p.fl &= ~(WCHAIN | WCCAM); if (cone) { p.fl |= WCHAIN; p.fd = p.path; } } } else if (m.kind != EMIT) p.fl &= ~(WCHAIN | WCCAM);
  if (m.kind == EMIT) { if (!backOf(h, d)) { const uint l = lampOf(h); const LGlow& G = P.wd.glow[l]; const bool inside = G.bulb > 0 && len(o - G.c) < G.bulb, taken = G.bulb > 0 && p.fl & WCHAIN && p.path - p.fd <= BULBWAY * G.bulb && (in || h.t <= BULBGAP); p.L += p.T * m.color * m.strength * moodOf(l) * (taken ? (p.fl & WCCAM ? (lampDrawn(l) ? 0.f : 1.f) : 1 - lSmall(G.ext, fminf(p.cone * p.fd * P.wd.mwide * P.wd.crb, P.wd.fr[P.wd.clev - 1]))) : inside ? 1.f : cone ? 1 - lSmall(P.wd.glow[l].ext, fminf(rb + ca * h.t, P.wd.fr[P.wd.clev - 1])) : p.al > 0 ? (P.wd.gmis ? gFound(p, h, o, d, m) : 1 - wAimed(l, o - d * p.fd, p.al)) : 1.f); } if (!(p.fl & WFOUND)) g.alb = f3(1.f); return false; }
  Surf s; surface(h, o, d, m, p.cone * p.path * P.lodk, s);
  if (m.kind == GLASS) {
    float ior = m.ior; if (m.disp > 0 && p.lam < 9) { float3 w = f3(1.f); const bool first = p.lam <= 0; ior += m.disp * splitLight(p.lam, w); if (first) { if (P.lay) zlay(px, p.L, 0); else wacc(px, p.L); p.L = f3(0.f); } }
    const float eta = s.back ? 1.f / ior : ior, c = dot(s.nv, wo), Fr = fresnel(c, eta); if (c <= 0) return false; p.fl = (p.fl & 0xffffu) | WBENT; const float bw = P.wd.curve > 0 ? P.wd.curve * bentness(h) * p.cone * p.path : 0.f;
    if (fork(p.u, p.uw, r, Fr)) { widen(p, 2 * bw); p.d = norm(s.nv * (2 * c) - wo); if (dot(p.d, s.ng) <= 0) return false; if (in) p.fl |= in << 16; }
    else { widen(p, fabsf(ior - 1) * bw); const float e = 1 / eta, k = 1 - e * e * (1 - c * c); p.d = norm(wo * -e + s.nv * (e * c - sqrtf(fmaxf(k, 0.f)))); if (dot(p.d, s.ng) >= 0) return false; if (!s.back) p.fl |= (h.mat + 1) << 16; }
    p.o = offGlass(s, p.d, p.fl >> 16 ? P.mats[(p.fl >> 16) - 1].sigma : f3(0.f), p.T); p.al = 0;
  } else {
    const float al = s.rough * s.rough, F0 = coatF(m, s, wo); const uint side = p.fl >> 8 & 1; float3 H = s.n, wi; float w = 1;
    if (m.kind == WATER || m.kind == PANE) {
      if (fork(p.u, p.uw, r, F0)) { if (al < 1e-5f) wi = mirror(s.nv, s.ng, wo); else { if (!ggxSample(s.nv, wo, al, rnd(r), rnd(r), wi, w, H)) return false; if (dot(wi, s.ng) <= 0) wi = norm(wi - s.ng * (2 * dot(wi, s.ng))); } p.T *= w; p.d = wi; p.o = off(s, wi); p.al = 0; }
      else { p.T *= s.col; if (m.kind == WATER || fork(p.u, p.uw, r, m.thru)) { p.o = off(s, d); p.fd += h.t; if (m.tex >= 0) p.fl ^= WSIDE; } else { if (!(p.fl & WFOUND)) { g.alb = s.col; g.nrm = s.n; } wgMatte(g, p, s, f3(1.f)); if (!(P.wd.dbg & 1048576)) zmatte(s, -s.ng, -s.nv, p.T, side ^ (uint)(m.tex >= 0), true, pm, p.lam, r, look, medIn(in)); return false; } }
    } else {
      const bool dm = m.kind == METAL; const float Fr = dm ? 1.f : F0; const float3 kd = dm ? f3(0.f) : s.col * (1 - Fr); if (!(p.fl & WFOUND)) { g.alb = dm ? s.col : kd + f3(Fr); g.nrm = s.n; p.fl |= WFOUND; }
      if (!dm) { const bool blur = s.r0 >= P.wd.rspec && Fr < P.wd.rspecF; wgMatte(g, p, s, blur ? kd + f3(Fr * specAlb(fmaxf(dot(s.nv, wo), 0.f), al)) : kd); const float ps = blur ? 0.f : coatOdds(Fr, s.col); if (blur || !fork(p.u, p.uw, r, ps)) { if (!(P.wd.dbg & 1048576)) zmatte(s, s.ns, s.n, p.T * (blur ? kd + f3(Fr * specAlb(fmaxf(dot(s.nv, wo), 0.f), al)) : kd * (1 / (1 - ps))), side, false, pm, p.lam, r, look, medIn(in)); return false; } p.T *= Fr / ps; }
      p.al = 0; if (P.wd.gloss > 0 && s.r0 * s.r0 > P.wd.gmin) { p.al = P.wd.gloss * al; p.fd = 0; zgloss(s, h, wo, al, p.T, px, p.lam, r, look, medIn(in)); }
      if (al < 1e-5f) wi = mirror(s.nv, s.ng, wo); else { float2 v[3]; zeven(px, look, r, 3, v); if (!ggxSample(s.nv, wo, al, v[2].x, v[2].y, wi, w, H) || dot(wi, s.ng) <= 0) return false; }
      if (p.al > 0 && P.wd.gmis) gNote(p, s, wo, H, al, dm); if (dm) p.T *= f82(s.col, m.edge, dot(wo, H)); p.T *= w; p.d = wi; p.o = off(s, wi); widen(p, P.wd.rcone * al + (P.wd.curve > 0 ? 2 * P.wd.curve * bentness(h) * p.cone * p.path : 0.f)); p.fl |= WBENT;
    }
  }
  if (depth >= (uint)P.wd.rr) { const float k = fminf(maxc(p.T), .98f); if (rnd(r) >= k) return false; p.T *= 1 / k; }
  p.fl++; return (int)depth + 1 < P.maxDepth;
}
extern "C" __global__ void __raygen__zspec() {
  const WWQ& q = P.wd.q[optixGetLaunchIndex().x]; const uint k = q.px, k0 = k & ZPX; WP p; p.o = q.o; p.d = q.d; p.T = q.T; p.L = f3(0.f); p.path = q.path; p.cone = q.cone; p.r.s = q.r; p.fl = q.fl; p.u = q.u; p.uw = 1; p.lam = q.lam; p.al = q.al; p.fd = q.fd; p.gv = q.gv; p.gn = q.gn; p.gs = q.gs; p.gp = q.gp; const bool found = p.fl & WFOUND; const float w0 = maxc(p.T); WGB g = wg0();
  for (int nth = 1;; nth++) { Hit h; TRAV(0, p.o, p.d, 0.f, FARR, OPTIX_RAY_FLAG_DISABLE_ANYHIT); const bool hit = optixHitObjectIsHit(); optixReorder(hit ? P.mats[HITMAT(0)].kind : 7u, 3); if (hit) hitRead(h, 0); else h.t = FARR; if (!zstep(p, g, h, hit, k, P.wd.even >= 2 && nth <= P.wd.evenmost ? q.ix | (uint)nth << 20 : ~0u)) break; }
  if (P.lay) { zlay(ztag(k, ZC), p.L, p.lam); if (g.on) { layAdd(k0, 9, g.kd, log2f(1 + g.way)); layAdd(k0, 10, g.n, 1); } } else wput(k, p);
  if (!found) { addTo(P.albedo + k0, g.alb * w0); addTo(P.normal + k0, g.nrm * w0); }
}
// ---- rays for the surroundings
// It came to rest on something matte: read the light there from a coarse patch. Such a patch is a blurred guess, and up close that shows (corners, ledges, the wall beside a lamp). So a hit nearer than znear patches, or one without a patch, becomes a matte place
// of its own that chooses a lamp and sends a ray, in a second wave (as final gathering does near corners: Christensen 1999; Tabellion and Lamorlette 2004).
// what a coat gives back of the light that arrives from everywhere: a rough one loses some of it between its own bumps (as the camera's path and exact mode have it)
FN float coatK(const Surf& s, float3 wo, float F) { return P.wd.coat ? F * specAlb(dot(s.nv, wo), s.rough * s.rough) : F; }
// A coated surface met by such a ray: does the ray find its coat or the matter below? By chance, as in exact mode; the weight of the choice comes back in w. The coat has a direction: the strips of light under the edges of steps strike the treads flatly, and their shine goes on down to the stage, not evenly everywhere.
// 0: what is below, with albedo alb. 1: a coat that holds coatps of the light or more, nearer than coatfar to the camera: it aims at a lamp and goes on. 2: a smooth one that holds more than wcoat, anywhere: goes on as a mirror (coatShare). Any other coat gives its light back evenly
FN int zcoat(const Material& m, const Surf& s, float3 wo, Rng& r, float& w, float3& alb) {
  const float F = coatF(m, s, wo), ps = F / (F + maxc(s.col) * m.bumpK * (1 - F) + 1e-6f); const bool near = P.wd.coat > 1 && P.wd.coat < 4 && ps >= P.wd.coatps && len(s.p - P.cam.o) < P.wd.coatfar, own = near || coatShare(m, s, F) > 0, c = rnd(r) < ps && own;
  w = F / ps; alb = s.col * (m.bumpK * (1 - F) * (own ? 1 / (1 - ps) : 1.f)) + f3(own ? 0.f : coatK(s, wo, F)); return c ? near ? 1 : 2 : 0;
}
FN void zarrive(const Surf& s, float t, bool back, float3 alb, uint side, uint num, Rng& r, uint px, float lam, float3 T, float3& L, uint med) {
  const float3 n = back ? -s.ng : s.ns, p = s.p + n * (lift(s.p, n) + 4e-5f); const uint own = OWNM(side, s, med);
  if (P.wd.znear > 0) { const bool close = t < P.wd.znear * P.ccell * (1 << cLev(p, rnd(r))); float3 m; if (!close && wread(p, n, own, r, m)) { L += alb * m * (1 / PI); return; } zmatte(s, n, n, T * alb, side, back, px, lam, r, num && P.wd.even >= 2 ? ZLATER | num - 1 : ~0u, med); return; }
  float3 m; if (wread(p, n, own, r, m)) { L += alb * m * (1 / PI); return; }
  float3 w, lw; float d; if (aim(p, &n, nullptr, r, 1, P.wd.mpoint, -1.f, nullptr, [&](int, float3 v, float far, float3 l, float pl) { const float k = dot(v, n); return k > 0 ? l * (k * pl / (pl + k / PI)) : f3(0.f); }, w, d, lw)) zshadow(px, p, w, d, T * alb * clampf(dim(med, lw, d), P.wd.nclamp) * (1 / PI), lam);
}
extern "C" __global__ void __raygen__zround() {
  const uint id = optixGetLaunchIndex().x; const ZD* e = P.wd.zd + id; const float3 o = e->o, d = e->d; Hit h; TRAV(0, o, d, 0.f, FARR, OPTIX_RAY_FLAG_DISABLE_ANYHIT); const bool hit = optixHitObjectIsHit(); if (hit) hitRead(h, 0); else h.t = FARR;
  const uint kind = hit ? P.mats[h.mat].kind : 7u; const ZD q = *e; Rng r; r.s = q.r; bool more = kind == GLASS || kind == PANE || kind == WATER || kind == METAL; if (more) { const uint at = atomicAdd(P.wd.zn + 2, 1u); P.wd.zm[at] = id; P.wd.zh[id] = {h.t, h.prim, h.inst, h.b.x, h.b.y}; return; }      // no more of them than places in the list of the rays themselves
  float3 L = f3(0.f), T = f3(1.f); if (q.med) T = dim(q.med, T, h.t); else if (h.t > .15f) { float Tr; L = march(0, o, o, o, d, h.t, 2, rnd(r), Tr); T *= Tr; }
  if (!hit) L += T * sky(d); else {
    const Material& m = P.mats[h.mat]; Surf s; surface(h, o, d, m, 0, s, true);
    if (kind == EMIT) { const float3 xn = oct(q.n); if (!s.back) L += T * glowOf(m, s) * (q.pb / (q.pb + hitPdf(h, s, d, o, h.t, &xn, nullptr))); }
    else { float w; float3 alb; if (zcoat(m, s, -d, r, w, alb)) { const uint at = atomicAdd(P.wd.zn + 2, 1u); P.wd.zm[at] = id; P.wd.zh[id] = {h.t, h.prim, h.inst, h.b.x, h.b.y}; return; } zarrive(s, h.t, false, T * alb, q.side & 1, q.side >> 1, r, q.px, q.lam, q.T, L, q.med); }      // zmore throws the same dice and goes on with the coat
  }
  zend(q.px, q.lam, q.T * clampf(L, P.gclamp));
}
extern "C" __global__ void __raygen__zmore() {      // wfollow, with the places to read, the cones and the lamps waiting
  const uint id = P.wd.zm[optixGetLaunchIndex().x]; const ZD q = P.wd.zd[id]; Rng r; r.s = q.r; const float3 xn = oct(q.n); float3 L = f3(0.f), T = f3(1.f), sig = q.med ? rgbe(q.med) : L, o = q.o, d = q.d, xg = o; uint side = q.side & 1; bool free = false; float fd = 0, ag = 0;      // ag, xg: the last coat, which aimed at lamps itself
  for (int depth = 0; depth < 64; depth++) {
    Hit h; bool hit = true; if (!depth) { const ZH z = P.wd.zh[id]; h.t = z.t; h.prim = z.prim; h.inst = z.inst; h.b = make_float2(z.u, z.v); h.mat = P.triMat[z.prim]; optixMakeNopHitObject(); optixReorder(P.mats[h.mat].kind, 3); }      // zround has traced the first ray already
    else { TRAV(0, o, d, 0.f, FARR, OPTIX_RAY_FLAG_DISABLE_ANYHIT); hit = optixHitObjectIsHit(); optixReorder(hit ? P.mats[HITMAT(0)].kind : 7u, 3); if (hit) hitRead(h, 0); else h.t = FARR; } const bool air = sig.x + sig.y + sig.z == 0;
    if (h.t > .15f && air) { float Tr; L += T * march(0, o, o, o, d, h.t, 2, rnd(r), Tr); T *= Tr; }
    const bool wide = free && P.wd.cone && P.wd.bcone > 0 && air; if (wide) { float3 ne; if (hit) { ne = nrmW(nMat(P.inst[h.inst]), oct(P.tris[h.prim].ng)); if (dot(ne, d) > 0) ne = -ne; } zcone(o, d, h.t, .005f, P.wd.bcone, hit ? &ne : nullptr, r, q.T * T, q.px, q.lam); }
    if (!hit) { L += T * sky(d); break; } const Material& m = P.mats[h.mat]; T *= expv(sig * -h.t); Surf s; surface(h, o, d, m, 0, s, true); const float3 wo = -d;
    if (m.kind == EMIT) { if (!s.back) L += T * glowOf(m, s) * (free ? (ag > 0 ? 1 - wAimed(lampOf(h), xg, ag) : wide ? 1 - lSmall(P.wd.glow[lampOf(h)].ext, fminf(.005f + P.wd.bcone * h.t, P.wd.fr[P.wd.clev - 1])) : 1.f) : q.pb / (q.pb + hitPdf(h, s, d, q.o, fd + h.t, &xn, nullptr))); break; }
    if (m.kind == GLASS) { float white = 10; if (!glassStep(m, s, wo, r, T, d, sig, white)) break; o = offGlass(s, d, sig, T); free = true; ag = 0; }
    else if (m.kind == WATER || m.kind == PANE) {
      if (rnd(r) < coatF(m, s, wo)) { d = mirror(s.nv, s.ng, wo); o = off(s, d); free = true; ag = 0; }
      else { T *= s.col; fd += h.t; if (m.kind == WATER || rnd(r) < m.thru) { o = off(s, d); if (m.kind == PANE) side ^= m.tex >= 0; } else { zarrive(s, h.t, true, T * m.bumpK, side ^ (uint)(m.tex >= 0), q.side >> 1, r, q.px, q.lam, q.T, L, medOf(sig)); break; } }
    } else {
      const float al = s.rough * s.rough; const bool dm = m.kind == METAL;
      float share = 1; int how = 1; if (!dm) { float3 alb; how = zcoat(m, s, wo, r, share, alb); if (!how) { zarrive(s, h.t, false, T * alb, side, q.side >> 1, r, q.px, q.lam, q.T, L, medOf(sig)); break; } }
      if (dm ? al > P.wd.rough && P.wd.coat > 2 : how == 1) {      // rough metal and coats near the camera: one lamp in the highlight, and the reflected ray goes on
        const float a = fmaxf(al, P.wd.coatal); T *= share; zgloss(s, h, wo, a, q.T * T, q.px, q.lam, r, ~0u, medOf(sig)); ag = P.wd.gloss * a; xg = s.p;      // seen by way of something matte, a sharper shine would only come as rare bright rays
        float w; float3 H, wi; if (!ggxSample(s.nv, wo, a, rnd(r), rnd(r), wi, w, H) || dot(wi, s.ng) <= 0) break; T *= dm ? f82(s.col, m.edge, dot(wo, H)) * w : f3(w); d = wi; o = off(s, wi); free = true; if (depth >= P.wd.coatrr) { const float k = fminf(maxc(T), 1.f); if (rnd(r) >= k) break; T *= 1 / k; } continue;
      }
      if (dm && al > P.wd.rough) { zarrive(s, h.t, false, T * f82(s.col, m.edge, fmaxf(dot(wo, s.n), 0.f)), side, q.side >> 1, r, q.px, q.lam, q.T, L, medOf(sig)); break; }
      float w = 1; float3 H = s.n, wi; if (al < 1e-5f) wi = mirror(s.nv, s.ng, wo); else if (!ggxSample(s.nv, wo, al, rnd(r), rnd(r), wi, w, H) || dot(wi, s.ng) <= 0) break; T *= dm ? f82(s.col, m.edge, dot(wo, H)) * w : f3(share * w); d = wi; o = off(s, wi); free = true; ag = 0;
    }
    if (depth > 2) { const float k = fminf(maxc(T), 1.f); if (rnd(r) >= k) break; T *= 1 / k; }
  }
  zend(q.px, q.lam, q.T * clampf(L, P.gclamp));
}

