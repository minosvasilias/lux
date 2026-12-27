// The fast renderer's ray programs.
#pragma once
#include "cache.cuh"
FN float3 cinv() { return f3(1.f / (P.cdim.x * P.cvcell), 1.f / (P.cdim.y * P.cvcell), 1.f / (P.cdim.z * P.cvcell)); }
FN float3 vinv() { return f3(1.f / (P.vdim.x * P.vcell), 1.f / (P.vdim.y * P.vcell), 1.f / (P.vdim.z * P.vcell)); }
// This way or that way, with probability q for the first. All such choices along a path come out of one Sobol number: after each choice the part of the interval that was hit is stretched to full length again,
// so that the samples of a pixel share out whole sequences of choices evenly (after about seventeen halvings the number is used up). NOFORK: independent random numbers, to compare.
FN bool fork(float& u, float& uw, Rng& r, float q) {
#ifdef NOFORK
  return rnd(r) < q;
#endif
  if (!(uw > 1e-5f)) return rnd(r) < q; const bool a = u < q; const float w = a ? q : 1 - q; u = fminf(a ? u / q : (u - q) / fmaxf(1 - q, 1e-9f), .9999999f); uw *= w; return a;
}
FN bool glassStep(const Material& m, const Surf& s, float3 wo, Rng& r, float3& T, float3& d, float3& sig, float& lam, float3* wl = nullptr, float* u = nullptr, float* uw = nullptr) {
  float ior = m.ior;
  if (m.disp > 0) { float3 w = f3(1.f); const bool keep = wl && lam <= 0; ior += m.disp * splitLight(lam, keep ? w : T); if (keep) *wl = w; }      // wl: the caller wants the wavelength's colour separately
  float eta = s.back ? 1.f / ior : ior, c = dot(s.nv, wo), F = fresnel(c, eta); if (c <= 0) return false;
  if (u ? fork(*u, *uw, r, F) : rnd(r) < F) { d = norm(s.nv * (2 * c) - wo); return dot(d, s.ng) > 0; }
  float e = 1 / eta, k = 1 - e * e * (1 - c * c); d = norm(wo * -e + s.nv * (e * c - sqrtf(fmaxf(k, 0.f)))); sig = s.back ? f3(0.f) : m.sigma; return dot(d, s.ng) < 0;
}
FN float3 mirror(float3 n, float3 ng, float3 wo) { float3 d = n * (2 * dot(n, wo)) - wo; if (dot(d, ng) <= 0) d = d - ng * (2 * dot(d, ng)); return norm(d); }

// Light arriving along a ray that left a diffuse surface or the haze. Ends in the coarse cells. Sun, lamp and flames seen through
// specular chains are left to the photons; directly visible flames and sun are left to next-event estimation at the origin.
FN float3 gatherRay(float3 o, float3 d, uint side, Rng& r, float& dist, uint* tag = nullptr) {
  float3 L = f3(0.f), T = f3(1.f), sig = f3(0.f); bool emitOK = false; float cone = .05f, path = 0; dist = 1e3f; int near = 0;
  for (int depth = 0; depth < 24; depth++) {
    Hit h; bool hit = trace(0, o, d, 0.f, FARR, h, SER & 1); if (!depth) dist = h.t;
    if (h.t > .15f && sig.x + sig.y + sig.z == 0) { float Tr; L += T * march(P.volc, P.clo, cinv(), o, d, h.t, 3, rnd(r), Tr); T *= Tr; }
    if (!hit) { L += T * sky(d); break; } path += h.t;
    const Material& m = P.mats[h.mat]; T *= expv(sig * -h.t); Surf s; surface(h, o, d, m, cone * path, s, P.dbg & 256); float3 wo = -d;
    if (m.kind == EMIT) { if (emitOK && m.pad) L += T * glowOf(m, s); break; }
#ifdef TAGS
    if (tag) *tag |= m.kind == GLASS ? 1 : m.kind == METAL ? 2 : m.kind == PANE ? 4 : m.kind == WATER ? 8 : m.kind == DIEL ? 16 : 0;
#endif
    if (m.kind == GLASS) { float white = 10; if (!glassStep(m, s, wo, r, T, d, sig, white)) break; o = offGlass(s, d, sig, T); emitOK = false; }      // no colour splitting here: a whole hemisphere is averaged anyway
    else if (m.kind == WATER || m.kind == PANE) {
      float F = coatF(m, s, wo);
      if (rnd(r) < F) { d = mirror(s.nv, s.ng, wo); o = off(s, d); emitOK = false; }
      else { T *= s.col; if (m.kind == WATER) o = off(s, d); else if (rnd(r) < m.thru) { o = off(s, d); side ^= m.tex >= 0; } else { L += T * coarseE(s.p, -s.ng, OWN(side ^ (uint)(m.tex >= 0), s), r) * (m.bumpK / PI); break; } }
    } else {
      float al = s.rough * s.rough, a0 = s.r0 * s.r0; bool dm = m.kind == METAL; float F = dm ? 1.f : coatF(m, s, wo);
      if (!dm) {
        float3 kd = s.col * m.bumpK;
        if (near < 2 && h.t < P.nearK * P.ccell * (.5f + rnd(r))) {   // too close for a coarse cell: light this point directly and bounce once more
          near++; float3 c = causticE(s.p, s.ns, s.n, r, 1, side), w = sunSample(rnd(r), rnd(r)), lw; float k = dot(w, s.ns), t; if (k > 0) c += sunVis(off(s, w), w) * P.env.sunIrr * k; if (flameSample(s.p, r, w, t, lw)) { k = dot(w, s.ns); if (k > 0) c += lw * lampVis(s, w, t, true) * k; }
          L += T * kd * ((1 - F) / PI) * c; if (rnd(r) >= F) { T *= kd; d = cosDir(s.ns, rnd(r), rnd(r)); if (dot(d, s.ng) <= 0) break; o = off(s, d); emitOK = false; cone = .3f; continue; }
        } else { float3 sun, e = coarseE(s.p, s.ns, OWN(side, s), r, true, sun); const bool close = path < P.nearSun * P.ccell * (.5f + rnd(r)); if (close || !P.bake) e += causticE(s.p, s.ns, s.n, r, 1, side);      /* further away the coarse cell knows it (bake) */
          if (close) { const float3 w = sunSample(rnd(r), rnd(r)); const float k = dot(w, s.ns); sun = k > 0 ? sunVis(off(s, w), w) * P.env.sunIrr * k : f3(0.f); }   // edges of sun patches close by are sharper than a cell
          L += T * kd * ((1 - F) / PI) * (e + sun); if (rnd(r) >= F) break; }
      }
      float w = 1; float3 H = s.n, wi; bool sharp = a0 < .005f || (dm && a0 < P.glint); if (al < 1e-5f) wi = mirror(s.nv, s.ng, wo);
      else {
        if (!sharp) { float3 ws = sunSample(rnd(r), rnd(r)); if (dot(ws, s.ng) > 0) { float g = ggxEval(s.nv, wo, ws, al, H); if (g > 1e-4f) L += T * (dm ? f82(s.col, m.edge, dot(wo, H)) : f3(1.f)) * sunVis(shadowFrom(s, ws), ws) * P.env.sunIrr * g; } }
        if (!ggxSample(s.nv, wo, al, rnd(r), rnd(r), wi, w, H) || dot(wi, s.ng) <= 0) break;
      }
      T *= (dm ? f82(s.col, m.edge, dot(wo, H)) : f3(1.f)) * w; d = wi; o = off(s, d); emitOK = !sharp; cone += .5f * al;
    }
    float q = fminf(maxc(T), 1.f); if (depth > 2) { if (rnd(r) >= q) break; T *= 1 / q; }
  }
  return L;
}
// ---- the same gathering as a machine with a single trace instruction. A thread works through its list of jobs (test the sun, test a flame, follow a gather ray) one ray per step, so threads doing
// different things still trace together, and nobody waits for a neighbour's longer path. what: 0 nothing, 1 or 2 a shadow ray (so, sr, st, sf), 3 a gather ray (o, d, side); w0 and gw are the caller's to keep.
// Written out as loops: with the jobs passed in as inline functions, locals reached by reference did not survive the trace call.
#ifdef INST
#define GSPEC true
#define GAIM P.gaim
#else
#define GSPEC false
#define GAIM 9.f
#endif
struct Gath { float3 o, d, T, sig, L, so, sr, sf, w0, lx, ln, lo, cn;      /* cn: the caller's own, the way its patch faces; ln changes along the path */ float la, pb, fd, gw, cone, path, dist, st, s0; int depth, mode, what, near; uint side; bool emitOK, more, fresh; };      // near: how many more hits close by are lit exactly instead of from a coarse cell
FN void askShadow(Gath& g, Rng& r, float3 o, float3 d, float t, float3 f) { if (g.mode) { f *= 2; if (rnd(r) < .5f) { g.sf *= 2; return; } } g.mode = 1; g.so = o; g.sr = d; g.st = t; g.sf = f; }
FN bool gatherShade(Gath& g, Rng& r, const Hit& h, bool hit) {
  const float3 o = g.o, d = g.d; if (!g.depth) g.dist = h.t;
  if (h.t > .15f && g.sig.x + g.sig.y + g.sig.z == 0) { float Tr; g.L += g.T * march(P.volc, P.clo, cinv(), o, d, h.t, 3, rnd(r), Tr); g.T *= Tr; }
  if (!hit) { g.L += g.T * sky(d); return false; } g.path += h.t;
  const Material& m = P.mats[h.mat]; g.T *= expv(g.sig * -h.t); Surf s; surface(h, o, d, m, g.cone * g.path, s, P.dbg & 256); const float3 wo = -d;
#ifdef INST
  // A lamp can be found twice: by choosing it and by running into it. Each way counts in proportion to how likely it was to find this point (Veach 1995), so a surface right beside a big lamp gets no rare, blinding samples.
  // pb: density of this ray's direction where it left the last matte surface (lx, ln; 0: lamps there are found by choosing alone), fd: way since then
  if (m.kind == EMIT) { if (!s.back && (g.emitOK || g.pb > 0)) g.L += g.T * glowOf(m, s) * (g.emitOK ? 1.f : [&] { const Lobe lb = {g.lo, g.ln, g.la, 0}; return g.pb / (g.pb + hitPdf(h, s, d, g.lx, g.fd + h.t, dot(g.ln, g.ln) > 0 ? &g.ln : nullptr, g.la > 0 ? &lb : nullptr)); }()); return false; }
#endif
  if (m.kind == EMIT) { if (g.emitOK && m.pad) g.L += g.T * glowOf(m, s); return false; }
  if (m.kind == GLASS) { float white = 10; if (!glassStep(m, s, wo, r, g.T, g.d, g.sig, white)) return false; g.o = offGlass(s, g.d, g.sig, g.T); g.emitOK = GSPEC; }      // no colour splitting here: a whole hemisphere is averaged anyway
  else if (m.kind == WATER || m.kind == PANE) {
    const float F = coatF(m, s, wo);
    if (rnd(r) < F) { g.d = mirror(s.nv, s.ng, wo); g.o = off(s, g.d); g.emitOK = GSPEC; }
    else { g.T *= s.col; g.fd += h.t; if (m.kind == WATER) g.o = off(s, d); else if (rnd(r) < m.thru) { g.o = off(s, d); g.side ^= m.tex >= 0; } else { g.L += g.T * coarseE(s.p, -s.ng, OWN(g.side ^ (uint)(m.tex >= 0), s), r) * (m.bumpK / PI); return false; } }
  } else {
    const float al = s.rough * s.rough, a0 = s.r0 * s.r0; const bool dm = m.kind == METAL; const float F = dm ? 1.f : coatF(m, s, wo);
#ifdef INST
    const float ps = dm || !(P.glp > F) ? F : P.glp;      // the varnish reflects only a few percent, but small lamps in it are bright: ask it more often than it reflects, and count that less
#else
    const float ps = F;
#endif
    if (!dm && g.near > 0 && h.t < P.dnear * CCELL(s.p) * (.5f + rnd(r))) {      // too close for a coarse cell: light this point itself and follow the light one bounce further
      g.near--; const float3 kd = g.T * s.col * ((1 - F) / PI); g.L += kd * causticE(s.p, s.ns, s.n, r, 1, g.side); float3 w = sunSample(rnd(r), rnd(r)), lw; float k = dot(w, s.n), t; if (k > 0 && P.env.sunIrr.x > 0) askShadow(g, r, off(s, w), w, FARS, kd * P.env.sunIrr * (k * bumpShadow(s.ns, s.n, w)));
      const float q = fminf(maxc(s.col) * 1.2f, 1.f);
#ifdef INST
      float pl; if (flameSample(s.p, r, w, t, lw, nullptr, false, &s.ns, &pl)) { k = dot(w, s.n); if (k > 0) { float3 d2; const float3 o2 = lampFrom(s, w, t, d2); askShadow(g, r, o2, d2, t, kd * lw * (k * bumpShadow(s.ns, s.n, w) * pl / (pl + (1 - ps) * q * k / PI))); } }
#else
      if (flameSample(s.p, r, w, t, lw, nullptr, false, &s.ns)) { k = dot(w, s.n); if (k > 0) { float3 d2; const float3 o2 = lampFrom(s, w, t, d2); askShadow(g, r, o2, d2, t, kd * lw * (k * bumpShadow(s.ns, s.n, w))); } }
#endif
      if (rnd(r) >= ps) { g.d = cosDir(s.n, rnd(r), rnd(r)); if (dot(g.d, s.ng) <= 0) return false; g.T *= s.col * (bumpShadow(s.ns, s.n, g.d) * (1 - F) / (1 - ps)); if (rnd(r) >= q) return false; g.T *= 1 / q; g.o = off(s, g.d); g.emitOK = false; g.pb = (1 - ps) * q * dot(s.n, g.d) / PI; g.lx = s.p; g.ln = s.ns; g.la = 0; g.fd = 0; g.cone = .3f; return ++g.depth < 24; }
    } else if (!dm) {
      const float3 kd = g.T * s.col * (m.bumpK * (1 - F) / PI); float3 sun, e = coarseE(s.p, s.ns, OWN(g.side, s), r, true, sun); const bool close = g.path < P.nearSun * CCELL(s.p) * (.5f + rnd(r)); if (close || !P.bake) e += causticE(s.p, s.ns, s.n, r, 1, g.side);      // further away the coarse cell knows it (bake)
      if (close) { sun = f3(0.f); const float3 w = sunSample(rnd(r), rnd(r)); const float k = dot(w, s.ns); if (k > 0 && P.env.sunIrr.x > 0) askShadow(g, r, off(s, w), w, FARS, kd * P.env.sunIrr * k); }   // edges of sun patches close by are sharper than a cell
      g.L += kd * (e + sun); if (rnd(r) >= ps) return false; }
    if (ps > F) g.T *= F / ps;
    float w = 1; float3 H = s.n, wi; const bool sharp = a0 < .005f || (dm && a0 < P.glint); float gl = 0; if (al < 1e-5f) wi = mirror(s.nv, s.ng, wo);
    else {
      if (!sharp) { const float3 ws = sunSample(rnd(r), rnd(r)); if (dot(ws, s.ng) > 0) { const float q = ggxEval(s.nv, wo, ws, al, H); if (q > 1e-4f) askShadow(g, r, shadowFrom(s, ws), ws, FARS, g.T * (dm ? f82(s.col, m.edge, dot(wo, H)) : f3(1.f)) * P.env.sunIrr * q); } }
#ifdef INST
      if (al > P.gaim) {      // rough enough: its highlight's lamps are found by aiming, and the reflected ray leaves them out
        const Lobe lb = {wo, s.nv, al, 0}; float t; float3 lw; if (flameSample(s.p, r, wi, t, lw, nullptr, false, &s.ns, nullptr, &lb) && dot(wi, s.ng) > 0) { const float q = ggxEval(s.nv, wo, wi, al, H); if (q > 0) { float3 d2; const float3 o2 = lampFrom(s, wi, t, d2); askShadow(g, r, o2, d2, t, g.T * (dm ? f82(s.col, m.edge, dot(wo, H)) : f3(1.f)) * lw * q); } } }
#endif
#ifdef INST
      // varnish and satin metal: a lamp is chosen for the highlight, and the reflected ray may run into one as well; both count by how likely they were (Veach 1995). By the ray alone a small lamp shows up as rare, blinding dots
      else if (P.glm && al > .001f) { const Lobe lb = {wo, s.nv, al, 0}; float t, pl; float3 lw; if (flameSample(s.p, r, wi, t, lw, nullptr, false, &s.nv, &pl, &lb) && dot(wi, s.ng) > 0) { const float q = ggxEval(s.nv, wo, wi, al, H); if (q > 0) { float3 d2; const float3 o2 = lampFrom(s, wi, t, d2); askShadow(g, r, o2, d2, t, g.T * (dm ? f82(s.col, m.edge, dot(wo, H)) : f3(1.f)) * lw * (q * pl / (pl + ggxPdf(s.nv, wo, H, al)))); } } gl = 1; }
#endif
      if (!ggxSample(s.nv, wo, al, rnd(r), rnd(r), wi, w, H) || dot(wi, s.ng) <= 0) return false;
#ifdef INST
      if (gl > 0) { gl = ggxPdf(s.nv, wo, H, al); g.lx = s.p; g.ln = s.nv; g.lo = wo; g.la = al; g.fd = 0; }
#endif
    }
    g.T *= (dm ? f82(s.col, m.edge, dot(wo, H)) : f3(1.f)) * w; g.d = wi; g.o = off(s, wi); g.emitOK = (GSPEC || !sharp) && !(al > GAIM) && !(gl > 0); g.pb = gl; g.cone += .5f * al;
  }
  const float q = fminf(maxc(g.T), 1.f); if (g.depth > 2) { if (rnd(r) >= q) return false; g.T *= 1 / q; } return ++g.depth < 24;
}
FN void gatherStart(Gath& g) { g.la = 0; g.fd = 0; g.L = f3(0.f); g.more = false; g.mode = g.what < 3; g.T = f3(1.f); g.sig = f3(0.f); g.cone = .05f; g.path = 0; g.dist = 1e3f; g.depth = 0; g.emitOK = false; }
FN bool gatherStep(Gath& g, Rng& r) {      // one ray; false: the job is finished and its light is in g.L
  const int md = g.mode; const float3 o = md ? g.so : g.o, d = md ? g.sr : g.d; Hit h;
  CK0(ct) TRAV(md, o, d, md == 0 ? 0.f : md == 1 ? 1e-5f : g.s0, md == 0 ? FARR : md == 1 ? fminf(TSTOP(g.st, o), FARS) : g.st, OPTIX_RAY_FLAG_DISABLE_ANYHIT | (md == 1 ? OPTIX_RAY_FLAG_TERMINATE_ON_FIRST_HIT : 0));
  const bool hit = optixHitObjectIsHit(); CK1(1 + md, ct)
#if SER & 1
  { uint k = 7; if (hit) k = P.mats[HITMAT(md)].kind; optixReorder(md ? 7 + md : k, 4); }
#endif
  if (md == 1) { if (!hit) { g.mode = 2; g.s0 = 1e-5f; g.sf *= fogT(o, d, g.st); return true; } g.mode = 0; return g.more; }
  if (hit) hitRead(h, md); else h.t = FARR;
  if (md == 2) {
    if (!hit) { g.L += g.sf; g.mode = 0; return g.more; }
    const Material& m = P.mats[h.mat]; Surf s; surface(h, o, d, m, 0, s); const float F = coatF(m, s, d); g.sf *= s.col * ((1 - F) * (m.kind == PANE ? m.thru : 1.f)); g.s0 = h.t + 1e-4f + (FARR > 1e3f ? 1e-6f * h.t : 0.f); if (maxc(g.sf) < 1e-5f) { g.mode = 0; return g.more; } return true;
  }
  CK0(cs) const bool on = gatherShade(g, r, h, hit); CK1(13, cs) if (g.mode) { g.more = on; return true; } return on;
}
FN float3 clampf(float3 a, float m) { float x = maxc(a); return x > m ? a * (m / x) : (x == x ? a : f3(0.f)); }

// Nearly all light in here comes in through windows, small and bright. A share winA of the gather rays goes straight at them, weighted against the usual pattern (balance heuristic), so nothing is lost or counted twice.
// Sunlit spots on stone and water edges are the other small bright things; trial photons find them (aim()). Each cell keeps the KW sources that should matter most to it.
#define KW 16
struct WinPick { float c[KW]; float cs[KW]; int id[KW]; int n; };
FN void winSetup(WinPick& k, float3 p, const float3* nn) { CKF(9)
  float q[KW]; k.n = 0; int lo = 0; const int nw = min(P.nwins, MAXWIN);
  for (int i = 0; i < nw + P.npats; i++) {
    float3 c; float r, e; if (i < nw) { c = P.wins[i].c; r = sqrtf(P.wins[i].area) * .6f; e = P.wins[i].b * P.wins[i].area; } else { c = P.pats[i - nw].c; r = P.patR; e = P.pats[i - nw].w; }
    const float3 d = c - p; const float d2 = fmaxf(dot(d, d), r * r * .5f), l = sqrtf(d2); e /= d2; if (i < nw) e *= fabsf(dot(P.wins[i].n, d)) / l + .03f; if (nn) e *= sat(dot(*nn, d) / l + r / l); if (!(e > 0)) continue;
    if (k.n < KW) { q[k.n] = e; k.id[k.n++] = i; if (k.n == KW) { lo = 0; for (int j = 1; j < KW; j++) if (q[j] < q[lo]) lo = j; } } else if (e > q[lo]) { q[lo] = e; k.id[lo] = i; lo = 0; for (int j = 1; j < KW; j++) if (q[j] < q[lo]) lo = j; }
  }
  float s = 0; for (int i = 0; i < k.n; i++) { s += q[i]; k.c[i] = s; if (k.id[i] >= nw) { const float3 d = P.pats[k.id[i] - nw].c - p; const float d2 = dot(d, d), r2 = P.patR * P.patR; k.cs[i] = d2 > r2 * 1.1f ? sqrtf(1 - r2 / d2) : -1.f; } } for (int i = 0; i < k.n; i++) k.c[i] /= s;
}
FN float winPdf(const WinPick& k, float3 p, float3 w) {
  float s = 0; const int nw = min(P.nwins, MAXWIN);
  for (int i = 0; i < k.n; i++) {
    const float pr = k.c[i] - (i ? k.c[i - 1] : 0.f); if (k.id[i] >= nw) { const float3 d = P.pats[k.id[i] - nw].c - p; if (k.cs[i] < 0 || dot(w, d) > k.cs[i] * len(d)) s += pr / (2 * PI * (1 - k.cs[i])); continue; }
    const Win& q = P.wins[k.id[i]]; const float c = dot(w, q.n), t = dot(q.c - p, q.n) / c; if (!(t > 0)) continue; const float3 h = p + w * t - q.c; if (fabsf(dot(h, q.u)) < q.hu && fabsf(dot(h, q.v)) < q.hv) s += pr * t * t / (q.area * fabsf(c));
  }
  return s;
}
FN float3 winDir(const WinPick& k, float3 p, float u, float v, float pick) {
  int i = 0; while (i < k.n - 1 && pick >= k.c[i]) i++; const int nw = min(P.nwins, MAXWIN);
  if (k.id[i] >= nw) { const float3 d = norm(P.pats[k.id[i] - nw].c - p); const float z = 1 - u * (1 - k.cs[i]), s = sqrtf(fmaxf(1 - z * z, 0.f)), f = 2 * PI * v; float3 a, b; basis(d, a, b); return norm(a * (s * cosf(f)) + b * (s * sinf(f)) + d * z); }
  const Win& q = P.wins[k.id[i]]; return norm(q.c + q.u * (q.hu * (2 * u - 1)) + q.v * (q.hv * (2 * v - 1)) - p);
}
// Where light may come in anywhere (P.open: no list of windows), the rays that do not go at known bright spots follow what this part of the room has learnt about where its light comes from.
FN float3 cosWin(const WinPick& k, int gu, float3 p, float3 n, float u, float v, Rng& r, float& gw) {     // like gSample: weight relative to a cosine pattern
  const float a = k.n ? P.winA : 0.f; if (a <= 0) return gSample(gu, n, u, v, r, gw); const bool learnt = P.open && gu >= 0; float3 w; if (u < a) w = winDir(k, p, u / a, v, rnd(r)); else if (learnt) w = gSample(gu, n, (u - a) / (1 - a), v, r, gw); else w = cosDir(n, (u - a) / (1 - a), v);
  if (dot(w, n) <= 0) { gw = 0; return w; } const float c = fmaxf(dot(w, n), 1e-6f) / PI; float q = c; if (learnt) { const float* h = P.gcdf + (size_t)gu * GB; const int b = gBin(w, 0, 0); q = P.galpha * c + (1 - P.galpha) * (h[b] - (b ? h[b - 1] : 0.f)) * (GB / (4 * PI)); }
  gw = c / ((1 - a) * q + a * winPdf(k, p, w)); return w;
}
// Density with which cosWin picks a given direction.
FN float cosWinPdf(const WinPick& k, int gu, float3 p, float3 n, float3 w) {
  const float x = dot(w, n); if (x <= 0) return 0; const float c = fmaxf(x, 1e-6f) / PI, a = k.n ? P.winA : 0.f; float q = c; if (gu >= 0 && (P.open || a <= 0)) { const float* h = P.gcdf + (size_t)gu * GB; const int b = gBin(w, 0, 0); q = P.galpha * c + (1 - P.galpha) * (h[b] - (b ? h[b - 1] : 0.f)) * (GB / (4 * PI)); } return a > 0 ? (1 - a) * q + a * winPdf(k, p, w) : q;
}
// Density of the directions of a fine cell's rays. wide: with the sideways share (dwide) that recorded rays have
FN float finePdf(const WinPick& k, int gu, float3 p, float3 n, float3 w, bool wide) { const float q = cosWinPdf(k, gu, p, n, w); return wide ? (1 - P.dwide) * q + (fabsf(dot(w, n)) < .6f ? P.dwide / (2 * PI * 1.2f) : 0.f) : q; }
#ifdef INST
#define FPD(x) , x
#define MISL(pl, pb) ((pl) / ((pl) + (pb)))
#define LRA(l, x) ((l).a = (x))
#else
#define FPD(x)
#define MISL(pl, pb) 1.f
#define LRA(l, x)
#endif
extern "C" __global__ void __raygen__coarse() { CKF(0)   // one coarse cell: sun, flames, bounced light
  uint c = P.list[optixGetLaunchIndex().x]; CellP q = P.cpos[(size_t)c * NPT]; float3 n = oct(q.n); uint side = (uint)(P.ckey[c] >> 62) & 1; Rng r = seed(c, P.frame, 11); float3 e = f3(0.f), es = e; if (P.bake) es += causticE(q.p, n, n, r, 1, side) * (float)P.rays; int gu = gFind(q.p, n, side), gl = P.gacc ? insert(P.gkey, P.gcap, regKey(q.p, n, side)) : -1; WinPick wk; winSetup(wk, q.p, &n);
  const float cap = P.gclamp, old = P.cval[c].n > 0 ? P.fnee * maxc(P.cval[c].e) + 1e-4f : 0.f; float3 p = q.p;
  Gath g; g.what = g.near = 0; for (int job = 0;;) {
    while (!g.what && job < 3 * P.rays) { const int i = job++;
    const int kind = i % 3; if (NPT > 1) { q = P.cpos[(size_t)c * NPT + (i / 3 + P.frame) % NPT]; p = q.p; n = oct(q.n); } if (kind == 0) { if (!(P.env.sunIrr.x > 0)) continue; const float3 w = sunSample(rnd(r), rnd(r)); const float k = dot(w, n); if (k <= 0) continue; g.so = p; g.sr = w; g.st = FARS; g.sf = P.env.sunIrr * k; g.what = 1; g.fresh = true; break; }
    if (kind == 1) { float t; float3 lw, w; float pl = 1; if (!flameSample(p, r, w, t, lw, nullptr, false, &n FPD(&pl))) continue; const float k = dot(w, n); if (k <= 0) continue; lw *= k * MISL(pl, cosWinPdf(wk, gu, p, n, w)); const float a = old > 0 ? fminf(1.f, maxc(lw) / old) : 1.f; if (rnd(r) >= a) continue; g.so = p; g.sr = w; g.st = t; g.sf = lw * (1 / a); g.what = 2; g.fresh = true; break; }
    g.w0 = cosWin(wk, gu, p, n, (i / 3 + rnd(r)) / P.rays, rnd(r), r, g.gw); if (g.gw <= 0) continue; g.pb = fmaxf(dot(g.w0, n), 1e-6f) / (PI * g.gw); g.lx = p; g.ln = n; g.o = p; g.d = g.w0; g.side = side; g.what = 3; g.fresh = true; break;
    }
    if (!g.what) break; if (g.fresh) { gatherStart(g); g.fresh = false; } if (gatherStep(g, r)) continue;
    if (g.what == 1) es += g.L; else if (g.what == 2) e += g.L; else { const float3 l = clampf(g.L * g.gw, cap); e += l * PI; gLearn(gl, g.w0, lum(l), r); } g.what = 0;
  }
  CellE& a = P.cacc[c]; a.e += e; a.s += es; a.n += P.rays;
}
extern "C" __global__ void __raygen__fine() { CKF(0)     // sixteen rays of one fine cell: vector irradiance, without direct sun. The list repeats a cell as often as it deserves.
  const uint li0 = optixGetLaunchIndex().x; uint li = P.list[li0], c = li & 0xffffff, chunk = li >> 24; CellP q = P.fpos[(size_t)c * NPT]; float3 n = oct(q.n); uint side = (uint)(P.fkey[c] >> 62) & 1; Rng r = seed(c, P.frame, 12 + chunk * 64); CellV v = {}; float3 ex = f3(0.f); Rng ro = seed(c, 0, 12); const float u0 = rnd(ro), v0 = rnd(ro); const int gu = gFind(q.p, n, side); WinPick wk; winSetup(wk, q.p, &n);
  auto add = [&](float3 e, float3 w, float3 n) { const float k = dot(w, n); float3 g = n + (w - n * k) / fmaxf(k, .12f); v.vr += g * e.x; v.vg += g * e.y; v.vb += g * e.z; };   // e is irradiance for normal n
  const float e0 = maxc(coarseE(q.p, n, OWNC(side, q), r)), el = P.fnee * e0 + 1e-4f, cap = P.gcapK > 0 ? fminf(P.gclamp, P.gcapK * e0 + .1f) : P.gclamp; const bool keep = P.grec && !(P.flags & 8); uint slot = 0; float ipd = 0; LRec lr = {}; if (keep && !chunk) { P.rfirst[c] = li0; P.rcap[c] = cap; }
  Gath g; g.what = g.near = 0; for (int job = 0;;) {
    while (!g.what && job < 2 * P.rays) { const int i = job++; if (NPT > 1) { q = P.fpos[(size_t)c * NPT + (i / 2) % NPT]; n = oct(q.n); } g.cn = n;
    if (keep) { slot = li0 * P.rays + i / 2; if (i & 1) P.grec[slot] = {0, 0, 0, 0}; else P.lrec[slot] = {0, 0, 0, 0}; r = seed(slot, P.frame, 40 + (i & 1)); }      /* every ray has its own random numbers, so that a pixel can repeat it exactly */
    if (!(i & 1)) { float d; float3 w, lw; float pl = 1; const bool on = flameSample(q.p, r, w, d, lw, &lr, keep, &n FPD(&pl)); if (!on) continue; const float k = dot(w, n); if (k <= 0 || !(maxc(lw) > 0)) { if (keep) P.lrec[slot] = lr; continue; } lw *= k * MISL(pl, finePdf(wk, gu, q.p, n, w, keep)); const float a = fminf(1.f, maxc(lw) / el); if (rnd(r) >= a) continue; if (keep) { lr.w /= a; LRA(lr, a); P.lrec[slot] = lr; } g.w0 = w; g.so = q.p; g.sr = w; g.st = d; g.sf = lw * (1 / a); g.what = 1; g.fresh = true; break; }
    const float t = (float)(chunk * P.rays + i / 2); const float x = u0 + t * .7548776662f, y = v0 + t * .5698402910f; if (keep) {      // some rays go sideways and even a little below the patch's horizon: a pixel on a curved surface may face that way
      r = seed(slot, P.frame, 42); const float pb = 1 / (2 * PI * 1.2f); float pd, k; const float xx = x - floorf(x), yy = y - floorf(y); if (rnd(r) < P.dwide) { const float z = xx * 1.2f - .6f, s = sqrtf(1 - z * z), f = 2 * PI * yy; float3 t, b; basis(n, t, b); g.w0 = norm(t * (s * cosf(f)) + b * (s * sinf(f)) + n * z); k = dot(g.w0, n); pd = (1 - P.dwide) * cosWinPdf(wk, gu, q.p, n, g.w0) + P.dwide * pb; }
      else { g.w0 = cosWin(wk, gu, q.p, n, xx, yy, r, g.gw); if (g.gw <= 0) continue; k = dot(g.w0, n); pd = (1 - P.dwide) * k / (PI * g.gw) + (k < .6f ? P.dwide * pb : 0.f); }
      ipd = 1 / (PI * pd); if (k <= 1e-4f) { P.grec[slot] = {octEnc(g.w0), 0, ipd, 1e3f}; continue; } g.gw = k * ipd; g.pb = pd; }
    else { g.w0 = cosWin(wk, gu, q.p, n, x - floorf(x), y - floorf(y), r, g.gw); if (g.gw <= 0) continue; g.pb = fmaxf(dot(g.w0, n), 1e-6f) / (PI * g.gw); } g.lx = q.p; g.ln = n; g.o = q.p; g.d = g.w0; g.side = side; g.what = 3; g.fresh = true; if (keep) r = seed(slot, P.frame, 43); break;
    }
    if (!g.what) break; if (g.fresh) { gatherStart(g); g.fresh = false; } if (gatherStep(g, r)) continue;
    if (g.what == 1) { if (maxc(g.L) > 0) { const float3 l = clampf(g.L, 4000.f); add(l, g.w0, g.cn); if (keep) P.lrec[slot].e = rgbeEnc(l); } } else { const float3 l = g.L * g.gw, lc = clampf(l, cap); if (keep) P.grec[slot] = {octEnc(g.w0), rgbeEnc(lc), ipd, g.dist}; ex += (l - lc) * PI; add(lc * PI, g.w0, g.cn); v.inv += g.gw / fmaxf(g.dist, .01f); } g.what = 0;
  }
  if (P.flags & 8) return;   // only here to find out which coarse cells will be needed
  float* a = (float*)&P.facc[c]; const float sz = P.cellMin * (1 << ((int)(P.fkey[c] >> 57) & 31));
  if (!chunk) {   // can the sun reach this cell at all? The camera pass only traces shadow rays where it can
    float any = 0; for (int j = 0; j < P.sunTests && any == 0; j++) { float3 ws = sunSample(rnd(r), rnd(r)); if (dot(ws, n) < -.2f) break; if (!blocked(jitterT(q.p, n, 2 * sz, r) + n * 1e-4f, ws, FARS)) any = 1; } a[11] = any;
  }
  if (ex.x + ex.y + ex.z > 0) { float* b = (float*)&P.fex[c]; atomicAdd(b, ex.x); atomicAdd(b + 1, ex.y); atomicAdd(b + 2, ex.z); }     // what the cap cut off; shared out over the surrounding wall later (spreadExcess)
  atomicAdd(a, v.vr.x); atomicAdd(a + 1, v.vr.y); atomicAdd(a + 2, v.vr.z); atomicAdd(a + 3, (float)P.rays); atomicAdd(a + 4, v.vg.x); atomicAdd(a + 5, v.vg.y); atomicAdd(a + 6, v.vg.z); atomicAdd(a + 7, v.inv); atomicAdd(a + 8, v.vb.x); atomicAdd(a + 9, v.vb.y); atomicAdd(a + 10, v.vb.z);
}
// Inherited rays. The patch's light is right for the patch as a whole, not for this pixel: too soft in shadows and corners. The pixel takes over a few of the patch's own rays (the bright ones and the ones
// that ended close by more often), repeats them from its own position with the same random numbers, and adds "what I see minus what the patch saw". On average the patch's error cancels exactly, and
// where the patch was right already both rays see the same, so the correction brings almost no noise. (Multilevel Monte Carlo, Heinrich 1998, with a patch's recorded rays as the coarse level.)
extern "C" __global__ void __raygen__diff() {
  const uint li = optixGetLaunchIndex().x; const DReq q = P.dreq[li]; const uint c = q.cell; const int R = (int)(P.facc[c].n + .5f); if (R <= 0) return; const uint at = P.rfirst[c] * P.rays; const CellP c0 = P.fpos[(size_t)c * NPT]; const float3 n0 = oct(c0.n), ng = oct(q.ng), ns = oct(q.ns), n = oct(q.n); Rng r = seed(li, P.frame, 31), pr = r; const uint side = (uint)(P.fkey[c] >> 62) & 1;
  const float cap = P.rcap[c], size = P.cellMin * (1 << ((int)(P.fkey[c] >> 57) & 31)); const CellV& a = P.facc[c]; const float m = (dot(a.vr, n0) * .2126f + dot(a.vg, n0) * .7152f + dot(a.vb, n0) * .0722f) / R; const float3 o0 = q.p + ng * lift(q.p, ng); WinPick wk; int gu = -1; bool gudone = false; float3 D = f3(0.f); float W = 1, k = 1; float3 wi = n0;
  auto lean0 = [&](float3 w, float3 nr) { const float kk = dot(w, nr); return dot(nr + (w - nr * kk) / fmaxf(kk, .12f), n) * q.fac; };      // how much of a ray the patch's direction-dependent light gives this pixel
  Gath g; g.what = g.near = 0; for (int job = 0;;) {
    while (!g.what && job < 2) { const int i = job++; uint pick = 0; float ws = 0, pw = 1; for (int j = 0; j < P.dk; j++) { const uint s = at + min((int)(rnd(pr) * R), R - 1); float t; if (i) { const GRec& e = P.grec[s]; const float3 v = oct(e.d); const float b = dot(ng, v) > 0 ? fmaxf(dot(n, v), 0.f) : 0.f; t = !(e.ip > 0) || !e.e && b <= 0 ? 0.f : lum(rgbe(e.e)) * (1 + P.dgeo * size / fmaxf(e.dist, 1e-4f)) + P.dalpha * m * (b + .1f) * e.ip; } else { const LRec& e = P.lrec[s]; t = e.w > 0 ? lum(rgbe(e.e)) + P.dalpha * m : 0.f; } ws += t; if (t > 0 && rnd(pr) * ws < t) { pick = s; pw = t; } }
    if (!(ws > 0)) continue; W = ws / (P.dk * pw);
    const CellP cp = P.fpos[(size_t)c * NPT + pick % NPT]; const float3 nr = oct(cp.n);      // the point and direction this ray was measured from
    if (i) { const GRec& e = P.grec[pick]; wi = oct(e.d); if (e.e) D += rgbe(e.e) * (-PI * lean0(wi, nr) * W); const float b = dot(n, wi); if (!(b > 0) || dot(ng, wi) <= 0) continue; W *= PI; g.gw = b * e.ip * bumpShadow(ns, n, wi); g.pb = 1 / (PI * e.ip); g.lx = cp.p; g.ln = nr; g.o = o0; g.d = wi; g.side = side; g.what = 3; g.near = P.dnear > 0 ? 2 : 0; r = seed(pick, P.frec, 43); }
    else { const LRec& e = P.lrec[pick]; 
#ifdef INST
      float3 v0, e1, e2; worldTri(e.inst, e.tri, v0, e1, e2); const float3 Le = triLe(e.tri),
#else
      const uint3 v = P.idx[e.tri]; const float3 Le = P.flames[P.tris[e.tri].t[0]].Le, v0 = P.verts[v.x], e1 = P.verts[v.y] - v0, e2 = P.verts[v.z] - v0,
#endif
      x = v0 + e1 * ((e.uv & 65535) / 65535.f) + e2 * ((e.uv >> 16) / 65535.f), gn = norm(cross(e1, e2));
      { const float3 l = norm(x - cp.p); if (e.e && dot(l, nr) > 0) D += rgbe(e.e) * (-lean0(l, nr) * W); }
      const float3 l = x - q.p; const float d2 = dot(l, l), t = sqrtf(d2); wi = l / t; const float cl = -dot(gn, wi), b = dot(n, wi); if (!(cl > 0) || !(b > 0) || dot(ng, wi) <= 0) continue; g.so = o0; g.sr = wi; g.st = t; 
#ifdef INST
      { const float3 v = x + gn * liftL(P.inst[e.inst], x, gn, e1, e2) - o0; g.st = len(v); g.sr = v / g.st; }
      if (!gudone) { gudone = true; gu = gFind(c0.p, n0, side); winSetup(wk, c0.p, &n0); } const float pl = d2 / (cl * e.w * e.a), mw = pl / (pl + finePdf(wk, gu, cp.p, nr, wi, true));
#else
      const float mw = 1;
#endif
      g.sf = Le * (cl * e.w / d2 * b * mw * bumpShadow(ns, n, wi)); g.what = 1; }
    g.fresh = true; break;
    }
    if (!g.what) break; if (g.fresh) { gatherStart(g); g.fresh = false; } if (gatherStep(g, r)) continue;
    if (g.what == 1) D += clampf(g.L, 4000.f) * W; else D += clampf(g.L * g.gw, cap) * W; g.what = 0;
  }
  D *= q.w; if (!finite3(D)) return; float* o = (float*)&(P.dlay ? P.dlay[(size_t)(c * 2654435761u >> 31) * P.w * P.h + q.px] : P.accum[q.px]); atomicAdd(o, D.x); atomicAdd(o + 1, D.y); atomicAdd(o + 2, D.z);
}
extern "C" __global__ void __raygen__vsun() {     // direct sun in the haze, one voxel
  uint3 i = optixGetLaunchIndex(); Rng r = seed(i.x + i.y * 4099, i.z, P.frame); float3 s = f3(0.f); size_t k = ((size_t)i.z * P.vdim.y + i.y) * P.vdim.x + i.x;
  for (int j = 0; j < P.rays; j++) { float3 p = P.vlo + f3(i.x + rnd(r), i.y + rnd(r), i.z + rnd(r)) * P.vcell; s += sunVis(p, sunSample(rnd(r), rnd(r))); }
  s = s * P.env.sunIrr * (P.fog.sigma / (4 * PI * P.rays)); float* q = P.vsun + k * 3; q[0] = s.x; q[1] = s.y; q[2] = s.z;
}
#ifdef INST
FN bool hzUnseen(float3 lo, float c) {      // haze cells the camera doesn't look through only light other things: a few rays do (wild1)
  const float3 v = lo + f3(.5f * c, .5f * c, .5f * P.hzdz) - P.cam.o; const float ik = 1 / dot(P.cam.r, P.cam.r), z = dot(v, cross(P.cam.u, P.cam.r)) * ik + 2 * c, m = 2 * c * sqrtf(ik); return z <= 0 || fabsf(dot(v, P.cam.r)) * ik > z + m || fabsf(dot(v, P.cam.u) * ik - dot(P.cam.f, P.cam.u) * ik * z) > z * P.h / P.w + m;
}
extern "C" __global__ void __raygen__haze() { CKF(0)      // one cell of the nested boxes: lamps by the tree, everything else by rays in all directions. Points inside buildings do not count: the rooms' light must not spill into the streets
  const uint3 i = optixGetLaunchIndex(); const int l = i.z / P.hznz; const float c = P.hzcell * (1 << l), half = .5f * P.hzn; float4& out = P.hzb[((size_t)i.z * P.hzn + i.y) * P.hzn + i.x]; const float3 lo = f3(P.hzc.x + (i.x - half) * c, P.hzc.y + (i.y - half) * c, P.fog.lo.z + (i.z % P.hznz) * P.hzdz);
  if (l && fmaxf(fabsf(i.x + .5f - half), fabsf(i.y + .5f - half)) < half * .45f - 1.5f) return; Rng r = seed(i.x + i.y * 4099, i.z, P.frame + 9000); int rays = P.rays;
  if (P.wd.hzfew && hzUnseen(lo, c)) rays = min(rays, P.wd.hzfew); float3 s = f3(0.f), p = lo; int n = 0; const float a2 = .15f * c * c;
  Gath g; g.what = g.near = 0; for (int job = 0;;) {
    while (!g.what && job < 2 * rays) { const int k = job++;
      if (!(k & 1)) { p = lo + f3(rnd(r) * c, rnd(r) * c, rnd(r) * P.hzdz); if (blocked(p, f3(0, 0, 1), 6.f)) { job++; continue; } n++; float t; float3 w, lw; if (P.wd.hzsoft > 0) { float pr; const int a = lwPick(p, r, nullptr, pr, nullptr, (k / 2 + rnd(r)) / rays); if (a < 0 || !lightPoint(a, pr, p, r, w, t, lw, nullptr, false, nullptr)) continue; const float h2 = sq(P.wd.hzsoft * c); lw *= t * t < h2 ? 3 * t * t / h2 : 1.f; /* the glow close to a lamp, 1/t2, spread evenly over a ball: the same light in all, but no blinding samples */ } else { if (!flameSample(p, r, w, t, lw)) continue; lw *= t * t / (t * t + a2); } g.so = p; g.sr = w; g.st = t; g.sf = lw; g.what = 1; g.fresh = true; break; }
      g.pb = 0; g.o = p; g.d = sphDir((k / 2 + rnd(r)) / rays, rnd(r)); g.side = 0; g.what = 3; g.fresh = true; break;
    }
    if (!g.what) break; if (g.fresh) { gatherStart(g); g.fresh = false; } if (gatherStep(g, r)) continue;
    s += g.what == 1 ? g.L : clampf(g.L, P.gclamp) * (4 * PI); g.what = 0;
  }
  s = s * (1 / (4 * PI)); if (finite3(s)) out = make_float4(out.x + s.x, out.y + s.y, out.z + s.z, out.w + n);
}
#endif
extern "C" __global__ void __raygen__vamb() {     // everything else arriving in the haze, coarse voxel
  uint3 i = optixGetLaunchIndex(); Rng r = seed(i.x + i.y * 4099, i.z, P.frame + 5000); float3 s = f3(0.f); float* q = P.vamb + (((size_t)i.z * P.cdim.y + i.y) * P.cdim.x + i.x) * 4; float3 c = P.clo + f3(i.x + .5f, i.y + .5f, i.z + .5f) * P.cvcell; if (c.z < -P.cvcell * .5f) return; WinPick wk; winSetup(wk, c, nullptr); const float wa = wk.n ? P.winA : 0.f; const int nw = (int)(wa * P.rays);
  float3 p = c; const float a = (float)nw / P.rays;
  Gath g; g.what = g.near = 0; for (int job = 0;;) {
    while (!g.what && job < 2 * P.rays) { const int k = job++;
    if (!(k & 1)) { p = P.clo + f3(i.x + rnd(r), i.y + rnd(r), i.z + rnd(r)) * P.cvcell; if (p.z < .02f) p.z = .02f; float d; float3 w, lw; if (!flameSample(p, r, w, d, lw)) continue; g.so = p; g.sr = w; g.st = d; g.sf = lw; g.what = 1; g.fresh = true; break; }
    const int j = k / 2; const float3 w = j < nw ? winDir(wk, p, rnd(r), rnd(r), (j + rnd(r)) / nw) : sphDir((j - nw + rnd(r)) / (P.rays - nw), rnd(r)); g.gw = (1 - a) / (4 * PI) + a * winPdf(wk, p, w); g.pb = 0; g.o = p; g.d = w; g.side = 0; g.what = 3; g.fresh = true; break;      // the first rays go at windows, the rest everywhere
    }
    if (!g.what) break; if (g.fresh) { gatherStart(g); g.fresh = false; } if (gatherStep(g, r)) continue;
    s += g.what == 1 ? clampf(g.L, 100.f) : clampf(g.L, P.gclamp) * (1 / g.gw); g.what = 0;
  }
  s = s * (P.fog.sigma / (4 * PI)); q[0] += s.x; q[1] += s.y; q[2] += s.z; q[3] += P.rays;
}
// Light followed forwards sees a surface at its true slope, light followed backwards at its shading slope. Without this factor (Veach 1997, 5.3) sun grazing a
// smooth-shaded surface would carry several times less energy forwards than a path tracer finds backwards. in and out both point away from the surface.
FN float forwards(float3 in, float3 out, float3 n, float3 ng) { return fminf(fabsf(dot(in, n) * dot(out, ng)) / fmaxf(fabsf(dot(in, ng) * dot(out, n)), 1e-6f), 10.f); }
FN float faces(float3 in, float3 ns, float3 ng) { return fminf(fmaxf(dot(in, ns), 0.f) / fmaxf(dot(in, ng), 1e-4f), 10.f); }
// What a photon arriving from wi sends straight to the camera by the glossy part of the surface, per unit of flux density. Bright light on a grazing coat needs this:
// an average direction per cell cannot tell a lens' beam from the window next to it.
FN float3 toCam(const Surf& s, const Material& m, float al, float3 wi, float3 T) {
  if (!P.mirrorCam || al <= .005f) return f3(0.f); float3 v = P.cam.o - s.p; const float l2 = dot(v, v); v = v * (1 / sqrtf(l2)); if (dot(v, s.ng) <= 0) return f3(0.f);
  const float3 g = cross(P.cam.u, P.cam.r); const float z = dot(v * -1.f, g) / dot(P.cam.f, g); if (z <= 0) return f3(0.f); const float3 q = v * (-1 / z) - P.cam.f; if (fabsf(dot(q, P.cam.r)) > 1.05f * dot(P.cam.r, P.cam.r) || fabsf(dot(q, P.cam.u)) > 1.05f * dot(P.cam.u, P.cam.u) * P.h / P.w) return f3(0.f);
  float3 H; const float c = dot(s.ns, wi); if (c <= .02f) return f3(0.f); const float e = ggxEval(s.nv, v, wi, al, H) * glossSide(s.ns, s.nv, wi) / c; if (!(e > 0)) return f3(0.f); return T * (m.kind == METAL ? f82(s.col, m.edge, dot(v, H)) * e : f3(coatF(m, s, v) * e));
}
// Photons: sun, lamp and flames through glass, mirrors and water. They land in the caustic cells and in the haze volume.
// How much the picture would gain from more photons like this one: its share of the light at a surface the camera sees, squared (that is its share of the noise), times the pixels that see it.
FN float gain(const Surf& s, float3 E, float white, uint side) {
  float h; const int l = fineLevel(len(s.p - P.cam.o) * P.pixAngle, .5f, h), i = find(P.fkey, P.fcap, fineKey(s.p, s.ns, l, h, OWN(side | P.open << 1, s))); if (i < 0) return 0; const int ax = domAxis(s.ns); const float na = fabsf(ax < 2 ? s.ng.x : ax < 4 ? s.ng.y : s.ng.z), k = na / (P.gSize * P.gSize);
  int fr; float e = P.gE0; const int q = find(P.qkey, P.qcap, qKey(s.p, ax, 2, fr, side << 1)); if (q >= 0) e += P.gnorm * P.qgl[q].w; const float g = fabsf(lum(E)) * white * k / e; return P.fwt[i] * (P.gSize * P.gSize / (h * h)) * fminf(g * g, P.gSat);
}
// Which cell size fits a photon: run = way since the last glass, mirror or water, tn = apparent size of the light source from there. No single photon may leave a dot that stands out from the light around it
// (known from the first batch of photons), so one that carries much light is spread wider. 0: small and light, so the statistics may choose (all sizes are filled).
FN int spreadLevel(float3 p, float3 ns, float w, float flux, bool split, uint side, Rng& r) {
  if (!split && P.qwho || !(P.qspread > 0) || !(P.qboost > 0)) return 0; int fr; float e = P.gE0; const int j = find(P.qkey, P.qcap, qKey(p, domAxis(ns), 2, fr, side << 1)); if (j >= 0) e += P.qboost * P.qgl[j].w;
  const float q = sqrtf(flux * P.qfin / (P.qdot * e)); if (fmaxf(w, q) < 2 * P.qcell) return 0;
  const int i = 8 + (int)floorf(log2f(fmaxf(w, q) / P.qcell) + rnd(r)); return i < P.qw0 ? 0 : min(i, P.qw1);
}
// Glass that splits colours: such a photon is followed as three, with wavelengths spread evenly over the spectrum and otherwise the same random numbers. Where they land together they add up to white.
// Photons too have a single trace instruction, and a thread starts its next photon as soon as one is lost.
struct Phot { float3 o, d, T, sig, wl; float lam, run, tn, T0; int depth, turns, kind; uint tri, side; bool spec, mute, test, split; };      // test: first find out whether the sun reaches this spot of the window at all
FN float bright(float3 E) { return fmaxf(maxc(f3(fabsf(E.x), fabsf(E.y), fabsf(E.z))) * .6f, fabsf(lum(E))); }
FN bool photonStart(Phot& q, Rng& r, uint id, int band) {
  q.kind = id < P.pn0 ? 0 : id < P.pn1 ? 1 : 2; q.test = q.kind == 0; q.tri = 0;
  if (q.kind == 0) {
    const float u = rnd(r); int a = 0, b = P.nwin - 1; while (a < b) { const int m = (a + b) >> 1; if (P.winCdf[m] > u) b = m; else a = m + 1; } const float pr = P.winCdf[a] - (a ? P.winCdf[a - 1] : 0.f); q.tri = a; const uint3 x = P.idx[P.winTri[a]]; const float3 v0 = P.verts[x.x], e1 = P.verts[x.y] - v0, e2 = P.verts[x.z] - v0, g = cross(e1, e2); const float su = sqrtf(rnd(r)), v = rnd(r); const float3 p = v0 + e1 * (su * (1 - v)) + e2 * (su * v);
    const float3 w = sunSample(rnd(r), rnd(r)); q.T = P.env.sunIrr * (fabsf(dot(g, w)) * .5f / fmaxf(pr, 1e-20f) * fogT(p, w, FARS)); q.o = p + w * 2e-4f; q.d = w;
  } else {
    uint t; float A; float3 Le; if (q.kind == 1) { t = P.lampTri0 + min((int)(rnd(r) * P.lampTris), P.lampTris - 1); A = P.lampTris; Le = P.mats[P.lampMat].color * P.mats[P.lampMat].strength; }
#ifndef INST
    else { const Flame& f = P.flames[min((int)(rnd(r) * P.nflames), P.nflames - 1)]; t = f.tri0 + min((int)(rnd(r) * f.ntri), f.ntri - 1); A = (float)f.ntri * P.nflames; Le = f.Le; }
#else
    else return false;
#endif
   
    const uint3 x = P.idx[t]; const float3 v0 = P.verts[x.x], e1 = P.verts[x.y] - v0, e2 = P.verts[x.z] - v0, g = cross(e1, e2); const float A2 = len(g); if (A2 < 1e-14f) return false; const float3 n = g / A2; const float su = sqrtf(rnd(r)), v = rnd(r); q.o = v0 + e1 * (su * (1 - v)) + e2 * (su * v) + n * 2e-5f; q.d = cosDir(n, rnd(r), rnd(r)); q.T = Le * (PI * .5f * A2 * A);
  }
  q.T *= P.pscale[q.kind]; q.T0 = maxc(q.T); q.lam = -rnd(r); if (band) { q.lam -= band / 3.f; if (q.lam <= -1) q.lam += 1; } q.mute = band > 0; q.spec = false; q.sig = f3(0.f); q.wl = f3(1.f); q.run = 0; q.tn = q.kind == 0 ? P.env.sunTan : 0; q.depth = q.turns = 0; q.side = q.kind == 0 && !P.open; return true;
}
FN bool photonShade(Phot& q, Rng& r, const Hit& h) {
    float3 &o = q.o, &d = q.d, &T = q.T, &sig = q.sig, &wl = q.wl; float &lam = q.lam, &run = q.run, &tn = q.tn, &T0 = q.T0; int &depth = q.depth, &turns = q.turns; bool &spec = q.spec, &mute = q.mute, &split = q.split; const bool lamp = q.kind == 1; const uint tri = q.tri;
    const bool air = sig.x + sig.y + sig.z == 0; run += h.t;
    if (air && h.t > .05f) {
      if ((spec || lamp) && !mute && P.photonScaleVol > 0 && (P.vshare >= 1 || rnd(r) < P.vshare)) { float step = .45f; for (float t = step * rnd(r); t < h.t; t += step) { float3 p = (o + d * t - P.vlo) / P.vcell; int x = (int)floorf(p.x + rnd(r) - .5f), y = (int)floorf(p.y + rnd(r) - .5f), z = (int)floorf(p.z + rnd(r) - .5f); if (x < 0 || y < 0 || z < 0 || x >= P.vdim.x || y >= P.vdim.y || z >= P.vdim.z) continue; float3 f = T * wl * (step * expf(-P.fog.sigma * t) * P.photonScaleVol * (1 / P.vshare)); float* v = P.vcau + (((size_t)z * P.vdim.y + y) * P.vdim.x + x) * 3; atomicAdd(v, f.x); atomicAdd(v + 1, f.y); atomicAdd(v + 2, f.z); } }
      T *= expf(-P.fog.sigma * h.t);
    }
    const Material& m = P.mats[h.mat]; T *= expv(sig * -h.t); Surf s; surface(h, o, d, m, 0, s); float3 wo = -d; if (m.kind == EMIT) return false; const float white = lam > 0 && lam < 9 ? 1 / splitLum(lam) : 1.f;
    if (m.kind == GLASS) { const bool on = lam <= 0, go = glassStep(m, s, wo, r, T, d, sig, lam, &wl); if (on && lam > 0) { split = true; mute = false; if (P.tri3) { T *= 1 / 3.f; T0 *= 1 / 3.f; } } if (!go) return false; T *= forwards(wo, d, s.nv, s.ng);
      // Light is n² denser inside glass or water. Paths from the camera leave that out on the way in and on the way out, where it cancels. A photon that lands inside (the floor of a pool) must leave it out too, or everything under water shines n² too bright.
      if (dot(d, s.ng) < 0) T *= s.back ? m.ior * m.ior : 1 / (m.ior * m.ior); o = off(s, d); spec = true; }
    else if (m.kind == WATER || m.kind == PANE) { const bool outside = depth == 0 && q.kind == 0 && !P.open; if (outside) q.side = m.tex >= 0;
      // These sheets have no thickness, so how much passes depends on the side one looks from. The camera looks from the far side of what a photon crosses: use the value from there.
      float F = coatF(m, s, wo), Ft = fresnel(dot(s.n, wo), s.back ? m.ior : 1 / m.ior), pr = m.kind == WATER && !spec ? .85f : fminf(F, .9f); if (outside) pr = fminf(F, P.outer);      // off the outside of the glass, perhaps in through another window
      if (rnd(r) < pr) { T *= F / pr; d = mirror(s.nv, s.ng, wo); T *= forwards(wo, d, s.nv, s.ng); spec = true; } else { T *= s.col * ((1 - Ft) / (1 - pr)); if (m.kind == PANE && rnd(r) >= m.thru) { if ((spec || lamp) && !mute && !P.gpass) { const float3 E = T * wl; qDeposit(s.p, s.ng, s.ng, E, wo, white, q.side << 1, f3(0.f), spreadLevel(s.p, s.ns, P.qspread * tn * run, fmaxf(bright(E), fabsf(lum(E)) * white), lam > 0 && q.kind == 0, q.side, r)); } return false; } if (m.kind == PANE) q.side ^= m.tex >= 0; } o = off(s, d);
    } else {
      float al = s.rough * s.rough; bool dm = m.kind == METAL; if (dm && s.back && !P.mrec) return false;      /* inside a frame that holds a prism: half of all photons on metal used to bounce around in there, for 1% of the lens' light */ if (P.gpass && q.kind == 0 && !mute && (spec || lamp) && (!dm || al > .1f)) { const float g = gain(s, T * wl * faces(wo, s.ns, s.ng), white, q.side); atomicAdd(&P.counters[9], 1u); if (g > 0) { atomicAdd(&P.counters[10], 1u); atomicAdd((float*)&P.counters[16 + P.nwin + tri], g); } } if (P.patAcc && !dm) { const float3 g = (s.p - P.fog.lo) / P.patCell; const int x = (int)g.x, y = (int)g.y, z = (int)g.z; if (x >= 0 && y >= 0 && z >= 0 && x < P.patDim.x && y < P.patDim.y && z < P.patDim.z) { const float l = lum(T * s.col); float* a = (float*)(P.patAcc + ((size_t)z * P.patDim.y + y) * P.patDim.x + x); atomicAdd(a, s.p.x * l); atomicAdd(a + 1, s.p.y * l); atomicAdd(a + 2, s.p.z * l); atomicAdd(a + 3, l); } }
      if (dm && P.mrec && !s.back && (spec || lamp) && !mute && !P.gpass) mStore(s.p, s.ns, s.ng, T * wl * faces(wo, s.ns, s.ng), wo, fmaxf(lam, 0.f));
      if (!dm) { float F = coatF(m, s, wo); if (!(spec || lamp)) { if (al >= .005f) return false; } /* polished stone mirrors direct light too */ else { if (!mute && !P.gpass) {
        { const float3 E = T * wl * faces(wo, s.ns, s.ng); qDeposit(s.p, s.ns, s.ng, E, wo, white, q.side << 1, toCam(s, m, al, wo, E), spreadLevel(s.p, s.ns, P.qspread * tn * run, fmaxf(bright(E), fabsf(lum(E)) * white), lam > 0 && q.kind == 0, q.side, r)); } } } if (rnd(r) >= F) return false; } else if (al > .1f && (spec || lamp) && !mute && !P.gpass) { const float3 E = T * wl * faces(wo, s.ns, s.ng); qDeposit(s.p, s.ns, s.ng, E, wo, white, 1 | q.side << 1, toCam(s, m, al, wo, E)); }
      float w = 1; float3 H = s.n, wi; if (al < 1e-5f) { wi = mirror(s.nv, s.ng, wo); spec = true; } else { spec |= al < .005f || (dm && al < P.glint); if (!(spec || lamp)) return false; if (!ggxSample(s.nv, wo, al, rnd(r), rnd(r), wi, w, H) || dot(wi, s.ng) <= 0) return false; } if (dm) T *= f82(s.col, m.edge, dot(wo, H)); T *= w * forwards(wo, wi, s.nv, s.ng); d = wi; o = off(s, d);
    }
    // The source's apparent size holds along a chain of glass surfaces close together. After a far second mirror or lens it is unknown: such photons keep to the statistics.
    if (dot(d, wo) > -.999999f) { if (!turns++) { if (q.kind) tn = P.lampSpread * (q.kind == 1 ? P.lampR : P.flameR) / fmaxf(run, .01f); run = 0; } else { if (run > .6f * P.unit) tn = 0; run = 0; } }      /* straight through a pane changes nothing */
    if (q.kind == 0 && spec && !mute && depth <= 6 && P.counters) atomicAdd(&P.counters[16 + tri], 1u);
    if (depth > 4) { const float k = fminf(maxc(f3(fabsf(T.x), fabsf(T.y), fabsf(T.z))) / T0 * 4.f, 1.f); if (rnd(r) >= k) return false; T *= 1 / k; } return ++depth < 48;
}
FN bool photonStep(Phot& q, Rng& r) {
  const float3 o = q.o, d = q.d; TRAV(q.test ? 1 : 0, o, d, q.test ? 1e-5f : 0.f, FARS, OPTIX_RAY_FLAG_DISABLE_ANYHIT | (q.test ? OPTIX_RAY_FLAG_TERMINATE_ON_FIRST_HIT : 0)); const bool hit = optixHitObjectIsHit();
#if SER & 2
  { uint k = 7; if (hit) k = P.mats[HITMAT(0)].kind; optixReorder(q.test ? 6 : k, 3); }
#endif
  if (q.test) { q.test = false; q.o = o + d * 8e-4f; q.d = -d; return !hit; } if (!hit) return false;
  Hit h; hitRead(h, 0); return photonShade(q, r, h);
}
extern "C" __global__ void __raygen__photon() {
  const uint id = optixGetLaunchIndex().x * P.pper; Rng r, r0; Phot q; q.split = false; int j = -1, band = 0;
  for (bool live = false;;) {
    if (!live) { if (q.split && P.tri3 && band < 2) band++; else { if (++j >= (int)P.pper) break; band = 0; q.split = false; r0 = seed(id + j, P.frame, 13); } r = r0; live = photonStart(q, r, id + j, band); if (!live) continue; }
    live = photonStep(q, r);
  }
}

// How much surface does a wide caustic cell hold? Short rays down its axis count the surfaces that face its way: 1 for a flat wall, less where there are gaps.
extern "C" __global__ void __raygen__cover() {
  const uint c = P.list[optixGetLaunchIndex().x]; const u64 k = P.qkey[c]; const int lv = (int)(k >> 57) & 15, ax = (int)(k >> 54) & 7, N = P.rays; const float h = qSize(lv), dep = h / qSlab(lv); Rng r = seed(c, 5, 17); float s = 0;
  const float u0 = (float)((int)((k >> 36) & 0x3ffff) - 131072) * h, v0 = (float)((int)((k >> 18) & 0x3ffff) - 131072) * h, w0 = ((float)((int)(k & 0x3ffff) - 131072) - .37f) * dep; const float sg = ax & 1 ? -1.f : 1.f; const float3 A = ax < 2 ? f3(sg, 0, 0) : ax < 4 ? f3(0, sg, 0) : f3(0, 0, sg);
  for (int j = 0; j < N * N; j++) {
    const float u = u0 + (j % N + rnd(r)) / N * h, v = v0 + (j / N + rnd(r)) / N * h, w = w0 + (sg > 0 ? dep : 0.f); const float3 o = (ax < 2 ? f3(w, u, v) : ax < 4 ? f3(u, w, v) : f3(u, v, w)) - P.qoff; float t0 = 0; int in = 0;      // in: how many solid things the ray is inside of. What is buried in them (the mortar under a tile) never sees light and does not count
    for (int q = 0; q < 6; q++) { Hit H; if (!trace(0, o, -A, t0, dep, H)) break; t0 = H.t + 1e-4f; const int kind = P.mats[H.mat].kind; if ((k >> 62 & 1) ? kind != METAL : kind != DIEL && kind != PANE) continue; Surf f; surface(H, o, -A, P.mats[H.mat], 0, f, true); if (kind != PANE) { if (f.back) { in = max(in - 1, 0); continue; } if (in++) continue; } if (domAxis(kind == PANE ? f.ng : f.ns) == ax) s += 1; }
  }
  P.qval[(size_t)c * 8 + 7] = fmaxf(s / (N * N), .02f);
}
