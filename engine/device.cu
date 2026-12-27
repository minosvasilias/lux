#include "fast.cuh"
#ifdef INST
#define SPECLIT true
#else
#define SPECLIT false
#endif

FN void cameraRayAt(uint x, uint y, float u, float v, float3& o, float3& d) {      // Blackman-Harris filter by importance sampling
  const int N = 1024; const float jx = P.bh[min((int)(u * N), N - 1)].x, jy = P.bh[min((int)(v * N), N - 1)].x, px = (x + .5f + jx) / P.w * 2 - 1, py = (y + .5f + jy) / P.w * 2 - (float)P.h / P.w; o = P.cam.o; d = norm(P.cam.f + P.cam.r * px + P.cam.u * py);
}
FN void cameraRay(uint x, uint y, Rng& r, float3& o, float3& d) { const float u = rnd(r), v = rnd(r); cameraRayAt(x, y, u, v, o, d); }

// ---------------------------------------------------------------- brute force, unbiased: the yardstick for everything else
FN float3 pathBrute(float3 o, float3 d, Rng& r, float u0, bool& split) {
  float lam = -(u0 - floorf(u0)); float3 L = f3(0.f), T = f3(1.f), sig = f3(0.f), Lw = L, Lx = L, wl = T; /* Lw: found before glass split the light; wl: the colour of what came after; Lx: light that brings its own colour */ bool sunB = true, flameB = true; const float sg = P.fog.sigma; int pass = 0, nd = 0; const bool ph = P.flags & 16; bool diff = false, mid = false;   // ph: light focused by glass, mirrors and water onto matte surfaces and haze comes from photons; everything else is path traced
#ifdef INST
  float fal = 0, fd = 0, pb = 0; Lobe lb; float3 lx, ln; int lk = 0; bool last = false;      // the last surface that chose lamps: 0 < fal, way since, density of the direction taken; lk: 1 matte, 2 shiny, 3 haze; see camera.cuh. last: this ray only counts if it runs into a lamp
#define LAST last
#define MEDT(t) expv(sig * -(t))      // aimed light inside coloured glass or water
#else
#define LAST false
  float fal, fd;
#endif
  auto lit = [&](bool flame) { return !(ph && diff) || (flame && mid); };
  for (int depth = 0; depth < P.maxDepth; depth++) {
    Hit h; bool hit = trace(0, o, d, 0.f, FARR, h); float a, b;
    if (ph && !diff && P.hfog && h.t > 1.f && fogRange(o, d, h.t, a, b)) {   // the reference always collects the light in the haze, at four points weighted by how much haze lies in front, and only then decides where the path goes on
      const float pT = 1 - expf(-sg * (b - a)); const int K = P.hfog; const float3 T0 = T * expv(sig * -(a + .5f * (b - a)));
      for (int j = 0; j < K; j++) {
        const float t = a - logf(1 - (j + rnd(r)) / K * pT) / sg; const float3 x = o + d * t, w0 = T0 * (pT / K); float3 wi = sunSample(rnd(r), rnd(r)); L += w0 * sunVis(x, wi) * P.env.sunIrr * (1 / (4 * PI)); float dist; float3 lw;
        if (!j && flameSample(x, r, wi, dist, lw)) L += w0 * lw * segVis(x, wi, dist) * (K / (4 * PI));
        const float3 q = (x - P.vlo) / P.vcell; const int X = min(max((int)q.x, 0), P.vdim.x - 1), Y = min(max((int)q.y, 0), P.vdim.y - 1), Z = min(max((int)q.z, 0), P.vdim.z - 1); const float* c = P.vcau + (((size_t)Z * P.vdim.y + Y) * P.vdim.x + X) * 3; L += w0 * f3(c[0], c[1], c[2]) * (1 / sg);
      }
      if (rnd(r) < pT) { const float t = a - logf(1 - rnd(r) * pT) / sg; T *= expv(sig * -t); o = o + d * t; d = sphDir(rnd(r), rnd(r)); sunB = flameB = false; diff = true; mid = false; goto roulette; }
    } else if (fogRange(o, d, h.t, a, b)) {
      float s = -logf(1 - rnd(r)) / sg;
      if (s < b - a) {
        float t = a + s; T *= expv(sig * -t); o = o + d * t; float3 wi = sunSample(rnd(r), rnd(r)); L += T * sunVis(o, wi) * P.env.sunIrr * (1 / (4 * PI)); float dist; float3 lw;
#ifdef INST
        if (last) break; float pl; if (flameSample(o, r, wi, dist, lw, nullptr, false, nullptr, &pl)) L += T * lw * segVis(o, wi, dist) * MEDT(dist) * (pl / (pl + 1 / (4 * PI)) / (4 * PI)); d = sphDir(rnd(r), rnd(r)); sunB = false; flameB = diff = true; mid = false; fal = 1; fd = 0; lk = 3; pb = 1 / (4 * PI); lx = o; goto roulette;
#endif
        if (flameSample(o, r, wi, dist, lw)) L += T * lw * segVis(o, wi, dist) * (1 / (4 * PI));
        if (ph) { float3 q = (o - P.vlo) / P.vcell; int x = min(max((int)q.x, 0), P.vdim.x - 1), y = min(max((int)q.y, 0), P.vdim.y - 1), z = min(max((int)q.z, 0), P.vdim.z - 1); const float* c = P.vcau + (((size_t)z * P.vdim.y + y) * P.vdim.x + x) * 3; L += T * f3(c[0], c[1], c[2]) * (1 / sg); }
        d = sphDir(rnd(r), rnd(r)); sunB = flameB = false; diff = true; mid = false; goto roulette;
      }
    }
    if (LAST && !hit) break; if (!hit) { L += T * sky(d); if (sunB && lit(false)) { const float k = ph && lam > 0 ? P.sunWide : 1.f, c = -dot(d, P.env.sunDir), t = k * P.env.sunTan; if (k == 1 ? c > P.env.sunCos : c > 0 && c * c * (1 + t * t) > 1) L += T * sunRad() * (1 / (k * k)); } break; }      /* sunwide=6: see camera.cuh */
    {
      const Material& m = P.mats[h.mat]; T *= expv(sig * -h.t); Surf s; surface(h, o, d, m, 0, s); float3 wo = -d;
#ifdef INST
      if (m.kind == EMIT) { if (flameB && !s.back) L += T * glowOf(m, s) * (fal > 0 ? pb / (pb + hitPdf(h, s, d, lx, fd + h.t, lk == 3 ? nullptr : &ln, lk == 2 ? &lb : nullptr)) : 1.f); break; } if (last && m.kind != WATER && m.kind != PANE) break;
#endif
      if (m.kind == EMIT) { if ((flameB || !m.pad) && lit(m.pad)) L += T * m.color * m.strength; break; }
      if (m.kind == GLASS) {
        float ior = m.ior;
        if (m.disp > 0) { if (lam <= 0) { Lw = L; L = f3(0.f); } ior += m.disp * splitLight(lam, wl); split = true; }
        float eta = s.back ? 1.f / ior : ior, c = dot(s.nv, wo), F = fresnel(c, eta); if (c <= 0) break;
        if (rnd(r) < F) { d = norm(s.nv * (2 * c) - wo); if (dot(d, s.ng) <= 0) break; }
        else { float e = 1 / eta, k = 1 - e * e * (1 - c * c); d = norm(wo * -e + s.nv * (e * c - sqrtf(fmaxf(k, 0.f)))); if (dot(d, s.ng) >= 0) break; sig = s.back ? f3(0.f) : m.sigma; }
        o = off(s, d); sunB = flameB = true; mid = false; fal = 0; goto roulette;
      }
      float al = fmaxf(s.rough * s.rough, 0.f);
      if (m.kind == WATER || m.kind == PANE) {
        float F = coatF(m, s, wo);
        if (rnd(r) < F) { if (LAST) break; float w = 1; float3 H; if (al < 1e-5f) d = norm(s.nv * (2 * dot(s.nv, wo)) - wo); else { float3 wi; if (!ggxSample(s.nv, wo, al, rnd(r), rnd(r), wi, w, H)) break; d = wi; } if (dot(d, s.ng) <= 0) break; T *= w; o = off(s, d); sunB = flameB = true; mid = false; fal = 0; goto roulette; }
        fd += h.t; T *= s.col; if (m.kind == WATER || rnd(r) < m.thru) { o = off(s, d); if (++pass > 60) break; depth--; continue; }   // straight through does not count as a bounce
        if (LAST) break; float3 wi = sunSample(rnd(r), rnd(r)); float c = -dot(s.nv, wi); if (c > 0) L += T * sunVis(off(s, wi), wi) * P.env.sunIrr * (c / PI); float dist; float3 lw;
#ifdef INST
        float pl; ln = -s.nv; if (flameSample(s.p, r, wi, dist, lw, nullptr, false, &ln, &pl)) { c = -dot(s.nv, wi); if (c > 0) L += T * lw * lampVis(s, wi, dist, true) * MEDT(dist) * (c / PI * pl / (pl + c / PI)); }
        d = cosDir(-s.nv, rnd(r), rnd(r)); if (dot(d, s.ng) >= 0) break; last = ++nd > P.dmax; o = off(s, d); sunB = false; flameB = diff = true; mid = false; fal = 1; fd = 0; lk = 1; pb = -dot(d, s.nv) / PI; lx = s.p; goto roulette;
#endif
        if (flameSample(s.p, r, wi, dist, lw)) { c = -dot(s.nv, wi); if (c > 0) L += T * lw * lampVis(s, wi, dist, true) * (c / PI); }
        if (ph) L += T * causticE(s.p, -s.ng, -s.nv, r) * (1 / PI);
        if (++nd > P.dmax) break; d = cosDir(-s.nv, rnd(r), rnd(r)); if (dot(d, s.ng) >= 0) break; o = off(s, d); sunB = flameB = false; diff = true; mid = false; goto roulette;
      }
      // diffuse under a dielectric coat, or metal
      float F = m.kind == DIEL ? coatF(m, s, wo) : 1.f; float3 kd = m.kind == DIEL ? s.col * (1 - F) : f3(0.f); bool gs = al > .005f, gf = al > .1f;
      auto eval = [&](float3 wi, bool gloss) { float3 f = f3(0.f); float c = dot(s.n, wi); if (c > 0 && m.kind == DIEL) f = kd * (c / PI * bumpShadow(s.ns, s.n, wi)); if (gloss) { float3 H; float g = ggxEval(s.nv, wo, wi, al, H) * glossSide(s.ns, s.nv, wi); f += m.kind == METAL ? f82(s.col, m.edge, dot(wo, H)) * g : f3(F * g); } return f; };
      float3 wi = sunSample(rnd(r), rnd(r)), f = eval(wi, gs); const bool ours = !(ph && diff && m.kind == METAL && al < P.glint); if (maxc(f) > 0 && ours) L += T * f * sunVis(shadowFrom(s, wi), wi) * P.env.sunIrr; float dist; float3 lw;
#ifdef INST
      float pl; if (m.kind == DIEL && flameSample(s.p, r, wi, dist, lw, nullptr, false, &s.ns, &pl)) { f = eval(wi, false); if (maxc(f) > 0) L += T * f * lw * (pl / (pl + (1 - F / (F + maxc(kd) + 1e-6f)) * dot(s.n, wi) / PI)) * lampVis(s, wi, dist) * MEDT(dist); }
      if (gs) { const Lobe l2 = {wo, s.nv, al, 0}; float pd; if (flameSample(s.p, r, wi, dist, lw, nullptr, false, &s.ns, &pd, &l2) && dot(wi, s.ng) > 0) { float3 H; const float g = ggxEval(s.nv, wo, wi, al, H); if (g > 0) L += T * lw * (m.kind == METAL ? f82(s.col, m.edge, dot(wo, H)) : f3(F)) * (g * pd / (pd + ggxPdf(s.nv, wo, H, al) * (m.kind == METAL ? 1.f : F / (F + maxc(kd) + 1e-6f)))) * lampVis(s, wi, dist) * MEDT(dist); } }
#else
      if (flameSample(s.p, r, wi, dist, lw)) { f = eval(wi, gf); if (maxc(f) > 0 && (ours || !gf)) L += T * f * lw * lampVis(s, wi, dist); }
#endif
      if (ph && m.kind == DIEL) L += T * kd * (1 / PI) * causticE(s.p, s.ns, s.n, r);
      const bool stop = ph && P.mrec && !diff && m.kind == METAL && gf && !s.back;      /* the inside of a frame that holds a prism: nobody measured how much surface a cell has there, so path trace it */ if (stop) { float3 x; L += T * mGather(s, m, wo, al, r, fmaxf(lam, 0.f), x); Lx += T * x; }      // from here on the path treats this metal like a matte wall: focused light has come from the photons
      float ps = m.kind == METAL ? 1.f : F / (F + maxc(kd) + 1e-6f);
      if (rnd(r) < ps) { float w; float3 H; if (al < 1e-5f) { wi = s.nv * (2 * dot(s.nv, wo)) - wo; H = s.nv; w = 1; } else if (!ggxSample(s.nv, wo, al, rnd(r), rnd(r), wi, w, H)) break; if (dot(wi, s.ng) <= 0) break; T *= (m.kind == METAL ? f82(s.col, m.edge, dot(wo, H)) : f3(F)) * (w / ps); d = wi; sunB = !gs; flameB = SPECLIT || !gf; 
#ifdef INST
        fal = gs ? al : 0; fd = 0; if (gs) { lk = 2; pb = ps * ggxPdf(s.nv, wo, H, al); lx = s.p; ln = s.ns; lb = {wo, s.nv, al, 0}; }
#else
        fal = fd = 0;
#endif
        mid = m.kind == DIEL && al >= .005f && !gf; if (stop) { diff = true; mid = false; } }
#ifdef INST
      else { last = ++nd > P.dmax; d = cosDir(s.n, rnd(r), rnd(r)); if (dot(d, s.ng) <= 0) break; T *= kd * (bumpShadow(s.ns, s.n, d) / (1 - ps)); sunB = false; flameB = diff = true; mid = false; fal = 1; fd = 0; lk = 1; pb = (1 - ps) * dot(d, s.n) / PI; lx = s.p; ln = s.ns; }
#else
      else { if (++nd > P.dmax) break; if (P.hguide && nd <= P.hguide) { WinPick wk; winSetup(wk, s.p, &s.n); float gw; d = cosWin(wk, -1, s.p, s.n, rnd(r), rnd(r), r, gw); T *= gw; if (!(gw > 0)) break; } else d = cosDir(s.n, rnd(r), rnd(r)); if (dot(d, s.ng) <= 0) break; T *= kd * (bumpShadow(s.ns, s.n, d) / (1 - ps)); sunB = flameB = false; diff = true; mid = false; }
#endif
      o = off(s, d);
    }
  roulette:
    if (depth > 5) { float q = fminf(maxc(f3(fabsf(T.x), fabsf(T.y), fabsf(T.z))), .97f); if (rnd(r) >= q) break; T *= 1 / q; }
  }
  return Lw + wl * L + Lx;
}
extern "C" __global__ void __raygen__brute() {
  uint3 i = optixGetLaunchIndex(); uint k = i.y * P.w + i.x; const bool li = P.plist; const uint at = k; if (li) { if (at >= P.nlist) return; k = P.plist[at]; i.x = k % P.w; i.y = k / P.w; } /* a list: some pixels get more samples than others */ float3 s = f3(0.f); Rng rw = seed(k, 0, 99); const float uw = rnd(rw) + (li ? at * 3242174889u : 0u) * 2.3283064e-10f;      /* whole-number steps of the golden-ratio kind: as a float product, a count of two million leaves only quarter steps, and the spectrum shrinks to four colours */      // a pixel's samples share out the wavelengths evenly
  for (int j = 0; j < P.spp; j++) { Rng r = li ? seed(at, P.frame, j + 5000) : seed(k, P.frame, j); float3 o, d; cameraRay(i.x, i.y, r, o, d); const Rng r0 = r; const float u = uw + (((uint)P.frame * P.spp + j) * 2654435769u) * 2.3283064e-10f; bool split = false; float3 L = pathBrute(o, d, r, u, split);
    if (split && P.tri3 > 1) { for (int k = 1; k < 3; k++) { r = r0; L += pathBrute(o, d, r, u + k / 3.f, split); } L *= 1 / 3.f; }      /* colours split by glass: the same path in three wavelengths */  if (isfinite(L.x + L.y + L.z)) s += L; }
  if (li) { float* a = (float*)&P.accum[k]; atomicAdd(a, s.x); atomicAdd(a + 1, s.y); atomicAdd(a + 2, s.z); atomicAdd(a + 3, (float)P.spp); return; } float4 a = P.accum[k]; P.accum[k] = make_float4(a.x + s.x, a.y + s.y, a.z + s.z, a.w + P.spp);
}
extern "C" __global__ void __miss__none() {}
#include "camera.cuh"
#ifdef INST
#include "wave.cuh"
#include "live_cam.cuh"
#include "live_wildw.cuh"
#endif
extern "C" __global__ void __raygen__ao() {   // per vertex: how open it is within 12 mm, 6 cm and 50 cm, and how much of an edge (P.albedo holds the normals)
  uint3 q = optixGetLaunchIndex(); size_t i = (size_t)q.y * P.w + q.x; if (i >= (size_t)P.rays) return; float3 p = P.verts[i], n = f3(P.albedo[i].x, P.albedo[i].y, P.albedo[i].z), t, b; basis(n, t, b); Rng r = seed(q.x, q.y, 77); const float R[3] = {.012f, .06f, .5f}; float a[4] = {0, 0, 0, 0}; const int N = 48;
  for (int k = 0; k < N; k++) {
    float u = (k + rnd(r)) / N, f = 2 * PI * fmodf(k * .61803399f + rnd(r) * .05f, 1.f), s = sqrtf(u); float3 l = t * (s * cosf(f)) + b * (s * sinf(f)); float c = sqrtf(1 - u); Hit h; bool hit = trace(1, p + n * 3e-4f, l + n * c, 0.f, R[2], h); float d = hit ? h.t : 1e9f;
    for (int j = 0; j < 3; j++) a[j] += d < R[j] ? sqrtf(d / R[j]) : 1.f;
    if (trace(1, p - n * 4e-4f, l - n * c, 0.f, R[0], h)) a[3] += 1 - h.t / R[0];      // thin or sharp: the way through is short
  }
  P.accum[i] = make_float4(a[0] / N, a[1] / N, a[2] / N, a[3] / N);
}
extern "C" __global__ void __raygen__id() {   // what each pixel's centre sees: material, distance, normal agreement
  uint3 i = optixGetLaunchIndex(); float px = (i.x + .5f) / P.w * 2 - 1, py = (i.y + .5f) / P.w * 2 - (float)P.h / P.w; float3 o = P.cam.o, d = norm(P.cam.f + P.cam.r * px + P.cam.u * py); float t0 = 0;
  Hit h; bool hit = trace(0, o, d, 0.f, FARR, h); float4 v = make_float4(-1, 0, 0, 1);
  if (hit) { Surf s; surface(h, o, d, P.mats[h.mat], 0, s); h.t += t0; v = make_float4(h.mat, h.t, s.back ? -1.f : 1.f, 1); } P.accum[i.y * P.w + i.x] = v;
}

extern "C" __global__ void __raygen__leak() {   // rays from random points inside the building that get out without touching anything: holes
  uint3 q = optixGetLaunchIndex(); const size_t i = (size_t)q.y * P.w + q.x; Rng r = seed(q.x, q.y, 91); const float u = rnd(r) * 3 - 1; const float3 o = u > 1 || u < 0 ? f3(copysignf(5.8f + 3.8f * rnd(r), u - .5f), -20 + 40 * rnd(r), .5f + 4.5f * rnd(r)) : f3(-3.8f + 7.6f * rnd(r), -20 + 40 * rnd(r), .5f + 14.5f * rnd(r)), d = sphDir(rnd(r), rnd(r));
  Hit h; const bool hit = trace(0, o, d, 0.f, 200.f, h) || d.z < -.02f; P.accum[i] = make_float4(o.x, o.y, o.z, hit ? 0.f : 1.f); P.albedo[i] = make_float4(d.x, d.y, d.z, 0.f);
}
