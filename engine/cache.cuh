// World-space caches: hashed irradiance cells, caustic cells, and the haze volume.
#pragma once
#include "common.cuh"
#include "hash.cuh"
#ifdef INST
// a surface's owner: two bits of side, seven of its material (scrambled), the rest its copy
#define OWN(sd, s) (((sd) & 3u) | (s).mat << 2 | ((s).inst + 1) << 9)
#define OWNC(sd, q) (((sd) & 3u) | (q).inst << 2)
#define SETOWN(q, sd) (q).inst = (sd) >> 2
#else
#define OWN(sd, s) (sd)
#define OWNC(sd, q) (sd)
#define SETOWN(q, sd)
#endif
FN void putPoint(CellP* pos, int i, const CellP& q, bool fresh, float u) { if (NPT == 1) pos[i] = q; else if (fresh) for (int k = 0; k < NPT; k++) pos[(size_t)i * NPT + k] = q; else pos[(size_t)i * NPT + min((int)(u * NPT), NPT - 1)] = q; }
FN int insert(uint64_t* K, uint cap, u64 k, bool* fresh = nullptr, int most = 24) {      // most: how many places to try
  uint h = (uint)(mix64(k) & (cap - 1));
  for (int i = 0; i < most; i++) { uint s = (h + i) & (cap - 1); u64 q = K[s]; if (q == k) return s; if (!q) { q = atomicCAS((u64*)&K[s], 0ULL, k); if (q == 0 || q == k) { if (fresh) *fresh = q == 0; return s; } } } return -1;
}
FN float3 jitterT(float3 p, float3 n, float s, Rng& r) { float3 t, b; basis(n, t, b); return p + t * ((rnd(r) - .5f) * s) + b * ((rnd(r) - .5f) * s); }

FN void count(int i) { if (P.flags & 2) atomicAdd(&P.counters[i], 1u); }   // debugging tallies
// ---- coarse cells: scalar irradiance everywhere light goes, read by secondary rays
// A cell nobody has lit yet falls back to one four times wider, so light never goes missing just because few rays have been there.
// Returns everything but the sun, which comes separately because a hit close by is better off testing the sun itself.
#ifdef INST
FN int cLev(float3 p, float u) { return min((int)(log2f(fmaxf(len(p - P.cam.o) / P.cdist, 1.f)) + u), P.cmost); }      // far away the cells are larger: a city has too much surface for one size
FN float ccellAt(float3 p) { return P.ccell * (1 << cLev(p, .5f)); }
#define CCELL(p) ccellAt(p)
// A city has more places that light visits than any table holds (2,097,152 cells, all taken, and whatever came later read as black). So a cell of normal size only moves in where a place is free within the first few
// it tries: that gets rare once the table is about two thirds full. Places that find nothing share the cell four times as wide, which may look further. Much visited places come first, so they keep their own cell.
#define NARROW P.ctry
#define CS(l) ((l) >= P.cmerge ? side & P.cown : side)      // cells this large are shared by all copies they reach over: a far tower is a thousand small copies, and one cell for each would fill any table. cown: but only by surfaces of one material
#else
#define CCELL(p) P.ccell
#define NARROW 24
#define CS(l) side
#endif
FN float3 coarseE(float3 p, float3 n, uint side, Rng& r, bool reg, float3& sun) { CKF(6)
#ifdef INST
  const int L0 = cLev(p, rnd(r)), L1 = L0 + 2; float s = P.ccell * (1 << L0);
#else
  const int L0 = 0, L1 = 1; float s = P.ccell;
#endif
  int i = find(P.ckey, P.ccap, cellKey(jitterT(p, n, s, r), n, L0, s, CS(L0))); if (i >= 0 && P.cval[i].n > 0) { count(3); sun = P.cval[i].s; return P.cval[i].e; }
  u64 k = cellKey(p, n, L0, s, CS(L0)), kw = cellKey(p, n, L1, s * 4, CS(L1)); bool fr = false; sun = f3(0.f);
  if (reg) { i = insert(P.ckey, P.ccap, k, &fr, NARROW); if (i < 0 && P.fall && NARROW < 24) { bool f2 = false; const int w = insert(P.ckey, P.ccap, kw, &f2); if (w >= 0 && (f2 || rnd(r) < .1f)) { CellP q; q.p = p + n * (lift(p, n) + 4e-5f); q.n = octEnc(n); SETOWN(q, side); putPoint(P.cpos, w, q, f2, rnd(r)); } } if (i >= 0 && (fr || rnd(r) < .1f)) { CellP q; q.p = p + n * (lift(p, n) + 4e-5f); q.n = octEnc(n); SETOWN(q, side); putPoint(P.cpos, i, q, fr, rnd(r)); if (P.fall) { bool f2 = false; int w = insert(P.ckey, P.ccap, kw, &f2); if (w >= 0) putPoint(P.cpos, w, q, f2, rnd(r)); } } } else i = find(P.ckey, P.ccap, k);
  count(0); if (i >= 0 && P.cval[i].n > 0) { sun = P.cval[i].s; return P.cval[i].e; } count(i < 0 ? 1 : 2); if (P.fall) { i = find(P.ckey, P.ccap, kw); if (i >= 0) { sun = P.cval[i].s; return P.cval[i].e; } } return f3(0.f);
}
FN float3 coarseE(float3 p, float3 n, uint side, Rng& r, bool reg = true) { float3 s, e = coarseE(p, n, side, r, reg, s); return e + s; }
// ---- guiding: one-metre regions remember from which directions light arrives, learnt while the coarse cells converge
FN u64 regKey(float3 p, float3 n, uint side) {
  side &= 1;
#ifdef INST
  const int l = cLev(p, .5f); return cellKey(p, n, 16 + l, P.gcell * (1 << l), side);
#else
  return cellKey(p, n, 31, P.gcell, side);
#endif
}
FN int gBin(float3 d, float a, float b) { float z = (1 - d.z) * .5f * GZ + a, f = atan2f(d.y, d.x) * (.5f / PI); f = (f - floorf(f)) * GP + b; int i = min(max((int)floorf(z), 0), GZ - 1), j = (int)floorf(f); j = j < 0 ? j + GP : j >= GP ? j - GP : j; return i * GP + j; }
FN int gFind(float3 p, float3 n, uint side) { if (!P.gcdf) return -1; int g = find(P.gkey, P.gcap, regKey(p, n, side)); return g >= 0 && P.gcdf[(size_t)g * GB + GB - 1] > 0 ? g : -1; }
FN void gLearn(int g, float3 d, float l, Rng& r) { if (g >= 0 && l > 0) { l = fminf(l, 500.f); atomicAdd(&P.gacc[(size_t)g * GB + gBin(d, rnd(r) - .5f, rnd(r) - .5f)], P.gexp ? l * l : l); } }
// Direction for a gather ray above n: a mix of the cosine lobe and the learnt histogram. w = cosine density / mixture density.
FN float3 gSample(int g, float3 n, float x, float y, Rng& r, float& w) {
  if (g < 0) { w = 1; return cosDir(n, x, y); } const float* c = P.gcdf + (size_t)g * GB; float a = P.galpha; float3 d;
  if (x < a) d = cosDir(n, x / a, y); else { x = (x - a) / (1 - a); int lo = 0, hi = GB - 1; while (lo < hi) { int m = (lo + hi) >> 1; if (c[m] > x) hi = m; else lo = m + 1; } float p0 = lo ? c[lo - 1] : 0.f, q = (x - p0) / fmaxf(c[lo] - p0, 1e-12f); float z = 1 - 2 * ((lo / GP) + sat(q)) / GZ, f = 2 * PI * ((lo % GP) + y) / GP, s = sqrtf(fmaxf(1 - z * z, 0.f)); d = f3(s * cosf(f), s * sinf(f), z); }
  float k = dot(d, n); if (k <= 1e-4f) { w = 0; return d; } int b = gBin(d, 0, 0); float h = c[b] - (b ? c[b - 1] : 0.f); w = (k / PI) / (a * k / PI + (1 - a) * h * (GB / (4 * PI))); return d;
}
// ---- caustic cells: columns along the dominant normal axis, so a cell's surface area is known exactly
// Kept at three sizes (h, 4h, 16h) with photon counts, so a lookup can take the finest level that has enough photons.
#define QLV 4
#ifndef QLVT
#define QLVT QLV      // profiling: fill fewer sizes
#endif
// Levels 8 and up (sizes h, 2h, 4h …) hold light whose natural blur is known: the sun is a disc, so what leaves one spot of a lens or of the water spreads on its way to the wall. Such a photon
// goes into one cell of about that width, and a lookup simply adds up all these levels. Nothing real is lost, and one photon does the work of hundreds.
FN float qSize(int lv) { return P.qcell * (1 << (lv < 8 ? 2 * lv : lv - 8)); }
FN float qSlab(int lv) { if (lv >= 8) return fminf(.125f * (1 << (lv - 8)), 1.f); return lv == 0 ? .125f : lv == 1 ? .5f : 1.f; }   // cell size / depth of a cell along its axis
// metal: bit 0 is set on metal, bit 1 outdoors. Sun that bounces off the outside of a window lights the outer stone, and must not shine on the same stone a finger further in, behind the glass.
FN u64 qKey(float3 p, int ax, int lv, int& frac, uint metal = 0) {
  p = p + P.qoff;      // the reference moves the whole grid for every set of photons, so its cells average out
  float i = 1.f / qSize(lv); float u = ax < 2 ? p.y : p.x, v = ax < 4 ? p.z : p.y, w = (ax < 2 ? p.x : ax < 4 ? p.y : p.z) * i * qSlab(lv) + .37f; float fl = floorf(w); frac = w - fl < .2f ? -1 : w - fl > .8f ? 1 : 0;
  return (1ULL << 63) | ((u64)(metal & 1) << 62) | ((u64)(metal >> 1 & P.qside) << 61) | ((u64)lv << 57) | ((u64)ax << 54) | ((u64)(((int)floorf(u * i) + 131072) & 0x3ffff) << 36) | ((u64)(((int)floorf(v * i) + 131072) & 0x3ffff) << 18) | (u64)(((int)fl + 131072) & 0x3ffff);
}
// gl: what the coat or metal reflects of this photon towards the camera. white: turns the photon's brightness into what it was before glass split its colour. All statistics
// (how many photons, how bright, from where) use that: a green photon counts for far more light than a red one, and luck with colours must not look like light and shadow.
FNN void qDeposit(float3 p, float3 n, float3 ng, float3 flux, float3 toL, float white, uint metal = 0, float3 gl = f3(0.f), int wide = 0) {
  int ax = domAxis(n), fr; float na = fabsf(ax < 2 ? ng.x : ax < 4 ? ng.y : ng.z);   // the true surface sets the area, the smooth one the axis a lookup will use
  for (int lv = wide; lv < (wide ? wide + 1 : QLVT); lv++) {
    int i = insert(P.qkey, P.qcap, qKey(p, ax, lv, fr, metal)); if (i < 0) continue; float h = qSize(lv); float3 e = flux * (na / (h * h)); float l = fabsf(lum(e)) * white; float* q = P.qval + (size_t)i * 8;
    atomicAdd(q, e.x); atomicAdd(q + 1, e.y); atomicAdd(q + 2, e.z); atomicAdd(q + 3, toL.x * l); atomicAdd(q + 4, toL.y * l); atomicAdd(q + 5, toL.z * l); atomicAdd(q + 6, l * l);
    q = (float*)&P.qgl[i]; atomicAdd(q + 3, l); if (gl.x + gl.y + gl.z > 0) { const float3 g = gl * (na / (h * h)); atomicAdd(q, g.x); atomicAdd(q + 1, g.y); atomicAdd(q + 2, g.z); }
  }
}
// Light that glass, water or mirrors focus onto rough metal: a cell's mean direction is good enough for a picture, not for a reference. There every photon keeps its direction, and a camera path
// adds up what each one near it reflects. A cell's photons are dealt into 16 lists: a crowded cell is read through one of them, chosen at random and counted 16 times.
FN uint mSlot(uint i, uint sub) { return (uint)(mix64(((u64)i << 4) | sub) & P.mmask); }
FNN void mStore(float3 p, float3 ns, float3 ng, float3 E, float3 toL, float lam) {
  int fr; const int ax = domAxis(ns), i = insert(P.qkey, P.qcap, qKey(p, ax, 0, fr, 1)); if (i < 0) return; const uint at = atomicAdd(P.mcnt, 1u); if (at >= P.mcap) return; const float h = qSize(0), na = fabsf(ax < 2 ? ng.x : ax < 4 ? ng.y : ng.z);
  MPhot& m = P.mrec[at]; m.e = E * (na / (h * h)); m.lam = lam > 0 && lam < 9 ? fmaxf(splitPlace(lam), 1e-6f) : 0.f; m.d = octEnc(toL); m.slot = i; m.next = atomicExch(&P.mhead[mSlot(i, at & 15)], at + 1);
}
struct Caus { float3 e, d; float n; float3 g; float w; };      // n: effective number of photons, w: brightness before colours were split; |d| / w says how much the light agrees on one direction
// flat: is the surface around p one plain sheet? Only there may the lookup wander into the neighbouring cells to hide the grid. Elsewhere it would step off the edge into cells without
// any surface, read "dark" and lose light (11% of the lamp's light on carved stone).
FN1 Caus qRead(float3 p, float3 ns, int ax, int lv, Rng& r, uint metal, bool& flat) {
  int fr; float h = qSize(lv), cov = 0, s2 = 0; u64 k = 0; const float3 pj = jitterT(p, ns, h, r); bool go = P.qjit == 1;
  if (P.qjit == 2) { k = qKey(p, ax, lv, fr, metal); float cv = 0; for (int j = 0; j < 2; j++) { const int i = find(P.qkey, P.qcap, k); if (i < 0 && !j) break; if (i >= 0) cv += P.qval[(size_t)i * 8 + 7]; if (!fr) break; k += (long long)fr; } if (cv > 0) flat = cv > P.qflat && cv < 1.05f; go = flat || lv >= 8; }
  k = qKey(go ? pj : p, ax, lv, fr, metal); Caus c = {f3(0.f), f3(0.f), 0, f3(0.f), 0};
  for (int j = 0; j < 2; j++) { int i = find(P.qkey, P.qcap, k); if (i < 0 && !j && lv >= 8 && go && !flat) { go = false; k = qKey(p, ax, lv, fr, metal); i = find(P.qkey, P.qcap, k); } if (i < 0 && !j) return c;      // no photon here: dark. The next cell alone would be too bright, as nobody measured how much surface this one holds
    if (i >= 0) { const float* q = P.qval + (size_t)i * 8; c.e += f3(q[0], q[1], q[2]); c.d += f3(q[3], q[4], q[5]); s2 += q[6]; cov += q[7]; const float4 g = P.qgl[i]; c.w += g.w; if (P.mirrorCam) c.g += f3(g.x, g.y, g.z); } if (!fr) break; k += (long long)fr; }
  c.n = s2 > 0 ? c.w * c.w / s2 : 0.f;      // one photon that carries all the energy counts as one
  { cov = P.qnorm / (cov > 0 ? fmaxf(cov, .06f) : 1.f); c.e *= cov; c.g *= cov; c.d *= cov; c.w *= cov; } return c;   // flux over the surface the cell really holds, not over its full cross-section
}
FN Caus causticSharp(float3 p, float3 ns, Rng& r, int finest, uint metal) {
  const int ax = domAxis(ns); bool flat = true; Caus c = qRead(p, ns, ax, QLV - 1, r, metal, flat); if (!(c.n > 0)) return c;
  // Go finer while the finer cell still holds enough photons, or when it holds clearly fewer or clearly more than the wide cell promised (each by chance about one time in fifty):
  // then the wide cell mixes surfaces that are lit differently. Trusting only one side would lose light. Colour needs far more photons than brightness, so it comes from a wider cell.
  const float u = .5f + rnd(r); float3 tint = c.e; float tw = c.w; for (int lv = QLV - 2; lv >= finest; lv--) {
    const Caus b = qRead(p, ns, ax, lv, r, metal, flat); if (b.n < P.qmin * u) { float expect = b.n > 0 ? b.n * c.w / fmaxf(b.w, 1e-20f) : c.n * (1 / 16.f); if (P.qfew) expect = fminf(expect, c.n * (1 / 16.f));      /* one weak photon alone says nothing about how many there should be: without this limit such cells came out as dark specks */
      if (!(P.qsig > 0) || (b.n + P.qsig * (sqrtf(b.n + 1) + 1) >= expect && expect + P.qsig * sqrtf(expect + 1) >= b.n)) break; }
    if (!(b.n > 0)) return b; bool own = b.n >= P.qtint * u;      // its own colour: with plenty of photons, or when it is clearly not the colour around it (a rainbow)
    if (!own && P.qchroma > 0 && b.w > 0 && tw > 0) { const float3 q = b.e / b.w - tint / tw; own = dot(q, q) * b.n > P.qchroma * u * 2; } if (own) { tint = b.e; tw = b.w; } c = b; }
  if (P.qtint > 0 && tw > 0) { const float l = lum(c.e), g = lum(c.g); c.e = tint * (c.w / tw); c.g = l > 0 ? c.e * (g / l) : f3(0.f); }
  return c;
}
// lam: the camera path's wavelength if glass has split it, else 0. Sun that enters and leaves through prisms has one wavelength all the way: then only photons of nearly the same colour count, and
// they already carry that colour (same). All others are light the path may still colour (the return value).
FNN float3 mGather(const Surf& s, const Material& m, float3 wo, float al, Rng& r, float lam, float3& same) {
  const int ax = domAxis(s.ns); int fr, slot[2], n = 0; u64 k = qKey(s.p, ax, 0, fr, 1); float cov = 0, w = 0, s2 = 0;
  for (int j = 0; j < 2; j++) { const int i = find(P.qkey, P.qcap, k); if (i < 0 && !j) { same = f3(0.f); return same; } if (i >= 0) { const float* q = P.qval + (size_t)i * 8; cov += q[7]; s2 += q[6]; w += P.qgl[i].w; slot[n++] = i; } if (!fr) break; k += (long long)fr; }
  const bool all = !(s2 > 0) || w * w < 256 * s2; const uint a = all ? 0 : min((uint)(rnd(r) * 16), 15u), b = all ? 16 : a + 1; float3 L = f3(0.f), S = L; const bool sp = lam > 0 && lam < 9; const float u0 = sp ? splitPlace(lam) : 0.f, l0 = fmaxf(u0 - .05f, 0.f), l1 = fminf(u0 + .05f, 1.f), sk = 1 / (l1 - l0);
  for (int j = 0; j < n; j++) for (uint q = a; q < b; q++) for (uint u = P.mhead[mSlot(slot[j], q)]; u;) {
    const MPhot& t = P.mrec[u - 1]; u = t.next; if (t.slot != (uint)slot[j]) continue; const float3 wi = oct(t.d); const float c = dot(s.ns, wi); if (c < .02f) continue; float3 H; const float g = ggxEval(s.nv, wo, wi, al, H) * glossSide(s.ns, s.nv, wi); if (!(g > 0)) continue; const float3 v = t.e * f82(s.col, m.edge, dot(wo, H)) * (g / c); if (sp && t.lam > 0) { if (t.lam >= l0 && t.lam <= l1) S += v * sk; } else L += v;
  }
  const float z = (all ? 1.f : 16.f) * P.qnorm / (cov > 0 ? fmaxf(cov, .06f) : 1.f); same = S * z; return L * z;
}
FN2 Caus caustic(float3 p, float3 ns, Rng& r, int finest = 0, uint metal = 0) {
#ifdef INST
  if (!P.photonsOn) return {f3(0.f), f3(0.f), 0, f3(0.f), 0};
#endif
  Caus c = causticSharp(p, ns, r, finest, metal); if (P.qspread > 0) { const int ax = domAxis(ns); for (int lv = P.qw0; lv <= P.qw1; lv++) { bool flat = true; const Caus b = qRead(p, ns, ax, lv, r, metal, flat); c.e += b.e; c.d += b.d; c.g += b.g; c.w += b.w; c.n += b.n; } } return c;
}
// From the smooth normal ns to the bump normal n: the light's mean direction gives the new angle and how much the bumps shadow each other (as for direct light); the more its directions
// differ, the more the shadowing goes towards the average over all directions.
FN float3 causticDiff(const Caus& q, float3 ns, float3 n) {
  const float c = dot(q.d, ns); if (!(c > 1e-9f)) return q.e; const float l = len(q.d), R = fminf(l / fmaxf(q.w, 1e-20f), 1.f), b = fmaxf(dot(ns, n), .2f), t = sat(.125f * (1 / (b * b) - 1));
  return q.e * (fminf(fmaxf(dot(q.d, n), 0.f) / c, 4.f) * (R * bumpShadow(ns, n, q.d / l) + (1 - R) * (1 - .257f * powf(t, .62f))));
}
FN float3 causticE(float3 p, float3 ns, float3 n, Rng& r, int finest = 0, uint side = 0) { return causticDiff(caustic(p, ns, r, finest, side << 1), ns, n); }
// E(n) from a vector is cos-like; for light from all around, a tilted normal keeps (1+cos)/2 of it, less Cycles' bump shadowing. P.ambK blends the two.
// The same for a cell measured with normal n0 and read where the surface faces ns with bump normal n (n0 and ns differ on curved surfaces).
FN float ambient3(float3 n0, float3 ns, float3 n) { float c = fmaxf(dot(n0, n), .2f), b = fmaxf(dot(ns, n), .2f), t = sat(.125f * (1 / (b * b) - 1)); return 1 + P.ambK * ((1 + c) * .5f * (1 - .257f * powf(t, .62f)) / c - 1); }
FN float tilt(float3 n0, float3 n) { float c = fmaxf(dot(n0, n), .2f); return 1 + P.ambK * ((1 + c) * .5f / c - 1); }   // without bump shadowing
FN float ambient(float3 ns, float3 n) { float c = fmaxf(dot(ns, n), .2f); float t = sat(.125f * (1 / (c * c) - 1)); return 1 + P.ambK * ((1 + c) * .5f * (1 - .257f * powf(t, .62f)) / c - 1); }
#ifdef INST
#define FLMAX 14
#else
#define FLMAX 9
#endif
// ---- fine cells: vector irradiance, sized by the pixel footprint
FN int fineLevel(float foot, float u, float& size) { const int i = min((int)(log2f(fmaxf(foot * P.cellScale / P.cellMin, 1.f)) + u), FLMAX); size = P.cellMin * (1 << i); return i; }
FN int fineLevel(float foot, Rng& r, float& size) { float l = log2f(fmaxf(foot * P.cellScale / P.cellMin, 1.f)); int i = min((int)(l + rnd(r)), FLMAX); size = P.cellMin * (1 << i); return i; }
FN void fineReg(float3 p, float3 n, float foot, uint side, Rng& r, float w = 1) { float s; int l = fineLevel(foot, r, s); bool fr = false; int i = insert(P.fkey, P.fcap, fineKey(p + P.foff, n, l, s, side | P.open << 1), &fr); if (i >= 0) { CellP q; q.p = p + n * lift(p, n); q.n = octEnc(n); SETOWN(q, side); putPoint(P.fpos, i, q, fr, NPT > 1 ? rnd(r) : 0.f); if (P.fwt) atomicAdd(&P.fwt[i], w); } }
FN int fineFind(float3 p, float3 ns, float foot, uint side, Rng& r) { CKF(10)
  float s; int l = fineLevel(foot, r, s); float3 nj = ns; if (P.fjn > 0) nj = ns + f3(rnd(r) - .5f, rnd(r) - .5f, rnd(r) - .5f) * P.fjn;      /* patches are also sorted by which way they face: blur that border too */ int i = find(P.fkey, P.fcap, fineKey(jitterT(p, ns, s * P.fjit, r) + P.foff, nj, l, s, side | P.open << 1)); if (i < 0 || !(P.fval[i].n > 0)) i = find(P.fkey, P.fcap, fineKey(p + P.foff, ns, l, s, side | P.open << 1));
  for (int j = -1; j <= 1 && (i < 0 || !(P.fval[i].n > 0)); j += 2) if (l + j >= 0) i = find(P.fkey, P.fcap, fineKey(p + P.foff, ns, l + j, P.cellMin * (1 << (l + j)), side | P.open << 1));
  count(4); if (i < 0 || !(P.fval[i].n > 0)) { count(5); return -1; } return i;
}
FN float3 cellDir(const CellV& c, float3 n) { return f3(fmaxf(dot(c.vr, n), 0.f), fmaxf(dot(c.vg, n), 0.f), fmaxf(dot(c.vb, n), 0.f)); }
// Light of a cell measured with normal n0, for a surface facing ns with bump normal n. Light from all around loses little on a tilted normal; light from one side
// follows the cosine and is shadowed by the bumps themselves. How far the vector leans away from n0 tells which of the two it is.
FN float3 cellE(const CellV& c, float3 n0, float3 ns, float3 n, float* fac = nullptr) {
  float3 V = c.vr * .2126f + c.vg * .7152f + c.vb * .0722f; const float l = len(V); if (l < 1e-12f) return f3(0.f); V = V / l; const float q = sat(dot(V, n0)), k = q * q, a = fmaxf(dot(n0, n), .2f), b = fmaxf(dot(ns, n), .2f), t = sat(.125f * (1 / (b * b) - 1));
  const float z = (1 + k * ((1 + a) * .5f / a - 1)) * (k * (1 - .257f * powf(t, .62f)) + (1 - k) * bumpShadow(ns, n, V)); if (fac) *fac = z; return cellDir(c, n) * z;
}
// ---- haze: texture holds radiance scattered towards any direction, per metre (isotropic haze)
#ifdef INST
// Haze over a whole city: eight nested boxes around the camera, each twice as wide as the one inside it, cells of the same height. What they hold: the mean light arriving from all directions.
FN int hazeLevel(float3 p) { const float q = fmaxf(fabsf(p.x - P.hzc.x), fabsf(p.y - P.hzc.y)) / (P.hzcell * P.hzn * .45f); return q <= 1 ? 0 : min((int)ceilf(log2f(q)), P.hzl - 1); }
FN float3 hazeAt(float3 p) {
  const int l = hazeLevel(p); const float c = 1 / (P.hzcell * (1 << l) * P.hzn), z = fminf(fmaxf((p.z - P.fog.lo.z) / P.hzdz, .5f), P.hznz - .5f); const float4 v = tex3D<float4>(P.hz, (p.x - P.hzc.x) * c + .5f, (p.y - P.hzc.y) * c + .5f, (l * P.hznz + z) / (P.hznz * P.hzl)); return f3(v.x, v.y, v.z);
}
// Steps share out the light the haze takes away evenly: long ways of twenty kilometres need no more of them than short ones.
FN16 float3 march(cudaTextureObject_t, float3, float3, float3 o, float3 d, float tmax, int steps, float u, float& Tr) { CKF(11)
  float a, b; Tr = 1; if (!P.hz || !fogRange(o, d, tmax, a, b)) return f3(0.f); const float sg = P.fog.sigma, A = -expm1f(-sg * (b - a)); Tr = 1 - A; if (A < 2e-4f) return f3(0.f); const int n = A < .03f ? 1 : steps; float3 s = f3(0.f);
  for (int i = 0; i < n; i++) s += hazeAt(o + d * (a - log1pf(-(i + u) / n * A) / sg)); return s * (A / n);
}
#else
FN16 float3 march(cudaTextureObject_t t, float3 lo, float3 inv, float3 o, float3 d, float tmax, int steps, float u, float& Tr) {
  float a, b; Tr = 1; if (!(P.fog.sigma > 1e-7f) || !fogRange(o, d, tmax, a, b)) return f3(0.f); float L = b - a, dt = L / steps, sg = P.fog.sigma; Tr = expf(-sg * L); float3 s = f3(0.f); float w = expf(-sg * dt), tw = expf(-sg * dt * u);
  float3 p = (o + d * (a + dt * u) - lo) * inv, q = d * dt * inv;
  for (int i = 0; i < steps; i++) { float4 v = tex3D<float4>(t, p.x, p.y, p.z); s += f3(v.x, v.y, v.z) * tw; tw *= w; p += q; } return s * dt;
}
#endif
