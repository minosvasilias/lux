// Vector maths, RNG, hits, materials: everything the ray programs share.
#pragma once
#include "shared.h"
extern "C" { __constant__ Params P; }
#define FN static __forceinline__ __device__
#define FNN static __noinline__ __device__
// Which functions stay separate instead of being copied into every caller: changes speed by up to 15%
#ifndef NI
#define NI 32
#endif
#if NI & 1
#define FN1 FNN
#else
#define FN1 FN
#endif
#if NI & 2
#define FN2 FNN
#else
#define FN2 FN
#endif
#if NI & 4
#define FN4 FNN
#else
#define FN4 FN
#endif
#if NI & 8
#define FN8 FNN
#else
#define FN8 FN
#endif
#if NI & 16
#define FN16 FNN
#else
#define FN16 FN
#endif
#if NI & 32
#define FN32 FNN
#else
#define FN32 FN
#endif
#define PI 3.14159265358979f
typedef unsigned int uint;
FN float3 f3(float a, float b, float c) { return make_float3(a, b, c); }
FN float3 f3(float a) { return make_float3(a, a, a); }
FN float3 operator+(float3 a, float3 b) { return f3(a.x + b.x, a.y + b.y, a.z + b.z); }
FN float3 operator-(float3 a, float3 b) { return f3(a.x - b.x, a.y - b.y, a.z - b.z); }
FN float3 operator-(float3 a) { return f3(-a.x, -a.y, -a.z); }
FN float3 operator*(float3 a, float3 b) { return f3(a.x * b.x, a.y * b.y, a.z * b.z); }
FN float3 operator*(float3 a, float b) { return f3(a.x * b, a.y * b, a.z * b); }
FN float3 operator*(float b, float3 a) { return a * b; }
FN float3 operator/(float3 a, float b) { return a * (1.f / b); }
FN void operator+=(float3& a, float3 b) { a = a + b; }
FN void operator*=(float3& a, float3 b) { a = a * b; }
FN void operator*=(float3& a, float b) { a = a * b; }
FN float dot(float3 a, float3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
FN float3 cross(float3 a, float3 b) { return f3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x); }
FN float3 norm(float3 a) { return a * (1.f / sqrtf(fmaxf(dot(a, a), 1e-30f))); }
FN float len(float3 a) { return sqrtf(dot(a, a)); }
FN float maxc(float3 a) { return fmaxf(a.x, fmaxf(a.y, a.z)); }
FN float lum(float3 a) { return .2126f * a.x + .7152f * a.y + .0722f * a.z; }
FN float sat(float x) { return fminf(fmaxf(x, 0.f), 1.f); }
FN float sq(float x) { return x * x; }
FN float3 expv(float3 a) { return f3(expf(a.x), expf(a.y), expf(a.z)); }
FN float3 lerp3(float3 a, float3 b, float t) { return a + (b - a) * t; }

struct Rng { uint s; };
FN uint hashu(uint x) { x ^= x >> 16; x *= 0x7feb352dU; x ^= x >> 15; x *= 0x846ca68bU; x ^= x >> 16; return x; }
FN float rnd(Rng& r) { uint o = r.s; r.s = o * 747796405u + 2891336453u; uint w = ((o >> ((o >> 28u) + 4u)) ^ o) * 277803737u; w = (w >> 22u) ^ w; return (w >> 8) * (1.f / 16777216.f); }
FN Rng seed(uint a, uint b, uint c) { Rng r; r.s = hashu(a + 0x9e3779b9u * hashu(b + 0x9e3779b9u * hashu(c + 77u + P.salt))); return r; }      // salt: another seed= gives another picture in every respect, not only for the camera's samples

FN float3 oct(uint v) {
  float x = (v & 0xffff) * (2.f / 65535.f) - 1.f, y = (v >> 16) * (2.f / 65535.f) - 1.f, z = 1.f - fabsf(x) - fabsf(y), t = fmaxf(-z, 0.f);
  x += x >= 0 ? -t : t; y += y >= 0 ? -t : t; return norm(f3(x, y, z));
}
FN uint octEnc(float3 n) {
  float s = 1.f / (fabsf(n.x) + fabsf(n.y) + fabsf(n.z)); float x = n.x * s, y = n.y * s;
  if (n.z < 0) { float a = (1 - fabsf(y)) * (x >= 0 ? 1.f : -1.f), b = (1 - fabsf(x)) * (y >= 0 ? 1.f : -1.f); x = a; y = b; }
  return (uint)(sat(x * .5f + .5f) * 65535.f + .5f) | ((uint)(sat(y * .5f + .5f) * 65535.f + .5f) << 16);
}
FN float3 rgbe(uint v) { float s = ldexpf(1.f, (int)(v >> 27) - 24); return f3((v & 511) * s, ((v >> 9) & 511) * s, ((v >> 18) & 511) * s); }
FN uint rgbeEnc(float3 c) { const float m = fmaxf(maxc(c), 0.f); if (!(m > 1e-7f)) return 0; int e; frexpf(m, &e); e = min(max(e, -15), 16); const float s = ldexpf(1.f, 9 - e); auto q = [&](float x) { return min((uint)(fmaxf(x, 0.f) * s + .5f), 511u); }; return q(c.x) | q(c.y) << 9 | q(c.z) << 18 | (uint)(e + 15) << 27; }
FN void basis(float3 n, float3& t, float3& b) { float s = copysignf(1.f, n.z), a = -1.f / (s + n.z), c = n.x * n.y * a; t = f3(1.f + s * n.x * n.x * a, s * c, -s * n.x); b = f3(c, s + n.y * n.y * a, -n.y); }
FN float3 cosDir(float3 n, float u, float v) { float r = sqrtf(u), a = 2 * PI * v; float3 t, b; basis(n, t, b); return norm(t * (r * cosf(a)) + b * (r * sinf(a)) + n * sqrtf(fmaxf(1 - u, 0.f))); }
FN float3 sphDir(float u, float v) { float z = 1 - 2 * u, r = sqrtf(fmaxf(1 - z * z, 0.f)), a = 2 * PI * v; return f3(r * cosf(a), r * sinf(a), z); }

FN float ggxL(float c, float a2) { float c2 = c * c; return .5f * (sqrtf(1 + a2 * fmaxf(1 - c2, 0.f) / fmaxf(c2, 1e-12f)) - 1); }
struct Hit { float t; uint prim, mat; float2 b;
};
// md: 0 everything, 1 only what blocks light, 2 only what lets it through
#define TRAV(md, o, d, t0, t1, fl) optixTraverse((md) == 0 ? P.all : (md) == 1 ? P.opaque : P.clear, o, d, t0, t1, 0.f, 255, fl, 0, 0, 0)
#define HITMAT(md) (optixHitObjectGetSbtGASIndex() + ((md) == 2 ? P.clearBase : 0))
#define FARR 1000.f
#define FARS 200.f
#define TSTOP(t, o) ((t) * .9995f - 4e-4f)
FN void hitRead(Hit& H, uint md) { H.t = optixHitObjectGetRayTmax(); H.prim = optixHitObjectGetPrimitiveIndex(); H.mat = HITMAT(md); H.b = optixHitObjectGetTriangleBarycentrics(); }
#ifndef SER
#define SER 2
#endif
FN bool trace(int md, float3 o, float3 d, float tmin, float tmax, Hit& H, bool sort = false) {
  TRAV(md, o, d, tmin, tmax, OPTIX_RAY_FLAG_DISABLE_ANYHIT);
#if SER
  if (sort) { uint k = 7; if (optixHitObjectIsHit()) k = P.mats[HITMAT(md)].kind; optixReorder(k, 3); }   // group threads that will shade the same kind of surface
#endif
  if (!optixHitObjectIsHit()) { H.t = tmax; return false; }
  hitRead(H, md); return true;
}
FN bool blocked(float3 o, float3 d, float tmax) {
  TRAV(1, o, d, 1e-5f, tmax, OPTIX_RAY_FLAG_DISABLE_ANYHIT | OPTIX_RAY_FLAG_TERMINATE_ON_FIRST_HIT);
  return optixHitObjectIsHit();
}

struct Surf { float3 p, ng, ns, n, nv; float3 col; float rough, r0; bool back; uint prim; float u, v, e;      // e: how far rays start above it
};   // nv: normal for mirror-like lobes
FN float fresnel(float c, float eta) {   // dielectric, eta = n_t / n_i
  c = fabsf(c); float g = eta * eta - 1 + c * c; if (g <= 0) return 1.f; g = sqrtf(g); float A = (g - c) / (g + c), B = (c * (g + c) - 1) / (c * (g - c) + 1); return .5f * A * A * (1 + B * B);
}
// Same shading-normal rules as Cycles 5.3 (kernel/closure/bsdf.h, bsdf_util.h), so both renderers mean the same thing by "bumpy".
FN float bumpShadow(float3 ns, float3 n, float3 i) {
  float a = dot(ns, i), b = dot(ns, n), c = dot(n, i); if (a * b * c < 0) return 0; a = fabsf(a); b = fabsf(b); if (b >= 1 || a >= 1) return 1; if (a < 1e-6f) return 0; float t = sat(.125f * (1 / (b * b) - 1)); return 2 / (1 + sqrtf(1 + t * (1 / (a * a) - 1)));
}
FN float glossSide(float3 ns, float3 n, float3 i) { return dot(ns, i) * dot(ns, n) * dot(n, i) < 0 ? 0.f : 1.f; }
FN float3 validNormal(float3 ng, float3 I, float3 n) {   // lift the normal so a mirror ray leaves the surface
  float3 R = n * (2 * dot(n, I)) - I; float Iz = dot(I, ng), th = fminf(.9f * Iz, .01f); if (dot(ng, R) >= th) return n; float3 x = n - ng * dot(n, ng); float l = len(x); if (l < 1e-9f) return n; x = x / l;
  float Ix = dot(I, x), a = Ix * Ix + Iz * Iz, b = 2 * (a + Iz * th), c = (th + Iz) * (th + Iz), q = sqrtf(fmaxf(b * b - 4 * a * c, 0.f)), z2 = Ix < 0 ? .25f * (b + q) / a : .25f * (b - q) / a; return x * sqrtf(fmaxf(1 - z2, 0.f)) + ng * sqrtf(fmaxf(z2, 0.f));
}

#define LIFT0 6e-5f
#define LIFT1 6e-7f
FN float lift(float3 p, float3) { return LIFT0 + LIFT1 * (fabsf(p.x) + fabsf(p.y) + fabsf(p.z)); }      // how far rays start above a surface: numbers get coarser away from the origin

FN8 void surface(const Hit& h, float3 o, float3 d, const Material& m, float cone, Surf& s, bool lite = false) {   // lite: leave out the normal map on matte materials, for light gathering
  const TriRec& r = P.tris[h.prim]; float u = h.b.x, v = h.b.y, w = 1 - u - v;
  s.p = o + d * h.t; s.ng = oct(r.ng);
  s.back = dot(s.ng, d) > 0;
  s.ns = norm(oct(r.n[0]) * w + oct(r.n[1]) * u + oct(r.n[2]) * v);
  s.n = s.ns; s.col = m.color; s.rough = s.r0 = m.rough;
  if (m.kind <= PANE && m.kind != GLASS) { float3 c = f3(0.f); float q = 0; const float k[3] = {w, u, v}; for (int i = 0; i < 3; i++) { unsigned t = r.tint[i]; float a = (t & 255) / 255.f, b = (t >> 8 & 255) / 255.f, e = (t >> 16 & 255) / 255.f; c += f3(a * a, b * b, e * e) * (2.5f * k[i]); q += (t >> 24) * (2.f / 255.f) * k[i]; }   // tint and roughness factor
    s.col *= c; if (m.kind != PANE) s.rough = s.r0 = fminf(s.rough * q, 1.f); }
  if (m.tex >= 0) {
    float x = r.uv[0] * w + r.uv[2] * u + r.uv[4] * v, y = r.uv[1] * w + r.uv[3] * u + r.uv[5] * v;
    float lod = cone > 0 ? log2f(fmaxf(cone * P.texInfo[m.tex].x * m.uvs, 1.f)) : 0.f;
    float4 c = tex2DLod<float4>(P.tex[m.tex], x, y, lod); s.col *= f3(c.x, c.y, c.z); if (m.kind != PANE) s.rough *= c.w;
    s.r0 = s.rough; if (m.nrm >= 0 && !(lite && m.kind == DIEL)) { float4 q = tex2DLod<float4>(P.tex[m.nrm], x, y, lod); float3 t = oct(r.t[0] & 0xFFFEFFFFu) * w + oct(r.t[1] & 0xFFFEFFFFu) * u + oct(r.t[2] & 0xFFFEFFFFu) * v, nu = oct(r.n[0]) * w + oct(r.n[1]) * u + oct(r.n[2]) * v; float sg = (r.t[0] >> 16) & 1 ? 1.f : -1.f;
    float3 b = cross(nu, t) * sg; s.n = norm(t * (q.x * 2 - 1) + b * (q.y * 2 - 1) + nu * (q.z * 2 - 1)); if (q.w > 0) s.rough = sqrtf(sqrtf(fminf(sq(sq(s.rough)) + 2 * q.w * q.w * P.varK, 1.f))); }   // slopes hidden by the mip level widen the lobe
  }
  if (m.kind <= PANE) s.col = f3(fminf(s.col.x, 1.f), fminf(s.col.y, 1.f), fminf(s.col.z, 1.f));      // nothing gives back more light than it gets: tint x texture x colour went up to 1.8 (petals), and between faces that touch the light grew with every bounce
  if (s.back) { s.ng = -s.ng; s.ns = -s.ns; s.n = -s.n; }
  s.nv = validNormal(s.ng, -d, s.n); s.prim = h.prim; s.u = u; s.v = v;
  s.e = lift(s.p, s.ng);
}
FN float3 off(const Surf& s, float3 d) { return s.p + s.ng * (dot(d, s.ng) >= 0 ? s.e : -s.e); }
// At a glass surface a ray starts on its own line, not beside it. Lifted along the normal (half a millimetre, 1.3 km from the origin), whatever glows inside a rod 5 cm thick was magnified .5 to 1.2 % too much:
// against the closed form and Cycles, which agree. The piece of the way that is skipped is tinted like the rest.
FN float3 offGlass(const Surf& s, float3 d, float3 sig, float3& T) { const float c = fabsf(dot(d, s.ng)); if (c < .1f) return off(s, d); const float e = s.e / c; T *= expv(sig * -e); return s.p + d * e; }

// ---- GGX (alpha = roughness^2), height-correlated Smith, visible-normal sampling
FN float ggxEval(float3 n, float3 wo, float3 wi, float a, float3& h) {   // D*G2/(4 cos_o), i.e. f*cos_i without Fresnel
  float co = dot(n, wo), ci = dot(n, wi); if (co <= 0 || ci <= 0) return 0; h = norm(wo + wi); float a2 = a * a, ch = dot(n, h), q = ch * ch * (a2 - 1) + 1, D = a2 / (PI * q * q); return D / (4 * co * (1 + ggxL(co, a2) + ggxL(ci, a2)));
}
FN bool ggxSample(float3 n, float3 wo, float a, float u, float v, float3& wi, float& w, float3& h) {
  float co = dot(n, wo); if (co <= 0) return false; float3 t, b; basis(n, t, b); float3 V = f3(dot(wo, t), dot(wo, b), co);
  float3 Vh = norm(f3(a * V.x, a * V.y, V.z)); float phi = 2 * PI * u, z = (1 - v) * (1 + Vh.z) - Vh.z, st = sqrtf(sat(1 - z * z)); float3 c = f3(st * cosf(phi), st * sinf(phi), z) + Vh;   // spherical-cap sampling
  float3 H = norm(f3(a * c.x, a * c.y, fmaxf(c.z, 1e-6f))); h = t * H.x + b * H.y + n * H.z; wi = h * (2 * dot(wo, h)) - wo; float ci = dot(n, wi); if (ci <= 0) return false;
  float a2 = a * a, Lo = ggxL(co, a2), Li = ggxL(ci, a2); w = (1 + Lo) / (1 + Lo + Li); return true;
}
FN float3 f82(float3 F0, float3 tint, float c) {
  c = sat(c); float s = 1 - c, s5 = s * s * s * s * s, s6 = s5 * s; const float f = 6.f / 7.f, f5 = f * f * f * f * f; float3 r;
  auto one = [&](float b, float t) { float B = (b + (1 - b) * f5) * (7.f / (f5 * f)) * (1 - t); return sat(b + (1 - b) * s5 - B * c * s6); };
  r.x = one(F0.x, tint.x); r.y = one(F0.y, tint.y); r.z = one(F0.z, tint.z); return r;
}
// ---- one wavelength per path, chosen where it first meets dispersive glass (as Cycles does). lam < 0: still white, and -lam is the random number to use; lam > 9: never split
FN float splitLight(float& lam, float3& T) {      // 1/lambda^2 - 1/lambda_d^2, in 1/um^2
  if (lam > 9) return 0; if (lam <= 0) {
    const float a = 21.71348444564851f, x0 = .5554867905834258f, y0 = .021659159132699574f, N = .9707633294863183f, q = N * -lam + y0; lam = fminf(fmaxf(x0 - logf(1 / q - 1) / a, .38f), .77999f);
    const float f = (lam - .38f) / .005f; const int i = (int)f; T *= lerp3(P.spec[i], P.spec[i + 1], f - i) * (N / (a * q * (1 - q) * .4f)); }
  return 1 / (lam * lam) - 2.896284f;
}
FN float splitPlace(float lam) { return sat((1 / (1 + expf(-21.71348444564851f * (lam - .5554867905834258f))) - .021659159132699574f) / .9707633294863183f); }      // where in 0…1, evenly drawn, a wavelength came from
FN float splitLum(float lam) {      // how bright the colour weight of a wavelength is: dividing by it gives back what the path was worth while still white
  const float a = 21.71348444564851f, N = .9707633294863183f, q = 1 / (1 + expf(-a * (lam - .5554867905834258f))), f = (lam - .38f) / .005f; const int i = (int)f; return fmaxf(lum(lerp3(P.spec[i], P.spec[i + 1], f - i)) * (N / (a * q * (1 - q) * .4f)), .02f);
}
// ---- sky, fog, see-through shadows
FN float3 sky(float3 d) {
  const Env& e = P.env; float g = 1 + e.glowK * powf(fmaxf(dot(d, e.glow), 0.f), e.glowP); return (d.z > 0 ? lerp3(e.horizon, e.zenith, sqrtf(d.z)) : e.ground) * g;
}
FN bool fogRange(float3 o, float3 d, float tmax, float& a, float& b) {
  float3 i = f3(1.f / (fabsf(d.x) > 1e-9f ? d.x : 1e-9f), 1.f / (fabsf(d.y) > 1e-9f ? d.y : 1e-9f), 1.f / (fabsf(d.z) > 1e-9f ? d.z : 1e-9f)), p = (P.fog.lo - o) * i, q = (P.fog.hi - o) * i;
  a = fmaxf(fmaxf(fminf(p.x, q.x), fminf(p.y, q.y)), fmaxf(fminf(p.z, q.z), 0.f)); b = fminf(fminf(fmaxf(p.x, q.x), fmaxf(p.y, q.y)), fminf(fmaxf(p.z, q.z), tmax)); return b > a;
}
FN float fogT(float3 o, float3 d, float t) { float a, b; return fogRange(o, d, t, a, b) ? expf(-P.fog.sigma * (b - a)) : 1.f; }
FN float iorOf(const Material& m, const Surf& s) { return s.back ? 1.f / m.ior : m.ior; }
// How much a coat reflects towards w. A rough coat shows the eye facets that lean towards it, so what counts is the mean Fresnel value over those facets, and that is Fresnel at a steeper cosine, almost the same one for every
// index (fitted to the integral over the visible facets, off by .01 on average). Taken at the smooth normal itself, the value went to 1 wherever that normal stood square to the line of sight or
// looked away, as on every coarse round shape: matt moss (index 1.0001 to 1.35, roughness .95) got white rims and pale stripes; right is .07 there. Cycles' own surfaces average too (bsdf_microfacet_estimate_albedo).
FN float coatF(const Material& m, const Surf& s, float3 w) {
  const float al = s.rough * s.rough; if (al < 1e-5f || m.kind == WATER) return fresnel(dot(s.n, w), iorOf(m, s));
  const float c = dot(s.nv, w); return fresnel(fminf(sqrtf(c * c * expf(-2.221f * al) + .6108f * al * al / (al * al + 1.2725f * al + .1285f)), 1.f), iorOf(m, s));
}
FN float3 clearT(float3 o, float3 d, float tmax) {   // tint of panes, cups and water along a shadow ray
  float3 T = f3(1.f); float t0 = 1e-5f;
  for (int i = 0; i < 40; i++) {
    Hit h; if (!trace(2, o, d, t0, tmax, h)) return T;
    const Material& m = P.mats[h.mat]; Surf s; surface(h, o, d, m, 0, s); float F = coatF(m, s, d);
    T *= s.col * ((1 - F) * (m.kind == PANE ? m.thru : 1.f)); if (maxc(T) < 1e-5f) return f3(0.f); t0 = h.t + 1e-4f + 1e-6f * h.t;
  }
  return f3(0.f);
}
FN float3 sunSample(float u, float v) { float3 t, b, z = -P.env.sunDir; basis(z, t, b); float r = P.env.sunTan * sqrtf(u), a = 2 * PI * v; return norm(z + t * (r * cosf(a)) + b * (r * sinf(a))); }
FN float3 sunVis(float3 o, float3 d) { if (blocked(o, d, FARS)) return f3(0.f); return clearT(o, d, FARS) * fogT(o, d, FARS); }
FN bool finite3(float3 a) { const float s = a.x + a.y + a.z; return s == s && fabsf(s) < 1e30f; }
FN float3 sunRad() { return P.env.sunIrr / (PI * P.env.sunTan * P.env.sunTan); }

// ---- candle flames: pick one from the CDF of the light-grid cell, then a point on it
struct Lobe { float3 wo, n; float al, q; };
FN float3 glowOf(const Material& m, const Surf&) { return m.color * m.strength; }
FN bool flameSample(float3 x, Rng& r, float3& wi, float& dist, float3& Lw, LRec* rec = nullptr, bool any = false, const float3* nn = nullptr) {      // rec: remember the point; any: also when it shines the other way
  if (!P.nflames) return false;
  int ix = (int)((x.x - P.lgLo.x) / P.lgCell), iy = (int)((x.y - P.lgLo.y) / P.lgCell), iz = (int)((x.z - P.lgLo.z) / P.lgCell);
  ix = min(max(ix, 0), P.lgDim.x - 1); iy = min(max(iy, 0), P.lgDim.y - 1); iz = min(max(iz, 0), P.lgDim.z - 1);
  const float* c = P.lgCdf + (size_t)((iz * P.lgDim.y + iy) * P.lgDim.x + ix) * P.nflames; float u = rnd(r); int a = 0, b = P.nflames - 1;
  while (a < b) { int m = (a + b) >> 1; if (c[m] > u) b = m; else a = m + 1; }
  float pr = c[a] - (a ? c[a - 1] : 0.f); if (pr <= 0) return false; const Flame& f = P.flames[a]; int ti = f.tri0 + min((int)(rnd(r) * f.ntri), f.ntri - 1);
  uint3 q = P.idx[ti]; float3 v0 = P.verts[q.x], e1 = P.verts[q.y] - v0, e2 = P.verts[q.z] - v0, g = cross(e1, e2); float A2 = len(g); if (A2 < 1e-14f) return false;
  float su = sqrtf(rnd(r)), v = rnd(r); float3 p = v0 + e1 * (su * (1 - v)) + e2 * (su * v), l = p - x; float d2 = dot(l, l); dist = sqrtf(d2); wi = l / dist; float cl = -dot(g, wi) / A2; if (rec) { rec->tri = ti; rec->uv = (uint)(su * (1 - v) * 65535.f + .5f) | (uint)(su * v * 65535.f + .5f) << 16; rec->w = .5f * A2 * f.ntri / pr; } if (cl <= 0) { if (!any) return false; cl = 0; }
  Lw = f.Le * (cl * .5f * A2 * f.ntri / (d2 * pr)); return true;
}
FN float3 segVis(float3 o, float3 d, float t) { if (blocked(o, d, TSTOP(t, o))) return f3(0.f);   // stop short of the flame, also from a few centimetres away
   return clearT(o, d, t) * fogT(o, d, t); }

// Start of a shadow ray on a curved, low-poly surface (Cycles light/sample.h, geometry offset 0.1): lift the point towards the smooth shape.
FN float3 shadowFrom(const Surf& s, float3 L) {
  float NL = dot(s.ns, L), GL = dot(s.ng, L); float3 base = s.p + s.ng * s.e; if (NL <= 0) return base;
  float amt = NL < .1f ? sat(2 - (GL + NL) * 10.f) : sat(1 - GL * 10.f); if (amt <= 0) return base; const uint3 q = P.idx[s.prim]; const TriRec& r = P.tris[s.prim]; float3 N0 = oct(r.n[0]), N1 = oct(r.n[1]), N2 = oct(r.n[2]);
  float3 V0 = P.verts[q.x], V1 = P.verts[q.y], V2 = P.verts[q.z];
  float u = 1 - s.u - s.v, v = s.u, w = s.v; float3 X = V0 * u + V1 * v + V2 * w, n = N0 * u + N1 * v + N2 * w; float a = dot(N2 - N0, V0 - V2), b = dot(N2 - N1, V1 - V2), c = dot(N1 - N0, V1 - V0), h = a * u * (u - 1) + (a + b + c) * u * v + b * v * (v - 1);
  if (dot(n, s.ng) > 0) { float h0 = fmaxf(fmaxf(dot(V1 - V0, N0), dot(V2 - V0, N0)), 0.f), h1 = fmaxf(fmaxf(dot(V0 - V1, N1), dot(V2 - V1, N1)), 0.f), h2 = fmaxf(fmaxf(dot(V0 - V2, N2), dot(V1 - V2, N2)), 0.f); h0 = fmaxf(dot(V0 - X, N0) + h0, 0.f); h1 = fmaxf(dot(V1 - X, N1) + h1, 0.f); h2 = fmaxf(dot(V2 - X, N2) + h2, 0.f); h = fmaxf(fminf(fminf(h0, h1), h2), h * .5f); }
  else { float h0 = fmaxf(fmaxf(dot(V0 - V1, N0), dot(V0 - V2, N0)), 0.f), h1 = fmaxf(fmaxf(dot(V1 - V0, N1), dot(V1 - V2, N1)), 0.f), h2 = fmaxf(fmaxf(dot(V2 - V0, N2), dot(V2 - V1, N2)), 0.f); h0 = fmaxf(dot(X - V0, N0) + h0, 0.f); h1 = fmaxf(dot(X - V1, N1) + h1, 0.f); h2 = fmaxf(dot(X - V2, N2) + h2, 0.f); h = fminf(-fminf(fminf(h0, h1), h2), h * .5f); }
  return base + n * (h * amt);
}
// The same towards a lamp: the ray has to go from the lifted start to the chosen point of the lamp. Keeping the old direction and length would miss it, or end inside the lamp, once the lift is not small any more.
FN float3 lampFrom(const Surf& s, float3 L, float& t, float3& d) { const float3 o = shadowFrom(s, L), v = s.p + L * t - o; const float l = len(v); d = v / l; t = l; return o; }
FN float3 lampVis(const Surf& s, float3 L, float t, bool through = false) { float3 d; float3 o; if (through) { o = off(s, L); const float3 v = s.p + L * t - o; t = len(v); d = v / t; } else o = lampFrom(s, L, t, d); return segVis(o, d, t); }
