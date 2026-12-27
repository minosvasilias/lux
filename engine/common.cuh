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
// Where do the threads spend their cycles? With -DCLK every section adds its cycles and its number of calls to a line of its own per launch index; the host sums them up after every launch (Lux::launch).
#ifdef CLK
FN void ckAdd(uint i, uint c0) { const uint3 q = optixGetLaunchIndex(), n = optixGetLaunchDimensions(); uint* a = P.ckb + ((size_t)(((size_t)q.z * n.y + q.y) * n.x + q.x) & 0xffffff) * (2 * CKN) + 2 * i; a[0] += ((uint)clock64() - c0) >> 4; a[1]++; }
#define CK0(n) const uint n = (uint)clock64();
#define CK1(i, n) ckAdd(i, n);
struct Ckf { uint i, c; __forceinline__ __device__ Ckf(uint k) : i(k), c((uint)clock64()) {} __forceinline__ __device__ ~Ckf() { ckAdd(i, c); } };
#define CKF(i) Ckf ckf(i);
#else
#define CK0(n)
#define CK1(i, n)
#define CKF(i)
#endif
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
FN Rng seed(uint a, uint b, uint c) { Rng r; r.s = hashu(a + 0x9e3779b9u * hashu(b + 0x9e3779b9u * hashu(c + 77u))); return r; }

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
#ifdef INST
  uint inst;
#endif
};
// md: 0 everything, 1 only what blocks light, 2 only what lets it through
#ifdef INST
#define TRAV(md, o, d, t0, t1, fl) optixTraverse((md) == 0 ? P.all : (md) == 1 ? P.opaque : P.clear, o, d, t0, t1, 0.f, (md) == 0 ? 3u : (md) == 1 ? 1u : 2u, fl, 0, 0, 0)
#define HITMAT(md) ((uint)P.triMat[optixHitObjectGetPrimitiveIndex()])
#define FARR P.far_
#define FARS P.far_
#define TSTOP(t, o) ((t) * (1 - 1e-6f))      // the chosen point already lies a little in front of the lamp: lightPoint()
#define TSTOP0(t, o) ((t) * (1 - 2e-6f) - 1e-4f - 1.5e-6f * (fabsf((o).x) + fabsf((o).y) + fabsf((o).z)))      // towards a point on the lamp itself
FN void hitRead(Hit& H, uint) { H.t = optixHitObjectGetRayTmax(); H.prim = optixHitObjectGetPrimitiveIndex(); H.mat = P.triMat[H.prim]; H.b = optixHitObjectGetTriangleBarycentrics(); H.inst = optixHitObjectGetInstanceId(); }
FN float3 toW(uint i, float3 p) { const Inst& m = P.inst[i]; return f3(m.r[0].x * p.x + m.r[0].y * p.y + m.r[0].z * p.z + m.r[0].w, m.r[1].x * p.x + m.r[1].y * p.y + m.r[1].z * p.z + m.r[1].w, m.r[2].x * p.x + m.r[2].y * p.y + m.r[2].z * p.z + m.r[2].w); }
FN float3 vecW(const Inst& m, float3 v) { return f3(m.r[0].x * v.x + m.r[0].y * v.y + m.r[0].z * v.z, m.r[1].x * v.x + m.r[1].y * v.y + m.r[1].z * v.z, m.r[2].x * v.x + m.r[2].y * v.y + m.r[2].z * v.z); }
struct NMat { float3 a, b, c; };      // normals turn with the cofactors of the placement, so stretched copies are lit correctly
FN NMat nMat(const Inst& m) { const float3 a = f3(m.r[0].x, m.r[1].x, m.r[2].x), b = f3(m.r[0].y, m.r[1].y, m.r[2].y), c = f3(m.r[0].z, m.r[1].z, m.r[2].z); return {cross(b, c), cross(c, a), cross(a, b)}; }
FN float3 nrmW(const NMat& q, float3 n) { return norm(q.a * n.x + q.b * n.y + q.c * n.z); }
#else
#define TRAV(md, o, d, t0, t1, fl) optixTraverse((md) == 0 ? P.all : (md) == 1 ? P.opaque : P.clear, o, d, t0, t1, 0.f, 255, fl, 0, 0, 0)
#define HITMAT(md) (optixHitObjectGetSbtGASIndex() + ((md) == 2 ? P.clearBase : 0))
#define FARR 1000.f
#define FARS 200.f
#define TSTOP(t, o) ((t) * .9995f - 4e-4f)
FN void hitRead(Hit& H, uint md) { H.t = optixHitObjectGetRayTmax(); H.prim = optixHitObjectGetPrimitiveIndex(); H.mat = HITMAT(md); H.b = optixHitObjectGetTriangleBarycentrics(); }
#endif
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

struct Surf { float3 p, ng, ns, n, nv; float3 col; float rough, r0; bool back; uint prim; float u, v, e;
#ifdef INST
  uint inst, light, mat; float rad;      // mat: its material, scrambled to seven bits; light: the number of the light it belongs to; rad: on a glowing surface, the size of the light it belongs to
#endif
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

#ifdef INST
#define LIFT0 1e-5f      // thin leaves: with .06 mm light seeps through them (measured against Cycles)
#define LIFT1 1e-7f
// How far a ray starts above a surface, and ends in front of a lamp. Numbers get coarser away from the origin, but only what is lost along the normal counts, and most of it is lost on the way into the copy's own
// frame: every axis of the copy sums up the parts of the point and of the copy's place (after Waechter and Binder, Ray Tracing Gems, 2019, chapter 6). It used to be the sum of all three coordinates, .5 mm for the
// start and up to 3 mm at the lamp, and light from lamps behind thin covers came through (glass rails 15 % too bright, whole parts 1 to 3 %).
// ext: the size of the triangle, extent(). The ray test itself is only as good as the triangle is small, and its error along the ground comes out along the normal as well: level rays from a floor of 375 m wide triangles
// hit that same floor, and wet ground 800 m away was 7 % too dark. The number is NVIDIA's bound for its ray cores (developer.nvidia.com/blog/solving-self-intersection-artifacts-in-directx-raytracing, c1).
#define LIFT2 1.7881398e-7f
FN float extent(float3 e1, float3 e2) { return 2 * fmaxf(fmaxf(fmaxf(fabsf(e1.x), fabsf(e2.x)), fmaxf(fabsf(e1.y), fabsf(e2.y))), fmaxf(fabsf(e1.z), fabsf(e2.z))); }
FN float liftI(const Inst& m, float3 p, float3 n, float ext) {
  const float3 a = f3(fabsf(p.x) + fabsf(m.r[0].w), fabsf(p.y) + fabsf(m.r[1].w), fabsf(p.z) + fabsf(m.r[2].w)); float e = 0, f = 0;
#define AXIS(c) { const float3 v = f3(m.r[0].c, m.r[1].c, m.r[2].c); const float k = fabsf(dot(v, n)); e += k * (fabsf(v.x) * a.x + fabsf(v.y) * a.y + fabsf(v.z) * a.z) / fmaxf(dot(v, v), 1e-20f); f += k; }
  AXIS(x) AXIS(y) AXIS(z)
#undef AXIS
  return LIFT0 + LIFT1 * e + LIFT2 * ext * f;
}
FN float liftL(const Inst& m, float3 p, float3 n, float3 e1, float3 e2) { return liftI(m, p, n, extent(e1, e2) / fmaxf(len(f3(m.r[0].x, m.r[1].x, m.r[2].x)), 1e-6f)); }      // in front of a lamp, whose edges are given in the world
FN float extOf(uint prim) { const uint3 q = P.idx[prim]; const float3 a = P.verts[q.x]; return extent(P.verts[q.y] - a, P.verts[q.z] - a); }
FN float lift(float3 p, float3 n) { return LIFT0 + 2 * LIFT1 * ((fabsf(p.x) + fabsf(p.y)) * sqrtf(n.x * n.x + n.y * n.y) + fabsf(p.z * n.z)); }      // the same without the copy: for copies turned about the vertical
#else
#define LIFT0 6e-5f
#define LIFT1 6e-7f
FN float lift(float3 p, float3) { return LIFT0 + LIFT1 * (fabsf(p.x) + fabsf(p.y) + fabsf(p.z)); }      // how far rays start above a surface: numbers get coarser away from the origin
#endif
FN8 void surface(const Hit& h, float3 o, float3 d, const Material& m, float cone, Surf& s, bool lite = false) { CKF(5)   // lite: leave out the normal map on matte materials, for light gathering
#ifdef VLOAD
  TriRec r; { const uint4* a = (const uint4*)(P.tris + h.prim); uint4* b = (uint4*)&r; b[0] = a[0]; b[1] = a[1]; b[2] = a[2]; b[3] = a[3]; }      // four wide reads instead of sixteen narrow ones
#else
  const TriRec& r = P.tris[h.prim];
#endif
  float u = h.b.x, v = h.b.y, w = 1 - u - v;
#ifdef INST
#ifdef VLOAD
  Inst im; { const float4* a = (const float4*)(P.inst + h.inst); im.r[0] = a[0]; im.r[1] = a[1]; im.r[2] = a[2]; }
#else
  const Inst& im = P.inst[h.inst];
#endif
  const NMat nm = nMat(im); s.inst = h.inst; s.mat = (h.mat * 0x9E3779B1u) >> 25; s.rad = m.kind == EMIT ? *(const float*)&r.t[0] * len(f3(im.r[0].x, im.r[1].x, im.r[2].x)) : 0.f; s.ng = nrmW(nm, oct(r.ng));
  // After a long way the point comes from the corners of the triangle: along the ray it is only good to a millimetre or two a kilometre away, and a start that far below the surface is in its own shadow.
  const uint3 iq = P.idx[h.prim]; const float3 q0 = P.verts[iq.x], q1 = P.verts[iq.y], q2 = P.verts[iq.z]; const float ext = extent(q1 - q0, q2 - q0);
  s.p = h.t < P.wd.farhit ? o + d * h.t : toW(h.inst, q0 * w + q1 * u + q2 * v);
#else
  s.p = o + d * h.t; s.ng = oct(r.ng);
#endif
#ifdef INST
  s.light = m.kind == EMIT ? P.il[h.inst] + r.t[1] : 0;
#endif
  s.back = dot(s.ng, d) > 0;
  s.ns = norm(oct(r.n[0]) * w + oct(r.n[1]) * u + oct(r.n[2]) * v);
#ifdef INST
  s.ns = nrmW(nm, s.ns);
#endif
  s.n = s.ns; s.col = m.color; s.rough = s.r0 = m.rough;
  if (m.kind <= PANE && m.kind != GLASS) { float3 c = f3(0.f); float q = 0; const float k[3] = {w, u, v}; for (int i = 0; i < 3; i++) { unsigned t = r.tint[i]; float a = (t & 255) / 255.f, b = (t >> 8 & 255) / 255.f, e = (t >> 16 & 255) / 255.f; c += f3(a * a, b * b, e * e) * (2.5f * k[i]); q += (t >> 24) * (2.f / 255.f) * k[i]; }   // tint and roughness factor
    s.col *= c; if (m.kind != PANE) s.rough = s.r0 = fminf(s.rough * q, 1.f); }
  if (m.tex >= 0) {
    float x = r.uv[0] * w + r.uv[2] * u + r.uv[4] * v, y = r.uv[1] * w + r.uv[3] * u + r.uv[5] * v;
    float lod = cone > 0 ? log2f(fmaxf(cone * P.texInfo[m.tex].x * m.uvs, 1.f)) : 0.f;
    float4 c = tex2DLod<float4>(P.tex[m.tex], x, y, lod); s.col *= f3(c.x, c.y, c.z); if (m.kind != PANE) s.rough *= c.w;
    s.r0 = s.rough; if (m.nrm >= 0 && !(lite && m.kind == DIEL)) { float4 q = tex2DLod<float4>(P.tex[m.nrm], x, y, lod); float3 t = oct(r.t[0] & 0xFFFEFFFFu) * w + oct(r.t[1] & 0xFFFEFFFFu) * u + oct(r.t[2] & 0xFFFEFFFFu) * v, nu = oct(r.n[0]) * w + oct(r.n[1]) * u + oct(r.n[2]) * v; float sg = (r.t[0] >> 16) & 1 ? 1.f : -1.f;
#ifdef INST
    t = vecW(im, t); nu = nrmW(nm, nu);
#endif
    float3 b = cross(nu, t) * sg; s.n = norm(t * (q.x * 2 - 1) + b * (q.y * 2 - 1) + nu * (q.z * 2 - 1)); if (q.w > 0) s.rough = sqrtf(sqrtf(fminf(sq(sq(s.rough)) + 2 * q.w * q.w * P.varK, 1.f))); }   // slopes hidden by the mip level widen the lobe
  }
  if (m.kind <= PANE) s.col = f3(fminf(s.col.x, 1.f), fminf(s.col.y, 1.f), fminf(s.col.z, 1.f));      // nothing gives back more light than it gets: tint x texture x colour went up to 1.8 (petals), and between faces that touch the light grew with every bounce
  if (s.back) { s.ng = -s.ng; s.ns = -s.ns; s.n = -s.n; }
  s.nv = validNormal(s.ng, -d, s.n); s.prim = h.prim; s.u = u; s.v = v;
#ifdef INST
  s.e = liftI(im, s.p, s.ng, ext);
#else
  s.e = lift(s.p, s.ng);
#endif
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
#ifdef INST
FN float iorOf(const Material& m, const Surf& s) { return s.back && m.kind == WATER ? 1.f / m.ior : m.ior; }      // a thin sheet or a solid surface reflects the same from both sides; only the inside of a body of water sees the inverse index
#else
FN float iorOf(const Material& m, const Surf& s) { return s.back ? 1.f / m.ior : m.ior; }
#endif
// How much a coat reflects towards w. A rough coat shows the eye facets that lean towards it, so what counts is the mean Fresnel value over those facets, and that is Fresnel at a steeper cosine, almost the same one for every
// index (fitted to the integral over the visible facets, off by .01 on average). Taken at the smooth normal itself, the value went to 1 wherever that normal stood square to the line of sight or
// looked away, as on every coarse round shape: matt moss (index 1.0001 to 1.35, roughness .95) got white rims and pale stripes; right is .07 there. Cycles' own surfaces average too (bsdf_microfacet_estimate_albedo).
// coatf=0: as it was, for comparing with exact pictures made before 25 December, 16:35. Without -DINST always as it was: the church, the pool, the table and the studio were compared that way.
FN float coatF(const Material& m, const Surf& s, float3 w) {
#ifdef INST
  const float al = s.rough * s.rough; if (P.coatf && al >= 1e-5f && m.kind != WATER) { const float c = dot(s.nv, w); return fresnel(fminf(sqrtf(c * c * expf(-2.221f * al) + .6108f * al * al / (al * al + 1.2725f * al + .1285f)), 1.f), iorOf(m, s)); }
#endif
  return fresnel(dot(s.n, w), iorOf(m, s));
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
#ifdef INST
FN void worldTri(uint inst, uint tri, float3& v0, float3& e1, float3& e2) { const uint3 q = P.idx[tri]; const Inst& m = P.inst[inst]; v0 = toW(inst, P.verts[q.x]); e1 = vecW(m, P.verts[q.y] - P.verts[q.x]); e2 = vecW(m, P.verts[q.z] - P.verts[q.x]); }
FN float3 triLe(uint tri) { const Material& m = P.mats[P.triMat[tri]]; return m.color * m.strength; }
// Copies of a house share their lamps, but not who is at home: every lamp in the world has a brightness and colour of its own (host side: moods()), three square roots in 8 bits each, 128 is 1.
FN float3 moodOf(uint light) { const uint g = P.lg[light]; const float3 q = f3((float)(g & 255), (float)(g >> 8 & 255), (float)(g >> 16 & 255)); return q * q * (1 / 16384.f); }
FN float3 glowOf(const Material& m, const Surf& s) { return m.color * m.strength * moodOf(s.light); }

// How much a group of lights could matter at x (Conty Estevez and Kulla 2018; Cycles uses the same idea). nn: the surface's direction, never fully trusted, as neighbours share the choice.
// lobe: for the highlight of a shiny surface seen from wo, how bright it can be at best towards the group: GGX at the smallest slope any half vector to the group can have.
FN float lnWorth(const LNode& q, float3 x, const float3* nn, const Lobe* lb = nullptr) {
  const float3 d = q.c - x; const float d2 = dot(d, d), l = sqrtf(d2), su = d2 > q.r * q.r ? q.r / l : 1.f, cu = sqrtf(fmaxf(1 - su * su, 0.f)); float k = 1;
  if (su < 1) { const float3 w = d / l; const float c = -dot(q.ax, w), s = sqrtf(fmaxf(1 - c * c, 0.f)), so = sqrtf(fmaxf(1 - q.cosO * q.cosO, 0.f));      // the smallest angle between an emitting direction and the way to x: angle - spread - apparent size
    if (q.cosO > -.999f && c < q.cosO) { float c1 = c * q.cosO + s * so, s1 = s * q.cosO - c * so; if (c1 < cu && s1 >= 0) { const float c2 = c1 * cu + s1 * su; k = fmaxf(c2, 0.f); if (c1 < 0 && s1 * cu - c1 * su < 0) k = 0; } }
    if (nn) { const float a = dot(*nn, w); if (a < cu) { const float b = a * cu + sqrtf(fmaxf(1 - a * a, 0.f)) * su; k *= fmaxf(b, .02f); } }
    if (lb) { const float3 h = lb->wo + w; const float hz = dot(h, lb->n), hs = sqrtf(fmaxf(dot(h, h) - hz * hz, 0.f)), dl = sqrtf(fmaxf(2 * (1 - cu), 0.f)), zz = hz + dl; if (zz <= 0) return 0; const float t = fmaxf(hs - dl, 0.f) / zz, a2 = lb->al * lb->al, g = a2 / (a2 + t * t); k *= g * g + 1e-6f; } }
  const float R2 = q.r * q.r; if (P.lavg && q.light < 0 && d2 < 16 * R2) {      // near or inside a group, its lights are not all at the middle: the mean of 1 / (r2 + s2) over a disc of the group's radius, in closed form. s2: how close the nearest of its lights usually is
    const float s2 = P.lavg * R2 / q.n, a = R2 - d2 + s2, e = sqrtf(a * a + 4 * d2 * s2), z = a < 0 ? 4 * d2 * s2 / (e - a) : a + e; return q.phi * k * logf(fmaxf(1.f, z / (2 * s2))) / R2; }
  return q.phi * k / fmaxf(d2, R2 * .25f + 1e-6f);
}
#include "live_ltree.cuh"
FN int lightPick(float3 x, Rng& r, const float3* nn, float& pr, const Lobe* lb = nullptr) { CKF(7)
  if (P.lp) return lwPick(x, r, nn, pr, lb, -1.f);
  int i = 0; pr = 1; float u = rnd(r); for (int k = 0; k < 64; k++) { const LNode& q = P.ln[i]; if (q.light >= 0) return q.light; const float a = lnWorth(P.ln[q.child], x, nn, lb), b = lnWorth(P.ln[q.child + 1], x, nn, lb); if (!(a + b > 0)) return -1; const float p = a / (a + b); if (u < p) { u /= p; pr *= p; i = q.child; } else { u = (u - p) / (1 - p); pr *= 1 - p; i = q.child + 1; } u = fminf(u, .9999999f); if ((k & 7) == 7) u = rnd(r); } return -1;
}
FN float lightProb(uint light, float3 x, const float3* nn, const Lobe* lb) { CKF(8)      // how likely lightPick would have found this light from here
  if (P.lp) return lwProb(light, x, nn, lb);
  uint i = P.lleaf[light]; float pr = 1; for (int k = 0; i && k < 64; k++) { const uint q = P.lpar[i]; const int c = P.ln[q].child; const float a = lnWorth(P.ln[c], x, nn, lb), b = lnWorth(P.ln[c + 1], x, nn, lb); if (!(a + b > 0)) return 0; pr *= ((int)i == c ? a : b) / (a + b); i = q; } return pr;
}
// The same as a density over directions, for the point of the light that a ray of length t hit under the cosine cl.
FN float lightPdf(uint light, float area, float3 x, float t, float cl, const float3* nn, const Lobe* lb) { return cl > 1e-5f ? lightProb(light, x, nn, lb) * t * t / (cl * area) : 0.f; }
FN float ggxPdf(float3 n, float3 wo, float3 h, float a) { const float co = dot(n, wo), a2 = a * a, ch = dot(n, h), q = ch * ch * (a2 - 1) + 1; return a2 / (PI * q * q) / (4 * co * (1 + ggxL(co, a2))); }      // density of ggxSample
// Which triangle of a lamp? Those that face x, by size and slant, instead of any: half of a closed lamp faces away, and a point there was a wasted try. Every triangle keeps some chance, so nothing is lost where the six directions tell it wrong.
// t < 0: choose with u (which is used up to the next even number), t >= 0: how likely is triangle t (counted within the lamp)
FN bool turned(const Inst& m) { return m.r[0].x * (m.r[1].y * m.r[2].z - m.r[1].z * m.r[2].y) - m.r[0].y * (m.r[1].x * m.r[2].z - m.r[1].z * m.r[2].x) + m.r[0].z * (m.r[1].x * m.r[2].y - m.r[1].y * m.r[2].x) < 0; }      // a mirrored copy: the corners run the other way round
FN float lampTri(const WLight& f, uint a, float3 x, float u, int& t) {
  const float even = 1.f / f.ntri; if (f.ntri <= 2 || !P.sides) { if (t < 0) t = min((uint)(u * f.ntri), f.ntri - 1); return even; }
  LBin b; { const uint4* q = (const uint4*)(P.lbin + (a + P.ibin[f.inst])); uint4* o = (uint4*)&b; o[0] = q[0]; o[1] = q[1]; o[2] = q[2]; } if (!b.share[0] || b.end[0] == f.ntri) { if (t < 0) t = min((uint)(u * f.ntri), f.ntri - 1); return even; }
  const Inst& m = P.inst[f.inst]; const float3 v = x - f.c; float3 d = f3(m.r[0].x * v.x + m.r[1].x * v.y + m.r[2].x * v.z, m.r[0].y * v.x + m.r[1].y * v.y + m.r[2].y * v.z, m.r[0].z * v.x + m.r[1].z * v.y + m.r[2].z * v.z); d *= rsqrtf(fmaxf(dot(d, d), 1e-20f)) * (1 / 127.f);
  float s = 0, w[6]; 
#pragma unroll
  for (int k = 0; k < 6; k++) s += w[k] = b.share[k] * (fmaxf(d.x * b.n[k][0] + d.y * b.n[k][1] + d.z * b.n[k][2] + b.n[k][3] * (.35f / 127.f), 0.f) + .02f);
  float g = u * s, pr = 0; uint i0 = 0, n = 1; bool done = false;
#pragma unroll
  for (int k = 0; k < 6; k++) { if (!done && w[k] > 0 && (t >= 0 ? (uint)t < b.end[k] : g < w[k] || !(k < 5 && b.end[k] < f.ntri))) { done = true; i0 = k ? b.end[k - 1] : 0u; n = b.end[k] - i0; pr = w[k]; g = fminf(g / w[k], .9999999f); } else if (!done) g -= w[k]; }
  if (!done) { if (t < 0) t = 0; return 0; } if (t < 0) t = i0 + min((uint)(g * n), n - 1); return pr / (s * n);
}
FN float hitPdf(const Hit& h, const Surf& s, float3 d, float3 x, float t, const float3* nn, const Lobe* lb) {      // the same for a light that a ray from x found by itself: how likely aiming would have been to find this point
  float3 v0, e1, e2; worldTri(h.inst, h.prim, v0, e1, e2); const WLight& f = P.wl[s.light]; int i = h.prim - f.tri0; return lightPdf(s.light, .5f * len(cross(e1, e2)) / fmaxf(lampTri(f, s.light, x, 0, i), 1e-12f), x, t, fabsf(dot(s.ng, d)), nn, lb); }
FN bool lightPoint(int a, float pr, float3 x, Rng& r, float3& wi, float& dist, float3& Lw, LRec* rec, bool any, float* pd, const float3* u3 = nullptr) { CKF(12)      // a random point of light a, which was chosen with probability pr
  const WLight& f = P.wl[a]; const float3 u = u3 ? *u3 : f3(rnd(r), rnd(r), rnd(r)); int i = -1; const float pt = lampTri(f, a, x, u.x, i); if (!(pt > 0)) return false; const uint ti = f.tri0 + i; const float in = 1 / pt;
  float3 v0, e1, e2; worldTri(f.inst, ti, v0, e1, e2); float3 g = cross(e1, e2); if (turned(P.inst[f.inst])) g = -g; const float A2 = len(g); if (A2 < 1e-14f) return false;
  const float su = sqrtf(u.y), v = u.z; const float3 at = v0 + e1 * (su * (1 - v)) + e2 * (su * v), l = at - x; const float d2 = dot(l, l); dist = sqrtf(d2); wi = l / dist; float cl = -dot(g, wi) / A2; if (rec) { rec->tri = ti; rec->inst = f.inst; rec->uv = (uint)(su * (1 - v) * 65535.f + .5f) | (uint)(su * v * 65535.f + .5f) << 16; rec->w = .5f * A2 * in / pr; } if (cl <= 0) { if (!any) return false; cl = 0; }
  if (pd) *pd = pr * d2 / (fmaxf(cl, 1e-6f) * .5f * A2 * in); Lw = triLe(ti) * moodOf(a) * (cl * .5f * A2 * in / (d2 * pr));
  const float3 n = g * ((dot(g, l) > 0 ? -1 : 1) / A2), q = l + n * liftL(P.inst[f.inst], at, n, e1, e2); dist = len(q); wi = q / dist; return true;      // the ray ends just in front of the lamp, which would block it otherwise
}
FN bool flameSample(float3 x, Rng& r, float3& wi, float& dist, float3& Lw, LRec* rec = nullptr, bool any = false, const float3* nn = nullptr, float* pd = nullptr, const Lobe* lb = nullptr) {      // pd: density of the sample over directions
  if (!P.nflames) return false; float pr; const int a = lightPick(x, r, nn, pr, lb); return a >= 0 && lightPoint(a, pr, x, r, wi, dist, Lw, rec, any, pd);
}
#else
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
#endif
FN float3 segVis(float3 o, float3 d, float t) { if (blocked(o, d, TSTOP(t, o))) return f3(0.f);   // stop short of the flame, also from a few centimetres away
   return clearT(o, d, t) * fogT(o, d, t); }

// Start of a shadow ray on a curved, low-poly surface (Cycles light/sample.h, geometry offset 0.1): lift the point towards the smooth shape.
FN float3 shadowFrom(const Surf& s, float3 L) {
  float NL = dot(s.ns, L), GL = dot(s.ng, L); float3 base = s.p + s.ng * s.e; if (NL <= 0) return base;
  float amt = NL < .1f ? sat(2 - (GL + NL) * 10.f) : sat(1 - GL * 10.f); if (amt <= 0) return base; const uint3 q = P.idx[s.prim]; const TriRec& r = P.tris[s.prim]; float3 N0 = oct(r.n[0]), N1 = oct(r.n[1]), N2 = oct(r.n[2]);
#ifdef INST
  const NMat nm = nMat(P.inst[s.inst]); N0 = nrmW(nm, N0); N1 = nrmW(nm, N1); N2 = nrmW(nm, N2); float3 V0 = toW(s.inst, P.verts[q.x]), V1 = toW(s.inst, P.verts[q.y]), V2 = toW(s.inst, P.verts[q.z]);
#else
  float3 V0 = P.verts[q.x], V1 = P.verts[q.y], V2 = P.verts[q.z];
#endif
  float u = 1 - s.u - s.v, v = s.u, w = s.v; float3 X = V0 * u + V1 * v + V2 * w, n = N0 * u + N1 * v + N2 * w; float a = dot(N2 - N0, V0 - V2), b = dot(N2 - N1, V1 - V2), c = dot(N1 - N0, V1 - V0), h = a * u * (u - 1) + (a + b + c) * u * v + b * v * (v - 1);
  if (dot(n, s.ng) > 0) { float h0 = fmaxf(fmaxf(dot(V1 - V0, N0), dot(V2 - V0, N0)), 0.f), h1 = fmaxf(fmaxf(dot(V0 - V1, N1), dot(V2 - V1, N1)), 0.f), h2 = fmaxf(fmaxf(dot(V0 - V2, N2), dot(V1 - V2, N2)), 0.f); h0 = fmaxf(dot(V0 - X, N0) + h0, 0.f); h1 = fmaxf(dot(V1 - X, N1) + h1, 0.f); h2 = fmaxf(dot(V2 - X, N2) + h2, 0.f); h = fmaxf(fminf(fminf(h0, h1), h2), h * .5f); }
  else { float h0 = fmaxf(fmaxf(dot(V0 - V1, N0), dot(V0 - V2, N0)), 0.f), h1 = fmaxf(fmaxf(dot(V1 - V0, N1), dot(V1 - V2, N1)), 0.f), h2 = fmaxf(fmaxf(dot(V2 - V0, N2), dot(V2 - V1, N2)), 0.f); h0 = fmaxf(dot(X - V0, N0) + h0, 0.f); h1 = fmaxf(dot(X - V1, N1) + h1, 0.f); h2 = fmaxf(dot(X - V2, N2) + h2, 0.f); h = fminf(-fminf(fminf(h0, h1), h2), h * .5f); }
  return base + n * (h * amt);
}
// The same towards a lamp: the ray has to go from the lifted start to the chosen point of the lamp. Keeping the old direction and length would miss it, or end inside the lamp, once the lift is not small any more.
FN float3 lampFrom(const Surf& s, float3 L, float& t, float3& d) { const float3 o = shadowFrom(s, L), v = s.p + L * t - o; const float l = len(v); d = v / l; t = l; return o; }
FN float3 lampVis(const Surf& s, float3 L, float t, bool through = false) { float3 d; float3 o; if (through) { o = off(s, L); const float3 v = s.p + L * t - o; t = len(v); d = v / t; } else o = lampFrom(s, L, t, d); return segVis(o, d, t); }
