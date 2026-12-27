// Hash-grid keys and lookups, shared by the ray programs and the plain CUDA kernels.
#pragma once
#include <stdint.h>
#define HFN static __forceinline__ __device__
typedef unsigned long long u64;
HFN int domAxis(float3 n) { float x = fabsf(n.x), y = fabsf(n.y), z = fabsf(n.z); return x >= y && x >= z ? (n.x > 0 ? 0 : 1) : y >= z ? (n.y > 0 ? 2 : 3) : (n.z > 0 ? 4 : 5); }
HFN u64 mix64(u64 k) { k ^= k >> 33; k *= 0xff51afd7ed558ccdULL; k ^= k >> 33; k *= 0xc4ceb9fe1a85ec53ULL; k ^= k >> 33; return k; }
// Copies of a mesh never share a cell (their number travels in side, from bit 2 up): the wall between two rooms is thinner than a cell, and one room may be dark.
#ifdef INST
HFN u64 owned(unsigned side) { return side >> 2 ? mix64((u64)(side >> 2)) & ((1ULL << 50) - 1) : 0ULL; }
#else
#define owned(side) 0ULL
#endif
#ifdef INST
#define OFFR .37f      // buildings stand on round coordinates: a wall exactly on the border between two cells would flicker between them
#else
#define OFFR 0.f
#endif
HFN u64 cellKey(float3 p, float3 n, int level, float size, unsigned side) {   // side: parity of window crossings, so indoor and outdoor light never share a cell
  float i = 1.f / size; int x = (int)floorf(p.x * i + OFFR) + 131072, y = (int)floorf(p.y * i + OFFR) + 131072, z = (int)floorf(p.z * i + .37f) + 131072;
  return owned(side) ^ ((1ULL << 63) | ((u64)(side & 1) << 62) | ((u64)level << 57) | ((u64)domAxis(n) << 54) | ((u64)(x & 0x3ffff) << 36) | ((u64)(y & 0x3ffff) << 18) | (u64)(z & 0x3ffff));
}
// split (bit 1 of side; set where no church windows are found): the camera's cells also keep surfaces apart that lean different ways (nine leanings for each main direction): light measured for one slope says little about another that differs by 50 degrees.
HFN int lean(float3 n) { const int ax = domAxis(n) >> 1; const float d = fabsf(ax == 0 ? n.x : ax == 1 ? n.y : n.z) * .41f, a = ax == 0 ? n.y : n.x, b = ax == 2 ? n.y : n.z; return (a < -d ? 0 : a > d ? 2 : 1) * 3 + (b < -d ? 0 : b > d ? 2 : 1); }
HFN u64 fineKey(float3 p, float3 n, int level, float size, unsigned side) {
  if (!(side & 2)) return cellKey(p, n, level, size, side); float i = 1.f / size; int x = (int)floorf(p.x * i + OFFR) + 65536, y = (int)floorf(p.y * i + OFFR) + 65536, z = (int)floorf(p.z * i + .37f) + 32768;
  return owned(side) ^ ((1ULL << 63) | ((u64)(side & 1) << 62) | ((u64)level << 57) | ((u64)domAxis(n) << 54) | ((u64)lean(n) << 50) | ((u64)(x & 0x1ffff) << 33) | ((u64)(y & 0x1ffff) << 16) | (u64)(z & 0xffff));
}
HFN int find(const uint64_t* K, unsigned cap, u64 k) { unsigned h = (unsigned)(mix64(k) & (cap - 1)); for (int i = 0; i < 24; i++) { u64 q = K[(h + i) & (cap - 1)]; if (q == k) return (h + i) & (cap - 1); if (!q) return -1; } return -1; }
