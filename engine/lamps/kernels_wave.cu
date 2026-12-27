// Plain CUDA kernels of the queues between the ray programs (scenes made of copies).
#include "shared.h"
#include <map>
#include <vector>
#include <thrust/sort.h>
#include <thrust/system/cuda/execution_policy.h>
#include <cstdio>
#define DEV __device__ __forceinline__
static DEV uint64_t part3(uint64_t x) { x &= 0x1fffff; x = (x | x << 32) & 0x1f00000000ffffull; x = (x | x << 16) & 0x1f0000ff0000ffull; x = (x | x << 8) & 0x100f00f00f00f00full; x = (x | x << 4) & 0x10c30c30c30c30c3ull; return (x | x << 2) & 0x1249249249249249ull; }
__global__ void kPlaceKey(const uint32_t* list, uint32_t n, const CellP* pos, float inv, uint64_t* key) { const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= n) return; const CellP q = pos[(size_t)list[i] * NPT]; auto g = [&](float v) { return (uint64_t)min(max((int)floorf(v * inv) + 1048576, 0), 2097151); }; key[i] = part3(g(q.p.x)) | part3(g(q.p.y)) << 1 | part3(g(q.p.z)) << 2; }
// Working memory that stays between calls: asking the driver for it costs more than the sorting.
struct Keep { using value_type = char; std::map<size_t, std::vector<char*>> free_; std::map<char*, size_t> size; char* allocate(std::ptrdiff_t n) { size_t m = 1 << 20; while (m < (size_t)n) m *= 2; auto& f = free_[m]; char* p; if (f.empty()) { const cudaError_t e = cudaMalloc((void**)&p, m); if (e) { fprintf(stderr, "no room for sorting (%zu MB): %s\n", m >> 20, cudaGetErrorString(e)); exit(1); } size[p] = m; } else { p = f.back(); f.pop_back(); } return p; } void deallocate(char* p, size_t) { free_[size[p]].push_back(p); } };
static Keep keep;
// Puts a list of cells in the order of a Z curve through space: neighbours in the list look at the same things.
void sortCells(uint32_t* list, uint32_t n, const CellP* pos, float cell) {
  const cudaError_t bad = cudaDeviceSynchronize(); if (bad) { fprintf(stderr, "a ray program failed before the cells were sorted: %s\n", cudaGetErrorString(bad)); exit(1); }
  uint64_t* key = (uint64_t*)keep.allocate((size_t)n * 8); kPlaceKey<<<(n + 255) / 256, 256>>>(list, n, pos, 1 / cell, key); thrust::sort_by_key(thrust::cuda::par(keep), key, key + n, list); keep.deallocate((char*)key, 0);
}
// For studies (stats=2): what did the rays on the list run into?
__global__ void kKinds(const WQ* q, uint32_t n, const uint16_t* triMat, const Material* mats, uint32_t* cnt) { const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= n) return; const float T = q[i].T; const int k = mats[triMat[q[i].prim]].kind & 7; atomicAdd(cnt + k, 1u); atomicAdd(cnt + 8 + k, (uint32_t)(T * 1000)); }
void countKinds(const WQ* q, uint32_t n, const uint16_t* triMat, const Material* mats, double* sum) { static uint32_t* c = nullptr; if (!c) cudaMalloc((void**)&c, 64); cudaMemsetAsync(c, 0, 64); kKinds<<<(n + 255) / 256, 256>>>(q, n, triMat, mats, c); uint32_t h[16]; cudaMemcpy(h, c, 64, cudaMemcpyDeviceToHost); for (int i = 0; i < 16; i++) sum[i] += h[i]; }
