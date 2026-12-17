// Single-thread pointer chase: each load's address depends on the previous load, so the time per hop is the memory
// access latency (L2, DRAM, plus address translation) seen by one SM. Built standalone (build_chase.sh), called via
// ctypes from latency_cycle.py.
#include <cuda_runtime.h>

#include <cstdint>

__global__ void chase_kernel(const int64_t* __restrict__ next, int64_t start, int hops, int64_t* __restrict__ out) {
  int64_t i = start;
  for (int h = 0; h < hops; ++h) i = next[i];
  *out = i;
}

extern "C" int chase(const void* next, int64_t start, int hops, void* out, cudaStream_t stream) {
  chase_kernel<<<1, 1, 0, stream>>>(static_cast<const int64_t*>(next), start, hops, static_cast<int64_t*>(out));
  return static_cast<int>(cudaGetLastError());
}
