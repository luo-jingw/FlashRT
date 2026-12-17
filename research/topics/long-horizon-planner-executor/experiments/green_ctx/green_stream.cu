// Green-context stream factory for the SM-partition probe: a CUstream whose kernels run on an SM subset of the
// device, created through the driver green-context API.
#include <cuda.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>

namespace {

__global__ void record_smid(unsigned int* hits) {
  unsigned int smid;
  asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
  if (threadIdx.x == 0) {
    atomicAdd(&hits[smid & 255], 1u);
    long long t0 = clock64();
    while (clock64() - t0 < 200000) {
    }
  }
}

}  // namespace

extern "C" {

// Launches BLOCKS blocks of record_smid on STREAM; each block adds 1 to hits[smid] (hits: 256 device uints).
int smid_launch(uint64_t stream, unsigned int* hits, int blocks) {
  record_smid<<<blocks, 32, 0, reinterpret_cast<cudaStream_t>(stream)>>>(hits);
  return static_cast<int>(cudaGetLastError());
}

// Returns the stream as an integer handle (0 on failure); *got_sms receives the SM count of the partition,
// *min_part and *align the device's minimum partition size and co-scheduling alignment.
uint64_t green_stream_create(int want_sms, int* got_sms, int* min_part, int* align) {
  CUdevice dev;
  if (cuInit(0) != CUDA_SUCCESS || cuDeviceGet(&dev, 0) != CUDA_SUCCESS) return 0;
  CUdevResource all{}, part{}, rest{};
  if (cuDeviceGetDevResource(dev, &all, CU_DEV_RESOURCE_TYPE_SM) != CUDA_SUCCESS) return 0;
  *min_part = static_cast<int>(all.sm.minSmPartitionSize);
  *align = static_cast<int>(all.sm.smCoscheduledAlignment);
  unsigned int groups = 1;
  CUresult r = cuDevSmResourceSplitByCount(&part, &groups, &all, &rest, 0, static_cast<unsigned>(want_sms));
  if (r != CUDA_SUCCESS || groups < 1) { std::fprintf(stderr, "split failed %d\n", r); return 0; }
  *got_sms = static_cast<int>(part.sm.smCount);
  CUdevResourceDesc desc;
  if (cuDevResourceGenerateDesc(&desc, &part, 1) != CUDA_SUCCESS) return 0;
  CUgreenCtx g;
  r = cuGreenCtxCreate(&g, desc, dev, CU_GREEN_CTX_DEFAULT_STREAM);
  if (r != CUDA_SUCCESS) { std::fprintf(stderr, "green ctx create failed %d\n", r); return 0; }
  CUstream s;
  r = cuGreenCtxStreamCreate(&s, g, CU_STREAM_NON_BLOCKING, 0);
  if (r != CUDA_SUCCESS) { std::fprintf(stderr, "green stream create failed %d\n", r); return 0; }
  return reinterpret_cast<uint64_t>(s);
}

}
