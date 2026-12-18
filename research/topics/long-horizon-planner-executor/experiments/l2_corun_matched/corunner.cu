// Residency-matched co-runner: one long-running process that launches kernels back to back, each kernel the same grid
// (default 10 blocks x 768 threads) and the same length (bounded by %globaltimer), in one of three modes:
//   sleep  nanosleep loop, holds the blocks without memory traffic
//   l2     float4 copy over a footprint that fits in L2 (e.g. 8 MB: 4 MB in, 4 MB out)
//   dram   float4 copy over a footprint far larger than L2 (e.g. 4 GB)
// Once per batch (about one second) it prints: wall-clock ns (CLOCK_REALTIME), kernels in the batch, bytes copied,
// GB/s. It runs until SIGTERM / SIGINT or until duration_s elapses (0 = no limit), then prints a summary line.
// usage: corunner MODE FOOTPRINT_BYTES KERNEL_MS DURATION_S [BLOCKS THREADS]
#include <cuda_runtime.h>

#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>

namespace {

volatile std::sig_atomic_t g_stop = 0;  // set by the signal handler, read by the launch loop only

void on_signal(int) { g_stop = 1; }

long long wall_ns() {
  timespec ts;
  clock_gettime(CLOCK_REALTIME, &ts);
  return static_cast<long long>(ts.tv_sec) * 1000000000LL + ts.tv_nsec;
}

void check(cudaError_t e, const char* what) {
  if (e != cudaSuccess) {
    std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(e));
    std::exit(2);
  }
}

}  // namespace

__device__ unsigned long long global_ns() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}

// mode 0: sleep; mode 1: copy. n is a multiple of gridDim.x * blockDim.x, so the wrapped index stays coalesced.
__global__ void corun_kernel(int mode, const float4* in, float4* out, unsigned long long n,
                             unsigned long long dur_ns, unsigned long long* bytes) {
  __shared__ unsigned long long t_end;
  __shared__ int stop;
  if (threadIdx.x == 0) t_end = global_ns() + dur_ns;
  __syncthreads();
  const unsigned long long step = static_cast<unsigned long long>(gridDim.x) * blockDim.x;
  unsigned long long i = static_cast<unsigned long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  unsigned long long moved = 0;
  while (true) {
    if (threadIdx.x == 0) stop = global_ns() >= t_end;
    __syncthreads();
    if (stop) break;
    if (mode == 0) {
      asm volatile("nanosleep.u32 1000;");
    } else {
      for (int k = 0; k < 8; ++k) {
        out[i] = in[i];
        moved += 2 * sizeof(float4);
        i += step;
        if (i >= n) i -= n;
      }
    }
    __syncthreads();
  }
  atomicAdd(bytes, moved);
}

int main(int argc, char** argv) {
  if (argc < 5) {
    std::fprintf(stderr, "usage: %s sleep|l2|dram FOOTPRINT_BYTES KERNEL_MS DURATION_S [BLOCKS THREADS]\n", argv[0]);
    return 1;
  }
  const char* mode_name = argv[1];
  const int mode = std::strcmp(mode_name, "sleep") == 0 ? 0 : 1;
  if (mode == 1 && std::strcmp(mode_name, "l2") != 0 && std::strcmp(mode_name, "dram") != 0) {
    std::fprintf(stderr, "unknown mode %s\n", mode_name);
    return 1;
  }
  const unsigned long long footprint = std::strtoull(argv[2], nullptr, 10);
  const double kernel_ms = std::atof(argv[3]);
  const double duration_s = std::atof(argv[4]);
  const int blocks = argc > 5 ? std::atoi(argv[5]) : 10;
  const int threads = argc > 6 ? std::atoi(argv[6]) : 768;

  std::signal(SIGTERM, on_signal);
  std::signal(SIGINT, on_signal);

  // footprint = in + out; each half rounded down to a multiple of the grid size in float4 elements
  const unsigned long long step = static_cast<unsigned long long>(blocks) * threads;
  unsigned long long n = footprint / 2 / sizeof(float4) / step * step;
  if (n == 0) n = step;
  float4* in = nullptr;
  float4* out = nullptr;
  unsigned long long* bytes = nullptr;
  if (mode == 1) {
    check(cudaMalloc(&in, n * sizeof(float4)), "malloc in");
    check(cudaMalloc(&out, n * sizeof(float4)), "malloc out");
    check(cudaMemset(in, 1, n * sizeof(float4)), "memset in");
  }
  check(cudaMalloc(&bytes, sizeof(unsigned long long)), "malloc counter");
  check(cudaMemset(bytes, 0, sizeof(unsigned long long)), "memset counter");
  check(cudaDeviceSynchronize(), "init sync");

  const unsigned long long dur_ns = static_cast<unsigned long long>(kernel_ms * 1e6);
  const int per_batch = kernel_ms >= 1000.0 ? 1 : static_cast<int>(1000.0 / kernel_ms);
  const long long t0 = wall_ns();
  std::printf("start wall_ns=%lld mode=%s footprint_bytes=%llu kernel_ms=%.3f grid=%dx%d\n", t0, mode_name,
              2 * n * static_cast<unsigned long long>(sizeof(float4)), kernel_ms, blocks, threads);
  std::fflush(stdout);

  unsigned long long total_bytes = 0, prev = 0;
  long long kernels = 0;
  while (!g_stop && (duration_s <= 0 || (wall_ns() - t0) < duration_s * 1e9)) {
    const long long tb = wall_ns();
    for (int k = 0; k < per_batch; ++k) {
      corun_kernel<<<blocks, threads>>>(mode, in, out, n, dur_ns, bytes);
    }
    check(cudaGetLastError(), "launch");
    check(cudaDeviceSynchronize(), "batch sync");
    kernels += per_batch;
    check(cudaMemcpy(&total_bytes, bytes, sizeof(total_bytes), cudaMemcpyDeviceToHost), "read counter");
    const long long te = wall_ns();
    const double gbps = (total_bytes - prev) / ((te - tb) * 1e-9) / 1e9;
    std::printf("batch wall_ns=%lld kernels=%d bytes=%llu gbps=%.2f\n", te, per_batch, total_bytes - prev, gbps);
    std::fflush(stdout);
    prev = total_bytes;
  }
  const long long t1 = wall_ns();
  std::printf("end wall_ns=%lld kernels=%lld bytes=%llu mean_gbps=%.2f\n", t1, kernels, total_bytes,
              total_bytes / ((t1 - t0) * 1e-9) / 1e9);
  return 0;
}
