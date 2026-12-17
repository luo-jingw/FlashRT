// Probe of libsmctrl TPC masks on the local GPU: which SMs a masked launch uses (global mask, next mask, CUDA graph
// replay, per-stream mask), and the host cost of setting a next mask per launch. Prints one JSON object per test.
#include <cuda.h>
#include <cuda_runtime.h>

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "libsmctrl.h"

namespace {

constexpr int kMaxSm = 256;

__global__ void record_smid(unsigned int* hits) {
  unsigned int smid;
  asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
  if (threadIdx.x == 0) {
    atomicAdd(&hits[smid & (kMaxSm - 1)], 1u);
    long long t0 = clock64();
    while (clock64() - t0 < 20000) {
    }
  }
}

__global__ void empty_kernel() {}

struct Probe {
  unsigned int* d_hits = nullptr;
  int sms = 0;
  int blocks = 0;
};

void check(cudaError_t e, const char* what) {
  if (e != cudaSuccess) {
    std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(e));
    std::exit(1);
  }
}

std::vector<unsigned int> read_hits(const Probe& p) {
  std::vector<unsigned int> h(kMaxSm);
  check(cudaMemcpy(h.data(), p.d_hits, kMaxSm * sizeof(unsigned int), cudaMemcpyDeviceToHost), "copy hits");
  check(cudaMemset(p.d_hits, 0, kMaxSm * sizeof(unsigned int)), "reset hits");
  return h;
}

// SM ids with at least one block, as a JSON array.
std::string used_sms(const std::vector<unsigned int>& h, int sms) {
  std::string s = "[";
  bool first = true;
  for (int i = 0; i < sms; ++i) {
    if (h[i] == 0) continue;
    s += (first ? "" : ",") + std::to_string(i);
    first = false;
  }
  return s + "]";
}

int count_used(const std::vector<unsigned int>& h, int sms) {
  int n = 0;
  for (int i = 0; i < sms; ++i) n += h[i] > 0;
  return n;
}

void report(const char* test, uint64_t enabled_tpcs_mask, const std::vector<unsigned int>& h, int sms) {
  std::printf("{\"test\":\"%s\",\"enabled_tpc_bits\":\"0x%llx\",\"used_count\":%d,\"used\":%s}\n", test,
              static_cast<unsigned long long>(enabled_tpcs_mask), count_used(h, sms), used_sms(h, sms).c_str());
  std::fflush(stdout);
}

// libsmctrl: a set bit disables the TPC. enabled = TPCs [first, first+n).
uint64_t disable_mask_for(int first, int n) {
  uint64_t en = 0;
  for (int i = first; i < first + n && i < 64; ++i) en |= 1ull << i;
  return ~en;
}

uint64_t enabled_bits(int first, int n) { return ~disable_mask_for(first, n); }

}  // namespace

int main(int argc, char** argv) {
  const char* which = argc > 1 ? argv[1] : "all";
  auto want = [&](const char* t) { return std::strcmp(which, "all") == 0 || std::strcmp(which, t) == 0; };
  Probe p;
  check(cudaDeviceGetAttribute(&p.sms, cudaDevAttrMultiProcessorCount, 0), "sm count");
  p.blocks = p.sms * 8;
  check(cudaMalloc(&p.d_hits, kMaxSm * sizeof(unsigned int)), "malloc");
  check(cudaMemset(p.d_hits, 0, kMaxSm * sizeof(unsigned int)), "memset");
  int drv = 0;
  cuDriverGetVersion(&drv);
  std::printf("{\"test\":\"device\",\"sms\":%d,\"driver_cuda\":%d}\n", p.sms, drv);

  cudaStream_t s;
  check(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking), "stream");

  // 0. Unmasked baseline.
  record_smid<<<p.blocks, 32, 0, s>>>(p.d_hits);
  check(cudaStreamSynchronize(s), "baseline");
  report("baseline", ~0ull, read_hits(p), p.sms);

  if (want("global")) {
    // 1. Global mask: TPCs 0..3 enabled (8 SMs if 2 SMs per TPC).
    libsmctrl_set_global_mask(disable_mask_for(0, 4));
    record_smid<<<p.blocks, 32, 0, s>>>(p.d_hits);
    check(cudaStreamSynchronize(s), "global");
    report("global_tpc0-3", enabled_bits(0, 4), read_hits(p), p.sms);
    libsmctrl_set_global_mask(disable_mask_for(10, 1));
    record_smid<<<p.blocks, 32, 0, s>>>(p.d_hits);
    check(cudaStreamSynchronize(s), "global1");
    report("global_tpc10", enabled_bits(10, 1), read_hits(p), p.sms);
    libsmctrl_set_global_mask(0);
  }

  if (want("next")) {
    // 2. Next mask alternates per launch; each launch's own SM set is checked.
    for (int first : {0, 5, 20}) {
      libsmctrl_set_next_mask(disable_mask_for(first, 2));
      record_smid<<<p.blocks, 32, 0, s>>>(p.d_hits);
      check(cudaStreamSynchronize(s), "next");
      std::string name = "next_tpc" + std::to_string(first) + "-" + std::to_string(first + 1);
      report(name.c_str(), enabled_bits(first, 2), read_hits(p), p.sms);
      record_smid<<<p.blocks, 32, 0, s>>>(p.d_hits);  // next mask must not persist
      check(cudaStreamSynchronize(s), "next_after");
      report((name + "_following_launch").c_str(), ~0ull, read_hits(p), p.sms);
    }
  }

  if (want("cost")) {
    // 3. Host cost per launch: 2000 empty launches, plain vs with set_next_mask before each.
    const int n = 2000;
    for (int rep = 0; rep < 2; ++rep) {
      for (int masked = 0; masked < 2; ++masked) {
        check(cudaStreamSynchronize(s), "sync");
        auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < n; ++i) {
          if (masked) libsmctrl_set_next_mask(disable_mask_for(i % 8, 2));
          empty_kernel<<<1, 32, 0, s>>>();
        }
        auto t1 = std::chrono::steady_clock::now();
        check(cudaStreamSynchronize(s), "sync2");
        auto t2 = std::chrono::steady_clock::now();
        double launch_us = std::chrono::duration<double, std::micro>(t1 - t0).count() / n;
        double total_us = std::chrono::duration<double, std::micro>(t2 - t0).count() / n;
        std::printf("{\"test\":\"cost\",\"rep\":%d,\"masked\":%d,\"host_launch_us\":%.3f,\"end_to_end_us\":%.3f}\n", rep,
                    masked, launch_us, total_us);
      }
    }
  }

  if (want("graph")) {
    // 4a. Mask set (next mask) before the captured launch; replay without any mask set.
    cudaGraph_t g;
    cudaGraphExec_t ge;
    check(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal), "begin");
    libsmctrl_set_next_mask(disable_mask_for(0, 3));
    record_smid<<<p.blocks, 32, 0, s>>>(p.d_hits);
    check(cudaStreamEndCapture(s, &g), "end");
    check(cudaGraphInstantiate(&ge, g, 0), "inst");
    check(cudaGraphLaunch(ge, s), "launch");
    check(cudaStreamSynchronize(s), "graph a");
    report("graph_next_before_capture_replay1", enabled_bits(0, 3), read_hits(p), p.sms);
    check(cudaGraphLaunch(ge, s), "launch2");
    check(cudaStreamSynchronize(s), "graph a2");
    report("graph_next_before_capture_replay2", enabled_bits(0, 3), read_hits(p), p.sms);
    // 4b. Graph captured without mask; global mask set before replay.
    cudaGraph_t g2;
    cudaGraphExec_t ge2;
    check(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal), "begin2");
    record_smid<<<p.blocks, 32, 0, s>>>(p.d_hits);
    check(cudaStreamEndCapture(s, &g2), "end2");
    check(cudaGraphInstantiate(&ge2, g2, 0), "inst2");
    libsmctrl_set_global_mask(disable_mask_for(4, 2));
    check(cudaGraphLaunch(ge2, s), "launch3");
    check(cudaStreamSynchronize(s), "graph b");
    report("graph_global_before_replay", enabled_bits(4, 2), read_hits(p), p.sms);
    libsmctrl_set_global_mask(disable_mask_for(8, 2));
    check(cudaGraphLaunch(ge2, s), "launch4");
    check(cudaStreamSynchronize(s), "graph b2");
    report("graph_global_changed_before_replay", enabled_bits(8, 2), read_hits(p), p.sms);
    libsmctrl_set_global_mask(0);
  }

  if (want("stream")) {
    // 5. Per-stream mask (source supports up to CUDA 12.8 on x86; expected to abort on newer drivers).
    libsmctrl_set_stream_mask(s, disable_mask_for(0, 2));
    record_smid<<<p.blocks, 32, 0, s>>>(p.d_hits);
    check(cudaStreamSynchronize(s), "stream");
    report("stream_tpc0-1", enabled_bits(0, 2), read_hits(p), p.sms);
  }
  return 0;
}
