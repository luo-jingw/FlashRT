// Probe: does a CUDA graph kernel node's execution context (CUDA_KERNEL_NODE_PARAMS_v2.ctx) pin it to a green
// context, and can the context be changed on the instantiated graph? Prints one JSON object per test.
#include <cuda.h>
#include <cuda_runtime.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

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

void ck(CUresult r, const char* what) {
  if (r != CUDA_SUCCESS) {
    const char* s = nullptr;
    cuGetErrorName(r, &s);
    std::printf("{\"error\":\"%s\",\"code\":\"%s\"}\n", what, s ? s : "?");
    std::exit(1);
  }
}

void ckr(cudaError_t e, const char* what) {
  if (e != cudaSuccess) {
    std::printf("{\"error\":\"%s\",\"code\":\"%s\"}\n", what, cudaGetErrorString(e));
    std::exit(1);
  }
}

std::string used(unsigned int* d_hits, int sms, int* count) {
  std::vector<unsigned int> h(kMaxSm);
  ckr(cudaMemcpy(h.data(), d_hits, kMaxSm * 4, cudaMemcpyDeviceToHost), "copy");
  ckr(cudaMemset(d_hits, 0, kMaxSm * 4), "reset");
  std::string s = "[";
  *count = 0;
  for (int i = 0; i < sms; ++i) {
    if (!h[i]) continue;
    s += (*count ? "," : "") + std::to_string(i);
    ++*count;
  }
  return s + "]";
}

CUcontext make_green(CUdevResource* res) {
  CUdevResourceDesc desc;
  ck(cuDevResourceGenerateDesc(&desc, res, 1), "desc");
  CUgreenCtx g;
  ck(cuGreenCtxCreate(&g, desc, 0, CU_GREEN_CTX_DEFAULT_STREAM), "green create");
  CUcontext c;
  ck(cuCtxFromGreenCtx(&c, g), "ctx from green");
  return c;
}

}  // namespace

int main() {
  ckr(cudaFree(nullptr), "init");
  CUdevice dev;
  ck(cuDeviceGet(&dev, 0), "dev");
  int sms = 0;
  ckr(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0), "sms");
  unsigned int* d_hits;
  ckr(cudaMalloc(&d_hits, kMaxSm * 4), "malloc");
  ckr(cudaMemset(d_hits, 0, kMaxSm * 4), "memset");

  CUdevResource all{}, a{}, rest{};
  ck(cuDeviceGetDevResource(dev, &all, CU_DEV_RESOURCE_TYPE_SM), "res");
  unsigned int groups = 1;
  ck(cuDevSmResourceSplitByCount(&a, &groups, &all, &rest, 0, 8), "split");
  CUcontext ctx_a = make_green(&a);
  CUcontext ctx_b = make_green(&rest);
  std::printf("{\"test\":\"device\",\"sms\":%d,\"part_a\":%u,\"part_b\":%u}\n", sms, a.sm.smCount, rest.sm.smCount);

  cudaKernel_t kern;
  ckr(cudaGetKernel(&kern, record_smid), "get kernel");
  void* args[] = {&d_hits};
  CUDA_KERNEL_NODE_PARAMS_v2 p{};
  p.gridDimX = sms * 8; p.gridDimY = 1; p.gridDimZ = 1;
  p.blockDimX = 32; p.blockDimY = 1; p.blockDimZ = 1;
  p.kernelParams = args;
  p.kern = reinterpret_cast<CUkernel>(kern);
  p.ctx = ctx_a;

  CUgraph g;
  ck(cuGraphCreate(&g, 0), "graph");
  CUgraphNode node;
  ck(cuGraphAddKernelNode(&node, g, nullptr, 0, &p), "add node");
  CUgraphExec ge;
  ck(cuGraphInstantiate(&ge, g, 0), "inst");
  CUstream s;
  ck(cuStreamCreate(&s, CU_STREAM_NON_BLOCKING), "stream");
  int n = 0;
  ck(cuGraphLaunch(ge, s), "launch a");
  ck(cuStreamSynchronize(s), "sync a");
  std::string ua = used(d_hits, sms, &n);
  std::printf("{\"test\":\"node_ctx_A_at_creation\",\"used_count\":%d,\"used\":%s}\n", n, ua.c_str());

  p.ctx = ctx_b;
  CUresult r = cuGraphExecKernelNodeSetParams(ge, node, &p);
  const char* rs = nullptr;
  cuGetErrorName(r, &rs);
  std::printf("{\"test\":\"exec_set_params_ctx_B\",\"result\":\"%s\"}\n", rs ? rs : "?");
  if (r == CUDA_SUCCESS) {
    ck(cuGraphLaunch(ge, s), "launch b");
    ck(cuStreamSynchronize(s), "sync b");
    std::string ub = used(d_hits, sms, &n);
    std::printf("{\"test\":\"after_set_params_ctx_B\",\"used_count\":%d,\"used\":%s}\n", n, ub.c_str());
    const int reps = 100;
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < reps; ++i) {
      p.ctx = (i % 2) ? ctx_a : ctx_b;
      ck(cuGraphExecKernelNodeSetParams(ge, node, &p), "toggle");
    }
    auto t1 = std::chrono::steady_clock::now();
    std::printf("{\"test\":\"set_params_cost\",\"us_per_update\":%.2f}\n",
                std::chrono::duration<double, std::micro>(t1 - t0).count() / reps);
  }

  // Whole-graph update: a second graph with ctx = B, applied with cuGraphExecUpdate.
  CUgraph g2;
  ck(cuGraphCreate(&g2, 0), "graph2");
  CUgraphNode node2;
  p.ctx = ctx_b;
  ck(cuGraphAddKernelNode(&node2, g2, nullptr, 0, &p), "add node2");
  p.ctx = ctx_a;
  ck(cuGraphExecKernelNodeSetParams(ge, node, &p), "reset to A");
  CUgraphExecUpdateResultInfo info{};
  r = cuGraphExecUpdate(ge, g2, &info);
  cuGetErrorName(r, &rs);
  std::printf("{\"test\":\"exec_update_to_B\",\"result\":\"%s\",\"info\":%d}\n", rs ? rs : "?",
              static_cast<int>(info.result));
  if (r == CUDA_SUCCESS) {
    ck(cuGraphLaunch(ge, s), "launch c");
    ck(cuStreamSynchronize(s), "sync c");
    std::string uc = used(d_hits, sms, &n);
    std::printf("{\"test\":\"after_exec_update_B\",\"used_count\":%d,\"used\":%s}\n", n, uc.c_str());
  }
  return 0;
}
