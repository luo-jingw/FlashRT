// Probe (capture variant): one instantiated CUDA graph with two IF conditional nodes, each pinned to its own green context (A: 8 SMs,
// B: the rest); a selector kernel reads the choice from device memory written by the host and enables one body.
// Each body is filled by stream capture on the green context's stream (cuStreamBeginCaptureToGraph).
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

__global__ void select_body(cudaGraphConditionalHandle h0, cudaGraphConditionalHandle h1, const unsigned int* choice) {
  cudaGraphSetConditional(h0, *choice == 0u);
  cudaGraphSetConditional(h1, *choice == 1u);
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

CUgreenCtx g_green[2];
int g_n_green = 0;

CUcontext make_green(CUdevResource* res) {
  CUdevResourceDesc desc;
  ck(cuDevResourceGenerateDesc(&desc, res, 1), "desc");
  CUgreenCtx g;
  ck(cuGreenCtxCreate(&g, desc, 0, CU_GREEN_CTX_DEFAULT_STREAM), "green create");
  g_green[g_n_green++] = g;
  CUcontext c;
  ck(cuCtxFromGreenCtx(&c, g), "ctx from green");
  return c;
}

}  // namespace

int main() {
  ckr(cudaFree(nullptr), "init");
  CUdevice dev;
  ck(cuDeviceGet(&dev, 0), "dev");
  CUcontext primary;
  ck(cuCtxGetCurrent(&primary), "primary");
  int sms = 0;
  ckr(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0), "sms");
  unsigned int *d_hits, *d_choice;
  ckr(cudaMalloc(&d_hits, kMaxSm * 4), "malloc");
  ckr(cudaMemset(d_hits, 0, kMaxSm * 4), "memset");
  ckr(cudaMalloc(&d_choice, 4), "malloc choice");

  CUdevResource all{}, a{}, rest{};
  ck(cuDeviceGetDevResource(dev, &all, CU_DEV_RESOURCE_TYPE_SM), "res");
  unsigned int groups = 1;
  ck(cuDevSmResourceSplitByCount(&a, &groups, &all, &rest, 0, 8), "split");
  CUcontext ctx[2] = {make_green(&a), make_green(&rest)};
  std::printf("{\"test\":\"device\",\"sms\":%d,\"part_a\":%u,\"part_b\":%u}\n", sms, a.sm.smCount, rest.sm.smCount);

  CUgraph g;
  ck(cuGraphCreate(&g, 0), "graph");
  CUgraphConditionalHandle h[2];
  for (int b = 0; b < 2; ++b)
    ck(cuGraphConditionalHandleCreate(&h[b], g, ctx[b], 0, CU_GRAPH_COND_ASSIGN_DEFAULT), "handle");
  cudaKernel_t ksel, krec;
  ckr(cudaGetKernel(&ksel, select_body), "get sel");
  ckr(cudaGetKernel(&krec, record_smid), "get rec");
  void* sel_args[] = {&h[0], &h[1], &d_choice};
  CUDA_KERNEL_NODE_PARAMS_v2 ps{};
  ps.gridDimX = ps.gridDimY = ps.gridDimZ = 1;
  ps.blockDimX = ps.blockDimY = ps.blockDimZ = 1;
  ps.kernelParams = sel_args;
  ps.kern = reinterpret_cast<CUkernel>(ksel);
  ps.ctx = primary;
  CUgraphNode sel;
  ck(cuGraphAddKernelNode(&sel, g, nullptr, 0, &ps), "add sel");
  for (int b = 0; b < 2; ++b) {
    CUgraphNodeParams cp{};
    cp.type = CU_GRAPH_NODE_TYPE_CONDITIONAL;
    cp.conditional.handle = h[b];
    cp.conditional.type = CU_GRAPH_COND_TYPE_IF;
    cp.conditional.size = 1;
    cp.conditional.ctx = ctx[b];
    CUgraphNode cn;
    ck(cuGraphAddNode(&cn, g, &sel, nullptr, 1, &cp), "add if");
    // Capture an ordinary runtime launch on the green context's stream directly into the IF body.
    CUstream gs;
    ck(cuGreenCtxStreamCreate(&gs, g_green[b], CU_STREAM_NON_BLOCKING, 0), "green stream");
    ck(cuStreamBeginCaptureToGraph(gs, cp.conditional.phGraph_out[0], nullptr, nullptr, 0,
                                   CU_STREAM_CAPTURE_MODE_THREAD_LOCAL), "begin capture to body");
    record_smid<<<sms * 8, 32, 0, reinterpret_cast<cudaStream_t>(gs)>>>(d_hits);
    record_smid<<<sms * 8, 32, 0, reinterpret_cast<cudaStream_t>(gs)>>>(d_hits);
    CUgraph captured;
    ck(cuStreamEndCapture(gs, &captured), "end capture");
  }
  CUgraphExec ge;
  ck(cuGraphInstantiate(&ge, g, 0), "inst");
  CUstream s;
  ck(cuStreamCreate(&s, CU_STREAM_NON_BLOCKING), "stream");
  for (unsigned int choice : {0u, 1u, 0u, 1u}) {
    ckr(cudaMemcpy(d_choice, &choice, 4, cudaMemcpyHostToDevice), "set choice");
    ck(cuGraphLaunch(ge, s), "launch");
    ck(cuStreamSynchronize(s), "sync");
    int n = 0;
    std::string u = used(d_hits, sms, &n);
    std::printf("{\"test\":\"if_body_%u\",\"used_count\":%d,\"used\":%s}\n", choice, n, u.c_str());
  }
  // Per-launch cost of the switch graph against a plain graph launch of the same body.
  const int reps = 200;
  auto t0 = std::chrono::steady_clock::now();
  for (int i = 0; i < reps; ++i) ck(cuGraphLaunch(ge, s), "rep");
  ck(cuStreamSynchronize(s), "rep sync");
  auto t1 = std::chrono::steady_clock::now();
  std::printf("{\"test\":\"if_graph_launch\",\"us_per_launch_end_to_end\":%.1f}\n",
              std::chrono::duration<double, std::micro>(t1 - t0).count() / reps);
  return 0;
}
