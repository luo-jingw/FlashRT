// Exposes causal_conv1d_qwen36_update_chunk_parallel_gqa_bf16 from the translation unit given by
// CONV_SRC (old or new causal_conv1d_qwen36.cu) as a C symbol for conv_bench.py.
#include CONV_SRC

#include <cuda_runtime.h>

extern "C" void conv_gqa(const void* x, const void* w, const void* bias, void* q16, void* k16,
                         void* v48, void* state, int B, int S, int conv_dim, int k, int apply_silu,
                         cudaStream_t stream) {
  flash_rt::kernels::causal_conv1d_qwen36_update_chunk_parallel_gqa_bf16(
      x, w, bias, q16, k16, v48, state, B, S, conv_dim, k, apply_silu != 0, stream);
}
