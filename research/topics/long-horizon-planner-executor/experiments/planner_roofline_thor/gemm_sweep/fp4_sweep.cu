// SPDX-License-Identifier: Apache-2.0
//
// NVFP4 W4A16 GEMM instance sweep for the planner's decode shapes on Thor (sm_110a).
//
// Every instance computes D[M, N] (bf16, row-major) = alpha * A[M, K] * W[N, K]^T with the
// wire format of csrc/gemm/fp4/cutlass_nvfp4_w4a16_gemm_sm100.cu: e2m1 A and W (K-major),
// ue4m3 scale factors per 16 elements in the Sm1xxBlockScaledConfig<16> layout. SFA and SFB
// use the same layout, so a swapped instance (W as the MMA A operand, the activation as the
// MMA B operand, D written column-major) reads the production buffers unchanged.
//
// Built as a standalone shared library; the C entry points take raw device pointers so the
// Python driver (gemm_sweep.py) calls them through ctypes with torch tensors.

#include "cute/tensor.hpp"

#include "cutlass/cutlass.h"
#include "cutlass/numeric_types.h"
#include "cutlass/detail/sm100_blockscaled_layout.hpp"
#include "cutlass/epilogue/collective/collective_builder.hpp"
#include "cutlass/gemm/collective/collective_builder.hpp"
#include "cutlass/gemm/dispatch_policy.hpp"
#include "cutlass/gemm/device/gemm_universal_adapter.h"
#include "cutlass/gemm/kernel/gemm_universal.hpp"
#include "cutlass/gemm/kernel/tile_scheduler.hpp"
#include "cutlass/kernel_hardware_info.h"
#include "cutlass/util/packed_stride.hpp"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdio>
#include <map>
#include <utility>

using namespace cute;

namespace fp4_sweep {

using ElementPair = cutlass::nv_float4_t<cutlass::float_e2m1_t>;
using ElementD = cutlass::bfloat16_t;
using ElementSF = cutlass::float_ue4m3_t;
using Sm1xxBlkScaledConfig = cutlass::detail::Sm1xxBlockScaledConfig<16>;

constexpr int kAlignAB = 32;
constexpr int kAlignD = 8;

// Tile: MMA tile (M, N, K). Swap: W is the MMA A operand. Splits > 1: stream-K scheduler in
// split-K mode with that many K splits; Splits == 0: stream-K heuristic; Splits == 1: default
// (CLC persistent, data parallel).
template <class Tile, class Cluster, bool Swap, int Splits>
struct Instance {
  using LayoutA = cutlass::layout::RowMajor;
  using LayoutB = cutlass::layout::ColumnMajor;
  using LayoutD = cute::conditional_t<Swap, cutlass::layout::ColumnMajor, cutlass::layout::RowMajor>;

  using CollectiveEpilogue = typename cutlass::epilogue::collective::CollectiveBuilder<
      cutlass::arch::Sm100, cutlass::arch::OpClassBlockScaledTensorOp,
      Tile, Cluster,
      cutlass::epilogue::collective::EpilogueTileAuto,
      float, float,
      void, LayoutD, kAlignD,
      ElementD, LayoutD, kAlignD,
      cutlass::epilogue::collective::EpilogueScheduleAuto>::CollectiveOp;

  using CollectiveMainloop = typename cutlass::gemm::collective::CollectiveBuilder<
      cutlass::arch::Sm100, cutlass::arch::OpClassBlockScaledTensorOp,
      ElementPair, LayoutA, kAlignAB,
      ElementPair, LayoutB, kAlignAB,
      float,
      Tile, Cluster,
      cutlass::gemm::collective::StageCountAutoCarveout<
          static_cast<int>(sizeof(typename CollectiveEpilogue::SharedStorage))>,
      cutlass::gemm::collective::KernelScheduleAuto>::CollectiveOp;

  using Scheduler = cute::conditional_t<Splits == 1, void, cutlass::gemm::StreamKScheduler>;

  using GemmKernel = cutlass::gemm::kernel::GemmUniversal<
      Shape<int, int, int, int>, CollectiveMainloop, CollectiveEpilogue, Scheduler>;
  using Gemm = cutlass::gemm::device::GemmUniversalAdapter<GemmKernel>;

  static int stages() { return static_cast<int>(CollectiveMainloop::DispatchPolicy::Stages); }

  // act: (M, K) activation; w: (N, K) weight. Returns 0 on success.
  static int run(const void* act, const void* w, void* d, int M, int N, int K,
                 const void* sf_act, const void* sf_w, float alpha, cudaStream_t stream) {
    using StrideA = typename GemmKernel::StrideA;
    using StrideB = typename GemmKernel::StrideB;
    using StrideD = typename GemmKernel::StrideD;
    using ArrayA = typename CollectiveMainloop::ArrayElementA;
    using ArrayB = typename CollectiveMainloop::ArrayElementB;

    const int pm = Swap ? N : M;
    const int pn = Swap ? M : N;
    const void* a_ptr = Swap ? w : act;
    const void* b_ptr = Swap ? act : w;
    const void* sfa_ptr = Swap ? sf_w : sf_act;
    const void* sfb_ptr = Swap ? sf_act : sf_w;

    StrideA stride_a = cutlass::make_cute_packed_stride(StrideA{}, cute::make_shape(pm, K, 1));
    StrideB stride_b = cutlass::make_cute_packed_stride(StrideB{}, cute::make_shape(pn, K, 1));
    StrideD stride_d = cutlass::make_cute_packed_stride(StrideD{}, cute::make_shape(pm, pn, 1));
    auto shape = cute::make_shape(pm, pn, K, 1);
    auto layout_sfa = Sm1xxBlkScaledConfig::tile_atom_to_shape_SFA(shape);
    auto layout_sfb = Sm1xxBlkScaledConfig::tile_atom_to_shape_SFB(shape);

    cutlass::KernelHardwareInfo hw;
    hw.device_id = 0;
    hw.sm_count = cutlass::KernelHardwareInfo::query_device_multiprocessor_count(0);

    typename Gemm::Arguments args{
        cutlass::gemm::GemmUniversalMode::kGemm,
        {pm, pn, K, 1},
        {reinterpret_cast<const ArrayA*>(a_ptr), stride_a,
         reinterpret_cast<const ArrayB*>(b_ptr), stride_b,
         reinterpret_cast<const ElementSF*>(sfa_ptr), layout_sfa,
         reinterpret_cast<const ElementSF*>(sfb_ptr), layout_sfb},
        {{alpha, 0.0f}, nullptr, stride_d, reinterpret_cast<ElementD*>(d), stride_d},
        hw};
    if constexpr (Splits != 1) {
      using Mode = typename GemmKernel::TileScheduler::Params::DecompositionMode;
      if constexpr (Splits > 1) {
        args.scheduler.splits = Splits;
        args.scheduler.decomposition_mode = Mode::SplitK;
      } else {
        args.scheduler.decomposition_mode = Mode::Heuristic;
      }
    }

    Gemm gemm;
    if (gemm.can_implement(args) != cutlass::Status::kSuccess) return 1;
    const size_t ws_size = Gemm::get_workspace_size(args);
    void* ws = workspace(ws_size);
    if (ws_size > 0 && ws == nullptr) return 2;
    if (gemm.initialize(args, ws, stream) != cutlass::Status::kSuccess) return 3;
    if (gemm.run(stream) != cutlass::Status::kSuccess) return 4;
    return 0;
  }

  // One buffer per instance, grown on demand; the sweep runs single-threaded.
  static void* workspace(size_t bytes) {
    static void* ptr = nullptr;
    static size_t cap = 0;
    if (bytes <= cap) return ptr;
    if (ptr != nullptr) cudaFree(ptr);
    ptr = nullptr;
    cap = 0;
    if (cudaMalloc(&ptr, bytes) != cudaSuccess) return nullptr;
    cap = bytes;
    return ptr;
  }
};

using C111 = Shape<_1, _1, _1>;

// Instance table. Order and names are the sweep's interface (fp4_sweep_name).
using I0 = Instance<Shape<_128, _128, _256>, C111, false, 1>;  // production default
using I1 = Instance<Shape<_128, _256, _128>, C111, false, 1>;  // production widen
using I2 = Instance<Shape<_128, _128, _128>, C111, false, 1>;
using I3 = Instance<Shape<_128, _64, _256>, C111, false, 1>;
using I4 = Instance<Shape<_128, _64, _256>, C111, true, 1>;    // swap, activation in N=64
using I5 = Instance<Shape<_128, _128, _256>, C111, true, 1>;   // swap, activation in N=128
using I6 = Instance<Shape<_128, _128, _256>, C111, false, 0>;  // stream-K heuristic
using I7 = Instance<Shape<_128, _128, _256>, C111, false, 2>;  // split-K 2
using I8 = Instance<Shape<_128, _64, _256>, C111, true, 2>;    // swap N=64, split-K 2
using I9 = Instance<Shape<_128, _64, _256>, C111, true, 4>;    // swap N=64, split-K 4
// Blockscaled 1-SM MMA rejects N < 64 (sm100_common.inl "Invalid TileShape_N").
using I10 = Instance<Shape<_128, _64, _512>, C111, false, 1>;

constexpr int kCount = 11;
const char* const kNames[kCount] = {
    "t128x128x256", "t128x256x128", "t128x128x128", "t128x64x256",
    "swap_t128x64x256", "swap_t128x128x256", "t128x128x256_streamk",
    "t128x128x256_splitk2", "swap_t128x64x256_splitk2", "swap_t128x64x256_splitk4",
    "t128x64x512"};

}  // namespace fp4_sweep

extern "C" {

int fp4_sweep_count() { return fp4_sweep::kCount; }

const char* fp4_sweep_name(int i) {
  return (i >= 0 && i < fp4_sweep::kCount) ? fp4_sweep::kNames[i] : "";
}

int fp4_sweep_stages(int i) {
  using namespace fp4_sweep;
  switch (i) {
    case 0: return I0::stages();
    case 1: return I1::stages();
    case 2: return I2::stages();
    case 3: return I3::stages();
    case 4: return I4::stages();
    case 5: return I5::stages();
    case 6: return I6::stages();
    case 7: return I7::stages();
    case 8: return I8::stages();
    case 9: return I9::stages();
    case 10: return I10::stages();
    default: return -1;
  }
}

int fp4_sweep_run(int i, const void* act, const void* w, void* d, int M, int N, int K,
                  const void* sf_act, const void* sf_w, float alpha, cudaStream_t stream) {
  using namespace fp4_sweep;
  switch (i) {
    case 0: return I0::run(act, w, d, M, N, K, sf_act, sf_w, alpha, stream);
    case 1: return I1::run(act, w, d, M, N, K, sf_act, sf_w, alpha, stream);
    case 2: return I2::run(act, w, d, M, N, K, sf_act, sf_w, alpha, stream);
    case 3: return I3::run(act, w, d, M, N, K, sf_act, sf_w, alpha, stream);
    case 4: return I4::run(act, w, d, M, N, K, sf_act, sf_w, alpha, stream);
    case 5: return I5::run(act, w, d, M, N, K, sf_act, sf_w, alpha, stream);
    case 6: return I6::run(act, w, d, M, N, K, sf_act, sf_w, alpha, stream);
    case 7: return I7::run(act, w, d, M, N, K, sf_act, sf_w, alpha, stream);
    case 8: return I8::run(act, w, d, M, N, K, sf_act, sf_w, alpha, stream);
    case 9: return I9::run(act, w, d, M, N, K, sf_act, sf_w, alpha, stream);
    case 10: return I10::run(act, w, d, M, N, K, sf_act, sf_w, alpha, stream);
    default: return -1;
  }
}

}  // extern "C"
