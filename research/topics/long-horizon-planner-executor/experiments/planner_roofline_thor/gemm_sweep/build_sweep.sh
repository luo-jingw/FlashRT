#!/usr/bin/env bash
# Builds fp4_sweep.cu into libfp4_sweep.so next to it (Thor, sm_110a).
# Usage: bash build_sweep.sh CUTLASS_DIR
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
CUTLASS_DIR="$1"
/usr/local/cuda/bin/nvcc -std=c++17 -O3 --use_fast_math --expt-relaxed-constexpr \
  -gencode=arch=compute_110a,code=sm_110a \
  -I"$CUTLASS_DIR/include" -I"$CUTLASS_DIR/tools/util/include" \
  -Xcompiler -fPIC -shared -o "$HERE/libfp4_sweep.so" "$HERE/fp4_sweep.cu"
ls -la "$HERE/libfp4_sweep.so"
