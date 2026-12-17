#!/bin/bash
# Builds libsmctrl (from LIBSMCTRL_SRC, a checkout of commit c250928) and the probe for the local GPU.
# usage: LIBSMCTRL_SRC=/path/to/libsmctrl CUDA_HOME=/path/to/cuda ARCH=sm_120 bash build_probe.sh OUT_DIR
set -euo pipefail
OUT=${1:?out dir}; SRC=${LIBSMCTRL_SRC:?}; CUDA=${CUDA_HOME:?}; ARCH=${ARCH:-sm_120}
mkdir -p "$OUT"
gcc -O2 -fPIC -c -I"$CUDA/include" -I"$CUDA/targets/$(uname -m)-linux/include" "$SRC/libsmctrl.c" -o "$OUT/libsmctrl.o"
ar rcs "$OUT/libsmctrl.a" "$OUT/libsmctrl.o"
"$CUDA/bin/nvcc" -O2 -arch="$ARCH" -I"$SRC" "$(dirname "$0")/smctrl_probe.cu" -o "$OUT/smctrl_probe" \
  -L"$OUT" -lsmctrl -lcuda
echo built "$OUT/smctrl_probe"
