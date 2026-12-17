#!/usr/bin/env bash
# Builds libchase.so next to this script (Thor, sm_110a).
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
/usr/local/cuda/bin/nvcc -std=c++17 -O3 -gencode=arch=compute_110a,code=sm_110a -Xcompiler -fPIC -shared \
  -o "$HERE/libchase.so" "$HERE/chase.cu"
