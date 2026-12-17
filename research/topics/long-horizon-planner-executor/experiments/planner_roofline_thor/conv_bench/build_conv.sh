#!/usr/bin/env bash
# Builds libconv_old.so and libconv_new.so from two copies of causal_conv1d_qwen36.cu (Thor, sm_110a).
# Usage: bash build_conv.sh OLD_CU NEW_CU KERNELS_INCLUDE_DIR
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
for tag in old new; do
  if [ "$tag" = old ]; then SRC="$1"; else SRC="$2"; fi
  /usr/local/cuda/bin/nvcc -std=c++17 -O3 --use_fast_math -gencode=arch=compute_110a,code=sm_110a \
    -I"$3" -DCONV_SRC="\"$SRC\"" -Xcompiler -fPIC -shared -o "$HERE/libconv_$tag.so" "$HERE/conv_entry.cu"
done
ls -la "$HERE"/libconv_*.so
