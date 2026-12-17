#!/bin/bash
# Builds libgreen_stream.so next to this script.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
nvcc -O2 -shared -Xcompiler -fPIC -o "$HERE/libgreen_stream.so" "$HERE/green_stream.cu" -lcuda -arch=sm_110a
