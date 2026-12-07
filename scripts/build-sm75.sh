#!/usr/bin/env bash
set -euo pipefail
CUDA_ROOT="${CUDA_ROOT:-/usr/local/cuda}"
BUILD_DIR="${BUILD_DIR:-build-sm75}"
cmake -S native -B "$BUILD_DIR" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=75 \
  -DCUDAToolkit_ROOT="$CUDA_ROOT" \
  -DCMAKE_CUDA_COMPILER="$CUDA_ROOT/bin/nvcc" \
  -DH3_TESTS=OFF
cmake --build "$BUILD_DIR" --parallel
