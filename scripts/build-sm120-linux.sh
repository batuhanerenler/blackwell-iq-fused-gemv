#!/usr/bin/env bash
set -euo pipefail

# Build native Blackwell sm_120a llama.cpp with custom IQ/mixed-FFN CUDA kernels (Linux x64)
LLAMA_DIR="${1:-$PWD/llama.cpp}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PATCH_FILE="$SCRIPT_DIR/../patches/blackwell-sm120-iq-fused.patch"
BUILD_DIR="$LLAMA_DIR/build-sm120"

if [ ! -f "$LLAMA_DIR/CMakeLists.txt" ]; then
  git clone https://github.com/ggml-org/llama.cpp.git "$LLAMA_DIR"
  git -C "$LLAMA_DIR" checkout 9835ebd
fi

if git -C "$LLAMA_DIR" apply --check "$PATCH_FILE" 2>/dev/null; then
  git -C "$LLAMA_DIR" apply "$PATCH_FILE"
fi

cmake -S "$LLAMA_DIR" -B "$BUILD_DIR" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES=120-real \
  -DGGML_CUDA_FA_QUANTS="f8_e4m3-f8_e4m3;q8_0-q8_0;f16-f16;q4_0-q4_0;q8_0-q4_0;f16-f8_e4m3;f16-q4_0" \
  -DGGML_CUDA_F16=ON \
  -DGGML_NATIVE=ON \
  -DLLAMA_BUILD_TESTS=OFF \
  -DLLAMA_BUILD_EXAMPLES=OFF \
  -DLLAMA_BUILD_SERVER=ON \
  -DBUILD_SHARED_LIBS=ON

cmake --build "$BUILD_DIR" --target llama-server llama-bench llama-perplexity -j "$(nproc)"
echo "[DONE] Binaries ready in: $BUILD_DIR/bin/"
