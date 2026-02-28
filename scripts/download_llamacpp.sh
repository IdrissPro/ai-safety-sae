#!/usr/bin/env bash
set -euo pipefail

# Optional helper: build llama.cpp locally to get the `llama-cli` binary.
# This is a fallback path if `llama-cpp-python` wheels don't work on your machine.
#
# Usage:
#   bash scripts/download_llamacpp.sh
#
# Output:
#   ./models/llama.cpp/build/bin/llama-cli  (or similar)

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT_DIR="${ROOT_DIR}/models/llama.cpp"

echo "[download_llamacpp.sh] Root: ${ROOT_DIR}"
mkdir -p "${ROOT_DIR}/models"

if [ -d "${OUT_DIR}/.git" ]; then
  echo "[download_llamacpp.sh] llama.cpp already cloned at ${OUT_DIR}"
else
  echo "[download_llamacpp.sh] Cloning llama.cpp into ${OUT_DIR}"
  git clone --depth 1 https://github.com/ggml-org/llama.cpp.git "${OUT_DIR}"
fi

cd "${OUT_DIR}"

echo "[download_llamacpp.sh] Building llama.cpp..."
# Modern llama.cpp uses CMake; older versions use Make. Try CMake first.
if command -v cmake >/dev/null 2>&1; then
  mkdir -p build
  cmake -S . -B build -DGGML_NATIVE=ON
  cmake --build build -j
  echo "[download_llamacpp.sh] Build complete."
  echo "[download_llamacpp.sh] Binaries likely at: ${OUT_DIR}/build/bin/"
else
  echo "[download_llamacpp.sh] cmake not found; trying make (may fail on newer llama.cpp)."
  make -j
  echo "[download_llamacpp.sh] Build complete."
  echo "[download_llamacpp.sh] Binaries likely in repo root."
fi

echo "[download_llamacpp.sh] Done."