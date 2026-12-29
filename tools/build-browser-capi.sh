#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Run with a pinned Emscripten SDK activated. Use the same LLVM source and
# host TableGen version required by the CUDA-Q Pulse source tree.
set -euo pipefail

if [[ $# != 3 ]]; then
  echo "Usage: $0 <llvm-project source> <host LLVM build bin/> <build directory>" >&2
  exit 2
fi

llvm_source="$(cd "$1" && pwd -P)"
host_tools="$(cd "$2" && pwd -P)"
mkdir -p "$3"
build="$(cd "$3" && pwd -P)"
source="$(cd "$(dirname "$0")/.." && pwd -P)"
jobs="${CMAKE_BUILD_PARALLEL_LEVEL:-6}"

for name in llvm-min-tblgen llvm-tblgen mlir-tblgen mlir-pdll; do
  if [[ ! -x "$host_tools/$name" ]]; then
    echo "Missing native TableGen tool: $host_tools/$name" >&2
    exit 2
  fi
done

emcmake cmake -G Ninja -S "$llvm_source/llvm" -B "$build/llvm" \
  -DCMAKE_BUILD_TYPE=MinSizeRel \
  -DCMAKE_TRY_COMPILE_TARGET_TYPE=STATIC_LIBRARY \
  -DLLVM_ENABLE_PROJECTS=mlir \
  -DLLVM_TARGETS_TO_BUILD= \
  -DLLVM_NATIVE_TOOL_DIR="$host_tools" \
  -DLLVM_ENABLE_THREADS=OFF \
  -DLLVM_ENABLE_RTTI=OFF \
  -DLLVM_ENABLE_ASSERTIONS=OFF \
  -DLLVM_BUILD_TOOLS=OFF \
  -DLLVM_INCLUDE_TESTS=OFF \
  -DLLVM_INCLUDE_EXAMPLES=OFF \
  -DLLVM_INCLUDE_BENCHMARKS=OFF \
  -DLLVM_INCLUDE_DOCS=OFF \
  -DLLVM_ENABLE_BINDINGS=OFF \
  -DLLVM_ENABLE_ZLIB=OFF \
  -DLLVM_ENABLE_ZSTD=OFF \
  -DLLVM_ENABLE_LIBXML2=OFF \
  -DLLVM_ENABLE_LIBEDIT=OFF \
  -DLLVM_ENABLE_LIBPFM=OFF \
  -DMLIR_INCLUDE_TESTS=OFF \
  -DMLIR_INCLUDE_INTEGRATION_TESTS=OFF \
  -DMLIR_ENABLE_BINDINGS_PYTHON=OFF \
  -DMLIR_ENABLE_EXECUTION_ENGINE=OFF
cmake --build "$build/llvm" --parallel "$jobs" \
  --target MLIRAsmParser MLIRArithDialect MLIRBytecodeReader MLIRBytecodeWriter \
           MLIRComplexDialect MLIRFuncDialect MLIRParser MLIRSCFDialect \
           MLIRTransforms MLIRUBDialect

emcmake cmake -G Ninja -S "$source" -B "$build/pulse" \
  -DCMAKE_BUILD_TYPE=MinSizeRel \
  -DCMAKE_TRY_COMPILE_TARGET_TYPE=STATIC_LIBRARY \
  -DCMAKE_FIND_ROOT_PATH_MODE_PACKAGE=BOTH \
  -DLLVM_DIR="$build/llvm/lib/cmake/llvm" \
  -DMLIR_DIR="$build/llvm/lib/cmake/mlir" \
  -DCUDAQ_PULSE_BUILD_CAPI=ON \
  -DCUDAQ_PULSE_BUILD_PYTHON=OFF \
  -DCUDAQ_PULSE_BUILD_OPT=OFF \
  -DCUDAQ_PULSE_BUILD_TESTS=OFF
cmake --build "$build/pulse" --parallel "$jobs" --target cudaq_pulse_c
node "$source/test/CAPI/browser-engine-smoke.mjs" \
  "$build/pulse/core/capi/pulse_engine.mjs"
