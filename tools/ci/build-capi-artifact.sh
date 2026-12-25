#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Run from the checkout, with Python, CMake and Ninja on PATH.
set -euo pipefail

platform="$1"
version="$2"
case "$platform" in
  linux-aarch64 | linux-x86_64) extension=so ;;
  macos-aarch64) extension=dylib ;;
  *) echo "Unsupported C API platform $platform" >&2; exit 1 ;;
esac

build="$PWD/build/capi-release"
mkdir -p "$build" capi-artifacts
scratch="$(mktemp -d "$build/package.XXXXXXXX")"
trap 'rm -rf "$scratch"' EXIT

SETUPTOOLS_SCM_PRETEND_VERSION_FOR_CUDAQ_PULSE="$version" \
  cmake -S . -B "$build" -G Ninja \
    -DPython3_EXECUTABLE="$(command -v python)" \
    -DCUDAQ_PULSE_BUILD_CAPI=ON -DCUDAQ_PULSE_BUILD_PYTHON=OFF \
    -DCUDAQ_PULSE_BUILD_OPT=OFF -DCUDAQ_PULSE_BUILD_TESTS=OFF
cmake --build "$build" --target cudaq_pulse_c --parallel "${CMAKE_BUILD_PARALLEL_LEVEL:-2}"
cmake --install "$build" --component CudaqPulseCAPI --prefix "$scratch/install"

name="cudaq-pulse-c-$version-$platform.tar.gz"
COPYFILE_DISABLE=1 tar -czf "$scratch/$name" -C "$scratch/install" include lib share
prefix="$scratch/unpacked"
mkdir "$prefix"
tar -xzf "$scratch/$name" -C "$prefix"
library="$prefix/lib/libcudaq_pulse_c.$extension"
python tools/check-capi-abi.py "$library"

if [[ "$extension" == dylib ]]; then
  dependencies="$(otool -L "$library")"
else
  dependencies="$(readelf -d "$library")"
fi
if grep -iE 'lib(LLVM|MLIR|python)' <<< "$dependencies"; then
  echo "The C API library must carry its MLIR toolchain and use a C-only boundary" >&2
  exit 1
fi

cc -std=c11 -Wall -Wextra -Werror -pedantic -pthread \
  -I "$prefix/include" test/CAPI/version.c -L "$prefix/lib" \
  -Wl,-rpath,"$prefix/lib" -lcudaq_pulse_c -o "$scratch/version"
"$scratch/version"
printf '#include <cudaq-pulse-c/cudaq_pulse.h>\n' |
  c++ -x c++ -std=c++20 -Wall -Wextra -Werror -pedantic -fsyntax-only -I "$prefix/include" -
mv "$scratch/$name" capi-artifacts/
