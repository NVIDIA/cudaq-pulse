#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# SPDX-License-Identifier: Apache-2.0
set -euo pipefail

if [[ $# != 1 ]]; then
  echo "Usage: $0 <working directory>" >&2
  exit 2
fi

mkdir -p -- "$1"
work_dir="$(cd -- "$1" && pwd -P)"
pulse_revision=1d6a0ca4629becfce9820e75f067ae3693b592f0
pulse_abi=58
sdk_build_sha256=be4a74fb6f2ab70e70eac79bffa25040f66e4045ead070aecc29112d460dd9cd
llvm_version=22.1.8
llvm_sha256=922f1817a0df7b1489272d18134ee0087a8b068828f87ac63b9861b1a9965888
emsdk_version=4.0.21
emsdk_sha256=af986f9594c68df24a9dc70ba9849eec1e9fbe8ddc2e797d5458cadb58b335b7
jobs="${CMAKE_BUILD_PARALLEL_LEVEL:-4}"
export CMAKE_BUILD_PARALLEL_LEVEL="$jobs"

for program in cmake ninja python3 curl git tar; do
  command -v "$program" >/dev/null || {
    echo "Missing build tool: $program" >&2
    exit 1
  }
done

check_sha() {
  python3 - "$1" "$2" <<'PY'
import hashlib
from pathlib import Path
import sys

path, expected = Path(sys.argv[1]), sys.argv[2]
with path.open("rb") as source:
    actual = hashlib.file_digest(source, "sha256").hexdigest()
if actual != expected:
    raise SystemExit(f"{path} has SHA-256 {actual}, expected {expected}")
PY
}

download() {
  local url="$1" archive="$2" checksum="$3"
  if [[ ! -f "$archive" ]]; then
    curl --fail --show-error --silent --location --retry 3 --output "${archive}.part" "$url"
    check_sha "${archive}.part" "$checksum"
    mv -- "${archive}.part" "$archive"
  fi
  check_sha "$archive" "$checksum"
}

pulse="$work_dir/cudaq-pulse"
if [[ ! -d "$pulse/.git" ]]; then
  git -c init.defaultBranch=main init "$pulse"
fi
if ! git -C "$pulse" rev-parse --verify --quiet HEAD >/dev/null; then
  git -C "$pulse" fetch --depth=1 https://github.com/NVIDIA/cudaq-pulse.git "$pulse_revision"
  git -C "$pulse" checkout --detach FETCH_HEAD
fi
[[ "$(git -C "$pulse" rev-parse HEAD)" == "$pulse_revision" ]] || {
  echo "The cached CUDA-Q Pulse checkout must be at $pulse_revision" >&2
  exit 1
}
if [[ -n "$(git -C "$pulse" status --porcelain --untracked-files=all)" ]]; then
  echo "The cached CUDA-Q Pulse checkout must contain the unmodified SDK source" >&2
  exit 1
fi
sdk_build="$pulse/tools/build-browser-capi.sh"
check_sha "$sdk_build" "$sdk_build_sha256"

llvm_archive="$work_dir/llvm-project-$llvm_version.src.tar.xz"
llvm_source="$work_dir/llvm-project-$llvm_version.src"
download "https://github.com/llvm/llvm-project/releases/download/llvmorg-$llvm_version/$(basename -- "$llvm_archive")" \
  "$llvm_archive" "$llvm_sha256"
if [[ ! -f "$llvm_source/.extracted" ]]; then
  llvm_root="$(basename -- "$llvm_source")"
  tar -xJf "$llvm_archive" -C "$work_dir" "$llvm_root/llvm" "$llvm_root/mlir" "$llvm_root/cmake" "$llvm_root/third-party"
  touch "$llvm_source/.extracted"
fi

# Only the host generators are needed. The WASM archives are built separately by build-browser-capi.sh.
native="$work_dir/native"
cmake -G Ninja -S "$llvm_source/llvm" -B "$native" \
  -DCMAKE_BUILD_TYPE=Release -DLLVM_ENABLE_PROJECTS=mlir -DLLVM_TARGETS_TO_BUILD= \
  -DLLVM_BUILD_TOOLS=OFF -DLLVM_INCLUDE_TESTS=OFF -DLLVM_INCLUDE_EXAMPLES=OFF \
  -DLLVM_INCLUDE_BENCHMARKS=OFF -DLLVM_INCLUDE_DOCS=OFF -DLLVM_ENABLE_BINDINGS=OFF \
  -DLLVM_ENABLE_ZLIB=OFF -DLLVM_ENABLE_ZSTD=OFF -DLLVM_ENABLE_LIBXML2=OFF \
  -DLLVM_ENABLE_LIBEDIT=OFF -DLLVM_ENABLE_LIBPFM=OFF \
  -DMLIR_ENABLE_EXECUTION_ENGINE=OFF -DMLIR_ENABLE_BINDINGS_PYTHON=OFF -DMLIR_INCLUDE_TESTS=OFF
cmake --build "$native" --parallel "$jobs" --target llvm-min-tblgen llvm-tblgen mlir-tblgen mlir-pdll

emsdk_archive="$work_dir/emsdk-$emsdk_version.tar.gz"
emsdk="$work_dir/emsdk-$emsdk_version"
download "https://codeload.github.com/emscripten-core/emsdk/tar.gz/refs/tags/$emsdk_version" "$emsdk_archive" "$emsdk_sha256"
if [[ ! -f "$emsdk/.extracted" ]]; then
  tar -xzf "$emsdk_archive" -C "$work_dir"
  touch "$emsdk/.extracted"
fi
"$emsdk/emsdk" install "$emsdk_version"
"$emsdk/emsdk" activate "$emsdk_version"
set +u
source "$emsdk/emsdk_env.sh"
set -u

bash "$sdk_build" "$llvm_source" "$native/bin" "$work_dir/browser"
install="$work_dir/install"
cmake --install "$work_dir/browser/pulse" --component CudaqPulseCAPI --prefix "$install"
smoke="$install/share/pulse-lab/browser-smoke"
mkdir -p "$smoke"
cp "$pulse/test/CAPI/browser-engine-smoke.mjs" "$pulse"/test/CAPI/browser-*.mlir "$smoke/"
node "$smoke/browser-engine-smoke.mjs" "$install/lib/pulse_engine.mjs"
python3 - "$install/lib" "$pulse_revision" "$pulse_abi" "$sdk_build_sha256" \
  "$llvm_version" "$llvm_sha256" "$emsdk_version" "$emsdk_sha256" <<'PY'
import hashlib
import json
from pathlib import Path
import sys

directory = Path(sys.argv[1])
revision, abi, build_sha, llvm, llvm_sha, emsdk, emsdk_sha = sys.argv[2:]

def checksum(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()

manifest = {
    "format": "cudaq-pulse.lab.browser-engine/2",
    "core_revision": revision,
    "abi": int(abi),
    "sdk_build_sha256": build_sha,
    "llvm": {"version": llvm, "source_sha256": llvm_sha},
    "emsdk": {"version": emsdk, "source_sha256": emsdk_sha},
    "engine": {name: checksum(directory / name) for name in ("pulse_engine.mjs", "pulse_engine.wasm")},
}
(directory / "engine-source.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
PY
printf 'Installed the browser engine and license notices under %s\n' "$install"
