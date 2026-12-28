#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail

if [[ $# != 2 ]]; then
  echo "Usage: $0 <working directory> <local CUDA-Q Pulse Git repository>" >&2
  exit 2
fi
if [[ "$(uname -s)" != Linux || "$(getconf LONG_BIT)" != 32 ]]; then
  echo "Build the browser Rust dependencies in a Linux i686 environment." >&2
  exit 2
fi

pages="$(cd -- "$(dirname -- "$0")" && pwd -P)"
app="$(cd -- "$pages/../.." && pwd -P)"
repository="$(cd -- "$2" && pwd -P)"
mkdir -p -- "$1"
work="$(cd -- "$1" && pwd -P)"
if [[ -e "$work/install" ]]; then
  echo "Choose a working directory without an installed browser compiler." >&2
  exit 2
fi

rust_revision="$(sed -n 's/^RUST_SDK_REVISION = "\([0-9a-f]\{40\}\)"$/\1/p' "$pages/prepare-browser-rust.py")"
if [[ ! "$rust_revision" =~ ^[0-9a-f]{40}$ ]] ||
  ! git -c safe.directory="$repository" -C "$repository" cat-file -e "$rust_revision:rust/cudaq-pulse/Cargo.toml"; then
  echo "Fetch the pinned Rust SDK revision into the local build repository." >&2
  exit 1
fi
rust_version=1.101.0
host=i686-unknown-linux-gnu
target=wasm32-unknown-unknown
inputs="$work/inputs"
python3 "$pages/fetch-browser-rust-inputs.py" --inputs "$inputs"
build="$(mktemp -d "$work/.rust-build.XXXXXX")"
trap 'rm -rf -- "$build"' EXIT

for component in "rustc-$rust_version-$host" "cargo-$rust_version-$host" \
  "rust-std-$rust_version-$host" "rust-std-$rust_version-$target"; do
  tar -xf "$inputs/$component.tar.xz" -C "$build"
done
toolchain="$build/rustc-$rust_version-$host/rustc"
cargo="$build/cargo-$rust_version-$host/cargo/bin/cargo"
ln -s "$build/rust-std-$rust_version-$host/rust-std-$host/lib/rustlib/$host/lib" \
  "$toolchain/lib/rustlib/$host/lib"
ln -s "$build/rust-std-$rust_version-$target/rust-std-$target/lib/rustlib/$target" \
  "$toolchain/lib/rustlib/$target"

sdk="$build/cudaq-pulse"
mkdir -p -- "$sdk"
git -c safe.directory="$repository" -C "$repository" archive "$rust_revision" \
  LICENSE NOTICE THIRD_PARTY_NOTICES rust docs/rust examples/rust \
  core/frontend/cudaq_pulse/controllers/reference/controller.toml \
  core/frontend/cudaq_pulse/quantum_systems/calibrations tests/parity/systems tests/parity/targets \
  | tar -xf - -C "$sdk"
git -c init.defaultBranch=main --git-dir="$build/sdk.git" --work-tree="$sdk" init --quiet
git -C "$sdk" --git-dir="$build/sdk.git" --work-tree="$sdk" apply "$pages/cudaq-pulse-electronics-wasm.patch"

recorder="$build/recorder"
mkdir -p -- "$recorder/src" "$build/cargo-home"
cp -- "$pages/rust-recorder/Cargo.toml" "$pages/rust-recorder/Cargo.lock" "$recorder/"
cp -- "$app/examples/rust-browser-recorder.rs" "$recorder/src/lib.rs"
cp -- "$app/browser-starter/devices/chevron-target.json" "$recorder/target.json"

export CARGO_HOME="$build/cargo-home"
export CARGO_TARGET_DIR="$build/target"
export CARGO_ENCODED_RUSTFLAGS=""
export CUDAQ_PULSE_SYS_NO_LINK=1
export RUSTC="$toolchain/bin/rustc"
export RUSTDOC="$toolchain/bin/rustdoc"
export RUST_MIN_STACK=16777216
export LD_LIBRARY_PATH="$toolchain/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
"$RUSTC" --version --verbose
"$cargo" --version
"$cargo" vendor --locked --versioned-dirs --manifest-path "$recorder/Cargo.toml" "$build/vendor" \
  > "$CARGO_HOME/config.toml"
"$cargo" --config 'profile.release.lto="off"' rustc --offline --locked --release --target "$target" \
  --manifest-path "$recorder/Cargo.toml" -- -C link-arg=--max-memory=67108864

closure="$build/closure"
mkdir -p -- "$closure/wasm" "$closure/host"
cp -- "$CARGO_TARGET_DIR/$target/release/build/"*/*/out/*.rlib "$closure/wasm/"
cp -- "$CARGO_TARGET_DIR/release/build/"*/*/out/*.so "$closure/host/"
tar -cf "$build/dependencies.tar" -C "$closure" .
python3 "$pages/fetch-browser-rust-inputs.py" --inputs "$inputs" \
  --sdk "$sdk" --vendor "$build/vendor" --notices "$build/notices"
python3 "$pages/prepare-browser-rust.py" --inputs "$inputs" --dependencies "$build/dependencies.tar" \
  --notices "$build/notices" --output "$build/install"
mv -- "$build/install" "$work/install"
