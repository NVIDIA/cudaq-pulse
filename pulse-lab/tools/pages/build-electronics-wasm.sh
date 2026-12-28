#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail

if [[ $# -lt 1 || $# -gt 2 ]]; then
  echo "Usage: $0 <working directory> [local CUDA-Q Pulse Git repository]" >&2
  exit 2
fi

script_dir="$(cd -- "$(dirname -- "$0")" && pwd -P)"
mkdir -p -- "$1"
work_dir="$(cd -- "$1" && pwd -P)"
install="$work_dir/install"
if [[ -e "$install" || -L "$install" ]]; then
  echo "Choose a working directory without an electronics install." >&2
  exit 2
fi

rust_revision="$(sed -n 's/^RUST_SDK_REVISION = "\([0-9a-f]\{40\}\)"$/\1/p' "$script_dir/prepare-browser-rust.py")"
rust_version=1.101.0
target=wasm32-unknown-unknown
[[ "$rust_revision" =~ ^[0-9a-f]{40}$ ]] || {
  echo "The browser Rust runtime must declare a pinned CUDA-Q Pulse Rust SDK revision." >&2
  exit 1
}
rustc_version="$("${RUSTC:-rustc}" --version)"
cargo_version="$(cargo --version)"
if [[ "$rustc_version" != "rustc $rust_version "* || "$cargo_version" != "cargo $rust_version "* ]]; then
  echo "Build control electronics with Rust and Cargo $rust_version and the $target target." >&2
  exit 1
fi

export CARGO_HOME="${CARGO_HOME:-$work_dir/cargo-home}"
mkdir -p -- "$CARGO_HOME"
CARGO_HOME="$(cd -- "$CARGO_HOME" && pwd -P)"
build="$(mktemp -d "$work_dir/.electronics-build.XXXXXX")"
trap 'rm -rf -- "$build"' EXIT

if [[ $# == 2 ]]; then
  repository="$(cd -- "$2" && pwd -P)"
else
  repository="$build/repository"
  git -c init.defaultBranch=main init --quiet "$repository"
  git -C "$repository" fetch --depth=1 https://github.com/NVIDIA/cudaq-pulse.git "$rust_revision"
fi
git -C "$repository" cat-file -e "$rust_revision:rust/cudaq-pulse/Cargo.toml"
sdk="$build/cudaq-pulse"
mkdir -p -- "$sdk"
# Keep the Rust workspace members and the data embedded by the SDK's device models.
git -C "$repository" archive "$rust_revision" LICENSE NOTICE rust docs/rust examples/rust \
  core/frontend/cudaq_pulse/controllers/reference/controller.toml \
  core/frontend/cudaq_pulse/quantum_systems/calibrations tests/parity/systems tests/parity/targets \
  | tar -xf - -C "$sdk"

patch="$build/cudaq-pulse-electronics-wasm.patch"
cp -- "$script_dir/cudaq-pulse-electronics-wasm.patch" "$patch"
# Resolve patch paths against the archive even inside an enclosing checkout.
git -c init.defaultBranch=main --git-dir="$build/sdk.git" --work-tree="$sdk" init --quiet
git -C "$sdk" --git-dir="$build/sdk.git" --work-tree="$sdk" apply "$patch"
addon="$build/electronics-wasm"
mkdir -p -- "$addon"
cp -R -- "$script_dir/electronics-wasm/src" "$addon/src"
cp -R -- "$script_dir/electronics-wasm/licenses" "$addon/licenses"
cp -- "$script_dir/electronics-wasm/Cargo.toml" "$script_dir/electronics-wasm/Cargo.lock" "$addon/"

export CUDAQ_PULSE_SYS_NO_LINK=1
export CARGO_TARGET_DIR="$build/target"
export CARGO_ENCODED_RUSTFLAGS=""
export PULSE_ELECTRONICS_WASM_BUILD="$build"
if [[ -n "${PULSE_ELECTRONICS_WASM_SYSROOT:-}" ]]; then
  PULSE_ELECTRONICS_WASM_SYSROOT="$(cd -- "$PULSE_ELECTRONICS_WASM_SYSROOT" && pwd -P)"
fi
export PULSE_ELECTRONICS_WASM_SYSROOT="${PULSE_ELECTRONICS_WASM_SYSROOT:-}"

# Cargo puts absolute paths into local crate disambiguators and hashes remapping
# flags into dependency metadata. Remap only at rustc and keep Cargo's filenames.
export RUSTC_WRAPPER="$build/electronics-rustc"
cat > "$RUSTC_WRAPPER" <<'SH'
#!/usr/bin/env bash
set -euo pipefail

compiler="$1"
shift
crate=""
target=""
previous=""
for arg in "$@"; do
  case "$previous" in
    --crate-name) crate="$arg" ;;
    --target) target="$arg" ;;
  esac
  previous="$arg"
done
if [[ "$target" == wasm32-unknown-unknown ]]; then
  flags=()
  for arg in "$@"; do
    case "$crate:$arg" in
      cudaq_pulse:metadata=*|cudaq_pulse_sys:metadata=*|pulse_lab_electronics:metadata=*)
        arg="metadata=pulse_lab_wasm_${crate}"
        ;;
    esac
    flags+=("$arg")
  done
  set -- "${flags[@]}" "--remap-path-prefix=$PULSE_ELECTRONICS_WASM_BUILD=/pulse-lab-electronics" \
    "--remap-path-prefix=$CARGO_HOME=/cargo-home"
  if [[ -n "$PULSE_ELECTRONICS_WASM_SYSROOT" ]]; then
    set -- "$@" "--sysroot=$PULSE_ELECTRONICS_WASM_SYSROOT"
  fi
fi
exec "$compiler" "$@"
SH
chmod +x "$RUSTC_WRAPPER"
cargo build --locked --release --target "$target" --manifest-path "$addon/Cargo.toml"
cargo metadata --locked --format-version 1 --filter-platform "$target" \
  --manifest-path "$addon/Cargo.toml" > "$build/dependencies.json"

staging="$build/install"
mkdir -p -- "$staging/lib"
cp -- "$CARGO_TARGET_DIR/$target/release/pulse_lab_electronics.wasm" "$staging/lib/pulse_electronics.wasm"
node "$script_dir/check-electronics-wasm.mjs" "$staging/lib/pulse_electronics.wasm"
python3 - "$staging" "$addon" "$sdk" "$patch" "$build/dependencies.json" \
  "$script_dir/build-electronics-wasm.sh" "$rust_revision" "$rustc_version" "$target" <<'PY'
import hashlib
import json
from pathlib import Path
import re
import shutil
import sys

install, addon, sdk, patch, dependencies, build_script = map(Path, sys.argv[1:7])
revision, rustc, target = sys.argv[7:]


def checksum(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


source = [addon / "Cargo.toml", addon / "Cargo.lock", *sorted((addon / "src").rglob("*.rs"))]
library = install / "lib"
manifest = {
    "format": "cudaq-pulse.lab.electronics-engine/1",
    "core_revision": revision,
    "sdk_patch_sha256": checksum(patch),
    "build_script_sha256": checksum(build_script),
    "rustc": rustc,
    "target": target,
    "source_sha256": {path.relative_to(addon).as_posix(): checksum(path) for path in source},
    "wasm_sha256": checksum(library / "pulse_electronics.wasm"),
}
(library / "electronics-source.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

notices = install / "share" / "licenses" / "pulse-electronics"
sdk_notices = notices / "cudaq-pulse"
sdk_notices.mkdir(parents=True)
for name in ("LICENSE", "NOTICE"):
    shutil.copyfile(sdk / name, sdk_notices / name)
rust_version = rustc.split()[1]
rust_notices = addon / "licenses" / f"rust-std-{rust_version}"
rust_destination = notices / rust_notices.name
shutil.copytree(rust_notices, rust_destination)
inventory = [{
    "name": "rust-std",
    "version": rust_version,
    "license": "MIT OR Apache-2.0",
    "notices": [(Path(rust_destination.name) / path.name).as_posix() for path in sorted(rust_notices.iterdir())],
}]
for package in sorted(json.loads(dependencies.read_bytes())["packages"], key=lambda item: (item["name"], item["version"])):
    if not package["source"]:
        continue
    package_dir = Path(package["manifest_path"]).parent
    destination = notices / f"{package['name']}-{package['version']}"
    files = set(path for path in package_dir.iterdir()
                if path.is_file() and re.match(r"^(?:licen[cs]e|notice|copying|copyright)", path.name, re.I))
    if package["license_file"]:
        files.add(package_dir / package["license_file"])
    if not files:
        raise SystemExit(f"Missing Rust dependency notices for {package['name']}.")
    destination.mkdir()
    for path in sorted(files):
        shutil.copyfile(path, destination / path.name)
    inventory.append({
        "name": package["name"],
        "version": package["version"],
        "license": package["license"],
        "notices": [str((destination / path.name).relative_to(notices)) for path in sorted(files)],
    })
(notices / "index.json").write_text(json.dumps(inventory, indent=2) + "\n", encoding="utf-8")
PY
mv -- "$staging" "$install"
printf 'Installed the control electronics WebAssembly module and notices under %s\n' "$install"
