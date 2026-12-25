// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{env, path::PathBuf};

fn main() {
    println!("cargo:rerun-if-env-changed=CUDAQ_PULSE_C_DIR");
    println!("cargo:rerun-if-env-changed=CUDAQ_PULSE_BUILD_DIR");
    println!("cargo:rerun-if-env-changed=CUDAQ_PULSE_SYS_NO_LINK");

    // Rustdoc can describe the Rust API without the native library.
    if matches!(env::var("CUDAQ_PULSE_SYS_NO_LINK").as_deref(), Ok("1")) {
        return;
    }

    let library = match (
        env::var("CARGO_CFG_TARGET_OS").as_deref(),
        env::var("CARGO_CFG_TARGET_ARCH").as_deref(),
    ) {
        (Ok("macos"), Ok("aarch64")) => "libcudaq_pulse_c.dylib",
        (Ok("linux"), Ok("aarch64" | "x86_64")) => "libcudaq_pulse_c.so",
        _ => panic!("CUDA-Q Pulse supports Linux x86_64, Linux aarch64, and macOS aarch64"),
    };
    let build = env::var_os("CUDAQ_PULSE_BUILD_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../build/dev"));
    let dev_lib = build.join("core/capi");
    let candidates = env::var_os("CUDAQ_PULSE_C_DIR")
        .map(|prefix| PathBuf::from(prefix).join("lib"))
        .into_iter()
        .chain([dev_lib]);
    let lib_dir = candidates
        .inspect(|path| println!("cargo:rerun-if-changed={}", path.join(library).display()))
        .find(|path| path.join(library).is_file())
        .and_then(|path| path.canonicalize().ok())
        .unwrap_or_else(|| {
            panic!(
                "Could not find {library}. Set CUDAQ_PULSE_C_DIR to its install prefix or \
                 CUDAQ_PULSE_BUILD_DIR to its CMake build directory. To build it, run these \
                 commands from the repository root:\n\n  \
                 python tools/fetch-mlir-toolchain.py\n  \
                 cmake --preset dev -DCUDAQ_PULSE_BUILD_CAPI=ON && \
                 cmake --build build/dev --target cudaq_pulse_c"
            )
        });

    println!("cargo:rustc-link-search=native={}", lib_dir.display());
    println!("cargo:rustc-link-lib=dylib=cudaq_pulse_c");
    println!("cargo:rustc-link-arg=-Wl,-rpath,{}", lib_dir.display());
    println!("cargo:lib_dir={}", lib_dir.display());
}
