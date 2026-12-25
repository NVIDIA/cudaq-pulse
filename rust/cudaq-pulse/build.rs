// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

fn main() {
    // The native dependency supplies the directory Cargo used at link time.
    // Embed it in this crate's executable and test targets as well.
    println!("cargo:rerun-if-env-changed=DEP_CUDAQ_PULSE_C_LIB_DIR");
    println!("cargo:rerun-if-env-changed=CUDAQ_PULSE_SYS_NO_LINK");
    if matches!(std::env::var("CUDAQ_PULSE_SYS_NO_LINK").as_deref(), Ok("1")) {
        return;
    }
    let lib_dir = std::env::var("DEP_CUDAQ_PULSE_C_LIB_DIR")
        .expect("cudaq-pulse-sys did not report its native library directory");
    println!("cargo:rustc-link-arg=-Wl,-rpath,{lib_dir}");
}
