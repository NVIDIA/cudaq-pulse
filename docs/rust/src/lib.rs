// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Output markers for the Rust examples included in the CUDA-Q Pulse docs.

/// Marks the start of a region when the documentation test harness runs it.
pub fn region(name: &str) {
    if std::env::var_os("CUDAQ_PULSE_DOCS_REGIONS").is_some() {
        println!("\x1e{name}");
    }
}

// Supply the C library path to this package's executable examples.
use cudaq_pulse_sys as _;
