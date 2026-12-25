// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Compile a drive and readout, then emit and replay text instructions.

use cudaq_pulse::backends::Backend;
use cudaq_pulse_examples::{
    ExampleResult,
    backend_examples::{demo, text::TextBackend, validate_text},
};

fn main() -> ExampleResult {
    let backend = TextBackend;
    let program = demo(&backend, false)?;
    let artifact = backend.emit(&program)?;
    for shot in backend.run(&artifact, 1)? {
        for instruction in shot {
            println!("{instruction}");
        }
    }
    println!("{}", validate_text(&backend, &artifact)?);
    Ok(())
}
