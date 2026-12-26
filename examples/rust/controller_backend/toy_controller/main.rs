// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Register a toy controller, then compile, emit, and replay its instructions.

use std::sync::Arc;

use cudaq_pulse::backends::{Backend, BackendError, BackendRegistry};
use cudaq_pulse_examples::{
    ExampleResult,
    backend_examples::{demo, toy::ToyBackend},
};

fn main() -> ExampleResult {
    let backends = BackendRegistry::default();
    backends.register("toy", || Ok(ToyBackend { qudits: 8 }))?;
    assert_eq!(backends.available(), ["toy"]);
    let backend = backends.get("toy")?;
    assert!(Arc::ptr_eq(&backend, &backends.get("toy")?));

    let program = demo(backend.as_ref(), false)?;
    let artifact = backend.emit(&program)?;
    let result = backend.run(&artifact, 2)?;
    let output = format!("{artifact}{result}\n");
    let (_, expected) = include_str!("../../../../tests/parity/toy_controller_output.txt")
        .split_once("\n\n")
        .ok_or("missing Python oracle header")?;
    assert_eq!(output, expected);
    print!("{output}");

    backends.unregister("toy");
    assert!(matches!(
        backends.get("toy"),
        Err(BackendError::NotFound(_))
    ));
    Ok(())
}
