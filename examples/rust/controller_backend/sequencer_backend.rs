// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Compile active reset into sequencer instructions and dry-run two shots.

use cudaq_pulse::backends::Backend;
use cudaq_pulse_examples::{
    ExampleResult,
    backend_examples::{demo, sequencer::SequencerBackend, validate_sequencer},
};

fn main() -> ExampleResult {
    let backend = SequencerBackend::default();
    let program = demo(&backend, true)?;
    let listing = backend.emit(&program)?;
    println!("{}", listing.text());
    let shots = backend.run(&listing, 2)?;
    assert_eq!(shots.len(), 2);
    assert!(
        shots
            .iter()
            .all(|shot| shot.len() == 1 && shot.get("m2") == Some(&0))
    );
    println!("{shots:?}");
    println!("{}", validate_sequencer(&backend, &listing)?);
    Ok(())
}
