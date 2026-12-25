// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Read the parity of even, odd and coherent storage states through an ancilla.

use cudaq_pulse_examples::{
    ExampleResult,
    storage_parity::{BETA, PARITY_STATES, read_parity, system, turn_storage_tone},
};

fn main() -> ExampleResult {
    let system = system()?;
    let target = system.target()?;
    let read_one = read_parity(&system, &target)?;
    for (name, probability) in PARITY_STATES.into_iter().zip(read_one) {
        println!("{name:9}: P(ancilla reads 1) = {probability:.4}");
    }
    let [even, odd, coherent] = read_one;
    assert!(even > 0.99);
    assert!(odd < 0.01);
    assert!((coherent - (1.0 + (-2.0 * BETA.powi(2)).exp()) / 2.0).abs() < 0.01);
    // Exact branch probabilities from examples/cat/photon_number_parity.py.
    let python = [
        0.997_730_372_018_780_3,
        0.002_058_664_447_423_463,
        0.505_424_975_009_206_8,
    ];
    for (actual, reference) in read_one.into_iter().zip(python) {
        assert!(
            (actual - reference).abs() < 1e-9,
            "Rust {actual}, Python {reference}"
        );
    }

    for ((turn, photons), expected) in turn_storage_tone(&target)?.into_iter().zip([9.0, 0.0]) {
        println!("tone turned by {turn:.4} rad: mean photon number {photons:.6}");
        assert!((photons - expected).abs() < 1e-9);
    }
    Ok(())
}
