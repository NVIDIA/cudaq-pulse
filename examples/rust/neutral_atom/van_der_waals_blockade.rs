// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Drive two atoms with one global laser and compare their Rydberg populations
//! to the Hamiltonian of a pair coupled through a van der Waals interaction.

use std::f64::consts::SQRT_2;

use cudaq_pulse_examples::{
    ExampleResult,
    van_der_waals_blockade::{C6_HZ_UM6, RABI_HZ, collective_rate, pair_targets, sample_pairs},
};

fn main() -> ExampleResult {
    let [near, far] = pair_targets()?;
    let radius = (C6_HZ_UM6 / RABI_HZ).powf(1.0 / 6.0);
    println!("blockade radius at {} MHz: {radius:.2} um", RABI_HZ / 1e6);
    for (distance, rate_hz, one, both) in sample_pairs([&near, &far])? {
        println!(
            "{distance:4.1} um (V = {:9.4} MHz): one excited {one:.3}, both {both:.4}",
            rate_hz / 1e6
        );
    }
    let ratio = collective_rate(&near)?;
    println!("collective rate / one atom's rate: {ratio:.4} (sqrt(2) = {SQRT_2:.4})");
    Ok(())
}
