// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cudaq_pulse::{
    Target,
    simulation::{Complex64, DensityResult},
    system::QuantumSystem,
};
use cudaq_pulse_examples::ExampleResult;
use serde_json::json;

pub(super) const LEVELS: usize = 30;
pub(super) const CPU_TOLERANCE: f64 = 1e-9;

pub(super) fn target(name: &str, t1_us: f64) -> ExampleResult<Target> {
    let system = QuantumSystem::from_dict(&json!({
        "format": "cudaq-pulse.system/1",
        "name": name,
        "clock_ghz": 2.0,
        "qudits": [{
            "index": 0,
            "label": "storage",
            "frequency_hz": 4.0e9,
            "t1_us": t1_us,
            "t2_star_us": 2.0 * t1_us,
            "drive": {"kind": "microwave", "amplitude_scale_rad_per_ns": 1.0},
        }],
        "model": {"kind": "oscillator", "levels": {"0": LEVELS}},
    }))?;
    Ok(system.target()?)
}

/// Mean photon number, mean lowering-operator value, and purity.
pub(super) fn observables(density: &DensityResult) -> (f64, Complex64, f64) {
    let levels = density.dimension();
    let entries = density.density();
    let mut mean = 0.0;
    let mut amplitude = Complex64::default();
    for level in 1..levels {
        mean += level as f64 * entries[level * (levels + 1)].real;
        // The lowering operator takes |n> to sqrt(n)|n - 1>.
        let coherence = entries[level * levels + level - 1];
        let weight = (level as f64).sqrt();
        amplitude.real += weight * coherence.real;
        amplitude.imaginary += weight * coherence.imaginary;
    }
    let purity = entries
        .iter()
        .map(|entry| entry.real.powi(2) + entry.imaginary.powi(2))
        .sum();
    (mean, amplitude, purity)
}
