// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Compare an exchange-coupled storage Ramsey against the dressed energies.

use std::f64::consts::{PI, TAU};

use cudaq_pulse::{
    CompileOptions, Kernel, NS, compile,
    simulation::{Complex64, CpuProgramOptions, SimOptions, simulate},
    system::{Coupling, QuantumSystem},
};
use cudaq_pulse_examples::ExampleResult;
use serde_json::json;

const ANCILLA_HZ: f64 = 6.0e9;
const ALPHA_HZ: f64 = -250.0e6;
const MODE_HZ: f64 = 7.0e9;
const EXCHANGE_HZ: f64 = 80.0e6;
const ANCILLA_LEVELS: usize = 5;
const MODE_LEVELS: usize = 12;
const DIMENSION: usize = ANCILLA_LEVELS * MODE_LEVELS;
const WAIT_NS: f64 = 500.0;

fn exact_shift() -> f64 {
    // Exchange preserves total excitation. The single-excitation eigenvalues
    // sum to the two bare frequencies. The middle two-excitation eigenvalue
    // gives E11, between the bare |2,0> and |0,2> energies. Work in Hz relative
    // to the bare |1,1> energy, so its eigenvalue shift is already chi.
    let detuning = ANCILLA_HZ - MODE_HZ;
    let below = detuning + ALPHA_HZ;
    let above = -detuning;
    let adjacent_squared = 2.0 * EXCHANGE_HZ.powi(2);
    let (mut low, mut high) = (below, above);
    for _ in 0..64 {
        let middle = low.midpoint(high);
        if middle == low || middle == high {
            break;
        }
        let secular = middle - adjacent_squared * (1.0 / (middle - below) + 1.0 / (middle - above));
        if secular > 0.0 {
            high = middle;
        } else {
            low = middle;
        }
    }
    low.midpoint(high)
}

fn main() -> ExampleResult {
    let couplings = [Coupling {
        qudits: [0, 1],
        strength_hz: Some(EXCHANGE_HZ),
        calibrations: Vec::new(),
    }];
    let system = QuantumSystem::from_dict(&json!({
        "format": "cudaq-pulse.system/1",
        "name": "transmon-and-mode",
        "clock_ghz": 2.0,
        "qudits": [
            {
                "index": 0, "label": "ancilla", "frequency_hz": ANCILLA_HZ,
                "anharmonicity_hz": ALPHA_HZ, "t1_us": 0.0, "t2_star_us": 0.0,
                "drive": {"kind": "microwave", "amplitude_scale_rad_per_ns": 1.0},
            },
            {
                "index": 1, "label": "mode", "frequency_hz": MODE_HZ,
                "t1_us": 0.0, "t2_star_us": 0.0,
                "drive": {"kind": "microwave", "amplitude_scale_rad_per_ns": 1.0},
            },
        ],
        "couplings": [{"qudits": couplings[0].qudits, "strength_hz": couplings[0].strength_hz}],
        "model": {"kind": "oscillator", "levels": {"0": ANCILLA_LEVELS, "1": MODE_LEVELS}},
    }))?;
    let target = system.target()?;
    let kernel = Kernel::new("idle", &target, |builder| {
        let ancilla = builder.qudit(0)?;
        let mode = builder.qudit(1)?;
        for qudit in [ancilla, mode] {
            let mut drive = builder.drive_line(&qudit)?;
            builder.wait(&mut drive, NS.checked_scale(WAIT_NS)?)?;
        }
        Ok(())
    })?;
    let program = compile(&kernel, &CompileOptions::default())?.lower(&[])?;
    assert_eq!(program.duration()?.as_nanoseconds(), WAIT_NS);

    let exact = exact_shift();
    let detuning = ANCILLA_HZ - MODE_HZ;
    let perturbative = 2.0 * EXCHANGE_HZ.powi(2) * ALPHA_HZ / (detuning * (detuning + ALPHA_HZ));
    assert!((perturbative / exact - 1.0).abs() < 0.03);
    println!("chi, exact energies: {:.4} MHz", exact / 1e6);
    println!("chi, formula:        {:.4} MHz", perturbative / 1e6);

    let mut phases = [0.0; 2];
    for (level, phase) in phases.iter_mut().enumerate() {
        // Carrier 0 (ancilla) is the least significant digit.
        let mut state = [Complex64::default(); DIMENSION];
        state[level].real = std::f64::consts::FRAC_1_SQRT_2;
        state[level + ANCILLA_LEVELS].real = std::f64::consts::FRAC_1_SQRT_2;
        let result = simulate(
            &program,
            &SimOptions {
                program: CpuProgramOptions {
                    modes: &[0, 1],
                    level_counts: &[ANCILLA_LEVELS as i64, MODE_LEVELS as i64],
                    anharmonicity_hz: &[ALPHA_HZ, 0.0],
                    qudit_frequency_hz: &[ANCILLA_HZ, MODE_HZ],
                    couplings: &couplings,
                    ..Default::default()
                },
                initial_state_vector: Some(&state),
                dt_ns: Some(0.025),
                ..Default::default()
            },
        )?;
        let coherence = result.density.density()[level * DIMENSION + level + ANCILLA_LEVELS];
        *phase = coherence.imaginary.atan2(coherence.real);
    }
    let conditional = (phases[1] - phases[0] + PI).rem_euclid(TAU) - PI;
    let window = TAU * WAIT_NS * 1e-9;
    let turns = ((window * exact - conditional) / TAU).round();
    let measured = (conditional + TAU * turns) / window;
    println!("chi, simulated Ramsey: {:.4} MHz", measured / 1e6);
    assert!((measured / exact - 1.0).abs() < 1e-3);
    Ok(())
}
