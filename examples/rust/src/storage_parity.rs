// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Read the parity of even, odd and coherent storage states through an ancilla.

use std::f64::consts::{FRAC_PI_2, PI};

use crate::ExampleResult;
use cudaq_pulse::{
    Argument, BuildResult, CompileOptions, NS, Param, SimOptions, Target, compile, kernel,
    simulate, simulate_sweep,
    simulation::{Complex64, CpuProgramOptions},
    system::QuantumSystem,
};
use serde_json::json;

const MODE_LEVELS: usize = 20;
pub const BETA: f64 = 1.5;
const CHI_HZ: f64 = 1e6;

pub fn system() -> ExampleResult<QuantumSystem> {
    Ok(QuantumSystem::from_dict(&json!({
        "format": "cudaq-pulse.system/1",
        "name": "mode-and-ancilla",
        "clock_ghz": 2.0,
        "qudits": [
            {"index": 0, "label": "storage", "frequency_hz": 4.0e9,
             "t1_us": 0.0, "t2_star_us": 0.0,
             "drive": {"kind": "microwave", "amplitude_scale_rad_per_ns": 1.0}},
            {"index": 1, "label": "ancilla", "frequency_hz": 5.0e9,
             "t1_us": 0.0, "t2_star_us": 0.0, "anharmonicity_hz": -200.0e6,
             "drive": {"kind": "microwave", "amplitude_scale_rad_per_ns": 1.0}},
        ],
        "residual_zz": [{"qudits": [0, 1], "rate_hz": CHI_HZ}],
        "model": {"kind": "oscillator", "levels": {"0": MODE_LEVELS, "1": 2}},
    }))?)
}

fn storage_state(keep: impl Fn(usize) -> bool) -> [Complex64; 2 * MODE_LEVELS] {
    // With the ancilla in its ground state, only the first storage block is occupied.
    let mut state = [Complex64::default(); 2 * MODE_LEVELS];
    let mut coefficient = 1.0;
    for (number, value) in state[..MODE_LEVELS].iter_mut().enumerate() {
        if keep(number) {
            value.real = coefficient;
        }
        coefficient *= BETA / ((number + 1) as f64).sqrt();
    }
    let norm = state
        .iter()
        .map(|value| value.real.powi(2))
        .sum::<f64>()
        .sqrt();
    for value in &mut state {
        value.real /= norm;
    }
    state
}

pub const PARITY_STATES: [&str; 3] = ["even cat", "odd cat", "coherent"];

#[kernel(helper)]
pub fn parity_sequence(mode: i64, aux: i64) -> BuildResult<()> {
    let quarter_ns = 20.0;
    let storage = qudit(mode)?;
    let ancilla = qudit(aux)?;
    let mut storage_drive = drive_line(&storage)?;
    let mut ancilla_drive = drive_line(&ancilla)?;
    let mut readout_line = readout_line(&ancilla)?;
    let quarter = square(NS.checked_scale(quarter_ns)?, FRAC_PI_2 / quarter_ns)?;
    drive(&mut ancilla_drive, quarter)?;
    wait(&mut ancilla_drive, NS.checked_scale(480.0)?)?;
    drive(&mut ancilla_drive, quarter)?;
    sync(&mut ancilla_drive, &mut readout_line, &mut storage_drive)?;
    let probe = square(NS.checked_scale(200.0)?, 0.05)?;
    readout(&mut readout_line, probe)?;
    Ok(())
}

pub fn read_parity(system: &QuantumSystem, target: &Target) -> ExampleResult<[f64; 3]> {
    #[kernel]
    fn parity() -> BuildResult<()> {
        inline(parity_sequence(0, 1))
    }
    let scheduled = compile(&parity(target)?, &CompileOptions::default())?.lower(&[])?;
    let program = CpuProgramOptions {
        modes: &[0, 1],
        level_counts: &[MODE_LEVELS as i64, 2],
        anharmonicity_hz: &[0.0, -200.0e6],
        drive_scale_rad_per_ns: &[1.0, 1.0],
        residual_zz: system.residual_zz(),
        ..CpuProgramOptions::default()
    };
    // Keeping one parity of the coherent state's amplitudes prepares the corresponding cat.
    let states = [
        storage_state(|number| number % 2 == 0),
        storage_state(|number| number % 2 == 1),
        storage_state(|_| true),
    ];
    let mut read_one = [0.0; 3];
    for (initial, probability) in states.into_iter().zip(&mut read_one) {
        let result = simulate(
            &scheduled,
            &SimOptions {
                program,
                initial_state_vector: Some(&initial),
                dt_ns: Some(0.05),
                ..SimOptions::default()
            },
        )?;
        assert_eq!(result.density.dimension(), 2 * MODE_LEVELS);
        assert_eq!(result.measurements.len(), 1);
        assert_eq!(result.measurements[0].qudit, 1);
        *probability = result
            .branches
            .iter()
            .filter(|branch| branch.levels == [1])
            .map(|branch| branch.probability)
            .sum();
    }
    Ok(read_one)
}

pub fn turn_storage_tone(target: &Target) -> ExampleResult<[(f64, f64); 2]> {
    #[kernel]
    fn there_and_back() -> BuildResult<()> {
        let turn = Param::<f64>::new(0, "turn");
        let storage = qudit(0)?;
        let mut line = drive_line(&storage)?;
        let push = square(NS.checked_scale(20.0)?, 2.0 * BETA / 20.0)?;
        drive(&mut line, push)?;
        shift_phase(line.tone(), turn.expr())?;
        drive(&mut line, push)
    }
    let compiled = compile(&there_and_back(target)?, &CompileOptions::default())?;
    let turns = [0.0, PI];
    let pushed = simulate_sweep(
        &compiled,
        &[turns.len()],
        turns.map(|turn| [Argument::Float(turn)]),
        &SimOptions {
            program: CpuProgramOptions {
                modes: &[0],
                level_counts: &[40],
                drive_scale_rad_per_ns: &[1.0],
                ..CpuProgramOptions::default()
            },
            dt_ns: Some(0.05),
            ..SimOptions::default()
        },
    )?;
    let mut reports = [(0.0, 0.0); 2];
    for ((turn, result), report) in turns.into_iter().zip(pushed.members()).zip(&mut reports) {
        let populations = result.level_populations(0).expect("one simulated mode");
        let photons = populations
            .iter()
            .enumerate()
            .map(|(level, population)| level as f64 * population)
            .sum::<f64>();
        *report = (turn, photons);
    }
    Ok(reports)
}
