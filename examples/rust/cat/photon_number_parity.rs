// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Read the parity of even, odd and coherent storage states through an ancilla.

use std::f64::consts::{FRAC_PI_2, PI};

use cudaq_pulse::{
    Argument, CompileOptions, Kernel, NS, Param, SimOptions, Target, compile, simulate,
    simulate_sweep,
    simulation::{Complex64, CpuProgramOptions},
    system::QuantumSystem,
};
use cudaq_pulse_examples::ExampleResult;
use serde_json::json;

const MODE_LEVELS: usize = 20;
const BETA: f64 = 1.5;
const CHI_HZ: f64 = 1e6;

fn system() -> ExampleResult<QuantumSystem> {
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

fn read_parity(system: &QuantumSystem, target: &Target) -> ExampleResult {
    let quarter_ns = 20.0;
    let parity = Kernel::new("parity", target, |builder| {
        let storage = builder.qudit(0)?;
        let ancilla = builder.qudit(1)?;
        let mut storage_drive = builder.drive_line(&storage)?;
        let mut ancilla_drive = builder.drive_line(&ancilla)?;
        let mut readout = builder.readout_line(&ancilla)?;
        let quarter = builder.square(NS.checked_scale(quarter_ns)?, FRAC_PI_2 / quarter_ns)?;
        builder.drive(&mut ancilla_drive, quarter)?;
        builder.wait(&mut ancilla_drive, NS.checked_scale(480.0)?)?;
        builder.drive(&mut ancilla_drive, quarter)?;
        builder.sync(&mut [
            (&mut ancilla_drive).into(),
            (&mut readout).into(),
            (&mut storage_drive).into(),
        ])?;
        let probe = builder.square(NS.checked_scale(200.0)?, 0.05)?;
        builder.readout(&mut readout, probe)?;
        Ok(())
    })?;
    let scheduled = compile(&parity, &CompileOptions::default())?.lower(&[])?;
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
        ("even cat", storage_state(|number| number % 2 == 0)),
        ("odd cat", storage_state(|number| number % 2 == 1)),
        ("coherent", storage_state(|_| true)),
    ];
    let mut read_one = [0.0; 3];
    for ((name, initial), probability) in states.into_iter().zip(&mut read_one) {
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
    Ok(())
}

fn turn_storage_tone(target: &Target) -> ExampleResult {
    let turn = Param::<f64>::new(0, "turn");
    let kernel = Kernel::new("there_and_back", target, |builder| {
        let storage = builder.qudit(0)?;
        let mut drive = builder.drive_line(&storage)?;
        let push = builder.square(NS.checked_scale(20.0)?, 2.0 * BETA / 20.0)?;
        builder.drive(&mut drive, push)?;
        builder.shift_phase(drive.tone(), turn.expr())?;
        builder.drive(&mut drive, push)
    })?;
    let compiled = compile(&kernel, &CompileOptions::default())?;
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
    for ((turn, result), expected) in turns.into_iter().zip(pushed.members()).zip([9.0, 0.0]) {
        let populations = result.level_populations(0).expect("one simulated mode");
        let photons = populations
            .iter()
            .enumerate()
            .map(|(level, population)| level as f64 * population)
            .sum::<f64>();
        println!("tone turned by {turn:.4} rad: mean photon number {photons:.6}");
        assert!((photons - expected).abs() < 1e-9);
    }
    Ok(())
}

fn main() -> ExampleResult {
    let system = system()?;
    let target = system.target()?;
    read_parity(&system, &target)?;
    turn_storage_tone(&target)
}
