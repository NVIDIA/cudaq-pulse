// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::f64::consts::{FRAC_1_SQRT_2, FRAC_PI_2, PI, TAU};

use cudaq_pulse::{
    Argument, BuildResult, CompileOptions, Kernel, NS, Param, SimOptions, Target, compile,
    simulate, simulate_sweep,
    simulation::{Complex64, CpuProgramOptions, DensityResult},
    system::{Coupling, QuantumSystem},
};
use serde_json::json;

const LEVELS: usize = 30;
const FREQUENCY_HZ: f64 = 4.0e9;
const RATE: f64 = 0.1;
const LENGTH_NS: f64 = 40.0;
const TOLERANCE: f64 = 1e-9;

// [docs:target]
fn storage_target(t1_us: f64) -> Result<Target, Box<dyn std::error::Error>> {
    let system = QuantumSystem::from_dict(&json!({
        "format": "cudaq-pulse.system/1",
        "name": "storage-mode",
        "clock_ghz": 2.0,
        "qudits": [{
            "index": 0, "label": "storage", "frequency_hz": FREQUENCY_HZ,
            "t1_us": t1_us, "t2_star_us": 2.0 * t1_us,
            "drive": {"kind": "microwave", "amplitude_scale_rad_per_ns": 1.0},
        }],
        "model": {"kind": "oscillator", "levels": {"0": LEVELS}},
    }))?;
    Ok(system.target()?)
}
// [/docs:target]

fn displacement(target: &Target, count: bool) -> BuildResult<Kernel<'_>> {
    Kernel::new("displacement", target, |builder| {
        let mode = builder.qudit(0)?;
        let mut drive = builder.drive_line(&mode)?;
        let pulse = builder.square(NS.checked_scale(LENGTH_NS)?, RATE)?;
        builder.drive(&mut drive, pulse)?;
        if count {
            let mut readout = builder.readout_line(&mode)?;
            builder.sync(&mut [(&mut drive).into(), (&mut readout).into()])?;
            let readout_pulse = builder.square(NS.checked_scale(200.0)?, 0.05)?;
            builder.readout(&mut readout, readout_pulse)?;
        }
        Ok(())
    })
}

fn observables(state: &DensityResult) -> (f64, Complex64, f64) {
    let dimension = state.dimension();
    let entries = state.density();
    let mut mean = 0.0;
    let mut amplitude = Complex64::default();
    for level in 1..dimension {
        mean += level as f64 * entries[level * (dimension + 1)].real;
        let coherence = entries[level * dimension + level - 1];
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

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let target = storage_target(0.0)?;
    docs_snippets::region("target");
    println!("Storage mode with {LEVELS} levels");
    let energy_hz = [0.0, 1.0, 2.0, 3.0].map(|level| level * FREQUENCY_HZ);
    println!("{energy_hz:?}");

    // [docs:displace]
    docs_snippets::region("displace"); // docs:hide
    let physics = SimOptions {
        program: CpuProgramOptions {
            modes: &[0],
            level_counts: &[LEVELS as i64],
            drive_scale_rad_per_ns: &[1.0],
            ..CpuProgramOptions::default()
        },
        dt_ns: Some(0.1),
        ..SimOptions::default()
    };
    let displace =
        compile(&displacement(&target, false)?, &CompileOptions::default())?.lower(&[])?;
    let result = simulate(&displace, &physics)?;
    let (mean, amplitude, purity) = observables(&result.density);
    let expected_mean = (RATE * LENGTH_NS / 2.0).powi(2);
    println!("mean photon number {mean:.6} (|beta|^2 = {expected_mean})");
    println!(
        "<a> = {:.6} {:+.6}i (beta = -2i)",
        amplitude.real, amplitude.imaginary
    );
    println!("purity {purity:.9}");
    // [/docs:displace]
    assert!((mean - expected_mean).abs() < TOLERANCE);
    assert!(amplitude.real.hypot(amplitude.imaginary + 2.0) < TOLERANCE);
    assert!((purity - 1.0).abs() < TOLERANCE);

    // [docs:count]
    docs_snippets::region("count"); // docs:hide
    let count = compile(&displacement(&target, true)?, &CompileOptions::default())?.lower(&[])?;
    let counted = simulate(
        &count,
        &SimOptions {
            shots_count: Some(2000),
            seed: Some(11),
            ..physics
        },
    )?;
    let mut probabilities = [0.0; LEVELS];
    for branch in &counted.branches {
        probabilities[usize::try_from(branch.levels[0])?] = branch.probability;
    }
    let mut poisson = (-expected_mean).exp();
    for (level, probability) in probabilities.into_iter().enumerate() {
        assert!((probability - poisson).abs() < TOLERANCE);
        if level < 8 {
            println!("n = {level}: probability {probability:.4}, Poisson {poisson:.4}");
        }
        poisson *= expected_mean / (level + 1) as f64;
    }
    let shots = counted.records.ok_or("missing photon counts")?;
    let shots_mean = shots.iter().map(|row| row[0] as f64).sum::<f64>() / shots.len() as f64;
    println!("mean of {} shots {shots_mean:.3}", shots.len());
    // [/docs:count]
    assert!((shots_mean - expected_mean).abs() < 0.2);

    // [docs:loss_target]
    docs_snippets::region("loss_target"); // docs:hide
    let t1_us = 1.0;
    let lossy = storage_target(t1_us)?;
    // [/docs:loss_target]

    // [docs:coherent_state]
    docs_snippets::region("coherent_state"); // docs:hide
    let beta = 2.0_f64;
    let mut initial = [Complex64::default(); LEVELS];
    initial[0].real = 1.0;
    for level in 1..LEVELS {
        initial[level].real = initial[level - 1].real * beta / (level as f64).sqrt();
    }
    let norm = initial
        .iter()
        .map(|value| value.real.powi(2))
        .sum::<f64>()
        .sqrt();
    for value in &mut initial {
        value.real /= norm;
    }
    // [/docs:coherent_state]

    // [docs:idle]
    docs_snippets::region("idle"); // docs:hide
    let wait_cycles = Param::<i64>::new(0, "wait_cycles");
    let idle = Kernel::new("idle_mode", &lossy, |builder| {
        let mode = builder.qudit(0)?;
        let mut drive = builder.drive_line(&mode)?;
        builder.wait(&mut drive, wait_cycles.expr())
    })?;
    let compiled = compile(&idle, &CompileOptions::default())?;
    let waits_ns = [250, 500, 1000];
    let arguments = waits_ns.map(|wait_ns| [Argument::Integer(2 * wait_ns)]);
    let t1_ns = 1000.0 * t1_us;
    let sweep = simulate_sweep(
        &compiled,
        &[waits_ns.len()],
        arguments,
        &SimOptions {
            program: CpuProgramOptions {
                modes: &[0],
                level_counts: &[LEVELS as i64],
                t1_ns: &[t1_ns],
                t2_ns: &[2.0 * t1_ns],
                ..CpuProgramOptions::default()
            },
            initial_state_vector: Some(&initial),
            dt_ns: Some(1.0),
            ..SimOptions::default()
        },
    )?;
    for (wait, result) in waits_ns.into_iter().zip(sweep.members()) {
        let (mean, amplitude, purity) = observables(&result.density);
        let decay = -(wait as f64) / t1_ns;
        let expected_mean = beta.powi(2) * decay.exp();
        let expected_amplitude = beta * (decay / 2.0).exp();
        assert!((mean - expected_mean).abs() < TOLERANCE);
        assert!((amplitude.real - expected_amplitude).hypot(amplitude.imaginary) < TOLERANCE);
        assert!((purity - 1.0).abs() < TOLERANCE);
        println!(
            "t = {wait:6} ns: <n> = {mean:.6} (closed form {expected_mean:.6}), \
             <a> = {:.6} (closed form {expected_amplitude:.6}), purity {purity:.9}",
            amplitude.real,
        );
    }
    // [/docs:idle]
    dispersive_shift()?;
    photon_number_parity()
}

fn dispersive_shift() -> Result<(), Box<dyn std::error::Error>> {
    // [docs:exchange_system]
    docs_snippets::region("exchange_system"); // docs:hide
    const ANCILLA_LEVELS: usize = 5;
    const MODE_LEVELS: usize = 12;
    let ancilla_hz = 6.0e9_f64;
    let mode_hz = 7.0e9_f64;
    let alpha_hz = -250.0e6;
    let exchange_hz = 80.0e6_f64;
    let couplings = [Coupling {
        qudits: [0, 1],
        strength_hz: Some(exchange_hz),
        calibrations: Vec::new(),
    }];
    let exchange = QuantumSystem::from_dict(&json!({
        "format": "cudaq-pulse.system/1",
        "name": "transmon-and-mode",
        "clock_ghz": 2.0,
        "qudits": [
            {"index": 0, "label": "ancilla", "frequency_hz": ancilla_hz,
             "anharmonicity_hz": alpha_hz, "t1_us": 0.0, "t2_star_us": 0.0,
             "drive": {"kind": "microwave", "amplitude_scale_rad_per_ns": 1.0}},
            {"index": 1, "label": "mode", "frequency_hz": mode_hz,
             "t1_us": 0.0, "t2_star_us": 0.0,
             "drive": {"kind": "microwave", "amplitude_scale_rad_per_ns": 1.0}},
        ],
        "couplings": [{"qudits": [0, 1], "strength_hz": exchange_hz}],
        "model": {"kind": "oscillator", "levels": {"0": ANCILLA_LEVELS, "1": MODE_LEVELS}},
    }))?;
    let target = exchange.target()?;
    // [/docs:exchange_system]

    // [docs:exact_chi]
    docs_snippets::region("exact_chi"); // docs:hide
    // The single-excitation eigenvalues sum to the two bare frequencies.
    // Solve the middle eigenvalue of the two-excitation block relative to |1,1>.
    let detuning = ancilla_hz - mode_hz;
    let below = detuning + alpha_hz;
    let above = -detuning;
    let coupling_squared = 2.0 * exchange_hz.powi(2);
    let (mut low, mut high) = (below, above);
    for _ in 0..64 {
        let middle = low.midpoint(high);
        if middle == low || middle == high {
            break;
        }
        let secular = middle - coupling_squared * (1.0 / (middle - below) + 1.0 / (middle - above));
        if secular > 0.0 {
            high = middle;
        } else {
            low = middle;
        }
    }
    let chi = low.midpoint(high);
    let perturbative = 2.0 * exchange_hz.powi(2) * alpha_hz / (detuning * (detuning + alpha_hz));
    println!("chi, exact energies: {:.4} MHz", chi / 1e6);
    println!("chi, formula:        {:.4} MHz", perturbative / 1e6);
    // [/docs:exact_chi]
    assert!((perturbative / chi - 1.0).abs() < 0.03);

    // [docs:ramsey]
    docs_snippets::region("ramsey"); // docs:hide
    let wait_ns = 500.0;
    let idle = Kernel::new("idle", &target, |builder| {
        let ancilla = builder.qudit(0)?;
        let mode = builder.qudit(1)?;
        for qudit in [ancilla, mode] {
            let mut drive = builder.drive_line(&qudit)?;
            builder.wait(&mut drive, NS.checked_scale(wait_ns)?)?;
        }
        Ok(())
    })?;
    let scheduled = compile(&idle, &CompileOptions::default())?.lower(&[])?;
    let dimension = ANCILLA_LEVELS * MODE_LEVELS;
    let mut phases = [0.0; 2];
    for (level, phase) in phases.iter_mut().enumerate() {
        // Ancilla 0 is the least significant digit of the basis index.
        let mut initial = vec![Complex64::default(); dimension];
        initial[level].real = FRAC_1_SQRT_2;
        initial[level + ANCILLA_LEVELS].real = FRAC_1_SQRT_2;
        let result = simulate(
            &scheduled,
            &SimOptions {
                program: CpuProgramOptions {
                    modes: &[0, 1],
                    level_counts: &[ANCILLA_LEVELS as i64, MODE_LEVELS as i64],
                    anharmonicity_hz: &[alpha_hz, 0.0],
                    qudit_frequency_hz: &[ancilla_hz, mode_hz],
                    couplings: &couplings,
                    ..CpuProgramOptions::default()
                },
                initial_state_vector: Some(&initial),
                dt_ns: Some(0.025),
                ..SimOptions::default()
            },
        )?;
        let coherence = result.density.density()[level * dimension + level + ANCILLA_LEVELS];
        *phase = coherence.imaginary.atan2(coherence.real);
    }
    let conditional = (phases[1] - phases[0] + PI).rem_euclid(TAU) - PI;
    let window = TAU * wait_ns * 1e-9;
    let turns = ((window * chi - conditional) / TAU).round();
    let measured = (conditional + TAU * turns) / window;
    println!("chi, simulated Ramsey: {:.4} MHz", measured / 1e6);
    // [/docs:ramsey]
    assert!((measured / chi - 1.0).abs() < 1e-3);
    Ok(())
}

fn photon_number_parity() -> Result<(), Box<dyn std::error::Error>> {
    // [docs:parity_system]
    docs_snippets::region("parity_system"); // docs:hide
    const MODE_LEVELS: usize = 20;
    let chi_hz = 1.0e6;
    let system = QuantumSystem::from_dict(&json!({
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
        "residual_zz": [{"qudits": [0, 1], "rate_hz": chi_hz}],
        "model": {"kind": "oscillator", "levels": {"0": MODE_LEVELS, "1": 2}},
    }))?;
    let target = system.target()?;
    // [/docs:parity_system]

    // [docs:parity_kernel]
    docs_snippets::region("parity_kernel"); // docs:hide
    let quarter_ns = 20.0;
    let parity = Kernel::new("parity", &target, |builder| {
        let storage = builder.qudit(0)?;
        let ancilla = builder.qudit(1)?;
        let mut storage_drive = builder.drive_line(&storage)?;
        let mut drive = builder.drive_line(&ancilla)?;
        let mut readout = builder.readout_line(&ancilla)?;
        let quarter = builder.square(NS.checked_scale(quarter_ns)?, FRAC_PI_2 / quarter_ns)?;
        builder.drive(&mut drive, quarter)?;
        builder.wait(&mut drive, NS.checked_scale(480.0)?)?;
        builder.drive(&mut drive, quarter)?;
        builder.sync(&mut [
            (&mut drive).into(),
            (&mut readout).into(),
            (&mut storage_drive).into(),
        ])?;
        let probe = builder.square(NS.checked_scale(200.0)?, 0.05)?;
        builder.readout(&mut readout, probe)?;
        Ok(())
    })?;
    let parity = compile(&parity, &CompileOptions::default())?.lower(&[])?;
    // [/docs:parity_kernel]

    // [docs:parity_states]
    docs_snippets::region("parity_states"); // docs:hide
    let beta = 1.5_f64;
    let storage_state = |keep: fn(usize) -> bool| {
        // The first block of basis states has the ancilla in its ground state.
        let mut state = [Complex64::default(); 2 * MODE_LEVELS];
        let mut coefficient = 1.0;
        for (number, value) in state[..MODE_LEVELS].iter_mut().enumerate() {
            if keep(number) {
                value.real = coefficient;
            }
            coefficient *= beta / ((number + 1) as f64).sqrt();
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
    };
    let states = [
        ("even cat", storage_state(|number| number % 2 == 0)),
        ("odd cat", storage_state(|number| number % 2 == 1)),
        ("coherent", storage_state(|_| true)),
    ];
    let mut probabilities = [0.0; 3];
    for ((name, state), probability) in states.into_iter().zip(&mut probabilities) {
        let result = simulate(
            &parity,
            &SimOptions {
                program: CpuProgramOptions {
                    modes: &[0, 1],
                    level_counts: &[MODE_LEVELS as i64, 2],
                    anharmonicity_hz: &[0.0, -200.0e6],
                    drive_scale_rad_per_ns: &[1.0, 1.0],
                    residual_zz: system.residual_zz(),
                    ..CpuProgramOptions::default()
                },
                initial_state_vector: Some(&state),
                dt_ns: Some(0.05),
                ..SimOptions::default()
            },
        )?;
        *probability = result
            .branches
            .iter()
            .filter(|branch| branch.levels == [1])
            .map(|branch| branch.probability)
            .sum();
        println!("{name:9}: P(ancilla reads 1) = {probability:.4}");
    }
    // [/docs:parity_states]
    let python = [
        0.997_730_372_018_780_3,
        0.002_058_664_447_423_463,
        0.505_424_975_009_206_8,
    ];
    for (probability, expected) in probabilities.into_iter().zip(python) {
        assert!((probability - expected).abs() < TOLERANCE);
    }

    // [docs:phase_change]
    docs_snippets::region("phase_change"); // docs:hide
    let turn = Param::<f64>::new(0, "turn");
    let there_and_back = Kernel::new("there_and_back", &target, |builder| {
        let mode = builder.qudit(0)?;
        let mut drive = builder.drive_line(&mode)?;
        let push = builder.square(NS.checked_scale(20.0)?, 2.0 * beta / 20.0)?;
        builder.drive(&mut drive, push)?;
        builder.shift_phase(drive.tone(), turn.expr())?;
        builder.drive(&mut drive, push)
    })?;
    let compiled = compile(&there_and_back, &CompileOptions::default())?;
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
    let no_turn_photons = (2.0 * beta).powi(2);
    for ((turn, member), expected) in turns
        .into_iter()
        .zip(pushed.members())
        .zip([no_turn_photons, 0.0])
    {
        let mean = observables(&member.density).0;
        assert!((mean - expected).abs() < TOLERANCE);
        println!("tone turned by {turn:.4} rad: mean photon number {mean:.6}");
    }
    // [/docs:phase_change]
    Ok(())
}
