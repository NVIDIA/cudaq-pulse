// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::f64::consts::{FRAC_1_SQRT_2, PI, TAU};

use cudaq_pulse::{
    Argument, BuildError, BuildResult, CompileOptions, CompiledKernel, DriveCalibration, Expr,
    Gate, GateCalibration, NS, NumericType, Param, Target, US, compile, kernel,
    simulation::{
        Complex64, CpuProgramOptions, SimOptions, SweepResult, qubit_gate_metrics, simulate,
        simulate_sweep,
    },
};

// [docs:t1_kernel]
#[kernel]
fn t1(clock_ghz: f64) -> BuildResult<()> {
    let wait_ns = Param::<f64>::new(0, "wait_ns");
    let wait_cycles = (Expr::from(&wait_ns) * clock_ghz + 0.5).cast(NumericType::I64);
    let qudit = qudit(0)?;
    let mut control = drive_line(&qudit)?;
    let mut acquisition = readout_line(&qudit)?;
    let flip = drive_calibration(&control, Gate::X, [0, 1])?;
    let measurement = readout_calibration(&acquisition, [0, 1])?;

    drive_calibrated(&mut control, flip)?;
    wait(&mut control, wait_cycles)?;
    sync(&mut control, &mut acquisition)?;
    readout_calibrated(&mut acquisition, measurement)?;
    Ok(())
}
// [/docs:t1_kernel]

// [docs:ramsey_kernel]
#[kernel]
fn ramsey(clock_ghz: f64, last_sign: f64) -> BuildResult<()> {
    let tau_ns = Param::<f64>::new(0, "tau_ns");
    let detuning_hz = Param::<f64>::new(1, "detuning_hz");
    let wait_cycles = (Expr::from(&tau_ns) * clock_ghz + 0.5).cast(NumericType::I64);
    let qudit = qudit(0)?;
    let mut control = drive_line(&qudit)?;
    let mut acquisition = readout_line(&qudit)?;
    let half_flip = drive_calibration(&control, Gate::X90, [0, 1])?;
    let measurement = readout_calibration(&acquisition, [0, 1])?;
    let DriveCalibration::Drag(mut last_flip) = half_flip else {
        return Err(BuildError::Calibration("X90 needs a DRAG calibration"));
    };
    last_flip.amplitude *= last_sign;

    shift_frequency(control.tone(), &detuning_hz)?;
    drive_calibrated(&mut control, half_flip)?;
    wait(&mut control, wait_cycles)?;
    drive_calibrated(&mut control, DriveCalibration::Drag(last_flip))?;
    sync(&mut control, &mut acquisition)?;
    readout_calibrated(&mut acquisition, measurement)?;
    Ok(())
}
// [/docs:ramsey_kernel]

// [docs:echo_kernel]
#[kernel]
fn echo(clock_ghz: f64) -> BuildResult<()> {
    let tau_ns = Param::<f64>::new(0, "tau_ns");
    let half_cycles = (Expr::from(&tau_ns) * (clock_ghz / 2.0) + 0.5).cast(NumericType::I64);
    let qudit = qudit(0)?;
    let mut control = drive_line(&qudit)?;
    let mut acquisition = readout_line(&qudit)?;
    let half_flip = drive_calibration(&control, Gate::X90, [0, 1])?;
    let flip = drive_calibration(&control, Gate::X, [0, 1])?;
    let measurement = readout_calibration(&acquisition, [0, 1])?;

    shift_frequency(control.tone(), 1e6)?;
    drive_calibrated(&mut control, half_flip)?;
    wait(&mut control, half_cycles.clone())?;
    drive_calibrated(&mut control, flip)?;
    wait(&mut control, half_cycles)?;
    drive_calibrated(&mut control, half_flip)?;
    sync(&mut control, &mut acquisition)?;
    readout_calibrated(&mut acquisition, measurement)?;
    Ok(())
}
// [/docs:echo_kernel]

// [docs:detuned_kernel]
#[kernel]
fn detuned(clock_ghz: f64, refocus: bool, last_sign: f64) -> BuildResult<()> {
    let tau_ns = Param::<f64>::new(0, "tau_ns");
    let detuning_hz = Param::<f64>::new(1, "detuning_hz");
    let half_cycles = (Expr::from(&tau_ns) * (clock_ghz / 2.0) + 0.5).cast(NumericType::I64);
    let qudit = qudit(0)?;
    let mut control = drive_line(&qudit)?;
    let mut acquisition = readout_line(&qudit)?;
    let half_flip = drive_calibration(&control, Gate::X90, [0, 1])?;
    let flip = drive_calibration(&control, Gate::X, [0, 1])?;
    let measurement = readout_calibration(&acquisition, [0, 1])?;
    let DriveCalibration::Drag(mut last_flip) = half_flip else {
        return Err(BuildError::Calibration("X90 needs a DRAG calibration"));
    };
    last_flip.amplitude *= last_sign;

    shift_frequency(control.tone(), &detuning_hz)?;
    drive_calibrated(&mut control, half_flip)?;
    wait(&mut control, half_cycles.clone())?;
    if refocus {
        drive_calibrated(&mut control, flip)?;
    }
    wait(&mut control, half_cycles)?;
    drive_calibrated(&mut control, DriveCalibration::Drag(last_flip))?;
    sync(&mut control, &mut acquisition)?;
    readout_calibrated(&mut acquisition, measurement)?;
    Ok(())
}
// [/docs:detuned_kernel]

// [docs:fit_t1]
fn fit_decay_us(waits_ns: &[f64], excess: impl IntoIterator<Item = f64>) -> f64 {
    let mean_wait = waits_ns.iter().sum::<f64>() / waits_ns.len() as f64;
    let centered = waits_ns.iter().map(|&time| time - mean_wait);
    let covariance = centered
        .clone()
        .zip(excess)
        .map(|(t, p)| t * p.ln())
        .sum::<f64>();
    let variance = centered.map(|t| t * t).sum::<f64>();
    -variance / covariance / 1e3
}

fn fit_t1_us(waits: &[f64], populations: &[f64], thermal: f64, model_us: f64) -> f64 {
    let excess = populations.iter().map(|population| population - thermal);
    let fitted = fit_decay_us(waits, excess);
    assert!((fitted - model_us).abs() <= 0.1 * model_us);
    fitted
}
// [/docs:fit_t1]

// [docs:fit_t2]
fn fit_t2_us(waits: &[f64], contrast: &[f64], model_us: f64) -> f64 {
    let fitted = fit_decay_us(waits, contrast.iter().copied());
    assert!((fitted - model_us).abs() <= 0.1 * model_us);
    fitted
}
// [/docs:fit_t2]

fn transmons() -> Result<(), Box<dyn std::error::Error>> {
    // [docs:model]
    docs_snippets::region("model"); // docs:hide
    let target = Target::from_json(include_str!("../targets/transmon_surface17.json"))?;
    let clock_ghz = target.clock_ghz();
    let (t1_ns, t2_star_ns, t2_echo_ns) = (29_100.0, 35_000.0, 46_200.0);
    let thermal_population = 0.021;
    let options = SimOptions {
        program: CpuProgramOptions {
            modes: &[0],
            level_counts: &[3],
            anharmonicity_hz: &[-184.0e6],
            t1_ns: &[t1_ns],
            t2_ns: &[t2_star_ns],
            thermal_populations: &[thermal_population],
            ..CpuProgramOptions::default()
        },
        dt_ns: Some(0.25),
        ..SimOptions::default()
    };
    println!("qubit:   D1");
    println!("T1:      {:.1} µs", t1_ns / 1e3);
    println!("T2*:     {:.1} µs", t2_star_ns / 1e3);
    println!("T2 echo: {:.1} µs", t2_echo_ns / 1e3);
    // [/docs:model]

    // [docs:calibration]
    docs_snippets::region("calibration"); // docs:hide
    let Some(GateCalibration::Drag(calibrated_flip)) = target.gate_calibration(0, Gate::X, [0, 1])
    else {
        return Err("qudit 0 needs a calibrated X pulse".into());
    };
    println!(
        "{:.1} ns DRAG, amplitude {:.4}",
        calibrated_flip.duration_ns, calibrated_flip.amplitude
    );
    // [/docs:calibration]

    docs_snippets::region("t1_kernel"); // docs:hide

    // [docs:t1_sweep]
    docs_snippets::region("t1_sweep"); // docs:hide
    fn sweep(
        kernel: &CompiledKernel,
        waits_ns: &[f64],
        options: &SimOptions<'_>,
    ) -> Result<SweepResult, cudaq_pulse::CompileError> {
        let arguments = waits_ns.iter().map(|&wait| [Argument::Float(wait)]);
        simulate_sweep(kernel, &[waits_ns.len()], arguments, options)
    }

    let t1 = compile(&t1(&target, clock_ghz)?, &CompileOptions::default())?;
    let waits = [
        0.0, 10_000.0, 20_000.0, 30_000.0, 40_000.0, 50_000.0, 60_000.0,
    ];
    let relaxation = sweep(&t1, &waits, &options)?;
    let populations = relaxation.level_population(0, 1).unwrap();
    println!("wait (µs)  excited");
    for (&wait, excited) in waits.iter().zip(&populations) {
        println!("{:9.0}  {excited:.3}", wait / 1e3);
    }
    println!("compilations: 1");
    // [/docs:t1_sweep]

    docs_snippets::region("fit_t1"); // docs:hide

    // [docs:t1_fit]
    docs_snippets::region("t1_fit"); // docs:hide
    let fitted_t1_us = fit_t1_us(&waits, &populations, thermal_population, t1_ns / 1e3);
    println!("fitted T1: {fitted_t1_us:.1} µs");
    // [/docs:t1_fit]

    // [docs:t1_two_levels]
    docs_snippets::region("t1_two_levels"); // docs:hide
    let leaked = relaxation
        .get(&[2])
        .unwrap()
        .level_population(0, 2)
        .unwrap();
    println!("level 2 after 20 µs:   {leaked:.3}");
    let two_level = SimOptions {
        program: CpuProgramOptions {
            level_counts: &[2],
            ..options.program
        },
        ..options
    };
    let two_level = sweep(&t1, &waits, &two_level)?
        .level_population(0, 1)
        .unwrap();
    let excess = two_level.iter().map(|p| p - thermal_population);
    println!(
        "fitted T1, two levels: {:.1} µs",
        fit_decay_us(&waits, excess)
    );
    // [/docs:t1_two_levels]

    docs_snippets::region("ramsey_kernel"); // docs:hide

    // [docs:ramsey_sweep]
    docs_snippets::region("ramsey_sweep"); // docs:hide
    let compile_options = CompileOptions::default();
    let ramsey_population = |kernel: &CompiledKernel, delays: &[f64], detuning_hz| {
        let arguments = delays
            .iter()
            .map(|&wait| [Argument::Float(wait), Argument::Float(detuning_hz)]);
        simulate_sweep(kernel, &[delays.len()], arguments, &options)
            .map(|result| result.level_population(0, 1).unwrap())
    };
    let ramsey_plus = compile(&ramsey(&target, clock_ghz, 1.0)?, &compile_options)?;
    let taus: Vec<_> = (0..=40).map(|index| 100.0 * f64::from(index)).collect();
    let fringes = ramsey_population(&ramsey_plus, &taus, 1e6)?;
    let (peak, _) = fringes[5..15]
        .iter()
        .enumerate()
        .max_by(|(_, left), (_, right)| left.total_cmp(right))
        .unwrap();
    println!("first revival at {:.0} ns", taus[5 + peak]);
    // [/docs:ramsey_sweep]

    // [docs:ramsey_contrast]
    docs_snippets::region("ramsey_contrast"); // docs:hide
    let ramsey_minus = compile(&ramsey(&target, clock_ghz, -1.0)?, &compile_options)?;
    let ramsey_waits = waits;
    let plus = ramsey_population(&ramsey_plus, &ramsey_waits, 0.0)?;
    let minus = ramsey_population(&ramsey_minus, &ramsey_waits, 0.0)?;
    let contrast: Vec<_> = plus.iter().zip(&minus).map(|(a, b)| a - b).collect();
    // [/docs:ramsey_contrast]

    docs_snippets::region("fit_t2"); // docs:hide

    // [docs:t2_fit]
    docs_snippets::region("t2_fit"); // docs:hide
    let fitted_t2_us = fit_t2_us(&ramsey_waits, &contrast, t2_star_ns / 1e3);
    println!("fitted T2*: {fitted_t2_us:.1} µs");
    // [/docs:t2_fit]

    docs_snippets::region("echo_kernel"); // docs:hide

    // [docs:echo_sweep]
    docs_snippets::region("echo_sweep"); // docs:hide
    let echo = compile(&echo(&target, clock_ghz)?, &CompileOptions::default())?;
    let waits_ns: Vec<_> = taus.iter().copied().step_by(5).collect();
    let echoed = sweep(&echo, &waits_ns, &options)?
        .level_population(0, 1)
        .unwrap();
    println!("wait (ns)  excited");
    for (tau_ns, excited) in waits_ns.iter().zip(&echoed) {
        println!("{tau_ns:9.0}  {excited:.3}");
    }
    // [/docs:echo_sweep]

    docs_snippets::region("detuned_kernel"); // docs:hide

    // [docs:detuning_sweep]
    docs_snippets::region("detuning_sweep"); // docs:hide
    let plain = compile(&detuned(&target, clock_ghz, false, 1.0)?, &compile_options)?;
    let refocused = compile(&detuned(&target, clock_ghz, true, 1.0)?, &compile_options)?;
    let detunings = [0.0, 100e3, 250e3, 400e3, 1e6];
    let arguments = || {
        detunings
            .iter()
            .map(|&hz| [Argument::Float(2000.0), Argument::Float(hz)])
    };
    let shape = [detunings.len()];
    let plain = simulate_sweep(&plain, &shape, arguments(), &options)?
        .level_population(0, 1)
        .unwrap();
    let refocused = simulate_sweep(&refocused, &shape, arguments(), &options)?
        .level_population(0, 1)
        .unwrap();
    println!("detuning (kHz)  no echo   echo");
    for ((hz, a), b) in detunings.iter().zip(&plain).zip(&refocused) {
        println!("{:14.0}  {a:7.3}  {b:.3}", hz / 1e3);
    }
    // [/docs:detuning_sweep]

    // [docs:echo_fit]
    docs_snippets::region("echo_fit"); // docs:hide
    let minus = compile(&detuned(&target, clock_ghz, true, -1.0)?, &compile_options)?;
    let plus = compile(&detuned(&target, clock_ghz, true, 1.0)?, &compile_options)?;
    let echo_t2_us = |options: &SimOptions<'_>| -> Result<f64, cudaq_pulse::CompileError> {
        let populations = |kernel| {
            let arguments = waits
                .iter()
                .map(|&wait| [Argument::Float(wait), Argument::Float(0.0)]);
            simulate_sweep(kernel, &[waits.len()], arguments, options)
                .map(|result| result.level_population(0, 1).unwrap())
        };
        let minus = populations(&minus)?;
        let plus = populations(&plus)?;
        let contrast = minus.iter().zip(&plus).map(|(minus, plus)| minus - plus);
        Ok(fit_decay_us(&waits, contrast))
    };
    let echo_options = SimOptions {
        program: CpuProgramOptions {
            t2_ns: &[t2_echo_ns],
            ..options.program
        },
        ..options
    };
    let two_level_echo = SimOptions {
        program: CpuProgramOptions {
            level_counts: &[2],
            ..echo_options.program
        },
        ..echo_options
    };
    println!("default dephasing:     {:.1} µs", echo_t2_us(&options)?);
    println!(
        "dephasing='t2_echo':   {:.1} µs",
        echo_t2_us(&echo_options)?
    );
    println!(
        "the same, two levels:  {:.1} µs",
        echo_t2_us(&two_level_echo)?
    );
    // [/docs:echo_fit]

    // [docs:gate_error]
    docs_snippets::region("gate_error"); // docs:hide
    #[kernel]
    fn x_gate() -> BuildResult<()> {
        let qudit = qudit(0)?;
        let mut control = drive_line(&qudit)?;
        let flip = drive_calibration(&control, Gate::X, [0, 1])?;
        drive_calibrated(&mut control, flip)
    }

    let x_gate = compile(&x_gate(&target)?, &compile_options)?.lower(&[])?;
    let gate_options = SimOptions {
        program: CpuProgramOptions {
            anharmonicity_hz: &[-183_995_398.735_497_47],
            ..options.program
        },
        dt_ns: Some(0.05),
        ..options
    };
    let zero = Complex64::default();
    let one = Complex64::new(1.0, 0.0);
    let ideal_x = [[zero, one], [one, zero]];
    let gate = qubit_gate_metrics(&x_gate, &gate_options, ideal_x, 0.0)?;
    println!("error {:.2e}, leakage {:.2e}", gate.error, gate.leakage);
    for (label, probability) in ["X", "Y", "Z"].into_iter().zip(gate.pauli_errors) {
        println!("{label}: {probability:.2e}");
    }
    // [/docs:gate_error]

    // [docs:gate_process]
    docs_snippets::region("gate_process"); // docs:hide
    let survival = 1.0 - gate.leakage;
    let process = survival - gate.pauli_errors.iter().sum::<f64>();
    let error = 1.0 - (2.0 * process + survival) / 3.0;
    println!("F_pro {process:.6}, 1 - F {error:.2e}");
    // [/docs:gate_process]
    assert!((process - gate.process_fidelity).abs() < 1e-12);

    // [docs:gate_sweep]
    docs_snippets::region("gate_sweep"); // docs:hide
    #[kernel]
    fn flip() -> BuildResult<()> {
        let qudit = qudit(0)?;
        let mut control = drive_line(&qudit)?;
        let amplitude = Param::<f64>::new(0, "amplitude");
        let pulse = gaussian(NS.checked_scale(32.0)?, &amplitude, NS.checked_scale(8.0)?)?;
        drive(&mut control, pulse)
    }

    let flip = compile(&flip(&target)?, &compile_options)?;
    let amplitudes = [0.15, 0.155, 0.16, 0.165, 0.17, 0.175, 0.18];
    let mut errors = Vec::with_capacity(amplitudes.len());
    for amplitude in amplitudes {
        let program = flip.lower(&[Argument::Float(amplitude)])?;
        errors.push(qubit_gate_metrics(&program, &gate_options, ideal_x, 0.0)?.error);
    }
    let (best, error) = errors
        .iter()
        .enumerate()
        .min_by(|(_, a), (_, b)| a.total_cmp(b))
        .unwrap();
    println!(
        "lowest error {error:.2e} at amplitude {:.3}",
        amplitudes[best]
    );
    // [/docs:gate_sweep]

    // [docs:gate_drift]
    docs_snippets::region("gate_drift"); // docs:hide
    #[kernel]
    fn idle() -> BuildResult<()> {
        let qudit = qudit(0)?;
        let mut control = drive_line(&qudit)?;
        wait(&mut control, US.checked_scale(1.0)?)
    }

    let idle = compile(&idle(&target)?, &compile_options)?.lower(&[])?;
    let tone_hz = target.qudit_frequencies_hz()[0];
    // Dressed values after moving the physical qudit 100 kHz above calibration.
    let moved_hz = 3_885_068_863.657_022;
    let moved = SimOptions {
        program: CpuProgramOptions {
            qudit_frequency_hz: &[moved_hz],
            anharmonicity_hz: &[-183_995_393.893_241_88],
            ..gate_options.program
        },
        ..gate_options
    };
    let half = Complex64::new(FRAC_1_SQRT_2, 0.0);
    let reported = simulate(
        &idle,
        &SimOptions {
            initial_state_vector: Some(&[half, half, zero]),
            ..moved
        },
    )?;
    let coherence = reported.density.density()[1];
    let phase = coherence.imaginary.atan2(coherence.real);
    let rounded = (phase * 1000.0).round() / 1000.0 + 0.0;
    println!("as simulate reports it: {rounded:+.3} rad");
    let radians_per_ns = TAU * (moved_hz - tone_hz) * 1e-9;
    let idle_turn = radians_per_ns * idle.duration()?.as_nanoseconds();
    let identity = [[one, zero], [zero, one]];
    let waited = qubit_gate_metrics(&idle, &moved, identity, idle_turn)?;
    println!("the wait against the identity: error {:.2e}", waited.error);
    let x_turn = radians_per_ns * x_gate.duration()?.as_nanoseconds();
    let x_moved = qubit_gate_metrics(&x_gate, &moved, ideal_x, x_turn)?;
    println!("X at +100 kHz: error {:.2e}", x_moved.error);
    // [/docs:gate_drift]

    Ok(())
}

fn rounded(values: impl IntoIterator<Item = f64>, digits: i32) -> Vec<f64> {
    let scale = 10_f64.powi(digits);
    values
        .into_iter()
        .map(|value| (value * scale).round() / scale)
        .collect()
}

fn cat_qubits() -> Result<(), Box<dyn std::error::Error>> {
    // [docs:cat_model]
    docs_snippets::region("cat_model"); // docs:hide
    let target = Target::from_json(include_str!("../targets/cat_chain_1.json"))?;
    let clock_ghz = target.clock_ghz();
    let (t1_us, t2_star_us) = (100.0, 150.0);
    let scale = TAU * 0.02;
    let amplitude = 2.0 * 2.0 / (scale * 40.0);
    let options = SimOptions {
        program: CpuProgramOptions {
            modes: &[0],
            level_counts: &[20],
            anharmonicity_hz: &[-10_000.0],
            t1_ns: &[t1_us * 1_000.0],
            t2_ns: &[t2_star_us * 1_000.0],
            drive_scale_rad_per_ns: &[scale],
            ..CpuProgramOptions::default()
        },
        ..SimOptions::default()
    };
    println!("T1: {t1_us:.1} µs, T2*: {t2_star_us:.1} µs");
    println!("displacement amplitude: {amplitude:.4}");
    // [/docs:cat_model]

    // [docs:cat_t1]
    docs_snippets::region("cat_t1"); // docs:hide
    #[kernel]
    fn photon_decay(clock_ghz: f64) -> BuildResult<()> {
        let storage = qudit(0)?;
        let mut control = drive_line(&storage)?;
        let amplitude = Param::<f64>::new(0, "amplitude");
        let wait_ns = Param::<f64>::new(1, "wait_ns");
        let wait_cycles = (Expr::from(&wait_ns) * clock_ghz + 0.5).cast(NumericType::I64);
        drive(&mut control, square(NS.checked_scale(40.0)?, &amplitude)?)?;
        wait(&mut control, wait_cycles)
    }

    fn mean_photons(sweep: &SweepResult) -> Vec<f64> {
        sweep
            .members()
            .iter()
            .map(|member| {
                member
                    .level_populations(0)
                    .unwrap()
                    .iter()
                    .enumerate()
                    .map(|(photons, population)| photons as f64 * population)
                    .sum()
            })
            .collect()
    }

    let compile_options = CompileOptions::default();
    let decay = compile(&photon_decay(&target, clock_ghz)?, &compile_options)?;
    let waits = [0.0, 50_000.0, 100_000.0, 150_000.0, 200_000.0];
    let arguments = waits.map(|wait| [Argument::Float(amplitude), Argument::Float(wait)]);
    let sweep = simulate_sweep(&decay, &[waits.len()], arguments, &options)?;
    let populations = mean_photons(&sweep);
    println!(
        "mean photons: {:?}",
        rounded(populations.iter().copied(), 3)
    );
    // [/docs:cat_t1]

    // [docs:cat_t1_fit]
    docs_snippets::region("cat_t1_fit"); // docs:hide
    let fitted_t1_us = fit_t1_us(&waits, &populations, 0.0, t1_us);
    println!("fitted T1: {fitted_t1_us:.1} µs");
    // [/docs:cat_t1_fit]

    // [docs:cat_ramsey]
    docs_snippets::region("cat_ramsey"); // docs:hide
    #[kernel]
    fn ramsey(clock_ghz: f64, last_sign: f64) -> BuildResult<()> {
        let storage = qudit(0)?;
        let mut control = drive_line(&storage)?;
        let amplitude = Param::<f64>::new(0, "amplitude");
        let tau_ns = Param::<f64>::new(1, "tau_ns");
        let wait_cycles = (Expr::from(&tau_ns) * clock_ghz + 0.5).cast(NumericType::I64);
        let duration = NS.checked_scale(40.0)?;
        drive(&mut control, square(duration.clone(), &amplitude)?)?;
        wait(&mut control, wait_cycles)?;
        let final_amplitude = Expr::from(&amplitude) * last_sign;
        drive(&mut control, square(duration, final_amplitude)?)
    }

    let probe = 2.0 * 0.1 / (scale * 40.0);
    let ramsey_waits: Vec<_> = (0..10).map(|index| 25_000.0 * f64::from(index)).collect();
    let displaced = |last_sign| -> Result<Vec<f64>, Box<dyn std::error::Error>> {
        let kernel = compile(&ramsey(&target, clock_ghz, last_sign)?, &compile_options)?;
        let arguments = ramsey_waits
            .iter()
            .map(|&wait| [Argument::Float(probe), Argument::Float(wait)]);
        let sweep = simulate_sweep(&kernel, &[ramsey_waits.len()], arguments, &options)?;
        Ok(mean_photons(&sweep))
    };
    let plus = displaced(1.0)?;
    let minus = displaced(-1.0)?;
    let contrast: Vec<_> = plus.iter().zip(&minus).map(|(a, b)| a - b).collect();
    println!(
        "contrast: {:?}",
        rounded(contrast.iter().step_by(3).copied(), 4)
    );
    // [/docs:cat_ramsey]

    // [docs:cat_t2_fit]
    docs_snippets::region("cat_t2_fit"); // docs:hide
    let fitted_t2_us = fit_t2_us(&ramsey_waits, &contrast, t2_star_us);
    println!("fitted T2*: {fitted_t2_us:.1} µs");
    // [/docs:cat_t2_fit]
    Ok(())
}

fn neutral_atoms() -> Result<(), Box<dyn std::error::Error>> {
    // [docs:atom_model]
    docs_snippets::region("atom_model"); // docs:hide
    let target = Target::from_json(include_str!("../targets/one_atom.json"))?;
    let clock_ghz = target.clock_ghz();
    let (t1_us, t2_star_us) = (150.0, 4.0);
    let scale = TAU * 2e-3;
    let flip = PI / (scale * 250.0);
    let options = SimOptions {
        program: CpuProgramOptions {
            modes: &[0],
            level_counts: &[2],
            t1_ns: &[t1_us * 1_000.0],
            t2_ns: &[t2_star_us * 1_000.0],
            drive_scale_rad_per_ns: &[scale],
            ..CpuProgramOptions::default()
        },
        ..SimOptions::default()
    };
    println!("T1: {t1_us:.1} µs, T2*: {t2_star_us:.1} µs");
    println!("π pulse amplitude: {flip:.4}");
    // [/docs:atom_model]

    // [docs:atom_t1]
    docs_snippets::region("atom_t1"); // docs:hide
    #[kernel]
    fn t1(clock_ghz: f64) -> BuildResult<()> {
        let atom = qudit(0)?;
        let mut control = drive_line(&atom)?;
        let amplitude = Param::<f64>::new(0, "amplitude");
        let wait_ns = Param::<f64>::new(1, "wait_ns");
        let wait_cycles = (Expr::from(&wait_ns) * clock_ghz + 0.5).cast(NumericType::I64);
        drive(&mut control, square(NS.checked_scale(250.0)?, &amplitude)?)?;
        wait(&mut control, wait_cycles)
    }

    let compile_options = CompileOptions::default();
    let t1 = compile(&t1(&target, clock_ghz)?, &compile_options)?;
    let waits: Vec<_> = (0..7).map(|index| 50_000.0 * f64::from(index)).collect();
    let arguments = waits
        .iter()
        .map(|&wait| [Argument::Float(flip), Argument::Float(wait)]);
    let populations = simulate_sweep(&t1, &[waits.len()], arguments, &options)?
        .level_population(0, 1)
        .unwrap();
    println!("excited: {:?}", rounded(populations.iter().copied(), 3));
    // [/docs:atom_t1]

    // [docs:atom_t1_fit]
    docs_snippets::region("atom_t1_fit"); // docs:hide
    let fitted_t1_us = fit_t1_us(&waits, &populations, 0.0, t1_us);
    println!("fitted T1: {fitted_t1_us:.1} µs");
    // [/docs:atom_t1_fit]

    // [docs:atom_ramsey]
    docs_snippets::region("atom_ramsey"); // docs:hide
    #[kernel]
    fn ramsey(clock_ghz: f64, last_sign: f64, refocus: bool) -> BuildResult<()> {
        let atom = qudit(0)?;
        let mut control = drive_line(&atom)?;
        let amplitude = Param::<f64>::new(0, "amplitude");
        let tau_ns = Param::<f64>::new(1, "tau_ns");
        let detuning_hz = Param::<f64>::new(2, "detuning_hz");
        let half_cycles = (Expr::from(&tau_ns) * (clock_ghz / 2.0) + 0.5).cast(NumericType::I64);
        shift_frequency(control.tone(), &detuning_hz)?;
        let duration = NS.checked_scale(250.0)?;
        let half_flip = Expr::from(&amplitude) * 0.5;
        drive(&mut control, square(duration.clone(), half_flip)?)?;
        wait(&mut control, half_cycles.clone())?;
        if refocus {
            drive(&mut control, square(duration.clone(), &amplitude)?)?;
        }
        wait(&mut control, half_cycles)?;
        let final_amplitude = Expr::from(&amplitude) * (last_sign / 2.0);
        drive(&mut control, square(duration, final_amplitude)?)
    }

    let build = |last, refocus| -> Result<CompiledKernel, Box<dyn std::error::Error>> {
        let kernel = ramsey(&target, clock_ghz, last, refocus)?;
        Ok(compile(&kernel, &compile_options)?)
    };
    let population = |kernel: &CompiledKernel, settings: &[[f64; 2]]| {
        let arguments = settings.iter().map(|&[wait, detuning]| {
            [
                Argument::Float(flip),
                Argument::Float(wait),
                Argument::Float(detuning),
            ]
        });
        simulate_sweep(kernel, &[settings.len()], arguments, &options)
            .map(|result| result.level_population(0, 1).unwrap())
    };
    let ramsey_waits: Vec<_> = (0..9).map(|index| 1_000.0 * f64::from(index)).collect();
    let settings: Vec<_> = ramsey_waits.iter().map(|&wait| [wait, 0.0]).collect();
    let ramsey_plus = build(1.0, false)?;
    let ramsey_minus = build(-1.0, false)?;
    let plus = population(&ramsey_plus, &settings)?;
    let minus = population(&ramsey_minus, &settings)?;
    let contrast: Vec<_> = plus.iter().zip(&minus).map(|(a, b)| a - b).collect();
    println!(
        "contrast: {:?}",
        rounded(contrast.iter().step_by(2).copied(), 3)
    );
    // [/docs:atom_ramsey]

    // [docs:atom_t2_fit]
    docs_snippets::region("atom_t2_fit"); // docs:hide
    let fitted_t2_us = fit_t2_us(&ramsey_waits, &contrast, t2_star_us);
    println!("fitted T2*: {fitted_t2_us:.1} µs");
    // [/docs:atom_t2_fit]

    // [docs:atom_echo]
    docs_snippets::region("atom_echo"); // docs:hide
    let echo_plus = build(1.0, true)?;
    let on_and_off_resonance = [[2_000.0, 0.0], [2_000.0, 250e3]];
    let plain = population(&ramsey_plus, &on_and_off_resonance)?;
    let echoed = population(&echo_plus, &on_and_off_resonance)?;
    println!("Ramsey: {:?}", rounded(plain.iter().copied(), 3));
    println!("echo: {:?}", rounded(echoed.iter().copied(), 3));
    assert!((echoed[1] - echoed[0]).abs() < (plain[1] - plain[0]).abs() / 10.0);
    // [/docs:atom_echo]

    // [docs:atom_detuning_sweep]
    docs_snippets::region("atom_detuning_sweep"); // docs:hide
    let detuned = [0.0, 125e3, 250e3, 375e3, 500e3].map(|detuning| [2_000.0, detuning]);
    for (label, kernel) in [("Ramsey", &ramsey_plus), ("echo", &echo_plus)] {
        println!("{label} {:?}", rounded(population(kernel, &detuned)?, 3));
    }
    // [/docs:atom_detuning_sweep]

    // [docs:atom_echo_fit]
    docs_snippets::region("atom_echo_fit"); // docs:hide
    let echo_minus = build(-1.0, true)?;
    let minus = population(&echo_minus, &settings)?;
    let plus = population(&echo_plus, &settings)?;
    let contrast: Vec<_> = minus.iter().zip(&plus).map(|(a, b)| a - b).collect();
    let echo_us = fit_t2_us(&ramsey_waits, &contrast, t2_star_us);
    println!("echo T2: {echo_us:.1} µs");
    // [/docs:atom_echo_fit]

    Ok(())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    transmons()?;
    cat_qubits()?;
    neutral_atoms()
}
