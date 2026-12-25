// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cudaq_pulse::{
    Argument, BuildError, BuildResult, CompileOptions, CompiledKernel, DriveCalibration, Expr,
    Gate, GateCalibration, Kernel, NumericType, Param, Target, compile,
    simulation::{CpuProgramOptions, SimOptions, SweepResult, simulate_sweep},
};

// [docs:t1_kernel]
fn t1(target: &Target) -> BuildResult<Kernel<'_>> {
    let wait_ns = Param::<f64>::new(0, "wait_ns");
    let wait_cycles = (Expr::from(&wait_ns) * target.clock_ghz() + 0.5).cast(NumericType::I64);
    Kernel::new("t1", target, |kernel| {
        let qudit = kernel.qudit(0)?;
        let mut drive = kernel.drive_line(&qudit)?;
        let mut readout = kernel.readout_line(&qudit)?;
        let flip = drive.calibration(kernel, Gate::X, [0, 1])?;
        let measurement = readout.calibration(kernel, [0, 1])?;

        kernel.drive_calibrated(&mut drive, flip)?;
        kernel.wait(&mut drive, wait_cycles)?;
        kernel.sync(&mut [(&mut drive).into(), (&mut readout).into()])?;
        kernel.readout_calibrated(&mut readout, measurement)?;
        Ok(())
    })
}
// [/docs:t1_kernel]

// [docs:ramsey_kernel]
fn ramsey(target: &Target) -> BuildResult<Kernel<'_>> {
    let tau_ns = Param::<f64>::new(0, "tau_ns");
    let wait_cycles = (Expr::from(&tau_ns) * target.clock_ghz() + 0.5).cast(NumericType::I64);
    Kernel::new("ramsey", target, |kernel| {
        let qudit = kernel.qudit(0)?;
        let mut drive = kernel.drive_line(&qudit)?;
        let mut readout = kernel.readout_line(&qudit)?;
        let half_flip = drive.calibration(kernel, Gate::X90, [0, 1])?;
        let measurement = readout.calibration(kernel, [0, 1])?;

        kernel.shift_frequency(drive.tone(), 1e6)?;
        kernel.drive_calibrated(&mut drive, half_flip)?;
        kernel.wait(&mut drive, wait_cycles)?;
        kernel.drive_calibrated(&mut drive, half_flip)?;
        kernel.sync(&mut [(&mut drive).into(), (&mut readout).into()])?;
        kernel.readout_calibrated(&mut readout, measurement)?;
        Ok(())
    })
}
// [/docs:ramsey_kernel]

// [docs:echo_kernel]
fn echo(target: &Target) -> BuildResult<Kernel<'_>> {
    let tau_ns = Param::<f64>::new(0, "tau_ns");
    let half_cycles =
        (Expr::from(&tau_ns) * (target.clock_ghz() / 2.0) + 0.5).cast(NumericType::I64);
    Kernel::new("echo", target, |kernel| {
        let qudit = kernel.qudit(0)?;
        let mut drive = kernel.drive_line(&qudit)?;
        let mut readout = kernel.readout_line(&qudit)?;
        let half_flip = drive.calibration(kernel, Gate::X90, [0, 1])?;
        let flip = drive.calibration(kernel, Gate::X, [0, 1])?;
        let measurement = readout.calibration(kernel, [0, 1])?;

        kernel.shift_frequency(drive.tone(), 1e6)?;
        kernel.drive_calibrated(&mut drive, half_flip)?;
        kernel.wait(&mut drive, half_cycles.clone())?;
        kernel.drive_calibrated(&mut drive, flip)?;
        kernel.wait(&mut drive, half_cycles)?;
        kernel.drive_calibrated(&mut drive, half_flip)?;
        kernel.sync(&mut [(&mut drive).into(), (&mut readout).into()])?;
        kernel.readout_calibrated(&mut readout, measurement)?;
        Ok(())
    })
}
// [/docs:echo_kernel]

// [docs:detuned_kernel]
fn detuned(target: &Target, refocus: bool, last_sign: f64) -> BuildResult<Kernel<'_>> {
    let tau_ns = Param::<f64>::new(0, "tau_ns");
    let detuning_hz = Param::<f64>::new(1, "detuning_hz");
    let half_cycles =
        (Expr::from(&tau_ns) * (target.clock_ghz() / 2.0) + 0.5).cast(NumericType::I64);
    Kernel::new("detuned", target, |kernel| {
        let qudit = kernel.qudit(0)?;
        let mut drive = kernel.drive_line(&qudit)?;
        let mut readout = kernel.readout_line(&qudit)?;
        let half_flip = drive.calibration(kernel, Gate::X90, [0, 1])?;
        let flip = drive.calibration(kernel, Gate::X, [0, 1])?;
        let measurement = readout.calibration(kernel, [0, 1])?;
        let DriveCalibration::Drag(mut last_flip) = half_flip else {
            return Err(BuildError::Calibration("X90 needs a DRAG calibration"));
        };
        last_flip.amplitude *= last_sign;

        kernel.shift_frequency(drive.tone(), &detuning_hz)?;
        kernel.drive_calibrated(&mut drive, half_flip)?;
        kernel.wait(&mut drive, half_cycles.clone())?;
        if refocus {
            kernel.drive_calibrated(&mut drive, flip)?;
        }
        kernel.wait(&mut drive, half_cycles)?;
        kernel.drive_calibrated(&mut drive, DriveCalibration::Drag(last_flip))?;
        kernel.sync(&mut [(&mut drive).into(), (&mut readout).into()])?;
        kernel.readout_calibrated(&mut readout, measurement)?;
        Ok(())
    })
}
// [/docs:detuned_kernel]

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // [docs:model]
    docs_snippets::region("model"); // docs:hide
    let target = Target::from_json(include_str!("../targets/transmon_surface17.json"))?;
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
    let Some(GateCalibration::Drag(flip)) = target.gate_calibration(0, Gate::X, [0, 1]) else {
        return Err("qudit 0 needs a calibrated X pulse".into());
    };
    println!(
        "{:.1} ns DRAG, amplitude {:.4}",
        flip.duration_ns, flip.amplitude
    );
    // [/docs:calibration]

    docs_snippets::region("t1_kernel"); // docs:hide
    let t1 = t1(&target)?;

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

    let t1 = compile(&t1, &CompileOptions::default())?;
    let waits = [
        0.0, 10_000.0, 20_000.0, 30_000.0, 40_000.0, 50_000.0, 60_000.0,
    ];
    let relaxation = sweep(&t1, &waits, &options)?;
    let populations = relaxation.level_population(0, 1).unwrap();
    println!("wait (µs)  excited");
    for (&wait, excited) in waits.iter().zip(&populations) {
        println!("{:9.0}  {excited:.3}", wait / 1e3);
    }
    // [/docs:t1_sweep]

    // [docs:t1_fit]
    docs_snippets::region("t1_fit"); // docs:hide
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
    let excess = populations.iter().map(|p| p - thermal_population);
    let fitted_t1_us = fit_decay_us(&waits, excess);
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
    let ramsey = ramsey(&target)?;

    // [docs:ramsey_sweep]
    docs_snippets::region("ramsey_sweep"); // docs:hide
    let ramsey = compile(&ramsey, &CompileOptions::default())?;
    let taus: Vec<_> = (0..=40).map(|index| 100.0 * f64::from(index)).collect();
    let fringes = sweep(&ramsey, &taus, &options)?
        .level_population(0, 1)
        .unwrap();
    let (peak, _) = fringes[5..15]
        .iter()
        .enumerate()
        .max_by(|(_, left), (_, right)| left.total_cmp(right))
        .unwrap();
    println!("first revival at {:.0} ns", taus[5 + peak]);
    // [/docs:ramsey_sweep]

    docs_snippets::region("echo_kernel"); // docs:hide
    let echo = echo(&target)?;

    // [docs:echo_sweep]
    docs_snippets::region("echo_sweep"); // docs:hide
    let echo = compile(&echo, &CompileOptions::default())?;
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
    let compile_options = CompileOptions::default();
    let plain = compile(&detuned(&target, false, 1.0)?, &compile_options)?;
    let refocused = compile(&detuned(&target, true, 1.0)?, &compile_options)?;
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

    // [docs:t2_fit]
    docs_snippets::region("t2_fit"); // docs:hide
    let minus = compile(&detuned(&target, true, -1.0)?, &compile_options)?;
    let plus = compile(&detuned(&target, true, 1.0)?, &compile_options)?;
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
    println!("Ramsey T2 input:       {:.1} µs", echo_t2_us(&options)?);
    println!(
        "echo T2 input:         {:.1} µs",
        echo_t2_us(&echo_options)?
    );
    println!(
        "the same, two levels:  {:.1} µs",
        echo_t2_us(&two_level_echo)?
    );
    // [/docs:t2_fit]

    Ok(())
}
