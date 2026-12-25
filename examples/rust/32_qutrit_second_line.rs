// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Drive a qutrit through its separate 0–1 and 1–2 carriers.

use std::f64::consts::PI;

use cudaq_pulse::{
    Argument, CompileOptions, Kernel, Param, Target, compile,
    export::{ControllerProgram, EventKind, ExportOptions},
    simulation::{CpuProgramOptions, SimOptions, simulate},
};
use cudaq_pulse_examples::ExampleResult;

const AMPLITUDE: f64 = 0.25;
const EF_RABI_RAD_PER_NS: f64 = 0.08;

fn main() -> ExampleResult {
    let target = Target::from_json(include_bytes!("targets/qutrit_second_line.json"))?;
    let kernel = Kernel::new("ef_rabi", &target, |kernel| {
        let qutrit = kernel.qudit(0)?;
        let mut ge = kernel.drive_line_named(&qutrit, "ge")?;
        let mut ef = kernel.drive_line_named(&qutrit, "ef")?;
        let amplitude = Param::<f64>::new(0, "amplitude");
        let duration = Param::<i64>::new(1, "duration");
        let flip = ge.calibration(kernel, cudaq_pulse::Gate::X, [0, 1])?;
        kernel.drive_calibrated(&mut ge, flip)?;
        kernel.sync(&mut [(&mut ge).into(), (&mut ef).into()])?;
        let pulse = kernel.square(duration.expr(), &amplitude)?;
        kernel.drive(&mut ef, pulse)
    })?;
    let compiled = compile(&kernel, &CompileOptions::default())?;
    let scheduled = compiled.lower(&[Argument::Float(AMPLITUDE), Argument::Integer(100)])?;
    let exported = scheduled.export_v2(&ExportOptions::new("transmon_surface17", &target))?;
    let program = ControllerProgram::from_bytes(&exported)?;
    let tones: Vec<_> = program
        .lines
        .iter()
        .map(|line| (line.qudits[0], line.native_frequencies_hz[0]))
        .collect();
    println!("lines (qudit, tone Hz): {tones:?}");
    let [(0, ge_hz), (0, ef_hz)] = tones.as_slice() else {
        panic!("expected two drive lines on carrier 0");
    };
    assert!((ge_hz - 3_884_968_867.293_849_5).abs() < 1.0e-4);
    assert!((ef_hz - 3_700_973_468.558_414).abs() < 1.0e-4);
    let drives: Vec<_> = program
        .events
        .iter()
        .filter(|event| event.kind == EventKind::Drive)
        .collect();
    assert_eq!(drives.len(), 2);
    assert_eq!(drives[0].line, Some(0));
    assert_eq!(drives[1].line, Some(1));
    assert_eq!(drives[1].start_cycles, Some(80));
    assert_eq!(drives[1].duration_cycles, Some(100));
    let ef_tone = drives[1].tones[0].frequency_hz.expect("timed ef tone");
    assert!((ef_tone - ef_hz).abs() < 1.0e-4);

    let rate = EF_RABI_RAD_PER_NS * AMPLITUDE;
    println!(
        "1-2 Rabi rate: {rate:.4} rad/ns, pi pulse {:.1} ns",
        PI / rate
    );
    let options = SimOptions {
        program: CpuProgramOptions {
            modes: &[0],
            level_counts: &[3],
            anharmonicity_hz: &[-183_995_398.735_497_47],
            t1_ns: &[29_100.0],
            t2_ns: &[35_000.0],
            thermal_populations: &[0.021],
            ..CpuProgramOptions::default()
        },
        dt_ns: Some(0.05),
        ..SimOptions::default()
    };
    for (duration, python) in [
        (50, 0.064_426_733_955_055_22),
        (100, 0.231_773_875_379_556_13),
        (200, 0.696_649_446_006_887_5),
        (314, 0.970_840_515_301_92),
    ] {
        let scheduled =
            compiled.lower(&[Argument::Float(AMPLITUDE), Argument::Integer(duration)])?;
        let result = simulate(&scheduled, &options)?;
        let time = duration as f64 / target.clock_ghz();
        let measured = result.level_population(0, 2).expect("qutrit level 2");
        let expected = (rate * time / 2.0).sin().powi(2);
        println!("{time:6.1} ns: P(2) = {measured:.3}, sin^2(rate t / 2) = {expected:.3}");
        assert!((measured - expected).abs() < 0.05);
        assert!(
            (measured - python).abs() < 1e-6,
            "at {duration} cycles Rust gives {measured} and Python gives {python}"
        );
    }
    Ok(())
}
