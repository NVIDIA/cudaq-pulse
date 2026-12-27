// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Use the published D5 X-pulse calibration and inspect the operator program.

use cudaq_pulse::{
    BuildResult, CompileOptions, DragCalibration, DriveCalibration, EventKind, Gate,
    GateCalibration, IrLevel, NS, compile, kernel,
};
use cudaq_pulse_examples::{ExampleResult, drive_windows, transmon_target};

#[kernel]
fn rabi_d5(calibration: DragCalibration, points: i32) -> BuildResult<()> {
    let qudit = qudit(4)?;
    let mut line = drive_line(&qudit)?;
    let gap = NS.checked_scale(50.0)?;
    for index in 0..points {
        let mut scaled = calibration;
        scaled.amplitude *= 2.0 * f64::from(index) / f64::from(points - 1);
        drive_calibrated(&mut line, DriveCalibration::Drag(scaled))?;
        wait(&mut line, gap.clone())?;
    }
    Ok(())
}

fn main() -> ExampleResult {
    let target = transmon_target()?;
    let Some(GateCalibration::Drag(calibration)) = target.gate_calibration(4, Gate::X, [0, 1])
    else {
        return Err("expected a DRAG X calibration for D5".into());
    };
    assert_eq!(calibration.duration_ns, 40.0);
    assert_eq!(calibration.sigma_ns, 10.0);
    assert!((calibration.amplitude - 0.131_305_865_251_639_3).abs() < 1e-12);
    println!(
        "D5 DRAG pulse: {} ns, sigma = {} ns, amplitude = {:.4}",
        calibration.duration_ns, calibration.sigma_ns, calibration.amplitude,
    );

    let points = 21;
    let options = CompileOptions {
        passes: &[],
        check_program_limits: false,
        ..CompileOptions::default()
    };
    let scheduled = compile(&rabi_d5(&target, calibration, points)?, &options)?.lower(&[])?;
    let expected: Vec<_> = (0..i64::from(points))
        .map(|index| (4, index * 180, 80))
        .collect();
    let events = scheduled.events(10_000)?;
    assert_eq!(drive_windows(&events), expected);
    let last = events.root_events().last().expect("final wait");
    assert_eq!(last.start_cycles, Some(3_680));
    assert!(matches!(
        &last.kind,
        EventKind::Timed { kind, duration_cycles: Some(100), .. } if kind == "wait"
    ));
    println!("Program length: 1890 ns");
    let operator = scheduled.mlir(IrLevel::Qop)?;
    let scalar_terms = operator.matches("qop.callback_scalar").count();
    assert_eq!(scalar_terms, 42);
    println!("Operator program: {scalar_terms} time-dependent drive terms");
    Ok(())
}
