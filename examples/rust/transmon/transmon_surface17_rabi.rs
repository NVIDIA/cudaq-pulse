// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Use the published D5 X-pulse calibration and inspect the operator program.

use cudaq_pulse::{DriveCalibration, EventKind, Gate, IrLevel, KernelBuilder, NS};
use cudaq_pulse_examples::{ExampleResult, drives, schedule, transmon_target};

fn main() -> ExampleResult {
    let target = transmon_target()?;
    let mut kernel = KernelBuilder::for_target(&target);
    let qudit = kernel.qudit(4)?;
    let mut line = kernel.drive_line(&qudit)?;
    let DriveCalibration::Drag(calibration) = line.calibration(&kernel, Gate::X, [0, 1])? else {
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
    let gap = NS.checked_scale(50.0)?;
    for index in 0..points {
        let mut scaled = calibration;
        scaled.amplitude *= 2.0 * f64::from(index) / f64::from(points - 1);
        kernel.drive_calibrated(&mut line, DriveCalibration::Drag(scaled))?;
        kernel.wait(&mut line, gap.clone())?;
    }

    let module = schedule(&target, &kernel, "rabi_d5", &[])?;
    let expected: Vec<_> = (0..i64::from(points))
        .map(|index| (4, index * 180, 80))
        .collect();
    assert_eq!(drives(&module)?, expected);
    let events = module.events(10_000)?;
    let last = events.root_events().last().expect("final wait");
    assert_eq!(last.start_cycles, Some(3_680));
    assert!(matches!(
        &last.kind,
        EventKind::Timed { kind, duration_cycles: Some(100), .. } if kind == "wait"
    ));
    println!("Program length: 1890 ns");
    let operator = module.print(IrLevel::Qop)?;
    let scalar_terms = operator.matches("qop.callback_scalar").count();
    assert_eq!(scalar_terms, 42);
    println!("Operator program: {scalar_terms} time-dependent drive terms");
    Ok(())
}
