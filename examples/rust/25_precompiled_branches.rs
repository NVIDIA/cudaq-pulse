// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Prepare every branch of a four-qudit calibration sweep ahead of time.

use std::{collections::BTreeMap, ops::Range, thread};

use cudaq_pulse::{
    Argument, CompileOptions, Expr, Kernel, NS, Param, Scheduled, Target, compile,
    export::{ControllerProgram, EventKind, ExportOptions},
    simulation::{Complex64, CpuProgramOptions},
};
use cudaq_pulse_examples::{ExampleResult, transmon_target};

const QUDITS: [i64; 4] = [0, 1, 2, 3];
const SCALES: [f64; 9] = [
    0.95, 0.9625, 0.975, 0.9875, 1.0, 1.0125, 1.025, 1.0375, 1.05,
];
const PI_AMPLITUDE: f64 = 0.131_305_865_251_639_3;

#[derive(Debug)]
struct ReadyPoint {
    scheduled: Scheduled,
    controller_bytes: Vec<u8>,
}

fn pulse_train<'a>(
    target: &'a Target,
    carriers: &[i64],
    trained: u32,
) -> ExampleResult<Kernel<'a>> {
    let scale = Param::<f64>::new(0, "scale");
    let kernel = Kernel::new("pi_trains", target, |builder| {
        for &carrier in carriers {
            let qudit = builder.qudit(carrier)?;
            let mut drive = builder.drive_line(&qudit)?;
            let mut readout = builder.readout_line(&qudit)?;
            let duration = NS.checked_scale(40.0)?;
            let sigma = NS.checked_scale(10.0)?;
            if trained & (1 << carrier) != 0 {
                builder.repeat(0, 9, 1, |body| {
                    let pulse =
                        body.gaussian(duration, Expr::from(&scale) * PI_AMPLITUDE, sigma)?;
                    body.drive(&mut drive, pulse)
                })?;
            } else {
                let pulse = builder.gaussian(duration, PI_AMPLITUDE, sigma)?;
                builder.drive(&mut drive, pulse)?;
            }
            builder.sync(&mut [(&mut drive).into(), (&mut readout).into()])?;
            let pulse = builder.square(NS.checked_scale(300.0)?, 0.05)?;
            builder.readout(&mut readout, pulse)?;
        }
        Ok(())
    })?;
    Ok(kernel)
}

fn prepare(target: &Target, trained: u32) -> ExampleResult<Vec<ReadyPoint>> {
    let kernel = pulse_train(target, &QUDITS, trained)?;
    let compiled = compile(&kernel, &CompileOptions::default())?;
    let mut export = ExportOptions::new("transmon_surface17", target);
    export.sample_rate_ghz = Some(2.0);
    SCALES
        .into_iter()
        .map(|scale| {
            let scheduled = compiled.lower(&[Argument::Float(scale)])?;
            let controller_bytes = scheduled.export_v2(&export)?;
            Ok(ReadyPoint {
                scheduled,
                controller_bytes,
            })
        })
        .collect()
}

fn verify_program(point: &ReadyPoint, trained: u32) -> ExampleResult {
    let program = ControllerProgram::from_bytes(&point.controller_bytes)?;
    assert_eq!(program.events.len(), 12);
    assert_eq!(point.scheduled.duration_cycles()?, 1320);
    assert_eq!(
        program
            .events
            .iter()
            .filter(|event| event.kind == EventKind::Loop)
            .count(),
        trained.count_ones() as usize,
    );
    assert!(
        program
            .events
            .iter()
            .filter(|event| event.kind == EventKind::Loop)
            .all(|event| event.trips == Some(9)
                && event.period_cycles == Some(80)
                && event.body.len() == 1)
    );
    Ok(())
}

fn verify_drift(target: &Target) -> ExampleResult {
    // This pulse train is separable, so the four populations can be
    // propagated on their individual modes before the readouts start.
    let expected = [
        0.941_867_011_097_45,
        0.869_199_731_256_598_9,
        0.933_033_343_094_686_9,
        0.783_754_592_498_337_3,
    ];
    let thermal_populations = [0.021, 0.007, 0.015, 0.038];
    for ((carrier, expected), thermal) in QUDITS.into_iter().zip(expected).zip(thermal_populations)
    {
        let kernel = pulse_train(target, &[carrier], 1 << carrier)?;
        let compiled = compile(&kernel, &CompileOptions::default())?;
        let scheduled = compiled.lower(&[Argument::Float(1.0)])?;
        let result = scheduled.propagate_cpu(&CpuProgramOptions {
            modes: &[carrier],
            level_counts: &[2; 4],
            drive_scale_rad_per_ns: &[1.013, 1.025, 0.984, 0.968],
            t1_ns: &[29_100.0, 33_000.0, 65_500.0, 59_300.0],
            t2_ns: &[35_000.0, 13_500.0, 33_900.0, 74_300.0],
            thermal_populations: &thermal_populations,
            initial_density: &[
                Complex64::new(1.0 - thermal, 0.0),
                Complex64::new(0.0, 0.0),
                Complex64::new(0.0, 0.0),
                Complex64::new(thermal, 0.0),
            ],
            window_ns: Some([0.0, 360.0]),
            steps: 360,
            ..Default::default()
        })?;
        let population = result.probability(1).expect("two-level qudit");
        assert!(
            (population - expected).abs() < 1e-7,
            "{carrier}: {population} vs {expected}"
        );
        println!("qudit {carrier}: P(1) = {population:.6}");
    }
    Ok(())
}

fn main() -> ExampleResult {
    let target = transmon_target()?;
    let table: BTreeMap<_, _> = thread::scope(|scope| -> ExampleResult<_> {
        let build = |range: Range<u32>| {
            range
                .map(|trained| {
                    let points = prepare(&target, trained).map_err(|error| error.to_string())?;
                    Ok::<_, String>((trained, points))
                })
                .collect::<Result<Vec<_>, _>>()
        };
        let first = scope.spawn(move || build(1..8));
        let second = build(8..16)?;
        Ok(first
            .join()
            .expect("calibration worker panicked")?
            .into_iter()
            .chain(second)
            .collect())
    })?;
    assert_eq!(
        (table.len(), table.values().map(Vec::len).sum::<usize>()),
        (15, 135)
    );
    for (&trained, points) in &table {
        for point in points {
            verify_program(point, trained)?;
        }
    }
    // Outcome bits report which qudits failed the check between shots.
    let trained = 0b1010;
    let ready = &table[&trained];
    let on_demand = prepare(&target, trained)?;
    for (ready, on_demand) in ready.iter().zip(&on_demand) {
        assert_eq!(ready.controller_bytes, on_demand.controller_bytes);
    }
    println!("15 calibration branches, 135 bound controller programs");
    verify_drift(&target)?;
    Ok(())
}
