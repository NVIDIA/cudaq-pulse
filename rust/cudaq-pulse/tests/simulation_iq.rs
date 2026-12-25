// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cudaq_pulse::{
    CompileOptions, Kernel, Target, compile,
    simulation::{
        Complex64, CpuProgramOptions, IqRelaxation, IqResonator, IqWindow, SimOptions, simulate,
    },
};
use serde::Deserialize;

#[derive(Deserialize)]
struct Reference {
    shots: usize,
    cycles: usize,
    points: Moments,
    windows: Vec<Cycle>,
}

#[derive(Deserialize)]
struct Cycle {
    cycle: usize,
    moments: Moments,
}

#[derive(Deserialize)]
struct Moments {
    mean: [f64; 2],
    variance: [f64; 2],
}

fn check_moments(samples: &[Complex64], expected: &Moments, mean_error: f64, variance_error: f64) {
    for (index, component) in [|z: &Complex64| z.real, |z: &Complex64| z.imaginary]
        .into_iter()
        .enumerate()
    {
        let mean = samples.iter().map(component).sum::<f64>() / samples.len() as f64;
        let variance = samples
            .iter()
            .map(|z| (component(z) - mean).powi(2))
            .sum::<f64>()
            / samples.len() as f64;
        assert!(
            (mean - expected.mean[index]).abs() < mean_error,
            "mean: Rust {mean}, Python {}",
            expected.mean[index]
        );
        assert!(
            (variance - expected.variance[index]).abs() < variance_error,
            "variance: Rust {variance}, Python {}",
            expected.variance[index]
        );
    }
}

#[test]
fn shaped_weighted_acquisition_matches_python() {
    let reference: Reference =
        serde_json::from_str(include_str!("../../../tests/parity/weighted_iq.json")).unwrap();
    let target = Target::from_json(include_bytes!(
        "../../../docs/rust/targets/transmon_surface17.json"
    ))
    .unwrap();
    let kernel = Kernel::new("shaped_acquisition", &target, |builder| {
        let qudit = builder.qudit(0)?;
        let mut line = builder.readout_line(&qudit)?;
        builder.set_frequency(line.tone(), 6.701e9)?;
        let shaped = builder.gaussian_square(240, 0.08, 16, 48)?;
        let signal = builder.probe(&mut line, shaped)?;
        let weights = builder.square_complex(256, 0.6, 0.8)?;
        builder.acquire(signal, weights, 40, &[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])?;
        builder.wait(&mut line, 80)
    })
    .unwrap();
    let program = compile(&kernel, &CompileOptions::default())
        .unwrap()
        .lower(&[])
        .unwrap();
    let result = simulate(
        &program,
        &SimOptions {
            program: CpuProgramOptions {
                modes: &[0],
                level_counts: &[2],
                ..Default::default()
            },
            shots_count: Some(reference.shots),
            seed: Some(73),
            ..Default::default()
        },
    )
    .unwrap();
    assert!(result.true_records().unwrap().iter().all(|row| row == &[0]));
    let readout = IqResonator {
        dispersive_shift_hz: -2.0e6,
        linewidth_hz: 6.3e6,
        photons_at_unit_amplitude: 1600.0,
        efficiency: 0.4,
    }
    .sample_window(
        &program,
        &result,
        &IqWindow {
            resonator_frequency_hz: Some(6.7e9),
            phase_rad: 0.25,
            delay_ns: 9.25,
            ..Default::default()
        },
        73,
    )
    .unwrap();
    assert_eq!(readout.cycles(), reference.cycles);
    assert_eq!(readout.points().len(), reference.shots);
    assert!(
        readout
            .weights()
            .iter()
            .all(|w| *w == Complex64::new(0.6, 0.8))
    );
    check_moments(readout.points(), &reference.points, 0.06, 0.06);
    let mut windows = vec![Vec::new(); reference.windows.len()];
    let time_scale = (1.0 / target.clock_ghz() / reference.cycles as f64).sqrt();
    for (shot, expected) in readout.points().iter().enumerate() {
        let trace = readout.trace(shot).unwrap();
        for (window, expected) in windows.iter_mut().zip(&reference.windows) {
            window.push(trace[expected.cycle]);
        }
        let real = trace
            .iter()
            .zip(readout.weights())
            .map(|(z, w)| z.real * w.real + z.imaginary * w.imaginary)
            .sum::<f64>();
        let imaginary = trace
            .iter()
            .zip(readout.weights())
            .map(|(z, w)| z.imaginary * w.real - z.real * w.imaginary)
            .sum::<f64>();
        assert!(
            (real * time_scale - expected.real).hypot(imaginary * time_scale - expected.imaginary)
                < 1e-11
        );
    }
    for (samples, expected) in windows.iter().zip(&reference.windows) {
        check_moments(samples, &expected.moments, 0.09, 0.09);
    }
}

#[derive(Deserialize)]
struct RelaxationReference {
    shots: usize,
    cycles: usize,
    cases: Vec<RelaxationCase>,
}

#[derive(Deserialize)]
struct RelaxationCase {
    readout_model: String,
    grouped: [ByLevel; 2],
}

#[derive(Deserialize)]
struct ByLevel {
    points: Moments,
    cycles: Vec<Cycle>,
}

#[test]
fn two_level_relaxation_matches_python_readout_models() {
    let reference: RelaxationReference =
        serde_json::from_str(include_str!("../../../tests/parity/relaxing_iq.json")).unwrap();
    let target = Target::from_json(include_bytes!(
        "../../../docs/rust/targets/transmon_surface17.json"
    ))
    .unwrap();
    let kernel = Kernel::new("relaxing_readout", &target, |builder| {
        let qudit = builder.qudit(0)?;
        let mut line = builder.readout_line(&qudit)?;
        let envelope = builder.square(400, 0.12)?;
        builder.readout(&mut line, envelope)?;
        Ok(())
    })
    .unwrap();
    let program = compile(&kernel, &CompileOptions::default())
        .unwrap()
        .lower(&[])
        .unwrap();
    let result = simulate(
        &program,
        &SimOptions {
            program: CpuProgramOptions {
                modes: &[0],
                level_counts: &[2],
                t1_ns: &[150.0],
                ..Default::default()
            },
            initial_state_vector: Some(&[Complex64::default(), Complex64::new(1.0, 0.0)]),
            shots_count: Some(reference.shots),
            seed: Some(73),
            ..Default::default()
        },
    )
    .unwrap();
    let resonator = IqResonator {
        dispersive_shift_hz: -2.0e6,
        linewidth_hz: 6.3e6,
        photons_at_unit_amplitude: 1600.0,
        efficiency: 0.5,
    };
    for case in reference.cases {
        let during_window = match case.readout_model.as_str() {
            "model" => false,
            "model_with_decay" => true,
            other => panic!("unexpected Python model {other}"),
        };
        let iq = resonator
            .sample_window(
                &program,
                &result,
                &IqWindow {
                    relaxation: Some(IqRelaxation {
                        t1_ns: 150.0,
                        thermal_population: 0.0,
                        during_window,
                    }),
                    ..Default::default()
                },
                73,
            )
            .unwrap();
        assert_eq!(iq.cycles(), reference.cycles);
        let mut grouped_points: [Vec<Complex64>; 2] = Default::default();
        let mut grouped_cycles = case
            .grouped
            .each_ref()
            .map(|group| vec![Vec::new(); group.cycles.len()]);
        let normalization = (1.0 / target.clock_ghz() / iq.cycles() as f64).sqrt();
        for (shot, (record, point)) in result
            .true_records()
            .unwrap()
            .iter()
            .zip(iq.points())
            .enumerate()
        {
            let level = record[0] as usize;
            let trace = iq.trace(shot).unwrap();
            grouped_points[level].push(*point);
            for (samples, at) in grouped_cycles[level]
                .iter_mut()
                .zip(&case.grouped[level].cycles)
            {
                samples.push(trace[at.cycle]);
            }
            let real = trace.iter().map(|z| z.real).sum::<f64>() * normalization;
            let imaginary = trace.iter().map(|z| z.imaginary).sum::<f64>() * normalization;
            assert!((real - point.real).hypot(imaginary - point.imaginary) < 1e-11);
        }
        for (level, group) in case.grouped.iter().enumerate() {
            check_moments(&grouped_points[level], &group.points, 0.12, 0.21);
            for (samples, at) in grouped_cycles[level].iter().zip(&group.cycles) {
                check_moments(samples, &at.moments, 0.12, 0.18);
            }
        }
    }
}
