// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cudaq_pulse::{
    Argument, BuildResult, CompileOptions, NS, Param, SweepResult, Target, compile, kernel,
    simulation::{CpuProgramOptions, SimOptions, simulate_sweep, simulate_sweep_for_gate_metrics},
};
use serde::Deserialize;

#[derive(Deserialize)]
struct Fixture {
    amplitudes: Vec<f64>,
    detunings_hz: Vec<f64>,
    dt_ns: f64,
    anharmonicity_hz: f64,
    t1_ns: f64,
    t2_ns: f64,
    thermal_population: f64,
    drive_scale_rad_per_ns: f64,
    cases: Vec<Case>,
}

#[derive(Deserialize)]
struct Case {
    levels: i64,
    density: Vec<Vec<[f64; 2]>>,
}

#[test]
fn scheduled_rabi_chevron_matches_python() {
    let target = Target::from_json(include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../tests/parity/targets/transmon_surface17.json"
    )))
    .unwrap();
    let fixture: Fixture = serde_json::from_str(include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../tests/parity/simulation_chevron.json"
    )))
    .unwrap();
    #[kernel]
    fn chevron() -> BuildResult<()> {
        let qudit = qudit(0)?;
        let mut line = drive_line(&qudit)?;
        let amplitude = Param::<f64>::new(0, "amplitude");
        let detuning = Param::<f64>::new(1, "detuning_hz");
        shift_frequency(line.tone(), &detuning)?;
        let wave = gaussian(NS.checked_scale(32.0)?, &amplitude, NS.checked_scale(8.0)?)?;
        drive(&mut line, wave)
    }
    let kernel = chevron(&target).unwrap();
    let compiled = compile(&kernel, &CompileOptions::default()).unwrap();
    let no_arguments: [[Argument; 2]; 0] = [];
    for dt_ns in [0.0, -0.5, f64::NAN, f64::INFINITY] {
        let options = SimOptions {
            dt_ns: Some(dt_ns),
            ..SimOptions::default()
        };
        let result = simulate_sweep(&compiled, &[0], no_arguments, &options);
        let metrics = simulate_sweep_for_gate_metrics(&compiled, &[0], no_arguments, &options);
        for error in [result.err().unwrap(), metrics.err().unwrap()] {
            assert!(
                error
                    .to_string()
                    .contains("dt_ns must be finite and positive")
            );
        }
    }
    let options = SimOptions {
        dt_ns: Some(0.5),
        ..SimOptions::default()
    };
    assert_eq!(
        simulate_sweep(&compiled, &[0], no_arguments, &options)
            .unwrap()
            .size(),
        0
    );
    assert_eq!(
        simulate_sweep_for_gate_metrics(&compiled, &[0], no_arguments, &options)
            .unwrap()
            .size(),
        0
    );
    let conflicting = SimOptions {
        program: CpuProgramOptions {
            steps: 2,
            ..CpuProgramOptions::default()
        },
        ..options
    };
    let result = simulate_sweep(&compiled, &[0], no_arguments, &conflicting);
    let metrics = simulate_sweep_for_gate_metrics(&compiled, &[0], no_arguments, &conflicting);
    for error in [result.err().unwrap(), metrics.err().unwrap()] {
        assert!(
            error
                .to_string()
                .contains("choose dt_ns or a fixed step count")
        );
    }
    for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let rows = [[Argument::Float(0.0), Argument::Float(value)]];
        let result = simulate_sweep(&compiled, &[1], rows, &options);
        let metrics = simulate_sweep_for_gate_metrics(&compiled, &[1], rows, &options);
        for error in [result.err().unwrap(), metrics.err().unwrap()] {
            assert!(
                error
                    .to_string()
                    .contains("sweep row 0 argument 1 must be finite")
            );
        }
    }
    let shape = [fixture.amplitudes.len(), fixture.detunings_hz.len()];
    assert!(SweepResult::from_members(Vec::new(), &shape).is_err());

    for case in fixture.cases {
        let arguments = fixture.amplitudes.iter().flat_map(|&amplitude| {
            fixture
                .detunings_hz
                .iter()
                .map(move |&hz| [Argument::Float(amplitude), Argument::Float(hz)])
        });
        let sweep = simulate_sweep(
            &compiled,
            &shape,
            arguments,
            &SimOptions {
                program: CpuProgramOptions {
                    modes: &[0],
                    level_counts: &[case.levels],
                    anharmonicity_hz: &[fixture.anharmonicity_hz],
                    t1_ns: &[fixture.t1_ns],
                    t2_ns: &[fixture.t2_ns],
                    thermal_populations: &[fixture.thermal_population],
                    drive_scale_rad_per_ns: &[fixture.drive_scale_rad_per_ns],
                    ..CpuProgramOptions::default()
                },
                dt_ns: Some(fixture.dt_ns),
                ..SimOptions::default()
            },
        )
        .unwrap();
        assert_eq!(sweep.shape(), shape);
        let first = &sweep.members()[0];
        let empty_shape = [0, shape[1]];
        let empty = sweep.select(&[], &empty_shape).unwrap();
        assert_eq!(
            empty,
            SweepResult::from_members_with_first(Vec::new(), &empty_shape, first).unwrap()
        );
        assert_eq!(empty.shape(), empty_shape);
        assert_eq!(empty.qudits(), sweep.qudits());
        assert_eq!(empty.dims(), sweep.dims());
        assert!(empty.members().is_empty());
        assert_eq!(empty.density_matrices().len(), 0);
        assert_eq!(empty.level_population(0, 1), Some(Vec::new()));
        assert_eq!(empty.level_populations(0), Some(Vec::new()));
        assert_eq!(empty.level_populations(-1), None);
        assert_eq!(empty.level_population(0, usize::MAX), None);
        assert_eq!(empty.select(&[], &empty_shape).unwrap(), empty);
        let reordered = sweep.select(&[1, 0], &[2]).unwrap();
        assert_eq!(reordered.get(&[0]), Some(&sweep.members()[1]));
        assert_eq!(reordered.get(&[1]), Some(first));
        assert!(sweep.select(&[sweep.size()], &[1]).is_err());
        assert!(sweep.select(&[], &[1]).is_err());
        let shape = [shape[1], shape[0]];
        let reshaped = SweepResult::from_members(sweep.members().to_vec(), &shape).unwrap();
        assert_eq!(reshaped.shape(), shape);
        assert_eq!(reshaped.get(&[1, 0]), sweep.members().get(shape[1]));
        assert_eq!(reshaped.members().len(), case.density.len());
        for (index, (actual, expected)) in reshaped.members().iter().zip(case.density).enumerate() {
            let actual = actual.density.density();
            assert_eq!(actual.len(), expected.len());
            for (cell, (actual, [real, imag])) in actual.iter().zip(expected).enumerate() {
                let error = (actual.real - real).hypot(actual.imaginary - imag);
                assert!(
                    error <= 1e-9,
                    "{} levels, member {index}, cell {cell}: {actual:?} != [{real}, {imag}]",
                    case.levels,
                );
            }
        }
    }
}
