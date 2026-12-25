// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::f64::consts::FRAC_1_SQRT_2;

use cudaq_pulse::{
    CompileOptions, Kernel, Scheduled, Target, compile,
    simulation::{
        BranchCoverage, CollapseEntry, CollapseOperator, Complex64, CpuProgramOptions, IqAmplifier,
        IqCallbackModel, IqReceiver, IqRelaxation, IqResonator, IqTransition,
        IqTransitionRelaxation, IqWindow, ReadoutIq, SimOptions, SimulationResult, simulate,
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
    count: Option<usize>,
    fourth: Option<[f64; 2]>,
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

fn check_conditional_moments(samples: &[Complex64], expected: &Moments) {
    // Each final-level group can be a mixture of distant starting levels.
    // Use the fourth moments to estimate the variance's sampling error.
    let count = samples.len() as f64;
    let python_count = expected.count.unwrap() as f64;
    for (index, component) in [|z: &Complex64| z.real, |z: &Complex64| z.imaginary]
        .into_iter()
        .enumerate()
    {
        let mean = samples.iter().map(component).sum::<f64>() / count;
        let variance = samples
            .iter()
            .map(|z| (component(z) - mean).powi(2))
            .sum::<f64>()
            / count;
        let fourth = samples
            .iter()
            .map(|z| (component(z) - mean).powi(4))
            .sum::<f64>()
            / count;
        let python_variance = expected.variance[index];
        let python_fourth = expected.fourth.unwrap()[index];
        let mean_error = (variance / count + python_variance / python_count).sqrt();
        let variance_error = ((fourth - variance.powi(2)) / count
            + (python_fourth - python_variance.powi(2)) / python_count)
            .sqrt();
        assert!(
            (mean - expected.mean[index]).abs() < 4.0 * mean_error,
            "mean {mean} versus {}",
            expected.mean[index]
        );
        assert!(
            (variance - python_variance).abs() < 4.0 * variance_error,
            "variance {variance} versus {python_variance}"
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
    let resonator = IqResonator {
        dispersive_shift_hz: -2.0e6,
        linewidth_hz: 6.3e6,
        photons_at_unit_amplitude: 1600.0,
        efficiency: 0.4,
    };
    let settings = IqReceiver {
        resonator_frequency_hz: Some(6.7e9),
        phase_rad: 0.25,
        delay_ns: 9.25,
        ..Default::default()
    };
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
            iq: true,
            iq_callbacks: &[IqCallbackModel {
                qudit: 0,
                resonator,
                receiver: settings,
            }],
            ..Default::default()
        },
    )
    .unwrap();
    assert!(result.true_records().unwrap().iter().all(|row| row == &[0]));
    let readout = resonator
        .sample_window(
            &program,
            &result,
            &IqWindow {
                resonator_frequency_hz: settings.resonator_frequency_hz,
                phase_rad: settings.phase_rad,
                delay_ns: settings.delay_ns,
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
    let first_trace = result.iq_trace(0).unwrap().next().unwrap().unwrap();
    let points: Vec<_> = result
        .iq()
        .unwrap()
        .iter()
        .map(|row| row[0].unwrap())
        .collect();
    assert_eq!(
        first_trace,
        result.iq_trace(0).unwrap().next().unwrap().unwrap()
    );
    check_moments(&points, &reference.points, 0.06, 0.06);
    let mut windows = vec![Vec::new(); reference.windows.len()];
    let time_scale = (1.0 / target.clock_ghz() / reference.cycles as f64).sqrt();
    for (trace, expected) in result.iq_trace(0).unwrap().zip(points) {
        let trace = trace.unwrap();
        assert_eq!(trace.samples.len(), reference.cycles);
        assert_eq!(trace.weights, readout.weights());
        for (window, expected) in windows.iter_mut().zip(&reference.windows) {
            window.push(trace.samples[expected.cycle]);
        }
        let real = trace
            .samples
            .iter()
            .zip(trace.weights)
            .map(|(z, w)| z.real * w.real + z.imaginary * w.imaginary)
            .sum::<f64>();
        let imaginary = trace
            .samples
            .iter()
            .zip(trace.weights)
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
    probability_by_level: Option<Vec<f64>>,
}

#[derive(Deserialize)]
struct RelaxationCase {
    readout_model: String,
    grouped: Vec<ByLevel>,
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
    let options = SimOptions {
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
    };
    let result = simulate(&program, &options).unwrap();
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
        let relaxation = Some(IqRelaxation {
            t1_ns: 150.0,
            thermal_population: 0.0,
            during_window,
        });
        let iq = resonator
            .sample_window(
                &program,
                &result,
                &IqWindow {
                    relaxation,
                    ..Default::default()
                },
                73,
            )
            .unwrap();
        assert_eq!(iq.cycles(), reference.cycles);
        let retained = simulate(
            &program,
            &SimOptions {
                iq: true,
                iq_callbacks: &[IqCallbackModel {
                    qudit: 0,
                    resonator,
                    receiver: IqReceiver {
                        relaxation,
                        ..Default::default()
                    },
                }],
                ..options
            },
        )
        .unwrap();
        assert_eq!(retained.true_records(), result.true_records());
        let retained_points = retained.iq().unwrap();
        let mut retained_groups: [Vec<Complex64>; 2] = Default::default();
        let mut grouped_points: [Vec<Complex64>; 2] = Default::default();
        let mut grouped_cycles: Vec<_> = case
            .grouped
            .iter()
            .map(|group| vec![Vec::new(); group.cycles.len()])
            .collect();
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
            retained_groups[level].push(retained_points[shot][0].unwrap());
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
            check_moments(&retained_groups[level], &group.points, 0.12, 0.21);
            for (samples, at) in grouped_cycles[level].iter().zip(&group.cycles) {
                check_moments(samples, &at.moments, 0.12, 0.18);
            }
        }
    }
}

#[derive(Deserialize)]
struct QutritReference {
    initial: [f64; 3],
    thermal: f64,
    readout: RelaxationReference,
}

fn qutrit_readout() -> (Scheduled, IqResonator) {
    let target = Target::from_json(include_bytes!(
        "../../../docs/rust/targets/transmon_surface17.json"
    ))
    .unwrap();
    let kernel = Kernel::new("relaxing_qutrit_readout", &target, |builder| {
        let qudit = builder.qudit(0)?;
        let mut receiver = builder.readout_line(&qudit)?;
        let envelope = builder.square(400, 0.12)?;
        builder.readout(&mut receiver, envelope)?;
        Ok(())
    })
    .unwrap();
    let program = compile(&kernel, &CompileOptions::default())
        .unwrap()
        .lower(&[])
        .unwrap();
    let resonator = IqResonator {
        dispersive_shift_hz: -2.0e6,
        linewidth_hz: 6.3e6,
        photons_at_unit_amplitude: 1600.0,
        efficiency: 0.5,
    };
    (program, resonator)
}

fn check_qutrit_readout(
    result: &SimulationResult,
    standalone: &ReadoutIq,
    window_cycles: usize,
    grouped: &[ByLevel],
) {
    let mut points: [Vec<_>; 3] = Default::default();
    let mut standalone_groups: [Vec<_>; 3] = Default::default();
    let mut cycles: Vec<_> = grouped
        .iter()
        .map(|level| vec![Vec::new(); level.cycles.len()])
        .collect();
    for (shot, ((row, trace), record)) in result
        .iq()
        .unwrap()
        .iter()
        .zip(result.iq_trace(0).unwrap())
        .zip(result.true_records().unwrap())
        .enumerate()
    {
        let level = record[0] as usize;
        let point = row[0].unwrap();
        let trace = trace.unwrap();
        assert_eq!(trace.samples.len(), window_cycles);
        let scale = (trace.dt_ns / trace.samples.len() as f64).sqrt();
        let i = trace.samples.iter().map(|value| value.real).sum::<f64>() * scale;
        let q = trace
            .samples
            .iter()
            .map(|value| value.imaginary)
            .sum::<f64>()
            * scale;
        assert!((i - point.real).hypot(q - point.imaginary) < 1e-11);
        points[level].push(point);
        standalone_groups[level].push(standalone.points()[shot]);
        for (samples, at) in cycles[level].iter_mut().zip(&grouped[level].cycles) {
            samples.push(trace.samples[at.cycle]);
        }
    }
    for (level, group) in grouped.iter().enumerate() {
        assert!(points[level].len() > 250);
        check_conditional_moments(&points[level], &group.points);
        check_conditional_moments(&standalone_groups[level], &group.points);
        for (samples, at) in cycles[level].iter().zip(&group.cycles) {
            check_conditional_moments(samples, &at.moments);
        }
    }
}

#[test]
fn qutrit_iq_relaxation_follows_the_python_cascade() {
    let reference: Vec<QutritReference> = serde_json::from_str(include_str!(
        "../../../tests/parity/relaxing_qutrit_iq.json"
    ))
    .unwrap();
    let (program, resonator) = qutrit_readout();
    for preset in reference {
        for case in preset.readout.cases {
            let relaxation = Some(IqRelaxation {
                t1_ns: 150.0,
                thermal_population: preset.thermal,
                during_window: case.readout_model == "model_with_decay",
            });
            let models = [IqCallbackModel {
                qudit: 0,
                resonator,
                receiver: IqReceiver {
                    relaxation,
                    ..Default::default()
                },
            }];
            let result = simulate(
                &program,
                &SimOptions {
                    program: CpuProgramOptions {
                        modes: &[0],
                        level_counts: &[3],
                        t1_ns: &[150.0],
                        thermal_populations: &[preset.thermal],
                        ..Default::default()
                    },
                    initial_state_vector: Some(
                        &preset.initial.map(|value| Complex64::new(value, 0.0)),
                    ),
                    shots_count: Some(preset.readout.shots),
                    seed: Some(73),
                    iq: true,
                    iq_callbacks: &models,
                    ..Default::default()
                },
            )
            .unwrap();
            let standalone = resonator
                .sample_window(
                    &program,
                    &result,
                    &IqWindow {
                        relaxation,
                        ..Default::default()
                    },
                    73,
                )
                .unwrap();
            check_qutrit_readout(&result, &standalone, preset.readout.cycles, &case.grouped);
        }
    }
}

#[derive(Deserialize)]
struct TransitionReference {
    initial: [f64; 3],
    t1_ns: Vec<(usize, usize, f64)>,
    readout: RelaxationReference,
}

#[test]
fn explicit_transition_iq_matches_python_for_a_ladder_and_a_direct_jump() {
    let reference: Vec<TransitionReference> = serde_json::from_str(include_str!(
        "../../../tests/parity/relaxing_transition_iq.json"
    ))
    .unwrap();
    let (program, resonator) = qutrit_readout();
    for preset in reference {
        let transitions: Vec<_> = preset
            .t1_ns
            .iter()
            .map(|&(from, to, t1_ns)| IqTransition { from, to, t1_ns })
            .collect();
        let entries: Vec<_> = transitions
            .iter()
            .map(|transition| {
                [CollapseEntry {
                    row: transition.to as i64,
                    column: transition.from as i64,
                    amplitude: transition.t1_ns.sqrt().recip(),
                }]
            })
            .collect();
        let operators: Vec<_> = entries
            .iter()
            .map(|entries| CollapseOperator {
                carrier: 0,
                entries,
            })
            .collect();
        for case in preset.readout.cases {
            let relaxation = Some(IqTransitionRelaxation {
                transitions: &transitions,
                during_window: case.readout_model == "model_with_decay",
            });
            let result = simulate(
                &program,
                &SimOptions {
                    program: CpuProgramOptions {
                        modes: &[0],
                        level_counts: &[3],
                        collapse_operators: &operators,
                        ..Default::default()
                    },
                    initial_state_vector: Some(
                        &preset.initial.map(|value| Complex64::new(value, 0.0)),
                    ),
                    shots_count: Some(preset.readout.shots),
                    seed: Some(73),
                    iq: true,
                    iq_callbacks: &[IqCallbackModel {
                        qudit: 0,
                        resonator,
                        receiver: IqReceiver {
                            transition_relaxation: relaxation,
                            ..Default::default()
                        },
                    }],
                    ..Default::default()
                },
            )
            .unwrap();
            for branch in &result.branches {
                let true_level = branch.true_levels()[0] as usize;
                let expected = preset.readout.probability_by_level.as_ref().unwrap()[true_level];
                assert!((branch.probability - expected).abs() < 1e-9);
            }
            let standalone = resonator
                .sample_window(
                    &program,
                    &result,
                    &IqWindow {
                        transition_relaxation: relaxation,
                        ..Default::default()
                    },
                    73,
                )
                .unwrap();
            check_qutrit_readout(&result, &standalone, preset.readout.cycles, &case.grouped);
        }
    }
}

#[test]
fn result_iq_keeps_skipped_windows_and_postselected_rows() {
    let target = Target::from_json(include_bytes!(
        "../../../docs/rust/targets/transmon_surface17.json"
    ))
    .unwrap();
    let kernel = Kernel::new("conditional_readout", &target, |builder| {
        let qudit = builder.qudit(0)?;
        let mut receiver = builder.readout_line(&qudit)?;
        let envelope = builder.square(80, 0.08)?;
        let first = builder.readout(&mut receiver, envelope)?;
        builder.if_(first, |builder, excited| {
            if excited {
                let envelope = builder.square(120, 0.08)?;
                builder.readout(&mut receiver, envelope)?;
            }
            Ok(())
        })
    })
    .unwrap();
    let program = compile(&kernel, &CompileOptions::default())
        .unwrap()
        .lower(&[])
        .unwrap();
    let settings = SimOptions {
        program: CpuProgramOptions {
            modes: &[0],
            level_counts: &[2],
            ..Default::default()
        },
        shots_count: Some(128),
        initial_state_vector: Some(&[Complex64::new(FRAC_1_SQRT_2, 0.0); 2]),
        seed: Some(97),
        ..Default::default()
    };
    assert!(simulate(&program, &settings).unwrap().iq().is_err());
    let model = IqCallbackModel {
        qudit: 0,
        resonator: IqResonator {
            dispersive_shift_hz: -2.0e6,
            linewidth_hz: 6.3e6,
            photons_at_unit_amplitude: 1600.0,
            efficiency: 0.5,
        },
        receiver: Default::default(),
    };
    for branches in [BranchCoverage::All, BranchCoverage::Sampled] {
        let result = simulate(
            &program,
            &SimOptions {
                branches,
                iq: true,
                iq_callbacks: &[model],
                ..settings
            },
        )
        .unwrap();
        let kept = result.postselect(|branch| branch.levels[0] == 1).unwrap();
        assert!(result.iq_trace(2).is_err());
        let rows = result.iq().unwrap();
        let traces = result.iq_trace(1).unwrap();
        let records = result.records.as_ref().unwrap();
        let mut kept_shot = 0;
        for ((row, trace), record) in rows.iter().zip(traces).zip(records) {
            assert!(row[0].is_some());
            assert_eq!(row[1].is_none(), record[1] == -1);
            assert_eq!(trace.is_none(), record[1] == -1);
            if let Some(trace) = trace {
                assert_eq!(trace.samples.len(), 120);
                assert_eq!(*row, kept.iq().unwrap()[kept_shot]);
                assert_eq!(
                    trace,
                    kept.iq_trace(1).unwrap().nth(kept_shot).unwrap().unwrap()
                );
                kept_shot += 1;
            }
        }
        assert!((32..96).contains(&kept_shot));
        assert_eq!(kept_shot, kept.iq().unwrap().len());
    }
}

#[derive(Deserialize)]
struct AmplifiedReference {
    shots: usize,
    cycles: usize,
    frequency_hz: f64,
    cases: Vec<AmplifiedCase>,
}

#[derive(Deserialize)]
struct AmplifiedCase {
    loss: f64,
    efficiency: Option<f64>,
    stages: Vec<(f64, f64)>,
    grouped: [ByLevel; 2],
}

#[test]
fn receiver_loss_and_amplifiers_match_python_points_and_traces() {
    let reference: AmplifiedReference =
        serde_json::from_str(include_str!("../../../tests/parity/amplified_iq.json")).unwrap();
    let target = Target::from_json(include_bytes!(
        "../../../docs/rust/targets/transmon_surface17.json"
    ))
    .unwrap();
    let kernel = Kernel::new("amplified_readout", &target, |builder| {
        let qudit = builder.qudit(0)?;
        let mut line = builder.readout_line(&qudit)?;
        builder.set_frequency(line.tone(), reference.frequency_hz)?;
        let envelope = builder.square(400, 0.05)?;
        builder.readout(&mut line, envelope)?;
        Ok(())
    })
    .unwrap();
    let program = compile(&kernel, &CompileOptions::default())
        .unwrap()
        .lower(&[])
        .unwrap();
    for case in reference.cases {
        let stages: Vec<_> = case
            .stages
            .iter()
            .map(|&(gain_db, noise_temperature_k)| IqAmplifier {
                gain_db,
                noise_temperature_k,
            })
            .collect();
        let resonator = IqResonator {
            dispersive_shift_hz: -2.0e6,
            linewidth_hz: 6.3e6,
            photons_at_unit_amplitude: 1600.0,
            efficiency: case.efficiency.unwrap_or(0.5),
        };
        let model = IqCallbackModel {
            qudit: 0,
            resonator,
            receiver: IqReceiver {
                resonator_frequency_hz: Some(reference.frequency_hz),
                loss_db: case.loss,
                amplifiers: &stages,
                ..Default::default()
            },
        };
        let result = simulate(
            &program,
            &SimOptions {
                program: CpuProgramOptions {
                    modes: &[0],
                    level_counts: &[2],
                    ..Default::default()
                },
                initial_state_vector: Some(&[Complex64::new(FRAC_1_SQRT_2, 0.0); 2]),
                shots_count: Some(reference.shots),
                seed: Some(83),
                iq: true,
                iq_callbacks: &[model],
                ..Default::default()
            },
        )
        .unwrap();
        let window = IqWindow {
            resonator_frequency_hz: model.receiver.resonator_frequency_hz,
            loss_db: case.loss,
            amplifiers: &stages,
            ..Default::default()
        };
        let standalone = resonator
            .sample_window(&program, &result, &window, 83)
            .unwrap();
        let mut points: [Vec<_>; 2] = Default::default();
        let mut standalone_points: [Vec<_>; 2] = Default::default();
        let mut cycles = case
            .grouped
            .each_ref()
            .map(|level| vec![Vec::new(); level.cycles.len()]);
        for (shot, ((iq, trace), record)) in result
            .iq()
            .unwrap()
            .iter()
            .zip(result.iq_trace(0).unwrap())
            .zip(result.true_records().unwrap())
            .enumerate()
        {
            let point = iq[0].unwrap();
            let trace = trace.unwrap();
            assert_eq!(trace.samples.len(), reference.cycles);
            let normalize = (trace.dt_ns / reference.cycles as f64).sqrt();
            let i = trace.samples.iter().map(|value| value.real).sum::<f64>() * normalize;
            let q = trace
                .samples
                .iter()
                .map(|value| value.imaginary)
                .sum::<f64>()
                * normalize;
            assert!((i - point.real).hypot(q - point.imaginary) < 1e-8);
            let level = record[0] as usize;
            points[level].push(point);
            standalone_points[level].push(standalone.points()[shot]);
            for (samples, at) in cycles[level].iter_mut().zip(&case.grouped[level].cycles) {
                samples.push(trace.samples[at.cycle]);
            }
        }
        for (level, group) in case.grouped.iter().enumerate() {
            check_conditional_moments(&points[level], &group.points);
            check_conditional_moments(&standalone_points[level], &group.points);
            for (samples, at) in cycles[level].iter().zip(&group.cycles) {
                check_conditional_moments(samples, &at.moments);
            }
        }
    }
}
