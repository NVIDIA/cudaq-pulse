// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::f64::consts::{FRAC_1_SQRT_2, PI};

use cudaq_pulse::{
    Argument, BuildResult, CompileOptions, IrLevel, Kernel, NS, Param, Target, compile,
    simulation::{
        CollapseEntry, CollapseOperator, Complex64, CpuProgramOptions, IqAmplifier,
        IqCallbackModel, IqReceiver, IqRelaxation, IqResonator, IqTransition,
        IqTransitionRelaxation, ReadoutAssignment, SimOptions, simulate, simulate_sweep,
    },
};
use serde::Deserialize;

#[derive(Deserialize)]
struct IqReference {
    shots: usize,
    cycles: usize,
    points: Moments,
    first_cycle: Moments,
    last_cycle: Moments,
}

#[derive(Deserialize)]
struct Moments {
    mean: [f64; 2],
    variance: [f64; 2],
}

fn compare_moments(samples: &[Complex64], expected: &Moments, tolerance: f64) {
    for (index, component) in [|z: &Complex64| z.real, |z: &Complex64| z.imaginary]
        .into_iter()
        .enumerate()
    {
        let mean = samples.iter().map(component).sum::<f64>() / samples.len() as f64;
        let variance = samples
            .iter()
            .map(|sample| (component(sample) - mean).powi(2))
            .sum::<f64>()
            / samples.len() as f64;
        assert!((mean - expected.mean[index]).abs() < tolerance);
        assert!((variance - expected.variance[index]).abs() < tolerance);
    }
}

// [docs:rabi]
fn rabi(target: &Target) -> BuildResult<Kernel<'_>> {
    Kernel::new("rabi", target, |kernel| {
        let qudit = kernel.qudit(0)?;
        let mut drive = kernel.drive_line(&qudit)?;
        let mut readout = kernel.readout_line(&qudit)?;
        let amplitude = Param::<f64>::new(0, "amplitude");
        let flip = kernel.gaussian(NS.checked_scale(32.0)?, &amplitude, NS.checked_scale(8.0)?)?;
        kernel.drive(&mut drive, flip)?;
        kernel.sync(&mut [(&mut drive).into(), (&mut readout).into()])?;
        let probe = kernel.square(NS.checked_scale(300.0)?, 0.05)?;
        kernel.readout(&mut readout, probe)?;
        Ok(())
    })
}
// [/docs:rabi]

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // [docs:active_reset]
    docs_snippets::region("active_reset"); // docs:hide
    let target = Target::from_json(include_bytes!("../targets/transmon_surface17.json"))?;
    let options = CompileOptions::default();
    let active_reset = Kernel::new("active_reset", &target, |kernel| {
        let qudit = kernel.qudit(0)?;
        let mut drive = kernel.drive_line(&qudit)?;
        let mut readout = kernel.readout_line(&qudit)?;
        let probe = kernel.square(NS.checked_scale(500.0)?, 0.05)?;
        let pi_pulse = kernel.square(NS.checked_scale(20.0)?, PI / 20.0)?;
        let outcome = kernel.readout(&mut readout, probe)?;
        kernel.sync(&mut [(&mut drive).into(), (&mut readout).into()])?;
        kernel.if_(outcome, |kernel, excited| {
            if excited {
                kernel.drive(&mut drive, pi_pulse)?;
            }
            Ok(())
        })
    })?;
    let scheduled = compile(&active_reset, &options)?.lower(&[])?;
    let initial = [
        Complex64::new(FRAC_1_SQRT_2, 0.0),
        Complex64::new(FRAC_1_SQRT_2, 0.0),
        Complex64::default(),
    ];
    let reset_options = SimOptions {
        program: CpuProgramOptions {
            modes: &[0],
            level_counts: &[3],
            anharmonicity_hz: &[-200.0e6],
            t1_ns: &[50_000.0],
            t2_ns: &[30_000.0],
            drive_scale_rad_per_ns: &[1.0],
            ..CpuProgramOptions::default()
        },
        initial_state_vector: Some(&initial),
        shots_count: Some(1000),
        seed: Some(7),
        ..SimOptions::default()
    };
    let result = simulate(&scheduled, &reset_options)?;
    assert_eq!(result.density.dimension(), 3);
    assert!(result.level_population(0, 1).unwrap() < 0.03);
    assert_eq!(result.level_populations(0).unwrap().len(), 3);
    assert_eq!(result.branches.len(), 2);
    assert_eq!(result.records.as_ref().unwrap().len(), 1000);
    // [/docs:active_reset]

    // [docs:readout_assignment]
    docs_snippets::region("readout_assignment"); // docs:hide
    let two_outcomes = ReadoutAssignment {
        qudit: 0,
        probabilities: &[&[0.98, 0.02], &[0.10, 0.90], &[0.25, 0.75]],
    };
    // [/docs:readout_assignment]
    let result_with_assignment = simulate(
        &scheduled,
        &SimOptions {
            readout_assignments: &[two_outcomes],
            ..reset_options
        },
    )?;
    assert!(
        result_with_assignment
            .branches
            .iter()
            .all(|branch| branch.levels[0] < 2)
    );

    // [docs:sweep_assignment]
    docs_snippets::region("sweep_assignment"); // docs:hide
    for error in [0.0, 0.01, 0.05] {
        let matrix: &[&[f64]] = &[&[1.0 - error, error], &[error, 1.0 - error]];
        let swept = simulate(
            &scheduled,
            &SimOptions {
                readout_assignments: &[ReadoutAssignment {
                    qudit: 0,
                    probabilities: matrix,
                }],
                ..reset_options
            },
        )?;
        let reported = swept.records.as_ref().expect("shots were requested");
        let actual = swept.true_records().expect("shots were requested");
        let wrong = reported
            .iter()
            .zip(actual)
            .filter(|(report, truth)| report != truth)
            .count();
        let fraction = wrong as f64 / reported.len() as f64;
        assert!((fraction - error).abs() < 0.02);
    }
    // [/docs:sweep_assignment]

    // [docs:square_iq]
    docs_snippets::region("square_iq"); // docs:hide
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
    let iq_options = SimOptions {
        initial_state_vector: None,
        shots_count: Some(2000),
        seed: Some(11),
        iq: true,
        iq_callbacks: &[model],
        ..reset_options
    };
    let iq_result = simulate(&scheduled, &iq_options)?;
    let iq = iq_result.iq()?;
    let first_trace = iq_result
        .iq_trace(0)?
        .next()
        .flatten()
        .expect("first shot measured");
    println!(
        "IQ points: ({}, {})",
        iq.len(),
        iq_result.measurements.len()
    );
    println!("Trace samples per shot: {}", first_trace.samples.len());
    // [/docs:square_iq]

    let reference: IqReference =
        serde_json::from_str(include_str!("../../../tests/parity/square_iq.json"))?;
    assert_eq!(iq.len(), reference.shots);
    assert_eq!(first_trace.samples.len(), reference.cycles);
    assert_eq!(iq_result.iq_trace(0)?.next().flatten(), Some(first_trace));
    assert_eq!(simulate(&scheduled, &iq_options)?.iq()?, iq);
    assert_ne!(
        simulate(
            &scheduled,
            &SimOptions {
                seed: Some(12),
                ..iq_options
            }
        )?
        .iq()?,
        iq,
    );
    assert!(
        iq_result
            .true_records()
            .unwrap()
            .iter()
            .all(|row| row == &[0])
    );
    let dt_ns = 1.0 / target.clock_ghz();
    let weight = dt_ns / (reference.cycles as f64 * dt_ns).sqrt();
    let mut first_cycles = Vec::new();
    let mut last_cycles = Vec::new();
    let points: Vec<_> = iq.iter().map(|row| row[0].unwrap()).collect();
    for (trace, point) in iq_result.iq_trace(0)?.zip(&points) {
        let trace = trace.unwrap().samples;
        first_cycles.push(trace[0]);
        last_cycles.push(*trace.last().unwrap());
        let i = weight * trace.iter().map(|z| z.real).sum::<f64>();
        let q = weight * trace.iter().map(|z| z.imaginary).sum::<f64>();
        assert!((i - point.real).hypot(q - point.imaginary) < 1e-11);
    }
    compare_moments(&points, &reference.points, 0.07);
    compare_moments(&first_cycles, &reference.first_cycle, 0.12);
    compare_moments(&last_cycles, &reference.last_cycle, 0.12);

    // [docs:relaxing_qutrit_iq]
    docs_snippets::region("relaxing_qutrit_iq"); // docs:hide
    let mut qutrit_readout = model;
    qutrit_readout.receiver.relaxation = Some(IqRelaxation {
        t1_ns: 150.0,
        thermal_population: 0.0,
        during_window: true,
    });
    let qutrit_result = simulate(
        &scheduled,
        &SimOptions {
            program: CpuProgramOptions {
                t1_ns: &[150.0],
                t2_ns: &[],
                ..iq_options.program
            },
            initial_state_vector: Some(&[
                Complex64::default(),
                Complex64::default(),
                Complex64::new(1.0, 0.0),
            ]),
            iq_callbacks: &[qutrit_readout],
            ..iq_options
        },
    )?;
    let relaxed = qutrit_result.postselect(|branch| branch.true_levels()[0] == 0)?;
    let trace = relaxed.iq_trace(0)?.next().flatten().expect("readout shot");
    assert!(relaxed.acceptance > 0.9);
    assert_eq!(trace.samples.len(), 1000);
    // [/docs:relaxing_qutrit_iq]

    // [docs:transition_iq]
    docs_snippets::region("transition_iq"); // docs:hide
    let transition = IqTransition {
        from: 2,
        to: 0,
        t1_ns: 100.0,
    };
    let collapse = CollapseOperator {
        carrier: 0,
        entries: &[CollapseEntry {
            row: transition.to as i64,
            column: transition.from as i64,
            amplitude: transition.t1_ns.sqrt().recip(),
        }],
    };
    let relaxation_model = IqCallbackModel {
        receiver: IqReceiver {
            transition_relaxation: Some(IqTransitionRelaxation {
                transitions: &[transition],
                during_window: true,
            }),
            ..model.receiver
        },
        ..model
    };
    let transition_result = simulate(
        &scheduled,
        &SimOptions {
            program: CpuProgramOptions {
                t1_ns: &[0.0],
                t2_ns: &[0.0],
                collapse_operators: &[collapse],
                ..iq_options.program
            },
            initial_state_vector: Some(&[
                Complex64::default(),
                Complex64::default(),
                Complex64::new(1.0, 0.0),
            ]),
            iq_callbacks: &[relaxation_model],
            ..iq_options
        },
    )?;
    let directly_relaxed = transition_result.postselect(|branch| branch.true_levels()[0] == 0)?;
    assert!(directly_relaxed.acceptance > 0.98);
    let trace = directly_relaxed
        .iq_trace(0)?
        .next()
        .flatten()
        .expect("readout trace");
    assert_eq!(trace.samples.len(), 1000);
    // [/docs:transition_iq]

    // [docs:amplified_iq]
    docs_snippets::region("amplified_iq"); // docs:hide
    let stages = [
        IqAmplifier {
            gain_db: 20.0,
            noise_temperature_k: 0.3,
        },
        IqAmplifier {
            gain_db: 40.0,
            noise_temperature_k: 3.0,
        },
    ];
    let amplified_model = IqCallbackModel {
        receiver: IqReceiver {
            resonator_frequency_hz: Some(6.7e9),
            loss_db: 1.0,
            amplifiers: &stages,
            ..model.receiver
        },
        ..model
    };
    let amplified = simulate(
        &scheduled,
        &SimOptions {
            iq_callbacks: &[amplified_model],
            ..iq_options
        },
    )?;
    let point = amplified.iq()?[0][0].expect("first readout");
    let trace = amplified
        .iq_trace(0)?
        .next()
        .flatten()
        .expect("first trace");
    let normalize = (trace.dt_ns / trace.samples.len() as f64).sqrt();
    let integrated_i = trace.samples.iter().map(|sample| sample.real).sum::<f64>() * normalize;
    assert!((integrated_i - point.real).abs() < 1e-8);
    // [/docs:amplified_iq]

    // [docs:postselect]
    docs_snippets::region("postselect"); // docs:hide
    let kept = result.postselect(|branch| branch.levels[0] == 0)?;
    assert!((0.49..0.52).contains(&kept.acceptance));
    let dimension = kept.density.dimension();
    let trace: f64 = kept
        .density
        .density()
        .iter()
        .step_by(dimension + 1)
        .map(|entry| entry.real)
        .sum();
    assert!((trace - 1.0).abs() < 1e-12);
    assert!(kept.level_populations(0).unwrap()[0] > 0.99);
    // [/docs:postselect]

    // [docs:expectations]
    docs_snippets::region("expectations"); // docs:hide
    let excite_then_measure = Kernel::new("excite_then_measure", &target, |kernel| {
        let qudit = kernel.qudit(0)?;
        let mut drive = kernel.drive_line(&qudit)?;
        let mut readout = kernel.readout_line(&qudit)?;
        let turn = kernel.square(NS.checked_scale(10.0)?, PI / 20.0)?;
        let probe = kernel.square(NS.checked_scale(500.0)?, 0.05)?;
        kernel.drive(&mut drive, turn)?;
        kernel.expectation(&[qudit], "number")?;
        kernel.sync(&mut [(&mut drive).into(), (&mut readout).into()])?;
        kernel.readout(&mut readout, probe)?;
        kernel.expectation(&[qudit], "number")?;
        Ok(())
    })?;
    let mut number = [Complex64::default(); 9];
    number[4] = Complex64::new(1.0, 0.0);
    number[8] = Complex64::new(2.0, 0.0);
    let operators = [(0, number.as_slice()), (1, number.as_slice())];
    let program = compile(&excite_then_measure, &options)?.lower(&[])?;
    let result = simulate(
        &program,
        &SimOptions {
            initial_state_vector: None,
            expectations: &operators,
            ..reset_options
        },
    )?;
    let before = result.expectation(0).unwrap();
    let after = result.expectation(1).unwrap();
    let branch_zero = result
        .branches
        .iter()
        .find(|branch| branch.levels == [0])
        .unwrap();
    assert!((before.real - 0.5).abs() < 0.03);
    assert!((after.real - before.real).abs() < 0.03);
    assert!(branch_zero.values[&1].real.abs() < 1e-9);
    let records = result.records.as_ref().unwrap();
    assert_eq!(records.len(), 1000);
    let density = result.density.density();
    let retained = density[0].real + density[4].real;
    let code_density = [density[0], density[1], density[3], density[4]]
        .map(|entry| Complex64::new(entry.real / retained, entry.imaginary / retained));
    let leakage = 1.0 - retained;
    assert!((code_density[0].real + code_density[3].real - 1.0).abs() < 1e-12);
    assert!(leakage < 0.01);

    // [/docs:expectations]

    docs_snippets::region("rabi"); // docs:hide
    let rabi = compile(&rabi(&target)?, &options)?;

    // [docs:one_shot]
    docs_snippets::region("one_shot"); // docs:hide
    let cpu = SimOptions {
        program: CpuProgramOptions {
            modes: &[0],
            level_counts: &[3],
            anharmonicity_hz: &[-183_995_398.735_497_47],
            t1_ns: &[29_100.0],
            t2_ns: &[35_000.0],
            thermal_populations: &[0.021],
            ..CpuProgramOptions::default()
        },
        ..SimOptions::default()
    };
    let scheduled = rabi.lower(&[Argument::Float(0.16)])?;
    let single = simulate(
        &scheduled,
        &SimOptions {
            shots_count: Some(1),
            seed: Some(7),
            ..cpu
        },
    )?;
    let outcome = single.records.as_ref().unwrap()[0][0];
    println!("{outcome}");
    // [/docs:one_shot]

    // [docs:ensemble_and_shots]
    docs_snippets::region("ensemble_and_shots"); // docs:hide
    let ensemble = simulate(&scheduled, &cpu)?;
    println!("P(1) = {:.3}", ensemble.level_population(0, 1).unwrap());

    let shots = simulate(
        &scheduled,
        &SimOptions {
            shots_count: Some(1000),
            seed: Some(7),
            ..cpu
        },
    )?;
    let count = shots
        .records
        .unwrap()
        .iter()
        .filter(|row| row[0] == 1)
        .count();
    println!("{count} of 1000 shots read 1");
    // [/docs:ensemble_and_shots]

    // [docs:amplitude_sweep]
    docs_snippets::region("amplitude_sweep"); // docs:hide
    let amplitudes = (0..=40).map(|index| [Argument::Float(f64::from(index) / 100.0)]);
    let sweep = simulate_sweep(&rabi, &[41], amplitudes, &cpu)?;
    println!(
        "{} members, shape {:?}",
        sweep.members().len(),
        sweep.shape()
    );
    let populations = sweep.level_population(0, 1).unwrap();
    let displayed: Vec<_> = populations
        .iter()
        .step_by(8)
        .map(|value| format!("{value:.3}"))
        .collect();
    println!("{}", displayed.join(" "));
    let point = sweep.get(&[16]).unwrap();
    println!(
        "carriers {:?}, levels {:?}, {} measurement, {} branches, {:.0} to {:.0} ns",
        point.qudits,
        point.dims,
        point.measurements.len(),
        point.branches.len(),
        point.times_ns[0],
        point.times_ns[1]
    );
    // [/docs:amplitude_sweep]

    // [docs:chevron]
    docs_snippets::region("chevron"); // docs:hide
    let chevron = Kernel::new("chevron", &target, |kernel| {
        let qudit = kernel.qudit(0)?;
        let mut drive = kernel.drive_line(&qudit)?;
        let amplitude = Param::<f64>::new(0, "amplitude");
        let detuning_hz = Param::<f64>::new(1, "detuning_hz");
        kernel.shift_frequency(drive.tone(), &detuning_hz)?;
        let pulse = kernel.gaussian(NS.checked_scale(32.0)?, &amplitude, NS.checked_scale(8.0)?)?;
        kernel.drive(&mut drive, pulse)
    })?;
    let chevron = compile(&chevron, &options)?;
    let points = [0.0, 0.08, 0.16, 0.24, 0.32]
        .into_iter()
        .flat_map(|amplitude| {
            [-20.0e6, 0.0, 20.0e6]
                .map(|detuning| [Argument::Float(amplitude), Argument::Float(detuning)])
        });
    let grid = simulate_sweep(&chevron, &[5, 3], points, &cpu)?;
    println!("{:?}", grid.shape());
    for row in grid.level_population(0, 1).unwrap().chunks_exact(3) {
        println!("{:.2} {:.2} {:.2}", row[0], row[1], row[2]);
    }
    // [/docs:chevron]

    // [docs:pairs]
    docs_snippets::region("pairs"); // docs:hide
    let pulse_pair = Kernel::new("pulse_pair", &target, |kernel| {
        let qudit = kernel.qudit(0)?;
        let mut drive = kernel.drive_line(&qudit)?;
        for (index, name) in ["first_amplitude", "second_amplitude"]
            .into_iter()
            .enumerate()
        {
            let amplitude = Param::<f64>::new(index, name);
            let pulse =
                kernel.gaussian(NS.checked_scale(32.0)?, &amplitude, NS.checked_scale(8.0)?)?;
            kernel.drive(&mut drive, pulse)?;
        }
        Ok(())
    })?;
    let pairs = [[0.08, 0.08], [0.16, 0.0], [0.16, 0.16]];
    let pair = compile(&pulse_pair, &options)?;
    let sweep = simulate_sweep(
        &pair,
        &[3],
        pairs.map(|args| args.map(Argument::Float)),
        &cpu,
    )?;
    let values = sweep.level_population(0, 1).unwrap();
    println!("{:.3} {:.3} {:.3}", values[0], values[1], values[2]);
    // [/docs:pairs]

    // [docs:lowering]
    docs_snippets::region("lowering"); // docs:hide
    let two_pulses = Kernel::new("two_pulses", &target, |kernel| {
        let qudit = kernel.qudit(0)?;
        let mut drive = kernel.drive_line(&qudit)?;
        let duration = NS.checked_scale(32.0)?;
        let amplitude = Param::<f64>::new(0, "amplitude");
        let pulse = kernel.gaussian(duration.clone(), &amplitude, NS.checked_scale(8.0)?)?;
        kernel.drive(&mut drive, pulse)?;
        kernel.wait(&mut drive, duration)?;
        kernel.drive(&mut drive, pulse)
    })?;
    let scheduled = compile(&two_pulses, &options)?.lower(&[Argument::Float(0.16)])?;
    for level in [IrLevel::Pulse, IrLevel::Qop, IrLevel::Cudm, IrLevel::Llvm] {
        print!("{}", scheduled.mlir(level)?);
    }
    // [/docs:lowering]
    Ok(())
}
