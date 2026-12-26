// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::f64::consts::{FRAC_PI_2, PI, TAU};

use cudaq_pulse::{
    BuildResult, CompileOptions, EventKind, Gate, IdleOutcome, IdleReplacement, Kernel,
    KernelBuilder, Qudit, Scheduled, Target, compile,
    simulation::{
        Complex64, CpuProgramOptions, IqResonator, ReadoutCrosstalk, SimOptions, simulate,
    },
    system::{Coupling, ResidualZZ},
};
use cudaq_pulse_examples::{ExampleResult, transmon_target};
use serde::Deserialize;

#[derive(Deserialize)]
struct Reference {
    carriers: [i64; 2],
    flip_cycles: i64,
    frequency_hz: [f64; 2],
    drive_scale: [f64; 2],
    t1_ns: [f64; 2],
    t2_ns: [f64; 2],
    thermal: [f64; 2],
    couplings: Vec<CouplingReference>,
    static_zz: Vec<ZzReference>,
    resonator: [f64; 6],
    chi_hz: f64,
    counts: Vec<Count>,
}

#[derive(Deserialize)]
struct CouplingReference {
    carriers: [i64; 2],
    strength_hz: f64,
}

#[derive(Deserialize)]
struct ZzReference {
    carriers: [i64; 2],
    rate_hz: f64,
}

#[derive(Deserialize)]
struct Count {
    count: i64,
    phase_degrees: f64,
    cases: Vec<Case>,
}

#[derive(Deserialize)]
struct Case {
    flip: i64,
    quarter: i64,
    excited: f64,
    windows: Vec<(i64, i64, i64, bool)>,
    pulses: Vec<(String, i64, i64, i64)>,
}

// [docs:crosstalk]
fn crosstalk(reference: &Reference) -> ReadoutCrosstalk<'_> {
    let [data, ancilla] = reference.carriers;
    let [
        _,
        dispersive_shift,
        linewidth,
        frequency,
        has_frequency,
        photons,
    ] = reference.resonator;
    ReadoutCrosstalk {
        resonator_of: ancilla,
        shifted_qudit: data,
        chi_hz: std::slice::from_ref(&reference.chi_hz),
        resonator: IqResonator {
            dispersive_shift_hz: dispersive_shift,
            linewidth_hz: linewidth,
            photons_at_unit_amplitude: photons,
            efficiency: 1.0,
        },
        resonator_frequency_hz: (has_frequency != 0.0).then_some(frequency),
    }
}
// [/docs:crosstalk]

// [docs:kernel]
fn data_beside_readout(
    target: &Target,
    reference: &Reference,
    flip: bool,
    quarter: bool,
) -> ExampleResult<Scheduled> {
    let [data, ancilla] = reference.carriers;
    let kernel = Kernel::new("data_beside_readout", target, |k| {
        let data = k.qudit(data)?;
        let ancilla = k.qudit(ancilla)?;
        let mut data_drive = k.drive_line(&data)?;
        let mut ancilla_drive = k.drive_line(&ancilla)?;
        let mut ancilla_readout = k.readout_line(&ancilla)?;
        if flip {
            let flip = ancilla_drive.calibration(k, Gate::X, [0, 1])?;
            k.drive_calibrated(&mut ancilla_drive, flip)?;
        }
        k.sync(&mut [
            (&mut data_drive).into(),
            (&mut ancilla_drive).into(),
            (&mut ancilla_readout).into(),
        ])?;
        let x90 = data_drive.calibration(k, Gate::X90, [0, 1])?;
        k.drive_calibrated(&mut data_drive, x90)?;
        k.sync(&mut [(&mut data_drive).into(), (&mut ancilla_readout).into()])?;
        k.shift_frequency(ancilla_readout.tone(), 2.9e6)?;
        let readout = ancilla_readout.calibration(k, [0, 1])?;
        k.readout_calibrated(&mut ancilla_readout, readout)?;
        k.wait(&mut ancilla_readout, 120)?;
        k.sync(&mut [(&mut data_drive).into(), (&mut ancilla_readout).into()])?;
        if quarter {
            k.shift_phase(data_drive.tone(), FRAC_PI_2)?;
        }
        k.drive_calibrated(&mut data_drive, x90)
    })?;
    Ok(compile(&kernel, &CompileOptions::default())?.lower(&[])?)
}
// [/docs:kernel]

// [docs:fill]
fn evenly_spaced(
    builder: &mut KernelBuilder<'_>,
    qudit: Qudit,
    window: i64,
    count: i64,
    flip_cycles: i64,
) -> BuildResult<()> {
    let mut line = builder.drive_line(&qudit)?;
    let flip = line.calibration(builder, Gate::X, [0, 1])?;
    let gap = (window - count * flip_cycles) / count;
    builder.wait(&mut line, gap / 2)?;
    for index in 0..count {
        builder.drive_calibrated(&mut line, flip)?;
        if index + 1 < count {
            builder.wait(&mut line, gap)?;
        }
    }
    builder.wait(
        &mut line,
        window - count * flip_cycles - (count - 1) * gap - gap / 2,
    )
}
// [/docs:fill]

// [docs:windows]
fn replace(
    program: &Scheduled,
    target: &Target,
    reference: &Reference,
    count: i64,
) -> ExampleResult<IdleOutcome> {
    let data = reference.carriers[0];
    let fill = |k: &mut KernelBuilder<'_>, q, cycles| {
        evenly_spaced(k, q, cycles, count, reference.flip_cycles)
    };
    Ok(program.replace_idle(
        target,
        &IdleReplacement {
            threshold_cycles: 320,
            qudits: Some(&[data]),
            fill: if count == 0 { None } else { Some(&fill) },
            ..Default::default()
        },
    )?)
}
// [/docs:windows]

fn placed(reference: &Reference, values: [f64; 2]) -> Vec<f64> {
    let mut array = vec![0.0; reference.carriers[1] as usize + 1];
    for (index, value) in reference.carriers.into_iter().zip(values) {
        array[index as usize] = value;
    }
    array
}

fn excited(program: &Scheduled, reference: &Reference) -> ExampleResult<f64> {
    let program = program.with_readout_crosstalk(&[crosstalk(reference)])?;
    let couplings: Vec<_> = reference
        .couplings
        .iter()
        .map(|row| Coupling {
            qudits: row.carriers,
            strength_hz: Some(row.strength_hz),
            calibrations: Vec::new(),
        })
        .collect();
    let residual_zz: Vec<_> = reference
        .static_zz
        .iter()
        .map(|row| ResidualZZ {
            qudits: row.carriers,
            rate_hz: row.rate_hz,
            levels: None,
        })
        .collect();
    let mut density = [Complex64::default(); 16];
    for level in 0..4 {
        let weight = reference
            .thermal
            .iter()
            .enumerate()
            .map(|(mode, &excited)| {
                if level & (1 << mode) == 0 {
                    1.0 - excited
                } else {
                    excited
                }
            })
            .product();
        density[level * 5].real = weight;
    }
    let result = simulate(
        &program,
        &SimOptions {
            program: CpuProgramOptions {
                modes: &reference.carriers,
                level_counts: &vec![2; reference.carriers[1] as usize + 1],
                qudit_frequency_hz: &placed(reference, reference.frequency_hz),
                t1_ns: &placed(reference, reference.t1_ns),
                t2_ns: &placed(reference, reference.t2_ns),
                thermal_populations: &placed(reference, reference.thermal),
                drive_scale_rad_per_ns: &placed(reference, reference.drive_scale),
                initial_density: &density,
                couplings: &couplings,
                residual_zz: &residual_zz,
                ..Default::default()
            },
            dt_ns: Some(0.02),
            ..Default::default()
        },
    )?;
    Ok(result.level_population(reference.carriers[0], 1).unwrap())
}

fn check_schedule(output: &IdleOutcome, expected: &Case) -> ExampleResult {
    let windows: Vec<_> = output
        .windows
        .iter()
        .map(|window| {
            let interval = window.interval;
            (
                interval.qudit,
                interval.start_cycles,
                interval.end_cycles,
                window.fill_start_cycles.is_some(),
            )
        })
        .collect();
    assert_eq!(windows, expected.windows);
    let mut actual: Vec<_> = output
        .schedule
        .events(1000)?
        .root_events()
        .iter()
        .filter_map(|event| {
            let EventKind::Timed {
                kind,
                qudit,
                duration_cycles,
                ..
            } = &event.kind
            else {
                return None;
            };
            if kind != "readout" && kind != "drive" {
                return None;
            }
            Some((
                kind.clone(),
                qudit.unwrap(),
                event.start_cycles.unwrap(),
                duration_cycles.unwrap(),
            ))
        })
        .collect();
    actual.sort();
    let mut expected = expected.pulses.clone();
    expected.sort();
    assert_eq!(actual, expected);
    Ok(())
}

// [docs:phase]
fn conditional_phase(populations: [f64; 4]) -> f64 {
    let [baseline, baseline_quarter, excited, excited_quarter] = populations;
    let phase = |cosine: f64, sine: f64| (2.0 * sine - 1.0).atan2(2.0 * cosine - 1.0);
    let difference = phase(excited, excited_quarter) - phase(baseline, baseline_quarter);
    ((difference + PI).rem_euclid(TAU) - PI).to_degrees()
}
// [/docs:phase]

fn main() -> ExampleResult {
    let reference: Reference =
        serde_json::from_str(include_str!("../../../tests/parity/idle_replacement.json"))?;
    let target = transmon_target()?;
    let shift = crosstalk(&reference);
    docs_snippets::region("crosstalk");
    println!(
        "readout on qudit {} shifts qudit {} by {} Hz",
        shift.resonator_of, shift.shifted_qudit, shift.chi_hz[0]
    );
    docs_snippets::region("kernel");
    for row in &reference.counts {
        let mut populations = [0.0; 4];
        let mut first_window = None;
        assert_eq!(row.cases.len(), populations.len());
        for (observed, case) in populations.iter_mut().zip(&row.cases) {
            let program =
                data_beside_readout(&target, &reference, case.flip != 0, case.quarter != 0)?;
            let output = replace(&program, &target, &reference, row.count)?;
            check_schedule(&output, case)?;
            first_window = first_window.or_else(|| output.windows.first().copied());
            *observed = excited(&output.schedule, &reference)?;
            assert!(
                (*observed - case.excited).abs() < 2e-6,
                "Rust {}, Python {}",
                *observed,
                case.excited
            );
        }
        let phase = conditional_phase(populations);
        assert!(
            (phase - row.phase_degrees).abs() < 3e-4,
            "Rust {phase}, Python {}",
            row.phase_degrees
        );
        if row.count == 0 {
            docs_snippets::region("phase");
            println!("no fill: {phase:+.2} degrees");
            let window = first_window.expect("the idle window").interval;
            docs_snippets::region("windows");
            println!(
                "qudit {}: cycles {} to {}; no fill",
                window.qudit, window.start_cycles, window.end_cycles
            );
        } else {
            let count = row.count;
            if count == 1 {
                docs_snippets::region("fill");
            }
            let plural = if count == 1 { "" } else { "s" };
            println!("{count} flip{plural}: {phase:+.2} degrees");
        }
    }
    Ok(())
}
