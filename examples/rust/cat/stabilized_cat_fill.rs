// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{collections::BTreeSet, ops::Range};

use cudaq_pulse::{
    Argument, CompileOptions, Detail, Error, Kernel, NS, Param, Pulse, PulseKind, Schedule,
    Scheduled, Target, compile,
    export::{Expression, Scalar},
    simulation::{
        CollapseOperator, CpuProgramOptions, SimOptions, SimulationResult, eliminated_cat_jump,
        simulate,
    },
};
use cudaq_pulse_examples::ExampleResult;
use serde::Deserialize;

use super::{HOLD_NS, check_matrix, close, record_hold};

const PAIRS: [[i64; 2]; 2] = [[0, 1], [2, 3]];

#[derive(Deserialize)]
pub(super) struct Reference {
    target: serde_json::Value,
    levels: [i64; 4],
    frequency_hz: [f64; 4],
    anharmonicity_hz: [f64; 4],
    t1_ns: [f64; 4],
    t2_ns: [f64; 4],
    thermal: [f64; 4],
    drive_scale: [f64; 4],
    windows: Vec<PlacedWindow>,
    left: ProductReference,
    kept: ProductReference,
}

#[derive(Deserialize)]
struct ProductReference {
    dims: [usize; 2],
    times_ns: [f64; 2],
    storage_densities: [Vec<[f64; 2]>; 2],
    code_densities: [[[f64; 2]; 4]; 2],
    leakages: [f64; 2],
}

#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Eq)]
struct PlacedWindow {
    storage: i64,
    start: i64,
    end: i64,
}

impl Reference {
    fn pump_hz(&self, [storage, buffer]: [i64; 2]) -> f64 {
        2.0 * self.frequency_hz[storage as usize] - self.frequency_hz[buffer as usize]
    }

    fn physics(&self) -> CpuProgramOptions<'_> {
        CpuProgramOptions {
            level_counts: &self.levels,
            qudit_frequency_hz: &self.frequency_hz,
            anharmonicity_hz: &self.anharmonicity_hz,
            t1_ns: &self.t1_ns,
            t2_ns: &self.t2_ns,
            thermal_populations: &self.thermal,
            drive_scale_rad_per_ns: &self.drive_scale,
            ..Default::default()
        }
    }
}

fn in_turn(
    target: &Target,
    reference: &Reference,
    buffer_amplitude: f64,
    fill: Option<PlacedWindow>,
) -> ExampleResult<Scheduled> {
    let first_hold = (HOLD_NS * target.clock_ghz()).round() as i64;
    let extra_hold = 2 * first_hold;
    let [first, second] = PAIRS;
    let kernel = Kernel::new("in_turn", target, |k| {
        let first_storage = k.qudit(first[0])?;
        let second_storage = k.qudit(second[0])?;
        let mut first_drive = k.drive_line(&first_storage)?;
        let mut second_drive = k.drive_line(&second_storage)?;
        for pair in PAIRS {
            record_hold(
                k,
                pair,
                reference.pump_hz(pair),
                first_hold.into(),
                [1.0.into(), buffer_amplitude.into()],
            )?;
        }
        k.sync(&mut [(&mut first_drive).into(), (&mut second_drive).into()])?;
        if let Some(window) = fill {
            assert_eq!(window.storage, first[0]);
            assert!(window.start >= first_hold && window.end <= first_hold + extra_hold);
            k.wait(&mut first_drive, window.start - first_hold)?;
            record_hold(
                k,
                first,
                reference.pump_hz(first),
                (window.end - window.start).into(),
                [1.0.into(), buffer_amplitude.into()],
            )?;
        }
        record_hold(
            k,
            second,
            reference.pump_hz(second),
            extra_hold.into(),
            [1.0.into(), buffer_amplitude.into()],
        )?;
        k.sync(&mut [(&mut first_drive).into(), (&mut second_drive).into()])
    })?;
    let options = CompileOptions {
        schedule: Schedule::Asap,
        ..Default::default()
    };
    Ok(compile(&kernel, &options)?.lower(&[])?)
}

fn invalid(reason: &str) -> Error {
    Error::InvalidSimulationInput(reason.into())
}

struct TimedPulse {
    cycles: Range<i64>,
    amplitude: f64,
}

fn timed_square(detail: &Detail, pulse: &Pulse) -> Result<TimedPulse, Error> {
    let waveform = pulse
        .waveform
        .and_then(|index| detail.waveform(index))
        .filter(|waveform| waveform.shape == "square")
        .ok_or_else(|| invalid("the resonant Cat hold needs a square pulse"))?;
    let parameters = waveform
        .params
        .as_ref()
        .ok_or_else(|| invalid("missing square parameters"))?;
    let scalar = |key| match parameters.get(key).and_then(Option::as_ref) {
        Some(Expression::Scalar(Scalar::Float(value))) => Ok(*value),
        Some(Expression::Scalar(Scalar::Int(value))) => Ok(*value as f64),
        _ => Err(invalid("the resonant Cat hold needs numeric amplitudes")),
    };
    if scalar("amplitude_imag")? != 0.0 || pulse.phase_rad.is_none_or(|phase| phase.abs() > 1e-10) {
        return Err(invalid(
            "the resonant Cat hold needs a real pulse at zero phase",
        ));
    }
    let start = pulse
        .start_cycles
        .ok_or_else(|| invalid("missing Cat pulse start"))?;
    let duration = pulse
        .duration_cycles
        .ok_or_else(|| invalid("missing Cat pulse duration"))?;
    Ok(TimedPulse {
        cycles: start..start + duration,
        amplitude: scalar("amplitude")?,
    })
}

struct Interval {
    cycles: Range<i64>,
    pump: f64,
    buffer: f64,
}

fn intervals(
    program: &Scheduled,
    reference: &Reference,
    pair: [i64; 2],
) -> ExampleResult<Vec<Interval>> {
    let detail = program.detail()?;
    let pump = detail
        .pulses
        .iter()
        .filter(|pulse| {
            pulse
                .line
                .is_some_and(|line| detail.lines[line].role == "coupling")
                && pulse.frequency_hz == Some(reference.pump_hz(pair))
        })
        .map(|pulse| timed_square(&detail, pulse))
        .collect::<Result<Vec<_>, _>>()?;
    let buffer = detail
        .pulses
        .iter()
        .filter(|pulse| pulse.kind == PulseKind::Drive && pulse.qudit == Some(pair[1]))
        .map(|pulse| timed_square(&detail, pulse))
        .collect::<Result<Vec<_>, _>>()?;
    if pump.is_empty() || buffer.is_empty() {
        return Err(invalid("the Cat schedule needs both a pump and a buffer drive").into());
    }
    let mut breaks = BTreeSet::from([0, program.duration_cycles()?]);
    for pulse in pump.iter().chain(&buffer) {
        breaks.extend([pulse.cycles.start, pulse.cycles.end]);
    }
    let points: Vec<_> = breaks.into_iter().collect();
    let amplitude = |pulses: &[TimedPulse], cycle| {
        pulses
            .iter()
            .filter(|pulse| pulse.cycles.contains(&cycle))
            .map(|pulse| pulse.amplitude)
            .sum()
    };
    Ok(points
        .windows(2)
        .map(|ends| Interval {
            cycles: ends[0]..ends[1],
            pump: amplitude(&pump, ends[0]),
            buffer: amplitude(&buffer, ends[0]),
        })
        .collect())
}

fn evolve_storage(
    target: &Target,
    reference: &Reference,
    [storage, buffer]: [i64; 2],
    intervals: &[Interval],
    gain_hz: f64,
) -> ExampleResult<SimulationResult> {
    // Each eliminated buffer supplies a local jump. The example has no
    // operator joining its two storages and starts in a product of vacua.
    assert_eq!(reference.thermal[storage as usize], 0.0);
    let kernel = Kernel::new("cat_interval", target, |k| {
        let q = k.qudit(storage)?;
        let mut line = k.drive_line(&q)?;
        k.wait(&mut line, Param::<i64>::new(0, "cycles").expr())
    })?;
    let compiled = compile(&kernel, &CompileOptions::default())?;
    let mut state: Option<SimulationResult> = None;
    for interval in intervals {
        let duration = interval.cycles.end - interval.cycles.start;
        let program = compiled.lower(&[Argument::Integer(duration)])?;
        let jump = eliminated_cat_jump(
            reference.levels[storage as usize] as usize,
            interval.pump * gain_hz,
            interval.buffer * reference.drive_scale[buffer as usize] / 2.0,
            reference.t1_ns[buffer as usize],
        )?;
        let collapse = CollapseOperator {
            carrier: storage,
            entries: &jump,
        };
        state = Some(simulate(
            &program,
            &SimOptions {
                program: CpuProgramOptions {
                    modes: &[storage],
                    initial_density: state
                        .as_ref()
                        .map_or(&[], |result| result.density.density()),
                    collapse_operators: std::slice::from_ref(&collapse),
                    ..reference.physics()
                },
                dt_ns: Some(0.25),
                ..Default::default()
            },
        )?);
    }
    state.ok_or_else(|| invalid("there are no Cat intervals to simulate").into())
}

fn verify_product(
    program: &Scheduled,
    target: &Target,
    reference: &Reference,
    expected: &ProductReference,
    gain_hz: f64,
    photons: f64,
) -> ExampleResult<[f64; 2]> {
    assert_eq!(
        [0.0, program.duration()?.as_nanoseconds()],
        expected.times_ns
    );
    let mut leakage = [0.0; 2];
    for (index, pair) in PAIRS.into_iter().enumerate() {
        let intervals = intervals(program, reference, pair)?;
        let result = evolve_storage(target, reference, pair, &intervals, gain_hz)?;
        assert_eq!(result.dims, [expected.dims[index]]);
        check_matrix(
            result.density.density().iter().copied(),
            &expected.storage_densities[index],
            1e-5,
        );
        let state = result.cat_code_state(pair[0], photons)?;
        check_matrix(
            state.density_matrix.into_iter().flatten(),
            &expected.code_densities[index],
            1e-5,
        );
        close(state.leakage, expected.leakages[index], 1e-5);
        leakage[index] = state.leakage;
    }
    Ok(leakage)
}

pub(super) fn verify(
    reference: &Reference,
    amplitude: f64,
    gain_hz: f64,
    photons: f64,
) -> ExampleResult {
    let target = Target::from_json(reference.target.to_string())?;
    let left = in_turn(&target, reference, amplitude, None)?;
    let pair = PAIRS[0];
    let [storage, buffer] = pair;
    let threshold = NS.checked_scale(100.0)?.to_cycles(target.clock_ghz())?;
    let idle = left.flat_idle_intervals(threshold, Some(&pair))?;
    // The storage intervals account for the pump line. Confirm that the
    // buffer drive can also occupy the full interval before placing the hold.
    let placed: Vec<_> = idle
        .iter()
        .filter(|window| {
            window.qudit == storage
                && idle.iter().any(|other| {
                    other.qudit == buffer
                        && other.start_cycles <= window.start_cycles
                        && other.end_cycles >= window.end_cycles
                })
        })
        .map(|window| PlacedWindow {
            storage,
            start: window.start_cycles,
            end: window.end_cycles,
        })
        .collect();
    let [placed] = placed.as_slice() else {
        return Err(invalid("the waiting Cat needs one idle window across both carriers").into());
    };
    assert_eq!([*placed], reference.windows.as_slice());
    let kept = in_turn(&target, reference, amplitude, Some(*placed))?;
    let left_leakage =
        verify_product(&left, &target, reference, &reference.left, gain_hz, photons)?;
    let kept_leakage =
        verify_product(&kept, &target, reference, &reference.kept, gain_hz, photons)?;
    println!(
        "Independent storage evolution: C0 leakage {:.4} left alone, {:.4} with the placed hold",
        left_leakage[0], kept_leakage[0]
    );
    Ok(())
}
