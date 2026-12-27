// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{collections::BTreeSet, ops::Range};

use cudaq_pulse::{
    Argument, BuildResult, CompileOptions, Detail, Error, Param, Pulse, PulseKind, Scheduled,
    Target, compile,
    export::{Expression, Scalar},
    kernel,
    simulation::{
        CollapseOperator, CpuProgramOptions, SimOptions, SimulationResult, eliminated_cat_jump,
        simulate,
    },
};
use cudaq_pulse_examples::ExampleResult;

/// Find the single hold window where both the storage and buffer are free.
pub fn hold_window(
    program: &Scheduled,
    pair: [i64; 2],
    threshold: i64,
) -> ExampleResult<Range<i64>> {
    let [storage, buffer] = pair;
    let idle = program.flat_idle_intervals(threshold, Some(&pair))?;
    // The storage intervals account for the pump line. Check the buffer
    // drive's availability over the same interval.
    let mut windows = idle.iter().filter(|window| {
        window.qudit == storage
            && idle.iter().any(|other| {
                other.qudit == buffer
                    && other.start_cycles <= window.start_cycles
                    && other.end_cycles >= window.end_cycles
            })
    });
    match (windows.next(), windows.next()) {
        (Some(window), None) => Ok(window.start_cycles..window.end_cycles),
        _ => Err(invalid("the waiting Cat needs one idle window across both carriers").into()),
    }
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

#[kernel]
fn cat_interval(storage: i64) -> BuildResult<()> {
    let q = qudit(storage)?;
    let mut line = drive_line(&q)?;
    wait(&mut line, Param::<i64>::new(0, "cycles").expr())
}

fn intervals(program: &Scheduled, pump_hz: f64, pair: [i64; 2]) -> ExampleResult<Vec<Interval>> {
    let detail = program.detail()?;
    let pump = detail
        .pulses
        .iter()
        .filter(|pulse| {
            pulse
                .line
                .is_some_and(|line| detail.lines[line].role == "coupling")
                && pulse.frequency_hz == Some(pump_hz)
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

/// Evolve one independent storage with its resonant buffer eliminated.
pub fn evolve_storage(
    target: &Target,
    program: &Scheduled,
    physics: CpuProgramOptions<'_>,
    [storage, buffer]: [i64; 2],
    gain_hz: f64,
) -> ExampleResult<SimulationResult> {
    // Each eliminated buffer supplies a local jump. The example has no
    // operator joining its two storages and starts in a product of vacua.
    let frequencies = physics.qudit_frequency_hz;
    let pump_hz = 2.0 * frequencies[storage as usize] - frequencies[buffer as usize];
    let intervals = intervals(program, pump_hz, [storage, buffer])?;
    assert_eq!(physics.thermal_populations[storage as usize], 0.0);
    let kernel = cat_interval(target, storage)?;
    let compiled = compile(&kernel, &CompileOptions::default())?;
    let mut state: Option<SimulationResult> = None;
    for interval in intervals {
        let duration = interval.cycles.end - interval.cycles.start;
        let program = compiled.lower(&[Argument::Integer(duration)])?;
        let jump = eliminated_cat_jump(
            physics.level_counts[storage as usize] as usize,
            interval.pump * gain_hz,
            interval.buffer * physics.drive_scale_rad_per_ns[buffer as usize] / 2.0,
            physics.t1_ns[buffer as usize],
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
                    ..physics
                },
                dt_ns: Some(0.25),
                ..Default::default()
            },
        )?);
    }
    state.ok_or_else(|| invalid("there are no Cat intervals to simulate").into())
}
