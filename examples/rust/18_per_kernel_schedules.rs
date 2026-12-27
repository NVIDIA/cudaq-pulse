// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Compare fixed ASAP and ALAP blocks with one flattened ALAP schedule.

use cudaq_pulse::{
    BlockPolicy, BuildResult, DriveLine, EventKind, LoopMode, NS, ReadoutLine, Target, Time,
    Waveform, kernel,
};
use cudaq_pulse_examples::{ExampleResult, drives, schedule_kernel, transmon_target};

#[kernel(helper)]
fn layer(data: &mut [DriveLine], pulse: Waveform) -> BuildResult<()> {
    for line in data {
        drive(line, pulse)?;
    }
    Ok(())
}

#[kernel(helper)]
fn data_layer(grouped: bool, data: &mut [DriveLine], pulse: Waveform) -> BuildResult<()> {
    if grouped {
        block(BlockPolicy::Asap, "single_qudit_layer", None, {
            inline(layer(data, pulse))?;
        })?;
    } else {
        inline(layer(data, pulse))?;
    }
    Ok(())
}

#[kernel(helper)]
fn measure_and_reset(
    auxiliary: &mut DriveLine,
    readout_line: &mut ReadoutLine,
    probe: Waveform,
    pi: Waveform,
) -> BuildResult<()> {
    sync(&mut *auxiliary, &mut *readout_line)?;
    let result = readout(readout_line, probe)?;
    if result {
        drive(auxiliary, pi)?;
    }
    Ok(())
}

#[kernel(helper)]
fn xy4(line: &mut DriveLine, pi: Waveform, tau: &Time) -> BuildResult<()> {
    let tone = line.tone();
    // The reference specifies these phase angles in radians.
    let y_rotation = 15_708.0 / 10_000.0;
    for phase in [0.0, y_rotation, 0.0, y_rotation] {
        shift_phase(tone, phase)?;
        drive_with_tone(line, pi, tone)?;
        shift_phase(tone, -phase)?;
        wait(&mut *line, tau.clone())?;
    }
    Ok(())
}

#[kernel]
fn stabilizer_cycle(grouped: bool) -> BuildResult<()> {
    let auxiliary_qudit = qudit(0)?;
    let mut auxiliary = drive_line(&auxiliary_qudit)?;
    let mut readout_line = readout_line(&auxiliary_qudit)?;
    let mut data = Vec::new();
    for index in 1..=4 {
        let qudit = qudit(index)?;
        data.push(drive_line(&qudit)?);
    }

    let duration = NS.checked_scale(20.0)?;
    let sigma = NS.checked_scale(5.0)?;
    let beta = NS.checked_scale(0.25)?;
    let half_pi = drag(duration.clone(), 0.25, sigma.clone(), beta.clone())?;
    let pi = drag(duration, 0.5, sigma.clone(), beta)?;
    let cross_resonance = gaussian_square(
        NS.checked_scale(100.0)?,
        0.05,
        sigma,
        NS.checked_scale(80.0)?,
    )?;
    let probe = square(NS.checked_scale(400.0)?, 0.05)?;
    let tau = NS.checked_scale(60.0)?;

    repeat(0..2, LoopMode::Recorded, {
        inline(data_layer(grouped, &mut data, half_pi))?;
        for line in &data {
            drive_with_tone(&mut auxiliary, cross_resonance, line.tone())?;
        }
        inline(data_layer(grouped, &mut data, half_pi))?;
        if grouped {
            block(BlockPolicy::Alap, "measure_and_reset", None, {
                inline(measure_and_reset(
                    &mut auxiliary,
                    &mut readout_line,
                    probe,
                    pi,
                ))?;
            })?;
        } else {
            inline(measure_and_reset(
                &mut auxiliary,
                &mut readout_line,
                probe,
                pi,
            ))?;
        }
        for line in &mut data {
            if grouped {
                block(BlockPolicy::Asap, "xy4", None, {
                    inline(xy4(line, pi, &tau))?;
                })?;
            } else {
                inline(xy4(line, pi, &tau))?;
            }
        }
    })
}

fn run_cycle(target: &Target, grouped: bool, expected_layer: [i64; 4]) -> ExampleResult {
    let kernel = stabilizer_cycle(target, grouped)?;
    let module = schedule_kernel(target, &kernel, "stabilizer_cycle", &[])?;
    let events = module.events(10_000)?;
    let mut makespan = 0;
    let mut readout_start = None;
    let mut readout_end = None;
    for event in events.root_events() {
        if let (
            EventKind::Timed {
                kind,
                duration_cycles: Some(duration),
                ..
            },
            Some(start),
        ) = (&event.kind, event.start_cycles)
        {
            let end = start + duration;
            makespan = makespan.max(end);
            if kind == "readout" && readout_start.is_none() {
                readout_start = Some(start);
                readout_end = Some(end);
            }
        }
    }
    let readout_start = readout_start.expect("first ancilla readout start");
    let readout_end = readout_end.expect("first ancilla readout end");
    let drives = drives(&module)?;
    let first_layer = [1, 2, 3, 4].map(|data_qudit| {
        drives
            .iter()
            .find(|&&(qudit, _, _)| qudit == data_qudit)
            .expect("first data drive")
            .1
    });
    let decoupling: Vec<_> = drives
        .iter()
        .filter(|&&(qudit, _, _)| qudit == 1)
        .skip(2)
        .take(4)
        .map(|&(_, start, _)| start)
        .collect();
    assert_eq!(makespan, 3_320);
    assert_eq!(first_layer, expected_layer);
    assert_eq!((readout_start, readout_end), (840, 1_640));
    assert_eq!(decoupling, [1_000, 1_160, 1_320, 1_480]);
    println!("  makespan: {makespan} clock cycles");
    println!("  first layer starts on the data lines: {first_layer:?}");
    println!("  ancilla readout: [{readout_start}, {readout_end}]");
    println!("  XY4 pulses on the first data line: {decoupling:?}");
    Ok(())
}

fn main() -> ExampleResult {
    let target = transmon_target()?;
    println!("=== Per-kernel schedules ===");
    run_cycle(&target, true, [0, 0, 0, 0])?;
    println!("\n=== Flattened into one ALAP schedule ===");
    run_cycle(&target, false, [0, 200, 400, 600])?;
    Ok(())
}
