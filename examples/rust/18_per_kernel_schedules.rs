// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Compare fixed ASAP and ALAP blocks with one flattened ALAP schedule.

use cudaq_pulse::{
    BlockPolicy, BuildResult, DriveLine, EventKind, KernelBuilder, NS, Target, Waveform,
};
use cudaq_pulse_examples::{ExampleResult, drives, schedule, transmon_target};

fn group<'target>(
    kernel: &mut KernelBuilder<'target>,
    grouped: bool,
    policy: BlockPolicy,
    name: &str,
    body: impl FnOnce(&mut KernelBuilder<'target>) -> BuildResult<()>,
) -> BuildResult<()> {
    if grouped {
        kernel.block(policy, name, None, body)
    } else {
        body(kernel)
    }
}

fn layer(
    kernel: &mut KernelBuilder<'_>,
    data: &mut [DriveLine],
    pulse: Waveform,
) -> BuildResult<()> {
    for line in data {
        kernel.drive(line, pulse)?;
    }
    Ok(())
}

fn run_cycle(target: &Target, grouped: bool, expected_layer: [i64; 4]) -> ExampleResult {
    let mut kernel = KernelBuilder::for_target(target);
    let auxiliary_qudit = kernel.qudit(0)?;
    let mut auxiliary = kernel.drive_line(&auxiliary_qudit)?;
    let mut readout_line = kernel.readout_line(&auxiliary_qudit)?;
    let mut data = Vec::new();
    for index in 1..=4 {
        let qudit = kernel.qudit(index)?;
        data.push(kernel.drive_line(&qudit)?);
    }

    let duration = NS.checked_scale(20.0)?;
    let sigma = NS.checked_scale(5.0)?;
    let beta = NS.checked_scale(0.25)?;
    let half_pi = kernel.drag(duration.clone(), 0.25, sigma.clone(), beta.clone())?;
    let pi = kernel.drag(duration, 0.5, sigma.clone(), beta)?;
    let cross_resonance = kernel.gaussian_square(
        NS.checked_scale(100.0)?,
        0.05,
        sigma,
        NS.checked_scale(80.0)?,
    )?;
    let readout = kernel.square(NS.checked_scale(400.0)?, 0.05)?;
    let tau = NS.checked_scale(60.0)?;

    kernel.repeat(0, 2, 1, |kernel| {
        group(
            kernel,
            grouped,
            BlockPolicy::Asap,
            "single_qudit_layer",
            |kernel| layer(kernel, &mut data, half_pi),
        )?;
        for line in &data {
            kernel.drive_with_tone(&mut auxiliary, cross_resonance, line.tone())?;
        }
        group(
            kernel,
            grouped,
            BlockPolicy::Asap,
            "single_qudit_layer",
            |kernel| layer(kernel, &mut data, half_pi),
        )?;
        group(
            kernel,
            grouped,
            BlockPolicy::Alap,
            "measure_and_reset",
            |kernel| {
                kernel.sync(&mut [(&mut auxiliary).into(), (&mut readout_line).into()])?;
                let result = kernel.readout(&mut readout_line, readout)?;
                kernel.if_(result, |kernel, measured_one| {
                    if measured_one {
                        kernel.drive(&mut auxiliary, pi)?;
                    }
                    Ok(())
                })
            },
        )?;
        for line in &mut data {
            group(kernel, grouped, BlockPolicy::Asap, "xy4", |kernel| {
                let tone = line.tone();
                // The reference specifies these phase angles in radians.
                let y_rotation = 15_708.0 / 10_000.0;
                for phase in [0.0, y_rotation, 0.0, y_rotation] {
                    kernel.shift_phase(tone, phase)?;
                    kernel.drive_with_tone(line, pi, tone)?;
                    kernel.shift_phase(tone, -phase)?;
                    kernel.wait(&mut *line, tau.clone())?;
                }
                Ok(())
            })?;
        }
        Ok(())
    })?;

    let module = schedule(target, &kernel, "stabilizer_cycle", &[])?;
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
