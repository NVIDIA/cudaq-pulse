// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cudaq_pulse::{
    BuildResult, CompileOptions, EventKind, Gate, IdleOutcome, Kernel, KernelBuilder, Qudit,
    Scheduled, StaggeredIdleReplacement, compile, system::QuantumSystem,
};
use cudaq_pulse_examples::ExampleResult;
use serde::Deserialize;

// [docs:walsh]
const WALSH: [&[i64]; 3] = [&[4, 12], &[2, 6, 10, 14], &[2, 4, 6, 10, 12, 14]];

fn walsh(
    builder: &mut KernelBuilder<'_>,
    qudit: Qudit,
    window: i64,
    colour: usize,
) -> BuildResult<()> {
    builder.check(
        colour < WALSH.len(),
        format!("no Walsh pattern for colour {colour}"),
    )?;
    let mut line = builder.drive_line(&qudit)?;
    let flip = line.calibration(builder, Gate::X, [0, 1])?;
    let mut at = 0;
    for &k in WALSH[colour] {
        let start = window * k / 16 - 40; // The calibrated X lasts 80 cycles.
        builder.wait(&mut line, start - at)?;
        builder.drive_calibrated(&mut line, flip)?;
        at = start + 80;
    }
    builder.wait(&mut line, window - at)
}

fn staggered(program: &Scheduled, system: &QuantumSystem) -> ExampleResult<IdleOutcome> {
    let rule = StaggeredIdleReplacement {
        threshold_cycles: 800,
        ..StaggeredIdleReplacement::new(&walsh)
    };
    Ok(program.replace_staggered_idle(system, &rule)?)
}
// [/docs:walsh]

type TimedEvent = (String, i64, i64, i64);
type Window = (i64, i64, i64, usize, usize, Vec<i64>);

#[derive(Deserialize)]
struct Reference {
    original: Vec<TimedEvent>,
    events: Vec<TimedEvent>,
    windows: Vec<Window>,
    signed_cycles: i64,
    duration_cycles: i64,
}

fn authored(system: &QuantumSystem) -> ExampleResult<Scheduled> {
    let target = system.target()?;
    let host = Kernel::new("coincident_windows", &target, |builder| {
        let data = builder.qudit(0)?;
        let ancilla = builder.qudit(13)?;
        let clock = builder.qudit(1)?;
        let mut a = builder.drive_line(&data)?;
        let mut b = builder.drive_line(&ancilla)?;
        let mut hold = builder.readout_line(&clock)?;
        let pulse = builder.square(40, 0.1)?;
        builder.drive(&mut a, pulse)?;
        builder.drive(&mut b, pulse)?;
        builder.sync(&mut [(&mut a).into(), (&mut b).into(), (&mut hold).into()])?;
        builder.wait(&mut hold, 3200)?;
        builder.sync(&mut [(&mut a).into(), (&mut b).into(), (&mut hold).into()])?;
        builder.drive(&mut a, pulse)?;
        builder.drive(&mut b, pulse)
    })?;
    Ok(compile(&host, &CompileOptions::default())?.lower(&[])?)
}

fn timed_events(program: &Scheduled) -> ExampleResult<Vec<TimedEvent>> {
    let table = program.events(1000)?;
    let mut events: Vec<_> = table
        .root_events()
        .iter()
        .filter_map(|event| match &event.kind {
            EventKind::Timed {
                kind,
                qudit: Some(qudit),
                duration_cycles: Some(length),
                ..
            } if matches!(kind.as_str(), "drive" | "wait") => {
                Some((kind.clone(), *qudit, event.start_cycles.unwrap(), *length))
            }
            _ => None,
        })
        .collect();
    events.sort_unstable();
    Ok(events)
}

fn signed_overlap(start: i64, end: i64, first: &[i64], second: &[i64]) -> i64 {
    let mut transitions: Vec<_> = first.iter().chain(second).copied().collect();
    transitions.sort_unstable();
    transitions.push(end);
    let mut previous = start;
    let mut sign = 1;
    let mut total = 0;
    for next in transitions {
        total += sign * (next - previous);
        previous = next;
        sign = -sign;
    }
    total
}

fn main() -> ExampleResult {
    let system = QuantumSystem::from_dict(&serde_json::from_str(include_str!(
        "../../../tests/parity/systems/surface17-inline.json"
    ))?)?;
    let reference: Reference =
        serde_json::from_str(include_str!("../../../tests/parity/idle_walsh.json"))?;
    let plain = authored(&system)?;
    let filled = staggered(&plain, &system)?;
    let events = timed_events(&filled.schedule)?;
    assert_eq!(timed_events(&plain)?, reference.original);
    assert_eq!(events, reference.events);
    assert_eq!(plain.duration_cycles()?, reference.duration_cycles);
    assert_eq!(
        filled.schedule.duration_cycles()?,
        reference.duration_cycles
    );

    docs_snippets::region("walsh");
    let windows: Vec<_> = filled
        .windows
        .iter()
        .map(|window| {
            let interval = window.interval;
            let colour = window.colour.expect("filled staggered window");
            let centres: Vec<_> = events
                .iter()
                .filter(|(kind, qudit, start, _)| {
                    kind == "drive"
                        && *qudit == interval.qudit
                        && (interval.start_cycles..interval.end_cycles).contains(start)
                })
                .map(|(_, _, start, length)| start + length / 2)
                .collect();
            println!(
                "qudit {}, colour {} of {}: flip centres {centres:?}",
                interval.qudit, colour.index, colour.count
            );
            (
                interval.qudit,
                interval.start_cycles,
                interval.end_cycles,
                colour.index,
                colour.count,
                centres,
            )
        })
        .collect();
    assert_eq!(windows, reference.windows);
    let [(_, start, end, _, _, first), (_, _, _, _, _, second)] = windows.as_slice() else {
        unreachable!("the two coincident windows")
    };
    let signed_cycles = signed_overlap(*start, *end, first, second);
    assert_eq!(signed_cycles, reference.signed_cycles);
    println!("signed overlap: {signed_cycles} cycles");
    Ok(())
}
