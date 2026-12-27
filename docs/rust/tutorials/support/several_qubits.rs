// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cudaq_pulse::{
    Argument, CompileError, CompileOptions, EventKind, EventTable, Kernel, Schedule, Scheduled,
    compile as compile_kernel,
};

pub fn compile(
    kernel: &Kernel<'_>,
    schedule: Schedule,
    arguments: &[Argument],
) -> Result<Scheduled, CompileError> {
    compile_kernel(
        kernel,
        &CompileOptions {
            schedule,
            passes: &[],
            check_program_limits: false,
            ..CompileOptions::default()
        },
    )?
    .lower(arguments)
}

pub fn print_drive_schedule(events: &EventTable) {
    println!("{:6} {:>5} {:>6}", "kind", "qudit", "start");
    for event in events.root_events() {
        if let (
            EventKind::Timed {
                kind,
                qudit: Some(qudit),
                ..
            },
            Some(start),
        ) = (&event.kind, event.start_cycles)
        {
            println!("{kind:6} {qudit:>5} {start:>6}");
        }
    }
}

pub fn drive_starts(program: &Scheduled, carrier: i64) -> Result<Vec<i64>, cudaq_pulse::Error> {
    let events = program.events(10_000)?;
    Ok(events
        .root_events()
        .iter()
        .filter_map(|event| match (&event.kind, event.start_cycles) {
            (
                EventKind::Timed {
                    kind,
                    qudit: Some(qudit),
                    ..
                },
                Some(start),
            ) if kind == "drive" && *qudit == carrier => Some(start),
            _ => None,
        })
        .collect())
}
