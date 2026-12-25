// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Compare ASAP, ALAP and two-lane RCP on the same four-qudit kernel.

use cudaq_pulse::{BuildResult, CompileOptions, EventKind, Kernel, NS, Schedule, Target, compile};
use cudaq_pulse_examples::{ExampleResult, transmon_target};
use serde_json::{Value, json};

fn four_qudit(target: &Target) -> BuildResult<Kernel<'_>> {
    Kernel::new("four_qudit", target, |builder| {
        let mut lines = Vec::new();
        let mut pulses = Vec::new();
        for index in 0..4 {
            let qudit = builder.qudit(index)?;
            lines.push(builder.drive_line(&qudit)?);
            let duration = NS.checked_scale(20.0 + 10.0 * index as f64)?;
            pulses.push(builder.gaussian(duration, 0.25, NS.checked_scale(5.0)?)?);
        }

        for (line, &pulse) in lines.iter_mut().zip(&pulses) {
            builder.drive(line, pulse)?;
        }
        builder.sync(&mut lines.iter_mut().map(Into::into).collect::<Vec<_>>())?;
        for (line, pulse) in lines.iter_mut().zip(pulses) {
            builder.drive(line, pulse)?;
        }
        Ok(())
    })
}

fn main() -> ExampleResult {
    let target = transmon_target()?;
    let mut restricted: Value = serde_json::from_str(&target.canonical_json())?;
    let control = &mut restricted["control_system"];
    control["drive_lanes"] = json!(2);
    control["max_concurrent_drives"] = json!(2);
    control["line_switch_penalty_cycles"] = json!(5);
    let restricted = Target::from_json(restricted.to_string())?;

    let policies = [
        (
            "ASAP",
            Schedule::Asap,
            &target,
            [0, 0, 0, 0, 100, 100, 100, 100],
            200,
        ),
        (
            "ALAP",
            Schedule::Alap,
            &target,
            [0, 20, 40, 60, 100, 120, 140, 160],
            200,
        ),
        (
            "RCP (max 2 concurrent drives)",
            Schedule::Rcp,
            &restricted,
            [0, 0, 45, 65, 165, 170, 210, 235],
            335,
        ),
    ];
    for (name, schedule, target, starts, total) in policies {
        let kernel = four_qudit(target)?;
        let scheduled = compile(
            &kernel,
            &CompileOptions {
                schedule,
                ..Default::default()
            },
        )?
        .lower(&[])?;
        let table = scheduled.events(8)?;
        let mut events = Vec::new();
        for event in table.root_events() {
            if let (
                EventKind::Timed {
                    kind,
                    line,
                    duration_cycles: Some(duration),
                    ..
                },
                Some(start),
            ) = (&event.kind, event.start_cycles)
            {
                assert_eq!(kind, "drive");
                events.push((start, *line, *duration));
            }
        }
        events.sort_unstable();
        assert_eq!(
            events.iter().map(|event| event.0).collect::<Vec<_>>(),
            starts
        );
        println!("\n  --- {name} ---");
        for (start, line, duration) in events {
            println!(
                "    [{start:5} - {:5}]  line {line}  drive",
                start + duration
            );
        }
        assert_eq!(scheduled.duration_cycles()?, total);
        println!("    {total} cycles");
    }
    Ok(())
}
