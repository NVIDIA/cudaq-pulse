// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Check a compiled schedule against a concurrent-drive limit.

use cudaq_pulse::{
    CompileOptions, EventKind, EventLayout, Kernel, NS, Schedule, Scheduled, Target, compile,
};
use serde_json::json;

use crate::{ExampleResult, transmon_target};

// [docs:total_drive_time]
fn drive_windows(scheduled: &Scheduled) -> ExampleResult<Vec<(i64, i64)>> {
    let events = scheduled.events(100_000)?;
    if events.layout != EventLayout::Flat {
        return Err("this check requires a flat schedule".into());
    }
    let mut windows = Vec::new();
    for event in events.root_events() {
        if let EventKind::Timed {
            kind,
            duration_cycles,
            ..
        } = &event.kind
            && kind == "drive"
        {
            let start = event.start_cycles.ok_or("missing drive start")?;
            let duration = duration_cycles.ok_or("missing drive duration")?;
            if duration > 0 {
                windows.push((
                    start,
                    start.checked_add(duration).ok_or("drive end overflows")?,
                ));
            }
        }
    }
    Ok(windows)
}

fn total_drive_time(scheduled: &Scheduled) -> ExampleResult<i64> {
    Ok(drive_windows(scheduled)?
        .into_iter()
        .map(|(start, end)| end - start)
        .sum())
}
// [/docs:total_drive_time]

fn concurrent_drive_violations(
    scheduled: &Scheduled,
    max_drives: i32,
) -> ExampleResult<Vec<(i64, i32)>> {
    let mut edges: Vec<_> = drive_windows(scheduled)?
        .into_iter()
        .flat_map(|(start, end)| [(start, 1), (end, -1)])
        .collect();
    // End an existing drive before counting a new drive at the same cycle.
    edges.sort_unstable();
    let mut active = 0;
    let mut violations = Vec::new();
    for (cycle, step) in edges {
        active += step;
        if active > max_drives {
            violations.push((cycle, active));
        }
    }
    Ok(violations)
}

fn parallel_x(target: &Target, schedule: Schedule) -> ExampleResult<Scheduled> {
    let kernel = Kernel::new("parallel_x", target, |builder| {
        let pulse = builder.drag(
            NS.checked_scale(20.0)?,
            0.25,
            NS.checked_scale(5.0)?,
            NS.checked_scale(0.25)?,
        )?;
        for carrier in 0..4 {
            let qudit = builder.qudit(carrier)?;
            let mut line = builder.drive_line(&qudit)?;
            builder.drive(&mut line, pulse)?;
        }
        Ok(())
    })?;
    Ok(compile(
        &kernel,
        &CompileOptions {
            schedule,
            ..Default::default()
        },
    )?
    .lower(&[])?)
}

/// Check both schedules and print their concurrent-drive violations.
pub fn run() -> ExampleResult {
    let target = transmon_target()?;
    let asap = parallel_x(&target, Schedule::Asap)?;
    assert_eq!(total_drive_time(&asap)?, 160);
    let violations = concurrent_drive_violations(&asap, 2)?;
    assert_eq!(violations, [(0, 3), (0, 4), (40, 3)]);
    println!("ASAP violations of a 2-drive limit: {violations:?}");

    let mut limited: serde_json::Value = serde_json::from_str(&target.canonical_json())?;
    limited["control_system"]["drive_lanes"] = json!(2);
    limited["control_system"]["max_concurrent_drives"] = json!(2);
    let limited = Target::from_json(serde_json::to_vec(&limited)?)?;
    let rcp = parallel_x(&limited, Schedule::Rcp)?;
    let violations = concurrent_drive_violations(&rcp, 2)?;
    assert!(violations.is_empty());
    assert_eq!(total_drive_time(&rcp)?, 160);
    println!("RCP violations of a 2-drive limit: {violations:?}");
    Ok(())
}
