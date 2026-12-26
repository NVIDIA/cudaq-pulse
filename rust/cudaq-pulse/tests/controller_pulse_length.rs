// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cudaq_pulse::{
    CompileOptions, Kernel, Schedule, Target, compile,
    controller::{MinimumPulseViolation, minimum_pulse_report},
};

#[test]
fn minimum_pulse_report_keeps_nested_counts_and_caps_diagnostics() {
    let target = Target::from_json(include_bytes!(
        "../../../tests/parity/targets/transmon_surface17.json"
    ))
    .unwrap();
    let kernel = Kernel::new("short_rounds", &target, |builder| {
        let qudit = builder.qudit(0)?;
        let mut line = builder.drive_line(&qudit)?;
        let fitting = builder.square(64, 0.1)?;
        let short = builder.square(16, 0.1)?;
        let longer = builder.square(32, 0.1)?;
        builder.drive(&mut line, fitting)?;
        builder.repeat(0, 1200, 1, |builder| {
            builder.repeat(0, 1000, 1, |builder| builder.drive(&mut line, short))?;
            builder.drive(&mut line, longer)
        })
    })
    .unwrap();
    let scheduled = compile(
        &kernel,
        &CompileOptions {
            schedule: Schedule::Asap,
            ..Default::default()
        },
    )
    .unwrap()
    .lower(&[])
    .unwrap();

    let summary = minimum_pulse_report(&scheduled, 64, 0).unwrap();
    assert_eq!(summary.violation_count, 1_201_200);
    assert_eq!(
        summary.exceeded,
        [MinimumPulseViolation {
            line: 0,
            count: 1_201_200,
            shortest_cycles: 16,
            minimum_cycles: 64,
            first_cycle: 64,
        }]
    );
    assert!(summary.diagnostics.is_empty());
    let sampled = minimum_pulse_report(&scheduled, 64, 3).unwrap();
    assert_eq!(sampled.exceeded, summary.exceeded);
    assert_eq!(sampled.violation_count, summary.violation_count);
    assert_eq!(sampled.diagnostics.len(), 3);
    for (message, cycle) in sampled.diagnostics.iter().zip([64, 80, 96]) {
        assert!(
            message.contains(&format!("the drive at {cycle} lasts 16 cycles")),
            "{message}"
        );
    }
    let allowed = minimum_pulse_report(&scheduled, 16, 1).unwrap();
    assert_eq!(allowed.violation_count, 0);
    assert!(allowed.exceeded.is_empty() && allowed.diagnostics.is_empty());
}
