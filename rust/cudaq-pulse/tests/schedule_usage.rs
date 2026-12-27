// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cudaq_pulse::{
    BuildResult, CompileOptions, ErrorKind, Gate, LineRole, Schedule, Target, compile,
    compiler::FlatScheduleUsage, kernel,
};
use serde_json::{Value, json};

const UNLIMITED: &[u8] = include_bytes!("../../../docs/rust/targets/transmon_surface17.json");
const TWO_LANES: &[u8] =
    include_bytes!("../../../docs/rust/targets/scheduling_transmons_two_lanes.json");
const CONTROLLER: &[u8] =
    include_bytes!("../../../docs/rust/targets/scheduling_transmons_feedback.json");

#[kernel]
fn three() -> BuildResult<()> {
    let mut a = drive_line(&qudit(0)?)?;
    let mut b = drive_line(&qudit(1)?)?;
    let mut c = drive_line(&qudit(2)?)?;
    let x = drive_calibration(&a, Gate::X, [0, 1])?;
    drive_calibrated(&mut a, x)?;
    let x = drive_calibration(&b, Gate::X, [0, 1])?;
    drive_calibrated(&mut b, x)?;
    let x = drive_calibration(&c, Gate::X, [0, 1])?;
    drive_calibrated(&mut c, x)?;
    drive_calibrated(&mut c, x)?;
    sync(&mut a, &mut b, &mut c)
}

fn compare(report: &FlatScheduleUsage, expected: &Value) {
    assert_eq!(json!(report.duration_cycles), expected["duration_cycles"]);
    assert_eq!(json!(report.clock_ghz), expected["clock_ghz"]);
    assert_eq!(json!(report.pulses), expected["pulses"]);
    assert_eq!(json!(report.violation_count()), expected["violation_count"]);
    let lanes = json!({
        "drive": {"peak": report.drive.peak, "most": report.drive.most},
        "readout": {"peak": report.readout.peak, "most": report.readout.most},
    });
    assert_eq!(lanes, expected["lanes"]);
    let lines = report.lines.iter().map(|line| {
        let role = match line.role {
            LineRole::Drive => "drive",
            LineRole::Readout => "readout",
        };
        json!({
            "line": line.line, "role": role, "qudit": line.qudit, "controller": line.controller,
            "pulses": line.pulses, "busy_cycles": line.busy_cycles, "idle_cycles": line.idle_cycles,
            "tones": line.tones, "waveform_samples": line.waveform_samples,
        })
    }).collect::<Vec<_>>();
    assert_eq!(json!(lines), expected["lines"]);
}

#[test]
fn flat_schedule_uses_python_resource_counts_and_limit_values() {
    let expected: Value =
        serde_json::from_str(include_str!("../../../tests/parity/schedule_usage.json")).unwrap();
    let unlimited = Target::from_json(UNLIMITED).unwrap();
    let two_lanes = Target::from_json(TWO_LANES).unwrap();
    for (schedule, target) in [
        (Schedule::Asap, &unlimited),
        (Schedule::Alap, &unlimited),
        (Schedule::Rcp, &two_lanes),
        (Schedule::AlapRcp, &two_lanes),
    ] {
        let kernel = three(target).unwrap();
        let options = CompileOptions {
            schedule,
            ..Default::default()
        };
        let program = compile(&kernel, &options).unwrap().lower(&[]).unwrap();
        compare(&program.flat_usage().unwrap(), &expected[schedule.as_str()]);
    }

    let mut small: Value = serde_json::from_slice(CONTROLLER).unwrap();
    small["control_system"]["controllers"][0]["limits"]["max_pulses"] = 3.into();
    let small = Target::from_json(small.to_string()).unwrap();
    let kernel = three(&small).unwrap();
    let options = CompileOptions {
        schedule: Schedule::Asap,
        ..Default::default()
    };
    let error = compile(&kernel, &options)
        .and_then(|kernel| kernel.lower(&[]))
        .unwrap_err();
    assert_eq!(error.kind(), ErrorKind::ControllerLimit);

    let options = CompileOptions {
        check_program_limits: false,
        ..options
    };
    let program = compile(&kernel, &options).unwrap().lower(&[]).unwrap();
    let report = program.flat_usage().unwrap();
    let expected = &expected["refused"];
    compare(&report, expected);
    let [memory, lanes] = expected["exceeded"].as_array().unwrap().as_slice() else {
        panic!("expected pulse memory and lane violations");
    };
    assert_eq!(memory["limit"], "max_pulses");
    assert_eq!(
        report.controller_violations,
        [format!(
            "{}: {} drives and readouts, a rolled loop's body counted once; the controller holds at most {}",
            memory["where"].as_str().unwrap(),
            memory["value"],
            memory["bound"],
        )]
    );
    assert_eq!(lanes["limit"], "max_concurrent_drives");
    assert_eq!(json!(report.drive.first_violation_cycle), lanes["cycle"]);
    assert_eq!(json!(report.drive.peak), lanes["value"]);
    assert_eq!(json!(report.drive.most), lanes["bound"]);
}
