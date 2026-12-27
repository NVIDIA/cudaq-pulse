// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::error::Error as _;

use cudaq_pulse::{Error, ErrorCode, ErrorKind, Module, NativeError, ReadOptions, ScheduleOptions};

const ORACLE: &str = include_str!("../../../tests/parity/fixtures/frontend_diagnostics.json");

#[test]
fn classical_link_slot_overflow_matches_python() {
    let program = r#"
module attributes {pulse.control_system = #pulse.control_system<clock_period_fs = 1000000>,
                   classical.links = {"0" = {slot_bytes = 32 : i64}}} {
  classical.callable @f {dispatch_key = 3809224601 : i64, device = 0 : i64,
      args = ["f64", "f64"], results = [], latency_min_ns = 0.0,
      latency_nominal_ns = 0.0, latency_max_ns = 0.0, mode = "bounded", submit = "eager"}
  func.func @main() {
    return
  }
}
"#;
    let accepted = program.replace("slot_bytes = 32", "slot_bytes = 40");
    let oracle: serde_json::Value = serde_json::from_str(ORACLE).unwrap();
    let expected = &oracle["classical_link_slot_overflow"];
    type ModuleCheck = fn(&Module) -> Result<(), Error>;
    let entry_points: [ModuleCheck; 2] = [
        |module| module.schedule(&ScheduleOptions::default()),
        |module| module.run_passes(&["pulse-classical-check"]),
    ];
    for check in entry_points {
        let module = Module::read(accepted.as_bytes(), &ReadOptions::default()).unwrap();
        check(&module).unwrap();

        let module = Module::read(program.as_bytes(), &ReadOptions::default()).unwrap();
        let error = check(&module).unwrap_err();
        assert_eq!(error.kind(), ErrorKind::Compilation);
        assert_eq!(
            error.error_code().map(ErrorCode::as_str),
            expected["code"].as_str()
        );
        let raw = error
            .source()
            .unwrap()
            .downcast_ref::<NativeError>()
            .unwrap();
        assert!(
            raw.message
                .as_deref()
                .unwrap()
                .contains(expected["message"].as_str().unwrap())
        );
    }
}

#[cfg(feature = "macros")]
#[test]
fn resource_constrained_schedule_block_code_matches_python() {
    use cudaq_pulse::{
        BlockPolicy, BuildResult, CompileOptions, Schedule, Target, compile, kernel,
    };

    #[kernel]
    fn run() -> BuildResult<()> {
        let qudit = qudit(0)?;
        let mut line = drive_line(&qudit)?;
        block(BlockPolicy::Asap, "own_schedule", None, {
            drive(&mut line, square(80, 0.1)?)?;
        })
    }

    let target = Target::from_json(include_str!(
        "../../../tests/parity/targets/transmon_surface17.json"
    ))
    .unwrap();
    let kernel = run(&target).unwrap();
    compile(&kernel, &CompileOptions::default()).unwrap();
    let oracle: serde_json::Value = serde_json::from_str(ORACLE).unwrap();
    let expected = &oracle["resource_constrained_schedule_block"];
    for schedule in [Schedule::Rcp, Schedule::AlapRcp] {
        let result = compile(
            &kernel,
            &CompileOptions {
                schedule,
                ..CompileOptions::default()
            },
        );
        let Err(error) = result else {
            panic!(
                "{} should reject a kernel with its own block",
                schedule.as_str()
            );
        };
        assert_eq!(error.kind(), ErrorKind::Compilation);
        assert_eq!(
            error.error_code().map(ErrorCode::as_str),
            expected["code"].as_str()
        );
        let raw = error.source().unwrap().source().unwrap();
        assert!(raw.downcast_ref::<NativeError>().is_some());
        assert!(error.to_string().contains("flatten_schedules=True"));
    }
}

#[cfg(feature = "macros")]
#[test]
fn kernel_limit_cycles_reports_declared_duration_error() {
    use cudaq_pulse::{BuildResult, CompileOptions, Target, compile, kernel};

    #[kernel]
    fn run() -> BuildResult<()> {
        limit_cycles(100)?;
        let qudit = qudit(0)?;
        let mut line = drive_line(&qudit)?;
        drive(&mut line, square(80, 0.1)?)?;
        drive(&mut line, square(80, 0.1)?)
    }

    let target = Target::from_json(include_str!(
        "../../../tests/parity/targets/transmon_surface17.json"
    ))
    .unwrap();
    let kernel = run(&target).unwrap();
    let Err(error) = compile(&kernel, &CompileOptions::default()) else {
        panic!("a 160-cycle kernel must exceed its declared 100-cycle budget");
    };
    assert_eq!(error.kind(), ErrorKind::Timing);
    assert_eq!(error.error_code(), Some(ErrorCode::Timing));
    let oracle: serde_json::Value = serde_json::from_str(ORACLE).unwrap();
    assert_eq!(
        error.to_string(),
        oracle["compile_duration_budget"]["message"]
            .as_str()
            .unwrap()
    );
}

#[test]
fn schedule_duration_budget_matches_python() {
    let program = br#"
module @run {
  func.func @main(%line: !pulse.drive_line, %tone: !pulse.tone) {
    %width = arith.constant 80 : i64
    %amplitude = arith.constant 0.1 : f64
    %phase = arith.constant 0.0 : f64
    %square = pulse.square %width, %amplitude, %phase : i64, f64, f64 -> !pulse.waveform
    %line1, %tone1 = pulse.drive %line, %square, %tone :
      !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    %line2, %tone2 = pulse.drive %line1, %square, %tone1 :
      !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    return
  }
}
"#;
    let module = Module::read(program, &ReadOptions::default()).unwrap();
    module
        .set_attributes(
            "{pulse.control_system = #pulse.control_system<clock_period_fs = 1000000, \
             controllers = [#pulse.controller<max_duration_cycles = 100>]>}",
        )
        .unwrap();
    let schedule = ScheduleOptions::default();
    let error = module.schedule(&schedule).unwrap_err();
    let oracle: serde_json::Value = serde_json::from_str(ORACLE).unwrap();
    let expected = &oracle["compile_duration_budget"];
    assert_eq!(expected["kind"], "TimingError");
    assert_eq!(error.kind(), ErrorKind::Timing);
    assert_eq!(
        error.error_code().map(ErrorCode::as_str),
        expected["code"].as_str()
    );
    assert_eq!(error.to_string(), expected["message"].as_str().unwrap());
    let raw = error
        .source()
        .unwrap()
        .downcast_ref::<NativeError>()
        .unwrap();
    assert!(
        raw.message
            .as_deref()
            .unwrap()
            .starts_with("pulse scheduling failed\n")
    );

    let controller_limit = r#"{pulse.program_limits = [{controller = 0 : i64,
        cycles = 100 : i64, name = "controllers[0]", duration = "100 ns"}]}"#;
    let module = Module::read(program, &ReadOptions::default()).unwrap();
    module.schedule(&schedule).unwrap();
    module.set_attributes(controller_limit).unwrap();
    let error = module.check_program_limits(0).unwrap_err();
    assert_eq!(error.kind(), ErrorKind::Compilation);
    assert_eq!(error.error_code(), Some(ErrorCode::LimitExceeded));
    assert!(error.to_string().contains("max_program_duration"));
}
