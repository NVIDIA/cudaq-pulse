// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::error::Error as _;

use cudaq_pulse::{
    BuildResult, CompileOptions, ErrorCode, ErrorKind, LoadOptions, LoadValue, NativeError, Param,
    Target, compile, kernel, load,
};
use serde_json::Value;

const TARGET: &str = include_str!("../../../tests/parity/targets/transmon_surface17.json");
const TIMED: &str = include_str!("../../../tests/parity/fixtures/load_timed.mlir");
const WIDTH: &[u8] = include_bytes!("../../../tests/parity/fixtures/load_width.mlir");
const ORACLE: &str = include_str!("../../../tests/parity/fixtures/frontend_diagnostics.json");

fn assert_diagnostic(case: &str, kind: ErrorKind, code: Option<ErrorCode>, message: &str) {
    let oracle: Value = serde_json::from_str(ORACLE).unwrap();
    let expected = &oracle[case];
    let expected_kind = match expected["kind"].as_str().unwrap() {
        "CompilationError" => ErrorKind::Compilation,
        "TypeError" => ErrorKind::InvalidType,
        "InvalidValueError" => ErrorKind::InvalidValue,
        other => panic!("unexpected Python diagnostic kind {other}"),
    };
    assert_eq!(kind, expected_kind, "{case}");
    assert_eq!(
        code.map(ErrorCode::as_str),
        expected["code"].as_str(),
        "{case}"
    );
    if let Some(expected) = expected["message"].as_str() {
        assert!(message.contains(expected), "{case}: {message:?}");
    }
}

#[test]
fn compile_argument_kind_matches_python() {
    let target = Target::from_json(TARGET).unwrap();
    #[kernel]
    fn rabi() -> BuildResult<()> {
        let qudit = qudit(0)?;
        let mut line = drive_line(&qudit)?;
        let amplitude = Param::<f64>::new(0, "amplitude");
        let shape = square(40, amplitude.expr())?;
        drive(&mut line, shape)
    }
    let kernel = rabi(&target).unwrap();
    let compiled = compile(&kernel, &CompileOptions::default()).unwrap();
    let error = compiled.lower(&[]).unwrap_err();
    assert_diagnostic(
        "compile_missing_value",
        error.kind(),
        error.error_code(),
        &error.to_string(),
    );
}

#[test]
fn load_diagnostic_kinds_and_codes_match_python() {
    let target = Target::from_json(TARGET).unwrap();
    let options = LoadOptions::new("round", target.clock_ghz(), 2);
    let duplicate = load(TIMED.as_bytes(), &target, &[0, 0], &options).unwrap_err();
    assert_diagnostic(
        "load_duplicate_carrier",
        duplicate.kind(),
        duplicate.error_code(),
        &duplicate.to_string(),
    );

    let options = LoadOptions {
        entry: "missing",
        ..options
    };
    let missing = load(TIMED.as_bytes(), &target, &[0, 1], &options).unwrap_err();
    assert_diagnostic(
        "load_missing_entry",
        missing.kind(),
        missing.error_code(),
        &missing.to_string(),
    );
    let raw = missing
        .source()
        .unwrap()
        .downcast_ref::<NativeError>()
        .unwrap();
    assert_eq!(raw.kind(), ErrorKind::InvalidValue);
    assert_eq!(raw.error_code(), Some(ErrorCode::WrongArgument));
    assert_eq!(missing.to_string(), raw.to_string());

    let overlapping = TIMED
        .replace("start_cycles = 16 : i64", "start_cycles = 0 : i64")
        .replace(
            "%db1, %tb1 = pulse.drive %db, %w, %tb",
            "%db1, %tb1 = pulse.drive %da1, %w, %ta1",
        );
    let options = LoadOptions {
        entry: "round",
        ..options
    };
    let overlap = load(overlapping.as_bytes(), &target, &[0, 1], &options).unwrap_err();
    assert_diagnostic(
        "load_overlapping_events",
        overlap.kind(),
        overlap.error_code(),
        &overlap.to_string(),
    );

    let values = [("width", LoadValue::Integer(16))];
    let options = LoadOptions {
        entry: "shot",
        values: &values,
        ..options
    };
    let unscheduled = load(WIDTH, &target, &[0, 1], &options).unwrap_err();
    assert_diagnostic(
        "load_unscheduled_entry",
        unscheduled.kind(),
        unscheduled.error_code(),
        &unscheduled.to_string(),
    );
}

#[test]
fn target_diagnostic_kind_preserves_the_json_error() {
    let error = Target::from_json("{").unwrap_err();
    assert_eq!(error.kind(), ErrorKind::InvalidValue);
    assert!(
        error
            .source()
            .unwrap()
            .downcast_ref::<serde_json::Error>()
            .is_some()
    );

    let error = Target::from_json(r#"{"format":"cudaq-pulse.target/0"}"#).unwrap_err();
    assert_eq!(error.kind(), ErrorKind::Unsupported);
}
