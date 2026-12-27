// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#![cfg(feature = "macros")]

use cudaq_pulse::{BuildResult, ReadoutCalibration, Target, kernel};
use serde_json::Value;

const ORACLE: &str = include_str!("../../../tests/parity/fixtures/frontend_diagnostics.json");

#[test]
fn recording_error_codes_match_python() {
    #[kernel]
    fn negative_duration() -> BuildResult<()> {
        let qudit = qudit(0)?;
        let mut line = drive_line(&qudit)?;
        wait(&mut line, -1)
    }

    #[kernel]
    fn empty_envelope() -> BuildResult<()> {
        let qudit = qudit(0)?;
        let mut line = drive_line(&qudit)?;
        drive(&mut line, custom_samples(&[])?)
    }

    #[kernel]
    fn oversized_envelope() -> BuildResult<()> {
        let qudit = qudit(0)?;
        let mut line = drive_line(&qudit)?;
        drive(&mut line, custom(256, |_| 0.1)?)
    }

    #[kernel]
    fn incomplete_calibration() {
        let qudit = qudit(0)?;
        let mut line = readout_line(&qudit)?;
        let calibration = ReadoutCalibration {
            duration_ns: None,
            amplitude: None,
            sigma_ns: None,
            integration_ns: None,
        };
        readout_calibrated(&mut line, calibration)?;
    }

    let target = Target::from_json(include_str!(
        "../../../tests/parity/targets/transmon_surface17.json"
    ))
    .unwrap();
    let expected: Value = serde_json::from_str(ORACLE).unwrap();
    for (case, result, rust_message) in [
        (
            "record_negative_duration",
            negative_duration(&target),
            "duration is outside the supported cycle range",
        ),
        (
            "record_empty_envelope",
            empty_envelope(&target),
            "custom waveform needs at least one sample",
        ),
        (
            "record_oversized_envelope",
            oversized_envelope(&target),
            "custom waveform exceeds the sample limit",
        ),
        (
            "record_incomplete_calibration",
            incomplete_calibration(&target),
            "the readout calibration has no duration",
        ),
    ] {
        let Err(error) = result else {
            panic!("{case} must fail while recording");
        };
        assert_eq!(
            error.error_code().map(cudaq_pulse::ErrorCode::as_str),
            expected[case]["code"].as_str(),
            "{case}"
        );
        assert_eq!(error.to_string(), rust_message, "{case}");
    }
}
