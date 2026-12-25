// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cudaq_pulse::{
    ClassicalType,
    classical::calibration_loop::{Estimate, EstimateLog, LoopError, ParameterStore},
    wire::Value,
};

#[test]
fn parameter_updates_preserve_order_and_advance_each_version() -> Result<(), LoopError> {
    let mut store = ParameterStore::new([("amplitude", 0.157), ("wait_ns", 2000.0)])?;
    assert_eq!(store.values(&["wait_ns", "amplitude"])?, [2000.0, 0.157]);
    let failed = store.update([("amplitude", 0.161), ("wait_ns", f64::NAN)], Some(3));
    assert!(matches!(failed, Err(LoopError::NonFiniteParameter { .. })));
    assert_eq!(store.version(), 3);
    assert_eq!(store.history()[2].iteration, Some(3));
    assert_eq!(store.history()[2].name, "amplitude");
    assert_eq!(store.values(&["wait_ns", "amplitude"])?, [2000.0, 0.161]);
    assert!(matches!(
        store.get("missing"),
        Err(LoopError::MissingParameter(_))
    ));
    let snapshot = store.snapshot();
    store.set("wait_ns", 2500.0, Some(4))?;
    assert_eq!(store.version(), 4);
    assert_eq!(snapshot["wait_ns"], 2000.0);
    Ok(())
}

#[test]
fn parameter_reader_answers_with_the_current_value_within_bounds() -> Result<(), LoopError> {
    let mut store = ParameterStore::new([("wait_ns", 20.0)])?;
    let reader = store.reader("wait_ns", 1, 40.0, Some([10.0, 50.0]))?;
    let function = reader.function();
    assert_eq!(function.name, "read_wait_ns");
    assert_eq!(function.link, 1);
    assert_eq!(function.maximum_ns, 40.0);
    assert_eq!(function.results, [ClassicalType::F64]);
    assert_eq!(reader.answer(&store)?, Value::F64(vec![20.0]));
    store.set("wait_ns", 90.0, None)?;
    assert_eq!(reader.answer(&store)?, Value::F64(vec![50.0]));
    assert!(matches!(
        store.reader("wait_ns", 0, 0.0, Some([50.0, 10.0])),
        Err(LoopError::InvalidBounds)
    ));
    Ok(())
}

#[test]
fn estimate_log_reads_python_format_and_computes_tracking_error() -> Result<(), LoopError> {
    let python_json = r#"[
        {"iteration": 0, "name": "t1_us", "value": 21.3, "truth": 20.0, "time_s": 0.0},
        {"iteration": 1, "name": "t1_us", "value": 19.4, "truth": 20.0},
        {"iteration": 2, "name": "t1_us", "value": 20.2, "truth": 20.0}
    ]"#;
    let mut log = EstimateLog::from_json(python_json)?;
    assert_eq!(log.to_string(), "<EstimateLog of 3 estimates of t1_us>");
    assert_eq!(
        log.series("t1_us")
            .map(|entry| entry.iteration)
            .collect::<Vec<_>>(),
        [0, 1, 2]
    );
    assert!((log.tracking_error("t1_us")? - 0.834_665_601_703_261).abs() < 1e-12);
    log.record(Estimate {
        iteration: 3,
        name: "t1_us".into(),
        value: 500.0,
        truth: None,
        uncertainty: Some(0.2),
        time_s: None,
    });
    assert!((log.tracking_error("t1_us")? - 0.834_665_601_703_261).abs() < 1e-12);
    assert_eq!(EstimateLog::from_json(&log.to_json()?)?, log);
    assert!(EstimateLog::from_json(r#"[{"iteration": 1, "name": "t1_us"}]"#).is_err());
    assert!(matches!(
        log.tracking_error("frequency"),
        Err(LoopError::MissingTruth(_))
    ));
    Ok(())
}
