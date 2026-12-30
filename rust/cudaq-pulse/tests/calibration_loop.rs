// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::collections::BTreeMap;

use cudaq_pulse::{
    ClassicalType,
    classical::calibration_loop::{Estimate, EstimateLog, LoopError, ParameterStore, Update},
    system::{Problem, ProblemKind, QuantumSystem},
    wire::Value,
};
use serde::Deserialize;
use serde_json::{Value as JsonValue, json};

#[derive(Deserialize)]
struct LoopFixture {
    log: LogFixture,
    store: StoreFixture,
    reader: ReaderFixture,
}

#[derive(Deserialize)]
struct ReaderFixture {
    name: String,
    link: u32,
    named_link: String,
    max_latency_ns: f64,
    answers: [f64; 3],
}

#[derive(Deserialize)]
struct LogFixture {
    recorded: Vec<Estimate>,
    extended: Vec<Estimate>,
    entries: Vec<Estimate>,
    series: BTreeMap<String, Vec<Estimate>>,
    tracking_error: f64,
    tracking_errors: BTreeMap<String, String>,
    json: String,
    text: String,
}

#[derive(Deserialize)]
struct StoreFixture {
    history: Vec<Update>,
    snapshot: BTreeMap<String, f64>,
    version: usize,
    failed_update: String,
}

fn loop_fixture() -> LoopFixture {
    serde_json::from_str(include_str!(
        "../../../tests/parity/calibration_loop_behavior.json"
    ))
    .unwrap()
}

#[test]
fn parameter_store_updates_match_python() -> Result<(), LoopError> {
    let fixture = loop_fixture().store;
    let mut store = ParameterStore::new([("phase", 0.25), ("wait", 20.0)])?;
    store.set("gain", 3.0, Some(1))?;
    store.update([("phase", 0.75), ("wait", 64.0)], Some(2))?;
    let failed = store.update(
        [("phase", 1.25), ("wait", f64::NAN), ("gain", 9.0)],
        Some(3),
    );
    let error = failed.unwrap_err();
    assert!(matches!(error, LoopError::NonFiniteParameter { .. }));
    assert_eq!(error.to_string(), fixture.failed_update);
    assert_eq!(store.history(), fixture.history);
    assert_eq!(store.snapshot(), fixture.snapshot);
    assert_eq!(store.version(), fixture.version);
    Ok(())
}

#[test]
fn estimate_log_methods_match_python() -> Result<(), LoopError> {
    let fixture = loop_fixture().log;
    let mut log = EstimateLog::new();
    for entry in fixture.recorded {
        log.record(entry);
    }
    log.extend(fixture.extended);
    assert_eq!(log.entries(), fixture.entries);
    for (name, series) in fixture.series {
        assert_eq!(
            log.series(&name).collect::<Vec<_>>(),
            series.iter().collect::<Vec<_>>()
        );
    }
    assert!((log.tracking_error("phase Ω")? - fixture.tracking_error).abs() <= 1e-15);
    for (name, message) in fixture.tracking_errors {
        let error = log.tracking_error(&name).unwrap_err();
        assert!(matches!(error, LoopError::MissingTruth(_)));
        assert_eq!(error.to_string(), message);
    }
    assert_eq!(log.to_string(), fixture.text);
    assert_eq!(EstimateLog::from_json(&fixture.json)?, log);
    let written = log.to_json()?;
    assert_eq!(
        serde_json::from_str::<JsonValue>(&written).unwrap(),
        serde_json::from_str::<JsonValue>(&fixture.json).unwrap()
    );
    assert_eq!(EstimateLog::from_json(&written)?, log);
    Ok(())
}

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
fn parameter_reader_answers_with_the_current_value_within_bounds()
-> Result<(), Box<dyn std::error::Error>> {
    let fixture = loop_fixture().reader;
    let system = QuantumSystem::from_dict(&json!({
        "name": "parameter_reader",
        "qudits": [{"index": 0, "frequency_hz": 5e9, "t1_us": 0, "t2_star_us": 0}],
        "control_system": {
            "controllers": [{}],
            "links": {"first": {}, "feedback": {}}
        }
    }))?;
    let controls = system.control_configuration().unwrap();
    let named_link = controls.link_index(&fixture.named_link).unwrap();
    assert!(controls.link_index("missing").is_none());
    let mut store = ParameterStore::new([("wait_ns", 20.0)])?;
    let reader = store.reader("wait_ns", fixture.link, 40.0, Some([10.0, 50.0]))?;
    let named_reader = store.reader("wait_ns", named_link, 40.0, Some([10.0, 50.0]))?;
    let function = reader.function();
    assert_eq!(function.name, fixture.name);
    assert_eq!(function.link, fixture.link);
    assert_eq!(named_reader.function(), function);
    assert_eq!(function.maximum_ns, fixture.max_latency_ns);
    assert_eq!(function.results, [ClassicalType::F64]);
    assert_eq!(reader.answer(&store)?, Value::F64(vec![fixture.answers[0]]));
    store.set("wait_ns", 90.0, None)?;
    assert_eq!(reader.answer(&store)?, Value::F64(vec![fixture.answers[1]]));
    assert_eq!(
        named_reader.answer(&store)?,
        Value::F64(vec![fixture.answers[2]])
    );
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

#[test]
fn estimate_log_rejects_a_positional_entry() {
    let log = r#"[{"iteration": 0, "name": "t1_us", "value": 1.0},
        [1, "t1_us", 2.0, null, null, null]]"#;
    let Err(LoopError::Json(error)) = EstimateLog::from_json(log) else {
        panic!("expected rejection of a positional estimate");
    };
    assert!(
        error
            .to_string()
            .contains("expected a JSON estimate object")
    );
    assert_eq!(error.line(), 2);
}

#[test]
fn calibration_records_and_diagnostics_match_python_display() -> Result<(), LoopError> {
    let mut store = ParameterStore::new([("zed", 1.0), ("alpha", -0.0), ("echo'Ω", 8e-7)])?;
    let initial = store.to_string();
    store.set("zed", 12.5, Some(7))?;
    let quoted_update = Update {
        name: "echo'\"Ω\n".into(),
        value: 5e19,
        version: 9,
        iteration: Some(-1),
    };
    let estimate = Estimate {
        iteration: 0,
        name: "t1_us".into(),
        value: 21.3,
        uncertainty: None,
        truth: None,
        time_s: None,
    };
    let estimate_with_extras = Estimate {
        iteration: 2,
        name: "line'Ω".into(),
        value: -0.0,
        uncertainty: Some(2e-7),
        truth: Some(20.0),
        time_s: Some(3.5),
    };
    let problem = |message: &str, path: &str, fix: Option<&str>| Problem {
        path: path.into(),
        kind: ProblemKind::Invalid,
        message: message.into(),
        value: None,
        fix: fix.map(str::to_owned),
    };
    let actual = BTreeMap::from([
        ("empty store", ParameterStore::default().to_string()),
        ("initial store", initial),
        ("updated store", store.to_string()),
        ("initial update", store.history()[1].to_string()),
        ("later update", store.history()[3].to_string()),
        ("quoted update", quoted_update.to_string()),
        ("estimate with absent extras", estimate.to_string()),
        ("estimate with all extras", estimate_with_extras.to_string()),
        (
            "problem with path and fix",
            problem(
                "duration must be positive",
                "controllers[0].duration",
                Some("choose a positive duration"),
            )
            .to_string(),
        ),
        (
            "problem with neither path nor fix",
            problem("bad declaration", "", None).to_string(),
        ),
        (
            "problem with empty fix",
            problem("unknown program", "name", Some("")).to_string(),
        ),
        (
            "problem with fix only",
            problem("bad declaration", "", Some("remove the extra field")).to_string(),
        ),
    ]);
    let expected: BTreeMap<&str, String> = serde_json::from_str(include_str!(
        "../../../tests/parity/calibration_record_display.json"
    ))
    .unwrap();
    assert_eq!(actual, expected);
    Ok(())
}
