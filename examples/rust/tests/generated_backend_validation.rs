// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cudaq_pulse::backends::{Backend, validate_flat};
use cudaq_pulse_examples::backend_examples::{sequencer::SequencerBackend, text::TextBackend};
use serde_json::Value;

#[test]
fn generated_flat_corpus_matches_the_reference_backend_reports() {
    let fixture: Value =
        serde_json::from_str(include_str!("../../../tests/parity/backend_examples.json")).unwrap();
    check(&TextBackend, &fixture);
    check(&SequencerBackend::default(), &fixture);
}

fn check(backend: &impl Backend, fixture: &Value) {
    let expected = &fixture[backend.name()];
    let report = validate_flat(backend, None).unwrap();
    assert_eq!(report.summary(), expected["report"], "{report}");
    let rows: Vec<_> = report
        .rows()
        .iter()
        .map(|row| (row.name.as_str(), row.status.to_string()))
        .collect();
    let python: Vec<_> = expected["cases"]
        .as_array()
        .unwrap()
        .iter()
        .map(|case| {
            (
                case["name"].as_str().unwrap(),
                case["status"].as_str().unwrap().to_owned(),
            )
        })
        .collect();
    assert_eq!(rows, python, "{report}");
}
