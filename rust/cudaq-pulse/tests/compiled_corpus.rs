// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{collections::BTreeMap, fs, path::Path};

use cudaq_pulse::{
    BuildInputs, EventKind, EventLayout, IrLevel, Module, PackedParameter, Schedule,
    ScheduleOptions,
    export::{ControllerProgram, ExportOptions},
};
use serde::Deserialize;
use serde_json::json;
use sha2::{Digest, Sha256};

#[derive(Deserialize)]
struct ReferenceInputs {
    schema_major: u32,
    schema_minor: u32,
    clock_ghz: f64,
    qudit_count: i64,
    qubit_freqs: Vec<f64>,
    readout_freqs: Vec<f64>,
    param_names: Vec<String>,
    param_types: Vec<String>,
    name: String,
    slot_count: i64,
    flags: u32,
    lost_lines: Vec<i64>,
}

#[derive(Deserialize)]
struct ReferenceText {
    sha256: String,
    line_count: usize,
}

#[derive(Deserialize)]
struct ReferenceEvents {
    sha256: String,
    count: usize,
}

#[derive(Deserialize)]
struct ReferenceSchedule {
    events: ReferenceEvents,
}

#[derive(Deserialize)]
struct ReferenceProgram {
    packed_words: Vec<i64>,
    build_inputs: ReferenceInputs,
    passes: Vec<String>,
    schedule_args: (String, i64, i64, i64, i64),
    bind: Vec<serde_json::Value>,
    lowering_attributes: String,
    mlir: BTreeMap<String, ReferenceText>,
    schedule: ReferenceSchedule,
}

fn compare_ir(case: &str, stage: &str, text: &str, expected: &ReferenceText) {
    assert_eq!(
        text.lines().count(),
        expected.line_count,
        "{case} {stage} lines"
    );
    assert_eq!(
        format!("{:x}", Sha256::digest(text)),
        expected.sha256,
        "{case} {stage} IR"
    );
}

fn compare_events(case: &str, module: &Module, expected: &ReferenceEvents) {
    // Corpus cases fit in the bounded flat walk. The JSON object keys follow
    // the sorted Python oracle spelling, with the same integer and null values.
    let table = module
        .events(100_000)
        .unwrap_or_else(|error| panic!("{case} events: {error}"));
    assert_eq!(table.layout, EventLayout::Flat, "{case} event layout");
    let rows = table
        .root_events()
        .iter()
        .map(|event| match &event.kind {
            EventKind::Timed {
                kind,
                line,
                qudit,
                duration_cycles,
            } => json!({
                "duration_cycles": duration_cycles,
                "kind": kind,
                "line": line,
                "qudit": qudit,
                "start_cycles": event.start_cycles,
            }),
            _ => panic!("{case} contains a retained event"),
        })
        .collect::<Vec<_>>();
    assert_eq!(rows.len(), expected.count, "{case} event count");
    let serialized = serde_json::to_vec(&rows).unwrap();
    assert_eq!(
        format!("{:x}", Sha256::digest(serialized)),
        expected.sha256,
        "{case} event order or values"
    );
}

fn export_options<'a>(inputs: &BuildInputs<'a>, schedule: &str) -> ExportOptions<'a> {
    let schedule = match schedule {
        "asap" => Schedule::Asap,
        "alap" => Schedule::Alap,
        "rcp" => Schedule::Rcp,
        "alap_rcp" => Schedule::AlapRcp,
        other => panic!("unknown scheduling policy {other}"),
    };
    ExportOptions {
        quantum_system: "ladder:256",
        drive_frequencies_hz: inputs.qudit_frequencies_hz,
        readout_frequencies_hz: inputs.readout_frequencies_hz.unwrap_or_default(),
        readout_depletion_ns: &[],
        target: None,
        qudits: &[],
        sample_rate_ghz: None,
        schedule,
    }
}

fn compare_export(case: &str, module: &Module, inputs: &BuildInputs<'_>, schedule: &str) {
    let index = include_str!("../../../tests/export_v2/parity_cases.tsv");
    let Some((_, hash)) = index
        .lines()
        .filter_map(|row| row.split_once('\t'))
        .find(|(name, _)| *name == case)
    else {
        return;
    };
    let options = export_options(inputs, schedule);
    let actual = module
        .export_v2(&options)
        .unwrap_or_else(|error| panic!("{case} /2: {error}"));
    let expected = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join(format!("../../tests/export_v2/golden/{hash}.json"));
    let expected = fs::read(expected).unwrap();
    if actual != expected {
        let start = actual
            .iter()
            .zip(&expected)
            .position(|(a, b)| a != b)
            .unwrap_or(actual.len().min(expected.len()));
        let excerpt = |bytes: &[u8]| {
            String::from_utf8_lossy(&bytes[start.saturating_sub(24)..(start + 80).min(bytes.len())])
                .into_owned()
        };
        panic!(
            "{case} /2 differs at byte {start}\nRust: {}\nPython: {}",
            excerpt(&actual),
            excerpt(&expected)
        );
    }
    ControllerProgram::from_bytes(&actual)
        .unwrap_or_else(|error| panic!("{case} typed /2: {error}"));
}

#[derive(Deserialize)]
struct FlatExports {
    cases: BTreeMap<String, FlatReference>,
}

#[derive(Deserialize)]
struct FlatReference {
    golden: Option<String>,
    sha256: Option<String>,
    byte_count: Option<usize>,
    controller: i64,
    sample_rate_ghz: Option<f64>,
}

fn compare_flat_export(
    case: &str,
    module: &Module,
    inputs: &BuildInputs<'_>,
    schedule: &str,
    export: &FlatReference,
) -> Result<(), String> {
    let mut options = export_options(inputs, schedule);
    options.sample_rate_ghz = export.sample_rate_ghz;
    let selector = usize::try_from(export.controller).ok();
    let actual = module
        .export_v1(&options, selector)
        .map_err(|error| format!("{case} /1: {error}"))?;
    let digest = format!("{:x}", Sha256::digest(&actual));
    if (Some(actual.len()), Some(digest.as_str())) == (export.byte_count, export.sha256.as_deref())
    {
        return Ok(());
    }

    let golden = export.golden.as_ref().expect("packed export golden");
    let fixture = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/parity")
        .join(golden);
    if fixture.extension().is_some_and(|suffix| suffix == "json") {
        let expected = fs::read(fixture).unwrap();
        let start = actual
            .iter()
            .zip(&expected)
            .position(|(a, b)| a != b)
            .unwrap_or(actual.len().min(expected.len()));
        let excerpt = |bytes: &[u8]| {
            String::from_utf8_lossy(&bytes[start.saturating_sub(24)..(start + 80).min(bytes.len())])
                .into_owned()
        };
        return Err(format!(
            "{case} /1 differs at byte {start}\nRust: {}\nPython: {}",
            excerpt(&actual),
            excerpt(&expected)
        ));
    }
    Err(format!(
        "{case} /1 is {} bytes with SHA-256 {digest}, differs from {golden}",
        actual.len()
    ))
}

fn check_program(
    case: &str,
    reference: ReferenceProgram,
    flat: &FlatReference,
) -> Result<(), String> {
    let inputs = reference.build_inputs;
    assert_eq!(inputs.param_names.len(), inputs.param_types.len(), "{case}");
    let parameters = inputs
        .param_names
        .iter()
        .zip(&inputs.param_types)
        .map(|(name, ty)| PackedParameter { name, ty })
        .collect::<Vec<_>>();
    let inputs = BuildInputs {
        schema_major: inputs.schema_major,
        schema_minor: inputs.schema_minor,
        clock_ghz: inputs.clock_ghz,
        qudit_count: inputs.qudit_count,
        qudit_frequencies_hz: &inputs.qubit_freqs,
        readout_frequencies_hz: Some(&inputs.readout_freqs),
        parameters: &parameters,
        name: Some(&inputs.name),
        slot_count: inputs.slot_count,
        allow_definition_calls: inputs.flags != 0,
        lost_lines: &inputs.lost_lines,
    };
    let module = Module::from_packed(&reference.packed_words, &inputs)
        .unwrap_or_else(|error| panic!("{case} packed build: {error}"));
    compare_ir(
        case,
        "packed",
        &module.print(IrLevel::Pulse).unwrap(),
        &reference.mlir["packed"],
    );
    let (policy, max_drives, max_readouts, readout_latency, switch_penalty) =
        reference.schedule_args;
    let schedule = ScheduleOptions {
        policy: &policy,
        max_drives,
        max_readouts,
        readout_latency,
        switch_penalty,
    };
    let module = if reference.bind.is_empty() {
        module
    } else {
        assert_eq!(
            parameters.len(),
            reference.bind.len(),
            "{case} specialization arity"
        );
        let mut floats = Vec::new();
        let mut integers = Vec::new();
        for (param, value) in parameters.iter().zip(&reference.bind) {
            match param.ty {
                "f64" => floats.push(value.as_f64().unwrap()),
                "i64" => integers.push(value.as_i64().unwrap()),
                _ => panic!("{case} fixture binds unsupported type {}", param.ty),
            }
        }
        let bound = module
            .specialize(&floats, &integers)
            .unwrap_or_else(|error| panic!("{case} binding: {error}"));
        bound
            .schedule(&schedule)
            .unwrap_or_else(|error| panic!("{case} specialization scheduling: {error}"));
        bound
    };
    let pulse = || {
        module
            .print(IrLevel::Pulse)
            .unwrap_or_else(|error| panic!("{case} Pulse IR: {error}"))
    };
    let passes = reference
        .passes
        .iter()
        .map(String::as_str)
        .collect::<Vec<_>>();
    module
        .run_passes(&passes)
        .unwrap_or_else(|error| panic!("{case} passes: {error}"));
    compare_ir(case, "optimized", &pulse(), &reference.mlir["optimized"]);
    module
        .schedule(&schedule)
        .unwrap_or_else(|error| panic!("{case} scheduling: {error}"));
    compare_ir(case, "pulse", &pulse(), &reference.mlir["pulse"]);
    compare_events(case, &module, &reference.schedule.events);
    compare_export(case, &module, &inputs, schedule.policy);

    if !reference.lowering_attributes.is_empty() {
        module
            .set_attributes(&reference.lowering_attributes)
            .unwrap();
    }
    for (stage, level) in [
        ("qop", IrLevel::Qop),
        ("cudm", IrLevel::Cudm),
        ("llvm", IrLevel::Llvm),
    ] {
        if let Some(expected) = reference.mlir.get(stage) {
            let text = module
                .print(level)
                .unwrap_or_else(|error| panic!("{case} {stage} lowering: {error}"));
            compare_ir(case, stage, &text, expected);
        }
    }
    compare_flat_export(case, &module, &inputs, schedule.policy, flat)
}

#[test]
fn python_packed_corpus_matches_rust_abi_outputs() {
    let corpus = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/parity/golden");
    let mut cases = fs::read_dir(corpus)
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .collect::<Vec<_>>();
    cases.sort();
    let flat: FlatExports =
        serde_json::from_str(include_str!("../../../tests/parity/controller_v1_abi.json")).unwrap();
    let mut flat_failures = Vec::new();
    let mut programs = 0;
    let mut trace_errors = 0;
    for path in cases {
        let case = path.file_stem().unwrap().to_str().unwrap();
        let reference = fs::read(&path).unwrap();
        let reference: serde_json::Value = serde_json::from_slice(&reference).unwrap();
        if let Some(error) = reference.get("error") {
            assert!(
                error["code"].as_str().is_some_and(|code| !code.is_empty()),
                "{case} error code"
            );
            trace_errors += 1;
        } else {
            let program = serde_json::from_value(reference)
                .unwrap_or_else(|error| panic!("{case} fixture: {error}"));
            let expected = &flat.cases[&format!("packed--{case}")];
            if let Err(error) = check_program(case, program, expected) {
                flat_failures.push(error);
            }
            programs += 1;
        }
    }
    assert_eq!(programs, 27);
    assert_eq!(trace_errors, 4);
    assert!(flat_failures.is_empty(), "{}", flat_failures.join("\n"));
}
