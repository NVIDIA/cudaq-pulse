// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{collections::BTreeMap, fs, path::Path};

use cudaq_pulse::export::{
    ControllerProgram, ExportOptions, Expression, Scalar, evaluate_expression, sample_waveform,
    shape_key, shape_known,
};
use cudaq_pulse::{Module, ReadOptions, Target};
use serde::Deserialize;

#[test]
fn native_sampling_matches_python_quadratures() {
    let data = include_bytes!(
        "../../../tests/export_v2/golden/3bde9b5087d8177c8b32a3b2665b5a18b3854ac920b724bf9fa228763855d40f.json"
    );
    let program = ControllerProgram::from_bytes(data).unwrap();
    let samples = program.samples.unwrap();
    for (waveform, expected) in program.waveforms.iter().zip(samples) {
        let expected = expected.unwrap();
        assert!(shape_known(Some(waveform)));
        assert!(shape_key(Some(waveform)).is_some());
        let actual = sample_waveform(waveform, (expected.re.len() / 2) as i64, 2, 1).unwrap();
        assert_eq!(actual, expected, "{} quadratures", waveform.shape);
    }
}

#[test]
fn expression_reuses_terms_and_accepts_readouts_and_answers() {
    let expression: Expression = serde_json::from_str(
        r#"{"op":"add","type":"int","terms":[{"op":"mul","type":"int",
            "of":[{"readout":2},{"answer":3,"result":0}]}],"of":[{"term":0},{"term":0}]}"#,
    )
    .unwrap();
    let readouts = BTreeMap::from([(2, 4)]);
    let answers = BTreeMap::from([(3, vec![Scalar::Int(3)])]);
    assert_eq!(
        evaluate_expression(&expression, &readouts, &answers).unwrap(),
        Scalar::Int(24)
    );
}

#[test]
fn target_controller_and_classical_metadata_match_python() {
    #[derive(Deserialize)]
    struct Reference {
        golden: String,
        target: String,
        rate: Option<f64>,
        qudits: Vec<i64>,
    }

    let corpus = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/export_v2");
    let inputs = corpus.join("rust_metadata");
    for name in ["multiplexed", "feedback"] {
        let read = |extension| fs::read(inputs.join(format!("{name}.{extension}"))).unwrap();
        let expected: Reference = serde_json::from_slice(&read("json")).unwrap();
        let target = Target::from_json(read("target.json")).unwrap();
        let module = Module::read(&read("mlir"), &ReadOptions::default()).unwrap();
        let options = ExportOptions {
            qudits: &expected.qudits,
            sample_rate_ghz: expected.rate,
            ..ExportOptions::new(&expected.target, &target)
        };
        let actual = module
            .export_v2(&options)
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        let golden = fs::read(corpus.join("golden").join(expected.golden)).unwrap();
        assert_eq!(
            String::from_utf8(actual.clone()).unwrap(),
            String::from_utf8(golden).unwrap(),
            "{name}"
        );
        let program = ControllerProgram::from_bytes(&actual).unwrap();
        if name == "multiplexed" {
            assert_eq!(program.lines[0].qudits, [0, 1]);
            assert_eq!(program.lines[0].max_concurrent_tones, Some(2));
        } else {
            assert_eq!(program.calls[0].link_name.as_deref(), Some("feedback"));
            assert_eq!(program.calls[0].exposed_cycles, Some(32));
            assert_eq!(program.manifest.functions[0].name, "decide__1");
        }
    }
}

#[test]
fn flat_parts_keep_global_indices_and_use_controller_clocks() {
    let index: serde_json::Value =
        serde_json::from_str(include_str!("../../../tests/parity/controller_v1_abi.json")).unwrap();
    let parity = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/parity");
    for name in [
        "validation--several_controllers",
        "validation--mixed-clocks",
    ] {
        let source = &index["validation_programs"][name];
        let target = Target::from_json(source["target"].to_string()).unwrap();
        let module = Module::read(
            source["mlir"].as_str().unwrap().as_bytes(),
            &ReadOptions::default(),
        )
        .unwrap();
        let options = ExportOptions::new("validation", &target);
        let error = module.export_v1(&options, None).unwrap_err();
        assert!(
            error.to_string().contains("pass controller= (0 to 1)"),
            "{name}: {error}"
        );
        for part in 0..2 {
            let case = format!("{name}--controller-{part}");
            let actual = module.export_v1(&options, Some(part)).unwrap();
            let mut actual: serde_json::Value = serde_json::from_slice(&actual).unwrap();
            let golden = index["cases"][&case]["golden"].as_str().unwrap();
            let mut expected: serde_json::Value =
                serde_json::from_slice(&fs::read(parity.join(golden)).unwrap()).unwrap();
            // These fixtures are loaded concrete modules. Check the clock,
            // physical line and event data independently of symbolic origin.
            let expected_fields = expected.as_object_mut().unwrap();
            expected_fields.remove("program_id");
            expected_fields.remove("symbols");
            for event in expected["events"].as_array_mut().unwrap() {
                event.as_object_mut().unwrap().remove("symbols");
            }
            for line in actual["lines"].as_array_mut().unwrap() {
                line.as_object_mut().unwrap().remove("native_frequency_hz");
            }
            assert_eq!(actual, expected, "{case}");
        }
    }
}
