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
fn flat_export_preserves_broadcast_members_at_a_nonzero_line_placement() {
    use cudaq_pulse::{CompileOptions, Kernel, compile};
    use serde_json::{Value, json};

    let mut fixture: Value = serde_json::from_str(include_str!(
        "../../../examples/rust/targets/neutral_atom_control_electronics.json"
    ))
    .unwrap();
    fixture["control_system"]["controllers"][0]["limits"]["drive_lines"]
        .as_array_mut()
        .unwrap()
        .swap(0, 1);
    let target = Target::from_json(fixture.to_string()).unwrap();
    let kernel = Kernel::new("spot_then_broadcast", &target, |builder| {
        let atoms = [
            builder.qudit(0)?,
            builder.qudit(1)?,
            builder.qudit(2)?,
            builder.qudit(3)?,
        ];
        let mut spot = builder.drive_line_named(&atoms[0], "steered0")?;
        let mut laser = builder.broadcast_drive_line(&atoms)?;
        let pulse = builder.square(40, 0.005)?;
        builder.drive(&mut spot, pulse)?;
        builder.sync(&mut [(&mut spot).into(), (&mut laser).into()])?;
        builder.drive(&mut laser, pulse)
    })
    .unwrap();
    let scheduled = compile(&kernel, &CompileOptions::default())
        .unwrap()
        .lower(&[])
        .unwrap();
    let data = scheduled
        .export_v1(&ExportOptions::new("atom-row", &target), None)
        .unwrap();
    let exported: Value = serde_json::from_slice(&data).unwrap();
    let lines = exported["lines"].as_array().unwrap();
    let mut plays = exported["events"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|event| event["kind"] == "drive");
    let spot = plays.next().unwrap();
    let laser = plays.next().unwrap();
    let members = json!([0, 1, 2, 3]);
    assert_eq!(lines.len(), 2);
    assert!(lines[0].get("broadcast").is_none());
    assert!(spot.get("qudits").is_none());
    assert_eq!(lines[1]["qudits"], members);
    assert_eq!(lines[1]["broadcast"], true);
    assert_eq!(laser["qudits"], members);
    assert_eq!(laser["start_cycles"], 40);
    assert!(plays.next().is_none());
}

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

#[test]
fn flat_validation_exports_match_python_with_original_roles() {
    use cudaq_pulse::export::{ExportRole, ExportSymbol, ExportSymbolValue};

    #[derive(Deserialize)]
    struct Provenance {
        arguments: Vec<f64>,
        program_id: String,
        slot_carriers: Vec<i64>,
        symbols: Vec<(String, String, String, Option<usize>)>,
        symbolic_mlir: String,
    }

    let index: serde_json::Value =
        serde_json::from_str(include_str!("../../../tests/parity/controller_v1_abi.json")).unwrap();
    let parity = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/parity");
    let mut failures = Vec::new();
    let mut validation_programs = 0;
    for (name, case) in index["cases"].as_object().unwrap() {
        if !name.starts_with("validation--") {
            continue;
        }
        let source = &index["validation_programs"][case["source"].as_str().unwrap()];
        let target = Target::from_json(source["target"].to_string()).unwrap();
        let read = |mlir: &str| Module::read(mlir.as_bytes(), &ReadOptions::default()).unwrap();
        let module = read(source["mlir"].as_str().unwrap());
        let role: Provenance = serde_json::from_value(source["role"].clone()).unwrap();
        let symbolic = read(&role.symbolic_mlir);
        let mut arguments = role.arguments.into_iter();
        let symbols = role
            .symbols
            .iter()
            .map(|(name, kind, parameter, position)| {
                let value = match kind.as_str() {
                    "slot" => ExportSymbolValue::Slot(name[1..].parse().unwrap()),
                    "float" => ExportSymbolValue::Float(arguments.next().unwrap()),
                    "vector" => ExportSymbolValue::VectorElement(arguments.next().unwrap()),
                    _ => panic!("{name}: unexpected symbol type {kind}"),
                };
                ExportSymbol {
                    name,
                    parameter,
                    position: *position,
                    value,
                }
            })
            .collect::<Vec<_>>();
        let role = ExportRole {
            symbolic_module: &symbolic,
            program_id: &role.program_id,
            slot_carriers: &role.slot_carriers,
            symbols: &symbols,
        };
        let qudits = source["qudits"]
            .as_array()
            .unwrap()
            .iter()
            .map(|carrier| carrier.as_i64().unwrap())
            .collect::<Vec<_>>();
        let options = ExportOptions {
            qudits: &qudits,
            sample_rate_ghz: case["sample_rate_ghz"].as_f64(),
            ..ExportOptions::new(source["quantum_system"].as_str().unwrap(), &target)
        };
        let selector = usize::try_from(case["controller"].as_i64().unwrap()).ok();
        let actual = match module.export_v1_with_role(&options, selector, &role) {
            Ok(actual) => actual,
            Err(error) => {
                failures.push(format!("{name}: {error}"));
                continue;
            }
        };
        let golden = case["golden"].as_str().unwrap();
        let expected = fs::read(parity.join(golden)).unwrap();
        if actual != expected {
            let first = actual
                .iter()
                .zip(&expected)
                .position(|(actual, expected)| actual != expected)
                .unwrap_or(actual.len().min(expected.len()));
            let excerpt = |bytes: &[u8]| {
                String::from_utf8_lossy(
                    &bytes[first.saturating_sub(24)..(first + 100).min(bytes.len())],
                )
                .into_owned()
            };
            failures.push(format!(
                "{name} differs at byte {first}\nRust: {}\nPython: {}",
                excerpt(&actual),
                excerpt(&expected)
            ));
        }
        validation_programs += 1;
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
    assert_eq!(validation_programs, 21);
}

#[test]
fn flat_export_refuses_invalid_options_and_acquisition_windows() {
    use cudaq_pulse::Error;

    let index: serde_json::Value =
        serde_json::from_str(include_str!("../../../tests/parity/controller_v1_abi.json")).unwrap();
    let mut checked = 0;
    for (name, case) in index["cases"].as_object().unwrap() {
        let status = match case["status"].as_str().unwrap() {
            "CQP_ERR_INVALID_VALUE" => cudaq_pulse_sys::CQP_ERR_INVALID_VALUE,
            "CQP_ERR_UNSUPPORTED" => cudaq_pulse_sys::CQP_ERR_UNSUPPORTED,
            "CQP_OK" => continue,
            other => panic!("{name}: unknown ABI status {other}"),
        };
        let selector = case["controller"].as_i64().unwrap();
        if selector < -1 {
            // The C ABI smoke test exercises negative signed selectors.
            continue;
        }
        let source = &index["validation_programs"][case["source"].as_str().unwrap()];
        let target = Target::from_json(source["target"].to_string()).unwrap();
        let module = Module::read(
            source["mlir"].as_str().unwrap().as_bytes(),
            &ReadOptions::default(),
        )
        .unwrap();
        let options = ExportOptions {
            sample_rate_ghz: case["sample_rate_ghz"].as_f64(),
            ..ExportOptions::new(source["quantum_system"].as_str().unwrap(), &target)
        };
        let error = module
            .export_v1(&options, usize::try_from(selector).ok())
            .unwrap_err();
        let Error::Native(error) = error else {
            panic!("{name}: expected a native status");
        };
        assert_eq!(error.status, status, "{name}: {error}");
        checked += 1;
    }
    assert_eq!(checked, 5);
}

const EMULATOR_ARTIFACTS: &str = include_str!("../../../tests/parity/emulator_artifacts.json");

#[test]
fn emulator_artifacts_match_python_canonical_bytes() {
    use cudaq_pulse::{Error, Schedule};
    use serde_json::Value;

    let reference: Value = serde_json::from_str(EMULATOR_ARTIFACTS).unwrap();
    for (case, expected) in reference["cases"].as_object().unwrap() {
        let source = &reference["programs"][expected["program"].as_str().unwrap()];
        let target = Target::from_json(source["target"].to_string()).unwrap();
        let module = Module::read(
            source["mlir"].as_str().unwrap().as_bytes(),
            &ReadOptions::default(),
        )
        .unwrap();
        let schedule = match source["schedule"].as_str().unwrap() {
            "alap" => Schedule::Alap,
            "asap" => Schedule::Asap,
            "rcp" => Schedule::Rcp,
            "alap_rcp" => Schedule::AlapRcp,
            unknown => panic!("unknown Python schedule {unknown}"),
        };
        let options = ExportOptions {
            schedule,
            ..ExportOptions::new(source["quantum_system"].as_str().unwrap(), &target)
        };
        let controller = expected["controller"].as_u64().map(|index| index as usize);
        let result = module.export_emulator(&options, controller);
        if expected["unsupported"] == true {
            let Error::Native(error) = result.unwrap_err() else {
                panic!("{case}: expected a native refusal");
            };
            assert_eq!(error.status, cudaq_pulse_sys::CQP_ERR_UNSUPPORTED);
            continue;
        }
        let actual = result.unwrap_or_else(|error| panic!("{case}: {error}"));
        assert_eq!(
            std::str::from_utf8(&actual).unwrap(),
            expected["artifact"].as_str().unwrap(),
            "{case}",
        );
    }
}

#[test]
fn scheduled_emulator_export_retains_each_rolled_event() {
    use cudaq_pulse::{CompileOptions, Kernel, compile};
    use serde_json::Value;

    let reference: Value = serde_json::from_str(EMULATOR_ARTIFACTS).unwrap();
    let target = Target::from_json(reference["programs"]["rolled"]["target"].to_string()).unwrap();
    let program = Kernel::new("rolled", &target, |kernel| {
        let qudit = kernel.qudit(0)?;
        let mut drive = kernel.drive_line(&qudit)?;
        let mut readout = kernel.readout_line(&qudit)?;
        kernel.repeat(0, 3, 1, |kernel| {
            kernel.shift_phase(drive.tone(), 0.25)?;
            let wave = kernel.square(20, 0.2)?;
            kernel.drive(&mut drive, wave)?;
            kernel.sync(&mut [(&mut drive).into(), (&mut readout).into()])?;
            kernel.wait(&mut readout, 4)
        })?;
        let probe = kernel.square(40, 0.05)?;
        kernel.readout(&mut readout, probe)?;
        Ok(())
    })
    .unwrap();
    let scheduled = compile(&program, &CompileOptions::default())
        .unwrap()
        .lower(&[])
        .unwrap();
    let bytes = scheduled
        .export_emulator(&ExportOptions::new("emulator_artifacts", &target), None)
        .unwrap();
    assert_eq!(
        std::str::from_utf8(&bytes).unwrap(),
        reference["cases"]["rolled"]["artifact"].as_str().unwrap()
    );
}
