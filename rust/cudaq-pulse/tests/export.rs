// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{collections::BTreeMap, fs, path::Path};

use cudaq_pulse::export::{
    ControllerProgram, ExportOptions, Expression, Scalar, evaluate_expression, sample_waveform,
    sample_waveform_at, shape_key, shape_known,
};
use cudaq_pulse::{
    BuildResult, CompileOptions, LoopMode, Module, ReadOptions, Target, compile, kernel,
};
use serde::Deserialize;

fn line_export_system() -> serde_json::Value {
    let systems: serde_json::Value = serde_json::from_str(include_str!(
        "../../../tests/parity/controller_instruction_placement.json"
    ))
    .unwrap();
    systems["shared_output_active_tones"]["system"].clone()
}

#[test]
fn rolled_shared_exports_assign_stable_slots_and_reject_over_capacity() {
    use cudaq_pulse::{Error, Schedule, system::QuantumSystem};
    use serde_json::{Value, json};

    let target_with_tones = |tones| {
        let mut system = line_export_system();
        system["control_system"]["controllers"][0]["readout_lines"] =
            json!([{"qudits": [0, 1], "max_concurrent_tones": tones}, 2, 3]);
        QuantumSystem::from_dict(&system).unwrap().target().unwrap()
    };
    #[kernel]
    fn repeated_readout() -> BuildResult<()> {
        let mut first = readout_line(&qudit(0)?)?;
        let mut second = readout_line(&qudit(1)?)?;
        repeat(0..3, LoopMode::Recorded, {
            readout(&mut first, square(40, 0.05)?)?;
            readout(&mut second, square(40, 0.05)?)?;
            sync(&mut first, &mut second)?;
        })?;
        Ok(())
    }

    let target = target_with_tones(2);
    let scheduled = compile(
        &repeated_readout(&target).unwrap(),
        &CompileOptions {
            schedule: Schedule::Asap,
            passes: &[],
            ..CompileOptions::default()
        },
    )
    .unwrap()
    .lower(&[])
    .unwrap();
    let options = ExportOptions::new("feedline", &target);
    let compact: Value = serde_json::from_slice(&scheduled.export_v2(&options).unwrap()).unwrap();
    let flat: Value =
        serde_json::from_slice(&scheduled.export_v1(&options, None).unwrap()).unwrap();
    let line = &compact["lines"][0];
    assert_eq!(compact["lines"].as_array().unwrap().len(), 1);
    assert_eq!(line["qudits"], json!([0, 1]));
    assert_eq!(line["max_concurrent_tones"], 2);
    let rolled = compact["events"]
        .as_array()
        .unwrap()
        .iter()
        .find(|event| event["kind"] == "loop")
        .unwrap();
    assert_eq!(rolled["trips"], 3);
    let slots = |events: &Value, compact: bool| {
        events
            .as_array()
            .unwrap()
            .iter()
            .filter(|event| event["kind"] == "readout")
            .map(|event| {
                let qudit = if compact {
                    &event["qudits"][0]
                } else {
                    &event["qudit"]
                };
                (
                    qudit.as_i64().unwrap(),
                    event["tone_slot"].as_u64().unwrap(),
                )
            })
            .collect::<Vec<_>>()
    };
    assert_eq!(slots(&rolled["body"], true), [(0, 0), (1, 1)]);
    assert_eq!(slots(&flat["events"], false), [(0, 0), (1, 1)].repeat(3));

    let limited = target_with_tones(1);
    let options = ExportOptions::new("one-tone feedline", &limited);
    for export in [
        scheduled.export_v1(&options, None),
        scheduled.export_v2(&options),
    ] {
        let Err(Error::ControllerLimit { violations }) = export else {
            panic!("a one-tone feedline must reject simultaneous readouts");
        };
        assert!(violations.iter().any(|message| message.contains("tones")));
    }
}

#[test]
fn named_shared_export_resolves_the_same_carrier_on_a_dedicated_line() {
    use cudaq_pulse::system::QuantumSystem;
    use serde_json::{Value, json};

    let mut system = line_export_system();
    system["control_system"]["controllers"][0]["drive_lines"] = json!([
        {"qudit": 0, "name": "solo"},
        {"qudits": [0, 1], "max_concurrent_tones": 2, "name": "shared"},
        2,
        3
    ]);
    let target = QuantumSystem::from_dict(&system).unwrap().target().unwrap();
    #[kernel]
    fn selected_outputs() -> BuildResult<()> {
        let carrier = qudit(0)?;
        let mut solo = drive_line_named(&carrier, "solo")?;
        let mut shared = drive_line_named(&carrier, "shared")?;
        drive(&mut solo, square(20, 0.05)?)?;
        drive(&mut shared, square(40, 0.05)?)
    }
    let scheduled = compile(
        &selected_outputs(&target).unwrap(),
        &CompileOptions {
            passes: &[],
            check_program_limits: false,
            ..CompileOptions::default()
        },
    )
    .unwrap()
    .lower(&[])
    .unwrap();
    let options = ExportOptions::new("mixed", &target);
    for bytes in [
        scheduled.export_v1(&options, None),
        scheduled.export_v2(&options),
    ] {
        let program: Value = serde_json::from_slice(&bytes.unwrap()).unwrap();
        let events = program["events"].as_array().unwrap();
        for (duration, expected_slot) in [(20, Value::Null), (40, json!(0))] {
            let event = events
                .iter()
                .find(|event| event["duration_cycles"] == duration)
                .unwrap();
            assert_eq!(event["tone_slot"], expected_slot);
            let line = &program["lines"][event["line"].as_u64().unwrap() as usize];
            if duration == 40 {
                assert_eq!(line["qudits"], json!([0, 1]));
                assert_eq!(line["max_concurrent_tones"], 2);
            } else {
                assert!(line["max_concurrent_tones"].is_null());
            }
        }
    }
}

#[test]
fn controller_v2_with_role_matches_python_bound_exports() {
    use cudaq_pulse::Schedule;
    use cudaq_pulse::export::{ExportRole, ExportSymbol, ExportSymbolValue};

    #[derive(Deserialize)]
    struct Fixture {
        quantum_system: String,
        drive_frequencies_hz: Vec<f64>,
        readout_frequencies_hz: Vec<f64>,
        cases: BTreeMap<String, Case>,
    }

    #[derive(Deserialize)]
    struct Case {
        concrete: String,
        symbolic: String,
        schedule: String,
        qudits: Vec<i64>,
        slot_carriers: Vec<i64>,
        program_id: String,
        symbols: Vec<Symbol>,
        expected: String,
    }

    #[derive(Deserialize)]
    struct Symbol {
        symbol: String,
        kind: String,
        parameter: String,
        position: Option<usize>,
        value: serde_json::Value,
    }

    let fixture: Fixture = serde_json::from_str(include_str!(
        "../../../tests/parity/fixtures/controller_v2_roles.json"
    ))
    .unwrap();
    let read = |text: &str| Module::read(text.as_bytes(), &ReadOptions::default()).unwrap();
    for (name, case) in fixture.cases {
        let concrete = read(&case.concrete);
        let symbolic = read(&case.symbolic);
        let symbols: Vec<_> = case
            .symbols
            .iter()
            .map(|entry| ExportSymbol {
                name: &entry.symbol,
                parameter: &entry.parameter,
                position: entry.position,
                value: match entry.kind.as_str() {
                    "slot" => ExportSymbolValue::Slot(entry.symbol[1..].parse().unwrap()),
                    "float" => ExportSymbolValue::Float(entry.value.as_f64().unwrap()),
                    "vector" => ExportSymbolValue::VectorElement(entry.value.as_f64().unwrap()),
                    _ => panic!("unexpected export symbol kind {}", entry.kind),
                },
            })
            .collect();
        let role = ExportRole {
            symbolic_module: &symbolic,
            program_id: &case.program_id,
            slot_carriers: &case.slot_carriers,
            symbols: &symbols,
        };
        assert_eq!(case.schedule, "alap");
        let options = ExportOptions {
            quantum_system: &fixture.quantum_system,
            drive_frequencies_hz: &fixture.drive_frequencies_hz,
            readout_frequencies_hz: &fixture.readout_frequencies_hz,
            readout_depletion_ns: &[],
            target: None,
            qudits: &case.qudits,
            sample_rate_ghz: None,
            schedule: Schedule::Alap,
        };
        let actual = concrete.export_v2_with_role(&options, &role).unwrap();
        assert_eq!(String::from_utf8(actual).unwrap(), case.expected, "{name}");
    }
}

#[test]
fn flat_export_preserves_broadcast_members_at_a_nonzero_line_placement() {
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
    #[kernel]
    fn spot_then_broadcast() -> BuildResult<()> {
        let atoms = [qudit(0)?, qudit(1)?, qudit(2)?, qudit(3)?];
        let mut spot = drive_line_named(&atoms[0], "steered0")?;
        let mut laser = broadcast_drive_line(&atoms)?;
        let pulse = square(40, 0.005)?;
        drive(&mut spot, pulse)?;
        sync(&mut spot, &mut laser)?;
        drive(&mut laser, pulse)
    }
    let kernel = spot_then_broadcast(&target).unwrap();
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
fn waveform_sample_offsets_match_python() -> Result<(), Box<dyn std::error::Error>> {
    use cudaq_pulse::{
        ErrorKind,
        export::{Waveform, WaveformError, WaveformSamples},
    };

    #[derive(Deserialize)]
    struct Case {
        name: String,
        node: Waveform,
        duration: i64,
        rate: [i64; 2],
        at: f64,
        samples: WaveformSamples,
    }

    let cases: Vec<Case> = serde_json::from_str(include_str!(
        "../../../tests/parity/waveform_sample_offsets.json"
    ))?;
    for case in cases {
        let [num, den] = case.rate;
        let sample = |at| sample_waveform_at(&case.node, case.duration, num, den, at);
        let result = sample(case.at)?;
        let leading = sample_waveform(&case.node, case.duration, num, den)?;
        assert_eq!(sample(0.0)?, leading, "{}", case.name);
        assert_ne!(result, leading, "{}", case.name);
        for (actual, expected) in [
            (&result.re, &case.samples.re),
            (&result.im, &case.samples.im),
        ] {
            assert_eq!(actual.len(), expected.len(), "{}", case.name);
            for (actual, expected) in actual.iter().zip(expected) {
                assert!(
                    (actual - expected).abs() <= 1e-15,
                    "{}: {actual} versus {expected}",
                    case.name
                );
            }
        }
        for invalid in [-0.1, 1.0, f64::NAN, f64::INFINITY] {
            assert!(matches!(
                sample(invalid),
                Err(WaveformError::Native(error))
                    if error.kind() == ErrorKind::InvalidValue
                        && error.to_string().contains("at must be at least 0 and less than 1")
            ));
        }
    }
    Ok(())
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
fn scheduled_flat_exports_select_one_controller_at_its_clock() {
    #[kernel]
    fn two_drives() {
        let a = qudit(0)?;
        let b = qudit(1)?;
        let mut first = drive_line(&a)?;
        let mut second = drive_line(&b)?;
        drive(&mut first, square(32, 0.1)?)?;
        drive(&mut second, square(32, 0.1)?)?;
    }

    let index: serde_json::Value =
        serde_json::from_str(include_str!("../../../tests/parity/controller_v1_abi.json")).unwrap();
    let source = &index["validation_programs"]["validation--mixed-clocks"];
    let target = Target::from_json(source["target"].to_string()).unwrap();
    let program = compile(&two_drives(&target).unwrap(), &CompileOptions::default())
        .unwrap()
        .lower(&[])
        .unwrap();
    let options = ExportOptions::new("validation", &target);
    assert!(
        program
            .export_v1(&options, None)
            .unwrap_err()
            .to_string()
            .contains("pass controller=")
    );
    for (controller, clock, duration) in [(0, 1.0, 32), (1, 0.5, 16)] {
        let part: serde_json::Value =
            serde_json::from_slice(&program.export_v1(&options, Some(controller)).unwrap())
                .unwrap();
        assert_eq!(part["controller"], controller);
        assert_eq!(part["clock_ghz"], clock);
        let events = part["events"].as_array().unwrap();
        let [event] = events.as_slice() else {
            panic!("expected one drive in a controller part")
        };
        assert_eq!(event["kind"], "drive");
        assert_eq!(event["index"], controller);
        assert_eq!(event["line"], controller);
        assert_eq!(event["qudit"], controller);
        assert_eq!(event["duration_cycles"], duration);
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
    use serde_json::Value;

    let reference: Value = serde_json::from_str(EMULATOR_ARTIFACTS).unwrap();
    let target = Target::from_json(reference["programs"]["rolled"]["target"].to_string()).unwrap();
    #[kernel]
    fn rolled() -> BuildResult<()> {
        let qudit = qudit(0)?;
        let mut output = drive_line(&qudit)?;
        let mut input = readout_line(&qudit)?;
        repeat(0..3, LoopMode::Recorded, {
            shift_phase(output.tone(), 0.25)?;
            let wave = square(20, 0.2)?;
            drive(&mut output, wave)?;
            sync(&mut output, &mut input)?;
            wait(&mut input, 4)?;
        })?;
        let probe = square(40, 0.05)?;
        readout(&mut input, probe)?;
        Ok(())
    }
    let program = rolled(&target).unwrap();
    let scheduled = compile(&program, &CompileOptions::default())
        .unwrap()
        .lower(&[])
        .unwrap();
    let bytes = scheduled
        .export_emulator(&ExportOptions::new("emulator_artifacts", &target), None)
        .unwrap();
    let artifact: Value = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(
        scheduled.classical_manifest().unwrap(),
        artifact["manifest"]
    );
    assert_eq!(
        std::str::from_utf8(&bytes).unwrap(),
        reference["cases"]["rolled"]["artifact"].as_str().unwrap()
    );
}
