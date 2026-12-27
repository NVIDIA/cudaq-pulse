// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{collections::BTreeSet, fs, path::Path};

use cudaq_pulse::{
    BuildResult, CompileOptions, Target, compile,
    export::ExportOptions,
    kernel,
    system::{ProblemKind, QuantumSystem},
};
use serde_json::{Value, json};

const SYSTEMS: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../tests/parity/systems");

fn read_json(path: &Path) -> Value {
    serde_json::from_slice(&fs::read(path).unwrap()).unwrap()
}

fn compare_derived(actual: &Value, saved: &Value, case: &str) {
    let actual = actual.as_object().unwrap();
    let saved = saved.as_object().unwrap();
    assert_eq!(actual.len(), saved.len(), "{case}");
    for (field, expected) in saved {
        let actual = actual[field].as_array().unwrap();
        let expected = expected.as_array().unwrap();
        assert_eq!(actual.len(), expected.len(), "{case} {field}");
        for (actual, expected) in actual.iter().zip(expected) {
            let mut actual = actual.clone();
            let mut expected = expected.clone();
            let a = actual["frequency_hz"].take().as_f64().unwrap();
            let e = expected["frequency_hz"].take().as_f64().unwrap();
            assert_eq!(actual, expected, "{case} {field}");
            assert!(
                (a - e).abs() <= 1e-12 * e.abs(),
                "{case} {field} {expected}: got {a}, expected {e}",
            );
        }
    }
}

fn compare_system_fields(actual: &Value, expected: &Value, case: &str) {
    let actual = actual.as_object().unwrap();
    let expected = expected.as_object().unwrap();
    assert_eq!(actual.len(), expected.len(), "{case}");
    for (field, value) in expected {
        assert_eq!(&actual[field], value, "{case} {field}");
    }
}

fn compare_target(actual: &Target, saved: &Value, case: &str) -> String {
    let mut actual: Value = serde_json::from_str(&actual.canonical_json()).unwrap();
    compare_derived(&actual["derived_numeric"], &saved["derived_numeric"], case);
    actual["derived_numeric"] = saved["derived_numeric"].clone();
    compare_system_fields(&actual, saved, case);
    Target::from_json(actual.to_string())
        .unwrap()
        .canonical_json()
}

#[test]
fn inline_systems_match_python() {
    let fixtures = Path::new(SYSTEMS);
    let mut count = 0;
    for entry in fixtures.read_dir().unwrap() {
        let path = entry.unwrap().path();
        let Some(name) = path
            .file_name()
            .and_then(|name| name.to_str())
            .and_then(|name| name.strip_suffix(".target.json"))
        else {
            continue;
        };
        count += 1;
        let source = fixtures.join(format!("{name}.json"));
        let normalized = fixtures.join(format!("{name}.system.json"));
        let system = QuantumSystem::load(&source).unwrap_or_else(|error| panic!("{name}: {error}"));
        let bytes = fs::read_to_string(&path).unwrap();
        let saved: Value = serde_json::from_str(&bytes).unwrap();
        let actual = system.target().unwrap();
        assert_eq!(compare_target(&actual, &saved, name), bytes, "{name}");

        let normalized = if normalized.is_file() {
            &normalized
        } else {
            &source
        };
        compare_system_fields(&system.as_dict(), &read_json(normalized), name);
    }
    assert!(count > 0, "no inline system fixtures found");
}

#[test]
fn registered_calibration_references_match_python() {
    let calibrations: Value = serde_json::from_str(include_str!(
        "../../../tests/parity/targets/registered_calibrations.json"
    ))
    .unwrap();
    let runs = calibrations["transmon_surface17"]["runs"]
        .as_array()
        .unwrap();
    let expected_run = &calibrations["transmon_surface17"]["default_run"];
    for name in [
        "transmon_surface17",
        "transmon_lattice:4",
        "cat_chain:2",
        "atom_array:4:grid",
    ] {
        let baseline = QuantumSystem::from_dict(&serde_json::json!({"name": name})).unwrap();
        let canonical = baseline.target().unwrap().canonical_json();
        for run in runs.iter().map(Some).chain(std::iter::once(None)) {
            let mut input = serde_json::json!({"name": name, "calibration": "transmon_surface17"});
            if let Some(run) = run {
                input["measurement_run"] = run.clone();
            }
            let system = QuantumSystem::from_dict(&input).unwrap();
            let saved = system.as_dict();
            assert_eq!(saved["calibration"], "transmon_surface17");
            assert_eq!(&saved["measurement_run"], run.unwrap_or(expected_run));
            let loaded = system.measurement_calibration().unwrap();
            assert_eq!(loaded.name(), "transmon_surface17");
            assert_eq!(
                loaded.measurement_run(),
                run.unwrap_or(expected_run).as_str().unwrap()
            );
            assert!(loaded.entry(&["qudits", "D4", "ec"]).is_some());
            assert_eq!(system.target().unwrap().canonical_json(), canonical);
            assert_eq!(system.qudits(), baseline.qudits());
            assert_eq!(QuantumSystem::from_dict(&saved).unwrap().as_dict(), saved);
        }
    }
}

#[test]
fn registered_custom_measurements_match_python() {
    let items = read_json(&Path::new(SYSTEMS).join("../targets/registered_measurement.json"));
    for item in items.as_array().unwrap() {
        let system = QuantumSystem::from_dict(&item["source"]).unwrap();
        assert_eq!(
            system.measurement_calibration().unwrap().measurement_run(),
            "run-b"
        );
        let normalized = &item["system"];
        let mut actual = system.as_dict();
        // Preserve the existing Rust reference syntax when the input omits layout.
        actual["layout"] = json!(system.layout());
        assert_eq!(&actual, normalized);
        let target = system.target().unwrap();
        let reference = Target::from_json(item["target"].to_string()).unwrap();
        assert_eq!(
            target.canonical_json(),
            reference.canonical_json(),
            "{}",
            system.name()
        );
    }
}

#[test]
fn inline_and_file_measurements_preserve_the_original_description() {
    let input = read_json(&Path::new(SYSTEMS).join("measurement-data.json"));
    let system = QuantumSystem::from_dict(&input).unwrap();
    let calibration = system.measurement_calibration().unwrap();
    assert_eq!(calibration.name(), "inline");
    assert_eq!(calibration.measurement_run(), "run-b");
    assert_eq!(calibration.measurement_runs().len(), 2);
    assert_eq!(
        calibration.value(&["single_qubit_gates", "x", "Q0", "beta"]),
        Some(&json!(6.5e-10))
    );
    assert_eq!(system.coupling(0, 1).unwrap().strength_hz, Some(1.4e6));
    let qudit = system.qudit(0).unwrap();
    assert_eq!(qudit.gate("x", [0, 1]).unwrap().fields()["beta_ns"], 0.65);
    assert_eq!(
        qudit.readout.as_ref().unwrap().fields()["confusion"],
        json!([[0.98, 0.02], [0.03, 0.97]])
    );
    assert_eq!(system.as_dict()["couplings"][0]["strength_hz"], 1e6);

    let path = std::env::temp_dir().join(format!(
        "cudaq-pulse-measurement-{}.json",
        std::process::id()
    ));
    fs::write(&path, serde_json::to_vec(&input["calibration"]).unwrap()).unwrap();
    let mut external = input;
    external["calibration"] = json!(path);
    let external_system = QuantumSystem::from_dict(&external);
    fs::remove_file(&path).unwrap();
    let external_system = external_system.unwrap();
    assert_eq!(external_system.as_dict(), system.as_dict());
    assert_eq!(
        external_system.target().unwrap().canonical_json(),
        system.target().unwrap().canonical_json()
    );
}

#[test]
fn retuned_measurement_exchange_matches_python() {
    let reference = read_json(&Path::new(SYSTEMS).join("../targets/measurement_circuit.json"));
    let value = |key: &str| reference[key].as_f64().unwrap();
    let auxiliary = value("auxiliary_hz");
    let data = value("data_hz");
    let source = json!({
        "name": "retuned",
        "qudits": [
            {"index": 0, "label": "X2", "frequency_hz": auxiliary, "anharmonicity_hz": -2e8, "t1_us": 0, "t2_star_us": 0},
            {"index": 1, "label": "D4", "frequency_hz": data, "anharmonicity_hz": -2e8, "t1_us": 0, "t2_star_us": 0},
        ],
        "couplings": [{"qudits": [0, 1], "strength_hz": 2e6}],
        "calibration": "transmon_surface17",
        "measurement_run": "2022-main",
    });
    let system = QuantumSystem::from_dict(&source).unwrap();
    let expected = value("exchange_hz");
    let actual = system.coupling(0, 1).unwrap().strength_hz.unwrap();
    assert!(
        (actual / expected - 1.0).abs() < 1e-10,
        "{actual} vs {expected}"
    );
    let calibration = system.measurement_calibration().unwrap();
    let expected = value("d4_detuning_at_quarter_flux_hz");
    let actual = calibration.detuning_for_flux("D4", 0.25).unwrap();
    assert!(
        (actual / expected - 1.0).abs() < 1e-10,
        "{actual} vs {expected}"
    );
    let expected = value("d4_flux_at_500_mhz_detuning");
    let actual = calibration.flux_for_detuning("D4", 500e6).unwrap();
    assert!((actual - expected).abs() < 1e-9, "{actual} vs {expected}");
    let target: Value = serde_json::from_str(&system.target().unwrap().canonical_json()).unwrap();
    let reach: Vec<_> = target["coupling_lines"]
        .as_array()
        .unwrap()
        .iter()
        .map(|line| &line["qudits"])
        .collect();
    assert_eq!(reach, [&json!([0]), &json!([1])]);
}

#[test]
fn measurement_idle_observables_match_python() {
    let reference = read_json(&Path::new(SYSTEMS).join("../targets/measurement_circuit.json"));
    let system = QuantumSystem::from_dict(&json!({
        "name": "transmon_surface17",
        "calibration": "transmon_surface17",
        "measurement_run": "2022-main",
    }))
    .unwrap();
    let calibration = system.measurement_calibration().unwrap();
    let pair = "X2-D4";
    let auxiliary_hz = reference["auxiliary_hz"].as_f64().unwrap();
    let data_hz = reference["data_hz"].as_f64().unwrap();
    for (actual, name) in [
        (
            calibration
                .exchange_hz(pair, auxiliary_hz, data_hz)
                .unwrap(),
            "exchange_hz",
        ),
        (
            calibration.exchange_hz(pair, auxiliary_hz, None).unwrap(),
            "x2_d4_exchange_with_retuned_auxiliary_hz",
        ),
        (
            calibration.exchange_hz(pair, None, None).unwrap(),
            "x2_d4_idle_exchange_hz",
        ),
        (
            calibration.exchange_hz(pair, None, 4.4e9).unwrap(),
            "x2_d4_exchange_at_4_4_ghz_hz",
        ),
        (calibration.idle_zz_hz(pair).unwrap(), "x2_d4_idle_zz_hz"),
        (
            calibration.detuning_for_flux("X2", 0.25).unwrap(),
            "x2_detuning_at_quarter_flux_hz",
        ),
    ] {
        let expected = reference[name].as_f64().unwrap();
        assert!(
            (actual - expected).abs() < 1e-5 + expected.abs() * 1e-10,
            "{name}: {actual} vs {expected}"
        );
    }
}

#[test]
fn system_file_backend_binding_matches_python() {
    use cudaq_pulse::backends::{Backend, BackendError, FlatProgram};

    struct FixtureBackend(&'static str);

    impl Backend for FixtureBackend {
        type Artifact = ();
        type Output = ();

        fn name(&self) -> &str {
            "fixture"
        }

        fn backend_id(&self) -> Option<&str> {
            Some(self.0)
        }

        fn control_system(&self) -> Value {
            Value::Null
        }

        fn emit(&self, _: &FlatProgram) -> Result<(), BackendError> {
            Ok(())
        }

        fn run(&self, _: &(), _: usize) -> Result<(), BackendError> {
            Ok(())
        }
    }

    let file = Path::new(SYSTEMS).join("../targets/bound_backend.json");
    let reference = read_json(&file.with_extension("golden.json"));
    let source = read_json(&file);
    let good = FixtureBackend("unit-test-1");
    let wrong = FixtureBackend("unit-test-2");

    for result in [
        QuantumSystem::from_dict(&source),
        QuantumSystem::from_dict_with_backends(&source, &[&wrong]),
    ] {
        let error = result.err().unwrap();
        let problem = &error.problems()[0];
        assert_eq!(problem.path, "control_system.controllers[0].backend");
        assert_eq!(problem.kind, ProblemKind::Invalid);
    }
    let mut malformed = source.clone();
    malformed["control_system"]["controllers"][0]["backend"]["id"] = json!(1);
    let error = QuantumSystem::from_dict_with_backends(&malformed, &[&good])
        .err()
        .unwrap();
    assert_eq!(
        error.problems()[0].path,
        "control_system.controllers[0].backend"
    );

    let system = QuantumSystem::load_with_backends(&file, &[&wrong, &good]).unwrap();
    let chosen = system.controller_backend(0, &[&wrong, &good]).unwrap();
    assert!(std::ptr::eq(chosen, &good));
    assert!(system.controller_backend(0, &[&wrong]).is_none());
    assert_eq!(
        system.mlir_definitions().keys().collect::<Vec<_>>(),
        ["gate"]
    );
    assert_eq!(system.as_dict(), reference["system"]);
    let expected = Target::from_json(reference["target"].to_string()).unwrap();
    assert_eq!(
        system.target().unwrap().canonical_json(),
        expected.canonical_json()
    );
}

#[test]
fn controller_resources_match_python() {
    let fixture = Path::new(SYSTEMS).join("controller-resources.json");
    let system = QuantumSystem::load(fixture).unwrap();
    let data = system.control_system().unwrap();
    let controller = &data["controllers"][0];
    assert_eq!(controller["space_updates"], true);
    assert_eq!(
        controller["update_buses"][0]["readout_lines"],
        serde_json::json!([])
    );
    assert_eq!(controller["update_buses"][1]["cycles_per_update"], 1);
    assert_eq!(
        controller["processors"][0]["cycles_per_op"],
        serde_json::json!({"div": 8, "log": 12, "loop": 2})
    );
    assert_eq!(
        controller["processors"][0]["unsupported"],
        serde_json::json!(["popcount"])
    );
    assert_eq!(controller["processors"][1]["max_concurrent_calls"], 1);
    let target = system.target().unwrap();
    let mut update = cudaq_pulse::ClassicalFunction::new("update", 10.0);
    update.results = vec![cudaq_pulse::ClassicalType::I64];
    #[kernel]
    fn fixed_route(update: &cudaq_pulse::ClassicalFunction) -> BuildResult<()> {
        let mut call = submit_classical(update, &[])?;
        wait_classical(&mut call, None)?;
        Ok(())
    }
    let kernel = fixed_route(&target, &update).unwrap();
    let scheduled = compile(&kernel, &CompileOptions::default())
        .unwrap()
        .lower(&[])
        .unwrap();
    let bytes = scheduled
        .export_v2(&ExportOptions::new("resources", &target))
        .unwrap();
    let export: Value = serde_json::from_slice(&bytes).unwrap();
    let route = &export["manifest"]["functions"][0];
    assert_eq!(route["name"], "update");
    assert_eq!(route["dispatch_key"], 7);
    assert_eq!(
        route["dispatch_key_fixed_by"],
        "controllers[0].processors[0]"
    );
}

#[test]
fn controller_file_metadata_matches_python() {
    let fixtures = Path::new(SYSTEMS);
    let file = fixtures.join("controller-metadata.json");
    let source = read_json(&file);
    let system = QuantumSystem::from_dict(&source).unwrap();
    assert_eq!(system.controller_acquisition_stop_dead_cycles(0), Some(6));
    assert_eq!(system.controller_acquisition_stop_dead_cycles(1), None);
    assert_eq!(
        system.control_system().unwrap()["controllers"][0]["version"],
        "v2"
    );
    let serialized = system.as_dict();
    assert_eq!(
        serialized["control_system"]["controllers"][0]["version"],
        "v2"
    );
    assert!(
        serialized["control_system"]["controllers"][0]
            .get("move_lines")
            .is_none()
    );
    assert!(
        serialized["control_system"]["controllers"][0]
            .get("acquisition_stop_dead_cycles")
            .is_none()
    );
    let restored = QuantumSystem::from_dict(&serialized).unwrap();
    assert_eq!(restored.controller_acquisition_stop_dead_cycles(0), Some(0));
    assert_eq!(
        restored.target().unwrap().canonical_json(),
        system.target().unwrap().canonical_json()
    );
}

#[test]
fn inline_cat_model_preserves_static_exchange_and_readback() {
    use cudaq_pulse::system::CatBuffer;

    let source = read_json(&Path::new(SYSTEMS).join("cat-model.json"));
    let system = QuantumSystem::from_dict(&source).unwrap();
    let model = system.model().cat().unwrap();
    assert_eq!(
        model
            .cats()
            .iter()
            .map(|(&a, &b)| (a, b))
            .collect::<Vec<_>>(),
        [(0, 1), (2, 3)]
    );
    assert_eq!(model.photons()[&0], 4.0);
    assert_eq!(model.alpha(0), Some(2.0));
    assert_eq!(model.alpha(2), Some(1.5));
    assert_eq!(model.alpha(1), None);
    assert_eq!(model.dense_up_to(), 64);
    assert_eq!(model.buffer(), CatBuffer::Eliminated);
    assert_eq!(system.model().levels_of(3), 4);
    let exchange = system.static_cat_exchange().unwrap();
    assert_eq!(exchange.len(), 2);
    assert_eq!(
        (
            exchange[0].storage,
            exchange[0].buffer,
            exchange[0].strength_hz
        ),
        (0, 1, 1.0e6)
    );
    assert_eq!(
        (
            exchange[1].storage,
            exchange[1].buffer,
            exchange[1].strength_hz
        ),
        (2, 3, 2.0e6)
    );

    let mut defaulted = source;
    defaulted["model"] = serde_json::json!({"kind": "cat", "cats": {"0": 1, "2": 3}, "photons": 4});
    let system = QuantumSystem::from_dict(&defaulted).unwrap();
    let normalized = &system.as_dict()["model"];
    assert_eq!(normalized["photons"], 4.0);
    assert_eq!(normalized["dense_up_to"], 512);
    assert_eq!(normalized["buffer"], "modeled");
    assert_eq!(system.model().levels_of(0), 3);
}

#[test]
fn system_model_display_matches_python() {
    use cudaq_pulse::system::{FluorescenceReadout, NeutralAtomModel};

    let expected: Value = serde_json::from_str(include_str!(
        "../../../tests/parity/system_model_display.json"
    ))
    .unwrap();
    let mut source = read_json(&Path::new(SYSTEMS).join("cat-model.json"));
    let unequal = QuantumSystem::from_dict(&source).unwrap();
    assert_eq!(
        unequal.model().cat().unwrap().to_string(),
        expected["cats with unequal photons"].as_str().unwrap(),
    );
    source["model"] = json!({"kind": "cat", "cats": {"0": 1, "2": 3}, "photons": 4});
    let equal = QuantumSystem::from_dict(&source).unwrap();
    assert_eq!(
        equal.model().cat().unwrap().to_string(),
        expected["cats with equal photons"].as_str().unwrap(),
    );
    assert_eq!(
        NeutralAtomModel::new(862.69e9).unwrap().to_string(),
        expected["neutral atom"].as_str().unwrap(),
    );
    for (name, p1, p0) in [
        ("fluorescence without errors", 0.0, 0.0),
        ("fluorescence with dark error", 0.02, 0.0),
        ("fluorescence with bright error", 0.0, 0.01),
        ("fluorescence with both errors", 0.02, 0.01),
    ] {
        let readout = FluorescenceReadout::new(p1, p0).unwrap();
        assert_eq!(
            readout.to_string(),
            expected[name].as_str().unwrap(),
            "{name}"
        );
    }
}

#[test]
fn frequency_display_matches_python() {
    use cudaq_pulse::system::Frequency;

    let expected: Value = serde_json::from_str(include_str!(
        "../../../tests/parity/system_model_display.json"
    ))
    .unwrap();
    for (key, frequency) in [
        ("absolute frequency", Frequency::Absolute(5e9)),
        ("relative frequency", Frequency::Offset(-1.25e8)),
        ("zero offset", Frequency::Offset(-0.0)),
        ("unstated frequency", Frequency::OwnCarrier),
    ] {
        assert_eq!(
            frequency.to_string(),
            expected[key].as_str().unwrap(),
            "{key}"
        );
    }
}

#[test]
fn registered_qudits_and_layout_match_python() {
    for (name, labels, frequencies) in [
        ("transmon_surface17", ["D3", "D1"], [3.952e9, 3.885e9]),
        (
            "transmon_lattice:4",
            ["Q2", "Q0"],
            [5_066_666_666.666667, 5.0e9],
        ),
        ("cat_chain:2", ["C1", "C0"], [4.2e9, 4.0e9]),
        ("atom_array:4:grid", ["A2", "A0"], [0.0, 0.0]),
    ] {
        let system = QuantumSystem::from_dict(&serde_json::json!({"name": name})).unwrap();
        let expected = system.target().unwrap();
        let pair = system.register(&[2, 0]).unwrap();
        assert_eq!(pair.carriers(), [2, 0]);
        assert_eq!(
            pair.qudits().map(|q| q.label.as_str()).collect::<Vec<_>>(),
            labels
        );

        let reference =
            serde_json::json!({"format": "cudaq-pulse.system/1", "name": name, "layout": [2, 0]});
        let reordered = QuantumSystem::from_dict(&reference).unwrap();
        assert_eq!(reordered.as_dict(), reference);
        assert_eq!(reordered.qudit_freq(), frequencies);
        assert_eq!(reordered.register(&[0, 1]).unwrap().carriers(), [2, 0]);
        assert!(reordered.register(&[2]).is_none());
        let changed = reordered.target().unwrap();
        assert_eq!(changed.layout(), [2, 0]);
        assert_eq!(changed.carrier_ids(), expected.carrier_ids());
        let mut document: Value = serde_json::from_str(&expected.canonical_json()).unwrap();
        document["layout"] = serde_json::json!([2, 0]);
        assert_eq!(
            changed.canonical_json(),
            Target::from_json(document.to_string())
                .unwrap()
                .canonical_json()
        );

        let illegal = serde_json::json!({"name": name, "layout": [100]});
        let error = QuantumSystem::from_dict(&illegal).err().unwrap();
        assert_eq!(error.problems()[0].path, "layout[0]");
    }
}

#[test]
fn neutral_atom_model_and_imaging_match_python() {
    let source_path = Path::new(SYSTEMS).join("neutral-atom.json");
    let mut source = read_json(&source_path);
    let system = QuantumSystem::from_dict(&source).unwrap();
    let model = system.model().neutral_atom().unwrap();
    assert_eq!(model.c6_hz_um6(), 862.69e9);
    assert_eq!(model.interaction_hz(5.0).unwrap(), 55_212_160.0);
    assert!((model.blockade_radius_um(2.0e6).unwrap() - 8.692355131311515).abs() < 1e-12);
    assert!(model.interaction_hz(0.0).is_err());
    assert!(model.blockade_radius_um(f64::INFINITY).is_err());
    let atom = system.qudit(0).unwrap();
    let imaging = atom.fluorescence_readout.unwrap();
    assert_eq!((imaging.error_1to0, imaging.error_0to1), (0.02, 0.01));

    source["qudits"][0]["readout"] = serde_json::json!({"kind": "fluorescence"});
    let defaulted = QuantumSystem::from_dict(&source).unwrap();
    let imaging = defaulted.qudit(0).unwrap().fluorescence_readout.unwrap();
    assert_eq!((imaging.error_1to0, imaging.error_0to1), (0.0, 0.0));
}

#[test]
fn inline_geometry_matches_python_target_bytes_and_preserves_controller_output() {
    let fixtures = Path::new(SYSTEMS);
    let export = |target: &Target, carrier| {
        #[kernel]
        fn hold(carrier: i64) -> BuildResult<()> {
            let qudit = qudit(carrier)?;
            let mut line = drive_line(&qudit)?;
            let waveform = square(40, 0.1)?;
            drive(&mut line, waveform)
        }
        let kernel = hold(target, carrier).unwrap();
        compile(&kernel, &CompileOptions::default())
            .unwrap()
            .lower(&[])
            .unwrap()
            .export_v2(&ExportOptions::new("geometry", target))
            .unwrap()
    };
    for (fixture, carrier, start) in [("sites-2d", 5, 0), ("sites-3d", 0, 1)] {
        let mut source = read_json(&fixtures.join(format!("{fixture}.json")));
        let sited = QuantumSystem::from_dict(&source).unwrap();
        assert_eq!(sited.qudit(carrier).unwrap().site, Some(start));
        let sited_target = sited.target().unwrap();
        let reference =
            fs::read_to_string(fixtures.join(format!("{fixture}.target.json"))).unwrap();
        assert_eq!(sited_target.canonical_json(), reference);

        let fields = source.as_object_mut().unwrap();
        fields.remove("sites");
        fields.remove("zones");
        for qudit in fields.get_mut("qudits").unwrap().as_array_mut().unwrap() {
            qudit.as_object_mut().unwrap().remove("site");
        }
        let plain = QuantumSystem::from_dict(&source).unwrap().target().unwrap();
        assert_eq!(export(&sited_target, carrier), export(&plain, carrier));
    }
    let registered = QuantumSystem::from_dict(&json!({"name":"atom_array:4:grid"})).unwrap();
    assert!(!registered.sites().is_empty());
    let exported: Value =
        serde_json::from_str(&registered.target().unwrap().canonical_json()).unwrap();
    assert_eq!(json!(registered.sites()), exported["sites"]);
    assert_eq!(json!(registered.zones()), exported["zones"]);
}

#[test]
fn logical_frame_frequencies_match_python() {
    let fixtures = Path::new(SYSTEMS);
    let saved = read_json(&fixtures.join("frame_frequencies.json"));
    for (name, expected) in saved["registered"].as_object().unwrap() {
        let system = QuantumSystem::from_dict(&serde_json::json!({
            "format": "cudaq-pulse.system/1", "name": name
        }))
        .unwrap();
        let expected: Vec<f64> = serde_json::from_value(expected.clone()).unwrap();
        assert_eq!(system.qudit_freq(), expected, "{name}");
    }
    for (name, expected) in saved["inline"].as_object().unwrap() {
        let system = QuantumSystem::load(fixtures.join(format!("{name}.json"))).unwrap();
        let expected: Vec<f64> = serde_json::from_value(expected.clone()).unwrap();
        assert_eq!(system.qudit_freq(), expected, "{name}");
    }
}

#[test]
#[ignore = "nightly run supplies seeded Python oracle cases"]
fn nightly_inline_systems_match_python() {
    let file =
        std::env::var_os("CUDAQ_PULSE_NIGHTLY_SYSTEM_CASES").expect("path of Python oracle cases");
    let cases = read_json(Path::new(&file));
    let cases = cases.as_array().unwrap();
    assert!(!cases.is_empty());
    for (index, case) in cases.iter().enumerate() {
        let input: Value = serde_json::from_str(case["input"].as_str().unwrap()).unwrap();
        let label = format!("{} case {index}", input["name"]);
        let system =
            QuantumSystem::from_dict(&input).unwrap_or_else(|error| panic!("{label}: {error}"));
        let target = system.target().unwrap();
        let saved = Target::from_json(case["target"].to_string()).unwrap();
        assert_eq!(
            compare_target(&target, &case["target"], &label),
            saved.canonical_json(),
            "{label}"
        );
        compare_system_fields(&system.as_dict(), &case["system"], &label);
    }
}

#[test]
fn inline_system_problem_paths_match_python() {
    let problems = read_json(&Path::new(SYSTEMS).join("problems.json"));
    for case in problems.as_array().unwrap() {
        let error = QuantumSystem::from_dict(&case["input"]).err().unwrap();
        let name = case["name"].as_str().unwrap();
        let kind = match case["kind"].as_str() {
            Some("invalid") => ProblemKind::Invalid,
            Some("unsupported") => ProblemKind::Unsupported,
            _ => panic!("{name}: unexpected problem classification"),
        };
        let expected: BTreeSet<_> = case["paths"]
            .as_array()
            .unwrap()
            .iter()
            .map(|value| value.as_str().unwrap())
            .collect();
        let actual: BTreeSet<_> = error
            .problems()
            .iter()
            .map(|problem| {
                assert_eq!(problem.kind, kind, "{name}: {problem:?}");
                problem.path.as_str()
            })
            .collect();
        assert_eq!(actual, expected, "{name}");
    }
}
