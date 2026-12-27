// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::path::Path;

use cudaq_pulse::{LineRole, Target, TargetError};
use serde_json::{Value, json};

const TARGETS: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../tests/parity/targets");
const LATTICE: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../tests/parity/targets/transmon_lattice.json"
));

fn parse(value: &Value) -> Result<Target, TargetError> {
    Target::from_json(value.to_string())
}

#[test]
fn shipped_targets_round_trip_to_python_bytes() {
    for (name, carriers) in [
        ("atom_array", 4),
        ("cat_chain", 5),
        ("transmon_lattice", 4),
        ("transmon_surface17", 17),
    ] {
        let path = Path::new(TARGETS).join(format!("{name}.json"));
        let target = Target::from_file(&path).unwrap();
        assert_eq!(target.carrier_count(), carriers, "{name}");
        assert_eq!(target.carrier_ids().len(), carriers, "{name}");
        assert_eq!(target.qudit_frequencies_hz().len(), carriers, "{name}");
        assert_eq!(target.readout_frequencies_hz().len(), carriers, "{name}");
        assert_eq!(
            target.canonical_json(),
            std::fs::read_to_string(path).unwrap(),
            "{name}"
        );
    }
}

#[test]
fn native_inputs_resolve_derived_frequencies_and_tones() {
    let mut contents: Value = serde_json::from_str(LATTICE).unwrap();
    let expected_drive = contents["qudit_frequencies_hz"][0].take();
    let expected_readout = contents["readout_frequencies_hz"][0].take();
    contents["derived_numeric"]["qudit_frequencies_hz"] =
        json!([{ "qudit": 0, "frequency_hz": expected_drive }]);
    contents["derived_numeric"]["readout_frequencies_hz"] =
        json!([{ "qudit": 0, "frequency_hz": expected_readout }]);
    let derived_tone = contents["derived_numeric"]["line_tones"][0]["frequency_hz"].as_f64();

    let target = parse(&contents).unwrap();
    assert_eq!(
        Some(target.qudit_frequencies_hz()[0]),
        expected_drive.as_f64()
    );
    assert_eq!(
        Some(target.readout_frequencies_hz()[0]),
        expected_readout.as_f64()
    );
    let tones = target.line_tones(0, LineRole::Drive).unwrap();
    assert_eq!(tones.default_transition, [0, 1]);
    assert_eq!(tones.frequencies_hz.get(&[0, 2]).copied(), derived_tone);
    assert_eq!(
        target.line_grid(0, LineRole::Drive).unwrap().sample_rate,
        [1, 1]
    );
    assert_eq!(target.schedule_settings().readout_lanes, 2);
    let written: Value = serde_json::from_str(&target.canonical_json()).unwrap();
    assert_eq!(written, contents);

    contents["derived_numeric"]["qudit_frequencies_hz"] = json!([]);
    assert!(matches!(parse(&contents), Err(TargetError::Invalid(_))));
}

#[test]
fn sparse_carriers_keep_zero_slots_for_native_builds() {
    let mut contents: Value = serde_json::from_str(LATTICE).unwrap();
    contents["carrier_count"] = json!(1);
    contents["carrier_ids"] = json!([0, 2, 3]);
    contents["layout"] = json!([3, 0]);
    contents["qudit_frequencies_hz"][1] = json!(0.0);
    contents["readout_frequencies_hz"][1] = json!(0.0);
    contents["line_tones"]
        .as_array_mut()
        .unwrap()
        .retain(|row| row["qudit"] != 1);
    contents["line_grids"]
        .as_array_mut()
        .unwrap()
        .retain(|row| row["qudit"] != 1);
    contents["derived_numeric"]["line_tones"]
        .as_array_mut()
        .unwrap()
        .retain(|row| row["qudit"] != 1);
    assert!(matches!(parse(&contents), Err(TargetError::Invalid(_))));
    contents["gate_calibrations"]
        .as_array_mut()
        .unwrap()
        .retain(|row| row["qudit"] != 1);

    let target = parse(&contents).unwrap();
    assert_eq!(target.carrier_ids(), &[0, 2, 3]);
    assert_eq!(target.carrier_count(), 1);
    assert_eq!(target.layout(), &[3, 0]);
    assert_eq!(target.qudit_frequencies_hz()[1], 0.0);
    assert_eq!(target.qudit_frequencies_hz().len(), 4);
    assert!(target.line_tones(1, LineRole::Drive).is_none());

    contents["qudit_frequencies_hz"][1] = json!(1.0);
    assert!(matches!(parse(&contents), Err(TargetError::Invalid(_))));
}

#[test]
fn rejects_unknown_version_and_mismatched_clock_ratio() {
    assert!(matches!(
        Target::from_json(r#"{"format":"cudaq-pulse.target/2"}"#),
        Err(TargetError::UnsupportedFormat(format)) if format == "cudaq-pulse.target/2"
    ));
    let mut contents: Value = serde_json::from_str(LATTICE).unwrap();
    contents["clock_ratio"] = json!([4, 2]);
    assert!(matches!(parse(&contents), Err(TargetError::Invalid(_))));
    contents["clock_ghz"] = json!(0.1);
    contents["clock_ratio"] = json!([3602879701896397_u64, 36028797018963968_u64]);
    let target = parse(&contents).unwrap();
    assert_eq!(
        target.clock_ratio(),
        ["3602879701896397", "36028797018963968"]
    );

    contents["clock_ghz"] = json!(2.0_f64.powi(-200));
    let denominator = "1606938044258990275541962092341162602522202993782792835301376";
    contents["clock_ratio"] = serde_json::from_str(&format!("[1,{denominator}]")).unwrap();
    let target = parse(&contents).unwrap();
    assert_eq!(target.clock_ratio(), ["1", denominator]);
}

#[test]
fn canonical_json_uses_python_number_spelling_and_ascii_escapes() {
    let mut contents: Value = serde_json::from_str(LATTICE).unwrap();
    contents["calibration_definitions"]["µ 😀"] = json!("\n\u{7f}");
    contents["float_example"] = serde_json::from_str(
        "[1e16,1e-5,1.0,1e-4,-0.0,1e+100,4.94e-324,-887777373534812.25,2139774337014592.25]",
    )
    .unwrap();
    let target = parse(&contents).unwrap();
    let json = target.canonical_json();
    assert!(json.contains(concat!(
        r#""float_example":[1e+16,1e-05,1.0,0.0001,-0.0,1e+100,5e-324,"#,
        "-887777373534812.2,2139774337014592.2]"
    )));
    assert!(json.contains(r#""\u00b5 \ud83d\ude00":"\n\u007f""#));
    assert!(json.is_ascii());
}
