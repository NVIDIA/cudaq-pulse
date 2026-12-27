// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cudaq_pulse::system::QuantumSystem;
use serde::Deserialize;
use serde_json::Value;

#[derive(Deserialize)]
struct Expected {
    system: Value,
    qudit_calibrations: Vec<String>,
    couplings: Vec<String>,
    coupling_calibrations: Vec<String>,
    residual_zz: Vec<String>,
    readout_crosstalk: Vec<String>,
}

fn strings<T: ToString>(values: &[T]) -> Vec<String> {
    values.iter().map(ToString::to_string).collect()
}

#[test]
fn calibrations_and_interactions_display_match_python() {
    let expected: Expected = serde_json::from_str(include_str!(
        "../../../tests/parity/coupling_calibration_display.json"
    ))
    .unwrap();
    let system = QuantumSystem::from_dict(&expected.system).unwrap();
    let coupling = system.coupling(0, 2).unwrap();
    assert_eq!(
        vec![
            system.coupling(0, 1).unwrap().to_string(),
            coupling.to_string(),
        ],
        expected.couplings,
    );
    assert_eq!(
        strings(&system.qudit(0).unwrap().calibrations),
        expected.qudit_calibrations
    );
    assert_eq!(
        strings(&coupling.calibrations),
        expected.coupling_calibrations
    );
    assert_eq!(strings(system.residual_zz()), expected.residual_zz);
    assert_eq!(
        strings(system.readout_crosstalk()),
        expected.readout_crosstalk
    );
}
