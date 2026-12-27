// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::collections::BTreeMap;

use cudaq_pulse::controller::{OpClass, OpCounts, OpCycles};
use serde::Deserialize;

#[derive(Deserialize)]
struct Fixture {
    classes: Vec<String>,
    cases: Vec<Case>,
}

#[derive(Deserialize)]
struct Case {
    counts: BTreeMap<String, u64>,
    cycles: BTreeMap<String, u64>,
    total: u128,
    counts_text: String,
    cycles_text: String,
}

#[test]
fn operation_tables_match_python() -> Result<(), serde_json::Error> {
    let fixture: Fixture =
        serde_json::from_str(include_str!("../../../tests/parity/operation_cost.json"))?;
    assert_eq!(
        OpClass::ALL.map(|kind| kind.to_string()),
        fixture.classes.as_slice()
    );
    for case in fixture.cases {
        let mut counts = OpCounts::default();
        for (name, &count) in &case.counts {
            let class = OpClass::from_name(name).expect("known operation");
            counts = counts.replace(class, count).expect("counted operation");
        }
        let mut cycles = OpCycles::default();
        for (name, &cost) in &case.cycles {
            let class = OpClass::from_name(name).expect("known operation");
            cycles = cycles.replace(class, cost);
        }

        for class in OpClass::ALL {
            let name = class.name();
            let expected = (class != OpClass::Loop).then(|| *case.counts.get(name).unwrap_or(&0));
            assert_eq!(counts.get(class), expected);
            assert_eq!(cycles.get(class), *case.cycles.get(name).unwrap_or(&1));
        }
        assert_eq!(counts.total(), case.total);
        assert_eq!(counts.to_string(), case.counts_text);
        assert_eq!(cycles.to_string(), case.cycles_text);
    }
    assert!(OpClass::from_name("fma").is_none());
    assert!(OpCounts::default().replace(OpClass::Loop, 1).is_none());
    Ok(())
}
