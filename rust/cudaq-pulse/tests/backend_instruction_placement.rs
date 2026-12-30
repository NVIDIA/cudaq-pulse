// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::collections::BTreeMap;

use cudaq_pulse::{
    BuildResult, CompileError, CompileOptions, Error, Target,
    backends::{Backend, BackendError, FlatProgram},
    compile, kernel,
    system::QuantumSystem,
};
use serde_json::{Value, json};

fn target(controllers: Value) -> Target {
    let fixtures: Value = serde_json::from_str(include_str!(
        "../../../tests/parity/controller_instruction_placement.json"
    ))
    .unwrap();
    let mut system = fixtures["shared_output_active_tones"]["system"].clone();
    system["control_system"]["controllers"] = controllers;
    QuantumSystem::from_dict(&system).unwrap().target().unwrap()
}

struct DriveCounts {
    reported_line: Option<i64>,
}

impl Backend for DriveCounts {
    type Artifact = ();
    type Output = ();

    fn name(&self) -> &str {
        "drive-counts"
    }

    fn control_system(&self) -> Value {
        json!({})
    }

    fn emit(&self, _: &FlatProgram) -> Result<(), BackendError> {
        unreachable!("instruction counting only")
    }

    fn run(&self, _: &(), _: usize) -> Result<(), BackendError> {
        unreachable!("instruction counting only")
    }

    fn count_instructions(
        &self,
        program: &FlatProgram,
    ) -> Result<Option<BTreeMap<i64, u64>>, BackendError> {
        if let Some(id) = self.reported_line {
            assert_eq!(program.lines.len(), 1);
            assert_eq!(program.lines[0].line, 1);
            return Ok(Some(BTreeMap::from([(id, 1)])));
        }
        let mut counts = BTreeMap::new();
        for event in &program.events {
            if event.kind == "drive"
                && let Some(line) = event.line
            {
                *counts.entry(line).or_default() += 1;
            }
        }
        Ok(Some(counts))
    }
}

#[test]
fn instruction_budgets_distinguish_named_outputs_on_the_same_carrier() {
    #[kernel]
    fn drive_named() -> BuildResult<()> {
        let carrier = qudit(0)?;
        let mut solo = drive_line_named(&carrier, "solo")?;
        let mut shared = drive_line_named(&carrier, "shared")?;
        drive(&mut solo, square(20, 0.05)?)?;
        drive(&mut shared, square(40, 0.05)?)?;
        drive(&mut shared, square(40, 0.06)?)
    }
    let hardware = |shared| {
        target(json!([{"drive_lines": [
            {"qudit": 0, "name": "solo", "max_instructions": 1},
            {"qudits": [0, 1], "name": "shared", "max_instructions": shared,
             "max_concurrent_tones": 2}
        ]}]))
    };
    let backend = DriveCounts {
        reported_line: None,
    };
    let options = CompileOptions {
        passes: &[],
        ..CompileOptions::default()
    };
    let fits = hardware(2);
    let kernel = drive_named(&fits).unwrap();
    let compiled = compile(&kernel, &options).unwrap();
    assert_eq!(compiled.lower(&[]).unwrap().program_starts(), [0]);
    assert_eq!(
        compiled
            .lower_placed_with_backend(&[], &[], 0, &backend)
            .unwrap()
            .program_starts(),
        [0]
    );

    let limited = hardware(1);
    let kernel = drive_named(&limited).unwrap();
    let compiled = compile(&kernel, &options).unwrap();
    for error in [
        compiled.lower(&[]).unwrap_err(),
        compiled
            .lower_placed_with_backend(&[], &[], 0, &backend)
            .unwrap_err(),
    ] {
        let text = error.to_string();
        assert!(
            text.contains("drive line 'shared': 2 instructions"),
            "{text}"
        );
    }
}

#[test]
fn backend_instruction_counts_use_global_ids_of_the_selected_partition() {
    #[kernel]
    fn drive_both() -> BuildResult<()> {
        let mut first = drive_line(&qudit(0)?)?;
        let mut second = drive_line_named(&qudit(1)?, "active")?;
        drive(&mut first, square(20, 0.05)?)?;
        drive(&mut second, square(40, 0.05)?)
    }
    let target = target(json!([
        {"model": "left", "drive_lines": [0]},
        {"model": "right", "drive_lines": [1,
            {"qudit": 1, "name": "active", "max_instructions": 1}]}
    ]));
    let kernel = drive_both(&target).unwrap();
    let compiled = compile(&kernel, &CompileOptions::default()).unwrap();
    let lower = |id| {
        compiled.lower_placed_with_backend(
            &[],
            &[],
            1,
            &DriveCounts {
                reported_line: Some(id),
            },
        )
    };
    assert_eq!(lower(1).unwrap().program_starts(), [0]);
    assert!(matches!(
        lower(0),
        Err(CompileError::Native {
            error: Error::InvalidBackendInstructionCounts(_),
            ..
        })
    ));
}
