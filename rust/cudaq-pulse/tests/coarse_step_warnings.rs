// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#![cfg(feature = "macros")]

use cudaq_pulse::{
    BuildResult, CompileOptions, SimOptions, Target, compile, kernel, simulate,
    simulation::CpuProgramOptions,
    system::{NeutralAtomModel, ResidualZZ},
};
use serde_json::Value;

const ORACLE: &str = include_str!("../../../tests/parity/fixtures/neutral_atom_coarse_step.json");

#[kernel]
fn drive_atoms() -> BuildResult<()> {
    for carrier in [0, 1, 2] {
        let atom = qudit(carrier)?;
        let mut line = drive_line(&atom)?;
        drive(&mut line, square(4, 0.1)?)?;
    }
    Ok(())
}

#[test]
fn explicit_neutral_atom_coarse_step_warning_matches_python()
-> Result<(), Box<dyn std::error::Error>> {
    let oracle: Value = serde_json::from_str(ORACLE)?;
    let positions: [[f64; 2]; 3] = serde_json::from_value(oracle["positions_um"].clone())?;
    let interactions = [[0, 1], [0, 2], [1, 2]].map(|[a, b]| {
        let [x, y] = positions[a];
        let [other_x, other_y] = positions[b];
        ResidualZZ {
            qudits: [a as i64, b as i64],
            levels: Some([1, 1]),
            rate_hz: NeutralAtomModel::new(862.69e9)
                .unwrap()
                .interaction_hz((x - other_x).hypot(y - other_y))
                .unwrap(),
        }
    });
    let target = Target::from_json(include_str!(
        "../../../tests/parity/targets/atom_array.json"
    ))?;
    let kernel = drive_atoms(&target)?;
    let program = compile(&kernel, &CompileOptions::default())?.lower(&[])?;
    let options = SimOptions {
        program: CpuProgramOptions {
            modes: &[0, 1, 2],
            level_counts: &[2; 3],
            residual_zz: &interactions,
            ..Default::default()
        },
        ..Default::default()
    };
    let coarse = simulate(
        &program,
        &SimOptions {
            dt_ns: oracle["coarse_dt_ns"].as_f64(),
            ..options
        },
    )?;
    let warning = coarse.coarse_step_warning().expect("warning at 18.6 steps");
    assert_eq!(warning.to_string(), oracle["message"].as_str().unwrap());
    assert_eq!(
        coarse.postselect(|_| true)?.coarse_step_warning(),
        Some(warning)
    );
    let fine = simulate(
        &program,
        &SimOptions {
            dt_ns: oracle["fine_dt_ns"].as_f64(),
            ..options
        },
    )?;
    assert!(fine.coarse_step_warning().is_none());
    assert!(
        simulate(&program, &options)?
            .coarse_step_warning()
            .is_none()
    );
    Ok(())
}
