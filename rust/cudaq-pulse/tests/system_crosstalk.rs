// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::f64::consts::{FRAC_PI_2, PI};

use cudaq_pulse::{
    CompileOptions, Error, IrLevel, Kernel, Scheduled, Target, compile,
    simulation::{CpuProgramOptions, SimOptions, simulate},
    system::{QuantumSystem, ReadoutChi},
};
use serde::Deserialize;

const SOURCE: &str = include_str!("../../../tests/parity/systems/readout-crosstalk.json");

#[derive(Deserialize)]
struct Reference {
    cases: Vec<Case>,
}

#[derive(Deserialize)]
struct Case {
    resonator_of: i64,
    flip: bool,
    quarter: bool,
    crossed: f64,
    plain: f64,
}

fn ramsey(target: &Target, case: &Case, read_out: bool) -> Scheduled {
    // Exercise both concrete compilation and runtime carrier specialization.
    let runtime = case.resonator_of == 2;
    let kernel = Kernel::new("ramsey", target, |builder| {
        let data = builder.qudit(0)?;
        let sensed = if runtime {
            builder.runtime_qudit(0)?
        } else {
            builder.qudit(case.resonator_of)?
        };
        let mut data = builder.drive_line(&data)?;
        let mut ancilla = builder.drive_line(&sensed)?;
        let mut readout = builder.readout_line(&sensed)?;
        if case.flip {
            let flip = builder.square(40, 1.0)?;
            builder.drive(&mut ancilla, flip)?;
        }
        builder.sync(&mut [
            (&mut data).into(),
            (&mut ancilla).into(),
            (&mut readout).into(),
        ])?;
        let half = builder.square(40, 0.5)?;
        builder.drive(&mut data, half)?;
        builder.sync(&mut [(&mut data).into(), (&mut readout).into()])?;
        builder.shift_frequency(readout.tone(), 0.9e6)?;
        if read_out {
            let envelope = builder.square(200, 0.2)?;
            builder.readout(&mut readout, envelope)?;
        } else {
            builder.wait(&mut readout, 200)?;
        }
        builder.wait(&mut readout, 120)?;
        builder.sync(&mut [(&mut data).into(), (&mut readout).into()])?;
        if case.quarter {
            builder.shift_phase(data.tone(), FRAC_PI_2)?;
        }
        builder.drive(&mut data, half)
    })
    .unwrap();
    let compiled = compile(&kernel, &CompileOptions::default()).unwrap();
    if runtime {
        compiled.lower_placed(&[], &[case.resonator_of]).unwrap()
    } else {
        compiled.lower(&[]).unwrap()
    }
}

fn population(program: &Scheduled, resonator_of: i64) -> Result<f64, Error> {
    let options = SimOptions {
        dt_ns: Some(0.05),
        program: CpuProgramOptions {
            modes: &[0, resonator_of],
            level_counts: &[2; 3],
            drive_scale_rad_per_ns: &[PI / 20.0; 3],
            ..CpuProgramOptions::default()
        },
        ..SimOptions::default()
    };
    Ok(simulate(program, &options)?.level_population(0, 1).unwrap())
}

#[test]
fn inline_crosstalk_matches_python_without_changing_the_compile_target() {
    let reference: Reference =
        serde_json::from_str(include_str!("../../../tests/parity/system_crosstalk.json")).unwrap();
    let mut source: serde_json::Value = serde_json::from_str(SOURCE).unwrap();
    let crossed = QuantumSystem::from_dict(&source).unwrap();
    assert_eq!(
        crossed.readout_crosstalk()[0].chi_hz,
        ReadoutChi::Constant(-19000.0)
    );
    assert_eq!(
        crossed.readout_crosstalk()[1].chi_hz,
        ReadoutChi::ByLevel(vec![-20000.0, -26000.0])
    );
    for empty in [serde_json::json!([]), serde_json::Value::Null] {
        source["readout_crosstalk"] = empty;
        let plain = QuantumSystem::from_dict(&source).unwrap();
        assert!(plain.readout_crosstalk().is_empty());
        assert!(plain.as_dict().get("readout_crosstalk").is_none());
    }
    let plain = QuantumSystem::from_dict(&source).unwrap();
    let crossed = crossed.target().unwrap();
    let plain = plain.target().unwrap();
    assert_eq!(crossed.canonical_json(), plain.canonical_json());
    assert_eq!(
        crossed.canonical_json(),
        include_str!("../../../tests/parity/systems/readout-crosstalk.target.json")
    );

    for case in reference.cases {
        let with = ramsey(&crossed, &case, true);
        let without = ramsey(&plain, &case, true);
        assert_eq!(
            with.mlir(IrLevel::Pulse).unwrap(),
            without.mlir(IrLevel::Pulse).unwrap()
        );
        let observed = population(&with, case.resonator_of).unwrap();
        let baseline = population(&without, case.resonator_of).unwrap();
        assert!(
            (observed - case.crossed).abs() < 2e-6,
            "Rust {observed}, Python {}",
            case.crossed
        );
        assert!(
            (baseline - case.plain).abs() < 2e-6,
            "Rust {baseline}, Python {}",
            case.plain
        );
        if case.quarter && !case.flip {
            let overridden = with.with_readout_crosstalk(&[]).unwrap();
            assert_eq!(
                population(&overridden, case.resonator_of).unwrap(),
                baseline
            );
        }
    }
}

#[test]
fn missing_resonator_is_refused_only_when_the_program_reads_it() {
    let mut source: serde_json::Value = serde_json::from_str(SOURCE).unwrap();
    source["qudits"][1]["readout"] = serde_json::Value::Null;
    let target = QuantumSystem::from_dict(&source).unwrap().target().unwrap();
    let reference: Reference =
        serde_json::from_str(include_str!("../../../tests/parity/system_crosstalk.json")).unwrap();
    let case = &reference.cases[0];
    assert!(population(&ramsey(&target, case, false), 1).is_ok());
    assert!(matches!(
        population(&ramsey(&target, case, true), 1),
        Err(Error::UnsupportedReadoutCrosstalk {
            entry: 1,
            resonator_of: 1,
            qudit: 0,
            reason: "has no readout",
        })
    ));
}
