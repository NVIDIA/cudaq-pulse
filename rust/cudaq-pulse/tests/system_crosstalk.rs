// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::f64::consts::{FRAC_PI_2, PI};

use cudaq_pulse::{
    BuildResult, CompileOptions, Error, IrLevel, Scheduled, Target, compile, kernel,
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
    #[kernel]
    fn ramsey(case: &Case, read_out: bool, runtime: bool) -> BuildResult<()> {
        let data = qudit(0)?;
        let sensed = if runtime {
            runtime_qudit(0)?
        } else {
            qudit(case.resonator_of)?
        };
        let mut data = drive_line(&data)?;
        let mut ancilla = drive_line(&sensed)?;
        let mut probe = readout_line(&sensed)?;
        if case.flip {
            let flip = square(40, 1.0)?;
            drive(&mut ancilla, flip)?;
        }
        sync(&mut data, &mut ancilla, &mut probe)?;
        let half = square(40, 0.5)?;
        drive(&mut data, half)?;
        sync(&mut data, &mut probe)?;
        shift_frequency(probe.tone(), 0.9e6)?;
        if read_out {
            let envelope = square(200, 0.2)?;
            readout(&mut probe, envelope)?;
        } else {
            wait(&mut probe, 200)?;
        }
        wait(&mut probe, 120)?;
        sync(&mut data, &mut probe)?;
        if case.quarter {
            shift_phase(data.tone(), FRAC_PI_2)?;
        }
        drive(&mut data, half)
    }
    let kernel = ramsey(target, case, read_out, runtime).unwrap();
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
