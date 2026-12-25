// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::collections::BTreeMap;

use cudaq_pulse::{
    Argument, BuildResult, CompileOptions, Definition, DefinitionLines, Error, EventKind, Kernel,
    NumericType, Param, Schedule, Scheduled, Target, compile, system::QuantumSystem,
};
use serde_json::json;

const DRIVE: &[DefinitionLines] = &[DefinitionLines {
    drive: true,
    readout: false,
}];
const X: Definition<'_> = Definition {
    name: "x",
    value_types: &[NumericType::F64],
    qudit_lines: DRIVE,
    coupling_lines: &[],
    measurements: 0,
    readouts: 0,
};

fn signature(source: &str) -> &str {
    source
        .lines()
        .map(str::trim)
        .find(|line| line.starts_with("func.func"))
        .expect("a validated definition has an entry")
        .split(" attributes")
        .next()
        .unwrap()
}

fn print_schedule(program: &Scheduled, show_qudit: bool) -> Result<(), Error> {
    for event in program.events(100)?.root_events() {
        if let (
            EventKind::Timed {
                kind,
                qudit: Some(qudit),
                duration_cycles: Some(duration),
                ..
            },
            Some(start),
        ) = (&event.kind, event.start_cycles)
        {
            if show_qudit {
                println!("{qudit} {start} {duration}");
            } else {
                println!("{kind} {start} {duration}");
            }
        }
    }
    Ok(())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // [docs:definitions]
    docs_snippets::region("definitions"); // docs:hide
    let x = include_str!("../targets/calibration_x.mlir");
    let mz = include_str!("../targets/calibration_mz.mlir");
    let mut device = QuantumSystem::from_dict(&json!({
        "format": "cudaq-pulse.system/1",
        "name": "two_transmons",
        "model": {"kind": "transmon"},
        "clock_ghz": 2.0,
        "qudits": [
            {"index": 0, "frequency_hz": 5.1e9, "anharmonicity_hz": -2.2e8,
             "t1_us": 60.0, "t2_star_us": 40.0},
            {"index": 1, "frequency_hz": 5.2e9, "anharmonicity_hz": -2.2e8,
             "t1_us": 60.0, "t2_star_us": 40.0},
        ],
    }))?;
    device.replace_mlir_definitions(BTreeMap::from([
        ("x".to_owned(), x.to_owned()),
        ("mz".to_owned(), mz.to_owned()),
    ]))?;
    let names: Vec<_> = device.mlir_definitions().keys().collect();
    println!("{names:?}");
    println!("{}", signature(&device.mlir_definitions()["mz"]));
    // [/docs:definitions]

    // [docs:width_definition]
    docs_snippets::region("width_definition"); // docs:hide
    let mut wide = QuantumSystem::from_dict(&device.as_dict())?;
    let mut definitions = wide.mlir_definitions().clone();
    definitions.insert(
        "x_wide".to_owned(),
        include_str!("../targets/calibration_x_wide.mlir").to_owned(),
    );
    wide.replace_mlir_definitions(definitions)?;
    println!("{}", signature(&wide.mlir_definitions()["x_wide"]));
    // [/docs:width_definition]

    // [docs:width_call]
    docs_snippets::region("width_call"); // docs:hide
    let x_wide = Definition {
        name: "x_wide",
        value_types: &[NumericType::F64, NumericType::I64],
        ..X
    };
    let wide_target = wide.target()?;
    let options = CompileOptions {
        schedule: Schedule::Asap,
        ..CompileOptions::default()
    };
    for width in [40_i64, 24] {
        let shot = Kernel::new("width_shot", &wide_target, |kernel| {
            let qudit = kernel.qudit(0)?;
            kernel.call(&x_wide, &[qudit], &[0.2.into(), width.into()])?;
            Ok(())
        })?;
        let program = compile(&shot, &options)?.lower(&[])?;
        print_schedule(&program, false)?;
    }
    // [/docs:width_call]

    // [docs:round_trip]
    docs_snippets::region("round_trip"); // docs:hide
    let written = device.as_dict();
    let system = QuantumSystem::from_dict(&written)?;
    let names: Vec<_> = system.mlir_definitions().keys().collect();
    println!("{} {names:?}", written["format"].as_str().unwrap());
    println!("{}", system.as_dict() == written);

    let mut replaced = system;
    replaced.replace_mlir_definitions(BTreeMap::from([
        ("x".to_owned(), device.mlir_definitions()["x"].clone()),
        ("mz".to_owned(), mz.to_owned()),
    ]))?;
    println!("{}", replaced.as_dict() == written);
    // [/docs:round_trip]

    // [docs:flip_and_read]
    docs_snippets::region("flip_and_read"); // docs:hide
    fn flip_and_read(target: &Target) -> BuildResult<Kernel<'_>> {
        let mz = Definition {
            name: "mz",
            value_types: &[NumericType::F64],
            qudit_lines: &[DefinitionLines {
                drive: true,
                readout: true,
            }],
            coupling_lines: &[],
            measurements: 1,
            readouts: 1,
        };
        Kernel::new("flip_and_read", target, |kernel| {
            let qudit = kernel.qudit(0)?;
            let x_amplitude = Param::<f64>::new(0, "D1.x.amplitude");
            let mz_amplitude = Param::<f64>::new(1, "D1.mz.amplitude");
            kernel.call(&X, &[qudit], &[x_amplitude.expr()])?;
            kernel.call(&mz, &[qudit], &[mz_amplitude.expr()])?;
            Ok(())
        })
    }

    let target = device.target()?;
    let compiled = compile(&flip_and_read(&target)?, &options)?;
    let arguments = [0.25, 0.1];
    let program = compiled.lower(&arguments.map(Argument::Float))?;
    print_schedule(&program, false)?;
    let names: Vec<_> = compiled
        .parameters()
        .iter()
        .map(|parameter| parameter.name.as_ref())
        .collect();
    println!("{names:?}");
    let stronger = [0.3, arguments[1]];
    let retuned = compiled.lower(&stronger.map(Argument::Float))?;
    assert_eq!(retuned.events(100)?, program.events(100)?);
    println!("{stronger:?}");
    // [/docs:flip_and_read]

    // [docs:replace_definition]
    docs_snippets::region("replace_definition"); // docs:hide
    let mut recalibrated = QuantumSystem::from_dict(&device.as_dict())?;
    let mut definitions = recalibrated.mlir_definitions().clone();
    definitions.insert(
        "x".to_owned(),
        include_str!("../targets/calibration_x64.mlir").to_owned(),
    );
    recalibrated.replace_mlir_definitions(definitions)?;
    let target = recalibrated.target()?;
    let longer =
        compile(&flip_and_read(&target)?, &options)?.lower(&arguments.map(Argument::Float))?;
    print_schedule(&longer, false)?;
    // [/docs:replace_definition]

    // [docs:separate_definitions]
    docs_snippets::region("separate_definitions"); // docs:hide
    let mut pair = QuantumSystem::from_dict(&device.as_dict())?;
    let mut definitions = pair.mlir_definitions().clone();
    definitions.insert(
        "x_q1".to_owned(),
        include_str!("../targets/calibration_x_q1.mlir").to_owned(),
    );
    pair.replace_mlir_definitions(definitions)?;
    let target = pair.target()?;
    let x_q1 = Definition { name: "x_q1", ..X };
    let both = Kernel::new("flip_both", &target, |kernel| {
        let q0 = kernel.qudit(0)?;
        let q1 = kernel.qudit(1)?;
        kernel.call(&X, &[q0], &[0.25.into()])?;
        kernel.call(&x_q1, &[q1], &[0.25.into()])?;
        Ok(())
    })?;
    let program = compile(&both, &options)?.lower(&[])?;
    print_schedule(&program, true)?;
    // [/docs:separate_definitions]
    Ok(())
}
