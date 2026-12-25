// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{collections::BTreeMap, env, fs};

use cudaq_pulse::{
    Argument, BuildResult, CompileOptions, Definition, DefinitionLines, Error, EventKind, Kernel,
    NumericType, Param, Schedule, Scheduled, Target, compile, system::QuantumSystem,
};
use serde_json::json;

// [docs:shot]
fn shot(chip: &Target) -> BuildResult<Kernel<'_>> {
    let x = Definition {
        name: "x",
        value_types: &[NumericType::F64],
        qudit_lines: &[DefinitionLines {
            drive: true,
            readout: false,
        }],
        coupling_lines: &[],
        measurements: 0,
        readouts: 0,
    };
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
    Kernel::new("shot", chip, |kernel| {
        let qudit = kernel.qudit(0)?;
        let x_amplitude = Param::<f64>::new(0, "x_amplitude");
        let readout_amplitude = Param::<f64>::new(1, "readout_amplitude");
        kernel.call(&x, &[qudit], &[x_amplitude.expr()])?;
        kernel.call(&mz, &[qudit], &[readout_amplitude.expr()])?;
        Ok(())
    })
}
// [/docs:shot]

fn print_schedule(program: &Scheduled) -> Result<(), Error> {
    let events = program.events(10_000)?;
    for event in events.root_events() {
        if let (
            EventKind::Timed {
                kind,
                duration_cycles: Some(duration),
                ..
            },
            Some(start),
        ) = (&event.kind, event.start_cycles)
        {
            println!("{kind} {start} {duration}");
        }
    }
    Ok(())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // [docs:write_x]
    docs_snippets::region("write_x"); // docs:hide
    let x = include_str!("../targets/calibration_x.mlir");
    // [/docs:write_x]

    // [docs:write_mz]
    docs_snippets::region("write_mz"); // docs:hide
    let mz = include_str!("../targets/calibration_mz.mlir");
    // [/docs:write_mz]

    // [docs:definitions]
    docs_snippets::region("definitions"); // docs:hide
    let mut system = QuantumSystem::from_dict(&json!({
        "format": "cudaq-pulse.system/1",
        "name": "my_device",
        "model": {"kind": "transmon"},
        "clock_ghz": 2.0,
        "qudits": [{
            "index": 0,
            "frequency_hz": 5.1e9,
            "anharmonicity_hz": -2.2e8,
            "t1_us": 60.0,
            "t2_star_us": 40.0,
        }],
    }))?;
    system.replace_mlir_definitions(BTreeMap::from([
        ("x".to_owned(), x.to_owned()),
        ("mz".to_owned(), mz.to_owned()),
    ]))?;
    let names: Vec<_> = system.mlir_definitions().keys().collect();
    println!("{names:?}");
    let definition = &system.mlir_definitions()["x"];
    let body = definition
        .lines()
        .skip_while(|line| line.starts_with("// SPDX-") || line.is_empty())
        .collect::<Vec<_>>()
        .join("\n");
    println!("{body}");
    // [/docs:definitions]

    // [docs:save]
    docs_snippets::region("save"); // docs:hide
    let path = env::temp_dir().join(format!("cudaq-pulse-my-device-{}.json", std::process::id()));
    let text = serde_json::to_string_pretty(&system.as_dict())?;
    fs::write(&path, text)?;
    let device = QuantumSystem::load(&path)?;
    fs::remove_file(&path)?;
    println!("{}", device.as_dict()["format"].as_str().unwrap());
    println!("{}", device.as_dict() == system.as_dict());
    // [/docs:save]

    docs_snippets::region("shot"); // docs:hide
    // [docs:schedule]
    docs_snippets::region("schedule"); // docs:hide
    let chip = device.target()?;
    let kernel = shot(&chip)?;
    let options = CompileOptions {
        schedule: Schedule::Asap,
        ..CompileOptions::default()
    };
    let compiled = compile(&kernel, &options)?;
    let arguments = [0.25, 0.1];
    let program = compiled.lower(&arguments.map(Argument::Float))?;
    print_schedule(&program)?;
    // [/docs:schedule]

    // [docs:retune]
    docs_snippets::region("retune"); // docs:hide
    let names: Vec<_> = compiled
        .parameters()
        .iter()
        .map(|param| param.name.as_ref())
        .collect();
    println!("{names:?}");
    println!("{arguments:?}");
    let new_arguments = [0.3, arguments[1]];
    let retuned = compiled.lower(&new_arguments.map(Argument::Float))?;
    let events = retuned.events(10_000)?;
    let starts: Vec<_> = events
        .root_events()
        .iter()
        .filter_map(|event| event.start_cycles)
        .collect();
    println!("{new_arguments:?}");
    println!("{starts:?}");
    // [/docs:retune]

    // [docs:new_shape]
    docs_snippets::region("new_shape"); // docs:hide
    let mut longer = QuantumSystem::from_dict(&device.as_dict())?;
    let mut definitions = longer.mlir_definitions().clone();
    definitions.insert(
        "x".to_owned(),
        include_str!("../targets/calibration_x_longer.mlir").to_owned(),
    );
    longer.replace_mlir_definitions(definitions)?;
    let target = longer.target()?;
    println!(
        "{} {}",
        longer.as_dict() == device.as_dict(),
        target.qudit_frequencies_hz() == chip.qudit_frequencies_hz()
    );
    let program = compile(&shot(&target)?, &options)?.lower(&arguments.map(Argument::Float))?;
    print_schedule(&program)?;
    // [/docs:new_shape]
    Ok(())
}
