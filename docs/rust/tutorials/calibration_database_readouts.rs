// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cudaq_pulse::{
    Argument, BuildResult, CompileOptions, Definition, DefinitionLines, Kernel, NumericType, Param,
    Schedule, Target, compile,
    export::{ControllerProgram, EventKind, ExportOptions},
};

// [docs:react]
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
        let flip = Param::<f64>::new(0, "x_amplitude");
        let probe = Param::<f64>::new(1, "readout_amplitude");
        kernel.call(&x, &[qudit], &[flip.expr()])?;
        let measurements = kernel.call(&mz, &[qudit], &[probe.expr()])?;
        let [outcome] = measurements.as_slice() else {
            unreachable!("mz returns one measurement");
        };
        kernel.if_(*outcome, |kernel, excited| {
            if excited {
                kernel.call(&x, &[qudit], &[flip.expr()])?;
            }
            Ok(())
        })
    })
}
// [/docs:react]

fn run(chip: &Target) -> Result<ControllerProgram, Box<dyn std::error::Error>> {
    let options = CompileOptions {
        schedule: Schedule::Asap,
        ..CompileOptions::default()
    };
    let program =
        compile(&shot(chip)?, &options)?.lower(&[Argument::Float(0.25), Argument::Float(0.1)])?;
    let bytes = program.export_v2(&ExportOptions::new("transmon_surface17", chip))?;
    Ok(ControllerProgram::from_bytes(&bytes)?)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // [docs:readout_definition]
    docs_snippets::region("readout_definition"); // docs:hide
    let chip = Target::from_json(include_str!("../targets/calibration_readout_37.json"))?;
    let mz = &chip.calibration_definitions()["mz"];
    let returned = mz
        .lines()
        .find(|line| line.trim_start().starts_with("return "))
        .unwrap();
    println!("{}", returned.trim());
    // [/docs:readout_definition]

    docs_snippets::region("react"); // docs:hide
    // [docs:schedule]
    docs_snippets::region("schedule"); // docs:hide
    let program = run(&chip)?;
    for event in &program.events {
        let kind = match event.kind {
            EventKind::Drive => "play",
            EventKind::Readout => "readout",
            _ => continue,
        };
        let arms: Vec<_> = event
            .conditions
            .iter()
            .map(|condition| condition.arm)
            .collect();
        println!(
            "{kind} {} {} {arms:?}",
            event.start_cycles.unwrap(),
            event.duration_cycles.unwrap()
        );
    }
    // [/docs:schedule]

    // [docs:latencies]
    docs_snippets::region("latencies"); // docs:hide
    for (latency, source) in [
        (0, include_str!("../targets/calibration_readout_0.json")),
        (37, include_str!("../targets/calibration_readout_37.json")),
        (100, include_str!("../targets/calibration_readout_100.json")),
    ] {
        let chip = Target::from_json(source)?;
        let program = run(&chip)?;
        let correction = program
            .events
            .iter()
            .find(|event| event.kind == EventKind::Drive && !event.conditions.is_empty())
            .unwrap();
        println!("{latency} {}", correction.start_cycles.unwrap());
    }
    // [/docs:latencies]
    Ok(())
}
