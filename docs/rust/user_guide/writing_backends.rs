// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cudaq_pulse_examples::ExampleResult;

fn main() -> ExampleResult {
    docs_snippets::region("text_backend");

    // [docs:using_backend]
    docs_snippets::region("using_backend"); // docs:hide
    use cudaq_pulse::backends::Backend;
    use cudaq_pulse_examples::backend_examples::{demo, text::TextBackend};

    let backend = TextBackend;
    // This example compiles a drive and readout and exports the schedule in /1.
    let program = demo(&backend, false)?;
    let instructions = backend.emit(&program)?;
    let shots = backend.run(&instructions, 1)?;
    println!("{shots:?}");
    // [/docs:using_backend]

    // [docs:validate_backend]
    docs_snippets::region("validate_backend"); // docs:hide
    use cudaq_pulse_examples::backend_examples::validate_text;

    let report = validate_text(&backend, &instructions)?;
    println!("{report}");
    // [/docs:validate_backend]

    // [docs:slow_backend]
    docs_snippets::region("slow_backend"); // docs:hide
    use cudaq_pulse_examples::backend_examples::slow_feedback;

    let delay = slow_feedback()?;
    println!("conditional drive waits {delay} cycles after readout");
    // [/docs:slow_backend]

    // [docs:flux_cz]
    docs_snippets::region("flux_cz"); // docs:hide
    use cudaq_pulse::{
        CompileOptions, CouplingPlacement, Kernel, Schedule, Target, compile, export::ExportOptions,
    };
    use cudaq_pulse_examples::backend_examples::coupling::coupling_pulses;
    use serde_json::{Value, json};

    let reference: Value =
        serde_json::from_str(include_str!("../targets/writing_backends_coupling.json"))?;
    let target = Target::from_json(reference["target"].to_string())?;
    let flux_cz = Kernel::new("flux_cz", &target, |builder| {
        let a = builder.qudit(0)?;
        let b = builder.qudit(1)?;
        let mut da = builder.drive_line(&a)?;
        let mut db = builder.drive_line(&b)?;
        let mut cab = builder.coupling_line_with_placement(
            &[a, b],
            CouplingPlacement {
                delay_cycles: 3,
                ..CouplingPlacement::default()
            },
        )?;
        let mut ca = builder.coupling_line(&[a])?;
        let flip = builder.square(16, 0.1)?;
        builder.drive(&mut da, flip)?;
        builder.sync(&mut [
            (&mut da).into(),
            (&mut db).into(),
            (&mut cab).into(),
            (&mut ca).into(),
        ])?;
        let coupled = builder.square(24, 0.3)?;
        builder.drive_coupling(&mut cab, coupled)?;
        let tune = builder.square(24, -0.2)?;
        builder.drive_coupling(&mut ca, tune)?;
        builder.shift_phase(da.tone(), -0.1)?;
        builder.shift_phase(db.tone(), -0.2)?;
        builder.wait(&mut da, 24)?;
        builder.wait(&mut db, 24)?;
        builder.drive(&mut db, flip)
    })?;
    let options = CompileOptions {
        schedule: Schedule::Asap,
        ..CompileOptions::default()
    };
    let programmed = compile(&flux_cz, &options)?.lower(&[])?;
    let pulses = coupling_pulses(&programmed)?;
    let samples = pulses
        .iter()
        .map(|pulse| {
            (
                pulse.line,
                pulse.start,
                pulse.samples.re.len(),
                pulse.samples.re[0],
            )
        })
        .collect::<Vec<_>>();
    println!("{samples:?}");
    let rest = programmed
        .without_coupling_lines()?
        .ok_or("the flux example needs coupling lines")?;
    let options = ExportOptions {
        schedule: Schedule::Asap,
        ..ExportOptions::new("flux_pair", &target)
    };
    let controller: Value = serde_json::from_slice(&rest.export_v2(&options)?)?;
    let events = controller["events"]
        .as_array()
        .ok_or("controller events")?
        .iter()
        .map(|event| {
            let line = event.get("line").unwrap_or(&event["lines"]);
            json!([event["kind"], line, event["start_cycles"]])
        })
        .collect::<Vec<_>>();
    println!("{}", serde_json::to_string(&events)?);
    // [/docs:flux_cz]
    assert_eq!(json!(samples), reference["pulses"]);
    assert_eq!(json!(events), reference["events"]);
    assert_eq!(controller, reference["rest"]);
    Ok(())
}
