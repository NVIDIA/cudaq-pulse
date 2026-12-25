// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// [docs:imports]
use cudaq_pulse::{
    Argument, CompileOptions, CompiledKernel, Definition, DefinitionLines, Error, EventKind,
    Kernel, NumericType, Param, Schedule, Scheduled, Target, compile,
};
// [/docs:imports]

// [docs:constants]
const AUX: i64 = 10; // X2
const DATA: i64 = 3; // D4
const INTERACTION_HZ: f64 = 5.276e9;
const PARK_OFFSET_HZ: f64 = -1.125e6;
// [/docs:constants]

// [docs:shot]
fn compile_shot(
    chip: &Target,
    coupling_lines: &[&[usize]],
    plateau: i64,
) -> Result<CompiledKernel, Box<dyn std::error::Error>> {
    let drive = DefinitionLines {
        drive: true,
        readout: false,
    };
    let cz = Definition {
        name: "cz",
        value_types: &[
            NumericType::F64,
            NumericType::F64,
            NumericType::F64,
            NumericType::F64,
            NumericType::F64,
            NumericType::I64,
            NumericType::I64,
            NumericType::I64,
            NumericType::I64,
        ],
        qudit_lines: &[drive, drive],
        coupling_lines,
        measurements: 0,
        readouts: 0,
    };
    let shot = Kernel::new("shot", chip, |kernel| {
        let aux = kernel.qudit(AUX)?;
        let data = kernel.qudit(DATA)?;
        let amplitude = Param::<f64>::new(0, "amplitude");
        let transition = Param::<f64>::new(1, "transition");
        let park = Param::<f64>::new(2, "park");
        let phase_aux = Param::<f64>::new(3, "X2__D4.cz.phase_aux");
        let phase_data = Param::<f64>::new(4, "X2__D4.cz.phase_data");
        kernel.call(
            &cz,
            &[aux, data],
            &[
                amplitude.expr(),
                transition.expr(),
                park.expr(),
                phase_aux.expr(),
                phase_data.expr(),
                plateau.into(),
                2.into(),
                32.into(),
                8.into(),
            ],
        )?;
        Ok(())
    })?;
    let options = CompileOptions {
        schedule: Schedule::Asap,
        ..CompileOptions::default()
    };
    Ok(compile(&shot, &options)?)
}
// [/docs:shot]

type Row = (String, i64, i64, i64);

fn event_rows(program: &Scheduled) -> Result<Vec<Row>, Error> {
    let table = program.events(10_000)?;
    Ok(table
        .root_events()
        .iter()
        .filter_map(|event| {
            let EventKind::Timed {
                kind,
                qudit: Some(qudit),
                duration_cycles: Some(length),
                ..
            } = &event.kind
            else {
                return None;
            };
            Some((kind.clone(), *qudit, event.start_cycles?, *length))
        })
        .collect())
}

fn length_ns(rows: &[Row], target: &Target) -> f64 {
    let end = rows
        .iter()
        .map(|(_, _, start, length)| start + length)
        .max()
        .unwrap();
    end as f64 / target.clock_ghz()
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    docs_snippets::region("imports"); // docs:hide
    docs_snippets::region("constants"); // docs:hide

    // [docs:definition]
    docs_snippets::region("definition"); // docs:hide
    let authored = Target::from_json(include_str!(
        "../../../examples/rust/targets/flux_cz_authored.json"
    ))?;
    let cz_definition = &authored.calibration_definitions()["cz"];
    assert!(cz_definition.contains("func.func @cz"));
    let authored_coupling_lines: &[&[usize]] = &[&[1], &[0]]; // D4, X2
    // [/docs:definition]

    // [docs:system]
    docs_snippets::region("system"); // docs:hide
    let frequencies = authored.qudit_frequencies_hz();
    for (label, index) in [("X2", AUX), ("D4", DATA)] {
        println!(
            "{label} idles at {:.3} GHz",
            frequencies[index as usize] / 1e9
        );
    }
    println!("X2-D4: interaction at {:.3} GHz", INTERACTION_HZ / 1e9);
    let names: Vec<_> = authored.calibration_definitions().keys().collect();
    println!(
        "program clock {:.1} GHz; gates kept: {names:?}",
        authored.clock_ghz()
    );
    // [/docs:system]

    // [docs:amplitudes]
    docs_snippets::region("amplitudes"); // docs:hide
    // The offsets come from the Python flux-tuning model for this pair.
    let amplitude = -0.30147553654387593;
    let park = 0.20033442275598645;
    println!("data {amplitude:+.4} flux quanta, auxiliary {park:+.4} flux quanta");
    println!(
        "auxiliary 1-2 transition at {:.4} GHz",
        (INTERACTION_HZ + PARK_OFFSET_HZ) / 1e9
    );
    // [/docs:amplitudes]

    docs_snippets::region("shot"); // docs:hide
    // [docs:values]
    docs_snippets::region("values"); // docs:hide
    let values = [amplitude, 0.99 * amplitude, park, 0.0, 0.0].map(Argument::Float);
    let compiled = compile_shot(&authored, authored_coupling_lines, 51)?;
    let program = compiled.lower(&values)?;
    let rows = event_rows(&program)?;
    for (kind, _, start, length) in &rows {
        if kind == "drive" {
            println!("{kind} {start} {length}");
        }
    }
    println!("gate length: {} ns", length_ns(&rows, &authored));
    // [/docs:values]

    // [docs:same_schedule]
    docs_snippets::region("same_schedule"); // docs:hide
    let shipped = Target::from_json(include_str!(
        "../../../examples/rust/targets/flux_cz_shipped.json"
    ))?;
    let shipped_coupling_lines: &[&[usize]] = &[&[0], &[1]]; // X2, D4
    for plateau in [51, 53] {
        let ours = compile_shot(&authored, authored_coupling_lines, plateau)?.lower(&values)?;
        let theirs = compile_shot(&shipped, shipped_coupling_lines, plateau)?.lower(&values)?;
        let same = event_rows(&ours)? == event_rows(&theirs)?;
        assert!(same);
        println!("plateau {plateau}: same schedule {same}");
    }
    // [/docs:same_schedule]

    // [docs:new_length]
    docs_snippets::region("new_length"); // docs:hide
    let mut rebound_values = values;
    rebound_values[1] = Argument::Float(0.98 * amplitude);
    let rebound = compiled.lower(&rebound_values)?;
    assert_eq!(rows, event_rows(&rebound)?);
    let longer = compile_shot(&authored, authored_coupling_lines, 53)?.lower(&values)?;
    let longer_rows = event_rows(&longer)?;
    println!(
        "gate length: {} ns, then {} ns",
        length_ns(&rows, &authored),
        length_ns(&longer_rows, &authored)
    );
    // [/docs:new_length]
    Ok(())
}
