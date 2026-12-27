// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// [docs:imports]
use cudaq_pulse::{
    Argument, CompileOptions, CompiledKernel, Definition, DefinitionLines, Error, EventKind,
    NumericType, Param, Schedule, Scheduled, Target, compile, kernel,
    simulation::CpuProgramOptions,
};

#[path = "../../../examples/rust/transmon/flux_cz_simulation.rs"]
mod flux_cz_simulation;
use flux_cz_simulation::{
    COMP, FluxCalibration, basis, cz_numbers, evolve, fixture, gate_metrics, number,
    ranked_pauli_errors, swapped,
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
    ramp: i64,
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
    #[kernel]
    fn shot(cz: &Definition<'_>, plateau: i64, ramp: i64) {
        let aux = qudit(AUX)?;
        let data = qudit(DATA)?;
        let amplitude = Param::<f64>::new(0, "amplitude");
        let transition = Param::<f64>::new(1, "transition");
        let park = Param::<f64>::new(2, "park");
        let phase_aux = Param::<f64>::new(3, "X2__D4.cz.phase_aux");
        let phase_data = Param::<f64>::new(4, "X2__D4.cz.phase_data");
        call(
            cz,
            &[aux, data],
            &[
                amplitude.expr(),
                transition.expr(),
                park.expr(),
                phase_aux.expr(),
                phase_data.expr(),
                plateau.into(),
                2.into(),
                ramp.into(),
                8.into(),
            ],
        )?;
    }
    let shot = shot(chip, &cz, plateau, ramp)?;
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
    // The fixture tabulates the calibrated frequency and anharmonicity.
    let reference = fixture()?;
    let amplitude = number(&reference["values"]["amplitude"]);
    let park = number(&reference["values"]["park"]);
    let calibration = FluxCalibration::from_fixture(&reference);
    let tunings = calibration.tunings();
    let physics = calibration.options(&tunings);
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
    let compiled = compile_shot(&authored, authored_coupling_lines, 51, 32)?;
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
        let ours = compile_shot(&authored, authored_coupling_lines, plateau, 32)?.lower(&values)?;
        let theirs = compile_shot(&shipped, shipped_coupling_lines, plateau, 32)?.lower(&values)?;
        assert_eq!(event_rows(&ours)?, event_rows(&theirs)?);
        let initial = basis(COMP[3]); // |11>
        let ours = evolve(&ours, physics, &initial)?;
        let theirs = evolve(&theirs, physics, &initial)?;
        assert!(
            ours.iter()
                .zip(theirs)
                .all(|(a, b)| { (a.real - b.real).hypot(a.imaginary - b.imaginary) < 1e-12 })
        );
        println!("plateau {plateau}: same schedule and density");
    }
    // [/docs:same_schedule]

    // [docs:measure]
    docs_snippets::region("measure"); // docs:hide
    let [phase, leakage, data_phase, aux_phase] = cz_numbers(&program, physics)?;
    let swap = swapped(&program, physics)?;
    assert!((phase - 180.0).abs() < 1.0 && leakage < 1e-3 && swap < 1e-4);
    println!(
        "conditional phase {phase:.1} degrees, leakage {leakage:.1e}, |01> to |10> {swap:.1e}"
    );
    println!(
        "phase gathered alone: data {data_phase:.1} degrees, auxiliary {aux_phase:.1} degrees"
    );
    // [/docs:measure]

    // [docs:corrections]
    docs_snippets::region("corrections"); // docs:hide
    let corrections = [-data_phase.to_radians(), -aux_phase.to_radians()];
    let mut corrected_values = values;
    corrected_values[3] = Argument::Float(corrections[1]);
    corrected_values[4] = Argument::Float(corrections[0]);
    let corrected = compiled.lower(&corrected_values)?;
    let metrics = gate_metrics(&corrected, physics, frequencies, corrections)?;
    assert!(metrics.error < 7e-3);
    println!(
        "CZ error {:.1e}, fidelity {:.4}, leakage {:.1e}",
        metrics.error,
        1.0 - metrics.error,
        metrics.leakage
    );
    let errors = ranked_pauli_errors(&metrics);
    let largest: Vec<_> = errors
        .iter()
        .take(4)
        .map(|(label, p)| format!("{label} {p:.1e}"))
        .collect();
    println!("largest Pauli errors: {}", largest.join(", "));
    // [/docs:corrections]

    // [docs:without_decay]
    docs_snippets::region("without_decay"); // docs:hide
    let no_decay = CpuProgramOptions {
        t1_ns: &[0.0; AUX as usize + 1],
        t2_ns: &[0.0; AUX as usize + 1],
        ..physics
    };
    let coherent = gate_metrics(&corrected, no_decay, frequencies, corrections)?;
    assert!(coherent.error < 1e-3);
    println!(
        "without decay: CZ error {:.1e}, fidelity {:.5}",
        coherent.error,
        1.0 - coherent.error
    );
    // [/docs:without_decay]

    // [docs:sweep_transition]
    docs_snippets::region("sweep_transition"); // docs:hide
    for fraction in [0.97, 0.99, 1.01] {
        let mut swept = values;
        swept[1] = Argument::Float(fraction * amplitude);
        let rebound = compiled.lower(&swept)?;
        assert_eq!(rows, event_rows(&rebound)?);
        let [phase, leakage, _, _] = cz_numbers(&rebound, physics)?;
        println!(
            "transition {fraction:.2} x amplitude: {phase:6.1} degrees, leakage {leakage:.1e}"
        );
    }
    // [/docs:sweep_transition]

    // [docs:sweep_park]
    docs_snippets::region("sweep_park"); // docs:hide
    let parks = reference["park_sweep"]
        .as_array()
        .expect("calibrated park sweep");
    for (offset_mhz, row) in [-3.0, -1.125, 1.0].into_iter().zip(parks) {
        let mut swept = values;
        swept[2] = Argument::Float(number(&row[0]));
        let rebound = compiled.lower(&swept)?;
        let [phase, leakage, _, _] = cz_numbers(&rebound, physics)?;
        println!(
            "1-2 transition {offset_mhz:+.3} MHz off: {phase:6.1} degrees, leakage {leakage:.1e}"
        );
    }
    // [/docs:sweep_park]

    // [docs:new_length]
    docs_snippets::region("new_length"); // docs:hide
    let mut rebound_values = values;
    rebound_values[1] = Argument::Float(0.98 * amplitude);
    let rebound = compiled.lower(&rebound_values)?;
    assert_eq!(rows, event_rows(&rebound)?);
    let longer = compile_shot(&authored, authored_coupling_lines, 53, 32)?.lower(&values)?;
    let longer_rows = event_rows(&longer)?;
    println!(
        "gate length: {} ns, then {} ns",
        length_ns(&rows, &authored),
        length_ns(&longer_rows, &authored)
    );
    // [/docs:new_length]

    // [docs:sudden]
    docs_snippets::region("sudden"); // docs:hide
    let sudden = compile_shot(&authored, authored_coupling_lines, 82, 1)?.lower(&values)?;
    assert_eq!(sudden.duration()?, program.duration()?);
    let sudden_swap = swapped(&sudden, physics)?;
    assert!(sudden_swap > 1e-3);
    println!("ramps of one cycle: |01> to |10> {sudden_swap:.1e}");
    // [/docs:sudden]
    Ok(())
}
