// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cudaq_pulse::{CompileOptions, EventKind, Gate, GateCalibration, Kernel, compile};
use cudaq_pulse_examples::{
    ExampleResult,
    control_systems_compared::{Fixture, Physics, simulate_z4},
    transmon_target,
};

fn main() -> ExampleResult {
    // [docs:address]
    docs_snippets::region("address"); // docs:hide
    use cudaq_pulse_examples::surface17::{physical_system, qudit_by_label};

    let system = physical_system()?;
    let z4 = qudit_by_label(&system, "Z4")?;
    println!("{}", z4.index);
    println!("{}", z4.label);
    println!("{:.3} GHz", z4.frequency.compiler_hz() / 1e9);
    // [/docs:address]

    // [docs:calibrations]
    docs_snippets::region("calibrations"); // docs:hide
    use cudaq_pulse_examples::surface17::x1_d2_cz;

    let target = transmon_target()?;
    let Some(GateCalibration::Drag(flip)) = target.gate_calibration(z4.index, Gate::X, [0, 1])
    else {
        return Err("missing Z4 DRAG calibration".into());
    };
    println!("DragPulse {:.1} ns", flip.duration_ns);

    let cz = x1_d2_cz(&system)?;
    let cz_ns = cz.fields()["duration_ns"]
        .as_f64()
        .ok_or("missing CZ duration")?;
    println!("FluxCZ {cz_ns:.1} ns");
    // [/docs:calibrations]

    // [docs:flip_and_measure]
    docs_snippets::region("flip_and_measure"); // docs:hide
    let flip_and_measure = Kernel::new("flip_and_measure", &target, |builder| {
        let qudit = builder.qudit(z4.index)?;
        let mut drive = builder.drive_line(&qudit)?;
        let mut readout = builder.readout_line(&qudit)?;
        let flip = drive.calibration(builder, Gate::X, [0, 1])?;
        let measurement = readout.calibration(builder, [0, 1])?;
        builder.drive_calibrated(&mut drive, flip)?;
        builder.sync(&mut [(&mut drive).into(), (&mut readout).into()])?;
        builder.readout_calibrated(&mut readout, measurement)?;
        Ok(())
    })?;

    let scheduled = compile(&flip_and_measure, &CompileOptions::default())?.lower(&[])?;
    for event in scheduled.events(1_000)?.root_events() {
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
    let fixture = Fixture::load()?;
    let physics = Physics::new(&fixture);
    let result = simulate_z4(&scheduled, &fixture, &physics)?;
    let p1 = result
        .level_population(z4.index, 1)
        .ok_or("missing Z4 population")?;
    println!("P(1) = {p1:.3}");
    // [/docs:flip_and_measure]

    // [docs:cycle]
    docs_snippets::region("cycle"); // docs:hide
    use cudaq_pulse_examples::surface17::{print_cz_steps, surface_code_cycle};

    print_cz_steps(&system, &fixture);
    let cycle = surface_code_cycle(&target, &fixture)?;
    let event_count = cycle.events(-1)?.root_events().len();
    println!("Scheduled {event_count} pulse events");
    let duration_ns = cycle.duration_cycles()? as f64 / target.clock_ghz();
    println!("{:.3} us", duration_ns / 1e3);
    // [/docs:cycle]
    assert_eq!(cycle.duration_cycles()?, 2_048);

    // [docs:source]
    docs_snippets::region("source"); // docs:hide
    let document = system.as_dict();
    let attribution = document["attribution"]
        .as_str()
        .ok_or("missing attribution")?;
    println!("{attribution}");
    let calibration: serde_json::Value = serde_json::from_str(include_str!(
        "../../../../core/frontend/cudaq_pulse/quantum_systems/calibrations/transmon_surface17.json"
    ))?;
    let source = &calibration["_schema"];
    let name = source["quantum_system"]
        .as_str()
        .ok_or("missing system name")?;
    let run = source["default_measurement_run"]
        .as_str()
        .ok_or("missing calibration run")?;
    println!("{name} {run}");
    // [/docs:source]
    Ok(())
}
