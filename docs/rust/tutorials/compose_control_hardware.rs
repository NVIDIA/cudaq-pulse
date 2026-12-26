// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::rc::Rc;

use cudaq_pulse::{
    CompileOptions, Gate, Kernel, NS, Target, compile,
    electronics::{Line, Rack, Reference, Stage, System, Wire},
};
use cudaq_pulse_examples::{
    ExampleResult,
    electronics::{
        TimedEvent, awg_core, check_system, check_target, readout_unit, scheduled_events,
    },
};
use serde::Deserialize;
use serde_json::Value;

#[derive(Deserialize)]
struct ReferenceTargets {
    transmons: Targets,
    #[serde(rename = "cat-qubits")]
    cat_qubits: Targets,
}

#[derive(Deserialize)]
struct Targets {
    early: Value,
    late: Value,
    quarter_rate: Option<f64>,
}

fn rack(ancilla: i64, data: i64, check_identity: bool) -> Rack {
    // [docs:instruments]
    if check_identity {
        docs_snippets::region("instruments"); // docs:hide
    }
    let lab_clock = Rc::new(Reference {
        name: "lab_clock".into(),
        ghz: 0.1,
    });
    let [first, second] = [0, 1].map(|index| Rc::new(awg_core(index, &lab_clock, 0.5, 2.0, 8)));
    let (probe, read) = readout_unit(&lab_clock);

    if check_identity {
        println!("{}", Rc::ptr_eq(&first.tones, &second.tones));
        println!("{}", Rc::ptr_eq(&probe.tones, &read.tones));
        println!(
            "{}",
            Rc::ptr_eq(second.sequencer.reference.as_ref().unwrap(), &lab_clock)
        );
    }
    // [/docs:instruments]

    // [docs:wire_rack]
    let drive_stages = || {
        vec![
            Stage::Attenuator(20.0),
            Stage::Cable {
                delay_ns: 20.0,
                loss_db: 3.0,
            },
        ]
    };
    Rack {
        sequencers: vec![
            first.sequencer.clone(),
            second.sequencer.clone(),
            probe.sequencer.clone(),
        ],
        wires: vec![
            Wire {
                source: read.clone(),
                from_discriminator: false,
                target: first.sequencer.clone(),
                link_ns: 100.0,
                measured_ns: Some(330.0),
            },
            Wire {
                source: read.clone(),
                from_discriminator: false,
                target: second.sequencer.clone(),
                link_ns: 100.0,
                measured_ns: None,
            },
        ],
        lines: vec![
            Line::Drive {
                output: first,
                element: ancilla,
                stages: drive_stages(),
            },
            Line::Drive {
                output: second,
                element: data,
                stages: drive_stages(),
            },
            Line::Probe {
                output: probe,
                element: ancilla,
                stages: vec![Stage::Cable {
                    delay_ns: 12.0,
                    loss_db: 0.0,
                }],
            },
            Line::Return {
                input: read,
                element: ancilla,
                stages: vec![
                    Stage::Cable {
                        delay_ns: 16.0,
                        loss_db: 0.0,
                    },
                    Stage::Amplifier(40.0),
                ],
            },
        ],
    }
    // [/docs:wire_rack]
}

fn explain(derived: &System) {
    for line in derived.explain().lines().map(str::trim_start) {
        if ["timestep", "shortest", "round trip", "feedback", "wire"]
            .iter()
            .any(|key| line.starts_with(key))
        {
            println!("{line}");
        }
    }
}

fn target(derived: &System, reference: &Value) -> ExampleResult<Target> {
    let target = Target::from_json(reference.to_string())?;
    check_target(derived, &target)?;
    Ok(target)
}

// [docs:transmon_kernel]
fn transmon_feedback(chip: &Target) -> ExampleResult<Vec<TimedEvent>> {
    let kernel = Kernel::new("reset_round", chip, |builder| {
        let ancilla = builder.qudit(14)?;
        let mut drive = builder.drive_line(&ancilla)?;
        let mut readout = builder.readout_line(&ancilla)?;
        let flip = drive.calibration(builder, Gate::X, [0, 1])?;
        builder.drive_calibrated(&mut drive, flip)?;
        builder.sync(&mut [(&mut drive).into(), (&mut readout).into()])?;
        let probe = readout.calibration(builder, [0, 1])?;
        let bit = builder.readout_calibrated(&mut readout, probe)?;
        builder.if_(bit, |builder, excited| {
            if excited {
                builder.drive_calibrated(&mut drive, flip)?;
            }
            Ok(())
        })
    })?;
    let program = compile(&kernel, &CompileOptions::default())?.lower(&[])?;
    scheduled_events(&program)
}
// [/docs:transmon_kernel]

// [docs:cat_kernel]
fn cat_feedback(chip: &Target, quarter_rate: f64) -> ExampleResult<Vec<TimedEvent>> {
    let kernel = Kernel::new("reset_round", chip, |builder| {
        let storage = builder.qudit(0)?;
        let ancilla = builder.qudit(4)?;
        let mut storage_drive = builder.drive_line(&storage)?;
        let mut ancilla_drive = builder.drive_line(&ancilla)?;
        let mut ancilla_readout = builder.readout_line(&ancilla)?;
        let quarter_turn = builder.square(NS.checked_scale(20.0)?, quarter_rate)?;
        let storage_pulse = builder.square(NS.checked_scale(40.0)?, 0.6)?;
        builder.drive(&mut storage_drive, storage_pulse)?;
        builder.sync(&mut [(&mut storage_drive).into(), (&mut ancilla_drive).into()])?;
        builder.drive(&mut ancilla_drive, quarter_turn)?;
        builder.wait(&mut ancilla_drive, NS.checked_scale(480.0)?)?;
        builder.drive(&mut ancilla_drive, quarter_turn)?;
        builder.sync(&mut [(&mut ancilla_drive).into(), (&mut ancilla_readout).into()])?;
        let probe = builder.square(NS.checked_scale(200.0)?, 0.05)?;
        let measured = builder.readout(&mut ancilla_readout, probe)?;
        let flip = builder.square(NS.checked_scale(40.0)?, quarter_rate)?;
        builder.if_(measured, |builder, excited| {
            if excited {
                builder.drive(&mut ancilla_drive, flip)?;
            }
            Ok(())
        })
    })?;
    let program = compile(&kernel, &CompileOptions::default())?.lower(&[])?;
    scheduled_events(&program)
}
// [/docs:cat_kernel]

fn print_schedule(events: &[TimedEvent], chip: &Target) {
    let clock = chip.clock_ghz();
    println!("{clock}");
    for event in events {
        println!(
            "{:8} qudit {:2}  {:6.1} -> {:6.1} ns",
            event.kind,
            event.qudit,
            event.start as f64 / clock,
            event.end as f64 / clock,
        );
    }
}

fn gap(events: &[TimedEvent], chip: &Target) -> ExampleResult<f64> {
    let [.., probe, feedback] = events else {
        return Err("expected readout and feedback".into());
    };
    assert_eq!(probe.kind, "readout");
    assert_eq!(feedback.kind, "drive");
    Ok((feedback.start - probe.end) as f64 / chip.clock_ghz())
}

fn main() -> ExampleResult {
    let systems: Value = serde_json::from_str(include_str!(
        "../../../tests/parity/electronics_systems.json"
    ))?;
    let python: ReferenceTargets =
        serde_json::from_str(include_str!("../targets/compose_control_hardware.json"))?;
    let transmons = rack(14, 4, true);
    let cats = rack(4, 0, false);

    // [docs:transmon_wiring]
    docs_snippets::region("transmon_wiring"); // docs:hide
    let transmon_wiring = transmons.derive()?;
    check_system(&transmon_wiring, &systems["transmons"]["early"]); // docs:hide
    println!("{}", transmon_wiring.graph());
    // [/docs:transmon_wiring]
    // [docs:cat_wiring]
    docs_snippets::region("cat_wiring"); // docs:hide
    let cat_wiring = cats.derive()?;
    check_system(&cat_wiring, &systems["cat-qubits"]["early"]); // docs:hide
    println!("{}", cat_wiring.graph());
    // [/docs:cat_wiring]

    // [docs:transmon_explanation]
    docs_snippets::region("transmon_explanation"); // docs:hide
    explain(&transmon_wiring);
    // [/docs:transmon_explanation]
    // [docs:cat_explanation]
    docs_snippets::region("cat_explanation"); // docs:hide
    explain(&cat_wiring);
    // [/docs:cat_explanation]

    // [docs:transmon_schedule]
    docs_snippets::region("transmon_schedule"); // docs:hide
    let transmon_chip = target(&transmon_wiring, &python.transmons.early)?;
    let transmon_events = transmon_feedback(&transmon_chip)?;
    print_schedule(&transmon_events, &transmon_chip);
    // [/docs:transmon_schedule]
    // [docs:cat_schedule]
    docs_snippets::region("cat_schedule"); // docs:hide
    let cat_chip = target(&cat_wiring, &python.cat_qubits.early)?;
    let quarter_rate = python
        .cat_qubits
        .quarter_rate
        .ok_or("missing ancilla drive amplitude")?;
    let cat_events = cat_feedback(&cat_chip, quarter_rate)?;
    print_schedule(&cat_events, &cat_chip);
    // [/docs:cat_schedule]

    // [docs:latency_drift]
    docs_snippets::region("latency_drift"); // docs:hide
    let mut later = transmons.clone();
    later.wires[0].measured_ns = Some(410.0);
    let later_wiring = later.derive()?;
    check_system(&later_wiring, &systems["transmons"]["late"]); // docs:hide
    let later_chip = target(&later_wiring, &python.transmons.late)?;
    let later_events = transmon_feedback(&later_chip)?;
    for (measured, chip, events) in [
        (330, &transmon_chip, &transmon_events),
        (410, &later_chip, &later_events),
    ] {
        println!(
            "link measured at {measured} ns: the drive leaves {} ns after the probe ends",
            gap(events, chip)?
        );
    }
    // [/docs:latency_drift]
    let mut later_cats = cats;
    later_cats.wires[0].measured_ns = Some(410.0);
    let later_wiring = later_cats.derive()?;
    check_system(&later_wiring, &systems["cat-qubits"]["late"]); // docs:hide
    let later_cats = target(&later_wiring, &python.cat_qubits.late)?;
    assert_eq!(gap(&cat_events, &cat_chip)?, 332.0);
    assert_eq!(
        gap(&cat_feedback(&later_cats, quarter_rate)?, &later_cats)?,
        412.0
    );

    // [docs:bad_measurement]
    docs_snippets::region("bad_measurement"); // docs:hide
    let mut too_short = transmons;
    too_short.wires[1].measured_ns = Some(300.0);
    let error = match too_short.derive() {
        Err(error) => error,
        Ok(_) => return Err("the measured latency is shorter than the parts allow".into()),
    };
    println!("{error}");
    // [/docs:bad_measurement]

    // [docs:short_pulse]
    docs_snippets::region("short_pulse"); // docs:hide
    let core = &transmon_wiring.control_system().as_dict()["controllers"][0];
    let clock = core["clock_ghz"].as_f64().ok_or("missing core clock")?;
    let min_cycles = core["min_pulse_cycles"]
        .as_i64()
        .ok_or("missing core minimum")?;
    let requested = NS.checked_scale(12.0)?.to_cycles(clock)?;
    assert!(requested < min_cycles);
    println!("['min_pulse_cycles']");
    // [/docs:short_pulse]
    Ok(())
}
