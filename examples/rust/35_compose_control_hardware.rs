// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Compose three instruments and compile active reset across the derived links.

use std::{fmt::Write, rc::Rc};

use cudaq_pulse::{
    CompileOptions, Kernel, NS, Target, compile,
    electronics::{Dac, Line, Memory, Output, Rack, Reference, Sequencer, Stage, Tones, Wire},
};
use cudaq_pulse_examples::{
    ExampleResult,
    electronics::{awg_core, check_system, check_target, readout_unit, scheduled_events},
};

fn build_rack() -> Rack {
    let lab_clock = Rc::new(Reference {
        name: "lab_clock".into(),
        ghz: 0.1,
    });
    let awg = [0, 1, 2, 3].map(|index| Rc::new(awg_core(index, &lab_clock, 0.3, 2.4, 16)));
    assert!(!Rc::ptr_eq(&awg[0].tones, &awg[1].tones));
    let larger = Output {
        tones: Rc::new(Tones {
            count: 16,
            name: awg[3].tones.name.clone(),
        }),
        ..(*awg[3]).clone()
    };
    assert_eq!(larger.tones.count, 16);
    assert_eq!(awg[3].tones.count, 4);
    let (probe, read) = readout_unit(&lab_clock);
    assert!(Rc::ptr_eq(&probe.tones, &read.tones));
    let tile = Rc::new(Sequencer {
        name: "tile.sequencer".into(),
        clock_ghz: 0.6,
        reference: Some(lab_clock),
        issue_cycles: 1,
    });
    let bank = Rc::new(Tones {
        name: "tile.tones".into(),
        count: 4,
    });
    let memory = Rc::new(Memory {
        name: "tile.memory".into(),
        samples: 1 << 20,
    });
    let outputs = ["tile.a", "tile.b"].map(|name| {
        Rc::new(Output {
            name: name.into(),
            sequencer: tile.clone(),
            dacs: vec![Rc::new(Dac {
                name: format!("{name}.dacs[0]"),
                rate_ghz: 2.4,
                grid_samples: 8,
                min_samples: 16,
            })],
            tones: bank.clone(),
            memory: memory.clone(),
            fine_delay: None,
        })
    });
    assert!(Rc::ptr_eq(&outputs[0].tones, &outputs[1].tones));
    assert!(Rc::ptr_eq(&outputs[0].memory, &outputs[1].memory));
    let mut lines = vec![
        Line::Drive {
            element: 0,
            output: awg[0].clone(),
            stages: vec![
                Stage::Attenuator(20.0),
                Stage::Cable {
                    delay_ns: 20.0,
                    loss_db: 3.0,
                },
            ],
        },
        Line::Drive {
            element: 1,
            output: outputs[0].clone(),
            stages: vec![Stage::Cable {
                delay_ns: 10.0,
                loss_db: 1.0,
            }],
        },
        Line::Drive {
            element: 2,
            output: outputs[1].clone(),
            stages: vec![Stage::Cable {
                delay_ns: 10.0,
                loss_db: 1.0,
            }],
        },
    ];
    for element in 0..3 {
        lines.push(Line::Probe {
            element,
            output: probe.clone(),
            stages: vec![Stage::Cable {
                delay_ns: 12.0,
                loss_db: 0.0,
            }],
        });
    }
    for element in 0..3 {
        lines.push(Line::Return {
            element,
            input: read.clone(),
            stages: vec![
                Stage::Cable {
                    delay_ns: 16.0,
                    loss_db: 0.0,
                },
                Stage::Amplifier(40.0),
            ],
        });
    }
    Rack {
        sequencers: awg
            .iter()
            .map(|o| o.sequencer.clone())
            .chain([probe.sequencer.clone(), tile.clone()])
            .collect(),
        lines,
        wires: vec![
            Wire {
                source: read.clone(),
                from_discriminator: false,
                target: awg[0].sequencer.clone(),
                link_ns: 100.0,
                measured_ns: Some(330.0),
            },
            Wire {
                source: read,
                from_discriminator: true,
                target: tile,
                link_ns: 30.0,
                measured_ns: None,
            },
        ],
    }
}

fn main() -> ExampleResult {
    let rack = build_rack();
    let derived = rack.derive()?;
    let reference = serde_json::from_str::<serde_json::Value>(include_str!(
        "../../tests/parity/electronics_systems.json"
    ))?;
    check_system(&derived, &reference["example35"]);
    let mut output = format!("{}\n\n{}\n\n", derived.graph(), derived.explain());
    let target = Target::from_json(include_str!("targets/composed_hardware_example35.json"))?;
    check_target(&derived, &target)?;
    assert_eq!(
        derived
            .round_trips_ns()
            .values()
            .copied()
            .collect::<Vec<_>>(),
        [28.0; 3]
    );

    let kernel = Kernel::new("active_reset", &target, |builder| {
        let qudit = builder.qudit(0)?;
        let mut drive = builder.drive_line(&qudit)?;
        let mut readout = builder.readout_line(&qudit)?;
        let flip = builder.gaussian(NS.checked_scale(40.0)?, 0.5, 10.0)?;
        builder.drive(&mut drive, flip)?;
        builder.sync(&mut [(&mut drive).into(), (&mut readout).into()])?;
        let probe = builder.square(NS.checked_scale(400.0)?, 0.05)?;
        let measured = builder.readout(&mut readout, probe)?;
        builder.if_(measured, |builder, excited| {
            if excited {
                builder.drive(&mut drive, flip)?;
            }
            Ok(())
        })
    })?;
    let scheduled = compile(&kernel, &CompileOptions::default())?.lower(&[])?;
    let events = scheduled_events(&scheduled)?;
    let clock = target.clock_ghz();
    for event in &events {
        writeln!(
            output,
            "{:8} qudit {}  {:7.2} -> {:7.2} ns",
            event.kind,
            event.qudit,
            event.start as f64 / clock,
            event.end as f64 / clock,
        )?;
    }
    let [first, probe, conditional] = events.as_slice() else {
        return Err("expected a drive, readout, and conditional drive".into());
    };
    assert_eq!(probe.start, first.end + 24);
    assert_eq!(conditional.start, 20 * ((probe.end + 990 + 19) / 20));
    writeln!(
        output,
        "the conditional drive leaves the core {:.2} ns after the probe ends",
        (conditional.start - probe.end) as f64 / clock
    )?;
    let (_, expected) = include_str!("../../tests/parity/hardware_composition_example.txt")
        .split_once("\n\n")
        .ok_or("missing Python oracle header")?;
    assert_eq!(output, expected);
    print!("{output}");
    Ok(())
}
