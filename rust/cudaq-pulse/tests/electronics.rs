// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::rc::Rc;

use cudaq_pulse::electronics::{
    Adc, Dac, DigitalLink, Discriminator, FineDelay, Input, Line, MeasurementPoint, Memory, Output,
    Rack, Reference, Sequencer, Stage, System, Tones, Wire,
};
use serde_json::Value;

fn rack() -> Rack {
    let reference = Rc::new(Reference {
        name: "reference".into(),
        ghz: 0.1,
    });
    let output = |name: &str, count| {
        Rc::new(Output {
            name: name.into(),
            sequencer: Rc::new(Sequencer {
                name: format!("{name}.sequencer"),
                clock_ghz: 0.5,
                reference: Some(reference.clone()),
                issue_cycles: 4,
            }),
            dacs: vec![Rc::new(Dac {
                name: format!("{name}.dacs[0]"),
                rate_ghz: 2.0,
                grid_samples: 1,
                min_samples: 0,
            })],
            memory: Rc::new(Memory {
                name: format!("{name}.memory"),
                samples: 128,
            }),
            tones: Rc::new(Tones {
                name: format!("{name}.tones"),
                count,
            }),
            fine_delay: Some(Rc::new(FineDelay {
                name: format!("{name}.fine_delay"),
                step_ns: 0.5,
                range_ns: 4.0,
            })),
        })
    };
    let drive = output("drive", 4);
    let probe = output("probe", 8);
    let read = Rc::new(Input {
        name: "read".into(),
        sequencer: probe.sequencer.clone(),
        adc: Rc::new(Adc {
            name: "read.adc".into(),
            rate_ghz: 2.0,
            pipeline_ns: 60.0,
        }),
        discriminator: Rc::new(Discriminator {
            name: "read.discriminator".into(),
            latency_ns: 140.0,
        }),
        tones: probe.tones.clone(),
    });
    let wire = Wire {
        source: read.clone().into(),
        target: drive.sequencer.clone().into(),
        via: Some(Rc::new(DigitalLink { latency_ns: 10.0 })),
        measured_ns: None,
    };
    Rack {
        sequencers: vec![drive.sequencer.clone(), probe.sequencer.clone()],
        lines: vec![
            Line::Drive {
                output: drive,
                element: 0,
                stages: vec![],
            },
            Line::Probe {
                output: probe,
                element: 0,
                stages: vec![Stage::cable(8.0, 0.0)],
            },
            Line::Return {
                input: read,
                element: 0,
                stages: vec![Stage::cable(16.0, 0.0)],
            },
        ],
        wires: vec![wire],
    }
}

fn matches_python(system: &System, expected: &Value) {
    assert_eq!(
        system.control_system().as_dict(),
        expected["control_system"]
    );
    assert_eq!(system.explain(), expected["explain"].as_str().unwrap());
    assert_eq!(system.graph(), expected["graph"].as_str().unwrap());
}

#[test]
fn fine_delays_and_measured_paths_match_python() {
    let fixture: Value = serde_json::from_str(include_str!(
        "../../../tests/parity/electronics_systems.json"
    ))
    .unwrap();
    let expected = &fixture["calibrated_paths"];
    let initial = rack().derive().unwrap();
    matches_python(&initial, &expected["initial"]);
    let measured = initial
        .with_measured([
            (MeasurementPoint::Probe(0), 10.2),
            (MeasurementPoint::Readout(0), 31.0),
            (MeasurementPoint::Wire(0), 245.0),
        ])
        .unwrap();
    matches_python(&measured, &expected["measured"]);
    assert_eq!(measured.round_trips_ns()[&0], 31.0);
    assert!(initial.measured().is_empty());
    assert_eq!(initial.round_trips_ns()[&0], 24.0);
}

#[test]
fn calibration_rejects_delays_below_the_derived_bounds() {
    let initial = rack().derive().unwrap();
    for (point, delay, lower_bound) in [
        (MeasurementPoint::Probe(0), 7.0, "below the 8 ns"),
        (MeasurementPoint::Readout(0), 23.0, "below the 24 ns"),
        (MeasurementPoint::Wire(0), 237.0, "below the 238 ns"),
    ] {
        let error = initial.with_measured([(point, delay)]).unwrap_err();
        assert!(error.to_string().contains(lower_bound), "{error}");
    }
}

#[test]
fn a_fractional_sample_clock_uses_whole_cycles_and_whole_samples() {
    let sequencer = Rc::new(Sequencer {
        name: "sequencer".into(),
        clock_ghz: 0.3075,
        reference: None,
        issue_cycles: 1,
    });
    let output = Rc::new(Output {
        name: "output".into(),
        sequencer: sequencer.clone(),
        dacs: vec![Rc::new(Dac {
            name: "dac".into(),
            rate_ghz: 0.738,
            grid_samples: 1,
            min_samples: 13,
        })],
        memory: Rc::new(Memory {
            name: "memory".into(),
            samples: 128,
        }),
        tones: Rc::new(Tones {
            name: "tones".into(),
            count: 4,
        }),
        fine_delay: None,
    });
    let system = Rack {
        sequencers: vec![sequencer],
        lines: vec![Line::Drive {
            output,
            element: 0,
            stages: vec![],
        }],
        wires: vec![],
    }
    .derive()
    .unwrap();
    let control = system.control_system().as_dict();
    assert!(control.get("reference_clock_ghz").is_none());
    assert_eq!(control["controllers"][0]["cycles_per_timestep"], 5);
    assert_eq!(control["controllers"][0]["min_pulse_cycles"], 10);
    assert!(system.explain().contains("13 samples of dac at 12/5 samples per cycle, rounded up to whole 5-cycle timesteps (24 samples)"));
}

#[test]
fn analog_ports_and_digital_wire_ends_keep_their_distinct_roles() {
    use cudaq_pulse::electronics::{Amplifier, Cable, LineEnd, PortPart, QuantumElement};

    let mut rack = rack();
    let element = QuantumElement::new(0).unwrap();
    let readout = element.readout();
    let probe = readout.probe().unwrap();
    assert_eq!(
        MeasurementPoint::try_from(&probe).unwrap(),
        MeasurementPoint::Probe(0)
    );
    assert_eq!(
        MeasurementPoint::try_from(&readout).unwrap(),
        MeasurementPoint::Readout(0)
    );
    assert!(element.drive().probe().is_err());
    let drive = rack.lines[0].output().unwrap().clone();
    let read = rack.lines[2].input().unwrap().clone();
    assert!(Line::connect(element.drive(), vec![], read.clone()).is_err());
    let bank = &drive.tones;
    assert_eq!(bank.tone(0).unwrap(), bank.tone(0).unwrap());
    let tone = bank.tone(1).unwrap();
    assert_eq!(tone.index(), Some(1));
    assert_eq!(tone.name(), "tone");
    let PortPart::Tones(owner) = tone.part() else {
        panic!("a port of a tone bank")
    };
    assert!(Rc::ptr_eq(bank, &owner));
    assert_eq!(readout.name(), "readout");
    assert!(matches!(readout.part(), PortPart::Element(found) if found == element));
    assert_ne!(
        bank.tone(0).unwrap(),
        Rc::new(Tones {
            name: "another".into(),
            count: 4
        })
        .tone(0)
        .unwrap()
    );
    assert!(bank.tone(4).is_err());
    let stages = vec![
        Cable {
            delay_ns: 0.1,
            loss_db: 3.0,
            band_hz: Some([0.0, 10e9]),
        }
        .into(),
        Stage::cable(0.2, 4.0),
        Amplifier {
            gain_db: 7.0,
            delay_ns: 0.3,
            band_hz: None,
        }
        .into(),
    ];
    let forward = Line::connect(drive.clone(), stages.clone(), element.drive()).unwrap();
    let reverse = Line::connect(
        drive.clone(),
        stages.into_iter().rev().collect(),
        element.drive(),
    )
    .unwrap();
    assert_eq!(forward.delay_ns(), 0.6);
    assert_eq!(forward.delay_ns(), reverse.delay_ns());
    assert_eq!(forward.gain_db(), 0.0);
    assert_eq!(forward.kind(), "drive");
    assert_eq!(forward.element(), 0);
    assert_eq!(forward.stages()[0].band_hz(), Some([0.0, 10e9]));
    assert!(matches!(forward.source(), LineEnd::Output(found) if Rc::ptr_eq(&found, &drive)));
    assert!(matches!(forward.target(), LineEnd::Element(port) if port == element.drive()));
    assert!(matches!(forward.hardware(), LineEnd::Output(found) if Rc::ptr_eq(&found, &drive)));
    rack.wires[0].source = read.discriminator.clone().into();
    rack.wires[0].target = drive.into();
    let system = rack.derive().unwrap();
    assert!(
        system
            .graph()
            .contains("read.discriminator -> drive via link 10 ns")
    );
    assert_eq!(
        system.control_system().as_dict()["controllers"][1]["peer_latency_cycles"]["0"],
        5
    );
}

#[cfg(feature = "macros")]
#[test]
fn named_components_derive_and_replace_shared_parts() {
    use cudaq_pulse::electronics::{Component, Part, Parts, replace};

    #[derive(Component)]
    struct RackParts {
        reference: Rc<Reference>,
        drive: Rc<Output>,
        probe: Rc<Output>,
        read: Rc<Input>,
    }

    #[derive(Component)]
    struct Cabinet {
        racks: [RackParts; 1],
    }

    let rack = rack();
    let model = RackParts {
        reference: rack.sequencers[0].reference.as_ref().unwrap().clone(),
        drive: rack.lines[0].output().unwrap().clone(),
        probe: rack.lines[1].output().unwrap().clone(),
        read: rack.lines[2].input().unwrap().clone(),
    };
    let parts = model.parts();
    let fixture: Value = serde_json::from_str(include_str!(
        "../../../tests/parity/electronics_systems.json"
    ))
    .unwrap();
    let wired = System::from_parts(
        parts.clone(),
        rack.lines,
        vec![Rc::new(rack.wires[0].clone())],
    )
    .unwrap();
    matches_python(&wired, &fixture["calibrated_paths"]["initial"]);
    assert_eq!(
        wired.name_of(&model.probe.tones.clone().into()).as_deref(),
        Some("probe.tones")
    );
    assert_eq!(wired.parts().iter().count(), 4);
    assert_eq!(wired.lines().len(), 3);

    let selected = parts.get("probe.tones").unwrap();
    let replacement = Rc::new(Tones {
        name: "new bank".into(),
        count: 12,
    });
    let modified = replace(&parts, &selected, replacement).unwrap();
    let read = Rc::<Input>::try_from(modified.get("read").unwrap()).unwrap();
    let probe = Rc::<Output>::try_from(modified.get("probe").unwrap()).unwrap();
    assert!(Rc::ptr_eq(&probe.tones, &read.tones));
    assert_eq!(probe.tones.count, 12);
    assert_eq!(model.probe.tones.count, 8);
    assert!(matches!(parts.get("probe.tones"), Some(Part::Tones(_))));
    assert!(replace(&parts, &selected, model.probe.clone()).is_err());

    let mut lab = Parts::default();
    lab.add_component("cabinet", &Cabinet { racks: [model] });
    assert_eq!(
        lab.name_of(&selected).as_deref(),
        Some("cabinet.racks[0].probe.tones")
    );
}

#[cfg(feature = "macros")]
#[test]
fn electronics_system_display_matches_python() {
    use cudaq_pulse::electronics::{Component, Parts, replace};

    #[derive(Clone, Component)]
    struct Instrument {
        drive: Rc<Output>,
        probe: Rc<Output>,
        read: Rc<Input>,
    }

    #[derive(Component)]
    struct Cabinet {
        instrument: Instrument,
    }

    #[derive(Component)]
    struct Stack {
        instruments: [Instrument; 1],
    }

    struct Empty;
    impl Component for Empty {
        fn parts(&self) -> Parts {
            Parts::default()
        }
    }

    let rack = rack();
    let reference = rack.sequencers[0].reference.as_ref().unwrap().clone();
    let cabinet = Cabinet {
        instrument: Instrument {
            drive: rack.lines[0].output().unwrap().clone(),
            probe: rack.lines[1].output().unwrap().clone(),
            read: rack.lines[2].input().unwrap().clone(),
        },
    };
    let mut direct = Parts::default();
    direct.insert("reference", reference.clone());
    direct.insert("drive", cabinet.instrument.drive.clone());
    direct.insert("probe", cabinet.instrument.probe.clone());
    direct.insert("read", cabinet.instrument.read.clone());
    let wiring = vec![Rc::new(rack.wires[0].clone())];
    let direct = System::from_parts(direct, rack.lines.clone(), wiring.clone()).unwrap();
    let stack = Stack {
        instruments: [cabinet.instrument.clone()],
    };
    let listed = System::from_parts(stack.parts(), rack.lines.clone(), wiring.clone()).unwrap();

    let mut parts = Parts::default();
    parts.add_component("lab's.cabinet", &cabinet);
    parts.insert("reference", reference.clone());
    parts.add_component("placeholder", &Empty);
    parts.insert("reference", reference);
    let nested = System::from_parts(parts.clone(), rack.lines, wiring).unwrap();
    let measured = nested
        .with_measured([(MeasurementPoint::Probe(0), 16.0)])
        .unwrap();

    let root = "lab's.cabinet.instrument";
    let bank = parts.get(&format!("{root}.probe.tones")).unwrap();
    let changed = replace(
        &parts,
        &bank,
        Rc::new(Tones {
            name: "modified".into(),
            count: 12,
        }),
    )
    .unwrap();
    let drive = Rc::<Output>::try_from(changed.get(&format!("{root}.drive")).unwrap()).unwrap();
    let probe = Rc::<Output>::try_from(changed.get(&format!("{root}.probe")).unwrap()).unwrap();
    let read = Rc::<Input>::try_from(changed.get(&format!("{root}.read")).unwrap()).unwrap();
    let replaced = System::from_parts(
        changed,
        vec![
            Line::Drive {
                output: drive.clone(),
                element: 0,
                stages: vec![],
            },
            Line::Probe {
                output: probe,
                element: 0,
                stages: vec![Stage::cable(8.0, 0.0)],
            },
            Line::Return {
                input: read.clone(),
                element: 0,
                stages: vec![Stage::cable(16.0, 0.0)],
            },
        ],
        vec![Rc::new(Wire::new(
            read,
            drive.sequencer.clone(),
            Some(Rc::new(DigitalLink { latency_ns: 10.0 })),
        ))],
    )
    .unwrap();

    let expected: Value = serde_json::from_str(include_str!(
        "../../../tests/parity/electronics_system_display.json"
    ))
    .unwrap();
    for (key, system) in [
        ("direct", direct),
        ("nested", nested),
        ("listed", listed),
        ("measured", measured),
        ("nested", replaced),
    ] {
        assert_eq!(system.to_string(), expected[key].as_str().unwrap(), "{key}");
    }
}

#[test]
fn replacing_a_component_endpoint_rewires_its_owned_sequencer() {
    use cudaq_pulse::electronics::{Parts, WireTarget, replace, replace_many};

    let rack = rack();
    let original = rack.lines[0].output().unwrap();
    let mut parts = Parts::default();
    parts.insert("drive", original.clone());
    parts.insert("read", rack.lines[2].input().unwrap().clone());
    parts.insert("wire", Rc::new(rack.wires[0].clone()));
    let selected = parts.get("drive").unwrap();
    let replacement = Rc::new(Output {
        sequencer: Rc::new(Sequencer {
            clock_ghz: 0.6,
            ..(*original.sequencer).clone()
        }),
        ..(**original).clone()
    });
    let changed = replace(&parts, &selected, replacement.clone()).unwrap();
    let drive = Rc::<Output>::try_from(changed.get("drive").unwrap()).unwrap();
    let wire = Rc::<Wire>::try_from(changed.get("wire").unwrap()).unwrap();
    let WireTarget::Sequencer(target) = &wire.target else {
        panic!("a wire to a sequencer")
    };
    assert_eq!(drive.sequencer.clock_ghz, 0.6);
    assert!(Rc::ptr_eq(&drive.sequencer, target));
    assert_eq!(original.sequencer.clock_ghz, 0.5);
    assert!(
        replace_many(
            &parts,
            [
                (selected.clone(), replacement.clone().into()),
                (selected, replacement.into()),
            ]
        )
        .is_err()
    );
}

#[test]
fn component_swaps_preserve_aliases_and_refuse_dangling_parts_like_python() {
    use cudaq_pulse::electronics::{Part, Parts, replace, replace_many};

    let rack = rack();
    let baseline = rack.lines[0].output().unwrap();
    let i = baseline.dacs[0].clone();
    let q = Rc::new((*i).clone());
    let first = Rc::new(Output {
        dacs: vec![i, q.clone()],
        ..(**baseline).clone()
    });
    let second = Rc::new(Output {
        dacs: vec![q],
        ..(*first).clone()
    });
    let mut parts = Parts::default();
    parts.insert("first", first.clone());
    parts.insert("second", second.clone());
    let first_part: Part = first.clone().into();
    let second_part: Part = second.clone().into();
    let without_delay = |output: &Output| {
        Rc::new(Output {
            fine_delay: None,
            ..output.clone()
        })
    };
    let new_first = without_delay(&first);
    let dropped = replace(&parts, &first_part, new_first.clone()).unwrap_err();
    assert_eq!(
        dropped.to_string(),
        "replace: second.fine_delay uses first.fine_delay, which the swap of first takes away: the new part has no FineDelay at fine_delay; swap that use too, or keep the part it uses"
    );

    let changed = replace_many(
        &parts,
        [
            (first_part.clone(), new_first.clone().into()),
            (second_part, without_delay(&second).into()),
        ],
    )
    .unwrap();
    let output = |parts: &Parts, name| Rc::<Output>::try_from(parts.get(name).unwrap()).unwrap();
    assert!(output(&changed, "first").fine_delay.is_none());
    assert!(output(&changed, "second").fine_delay.is_none());
    assert!(Rc::ptr_eq(
        first.fine_delay.as_ref().unwrap(),
        second.fine_delay.as_ref().unwrap()
    ));

    let dac = Rc::new(Dac {
        rate_ghz: 4.0,
        ..(*first.dacs[0]).clone()
    });
    let replacement = Rc::new(Output {
        dacs: vec![dac.clone(), dac],
        ..(*first).clone()
    });
    let changed = replace(&parts, &first_part, replacement).unwrap();
    let changed_first = output(&changed, "first");
    let changed_second = output(&changed, "second");
    assert!(Rc::ptr_eq(&changed_first.dacs[0], &changed_first.dacs[1]));
    assert!(Rc::ptr_eq(&changed_first.dacs[1], &changed_second.dacs[0]));
    assert_eq!(changed_second.dacs[0].rate_ghz, 4.0);

    let nested = parts.get("first.fine_delay").unwrap();
    let replacement = Rc::new(FineDelay {
        step_ns: 0.25,
        ..(**first.fine_delay.as_ref().unwrap()).clone()
    });
    let outer = (first_part, new_first.into());
    let inner = (nested, replacement.into());
    for edits in [[outer.clone(), inner.clone()], [inner, outer]] {
        let overlap = replace_many(&parts, edits).unwrap_err();
        assert_eq!(
            overlap.to_string(),
            "the selector picked first and first.fine_delay, a part inside it; replace the one, or the other inside the part given for the one"
        );
    }
}

#[test]
fn a_measured_wire_is_checked_even_when_its_input_reads_no_line() {
    use cudaq_pulse::electronics::Parts;

    let rack = rack();
    let drive = rack.lines[0].output().unwrap().clone();
    let reader = rack.lines[2].input().unwrap().clone();
    let mut parts = Parts::default();
    parts.insert("drive", drive);
    parts.insert("read", reader);
    let mut wire = rack.wires[0].clone();
    wire.measured_ns = Some(212.0);
    let system =
        System::from_parts(parts, vec![rack.lines[0].clone()], vec![Rc::new(wire)]).unwrap();
    assert_eq!(system.wires().len(), 1);
    assert_eq!(
        system.control_system().as_dict()["controllers"]
            .as_array()
            .unwrap()
            .len(),
        1
    );
    assert!(system.explain().contains("measured 212 ns, 2 ns above the 210 ns derived (ADC 60 + discriminator 140 + link 10); its source reads no line, not lowered"));
    let rejected = system
        .with_measured([(MeasurementPoint::Wire(0), 209.0)])
        .unwrap_err();
    assert!(
        rejected
            .to_string()
            .contains("below the 210 ns its parts take")
    );
}
