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
    use cudaq_pulse::electronics::{Amplifier, Cable, QuantumElement};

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
