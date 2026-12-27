// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Instrument presets and verification helpers for the hardware composition examples.

use std::rc::Rc;

use cudaq_pulse::{
    Target,
    electronics::{
        Adc, Dac, Discriminator, Input, Memory, Output, Reference, Sequencer, System, Tones,
    },
};
use serde_json::Value;

use crate::ExampleResult;

// [docs:awg_core]
/// Construct each AWG core separately to give it its own tone bank and memory.
pub fn awg_core(
    index: usize,
    reference: &Rc<Reference>,
    clock_ghz: f64,
    rate_ghz: f64,
    grid_samples: u64,
) -> Output {
    let core = format!("awg.cores[{index}]");
    Output {
        name: format!("{core}.out"),
        sequencer: Rc::new(Sequencer {
            name: format!("{core}.sequencer"),
            clock_ghz,
            reference: Some(reference.clone()),
            issue_cycles: 1,
        }),
        dacs: ["i", "q"]
            .map(|channel| {
                Rc::new(Dac {
                    name: format!("{core}.{channel}"),
                    rate_ghz,
                    grid_samples,
                    min_samples: 32,
                })
            })
            .to_vec(),
        tones: Rc::new(Tones {
            name: format!("{core}.tones"),
            count: 4,
        }),
        fine_delay: None,
        memory: Rc::new(Memory {
            name: format!("{core}.memory"),
            samples: 64_000_000,
        }),
    }
}

// [/docs:awg_core]

// [docs:readout_unit]
/// The probe and demodulator share a sequencer and a tone bank.
pub fn readout_unit(reference: &Rc<Reference>) -> (Rc<Output>, Rc<Input>) {
    let seq = Rc::new(Sequencer {
        name: "qa.sequencer".into(),
        clock_ghz: 0.5,
        reference: Some(reference.clone()),
        issue_cycles: 4,
    });
    let tones = Rc::new(Tones {
        name: "qa.tones".into(),
        count: 8,
    });
    let probe = Rc::new(Output {
        name: "qa.probe".into(),
        sequencer: seq.clone(),
        dacs: vec![Rc::new(Dac {
            name: "qa.probe.dacs[0]".into(),
            rate_ghz: 2.0,
            grid_samples: 1,
            min_samples: 0,
        })],
        tones: tones.clone(),
        fine_delay: None,
        memory: Rc::new(Memory {
            name: "qa.probe.memory".into(),
            samples: 1 << 20,
        }),
    });
    let input = Rc::new(Input {
        name: "qa.read".into(),
        sequencer: seq,
        adc: Rc::new(Adc {
            name: "qa.read.adc".into(),
            rate_ghz: 2.0,
            pipeline_ns: 60.0,
        }),
        discriminator: Rc::new(Discriminator {
            name: "qa.discriminator".into(),
            latency_ns: 140.0,
        }),
        tones,
    });
    (probe, input)
}

// [/docs:readout_unit]

pub fn check_system(system: &System, reference: &Value) {
    assert_eq!(
        system.control_system().as_dict(),
        reference["control_system"]
    );
    assert_eq!(system.explain(), reference["explain"].as_str().unwrap());
    assert_eq!(system.graph(), reference["graph"].as_str().unwrap());
}

/// Compare the derived source settings with the control metadata in a calibrated target.
pub fn check_target(system: &System, target: &Target) -> ExampleResult {
    let description = system.control_system().as_dict();
    let target: Value = serde_json::from_str(&target.canonical_json())?;
    let control = &target["control_system"];
    assert_eq!(
        control["reference_clock_ghz"],
        description["reference_clock_ghz"]
    );
    let expected = control["controllers"]
        .as_array()
        .ok_or("target has no controller table")?;
    let actual = description["controllers"]
        .as_array()
        .ok_or("rack has no controller table")?;
    assert_eq!(actual.len(), expected.len());
    for (got, expected) in actual.iter().zip(expected) {
        let mut source = got.clone();
        for line in source["readout_lines"]
            .as_array_mut()
            .expect("derived readout lines")
        {
            if let Some(object) = line.as_object_mut() {
                object.remove("return_delay_ns");
                if object.len() == 1 && object.contains_key("qudit") {
                    *line = object["qudit"].clone();
                }
            }
        }
        for name in [
            "model",
            "clock_ghz",
            "sample_rate_ghz",
            "cycles_per_timestep",
            "min_pulse_cycles",
            "waveform_memory_samples",
            "waveform_memory",
            "max_frequencies_per_line",
            "drive_lines",
            "readout_lines",
            "feedback_latency_cycles",
            "peer_latency_cycles",
        ] {
            let Some(value) = source.get(name) else {
                continue;
            };
            assert_eq!(
                &expected["limits"][name], value,
                "{} setting {name}",
                got["model"]
            );
        }
    }
    Ok(())
}

pub struct TimedEvent {
    pub kind: String,
    pub qudit: i64,
    pub start: i64,
    pub end: i64,
}

/// Report pulse and wait times in the public schedule's program cycles.
pub fn scheduled_events(program: &cudaq_pulse::Scheduled) -> ExampleResult<Vec<TimedEvent>> {
    use cudaq_pulse::EventKind;
    let events = program.events(-1)?;
    let mut rows = Vec::new();
    for event in events.root_events() {
        let (
            EventKind::Timed {
                kind,
                qudit: Some(qudit),
                duration_cycles: Some(duration),
                ..
            },
            Some(start),
        ) = (&event.kind, event.start_cycles)
        else {
            continue;
        };
        if matches!(kind.as_str(), "drive" | "readout" | "wait") {
            rows.push(TimedEvent {
                kind: kind.clone(),
                qudit: *qudit,
                start,
                end: start + duration,
            });
        }
    }
    rows.sort_by_key(|row| row.start);
    Ok(rows)
}
