// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::rc::Rc;

use cudaq_pulse::{
    CompileOptions, Kernel, Target, compile,
    electronics::{
        Component, Dac, DigitalLink, Discriminator, FineDelay, Input, Line, MeasurementPoint,
        Memory, Output, Parts, QuantumElement, Reference, Sequencer, Stage, System, Tones, Wire,
        replace,
    },
};
use cudaq_pulse_examples::{
    ExampleResult,
    electronics::{awg_core, check_system, check_target, readout_unit, scheduled_events},
};
use serde_json::Value;

// [docs:components]
#[derive(Component)]
struct AwgCore {
    sequencer: Rc<Sequencer>,
    tones: Rc<Tones>,
    memory: Rc<Memory>,
    i: Rc<Dac>,
    q: Rc<Dac>,
    out: Rc<Output>,
}

#[derive(Component)]
struct FourCoreAwg {
    cores: [AwgCore; 4],
}

#[derive(Component)]
struct ReadoutUnit {
    sequencer: Rc<Sequencer>,
    tones: Rc<Tones>,
    probe: Rc<Output>,
    discriminator: Rc<Discriminator>,
    read: Rc<Input>,
}
// [/docs:components]

fn main() -> ExampleResult {
    let fixture: Value = serde_json::from_str(include_str!(
        "../../../tests/parity/electronics_systems.json"
    ))?;
    let expected = &fixture["hardware_guide"];
    docs_snippets::region("components");

    // [docs:identity]
    docs_snippets::region("identity"); // docs:hide
    let lab_clock = Rc::new(Reference {
        name: "lab_clock".into(),
        ghz: 0.1,
    });
    let awg = FourCoreAwg {
        cores: std::array::from_fn(|index| {
            let out = Rc::new(awg_core(index, &lab_clock, 0.3, 2.4, 16));
            AwgCore {
                sequencer: out.sequencer.clone(),
                tones: out.tones.clone(),
                memory: out.memory.clone(),
                i: out.dacs[0].clone(),
                q: out.dacs[1].clone(),
                out,
            }
        }),
    };
    assert!(!Rc::ptr_eq(&awg.cores[0].tones, &awg.cores[1].tones));
    assert!(Rc::ptr_eq(&awg.cores[0].out.tones, &awg.cores[0].tones));
    assert!(Rc::ptr_eq(
        awg.cores[0].sequencer.reference.as_ref().unwrap(),
        &lab_clock
    ));
    // [/docs:identity]

    // [docs:replace]
    docs_snippets::region("replace"); // docs:hide
    let parts = awg.parts();
    let bank = parts
        .get("cores[2].tones")
        .ok_or("core 2 has no tone bank")?;
    let larger = replace(
        &parts,
        &bank,
        Rc::new(Tones {
            name: "tones".into(),
            count: 16,
        }),
    )?;
    let replaced = Rc::<Output>::try_from(larger.get("cores[2].out").ok_or("missing output")?)?;
    assert_eq!(replaced.tones.count, 16);
    assert_eq!(awg.cores[2].tones.count, 4);
    // [/docs:replace]

    // [docs:wiring]
    docs_snippets::region("wiring"); // docs:hide
    let (probe, read) = readout_unit(&lab_clock);
    let qa = ReadoutUnit {
        sequencer: probe.sequencer.clone(),
        tones: probe.tones.clone(),
        discriminator: read.discriminator.clone(),
        probe,
        read,
    };
    let mut parts = Parts::default();
    parts.insert("lab_clock", lab_clock);
    parts.add_component("awg", &awg);
    parts.add_component("qa", &qa);
    let output = awg.cores[0].out.clone();
    let element = QuantumElement::new(0)?;
    let wire = Rc::new(Wire::new(
        qa.read.clone(),
        output.sequencer.clone(),
        Some(Rc::new(DigitalLink { latency_ns: 100.0 })),
    ));
    let system = System::from_parts(
        parts,
        vec![
            Line::connect(
                output,
                vec![Stage::attenuator(20.0), Stage::cable(20.0, 3.0)],
                element.drive(),
            )?,
            Line::connect(qa.probe, vec![Stage::cable(12.0, 0.0)], element.readout())?,
            Line::connect(
                element.readout(),
                vec![Stage::cable(16.0, 0.0), Stage::amplifier(40.0)],
                qa.read,
            )?,
        ],
        vec![wire],
    )?
    .with_measured([(MeasurementPoint::Wire(0), 330.0)])?;
    println!("{}", system.graph());
    // [/docs:wiring]
    check_system(&system, &expected["system"]);

    // [docs:explain]
    docs_snippets::region("explain"); // docs:hide
    println!("{}", system.explain());
    // [/docs:explain]

    // [docs:compile]
    docs_snippets::region("compile"); // docs:hide
    let compiled_reference: Value =
        serde_json::from_str(include_str!("../targets/hardware_composition.json"))?;
    let target = Target::from_json(compiled_reference["target"].to_string())?;
    check_target(&system, &target)?;
    let active_reset = Kernel::new("active_reset", &target, |builder| {
        let qudit = builder.qudit(0)?;
        let mut drive = builder.drive_line(&qudit)?;
        let mut readout = builder.readout_line(&qudit)?;
        let flip = builder.gaussian(120, 0.5, 10.0)?;
        builder.drive(&mut drive, flip)?;
        builder.sync(&mut [(&mut drive).into(), (&mut readout).into()])?;
        let wave = builder.square(1200, 0.05)?;
        let outcome = builder.readout(&mut readout, wave)?;
        builder.if_(outcome, |builder, excited| {
            if excited {
                builder.drive(&mut drive, flip)?;
            }
            Ok(())
        })
    })?;
    let scheduled = compile(&active_reset, &CompileOptions::default())?.lower(&[])?;
    let events = scheduled_events(&scheduled)?;
    let [first, probe, conditional] = events.as_slice() else {
        return Err("active reset needs two drives and a readout".into());
    };
    assert_eq!(probe.start, first.end + 8 * 3);
    assert_eq!(conditional.start, ((probe.end + 330 * 3 + 19) / 20) * 20);
    // [/docs:compile]
    let want: Vec<[i64; 2]> = serde_json::from_value(compiled_reference["events"].clone())?;
    assert_eq!(
        events
            .iter()
            .map(|event| [event.start, event.end])
            .collect::<Vec<_>>(),
        want
    );

    // [docs:measured]
    docs_snippets::region("measured"); // docs:hide
    let halves = system.with_measured([
        (
            MeasurementPoint::try_from(&element.readout().probe()?)?,
            20.0,
        ),
        (MeasurementPoint::try_from(&element.readout())?, 44.0),
    ])?;
    let control = halves.control_system().as_dict();
    assert_eq!(
        control["controllers"][1]["readout_lines"][0]["return_delay_ns"],
        44.0
    );
    let trip = halves
        .explain()
        .lines()
        .find(|line| line.contains("round trip"))
        .ok_or("missing round-trip explanation")?;
    println!("{}", trip.trim());
    // [/docs:measured]
    check_system(&halves, &expected["halves"]);

    // [docs:fine]
    docs_snippets::region("fine"); // docs:hide
    let output = |name: &str, clock_ghz, rate_ghz, grid_samples, samples, fine_delay| {
        Rc::new(Output {
            name: name.into(),
            sequencer: Rc::new(Sequencer {
                name: String::new(),
                clock_ghz,
                reference: None,
                issue_cycles: 1,
            }),
            dacs: vec![Rc::new(Dac {
                name: String::new(),
                rate_ghz,
                grid_samples,
                min_samples: 0,
            })],
            tones: Rc::new(Tones {
                name: String::new(),
                count: 2,
            }),
            memory: Rc::new(Memory {
                name: String::new(),
                samples,
            }),
            fine_delay,
        })
    };
    let tuned = output(
        "tuned",
        0.3,
        2.4,
        16,
        1 << 20,
        Some(Rc::new(FineDelay {
            name: String::new(),
            step_ns: 0.5,
            range_ns: 4.0,
        })),
    );
    let far = output("far", 1.0, 1.0, 1, 64, None);
    let mut parts = Parts::default();
    parts.insert("tuned", tuned.clone());
    parts.insert("far", far.clone());
    let fine = System::from_parts(
        parts,
        vec![
            Line::connect(tuned, vec![Stage::cable(10.0, 0.0)], element.drive())?,
            Line::connect(
                far,
                vec![Stage::cable(31.5, 0.0)],
                QuantumElement::new(1)?.drive(),
            )?,
        ],
        vec![],
    )?;
    assert_eq!(
        fine.control_system().as_dict()["controllers"][0]["max_fine_delay_ns"],
        4.0
    );
    let delay = fine
        .explain()
        .lines()
        .find(|line| line.contains("element 0"))
        .ok_or("missing line delay")?;
    println!("{}", delay.trim());
    // [/docs:fine]
    check_system(&fine, &expected["fine"]);
    Ok(())
}
