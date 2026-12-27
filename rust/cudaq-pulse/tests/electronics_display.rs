// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{collections::BTreeMap, rc::Rc};

use cudaq_pulse::electronics::{
    Adc, Amplifier, Attenuator, Cable, Dac, DigitalLink, Discriminator, FineDelay, Input, Line,
    Memory, Output, QuantumElement, Reference, Sequencer, Stage, Tones, Wire,
};

#[test]
fn electronics_display_matches_python() {
    let reference = Rc::new(Reference {
        name: "lab.clock".into(),
        ghz: 0.125,
    });
    let sequencer = Rc::new(Sequencer {
        name: "lab.sequencer".into(),
        clock_ghz: 1.0,
        reference: Some(reference.clone()),
        issue_cycles: 4,
    });
    let freestanding = Rc::new(Sequencer {
        name: "free_running".into(),
        clock_ghz: 1e16,
        reference: None,
        issue_cycles: 1,
    });
    let dac = Rc::new(Dac {
        name: "lab.dac_i".into(),
        rate_ghz: 2.0,
        grid_samples: 2,
        min_samples: 8,
    });
    let adc = Rc::new(Adc {
        name: "lab.adc".into(),
        rate_ghz: 2.0,
        pipeline_ns: -0.0,
    });
    let tones = Rc::new(Tones {
        name: "lab.tones".into(),
        count: 4,
    });
    let memory = Rc::new(Memory {
        name: "lab.memory".into(),
        samples: 128,
    });
    let discriminator = Rc::new(Discriminator {
        name: "lab.threshold".into(),
        latency_ns: 140.0,
    });
    let link = Rc::new(DigitalLink { latency_ns: 10.0 });
    let fine_delay = Rc::new(FineDelay {
        name: "lab.delay".into(),
        step_ns: 1e-5,
        range_ns: 1e16,
    });
    let output = Rc::new(Output {
        name: "lab.out".into(),
        sequencer: sequencer.clone(),
        dacs: vec![dac.clone()],
        tones: tones.clone(),
        memory: memory.clone(),
        fine_delay: Some(fine_delay.clone()),
    });
    let iq_output = Output {
        name: "lab.iq_out".into(),
        sequencer: freestanding.clone(),
        dacs: vec![
            dac.clone(),
            Rc::new(Dac {
                name: "lab.dac_q".into(),
                rate_ghz: 4.0,
                grid_samples: 1,
                min_samples: 0,
            }),
        ],
        fine_delay: None,
        ..output.as_ref().clone()
    };
    let read = Rc::new(Input {
        name: "lab.read".into(),
        sequencer: sequencer.clone(),
        adc: adc.clone(),
        discriminator: discriminator.clone(),
        tones: tones.clone(),
    });
    let cable = Cable {
        delay_ns: -0.0,
        loss_db: 2.0,
        band_hz: Some([0.0, 1e20]),
    };
    let attenuator = Attenuator {
        db: 3.0,
        band_hz: None,
    };
    let amplifier = Amplifier {
        gain_db: 7.5,
        delay_ns: 2.0,
        band_hz: Some([1e9, 6e9]),
    };
    let stage = Stage::Custom {
        delay_ns: 3.5,
        gain_db: -1.0,
        band_hz: None,
    };
    let bounded_stage = Stage::Custom {
        delay_ns: 3.5,
        gain_db: -1.0,
        band_hz: Some([1e9, 6e9]),
    };
    let element = QuantumElement::new(17).unwrap();
    let drive_line = Line::connect(
        output.clone(),
        vec![cable.into(), attenuator.into()],
        element.drive(),
    )
    .unwrap();
    let probe_line = Line::connect(output.clone(), vec![], element.readout()).unwrap();
    let return_line =
        Line::connect(element.readout(), vec![amplifier.into()], read.clone()).unwrap();
    let wire = Wire::new(read.clone(), sequencer.clone(), Some(link.clone()));
    let short_wire = Wire::new(discriminator.clone(), output.clone(), None);

    let actual = BTreeMap::from([
        ("Reference", reference.to_string()),
        (
            "Reference with a decimal tie",
            Reference {
                name: "tie".into(),
                ghz: f64::from_bits(0x42d0_0000_0000_0088),
            }
            .to_string(),
        ),
        ("Sequencer", sequencer.to_string()),
        ("Sequencer without reference", freestanding.to_string()),
        ("DAC", dac.to_string()),
        ("ADC", adc.to_string()),
        ("Tones", tones.to_string()),
        ("Memory", memory.to_string()),
        ("Discriminator", discriminator.to_string()),
        ("DigitalLink", link.to_string()),
        ("FineDelay", fine_delay.to_string()),
        ("Output", output.to_string()),
        ("Output with two DACs", iq_output.to_string()),
        ("Input", read.to_string()),
        ("Wire", wire.to_string()),
        ("Wire with alternative endpoints", short_wire.to_string()),
        ("Cable", cable.to_string()),
        ("Attenuator", attenuator.to_string()),
        ("Amplifier", amplifier.to_string()),
        ("Stage", stage.to_string()),
        ("Stage with band", bounded_stage.to_string()),
        ("Stage cable", Stage::from(cable).to_string()),
        ("Stage attenuator", Stage::from(attenuator).to_string()),
        ("Stage amplifier", Stage::from(amplifier).to_string()),
        ("QuantumElement", element.to_string()),
        ("Drive port", element.drive().to_string()),
        ("Readout port", element.readout().to_string()),
        ("Probe port", element.readout().probe().unwrap().to_string()),
        ("Tone port", tones.tone(2).unwrap().to_string()),
        ("Drive line", drive_line.to_string()),
        ("Probe line", probe_line.to_string()),
        ("Return line", return_line.to_string()),
    ]);
    let expected: BTreeMap<&str, String> = serde_json::from_str(include_str!(
        "../../../tests/parity/electronics_display.json"
    ))
    .unwrap();
    assert_eq!(
        actual.keys().collect::<Vec<_>>(),
        expected.keys().collect::<Vec<_>>()
    );
    for (case, observed) in actual {
        assert_eq!(observed, expected[case], "{case}");
    }
}
