// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Export four simultaneous readouts on one feedline in controller format /2.

use cudaq_pulse::{
    CompileOptions, Error, Kernel, Line, Target, compile,
    export::{ControllerProgram, EventKind, ExportOptions, Format, LineRole},
};
use cudaq_pulse_examples::ExampleResult;

const ANCILLAS: [i64; 4] = [9, 10, 11, 12];

fn export(chip: &Target) -> ExampleResult<Vec<u8>> {
    let kernel = Kernel::new("measure_ancillas", chip, |kernel| {
        let ancillas = ANCILLAS
            .iter()
            .map(|&carrier| kernel.qudit(carrier))
            .collect::<Result<Vec<_>, _>>()?;
        let mut lines = ancillas
            .iter()
            .map(|qudit| kernel.readout_line(qudit))
            .collect::<Result<Vec<_>, _>>()?;
        let joined = &mut lines.iter_mut().map(Line::from).collect::<Vec<_>>();
        kernel.sync(joined)?;
        let probe = kernel.square(400, 0.05)?;
        for line in &mut lines {
            kernel.readout(line, probe)?;
        }
        Ok(())
    })?;
    let program = compile(&kernel, &CompileOptions::default())?.lower(&[])?;
    let options = ExportOptions {
        qudits: &ANCILLAS,
        ..ExportOptions::new("transmon_surface17", chip)
    };
    Ok(program.export_v2(&options)?)
}

fn main() -> ExampleResult {
    let chip = Target::from_json(include_str!("../targets/multiplexed_readout_four.json"))?;
    let bytes = export(&chip)?;
    let program = ControllerProgram::from_bytes(&bytes)?;
    assert_eq!(program.format, Format::ControllerV2);
    let [feedline] = program.lines.as_slice() else {
        panic!("the four ancillas must share one physical line");
    };
    assert_eq!(feedline.role, LineRole::Readout);
    assert_eq!(feedline.qudits, ANCILLAS);
    assert_eq!(feedline.max_concurrent_tones, Some(4));
    assert_eq!(
        feedline.native_frequencies_hz,
        [7.372e9, 7.554e9, 7.258e9, 7.461e9]
    );
    println!(
        "line {} reads {:?} with four tone slots",
        feedline.line, feedline.qudits
    );

    let readouts = program
        .events
        .iter()
        .filter(|event| event.kind == EventKind::Readout);
    let mut seen = 0;
    for (slot, event) in readouts.enumerate() {
        let frequency = event.tones[0].frequency_hz.expect("readout frequency");
        assert_eq!(event.line, Some(0));
        assert_eq!(event.tone_slot, Some(slot));
        assert_eq!(event.qudits, [ANCILLAS[slot]]);
        assert_eq!(event.start_cycles, Some(0));
        assert_eq!(event.duration_cycles, Some(400));
        assert_eq!(frequency, feedline.native_frequencies_hz[slot]);
        println!(
            "qudit {} on slot {slot}: {:.3} GHz at cycle 0",
            event.qudits[0],
            frequency / 1e9
        );
        seen += 1;
    }
    assert_eq!(seen, ANCILLAS.len());

    let limited = Target::from_json(include_str!("../targets/multiplexed_readout_two.json"))?;
    let error = export(&limited).expect_err("four concurrent readouts cannot use two slots");
    assert!(
        matches!(error.downcast_ref::<Error>(), Some(Error::InvalidExport(message)) if message.contains("no shared tone slot")),
        "unexpected rejection: {error}",
    );
    println!("two tone slots: {error}");
    Ok(())
}
