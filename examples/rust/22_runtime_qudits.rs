// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Bind four different physical qudits to the same compiled kernel.

use cudaq_pulse::{
    Argument, BuildResult, CompileOptions, LineRole, Param, compile,
    export::{ControllerProgram, EventKind, ExportOptions, Format},
    kernel,
};
use cudaq_pulse_examples::{ExampleResult, transmon_target};

#[kernel]
fn excite_to_two() -> BuildResult<()> {
    let f12 = Param::<f64>::new(0, "f12_hz");
    let qudit = runtime_qudit(0)?;
    let mut drive = drive_line(&qudit)?;
    let first = gaussian(40, 0.25, 10)?;
    drive(&mut drive, first)?;
    set_frequency(drive.tone(), f12.expr())?;
    let second = gaussian(40, 0.18, 10)?;
    drive(&mut drive, second)?;
    let mut readout = readout_line(&qudit)?;
    sync(&mut drive, &mut readout)?;
    let probe = square(400, 0.05)?;
    readout(&mut readout, probe)?;
    Ok(())
}

fn main() -> ExampleResult {
    let chip = transmon_target()?;
    let kernel = excite_to_two(&chip)?;
    let compiled = compile(&kernel, &CompileOptions::default())?;
    for carrier in 0..4 {
        let tones = chip
            .line_tones(carrier, LineRole::Drive)
            .expect("drive tones");
        let f01_hz = tones.frequencies_hz[&[0, 1]];
        let f12_hz = tones.frequencies_hz[&[1, 2]];
        let scheduled = compiled.lower_placed(&[Argument::Float(f12_hz)], &[carrier])?;
        let bytes = scheduled.export_v2(&ExportOptions::new("transmon_surface17", &chip))?;
        let program = ControllerProgram::from_bytes(&bytes)?;
        assert_eq!(program.format, Format::ControllerV2);
        assert_eq!(program.qudits, [carrier]);
        let drives: Vec<_> = program
            .events
            .iter()
            .filter(|event| event.kind == EventKind::Drive)
            .collect();
        let [first, second] = drives.as_slice() else {
            panic!("the program must export two drives");
        };
        let first_hz = first.tones[0].frequency_hz.expect("the placed 0–1 tone");
        let second_hz = second.tones[0].frequency_hz.expect("the bound 1–2 tone");
        assert!((first_hz - f01_hz).abs() < 1.0);
        assert!((second_hz - f12_hz).abs() < 1.0);
        assert_eq!(
            (first.start_cycles, second.start_cycles),
            (Some(0), Some(40))
        );
        assert_eq!(scheduled.duration_cycles()?, 480);
        println!(
            "qudit {carrier}: drive tones {:.4}, {:.4} GHz",
            first_hz / 1e9,
            second_hz / 1e9
        );
    }
    let parameters: Vec<_> = compiled
        .parameters()
        .iter()
        .map(|parameter| parameter.name.as_ref())
        .collect();
    println!("runtime parameter names: {parameters:?}");
    Ok(())
}
