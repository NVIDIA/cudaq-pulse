// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Bind four different physical qudits to the same compiled kernel.

use cudaq_pulse::{
    Argument, CompileOptions, Kernel, LineRole, Param, compile,
    export::{ControllerProgram, EventKind, ExportOptions, Format},
};
use cudaq_pulse_examples::{ExampleResult, transmon_target};

fn main() -> ExampleResult {
    let chip = transmon_target()?;
    let f12 = Param::<f64>::new(0, "f12_hz");
    let kernel = Kernel::new("excite_to_two", &chip, |kernel| {
        let qudit = kernel.runtime_qudit(0)?;
        let mut drive = kernel.drive_line(&qudit)?;
        let first = kernel.gaussian(40, 0.25, 10)?;
        kernel.drive(&mut drive, first)?;
        kernel.set_frequency(drive.tone(), f12.expr())?;
        let second = kernel.gaussian(40, 0.18, 10)?;
        kernel.drive(&mut drive, second)?;
        let mut readout = kernel.readout_line(&qudit)?;
        kernel.sync(&mut [(&mut drive).into(), (&mut readout).into()])?;
        let probe = kernel.square(400, 0.05)?;
        kernel.readout(&mut readout, probe)?;
        Ok(())
    })?;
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
