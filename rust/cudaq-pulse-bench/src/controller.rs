// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cudaq_pulse::{
    CompileOptions, Kernel, Schedule, Scheduled, Target, compile, export::ExportOptions,
};
use std::hint::black_box;

const TARGET: &str = include_str!("../fixtures/feedback-target.json");

#[derive(Clone, Copy, Debug)]
pub enum ControllerExportCase {
    Structured,
    Sampled,
}

impl ControllerExportCase {
    pub const fn repetitions(self) -> usize {
        3
    }

    const fn rounds(self) -> usize {
        match self {
            Self::Structured => 64,
            Self::Sampled => 16,
        }
    }
}

/// Keep feedback compilation and placement outside the export measurement.
pub struct PreparedControllerExport {
    case: ControllerExportCase,
    target: Target,
    scheduled: Scheduled,
    sample_rate_ghz: Option<f64>,
}

impl PreparedControllerExport {
    pub fn new(case: ControllerExportCase) -> Self {
        let target = Target::from_json(TARGET).expect("load the Python feedback target");
        let kernel = Kernel::new("program", &target, |builder| {
            let qudit = builder.runtime_qudit(0)?;
            let mut drive = builder.drive_line(&qudit)?;
            let mut readout = builder.readout_line(&qudit)?;
            for _ in 0..case.rounds() {
                let envelope = builder.gaussian(16, 0.1, 4.0)?;
                builder.drive(&mut drive, envelope)?;
                builder.sync(&mut [(&mut drive).into(), (&mut readout).into()])?;
                let probe = builder.square(40, 0.05)?;
                let outcome = builder.readout(&mut readout, probe)?;
                builder.sync(&mut [(&mut readout).into(), (&mut drive).into()])?;
                builder.if_(outcome, |builder, then_arm| {
                    if then_arm {
                        let reset = builder.square(8, 0.1)?;
                        builder.drive(&mut drive, reset)?;
                    }
                    Ok(())
                })?;
            }
            Ok(())
        })
        .expect("build the feedback benchmark");
        let scheduled = compile(
            &kernel,
            &CompileOptions {
                schedule: Schedule::Rcp,
                ..CompileOptions::default()
            },
        )
        .expect("compile the feedback benchmark")
        .lower_placed(&[], &[0])
        .expect("place the feedback benchmark");
        let sample_rate_ghz = match case {
            ControllerExportCase::Structured => None,
            ControllerExportCase::Sampled => Some(2.0 * target.clock_ghz()),
        };
        let prepared = Self {
            case,
            target,
            scheduled,
            sample_rate_ghz,
        };
        for _ in 0..super::WARMUP {
            black_box(prepared.export());
        }
        prepared
    }

    fn export(&self) -> Vec<u8> {
        let mut options = ExportOptions::new("perf-gate", &self.target);
        options.qudits = &[0];
        options.sample_rate_ghz = self.sample_rate_ghz;
        self.scheduled
            .export_v2(&options)
            .expect("export the feedback benchmark")
    }

    pub fn run(&self) {
        for _ in 0..self.case.repetitions() {
            black_box(self.export());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::Value;

    #[test]
    fn controller_exports_match_the_python_gate_bytes() {
        let reference: Value =
            serde_json::from_str(include_str!("../fixtures/controller_exports.json")).unwrap();
        let cases: [(&str, ControllerExportCase, &[u8]); 2] = [
            (
                "export_to_controller_v2",
                ControllerExportCase::Structured,
                include_bytes!("../fixtures/export_to_controller_v2.json"),
            ),
            (
                "export_to_controller_v2_sampled",
                ControllerExportCase::Sampled,
                include_bytes!("../fixtures/export_to_controller_v2_sampled.json"),
            ),
        ];
        for (name, case, expected) in cases {
            let actual = PreparedControllerExport::new(case).export();
            assert_eq!(reference[name]["repetitions"], case.repetitions(), "{name}");
            assert_eq!(
                reference[name]["sizes"]["export_bytes"],
                expected.len(),
                "{name}"
            );
            let differing_byte = actual.iter().zip(expected).position(|(a, b)| a != b);
            assert!(
                actual.len() == expected.len() && differing_byte.is_none(),
                "{name} differs at {differing_byte:?}, Rust {} bytes, Python {} bytes",
                actual.len(),
                expected.len()
            );
        }
    }
}
