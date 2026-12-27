// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cudaq_pulse::{
    BuildResult, CompileOptions, LoopMode, Schedule, Scheduled, Target, compile,
    export::ExportOptions, kernel,
};
use std::hint::black_box;

const TARGET: &str = include_str!("../fixtures/feedback-target.json");

#[derive(Clone, Copy, Debug)]
pub enum ControllerExportCase {
    Flat,
    FlatSampled,
    Detuned,
    Emulator,
    Structured,
    Sampled,
}

impl ControllerExportCase {
    pub const fn repetitions(self) -> usize {
        3
    }

    #[cfg(test)]
    const fn name(self) -> &'static str {
        match self {
            Self::Flat => "export_to_controller",
            Self::FlatSampled => "export_to_controller_sampled",
            Self::Detuned => "export_to_controller_detuned",
            Self::Emulator => "export_to_emulator",
            Self::Structured => "export_to_controller_v2",
            Self::Sampled => "export_to_controller_v2_sampled",
        }
    }
}

/// Keep compilation and placement outside the export measurement.
pub struct PreparedControllerExport {
    case: ControllerExportCase,
    target: Target,
    scheduled: Scheduled,
    sample_rate_ghz: Option<f64>,
}

impl PreparedControllerExport {
    pub fn new(case: ControllerExportCase) -> Self {
        let (source, schedule) = match case {
            ControllerExportCase::Detuned => (super::TARGET, Schedule::Alap),
            ControllerExportCase::Emulator => (super::TARGET, Schedule::Asap),
            _ => (TARGET, Schedule::Rcp),
        };
        let target = Target::from_json(source).expect("load the Python export target");
        let kernel = match case {
            ControllerExportCase::Flat | ControllerExportCase::Structured => program(&target, 64),
            ControllerExportCase::FlatSampled | ControllerExportCase::Sampled => {
                program(&target, 16)
            }
            ControllerExportCase::Detuned => train(&target),
            ControllerExportCase::Emulator => super::compilation::kernel(&target, 64),
        }
        .expect("build the export benchmark");
        let carriers: &[i64] = if matches!(case, ControllerExportCase::Emulator) {
            &[]
        } else {
            &[0]
        };
        let scheduled = compile(
            &kernel,
            &CompileOptions {
                schedule,
                ..CompileOptions::default()
            },
        )
        .expect("compile the export benchmark")
        .lower_placed(&[], carriers)
        .expect("place the export benchmark");
        let sample_rate_ghz = matches!(
            case,
            ControllerExportCase::FlatSampled | ControllerExportCase::Sampled
        )
        .then(|| 2.0 * target.clock_ghz());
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
        match self.case {
            ControllerExportCase::Flat
            | ControllerExportCase::FlatSampled
            | ControllerExportCase::Detuned => self.scheduled.export_v1(&options, None),
            ControllerExportCase::Emulator => self.scheduled.export_emulator(&options, None),
            ControllerExportCase::Structured | ControllerExportCase::Sampled => {
                self.scheduled.export_v2(&options)
            }
        }
        .expect("export the controller benchmark")
    }

    pub fn run(&self) {
        for _ in 0..self.case.repetitions() {
            black_box(self.export());
        }
    }
}

#[kernel]
fn program(rounds: usize) -> BuildResult<()> {
    let qudit = runtime_qudit(0)?;
    let mut drive_line = drive_line(&qudit)?;
    let mut readout_line = readout_line(&qudit)?;
    repeat(0..rounds, LoopMode::Expanded, {
        let envelope = gaussian(16, 0.1, 4.0)?;
        drive(&mut drive_line, envelope)?;
        sync(&mut drive_line, &mut readout_line)?;
        let probe = square(40, 0.05)?;
        let outcome = readout(&mut readout_line, probe)?;
        sync(&mut readout_line, &mut drive_line)?;
        if outcome {
            let reset = square(8, 0.1)?;
            drive(&mut drive_line, reset)?;
        }
    })
}

#[kernel]
fn train() -> BuildResult<()> {
    let qudit = runtime_qudit(0)?;
    let mut drive_line = drive_line(&qudit)?;
    shift_frequency(drive_line.tone(), 3e6)?;
    repeat(0..1000, LoopMode::Expanded, {
        let envelope = square(16, 0.1)?;
        drive(&mut drive_line, envelope)?;
        shift_phase(drive_line.tone(), 0.37)?;
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::{Value, json};
    use sha2::{Digest, Sha256};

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

    #[test]
    fn flat_and_emulator_exports_match_the_python_gate() {
        let reference: Value =
            serde_json::from_str(include_str!("../fixtures/controller_exports.json")).unwrap();
        for case in [
            ControllerExportCase::Flat,
            ControllerExportCase::FlatSampled,
            ControllerExportCase::Detuned,
            ControllerExportCase::Emulator,
        ] {
            let name = case.name();
            let prepared = PreparedControllerExport::new(case);
            let mut actual = prepared.export();
            assert_eq!(reference[name]["repetitions"], case.repetitions(), "{name}");
            if matches!(case, ControllerExportCase::Detuned) {
                let mut output: Value = serde_json::from_slice(&actual).unwrap();
                let events = output["events"].as_array_mut().unwrap();
                assert_eq!(
                    reference[name]["sizes"]["export_events"],
                    events.len(),
                    "{name}"
                );
                let tau = std::f64::consts::TAU;
                let phase_per_drive = 0.37 + tau * 3.0e-3 * 16.0 / prepared.target.clock_ghz();
                for (i, event) in events.iter_mut().enumerate() {
                    let expected = (phase_per_drive * i as f64).rem_euclid(tau);
                    let phase = event["phase_rad"].as_f64().unwrap().rem_euclid(tau);
                    let deviation = (expected - phase).abs();
                    assert!(deviation.min(tau - deviation) < 1.0e-10, "{name} event {i}");
                    event["phase_rad"] = json!(0.0);
                }
                actual = serde_json::to_vec(&output).unwrap();
            } else {
                assert_eq!(
                    reference[name]["sizes"]["export_bytes"],
                    actual.len(),
                    "{name}"
                );
            }
            assert_eq!(
                reference[name]["sha256"].as_str().unwrap(),
                format!("{:x}", Sha256::digest(&actual)),
                "{name}",
            );
        }
    }
}
