// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cudaq_pulse::{LoadOptions, LoadValue, Scheduled, Target, load};
use std::hint::black_box;

#[derive(Clone, Copy, Debug)]
pub enum LoadCase {
    Bytecode,
    CallsAsap,
    CallsRcp,
    CallsDelayed,
    KeptLoop,
}

impl LoadCase {
    #[cfg(test)]
    const fn name(self) -> &'static str {
        match self {
            Self::Bytecode => "load_bytecode",
            Self::CallsAsap => "load_calls_asap",
            Self::CallsRcp => "load_calls_rcp",
            Self::CallsDelayed => "load_calls_delayed",
            Self::KeptLoop => "load_kept_loop",
        }
    }

    const fn entry(self) -> &'static str {
        match self {
            Self::Bytecode => "main",
            _ => "shot",
        }
    }

    const fn schedule(self) -> Option<&'static str> {
        match self {
            Self::Bytecode => None,
            Self::CallsAsap | Self::CallsDelayed | Self::KeptLoop => Some("asap"),
            Self::CallsRcp => Some("rcp"),
        }
    }

    const fn target(self) -> &'static str {
        match self {
            Self::CallsAsap => include_str!("../fixtures/load_calls_asap_target.json"),
            Self::CallsRcp => include_str!("../fixtures/load_calls_rcp_target.json"),
            Self::CallsDelayed => include_str!("../fixtures/load_calls_delayed_target.json"),
            Self::Bytecode | Self::KeptLoop => super::TARGET,
        }
    }
}

/// Load and place the gate's text and bytecode programs.
pub struct PreparedLoad {
    target: Target,
    options: LoadOptions<'static>,
    source: &'static [u8],
    carriers: &'static [i64],
}

impl PreparedLoad {
    pub const REPETITIONS: usize = 3;

    pub fn prepare(case: LoadCase) -> Self {
        let prepared = Self::new(case);
        for _ in 0..super::WARMUP {
            black_box(prepared.load());
        }
        prepared
    }

    fn new(case: LoadCase) -> Self {
        const CARRIED_VALUES: &[(&str, LoadValue<'_>)] = &[
            ("x_length", LoadValue::Integer(40)),
            ("x_amplitude", LoadValue::Float(0.25)),
            ("cx_amplitude", LoadValue::Float(0.2)),
            ("readout_amplitude", LoadValue::Float(0.1)),
        ];

        const LOOP_VALUES: &[(&str, LoadValue<'_>)] = &[
            ("amplitude", LoadValue::Float(0.25)),
            ("readout_amplitude", LoadValue::Float(0.1)),
        ];
        let (source, carriers, values): (&[u8], &[i64], _) = match case {
            LoadCase::Bytecode => (
                include_bytes!("../fixtures/load_bytecode.mlirbc"),
                &[0, 1],
                &[][..],
            ),
            LoadCase::CallsAsap | LoadCase::CallsRcp => (
                mlir_body(include_str!("../fixtures/load_calls.mlir")),
                &[0, 1, 2, 3],
                CARRIED_VALUES,
            ),
            LoadCase::CallsDelayed => (
                mlir_body(include_str!("../fixtures/load_calls_delayed.mlir")),
                &[0, 1, 2, 3],
                CARRIED_VALUES,
            ),
            LoadCase::KeptLoop => (
                mlir_body(include_str!("../fixtures/load_kept_loop.mlir")),
                &[0, 1],
                LOOP_VALUES,
            ),
        };
        let target = Target::from_json(case.target()).expect("load the benchmark target");
        let options = LoadOptions {
            schedule: case.schedule(),
            values,
            ..LoadOptions::new(case.entry(), target.clock_ghz(), carriers.len() as i64)
        };
        Self {
            target,
            options,
            source,
            carriers,
        }
    }

    fn load(&self) -> Scheduled {
        load(self.source, &self.target, self.carriers, &self.options)
            .expect("load the benchmark program")
    }

    pub fn run(&self) {
        for _ in 0..Self::REPETITIONS {
            black_box(self.load());
        }
    }
}

fn mlir_body(source: &str) -> &[u8] {
    source
        .split_once("\n\n")
        .expect("read the benchmark input after the license header")
        .1
        .trim_end()
        .as_bytes()
}

/// Change a loaded amplitude after the scheduler has placed the calls.
pub struct PreparedAmplitudeRebind {
    program: Scheduled,
    #[cfg(test)]
    target: Target,
}

impl PreparedAmplitudeRebind {
    pub const REPETITIONS: usize = 200;

    pub fn prepare() -> Self {
        let loader = PreparedLoad::new(LoadCase::CallsAsap);
        let prepared = Self {
            program: loader.load(),
            #[cfg(test)]
            target: loader.target,
        };
        for repetition in Self::REPETITIONS..Self::REPETITIONS + super::WARMUP {
            black_box(prepared.rebind(repetition));
        }
        prepared
    }

    fn rebind(&self, repetition: usize) -> Scheduled {
        let amplitude = black_box(0.001 * (repetition + 1) as f64);
        self.program
            .rebind(&[("x_amplitude", LoadValue::Float(amplitude))])
            .expect("rebind a calibration's amplitude")
    }

    pub fn run(&self) {
        for repetition in 0..Self::REPETITIONS {
            black_box(self.rebind(repetition));
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub enum DefinitionRebindCase {
    SameTiming,
    NewLength,
}

impl DefinitionRebindCase {
    pub const fn repetitions(self) -> usize {
        match self {
            Self::SameTiming => 10,
            Self::NewLength => 5,
        }
    }

    const fn cycles(self, repetition: usize) -> i64 {
        match self {
            Self::SameTiming => 96,
            Self::NewLength => 104 + 8 * (repetition % 2) as i64,
        }
    }

    #[cfg(test)]
    const fn name(self) -> &'static str {
        match self {
            Self::SameTiming => "rebind_definitions_same_timing",
            Self::NewLength => "rebind_definitions_length",
        }
    }
}

/// Swap the same calibration as the gate, with or without changing its length.
pub struct PreparedDefinitionRebind {
    case: DefinitionRebindCase,
    program: Scheduled,
    definition: String,
    #[cfg(test)]
    target: Target,
}

impl PreparedDefinitionRebind {
    pub fn prepare(case: DefinitionRebindCase) -> Self {
        let loader = PreparedLoad::new(LoadCase::CallsAsap);
        let prepared = Self {
            case,
            program: loader.load(),
            definition: loader.target.calibration_definitions()["cx"].clone(),
            #[cfg(test)]
            target: loader.target,
        };
        for repetition in case.repetitions()..case.repetitions() + super::WARMUP {
            black_box(prepared.rebind(repetition));
        }
        prepared
    }

    fn rebind(&self, repetition: usize) -> Scheduled {
        let shape = black_box(0.001 * (repetition + 1) as f64);
        let cycles = self.case.cycles(repetition);
        let definition = self
            .definition
            .replace(
                "arith.constant 0.0 : f64",
                &format!("arith.constant {shape} : f64"),
            )
            .replace("96 : i64", &format!("{cycles} : i64"));
        self.program
            .rebind_definitions(&[("cx", &definition)])
            .expect("rebind the calibration definition")
    }

    pub fn run(&self) {
        for repetition in 0..self.case.repetitions() {
            black_box(self.rebind(repetition));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cudaq_pulse::{EventKind, export::ExportOptions};
    use serde_json::Value;
    use sha2::{Digest, Sha256};

    #[test]
    fn text_load_matches_python_program_sizes_and_schedules() {
        let reference: Value =
            serde_json::from_str(include_str!("../fixtures/load_calls.json")).unwrap();
        for case in [
            LoadCase::CallsAsap,
            LoadCase::CallsRcp,
            LoadCase::CallsDelayed,
            LoadCase::KeptLoop,
        ] {
            let name = case.name();
            let row = &reference[name];
            let prepared = PreparedLoad::prepare(case);
            let program = prepared.load();
            assert_eq!(row["repetitions"], PreparedLoad::REPETITIONS, "{name}");
            assert_eq!(row["input_bytes"], prepared.source.len(), "{name}");
            assert_eq!(row["op_count"], program.metrics().op_count, "{name}");
            let (field, bytes) = if row.get("schedule_sha256").is_some() {
                let table = program.events(1000).unwrap();
                let events = table
                    .root_events()
                    .iter()
                    .map(|event| match &event.kind {
                        EventKind::Timed {
                            kind,
                            line,
                            qudit,
                            duration_cycles,
                        } => (
                            kind.as_str(),
                            *line,
                            *qudit,
                            event.start_cycles,
                            *duration_cycles,
                        ),
                        _ => panic!("expected a timed schedule"),
                    })
                    .collect::<Vec<_>>();
                ("schedule_sha256", serde_json::to_vec(&events).unwrap())
            } else {
                let actual = program
                    .export_v2(&ExportOptions::new("perf-gate", &prepared.target))
                    .unwrap();
                ("export_sha256", actual)
            };
            assert_eq!(
                row[field].as_str().unwrap(),
                format!("{:x}", Sha256::digest(bytes)),
                "{name}",
            );
        }
    }

    #[test]
    fn amplitude_rebind_matches_the_python_program_without_retiming() {
        let reference: Value =
            serde_json::from_str(include_str!("../fixtures/rebind_amplitude.json")).unwrap();
        let prepared = PreparedAmplitudeRebind::prepare();
        assert_eq!(
            reference["repetitions"],
            PreparedAmplitudeRebind::REPETITIONS
        );
        for row in reference["runs"].as_array().unwrap() {
            let repetition = row["repetition"].as_u64().unwrap() as usize;
            let program = prepared.rebind(repetition);
            assert_eq!(row["op_count"], program.metrics().op_count);
            assert_eq!(
                program.events(100).unwrap(),
                prepared.program.events(100).unwrap()
            );
            let bytes = program
                .export_v2(&ExportOptions::new("perf-gate", &prepared.target))
                .unwrap();
            assert_eq!(
                row["export_sha256"].as_str().unwrap(),
                format!("{:x}", Sha256::digest(bytes))
            );
        }
    }

    #[test]
    fn definition_rebind_matches_python_with_and_without_rescheduling() {
        let reference: Value =
            serde_json::from_str(include_str!("../fixtures/rebind_definitions.json")).unwrap();
        for case in [
            DefinitionRebindCase::SameTiming,
            DefinitionRebindCase::NewLength,
        ] {
            let prepared = PreparedDefinitionRebind::prepare(case);
            let expected = &reference[case.name()];
            assert_eq!(expected["repetitions"], case.repetitions());
            for row in expected["runs"].as_array().unwrap() {
                let repetition = row["repetition"].as_u64().unwrap() as usize;
                let program = prepared.rebind(repetition);
                assert_eq!(row["op_count"], program.metrics().op_count);
                assert_eq!(row["duration_cycles"], program.duration_cycles().unwrap());
                if matches!(case, DefinitionRebindCase::SameTiming) {
                    assert_eq!(
                        program.events(100).unwrap(),
                        prepared.program.events(100).unwrap()
                    );
                }
                let actual = program
                    .export_v2(&ExportOptions::new("perf-gate", &prepared.target))
                    .unwrap();
                assert_eq!(
                    row["export_sha256"].as_str().unwrap(),
                    format!("{:x}", Sha256::digest(actual))
                );
            }
        }
    }

    #[test]
    fn bytecode_load_matches_the_python_input_and_controller_bytes() {
        let reference: Value =
            serde_json::from_str(include_str!("../fixtures/loading.json")).unwrap();
        let prepared = PreparedLoad::prepare(LoadCase::Bytecode);
        let program = prepared.load();
        assert_eq!(reference["repetitions"], PreparedLoad::REPETITIONS);
        assert_eq!(reference["input_bytes"], prepared.source.len());
        assert_eq!(reference["op_count"], program.metrics().op_count);
        let export = ExportOptions::new("perf-gate", &prepared.target);
        let actual = program.export_v2(&export).unwrap();
        let expected = reference["export"].as_str().unwrap().as_bytes();
        let differing_byte = actual.iter().zip(expected).position(|(a, b)| a != b);
        assert!(
            actual.len() == expected.len() && differing_byte.is_none(),
            "controller export differs at {differing_byte:?}, Rust {} bytes, Python {} bytes",
            actual.len(),
            expected.len()
        );
    }
}
