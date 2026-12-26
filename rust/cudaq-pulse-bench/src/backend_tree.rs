// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::hint::black_box;

use cudaq_pulse::{
    Argument, CompileOptions, Kernel, Module, Param, Pass, ReadOptions, Scheduled, Target, compile,
};

/// The Python gate's concretely placed 64 carriers and their bound tone changes.
pub struct PreparedBackendTree(Scheduled);

impl PreparedBackendTree {
    pub const REPETITIONS: usize = 3;

    pub fn prepare() -> Self {
        let target = Target::from_json(super::TARGET).expect("load the Python performance target");
        let kernel = Kernel::new("rounds", &target, |builder| {
            let detuning = Param::<f64>::new(0, "detuning");
            let phase = Param::<f64>::new(1, "phase");
            for slot in 0..64 {
                let qudit = builder.runtime_qudit(slot)?;
                let mut drive = builder.drive_line(&qudit)?;
                for round in 0..40 {
                    let pulse = builder.square(16, 0.1)?;
                    builder.drive(&mut drive, pulse)?;
                    builder.shift_frequency(drive.tone(), detuning.expr() * 0.5 + round as f64)?;
                    builder.shift_phase(drive.tone(), phase.expr())?;
                    builder.wait(&mut drive, 8)?;
                }
            }
            Ok(())
        })
        .expect("build the benchmark tone changes");
        let carriers: Vec<_> = (0..64).collect();
        // The Python gate runs phase folding before binding the phase argument.
        let options = CompileOptions {
            passes: &[
                Pass::Verify,
                Pass::FoldConstants,
                Pass::RemoveUnused,
                Pass::FusePulses,
            ],
            ..CompileOptions::default()
        };
        let program = compile(&kernel, &options)
            .expect("compile the benchmark tone changes")
            .lower_placed(&[Argument::Float(1.0e6), Argument::Float(0.1)], &carriers)
            .expect("bind the benchmark tone changes");
        let prepared = Self(program);
        for _ in 0..super::WARMUP {
            prepared.read_one();
        }
        prepared
    }

    fn read_one(&self) {
        black_box(self.0.backend_tree().expect("read the backend tree"));
    }

    pub fn run(&self) {
        for _ in 0..Self::REPETITIONS {
            self.read_one();
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub enum ProjectionCase {
    Flat,
    Rolled,
}

impl ProjectionCase {
    pub const REPETITIONS: usize = 20;

    #[cfg(test)]
    fn name(self) -> &'static str {
        match self {
            Self::Flat => "without_coupling_lines",
            Self::Rolled => "without_coupling_lines_rolled",
        }
    }

    fn source(self) -> &'static [u8] {
        match self {
            Self::Flat => include_bytes!("../fixtures/without_coupling_lines.mlir"),
            Self::Rolled => include_bytes!("../fixtures/without_coupling_lines_rolled.mlir"),
        }
    }
}

/// Both frontends project the same already-placed flux program.
pub struct PreparedCouplingProjection(Module);

impl PreparedCouplingProjection {
    pub fn prepare(case: ProjectionCase) -> Self {
        let module = Module::read(case.source(), &ReadOptions::default())
            .expect("read the Python gate's placed flux program");
        let prepared = Self(module);
        for _ in 0..super::WARMUP {
            black_box(prepared.project());
        }
        prepared
    }

    fn project(&self) -> Module {
        self.0
            .without_coupling_lines()
            .expect("remove the benchmark's coupling lines")
            .expect("the benchmark input has coupling lines")
    }

    pub fn run(&self) {
        for _ in 0..ProjectionCase::REPETITIONS {
            black_box(self.project());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cudaq_pulse::{
        EventKind, IrLevel, Schedule, SiteKind, SiteLineRole, export::ExportOptions,
    };
    use serde_json::{Value, json};
    use sha2::{Digest, Sha256};

    fn fixture() -> Value {
        serde_json::from_str(include_str!("../fixtures/backend_trees.json")).unwrap()
    }

    fn hash(value: Value) -> String {
        format!("{:x}", Sha256::digest(serde_json::to_vec(&value).unwrap()))
    }

    #[test]
    fn the_backend_tree_matches_all_python_lines_and_tone_changes() {
        let fixture = fixture();
        let expected = &fixture["walk_tree_tone_changes"];
        let prepared = PreparedBackendTree::prepare();
        let actual = prepared.0.backend_tree().unwrap();
        assert_eq!(expected["repetitions"], PreparedBackendTree::REPETITIONS);
        assert_eq!(
            expected["sizes"],
            json!({"tree_nodes": actual.sites.sites.len()})
        );
        let lines: Vec<_> = actual
            .sites
            .lines
            .iter()
            .map(|line| {
                assert_eq!(line.role, SiteLineRole::Drive);
                json!(["drive", line.carrier])
            })
            .collect();
        let nodes: Vec<_> = actual
            .sites
            .sites
            .iter()
            .zip(&actual.tone_amounts)
            .map(|(site, amount)| {
                assert!(matches!(site.kind, SiteKind::Timed));
                assert!(site.shifts.is_empty());
                json!([
                    site.operation,
                    site.line.map_or(-1, |line| line as i64),
                    site.tone.map_or(-1, |tone| tone as i64),
                    site.start_cycles,
                    site.duration_cycles,
                    site.variable,
                    amount,
                ])
            })
            .collect();
        assert_eq!(expected["lines_sha256"], hash(json!(lines)));
        assert_eq!(expected["nodes_sha256"], hash(json!(nodes)));
    }

    #[test]
    fn the_coupling_projections_match_python_and_preserve_rolled_loops() {
        let fixture = fixture();
        for case in [ProjectionCase::Flat, ProjectionCase::Rolled] {
            let row = &fixture[case.name()];
            assert_eq!(row["repetitions"], ProjectionCase::REPETITIONS);
            let prepared = PreparedCouplingProjection::prepare(case);
            let projected = prepared.project();
            assert!(projected.without_coupling_lines().unwrap().is_none());
            assert_eq!(
                projected.print(IrLevel::Pulse).unwrap().contains("scf.for"),
                row["rolled"],
                "{}",
                case.name(),
            );
            let table = projected.events(1000).unwrap();
            let events: Vec<_> = table
                .root_events()
                .iter()
                .filter_map(|event| {
                    let EventKind::Timed {
                        kind,
                        line,
                        qudit,
                        duration_cycles,
                    } = &event.kind
                    else {
                        return None;
                    };
                    matches!(kind.as_str(), "drive" | "wait" | "readout")
                        .then(|| json!([kind, line, qudit, event.start_cycles, duration_cycles]))
                })
                .collect();
            assert_eq!(
                row["sizes"],
                json!({
                    "schedule_events": events.len(),
                    "schedule_cycles": projected.duration_cycles().unwrap(),
                    "lines": projected.site_tree().unwrap().lines.len(),
                }),
                "{}",
                case.name(),
            );
            assert_eq!(
                row["schedule_sha256"],
                hash(json!(events)),
                "{}",
                case.name()
            );
            let frequencies: Vec<f64> =
                serde_json::from_value(row["frequencies_hz"].clone()).unwrap();
            let options = ExportOptions {
                quantum_system: "perf-gate-flux",
                drive_frequencies_hz: &frequencies,
                readout_frequencies_hz: &frequencies,
                readout_depletion_ns: &[],
                target: None,
                qudits: &[0, 1],
                sample_rate_ghz: None,
                schedule: Schedule::Alap,
            };
            let output: Value =
                serde_json::from_slice(&projected.export_v2(&options).unwrap()).unwrap();
            assert_eq!(
                row["program_sha256"],
                hash(json!([
                    output["events"],
                    output["lines"],
                    output["waveforms"]
                ])),
                "{}",
                case.name(),
            );
        }
    }
}
