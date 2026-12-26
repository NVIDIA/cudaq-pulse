// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Rust workloads that share inputs and result sizes with the Python performance gate.

use cudaq_pulse::{
    Argument, CompileOptions, CompiledKernel, Kernel, Param, Scheduled, Target, compile,
};
use std::hint::black_box;

mod backend_tree;
mod compilation;
mod controller;
mod definitions;
mod host;
mod idle;
mod loading;
mod simulation;
mod specialization;

pub use backend_tree::{PreparedBackendTree, PreparedCouplingProjection, ProjectionCase};
pub use compilation::{CompilationCase, PreparedCompilation};
pub use controller::{ControllerExportCase, PreparedControllerExport};
pub use definitions::PreparedDefinitionKernels;
pub use host::PreparedHostSubmit;
pub use idle::first_idle_replacement;
pub use loading::{
    DefinitionRebindCase, LoadCase, PreparedAmplitudeRebind, PreparedDefinitionRebind, PreparedLoad,
};
pub use simulation::PreparedSimulation;
pub use specialization::{PreparedSpecialization, SpecializationCase};

// Exported from benchmarks/perf_gate/cases.py's _DEVICE by cudaq_pulse._target.
const TARGET: &str = include_str!("../fixtures/target.json");
const WARMUP: usize = 60;

#[derive(Clone, Copy, Debug)]
pub enum Case {
    BindCached,
    BindNewValue,
    SpecializeWait,
}

impl Case {
    pub const fn name(self) -> &'static str {
        match self {
            Self::BindCached => "bind_cached",
            Self::BindNewValue => "bind_new_value",
            Self::SpecializeWait => "specialize_wait",
        }
    }

    pub const fn repetitions(self) -> usize {
        match self {
            Self::BindCached | Self::BindNewValue => 200,
            Self::SpecializeWait => 20,
        }
    }

    fn argument(self, index: usize) -> f64 {
        match self {
            Self::BindCached => 1.0,
            Self::BindNewValue | Self::SpecializeWait => (4 * index + 5) as f64,
        }
    }
}

/// Prepare the same one-qudit wait sweep and cache state for both harnesses.
pub struct Prepared {
    case: Case,
    compiled: CompiledKernel,
}

impl Prepared {
    pub fn new(case: Case) -> Self {
        let compiled = Self::compile_wait_sweep(&CompileOptions::default());
        compiled
            .lower_placed(&[Argument::Float(1.0)], &[0])
            .expect("seed the same specialization as the Python benchmark");

        let prepared = Self { case, compiled };
        let first = case.repetitions();
        // Warm values past the measured range so its misses stay misses.
        for index in first..first + WARMUP {
            prepared.run_one(index);
        }
        prepared
    }

    fn compile_wait_sweep(options: &CompileOptions<'_>) -> CompiledKernel {
        let target = Target::from_json(TARGET).expect("load the Python gate's target");
        let tau = Param::<f64>::new(0, "tau");
        let kernel = Kernel::new("_wait_sweep", &target, |builder| {
            let qudit = builder.runtime_qudit(0)?;
            let mut drive = builder.drive_line(&qudit)?;
            let mut readout = builder.readout_line(&qudit)?;
            let leading = builder.square(40, 0.1)?;
            builder.drive(&mut drive, leading)?;
            builder.variable_wait(&mut drive, tau.expr(), 0, None)?;
            builder.sync(&mut [(&mut drive).into(), (&mut readout).into()])?;
            let sample = builder.square(100, 0.05)?;
            builder.readout(&mut readout, sample)?;
            Ok(())
        })
        .expect("build the wait sweep");
        compile(&kernel, options).expect("compile the wait sweep")
    }

    fn lower(&self, index: usize) -> Scheduled {
        let value = black_box(self.case.argument(index));
        self.compiled
            .lower_placed(&[Argument::Float(value)], &[0])
            .expect("lower the benchmark kernel")
    }

    fn run_one(&self, index: usize) {
        let scheduled = self.lower(index);
        match self.case {
            Case::BindCached | Case::BindNewValue => {
                black_box(scheduled);
            }
            Case::SpecializeWait => {
                black_box(scheduled.events(-1).expect("read the specialized schedule"));
            }
        }
    }

    /// Run the measured repetitions, leaving setup outside the measured region.
    pub fn run(&self) {
        for index in 0..self.case.repetitions() {
            self.run_one(index);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cudaq_pulse::export::ExportOptions;
    use serde_json::{Value, json};
    use sha2::{Digest, Sha256};

    fn python_reference(case: Case) -> Value {
        let cases: Value = serde_json::from_str(include_str!("../fixtures/lowering.json")).unwrap();
        let row = &cases[case.name()];
        assert_eq!(row["repetitions"], case.repetitions());
        row["sizes"].clone()
    }

    #[test]
    fn python_bind_cases_have_the_same_operation_count_and_cache_behavior() {
        for (case, hits) in [(Case::BindCached, 1), (Case::BindNewValue, 0)] {
            let prepared = Prepared::new(case);
            let before = prepared.compiled.cache_info();
            assert_eq!(
                json!({"op_count": prepared.lower(0).metrics().op_count}),
                python_reference(case),
                "{}",
                case.name(),
            );
            let after = prepared.compiled.cache_info();
            assert_eq!(after.hits - before.hits, hits);
            assert_eq!(after.misses - before.misses, 1 - hits);
        }
    }

    #[test]
    fn eager_new_bind_matches_the_python_controller_schedule() {
        let cases: Value = serde_json::from_str(include_str!("../fixtures/lowering.json")).unwrap();
        let reference = cases["bind_new_value"]["controller_sha256"]
            .as_object()
            .unwrap();
        let prepared = Prepared::new(Case::BindNewValue);
        let target = Target::from_json(TARGET).unwrap();
        let options = ExportOptions::new("perf-gate", &target);
        for (index, digest) in reference {
            let scheduled = prepared.lower(index.parse().unwrap());
            let bytes = scheduled.export_v2(&options).unwrap();
            assert_eq!(
                format!("{:x}", Sha256::digest(bytes)),
                digest.as_str().unwrap()
            );
        }
    }

    #[test]
    fn eager_bind_preserves_the_generic_pulse_ir() {
        use cudaq_pulse::{DEFAULT_PASSES, IrLevel, Pass};

        let prepared = Prepared::new(Case::BindNewValue);
        let mut passes = DEFAULT_PASSES.to_vec();
        // Repeating verification takes the explicitly requested pass path.
        passes.push(Pass::Verify);
        let generic = Prepared::compile_wait_sweep(&CompileOptions {
            passes: &passes,
            ..CompileOptions::default()
        });
        for index in [0, 1, 199] {
            let value = Case::BindNewValue.argument(index);
            let expected = generic
                .lower_placed(&[Argument::Float(value)], &[0])
                .unwrap();
            assert_eq!(
                prepared.lower(index).mlir(IrLevel::Pulse).unwrap(),
                expected.mlir(IrLevel::Pulse).unwrap(),
            );
        }
    }

    #[test]
    fn eager_bind_reuses_only_the_requested_carrier_placement() {
        let prepared = Prepared::new(Case::BindNewValue);
        let target = Target::from_json(TARGET).unwrap();
        let options = ExportOptions::new("perf-gate", &target);
        let bind = |carrier, cycles| {
            prepared
                .compiled
                .lower_placed(&[Argument::Float(cycles)], &[carrier])
        };
        let first = bind(1, 5.0).unwrap();
        assert!(bind(0, -100.0).is_err());
        for (carrier, cycles) in [(0, 7.0), (1, 9.0), (0, 11.0)] {
            let program = bind(carrier, cycles).unwrap();
            let bytes = program.export_v2(&options).unwrap();
            let export: Value = serde_json::from_slice(&bytes).unwrap();
            assert_eq!(export["qudits"], json!([carrier]));
            assert_eq!(program.duration_cycles().unwrap(), 140 + cycles as i64);
        }
        prepared.compiled.cache_clear();
        assert_eq!(prepared.compiled.cache_info().size, 0);
        let bytes = first.export_v2(&options).unwrap();
        let export: Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(export["qudits"], json!([1]));
        assert_eq!(first.duration_cycles().unwrap(), 145);
    }

    #[test]
    fn python_specialize_wait_has_the_same_events_and_duration() {
        let prepared = Prepared::new(Case::SpecializeWait);
        let lowered = prepared.lower(0);
        let schedule = lowered.events(-1).unwrap();
        assert_eq!(
            json!({
                "schedule_events": schedule.root_events().len(),
                "schedule_cycles": lowered.duration_cycles().unwrap(),
            }),
            python_reference(Case::SpecializeWait),
        );
    }
}
