// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cudaq_pulse::{CompileOptions, Kernel, Param, Target, compile, system::QuantumSystem};
use serde_json::json;
use std::{collections::BTreeMap, hint::black_box};

/// Replace three calibrations on a registered system with Rust-authored kernels.
pub struct PreparedDefinitionKernels {
    system: QuantumSystem,
    target: Target,
}

impl PreparedDefinitionKernels {
    pub const REPETITIONS: usize = 10;

    pub fn prepare() -> Self {
        let system = QuantumSystem::from_dict(&json!({"name": "transmon_surface17"}))
            .expect("load the registered benchmark system");
        let target = system.target().expect("read the benchmark target");
        let prepared = Self { system, target };
        for _ in 0..super::WARMUP {
            black_box(prepared.replace());
        }
        prepared
    }

    fn replace(&self) -> QuantumSystem {
        let amplitude = Param::<f64>::new(0, "amplitude");
        let width = Param::<i64>::new(1, "width");
        let x = Kernel::new("square_x", &self.target, |builder| {
            let qudit = builder.runtime_qudit(0)?;
            let mut line = builder.drive_line(&qudit)?;
            let waveform = builder.square(40, amplitude.expr())?;
            builder.drive(&mut line, waveform)?;
            Ok(())
        })
        .expect("record the square x calibration");
        let mz = Kernel::new("square_mz", &self.target, |builder| {
            let qudit = builder.runtime_qudit(0)?;
            let mut line = builder.readout_line(&qudit)?;
            let waveform = builder.square(64, amplitude.expr())?;
            builder.readout(&mut line, waveform)?;
            Ok(())
        })
        .expect("record the square measurement calibration");
        let x_wide = Kernel::new("square_wide", &self.target, |builder| {
            let qudit = builder.runtime_qudit(0)?;
            let mut line = builder.drive_line(&qudit)?;
            let waveform = builder.square(width.expr(), amplitude.expr())?;
            builder.drive(&mut line, waveform)?;
            Ok(())
        })
        .expect("record the variable-width x calibration");

        let definitions = [
            ("x", x, &[][..], &[][..]),
            ("mz", mz, &[0][..], &[][..]),
            ("x_wide", x_wide, &[][..], &[("width", 40)][..]),
        ]
        .into_iter()
        .map(|(name, kernel, readouts, defaults)| {
            let compiled = compile(&kernel, &CompileOptions::default())
                .expect("compile the generic calibration kernel");
            let definition = compiled
                .calibration_definition(name, readouts, defaults)
                .expect("write the calibration definition from the kernel");
            (name.to_owned(), definition)
        })
        .collect::<BTreeMap<_, _>>();
        let mut system = self.system.clone();
        system
            .replace_mlir_definitions(definitions)
            .expect("replace the benchmark calibrations");
        system
    }

    pub fn run(&self) {
        for _ in 0..Self::REPETITIONS {
            black_box(self.replace());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cudaq_pulse::{LoadOptions, export::ExportOptions, load};
    use serde_json::Value;

    const CALLS: &[u8] = br#"module {
      func.func @shot(%q: !pulse.qudit) {
        %amp = arith.constant 0.125 : f64
        %n = arith.constant 52 : i64
        %d, %t = pulse.get_drive_line %q : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
        %r, %rt = pulse.get_readout_line %q : (!pulse.qudit) -> (!pulse.readout_line, !pulse.tone)
        %d1, %t1 = pulse.call @x(%amp, %d, %t)
           : (f64, !pulse.drive_line, !pulse.tone) -> (!pulse.drive_line, !pulse.tone)
        %d2, %t2 = pulse.call @x_wide(%amp, %n, %d1, %t1)
           : (f64, i64, !pulse.drive_line, !pulse.tone) -> (!pulse.drive_line, !pulse.tone)
        %d3, %t3, %r1, %rt1, %m = pulse.call @mz(%amp, %d2, %t2, %r, %rt)
           : (f64, !pulse.drive_line, !pulse.tone, !pulse.readout_line, !pulse.tone)
             -> (!pulse.drive_line, !pulse.tone, !pulse.readout_line, !pulse.tone, !pulse.measurement)
        return
      }
    }"#;

    #[test]
    fn rebuilt_definitions_schedule_the_same_program_as_the_python_kernels() {
        let reference: Value =
            serde_json::from_str(include_str!("../fixtures/replace_definition_kernels.json"))
                .unwrap();
        let prepared = PreparedDefinitionKernels::prepare();
        let rebuilt = prepared.replace();
        let previous =
            serde_json::from_value::<BTreeMap<String, String>>(reference["definitions"].clone())
                .unwrap();
        assert_eq!(
            reference["repetitions"],
            PreparedDefinitionKernels::REPETITIONS
        );
        assert!(rebuilt.mlir_definitions().keys().eq(previous.keys()));
        let mut oracle = prepared.system.clone();
        oracle.replace_mlir_definitions(previous).unwrap();
        let controller = |target: &Target| {
            let options = LoadOptions {
                schedule: Some("asap"),
                ..LoadOptions::new("shot", target.clock_ghz(), 1)
            };
            let program = load(CALLS, target, &[0], &options).unwrap();
            program
                .export_v2(&ExportOptions::new("transmon_surface17", target))
                .unwrap()
        };
        assert_eq!(
            controller(&rebuilt.target().unwrap()),
            controller(&oracle.target().unwrap())
        );
    }
}
