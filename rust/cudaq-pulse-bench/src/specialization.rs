// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cudaq_pulse::{
    Argument, CompileOptions, CompiledKernel, IrLevel, Kernel, NumericType, Param, Target, compile,
};
use std::hint::black_box;

#[derive(Clone, Copy, Debug)]
pub enum SpecializationCase {
    Amplitude,
    LengthAndAmplitude,
}

impl SpecializationCase {
    pub const fn repetitions(self) -> usize {
        20
    }
}

/// Compile and warm the program before measuring specialization and printing.
pub struct PreparedSpecialization {
    case: SpecializationCase,
    compiled: CompiledKernel,
}

impl PreparedSpecialization {
    pub fn new(case: SpecializationCase) -> Self {
        let target = Target::from_json(super::TARGET).expect("load the Python gate's target");
        let kernel = match case {
            SpecializationCase::Amplitude => Kernel::new("_amplitude", &target, |builder| {
                let qudit = builder.qudit(0)?;
                let mut drive = builder.drive_line(&qudit)?;
                let amplitude = Param::<f64>::new(0, "amp");
                for cycles in [40, 44] {
                    let envelope = builder.gaussian(cycles, amplitude.expr(), 10.0)?;
                    builder.drive(&mut drive, envelope)?;
                }
                Ok(())
            }),
            SpecializationCase::LengthAndAmplitude => {
                Kernel::new("_length_and_amplitude", &target, |builder| {
                    let qudit = builder.qudit(0)?;
                    let mut drive = builder.drive_line(&qudit)?;
                    let tau = Param::<f64>::new(0, "tau");
                    let amplitude = Param::<f64>::new(1, "amp");
                    let envelope = builder.gaussian(40, amplitude.expr(), 10.0)?;
                    builder.drive(&mut drive, envelope)?;
                    let cycles = tau.expr() * target.clock_ghz();
                    builder.variable_wait(&mut drive, cycles.clone(), 0, None)?;
                    let duration = (cycles + 0.5).cast(NumericType::I64);
                    let envelope = builder.square(duration, amplitude.expr())?;
                    builder.drive(&mut drive, envelope)
                })
            }
        }
        .expect("build the specialization benchmark");
        let compiled = compile(&kernel, &CompileOptions::default())
            .expect("compile the specialization benchmark");
        match case {
            SpecializationCase::Amplitude => {
                compiled
                    .lower(&[Argument::Float(0.1)])
                    .expect("seed the amplitude specialization");
            }
            SpecializationCase::LengthAndAmplitude => {
                for duration in [8.0, 12.0] {
                    compiled
                        .lower(&[Argument::Float(duration), Argument::Float(0.1)])
                        .expect("seed each length specialization");
                }
            }
        }
        let prepared = Self { case, compiled };
        let first = case.repetitions();
        for index in first..first + super::WARMUP {
            black_box(prepared.print(index));
        }
        prepared
    }

    fn print(&self, index: usize) -> String {
        let amplitude = Argument::Float(black_box(0.01 * (index + 1) as f64));
        let lowered = match self.case {
            SpecializationCase::Amplitude => self.compiled.lower(&[amplitude]),
            SpecializationCase::LengthAndAmplitude => self
                .compiled
                .lower(&[Argument::Float(8.0 + 4.0 * (index % 2) as f64), amplitude]),
        }
        .expect("specialize the benchmark kernel");
        lowered.mlir(IrLevel::Pulse).expect("print Pulse MLIR")
    }

    pub fn run(&self) {
        for index in 0..self.case.repetitions() {
            black_box(self.print(index));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cudaq_pulse::{Module, ReadOptions, export::ExportOptions};
    use serde_json::Value;

    #[test]
    fn specialization_matches_python_mlir_sizes_and_controller_bytes() {
        let target = Target::from_json(crate::TARGET).unwrap();
        let options = ExportOptions::new("perf-gate", &target);
        let reference: Value =
            serde_json::from_str(include_str!("../fixtures/lowering.json")).unwrap();
        for (name, case) in [
            ("specialize_amplitude", SpecializationCase::Amplitude),
            (
                "specialize_length_and_amplitude",
                SpecializationCase::LengthAndAmplitude,
            ),
        ] {
            let row = &reference[name];
            assert_eq!(row["repetitions"], case.repetitions(), "{name}");
            let prepared = PreparedSpecialization::new(case);
            for (index, expected) in row["mlir"].as_array().unwrap().iter().enumerate() {
                let expected = expected.as_str().unwrap();
                let actual = prepared.print(index);
                if index == 0 {
                    assert_eq!(row["sizes"]["mlir_bytes"], expected.len(), "{name}");
                }
                assert_eq!(actual.len(), expected.len(), "{name} repetition {index}");
                let read = |text: &str| {
                    Module::read(text.as_bytes(), &ReadOptions::default())
                        .unwrap()
                        .export_v2(&options)
                        .unwrap()
                };
                assert_eq!(read(&actual), read(expected), "{name} repetition {index}");
            }
        }
    }
}
