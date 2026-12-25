// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cudaq_pulse::{
    BuildResult, CompileOptions, DriveLine, Kernel, KernelBuilder, Scheduled, Target, compile,
};
use std::{f64::consts::FRAC_PI_2, hint::black_box};

#[derive(Clone, Copy, Debug)]
pub enum CompilationCase {
    FirstCompile,
    Bell,
    CnotCr,
    Qaoa4,
}

impl CompilationCase {
    pub const fn repetitions(self) -> usize {
        match self {
            Self::FirstCompile => 1,
            Self::Bell | Self::CnotCr => 10,
            Self::Qaoa4 => 5,
        }
    }
}

/// Rebuild and compile one program on each iteration, using the shared target.
pub struct PreparedCompilation {
    case: CompilationCase,
    target: Target,
}

impl PreparedCompilation {
    pub fn new(case: CompilationCase) -> Self {
        let target = Target::from_json(super::TARGET).expect("load the Python gate's target");
        let prepared = Self { case, target };
        if !matches!(case, CompilationCase::FirstCompile) {
            for _ in 0..super::WARMUP {
                black_box(prepared.run_one());
            }
        }
        prepared
    }

    fn build(&self) -> Kernel<'_> {
        match self.case {
            CompilationCase::FirstCompile | CompilationCase::Bell => {
                Kernel::new("bell", &self.target, bell)
            }
            CompilationCase::CnotCr => Kernel::new("cnot_cr", &self.target, cnot_cr),
            CompilationCase::Qaoa4 => Kernel::new("qaoa4", &self.target, qaoa4),
        }
        .expect("record the compilation benchmark")
    }

    fn lower(kernel: &Kernel<'_>) -> Scheduled {
        compile(kernel, &CompileOptions::default())
            .expect("compile the benchmark kernel")
            .lower(&[])
            .expect("lower the benchmark kernel")
    }

    fn run_one(&self) -> Scheduled {
        Self::lower(&self.build())
    }

    pub fn run(&self) {
        for _ in 0..self.case.repetitions() {
            black_box(self.run_one());
        }
    }
}

fn bell(builder: &mut KernelBuilder<'_>) -> BuildResult<()> {
    let q0 = builder.qudit(0)?;
    let q1 = builder.qudit(1)?;
    let mut d0 = builder.drive_line(&q0)?;
    let mut d1 = builder.drive_line(&q1)?;
    builder.shift_phase(d0.tone(), FRAC_PI_2)?;
    let sx = builder.drag(40, 0.25, 10.0, 0.5)?;
    builder.drive(&mut d0, sx)?;
    builder.shift_phase(d0.tone(), FRAC_PI_2)?;
    builder.sync(&mut [(&mut d0).into(), (&mut d1).into()])?;
    builder.drive(&mut d1, sx)?;
    let cr = builder.gaussian(200, 0.10, 50.0)?;
    builder.drive_with_tone(&mut d0, cr, d1.tone())?;
    let x = builder.square(40, 0.047)?;
    builder.drive(&mut d0, x)?;
    let cr_negative = builder.gaussian(200, -0.10, 50.0)?;
    builder.drive_with_tone(&mut d0, cr_negative, d1.tone())?;
    builder.drive(&mut d1, sx)
}

fn cnot_cr(builder: &mut KernelBuilder<'_>) -> BuildResult<()> {
    let q0 = builder.qudit(0)?;
    let q1 = builder.qudit(1)?;
    let mut control = builder.drive_line(&q0)?;
    let mut target = builder.drive_line(&q1)?;
    builder.sync(&mut [(&mut control).into(), (&mut target).into()])?;
    let sx = builder.drag(40, 0.025, 10.0, 0.5)?;
    let cr = builder.gaussian(200, 0.10, 50.0)?;
    let cr_negative = builder.gaussian(200, -0.10, 50.0)?;
    let x = builder.square(40, 0.047)?;
    builder.drive(&mut target, sx)?;
    builder.drive_with_tone(&mut control, cr, target.tone())?;
    builder.drive(&mut control, x)?;
    builder.drive_with_tone(&mut control, cr_negative, target.tone())?;
    builder.drive(&mut target, sx)
}

fn qaoa_edge(
    builder: &mut KernelBuilder<'_>,
    control: &mut DriveLine,
    target: &mut DriveLine,
) -> BuildResult<()> {
    builder.sync(&mut [(&mut *control).into(), (&mut *target).into()])?;
    let sx = builder.drag(40, 0.025, 10.0, 0.5)?;
    builder.drive(target, sx)?;
    let cr = builder.gaussian(200, 0.10, 50.0)?;
    builder.drive_with_tone(control, cr, target.tone())?;
    let x = builder.square(40, 0.047)?;
    builder.drive(control, x)?;
    let cr_negative = builder.gaussian(200, -0.10, 50.0)?;
    builder.drive_with_tone(control, cr_negative, target.tone())?;
    let sx = builder.drag(40, 0.025, 10.0, 0.5)?;
    builder.drive(target, sx)?;
    builder.shift_phase(target.tone(), 0.6)
}

fn qaoa4(builder: &mut KernelBuilder<'_>) -> BuildResult<()> {
    let q0 = builder.qudit(0)?;
    let q1 = builder.qudit(1)?;
    let q2 = builder.qudit(2)?;
    let q3 = builder.qudit(3)?;
    let mut d0 = builder.drive_line(&q0)?;
    let mut d1 = builder.drive_line(&q1)?;
    let mut d2 = builder.drive_line(&q2)?;
    let mut d3 = builder.drive_line(&q3)?;
    qaoa_edge(builder, &mut d0, &mut d1)?;
    qaoa_edge(builder, &mut d1, &mut d2)?;
    qaoa_edge(builder, &mut d2, &mut d3)?;
    qaoa_edge(builder, &mut d3, &mut d0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use cudaq_pulse::export::ExportOptions;
    use serde_json::Value;
    use std::mem::size_of_val;

    #[test]
    fn compile_matches_python_packed_and_program_sizes() {
        let reference: Value =
            serde_json::from_str(include_str!("../fixtures/compile.json")).unwrap();
        for (name, case) in [
            ("first_compile", CompilationCase::FirstCompile),
            ("compile_bell", CompilationCase::Bell),
            ("compile_cnot_cr", CompilationCase::CnotCr),
            ("compile_qaoa4", CompilationCase::Qaoa4),
        ] {
            let target = Target::from_json(crate::TARGET).unwrap();
            let prepared = PreparedCompilation { case, target };
            let kernel = prepared.build();
            let scheduled = PreparedCompilation::lower(&kernel);
            let row = &reference[name];
            assert_eq!(row["repetitions"], case.repetitions(), "{name}");
            assert_eq!(
                row["sizes"]["packed_bytes"],
                size_of_val(kernel.packed_words()),
                "{name}"
            );
            assert_eq!(
                row["sizes"]["op_count"],
                scheduled.metrics().op_count,
                "{name}"
            );
            let options = ExportOptions::new("perf-gate", &prepared.target);
            let bytes = scheduled.export_v2(&options).unwrap();
            let exported = std::str::from_utf8(&bytes).unwrap();
            assert_eq!(row["export"].as_str().unwrap(), exported, "{name}");
        }
    }
}
