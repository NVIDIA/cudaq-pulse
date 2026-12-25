// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cudaq_pulse::{
    BuildResult, ClassicalAnswer, ClassicalArgument, ClassicalBit, ClassicalFunction,
    ClassicalType, CompileOptions, DriveLine, Kernel, KernelBuilder, Measurement, ReadoutLine,
    Schedule, Scheduled, Target, compile,
};
use std::{
    f64::consts::{FRAC_PI_2, PI},
    hint::black_box,
};

#[derive(Clone, Copy, Debug)]
pub enum CompilationCase {
    FirstCompile,
    Bell,
    CnotCr,
    Qaoa4,
    Syndrome,
    DdCpmg8,
    VqeHea,
    ToneList,
    DriftingNest,
    SurfaceD5,
    CallsSmall,
    CallsLarge,
    ArmFirstFetches,
    ConstantToneChains,
    KeptRequests,
}

impl CompilationCase {
    pub const fn repetitions(self) -> usize {
        match self {
            Self::FirstCompile | Self::SurfaceD5 | Self::CallsLarge | Self::KeptRequests => 1,
            Self::Bell | Self::CnotCr | Self::DdCpmg8 => 10,
            Self::Qaoa4
            | Self::Syndrome
            | Self::VqeHea
            | Self::ToneList
            | Self::DriftingNest
            | Self::CallsSmall
            | Self::ArmFirstFetches
            | Self::ConstantToneChains => 5,
        }
    }

    fn target(self) -> Target {
        let source = match self {
            Self::KeptRequests => include_str!("../fixtures/kept-requests-target.json"),
            _ => super::TARGET,
        };
        Target::from_json(source).expect("load the Python gate's target")
    }
}

/// Rebuild and compile one program on each iteration, using the shared target.
pub struct PreparedCompilation {
    case: CompilationCase,
    target: Target,
}

impl PreparedCompilation {
    pub fn new(case: CompilationCase) -> Self {
        let target = case.target();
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
            CompilationCase::Syndrome => Kernel::new("syndrome", &self.target, syndrome),
            CompilationCase::DdCpmg8 => Kernel::new("dd_cpmg8", &self.target, dd_cpmg8),
            CompilationCase::VqeHea => Kernel::new("vqe_hea", &self.target, vqe_hea),
            CompilationCase::ToneList => Kernel::new("listed", &self.target, tone_list),
            CompilationCase::DriftingNest => Kernel::new("nest", &self.target, drifting_nest),
            CompilationCase::SurfaceD5 => Kernel::new("round_", &self.target, surface_d5),
            CompilationCase::CallsSmall => Kernel::new("decoded_reset", &self.target, calls_small),
            CompilationCase::CallsLarge => Kernel::new("kernel", &self.target, calls_large),
            CompilationCase::ArmFirstFetches => {
                Kernel::new("resets", &self.target, arm_first_fetches)
            }
            CompilationCase::ConstantToneChains => {
                Kernel::new("chains", &self.target, constant_tone_chains)
            }
            CompilationCase::KeptRequests => Kernel::new("kept", &self.target, kept_requests),
        }
        .expect("record the compilation benchmark")
    }

    fn lower(&self, kernel: &Kernel<'_>) -> Scheduled {
        let schedule = match self.case {
            CompilationCase::DriftingNest
            | CompilationCase::CallsLarge
            | CompilationCase::ConstantToneChains => Schedule::Asap,
            _ => Schedule::Alap,
        };
        compile(
            kernel,
            &CompileOptions {
                schedule,
                ..CompileOptions::default()
            },
        )
        .expect("compile the benchmark kernel")
        .lower(&[])
        .expect("lower the benchmark kernel")
    }

    fn run_one(&self) -> Scheduled {
        self.lower(&self.build())
    }

    pub fn run(&self) {
        for _ in 0..self.case.repetitions() {
            black_box(self.run_one());
        }
    }
}

fn calls_small(builder: &mut KernelBuilder<'_>) -> BuildResult<()> {
    let qudit = builder.qudit(0)?;
    let mut drive = builder.drive_line(&qudit)?;
    let mut readout = builder.readout_line(&qudit)?;
    let probe = builder.square(1000, 0.05)?;
    let observed = builder.readout(&mut readout, probe)?;
    builder.sync(&mut [(&mut drive).into(), (&mut readout).into()])?;
    let mut decode = ClassicalFunction::new("decode", 200.0);
    decode.args = vec![ClassicalType::Bits(1)];
    decode.results = vec![ClassicalType::Bits(1)];
    let bit = decode_bit(builder, &decode, observed)?;
    builder.if_(bit, |builder, then_arm| {
        if then_arm {
            let reset = builder.square(40, PI / 20.0)?;
            builder.drive(&mut drive, reset)?;
        }
        Ok(())
    })
}

fn decode_bit(
    builder: &mut KernelBuilder<'_>,
    function: &ClassicalFunction,
    observed: Measurement,
) -> BuildResult<ClassicalBit> {
    let mut call =
        builder.submit_classical(function, &[ClassicalArgument::Measurements(&[observed])])?;
    let decoded = builder.wait_classical(&mut call, None)?;
    let ClassicalAnswer::Bit(bit) = decoded.answers[0] else {
        unreachable!("the decoder returns one bit");
    };
    Ok(bit)
}

fn conditional_drive(
    builder: &mut KernelBuilder<'_>,
    function: &ClassicalFunction,
    drive: &mut DriveLine,
    readout: &mut ReadoutLine,
    length: i64,
    amplitude: f64,
) -> BuildResult<()> {
    let probe = builder.square(16, 0.05)?;
    let observed = builder.readout(readout, probe)?;
    let bit = decode_bit(builder, function, observed)?;
    builder.if_(bit, |builder, then_arm| {
        if then_arm {
            let square = builder.square(length, amplitude)?;
            builder.drive(drive, square)?;
        }
        Ok(())
    })
}

fn kept_requests(builder: &mut KernelBuilder<'_>) -> BuildResult<()> {
    let qudit = builder.qudit(0)?;
    let mut drive = builder.drive_line(&qudit)?;
    let mut readout = builder.readout_line(&qudit)?;
    let mut ask = ClassicalFunction::new("perf_gate_ask", 10.0);
    ask.args = vec![ClassicalType::Bits(1)];
    ask.results = vec![ClassicalType::Bits(1)];
    builder.repeat(0, 100, 1, |builder| {
        let probe = builder.square(8, 0.05)?;
        let observed = builder.readout(&mut readout, probe)?;
        builder.if_(observed, |builder, then_arm| {
            if then_arm {
                builder.repeat(0, 7, 1, |builder| {
                    conditional_drive(builder, &ask, &mut drive, &mut readout, 20, 0.1)
                })
            } else {
                conditional_drive(builder, &ask, &mut drive, &mut readout, 8, 0.2)
            }
        })
    })
}

fn calls_large(builder: &mut KernelBuilder<'_>) -> BuildResult<()> {
    classical_rounds(builder, 256)
}

pub(super) fn classical_rounds(builder: &mut KernelBuilder<'_>, count: usize) -> BuildResult<()> {
    let functions = [0, 1, 2, 3].map(|link| {
        let mut function = ClassicalFunction::new(format!("f{link}"), 20.0);
        function.link = link;
        function.args = vec![ClassicalType::F64];
        function.results = vec![ClassicalType::F64];
        function
    });
    let qudit = builder.qudit(0)?;
    let mut drive = builder.drive_line(&qudit)?;
    for round in 0..count {
        let mut call = builder.submit_classical(
            &functions[round % functions.len()],
            &[ClassicalArgument::Numbers(&[0.1.into()])],
        )?;
        let reply = builder.wait_classical(&mut call, None)?;
        let ClassicalAnswer::Number(amplitude) = &reply.answers[0] else {
            unreachable!("each request returns one number");
        };
        let square = builder.square(8, amplitude.clone())?;
        builder.drive(&mut drive, square)?;
    }
    Ok(())
}

fn arm_first_fetches(builder: &mut KernelBuilder<'_>) -> BuildResult<()> {
    for index in 0..64 {
        let qudit = builder.qudit(index)?;
        let mut readout = builder.readout_line(&qudit)?;
        let probe = builder.square(64, 0.05)?;
        let observed = builder.readout(&mut readout, probe)?;
        builder.if_(observed, |builder, then_arm| {
            if then_arm {
                let mut drive = builder.drive_line(&qudit)?;
                let reset = builder.square(16, 0.1)?;
                builder.drive(&mut drive, reset)?;
            }
            Ok(())
        })?;
    }
    Ok(())
}

fn constant_tone_chains(builder: &mut KernelBuilder<'_>) -> BuildResult<()> {
    let qudit = builder.qudit(0)?;
    let mut drive = builder.drive_line(&qudit)?;
    for _ in 0..100 {
        for _ in 0..8 {
            builder.shift_phase(drive.tone(), 0.1)?;
        }
        let pulse = builder.square(16, 0.1)?;
        builder.drive(&mut drive, pulse)?;
    }
    Ok(())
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

fn echoed_cross_resonance(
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
    builder.drive(target, sx)
}

fn qaoa4(builder: &mut KernelBuilder<'_>) -> BuildResult<()> {
    let [mut d0, mut d1, mut d2, mut d3] = four_drive_lines(builder)?;
    echoed_cross_resonance(builder, &mut d0, &mut d1)?;
    builder.shift_phase(d1.tone(), 0.6)?;
    echoed_cross_resonance(builder, &mut d1, &mut d2)?;
    builder.shift_phase(d2.tone(), 0.6)?;
    echoed_cross_resonance(builder, &mut d2, &mut d3)?;
    builder.shift_phase(d3.tone(), 0.6)?;
    echoed_cross_resonance(builder, &mut d3, &mut d0)?;
    builder.shift_phase(d0.tone(), 0.6)
}

fn four_drive_lines(builder: &mut KernelBuilder<'_>) -> BuildResult<[DriveLine; 4]> {
    let q0 = builder.qudit(0)?;
    let q1 = builder.qudit(1)?;
    let q2 = builder.qudit(2)?;
    let q3 = builder.qudit(3)?;
    Ok([
        builder.drive_line(&q0)?,
        builder.drive_line(&q1)?,
        builder.drive_line(&q2)?,
        builder.drive_line(&q3)?,
    ])
}

fn syndrome(builder: &mut KernelBuilder<'_>) -> BuildResult<()> {
    let q0 = builder.qudit(0)?;
    let q1 = builder.qudit(1)?;
    let q2 = builder.qudit(2)?;
    let q3 = builder.qudit(3)?;
    let q4 = builder.qudit(4)?;
    let mut ancilla = builder.drive_line(&q0)?;
    let mut data = [
        builder.drive_line(&q1)?,
        builder.drive_line(&q2)?,
        builder.drive_line(&q3)?,
        builder.drive_line(&q4)?,
    ];
    let sx = builder.drag(40, 0.25, 10.0, 0.5)?;
    let tone = ancilla.tone();
    builder.shift_phase(tone, FRAC_PI_2)?;
    builder.drive(&mut ancilla, sx)?;
    builder.shift_phase(tone, FRAC_PI_2)?;
    for target in &mut data {
        echoed_cross_resonance(builder, &mut ancilla, target)?;
    }
    Ok(())
}

fn dd_cpmg8(builder: &mut KernelBuilder<'_>) -> BuildResult<()> {
    let q0 = builder.qudit(0)?;
    let mut drive = builder.drive_line(&q0)?;
    let envelope = builder.square(40, 0.047)?;
    builder.wait(&mut drive, 100)?;
    builder.repeat(0, 8, 1, |builder| {
        builder.drive(&mut drive, envelope)?;
        builder.wait(&mut drive, 200)
    })
}

fn vqe_hea(builder: &mut KernelBuilder<'_>) -> BuildResult<()> {
    let mut lines = four_drive_lines(builder)?;
    let sx = builder.drag(40, 0.25, 10.0, 0.5)?;
    for (line, theta) in lines.iter_mut().zip([0.3, 0.5, 0.7, 0.9]) {
        let tone = line.tone();
        builder.shift_phase(tone, -FRAC_PI_2)?;
        builder.drive(line, sx)?;
        builder.shift_phase(tone, theta)?;
        builder.drive(line, sx)?;
        builder.shift_phase(tone, FRAC_PI_2)?;
    }
    let [d0, d1, d2, d3] = &mut lines;
    echoed_cross_resonance(builder, d0, d1)?;
    echoed_cross_resonance(builder, d1, d2)?;
    echoed_cross_resonance(builder, d2, d3)
}

fn tone_list(builder: &mut KernelBuilder<'_>) -> BuildResult<()> {
    let q0 = builder.qudit(0)?;
    let q1 = builder.qudit(1)?;
    let mut d0 = builder.drive_line(&q0)?;
    let mut d1 = builder.drive_line(&q1)?;
    builder.set_frequency(d0.tone(), 5.0e9)?;
    builder.set_frequency(d1.tone(), 5.1e9)?;
    let envelope = builder.square(40, 0.047)?;
    builder.repeat(0, 64, 1, |builder| {
        builder.drive(&mut d0, envelope)?;
        builder.drive(&mut d1, envelope)
    })
}

fn drifting_nest(builder: &mut KernelBuilder<'_>) -> BuildResult<()> {
    let q0 = builder.qudit(0)?;
    let q1 = builder.qudit(1)?;
    let mut drive = builder.drive_line(&q1)?;
    let mut probe = builder.readout_line(&q0)?;
    builder.repeat_named_measurement(0, 10, 1, "m", |builder| {
        builder.wait(&mut drive, 600)?;
        let last = builder.repeat_named_measurement(0, 1000, 1, "m", |builder| {
            let envelope = builder.square(40, 0.05)?;
            let outcome = builder.readout(&mut probe, envelope)?;
            builder.if_(outcome, |builder, then_arm| {
                if then_arm {
                    let envelope = builder.square(10, 0.1)?;
                    builder.drive(&mut drive, envelope)?;
                }
                Ok(())
            })?;
            Ok(outcome)
        })?;
        Ok(last.expect("the inner benchmark loop has a measurement"))
    })?;
    Ok(())
}

fn surface_d5(builder: &mut KernelBuilder<'_>) -> BuildResult<()> {
    const DISTANCE: usize = 5;
    const DATA_COUNT: usize = DISTANCE * DISTANCE;
    const SIDE: usize = DISTANCE - 1;
    const INTERIOR: usize = SIDE * SIDE;
    const ANCILLA_COUNT: usize = INTERIOR + 2 * SIDE;

    let qudits = (0..(DATA_COUNT + ANCILLA_COUNT) as i64)
        .map(|carrier| builder.qudit(carrier))
        .collect::<BuildResult<Vec<_>>>()?;
    let mut lines = qudits
        .iter()
        .map(|qudit| builder.drive_line(qudit))
        .collect::<BuildResult<Vec<_>>>()?;
    let (data, ancillas) = lines.split_at_mut(DATA_COUNT);
    let h = builder.drag(40, 0.25, 10.0, 0.5)?;
    let cr_positive = builder.gaussian(160, 0.12, 40.0)?;
    let cr_negative = builder.gaussian(160, -0.12, 40.0)?;
    for (index, ancilla) in ancillas.iter_mut().enumerate() {
        let (row, column) = if index < INTERIOR {
            ((index / SIDE) as isize, index % SIDE)
        } else {
            (-1, index - INTERIOR)
        };
        builder.drive(ancilla, h)?;
        for row_offset in 0..2 {
            for column_offset in 0..2 {
                let row = row + row_offset;
                let column = column + column_offset;
                if (0..DISTANCE as isize).contains(&row) && column < DISTANCE {
                    let target = &mut data[row as usize * DISTANCE + column];
                    builder.sync(&mut [(&mut *ancilla).into(), (&mut *target).into()])?;
                    builder.drive_with_tone(ancilla, cr_positive, target.tone())?;
                    builder.drive_with_tone(ancilla, cr_negative, target.tone())?;
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use cudaq_pulse::export::ExportOptions;
    use serde_json::Value;
    use sha2::{Digest, Sha256};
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
            ("compile_syndrome", CompilationCase::Syndrome),
            ("compile_dd_cpmg8", CompilationCase::DdCpmg8),
            ("compile_vqe_hea", CompilationCase::VqeHea),
            ("compile_tone_list", CompilationCase::ToneList),
            ("compile_drifting_nest", CompilationCase::DriftingNest),
            ("compile_surface_d5", CompilationCase::SurfaceD5),
            ("compile_calls_small", CompilationCase::CallsSmall),
            ("compile_calls_large", CompilationCase::CallsLarge),
            (
                "compile_arm_first_fetches",
                CompilationCase::ArmFirstFetches,
            ),
            (
                "compile_constant_tone_chains",
                CompilationCase::ConstantToneChains,
            ),
            ("compile_kept_requests", CompilationCase::KeptRequests),
        ] {
            let target = case.target();
            let prepared = PreparedCompilation { case, target };
            let kernel = prepared.build();
            let scheduled = prepared.lower(&kernel);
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
            if let Some(expected) = row["export"].as_str() {
                let exported = std::str::from_utf8(&bytes).unwrap();
                assert_eq!(expected, exported, "{name}");
            } else {
                let digest = format!("{:x}", Sha256::digest(bytes));
                assert_eq!(row["export_sha256"], digest, "{name}");
            }
        }
    }
}
