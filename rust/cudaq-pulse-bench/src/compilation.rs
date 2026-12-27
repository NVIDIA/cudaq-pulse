// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cudaq_pulse::{
    BuildResult, ClassicalAnswer, ClassicalArgument, ClassicalBit, ClassicalFunction,
    ClassicalType, CompileOptions, DriveLine, Kernel, LoopMode, Measurement, Schedule, Scheduled,
    Target, compile, kernel,
};
use std::{
    f64::consts::{FRAC_PI_2, PI},
    hint::black_box,
};

use super::retunes;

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
    KeptRetunes,
    KeptRetuneChain,
    KeptPhasesThenRetune,
    KeptRetuneLoops,
    KeptPhaseLoops,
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
            | Self::ConstantToneChains
            | Self::KeptRetunes
            | Self::KeptRetuneChain
            | Self::KeptPhasesThenRetune
            | Self::KeptRetuneLoops
            | Self::KeptPhaseLoops => 5,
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

    /// Load the target and warm the recorder independently of compilation.
    #[cfg(feature = "native-budgets")]
    pub fn prepare_recording(case: CompilationCase) -> Self {
        let prepared = Self {
            case,
            target: case.target(),
        };
        for _ in 0..super::WARMUP {
            black_box(prepared.build());
        }
        prepared
    }

    /// Record the case's batch without invoking the native compiler.
    #[cfg(feature = "native-budgets")]
    pub fn record_batch(&self) {
        for _ in 0..self.case.repetitions() {
            black_box(self.build());
        }
    }

    fn build(&self) -> Kernel<'_> {
        match self.case {
            CompilationCase::FirstCompile | CompilationCase::Bell => bell(&self.target),
            CompilationCase::CnotCr => cnot_cr(&self.target),
            CompilationCase::Qaoa4 => qaoa4(&self.target),
            CompilationCase::Syndrome => syndrome(&self.target),
            CompilationCase::DdCpmg8 => dd_cpmg8(&self.target),
            CompilationCase::VqeHea => vqe_hea(&self.target),
            CompilationCase::ToneList => listed(&self.target),
            CompilationCase::DriftingNest => nest(&self.target),
            CompilationCase::SurfaceD5 => round_(&self.target),
            CompilationCase::CallsSmall => decoded_reset(&self.target),
            CompilationCase::CallsLarge => kernel(&self.target, 256),
            CompilationCase::ArmFirstFetches => resets(&self.target),
            CompilationCase::ConstantToneChains => chains(&self.target),
            CompilationCase::KeptRequests => kept(&self.target),
            CompilationCase::KeptRetunes => retunes::retunes(&self.target),
            CompilationCase::KeptRetuneChain => retunes::retune_chain(&self.target),
            CompilationCase::KeptPhasesThenRetune => retunes::phases_then_retune(&self.target),
            CompilationCase::KeptRetuneLoops => retunes::retune_loops(&self.target),
            CompilationCase::KeptPhaseLoops => retunes::phase_loops(&self.target),
        }
        .expect("record the compilation benchmark")
    }

    fn lower(&self, kernel: &Kernel<'_>) -> Scheduled {
        let schedule = match self.case {
            CompilationCase::DriftingNest
            | CompilationCase::CallsLarge
            | CompilationCase::ConstantToneChains
            | CompilationCase::KeptRetunes
            | CompilationCase::KeptRetuneChain
            | CompilationCase::KeptRetuneLoops
            | CompilationCase::KeptPhaseLoops => Schedule::Asap,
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

    /// Record the input to a sample of the native compiler boundary.
    #[cfg(feature = "count-ffi")]
    pub fn record_counted_input(&self) -> Kernel<'_> {
        self.build()
    }

    /// Compile one recorded input with the native boundary counters enabled.
    #[cfg(feature = "count-ffi")]
    pub fn run_counted_compile(&self, kernel: &Kernel<'_>) {
        black_box(self.lower(kernel));
    }

    pub fn run(&self) {
        for _ in 0..self.case.repetitions() {
            black_box(self.run_one());
        }
    }
}

#[kernel]
fn decoded_reset() -> BuildResult<()> {
    let qudit = qudit(0)?;
    let mut control = drive_line(&qudit)?;
    let mut acquisition = readout_line(&qudit)?;
    let probe = square(1000, 0.05)?;
    let observed = readout(&mut acquisition, probe)?;
    sync(&mut control, &mut acquisition)?;
    let mut decode = ClassicalFunction::new("decode", 200.0);
    decode.args = vec![ClassicalType::Bits(1)];
    decode.results = vec![ClassicalType::Bits(1)];
    let bit = inline(decode_bit(&decode, observed))?;
    if bit {
        let reset = square(40, PI / 20.0)?;
        drive(&mut control, reset)?;
    }
    Ok(())
}

#[kernel(helper)]
fn decode_bit(function: &ClassicalFunction, observed: Measurement) -> BuildResult<ClassicalBit> {
    let mut call = submit_classical(function, &[ClassicalArgument::Measurements(&[observed])])?;
    let decoded = wait_classical(&mut call, None)?;
    let ClassicalAnswer::Bit(bit) = decoded.answers[0] else {
        unreachable!("the decoder returns one bit");
    };
    Ok(bit)
}

#[kernel]
fn kept() -> BuildResult<()> {
    let qudit = qudit(0)?;
    let mut control = drive_line(&qudit)?;
    let mut acquisition = readout_line(&qudit)?;
    let mut ask = ClassicalFunction::new("perf_gate_ask", 10.0);
    ask.args = vec![ClassicalType::Bits(1)];
    ask.results = vec![ClassicalType::Bits(1)];
    repeat(0..100, LoopMode::Recorded, {
        let observed = readout(&mut acquisition, square(8, 0.05)?)?;
        if observed {
            repeat(0..7, LoopMode::Recorded, {
                let observed = readout(&mut acquisition, square(16, 0.05)?)?;
                let mut call =
                    submit_classical(&ask, &[ClassicalArgument::Measurements(&[observed])])?;
                let decoded = wait_classical(&mut call, None)?;
                let ClassicalAnswer::Bit(bit) = decoded.answers[0] else {
                    unreachable!("the decoder returns one bit");
                };
                if bit {
                    drive(&mut control, square(20, 0.1)?)?;
                }
            })?;
        } else {
            let observed = readout(&mut acquisition, square(16, 0.05)?)?;
            let mut call = submit_classical(&ask, &[ClassicalArgument::Measurements(&[observed])])?;
            let decoded = wait_classical(&mut call, None)?;
            let ClassicalAnswer::Bit(bit) = decoded.answers[0] else {
                unreachable!("the decoder returns one bit");
            };
            if bit {
                drive(&mut control, square(8, 0.2)?)?;
            }
        }
    })
}

#[cudaq_pulse::kernel]
pub(super) fn kernel(count: usize) -> BuildResult<()> {
    let functions = [0, 1, 2, 3].map(|link| {
        let mut function = ClassicalFunction::new(format!("f{link}"), 20.0);
        function.link = link;
        function.args = vec![ClassicalType::F64];
        function.results = vec![ClassicalType::F64];
        function
    });
    let qudit = qudit(0)?;
    let mut drive_line = drive_line(&qudit)?;
    for round in 0..count {
        let mut call = submit_classical(
            &functions[round % functions.len()],
            &[ClassicalArgument::Numbers(&[0.1.into()])],
        )?;
        let reply = wait_classical(&mut call, None)?;
        let ClassicalAnswer::Number(amplitude) = &reply.answers[0] else {
            unreachable!("each request returns one number");
        };
        let waveform = square(8, amplitude.clone())?;
        drive(&mut drive_line, waveform)?;
    }
    Ok(())
}

#[kernel]
fn resets() -> BuildResult<()> {
    for index in 0..64 {
        let qudit = qudit(index)?;
        let mut acquisition = readout_line(&qudit)?;
        let probe = square(64, 0.05)?;
        let observed = readout(&mut acquisition, probe)?;
        if observed {
            let mut control = drive_line(&qudit)?;
            let reset = square(16, 0.1)?;
            drive(&mut control, reset)?;
        }
    }
    Ok(())
}

#[kernel]
fn chains() -> BuildResult<()> {
    let qudit = qudit(0)?;
    let mut control = drive_line(&qudit)?;
    for _ in 0..100 {
        for _ in 0..8 {
            shift_phase(control.tone(), 0.1)?;
        }
        let pulse = square(16, 0.1)?;
        drive(&mut control, pulse)?;
    }
    Ok(())
}

#[kernel]
fn bell() -> BuildResult<()> {
    let q0 = qudit(0)?;
    let q1 = qudit(1)?;
    let mut d0 = drive_line(&q0)?;
    let mut d1 = drive_line(&q1)?;
    shift_phase(d0.tone(), FRAC_PI_2)?;
    let sx = drag(40, 0.25, 10.0, 0.5)?;
    drive(&mut d0, sx)?;
    shift_phase(d0.tone(), FRAC_PI_2)?;
    sync(&mut d0, &mut d1)?;
    drive(&mut d1, sx)?;
    let cr = gaussian(200, 0.10, 50.0)?;
    drive_with_tone(&mut d0, cr, d1.tone())?;
    let x = square(40, 0.047)?;
    drive(&mut d0, x)?;
    let cr_negative = gaussian(200, -0.10, 50.0)?;
    drive_with_tone(&mut d0, cr_negative, d1.tone())?;
    drive(&mut d1, sx)
}

#[kernel]
fn cnot_cr() -> BuildResult<()> {
    let q0 = qudit(0)?;
    let q1 = qudit(1)?;
    let mut control = drive_line(&q0)?;
    let mut target = drive_line(&q1)?;
    sync(&mut control, &mut target)?;
    let sx = drag(40, 0.025, 10.0, 0.5)?;
    let cr = gaussian(200, 0.10, 50.0)?;
    let cr_negative = gaussian(200, -0.10, 50.0)?;
    let x = square(40, 0.047)?;
    drive(&mut target, sx)?;
    drive_with_tone(&mut control, cr, target.tone())?;
    drive(&mut control, x)?;
    drive_with_tone(&mut control, cr_negative, target.tone())?;
    drive(&mut target, sx)
}

#[kernel(helper)]
fn echoed_cross_resonance(control: &mut DriveLine, target: &mut DriveLine) -> BuildResult<()> {
    sync(&mut *control, &mut *target)?;
    let sx = drag(40, 0.025, 10.0, 0.5)?;
    drive(target, sx)?;
    let cr = gaussian(200, 0.10, 50.0)?;
    drive_with_tone(control, cr, target.tone())?;
    let x = square(40, 0.047)?;
    drive(control, x)?;
    let cr_negative = gaussian(200, -0.10, 50.0)?;
    drive_with_tone(control, cr_negative, target.tone())?;
    let sx = drag(40, 0.025, 10.0, 0.5)?;
    drive(target, sx)
}

#[kernel]
fn qaoa4() -> BuildResult<()> {
    let [mut d0, mut d1, mut d2, mut d3] = inline(four_drive_lines())?;
    inline(echoed_cross_resonance(&mut d0, &mut d1))?;
    shift_phase(d1.tone(), 0.6)?;
    inline(echoed_cross_resonance(&mut d1, &mut d2))?;
    shift_phase(d2.tone(), 0.6)?;
    inline(echoed_cross_resonance(&mut d2, &mut d3))?;
    shift_phase(d3.tone(), 0.6)?;
    inline(echoed_cross_resonance(&mut d3, &mut d0))?;
    shift_phase(d0.tone(), 0.6)
}

#[kernel(helper)]
fn four_drive_lines() -> BuildResult<[DriveLine; 4]> {
    let q0 = qudit(0)?;
    let q1 = qudit(1)?;
    let q2 = qudit(2)?;
    let q3 = qudit(3)?;
    Ok([
        drive_line(&q0)?,
        drive_line(&q1)?,
        drive_line(&q2)?,
        drive_line(&q3)?,
    ])
}

#[kernel]
fn syndrome() -> BuildResult<()> {
    let q0 = qudit(0)?;
    let q1 = qudit(1)?;
    let q2 = qudit(2)?;
    let q3 = qudit(3)?;
    let q4 = qudit(4)?;
    let mut ancilla = drive_line(&q0)?;
    let mut data = [
        drive_line(&q1)?,
        drive_line(&q2)?,
        drive_line(&q3)?,
        drive_line(&q4)?,
    ];
    let sx = drag(40, 0.25, 10.0, 0.5)?;
    let tone = ancilla.tone();
    shift_phase(tone, FRAC_PI_2)?;
    drive(&mut ancilla, sx)?;
    shift_phase(tone, FRAC_PI_2)?;
    for target in &mut data {
        inline(echoed_cross_resonance(&mut ancilla, target))?;
    }
    Ok(())
}

#[kernel]
fn dd_cpmg8() -> BuildResult<()> {
    let q0 = qudit(0)?;
    let mut control = drive_line(&q0)?;
    let envelope = square(40, 0.047)?;
    wait(&mut control, 100)?;
    repeat(0..8, LoopMode::Recorded, {
        drive(&mut control, envelope)?;
        wait(&mut control, 200)?;
    })
}

#[kernel]
fn vqe_hea() -> BuildResult<()> {
    let mut lines = inline(four_drive_lines())?;
    let sx = drag(40, 0.25, 10.0, 0.5)?;
    for (line, theta) in lines.iter_mut().zip([0.3, 0.5, 0.7, 0.9]) {
        let tone = line.tone();
        shift_phase(tone, -FRAC_PI_2)?;
        drive(line, sx)?;
        shift_phase(tone, theta)?;
        drive(line, sx)?;
        shift_phase(tone, FRAC_PI_2)?;
    }
    let [d0, d1, d2, d3] = &mut lines;
    inline(echoed_cross_resonance(d0, d1))?;
    inline(echoed_cross_resonance(d1, d2))?;
    inline(echoed_cross_resonance(d2, d3))
}

#[kernel]
fn listed() -> BuildResult<()> {
    let q0 = qudit(0)?;
    let q1 = qudit(1)?;
    let mut d0 = drive_line(&q0)?;
    let mut d1 = drive_line(&q1)?;
    set_frequency(d0.tone(), 5.0e9)?;
    set_frequency(d1.tone(), 5.1e9)?;
    let envelope = square(40, 0.047)?;
    repeat(0..64, LoopMode::Recorded, {
        drive(&mut d0, envelope)?;
        drive(&mut d1, envelope)?;
    })
}

#[kernel]
fn nest() -> BuildResult<()> {
    let q0 = qudit(0)?;
    let q1 = qudit(1)?;
    let mut control = drive_line(&q1)?;
    let mut probe = readout_line(&q0)?;
    let _ = repeat_measurement(0..10, "m", {
        wait(&mut control, 600)?;
        let last = repeat_measurement(0..1000, "m", {
            let envelope = square(40, 0.05)?;
            let outcome = readout(&mut probe, envelope)?;
            if outcome {
                let envelope = square(10, 0.1)?;
                drive(&mut control, envelope)?;
            }
            outcome
        })?;
        last.expect("the inner benchmark loop has a measurement")
    })?;
    Ok(())
}

#[kernel]
fn round_() -> BuildResult<()> {
    const DISTANCE: usize = 5;
    const DATA_COUNT: usize = DISTANCE * DISTANCE;
    const SIDE: usize = DISTANCE - 1;
    const INTERIOR: usize = SIDE * SIDE;
    const ANCILLA_COUNT: usize = INTERIOR + 2 * SIDE;

    let mut qudits = Vec::with_capacity(DATA_COUNT + ANCILLA_COUNT);
    for carrier in 0..(DATA_COUNT + ANCILLA_COUNT) as i64 {
        qudits.push(qudit(carrier)?);
    }
    let mut lines = Vec::with_capacity(qudits.len());
    for qudit in &qudits {
        lines.push(drive_line(qudit)?);
    }
    let (data, ancillas) = lines.split_at_mut(DATA_COUNT);
    let h = drag(40, 0.25, 10.0, 0.5)?;
    let cr_positive = gaussian(160, 0.12, 40.0)?;
    let cr_negative = gaussian(160, -0.12, 40.0)?;
    for (index, ancilla) in ancillas.iter_mut().enumerate() {
        let (row, column) = if index < INTERIOR {
            ((index / SIDE) as isize, index % SIDE)
        } else {
            (-1, index - INTERIOR)
        };
        drive(ancilla, h)?;
        for row_offset in 0..2 {
            for column_offset in 0..2 {
                let row = row + row_offset;
                let column = column + column_offset;
                if (0..DISTANCE as isize).contains(&row) && column < DISTANCE {
                    let target = &mut data[row as usize * DISTANCE + column];
                    sync(&mut *ancilla, &mut *target)?;
                    drive_with_tone(ancilla, cr_positive, target.tone())?;
                    drive_with_tone(ancilla, cr_negative, target.tone())?;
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
            ("compile_kept_retunes", CompilationCase::KeptRetunes),
            (
                "compile_kept_retune_chain",
                CompilationCase::KeptRetuneChain,
            ),
            (
                "compile_kept_phases_then_retune",
                CompilationCase::KeptPhasesThenRetune,
            ),
            (
                "compile_kept_retune_loops",
                CompilationCase::KeptRetuneLoops,
            ),
            ("compile_kept_phase_loops", CompilationCase::KeptPhaseLoops),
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
