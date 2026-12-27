// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Schedule a three-qudit GHZ sequence and a counted loop of echoed gates.

use cudaq_pulse::{BuildResult, DriveLine, LoopMode, NS, Target, Waveform, kernel};
use cudaq_pulse_examples::{ExampleResult, report_kernel_drives, transmon_target};

struct EchoedGate {
    sx: Waveform,
    x: Waveform,
    cr: Waveform,
    inverse_cr: Waveform,
}

#[kernel(helper)]
fn echoed_gate() -> BuildResult<EchoedGate> {
    let x_duration = NS.checked_scale(20.0)?;
    let sigma = NS.checked_scale(5.0)?;
    let beta = NS.checked_scale(0.25)?;
    let cr_duration = NS.checked_scale(100.0)?;
    let cr_width = NS.checked_scale(80.0)?;
    Ok(EchoedGate {
        sx: drag(x_duration.clone(), 0.25, sigma.clone(), beta.clone())?,
        x: drag(x_duration, 0.50, sigma.clone(), beta)?,
        cr: gaussian_square(cr_duration.clone(), 0.05, sigma.clone(), cr_width.clone())?,
        inverse_cr: gaussian_square(cr_duration, -0.05, sigma, cr_width)?,
    })
}

#[kernel(helper)]
fn hadamard(gate: &EchoedGate, line: &mut DriveLine) -> BuildResult<()> {
    // Preserve the phase angles of the Python example.
    shift_phase(line.tone(), 314_159.0 / 100_000.0)?;
    drive(line, gate.sx)?;
    shift_phase(line.tone(), 15_708.0 / 10_000.0)
}

#[kernel(helper)]
fn cnot(gate: &EchoedGate, control: &mut DriveLine, target: &mut DriveLine) -> BuildResult<()> {
    let tone = target.tone();
    drive(target, gate.sx)?;
    drive_with_tone(control, gate.cr, tone)?;
    drive(control, gate.x)?;
    drive_with_tone(control, gate.inverse_cr, tone)?;
    drive(target, gate.sx)
}

#[kernel]
fn ghz_3() -> BuildResult<()> {
    let qudit_0 = qudit(0)?;
    let qudit_1 = qudit(1)?;
    let qudit_2 = qudit(2)?;
    let mut line_0 = drive_line(&qudit_0)?;
    let mut line_1 = drive_line(&qudit_1)?;
    let mut line_2 = drive_line(&qudit_2)?;
    let gate = inline(echoed_gate())?;

    inline(hadamard(&gate, &mut line_0))?;
    sync(&mut line_0, &mut line_1)?;
    inline(cnot(&gate, &mut line_0, &mut line_1))?;
    sync(&mut line_0, &mut line_1, &mut line_2)?;
    inline(cnot(&gate, &mut line_1, &mut line_2))
}

fn check_ghz_3(target: &Target) -> ExampleResult {
    let kernel = ghz_3(target)?;
    report_kernel_drives(
        target,
        &kernel,
        "ghz_3",
        &[],
        &[
            (0, 0, 40),
            (1, 40, 40),
            (0, 80, 200),
            (0, 280, 40),
            (0, 320, 200),
            (1, 520, 40),
            (2, 560, 40),
            (1, 600, 200),
            (1, 800, 40),
            (1, 840, 200),
            (2, 1040, 40),
        ],
    )
}

#[kernel]
fn ghz_n() -> BuildResult<()> {
    let qudit_0 = qudit(0)?;
    let qudit_1 = qudit(1)?;
    let mut line_0 = drive_line(&qudit_0)?;
    let mut line_1 = drive_line(&qudit_1)?;
    let gate = inline(echoed_gate())?;

    inline(hadamard(&gate, &mut line_0))?;
    // The Python example illustrates the loop with the same pair each round.
    repeat(0..4, LoopMode::Recorded, {
        sync(&mut line_0, &mut line_1)?;
        inline(cnot(&gate, &mut line_0, &mut line_1))?;
    })
}

fn check_ghz_n(target: &Target) -> ExampleResult {
    let kernel = ghz_n(target)?;
    let mut expected = vec![(0, 0, 40)];
    for round in 0..4 {
        let start = 40 + round * 520;
        expected.extend([
            (1, start, 40),
            (0, start + 40, 200),
            (0, start + 240, 40),
            (0, start + 280, 200),
            (1, start + 480, 40),
        ]);
    }
    report_kernel_drives(target, &kernel, "ghz_n", &[], &expected)
}

fn main() -> ExampleResult {
    let target = transmon_target()?;
    check_ghz_3(&target)?;
    check_ghz_n(&target)?;
    Ok(())
}
