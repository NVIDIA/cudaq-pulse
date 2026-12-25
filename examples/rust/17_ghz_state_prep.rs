// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Schedule a three-qudit GHZ sequence and a counted loop of echoed gates.

use cudaq_pulse::{BuildResult, DriveLine, KernelBuilder, NS, Target, Waveform};
use cudaq_pulse_examples::{ExampleResult, report_drives, transmon_target};

struct EchoedGate {
    sx: Waveform,
    x: Waveform,
    cr: Waveform,
    inverse_cr: Waveform,
}

impl EchoedGate {
    fn new(kernel: &mut KernelBuilder<'_>) -> ExampleResult<Self> {
        let x_duration = NS.checked_scale(20.0)?;
        let sigma = NS.checked_scale(5.0)?;
        let beta = NS.checked_scale(0.25)?;
        let cr_duration = NS.checked_scale(100.0)?;
        let cr_width = NS.checked_scale(80.0)?;
        Ok(Self {
            sx: kernel.drag(x_duration.clone(), 0.25, sigma.clone(), beta.clone())?,
            x: kernel.drag(x_duration, 0.50, sigma.clone(), beta)?,
            cr: kernel.gaussian_square(
                cr_duration.clone(),
                0.05,
                sigma.clone(),
                cr_width.clone(),
            )?,
            inverse_cr: kernel.gaussian_square(cr_duration, -0.05, sigma, cr_width)?,
        })
    }

    fn hadamard(&self, kernel: &mut KernelBuilder<'_>, line: &mut DriveLine) -> BuildResult<()> {
        // Preserve the phase angles of the Python example.
        kernel.shift_phase(line.tone(), 314_159.0 / 100_000.0)?;
        kernel.drive(line, self.sx)?;
        kernel.shift_phase(line.tone(), 15_708.0 / 10_000.0)
    }

    fn cnot(
        &self,
        kernel: &mut KernelBuilder<'_>,
        control: &mut DriveLine,
        target: &mut DriveLine,
    ) -> BuildResult<()> {
        let tone = target.tone();
        kernel.drive(target, self.sx)?;
        kernel.drive_with_tone(control, self.cr, tone)?;
        kernel.drive(control, self.x)?;
        kernel.drive_with_tone(control, self.inverse_cr, tone)?;
        kernel.drive(target, self.sx)
    }
}

fn ghz_3(target: &Target) -> ExampleResult {
    let mut kernel = KernelBuilder::for_target(target);
    let qudit_0 = kernel.qudit(0)?;
    let qudit_1 = kernel.qudit(1)?;
    let qudit_2 = kernel.qudit(2)?;
    let mut line_0 = kernel.drive_line(&qudit_0)?;
    let mut line_1 = kernel.drive_line(&qudit_1)?;
    let mut line_2 = kernel.drive_line(&qudit_2)?;
    let gate = EchoedGate::new(&mut kernel)?;

    gate.hadamard(&mut kernel, &mut line_0)?;
    kernel.sync(&mut [(&mut line_0).into(), (&mut line_1).into()])?;
    gate.cnot(&mut kernel, &mut line_0, &mut line_1)?;
    kernel.sync(&mut [
        (&mut line_0).into(),
        (&mut line_1).into(),
        (&mut line_2).into(),
    ])?;
    gate.cnot(&mut kernel, &mut line_1, &mut line_2)?;
    report_drives(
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

fn ghz_n(target: &Target) -> ExampleResult {
    let mut kernel = KernelBuilder::for_target(target);
    let qudit_0 = kernel.qudit(0)?;
    let qudit_1 = kernel.qudit(1)?;
    let mut line_0 = kernel.drive_line(&qudit_0)?;
    let mut line_1 = kernel.drive_line(&qudit_1)?;
    let gate = EchoedGate::new(&mut kernel)?;

    gate.hadamard(&mut kernel, &mut line_0)?;
    // The Python example illustrates the loop with the same pair each round.
    kernel.repeat(0, 4, 1, |kernel| {
        kernel.sync(&mut [(&mut line_0).into(), (&mut line_1).into()])?;
        gate.cnot(kernel, &mut line_0, &mut line_1)
    })?;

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
    report_drives(target, &kernel, "ghz_n", &[], &expected)
}

fn main() -> ExampleResult {
    let target = transmon_target()?;
    ghz_3(&target)?;
    ghz_n(&target)?;
    Ok(())
}
