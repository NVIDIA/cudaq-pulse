// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cudaq_pulse::{BuildResult, Gate, Kernel, Target, kernel};

/// Prepare a superposition, measure it, and correct the excited branch.
#[kernel]
fn active_reset() -> BuildResult<()> {
    let qubit = qudit(0)?;
    let mut control = drive_line(&qubit)?;
    let mut detector = readout_line(&qubit)?;
    let prepare = drive_calibration(&control, Gate::X90, [0, 1])?;
    let correction = drive_calibration(&control, Gate::X, [0, 1])?;
    let discrimination = readout_calibration(&detector, [0, 1])?;

    drive_calibrated(&mut control, prepare)?;
    sync(&mut control, &mut detector)?;
    let measured = readout_calibrated(&mut detector, discrimination)?;
    sync(&mut control, &mut detector)?;
    if measured {
        drive_calibrated(&mut control, correction)?;
    }
    sync(&mut control, &mut detector)?;
    readout_calibrated(&mut detector, discrimination)?;
    Ok(())
}

pub fn lab_kernel(target: &Target) -> BuildResult<Kernel<'_>> {
    active_reset(target)
}
