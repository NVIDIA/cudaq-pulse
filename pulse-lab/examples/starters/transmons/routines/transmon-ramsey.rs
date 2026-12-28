// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cudaq_pulse::{BuildResult, Kernel, NS, Param, Target, kernel};

#[kernel]
fn transmon_ramsey() -> BuildResult<()> {
    let carrier = qudit(0)?;
    let mut control = drive_line(&carrier)?;
    let phase = Param::<f64>::new(0, "phase_rad");
    let half_pi = gaussian(NS.checked_scale(24.0)?, 0.11, NS.checked_scale(6.0)?)?;
    drive(&mut control, half_pi)?;
    wait(&mut control, NS.checked_scale(60.0)?)?;
    shift_phase(control.tone(), phase.expr())?;
    drive(&mut control, half_pi)
}

pub fn lab_kernel(target: &Target) -> BuildResult<Kernel<'_>> {
    transmon_ramsey(target)
}
