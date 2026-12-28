// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cudaq_pulse::{BuildResult, Kernel, NS, Param, Target, kernel};

#[kernel]
fn rydberg_ramsey() -> BuildResult<()> {
    let atom = qudit(0)?;
    let mut laser = drive_line(&atom)?;
    let phase = Param::<f64>::new(0, "phase_rad");
    let half_pi = square(NS.checked_scale(125.0)?, 1.0)?;
    drive(&mut laser, half_pi)?;
    wait(&mut laser, NS.checked_scale(200.0)?)?;
    shift_phase(laser.tone(), phase.expr())?;
    drive(&mut laser, half_pi)
}

pub fn lab_kernel(target: &Target) -> BuildResult<Kernel<'_>> {
    rydberg_ramsey(target)
}
