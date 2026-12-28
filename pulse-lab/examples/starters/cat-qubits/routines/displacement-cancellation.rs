// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cudaq_pulse::{BuildResult, Kernel, NS, Param, Target, kernel};

#[kernel]
fn displacement_cancellation() -> BuildResult<()> {
    let storage = qudit(0)?;
    let mut control = drive_line(&storage)?;
    let phase = Param::<f64>::new(0, "phase_rad");
    let envelope = square(NS.checked_scale(32.0)?, 0.35)?;
    drive(&mut control, envelope)?;
    shift_phase(control.tone(), phase.expr())?;
    drive(&mut control, envelope)
}

pub fn lab_kernel(target: &Target) -> BuildResult<Kernel<'_>> {
    displacement_cancellation(target)
}
