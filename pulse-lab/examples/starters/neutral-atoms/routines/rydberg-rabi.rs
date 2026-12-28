// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cudaq_pulse::{BuildResult, Kernel, NS, Param, Target, kernel};

#[kernel]
fn rydberg_rabi() -> BuildResult<()> {
    let atom = qudit(0)?;
    let mut laser = drive_line(&atom)?;
    let amplitude = Param::<f64>::new(0, "amplitude");
    let detuning = Param::<f64>::new(1, "detuning_hz");
    shift_frequency(laser.tone(), detuning.expr())?;
    let envelope = square(NS.checked_scale(250.0)?, amplitude.expr())?;
    drive(&mut laser, envelope)
}

pub fn lab_kernel(target: &Target) -> BuildResult<Kernel<'_>> {
    rydberg_rabi(target)
}
