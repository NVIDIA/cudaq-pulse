// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cudaq_pulse::{BuildResult, Kernel, NS, Param, Target, kernel};

#[kernel]
fn transmon_drive() -> BuildResult<()> {
    let carrier = qudit(0)?;
    let mut control = drive_line(&carrier)?;
    let amplitude = Param::<f64>::new(0, "amplitude");
    let envelope = gaussian(NS.checked_scale(24.0)?, amplitude.expr(), NS.checked_scale(6.0)?)?;
    drive(&mut control, envelope)
}

pub fn lab_kernel(target: &Target) -> BuildResult<Kernel<'_>> {
    transmon_drive(target)
}
