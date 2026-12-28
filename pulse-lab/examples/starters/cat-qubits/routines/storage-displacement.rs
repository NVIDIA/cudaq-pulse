// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cudaq_pulse::{BuildResult, Kernel, NS, Param, Target, kernel};

#[kernel]
fn storage_displacement() -> BuildResult<()> {
    let storage = qudit(0)?;
    let mut control = drive_line(&storage)?;
    let amplitude = Param::<f64>::new(0, "drive_amplitude");
    let envelope = square(NS.checked_scale(32.0)?, amplitude.expr())?;
    drive(&mut control, envelope)
}

pub fn lab_kernel(target: &Target) -> BuildResult<Kernel<'_>> {
    storage_displacement(target)
}
