// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cudaq_pulse::{BuildError, Kernel, NS, Param, Target, kernel};

#[kernel]
fn chevron(carrier: i64) {
    let site = qudit(carrier)?;
    let mut control = drive_line(&site)?;
    let amplitude = Param::<f64>::new(0, "amplitude");
    let detuning = Param::<f64>::new(1, "detuning_hz");
    shift_frequency(control.tone(), &detuning)?;
    let waveform = gaussian(NS.checked_scale(32.0)?, &amplitude, NS.checked_scale(8.0)?)?;
    drive(&mut control, waveform)?;
}

/// Record this project's source for Pulse Lab.
pub fn lab_kernel(target: &Target) -> Result<Kernel<'_>, BuildError> {
    chevron(target, 0)
}
