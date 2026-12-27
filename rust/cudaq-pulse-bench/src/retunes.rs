// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cudaq_pulse::{BuildResult, LoopMode, kernel};

#[kernel]
pub(super) fn retunes() -> BuildResult<()> {
    let qudit = qudit(0)?;
    let mut control = drive_line(&qudit)?;
    let mut acquisition = readout_line(&qudit)?;
    repeat(0..3, LoopMode::Recorded, {
        repeat(0..40, LoopMode::Recorded, {
            shift_phase(control.tone(), 0.1)?;
            shift_frequency(control.tone(), 1e5)?;
            let observed = readout(&mut acquisition, square(24, 0.05)?)?;
            if observed {
                drive(&mut control, square(16, 0.1)?)?;
            }
        })?;
    })
}

#[kernel]
pub(super) fn retune_chain() -> BuildResult<()> {
    let qudit = qudit(0)?;
    let mut control = drive_line(&qudit)?;
    let mut acquisition = readout_line(&qudit)?;
    repeat(0..3, LoopMode::Recorded, {
        for _ in 0..200 {
            shift_phase(control.tone(), 0.1)?;
            shift_frequency(control.tone(), 1e5)?;
        }
        readout(&mut acquisition, square(24, 0.05)?)?;
        drive(&mut control, square(16, 0.1)?)?;
    })
}

#[kernel]
pub(super) fn phases_then_retune() -> BuildResult<()> {
    let qudit = qudit(0)?;
    let mut control = drive_line(&qudit)?;
    let _acquisition = readout_line(&qudit)?;
    repeat(0..3, LoopMode::Recorded, {
        for _ in 0..10 {
            for _ in 0..40 {
                shift_phase(control.tone(), 0.1)?;
            }
            shift_frequency(control.tone(), 1e5)?;
            drive(&mut control, square(16, 0.1)?)?;
        }
    })
}

#[kernel]
pub(super) fn retune_loops() -> BuildResult<()> {
    let qudit = qudit(0)?;
    let mut control = drive_line(&qudit)?;
    let mut acquisition = readout_line(&qudit)?;
    for _ in 0..40 {
        repeat(0..3, LoopMode::Recorded, {
            shift_frequency(control.tone(), 1e5)?;
            readout(&mut acquisition, square(24, 0.05)?)?;
            readout(&mut acquisition, square(16, 0.07)?)?;
            drive(&mut control, square(16, 0.1)?)?;
            drive(&mut control, square(8, 0.2)?)?;
        })?;
    }
    Ok(())
}

#[kernel]
pub(super) fn phase_loops() -> BuildResult<()> {
    let qudit = qudit(0)?;
    let mut control = drive_line(&qudit)?;
    let _acquisition = readout_line(&qudit)?;
    repeat(0..3, LoopMode::Recorded, {
        for _ in 0..200 {
            repeat(0..2, LoopMode::Recorded, {
                shift_phase(control.tone(), 0.1)?;
            })?;
        }
        shift_frequency(control.tone(), 1e5)?;
        drive(&mut control, square(16, 0.1)?)?;
        drive(&mut control, square(8, 0.2)?)?;
    })
}
