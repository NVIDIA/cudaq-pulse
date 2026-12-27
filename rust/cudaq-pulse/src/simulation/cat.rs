// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::f64::consts::TAU;

use super::CollapseEntry;
use crate::Error;

/// The coupling that exchanges two photons of the storage for one in its buffer.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TwoPhotonCoupling {
    /// Physical carrier ID of the storage mode.
    pub storage: i64,
    /// Physical carrier ID of the buffer mode.
    pub buffer: i64,
    /// Static strength in Hz, before any pump drive.
    pub strength_hz: f64,
    /// Change in coupling strength in Hz per unit of complex pump amplitude.
    pub pump_hz_per_amplitude: f64,
}

/// Construct the jump on a storage after eliminating a resonantly driven buffer.
/// The pump and buffer drive are real and constant over the interval, and the
/// buffer has no pure dephasing. `buffer_drive_rad_per_ns` is the coefficient
/// of the buffer's drive Hamiltonian, half the drive's Rabi rate.
pub fn eliminated_cat_jump(
    storage_levels: usize,
    exchange_hz: f64,
    buffer_drive_rad_per_ns: f64,
    buffer_t1_ns: f64,
) -> Result<Vec<CollapseEntry>, Error> {
    let levels = i64::try_from(storage_levels)
        .ok()
        .filter(|&levels| {
            (3..=i64::from(super::sys::CQP_CPU_PROGRAM_MAX_DIMENSION)).contains(&levels)
        })
        .ok_or_else(|| Error::InvalidSimulationInput("invalid Cat storage level count".into()))?;
    if !exchange_hz.is_finite()
        || !buffer_drive_rad_per_ns.is_finite()
        || !buffer_t1_ns.is_finite()
        || buffer_t1_ns <= 0.0
    {
        return Err(Error::InvalidSimulationInput(
            "a resonant Cat jump needs finite strengths and a positive buffer T1".into(),
        ));
    }
    let exchange = exchange_hz * TAU * 1e-9;
    if 4.0 * exchange.abs() * buffer_t1_ns > 1.0 {
        return Err(Error::InvalidSimulationInput(
            "the buffer loses photons too slowly for this pump to eliminate it".into(),
        ));
    }
    let scale = 2.0 * buffer_t1_ns.sqrt();
    let mut jump: Vec<_> = (0..levels)
        .map(|n| CollapseEntry {
            row: n,
            column: n,
            amplitude: scale * buffer_drive_rad_per_ns,
        })
        .collect();
    jump.extend((2..levels).map(|n| CollapseEntry {
        row: n - 2,
        column: n,
        amplitude: scale * exchange * ((n * (n - 1)) as f64).sqrt(),
    }));
    Ok(jump)
}
