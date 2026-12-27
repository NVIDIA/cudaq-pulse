// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::{BuildError, BuildResult, Expr};
use crate::builder::area_intent::AreaResponse;

pub(super) const MAX_SOLVED_CYCLES: i64 = 1 << 22;
const SAMPLES_PER_CYCLE: i64 = 8;

pub(super) fn literal_area(area: &Expr) -> BuildResult<f64> {
    area.literal_float()?.ok_or(BuildError::InvalidInput(
        "a nonlinear drive needs an area known during recording",
    ))
}

pub(super) fn solve_amplitude(
    response: &AreaResponse,
    area: f64,
    cycles: i64,
    clock_ghz: f64,
    envelope: impl Fn(f64) -> f64,
) -> BuildResult<f64> {
    if area == 0.0 {
        return Ok(area);
    }
    let mut low = 0.0;
    let mut high = 1.0;
    let needed = area.abs();
    while integrated_rotation(response, high, cycles, clock_ghz, &envelope)? < needed {
        high *= 2.0;
        if high > 1e12 {
            return Err(BuildError::InvalidWaveform(
                "the nonlinear drive response cannot reach the requested rotation",
            ));
        }
    }
    for _ in 0..200 {
        let middle = (low + high) / 2.0;
        if integrated_rotation(response, middle, cycles, clock_ghz, &envelope)? < needed {
            low = middle;
        } else {
            high = middle;
        }
        if high - low <= 1e-15 * high {
            break;
        }
    }
    Ok(((low + high) / 2.0).copysign(area))
}

pub(super) fn integrated_rotation(
    response: &AreaResponse,
    amplitude: f64,
    cycles: i64,
    clock_ghz: f64,
    envelope: impl Fn(f64) -> f64,
) -> BuildResult<f64> {
    let AreaResponse::Nonlinear {
        response,
        transition,
    } = response
    else {
        unreachable!("numerical area integration requires a nonlinear drive");
    };
    if cycles > MAX_SOLVED_CYCLES {
        return Err(BuildError::LimitExceeded(
            "nonlinear area integration exceeds the pulse duration limit",
        ));
    }
    let mut sum = 0.0_f64;
    let mut correction = 0.0;
    for index in 0..cycles * SAMPLES_PER_CYCLE {
        let time = (index as f64 + 0.5) / SAMPLES_PER_CYCLE as f64;
        let drive = response.rate(amplitude * envelope(time), *transition);
        if !drive.is_finite() {
            return Err(BuildError::InvalidWaveform(
                "a nonlinear drive response must return finite Rabi rates",
            ));
        }
        let next = sum + drive;
        correction += if sum.abs() >= drive.abs() {
            (sum - next) + drive
        } else {
            (drive - next) + sum
        };
        sum = next;
    }
    let rotation = (sum + correction) / (clock_ghz * SAMPLES_PER_CYCLE as f64);
    if !rotation.is_finite() {
        return Err(BuildError::InvalidWaveform(
            "an integrated nonlinear drive response must be finite",
        ));
    }
    Ok(rotation)
}

pub(super) fn shortest(
    minimum: i64,
    maximum: i64,
    fits: impl Fn(i64) -> BuildResult<bool>,
) -> BuildResult<i64> {
    let too_long = BuildError::LimitExceeded(
        "no nonlinear area pulse makes the requested rotation within the duration limit",
    );
    if minimum > maximum {
        return Err(too_long);
    }
    let mut low = minimum - 1;
    let mut high = minimum;
    while !fits(high)? {
        if high == maximum {
            return Err(too_long);
        }
        low = high;
        high = (high * 2).min(maximum);
    }
    while high - low > 1 {
        let middle = (high + low) / 2;
        if fits(middle)? {
            high = middle;
        } else {
            low = middle;
        }
    }
    Ok(high)
}
