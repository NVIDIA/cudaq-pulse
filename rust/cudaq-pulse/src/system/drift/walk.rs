// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::{
    BLOCK, COARSE, DriftError, DriftParameter, GRID, Generator, bridge, interval, key,
    positive_seconds, read_age, validate_sigma,
};
use crate::Time;

const RATE: u64 = 4;

/// A Brownian offset with standard deviation `sigma` at age `per`.
#[derive(Clone, Debug)]
#[doc = include_str!("../../python_links/system/drift/RandomWalk.md")]
pub struct RandomWalk {
    key: [u64; 2],
    sigma: f64,
    per: Time,
    per_seconds: f64,
    step: f64,
}

impl RandomWalk {
    /// Create a walk for a particular calibrated parameter and seed.
    pub fn seeded(
        seed: u128,
        parameter: DriftParameter,
        sigma: f64,
        per: Time,
    ) -> Result<Self, DriftError> {
        validate_sigma(sigma)?;
        let per_seconds = positive_seconds(&per)?;
        let step = (per_seconds / 16.0) * 2.0_f64.powi(COARSE);
        if !step.is_finite() || step == 0.0 {
            return Err(DriftError(
                "the drift period is outside the supported range",
            ));
        }
        Ok(Self {
            key: key(seed, parameter),
            sigma,
            per,
            per_seconds,
            step,
        })
    }

    /// Standard deviation of the offset after [`Self::per`].
    #[doc = include_str!("../../python_links/system/drift/RandomWalk/sigma.md")]
    pub fn sigma(&self) -> f64 {
        self.sigma
    }

    /// Time over which the standard deviation is specified.
    #[doc = include_str!("../../python_links/system/drift/RandomWalk/per.md")]
    pub fn per(&self) -> &Time {
        &self.per
    }

    /// Read the parameter at an age. Queries can arrive in any order.
    pub fn at(&self, calibrated: f64, age: &Time) -> Result<f64, DriftError> {
        let seconds = read_age(calibrated, age)?;
        Ok(calibrated + self.sigma * self.walk(seconds)? / self.per_seconds.sqrt())
    }

    fn walk(&self, seconds: f64) -> Result<f64, DriftError> {
        if seconds == 0.0 || self.sigma == 0.0 {
            return Ok(0.0);
        }
        let k = interval(seconds, self.step)?;
        let before = k / BLOCK;
        let scale = self.step.sqrt();
        let mut held = 0.0;
        for block in 0..before {
            let mut random = Generator::new(self.key, GRID, block, 0);
            let offset: f64 = (0..BLOCK).map(|_| scale * random.normal()).sum();
            held += offset;
        }
        let mut random = Generator::new(self.key, GRID, before, 0);
        let offset: f64 = (0..k % BLOCK).map(|_| scale * random.normal()).sum();
        let ends = [held + offset, held + (offset + scale * random.normal())];
        Ok(bridge(self.key, k, seconds, self.step, ends, 0.0))
    }
}

/// A Brownian walk of a parameter's logarithm.
#[derive(Clone, Debug)]
#[doc = include_str!("../../python_links/system/drift/LogWalk.md")]
pub struct LogWalk(RandomWalk);

impl LogWalk {
    /// Create a logarithmic walk with standard deviation `sigma` at age `per`.
    pub fn seeded(
        seed: u128,
        parameter: DriftParameter,
        sigma: f64,
        per: Time,
    ) -> Result<Self, DriftError> {
        Ok(Self(RandomWalk::seeded(seed, parameter, sigma, per)?))
    }

    /// Standard deviation of the logarithm after [`Self::per`].
    #[doc = include_str!("../../python_links/system/drift/LogWalk/sigma.md")]
    pub fn sigma(&self) -> f64 {
        self.0.sigma()
    }

    /// Time over which the logarithmic standard deviation is specified.
    #[doc = include_str!("../../python_links/system/drift/LogWalk/per.md")]
    pub fn per(&self) -> &Time {
        self.0.per()
    }

    /// Read the parameter at an age. Queries can arrive in any order.
    pub fn at(&self, calibrated: f64, age: &Time) -> Result<f64, DriftError> {
        let seconds = read_age(calibrated, age)?;
        let walk = self.0.walk(seconds)? / self.0.per_seconds.sqrt();
        Ok(calibrated * (self.0.sigma * walk).exp())
    }
}

/// A drift at one seeded rate, sampled with standard deviation `sigma` per `per`.
#[derive(Clone, Debug)]
#[doc = include_str!("../../python_links/system/drift/ConstantRate.md")]
pub struct ConstantRate {
    rate: f64,
    sigma: f64,
    per: Time,
    per_seconds: f64,
}

impl ConstantRate {
    /// Draw a deterministic rate for a particular calibrated parameter and seed.
    pub fn seeded(
        seed: u128,
        parameter: DriftParameter,
        sigma: f64,
        per: Time,
    ) -> Result<Self, DriftError> {
        validate_sigma(sigma)?;
        let per_seconds = positive_seconds(&per)?;
        let mut random = Generator::new(key(seed, parameter), RATE, 0, 0);
        Ok(Self {
            rate: sigma * random.normal(),
            sigma,
            per,
            per_seconds,
        })
    }

    /// Standard deviation of the sampled offset per [`Self::per`].
    #[doc = include_str!("../../python_links/system/drift/ConstantRate/sigma.md")]
    pub fn sigma(&self) -> f64 {
        self.sigma
    }

    /// Time over which the rate's standard deviation is specified.
    #[doc = include_str!("../../python_links/system/drift/ConstantRate/per.md")]
    pub fn per(&self) -> &Time {
        &self.per
    }

    /// Read the parameter at an age. Queries can arrive in any order.
    pub fn at(&self, calibrated: f64, age: &Time) -> Result<f64, DriftError> {
        let seconds = read_age(calibrated, age)?;
        Ok(calibrated + self.rate * seconds / self.per_seconds)
    }
}
