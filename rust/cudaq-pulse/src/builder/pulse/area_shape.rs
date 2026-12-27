// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::f64::consts::PI;

use super::{
    AreaLength, AreaResponse, BuildError, BuildResult, DriveLine, Expr, KernelBuilder, ShapeTime,
    Waveform, gaussian_sample,
};
use crate::units::gaussian_area_ns;

const MAX_PEAK_CYCLES: i64 = 1 << 22;
const MAX_BANDWIDTH_CYCLES: i64 = 1 << 14;
const LEAKAGE: f64 = 0.01;
const SPECTRUM_SPAN: f64 = 6.0 * PI;
const HELD_SPECTRUM_SAMPLES: usize = 1 << 16;

/// Area pulse with a shape width independent of the solved duration.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub enum AreaShape {
    /// A Gaussian with the given sigma.
    Gaussian(ShapeTime),
    /// A Gaussian square with the given edge sigma and an inferred flat top.
    GaussianSquare(ShapeTime),
    /// A hyperbolic-tangent ramp with the given sigma.
    TanhRamp(ShapeTime),
    /// A DRAG envelope with explicit sigma and derivative coefficient.
    Drag {
        /// The drive transition used to calibrate the rotation.
        transition: [i64; 2],
        /// Width of the in-phase Gaussian.
        sigma: ShapeTime,
        /// Coefficient of the derivative quadrature.
        beta: ShapeTime,
    },
}

impl KernelBuilder<'_> {
    /// Construct an area pulse with an explicit shape width.
    ///
    /// A linear drive with a fixed duration or a Gaussian square accepts a
    /// kernel expression for the rotation. Other solves use a rotation known
    /// during recording.
    /// Drive a DRAG envelope using the tone for its selected transition.
    #[track_caller]
    pub fn shaped_area_pulse(
        &mut self,
        line: &DriveLine,
        shape: AreaShape,
        length: AreaLength,
        area: impl Into<Expr>,
    ) -> BuildResult<Waveform> {
        let area = area.into();
        if let AreaShape::GaussianSquare(sigma) = shape {
            return self.record_gaussian_square_area_with_length(line, length, Some(sigma), area);
        }
        if let AreaLength::Fixed(duration) = length {
            return match shape {
                AreaShape::Gaussian(sigma) => {
                    self.gaussian_area_with_sigma(line, duration, sigma, area)
                }
                AreaShape::TanhRamp(sigma) => {
                    self.tanh_ramp_area_with_sigma(line, duration, sigma, area)
                }
                AreaShape::Drag {
                    transition,
                    sigma,
                    beta,
                } => self.drag_area_with_shape(line, transition, duration, sigma, beta, area),
                AreaShape::GaussianSquare(_) => unreachable!("Gaussian square handled above"),
            };
        }

        let area = area.literal_float()?.ok_or(BuildError::InvalidInput(
            "solving a pulse with explicit sigma needs an area known during recording",
        ))?;
        let (operation, sigma, beta) = match &shape {
            AreaShape::Gaussian(sigma) => ("gaussian", sigma, None),
            AreaShape::TanhRamp(sigma) => ("tanh_ramp", sigma, None),
            AreaShape::Drag { sigma, beta, .. } => ("drag", sigma, Some(beta)),
            AreaShape::GaussianSquare(_) => unreachable!("Gaussian square handled above"),
        };
        self.warn_shape(operation, "sigma", sigma);
        let sigma = self
            .shape_time(sigma.clone())?
            .literal_float()?
            .filter(|&value| value > 0.0)
            .ok_or(BuildError::InvalidWaveform(
                "an area pulse needs positive finite sigma known during recording",
            ))?;
        let beta = beta
            .map(|beta| {
                self.warn_shape(operation, "beta", beta);
                self.shape_time(beta.clone())?
                    .literal_float()?
                    .ok_or(BuildError::InvalidWaveform(
                        "DRAG area needs finite beta known during recording",
                    ))
            })
            .transpose()?;

        let (carriers, drive) = match shape {
            AreaShape::Drag { transition, .. } => self.drag_area_drive(line, transition)?,
            _ => self.default_area_drive(line)?,
        };
        let explicit_ceiling = matches!(length, AreaLength::PeakCeiling(_));
        let (ceiling, detuning, longest) = match length {
            AreaLength::PeakCeiling(peak) if peak.is_finite() && peak > 0.0 => {
                (Some(peak), None, MAX_PEAK_CYCLES)
            }
            AreaLength::PeakCeiling(_) => {
                return Err(BuildError::InvalidWaveform(
                    "an area pulse needs a positive finite amplitude ceiling",
                ));
            }
            AreaLength::Automatic => {
                let ceiling = self.area_amplitude_limit(&carriers);
                let detuning = drive.anharmonicity_rad_per_ns.map(f64::abs);
                if ceiling.is_none() && detuning.is_none() {
                    return Err(BuildError::Calibration(
                        "automatic pulse area needs an anharmonicity or controller amplitude limit",
                    ));
                }
                (ceiling, detuning, MAX_BANDWIDTH_CYCLES)
            }
            AreaLength::Fixed(_) => unreachable!("fixed duration handled above"),
        };
        let gaussian = !matches!(shape, AreaShape::TanhRamp(_));
        let width_ns = sigma / self.clock_ghz;
        if gaussian
            && detuning
                .is_some_and(|detuning| width_ns * detuning < (2.0 * LEAKAGE.recip().ln()).sqrt())
        {
            return Err(BuildError::InvalidWaveform(
                "the specified Gaussian sigma cannot clear the neighbouring transition",
            ));
        }
        let unit_area = |cycles| {
            let length_ns = cycles as f64 / self.clock_ghz;
            if gaussian {
                gaussian_area_ns(length_ns, width_ns)
            } else {
                length_ns * 0.5
            }
        };
        let clear = |cycles| {
            detuning.is_none_or(|detuning| {
                spectrum_is_clear(cycles, self.clock_ghz, width_ns, detuning, gaussian)
            })
        };
        let (cycles, amplitude) = match &drive.response {
            AreaResponse::Linear(rate) => {
                let cycles = shortest_shape(longest, |cycles| {
                    let under_ceiling = ceiling
                        .is_none_or(|peak| rate.abs() * peak * unit_area(cycles) >= area.abs());
                    under_ceiling && clear(cycles)
                })?;
                let amplitude = area / (rate * unit_area(cycles));
                (
                    cycles,
                    ceiling.map_or(amplitude, |peak| amplitude.clamp(-peak, peak)),
                )
            }
            response => self.solved_nonlinear_area(
                response,
                1..=longest,
                ceiling,
                |cycles, time| {
                    let centered = (time - cycles as f64 / 2.0) / sigma;
                    if gaussian {
                        gaussian_sample(centered)
                    } else {
                        (1.0 + centered.tanh()) / 2.0
                    }
                },
                clear,
                area.into(),
            )?,
        };
        let waveform = match shape {
            AreaShape::Gaussian(_) => self.gaussian(cycles, amplitude, sigma),
            AreaShape::TanhRamp(_) => self.tanh_ramp(cycles, amplitude, sigma),
            AreaShape::Drag { .. } => self.drag(
                cycles,
                amplitude,
                sigma,
                beta.expect("DRAG coefficient was prepared"),
            ),
            AreaShape::GaussianSquare(_) => unreachable!("Gaussian square handled above"),
        }?;
        let peak = ceiling
            .filter(|_| explicit_ceiling)
            .map(|ceiling| (amplitude.abs(), ceiling));
        Ok(self.record_area_intent(waveform, carriers, drive.response.identity(), peak))
    }
}

fn shortest_shape(longest: i64, fits: impl Fn(i64) -> bool) -> BuildResult<i64> {
    let mut too_short = 0;
    let mut candidate = 1;
    while !fits(candidate) {
        if candidate == longest {
            return Err(BuildError::LimitExceeded(
                "no pulse makes the requested rotation within the duration limit",
            ));
        }
        too_short = candidate;
        candidate = (candidate * 2).min(longest);
    }
    while candidate - too_short > 1 {
        let middle = (candidate + too_short) / 2;
        if fits(middle) {
            candidate = middle;
        } else {
            too_short = middle;
        }
    }
    Ok(candidate)
}

fn spectrum_is_clear(
    cycles: i64,
    clock_ghz: f64,
    sigma_ns: f64,
    detuning: f64,
    gaussian: bool,
) -> bool {
    let length_ns = cycles as f64 / clock_ghz;
    let start = detuning * length_ns;
    sampled_spectrum_is_clear(start, spectrum_samples(start) as usize, |position| {
        let centered = (position - 0.5) * length_ns / sigma_ns;
        if gaussian {
            (-0.5 * centered * centered).exp()
        } else {
            (1.0 + centered.tanh()) * 0.5
        }
    })
}

pub(super) fn check_gaussian_square_edges(
    clock_ghz: f64,
    sigma: f64,
    edge: i64,
    detuning: f64,
) -> BuildResult<()> {
    let edge_ns = edge as f64 / clock_ghz;
    let sigma_ns = sigma / clock_ghz;
    for top in [0, 1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64] {
        let cycles = 2 * edge + top;
        let length_ns = cycles as f64 / clock_ghz;
        let start = detuning * length_ns;
        let samples = spectrum_samples(start);
        if samples > HELD_SPECTRUM_SAMPLES as f64 {
            // Summation by parts bounds the spectrum of these unimodal samples
            // by 1 / sin(frequency / (2 * samples)), at most 4 * samples / start
            // on this frequency grid. The flat top and its adjacent sigmas supply
            // a lower bound for the summed weights.
            let central_fraction = (top as f64 + 2.0 * sigma.min(edge as f64)) / cycles as f64;
            let mean_floor = (-0.5_f64).exp() * (central_fraction - samples.recip());
            if 4.0 / start <= LEAKAGE * mean_floor {
                continue;
            }
            return Err(BuildError::LimitExceeded(
                "Gaussian-square edge spectrum exceeds the sample limit",
            ));
        }
        if !sampled_spectrum_is_clear(start, samples as usize, |position| {
            let time = position * length_ns;
            let distance = (edge_ns - time).max(time - (length_ns - edge_ns)).max(0.0);
            let width = distance / sigma_ns;
            (-0.5 * width * width).exp()
        }) {
            return Err(BuildError::InvalidWaveform(
                "the specified Gaussian-square edges cannot clear the neighbouring transition",
            ));
        }
    }
    Ok(())
}

fn spectrum_samples(start: f64) -> f64 {
    (32.0 * (start + SPECTRUM_SPAN)).ceil().max(512.0)
}

fn sampled_spectrum_is_clear(start: f64, count: usize, envelope: impl Fn(f64) -> f64) -> bool {
    let position = |index| (index as f64 + 0.5) / count as f64;
    let weight = |index| envelope(position(index));
    // Small envelopes reuse their weights across frequencies. Large ones
    // stream weights so memory use stays bounded as detuning grows.
    let held = (count <= HELD_SPECTRUM_SAMPLES).then(|| (0..count).map(weight).collect::<Vec<_>>());
    let weight = |index| {
        held.as_ref()
            .map_or_else(|| weight(index), |values| values[index])
    };
    let ceiling = LEAKAGE * (0..count).map(weight).sum::<f64>();
    for index in 0..=192 {
        let frequency = start + SPECTRUM_SPAN * f64::from(index) / 192.0;
        let (mut real, mut imaginary) = (0.0_f64, 0.0_f64);
        for sample in 0..count {
            let (sin, cos) = (frequency * position(sample)).sin_cos();
            let amplitude = weight(sample);
            real += amplitude * cos;
            imaginary += amplitude * sin;
        }
        if real.hypot(imaginary) > ceiling {
            return false;
        }
    }
    true
}
