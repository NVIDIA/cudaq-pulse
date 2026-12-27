// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use num_traits::ToPrimitive;

use super::{
    BuildError, BuildResult, Condition, DriveLine, Duration, Expr, KernelBuilder, Line, LineKey,
    LineKind, Measurement, NumericType, Probe, Qudit, ReadoutLine, ShapeTime, Tone, ToneOrigin,
    Waveform, Writer, bits, float_bits, regions::text_words, word,
};
use crate::{
    LineRole, packed_schema as packed,
    units::{Time, gaussian_area_ns},
};

use super::area_intent::{AreaCalibration, AreaCarriers, AreaResponse, shared_area_calibration};

mod area_shape;
mod nonlinear_area;
pub use area_shape::AreaShape;

const MAX_CUSTOM_SAMPLES: usize = packed::EXTENDED_PAYLOAD - 3;
const MAX_SOLVED_GAUSSIAN_SQUARE: f64 = (1 << 22) as f64;
const GAUSSIAN_SQUARE_TOO_LONG: BuildError = BuildError::InvalidDuration(
    "no Gaussian-square pulse of up to 4194304 cycles makes this rotation",
);

/// Built-in envelopes whose area at unit amplitude scales with duration.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum AreaEnvelope {
    /// A constant envelope.
    Square,
    /// A raised cosine with zero amplitude at both ends.
    Cosine,
    /// A Gaussian with sigma equal to a quarter of its duration.
    Gaussian,
    /// A hyperbolic tangent ramp with sigma equal to a quarter of its duration.
    TanhRamp,
}

impl AreaEnvelope {
    fn area_ns(self, cycles: f64, clock_ghz: f64) -> f64 {
        let length = cycles / clock_ghz;
        match self {
            Self::Square => length,
            Self::Cosine | Self::TanhRamp => length / 2.0,
            Self::Gaussian => gaussian_area_ns(length, cycles * 0.25 / clock_ghz),
        }
    }

    fn leakage_crossing(self) -> f64 {
        // Python's 1% spectral leakage threshold, in detuning times duration.
        match self {
            Self::Square => 198.189_974_716_748_1,
            Self::Cosine => 17.565_939_520_136_453,
            Self::Gaussian => 41.944_772_603_514_14,
            Self::TanhRamp => 198.807_682_587_299_5,
        }
    }

    fn sample(self, cycles: i64, time: f64) -> f64 {
        let unit = time / cycles as f64;
        match self {
            Self::Square => 1.0,
            Self::Cosine => (1.0 - (std::f64::consts::TAU * unit).cos()) / 2.0,
            Self::Gaussian => gaussian_sample((unit - 0.5) * 4.0),
            Self::TanhRamp => (1.0 + ((unit - 0.5) * 4.0).tanh()) / 2.0,
        }
    }
}

/// How an area pulse selects its duration and amplitude.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub enum AreaLength {
    /// Solve only the amplitude for a duration fixed during kernel recording.
    Fixed(Duration),
    /// Solve the shortest duration under an explicit positive finite peak amplitude.
    PeakCeiling(f64),
    /// Use the target's neighbouring transition and controller amplitude limit.
    Automatic,
}

impl KernelBuilder<'_> {
    /// Construct a resonant area pulse for the line's default drive.
    /// `area` is a signed rotation in radians. The solver uses the line's
    /// calibrated Rabi response over the envelope.
    /// Every carrier on a broadcast line must have the same effective Rabi rate.
    #[track_caller]
    pub fn area_pulse(
        &mut self,
        line: &DriveLine,
        envelope: AreaEnvelope,
        length: AreaLength,
        area: impl Into<Expr>,
    ) -> BuildResult<Waveform> {
        let (carriers, drive) = self.default_area_drive(line)?;
        self.record_area_pulse(carriers, drive, envelope, length, area.into())
    }

    /// Construct an area pulse calibrated for a drive tone of this line.
    /// A different calibrated tone can consume the result at its own Rabi rate.
    #[track_caller]
    pub fn area_pulse_with_tone(
        &mut self,
        line: &DriveLine,
        tone: Tone,
        envelope: AreaEnvelope,
        length: AreaLength,
        area: impl Into<Expr>,
    ) -> BuildResult<Waveform> {
        self.tone_id(tone)?;
        if matches!(self.tones[tone.index].origin, ToneOrigin::Explicit) {
            return Err(BuildError::InvalidInput(
                "an area pulse needs a calibrated drive transition tone",
            ));
        }
        let state = self.line_state(line.0)?;
        let (carriers, drive) = self.area_line_calibration(state, tone)?;
        self.record_area_pulse(carriers, drive, envelope, length, area.into())
    }

    /// Calibrate an area waveform for one physical carrier reached by a drive line.
    ///
    /// On a broadcast drive, the waveform uses the selected carrier's Rabi rate
    /// and the shared line's default tone. Playing it on the broadcast line still
    /// drives every carrier on that line.
    #[track_caller]
    pub fn area_pulse_for_qudit(
        &mut self,
        line: &DriveLine,
        qudit: &Qudit,
        envelope: AreaEnvelope,
        length: AreaLength,
        area: impl Into<Expr>,
    ) -> BuildResult<Waveform> {
        self.check_scope(qudit.owner, qudit.scope)?;
        let state = self.line_state(line.0)?;
        let drive = self.area_drive_response(state, line.tone(), qudit.index)?;
        self.record_area_pulse(
            AreaCarriers::One(qudit.index),
            drive,
            envelope,
            length,
            area.into(),
        )
    }

    #[track_caller]
    fn record_area_pulse(
        &mut self,
        carriers: AreaCarriers,
        drive: AreaCalibration,
        envelope: AreaEnvelope,
        length: AreaLength,
        area: Expr,
    ) -> BuildResult<Waveform> {
        let explicit_ceiling = match &length {
            AreaLength::PeakCeiling(ceiling) => Some(*ceiling),
            _ => None,
        };
        let (duration, amplitude, sigma) = match (length, &drive.response) {
            (AreaLength::Fixed(duration), response) => {
                self.warn_duration("area_pulse", "duration", &duration);
                let Duration::Cycles(cycles) = self.duration(duration, 1)? else {
                    return Err(BuildError::InvalidDuration(
                        "an area pulse needs a duration known when recording the kernel",
                    ));
                };
                let amplitude = self.fixed_response_amplitude(
                    response,
                    envelope.area_ns(cycles as f64, self.clock_ghz),
                    cycles,
                    |time| envelope.sample(cycles, time),
                    area,
                )?;
                (
                    Duration::Cycles(cycles),
                    amplitude,
                    (cycles as f64 * 0.25).into(),
                )
            }
            (AreaLength::PeakCeiling(peak), AreaResponse::Linear(rate)) => {
                self.solved_area(envelope, *rate, Some(peak), 1.0, area)?
            }
            (AreaLength::Automatic, AreaResponse::Linear(rate)) => {
                self.automatic_area(envelope, &carriers, &drive, *rate, area)?
            }
            (length, AreaResponse::Nonlinear { .. }) => {
                let (minimum, maximum, ceiling) = match length {
                    AreaLength::PeakCeiling(peak) => {
                        (1, nonlinear_area::MAX_SOLVED_CYCLES, Some(peak))
                    }
                    AreaLength::Automatic => {
                        let (minimum, ceiling) =
                            self.automatic_area_bounds(envelope, &carriers, &drive)?;
                        (minimum as i64, 1 << 14, ceiling)
                    }
                    AreaLength::Fixed(_) => unreachable!("fixed duration handled above"),
                };
                let (cycles, amplitude) = self.solved_nonlinear_area(
                    &drive.response,
                    minimum..=maximum,
                    ceiling,
                    |cycles, time| envelope.sample(cycles, time),
                    |_| true,
                    area,
                )?;
                (
                    cycles.into(),
                    amplitude.into(),
                    (cycles as f64 * 0.25).into(),
                )
            }
        };
        let peak = area_peak(&amplitude, explicit_ceiling)?;
        let waveform = match envelope {
            AreaEnvelope::Square => self.waveform(
                packed::write_wf_square,
                duration,
                &[amplitude, 0.0.into()],
                &[],
            ),
            AreaEnvelope::Cosine => {
                self.waveform(packed::write_wf_cosine, duration, &[amplitude], &[])
            }
            AreaEnvelope::Gaussian => self.waveform(
                packed::write_wf_gaussian,
                duration,
                &[amplitude, sigma],
                &[],
            ),
            AreaEnvelope::TanhRamp => self.waveform(
                packed::write_wf_tanh_ramp,
                duration,
                &[amplitude, sigma],
                &[],
            ),
        }?;
        Ok(self.record_area_intent(waveform, carriers, drive.response.identity(), peak))
    }

    /// Construct a Gaussian square for a signed rotation in radians.
    /// With a fixed length, sigma is one eighth of that length. Otherwise the
    /// target's anharmonicity defines the edges, and the solver sets the flat top.
    #[track_caller]
    pub fn gaussian_square_area(
        &mut self,
        line: &DriveLine,
        length: AreaLength,
        area: impl Into<Expr>,
    ) -> BuildResult<Waveform> {
        self.record_gaussian_square_area_with_length(line, length, None, area.into())
    }

    #[track_caller]
    fn record_gaussian_square_area_with_length(
        &mut self,
        line: &DriveLine,
        length: AreaLength,
        sigma: Option<ShapeTime>,
        area: Expr,
    ) -> BuildResult<Waveform> {
        let (carriers, drive) = self.default_area_drive(line)?;
        let sigma = sigma
            .map(|sigma| self.gaussian_square_area_sigma(sigma))
            .transpose()?;
        if let AreaLength::Fixed(duration) = length {
            self.warn_duration("gaussian_square_area", "duration", &duration);
            let cycles = self.known_duration(duration, 2)?;
            let sigma = sigma.unwrap_or(cycles as f64 / 8.0);
            let edge = gaussian_square_edge(sigma)?.min(cycles / 2);
            let waveform =
                self.record_gaussian_square_area(cycles, sigma, edge, &drive.response, area)?;
            return Ok(self.record_area_intent(
                waveform,
                carriers,
                drive.response.identity(),
                None,
            ));
        }

        let detuning = drive.anharmonicity_rad_per_ns.map(f64::abs);
        let sigma = match sigma {
            Some(sigma) => sigma,
            None => {
                let detuning = detuning.ok_or(BuildError::Calibration(
                    "solving Gaussian-square edges needs the drive's anharmonicity",
                ))?;
                AreaEnvelope::Gaussian.leakage_crossing() / detuning * self.clock_ghz / 4.0
            }
        };
        let edge = gaussian_square_edge(sigma)?;
        if 2.0 * edge as f64 > MAX_SOLVED_GAUSSIAN_SQUARE {
            return Err(GAUSSIAN_SQUARE_TOO_LONG);
        }

        let (ceiling, explicit_ceiling) = match length {
            AreaLength::PeakCeiling(peak) => (Some(peak), Some(peak)),
            AreaLength::Automatic => {
                let ceiling = self.area_amplitude_limit(&carriers);
                if ceiling.is_none() && detuning.is_none() {
                    return Err(BuildError::Calibration(
                        "automatic pulse area needs an anharmonicity or controller amplitude limit",
                    ));
                }
                if let Some(detuning) = detuning {
                    area_shape::check_gaussian_square_edges(self.clock_ghz, sigma, edge, detuning)?;
                }
                (ceiling, None)
            }
            AreaLength::Fixed(_) => unreachable!("fixed duration handled above"),
        };
        let (duration, amplitude) = match &drive.response {
            AreaResponse::Linear(rate) => {
                self.solve_gaussian_square(*rate, ceiling, sigma, edge, area)?
            }
            response => {
                let longest = if explicit_ceiling.is_some() {
                    nonlinear_area::MAX_SOLVED_CYCLES
                } else {
                    1 << 14
                };
                let (cycles, amplitude) = self.solved_nonlinear_area(
                    response,
                    (2 * edge)..=longest,
                    ceiling,
                    |cycles, time| gaussian_square_sample(cycles, sigma, edge, time),
                    |_| true,
                    area,
                )?;
                (cycles.into(), amplitude.into())
            }
        };
        let peak = area_peak(&amplitude, explicit_ceiling)?;
        let waveform = self.waveform(
            packed::write_wf_gauss_square,
            duration,
            &[amplitude, sigma.into()],
            &[edge],
        )?;
        Ok(self.record_area_intent(waveform, carriers, drive.response.identity(), peak))
    }

    /// Solve the area of a fixed Gaussian-square pulse with explicit sigma and flat-top width.
    #[track_caller]
    pub fn gaussian_square_area_with_shape(
        &mut self,
        line: &DriveLine,
        duration: impl Into<Duration>,
        sigma: impl Into<ShapeTime>,
        width: impl Into<Duration>,
        area: impl Into<Expr>,
    ) -> BuildResult<Waveform> {
        let (carriers, drive) = self.default_area_drive(line)?;
        let duration = duration.into();
        let width = width.into();
        self.warn_duration("gaussian_square", "duration", &duration);
        self.warn_duration("gaussian_square", "width", &width);
        let sigma = self.gaussian_square_area_sigma(sigma.into())?;
        let cycles = self.known_duration(duration, 2)?;
        let width = self.known_duration(width, 0)?;
        if width >= cycles || (cycles - width) % 2 != 0 {
            return Err(BuildError::InvalidInput(
                "Gaussian square needs equal whole-cycle edges around its flat top",
            ));
        }
        let waveform = self.record_gaussian_square_area(
            cycles,
            sigma,
            (cycles - width) / 2,
            &drive.response,
            area.into(),
        )?;
        Ok(self.record_area_intent(waveform, carriers, drive.response.identity(), None))
    }

    #[track_caller]
    fn gaussian_square_area_sigma(&mut self, sigma: ShapeTime) -> BuildResult<f64> {
        self.warn_shape("gaussian_square", "sigma", &sigma);
        self.shape_time(sigma)?
            .literal_float()?
            .filter(|value| value.is_finite() && *value > 0.0)
            .ok_or(BuildError::InvalidWaveform(
                "Gaussian-square area needs positive finite sigma known during recording",
            ))
    }

    fn record_gaussian_square_area(
        &mut self,
        cycles: i64,
        sigma: f64,
        edge: i64,
        response: &AreaResponse,
        area: Expr,
    ) -> BuildResult<Waveform> {
        let amplitude = self.fixed_response_amplitude(
            response,
            self.gaussian_square_area_ns(cycles as f64, sigma, edge),
            cycles,
            |time| gaussian_square_sample(cycles, sigma, edge, time),
            area,
        )?;
        self.waveform(
            packed::write_wf_gauss_square,
            cycles.into(),
            &[amplitude, sigma.into()],
            &[edge],
        )
    }

    fn gaussian_square_area_ns(&self, cycles: f64, sigma: f64, edge: i64) -> f64 {
        let edge_pair = 2.0 * edge as f64;
        (cycles - edge_pair) / self.clock_ghz
            + gaussian_area_ns(edge_pair / self.clock_ghz, sigma / self.clock_ghz)
    }

    fn solve_gaussian_square(
        &self,
        rate: f64,
        ceiling: Option<f64>,
        sigma: f64,
        edge: i64,
        area: Expr,
    ) -> BuildResult<(Duration, Expr)> {
        let edges = 2.0 * edge as f64;
        let rise = self.gaussian_square_area_ns(edges, sigma, edge);
        let response = rise * rate;
        let cycles_per_radian = ceiling.map(|peak| self.clock_ghz / (rate.abs() * peak));
        if !response.is_finite()
            || !response.recip().is_finite()
            || ceiling.is_some_and(|peak| !peak.is_finite() || peak <= 0.0)
            || cycles_per_radian.is_some_and(|cycles| !cycles.is_finite())
        {
            return Err(BuildError::InvalidWaveform(
                "the Gaussian-square area pulse's amplitude scale and positive ceiling must be finite",
            ));
        }
        let rise_cycles = rise * self.clock_ghz;
        let literal = area.literal_float()?;
        if let (None, Some(peak), Some(cycles_per_radian)) = (literal, ceiling, cycles_per_radian) {
            let need = area.clone().max(-area.clone());
            let top = (need * cycles_per_radian - rise_cycles).ceil().max(0.0);
            let amplitude = area * rate.recip() / (top.clone() * self.clock_ghz.recip() + rise);
            let duration = (top + edges).cast(NumericType::I64).into();
            return Ok((duration, -(-amplitude.max(-peak)).max(-peak)));
        }
        let top = literal
            .zip(cycles_per_radian)
            .map_or(0.0, |(area, per_radian)| {
                (area.abs() * per_radian - rise_cycles).ceil().max(0.0)
            });
        let cycles = edges + top;
        if cycles > MAX_SOLVED_GAUSSIAN_SQUARE {
            return Err(GAUSSIAN_SQUARE_TOO_LONG);
        }
        let response = rate * self.gaussian_square_area_ns(cycles, sigma, edge);
        let amplitude = match literal {
            Some(value) => {
                let amplitude = value / response;
                ceiling
                    .map_or(amplitude, |peak| amplitude.clamp(-peak, peak))
                    .into()
            }
            None => area * response.recip(),
        };
        Ok((Duration::Cycles(cycles as i64), amplitude))
    }

    /// Construct a Gaussian envelope with the given width.
    #[track_caller]
    pub fn gaussian(
        &mut self,
        duration: impl Into<Duration>,
        amplitude: impl Into<Expr>,
        sigma: impl Into<ShapeTime>,
    ) -> BuildResult<Waveform> {
        let duration = duration.into();
        let sigma = sigma.into();
        self.warn_duration("gaussian", "duration", &duration);
        self.warn_shape("gaussian", "sigma", &sigma);
        let sigma = self.shape_time(sigma)?;
        self.waveform(
            packed::write_wf_gaussian,
            duration,
            &[amplitude.into(), sigma],
            &[],
        )
    }

    /// Drive a Gaussian whose resonant rotation is `area` radians.
    ///
    /// The duration is fixed during recording and sigma is one quarter of it.
    /// The area may be a numeric kernel parameter for a linear drive. The pulse
    /// uses the line's own tone state.
    #[track_caller]
    pub fn drive_gaussian_area(
        &mut self,
        line: &mut DriveLine,
        duration: impl Into<Duration>,
        area: impl Into<Expr>,
    ) -> BuildResult<()> {
        let (carriers, drive) = self.default_area_drive(line)?;
        let duration = duration.into();
        self.warn_duration("drive_gaussian_area", "duration", &duration);
        let Duration::Cycles(cycles) = self.duration(duration, 1)? else {
            return Err(BuildError::InvalidDuration(
                "a Gaussian area pulse needs a duration known when recording the kernel",
            ));
        };
        let sigma = cycles as f64 / 4.0;
        let amplitude = self.fixed_response_amplitude(
            &drive.response,
            gaussian_area_ns(cycles as f64 / self.clock_ghz, sigma / self.clock_ghz),
            cycles,
            |time| AreaEnvelope::Gaussian.sample(cycles, time),
            area.into(),
        )?;
        let envelope = self.waveform(
            packed::write_wf_gaussian,
            Duration::Cycles(cycles),
            &[amplitude, sigma.into()],
            &[],
        )?;
        let envelope = self.record_area_intent(envelope, carriers, drive.response.identity(), None);
        self.drive(line, envelope)
    }

    /// Drive the shortest Gaussian with the given rotation and peak ceiling.
    ///
    /// The ceiling is a positive finite amplitude known during recording.
    /// A linear drive accepts a numeric kernel parameter for the area. The duration
    /// rounds up to whole cycles and sigma is one quarter of the duration.
    #[track_caller]
    pub fn drive_gaussian_area_with_ceiling(
        &mut self,
        line: &mut DriveLine,
        peak_ceiling: f64,
        area: impl Into<Expr>,
    ) -> BuildResult<()> {
        if !peak_ceiling.is_finite() || peak_ceiling <= 0.0 {
            return Err(BuildError::InvalidWaveform(
                "a Gaussian area pulse needs a positive finite amplitude ceiling",
            ));
        }
        let envelope = self.area_pulse(
            line,
            AreaEnvelope::Gaussian,
            AreaLength::PeakCeiling(peak_ceiling),
            area,
        )?;
        self.drive(line, envelope)
    }

    /// Find a Gaussian for the line's default transition.
    ///
    /// The target's anharmonicity and controller amplitude limit set the shortest
    /// allowable duration. Sigma is one quarter of the duration.
    #[track_caller]
    pub fn gaussian_area_auto(
        &mut self,
        line: &DriveLine,
        area: impl Into<Expr>,
    ) -> BuildResult<Waveform> {
        self.area_pulse(line, AreaEnvelope::Gaussian, AreaLength::Automatic, area)
    }

    /// Solve the amplitude for a fixed Gaussian with an explicit positive sigma.
    #[track_caller]
    pub fn gaussian_area_with_sigma(
        &mut self,
        line: &DriveLine,
        duration: impl Into<Duration>,
        sigma: impl Into<ShapeTime>,
        area: impl Into<Expr>,
    ) -> BuildResult<Waveform> {
        let (carriers, drive) = self.default_area_drive(line)?;
        let (cycles, sigma) = self.fixed_area_shape("gaussian", duration.into(), sigma.into())?;
        let amplitude = self.fixed_response_amplitude(
            &drive.response,
            gaussian_area_ns(cycles as f64 / self.clock_ghz, sigma / self.clock_ghz),
            cycles,
            |time| gaussian_sample((time - cycles as f64 / 2.0) / sigma),
            area.into(),
        )?;
        let waveform = self.waveform(
            packed::write_wf_gaussian,
            cycles.into(),
            &[amplitude, sigma.into()],
            &[],
        )?;
        Ok(self.record_area_intent(waveform, carriers, drive.response.identity(), None))
    }

    /// Solve the amplitude for a fixed tanh ramp with an explicit positive sigma.
    #[track_caller]
    pub fn tanh_ramp_area_with_sigma(
        &mut self,
        line: &DriveLine,
        duration: impl Into<Duration>,
        sigma: impl Into<ShapeTime>,
        area: impl Into<Expr>,
    ) -> BuildResult<Waveform> {
        let (carriers, drive) = self.default_area_drive(line)?;
        let (cycles, sigma) = self.fixed_area_shape("tanh_ramp", duration.into(), sigma.into())?;
        let amplitude = self.fixed_response_amplitude(
            &drive.response,
            AreaEnvelope::TanhRamp.area_ns(cycles as f64, self.clock_ghz),
            cycles,
            |time| (1.0 + ((time - cycles as f64 / 2.0) / sigma).tanh()) / 2.0,
            area.into(),
        )?;
        let waveform = self.waveform(
            packed::write_wf_tanh_ramp,
            cycles.into(),
            &[amplitude, sigma.into()],
            &[],
        )?;
        Ok(self.record_area_intent(waveform, carriers, drive.response.identity(), None))
    }

    /// Solve the amplitude for a fixed DRAG pulse with explicit sigma and beta.
    ///
    /// Apply the result with the tone for the specified transition. The in-phase
    /// Gaussian sets the rotation, and beta sets the derivative quadrature.
    #[track_caller]
    pub fn drag_area_with_shape(
        &mut self,
        line: &DriveLine,
        transition: [i64; 2],
        duration: impl Into<Duration>,
        sigma: impl Into<ShapeTime>,
        beta: impl Into<ShapeTime>,
        area: impl Into<Expr>,
    ) -> BuildResult<Waveform> {
        let (carriers, drive) = self.drag_area_drive(line, transition)?;
        let (cycles, sigma) = self.fixed_area_shape("drag", duration.into(), sigma.into())?;
        let beta = beta.into();
        self.warn_shape("drag", "beta", &beta);
        let beta = self
            .shape_time(beta)?
            .literal_float()?
            .filter(|value| value.is_finite())
            .ok_or(BuildError::InvalidWaveform(
                "DRAG area needs finite beta known during recording",
            ))?;
        let amplitude = self.fixed_response_amplitude(
            &drive.response,
            gaussian_area_ns(cycles as f64 / self.clock_ghz, sigma / self.clock_ghz),
            cycles,
            |time| gaussian_sample((time - cycles as f64 / 2.0) / sigma),
            area.into(),
        )?;
        let mut envelope = self.waveform(
            packed::write_wf_drag,
            cycles.into(),
            &[amplitude, sigma.into(), beta.into()],
            &[],
        )?;
        envelope.has_imaginary = beta != 0.0;
        Ok(self.record_area_intent(envelope, carriers, drive.response.identity(), None))
    }

    /// Find a DRAG envelope for a published drive transition.
    ///
    /// Apply the result using the tone for that transition. The Gaussian part sets the
    /// bandwidth floor and the target's anharmonicity sets beta.
    #[track_caller]
    pub fn drag_area_auto(
        &mut self,
        line: &DriveLine,
        transition: [i64; 2],
        area: impl Into<Expr>,
    ) -> BuildResult<Waveform> {
        let (carriers, drive) = self.drag_area_drive(line, transition)?;
        let envelope = AreaEnvelope::Gaussian;
        let (duration, amplitude, sigma) = match &drive.response {
            AreaResponse::Linear(rate) => {
                self.automatic_area(envelope, &carriers, &drive, *rate, area.into())?
            }
            response => {
                let (minimum, ceiling) = self.automatic_area_bounds(envelope, &carriers, &drive)?;
                let (cycles, amplitude) = self.solved_nonlinear_area(
                    response,
                    (minimum as i64)..=(1 << 14),
                    ceiling,
                    |cycles, time| envelope.sample(cycles, time),
                    |_| true,
                    area.into(),
                )?;
                (
                    cycles.into(),
                    amplitude.into(),
                    (cycles as f64 * 0.25).into(),
                )
            }
        };
        let beta = drive
            .anharmonicity_rad_per_ns
            .map_or(0.0, |alpha| -self.clock_ghz / alpha);
        let mut envelope = self.waveform(
            packed::write_wf_drag,
            duration,
            &[amplitude, sigma, beta.into()],
            &[],
        )?;
        envelope.has_imaginary = beta != 0.0;
        Ok(self.record_area_intent(envelope, carriers, drive.response.identity(), None))
    }

    fn drag_area_drive(
        &self,
        line: &DriveLine,
        transition: [i64; 2],
    ) -> BuildResult<(AreaCarriers, AreaCalibration)> {
        let state = self.line_state(line.0)?;
        if let Some(members) = self.area_broadcast_members(state) {
            let drive = shared_area_calibration(members, |carrier| {
                self.check_drag_area_transition(carrier, transition)?;
                self.area_source_response(state, Some(transition), carrier)
            })?;
            return Ok((AreaCarriers::Several(members.into()), drive));
        }
        let (carriers, _) = self.default_area_drive(line)?;
        let carrier = carriers.as_slice()[0];
        self.check_drag_area_transition(carrier, transition)?;
        let drive = self.area_source_response(state, Some(transition), carrier)?;
        Ok((carriers, drive))
    }

    fn check_drag_area_transition(&self, carrier: i64, transition: [i64; 2]) -> BuildResult<()> {
        let tones = self
            .target
            .and_then(|target| target.line_tones(carrier, LineRole::Drive))
            .ok_or(BuildError::Calibration(
                "the target needs drive transition tones",
            ))?;
        if !tones.frequencies_hz.contains_key(&transition) {
            return Err(BuildError::Calibration(
                "the target does not publish the DRAG area pulse's transition",
            ));
        }
        Ok(())
    }

    #[track_caller]
    fn fixed_area_shape(
        &mut self,
        operation: &'static str,
        duration: Duration,
        sigma: ShapeTime,
    ) -> BuildResult<(i64, f64)> {
        self.warn_duration(operation, "duration", &duration);
        self.warn_shape(operation, "sigma", &sigma);
        let cycles = self.known_duration(duration, 1)?;
        let sigma = self
            .shape_time(sigma)?
            .literal_float()?
            .filter(|value| value.is_finite() && *value > 0.0)
            .ok_or(BuildError::InvalidWaveform(
                "an area pulse needs positive finite sigma known during recording",
            ))?;
        Ok((cycles, sigma))
    }

    fn automatic_area(
        &self,
        envelope: AreaEnvelope,
        carriers: &AreaCarriers,
        drive: &AreaCalibration,
        rate: f64,
        area: Expr,
    ) -> BuildResult<(Duration, Expr, Expr)> {
        let (minimum, ceiling) = self.automatic_area_bounds(envelope, carriers, drive)?;
        self.solved_area(envelope, rate, ceiling, minimum, area)
    }

    fn automatic_area_bounds(
        &self,
        envelope: AreaEnvelope,
        carriers: &AreaCarriers,
        drive: &AreaCalibration,
    ) -> BuildResult<(f64, Option<f64>)> {
        let ceiling = self.area_amplitude_limit(carriers);
        if drive.anharmonicity_rad_per_ns.is_none() && ceiling.is_none() {
            return Err(BuildError::Calibration(
                "automatic pulse area needs an anharmonicity or controller amplitude limit",
            ));
        }
        let minimum = drive.anharmonicity_rad_per_ns.map_or(1.0, |alpha| {
            (envelope.leakage_crossing() / alpha.abs() * self.clock_ghz - 1e-9)
                .ceil()
                .max(1.0)
        });
        Ok((minimum, ceiling))
    }

    fn fixed_response_amplitude(
        &self,
        response: &AreaResponse,
        unit_area_ns: f64,
        cycles: i64,
        sample: impl Fn(f64) -> f64,
        area: Expr,
    ) -> BuildResult<Expr> {
        match response {
            AreaResponse::Linear(rate) => fixed_area_amplitude(rate * unit_area_ns, area),
            nonlinear => nonlinear_area::solve_amplitude(
                nonlinear,
                nonlinear_area::literal_area(&area)?,
                cycles,
                self.clock_ghz,
                sample,
            )
            .map(Expr::from),
        }
    }

    fn solved_nonlinear_area(
        &self,
        response: &AreaResponse,
        cycles: std::ops::RangeInclusive<i64>,
        ceiling: Option<f64>,
        sample: impl Fn(i64, f64) -> f64,
        clear: impl Fn(i64) -> bool,
        area: Expr,
    ) -> BuildResult<(i64, f64)> {
        let area = nonlinear_area::literal_area(&area)?;
        if ceiling.is_some_and(|peak| !peak.is_finite() || peak <= 0.0) {
            return Err(BuildError::InvalidWaveform(
                "the area pulse needs a positive finite amplitude ceiling",
            ));
        }
        let cycles = nonlinear_area::shortest(*cycles.start(), *cycles.end(), |cycles| {
            if let Some(peak) = ceiling {
                let rotation = nonlinear_area::integrated_rotation(
                    response,
                    peak,
                    cycles,
                    self.clock_ghz,
                    |time| sample(cycles, time),
                )?;
                if rotation < area.abs() {
                    return Ok(false);
                }
            }
            Ok(clear(cycles))
        })?;
        let amplitude =
            nonlinear_area::solve_amplitude(response, area, cycles, self.clock_ghz, |time| {
                sample(cycles, time)
            })?;
        Ok((cycles, amplitude))
    }

    fn solved_area(
        &self,
        envelope: AreaEnvelope,
        rate: f64,
        peak_ceiling: Option<f64>,
        minimum: f64,
        area: Expr,
    ) -> BuildResult<(Duration, Expr, Expr)> {
        let per_cycle = envelope.area_ns(1.0, self.clock_ghz);
        let cycles_per_radian = peak_ceiling.map(|peak| (rate.abs() * peak * per_cycle).recip());
        let amplitude_per_radian_cycle = (rate * per_cycle).recip();
        if peak_ceiling.is_some_and(|peak| !peak.is_finite() || peak <= 0.0)
            || cycles_per_radian.is_some_and(|cycles| !cycles.is_finite())
            || !amplitude_per_radian_cycle.is_finite()
        {
            return Err(BuildError::InvalidWaveform(
                "the area pulse's amplitude scale and positive ceiling must be finite",
            ));
        }

        const MAX_SOLVED_LENGTH: f64 = (1 << 22) as f64;
        let too_long = BuildError::InvalidDuration(if peak_ceiling.is_some() {
            "no pulse of up to 4194304 cycles makes this rotation under the ceiling"
        } else {
            "no area pulse fits the bandwidth limit within 4194304 cycles"
        });
        if minimum > MAX_SOLVED_LENGTH {
            return Err(too_long);
        }
        let literal = area.literal_float()?;
        if let (None, Some(peak), Some(cycles_per_radian)) =
            (literal, peak_ceiling, cycles_per_radian)
        {
            let need = area.clone().max(-area.clone());
            let cycles = (need * cycles_per_radian).ceil().max(minimum);
            let amplitude = area * amplitude_per_radian_cycle / cycles.clone();
            let amplitude = -(-amplitude.max(-peak)).max(-peak);
            return Ok((cycles.clone().into(), amplitude, cycles * 0.25));
        }
        let cycles = literal
            .zip(cycles_per_radian)
            .map_or(minimum, |(area, cycles_per_radian)| {
                (area.abs() * cycles_per_radian).ceil().max(minimum)
            });
        if cycles > MAX_SOLVED_LENGTH {
            return Err(too_long);
        }
        let sigma = cycles * 0.25;
        let response = rate * envelope.area_ns(cycles, self.clock_ghz);
        let amplitude = match literal {
            Some(area) => {
                let amplitude = area / response;
                peak_ceiling
                    .map_or(amplitude, |peak| amplitude.clamp(-peak, peak))
                    .into()
            }
            None => area * response.recip(),
        };
        Ok((Duration::Cycles(cycles as i64), amplitude, sigma.into()))
    }

    fn default_area_drive(&self, line: &DriveLine) -> BuildResult<(AreaCarriers, AreaCalibration)> {
        let state = self.line_state(line.0)?;
        if self.area_broadcast_members(state).is_some() {
            return self.area_line_calibration(state, line.tone());
        }
        let (LineKind::Qudit(carrier, LineRole::Drive, 0), false) =
            (state.kind, state.custom_drive)
        else {
            return Err(BuildError::Calibration(
                "an area pulse needs a dedicated default drive line",
            ));
        };
        if self
            .target
            .and_then(|target| target.rabi_response(carrier))
            .is_some()
        {
            return self.area_line_calibration(state, line.tone());
        }
        let drive = self.target
            .and_then(|target| target.default_linear_drive(carrier))
            .ok_or(BuildError::Calibration(
                "an area pulse needs the quantum system's linear Rabi rate on a physical carrier's default (0, 1) drive",
            ))?;
        Ok((
            AreaCarriers::One(carrier),
            AreaCalibration {
                response: AreaResponse::Linear(drive.scale),
                anharmonicity_rad_per_ns: drive.anharmonicity_rad_per_ns,
            },
        ))
    }

    /// Construct a constant envelope for the given duration.
    #[track_caller]
    pub fn square(
        &mut self,
        duration: impl Into<Duration>,
        amplitude: impl Into<Expr>,
    ) -> BuildResult<Waveform> {
        self.square_complex(duration, amplitude, 0.0)
    }

    /// Create a square waveform of the given duration with real and imaginary amplitudes.
    #[track_caller]
    pub fn square_complex(
        &mut self,
        duration: impl Into<Duration>,
        real: impl Into<Expr>,
        imaginary: impl Into<Expr>,
    ) -> BuildResult<Waveform> {
        let duration = duration.into();
        self.warn_duration("square", "duration", &duration);
        let imaginary = imaginary.into();
        let has_imaginary = imaginary.literal_float()?.is_some_and(|value| value != 0.0);
        let mut waveform = self.waveform(
            packed::write_wf_square,
            duration,
            &[real.into(), imaginary],
            &[],
        )?;
        waveform.has_imaginary = has_imaginary;
        Ok(waveform)
    }

    /// Construct a Gaussian envelope with a derivative quadrature.
    #[track_caller]
    pub fn drag(
        &mut self,
        duration: impl Into<Duration>,
        amplitude: impl Into<Expr>,
        sigma: impl Into<ShapeTime>,
        beta: impl Into<ShapeTime>,
    ) -> BuildResult<Waveform> {
        let duration = duration.into();
        let sigma = sigma.into();
        let beta = beta.into();
        self.warn_duration("drag", "duration", &duration);
        self.warn_shape("drag", "sigma", &sigma);
        self.warn_shape("drag", "beta", &beta);
        let sigma = self.shape_time(sigma)?;
        let beta = self.shape_time(beta)?;
        let has_imaginary = beta.literal_float()?.is_some_and(|value| value != 0.0);
        let mut waveform = self.waveform(
            packed::write_wf_drag,
            duration,
            &[amplitude.into(), sigma, beta],
            &[],
        )?;
        waveform.has_imaginary = has_imaginary;
        Ok(waveform)
    }

    /// Construct a cosine envelope with the given duration and amplitude.
    #[track_caller]
    pub fn cosine(
        &mut self,
        duration: impl Into<Duration>,
        amplitude: impl Into<Expr>,
    ) -> BuildResult<Waveform> {
        let duration = duration.into();
        self.warn_duration("cosine", "duration", &duration);
        self.waveform(packed::write_wf_cosine, duration, &[amplitude.into()], &[])
    }

    /// Construct an envelope with hyperbolic tangent ramps.
    #[track_caller]
    pub fn tanh_ramp(
        &mut self,
        duration: impl Into<Duration>,
        amplitude: impl Into<Expr>,
        sigma: impl Into<ShapeTime>,
    ) -> BuildResult<Waveform> {
        let duration = duration.into();
        let sigma = sigma.into();
        self.warn_duration("tanh_ramp", "duration", &duration);
        self.warn_shape("tanh_ramp", "sigma", &sigma);
        let sigma = self.shape_time(sigma)?;
        self.waveform(
            packed::write_wf_tanh_ramp,
            duration,
            &[amplitude.into(), sigma],
            &[],
        )
    }

    /// Construct a flat-top envelope with Gaussian edges.
    #[track_caller]
    pub fn gaussian_square(
        &mut self,
        duration: impl Into<Duration>,
        amplitude: impl Into<Expr>,
        sigma: impl Into<ShapeTime>,
        width: impl Into<Duration>,
    ) -> BuildResult<Waveform> {
        let duration = duration.into();
        let sigma = sigma.into();
        let width = width.into();
        self.warn_duration("gaussian_square", "duration", &duration);
        self.warn_shape("gaussian_square", "sigma", &sigma);
        self.warn_duration("gaussian_square", "width", &width);
        let duration = self.known_duration(duration, 1)?;
        let width = self.known_duration(width, 0)?;
        if width >= duration || (duration - width) % 2 != 0 {
            return Err(BuildError::InvalidInput(
                "Gaussian square needs equal whole-cycle edges around its flat top",
            ));
        }
        let sigma = self.shape_time(sigma)?;
        self.waveform(
            packed::write_wf_gauss_square,
            duration.into(),
            &[amplitude.into(), sigma],
            &[(duration - width) / 2],
        )
    }

    /// Construct a waveform by sampling an envelope function at each cycle.
    #[track_caller]
    pub fn custom(
        &mut self,
        duration: impl Into<Duration>,
        envelope: impl FnMut(f64) -> f64,
    ) -> BuildResult<Waveform> {
        let duration = duration.into();
        self.warn_duration("custom", "duration", &duration);
        let cycles = self.known_duration(duration, 1)?;
        let samples = sample_envelope(cycles, None, envelope)?;
        self.custom_samples(&samples)
    }

    /// Sample an envelope on the drive's sample grid and scale it to a signed rotation.
    ///
    /// The sample callback takes the midpoint of each sample interval in kernel cycles.
    /// The drive must provide a linear Rabi rate.
    #[track_caller]
    pub fn custom_area(
        &mut self,
        line: &DriveLine,
        duration: impl Into<Duration>,
        envelope: impl FnMut(f64) -> f64,
        area: impl Into<Expr>,
    ) -> BuildResult<Waveform> {
        let (carriers, drive) = self.default_area_drive(line)?;
        let AreaResponse::Linear(rate) = drive.response else {
            return Err(BuildError::Calibration(
                "a custom area pulse needs a linear drive response",
            ));
        };
        let duration = duration.into();
        self.warn_duration("custom", "duration", &duration);
        let cycles = self.known_duration(duration, 1)?;
        let ratio = self
            .target
            .and_then(|target| target.line_grid(carriers.as_slice()[0], LineRole::Drive))
            .map(|grid| grid.sample_rate)
            .filter(|ratio| ratio[0] != ratio[1])
            .map(|[numerator, denominator]| {
                Ok::<_, BuildError>([
                    i64::try_from(numerator).map_err(|_| BuildError::ValueOverflow)?,
                    i64::try_from(denominator).map_err(|_| BuildError::ValueOverflow)?,
                ])
            })
            .transpose()?;
        let samples = sample_envelope(cycles, ratio, envelope)?;
        let waveform = self.record_custom_area(&samples, ratio, rate, area.into())?;
        Ok(self.record_area_intent(waveform, carriers, rate, None))
    }

    /// Reference a custom envelope defined by a symbol in the compiled module.
    #[track_caller]
    pub fn named_custom(
        &mut self,
        duration: impl Into<Duration>,
        callback: &str,
    ) -> BuildResult<Waveform> {
        if callback.is_empty() || callback.contains('\0') {
            return Err(BuildError::InvalidInput(
                "a custom envelope needs a callback symbol",
            ));
        }
        let duration = duration.into();
        self.warn_duration("custom", "duration", &duration);
        let duration = self.known_duration(duration, 1)?;
        let mut payload = vec![0, duration, word(callback.len())?];
        payload.extend(text_words(callback));
        let id = self.reserve(1)?;
        payload[0] = id;
        self.op(packed::write_wf_custom, &payload, 0)?;
        Ok(Waveform {
            value: self.value(id),
            duration: Some(duration),
            has_imaginary: false,
        })
    }

    /// Select `then` for a true condition and `other` for a false condition.
    #[track_caller]
    pub fn select_waveform(
        &mut self,
        condition: impl Into<Condition>,
        then: Waveform,
        other: Waveform,
    ) -> BuildResult<Waveform> {
        let condition = self.condition_id(condition.into())?;
        let first = self.value_id(then.value)?;
        let second = self.value_id(other.value)?;
        let result = self.select_id(condition, first, second)?;
        self.combine_area_intents(first, second, result, true);
        Ok(Waveform {
            value: self.value(result),
            duration: if then.duration == other.duration {
                then.duration
            } else {
                None
            },
            has_imaginary: false,
        })
    }

    /// Construct a waveform from real envelope samples.
    #[track_caller]
    pub fn custom_samples(&mut self, samples: &[f64]) -> BuildResult<Waveform> {
        self.custom_samples_at_rate(samples, None)
    }

    /// Scale real samples to a signed rotation on a linear drive.
    ///
    /// Supply the samples-per-cycle ratio as a numerator and denominator, or pass
    /// `None` for one sample per kernel cycle.
    #[track_caller]
    pub fn custom_samples_area(
        &mut self,
        line: &DriveLine,
        samples: &[f64],
        sample_rate: Option<[i64; 2]>,
        area: impl Into<Expr>,
    ) -> BuildResult<Waveform> {
        let (carriers, drive) = self.default_area_drive(line)?;
        let AreaResponse::Linear(rate) = drive.response else {
            return Err(BuildError::Calibration(
                "a custom area pulse needs a linear drive response",
            ));
        };
        let waveform = self.record_custom_area(samples, sample_rate, rate, area.into())?;
        Ok(self.record_area_intent(waveform, carriers, rate, None))
    }

    #[track_caller]
    fn record_custom_area(
        &mut self,
        samples: &[f64],
        sample_rate: Option<[i64; 2]>,
        rate: f64,
        area: Expr,
    ) -> BuildResult<Waveform> {
        let [numerator, denominator] = sample_rate.unwrap_or([1, 1]);
        if numerator <= 0 || denominator <= 0 {
            return Err(BuildError::InvalidInput("sample rate must be positive"));
        }
        let sample_rate_ghz = self.clock_ghz * numerator as f64 / denominator as f64;
        let response = rate * (sum_sample_values(samples) / sample_rate_ghz);
        let reciprocal = response.recip();
        if !response.is_finite() || !reciprocal.is_finite() {
            return Err(BuildError::InvalidWaveform(
                "custom area needs a finite nonzero envelope area",
            ));
        }
        let factor = match area.literal_float()? {
            Some(value) => (value * reciprocal).into(),
            None => area * reciprocal,
        };
        let waveform = self.custom_samples_at_rate(samples, sample_rate)?;
        self.wf_scale(waveform, factor)
    }

    /// Encode samples with an explicit sample-to-cycle ratio when present.
    #[track_caller]
    pub fn custom_samples_at_rate(
        &mut self,
        samples: &[f64],
        sample_rate: Option<[i64; 2]>,
    ) -> BuildResult<Waveform> {
        let extra = usize::from(sample_rate.is_some()) * 2;
        if samples.len() > MAX_CUSTOM_SAMPLES - extra {
            return Err(BuildError::LimitExceeded(
                "custom waveform exceeds the sample limit",
            ));
        }
        if samples.is_empty() {
            return Err(BuildError::InvalidWaveform(
                "custom waveform needs at least one sample",
            ));
        }
        let count = word(samples.len())?;
        let [numerator, denominator] = sample_rate.unwrap_or([1, 1]);
        let cycle_count = i128::from(count) * i128::from(denominator);
        if numerator <= 0 || denominator <= 0 || cycle_count % i128::from(numerator) != 0 {
            return Err(BuildError::InvalidInput(
                "sample rate and count must span whole cycles",
            ));
        }
        let duration = i64::try_from(cycle_count / i128::from(numerator))
            .map_err(|_| BuildError::ValueOverflow)?;
        self.duration(duration.into(), 1)?;
        let mut payload = vec![0, count];
        for &sample in samples {
            payload.push(float_bits(sample)?);
        }
        payload.extend(sample_rate.into_iter().flatten());
        let id = self.reserve(1)?;
        payload[0] = id;
        self.op(packed::write_wf_custom_samples, &payload, 0)?;
        Ok(Waveform {
            value: self.value(id),
            duration: Some(duration),
            has_imaginary: false,
        })
    }

    /// Add two waveform envelopes.
    #[track_caller]
    pub fn wf_add(&mut self, lhs: Waveform, rhs: Waveform) -> BuildResult<Waveform> {
        self.combine_waveforms(packed::write_wf_add, lhs, rhs, true)
    }
    /// Subtract the second waveform envelope from the first.
    #[track_caller]
    pub fn wf_sub(&mut self, lhs: Waveform, rhs: Waveform) -> BuildResult<Waveform> {
        self.combine_waveforms(packed::write_wf_sub, lhs, rhs, true)
    }
    /// Multiply two waveform envelopes.
    #[track_caller]
    pub fn wf_mul(&mut self, lhs: Waveform, rhs: Waveform) -> BuildResult<Waveform> {
        self.combine_waveforms(packed::write_wf_mul, lhs, rhs, false)
    }
    /// Negate a waveform envelope.
    #[track_caller]
    pub fn wf_neg(&mut self, waveform: Waveform) -> BuildResult<Waveform> {
        self.unary_waveform(packed::write_wf_neg, waveform, true)
    }
    /// Construct the derivative of an envelope.
    #[track_caller]
    pub fn derivative(&mut self, waveform: Waveform) -> BuildResult<Waveform> {
        self.unary_waveform(packed::write_wf_derivative, waveform, false)
    }

    /// Scale a waveform envelope by a real factor.
    #[track_caller]
    pub fn wf_scale(
        &mut self,
        waveform: Waveform,
        factor: impl Into<Expr>,
    ) -> BuildResult<Waveform> {
        let source = self.value_id(waveform.value)?;
        let id = self.reserve(1)?;
        let factor = self.numeric(&factor.into(), NumericType::F64)?;
        self.op(packed::write_wf_scale, &[id, source, factor], 0)?;
        self.carry_area_intent(source, id, true, false);
        Ok(Waveform {
            value: self.value(id),
            ..waveform
        })
    }

    /// Multiply the waveform's complex envelope by the given complex scalar.
    #[track_caller]
    pub fn wf_scale_complex(
        &mut self,
        waveform: Waveform,
        real: impl Into<Expr>,
        imaginary: impl Into<Expr>,
    ) -> BuildResult<Waveform> {
        let source = self.value_id(waveform.value)?;
        let id = self.reserve(1)?;
        let real = self.numeric(&real.into(), NumericType::F64)?;
        let imaginary = self.numeric(&imaginary.into(), NumericType::F64)?;
        self.op(
            packed::write_wf_scale_complex,
            &[id, source, real, imaginary],
            0,
        )?;
        self.carry_area_intent(source, id, false, false);
        Ok(Waveform {
            value: self.value(id),
            has_imaginary: true,
            ..waveform
        })
    }

    /// Play a waveform using the drive line's default tone.
    #[track_caller]
    pub fn drive(&mut self, line: &mut DriveLine, waveform: Waveform) -> BuildResult<()> {
        let tone = line.tone();
        self.drive_with_tone(line, waveform, tone)
    }

    /// Play a waveform on the specified drive line with the supplied tone.
    #[track_caller]
    pub fn drive_with_tone(
        &mut self,
        line: &mut DriveLine,
        waveform: Waveform,
        tone: Tone,
    ) -> BuildResult<()> {
        let state = self.line_state(line.0)?;
        let waveform_id = self.value_id(waveform.value)?;
        let tone_id = self.tone_id(tone)?;
        let waveform = self.retarget_area_waveform(state, tone, waveform, waveform_id)?;
        let line_id = state.id;
        let result = self.reserve(2)?;
        self.op(
            packed::write_drive,
            &[
                line_id,
                waveform,
                tone_id,
                result,
                result + 1,
                packed::UNSCHEDULED,
                packed::UNSCHEDULED,
            ],
            0,
        )?;
        self.lines[line.0.index].id = result;
        self.tones[tone.index].id = result + 1;
        Ok(())
    }

    /// Apply a waveform on a readout line and record the measurement.
    #[track_caller]
    pub fn readout(
        &mut self,
        line: &mut ReadoutLine,
        waveform: Waveform,
    ) -> BuildResult<Measurement> {
        let tone = line.tone();
        self.readout_with_tone(line, waveform, tone)
    }

    /// Play a readout waveform with the supplied tone and return its measurement.
    #[track_caller]
    pub fn readout_with_tone(
        &mut self,
        line: &mut ReadoutLine,
        waveform: Waveform,
        tone: Tone,
    ) -> BuildResult<Measurement> {
        self.measure_on_line(packed::write_readout, line.0, waveform, tone)
            .map(Measurement)
    }

    /// Record a probe on the readout line's default tone.
    #[track_caller]
    pub fn probe(&mut self, line: &mut ReadoutLine, waveform: Waveform) -> BuildResult<Probe> {
        let tone = line.tone();
        self.probe_with_tone(line, waveform, tone)
    }

    /// Play a probe waveform with the selected tone and return its signal for acquisition.
    #[track_caller]
    pub fn probe_with_tone(
        &mut self,
        line: &mut ReadoutLine,
        waveform: Waveform,
        tone: Tone,
    ) -> BuildResult<Probe> {
        self.measure_on_line(packed::write_probe, line.0, waveform, tone)
            .map(Probe)
    }

    /// Record an acquisition with sampling weights, a probe offset, and discrimination levels.
    #[track_caller]
    pub fn acquire(
        &mut self,
        probe: Probe,
        weights: Waveform,
        offset: impl Into<Duration>,
        levels: &[[f64; 3]],
    ) -> BuildResult<Measurement> {
        if levels.iter().flatten().any(|level| !level.is_finite()) {
            return Err(BuildError::InvalidInput(
                "acquisition needs finite discrimination levels",
            ));
        }
        self.acquire_levels(probe, weights, offset.into(), levels)
    }

    /// Acquire with discriminator coefficients that may use kernel parameters.
    #[track_caller]
    pub fn acquire_with_level_expressions(
        &mut self,
        probe: Probe,
        weights: Waveform,
        offset: impl Into<Duration>,
        levels: &[[Expr; 3]],
    ) -> BuildResult<Measurement> {
        self.acquire_levels(probe, weights, offset.into(), levels)
    }

    #[track_caller]
    fn acquire_levels(
        &mut self,
        probe: Probe,
        weights: Waveform,
        offset: Duration,
        levels: &[[impl Clone + Into<Expr>; 3]],
    ) -> BuildResult<Measurement> {
        let probe = self.value_id(probe.0)?;
        let weights = self.value_id(weights.value)?;
        let offset = self.duration(offset, 0)?;
        if levels.len() < 2 {
            return Err(BuildError::InvalidInput(
                "acquisition needs finite discrimination levels",
            ));
        }
        let result = self.reserve(1)?;
        let offset = match offset {
            Duration::Cycles(cycles) => self.numeric(&cycles.into(), NumericType::I64)?,
            Duration::Expression(expr) => self.numeric(&expr, NumericType::I64)?,
            Duration::Time(_) => unreachable!("resolved duration"),
        };
        let mut payload = vec![result, probe, weights, offset, word(levels.len())?];
        for value in levels.iter().flatten() {
            payload.push(self.numeric(&value.clone().into(), NumericType::F64)?);
        }
        self.op(packed::write_acquire, &payload, 0)?;
        Ok(Measurement(self.value(result)))
    }

    /// Advance a line by the specified duration.
    #[track_caller]
    pub fn wait<'line>(
        &mut self,
        line: impl Into<Line<'line>>,
        duration: impl Into<Duration>,
    ) -> BuildResult<()> {
        let key = line.into().key();
        let input = self.line_state(key)?.id;
        let duration = duration.into();
        self.warn_duration("wait", "duration", &duration);
        let duration = self.duration(duration, 0)?;
        let result = self.reserve(1)?;
        let (value, mask) = match duration {
            Duration::Cycles(cycles) => (cycles, 0),
            Duration::Expression(expr) => (self.numeric(&expr, NumericType::I64)?, 1 << 2),
            Duration::Time(_) => unreachable!("resolved duration"),
        };
        self.op(packed::write_wait, &[input, result, value], mask)?;
        self.lines[key.index].id = result;
        Ok(())
    }

    /// Record a wait that rounds a floating-point expression at run time.
    #[track_caller]
    pub fn variable_wait<'line>(
        &mut self,
        line: impl Into<Line<'line>>,
        duration: Expr,
        lowest_cycles: i64,
        highest_cycles: Option<i64>,
    ) -> BuildResult<()> {
        if lowest_cycles < 0 || highest_cycles.is_some_and(|highest| highest < lowest_cycles) {
            return Err(BuildError::InvalidInput("invalid variable wait bounds"));
        }
        let key = line.into().key();
        let input = self.line_state(key)?.id;
        let result = self.reserve(1)?;
        let runtime = duration.contains_runtime_choice();
        let rounded = (duration + 0.5).cast(NumericType::I64);
        let length = self.numeric(&rounded, NumericType::I64)?;
        self.op(
            packed::write_variable_wait,
            &[
                input,
                result,
                length,
                lowest_cycles,
                highest_cycles.unwrap_or(-1),
                i64::from(runtime),
            ],
            0,
        )?;
        self.lines[key.index].id = result;
        Ok(())
    }

    /// Align the lines before recording subsequent operations.
    #[track_caller]
    pub fn sync(&mut self, lines: &mut [Line<'_>]) -> BuildResult<()> {
        match lines {
            [] => return Err(BuildError::InvalidInput("sync needs at least one line")),
            [line] => {
                self.line_state(line.key())?;
                return Ok(());
            }
            [first, second] => {
                let first = first.key();
                let second = second.key();
                let first_state = self.line_state(first)?;
                let second_state = self.line_state(second)?;
                if first.index == second.index {
                    return Err(BuildError::InvalidInput("sync lines must be distinct"));
                }
                let result = self.reserve(2)?;
                let payload = [
                    2,
                    first_state.id,
                    result,
                    first_state.kind.sync_code(),
                    second_state.id,
                    result + 1,
                    second_state.kind.sync_code(),
                ];
                self.op(packed::write_sync, &payload, 0)?;
                self.lines[first.index].id = result;
                self.lines[second.index].id = result + 1;
                return Ok(());
            }
            _ => {}
        }
        const INLINE_LINES: usize = 8;
        let mut inline = [0; 1 + 3 * INLINE_LINES];
        let mut allocated;
        let fits_inline = lines.len() <= INLINE_LINES;
        let payload_len = 1 + 3 * lines.len();
        let payload = if fits_inline {
            &mut inline[..payload_len]
        } else {
            allocated = vec![0; payload_len];
            allocated.as_mut_slice()
        };
        payload[0] = word(lines.len())?;
        let mut seen = std::collections::BTreeSet::new();
        for (offset, line) in lines.iter().enumerate() {
            let key = line.key();
            let state = self.line_state(key)?;
            let duplicate = if fits_inline {
                lines[..offset]
                    .iter()
                    .any(|prior| prior.key().index == key.index)
            } else {
                !seen.insert(key.index)
            };
            if duplicate {
                return Err(BuildError::InvalidInput("sync lines must be distinct"));
            }
            payload[1 + 3 * offset] = state.id;
            payload[3 + 3 * offset] = state.kind.sync_code();
        }
        let result = self.reserve(lines.len())?;
        for (offset, words) in payload[1..].chunks_exact_mut(3).enumerate() {
            words[1] = result + word(offset)?;
        }
        self.op(packed::write_sync, payload, 0)?;
        for (offset, line) in lines.iter().enumerate() {
            self.lines[line.key().index].id = result + word(offset)?;
        }
        Ok(())
    }

    /// Number the preceding timeline operation while recording an idle-replacement trace.
    /// A negative number identifies an operation inserted into an idle window.
    #[track_caller]
    pub fn record_site(&mut self, number: i32) -> BuildResult<()> {
        self.ready()?;
        let kind = match self.last_opcode {
            Some(packed::OP_DRIVE | packed::OP_DRIVE_COUPLING_TONED) => packed::SITE_KIND_D,
            Some(packed::OP_READOUT) => packed::SITE_KIND_R,
            Some(packed::OP_WAIT) => packed::SITE_KIND_W,
            Some(packed::OP_SYNC) => packed::SITE_KIND_S,
            Some(
                packed::OP_SHIFT_PHASE
                | packed::OP_SET_PHASE
                | packed::OP_SHIFT_FREQ
                | packed::OP_SET_FREQ,
            ) => packed::SITE_KIND_F,
            _ => {
                return Err(BuildError::InvalidInput(
                    "a site needs a preceding timeline operation",
                ));
            }
        };
        self.emit(packed::write_site, &[i64::from(number), kind], 0)
    }

    /// Record an expectation of a named operator. Evaluation is performed by
    /// the simulation runtime.
    #[track_caller]
    pub fn expectation(&mut self, qudits: &[Qudit], operator: &str) -> BuildResult<usize> {
        if self.scopes.len() != 1 || qudits.is_empty() {
            return Err(BuildError::InvalidInput(
                "expectation needs qudits at the root of the kernel",
            ));
        }
        let mut carriers = std::collections::BTreeSet::new();
        let mut lines = Vec::new();
        let mut lineless = false;
        for qudit in qudits {
            self.check_scope(qudit.owner, qudit.scope)?;
            if !carriers.insert(qudit.index) {
                return Err(BuildError::InvalidInput(
                    "expectation qudits must be distinct",
                ));
            }
            let before = lines.len();
            for role in [LineRole::Drive, LineRole::Readout] {
                lines.extend(self.lines.iter().enumerate().filter_map(|(index, line)| {
                    let LineKind::Qudit(carrier, line_role, _) = line.kind else {
                        return None;
                    };
                    (carrier == qudit.index
                        && line_role == role
                        && self.scopes.contains(&line.scope))
                    .then_some((index, *line))
                }));
            }
            lineless |= lines.len() == before;
        }

        let number = self.expectation_count;
        let symbol: String = operator
            .chars()
            .map(|ch| if ch.is_alphanumeric() { ch } else { '_' })
            .collect();
        let base = symbol.trim_matches('_');
        let base = if base.is_empty() { "operator" } else { base };
        let name = format!("{base}__{number}");
        let result = self.reserve(lines.len())?;
        let mut payload = vec![word(lines.len())?];
        for (offset, (_, line)) in lines.iter().enumerate() {
            payload.extend([line.id, result + word(offset)?, line.kind.sync_code()]);
        }
        payload.extend([word(number)?, word(name.len())?]);
        payload.extend(text_words(&name));
        if lineless {
            payload.push(word(qudits.len())?);
            payload.extend(qudits.iter().map(|qudit| qudit.index));
        }
        self.emit(packed::write_expectation, &payload, 0)?;
        for (offset, (index, _)) in lines.into_iter().enumerate() {
            self.lines[index].id = result + word(offset)?;
        }
        self.expectation_count += 1;
        Ok(number)
    }

    /// Add a phase offset in radians to the tone.
    #[track_caller]
    pub fn shift_phase(&mut self, tone: Tone, radians: impl Into<Expr>) -> BuildResult<()> {
        self.update_tone(packed::write_shift_phase, tone, radians.into())
    }
    /// Set the tone's absolute phase in radians for subsequent pulses.
    #[track_caller]
    pub fn set_phase(&mut self, tone: Tone, radians: impl Into<Expr>) -> BuildResult<()> {
        self.update_tone(packed::write_set_phase, tone, radians.into())
    }
    /// Add a frequency offset in hertz to the tone.
    #[track_caller]
    pub fn shift_frequency(&mut self, tone: Tone, hertz: impl Into<Expr>) -> BuildResult<()> {
        let hertz = hertz.into();
        self.warn_frequency("shift_frequency", &hertz, 1e-6);
        self.update_tone(packed::write_shift_freq, tone, hertz)
    }
    /// Set the tone's absolute frequency in hertz for subsequent pulses.
    #[track_caller]
    pub fn set_frequency(&mut self, tone: Tone, hertz: impl Into<Expr>) -> BuildResult<()> {
        let hertz = hertz.into();
        self.warn_frequency("set_frequency", &hertz, 1e-3);
        self.update_tone(packed::write_set_freq, tone, hertz)
    }

    pub(super) fn known_duration(&self, duration: Duration, minimum: i64) -> BuildResult<i64> {
        match self.duration(duration, minimum)? {
            Duration::Cycles(cycles) => Ok(cycles),
            _ => Err(BuildError::InvalidInput(
                "this waveform requires a known duration",
            )),
        }
    }

    fn shape_time(&self, time: ShapeTime) -> BuildResult<Expr> {
        match time {
            ShapeTime::Cycles(cycles) => Ok(cycles),
            ShapeTime::Time(time) => (time.exact_ns()
                * Time::from_nanoseconds(self.clock_ghz)?.exact_ns())
            .to_f64()
            .filter(|value| value.is_finite())
            .map(Expr::from)
            .ok_or(BuildError::InvalidInput(
                "shape time exceeds the cycle range",
            )),
        }
    }

    #[track_caller]
    fn waveform(
        &mut self,
        writer: Writer,
        duration: Duration,
        floats: &[Expr],
        tail: &[i64],
    ) -> BuildResult<Waveform> {
        let duration = self.duration(duration, 1)?;
        // Primitive shapes have at most three operands after the duration.
        let mut payload = [0; 5];
        let end = 2 + floats.len();
        let mut mask = 0;
        for (index, operand) in (2..end).zip(floats) {
            if let Some(value) = operand.literal_float()? {
                payload[index] = bits(value);
            } else {
                mask |= 1 << index;
            }
        }
        let result = self.reserve(1)?;
        let (duration_operand, known_duration, duration_mask) = match duration {
            Duration::Cycles(cycles) => (cycles, Some(cycles), 0),
            Duration::Expression(expression) => {
                (self.numeric(&expression, NumericType::I64)?, None, 1 << 1)
            }
            Duration::Time(_) => unreachable!("resolved duration"),
        };
        payload[0] = result;
        payload[1] = duration_operand;
        if mask != 0 {
            for (index, operand) in (2..end).zip(floats) {
                if mask & (1 << index) != 0 {
                    payload[index] = self.numeric(operand, NumericType::F64)?;
                }
            }
        }
        let len = end + tail.len();
        payload[end..len].copy_from_slice(tail);
        self.op(writer, &payload[..len], mask | duration_mask)?;
        Ok(Waveform {
            value: self.value(result),
            duration: known_duration,
            has_imaginary: false,
        })
    }

    #[track_caller]
    fn combine_waveforms(
        &mut self,
        writer: Writer,
        lhs: Waveform,
        rhs: Waveform,
        keeps_scaling: bool,
    ) -> BuildResult<Waveform> {
        let left = self.value_id(lhs.value)?;
        let right = self.value_id(rhs.value)?;
        if lhs
            .duration
            .zip(rhs.duration)
            .is_some_and(|(left, right)| left != right)
        {
            return Err(BuildError::InvalidInput(
                "combined waveforms must last the same duration",
            ));
        }
        let result = self.reserve(1)?;
        self.op(writer, &[result, left, right], 0)?;
        self.combine_area_intents(left, right, result, keeps_scaling);
        Ok(Waveform {
            value: self.value(result),
            duration: lhs.duration.or(rhs.duration),
            has_imaginary: lhs.has_imaginary || rhs.has_imaginary,
        })
    }

    #[track_caller]
    fn unary_waveform(
        &mut self,
        writer: Writer,
        waveform: Waveform,
        keeps_peak: bool,
    ) -> BuildResult<Waveform> {
        let source = self.value_id(waveform.value)?;
        let result = self.reserve(1)?;
        self.op(writer, &[result, source], 0)?;
        self.carry_area_intent(source, result, true, keeps_peak);
        Ok(Waveform {
            value: self.value(result),
            ..waveform
        })
    }

    #[track_caller]
    fn measure_on_line(
        &mut self,
        writer: Writer,
        line: LineKey,
        waveform: Waveform,
        tone: Tone,
    ) -> BuildResult<super::Value> {
        let line_id = self.line_state(line)?.id;
        let waveform = self.value_id(waveform.value)?;
        self.reject_area_on_non_drive(waveform)?;
        let tone_id = self.tone_id(tone)?;
        let result = self.reserve(3)?;
        self.op(
            writer,
            &[line_id, waveform, tone_id, result, result + 1, result + 2],
            0,
        )?;
        self.lines[line.index].id = result;
        self.tones[tone.index].id = result + 1;
        Ok(self.value(result + 2))
    }

    #[track_caller]
    fn update_tone(&mut self, writer: Writer, tone: Tone, value: Expr) -> BuildResult<()> {
        let source = self.tone_id(tone)?;
        value.literal_float()?;
        let result = self.reserve(1)?;
        let mut mask = 0;
        let value = self.float_operand(&value, 2, &mut mask)?;
        self.op(writer, &[source, result, value], mask)?;
        self.tones[tone.index].id = result;
        Ok(())
    }
}

fn sample_envelope(
    cycles: i64,
    sample_rate: Option<[i64; 2]>,
    mut envelope: impl FnMut(f64) -> f64,
) -> BuildResult<Vec<f64>> {
    let [numerator, denominator] = sample_rate.unwrap_or([1, 1]);
    let sample_slots = i128::from(cycles) * i128::from(numerator);
    if sample_slots % i128::from(denominator) != 0 {
        return Err(BuildError::InvalidDuration(
            "custom duration must span a whole number of samples",
        ));
    }
    let count = sample_slots / i128::from(denominator);
    let limit = MAX_CUSTOM_SAMPLES - 2 * usize::from(sample_rate.is_some());
    if count > limit as i128 {
        return Err(BuildError::LimitExceeded(
            "custom waveform exceeds the sample limit",
        ));
    }
    let interval = denominator as f64 / numerator as f64;
    Ok((0..count)
        .map(|index| envelope((index as f64 + 0.5) * interval))
        .collect())
}

fn sum_sample_values(samples: &[f64]) -> f64 {
    // Compensate for rounding when positive and negative samples cancel.
    let (mut sum, mut correction) = (0.0_f64, 0.0);
    for &sample in samples {
        let next = sum + sample;
        correction += if sum.abs() >= sample.abs() {
            (sum - next) + sample
        } else {
            (sample - next) + sum
        };
        sum = next;
    }
    sum + correction
}

fn area_peak(amplitude: &Expr, ceiling: Option<f64>) -> BuildResult<Option<(f64, f64)>> {
    match ceiling {
        Some(ceiling) => Ok(amplitude
            .literal_float()?
            .map(|value| (value.abs(), ceiling))),
        None => Ok(None),
    }
}

fn fixed_area_amplitude(response: f64, area: Expr) -> BuildResult<Expr> {
    let reciprocal = response.recip();
    if !response.is_finite() || !reciprocal.is_finite() {
        return Err(BuildError::InvalidWaveform(
            "an area pulse needs a finite amplitude scale",
        ));
    }
    Ok(match area.literal_float()? {
        Some(value) => (value / response).into(),
        None => area * reciprocal,
    })
}

fn gaussian_sample(offset_sigma: f64) -> f64 {
    (-0.5 * offset_sigma * offset_sigma).exp()
}

fn gaussian_square_sample(cycles: i64, sigma: f64, edge: i64, time: f64) -> f64 {
    let edge = edge as f64;
    let distance = (edge - time).max(time - (cycles as f64 - edge)).max(0.0);
    gaussian_sample(distance / sigma)
}

fn gaussian_square_edge(sigma: f64) -> BuildResult<i64> {
    let both = (sigma * 4.0 - 1e-9).ceil().max(2.0);
    if !sigma.is_finite() || sigma <= 0.0 || both >= i64::MAX as f64 {
        return Err(BuildError::InvalidDuration(
            "Gaussian-square edges must have a positive finite length in cycles",
        ));
    }
    Ok((both as i64 + 1) / 2)
}
