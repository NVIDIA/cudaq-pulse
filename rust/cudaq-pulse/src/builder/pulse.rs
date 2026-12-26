// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use num_traits::ToPrimitive;

use super::{
    BuildError, BuildResult, Condition, DriveLine, Duration, Expr, KernelBuilder, Line, LineKey,
    LineKind, Measurement, NumericType, Probe, Qudit, ReadoutLine, ShapeTime, Tone, Waveform,
    Writer, float_bits, regions::text_words, word,
};
use crate::{LineRole, packed_schema as packed, units::Time};

const MAX_CUSTOM_SAMPLES: usize = packed::EXTENDED_PAYLOAD - 3;

impl KernelBuilder<'_> {
    #[track_caller]
    #[doc = include_str!("../python_links/builder/KernelBuilder/gaussian.md")]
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

    #[track_caller]
    #[doc = include_str!("../python_links/builder/KernelBuilder/square.md")]
    pub fn square(
        &mut self,
        duration: impl Into<Duration>,
        amplitude: impl Into<Expr>,
    ) -> BuildResult<Waveform> {
        self.square_complex(duration, amplitude, 0.0)
    }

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

    #[track_caller]
    #[doc = include_str!("../python_links/builder/KernelBuilder/drag.md")]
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

    #[track_caller]
    #[doc = include_str!("../python_links/builder/KernelBuilder/cosine.md")]
    pub fn cosine(
        &mut self,
        duration: impl Into<Duration>,
        amplitude: impl Into<Expr>,
    ) -> BuildResult<Waveform> {
        let duration = duration.into();
        self.warn_duration("cosine", "duration", &duration);
        self.waveform(packed::write_wf_cosine, duration, &[amplitude.into()], &[])
    }

    #[track_caller]
    #[doc = include_str!("../python_links/builder/KernelBuilder/tanh_ramp.md")]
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

    #[track_caller]
    #[doc = include_str!("../python_links/builder/KernelBuilder/gaussian_square.md")]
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

    #[track_caller]
    #[doc = include_str!("../python_links/builder/KernelBuilder/custom.md")]
    pub fn custom(
        &mut self,
        duration: impl Into<Duration>,
        mut envelope: impl FnMut(f64) -> f64,
    ) -> BuildResult<Waveform> {
        let duration = duration.into();
        self.warn_duration("custom", "duration", &duration);
        let count = self.known_duration(duration, 1)?;
        if count as u64 > MAX_CUSTOM_SAMPLES as u64 {
            return Err(BuildError::LimitExceeded(
                "custom waveform exceeds the sample limit",
            ));
        }
        let samples = (0..count)
            .map(|index| envelope(index as f64 + 0.5))
            .collect::<Vec<_>>();
        self.custom_samples(&samples)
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

    #[track_caller]
    #[doc = include_str!("../python_links/builder/KernelBuilder/custom_samples.md")]
    pub fn custom_samples(&mut self, samples: &[f64]) -> BuildResult<Waveform> {
        self.custom_samples_at_rate(samples, None)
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

    #[track_caller]
    #[doc = include_str!("../python_links/builder/KernelBuilder/wf_add.md")]
    pub fn wf_add(&mut self, lhs: Waveform, rhs: Waveform) -> BuildResult<Waveform> {
        self.combine_waveforms(packed::write_wf_add, lhs, rhs)
    }
    #[track_caller]
    #[doc = include_str!("../python_links/builder/KernelBuilder/wf_sub.md")]
    pub fn wf_sub(&mut self, lhs: Waveform, rhs: Waveform) -> BuildResult<Waveform> {
        self.combine_waveforms(packed::write_wf_sub, lhs, rhs)
    }
    #[track_caller]
    #[doc = include_str!("../python_links/builder/KernelBuilder/wf_mul.md")]
    pub fn wf_mul(&mut self, lhs: Waveform, rhs: Waveform) -> BuildResult<Waveform> {
        self.combine_waveforms(packed::write_wf_mul, lhs, rhs)
    }
    #[track_caller]
    #[doc = include_str!("../python_links/builder/KernelBuilder/wf_neg.md")]
    pub fn wf_neg(&mut self, waveform: Waveform) -> BuildResult<Waveform> {
        self.unary_waveform(packed::write_wf_neg, waveform)
    }
    #[track_caller]
    #[doc = include_str!("../python_links/builder/KernelBuilder/derivative.md")]
    pub fn derivative(&mut self, waveform: Waveform) -> BuildResult<Waveform> {
        self.unary_waveform(packed::write_wf_derivative, waveform)
    }

    #[track_caller]
    #[doc = include_str!("../python_links/builder/KernelBuilder/wf_scale.md")]
    pub fn wf_scale(
        &mut self,
        waveform: Waveform,
        factor: impl Into<Expr>,
    ) -> BuildResult<Waveform> {
        let source = self.value_id(waveform.value)?;
        let id = self.reserve(1)?;
        let factor = self.numeric(&factor.into(), NumericType::F64)?;
        self.op(packed::write_wf_scale, &[id, source, factor], 0)?;
        Ok(Waveform {
            value: self.value(id),
            ..waveform
        })
    }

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
        Ok(Waveform {
            value: self.value(id),
            has_imaginary: true,
            ..waveform
        })
    }

    #[track_caller]
    #[doc = include_str!("../python_links/builder/KernelBuilder/drive.md")]
    pub fn drive(&mut self, line: &mut DriveLine, waveform: Waveform) -> BuildResult<()> {
        let tone = line.tone();
        self.drive_with_tone(line, waveform, tone)
    }

    #[track_caller]
    pub fn drive_with_tone(
        &mut self,
        line: &mut DriveLine,
        waveform: Waveform,
        tone: Tone,
    ) -> BuildResult<()> {
        let line_id = self.line_state(line.0)?.id;
        let waveform = self.value_id(waveform.value)?;
        let tone_id = self.tone_id(tone)?;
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

    #[track_caller]
    #[doc = include_str!("../python_links/builder/KernelBuilder/readout.md")]
    pub fn readout(
        &mut self,
        line: &mut ReadoutLine,
        waveform: Waveform,
    ) -> BuildResult<Measurement> {
        let tone = line.tone();
        self.readout_with_tone(line, waveform, tone)
    }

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

    #[track_caller]
    #[doc = include_str!("../python_links/builder/KernelBuilder/probe.md")]
    pub fn probe(&mut self, line: &mut ReadoutLine, waveform: Waveform) -> BuildResult<Probe> {
        let tone = line.tone();
        self.measure_on_line(packed::write_probe, line.0, waveform, tone)
            .map(Probe)
    }

    #[track_caller]
    #[doc = include_str!("../python_links/builder/KernelBuilder/acquire.md")]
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

    #[track_caller]
    #[doc = include_str!("../python_links/builder/KernelBuilder/wait.md")]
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

    #[track_caller]
    #[doc = include_str!("../python_links/builder/KernelBuilder/sync.md")]
    pub fn sync(&mut self, lines: &mut [Line<'_>]) -> BuildResult<()> {
        if let [line] = lines {
            self.line_state(line.key())?;
            return Ok(());
        }
        if lines.is_empty() {
            return Err(BuildError::InvalidInput("sync needs at least one line"));
        }
        let mut states = Vec::with_capacity(lines.len());
        let mut seen = std::collections::BTreeSet::new();
        for line in lines.iter() {
            let key = line.key();
            let state = self.line_state(key)?;
            if !seen.insert(key.index) {
                return Err(BuildError::InvalidInput("sync lines must be distinct"));
            }
            states.push((key.index, state));
        }
        let result = self.reserve(states.len())?;
        let mut payload = vec![word(states.len())?];
        for (offset, (_, state)) in states.iter().enumerate() {
            payload.extend([state.id, result + word(offset)?, state.kind.sync_code()]);
        }
        self.op(packed::write_sync, &payload, 0)?;
        for (offset, (index, _)) in states.into_iter().enumerate() {
            self.lines[index].id = result + word(offset)?;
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
    #[doc = include_str!("../python_links/builder/KernelBuilder/expectation.md")]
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

    #[track_caller]
    #[doc = include_str!("../python_links/builder/KernelBuilder/shift_phase.md")]
    pub fn shift_phase(&mut self, tone: Tone, radians: impl Into<Expr>) -> BuildResult<()> {
        self.update_tone(packed::write_shift_phase, tone, radians.into())
    }
    #[track_caller]
    pub fn set_phase(&mut self, tone: Tone, radians: impl Into<Expr>) -> BuildResult<()> {
        self.update_tone(packed::write_set_phase, tone, radians.into())
    }
    #[track_caller]
    #[doc = include_str!("../python_links/builder/KernelBuilder/shift_frequency.md")]
    pub fn shift_frequency(&mut self, tone: Tone, hertz: impl Into<Expr>) -> BuildResult<()> {
        let hertz = hertz.into();
        self.warn_frequency("shift_frequency", &hertz, 1e-6);
        self.update_tone(packed::write_shift_freq, tone, hertz)
    }
    #[track_caller]
    #[doc = include_str!("../python_links/builder/KernelBuilder/set_frequency.md")]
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
        for float in floats {
            float.literal_float()?;
        }
        let result = self.reserve(1)?;
        let (duration_operand, known_duration, mut mask) = match duration {
            Duration::Cycles(cycles) => (cycles, Some(cycles), 0),
            Duration::Expression(expression) => {
                (self.numeric(&expression, NumericType::I64)?, None, 1 << 1)
            }
            Duration::Time(_) => unreachable!("resolved duration"),
        };
        let mut payload = vec![result, duration_operand];
        for (index, value) in floats.iter().enumerate() {
            payload.push(self.float_operand(value, index + 2, &mut mask)?);
        }
        payload.extend_from_slice(tail);
        self.op(writer, &payload, mask)?;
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
        Ok(Waveform {
            value: self.value(result),
            duration: lhs.duration.or(rhs.duration),
            has_imaginary: lhs.has_imaginary || rhs.has_imaginary,
        })
    }

    #[track_caller]
    fn unary_waveform(&mut self, writer: Writer, waveform: Waveform) -> BuildResult<Waveform> {
        let source = self.value_id(waveform.value)?;
        let result = self.reserve(1)?;
        self.op(writer, &[result, source], 0)?;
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
