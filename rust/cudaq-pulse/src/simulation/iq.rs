// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{f64::consts::TAU, ops::Range};

use crate::{
    Detail, Error, Pulse, PulseKind, Scheduled,
    export::{Waveform, sample_waveform},
};

use super::{Complex64, Measurement, SimulationResult, ensemble::Sampler};

mod callback;
mod receiver;
mod relaxation;
mod result;

pub use callback::IqCallbackModel;
pub(super) use callback::{CallbackPoint, DrawnIq};
pub use receiver::{IqAmplifier, IqReceiver};
use relaxation::{History, PreparedRelaxation};
pub use relaxation::{IqRelaxation, IqTransition, IqTransitionRelaxation};
pub use result::IqTrace;
pub(super) use result::{IqResult, IqSources};

/// Physical parameters of a dispersive resonator and receiver.
#[derive(Clone, Copy, Debug)]
pub struct IqResonator {
    /// Dispersive shift χ in Hz. Level k shifts the resonator by (2k − 1)χ.
    pub dispersive_shift_hz: f64,
    /// Full resonator linewidth in Hz.
    pub linewidth_hz: f64,
    /// Steady-state photon number for unit drive amplitude at the midpoint.
    pub photons_at_unit_amplitude: f64,
    /// Measurement efficiency for the vacuum-noise model, between zero and one.
    pub efficiency: f64,
}

/// Dispersive response parameters for the single square-readout convenience method.
pub type SquareIqModel = IqResonator;

/// Select a readout window and describe its receiver.
#[derive(Clone, Copy, Debug, Default)]
pub struct IqWindow<'a> {
    /// Index of the measurement in the simulation result.
    pub measurement: usize,
    /// Resonator frequency in Hz. Omit it to drive at the resonator frequency.
    pub resonator_frequency_hz: Option<f64>,
    /// Receiver phase in radians.
    pub phase_rad: f64,
    /// Delay between the resonator and receiver in nanoseconds.
    pub delay_ns: f64,
    /// Power loss from the resonator to the receiver, in decibels.
    pub loss_db: f64,
    /// Amplifier stages in signal order. A populated chain gives IQ in its output units.
    pub amplifiers: &'a [IqAmplifier],
    /// A regular readout's integration length in cycles. Defaults to the pulse length.
    /// An acquisition takes its length from its weights.
    pub integration_cycles: Option<i64>,
    /// Optional relaxation model for the measured qudit.
    pub relaxation: Option<IqRelaxation>,
    /// Transition-specific relaxation of the measured qudit.
    pub transition_relaxation: Option<IqTransitionRelaxation<'a>>,
}

/// Seeded IQ points for a readout window, with traces drawn one shot at a time.
pub struct ReadoutIq {
    seed: u64,
    signal: Signal,
    weight_power: f64,
    cavities: Vec<Cavity>,
    receiver: Complex64,
    noise_voltage: f64,
    responses: Vec<Response>,
    histories: Vec<History>,
    points: Vec<Complex64>,
}

/// Result of sampling a single square readout.
pub type SquareIq = ReadoutIq;

impl IqResonator {
    /// Draw points for a single constant square readout at the resonator frequency.
    ///
    /// The receiver integrates the entire pulse with unit weights and no delay.
    /// Each shot must hold its measured level throughout the readout.
    pub fn sample(
        &self,
        program: &Scheduled,
        result: &SimulationResult,
        seed: u64,
    ) -> Result<SquareIq, Error> {
        if result.measurements.len() != 1 {
            return Err(invalid("square IQ needs one measurement"));
        }
        self.sample_with_detail(&program.detail()?, result, &IqWindow::default(), seed, true)
    }

    /// Draw one point per shot for a selected readout or weighted acquisition.
    ///
    /// Supply a concrete program and the result of simulating it with shots.
    /// The drive and weights must be supported by [`sample_waveform`]. Every
    /// shot must reach the selected measurement. Without a relaxation model,
    /// each shot holds its measured level throughout the window. The resonator
    /// starts empty. An amplifier chain adds power gain and its own noise.
    pub fn sample_window(
        &self,
        program: &Scheduled,
        result: &SimulationResult,
        window: &IqWindow<'_>,
        seed: u64,
    ) -> Result<ReadoutIq, Error> {
        self.sample_with_detail(&program.detail()?, result, window, seed, false)
    }

    fn sample_with_detail(
        &self,
        detail: &Detail,
        result: &SimulationResult,
        window: &IqWindow<'_>,
        seed: u64,
        square: bool,
    ) -> Result<ReadoutIq, Error> {
        let measurement = result
            .measurements
            .get(window.measurement)
            .ok_or_else(|| invalid("IQ measurement index is out of range"))?;
        let settings = IqReceiver {
            resonator_frequency_hz: window.resonator_frequency_hz,
            phase_rad: window.phase_rad,
            delay_ns: window.delay_ns,
            loss_db: window.loss_db,
            amplifiers: window.amplifiers,
            integration_cycles: window.integration_cycles,
            relaxation: window.relaxation,
            transition_relaxation: window.transition_relaxation,
        };
        let signal = Signal::new(detail, measurement, &settings, square)?;
        let mode = result
            .qudits
            .iter()
            .position(|&qudit| qudit == measurement.qudit)
            .ok_or_else(|| invalid("the readout qudit was not simulated"))?;
        let level_count = *result
            .dims
            .get(mode)
            .ok_or_else(|| invalid("the readout qudit has no level count"))?;
        let records = result
            .true_records()
            .filter(|records| !records.is_empty())
            .ok_or_else(|| invalid("IQ needs simulated shots"))?;
        let levels = records
            .iter()
            .map(|row| {
                row.get(window.measurement)
                    .and_then(|&level| usize::try_from(level).ok())
                    .filter(|&level| level < level_count)
                    .ok_or_else(|| invalid("a shot has no valid readout level"))
            })
            .collect::<Result<Vec<_>, _>>()?;
        let (cavities, receiver, noise_voltage) = self.cavities(&signal, level_count, &settings)?;
        let relaxation = PreparedRelaxation::new(
            window.relaxation,
            window.transition_relaxation,
            level_count,
            measurement.end_ns - measurement.start_ns,
        )?;
        let histories = match relaxation {
            Some(relaxation) => relaxation.histories(
                result,
                window.measurement,
                &signal,
                &levels,
                seed,
                level_count,
            )?,
            None => levels.into_iter().map(History::fixed).collect(),
        };
        let responses = (0..level_count)
            .map(|level| signal.response(&cavities, receiver, &History::fixed(level)))
            .collect::<Vec<_>>();
        if responses.iter().any(|response| {
            !(response.point.real.is_finite() && response.point.imaginary.is_finite())
        }) {
            return Err(invalid("readout response is outside the finite range"));
        }
        let weight_power = signal.weight_power()?;
        let noise_scale = noise_voltage * (weight_power / signal.weights.len() as f64).sqrt();
        let mut random = Sampler(seed ^ 0xa41c_8f87_b8b1_67ec);
        let points = histories
            .iter()
            .map(|history| {
                let point = if !history.changes().is_empty() {
                    signal.response(&cavities, receiver, history).point
                } else {
                    responses[history.level].point
                };
                add(point, scale(vacuum(&mut random), noise_scale))
            })
            .collect();
        Ok(ReadoutIq {
            seed,
            signal,
            weight_power,
            cavities,
            receiver,
            noise_voltage,
            responses,
            histories,
            points,
        })
    }

    fn cavities(
        &self,
        signal: &Signal,
        level_count: usize,
        settings: &IqReceiver<'_>,
    ) -> Result<(Vec<Cavity>, Complex64, f64), Error> {
        let kappa = TAU * self.linewidth_hz * 1e-9;
        let chi = TAU * self.dispersive_shift_hz * 1e-9;
        if !(kappa.is_finite()
            && kappa > 0.0
            && chi.is_finite()
            && self.photons_at_unit_amplitude.is_finite()
            && self.photons_at_unit_amplitude > 0.0
            && (0.0..=1.0).contains(&self.efficiency))
        {
            return Err(invalid("invalid readout resonator parameters"));
        }
        let epsilon = self.photons_at_unit_amplitude.sqrt() * (kappa / 2.0).hypot(chi);
        let gain = settings.gain(self.efficiency, signal.frequency_hz)?;
        let receiver = scale(signal.rotation, (gain.signal_power * kappa).sqrt());
        let cavities = (0..level_count)
            .map(|level| {
                let detuning = (2.0 * level as f64 - 1.0) * chi - signal.detuning;
                Cavity::new(epsilon, kappa / 2.0, detuning, signal.dt_ns)
            })
            .collect();
        Ok((cavities, receiver, gain.noise_voltage))
    }
}

impl ReadoutIq {
    /// Integrated points in shot order.
    pub fn points(&self) -> &[Complex64] {
        &self.points
    }

    /// Samples in one shot's trace, one per program cycle.
    pub fn cycles(&self) -> usize {
        self.signal.weights.len()
    }

    /// Per-cycle weights for reconstructing a point from its trace.
    pub fn weights(&self) -> &[Complex64] {
        &self.signal.weights
    }

    /// Draw a trace conditional on its point. Multiply the trace by the
    /// conjugate weights and sum, then scale by `dt / sqrt(duration)` to
    /// reproduce the point. Repeated reads of a shot draw the same trace.
    pub fn trace(&self, shot: usize) -> Result<Vec<Complex64>, Error> {
        let history = self
            .histories
            .get(shot)
            .ok_or_else(|| invalid("IQ shot is out of range"))?;
        let changed;
        let response = if !history.changes().is_empty() {
            changed = self.signal.response(&self.cavities, self.receiver, history);
            &changed
        } else {
            &self.responses[history.level]
        };
        let seed =
            self.seed ^ 0xfe62_51ac_8069_35db ^ (shot as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        Ok(self.signal.trace(
            response,
            self.points[shot],
            self.weight_power,
            self.noise_voltage,
            Sampler(seed),
        ))
    }
}

#[derive(PartialEq)]
struct Signal {
    envelope: Vec<Complex64>,
    weights: Vec<Complex64>,
    first: i64,
    offset: i64,
    acquisition: bool,
    dt_ns: f64,
    frequency_hz: Option<f64>,
    detuning: f64,
    rotation: Complex64,
}

impl Signal {
    fn new(
        detail: &Detail,
        measurement: &Measurement,
        receiver: &IqReceiver<'_>,
        square: bool,
    ) -> Result<Self, Error> {
        let dt_ns = 1.0 / detail.clock_ghz;
        let matches = |start: Option<i64>, length: Option<i64>| {
            start.zip(length).is_some_and(|(start, length)| {
                start as f64 / detail.clock_ghz == measurement.start_ns
                    && start
                        .checked_add(length)
                        .is_some_and(|end| end as f64 / detail.clock_ghz == measurement.end_ns)
            })
        };
        let regular = detail.pulses.iter().find(|pulse| {
            pulse.kind == PulseKind::Readout
                && pulse.qudit == Some(measurement.qudit)
                && pulse.iteration == measurement.iteration
                && matches(pulse.start_cycles, pulse.duration_cycles)
        });
        let (pulse, offset, weights, acquisition) = if let Some(pulse) = regular {
            let cycles = receiver
                .integration_cycles
                .or(pulse.duration_cycles)
                .ok_or_else(|| invalid("readout has no integration length"))?;
            (
                pulse,
                0,
                vec![Complex64::new(1.0, 0.0); cycle_count(cycles)?],
                false,
            )
        } else {
            if square || receiver.integration_cycles.is_some() {
                return Err(invalid("the regular readout is absent from the schedule"));
            }
            let acquisition = detail
                .acquisitions
                .iter()
                .find(|acquisition| {
                    acquisition.index == measurement.readout
                        && matches(acquisition.window_start_cycles, acquisition.window_cycles)
                        && detail.pulses.get(acquisition.probe).is_some_and(|pulse| {
                            pulse.qudit == Some(measurement.qudit)
                                && pulse.iteration == measurement.iteration
                        })
                })
                .ok_or_else(|| invalid("the acquisition is absent from the schedule"))?;
            let (Some(offset), Some(cycles)) =
                (acquisition.offset_cycles, acquisition.window_cycles)
            else {
                return Err(invalid("acquisition timing must be concrete"));
            };
            (
                &detail.pulses[acquisition.probe],
                offset,
                waveform_samples(detail.waveform(acquisition.weights), cycles)?,
                true,
            )
        };
        let envelope = envelope(detail, pulse, square)?;
        Self::with_receiver(
            envelope,
            weights,
            offset,
            acquisition,
            dt_ns,
            pulse.frequency_hz,
            receiver,
        )
    }

    fn with_receiver(
        envelope: Vec<Complex64>,
        weights: Vec<Complex64>,
        offset: i64,
        acquisition: bool,
        dt_ns: f64,
        tone: Option<f64>,
        receiver: &IqReceiver<'_>,
    ) -> Result<Self, Error> {
        if !(receiver.phase_rad.is_finite()
            && receiver.delay_ns.is_finite()
            && receiver.delay_ns >= 0.0)
        {
            return Err(invalid("invalid IQ receiver phase or delay"));
        }
        let detuning = match receiver.resonator_frequency_hz {
            None => 0.0,
            Some(frequency) if frequency.is_finite() && frequency >= 0.0 => {
                let tone =
                    tone.ok_or_else(|| invalid("the readout tone has no known frequency"))?;
                TAU * (tone - frequency) * 1e-9
            }
            _ => {
                return Err(invalid(
                    "resonator frequency must be finite and nonnegative",
                ));
            }
        };
        let (sin, cos) = (receiver.phase_rad + detuning * receiver.delay_ns).sin_cos();
        let delay = (receiver.delay_ns / dt_ns).round_ties_even();
        if delay >= i64::MAX as f64 {
            return Err(invalid("readout delay exceeds the supported range"));
        }
        let first = offset
            .checked_sub(delay as i64)
            .ok_or_else(|| invalid("readout window offset overflows"))?;
        Ok(Self {
            envelope,
            weights,
            first,
            offset,
            acquisition,
            dt_ns,
            frequency_hz: receiver.resonator_frequency_hz.or(tone),
            detuning,
            rotation: Complex64::new(cos, sin),
        })
    }

    fn weight_power(&self) -> Result<f64, Error> {
        let power = self
            .weights
            .iter()
            .map(|w| w.real * w.real + w.imaginary * w.imaginary)
            .sum::<f64>();
        if power.is_finite() {
            Ok(power)
        } else {
            Err(invalid("readout weights have nonfinite power"))
        }
    }

    fn response(&self, cavities: &[Cavity], receiver: Complex64, history: &History) -> Response {
        let mut window = vec![Complex64::default(); self.weights.len()];
        let end = self.first.saturating_add(self.weights.len() as i64).max(0);
        let mut cavity = &cavities[history.level];
        let mut field = Complex64::default();
        let mut start = 0;
        for &(transition, level) in history.changes() {
            let split = transition.clamp(0, end);
            field = self.advance(cavity, field, start..split, &mut window);
            start = split;
            cavity = &cavities[level];
        }
        self.advance(cavity, field, start..end, &mut window);
        for value in &mut window {
            *value = multiply(receiver, *value);
        }
        let point = scale(
            weighted(&window, &self.weights),
            (self.dt_ns / self.weights.len() as f64).sqrt(),
        );
        Response {
            means: window,
            point,
        }
    }

    fn trace(
        &self,
        response: &Response,
        point: Complex64,
        power: f64,
        noise_voltage: f64,
        mut random: Sampler,
    ) -> Vec<Complex64> {
        if power == 0.0 {
            return response.means.clone();
        }
        let noise_scale = noise_voltage / self.dt_ns.sqrt();
        let mut trace = response
            .means
            .iter()
            .map(|&mean| add(mean, scale(vacuum(&mut random), noise_scale)))
            .collect::<Vec<_>>();
        let normalization = (self.dt_ns / self.weights.len() as f64).sqrt();
        let raw = scale(weighted(&trace, &self.weights), normalization);
        let correction = scale(sub(point, raw), 1.0 / (normalization * power));
        for (value, &weight) in trace.iter_mut().zip(&self.weights) {
            *value = add(*value, multiply(correction, weight));
        }
        trace
    }

    fn advance(
        &self,
        cavity: &Cavity,
        mut field: Complex64,
        cycles: Range<i64>,
        means: &mut [Complex64],
    ) -> Complex64 {
        let driven = cycles.end.min(self.envelope.len() as i64);
        for cycle in cycles.start..driven {
            let envelope = self.envelope[cycle as usize];
            let steady = multiply(cavity.drive, envelope);
            let unsettled = sub(field, steady);
            if cycle >= self.first {
                means[(cycle - self.first) as usize] =
                    add(steady, multiply(unsettled, cavity.carry));
            }
            field = add(steady, multiply(unsettled, cavity.decay));
        }
        let free = cycles.start.max(driven);
        let ringdown = self.first.max(free).min(cycles.end);
        field = multiply(
            field,
            free_decay(
                cavity.damping,
                cavity.detuning,
                (ringdown - free) as f64 * self.dt_ns,
            ),
        );
        for cycle in ringdown..cycles.end {
            means[(cycle - self.first) as usize] = multiply(field, cavity.carry);
            field = multiply(field, cavity.decay);
        }
        field
    }
}

#[derive(PartialEq)]
struct Cavity {
    drive: Complex64,
    decay: Complex64,
    carry: Complex64,
    damping: f64,
    detuning: f64,
}

impl Cavity {
    fn new(epsilon: f64, damping: f64, detuning: f64, dt: f64) -> Self {
        Self {
            drive: divide(
                Complex64::new(epsilon, 0.0),
                Complex64::new(damping, detuning),
            ),
            decay: free_decay(damping, detuning, dt),
            carry: cycle_average(damping, detuning, dt),
            damping,
            detuning,
        }
    }
}

#[derive(PartialEq)]
struct Response {
    means: Vec<Complex64>,
    point: Complex64,
}

fn cycle_count(cycles: i64) -> Result<usize, Error> {
    usize::try_from(cycles)
        .ok()
        .filter(|&cycles| cycles > 0)
        .ok_or_else(|| invalid("IQ needs a positive window length"))
}

fn envelope(detail: &Detail, pulse: &Pulse, square: bool) -> Result<Vec<Complex64>, Error> {
    let waveform = pulse.waveform.and_then(|index| detail.waveform(index));
    if square && !waveform.is_some_and(|waveform| waveform.shape == "square") {
        return Err(invalid("square IQ needs a constant square envelope"));
    }
    let duration = pulse
        .duration_cycles
        .ok_or_else(|| invalid("the readout pulse has no concrete duration"))?;
    waveform_samples(waveform, duration)
}

fn waveform_samples(waveform: Option<&Waveform>, duration: i64) -> Result<Vec<Complex64>, Error> {
    let waveform = waveform.ok_or_else(|| invalid("the readout waveform is absent"))?;
    let count = cycle_count(duration)?;
    // At two samples per cycle, the odd indices are the physics sampler's midpoints.
    let samples = sample_waveform(waveform, duration, 2, 1)
        .map_err(|error| Error::InvalidSimulationInput(error.to_string()))?;
    if count.checked_mul(2) != Some(samples.re.len()) || samples.re.len() != samples.im.len() {
        return Err(invalid(
            "the readout waveform returned a different sample count",
        ));
    }
    Ok(samples
        .re
        .into_iter()
        .zip(samples.im)
        .skip(1)
        .step_by(2)
        .map(|(i, q)| Complex64::new(i, q))
        .collect())
}

fn free_decay(damping: f64, detuning: f64, time: f64) -> Complex64 {
    let (sin, cos) = (-detuning * time).sin_cos();
    scale(Complex64::new(cos, sin), (-damping * time).exp())
}

fn weighted(samples: &[Complex64], weights: &[Complex64]) -> Complex64 {
    samples
        .iter()
        .zip(weights)
        .fold(Complex64::default(), |sum, (&sample, weight)| {
            add(
                sum,
                multiply(sample, Complex64::new(weight.real, -weight.imaginary)),
            )
        })
}

// Average exp(-lambda t) over an interval. Use an expm1 form at small lengths.
fn cycle_average(damping: f64, detuning: f64, time: f64) -> Complex64 {
    let x = -damping * time;
    let angle = detuning * time;
    let carry = Complex64::new(
        -x.exp_m1() + 2.0 * x.exp() * (angle / 2.0).sin().powi(2),
        x.exp() * angle.sin(),
    );
    divide(carry, Complex64::new(-x, angle))
}

fn vacuum(random: &mut Sampler) -> Complex64 {
    let radius = (-(-random.unit()).ln_1p()).sqrt();
    let (sin, cos) = (TAU * random.unit()).sin_cos();
    Complex64::new(radius * cos, radius * sin)
}

fn invalid(reason: &str) -> Error {
    Error::InvalidSimulationInput(reason.to_owned())
}

fn add(a: Complex64, b: Complex64) -> Complex64 {
    Complex64::new(a.real + b.real, a.imaginary + b.imaginary)
}

fn sub(a: Complex64, b: Complex64) -> Complex64 {
    Complex64::new(a.real - b.real, a.imaginary - b.imaginary)
}

fn scale(a: Complex64, by: f64) -> Complex64 {
    Complex64::new(a.real * by, a.imaginary * by)
}

fn multiply(a: Complex64, b: Complex64) -> Complex64 {
    Complex64::new(
        a.real * b.real - a.imaginary * b.imaginary,
        a.real * b.imaginary + a.imaginary * b.real,
    )
}

fn divide(a: Complex64, b: Complex64) -> Complex64 {
    scale(
        multiply(a, Complex64::new(b.real, -b.imaginary)),
        1.0 / (b.real * b.real + b.imaginary * b.imaginary),
    )
}
