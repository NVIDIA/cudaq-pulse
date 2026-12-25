// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::f64::consts::TAU;

use crate::{Error, PulseKind, Scheduled, export::Expression};

use super::{Complex64, SimulationResult, ensemble::Sampler};

/// Dispersive response with a square readout at the resonator frequency.
#[derive(Clone, Copy, Debug)]
pub struct SquareIqModel {
    /// Dispersive shift χ in Hz. Level k shifts the resonator by (2k − 1)χ.
    pub dispersive_shift_hz: f64,
    /// Full resonator linewidth in Hz.
    pub linewidth_hz: f64,
    /// Steady-state photon number for unit drive amplitude at the midpoint.
    pub photons_at_unit_amplitude: f64,
    /// Measurement efficiency, between zero and one.
    pub efficiency: f64,
}

/// Seeded IQ points for one square readout, with traces drawn one shot at a time.
pub struct SquareIq {
    seed: u64,
    dt_ns: f64,
    cycles: usize,
    responses: Vec<Response>,
    levels: Vec<usize>,
    points: Vec<Complex64>,
}

impl SquareIqModel {
    /// Draw one point per shot, in the order of the simulation's true records.
    ///
    /// The program must have one constant square readout and the receiver
    /// integrates the entire pulse with unit weights, no delay, and no added
    /// receiver noise beyond vacuum noise. Each shot must hold its measured
    /// level throughout the readout, as for a qudit that stays in its ground
    /// state. The model starts the resonator empty.
    pub fn sample(
        &self,
        program: &Scheduled,
        result: &SimulationResult,
        seed: u64,
    ) -> Result<SquareIq, Error> {
        let kappa = TAU * self.linewidth_hz * 1e-9;
        let chi = TAU * self.dispersive_shift_hz * 1e-9;
        if !(kappa.is_finite()
            && kappa > 0.0
            && chi.is_finite()
            && self.photons_at_unit_amplitude.is_finite()
            && self.photons_at_unit_amplitude > 0.0
            && (0.0..=1.0).contains(&self.efficiency))
        {
            return Err(invalid("invalid square readout resonator parameters"));
        }
        let [measurement] = result.measurements.as_slice() else {
            return Err(invalid("square IQ needs one measurement"));
        };
        let detail = program.detail()?;
        let mut readouts = detail
            .pulses
            .iter()
            .filter(|pulse| pulse.kind == PulseKind::Readout);
        let pulse = readouts
            .next()
            .filter(|pulse| pulse.qudit == Some(measurement.qudit))
            .ok_or_else(|| invalid("the readout is absent from the schedule"))?;
        if readouts.next().is_some() || !detail.acquisitions.is_empty() {
            return Err(invalid("square IQ needs one readout pulse"));
        }
        let dt_ns = 1.0 / detail.clock_ghz;
        let (Some(start), Some(duration)) = (pulse.start_cycles, pulse.duration_cycles) else {
            return Err(invalid("square IQ needs a concrete readout schedule"));
        };
        let cycles = usize::try_from(duration)
            .ok()
            .filter(|cycles| *cycles > 0)
            .ok_or_else(|| invalid("square IQ needs a positive readout duration"))?;
        let end = start
            .checked_add(duration)
            .ok_or_else(|| invalid("readout end overflows"))?;
        if measurement.start_ns != start as f64 / detail.clock_ghz
            || measurement.end_ns != end as f64 / detail.clock_ghz
        {
            return Err(invalid("readout timing disagrees with the simulation"));
        }
        let envelope = pulse
            .waveform
            .and_then(|index| detail.waveform(index))
            .filter(|wave| wave.shape == "square")
            .and_then(|wave| wave.params.as_ref())
            .ok_or_else(|| invalid("square IQ needs a constant square envelope"))?;
        let amplitude = |name| match envelope.get(name) {
            Some(Some(Expression::Scalar(value) | Expression::Constant { value })) => {
                Ok(value.real())
            }
            None if name == "amplitude_imag" => Ok(0.0),
            _ => Err(invalid("square IQ needs a constant square amplitude")),
        };
        let drive = Complex64::new(amplitude("amplitude")?, amplitude("amplitude_imag")?);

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
            .ok_or_else(|| invalid("square IQ needs simulated shots"))?;
        let levels = records
            .iter()
            .map(|row| {
                let [level] = row.as_slice() else {
                    return Err(invalid("square IQ needs one level per shot"));
                };
                usize::try_from(*level)
                    .ok()
                    .filter(|&level| level < level_count)
                    .ok_or_else(|| invalid("a shot has no valid readout level"))
            })
            .collect::<Result<Vec<_>, _>>()?;

        let signal = scale(
            drive,
            self.photons_at_unit_amplitude.sqrt()
                * (kappa / 2.0).hypot(chi)
                * (self.efficiency * kappa).sqrt(),
        );
        let responses = (0..level_count)
            .map(|level| {
                Response::new(
                    signal,
                    kappa / 2.0,
                    (2.0 * level as f64 - 1.0) * chi,
                    dt_ns,
                    cycles,
                )
            })
            .collect::<Vec<_>>();
        if responses.iter().any(|response| {
            !(response.point.real.is_finite() && response.point.imaginary.is_finite())
        }) {
            return Err(invalid(
                "square readout response is outside the finite range",
            ));
        }
        let mut random = Sampler(seed ^ 0xa41c_8f87_b8b1_67ec);
        let points = levels
            .iter()
            .map(|&level| add(responses[level].point, vacuum(&mut random)))
            .collect();
        Ok(SquareIq {
            seed,
            dt_ns,
            cycles,
            responses,
            levels,
            points,
        })
    }
}

impl SquareIq {
    /// Integrated points in shot order.
    pub fn points(&self) -> &[Complex64] {
        &self.points
    }

    /// Samples in one shot's trace, one per program cycle.
    pub fn cycles(&self) -> usize {
        self.cycles
    }

    /// Draw a trace conditional on its point. Its sum times `dt / sqrt(duration)`
    /// reproduces that point. Repeated reads of the shot draw the same trace.
    pub fn trace(&self, shot: usize) -> Result<Vec<Complex64>, Error> {
        let &level = self
            .levels
            .get(shot)
            .ok_or_else(|| invalid("IQ shot is out of range"))?;
        let response = &self.responses[level];
        let mut random = Sampler(
            self.seed ^ 0xfe62_51ac_8069_35db ^ (shot as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15),
        );
        let mut trace = Vec::new();
        trace
            .try_reserve_exact(self.cycles)
            .map_err(|_| invalid("IQ trace is too large"))?;
        let mut field = response.first;
        let mut sum = Complex64::default();
        let noise_scale = 1.0 / self.dt_ns.sqrt();
        for _ in 0..self.cycles {
            let sample = add(
                sub(response.steady, field),
                scale(vacuum(&mut random), noise_scale),
            );
            trace.push(sample);
            sum = add(sum, sample);
            field = multiply(field, response.decay);
        }
        let correction = sub(
            scale(
                self.points[shot],
                1.0 / (self.dt_ns * self.cycles as f64).sqrt(),
            ),
            scale(sum, 1.0 / self.cycles as f64),
        );
        for value in &mut trace {
            *value = add(*value, correction);
        }
        Ok(trace)
    }
}

struct Response {
    steady: Complex64,
    first: Complex64,
    decay: Complex64,
    point: Complex64,
}

impl Response {
    fn new(signal: Complex64, damping: f64, detuning: f64, dt: f64, cycles: usize) -> Self {
        let lambda = Complex64::new(damping, detuning);
        let steady = divide(signal, lambda);
        let decay = scale(
            Complex64::new((detuning * dt).cos(), (-detuning * dt).sin()),
            (-damping * dt).exp(),
        );
        let first = multiply(steady, cycle_average(damping, detuning, dt));
        let duration = dt * cycles as f64;
        let average = multiply(
            steady,
            sub(
                Complex64::new(1.0, 0.0),
                cycle_average(damping, detuning, duration),
            ),
        );
        let point = scale(average, duration.sqrt());
        Self {
            steady,
            first,
            decay,
            point,
        }
    }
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
