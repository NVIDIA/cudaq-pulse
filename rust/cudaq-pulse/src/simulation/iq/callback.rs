// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::sync::Arc;

use crate::ReadoutSignal;

use super::{
    Cavity, Complex64, Error, History, IqRelaxation, IqResonator, Response, Sampler, Signal, add,
    cycle_count, invalid, relaxation::Ladder, scale, vacuum,
};

/// Receiver settings for dispersive readout IQ.
#[derive(Clone, Copy, Debug, Default)]
pub struct IqReceiver {
    /// Resonator frequency in Hz. The default is the initial readout tone.
    pub resonator_frequency_hz: Option<f64>,
    /// Receiver phase in radians.
    pub phase_rad: f64,
    /// Delay from resonator to receiver in nanoseconds.
    pub delay_ns: f64,
    /// Regular readout integration length in cycles. The default is its pulse length.
    pub integration_cycles: Option<i64>,
    /// Optional relaxation of the measured qudit.
    pub relaxation: Option<IqRelaxation>,
}

/// Dispersive IQ model for one carrier in simulation results and callbacks.
#[derive(Clone, Copy, Debug)]
pub struct IqCallbackModel {
    /// Physical carrier ID.
    pub qudit: i64,
    /// Resonator and measurement efficiency.
    pub resonator: IqResonator,
    /// Receiver and optional relaxation settings.
    pub receiver: IqReceiver,
}

#[derive(Clone, PartialEq)]
pub(in crate::simulation) struct CallbackPoint {
    response: Arc<PreparedIq>,
    level: usize,
    excited_at_end: f64,
    start_chances: Vec<f64>,
}

#[derive(PartialEq)]
pub(super) struct PreparedIq {
    duration: f64,
    relaxation: Option<IqRelaxation>,
    ladder: Option<Ladder>,
    signal: Signal,
    resonator: Vec<Cavity>,
    receiver: Complex64,
    fixed: Vec<Response>,
    weight_power: f64,
    noise_scale: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub(in crate::simulation) struct DrawnIq {
    pub(in crate::simulation) point: Complex64,
    history: History,
}

impl IqCallbackModel {
    pub(in crate::simulation) fn point(
        &self,
        readout: &ReadoutSignal,
        clock: f64,
        level: usize,
        populations: &[f64],
    ) -> Result<CallbackPoint, Error> {
        let prepared = Arc::new(self.prepare(readout, clock, populations.len())?);
        CallbackPoint::new(prepared, level, populations)
    }

    pub(super) fn prepare(
        &self,
        readout: &ReadoutSignal,
        clock: f64,
        levels: usize,
    ) -> Result<PreparedIq, Error> {
        if readout.envelope.is_empty() {
            return Err(invalid("the IQ readout envelope is unresolved"));
        }
        let weights = if readout.acquisition {
            if self.receiver.integration_cycles.is_some() {
                return Err(invalid(
                    "an IQ acquisition takes its length from its weights",
                ));
            }
            if readout.weights.len() != cycle_count(readout.window_cycles)? {
                return Err(invalid("the IQ acquisition weights are unresolved"));
            }
            readout.weights.clone()
        } else {
            let cycles = self
                .receiver
                .integration_cycles
                .unwrap_or(readout.window_cycles);
            vec![Complex64::new(1.0, 0.0); cycle_count(cycles)?]
        };
        let receiver = IqReceiver {
            resonator_frequency_hz: self
                .receiver
                .resonator_frequency_hz
                .or(readout.initial_frequency_hz),
            ..self.receiver
        };
        let duration = readout.window_cycles as f64 / clock;
        let ladder = receiver
            .relaxation
            .map(|relaxation| relaxation.ladder(levels, duration))
            .transpose()?
            .flatten();
        let signal = Signal::with_receiver(
            readout.envelope.clone(),
            weights,
            readout.offset_cycles,
            readout.acquisition,
            1.0 / clock,
            readout.frequency_hz,
            &receiver,
        )?;
        let (resonator, gain) = self.resonator.cavities(&signal, levels)?;
        let fixed: Vec<_> = (0..levels)
            .map(|level| signal.response(&resonator, gain, &History::fixed(level)))
            .collect();
        if fixed.iter().any(|response| {
            !(response.point.real.is_finite() && response.point.imaginary.is_finite())
        }) {
            return Err(invalid("readout response is outside the finite range"));
        }
        let weight_power = signal.weight_power()?;
        let noise_scale = (weight_power / signal.weights.len() as f64).sqrt();
        Ok(PreparedIq {
            duration,
            relaxation: receiver.relaxation,
            ladder,
            signal,
            resonator,
            receiver: gain,
            fixed,
            weight_power,
            noise_scale,
        })
    }
}

impl CallbackPoint {
    pub(super) fn new(
        response: Arc<PreparedIq>,
        level: usize,
        populations: &[f64],
    ) -> Result<Self, Error> {
        if level >= populations.len() || level >= response.fixed.len() {
            return Err(invalid("the IQ readout level is out of range"));
        }
        let start_chances = response
            .ladder
            .as_ref()
            .map_or_else(Vec::new, |ladder| ladder.starts(level, populations));
        Ok(Self {
            response,
            level,
            excited_at_end: populations.get(1).copied().unwrap_or(0.0),
            start_chances,
        })
    }

    pub(in crate::simulation) fn sample(&self, random: &mut Sampler) -> DrawnIq {
        let model = &self.response;
        let history = if let Some(ladder) = &model.ladder {
            ladder.draw(&model.signal, self.level, &self.start_chances, random)
        } else if let Some(relaxation) = model.relaxation.filter(|_| model.fixed.len() == 2) {
            relaxation.draw(
                &model.signal,
                model.duration,
                self.excited_at_end,
                self.level,
                random,
            )
        } else {
            History::fixed(self.level)
        };
        let point = if !history.changes().is_empty() {
            model
                .signal
                .response(&model.resonator, model.receiver, &history)
                .point
        } else {
            model.fixed[history.level].point
        };
        DrawnIq {
            point: add(point, scale(vacuum(random), model.noise_scale)),
            history,
        }
    }

    pub(super) fn trace(&self, draw: DrawnIq, random: Sampler) -> super::IqTrace<'_> {
        let model = &self.response;
        let changed;
        let response = if !draw.history.changes().is_empty() {
            changed = model
                .signal
                .response(&model.resonator, model.receiver, &draw.history);
            &changed
        } else {
            &model.fixed[draw.history.level]
        };
        super::IqTrace {
            samples: model
                .signal
                .trace(response, draw.point, model.weight_power, random),
            weights: &model.signal.weights,
            dt_ns: model.signal.dt_ns,
        }
    }
}
