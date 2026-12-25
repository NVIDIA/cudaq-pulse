// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use crate::ReadoutSignal;

use super::{
    Cavity, Complex64, Error, History, IqRelaxation, IqResonator, Response, Sampler, Signal, add,
    cycle_count, invalid, scale, vacuum,
};

/// Receiver settings for drawing IQ operands of classical callbacks.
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
    /// Optional two-level relaxation of the measured qudit.
    pub relaxation: Option<IqRelaxation>,
}

/// Model to use when a classical callback asks for IQ from a given carrier.
#[derive(Clone, Copy, Debug)]
pub struct IqCallbackModel {
    /// Physical carrier ID.
    pub qudit: i64,
    /// Resonator and measurement efficiency.
    pub resonator: IqResonator,
    /// Receiver and optional relaxation settings.
    pub receiver: IqReceiver,
}

pub(in crate::simulation) struct CallbackPoint {
    level: usize,
    excited_at_end: f64,
    duration: f64,
    relaxation: Option<IqRelaxation>,
    signal: Signal,
    resonator: Vec<Cavity>,
    receiver: Complex64,
    fixed: Vec<Response>,
    noise_scale: f64,
}

impl IqCallbackModel {
    pub(in crate::simulation) fn point(
        &self,
        readout: &ReadoutSignal,
        clock: f64,
        level: usize,
        populations: &[f64],
    ) -> Result<CallbackPoint, Error> {
        if readout.envelope.is_empty() || level >= populations.len() {
            return Err(invalid(
                "the IQ argument's readout envelope or level is unresolved",
            ));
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
        if let Some(relaxation) = receiver.relaxation {
            if populations.len() != 2 {
                return Err(invalid("IQ relaxation needs a two-level qudit"));
            }
            relaxation.validate(duration)?;
        }
        let signal = Signal::with_receiver(
            readout.envelope.clone(),
            weights,
            readout.offset_cycles,
            readout.acquisition,
            1.0 / clock,
            readout.frequency_hz,
            &receiver,
        )?;
        let (resonator, gain) = self.resonator.cavities(&signal, populations.len())?;
        let fixed = (0..populations.len())
            .map(|level| signal.response(&resonator, gain, History::fixed(level)))
            .collect();
        let noise_scale = (signal.weight_power()? / signal.weights.len() as f64).sqrt();
        Ok(CallbackPoint {
            level,
            excited_at_end: populations.get(1).copied().unwrap_or(0.0),
            duration,
            relaxation: receiver.relaxation,
            signal,
            resonator,
            receiver: gain,
            fixed,
            noise_scale,
        })
    }
}

impl CallbackPoint {
    pub(in crate::simulation) fn sample(&self, random: &mut Sampler) -> Complex64 {
        let history = self.relaxation.map_or_else(
            || History::fixed(self.level),
            |relaxation| {
                relaxation.draw(
                    &self.signal,
                    self.duration,
                    self.excited_at_end,
                    self.level,
                    random,
                )
            },
        );
        let point = if history.change.is_some() {
            self.signal
                .response(&self.resonator, self.receiver, history)
                .point
        } else {
            self.fixed[history.level].point
        };
        add(point, scale(vacuum(random), self.noise_scale))
    }
}
