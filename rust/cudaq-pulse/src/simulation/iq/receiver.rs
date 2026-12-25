// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::{Error, IqRelaxation, IqTransitionRelaxation, invalid};

/// One stage of a dispersive readout's amplifier chain.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct IqAmplifier {
    /// Power gain in decibels.
    pub gain_db: f64,
    /// Input-referred noise temperature in kelvin.
    pub noise_temperature_k: f64,
}

/// Receiver settings for dispersive readout IQ.
#[derive(Clone, Copy, Debug, Default)]
pub struct IqReceiver<'a> {
    /// Resonator frequency in Hz. The default is the initial readout tone.
    pub resonator_frequency_hz: Option<f64>,
    /// Receiver phase in radians.
    pub phase_rad: f64,
    /// Delay from resonator to receiver in nanoseconds.
    pub delay_ns: f64,
    /// Power loss from the resonator to the receiver, in decibels.
    pub loss_db: f64,
    /// Amplifiers in signal order. A populated chain sets the gain and
    /// efficiency, and gives IQ values in its output units.
    pub amplifiers: &'a [IqAmplifier],
    /// Regular readout integration length in cycles. The default is its pulse length.
    pub integration_cycles: Option<i64>,
    /// Optional relaxation of the measured qudit.
    pub relaxation: Option<IqRelaxation>,
    /// Transition-specific relaxation of the measured qudit.
    pub transition_relaxation: Option<IqTransitionRelaxation<'a>>,
}

pub(super) struct ReceiverGain {
    pub(super) signal_power: f64,
    pub(super) noise_voltage: f64,
}

impl IqReceiver<'_> {
    pub(super) fn gain(
        &self,
        efficiency: f64,
        frequency: Option<f64>,
    ) -> Result<ReceiverGain, Error> {
        const MAX_DB: f64 = 1000.0;
        if !(0.0..=MAX_DB).contains(&self.loss_db) {
            return Err(invalid("IQ receiver loss must lie in [0, 1000] dB"));
        }
        let transmission = 10.0_f64.powf(-self.loss_db / 10.0);
        if self.amplifiers.is_empty() {
            return Ok(ReceiverGain {
                signal_power: efficiency * transmission,
                noise_voltage: 1.0,
            });
        }
        let frequency = frequency
            .filter(|f| f.is_finite() && *f > 0.0)
            .ok_or_else(|| {
                invalid("the IQ amplifier chain needs a positive resonator frequency")
            })?;
        const PLANCK: f64 = 6.626_070_15e-34;
        const BOLTZMANN: f64 = 1.380_649e-23;
        let photon_temperature = (PLANCK / BOLTZMANN) * frequency;
        let mut total_db = 0.0;
        let mut gain = 1.0;
        let mut added = 0.0;
        for stage in self.amplifiers {
            total_db += stage.gain_db;
            if !(-MAX_DB..=MAX_DB).contains(&total_db) {
                return Err(invalid(
                    "cumulative IQ amplifier gain must lie in [-1000, 1000] dB",
                ));
            }
            let temperature = stage.noise_temperature_k;
            if !temperature.is_finite() || temperature < 0.0 {
                return Err(invalid(
                    "IQ amplifier noise temperature must be finite and nonnegative",
                ));
            }
            added += temperature / photon_temperature / gain;
            gain = 10.0_f64.powf(total_db / 10.0);
        }
        // The chain efficiency is transmission / (1 + 2 * added). At the
        // output, input loss attenuates the signal and the noise includes the
        // vacuum at the lossy input. Fold the efficiency into the noise gain.
        let noise_voltage = gain.sqrt() * (1.0 + 2.0 * added).sqrt();
        if !noise_voltage.is_finite() {
            return Err(invalid("IQ amplifier noise is outside the finite range"));
        }
        Ok(ReceiverGain {
            signal_power: transmission * gain,
            noise_voltage,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::{IqAmplifier, IqReceiver};

    #[test]
    fn validates_receiver_frequency_loss_and_gain() {
        let stage = IqAmplifier {
            gain_db: 20.0,
            noise_temperature_k: 0.3,
        };
        let receiver = IqReceiver {
            loss_db: 1.0,
            amplifiers: &[stage],
            ..Default::default()
        };
        assert!(receiver.gain(0.5, None).is_err());
        let result = receiver.gain(0.5, Some(6.769e9)).unwrap();
        assert!((result.signal_power - 79.43282347242815).abs() < 1e-12);
        let invalid = IqReceiver {
            loss_db: -1.0,
            ..receiver
        };
        assert!(invalid.gain(0.5, Some(6.769e9)).is_err());
        let excessive = [IqAmplifier {
            gain_db: 1001.0,
            ..stage
        }];
        let invalid = IqReceiver {
            amplifiers: &excessive,
            ..receiver
        };
        assert!(invalid.gain(0.5, Some(6.769e9)).is_err());
    }
}
