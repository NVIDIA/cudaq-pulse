// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{collections::BTreeMap, fmt};

use super::{TransmonCircuit, TuningError};
use crate::{
    classical::calibration::{GoldenSection, golden_section_step},
    formatting::PythonFloat,
    system::dressing,
};

type CircuitEnergies = (f64, f64);

/// Two transmon circuits coupled through charge, with level states ordered as `(a, b)`.
#[doc = include_str!("../../python_links/system/tuning/ChargeCoupledPair.md")]
#[derive(Clone, Debug, PartialEq)]
pub struct ChargeCoupledPair {
    a: TransmonCircuit,
    b: TransmonCircuit,
    g_c_hz: f64,
    level_count: usize,
}

struct Crossing {
    center: f64,
    held_flux: f64,
    holds_first: bool,
}

impl ChargeCoupledPair {
    /// Set the charge-coupling strength and retain at least two levels per circuit.
    pub fn new(
        a: TransmonCircuit,
        b: TransmonCircuit,
        g_c_hz: f64,
        level_count: usize,
    ) -> Result<Self, TuningError> {
        if !(2..=dressing::TRANSMON_CHARGE_STATES).contains(&level_count) {
            return Err(TuningError::InvalidLevelCount(level_count));
        }
        if !g_c_hz.is_finite() {
            return Err(TuningError::NonfiniteChargeCoupling);
        }
        Ok(Self {
            a,
            b,
            g_c_hz,
            level_count,
        })
    }

    /// Circuit for the first coordinate of a product state.
    #[doc = include_str!("../../python_links/system/tuning/ChargeCoupledPair/a.md")]
    pub fn a(&self) -> &TransmonCircuit {
        &self.a
    }

    /// Circuit for the second coordinate of a product state.
    #[doc = include_str!("../../python_links/system/tuning/ChargeCoupledPair/b.md")]
    pub fn b(&self) -> &TransmonCircuit {
        &self.b
    }

    /// Charge-coupling strength in hertz.
    #[doc = include_str!("../../python_links/system/tuning/ChargeCoupledPair/g_c_hz.md")]
    pub fn g_c_hz(&self) -> f64 {
        self.g_c_hz
    }

    /// Number of retained levels per circuit.
    #[doc = include_str!("../../python_links/system/tuning/ChargeCoupledPair/level_count.md")]
    pub fn level_count(&self) -> usize {
        self.level_count
    }

    /// Pair Hamiltonian in hertz, with row `a * level_count + b` for state `(a, b)`.
    #[doc = include_str!("../../python_links/system/tuning/ChargeCoupledPair/hamiltonian.md")]
    pub fn hamiltonian(&self, flux_a: f64, flux_b: f64) -> Result<Vec<Vec<f64>>, TuningError> {
        let (a, b) = self.energies(flux_a, flux_b)?;
        dressing::transmon_pair_hamiltonian(a, b, self.g_c_hz, self.level_count).map_err(spectrum)
    }

    /// Dressed energy at each product state, assigned by largest overlap.
    #[doc = include_str!("../../python_links/system/tuning/ChargeCoupledPair/dressed_spectrum.md")]
    pub fn dressed_spectrum(
        &self,
        flux_a: f64,
        flux_b: f64,
    ) -> Result<BTreeMap<(usize, usize), f64>, TuningError> {
        let n = self.level_count;
        Ok(self
            .spectrum(flux_a, flux_b)?
            .into_iter()
            .enumerate()
            .map(|(index, energy)| ((index / n, index % n), energy))
            .collect())
    }

    /// Exchange strength of the single-excitation manifold at the given fluxes.
    #[doc = include_str!("../../python_links/system/tuning/ChargeCoupledPair/j_qq_hz.md")]
    pub fn j_qq_hz(&self, flux_a: f64, flux_b: f64) -> Result<f64, TuningError> {
        let a = self.a.charge_matrix(flux_a, 2)?;
        let b = self.b.charge_matrix(flux_b, 2)?;
        Ok(self.g_c_hz * a[0][1] * b[0][1])
    }

    /// Exchange strength when the two circuits are tuned to the given 0–1 frequencies.
    #[doc = include_str!("../../python_links/system/tuning/ChargeCoupledPair/exchange_hz.md")]
    pub fn exchange_hz(&self, f01_a_hz: f64, f01_b_hz: f64) -> Result<f64, TuningError> {
        self.j_qq_hz(
            self.a.flux_for_f01(f01_a_hz, 1e-9)?,
            self.b.flux_for_f01(f01_b_hz, 1e-9)?,
        )
    }

    /// Static ZZ, computed as E11 − E10 − E01 + E00.
    #[doc = include_str!("../../python_links/system/tuning/ChargeCoupledPair/idle_zz_hz.md")]
    pub fn idle_zz_hz(&self, flux_a: f64, flux_b: f64) -> Result<f64, TuningError> {
        self.require_levels(2)?;
        let levels = self.spectrum(flux_a, flux_b)?;
        let n = self.level_count;
        Ok(levels[n + 1] - levels[n] - levels[1] + levels[0])
    }

    /// Dressed energy difference E11 − E02.
    #[doc = include_str!("../../python_links/system/tuning/ChargeCoupledPair/gap_11_02_hz.md")]
    pub fn gap_11_02_hz(&self, flux_a: f64, flux_b: f64) -> Result<f64, TuningError> {
        self.require_levels(3)?;
        let levels = self.spectrum(flux_a, flux_b)?;
        Ok(levels[self.level_count + 1] - levels[2])
    }

    /// Splitting of the two eigenstates that overlap most with the 11 and 02 states.
    #[doc = include_str!("../../python_links/system/tuning/ChargeCoupledPair/splitting_11_02_hz.md")]
    pub fn splitting_11_02_hz(&self, flux_a: f64, flux_b: f64) -> Result<f64, TuningError> {
        self.require_levels(3)?;
        let (a, b) = self.energies(flux_a, flux_b)?;
        dressing::transmon_pair_splitting(a, b, self.g_c_hz, self.level_count).map_err(spectrum)
    }

    /// Find half the minimum avoided-crossing splitting over a flux interval.
    /// The sweep stays within the two sweet spots of the tuned circuit.
    #[doc = include_str!("../../python_links/system/tuning/ChargeCoupledPair/j2_hz.md")]
    pub fn j2_hz(&self, interaction_frequency_hz: f64, span: f64) -> Result<f64, TuningError> {
        if !span.is_finite() || span < 0.0 {
            return Err(TuningError::InvalidFluxParameter("span"));
        }
        self.crossing_splitting(&self.crossing(interaction_frequency_hz)?, span)
    }

    fn crossing(&self, interaction_frequency_hz: f64) -> Result<Crossing, TuningError> {
        self.require_levels(3)?;
        if !interaction_frequency_hz.is_finite() {
            return Err(TuningError::FrequencyOutsideRange(interaction_frequency_hz));
        }
        let upper = self.b.f12_hz(0.0)?;
        let lower = self.b.f12_hz(0.5)?;
        let in_range = (upper.min(lower)..=upper.max(lower)).contains(&interaction_frequency_hz);
        let (center, held_flux) = if in_range {
            (
                self.b.flux_for_f12(interaction_frequency_hz, 1e-9)?,
                self.a.flux_for_f01(interaction_frequency_hz, 1e-9)?,
            )
        } else {
            let (flux, frequency) = if (upper - interaction_frequency_hz).abs()
                < (lower - interaction_frequency_hz).abs()
            {
                (0.0, upper)
            } else {
                (0.5, lower)
            };
            (self.a.flux_for_f01(frequency, 1e-9)?, flux)
        };
        Ok(Crossing {
            center,
            held_flux,
            holds_first: in_range,
        })
    }

    fn crossing_splitting(&self, crossing: &Crossing, span: f64) -> Result<f64, TuningError> {
        let splitting = |offset| {
            if crossing.holds_first {
                self.splitting_11_02_hz(crossing.held_flux, offset)
            } else {
                self.splitting_11_02_hz(offset, crossing.held_flux)
            }
        };
        let low = (crossing.center - span).max(0.0);
        let high = (crossing.center + span).min(0.5);
        let mut search = GoldenSection::start(low, high, 1e-10)
            .map_err(|error| TuningError::Spectrum(error.to_string()))?;
        while !search.converged() {
            let cost = splitting(search.next_point())?;
            (search, _, _) = golden_section_step(search, cost);
        }
        let left = if search.fc().is_nan() {
            splitting(search.c())?
        } else {
            search.fc()
        };
        let right = if search.fd().is_nan() {
            splitting(search.d())?
        } else {
            search.fd()
        };
        Ok(0.5 * left.min(right))
    }

    fn energies(
        &self,
        flux_a: f64,
        flux_b: f64,
    ) -> Result<(CircuitEnergies, CircuitEnergies), TuningError> {
        Ok((
            (self.a.ec_hz(), self.a.ej_hz(flux_a)?),
            (self.b.ec_hz(), self.b.ej_hz(flux_b)?),
        ))
    }

    fn spectrum(&self, flux_a: f64, flux_b: f64) -> Result<Vec<f64>, TuningError> {
        let (a, b) = self.energies(flux_a, flux_b)?;
        dressing::transmon_pair_spectrum(a, b, self.g_c_hz, self.level_count).map_err(spectrum)
    }

    fn require_levels(&self, minimum: usize) -> Result<(), TuningError> {
        if self.level_count < minimum {
            return Err(TuningError::InvalidLevelCount(self.level_count));
        }
        Ok(())
    }
}

impl fmt::Display for ChargeCoupledPair {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "ChargeCoupledPair(a={}, b={}, g_c_hz={}, level_count={})",
            self.a,
            self.b,
            PythonFloat(self.g_c_hz),
            self.level_count
        )
    }
}

fn spectrum(error: dressing::SpectrumError) -> TuningError {
    TuningError::Spectrum(error.to_string())
}

/// Fit the charge-coupling strength to a measured avoided crossing in hertz.
///
/// ```
/// use cudaq_pulse::system::{MeasurementCalibration, tuning::anchored_charge_coupling_hz};
///
/// let calibration = MeasurementCalibration::load(None, None)?;
/// let measured = calibration
///     .entry(&["coupling", "overrides", "X2-D4", "g_11_20"])
///     .expect("the shipped calibration contains the X2-D4 measurement");
/// let coupling = anchored_charge_coupling_hz(
///     calibration.circuit("D4")?,
///     calibration.circuit("X2")?,
///     measured["value"].as_f64().unwrap(),
///     measured["at_interaction_frequency_hz"].as_f64().unwrap(),
///     5,
/// )?;
/// assert!(coupling.is_finite() && coupling > 0.0);
/// println!("{:.3} MHz", coupling / 1e6);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[doc = include_str!("../../python_links/system/tuning/anchored_charge_coupling_hz.md")]
pub fn anchored_charge_coupling_hz(
    data: TransmonCircuit,
    auxiliary: TransmonCircuit,
    g_11_20_hz: f64,
    interaction_frequency_hz: f64,
    level_count: usize,
) -> Result<f64, TuningError> {
    if !g_11_20_hz.is_finite() || g_11_20_hz <= 0.0 {
        return Err(TuningError::InvalidAnchor);
    }
    let mut pair = ChargeCoupledPair::new(
        data,
        auxiliary,
        g_11_20_hz / std::f64::consts::SQRT_2,
        level_count,
    )?;
    let crossing = pair.crossing(interaction_frequency_hz)?;
    for _ in 0..8 {
        let j2 = pair.crossing_splitting(&crossing, 0.02)?;
        if j2 <= 0.0 || !j2.is_finite() {
            return Err(TuningError::DegenerateCrossing);
        }
        let step = g_11_20_hz / j2;
        pair.g_c_hz *= step;
        if !pair.g_c_hz.is_finite() {
            return Err(TuningError::NonfiniteChargeCoupling);
        }
        if (step - 1.0).abs() < 1e-12 {
            break;
        }
    }
    Ok(pair.g_c_hz)
}
