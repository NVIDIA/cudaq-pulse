// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{collections::BTreeMap, fmt};

use serde_json::{Value, json};

use crate::{
    Error,
    formatting::PythonFloat,
    simulation::{
        Complex64, TwoPhotonCoupling, coherent_code_vectors, conjugate, fock_code_vectors, multiply,
    },
};

use super::{Problem, ProblemKind, QuantumSystem, SystemError};

/// Calculate the two-photon exchange operator `a² b†`.
///
/// Both inputs are row-major matrices. The storage operator is square and
/// the buffer operator has the same number of columns. The result is
/// row-major, with one row per storage row and one column per buffer row.
///
/// ```
/// use cudaq_pulse::{simulation::Complex64, system::two_photon_exchange};
///
/// // Three storage levels and two buffer levels, with buffer level varying fastest.
/// let mut storage = [Complex64::default(); 36];
/// let mut buffer = [Complex64::default(); 36];
/// for level in 1..3 {
///     for buffer_level in 0..2 {
///         let row = 2 * (level - 1) + buffer_level;
///         let col = 2 * level + buffer_level;
///         storage[row * 6 + col] = Complex64::new((level as f64).sqrt(), 0.0);
///     }
/// }
/// for level in 0..3 {
///     let row = 2 * level;
///     buffer[row * 6 + row + 1] = Complex64::new(1.0, 0.0);
/// }
/// let exchange = two_photon_exchange(&storage, &buffer)?;
/// assert_eq!(exchange.len(), 36);
/// // This entry takes |2, 0> to |0, 1>.
/// assert_eq!(exchange[10], Complex64::new(std::f64::consts::SQRT_2, 0.0));
/// # Ok::<(), cudaq_pulse::Error>(())
/// ```
#[doc = include_str!("../python_links/system/two_photon_exchange.md")]
pub fn two_photon_exchange(a: &[Complex64], b: &[Complex64]) -> Result<Vec<Complex64>, Error> {
    if a.is_empty() && b.is_empty() {
        return Ok(Vec::new());
    }
    let width = a.len().isqrt();
    if width == 0 || width * width != a.len() || !b.len().is_multiple_of(width) {
        return Err(Error::InvalidSimulationInput(
            "two-photon exchange needs a square storage matrix and matching buffer columns".into(),
        ));
    }
    let squared = operator_product(a, width, width, |row, col| a[row * width + col]);
    let rows = b.len() / width;
    Ok(operator_product(&squared, width, rows, |row, col| {
        conjugate(b[col * width + row])
    }))
}

fn operator_product(
    left: &[Complex64],
    width: usize,
    columns: usize,
    right: impl Fn(usize, usize) -> Complex64,
) -> Vec<Complex64> {
    let mut result = Vec::with_capacity(width * columns);
    for row in left.chunks_exact(width) {
        for col in 0..columns {
            let mut sum = Complex64::default();
            for (index, &value) in row.iter().enumerate() {
                let term = multiply(value, right(index, col));
                sum.real += term.real;
                sum.imaginary += term.imaginary;
            }
            result.push(sum);
        }
    }
    result
}

/// Whether the lossy buffer is modeled as a qudit or eliminated.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CatBuffer {
    /// Keep the buffer as an explicit oscillator in the simulation.
    Modeled,
    /// Use effective storage dissipation after eliminating the buffer.
    Eliminated,
}

/// Parameters of a cat model with two-photon storage–buffer exchange.
#[doc = include_str!("../python_links/system/CatModel.md")]
#[derive(Clone, Debug, PartialEq)]
pub struct CatModel {
    pub(super) cats: BTreeMap<i64, i64>,
    pub(super) photons: BTreeMap<i64, f64>,
    pub(super) levels: BTreeMap<i64, usize>,
    pub(super) dense_up_to: usize,
    pub(super) buffer: CatBuffer,
}

#[derive(Clone, Debug)]
pub(crate) struct CatSimulation {
    pub(crate) model: CatModel,
    pub(crate) pairs: Vec<CatSimulationPair>,
}

#[derive(Clone, Debug)]
pub(crate) struct CatSimulationPair {
    pub(crate) storage: i64,
    pub(crate) buffer: i64,
    pub(crate) strength_hz: Option<f64>,
    pub(crate) control: Option<super::tuning::CouplingControl>,
}

impl CatSimulation {
    pub(crate) fn new(system: &QuantumSystem, model: &CatModel) -> Self {
        let pairs = model
            .cats()
            .iter()
            .map(|(&storage, &buffer)| CatSimulationPair {
                storage,
                buffer,
                strength_hz: system
                    .coupling(storage, buffer)
                    .and_then(|pair| pair.strength_hz),
                control: system.coupling_control(storage, buffer).cloned(),
            })
            .collect();
        Self {
            model: model.clone(),
            pairs,
        }
    }
}

impl CatModel {
    /// Storage carrier IDs mapped to their buffer carrier IDs.
    #[doc = include_str!("../python_links/system/CatModel/cats.md")]
    pub fn cats(&self) -> &BTreeMap<i64, i64> {
        &self.cats
    }

    /// Photon count in each storage's code states.
    #[doc = include_str!("../python_links/system/CatModel/photons.md")]
    pub fn photons(&self) -> &BTreeMap<i64, f64> {
        &self.photons
    }

    /// Amplitude of the coherent code states for the given storage.
    #[doc = include_str!("../python_links/system/CatModel/alpha.md")]
    pub fn alpha(&self, storage: i64) -> Option<f64> {
        self.photons.get(&storage).map(|photons| photons.sqrt())
    }

    /// Return the two truncated coherent code vectors for a storage carrier.
    /// Other carriers use the first two Fock levels.
    ///
    /// # Errors
    ///
    /// Returns an error for a buffer, whose code is defined by its storage.
    #[doc = include_str!("../python_links/system/CatModel/code_states.md")]
    pub fn code_states(&self, qudit: i64, levels: usize) -> Result<[Vec<Complex64>; 2], Error> {
        if let Some(&photons) = self.photons.get(&qudit) {
            return Ok(coherent_code_vectors(levels, photons));
        }
        if let Some((&storage, _)) = self.cats.iter().find(|&(_, &buffer)| buffer == qudit) {
            return Err(Error::InvalidSimulationInput(format!(
                "qudit {qudit} is a buffer; the qubit of its cat is in the storage {storage}"
            )));
        }
        Ok(fock_code_vectors(levels))
    }

    /// Largest register dimension simulated by a density matrix.
    #[doc = include_str!("../python_links/system/CatModel/dense_up_to.md")]
    pub fn dense_up_to(&self) -> usize {
        self.dense_up_to
    }

    #[doc = include_str!("../python_links/system/CatModel/buffer.md")]
    pub fn buffer(&self) -> CatBuffer {
        self.buffer
    }

    fn uniform_photons(&self) -> Option<f64> {
        self.photons
            .values()
            .next()
            .copied()
            .filter(|first| self.photons.values().all(|value| value == first))
    }

    pub(super) fn as_value(&self) -> Value {
        let photons = self.uniform_photons();
        json!({
            "kind": "cat",
            "cats": self.cats,
            "photons": photons.map_or_else(|| json!(self.photons), |value| json!(value)),
            "dense_up_to": self.dense_up_to,
            "buffer": match self.buffer {
                CatBuffer::Modeled => "modeled",
                CatBuffer::Eliminated => "eliminated",
            },
        })
    }
}

impl fmt::Display for CatModel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "CatModel(cats={:?}, photons=", self.cats)?;
        if let Some(photons) = self.uniform_photons() {
            write!(f, "{}", PythonFloat(photons))?;
        } else {
            f.write_str("mappingproxy({")?;
            for (index, (storage, &photons)) in self.photons.iter().enumerate() {
                if index != 0 {
                    f.write_str(", ")?;
                }
                write!(f, "{storage}: {}", PythonFloat(photons))?;
            }
            f.write_str("})")?;
        }
        if !self.levels.is_empty() {
            write!(f, ", levels={:?}", self.levels)?;
        }
        write!(f, ", dense_up_to={}", self.dense_up_to)?;
        if self.buffer == CatBuffer::Eliminated {
            f.write_str(", buffer='eliminated'")?;
        }
        f.write_str(")")
    }
}

impl QuantumSystem {
    /// Read the static two-photon couplings for CPU simulation.
    /// External pump controls are supplied separately in the simulation options.
    pub fn static_cat_exchange(&self) -> Result<Vec<TwoPhotonCoupling>, SystemError> {
        let Some(cat) = self.model().cat() else {
            return Ok(Vec::new());
        };
        cat.cats()
            .iter()
            .map(|(&storage, &buffer)| {
                let strength_hz = self
                    .coupling(storage, buffer)
                    .and_then(|coupling| coupling.strength_hz)
                    .ok_or_else(|| {
                        SystemError::Definition(vec![Problem {
                            path: "couplings".into(),
                            kind: ProblemKind::Invalid,
                            message: format!(
                                "qudits {storage} and {buffer} have no measured exchange strength"
                            ),
                            value: None,
                            fix: None,
                        }])
                    })?;
                Ok(TwoPhotonCoupling {
                    storage,
                    buffer,
                    strength_hz,
                    pump_hz_per_amplitude: 0.0,
                })
            })
            .collect()
    }
}

#[cfg(feature = "macros")]
pub use fill::pump_fill;

#[cfg(feature = "macros")]
mod fill {
    use super::*;
    use crate::{
        BuildError, BuildResult, CouplingPlacement, CouplingPump, IdleFill,
        formatting::PythonGeneral, kernel,
    };

    /// Make an idle replacement callback that holds each cat at its model's photon count.
    ///
    /// Give the returned callback to `IdleReplacement::fill` using `fill.as_ref()`.
    /// The callback drives the storage–buffer coupling at its pump tone and the
    /// buffer at the calibrated amplitude for the whole idle window.
    #[doc = include_str!("../python_links/system/pump_fill.md")]
    pub fn pump_fill(
        system: &QuantumSystem,
        pump: f64,
    ) -> Result<Box<IdleFill<'static>>, SystemError> {
        let invalid = |message| {
            SystemError::Definition(vec![Problem {
                path: "pump_fill".into(),
                kind: ProblemKind::Invalid,
                message,
                value: None,
                fix: None,
            }])
        };
        let model = system.model().cat().ok_or_else(|| {
            invalid("pump_fill() needs a quantum system whose model is a CatModel".into())
        })?;
        if !pump.is_finite() {
            return Err(invalid("pump must be a finite number".into()));
        }
        let mut buffers = BTreeMap::new();
        for (&storage, &buffer) in model.cats() {
            let g2 = system
                .coupling_control(storage, buffer)
                .map_or(Ok(0.0), |control| {
                    Ok(control.exchange_at(pump)? - control.exchange_at(0.0)?)
                })
                .map_err(|error: super::super::tuning::TuningError| invalid(error.to_string()))?;
            let scale = system
                .drive_amplitude_scale(buffer)
                .map_err(SystemError::Native)?;
            if g2 == 0.0 || scale == 0.0 {
                let reason = if g2 == 0.0 {
                    format!("g2 = 0 at pump {}", PythonGeneral(pump))
                } else {
                    "a buffer with no drive scale".into()
                };
                return Err(invalid(format!(
                    "pump_fill(): the cat of storage {storage} has {reason}, so no buffer drive holds it"
                )));
            }
            let drive_hz = scale / 2.0 / std::f64::consts::TAU * 1e9;
            let amplitude = -model.photons()[&storage] * g2 / drive_hz;
            if !amplitude.is_finite() {
                return Err(invalid(format!(
                    "pump_fill(): the buffer of storage {storage} needs a finite drive amplitude"
                )));
            }
            buffers.insert(storage, (buffer, amplitude));
        }
        Ok(Box::new(move |target, storage, window| {
            let &(buffer, amplitude) = buffers.get(&storage).ok_or(BuildError::InvalidInput(
                "pump_fill() can only hold one of the configured cat storages",
            ))?;
            let carrier_hz = |id| {
                target
                    .qudit_frequencies_hz()
                    .get(id as usize)
                    .copied()
                    .filter(|hz| *hz > 0.0)
                    .ok_or(BuildError::InvalidInput(
                        "a cat pump needs both carrier frequencies",
                    ))
            };
            let turning_hz = 2.0 * carrier_hz(storage)? - carrier_hz(buffer)?;
            let sign = if turning_hz < 0.0 { -1 } else { 1 };
            let tone = CouplingPump {
                frequency_hz: turning_hz.abs(),
                followers: [(storage, 2 * sign), (buffer, -sign)],
            };
            let placement = target
                .export_coupling_pair([storage.min(buffer), storage.max(buffer)])
                .map_or_else(CouplingPlacement::default, |line| CouplingPlacement {
                    controller: line["controller"].as_i64(),
                    delay_cycles: 0,
                    grid_cycles: line["grid_cycles"].as_u64().unwrap_or_default(),
                });
            pump_on(
                target,
                [storage, buffer],
                window,
                tone,
                placement,
                pump,
                amplitude,
            )
        }))
    }

    #[kernel]
    fn pump_on(
        pair: [i64; 2],
        window: i64,
        tone: CouplingPump,
        placement: CouplingPlacement,
        pump: f64,
        amplitude: f64,
    ) -> BuildResult<()> {
        let [storage, buffer] = pair;
        let storage = qudit(storage)?;
        let buffer = qudit(buffer)?;
        let mut coupling = coupling_line_with_placement(&[storage, buffer], placement)?;
        let tone = coupling_tone(&coupling, tone)?;
        drive_coupling_with_tone(&mut coupling, square(window, pump)?, tone)?;
        let mut line = drive_line(&buffer)?;
        drive(&mut line, square(window, amplitude)?)
    }
}
