// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Interpolate measured qudit frequencies and coupling exchange strengths.

use std::{collections::BTreeMap, fmt};

use crate::{
    formatting::{PythonFloat, PythonString, write_python_tuple},
    simulation::Complex64,
};

/// A tuning curve could not be constructed or evaluated.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub enum TuningError {
    /// A measured curve needs a value at each of at least two amplitudes.
    SizeMismatch {
        /// Number of amplitudes supplied.
        amplitudes: usize,
        /// Number of measured values supplied.
        values: usize,
    },
    /// The amplitudes must be finite and strictly increasing.
    InvalidAmplitudes,
    /// The amplitudes do not span the idle point, zero.
    MissingIdlePoint,
    /// All measured values must be finite.
    NonfiniteValues,
    /// An exchange control requires a unit name.
    MissingUnit,
    /// A requested drive amplitude lies outside the measured curve.
    OutsideTable {
        /// The amplitude on the table's real axis.
        amplitude: f64,
        /// Minimum calibrated amplitude.
        minimum: f64,
        /// Maximum calibrated amplitude.
        maximum: f64,
    },
}

impl fmt::Display for TuningError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::SizeMismatch { amplitudes, values } => {
                write!(f, "gives {amplitudes} amplitudes and {values} values")
            }
            Self::InvalidAmplitudes => f.write_str("amplitudes must be finite and increasing"),
            Self::MissingIdlePoint => {
                f.write_str("amplitudes do not span the idle point, amplitude 0")
            }
            Self::NonfiniteValues => f.write_str("values must be finite (Hz)"),
            Self::MissingUnit => f.write_str("name the unit of an amplitude, as \"volt\""),
            Self::OutsideTable {
                amplitude,
                minimum,
                maximum,
            } => write!(
                f,
                "the table is given from {} to {}; {} is outside it",
                PythonFloat(*minimum),
                PythonFloat(*maximum),
                PythonFloat(*amplitude)
            ),
        }
    }
}

impl std::error::Error for TuningError {}

/// A frequency or exchange strength measured at a series of drive amplitudes.
#[doc = include_str!("../python_links/system/tuning/Table.md")]
#[derive(Clone, Debug, PartialEq)]
pub struct Table {
    amplitudes: Vec<f64>,
    values: Vec<f64>,
    source: String,
}

impl Table {
    /// Validate samples in increasing amplitude order, including the idle point.
    pub fn new(
        amplitudes: Vec<f64>,
        values: Vec<f64>,
        source: impl Into<String>,
    ) -> Result<Self, TuningError> {
        if amplitudes.len() < 2 || amplitudes.len() != values.len() {
            return Err(TuningError::SizeMismatch {
                amplitudes: amplitudes.len(),
                values: values.len(),
            });
        }
        if amplitudes.iter().any(|value| !value.is_finite())
            || amplitudes.windows(2).any(|pair| pair[0] >= pair[1])
        {
            return Err(TuningError::InvalidAmplitudes);
        }
        if amplitudes[0] > 0.0 || amplitudes[amplitudes.len() - 1] < 0.0 {
            return Err(TuningError::MissingIdlePoint);
        }
        if values.iter().any(|value| !value.is_finite()) {
            return Err(TuningError::NonfiniteValues);
        }
        Ok(Self {
            amplitudes,
            values,
            source: source.into(),
        })
    }

    /// Measured drive amplitudes in increasing order.
    #[doc = include_str!("../python_links/system/tuning/Table/amplitudes.md")]
    pub fn amplitudes(&self) -> &[f64] {
        &self.amplitudes
    }

    /// Value in hertz at each corresponding amplitude.
    #[doc = include_str!("../python_links/system/tuning/Table/values.md")]
    pub fn values(&self) -> &[f64] {
        &self.values
    }

    /// Provenance of the measurements.
    #[doc = include_str!("../python_links/system/tuning/Table/source.md")]
    pub fn source(&self) -> &str {
        &self.source
    }

    /// Interpolate linearly at a signed real amplitude.
    pub fn at(&self, amplitude: f64) -> Result<f64, TuningError> {
        let last = self.amplitudes.len() - 1;
        let minimum = self.amplitudes[0];
        let maximum = self.amplitudes[last];
        if amplitude < minimum || amplitude > maximum {
            return Err(TuningError::OutsideTable {
                amplitude,
                minimum,
                maximum,
            });
        }
        if amplitude.is_nan() {
            return Ok(amplitude);
        }
        let right = self
            .amplitudes
            .partition_point(|sample| *sample <= amplitude);
        let left = right - 1;
        let x0 = self.amplitudes[left];
        let y0 = self.values[left];
        if amplitude == x0 {
            return Ok(y0);
        }
        let x1 = self.amplitudes[right];
        let y1 = self.values[right];
        let slope = (y1 - y0) / (x1 - x0);
        let value = (amplitude - x0) * slope + y0;
        if !value.is_nan() {
            return Ok(value);
        }
        // Use the other endpoint when an intermediate difference overflowed.
        let value = (amplitude - x1) * slope + y1;
        Ok(if value.is_nan() && y0 == y1 {
            y0
        } else {
            value
        })
    }

    /// Interpolate at the magnitude of a non-real amplitude and restore its phase.
    /// A real amplitude is interpolated with its original sign.
    pub fn at_complex(&self, amplitude: Complex64) -> Result<Complex64, TuningError> {
        if amplitude.imaginary == 0.0 {
            return Ok(Complex64::new(self.at(amplitude.real)?, 0.0));
        }
        let value = self.at(amplitude.real.hypot(amplitude.imaginary))?;
        let (sin, cos) = amplitude.imaginary.atan2(amplitude.real).sin_cos();
        Ok(Complex64::new(value * cos, value * sin))
    }
}

impl fmt::Display for Table {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("Table(amplitudes=")?;
        write_python_tuple(f, self.amplitudes.iter().copied().map(PythonFloat))?;
        f.write_str(", values=")?;
        write_python_tuple(f, self.values.iter().copied().map(PythonFloat))?;
        write_source(f, &self.source)
    }
}

/// The exchange of a coupled pair as its independent control changes.
#[doc = include_str!("../python_links/system/tuning/ExchangeControl.md")]
#[derive(Clone, Debug, PartialEq)]
pub struct ExchangeControl {
    unit: String,
    table: Table,
}

impl ExchangeControl {
    /// Validate the exchange curve for amplitudes in `unit`.
    pub fn new(
        unit: impl Into<String>,
        amplitudes: Vec<f64>,
        exchange_hz: Vec<f64>,
        source: impl Into<String>,
    ) -> Result<Self, TuningError> {
        let unit = unit.into();
        if unit.is_empty() {
            return Err(TuningError::MissingUnit);
        }
        Ok(Self {
            unit,
            table: Table::new(amplitudes, exchange_hz, source)?,
        })
    }

    /// Unit in which amplitudes were measured.
    #[doc = include_str!("../python_links/system/tuning/ExchangeControl/unit.md")]
    pub fn unit(&self) -> &str {
        &self.unit
    }

    /// Known amplitudes in increasing order.
    #[doc = include_str!("../python_links/system/tuning/ExchangeControl/amplitudes.md")]
    pub fn amplitudes(&self) -> &[f64] {
        self.table.amplitudes()
    }

    /// Measured exchange strengths in hertz.
    #[doc = include_str!("../python_links/system/tuning/ExchangeControl/exchange_hz.md")]
    pub fn exchange_hz(&self) -> &[f64] {
        self.table.values()
    }

    /// Provenance of the measurements.
    #[doc = include_str!("../python_links/system/tuning/ExchangeControl/source.md")]
    pub fn source(&self) -> &str {
        self.table.source()
    }

    /// Evaluate the exchange of the two qudits at a signed amplitude.
    #[doc = include_str!("../python_links/system/tuning/ExchangeControl/at.md")]
    pub fn at(&self, amplitude: f64) -> Result<CouplingPoint<f64>, TuningError> {
        Ok(CouplingPoint::exchange(self.table.at(amplitude)?))
    }

    /// Evaluate the exchange for a drive with a phase.
    pub fn at_complex(
        &self,
        amplitude: Complex64,
    ) -> Result<CouplingPoint<Complex64>, TuningError> {
        Ok(CouplingPoint::exchange(self.table.at_complex(amplitude)?))
    }
}

impl fmt::Display for ExchangeControl {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "ExchangeControl(unit={}, amplitudes=",
            PythonString(&self.unit)
        )?;
        write_python_tuple(f, self.amplitudes().iter().copied().map(PythonFloat))?;
        f.write_str(", exchange_hz=")?;
        write_python_tuple(f, self.exchange_hz().iter().copied().map(PythonFloat))?;
        write_source(f, self.source())
    }
}

fn write_source(f: &mut fmt::Formatter<'_>, source: &str) -> fmt::Result {
    if !source.is_empty() {
        write!(f, ", source={}", PythonString(source))?;
    }
    f.write_str(")")
}

/// The frequencies and exchange strengths of a pair at one control amplitude.
#[doc = include_str!("../python_links/system/tuning/CouplingPoint.md")]
#[derive(Clone, Debug, PartialEq)]
pub struct CouplingPoint<T = f64> {
    /// Transition frequencies in hertz by qudit.
    #[doc = include_str!("../python_links/system/tuning/CouplingPoint/frequencies_hz.md")]
    pub frequencies_hz: BTreeMap<i64, T>,
    /// Anharmonicities in hertz by qudit.
    #[doc = include_str!("../python_links/system/tuning/CouplingPoint/anharmonicities_hz.md")]
    pub anharmonicities_hz: BTreeMap<i64, T>,
    /// Exchange between the one-excitation states of the pair, in hertz.
    #[doc = include_str!("../python_links/system/tuning/CouplingPoint/exchange_hz.md")]
    pub exchange_hz: T,
    /// Exchange strengths in hertz by pairs of coupled-qudit levels.
    #[doc = include_str!("../python_links/system/tuning/CouplingPoint/exchanges_hz.md")]
    pub exchanges_hz: BTreeMap<([usize; 2], [usize; 2]), T>,
}

impl<T: Copy> CouplingPoint<T> {
    fn exchange(exchange_hz: T) -> Self {
        Self {
            frequencies_hz: BTreeMap::new(),
            anharmonicities_hz: BTreeMap::new(),
            exchange_hz,
            exchanges_hz: BTreeMap::from([(([0, 1], [1, 0]), exchange_hz)]),
        }
    }
}
