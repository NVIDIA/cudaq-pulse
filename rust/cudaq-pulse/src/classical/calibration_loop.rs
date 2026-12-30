// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Versioned parameters and recorded estimates for calibration loops.

use std::{
    collections::{BTreeMap, BTreeSet},
    fmt,
};

use serde::{
    Deserialize, Deserializer, Serialize,
    de::{MapAccess, Visitor, value::MapAccessDeserializer},
};

use crate::{
    ClassicalFunction, ClassicalType,
    formatting::{PythonFloat, PythonOption, PythonString},
    wire::Value,
};

/// An error in a calibration loop store or log.
#[derive(Debug)]
pub enum LoopError {
    /// Reading a name absent from the parameter store.
    MissingParameter(String),
    /// A parameter update contained a NaN or infinity.
    NonFiniteParameter {
        /// Name of the affected parameter.
        name: String,
        /// Rejected value.
        value: f64,
    },
    /// The read bounds are reversed or contain NaN.
    InvalidBounds,
    /// No recorded estimates of the quantity include its truth.
    MissingTruth(String),
    /// An estimate contains a value JSON cannot represent.
    NonFiniteEstimate,
    /// An estimate log cannot be written as or read from JSON.
    Json(serde_json::Error),
}

impl fmt::Display for LoopError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MissingParameter(name) => write!(f, "no parameter {name:?}"),
            Self::NonFiniteParameter { name, value } => {
                write!(f, "{name} must be finite, got {}", PythonFloat(*value))
            }
            Self::InvalidBounds => f.write_str("bounds must be (low, high) with low <= high"),
            Self::MissingTruth(name) => {
                write!(f, "no estimates of {} with a truth", PythonString(name))
            }
            Self::NonFiniteEstimate => f.write_str("an estimate is not finite"),
            Self::Json(error) => error.fmt(f),
        }
    }
}

impl std::error::Error for LoopError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Json(error) => Some(error),
            _ => None,
        }
    }
}

/// One committed parameter update.
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[doc = include_str!("../python_links/classical/calibration_loop/Update.md")]
pub struct Update {
    /// Parameter that changed.
    #[doc = include_str!("../python_links/classical/calibration_loop/Update/name.md")]
    pub name: String,
    /// New finite value.
    #[doc = include_str!("../python_links/classical/calibration_loop/Update/value.md")]
    pub value: f64,
    /// Store version after the update.
    #[doc = include_str!("../python_links/classical/calibration_loop/Update/version.md")]
    pub version: usize,
    /// Iteration that made the change, when provided.
    #[doc = include_str!("../python_links/classical/calibration_loop/Update/iteration.md")]
    pub iteration: Option<i64>,
}

impl fmt::Display for Update {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "Update(name={}, value={}, version={}, iteration={})",
            PythonString(&self.name),
            PythonFloat(self.value),
            self.version,
            PythonOption(self.iteration),
        )
    }
}

/// Named calibration parameters with an ordered history of changes.
#[derive(Clone, Debug, Default)]
#[doc = include_str!("../python_links/classical/calibration_loop/ParameterStore.md")]
pub struct ParameterStore {
    values: BTreeMap<String, f64>,
    history: Vec<Update>,
}

impl ParameterStore {
    /// Set the initial parameters in iterator order.
    pub fn new<S: Into<String>>(
        values: impl IntoIterator<Item = (S, f64)>,
    ) -> Result<Self, LoopError> {
        let mut store = Self::default();
        store.update(values, None)?;
        Ok(store)
    }

    /// Read one current parameter value.
    pub fn get(&self, name: &str) -> Result<f64, LoopError> {
        self.values
            .get(name)
            .copied()
            .ok_or_else(|| LoopError::MissingParameter(name.to_owned()))
    }

    /// Whether a parameter is present.
    pub fn contains(&self, name: &str) -> bool {
        self.values.contains_key(name)
    }

    /// Number of currently stored parameters.
    pub fn len(&self) -> usize {
        self.values.len()
    }

    /// Whether the store contains any parameters.
    pub fn is_empty(&self) -> bool {
        self.values.is_empty()
    }

    /// Read parameters in the order a kernel takes them.
    #[doc = include_str!("../python_links/classical/calibration_loop/ParameterStore/values.md")]
    pub fn values(&self, names: &[&str]) -> Result<Vec<f64>, LoopError> {
        names.iter().map(|name| self.get(name)).collect()
    }

    /// Set a finite value, incrementing the version and recording the change.
    #[doc = include_str!("../python_links/classical/calibration_loop/ParameterStore/set.md")]
    pub fn set(
        &mut self,
        name: impl Into<String>,
        value: f64,
        iteration: Option<i64>,
    ) -> Result<(), LoopError> {
        let name = name.into();
        if !value.is_finite() {
            return Err(LoopError::NonFiniteParameter { name, value });
        }
        self.values.insert(name.clone(), value);
        self.history.push(Update {
            name,
            value,
            version: self.history.len() + 1,
            iteration,
        });
        Ok(())
    }

    /// Apply successive updates. If an entry fails, earlier changes are retained.
    #[doc = include_str!("../python_links/classical/calibration_loop/ParameterStore/update.md")]
    pub fn update<S: Into<String>>(
        &mut self,
        values: impl IntoIterator<Item = (S, f64)>,
        iteration: Option<i64>,
    ) -> Result<(), LoopError> {
        for (name, value) in values {
            self.set(name, value, iteration)?;
        }
        Ok(())
    }

    /// The number of committed changes, including initial values.
    #[doc = include_str!("../python_links/classical/calibration_loop/ParameterStore/version.md")]
    pub fn version(&self) -> usize {
        self.history.len()
    }

    /// Changes in the order applied.
    #[doc = include_str!("../python_links/classical/calibration_loop/ParameterStore/history.md")]
    pub fn history(&self) -> &[Update] {
        &self.history
    }

    /// A copy of all current parameter values.
    #[doc = include_str!("../python_links/classical/calibration_loop/ParameterStore/snapshot.md")]
    pub fn snapshot(&self) -> BTreeMap<String, f64> {
        self.values.clone()
    }

    /// Declare a no-argument classical call reading the latest parameter.
    /// Use [`crate::system::ControlSystem::link_index`] for a named link.
    #[doc = include_str!("../python_links/classical/calibration_loop/ParameterStore/reader.md")]
    pub fn reader(
        &self,
        name: &str,
        link: u32,
        max_latency_ns: f64,
        bounds: Option<[f64; 2]>,
    ) -> Result<ParameterReader, LoopError> {
        self.get(name)?;
        if bounds.is_some_and(|[low, high]| low > high || low.is_nan() || high.is_nan()) {
            return Err(LoopError::InvalidBounds);
        }
        let mut function = ClassicalFunction::new(format!("read_{name}"), max_latency_ns);
        function.link = link;
        function.results.push(ClassicalType::F64);
        Ok(ParameterReader {
            name: name.to_owned(),
            bounds,
            function,
        })
    }
}

impl fmt::Display for ParameterStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("ParameterStore({")?;
        let mut seen = BTreeSet::new();
        let mut separator = "";
        // Follow the first insertion order and show each parameter's current value.
        for update in &self.history {
            let name = update.name.as_str();
            if seen.insert(name) {
                write!(
                    f,
                    "{separator}{}: {}",
                    PythonString(name),
                    PythonFloat(self.values[name]),
                )?;
                separator = ", ";
            }
            if seen.len() == self.values.len() {
                break;
            }
        }
        write!(f, "}}, version={})", self.version())
    }
}

/// A classical function declaration and its host parameter lookup.
#[derive(Clone, Debug)]
pub struct ParameterReader {
    name: String,
    bounds: Option<[f64; 2]>,
    function: ClassicalFunction,
}

impl ParameterReader {
    /// Declaration passed to `submit_classical` in a Rust kernel.
    pub fn function(&self) -> &ClassicalFunction {
        &self.function
    }

    /// Host implementation of the call's single floating-point answer.
    pub fn answer(&self, store: &ParameterStore) -> Result<Value, LoopError> {
        let value = store.get(&self.name)?;
        let bounded = self
            .bounds
            .map_or(value, |[low, high]| value.clamp(low, high));
        Ok(Value::F64(vec![bounded]))
    }
}

/// One estimated quantity and any associated truth, time, and uncertainty.
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
#[doc = include_str!("../python_links/classical/calibration_loop/Estimate.md")]
pub struct Estimate {
    /// Index of the loop iteration.
    #[doc = include_str!("../python_links/classical/calibration_loop/Estimate/iteration.md")]
    pub iteration: i64,
    /// Quantity being estimated.
    #[doc = include_str!("../python_links/classical/calibration_loop/Estimate/name.md")]
    pub name: String,
    /// Estimated value.
    #[doc = include_str!("../python_links/classical/calibration_loop/Estimate/value.md")]
    pub value: f64,
    /// Estimated standard deviation, when known.
    #[doc = include_str!("../python_links/classical/calibration_loop/Estimate/uncertainty.md")]
    pub uncertainty: Option<f64>,
    /// Actual value, when known.
    #[doc = include_str!("../python_links/classical/calibration_loop/Estimate/truth.md")]
    pub truth: Option<f64>,
    /// Elapsed time in seconds, when recorded.
    #[doc = include_str!("../python_links/classical/calibration_loop/Estimate/time_s.md")]
    pub time_s: Option<f64>,
}

impl fmt::Display for Estimate {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "Estimate(iteration={}, name={}, value={}, uncertainty={}, truth={}, time_s={})",
            self.iteration,
            PythonString(&self.name),
            PythonFloat(self.value),
            PythonOption(self.uncertainty.map(PythonFloat)),
            PythonOption(self.truth.map(PythonFloat)),
            PythonOption(self.time_s.map(PythonFloat)),
        )
    }
}

// Serde's struct reader accepts positional sequences. Require a JSON object
// here and let Estimate validate its fields.
struct EstimateObject(Estimate);

impl<'de> Deserialize<'de> for EstimateObject {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct ObjectVisitor;

        impl<'de> Visitor<'de> for ObjectVisitor {
            type Value = EstimateObject;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a JSON estimate object")
            }

            fn visit_map<M: MapAccess<'de>>(self, map: M) -> Result<Self::Value, M::Error> {
                Estimate::deserialize(MapAccessDeserializer::new(map)).map(EstimateObject)
            }
        }

        deserializer.deserialize_map(ObjectVisitor)
    }
}

/// Estimates in their original recording order.
#[derive(Clone, Debug, Default, PartialEq)]
#[doc = include_str!("../python_links/classical/calibration_loop/EstimateLog.md")]
pub struct EstimateLog {
    entries: Vec<Estimate>,
}

impl EstimateLog {
    /// Create an empty log.
    pub fn new() -> Self {
        Self::default()
    }

    /// Append one estimate.
    #[doc = include_str!("../python_links/classical/calibration_loop/EstimateLog/record.md")]
    pub fn record(&mut self, entry: Estimate) {
        self.entries.push(entry);
    }

    /// All entries in recording order.
    #[doc = include_str!("../python_links/classical/calibration_loop/EstimateLog/entries.md")]
    pub fn entries(&self) -> &[Estimate] {
        &self.entries
    }

    /// Number of recorded estimates.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Whether the log has any estimates.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Estimates of one quantity, in recording order.
    #[doc = include_str!("../python_links/classical/calibration_loop/EstimateLog/series.md")]
    pub fn series<'a>(&'a self, name: &'a str) -> impl Iterator<Item = &'a Estimate> + 'a {
        self.entries.iter().filter(move |entry| entry.name == name)
    }

    /// Root-mean-square of estimate minus truth over matching entries.
    #[doc = include_str!("../python_links/classical/calibration_loop/EstimateLog/tracking_error.md")]
    pub fn tracking_error(&self, name: &str) -> Result<f64, LoopError> {
        let (sum, count) = self
            .series(name)
            .filter_map(|entry| entry.truth.map(|truth| entry.value - truth))
            .fold((0.0, 0_usize), |(sum, count), error| {
                (sum + error * error, count + 1)
            });
        if count == 0 {
            return Err(LoopError::MissingTruth(name.to_owned()));
        }
        Ok((sum / count as f64).sqrt())
    }

    /// Serialize finite entries as a JSON array readable by either frontend.
    #[doc = include_str!("../python_links/classical/calibration_loop/EstimateLog/to_json.md")]
    pub fn to_json(&self) -> Result<String, LoopError> {
        if self.entries.iter().any(|entry| {
            [
                Some(entry.value),
                entry.uncertainty,
                entry.truth,
                entry.time_s,
            ]
            .into_iter()
            .flatten()
            .any(|value| !value.is_finite())
        }) {
            return Err(LoopError::NonFiniteEstimate);
        }
        serde_json::to_string(&self.entries).map_err(LoopError::Json)
    }

    /// Read a JSON array of estimate objects.
    #[doc = include_str!("../python_links/classical/calibration_loop/EstimateLog/from_json.md")]
    pub fn from_json(text: &str) -> Result<Self, LoopError> {
        let records: Vec<EstimateObject> = serde_json::from_str(text).map_err(LoopError::Json)?;
        let entries = records.into_iter().map(|entry| entry.0).collect();
        Ok(Self { entries })
    }
}

impl Extend<Estimate> for EstimateLog {
    #[doc = include_str!("../python_links/classical/calibration_loop/EstimateLog/extend.md")]
    fn extend<T: IntoIterator<Item = Estimate>>(&mut self, iter: T) {
        self.entries.extend(iter);
    }
}

impl fmt::Display for EstimateLog {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let names: BTreeSet<_> = self
            .entries
            .iter()
            .map(|entry| entry.name.as_str())
            .collect();
        let subjects = if names.is_empty() {
            "nothing".to_owned()
        } else {
            names.into_iter().collect::<Vec<_>>().join(", ")
        };
        write!(
            f,
            "<EstimateLog of {} estimates of {subjects}>",
            self.entries.len()
        )
    }
}
