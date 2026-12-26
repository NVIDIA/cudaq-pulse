// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Interfaces for explicit Rust controller backends consuming flat exports.

use std::{
    collections::BTreeMap,
    fmt,
    sync::{Arc, OnceLock, RwLock},
};

use serde::Deserialize;
use serde_json::Value;

use crate::export::{Expression, Waveform, WaveformSamples};

/// The flat controller format read by this interface.
pub const FORMAT: &str = "cudaq-pulse.controller/1";

/// A caller-supplied backend with explicit artifact and run-result types.
pub trait Backend {
    type Artifact;
    type Output;

    fn name(&self) -> &str;

    /// The stable identity recorded when a system file binds this backend.
    fn backend_id(&self) -> Option<&str> {
        None
    }

    /// The control-system object accepted by the Rust quantum-system reader.
    fn control_system(&self) -> Value;

    fn emit(&self, program: &FlatProgram) -> Result<Self::Artifact, BackendError>;

    fn run(
        &self,
        artifact: &Self::Artifact,
        shots_count: usize,
    ) -> Result<Self::Output, BackendError>;

    /// Timed instructions read back from the artifact, grouped by program.
    fn events(&self, _artifact: &Self::Artifact) -> Option<Vec<Vec<TimedInstruction>>> {
        None
    }
}

struct RegisteredBackend<B> {
    factory: Box<dyn Fn() -> Result<B, BackendError> + Send + Sync>,
    cached: OnceLock<Arc<B>>,
}

/// A typed registry of backend factories, with instances loaded on first use.
pub struct BackendRegistry<B> {
    entries: RwLock<BTreeMap<String, Arc<RegisteredBackend<B>>>>,
}

impl<B> Default for BackendRegistry<B> {
    fn default() -> Self {
        Self {
            entries: RwLock::new(BTreeMap::new()),
        }
    }
}

impl<B: Backend> BackendRegistry<B> {
    /// Add or replace the factory for a backend name.
    pub fn register(
        &self,
        name: impl Into<String>,
        factory: impl Fn() -> Result<B, BackendError> + Send + Sync + 'static,
    ) -> Result<(), BackendError> {
        let name = name.into();
        let mut characters = name.chars();
        let identifier = characters
            .next()
            .is_some_and(|first| first == '_' || unicode_ident::is_xid_start(first))
            && characters.all(unicode_ident::is_xid_continue);
        if !identifier {
            return Err(BackendError::Incompatible(format!(
                "a backend name is an identifier, got {name:?}"
            )));
        }
        let old = self
            .entries
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(
                name,
                Arc::new(RegisteredBackend {
                    factory: Box::new(factory),
                    cached: OnceLock::new(),
                }),
            );
        drop(old);
        Ok(())
    }

    /// Return a shared backend instance. Concurrent first lookups can invoke
    /// the factory more than once and share the first successful instance.
    /// A factory can access the registry while it runs.
    pub fn get(&self, name: &str) -> Result<Arc<B>, BackendError> {
        let entry = self
            .entries
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(name)
            .cloned()
            .ok_or_else(|| BackendError::NotFound(name.into()))?;
        if let Some(cached) = entry.cached.get() {
            return Ok(Arc::clone(cached));
        }
        let backend = Arc::new((entry.factory)()?);
        Ok(Arc::clone(entry.cached.get_or_init(|| backend)))
    }

    /// Return registered names in sorted order without invoking any factory.
    pub fn available(&self) -> Vec<String> {
        self.entries
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .keys()
            .cloned()
            .collect()
    }

    /// Remove a factory. Any instances already held by callers stay usable.
    pub fn unregister(&self, name: &str) {
        let old = self
            .entries
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(name);
        drop(old);
    }
}

/// Why a backend could not read, emit, or run a program.
#[derive(Debug)]
#[non_exhaustive]
pub enum BackendError {
    /// A requested name has no registered factory.
    NotFound(String),
    /// The backend cannot emit the program.
    Incompatible(String),
    /// The program is not a well-formed flat export.
    InvalidProgram(serde_json::Error),
    /// The run failed after emission.
    Execution(String),
}

impl fmt::Display for BackendError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotFound(name) => write!(f, "no controller backend {name:?} is registered"),
            Self::Incompatible(message) | Self::Execution(message) => f.write_str(message),
            Self::InvalidProgram(error) => write!(f, "invalid flat controller program: {error}"),
        }
    }
}

impl std::error::Error for BackendError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::InvalidProgram(error) => Some(error),
            _ => None,
        }
    }
}

/// One instruction read back in clock cycles. A submit or answer uses its
/// link ID in `line` rather than the ID of a pulse line.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq)]
pub struct TimedInstruction {
    pub kind: String,
    pub line: i64,
    pub start_cycles: i64,
    pub duration_cycles: i64,
}

/// Typed data read from one flat controller export.
#[derive(Debug, Deserialize)]
pub struct FlatProgram {
    pub format: String,
    pub clock_ghz: f64,
    #[serde(default)]
    pub controller: i64,
    pub limits: Option<FlatLimits>,
    pub lines: Vec<FlatLine>,
    #[serde(default)]
    pub links: BTreeMap<i64, FlatLink>,
    pub events: Vec<FlatEvent>,
}

impl FlatProgram {
    /// Decode native flat export bytes. An unsupported format is refused
    /// before decoding its events.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, BackendError> {
        let document = serde_json::from_slice(bytes).map_err(BackendError::InvalidProgram)?;
        Self::from_value(document)
    }

    /// Decode a flat export already read as JSON.
    pub fn from_value(document: Value) -> Result<Self, BackendError> {
        let format = document["format"].as_str().unwrap_or("<missing format>");
        Self::check_format(format)?;
        serde_json::from_value(document).map_err(BackendError::InvalidProgram)
    }

    pub fn check_format(format: &str) -> Result<(), BackendError> {
        if format != FORMAT {
            return Err(BackendError::Incompatible(format!("cannot read {format}")));
        }
        Ok(())
    }
}

/// Controller limits used when interpreting a flat program.
#[derive(Debug, Deserialize)]
pub struct FlatLimits {
    pub cycles_per_timestep: i64,
    pub sample_rate_ghz: Option<f64>,
    #[serde(default)]
    pub feedback_latency_cycles: i64,
    pub peer_latency_cycles: Option<PeerLatency>,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(untagged)]
pub enum PeerLatency {
    All(i64),
    Receivers(BTreeMap<i64, i64>),
}

#[derive(Debug, Deserialize)]
pub struct FlatLine {
    pub line: i64,
    pub role: String,
    pub qudit: i64,
    pub qudits: Option<Vec<i64>>,
}

#[derive(Debug, Deserialize)]
pub struct FlatLink {
    pub name: Option<String>,
}

#[derive(Debug, Deserialize)]
pub struct FlatEvent {
    pub index: i64,
    pub kind: String,
    pub line: Option<i64>,
    pub tone_slot: Option<i64>,
    pub start_cycles: Option<i64>,
    pub duration_cycles: Option<i64>,
    pub frequency_hz: Option<f64>,
    pub phase_rad: Option<f64>,
    pub tone: Option<i64>,
    pub amplitude: Option<FlatGain>,
    pub waveform: Option<Waveform>,
    pub link: Option<i64>,
    pub wait: Option<String>,
    pub max_cycles: Option<i64>,
    pub length: Option<Expression>,
    pub function: Option<String>,
    #[serde(default)]
    pub measurements: Vec<i64>,
    #[serde(default)]
    pub operands: Vec<Expression>,
    pub conditions: Vec<FlatCondition>,
}

#[derive(Debug, Deserialize)]
pub struct FlatCondition {
    pub branch: i64,
    pub arm: bool,
    pub test: String,
    #[serde(default)]
    pub answers: Vec<i64>,
    #[serde(default)]
    pub readouts: Vec<i64>,
    pub result: Option<i64>,
}

#[derive(Clone, Copy, Debug, Deserialize)]
pub struct FlatGain {
    pub re: f64,
    pub im: f64,
}

impl FlatGain {
    pub fn magnitude(self) -> f64 {
        self.re.hypot(self.im)
    }

    /// Divide sampled I/Q by this complex gain. Zero-gain pulses retain
    /// their zero samples and need their own waveform table entry.
    pub fn normalize(self, samples: &mut WaveformSamples) {
        let scale = self.re.abs().max(self.im.abs());
        if scale == 0.0 {
            return;
        }
        let re = self.re / scale;
        let im = self.im / scale;
        let square = re * re + im * im;
        for (x, y) in samples.re.iter_mut().zip(&mut samples.im) {
            let normalized_re = ((*x * re + *y * im) / square) / scale;
            *y = ((*y * re - *x * im) / square) / scale;
            *x = normalized_re;
        }
    }
}
