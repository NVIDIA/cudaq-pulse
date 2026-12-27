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
use crate::formatting::PythonString;
use crate::system::QuantumSystem;

#[cfg(feature = "macros")]
mod corpus;
mod validation;

#[cfg(feature = "macros")]
pub use corpus::{ValidationOptions, validate, validate_flat, validate_with_options};
pub use validation::{
    BackendValidator, ValidationEvent, ValidationReport, ValidationResult, ValidationStatus,
};

/// The flat controller format read by this interface.
#[doc = include_str!("python_links/backends/FORMAT.md")]
pub const FORMAT: &str = "cudaq-pulse.controller/1";

/// The structured controller format with retained loops and physical lines.
pub const STRUCTURED_FORMAT: &str = "cudaq-pulse.controller/2";

/// Entry-point group used by Python packages that publish controller backends.
#[doc = include_str!("python_links/backends/GROUP.md")]
pub const GROUP: &str = "cudaq_pulse.backends";

/// A caller-supplied backend with explicit artifact and run-result types.
#[doc = include_str!("python_links/backends/Backend.md")]
pub trait Backend {
    /// Controller instructions or other data produced by [`Backend::emit`].
    type Artifact;
    /// Backend-specific result of running a requested number of shots.
    type Output;

    /// Human-readable name of the backend.
    fn name(&self) -> &str;

    /// The stable identity recorded when a system file binds this backend.
    fn backend_id(&self) -> Option<&str> {
        None
    }

    /// The control-system object accepted by the Rust quantum-system reader.
    fn control_system(&self) -> Value;

    /// Encode the scheduled instructions in a flat controller export.
    ///
    /// Return [`BackendError::Incompatible`] if the backend cannot represent
    /// an instruction or other feature used by the program.
    fn emit(&self, program: &FlatProgram) -> Result<Self::Artifact, BackendError>;

    /// Controller export formats consumed by this backend.
    fn formats(&self) -> &[&str] {
        &[FORMAT]
    }

    /// Encode a structured controller document.
    ///
    /// A backend advertising the structured format implements this method.
    /// The document retains unknown event kinds so the backend can explicitly
    /// refuse them during validation.
    fn emit_structured(&self, _program: &Value) -> Result<Self::Artifact, BackendError> {
        Err(BackendError::Incompatible(
            "the backend does not read structured controller exports".into(),
        ))
    }

    /// Execute an emitted artifact for `shots_count` shots.
    fn run(
        &self,
        artifact: &Self::Artifact,
        shots_count: usize,
    ) -> Result<Self::Output, BackendError>;

    /// Read measurement outcomes from an optional offline emulator.
    ///
    /// Each row is one shot, with outcomes in measurement end-time order.
    fn emulate(
        &self,
        _artifact: &Self::Artifact,
        _shots_count: usize,
    ) -> Result<Option<Vec<Vec<i64>>>, BackendError> {
        Ok(None)
    }

    /// Timed instructions read back from the artifact, grouped by program.
    fn events(&self, _artifact: &Self::Artifact) -> Option<Vec<Vec<TimedInstruction>>> {
        None
    }

    /// Timing readback for validation, including formats that omit durations.
    /// The default uses the backend's ordinary event reader.
    fn validation_events(
        &self,
        artifact: &Self::Artifact,
    ) -> Result<Option<Vec<Vec<ValidationEvent>>>, BackendError> {
        Ok(self.events(artifact).map(|programs| {
            programs
                .into_iter()
                .map(|events| events.into_iter().map(Into::into).collect())
                .collect()
        }))
    }
}

struct RegisteredBackend<B> {
    factory: Box<dyn Fn() -> Result<B, BackendError> + Send + Sync>,
    cached: OnceLock<Arc<B>>,
}

impl<B> RegisteredBackend<B> {
    fn new(factory: impl Fn() -> Result<B, BackendError> + Send + Sync + 'static) -> Self {
        Self {
            factory: Box::new(factory),
            cached: OnceLock::new(),
        }
    }
}

/// A backend factory declared by a Rust crate linked into an application.
///
/// The application can collect declarations from several crates in a single
/// registry. A declaration exposes the name without constructing a backend.
#[cfg(feature = "linked-backends")]
pub struct LinkedBackend<B> {
    name: &'static str,
    factory: fn() -> Result<B, BackendError>,
}

#[cfg(feature = "linked-backends")]
impl<B> LinkedBackend<B> {
    /// Declare a name and a factory in a constant or static declaration.
    pub const fn new(name: &'static str, factory: fn() -> Result<B, BackendError>) -> Self {
        Self { name, factory }
    }
}

/// A typed registry of backend factories, with instances loaded on first use.
#[doc = include_str!("python_links/backends/BackendRegistry.md")]
pub struct BackendRegistry<B> {
    entries: RwLock<BTreeMap<String, Arc<RegisteredBackend<B>>>>,
    #[cfg(feature = "linked-backends")]
    linked: BTreeMap<&'static str, Arc<RegisteredBackend<B>>>,
}

impl<B> Default for BackendRegistry<B> {
    fn default() -> Self {
        Self {
            entries: RwLock::new(BTreeMap::new()),
            #[cfg(feature = "linked-backends")]
            linked: BTreeMap::new(),
        }
    }
}

impl<B: Backend> BackendRegistry<B> {
    /// Create a registry from factories declared in crates linked into the application.
    ///
    /// The last declaration under a name takes precedence. Registering a
    /// factory at runtime shadows the linked declaration until it is unregistered.
    #[cfg(feature = "linked-backends")]
    pub fn from_linked(declarations: &[LinkedBackend<B>]) -> Self
    where
        B: 'static,
    {
        let linked = declarations
            .iter()
            .map(|backend| {
                (
                    backend.name,
                    Arc::new(RegisteredBackend::new(backend.factory)),
                )
            })
            .collect();
        Self {
            entries: RwLock::new(BTreeMap::new()),
            linked,
        }
    }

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
            .insert(name, Arc::new(RegisteredBackend::new(factory)));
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
            .cloned();
        #[cfg(feature = "linked-backends")]
        let entry = entry.or_else(|| self.linked.get(name).cloned());
        let entry = entry.ok_or_else(|| BackendError::NotFound(name.into()))?;
        if let Some(cached) = entry.cached.get() {
            return Ok(Arc::clone(cached));
        }
        let backend = Arc::new((entry.factory)()?);
        let formats = backend.formats();
        if !formats
            .iter()
            .any(|&format| matches!(format, FORMAT | STRUCTURED_FORMAT))
        {
            let advertised = if formats.is_empty() {
                "no format".into()
            } else {
                formats.join(", ")
            };
            return Err(BackendError::Incompatible(format!(
                "backend {} reads {advertised}; this cudaq-pulse exports {FORMAT} and {STRUCTURED_FORMAT}",
                PythonString(name),
            )));
        }
        Ok(Arc::clone(entry.cached.get_or_init(|| backend)))
    }

    /// Resolve the backend named by a controller in a quantum system.
    ///
    /// A system file that binds a backend instance records its stable ID.
    /// The registered instance must have that ID before it can be used.
    pub fn of(
        &self,
        system: &QuantumSystem,
        controller: usize,
    ) -> Result<Option<Arc<B>>, BackendError> {
        let Some(record) = system
            .control_system()
            .and_then(|control| control["controllers"].get(controller))
        else {
            return Ok(None);
        };
        let binding = &record["backend"];
        if let Some(name) = binding.as_str() {
            return self.get(name).map(Some);
        }
        let (Some(name), Some(id)) = (binding["name"].as_str(), binding["id"].as_str()) else {
            return Ok(None);
        };
        let backend = self.get(name)?;
        if backend.name() != name || backend.backend_id() != Some(id) {
            return Err(BackendError::Incompatible(format!(
                "controller {controller} needs backend {name:?} with ID {id:?}"
            )));
        }
        Ok(Some(backend))
    }

    /// Return registered names in sorted order without invoking any factory.
    pub fn available(&self) -> Vec<String> {
        let registered = self
            .entries
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        #[cfg(feature = "linked-backends")]
        {
            let names = registered
                .keys()
                .map(String::as_str)
                .chain(self.linked.keys().copied())
                .collect::<std::collections::BTreeSet<_>>();
            names.into_iter().map(str::to_owned).collect()
        }
        #[cfg(not(feature = "linked-backends"))]
        {
            registered.keys().cloned().collect()
        }
    }

    /// Resolve a named backend and validate it with the supplied options.
    #[cfg(feature = "macros")]
    pub fn validate(
        &self,
        name: &str,
        controller: Option<&Value>,
        options: &ValidationOptions,
    ) -> Result<ValidationReport, BackendError> {
        let backend = self.get(name)?;
        validate_with_options(backend.as_ref(), controller, options)
    }

    /// Remove a factory. Any instances already held by callers stay usable.
    /// A linked backend of the same name becomes visible again.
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
#[doc = include_str!("python_links/backends/BackendError.md")]
pub enum BackendError {
    /// A requested name has no registered factory.
    #[doc = include_str!("python_links/backends/BackendError/NotFound.md")]
    NotFound(String),
    /// The backend cannot emit the program.
    #[doc = include_str!("python_links/backends/BackendError/Incompatible.md")]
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

/// One instruction read back from an emitted artifact.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq)]
pub struct TimedInstruction {
    /// Instruction kind, such as `"drive"` or `"submit"`.
    pub kind: String,
    /// Pulse-line ID. For a submit or answer this is the link ID.
    pub line: i64,
    /// Instruction start in controller clock cycles.
    pub start_cycles: i64,
    /// Instruction duration in controller clock cycles.
    pub duration_cycles: i64,
}

/// Typed fields read by the backend interface from a flat controller export.
#[derive(Debug, Deserialize)]
pub struct FlatProgram {
    /// Export format identifier, checked against [`FORMAT`] when decoding.
    pub format: String,
    /// Controller clock frequency in GHz.
    pub clock_ghz: f64,
    /// Controller index, defaulting to zero when omitted.
    #[serde(default)]
    pub controller: i64,
    /// Controller limits used during compilation, when specified.
    pub limits: Option<FlatLimits>,
    /// Pulse lines referenced by the program.
    pub lines: Vec<FlatLine>,
    /// Classical links keyed by link ID.
    #[serde(default)]
    pub links: BTreeMap<i64, FlatLink>,
    /// Scheduled events in program order.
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

    /// Accept [`FORMAT`] or return an incompatible-format error.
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
    /// Number of clock cycles per controller scheduling timestep.
    pub cycles_per_timestep: i64,
    /// Controller waveform sample rate in GHz, when specified.
    pub sample_rate_ghz: Option<f64>,
    /// Local feedback delay in clock cycles, defaulting to zero.
    #[serde(default)]
    pub feedback_latency_cycles: i64,
    /// Delay for forwarding an outcome to peer controllers, when specified.
    pub peer_latency_cycles: Option<PeerLatency>,
    /// Minimum spacing between pulse starts on a line.
    pub instruction_cycles: Option<i64>,
    /// Limit on the number of pulses resident on the controller.
    pub max_pulses: Option<usize>,
    /// Supported event kinds, when the controller enumerates them.
    pub supports: Option<Vec<String>>,
}

/// Forwarding delay in the sending controller's own clock cycles.
#[derive(Clone, Debug, Deserialize)]
#[serde(untagged)]
pub enum PeerLatency {
    /// The same delay applies to every receiving controller.
    All(i64),
    /// Delays keyed by the receiving controller's index.
    Receivers(BTreeMap<i64, i64>),
}

/// Pulse line identified by index and role in the export.
#[derive(Debug, Deserialize)]
pub struct FlatLine {
    /// Line ID referenced by pulse events.
    pub line: i64,
    /// Line role, such as `"drive"` or `"readout"`.
    pub role: String,
    /// Qudit index in the flat line record.
    pub qudit: i64,
    /// Qudit indices reached by a shared line.
    pub qudits: Option<Vec<i64>>,
}

/// Typed information about one classical link.
#[derive(Debug, Deserialize)]
pub struct FlatLink {
    /// Link name when the control system assigns one.
    pub name: Option<String>,
}

/// Scheduled instruction with the fields applicable to its event kind.
#[derive(Debug, Deserialize)]
pub struct FlatEvent {
    /// Position in the flat export's event array.
    pub index: i64,
    /// Event kind, such as `"drive"`, `"wait"`, or `"answer"`.
    pub kind: String,
    /// Pulse-line ID, or the link ID for a classical call.
    pub line: Option<i64>,
    /// Oscillator slot when the event addresses a tone on a shared line.
    pub tone_slot: Option<i64>,
    /// Scheduled start in controller clock cycles, when available.
    pub start_cycles: Option<i64>,
    /// Scheduled duration in clock cycles, or the lower bound for a variable wait.
    pub duration_cycles: Option<i64>,
    /// Tone frequency in hertz at the event, when known at compile time.
    pub frequency_hz: Option<f64>,
    /// Tone phase in radians at the event, when known at compile time.
    pub phase_rad: Option<f64>,
    /// Identifier of a tone whose state depends on runtime values.
    pub tone: Option<i64>,
    /// Overall complex gain of a drive or readout envelope.
    pub amplitude: Option<FlatGain>,
    /// Waveform expression for a drive or readout envelope.
    pub waveform: Option<Waveform>,
    /// Link ID of a classical submit or answer.
    pub link: Option<i64>,
    /// Answer wait mode, such as `"bounded"`, `"blocking"`, or `"timeout"`.
    pub wait: Option<String>,
    /// Upper bound on a variable wait in clock cycles.
    pub max_cycles: Option<i64>,
    /// Expression for the runtime length of a variable wait in clock cycles.
    pub length: Option<Expression>,
    /// Classical function name for a submit or answer event.
    pub function: Option<String>,
    /// Readout event indices whose outcomes a submit passes to the function.
    #[serde(default)]
    pub measurements: Vec<i64>,
    /// Submit argument expressions in function argument order.
    #[serde(default)]
    pub operands: Vec<Expression>,
    /// Branch arm requirements for this event, outermost first.
    pub conditions: Vec<FlatCondition>,
}

/// Branch requirement guarding an event in the schedule.
#[derive(Debug, Deserialize)]
pub struct FlatCondition {
    /// Branch identifier shared by the two arms.
    pub branch: i64,
    /// Required predicate value. The `if` arm requires `true`.
    pub arm: bool,
    /// Predicate kind, such as `"is_set"`, `"answer"`, or `"expression"`.
    pub test: String,
    /// Answer event indices referenced by the predicate.
    #[serde(default)]
    pub answers: Vec<i64>,
    /// Readout event indices referenced by the predicate.
    #[serde(default)]
    pub readouts: Vec<i64>,
    /// Result index selected when testing an answer value.
    pub result: Option<i64>,
}

/// Complex gain applied to a pulse envelope.
#[derive(Clone, Copy, Debug, Deserialize)]
pub struct FlatGain {
    /// Real component of the gain.
    pub re: f64,
    /// Imaginary component of the gain.
    pub im: f64,
}

impl FlatGain {
    /// Euclidean magnitude of the complex gain.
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
