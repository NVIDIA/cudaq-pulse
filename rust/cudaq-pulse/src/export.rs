// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Controller exports, with typed readers for compact programs and runtime values.

use std::{collections::BTreeMap, fmt};

use serde::Deserialize;

use crate::{Module, Schedule, Target};

mod expression;
pub(crate) mod metadata;
mod waveform;

pub use expression::{
    Expression, ExpressionError, ExpressionOp, ExpressionTerm, Scalar, ScalarKind,
    evaluate_expression,
};
pub use waveform::{
    ShapeKey, Waveform, WaveformError, WaveformSamples, sample_waveform, shape_key, shape_known,
};

/// Target facts and sample settings for writing a controller program.
#[derive(Clone, Debug)]
pub struct ExportOptions<'a> {
    /// Label written to the export's `quantum_system` field.
    pub quantum_system: &'a str,
    /// Native drive frequencies indexed by physical carrier.
    pub drive_frequencies_hz: &'a [f64],
    /// Native readout frequencies indexed by physical carrier.
    pub readout_frequencies_hz: &'a [f64],
    /// Optional readout depletion times in ns, indexed by physical carrier.
    pub readout_depletion_ns: &'a [f64],
    /// Target controller and classical link metadata.
    pub target: Option<&'a Target>,
    /// Explicit carrier order. An empty slice uses the carriers of the program's lines.
    pub qudits: &'a [i64],
    /// Explicit converter rate. `None` writes a program without a sample table.
    pub sample_rate_ghz: Option<f64>,
    /// Scheduling policy used to build the module.
    pub schedule: Schedule,
}

impl<'a> ExportOptions<'a> {
    /// Use the target frequencies and depletion settings, ALAP scheduling, and no sample table.
    pub fn new(quantum_system: &'a str, target: &'a Target) -> Self {
        Self {
            quantum_system,
            drive_frequencies_hz: target.qudit_frequencies_hz(),
            readout_frequencies_hz: target.readout_frequencies_hz(),
            readout_depletion_ns: target.readout_depletion_ns(),
            target: Some(target),
            qudits: &[],
            sample_rate_ghz: None,
            schedule: Schedule::Alap,
        }
    }
}

/// One binding of a symbol declared in a symbolic controller program.
#[derive(Clone, Copy, Debug)]
pub enum ExportSymbolValue {
    /// Bind a runtime carrier to the given placement slot.
    Slot(usize),
    /// Bind a scalar floating-point parameter.
    Float(f64),
    /// Bind one element of a floating-point vector parameter.
    VectorElement(f64),
}

/// A symbol declaration and its value in the current specialization.
#[derive(Clone, Copy, Debug)]
pub struct ExportSymbol<'a> {
    /// Symbol name used by the exported program.
    pub name: &'a str,
    /// Name of the source parameter.
    pub parameter: &'a str,
    /// Zero-based element index for a vector parameter.
    pub position: Option<usize>,
    /// Value bound to the symbol in this specialization.
    pub value: ExportSymbolValue,
}

/// Provenance for a concrete /1 export. The original symbolic module
/// supplies dependencies while the role supplies the values that were bound.
#[derive(Clone, Copy, Debug)]
pub struct ExportRole<'a> {
    /// Original module that declares the symbolic dependencies.
    pub symbolic_module: &'a Module,
    /// Identifier of the original symbolic program.
    pub program_id: &'a str,
    /// Physical carrier IDs in placement slot order.
    pub slot_carriers: &'a [i64],
    /// Values bound to the original program's symbols.
    pub symbols: &'a [ExportSymbol<'a>],
}

/// Version of the document read by the compact controller reader.
#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq)]
pub enum Format {
    /// Compact controller program identified by `cudaq-pulse.controller/2`.
    #[serde(rename = "cudaq-pulse.controller/2")]
    ControllerV2,
}

/// A compact controller program. Use the native writer to obtain canonical bytes.
#[derive(Clone, Debug, Deserialize, PartialEq)]
pub struct ControllerProgram {
    /// Format identifier from the exported document.
    pub format: Format,
    /// Label of the quantum system used for the export.
    pub quantum_system: String,
    /// Program clock frequency in GHz.
    pub clock_ghz: f64,
    /// Waveform converter sample rate in GHz.
    pub sample_rate_ghz: f64,
    /// Serialized scheduling policy.
    pub schedule: String,
    /// Physical carrier IDs in export order.
    pub qudits: Vec<i64>,
    /// Line descriptors in export order.
    pub lines: Vec<ControllerLine>,
    /// Waveform table indexed by the pulse events.
    pub waveforms: Vec<Waveform>,
    /// Optional sample table aligned with the waveform table.
    pub samples: Option<Vec<Option<WaveformSamples>>>,
    /// Scheduled events in export order.
    pub events: Vec<ControllerEvent>,
    /// Timing segments that may shift relative to the base schedule.
    pub segments: Vec<Segment>,
    /// Classical call instances with their schedule timings.
    pub calls: Vec<ControllerCall>,
    /// Classical link descriptors keyed by link ID.
    pub links: BTreeMap<i64, ControllerLink>,
    /// Function signatures and wire storage requirements for the calls.
    pub manifest: CallManifest,
    /// Optional controller-specific metadata.
    pub controller: Option<BTreeMap<String, serde_json::Value>>,
    /// Symbolic program identifier associated with the export.
    pub program_id: Option<String>,
    /// Symbol declarations keyed by exported symbol name.
    #[serde(default)]
    pub symbols: BTreeMap<String, serde_json::Value>,
    /// Embedded symbolic programs keyed by program ID.
    #[serde(default)]
    pub programs: BTreeMap<String, serde_json::Value>,
    /// Binding records included with the exported program.
    #[serde(default)]
    pub bindings: BTreeMap<String, serde_json::Value>,
    /// Bound parameter values and their destinations, keyed by name.
    #[serde(default)]
    pub parameters: BTreeMap<String, BoundParameter>,
    /// Tracked runtime tones keyed by tone ID.
    #[serde(default)]
    pub runtime_tones: BTreeMap<i64, RuntimeTone>,
    /// Tone frame state at the end of the shot.
    #[serde(default, rename = "frame_state")]
    pub final_tones: Vec<Tone>,
}

impl ControllerProgram {
    /// Read the typed view of a controller /2 document.
    pub fn from_bytes(bytes: &[u8]) -> serde_json::Result<Self> {
        serde_json::from_slice(bytes)
    }
}

/// Value and destinations of a bound program parameter.
#[derive(Clone, Debug, Deserialize, PartialEq)]
pub struct BoundParameter {
    /// Concrete scalar value stored in the program.
    pub value: Scalar,
    /// Exported destinations that consume the parameter.
    pub reaches: Vec<String>,
}

/// Physical role of a line in the controller program.
#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum LineRole {
    /// Carrier drive line.
    Drive,
    /// Measurement line.
    Readout,
    /// Coupling line for interactions between carriers.
    Coupling,
}

/// Physical line and carrier metadata from a controller export.
#[derive(Clone, Debug, Deserialize, PartialEq)]
pub struct ControllerLine {
    /// Exported line index.
    pub line: usize,
    /// Physical role of the line.
    pub role: LineRole,
    /// Physical carrier IDs associated with the line.
    pub qudits: Vec<i64>,
    /// Native line frequencies in Hz in carrier order.
    #[serde(default)]
    pub native_frequencies_hz: Vec<f64>,
    /// Maximum concurrent tones supported by the line, when specified.
    pub max_concurrent_tones: Option<usize>,
}

/// Operation kind encoded in a compact controller event.
#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq)]
#[serde(rename_all = "snake_case")]
#[doc = include_str!("python_links/export/EventKind.md")]
pub enum EventKind {
    /// Play a drive waveform.
    #[serde(rename = "play")]
    Drive,
    /// Read out a carrier.
    Readout,
    /// Wait for a fixed or runtime-computed duration.
    Wait,
    /// Synchronize participating lines.
    Sync,
    /// Execute a retained loop body.
    Loop,
    /// Update a tone's frequency or phase.
    #[serde(rename = "frame_update")]
    ToneUpdate,
    /// Submit a classical function request.
    Call,
    /// Wait for or take a classical reply.
    Answer,
}

impl fmt::Display for EventKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Drive => "play",
            Self::Readout => "readout",
            Self::Wait => "wait",
            Self::Sync => "sync",
            Self::Loop => "loop",
            Self::ToneUpdate => "frame_update",
            Self::Call => "call",
            Self::Answer => "answer",
        })
    }
}

/// One scheduled event in a compact controller program.
#[derive(Clone, Debug, Deserialize, PartialEq)]
pub struct ControllerEvent {
    /// Operation performed by the event.
    pub kind: EventKind,
    /// Line index for an event on one line.
    pub line: Option<usize>,
    /// The event's slot on a shared physical line, when present.
    pub tone_slot: Option<usize>,
    /// Line indices for an operation involving multiple lines.
    #[serde(default)]
    pub lines: Vec<usize>,
    /// Physical carrier IDs associated with the event.
    #[serde(default)]
    pub qudits: Vec<i64>,
    /// Scheduled start time in program clock cycles.
    pub start_cycles: Option<i64>,
    /// Scheduled duration in program clock cycles.
    pub duration_cycles: Option<i64>,
    /// Lower bound on a runtime duration, in program clock cycles.
    pub min_cycles: Option<i64>,
    /// Upper bound on a runtime duration, in program clock cycles.
    pub max_cycles: Option<i64>,
    /// Timing segment containing the event.
    pub segment: Option<usize>,
    /// Retained loop period in program clock cycles.
    pub period_cycles: Option<i64>,
    /// Number of trips for a retained loop.
    pub trips: Option<i64>,
    /// Index in the controller waveform table.
    pub waveform: Option<usize>,
    /// Expression that computes the runtime duration.
    pub length: Option<Expression>,
    /// Expression that supplies the event's runtime value.
    pub value: Option<Expression>,
    /// Name of the classical function involved in the event.
    pub function: Option<String>,
    /// Classical link ID for a request or reply.
    pub link: Option<i64>,
    /// Serialized reply-wait policy.
    pub wait: Option<String>,
    /// Reply timeout in nanoseconds.
    pub timeout_ns: Option<f64>,
    /// Runtime operand expressions in argument order.
    #[serde(default)]
    pub operands: Vec<Expression>,
    /// Enclosing loop iteration coordinates, with `None` for an unspecified index.
    #[serde(default)]
    pub iteration: Vec<Option<i64>>,
    /// Nested events in a retained loop body.
    #[serde(default)]
    pub body: Vec<Self>,
    /// Tone descriptors associated with the event.
    #[serde(default)]
    pub tones: Vec<Tone>,
    /// Branch conditions governing execution of the event.
    #[serde(default)]
    pub conditions: Vec<Condition>,
}

/// Predicate and selected arm of a controller branch.
#[derive(Clone, Debug, Deserialize, PartialEq)]
pub struct Condition {
    /// Exported branch index.
    pub branch: usize,
    /// True for the positive arm and false for the negative arm.
    pub arm: bool,
    /// Serialized kind of branch test.
    pub test: String,
    /// Readout event indices used by the test.
    #[serde(default)]
    pub readouts: Vec<usize>,
    /// Classical answer event indices used by the test.
    #[serde(default)]
    pub answers: Vec<usize>,
    /// Runtime predicate expression, when provided.
    pub expression: Option<Expression>,
}

/// Frequency and phase metadata for an exported tone.
#[derive(Clone, Debug, Deserialize, PartialEq)]
pub struct Tone {
    /// Line index associated with the tone.
    pub line: Option<usize>,
    /// Exported tone identifier.
    pub tone: Option<usize>,
    /// Frequency in Hz, when recorded.
    pub frequency_hz: Option<f64>,
    /// Phase in radians, when recorded.
    pub phase_rad: Option<f64>,
    /// Phase increments in radians for enclosing loops.
    #[serde(default)]
    pub phase_step_rad: Vec<Option<f64>>,
}

/// Initial frame settings for a tone tracked at runtime.
#[derive(Clone, Debug, Deserialize, PartialEq)]
pub struct RuntimeTone {
    /// Index of the line carrying the tone.
    pub line: usize,
    /// Frequency in Hz restored when the tone resets.
    pub reset_frequency_hz: Option<f64>,
    /// Phase in radians restored when the tone resets.
    pub reset_phase: Option<f64>,
}

/// Section of a schedule whose timing can move with a runtime operation.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq)]
pub struct Segment {
    /// Exported segment index.
    pub index: usize,
    /// Kind of operation that opened the segment.
    pub opened_by: String,
    /// Line index associated with the opening operation.
    pub line: i64,
    /// Base start time in program clock cycles.
    pub start_cycles: i64,
    /// Minimum shift from the base time in program clock cycles.
    pub min_shift_cycles: i64,
    /// Maximum shift from the base time in program clock cycles, when bounded.
    pub max_shift_cycles: Option<i64>,
    /// Predecessor segment index, when present.
    pub after: Option<usize>,
}

/// Timing and storage configuration for a classical link.
#[derive(Clone, Debug, Deserialize, PartialEq)]
pub struct ControllerLink {
    /// Configured link name, when exported.
    pub name: Option<String>,
    /// Fixed send latency in nanoseconds.
    pub send_ns: f64,
    /// Link transfer rate in bytes per nanosecond.
    pub bandwidth_bytes_per_ns: f64,
    /// Fixed answer transport latency in nanoseconds.
    pub answer_delay_ns: f64,
    /// Bytes reserved per message slot, when specified.
    pub slot_bytes: Option<usize>,
    /// Number of message slots, when specified.
    pub slots: Option<usize>,
}

/// Scheduled instance of a classical request and its reply timing.
#[derive(Clone, Debug, Deserialize, PartialEq)]
pub struct ControllerCall {
    /// Name of the function submitted.
    #[doc = include_str!("python_links/export/ControllerCall/function.md")]
    pub function: String,
    /// Classical link ID used by the call.
    #[doc = include_str!("python_links/export/ControllerCall/link.md")]
    pub link: i64,
    /// Configured name of the link, when present.
    #[doc = include_str!("python_links/export/ControllerCall/link_name.md")]
    pub link_name: Option<String>,
    /// Instance of a link assigned to one controller.
    pub controller: Option<usize>,
    /// Timing segment containing the call.
    #[doc = include_str!("python_links/export/ControllerCall/segment.md")]
    pub segment: usize,
    /// Scheduled submit time in program clock cycles.
    #[doc = include_str!("python_links/export/ControllerCall/submit_cycles.md")]
    pub submit_cycles: Option<i64>,
    /// Submit duration in program clock cycles.
    #[doc = include_str!("python_links/export/ControllerCall/submit_duration_cycles.md")]
    pub submit_duration_cycles: Option<i64>,
    /// Time the reply is due in program clock cycles.
    #[doc = include_str!("python_links/export/ControllerCall/due_cycles.md")]
    pub due_cycles: Option<i64>,
    /// Time the reply is taken in program clock cycles.
    #[doc = include_str!("python_links/export/ControllerCall/taken_cycles.md")]
    pub taken_cycles: Option<i64>,
    /// Time the reply is first consumed in program clock cycles.
    #[doc = include_str!("python_links/export/ControllerCall/first_use_cycles.md")]
    pub first_use_cycles: Option<i64>,
    /// Latest time the reply may be used to meet the schedule, in program clock cycles.
    pub deadline_cycles: Option<i64>,
    /// Exposed wait in program clock cycles.
    #[doc = include_str!("python_links/export/ControllerCall/exposed_cycles.md")]
    pub exposed_cycles: Option<i64>,
    /// Enclosing loop iteration coordinates, with `None` for an unspecified index.
    #[serde(default)]
    pub iteration: Vec<Option<i64>>,
}

impl ControllerCall {
    /// Portion of the reply budget that overlaps other work.
    #[doc = include_str!("python_links/export/ControllerCall/hidden_cycles.md")]
    pub fn hidden_cycles(&self) -> Option<i64> {
        let hidden = i128::from(self.due_cycles?)
            - i128::from(self.submit_cycles?)
            - i128::from(self.exposed_cycles?);
        i64::try_from(hidden.max(0)).ok()
    }

    /// How much later the reply could arrive without delaying its first use.
    #[doc = include_str!("python_links/export/ControllerCall/slack_cycles.md")]
    pub fn slack_cycles(&self) -> Option<i64> {
        self.first_use_cycles?.checked_sub(self.due_cycles?)
    }

    /// How far the reply is due inside the deadline, or negative when missed.
    #[doc = include_str!("python_links/export/ControllerCall/deadline_slack_cycles.md")]
    pub fn deadline_slack_cycles(&self) -> Option<i64> {
        self.deadline_cycles?.checked_sub(self.due_cycles?)
    }
}

/// Wire manifest for classical functions referenced by the program.
#[derive(Clone, Debug, Deserialize, PartialEq)]
pub struct CallManifest {
    /// Serialized manifest format identifier.
    pub format: String,
    /// Function signatures with addressing and storage metadata.
    pub functions: Vec<ManifestFunction>,
}

/// Wire signature and resource requirements of one classical function.
#[derive(Clone, Debug, Deserialize, PartialEq)]
pub struct ManifestFunction {
    /// Name of the classical function.
    pub name: String,
    /// Numeric request opcode used to dispatch the function.
    #[doc = include_str!("python_links/export/ManifestFunction/dispatch_key.md")]
    pub dispatch_key: u32,
    /// Number of equiprobable values for a controller random source.
    pub random: Option<i64>,
    /// Classical link ID used by the function.
    pub link: i64,
    /// Configured name of the link, when present.
    pub link_name: Option<String>,
    /// Serialized wire descriptors for arguments in declaration order.
    pub argument_types: Vec<serde_json::Value>,
    /// Serialized wire descriptors for results in declaration order.
    pub result_types: Vec<serde_json::Value>,
    /// Service latency in nanoseconds, when specified.
    pub latency_ns: Option<ManifestLatency>,
    /// Encoded request size in bytes.
    pub request_bytes: usize,
    /// Encoded reply size in bytes.
    pub answer_bytes: usize,
    /// Bytes required in a message slot.
    pub slot_bytes: usize,
    /// Number of message slots.
    pub slots: usize,
}

/// Service-latency bounds stored in a classical function manifest.
#[derive(Clone, Copy, Debug, Deserialize, PartialEq)]
pub struct ManifestLatency {
    /// Minimum service latency in nanoseconds.
    #[serde(rename = "min")]
    pub minimum: f64,
    /// Nominal service latency in nanoseconds.
    pub nominal: f64,
    /// Maximum service latency in nanoseconds.
    #[serde(rename = "max")]
    pub maximum: f64,
}
