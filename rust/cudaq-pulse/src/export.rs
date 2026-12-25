// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Controller exports, with typed readers for compact programs and runtime values.

use std::collections::BTreeMap;

use serde::Deserialize;

use crate::{Module, Schedule, Target};

pub(crate) mod emulator;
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
    Slot(usize),
    Float(f64),
    VectorElement(f64),
}

/// A symbol declaration and its value in the current specialization.
#[derive(Clone, Copy, Debug)]
pub struct ExportSymbol<'a> {
    pub name: &'a str,
    pub parameter: &'a str,
    pub position: Option<usize>,
    pub value: ExportSymbolValue,
}

/// Provenance for a concrete /1 export. The original symbolic module
/// supplies dependencies while the role supplies the values that were bound.
#[derive(Clone, Copy, Debug)]
pub struct ExportRole<'a> {
    pub symbolic_module: &'a Module,
    pub program_id: &'a str,
    pub slot_carriers: &'a [i64],
    pub symbols: &'a [ExportSymbol<'a>],
}

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq)]
pub enum Format {
    #[serde(rename = "cudaq-pulse.controller/2")]
    ControllerV2,
}

/// A compact controller program. Use the native writer to obtain canonical bytes.
#[derive(Clone, Debug, Deserialize, PartialEq)]
pub struct ControllerProgram {
    pub format: Format,
    pub quantum_system: String,
    pub clock_ghz: f64,
    pub sample_rate_ghz: f64,
    pub schedule: String,
    pub qudits: Vec<i64>,
    pub lines: Vec<ControllerLine>,
    pub waveforms: Vec<Waveform>,
    pub samples: Option<Vec<Option<WaveformSamples>>>,
    pub events: Vec<ControllerEvent>,
    pub segments: Vec<Segment>,
    pub calls: Vec<ControllerCall>,
    pub links: BTreeMap<i64, ControllerLink>,
    pub manifest: CallManifest,
    pub controller: Option<BTreeMap<String, serde_json::Value>>,
    pub program_id: Option<String>,
    #[serde(default)]
    pub symbols: BTreeMap<String, serde_json::Value>,
    #[serde(default)]
    pub programs: BTreeMap<String, serde_json::Value>,
    #[serde(default)]
    pub bindings: BTreeMap<String, serde_json::Value>,
    #[serde(default)]
    pub parameters: BTreeMap<String, BoundParameter>,
    #[serde(default)]
    pub runtime_tones: BTreeMap<i64, RuntimeTone>,
    #[serde(default, rename = "frame_state")]
    pub final_tones: Vec<Tone>,
}

impl ControllerProgram {
    /// Read the typed view of a controller /2 document.
    pub fn from_bytes(bytes: &[u8]) -> serde_json::Result<Self> {
        serde_json::from_slice(bytes)
    }
}

#[derive(Clone, Debug, Deserialize, PartialEq)]
pub struct BoundParameter {
    pub value: Scalar,
    pub reaches: Vec<String>,
}

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum LineRole {
    Drive,
    Readout,
    Coupling,
}

#[derive(Clone, Debug, Deserialize, PartialEq)]
pub struct ControllerLine {
    pub line: usize,
    pub role: LineRole,
    pub qudits: Vec<i64>,
    #[serde(default)]
    pub native_frequencies_hz: Vec<f64>,
    pub max_concurrent_tones: Option<usize>,
}

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum EventKind {
    #[serde(rename = "play")]
    Drive,
    Readout,
    Wait,
    Sync,
    Loop,
    #[serde(rename = "frame_update")]
    ToneUpdate,
    Call,
    Answer,
}

#[derive(Clone, Debug, Deserialize, PartialEq)]
#[doc = include_str!("python_links/export/ControllerEvent.md")]
pub struct ControllerEvent {
    pub kind: EventKind,
    pub line: Option<usize>,
    /// The event's slot on a shared physical line, when present.
    pub tone_slot: Option<usize>,
    #[serde(default)]
    pub lines: Vec<usize>,
    #[serde(default)]
    pub qudits: Vec<i64>,
    pub start_cycles: Option<i64>,
    pub duration_cycles: Option<i64>,
    pub min_cycles: Option<i64>,
    pub max_cycles: Option<i64>,
    pub segment: Option<usize>,
    pub period_cycles: Option<i64>,
    pub trips: Option<i64>,
    pub waveform: Option<usize>,
    pub length: Option<Expression>,
    pub value: Option<Expression>,
    pub function: Option<String>,
    pub link: Option<i64>,
    pub wait: Option<String>,
    pub timeout_ns: Option<f64>,
    #[serde(default)]
    pub operands: Vec<Expression>,
    #[serde(default)]
    pub iteration: Vec<Option<i64>>,
    #[serde(default)]
    pub body: Vec<Self>,
    #[serde(default)]
    pub tones: Vec<Tone>,
    #[serde(default)]
    pub conditions: Vec<Condition>,
}

#[derive(Clone, Debug, Deserialize, PartialEq)]
pub struct Condition {
    pub branch: usize,
    pub arm: bool,
    pub test: String,
    #[serde(default)]
    pub readouts: Vec<usize>,
    #[serde(default)]
    pub answers: Vec<usize>,
    pub expression: Option<Expression>,
}

#[derive(Clone, Debug, Deserialize, PartialEq)]
pub struct Tone {
    pub line: Option<usize>,
    pub tone: Option<usize>,
    pub frequency_hz: Option<f64>,
    pub phase_rad: Option<f64>,
    #[serde(default)]
    pub phase_step_rad: Vec<Option<f64>>,
}

#[derive(Clone, Debug, Deserialize, PartialEq)]
pub struct RuntimeTone {
    pub line: usize,
    pub reset_frequency_hz: Option<f64>,
    pub reset_phase: Option<f64>,
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq)]
pub struct Segment {
    pub index: usize,
    pub opened_by: String,
    pub line: i64,
    pub start_cycles: i64,
    pub min_shift_cycles: i64,
    pub max_shift_cycles: Option<i64>,
    pub after: Option<usize>,
}

#[derive(Clone, Debug, Deserialize, PartialEq)]
pub struct ControllerLink {
    pub name: Option<String>,
    pub send_ns: f64,
    pub bandwidth_bytes_per_ns: f64,
    pub answer_delay_ns: f64,
    pub slot_bytes: Option<usize>,
    pub slots: Option<usize>,
}

#[derive(Clone, Debug, Deserialize, PartialEq)]
pub struct ControllerCall {
    pub function: String,
    pub link: i64,
    pub link_name: Option<String>,
    pub segment: usize,
    pub submit_cycles: Option<i64>,
    pub submit_duration_cycles: Option<i64>,
    pub due_cycles: Option<i64>,
    pub taken_cycles: Option<i64>,
    pub first_use_cycles: Option<i64>,
    pub deadline_cycles: Option<i64>,
    pub exposed_cycles: Option<i64>,
    #[serde(default)]
    pub iteration: Vec<Option<i64>>,
}

#[derive(Clone, Debug, Deserialize, PartialEq)]
pub struct CallManifest {
    pub format: String,
    pub functions: Vec<ManifestFunction>,
}

#[derive(Clone, Debug, Deserialize, PartialEq)]
pub struct ManifestFunction {
    pub name: String,
    pub dispatch_key: u32,
    pub link: i64,
    pub link_name: Option<String>,
    pub argument_types: Vec<serde_json::Value>,
    pub result_types: Vec<serde_json::Value>,
    pub request_bytes: usize,
    pub answer_bytes: usize,
    pub slot_bytes: usize,
    pub slots: usize,
}
