// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Rust kernel authoring with explicit host and recorded control flow.
//!
//! Python's `compare_symbolic`, `compare_measurement`, and `bad_attribute`
//! corpus cases name errors caught by Rust's type checker. Kernel parameters
//! are expressions, measurements are runtime conditions, and line handles
//! expose only their supported operations.
//!
//! ```compile_fail
//! use cudaq_pulse::Param;
//! let amplitude = Param::<f64>::new(0, "amplitude");
//! if amplitude.expr() > 0.3 { }
//! ```
//!
//! ```compile_fail
//! use cudaq_pulse::Measurement;
//! fn exceeded(readout: Measurement) -> bool { readout > 1 }
//! ```
//!
//! ```compile_fail
//! use cudaq_pulse::DriveLine;
//! fn missing(line: DriveLine) { let _ = line.missing; }
//! ```
//!
//! Pulse lengths take integer cycles or an explicit [`crate::Time`].
//!
//! ```compile_fail,E0277
//! use cudaq_pulse::KernelBuilder;
//! fn ambiguous_duration(builder: &mut KernelBuilder<'_>) {
//!     let _ = builder.square(20.0_f64, 0.25);
//! }
//! ```
//!
//! The Python tracer refuses the corpus's `while_loop` case. A Rust host
//! `while` loop may emit a fixed number of operations as its body runs.
//! Use a builder region for recorded loops, and use `if_` to branch on a
//! measurement or a classical answer bit.

mod chosen;
mod classical;
mod conditions;
mod definitions;
mod gates;
mod motion;
mod numeric;
mod pulse;
mod regions;
mod unit_warnings;

use std::{
    collections::{BTreeMap, BTreeSet, HashMap},
    fmt,
    panic::Location as SourceLocation,
    sync::atomic::{AtomicU64, Ordering},
};

use crate::{
    LineRole, Target, packed_schema as packed,
    units::{RoundDirection, Time, UnitError},
};

pub use chosen::Chosen;
pub use classical::{
    ClassicalAnswer, ClassicalArgument, ClassicalBit, ClassicalCall, ClassicalFunction,
    ClassicalReply, ClassicalType, Comparison, LatencyMode,
};
use conditions::CompoundFact;
pub use conditions::Cond;
pub use definitions::{Definition, DefinitionLines};
pub use motion::{CouplingLine, CouplingPlacement, CouplingPump, MoveLine, SiteMove};
use numeric::NumericKey;
pub use numeric::{Expr, NumericType, Param, ParameterInfo};
pub use regions::{BlockPolicy, ExitWhen, LoopExit, StandInCondition};
use regions::{Location, LoopState};
use unit_warnings::UnitDiagnostics;
pub use unit_warnings::UnitWarning;

const MAX_CYCLES: i64 = 1 << 53;
static NEXT_BUILDER: AtomicU64 = AtomicU64::new(1);

type Writer = fn(&mut Vec<i64>, &[i64], u16) -> Result<(), packed::RecordError>;
pub type BuildResult<T> = Result<T, BuildError>;

#[derive(Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum BuildError {
    InvalidInput(&'static str),
    InvalidDuration(&'static str),
    InvalidWaveform(&'static str),
    LimitExceeded(&'static str),
    Calibration(&'static str),
    WrongBuilder,
    OutOfScope,
    ValueOverflow,
    UnfinishedRegion,
    Aborted,
    /// A check of a host value failed while recording a kernel.
    AssertionFailed {
        /// Detail supplied by the kernel, possibly empty.
        message: String,
        /// Source location of the check.
        location: &'static SourceLocation<'static>,
    },
    Encoding(packed::RecordError),
    Units(UnitError),
    Native(crate::Error),
}

impl fmt::Display for BuildError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidInput(reason)
            | Self::InvalidDuration(reason)
            | Self::InvalidWaveform(reason)
            | Self::LimitExceeded(reason)
            | Self::Calibration(reason) => f.write_str(reason),
            Self::WrongBuilder => f.write_str("this value comes from another kernel builder"),
            Self::OutOfScope => f.write_str("this value is outside its kernel region"),
            Self::ValueOverflow => f.write_str("a packed value exceeds the native word size"),
            Self::UnfinishedRegion => f.write_str("the packed program has an unfinished region"),
            Self::Aborted => f.write_str("the kernel builder stopped after an incomplete record"),
            Self::AssertionFailed { message, .. } if message.is_empty() => {
                f.write_str("assertion failed in kernel")
            }
            Self::AssertionFailed { message, .. } => {
                write!(f, "assertion failed in kernel: {message}")
            }
            Self::Encoding(error) => write!(f, "cannot encode a packed record ({error:?})"),
            Self::Units(error) => fmt::Display::fmt(error, f),
            Self::Native(error) => fmt::Display::fmt(error, f),
        }
    }
}

impl std::error::Error for BuildError {}

impl BuildError {
    /// Return the stable diagnostic code, when one was assigned.
    pub fn error_code(&self) -> Option<crate::ErrorCode> {
        match self {
            Self::AssertionFailed { .. } => Some(crate::ErrorCode::KernelRaised),
            Self::Native(error) => error.error_code(),
            _ => None,
        }
    }
}

impl From<UnitError> for BuildError {
    fn from(error: UnitError) -> Self {
        Self::Units(error)
    }
}

impl From<crate::Error> for BuildError {
    fn from(error: crate::Error) -> Self {
        Self::Native(error)
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Qudit {
    owner: u64,
    index: i64,
    scope: usize,
}

#[derive(Clone, Copy, Debug)]
pub struct Tone {
    owner: u64,
    index: usize,
}

#[derive(Clone, Copy, Debug)]
struct LineKey {
    owner: u64,
    index: usize,
}

#[derive(Debug)]
pub struct DriveLine(LineKey, Tone);

impl DriveLine {
    pub fn tone(&self) -> Tone {
        self.1
    }
}

#[derive(Debug)]
pub struct ReadoutLine(LineKey, Tone);

impl ReadoutLine {
    pub fn tone(&self) -> Tone {
        self.1
    }
}

pub enum Line<'a> {
    Drive(&'a mut DriveLine),
    Readout(&'a mut ReadoutLine),
    Coupling(&'a mut CouplingLine),
    Move(&'a mut MoveLine),
}

impl Line<'_> {
    fn key(&self) -> LineKey {
        match self {
            Self::Drive(line) => line.0,
            Self::Readout(line) => line.0,
            Self::Coupling(line) => line.key,
            Self::Move(line) => line.0,
        }
    }
}

impl<'a> From<&'a mut DriveLine> for Line<'a> {
    fn from(line: &'a mut DriveLine) -> Self {
        Self::Drive(line)
    }
}

impl<'a> From<&'a mut ReadoutLine> for Line<'a> {
    fn from(line: &'a mut ReadoutLine) -> Self {
        Self::Readout(line)
    }
}

#[derive(Clone, Copy, Debug)]
struct Value {
    owner: u64,
    id: i64,
    scope: usize,
}

#[derive(Clone, Copy, Debug)]
pub struct Waveform {
    value: Value,
    duration: Option<i64>,
    has_imaginary: bool,
}

impl Waveform {
    pub fn duration_cycles(&self) -> Option<i64> {
        self.duration
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Measurement(Value);

/// A measured outcome or an encoded runtime boolean used by a branch or select.
#[derive(Clone, Copy, Debug)]
pub struct Condition {
    value: Value,
    kind: ConditionKind,
    stand_in: bool,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum ConditionKind {
    Measurement,
    Bit,
}

impl Condition {
    fn new(value: Value, kind: ConditionKind) -> Self {
        Self {
            value,
            kind,
            stand_in: false,
        }
    }
}

impl From<Measurement> for Condition {
    fn from(value: Measurement) -> Self {
        Self::new(value.0, ConditionKind::Measurement)
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Probe(Value);

#[derive(Clone, Copy)]
struct LineState {
    id: i64,
    kind: LineKind,
    tone: Option<usize>,
    scope: usize,
    custom_drive: bool,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum LineKind {
    Qudit(i64, LineRole, i64),
    Coupling(CouplingPlacement, usize),
    Move(i64),
}

impl LineKind {
    fn sync_code(self) -> i64 {
        match self {
            Self::Qudit(_, LineRole::Drive, _) | Self::Move(_) => packed::LINE_TYPE_DRIVE_LINE,
            Self::Qudit(_, LineRole::Readout, _) => packed::LINE_TYPE_READOUT_LINE,
            Self::Coupling(..) => 2,
        }
    }
}

#[derive(Clone, Copy)]
struct ToneState {
    id: i64,
    scope: usize,
    pump: Option<CouplingPump>,
}

struct CycleLimit {
    max_cycles: i64,
    position: usize,
}

#[derive(Clone, Debug)]
pub enum Duration {
    Cycles(i64),
    Time(Time),
    Expression(Expr),
}

impl From<i64> for Duration {
    fn from(cycles: i64) -> Self {
        Self::Cycles(cycles)
    }
}

impl From<Time> for Duration {
    fn from(time: Time) -> Self {
        Self::Time(time)
    }
}

impl From<Expr> for Duration {
    fn from(expression: Expr) -> Self {
        Self::Expression(expression)
    }
}

#[derive(Clone, Debug)]
pub enum ShapeTime {
    Cycles(Expr),
    Time(Time),
}

impl<T: Into<Expr>> From<T> for ShapeTime {
    fn from(cycles: T) -> Self {
        Self::Cycles(cycles.into())
    }
}

impl From<Time> for ShapeTime {
    fn from(time: Time) -> Self {
        Self::Time(time)
    }
}

/// Rust authoring state for a single packed pulse kernel.
pub struct KernelBuilder<'a> {
    owner: u64,
    target: Option<&'a Target>,
    clock_ghz: f64,
    words: Vec<i64>,
    sources: Vec<(usize, &'static SourceLocation<'static>)>,
    unit_diagnostics: Option<Box<UnitDiagnostics>>,
    last_opcode: Option<i64>,
    next_id: i64,
    qudit_count: i64,
    op_count: usize,
    expectation_count: usize,
    has_definition_calls: bool,
    qudits: BTreeMap<(usize, i64), Qudit>,
    lines: Vec<LineState>,
    broadcast_drive_lines: BTreeMap<Vec<i64>, (i64, f64)>,
    coupling_lines: BTreeMap<Vec<i64>, Vec<usize>>,
    tones: Vec<ToneState>,
    carried_names: BTreeMap<Location, String>,
    classical_functions: Vec<ClassicalFunction>,
    stand_ins: BTreeSet<i64>,
    branch_facts: BTreeMap<i64, bool>,
    compound_facts: Vec<CompoundFact>,
    parameters: BTreeMap<usize, (ParameterInfo, i64)>,
    numeric_values: HashMap<NumericKey, (Expr, i64)>,
    numeric_order: Vec<NumericKey>,
    scopes: Vec<usize>,
    loops: Vec<LoopState>,
    next_scope: usize,
    cycle_limit: Option<CycleLimit>,
    aborted: bool,
}

impl KernelBuilder<'static> {
    pub fn new(clock_ghz: f64) -> BuildResult<Self> {
        Self::with_clock(clock_ghz, None)
    }
}

impl<'a> KernelBuilder<'a> {
    pub fn for_target(target: &'a Target) -> Self {
        Self::with_clock(target.clock_ghz(), Some(target)).expect("validated target clock")
    }

    fn with_clock(clock_ghz: f64, target: Option<&'a Target>) -> BuildResult<Self> {
        if !clock_ghz.is_finite() || clock_ghz <= 0.0 {
            return Err(UnitError::InvalidClock.into());
        }
        let owner = NEXT_BUILDER.fetch_add(1, Ordering::Relaxed);
        assert_ne!(owner, 0, "kernel builder identity space exhausted");
        Ok(Self {
            owner,
            target,
            clock_ghz,
            words: Vec::new(),
            sources: Vec::new(),
            unit_diagnostics: None,
            last_opcode: None,
            next_id: 0,
            qudit_count: 0,
            op_count: 0,
            expectation_count: 0,
            has_definition_calls: false,
            qudits: BTreeMap::new(),
            lines: Vec::new(),
            broadcast_drive_lines: BTreeMap::new(),
            coupling_lines: BTreeMap::new(),
            tones: Vec::new(),
            carried_names: BTreeMap::new(),
            classical_functions: Vec::new(),
            stand_ins: BTreeSet::new(),
            branch_facts: BTreeMap::new(),
            compound_facts: Vec::new(),
            parameters: BTreeMap::new(),
            numeric_values: HashMap::new(),
            numeric_order: Vec::new(),
            scopes: vec![0],
            loops: Vec::new(),
            next_scope: 1,
            cycle_limit: None,
            aborted: false,
        })
    }

    pub fn clock_ghz(&self) -> f64 {
        self.clock_ghz
    }

    pub fn qudit_count(&self) -> i64 {
        self.qudit_count
    }

    pub fn op_count(&self) -> usize {
        self.op_count
    }

    /// Assert a build-time condition while recording a kernel.
    ///
    /// Use an empty message for a bare assertion. Runtime conditions are
    /// recorded with [`Self::if_cond`].
    #[track_caller]
    pub fn check(&self, condition: bool, message: impl Into<String>) -> BuildResult<()> {
        self.ready()?;
        if condition {
            return Ok(());
        }
        Err(BuildError::AssertionFailed {
            message: message.into(),
            location: SourceLocation::caller(),
        })
    }

    pub fn words(&self) -> BuildResult<&[i64]> {
        self.ready()?;
        if self.scopes.len() != 1 || !self.stand_ins.is_empty() {
            return Err(BuildError::UnfinishedRegion);
        }
        Ok(&self.words)
    }

    pub fn into_words(self) -> BuildResult<Vec<i64>> {
        self.words()?;
        Ok(self.words)
    }

    /// Record a target's longest supported program duration. A later limit
    /// tightens the same record, and each line acquired counts toward it.
    #[track_caller]
    pub fn limit_cycles(&mut self, max_cycles: i64) -> BuildResult<()> {
        self.ready()?;
        if max_cycles <= 0 {
            return Err(BuildError::InvalidInput(
                "maximum program duration must be positive",
            ));
        }
        if let Some(limit) = &mut self.cycle_limit {
            limit.max_cycles = limit.max_cycles.min(max_cycles);
        } else {
            let position = self.words.len() + 1;
            self.emit(packed::write_max_cycles, &[max_cycles], 0)?;
            self.cycle_limit = Some(CycleLimit {
                max_cycles,
                position,
            });
        }
        self.update_cycle_limit();
        Ok(())
    }

    #[track_caller]
    fn update_cycle_limit(&mut self) {
        if let Some(limit) = &self.cycle_limit {
            let carriers = self
                .lines
                .iter()
                .map(|line| match line.kind {
                    LineKind::Qudit(..) => 1,
                    LineKind::Coupling(_, carriers) => carriers,
                    LineKind::Move(_) => 0,
                })
                .sum::<usize>();
            self.words[limit.position] =
                (i128::from(limit.max_cycles) * carriers.max(1) as i128).min(1 << 60) as i64;
        }
    }

    /// Bind a physical qudit. Bind input qudits in argument order before
    /// beginning the kernel body, as the Python tracer does.
    #[track_caller]
    pub fn qudit(&mut self, index: i64) -> BuildResult<Qudit> {
        if index < 0
            || self
                .target
                .is_some_and(|target| target.carrier_ids().binary_search(&index).is_err())
        {
            return Err(BuildError::InvalidInput(
                "qudit index is not a physical carrier",
            ));
        }
        self.bind_qudit(index)
    }

    /// Bind a runtime qudit slot. Its packed carrier is `-1 - slot`.
    #[track_caller]
    pub fn runtime_qudit(&mut self, slot: i64) -> BuildResult<Qudit> {
        if slot < 0 {
            return Err(BuildError::InvalidInput("runtime slot cannot be negative"));
        }
        self.bind_qudit(-slot.checked_add(1).ok_or(BuildError::ValueOverflow)?)
    }

    #[track_caller]
    fn bind_qudit(&mut self, index: i64) -> BuildResult<Qudit> {
        self.ready()?;
        for scope in self.scopes.iter().rev() {
            if let Some(qudit) = self.qudits.get(&(*scope, index)) {
                return Ok(*qudit);
            }
        }
        let count = index.checked_add(1).ok_or(BuildError::ValueOverflow)?;
        self.reserve(1)?; // Qudit binding consumes a value ID without a record.
        self.qudit_count = self.qudit_count.max(count);
        let scope = self.scope();
        let qudit = Qudit {
            owner: self.owner,
            index,
            scope,
        };
        self.qudits.insert((scope, index), qudit);
        Ok(qudit)
    }

    #[track_caller]
    #[doc = include_str!("../python_links/builder/KernelBuilder/drive_line.md")]
    pub fn drive_line(&mut self, qudit: &Qudit) -> BuildResult<DriveLine> {
        let (key, tone) = self.allocate_line(qudit, LineRole::Drive, None)?;
        Ok(DriveLine(key, tone))
    }

    /// Acquire a named dedicated drive line from a single-controller target.
    /// Bind the physical carrier before recording the acquisition.
    #[track_caller]
    pub fn drive_line_named(&mut self, qudit: &Qudit, name: &str) -> BuildResult<DriveLine> {
        self.check_scope(qudit.owner, qudit.scope)?;
        let line = self
            .target
            .and_then(|target| target.named_drive_line(qudit.index, name))
            .ok_or(BuildError::InvalidInput(
                "the target does not publish a supported named drive line for this carrier",
            ))?;
        let (key, tone) = self.allocate_line(qudit, LineRole::Drive, Some(line))?;
        Ok(DriveLine(key, tone))
    }

    #[track_caller]
    #[doc = include_str!("../python_links/builder/KernelBuilder/readout_line.md")]
    pub fn readout_line(&mut self, qudit: &Qudit) -> BuildResult<ReadoutLine> {
        let (key, tone) = self.allocate_line(qudit, LineRole::Readout, None)?;
        Ok(ReadoutLine(key, tone))
    }

    #[track_caller]
    fn allocate_line(
        &mut self,
        qudit: &Qudit,
        role: LineRole,
        specification: Option<crate::target::NamedDriveLine>,
    ) -> BuildResult<(LineKey, Tone)> {
        self.check_scope(qudit.owner, qudit.scope)?;
        let number = specification.map_or(0, |line| line.number);
        let specification = specification.filter(|line| {
            line.number != 0
                || line.frequency_hz.is_some()
                || line.amplitude_scale_rad_per_ns.is_some()
                || line.transition.is_some()
        });
        let custom_drive = specification.is_some();
        let kind = LineKind::Qudit(qudit.index, role, number);
        for (index, line) in self.lines.iter().enumerate() {
            if line.kind == kind && self.scopes.contains(&line.scope) {
                if line.custom_drive != custom_drive {
                    return Err(BuildError::InvalidInput(
                        "acquire this drive line consistently by name",
                    ));
                }
                let key = LineKey {
                    owner: self.owner,
                    index,
                };
                let tone = Tone {
                    owner: self.owner,
                    index: line.tone.expect("qudit line tone"),
                };
                return Ok((key, tone));
            }
        }
        let line = self.reserve(2)?;
        let tone = Tone {
            owner: self.owner,
            index: self.tones.len(),
        };
        let key = LineKey {
            owner: self.owner,
            index: self.lines.len(),
        };
        let write = match role {
            LineRole::Drive => packed::write_alloc_drive,
            LineRole::Readout => packed::write_alloc_readout,
        };
        if let Some(specification) = specification {
            let transition = specification
                .transition
                .map_or(-1, |[lower, upper]| (lower << 16) | upper);
            self.op(
                write,
                &[
                    qudit.index,
                    line,
                    line + 1,
                    number,
                    bits(specification.frequency_hz.unwrap_or(f64::NAN)),
                    bits(specification.amplitude_scale_rad_per_ns.unwrap_or(f64::NAN)),
                    transition,
                ],
                0,
            )?;
        } else {
            self.op(write, &[qudit.index, line, line + 1], 0)?;
        }
        let scope = self.scope();
        self.lines.push(LineState {
            id: line,
            kind,
            tone: Some(tone.index),
            scope,
            custom_drive,
        });
        self.tones.push(ToneState {
            id: line + 1,
            scope,
            pump: None,
        });
        self.update_cycle_limit();
        Ok((key, tone))
    }

    /// Allocate a separate, explicitly configured tone state.
    #[track_caller]
    pub fn tone(&mut self, frequency_hz: f64, phase_rad: f64) -> BuildResult<Tone> {
        self.new_tone(frequency_hz, phase_rad, None)
    }

    /// Allocate a tone at a target's carrier for the given transition.
    #[track_caller]
    pub fn transition_tone(
        &mut self,
        qudit: &Qudit,
        role: LineRole,
        transition: [i64; 2],
    ) -> BuildResult<Tone> {
        self.check_scope(qudit.owner, qudit.scope)?;
        let frequency = self
            .target
            .and_then(|target| target.line_tones(qudit.index, role))
            .and_then(|tones| tones.frequencies_hz.get(&transition))
            .copied()
            .ok_or(BuildError::InvalidInput(
                "target does not publish the transition tone",
            ))?;
        self.new_tone(frequency, 0.0, Some(transition))
    }

    #[track_caller]
    fn new_tone(
        &mut self,
        frequency: f64,
        phase: f64,
        transition: Option<[i64; 2]>,
    ) -> BuildResult<Tone> {
        let frequency = float_bits(frequency)?;
        let phase = float_bits(phase)?;
        let id = self.reserve(1)?;
        if let Some([low, high]) = transition {
            self.op(
                packed::write_alloc_tone,
                &[id, frequency, phase, low, high],
                0,
            )?;
        } else {
            self.op(packed::write_alloc_tone, &[id, frequency, phase], 0)?;
        }
        let tone = Tone {
            owner: self.owner,
            index: self.tones.len(),
        };
        self.tones.push(ToneState {
            id,
            scope: self.scope(),
            pump: None,
        });
        Ok(tone)
    }

    pub fn round_duration(
        &self,
        line: Line<'_>,
        duration: impl Into<Duration>,
        direction: RoundDirection,
    ) -> BuildResult<i64> {
        let state = self.line_state(line.key())?;
        let grid = match state.kind {
            LineKind::Qudit(qudit, role, _) => self
                .target
                .and_then(|target| target.line_grid(qudit, role))
                .map_or(1, |grid| grid.grid_cycles),
            LineKind::Coupling(placement, _) => placement.grid_cycles.max(1),
            LineKind::Move(_) => 1,
        };
        let cycles = match duration.into() {
            Duration::Cycles(value) => crate::units::round_on_grid(value as f64, grid, direction)?,
            Duration::Time(value) => value.round_cycles(self.clock_ghz, grid, direction)?,
            Duration::Expression(_) => {
                return Err(BuildError::InvalidInput(
                    "a rounded duration must be known when building the kernel",
                ));
            }
        };
        if let Some(checks) = &self.unit_diagnostics {
            checks.remember_rounded(cycles);
        }
        Ok(cycles)
    }

    fn duration(&self, value: Duration, minimum: i64) -> BuildResult<Duration> {
        let value = match value {
            Duration::Time(time) => time.to_cycles(self.clock_ghz)?,
            Duration::Cycles(cycles) => cycles,
            symbolic => return Ok(symbolic),
        };
        if !(minimum..=MAX_CYCLES).contains(&value) {
            return Err(BuildError::InvalidDuration(
                "duration is outside the supported cycle range",
            ));
        }
        Ok(Duration::Cycles(value))
    }

    fn line_state(&self, key: LineKey) -> BuildResult<LineState> {
        if key.owner != self.owner {
            return Err(BuildError::WrongBuilder);
        }
        let state = self.lines[key.index];
        self.check_scope(key.owner, state.scope)?;
        Ok(state)
    }

    fn tone_id(&self, tone: Tone) -> BuildResult<i64> {
        if tone.owner != self.owner {
            return Err(BuildError::WrongBuilder);
        }
        let state = self.tones[tone.index];
        self.check_scope(tone.owner, state.scope)?;
        Ok(state.id)
    }

    fn value_id(&self, value: Value) -> BuildResult<i64> {
        self.check_scope(value.owner, value.scope)?;
        Ok(value.id)
    }

    fn condition_id(&self, condition: Condition) -> BuildResult<i64> {
        let id = self.value_id(condition.value)?;
        if condition.stand_in && !self.stand_ins.contains(&id) {
            return Err(BuildError::OutOfScope);
        }
        Ok(id)
    }

    fn value(&self, id: i64) -> Value {
        Value {
            owner: self.owner,
            id,
            scope: self.scope(),
        }
    }

    fn scope(&self) -> usize {
        *self.scopes.last().expect("root scope")
    }

    fn check_scope(&self, owner: u64, scope: usize) -> BuildResult<()> {
        self.ready()?;
        if owner != self.owner {
            return Err(BuildError::WrongBuilder);
        }
        if !self.scopes.contains(&scope) {
            return Err(BuildError::OutOfScope);
        }
        Ok(())
    }

    fn ready(&self) -> BuildResult<()> {
        if self.aborted {
            return Err(BuildError::Aborted);
        }
        Ok(())
    }

    #[track_caller]
    fn reserve(&mut self, count: usize) -> BuildResult<i64> {
        self.ready()?;
        let first = self.next_id;
        self.next_id = first
            .checked_add(word(count)?)
            .ok_or(BuildError::ValueOverflow)?;
        Ok(first)
    }

    #[track_caller]
    fn emit(&mut self, write: Writer, payload: &[i64], mask: u16) -> BuildResult<()> {
        self.ready()?;
        let start = self.words.len();
        let result = write(&mut self.words, payload, mask).map_err(BuildError::Encoding);
        if result.is_err() {
            self.aborted = true;
        } else {
            self.last_opcode = Some(self.words[start] & packed::OPCODE_MASK);
            self.sources.push((start, SourceLocation::caller()));
        }
        result
    }

    #[track_caller]
    fn op(&mut self, write: Writer, payload: &[i64], mask: u16) -> BuildResult<()> {
        self.emit(write, payload, mask)?;
        self.op_count += 1;
        Ok(())
    }
}

/// A Rust closure's recorded pulse program and its compile target.
#[doc = include_str!("../python_links/builder/Kernel.md")]
pub struct Kernel<'a> {
    pub(crate) target: &'a Target,
    pub(crate) name: String,
    pub(crate) words: Vec<i64>,
    pub(crate) parameters: Vec<ParameterInfo>,
    pub(crate) sources: Vec<(usize, &'static SourceLocation<'static>)>,
    unit_warnings: Vec<UnitWarning>,
    pub(crate) used_links: Vec<i64>,
    pub(crate) broadcast_drive_lines: BTreeMap<Vec<i64>, (i64, f64)>,
    pub(crate) qudit_count: i64,
    pub(crate) slot_count: i64,
    pub(crate) op_count: usize,
    pub(crate) has_definition_calls: bool,
    pub(crate) has_selects: bool,
    pub(crate) max_duration_cycles: Option<i64>,
}

impl<'a> Kernel<'a> {
    /// Record a closure once using the target's carriers, calibrations, and clock.
    pub fn new(
        name: impl Into<String>,
        target: &'a Target,
        record: impl FnOnce(&mut KernelBuilder<'a>) -> BuildResult<()>,
    ) -> BuildResult<Self> {
        let mut builder = KernelBuilder::for_target(target);
        record(&mut builder)?;
        builder.words()?;
        let used_links = builder
            .classical_functions
            .iter()
            .map(|function| i64::from(function.link))
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect();
        let slot_count = builder
            .qudits
            .keys()
            .filter(|(_, id)| *id < 0)
            .map(|(_, id)| -id)
            .max()
            .unwrap_or_default();
        let has_selects = builder
            .sources
            .iter()
            .any(|&(start, _)| builder.words[start] & packed::OPCODE_MASK == packed::OP_SELECT);
        Ok(Self {
            target,
            name: name.into(),
            words: builder.words,
            parameters: builder
                .parameters
                .into_values()
                .map(|(info, _)| info)
                .collect(),
            sources: builder.sources,
            unit_warnings: builder
                .unit_diagnostics
                .map_or_else(Vec::new, |state| state.warnings),
            used_links,
            broadcast_drive_lines: builder.broadcast_drive_lines,
            qudit_count: builder.qudit_count,
            slot_count,
            op_count: builder.op_count,
            has_definition_calls: builder.has_definition_calls,
            has_selects,
            max_duration_cycles: builder.cycle_limit.map(|limit| limit.max_cycles),
        })
    }

    /// Packed words in the native compiler's shared record format.
    pub fn packed_words(&self) -> &[i64] {
        &self.words
    }

    /// Numeric parameters in declaration order.
    pub fn parameters(&self) -> &[ParameterInfo] {
        &self.parameters
    }

    /// Unit warnings captured while recording the kernel.
    pub fn unit_warnings(&self) -> &[UnitWarning] {
        &self.unit_warnings
    }

    pub(crate) fn source_at(&self, word: u64) -> Option<&'static SourceLocation<'static>> {
        let word = usize::try_from(word).ok()?;
        let index = self
            .sources
            .partition_point(|&(start, _)| start <= word)
            .checked_sub(1)?;
        Some(self.sources[index].1)
    }
}

fn word(size: usize) -> BuildResult<i64> {
    i64::try_from(size).map_err(|_| BuildError::ValueOverflow)
}

fn bits(number: f64) -> i64 {
    number.to_bits() as i64
}

fn float_bits(number: f64) -> BuildResult<i64> {
    if !number.is_finite() {
        return Err(BuildError::InvalidInput("numeric operands must be finite"));
    }
    Ok(bits(number))
}
