// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Rust frontend for CUDA-Q Pulse.
//!
//! The crate enables `serde_json/arbitrary_precision` to preserve controller
//! integers during JSON parsing and round trips. Cargo unifies that feature
//! with other uses of the same `serde_json` version in a dependency graph.
#![cfg_attr(doc, doc = include_str!("python_links.rs"))]

#[cfg(feature = "macros")]
extern crate self as cudaq_pulse;

/// Implementation details for `#[kernel]` from the matching macros crate release.
#[cfg(feature = "macros")]
#[doc(hidden)]
pub mod __rt;

#[cfg(feature = "macros")]
/// Record a kernel with bare pulse operations and Rust control flow.
///
/// Call the resulting function with a [`Target`] followed by its declared
/// arguments. It returns a [`Kernel`] for [`compile`]. Bare operation
/// names such as `qudit`, `drive_line`, `square`, `drive` and `readout`
/// are reserved inside this form. Use qualified calls for ordinary Rust functions.
///
/// For a typed shot return, spell the outer type as `BuildResult<T>` or
/// `Result<T, BuildError>`. The macro uses that signature to generate a
/// [`ReturningKernel`], and `T` can name a Rust type alias.
///
/// ```
/// use cudaq_pulse::{BuildResult, kernel};
///
/// #[kernel]
/// fn first_pulse(carrier: i64) -> BuildResult<()> {
///     let qubit = qudit(carrier)?;
///     let mut line = drive_line(&qubit)?;
///     drive(&mut line, square(40, 0.25)?)
/// }
/// ```
///
/// Use `block(policy, name, max_duration_cycles, { ... })?` to give a
/// group of operations its own scheduling policy. The body uses the same
/// bare operations as the surrounding kernel and ends with a unit value.
///
/// Use `repeat(range, mode, { ... })?` to select a recorded or expanded
/// loop with [`LoopMode`]. The block has a fixed shape and does not receive
/// the range index. A Rust `for` loop can use the index in host code.
/// `#[kernel(unroll_threshold = 0)]` keeps automatically counted loops
/// recorded. A positive threshold expands a loop when its trip count times
/// its counted pulse calls fits the threshold. The default is eight.
/// `#[kernel(max_traced_operations = 1000)]` sets a recording budget shared
/// with inline helpers. Large expanded kernels reach the limit before an
/// additional operation is recorded. The default is 100 million operations.
///
/// Use `repeat_measurement(range, name, { ... })?` to retain the last
/// measurement of a recorded loop. The block's final expression is a
/// [`Measurement`], and the call returns `None` for an empty range. The
/// name controls the ordering of the retained measurement among the
/// values carried across the loop.
/// Use `repeat_condition(range, name, initial, { ... })?` for a block that
/// yields a condition of the same kind as `initial`. It returns the final
/// condition, or `initial` for an empty range. References captured before
/// the loop still refer to their original values.
///
/// Mark a reusable pulse helper with `#[kernel(helper)]` and invoke it as
/// `inline(helper(arguments))?` inside a kernel. The helper records operations
/// on the caller's lines and can return a measurement or other Rust value.
/// Call a helper method with `inline(value.helper(arguments))?`.
///
/// A mutable reference in a kernel's argument list is an ordinary Rust
/// host argument.
///
/// A statement branch records the reachable arms for a measured condition.
/// An expression such
/// as `let amplitude = if measured { 0.5 } else { 0.0 };` creates a
/// [Chosen] value. A `bool` condition uses the selected host branch.
/// An unqualified `assert!` checks a host value during recording and returns
/// an error with the assertion's source location if it fails.
/// Returning `BuildResult<T>` records a [`ReturningKernel`] when `T` is a
/// [`KernelReturn`] value. Its shot methods resolve root measurements and
/// measured choices within the returned Rust value.
///
/// A host float argument can use `Param::<f64>::static_value(amplitude, "abs()")`
/// to record why the kernel specializes on its value. The operation returns
/// the supplied float for recording-time computation. Read the resulting
/// diagnostic from [`Kernel::warnings`] or [`CompiledKernel::warnings`].
///
/// ```compile_fail,E0308
/// use cudaq_pulse::{Param, kernel};
///
/// #[kernel]
/// fn invalid_static_value(amplitude: f64) {
///     let _ = Param::<i64>::static_value(amplitude, "abs()");
/// }
/// ```
///
/// ```compile_fail,E0308
/// use cudaq_pulse::kernel;
///
/// mod unrelated {
///     pub struct Param<T>(T);
///
///     impl Param<f64> {
///         pub fn static_value(value: f64, _operation: &str) -> f64 { value }
///     }
/// }
///
/// #[kernel]
/// fn unrelated_static_value(amplitude: f64) {
///     let _ = unrelated::Param::<f64>::static_value(amplitude, "abs()");
/// }
/// ```
///
/// Native packed-operation diagnostics point to the Rust source of the operation.
/// Rust name resolution catches a misspelled operation before recording.
///
/// ```compile_fail
/// use cudaq_pulse::kernel;
///
/// #[kernel]
/// fn misspelled_drive() {
///     let mut control = drive_line(&qudit(0)?)?;
///     drvie(&mut control, square(40, 0.1)?)?;
/// }
/// ```
///
/// A static binding and a runtime argument in the same signature need distinct names.
/// ```compile_fail,E0415
/// use cudaq_pulse::kernel;
///
/// #[kernel]
/// fn ambiguous((amplitude, _): (f64, i64), #[runtime] amplitude: f64) {
///     let mut line = drive_line(&qudit(0)?)?;
///     drive(&mut line, square(40, amplitude)?)?;
/// }
/// ```
///
/// A value bound only inside a measured branch cannot be read after it.
///
/// ```compile_fail,E0425
/// # // parity: measured_branch_local
/// use cudaq_pulse::{BuildResult, Measurement, kernel};
///
/// #[kernel]
/// fn unassigned_amplitude(measured: Measurement) -> BuildResult<()> {
///     if measured {
///         let amplitude = 0.3;
///         square(40, amplitude)?;
///     }
///     square(40, amplitude)?;
///     Ok(())
/// }
/// ```
///
/// Use a measurement as the branch condition. Comparing the measurement to
/// an integer is rejected during type checking.
///
/// ```compile_fail,E0369
/// use cudaq_pulse::{BuildResult, kernel};
///
/// #[kernel]
/// fn compare_measurement() -> BuildResult<()> {
///     let mut acquisition = readout_line(&qudit(0)?)?;
///     let measured = readout(&mut acquisition, square(10, 0.2)?)?;
///     if measured == 1 {
///         wait(&mut acquisition, 10)?;
///     }
///     Ok(())
/// }
/// ```
///
/// Pulse lengths take integer cycles or an explicit [`Time`]. A bare floating-point
/// duration is rejected during type checking.
///
/// ```compile_fail,E0277
/// use cudaq_pulse::{BuildResult, kernel};
///
/// #[kernel]
/// fn ambiguous_duration() -> BuildResult<()> {
///     square(20.0_f64, 0.25)?;
///     Ok(())
/// }
/// ```
///
/// ```compile_fail
/// use cudaq_pulse::kernel;
///
/// #[kernel]
/// fn rejected(keep_going: bool) {
///     while keep_going {}
/// }
/// ```
///
/// ```compile_fail
/// use cudaq_pulse::kernel;
///
/// #[kernel]
/// fn rejected() {
///     loop {
///         break;
///     }
/// }
/// ```
///
/// ```compile_fail
/// use cudaq_pulse::kernel;
///
/// #[kernel]
/// async fn rejected() {}
/// ```
///
/// ```compile_fail
/// use cudaq_pulse::kernel;
///
/// #[kernel]
/// fn rejected() {
///     let _deferred = async { 1 };
/// }
/// ```
///
/// ```compile_fail
/// use cudaq_pulse::{BuildResult, Measurement, kernel};
///
/// #[kernel]
/// fn rejected(measured: Measurement) -> BuildResult<()> {
///     if measured {
///         return Ok(());
///     }
///     Ok(())
/// }
/// ```
///
/// ```compile_fail
/// use cudaq_pulse::{BuildResult, Expr, Param, kernel};
///
/// #[kernel]
/// fn rejected() -> BuildResult<Expr> {
///     Ok(Param::<f64>::new(0, "amplitude").expr())
/// }
/// ```
#[doc = include_str!("python_links/kernel_macro.md")]
pub use cudaq_pulse_macros::kernel;

/// Derive a [`controller::FunctionCost`] from a scalar Rust classical function.
///
/// The argument names a companion function returning the summary. The original
/// function remains callable with its usual Rust signature. The summary uses
/// that function's name to identify it in a scheduled call manifest.
///
/// Use primitive integer, float, or boolean values with scalar assignments,
/// arithmetic, comparisons, casts, literal-range `for` loops, and `if` arms.
/// A branch stores both arms and uses the arm with more operations for the path
/// count. The first arm wins ties. Each loop charges its counter and jump per
/// iteration and stores its body once. The summary also counts scalar local
/// bindings and loop counters. Division and remainder count as division.
/// Arithmetic on literal sums, differences, and products is folded in the cost
/// model. The supported subset uses scalar tail returns or a final `return`.
///
/// ```
/// use cudaq_pulse::classical_cost;
///
/// #[classical_cost(estimate_cost)]
/// fn estimate(input: i64) -> i64 {
///     let mut result = input;
///     for step in 0..3 {
///         result += step;
///     }
///     result
/// }
///
/// assert_eq!(estimate(5), 8);
/// assert_eq!(estimate_cost().iteration_count, 3);
/// ```
///
/// ```compile_fail
/// use cudaq_pulse::classical_cost;
///
/// #[classical_cost(count_cost)]
/// fn count(bound: i64) -> i64 {
///     let mut total = 0;
///     for step in 0..bound {
///         total += step;
///     }
///     total
/// }
/// ```
#[cfg(feature = "macros")]
pub use cudaq_pulse_macros::classical_cost;

/// Lower an assertion in the kernel macro, evaluating its message on failure.
#[cfg(feature = "macros")]
#[doc(hidden)]
#[macro_export]
macro_rules! __kernel_assert {
    ($builder:expr, $condition:expr $(,)?) => {
        $crate::__rt::check($builder, $condition, "")
    };
    ($builder:expr, $condition:expr, $($message:tt)+) => {{
        let condition = $condition;
        if condition {
            $crate::__rt::check($builder, true, "")
        } else {
            $crate::__rt::check($builder, false, ::std::format!($($message)+))
        }
    }};
}

/// Flatten mutable line references from nested lists and tuples in source order.
///
/// Pass the result to the `sync` operation inside a kernel, for example
/// `sync(&mut lines![[&mut d0, &mut d1], (&mut readout,)])?`.
#[macro_export]
macro_rules! lines {
    (@append $target:ident;) => {};
    (@append $target:ident; [$($nested:tt)*] $(, $($rest:tt)*)?) => {
        $crate::lines!(@append $target; $($nested)*);
        $crate::lines!(@append $target; $($($rest)*)?);
    };
    (@append $target:ident; ($($nested:tt)*) $(, $($rest:tt)*)?) => {
        $crate::lines!(@append $target; $($nested)*);
        $crate::lines!(@append $target; $($($rest)*)?);
    };
    (@append $target:ident; $line:expr $(, $($rest:tt)*)?) => {
        $target.push($crate::Line::from($line));
        $crate::lines!(@append $target; $($($rest)*)?);
    };
    ($($items:tt)*) => {{
        let mut flattened = ::std::vec::Vec::<$crate::Line<'_>>::new();
        $crate::lines!(@append flattened; $($items)*);
        flattened
    }};
}

/// How a bare `repeat` emits a fixed-shape kernel body.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum LoopMode {
    /// Record one body and a trip count.
    Recorded,
    /// Record the body separately for each trip.
    Expanded,
}

#[doc = include_str!("python_links/backends.md")]
pub mod backends;
mod builder;
#[cfg(all(doctest, feature = "macros"))]
mod builder_api_refusals;
#[cfg(test)]
mod builder_corpus;
pub mod classical;
/// Kernel compilation, scheduling, and inspection.
pub mod compiler;
pub mod controller;
pub use controller::load_controller as controller;
mod diagnostics;
pub mod doctor;
#[doc = include_str!("python_links/electronics.md")]
pub mod electronics;
pub mod export;
pub mod exposure;
pub(crate) use cudaq_pulse_electronics::formatting;
#[doc = include_str!("python_links/gates.md")]
pub mod gates;
pub mod gpu;
#[cfg(all(test, feature = "macros"))]
mod kernel_macro_corpus;
#[cfg(test)]
#[path = "../tests/support/packed_opcodes.rs"]
mod packed_opcodes;
pub mod prelude;
/// Availability checks and metadata for the GPU runtime.
pub mod runtime {
    pub use crate::gpu::{
        self, GpuRuntime, GpuRuntimeError, GpuRuntimeLibrary, GpuRuntimeOptions, GpuRuntimeSymbol,
        require_gpu_runtime,
    };
}
pub mod simulation;
#[doc = include_str!("python_links/system.md")]
pub mod system;
pub use system::UpgradeNotice;
mod target;
pub mod units;
#[doc = include_str!("python_links/viz.md")]
pub mod viz;
#[doc = include_str!("python_links/wire.md")]
pub mod wire;

pub use builder::{
    AreaEnvelope, AreaLength, AreaSelection, AreaShape, BlockPolicy, BuildError, BuildResult,
    Chosen, ClassicalAnswer, ClassicalArgument, ClassicalBit, ClassicalCall, ClassicalFunction,
    ClassicalReply, ClassicalType, Comparison, Cond, Condition, CouplingLine, CouplingPlacement,
    CouplingPump, Definition, DefinitionLines, DriveLine, Duration, EnsembleReturn, ExitWhen,
    Expectation, Expr, Kernel, KernelReturn, KernelRunError, LatencyMode, Line, LoopExit,
    Measurement, MoveLine, NumericType, Param, ParameterInfo, Probe, Qudit, ReadoutLine,
    ReturnSources, ReturnedSimulation, ReturningKernel, ShapeTime, ShotRecord, SiteMove,
    SpecializationWarning, StandInCondition, StoredGate, Tone, UnitWarning, Waveform,
};
pub use compiler::{
    Argument, CacheInfo, CompileError, CompileMetrics, CompileOptions, CompileReport,
    CompileTimings, CompiledKernel, DEFAULT_PASSES, GenericSchedule, IdleAlign, IdleBoundary,
    IdleColour, IdleFill, IdleOutcome, IdleReplacement, IdleReplacementDisplay,
    IdleReplacementError, IdleWindow, IdleWindowStatus, IdleWindows, Pass, Schedule,
    ScheduleEvents, Scheduled, ScheduledLine, ScheduledLineComponent, ShotReset, ShotTiming,
    ShotTimingOptions, StaggeredIdleFill, StaggeredIdleReplacement, WaitRequirements, compile,
    compile_for_idle, load, load_with_classical,
};
pub use diagnostics::{DiagnosticProblem, FrontendDiagnostic, ProblemLocation};
pub use gates::{DragCalibration, DriveCalibration, Gate, GateCalibration, ReadoutCalibration};
pub use simulation::{
    Dephasing, ReadoutMode, SimOptions, SimulationIntegrator, SimulationResult, SweepResult,
    simulate, simulate_sweep,
};
pub use target::{
    LineGrid, LineRole, LineTones, MoveLineConfiguration, ScheduleSettings, Target, TargetError,
};
pub use units::{MS, NS, RoundDirection, S, Time, US, UnitError};

mod module;

pub use module::{
    Acquisition, ClassicalCallTiming, ClassicalIqCall, Detail, DetailCondition, DetailEvent,
    DetailExpression, DetailLine, DetailWait, IqInputSource, Pulse, PulseKind, ReadoutSignal,
    ToneChange,
};
pub use module::{
    AcquisitionRound, AcquisitionWindow, LoopTiming, ReservedAnswer, Segment, Timing, TimingBreak,
    TimingLine,
};
pub use module::{BackendTree, Site, SiteKind, SiteLine, SiteLineRole, SiteTree};
pub use module::{
    BuildInputs, Context, Event, EventDefinition, EventKind, EventLayout, EventTable, IrLevel,
    LoadOptions, LoadValue, LoadedArgument, LoadedArgumentKind, Module, NativeError,
    PackedParameter, ReadOptions, ReadoutResultWait, ResultWaitLine, ScheduleOptions,
};
pub use module::{ControllerLimitReport, ControllerLimits};

use std::{ffi::CStr, fmt, net::SocketAddr};

use cudaq_pulse_sys as sys;
#[doc = include_str!("python_links/ErrorCode.md")]
pub use sys::error_codes::ErrorCode;
use sys::packed_schema;

/// Major and minor version of the C ABI.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct AbiVersion {
    /// Major version, which must match the bindings.
    pub major: u32,
    /// Minor version, which identifies compatible additions after ABI 1.0.
    pub minor: u32,
}

impl AbiVersion {
    fn accepts(self, found: Self) -> bool {
        self.major == found.major
            && if self.major == 0 {
                self.minor == found.minor
            } else {
                self.minor <= found.minor
            }
    }
}

impl fmt::Display for AbiVersion {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}.{}", self.major, self.minor)
    }
}

/// C ABI version expected by these bindings.
pub const EXPECTED_ABI: AbiVersion = AbiVersion {
    major: sys::CQP_ABI_MAJOR,
    minor: sys::CQP_ABI_MINOR,
};

/// A warning from kernel recording, simulation, or quantum system loading.
///
/// Borrow different warning types as `&dyn PulseWarning` to format them
/// through a common interface. The operation that produced a warning also
/// exposes its concrete type and any associated fields.
#[doc = include_str!("python_links/PulseWarning.md")]
pub trait PulseWarning: fmt::Display + fmt::Debug {}

impl PulseWarning for UnitWarning {}
impl PulseWarning for SpecializationWarning {}
impl PulseWarning for simulation::CoarseStepWarning {}
impl PulseWarning for simulation::DressedLayoutWarning {}
impl PulseWarning for UpgradeNotice {}

/// Category of a Rust frontend diagnostic, independent of its message.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum ErrorKind {
    #[doc = include_str!("python_links/ErrorKind/InvalidValue.md")]
    InvalidValue,
    /// An argument has the wrong type.
    InvalidType,
    /// The requested item could not be found.
    #[doc = include_str!("python_links/ErrorKind/NotFound.md")]
    NotFound,
    /// An index is outside the supported range.
    #[doc = include_str!("python_links/ErrorKind/IndexOutOfRange.md")]
    IndexOutOfRange,
    #[doc = include_str!("python_links/ErrorKind/Compilation.md")]
    Compilation,
    /// A timing operation could not produce a valid schedule.
    #[doc = include_str!("python_links/ErrorKind/Timing.md")]
    Timing,
    /// A program exceeds a limit declared by the controller.
    #[doc = include_str!("python_links/ErrorKind/ControllerLimit.md")]
    ControllerLimit,
    /// The requested operation does not support this configuration.
    #[doc = include_str!("python_links/ErrorKind/Unsupported.md")]
    Unsupported,
    /// A scheduled operation or associated service failed during execution.
    #[doc = include_str!("python_links/ErrorKind/Execution.md")]
    Execution,
    /// An internal error or invalid native-library output.
    #[doc = include_str!("python_links/ErrorKind/Internal.md")]
    Internal,
    /// The native library has an incompatible ABI version.
    AbiMismatch,
    /// An input or output operation failed.
    Io,
    /// The native library returned an unrecognized status value.
    UnknownNativeStatus,
}

/// Errors returned by the Rust frontend.
#[derive(Debug, Eq, PartialEq)]
#[non_exhaustive]
#[doc = include_str!("python_links/Error.md")]
pub enum Error {
    /// Failure reported by the native C library.
    Native(NativeError),
    /// A frontend diagnostic supplied by a caller or callback.
    Diagnostic {
        /// Category exposed by [Error::kind].
        kind: ErrorKind,
        /// Summary of the failure.
        message: String,
        /// Structured details in reporting order.
        problems: Vec<system::Problem>,
    },
    /// A caller-supplied diagnostic with optional corrections and source coordinates.
    FrontendDiagnostic {
        /// Category exposed by [Error::kind].
        kind: ErrorKind,
        /// Summary and structured details.
        diagnostic: Box<FrontendDiagnostic>,
    },
    /// No item matched the requested name or key.
    NotFound(String),
    /// A requested index is outside the collection.
    IndexOutOfRange(String),
    /// A native diagnostic reported at a frontend compilation boundary.
    Compilation {
        /// Native error at the compilation boundary.
        error: NativeError,
        /// Stable compilation diagnostic code.
        code: ErrorCode,
    },
    /// An absolute path selected by `CUDM_RUNTIME_LIB` could not load because it was not a file.
    GpuRuntimeOverrideNotFile {
        /// Runtime path supplied through the environment.
        path: String,
        /// Native loader diagnostic.
        error: NativeError,
    },
    /// Limit violations reported while checking a scheduled program.
    ControllerLimit {
        /// Diagnostics for the controller limits that were exceeded.
        violations: Vec<String>,
    },
    /// Limit violations from checking a schedule across its control system.
    ControlSystemLimit {
        /// Ordered diagnostics for the limits that were exceeded.
        violations: Vec<String>,
    },
    /// Synchronized pulses can land outside their controllers' alignment tolerances.
    UnclockedAlignment {
        /// Raw diagnostic reported by the native program limit check.
        error: NativeError,
        /// Alignment violations in schedule order.
        violations: Vec<String>,
    },
    /// Other controller violations and a bounded report for a large minimum-pulse failure.
    SummarizedControllerLimit {
        /// Controller violations other than the summarized minimum-pulse failures.
        violations: Vec<String>,
        /// Counts and bounded diagnostics for minimum-pulse violations.
        minimum_pulses: controller::MinimumPulseReport,
    },
    /// Controller violations and a bounded report for a pulse-length failure.
    SummarizedPulseLengthLimits {
        /// Controller violations outside the pulse-length report.
        violations: Vec<String>,
        /// The exact counts and sampled pulse-length diagnostics.
        pulses: controller::PulseLengthReport,
    },
    /// The backend supplied invalid native instruction counts.
    InvalidBackendInstructionCounts(String),
    /// The backend supplied invalid readout result timing.
    InvalidBackendResultTiming(String),
    /// Readout result timing could not be applied during scheduling.
    BackendResultTiming {
        /// Diagnostic describing the backend failure or unresolved constraint.
        message: String,
        /// Stable compilation diagnostic code.
        code: ErrorCode,
    },
    /// The schedule or requested policy cannot describe a bounded shot.
    InvalidShotTiming(String),
    /// The schedule cannot be represented in a controller report.
    UnsupportedControllerReport(&'static str),
    /// An optional capability is unavailable in this frontend.
    UnsupportedFeature(&'static str),
    /// A string passed to the C API contains an interior NUL byte.
    InteriorNul {
        /// Name of the C API argument containing the NUL byte.
        argument: &'static str,
        /// Byte offset of the first interior NUL.
        position: usize,
    },
    /// The native library returned an output outside its ABI contract.
    InvalidNativeOutput {
        /// Operation that produced the invalid value.
        operation: &'static str,
        /// Reason the returned value is invalid.
        reason: &'static str,
    },
    /// An internal failure with diagnostics from the component that detected it.
    Internal {
        /// Summary of the failed invariant.
        message: String,
        /// Structured details, in reporting order.
        problems: Vec<system::Problem>,
        /// Rust source location of the failure, when the caller has one.
        location: Option<&'static std::panic::Location<'static>>,
    },
    /// A classical wire value does not match its schema.
    InvalidWireInput(&'static str),
    /// Invalid options for loading an MLIR entry.
    InvalidLoadInput(&'static str),
    /// A physical carrier was supplied more than once for an MLIR entry.
    DuplicateLoadCarrier,
    /// A named replacement is ambiguous, missing, or outside its valid range.
    InvalidRebindInput(String),
    /// A named replacement has the wrong type for the parameter.
    InvalidRebindType(String),
    /// A classical service could not execute a request.
    ClassicalExecution(String),
    /// A classical service returned a failure status for its request.
    ClassicalHostFailure {
        /// Compiled name of the classical function.
        function: String,
        /// Identifier of the request answered by the host.
        request_id: u32,
        /// Nonzero status reported by the host.
        status: i32,
    },
    /// A classical service answered a different request than the one sent.
    ClassicalResponseMismatch {
        /// Compiled name of the classical function.
        function: String,
        /// Identifier of the request sent.
        request_id: u32,
        /// Identifier the host placed in the answer.
        response_id: u32,
    },
    /// A decoder returned NOT_READY to a call that has no timeout.
    DecoderNotReadyWithoutTimeout {
        /// Compiled name of the decoder function.
        function: String,
        /// Identifier of the request answered by the host.
        request_id: u32,
    },
    /// The simulation window ended before a measurement the kernel returns.
    MissingReturnMeasurement(i64),
    /// The simulation window ended before an expectation the kernel returns.
    MissingReturnExpectation(i64),
    /// A classical UDP service did not answer before the channel timed out.
    #[doc = include_str!("python_links/Error/ClassicalCallTimeout.md")]
    ClassicalCallTimeout {
        /// Classical function that was called.
        function: String,
        /// Destination of the request.
        address: SocketAddr,
        /// Configured time budget for receiving an answer.
        timeout: std::time::Duration,
    },
    /// A decoder has no answer ready for the current request.
    #[doc = include_str!("python_links/Error/ClassicalNotReady.md")]
    ClassicalNotReady,
    /// A simulation option is inconsistent with the scheduled program.
    InvalidSimulationInput(String),
    /// The CPU integrator produced a nonfinite density matrix.
    SimulationDiverged {
        /// Simulation diagnostic with guidance on a smaller timestep.
        message: String,
        /// Error from the native integrator.
        error: NativeError,
    },
    /// A gate analysis requires a single, known output tone for every drive line.
    UnsupportedGateMetrics(String),
    /// Postselection rejected all branches with positive probability.
    EmptyPostselection(usize),
    /// A simulated crosstalk source has no usable dispersive resonator.
    UnsupportedReadoutCrosstalk {
        /// Index of the crosstalk entry in the model.
        entry: usize,
        /// Physical ID of the qudit whose resonator is the crosstalk source.
        resonator_of: i64,
        /// Physical ID of the qudit affected by the shift.
        qudit: i64,
        /// Reason the source resonator cannot be simulated.
        reason: &'static str,
    },
    /// The target model requires CPU simulation.
    CpuOnlySimulationModel(&'static str),
    /// The target or program cannot be represented in controller format /2.
    InvalidExport(&'static str),
    /// The linked library and the checked-in bindings disagree on the ABI version.
    AbiMismatch {
        /// Version required by this crate's bindings.
        expected: AbiVersion,
        /// Version reported by the linked library.
        found: AbiVersion,
    },
    /// The library returned a missing or invalid build stamp.
    InvalidBuildStamp,
}

/// One declared duration that the program cannot satisfy.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub struct TimingProblem<'a> {
    /// The timing limit and the reason the schedule exceeds it.
    pub message: &'a str,
    /// A suggested change that can let the schedule fit.
    pub fix: &'a str,
}

impl fmt::Display for TimingProblem<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}; {}", self.message, self.fix)
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Diagnostic {
                message, problems, ..
            } => {
                f.write_str(message)?;
                system::write_problem_lines(f, problems.len(), problems.iter())
            }
            Self::FrontendDiagnostic { diagnostic, .. } => diagnostic.fmt(f),
            Self::Compilation {
                error,
                code: ErrorCode::Timing,
            } => {
                if let Some((kernel, problem)) = error.declared_duration_diagnostic() {
                    write!(
                        f,
                        "kernel '{kernel}' cannot meet a timing it declares:\n  {problem}"
                    )
                } else if let Some(problem) = error.classical_timing_diagnostic() {
                    problem.fmt(f)
                } else {
                    error.fmt(f)
                }
            }
            Self::Compilation {
                error,
                code: ErrorCode::WrongArgument,
            } => match error.message.as_deref() {
                Some(message) if message.starts_with("load: ") => f.write_str(message),
                _ => error.fmt(f),
            },
            Self::Compilation {
                error,
                code: ErrorCode::ControllerLimit,
            } => match &error.message {
                Some(violation) => controller::write_limit_error(f, true, [violation], 1),
                None => error.fmt(f),
            },
            Self::Native(error) | Self::Compilation { error, .. } => error.fmt(f),
            Self::GpuRuntimeOverrideNotFile { path, .. } => write!(
                f,
                "CUDM_RUNTIME_LIB is set to {}, which is not a file.",
                formatting::PythonString(path)
            ),
            Self::NotFound(message) | Self::IndexOutOfRange(message) => f.write_str(message),
            Self::ControllerLimit { violations } => {
                controller::write_limit_error(f, false, violations, violations.len() as u64)
            }
            Self::ControlSystemLimit { violations }
            | Self::UnclockedAlignment { violations, .. } => {
                controller::write_limit_error(f, true, violations, violations.len() as u64)
            }
            Self::SummarizedControllerLimit {
                violations,
                minimum_pulses,
            } => controller::write_limit_error(
                f,
                minimum_pulses
                    .exceeded
                    .iter()
                    .any(|violation| violation.controller.is_some()),
                violations.iter().chain(&minimum_pulses.diagnostics),
                (violations.len() as u64).saturating_add(minimum_pulses.violation_count),
            ),
            Self::SummarizedPulseLengthLimits { violations, pulses } => {
                controller::write_limit_error(
                    f,
                    pulses.exceeded.iter().any(|row| row.controller.is_some()),
                    violations.iter().chain(&pulses.diagnostics),
                    (violations.len() as u64).saturating_add(pulses.violation_count),
                )
            }
            Self::InvalidBackendInstructionCounts(reason)
            | Self::InvalidBackendResultTiming(reason) => f.write_str(reason),
            Self::BackendResultTiming { message, .. } => f.write_str(message),
            Self::InvalidShotTiming(reason) => write!(f, "shot timing: {reason}"),
            Self::UnsupportedControllerReport(reason) | Self::UnsupportedFeature(reason) => {
                f.write_str(reason)
            }
            Self::InteriorNul { argument, position } => {
                write!(f, "{argument} contains a NUL byte at offset {position}")
            }
            Self::InvalidNativeOutput { operation, reason } => write!(f, "{operation}: {reason}"),
            Self::Internal {
                message, problems, ..
            } => {
                write!(
                    f,
                    "{message}; this is a bug in cudaq-pulse {}; please report it at \
                     https://github.com/NVIDIA/cudaq-pulse/issues with the kernel that raised it",
                    env!("CARGO_PKG_VERSION"),
                )?;
                system::write_problem_lines(f, problems.len(), problems.iter())
            }
            Self::InvalidWireInput(reason) => write!(f, "classical wire input: {reason}"),
            Self::InvalidLoadInput(reason) => write!(f, "load: {reason}"),
            Self::DuplicateLoadCarrier => f.write_str("load(qudits=) names a qudit twice"),
            Self::InvalidRebindInput(reason) | Self::InvalidRebindType(reason) => {
                write!(f, "rebind: {reason}")
            }
            Self::ClassicalExecution(reason) => write!(f, "classical execution: {reason}"),
            Self::ClassicalHostFailure {
                function,
                request_id,
                status,
            } => write!(
                f,
                "classical function {} failed on its host: request {request_id} was answered \
                 with status {status} (0 means success); see the handler's log",
                formatting::PythonString(function),
            ),
            Self::ClassicalResponseMismatch {
                function,
                request_id,
                response_id,
            } => write!(
                f,
                "classical function {} sent request {request_id} and got the answer to request \
                 {response_id}: a late or repeated answer to an earlier request, or one meant for \
                 another client; a channel must return the answer to the request it was given",
                formatting::PythonString(function),
            ),
            Self::DecoderNotReadyWithoutTimeout {
                function,
                request_id,
            } => write!(
                f,
                "decoder call {} was answered NOT_READY (status {status}) to request {request_id}, \
                 and the call has no timeout to fall back on; take it with .result(timeout=...) and \
                 branch on the flag",
                formatting::PythonString(function),
                status = classical::emulation::NOT_READY,
            ),
            Self::MissingReturnMeasurement(number) => write!(
                f,
                "result.returned reads measurement {number} of the kernel (its readouts counted from 0 in program order), which this simulation's window ends before: no shot read it; lengthen window_ns, or leave it out to simulate to the end of the program"
            ),
            Self::MissingReturnExpectation(number) => write!(
                f,
                "result.returned reads expectation {number} of the kernel, which this simulation's window ends before; lengthen window_ns, or leave it out to simulate to the end of the program"
            ),
            Self::ClassicalCallTimeout {
                function,
                address,
                timeout,
            } => write!(
                f,
                "classical function {} got no answer from {address} within {} s; check that \
                 serve_udp is running there, or raise UdpChannel(timeout_s=...)",
                formatting::PythonString(function),
                formatting::PythonFloat(timeout.as_secs_f64())
            ),
            Self::ClassicalNotReady => f.write_str("classical decoder has no answer ready"),
            Self::InvalidSimulationInput(reason) => write!(f, "simulation: {reason}"),
            Self::SimulationDiverged { message, .. } => f.write_str(message),
            Self::UnsupportedGateMetrics(reason) => f.write_str(reason),
            Self::EmptyPostselection(branches) => write!(
                f,
                "the test keeps none of the {branches} branches, or only branches of probability 0; nothing is left to post-select"
            ),
            Self::UnsupportedReadoutCrosstalk {
                entry,
                resonator_of,
                qudit,
                reason,
            } => write!(
                f,
                "readout_crosstalk[{entry}] shifts qudit {qudit} by the photons in qudit \
                 {resonator_of}'s resonator, which simulating needs as a DispersiveReadout with its \
                 dispersive_shift_hz and linewidth_hz; qudit {resonator_of} {reason}"
            ),
            Self::CpuOnlySimulationModel(model) => {
                write!(f, "{model} simulates on the CPU only; pass backend='cpu'")
            }
            Self::InvalidExport(reason) => write!(f, "controller format /2: {reason}"),
            Self::AbiMismatch { expected, found } => {
                write!(f, "CUDA-Q Pulse requires C ABI {expected}, found {found}")
            }
            Self::InvalidBuildStamp => f.write_str("invalid CUDA-Q Pulse build stamp"),
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Native(error)
            | Self::Compilation { error, .. }
            | Self::SimulationDiverged { error, .. }
            | Self::UnclockedAlignment { error, .. }
            | Self::GpuRuntimeOverrideNotFile { error, .. } => Some(error),
            _ => None,
        }
    }
}

impl Error {
    /// Create a caller-supplied diagnostic of the given category.
    pub fn from_diagnostic(kind: ErrorKind, diagnostic: FrontendDiagnostic) -> Self {
        Self::FrontendDiagnostic {
            kind,
            diagnostic: Box::new(diagnostic),
        }
    }

    /// Caller-supplied diagnostic metadata, when available.
    pub fn diagnostic(&self) -> Option<&FrontendDiagnostic> {
        match self {
            Self::FrontendDiagnostic { diagnostic, .. } => Some(diagnostic),
            _ => None,
        }
    }

    /// The first attached problem with source coordinates.
    #[doc = include_str!("python_links/Error/located_problem.md")]
    pub fn located_problem(&self) -> Option<&DiagnosticProblem> {
        self.diagnostic()
            .and_then(FrontendDiagnostic::located_problem)
    }

    /// Controller limit violations grouped by location, limit, and schedule line.
    ///
    /// Counts from summarized pulse-length checks include every loop execution.
    /// Diagnostics without a recognized limit contribute count-only entries.
    pub fn controller_limits_exceeded(&self) -> Vec<compiler::ScheduleLimitViolation> {
        compiler::controller_limit_entries(self)
    }

    /// Source location attached to a runtime error, when available.
    ///
    /// Authored kernel locations from recording and compilation are exposed
    /// through [BuildError::location] and [CompileError::location].
    #[doc = include_str!("python_links/Error/location.md")]
    pub const fn location(&self) -> Option<&'static std::panic::Location<'static>> {
        match self {
            Self::Internal { location, .. } => *location,
            _ => None,
        }
    }

    /// Structured problems attached to the diagnostic. A single-message
    /// failure has no separate problems unless a check reported details.
    #[doc = include_str!("python_links/Error/problems.md")]
    pub fn problems(&self) -> impl Iterator<Item = system::Problem> + '_ {
        let attached = match self {
            Self::Internal { problems, .. } | Self::Diagnostic { problems, .. } => {
                problems.as_slice()
            }
            _ => &[],
        };
        attached
            .iter()
            .chain(
                self.diagnostic()
                    .into_iter()
                    .flat_map(|diagnostic| diagnostic.problems.iter().map(|entry| &entry.problem)),
            )
            .cloned()
            .chain(self.timing_problems().map(|problem| system::Problem {
                path: String::new(),
                kind: system::ProblemKind::Invalid,
                message: problem.message.into(),
                value: None,
                fix: Some(problem.fix.into()),
            }))
    }

    /// Structured problems for declared kernel duration failures.
    #[doc = include_str!("python_links/Error/timing_problems.md")]
    pub fn timing_problems(&self) -> impl Iterator<Item = TimingProblem<'_>> {
        match self {
            Self::Compilation {
                error,
                code: ErrorCode::Timing,
            } => error
                .declared_duration_diagnostic()
                .map(|(_, problem)| problem)
                .or_else(|| error.classical_timing_diagnostic()),
            _ => None,
        }
        .into_iter()
    }

    /// Return the frontend diagnostic category.
    pub const fn kind(&self) -> ErrorKind {
        match self {
            Self::Diagnostic { kind, .. } | Self::FrontendDiagnostic { kind, .. } => *kind,
            Self::Native(error) | Self::GpuRuntimeOverrideNotFile { error, .. } => error.kind(),
            Self::NotFound(_) => ErrorKind::NotFound,
            Self::InvalidRebindType(_) => ErrorKind::InvalidType,
            Self::IndexOutOfRange(_) => ErrorKind::IndexOutOfRange,
            Self::Compilation {
                code: ErrorCode::Timing,
                ..
            } => ErrorKind::Timing,
            Self::Compilation {
                code: ErrorCode::ControllerLimit,
                ..
            } => ErrorKind::ControllerLimit,
            Self::Compilation { .. } | Self::BackendResultTiming { .. } => ErrorKind::Compilation,
            Self::ControllerLimit { .. }
            | Self::ControlSystemLimit { .. }
            | Self::UnclockedAlignment { .. }
            | Self::SummarizedControllerLimit { .. }
            | Self::SummarizedPulseLengthLimits { .. } => ErrorKind::ControllerLimit,
            Self::ClassicalExecution(_)
            | Self::ClassicalHostFailure { .. }
            | Self::ClassicalResponseMismatch { .. }
            | Self::DecoderNotReadyWithoutTimeout { .. }
            | Self::MissingReturnMeasurement(_)
            | Self::MissingReturnExpectation(_)
            | Self::ClassicalCallTimeout { .. }
            | Self::SimulationDiverged { .. }
            | Self::ClassicalNotReady => ErrorKind::Execution,
            Self::InvalidShotTiming(_) => ErrorKind::Timing,
            Self::CpuOnlySimulationModel(_)
            | Self::UnsupportedGateMetrics(_)
            | Self::UnsupportedReadoutCrosstalk { .. }
            | Self::UnsupportedControllerReport(_)
            | Self::UnsupportedFeature(_) => ErrorKind::Unsupported,
            Self::InteriorNul { .. }
            | Self::InvalidBackendInstructionCounts(_)
            | Self::InvalidBackendResultTiming(_)
            | Self::InvalidWireInput(_)
            | Self::InvalidLoadInput(_)
            | Self::DuplicateLoadCarrier
            | Self::InvalidRebindInput(_)
            | Self::InvalidSimulationInput(_)
            | Self::EmptyPostselection(_)
            | Self::InvalidExport(_) => ErrorKind::InvalidValue,
            Self::InvalidNativeOutput { .. } | Self::InvalidBuildStamp | Self::Internal { .. } => {
                ErrorKind::Internal
            }
            Self::AbiMismatch { .. } => ErrorKind::AbiMismatch,
        }
    }

    /// Return a stable diagnostic code when the frontend or library assigns one.
    #[doc = include_str!("python_links/Error/error_code.md")]
    pub fn error_code(&self) -> Option<ErrorCode> {
        match self {
            Self::FrontendDiagnostic { kind, diagnostic } => diagnostic.error_code(*kind),
            Self::Native(error) | Self::GpuRuntimeOverrideNotFile { error, .. } => {
                error.error_code()
            }
            Self::Compilation { code, .. } | Self::BackendResultTiming { code, .. } => Some(*code),
            Self::ControllerLimit { .. }
            | Self::ControlSystemLimit { .. }
            | Self::UnclockedAlignment { .. }
            | Self::SummarizedControllerLimit { .. }
            | Self::SummarizedPulseLengthLimits { .. } => Some(ErrorCode::ControllerLimit),
            _ => None,
        }
        .filter(|code| *code != ErrorCode::None)
    }
}

/// Returns the C ABI version reported by the linked library.
pub fn abi_version() -> AbiVersion {
    // SAFETY: This version query takes no inputs and is stable across ABI versions.
    let encoded = unsafe { sys::cqp_abi_version() };
    AbiVersion {
        major: encoded >> 16,
        minor: encoded & 0xffff,
    }
}

/// Verifies that the linked library satisfies this crate's ABI requirements.
pub fn check_abi() -> Result<(), Error> {
    let found = abi_version();
    if EXPECTED_ABI.accepts(found) {
        Ok(())
    } else {
        Err(Error::AbiMismatch {
            expected: EXPECTED_ABI,
            found,
        })
    }
}

/// Returns the native compiler's build stamp after verifying the ABI.
pub fn build_stamp() -> Result<&'static str, Error> {
    check_abi()?;
    // SAFETY: The ABI has been verified and this function takes no inputs.
    let ptr = unsafe { sys::cqp_build_stamp() };
    if ptr.is_null() {
        return Err(Error::InvalidBuildStamp);
    }
    // SAFETY: The C API returns a static NUL-terminated string.
    unsafe { CStr::from_ptr(ptr) }
        .to_str()
        .map_err(|_| Error::InvalidBuildStamp)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn linked_library_reports_its_version_and_stamp() {
        assert!(EXPECTED_ABI.accepts(abi_version()));
        check_abi().unwrap();
        assert!(!build_stamp().unwrap().is_empty());
    }

    #[test]
    fn preview_requires_an_exact_abi_and_stable_releases_allow_later_minors() {
        let preview = AbiVersion { major: 0, minor: 6 };
        assert!(preview.accepts(preview));
        assert!(!preview.accepts(AbiVersion { major: 0, minor: 7 }));
        assert!(!preview.accepts(AbiVersion { major: 0, minor: 5 }));

        let stable = AbiVersion { major: 1, minor: 1 };
        assert!(stable.accepts(stable));
        assert!(stable.accepts(AbiVersion { major: 1, minor: 2 }));
        assert!(!stable.accepts(AbiVersion { major: 1, minor: 0 }));
        assert!(!stable.accepts(AbiVersion { major: 2, minor: 1 }));
    }
}
