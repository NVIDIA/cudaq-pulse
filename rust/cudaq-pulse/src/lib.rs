// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Rust frontend for CUDA-Q Pulse.
#![doc = include_str!("python_links.rs")]

#[cfg(feature = "macros")]
extern crate self as cudaq_pulse;

/// Record the `cudaq-pulse-doctor` probe when the macros feature is disabled.
#[cfg(not(feature = "macros"))]
#[doc(hidden)]
pub fn __doctor_probe(target: &Target) -> BuildResult<Kernel<'_>> {
    Kernel::new("doctor_probe", target, |recorder| {
        let qudit = recorder.qudit(0)?;
        let mut control = recorder.drive_line(&qudit)?;
        let pulse = recorder.square(4, 0.1)?;
        recorder.drive(&mut control, pulse)
    })
}

/// Expansion support for the kernel attribute.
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

/// Check a host condition while recording a kernel.
///
/// Use `?` to return the assertion diagnostic. Format arguments are evaluated
/// only when the condition is false. The diagnostic carries the invocation's
/// file and line.
#[macro_export]
macro_rules! ensure {
    ($builder:expr, $condition:expr $(,)?) => {
        ($builder).check($condition, "")
    };
    ($builder:expr, $condition:expr, $($message:tt)+) => {{
        let condition = $condition;
        if condition {
            ($builder).check(true, "")
        } else {
            ($builder).check(false, ::std::format!($($message)+))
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
#[doc = include_str!("python_links/electronics.md")]
pub mod electronics;
pub mod export;
pub mod exposure;
mod formatting;
#[doc = include_str!("python_links/gates.md")]
pub mod gates;
pub mod gpu;
#[cfg(all(test, feature = "macros"))]
mod kernel_macro_corpus;
#[cfg(test)]
#[path = "../tests/support/packed_opcodes.rs"]
mod packed_opcodes;
pub mod simulation;
pub mod system;
mod target;
pub mod units;
pub mod viz;
pub mod wire;

pub use builder::{
    AreaEnvelope, AreaLength, AreaShape, BlockPolicy, BuildError, BuildResult, Chosen,
    ClassicalAnswer, ClassicalArgument, ClassicalBit, ClassicalCall, ClassicalFunction,
    ClassicalReply, ClassicalType, Comparison, Cond, Condition, CouplingLine, CouplingPlacement,
    CouplingPump, Definition, DefinitionLines, DriveLine, Duration, ExitWhen, Expr, Kernel,
    KernelReturn, KernelRunError, LatencyMode, Line, LoopExit, Measurement, MoveLine, NumericType,
    Param, ParameterInfo, Probe, Qudit, ReadoutLine, ReturnSources, ReturnedSimulation,
    ReturningKernel, ShapeTime, ShotRecord, SiteMove, SpecializationWarning, StandInCondition,
    Tone, UnitWarning, Waveform,
};
pub use compiler::{
    Argument, CacheInfo, CompileError, CompileMetrics, CompileOptions, CompiledKernel,
    DEFAULT_PASSES, IdleAlign, IdleColour, IdleFill, IdleOutcome, IdleReplacement,
    IdleReplacementError, IdleWindow, IdleWindowStatus, Pass, Schedule, Scheduled, ShotReset,
    ShotTiming, ShotTimingOptions, StaggeredIdleFill, StaggeredIdleReplacement, compile, load,
    load_with_classical,
};
pub use gates::{DragCalibration, DriveCalibration, Gate, GateCalibration, ReadoutCalibration};
pub use simulation::{SimOptions, SimulationResult, SweepResult, simulate, simulate_sweep};
pub use target::{LineGrid, LineRole, LineTones, ScheduleSettings, Target, TargetError};
pub use units::{MS, NS, RoundDirection, S, Time, US, UnitError};

mod module;

pub use module::{
    Acquisition, ClassicalCallTiming, ClassicalIqCall, Detail, DetailLine, IqInputSource, Pulse,
    PulseKind, ReadoutSignal,
};
pub use module::{
    AcquisitionRound, AcquisitionWindow, LoopTiming, ReservedAnswer, Segment, Timing, TimingBreak,
    TimingLine,
};
pub use module::{BackendTree, Site, SiteKind, SiteLine, SiteLineRole, SiteTree};
pub use module::{
    BuildInputs, Context, Event, EventDefinition, EventKind, EventLayout, EventTable, IrLevel,
    LoadOptions, LoadValue, LoadedArgument, LoadedArgumentKind, Module, NativeError,
    PackedParameter, ReadOptions, ScheduleOptions,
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
    /// Limit violations reported while checking a scheduled program.
    ControllerLimit {
        /// Diagnostics for the controller limits that were exceeded.
        violations: Vec<String>,
    },
    /// Other controller violations and a bounded report for a large minimum-pulse failure.
    SummarizedControllerLimit {
        /// Controller violations other than the summarized minimum-pulse failures.
        violations: Vec<String>,
        /// Counts and bounded diagnostics for minimum-pulse violations.
        minimum_pulses: controller::MinimumPulseReport,
    },
    /// The schedule or requested policy cannot describe a bounded shot.
    InvalidShotTiming(String),
    /// The schedule cannot be represented in a controller report.
    UnsupportedControllerReport(&'static str),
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
    /// A classical wire value does not match its schema.
    InvalidWireInput(&'static str),
    /// Invalid options for loading an MLIR entry.
    InvalidLoadInput(&'static str),
    /// A classical service could not execute a request.
    ClassicalExecution(String),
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

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Compilation {
                error,
                code: ErrorCode::Timing,
            } => {
                if let Some((kernel, diagnostic)) = error.declared_duration_diagnostic() {
                    write!(
                        f,
                        "kernel '{kernel}' cannot meet a timing it declares:\n  {diagnostic}"
                    )
                } else {
                    error.fmt(f)
                }
            }
            Self::Native(error) | Self::Compilation { error, .. } => error.fmt(f),
            Self::NotFound(message) | Self::IndexOutOfRange(message) => f.write_str(message),
            Self::ControllerLimit { violations } => f.write_str(&violations.join("\n")),
            Self::SummarizedControllerLimit {
                violations,
                minimum_pulses,
            } => {
                for message in violations.iter().chain(&minimum_pulses.diagnostics) {
                    writeln!(f, "{message}")?;
                }
                write!(
                    f,
                    "{} minimum-pulse violations",
                    minimum_pulses.violation_count
                )
            }
            Self::InvalidShotTiming(reason) => write!(f, "shot timing: {reason}"),
            Self::UnsupportedControllerReport(reason) => f.write_str(reason),
            Self::InteriorNul { argument, position } => {
                write!(f, "{argument} contains a NUL byte at offset {position}")
            }
            Self::InvalidNativeOutput { operation, reason } => write!(f, "{operation}: {reason}"),
            Self::InvalidWireInput(reason) => write!(f, "classical wire input: {reason}"),
            Self::InvalidLoadInput(reason) => write!(f, "load: {reason}"),
            Self::ClassicalExecution(reason) => write!(f, "classical execution: {reason}"),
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
            Self::CpuOnlySimulationModel(model) => write!(f, "{model} simulates on the CPU only"),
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
            Self::Native(error) | Self::Compilation { error, .. } => Some(error),
            _ => None,
        }
    }
}

impl Error {
    /// Return the frontend diagnostic category.
    pub const fn kind(&self) -> ErrorKind {
        match self {
            Self::Native(error) => error.kind(),
            Self::NotFound(_) => ErrorKind::NotFound,
            Self::IndexOutOfRange(_) => ErrorKind::IndexOutOfRange,
            Self::Compilation {
                code: ErrorCode::Timing,
                ..
            } => ErrorKind::Timing,
            Self::Compilation { .. } => ErrorKind::Compilation,
            Self::ControllerLimit { .. } | Self::SummarizedControllerLimit { .. } => {
                ErrorKind::ControllerLimit
            }
            Self::ClassicalExecution(_)
            | Self::ClassicalCallTimeout { .. }
            | Self::ClassicalNotReady => ErrorKind::Execution,
            Self::InvalidShotTiming(_) => ErrorKind::Timing,
            Self::CpuOnlySimulationModel(_)
            | Self::UnsupportedReadoutCrosstalk { .. }
            | Self::UnsupportedControllerReport(_) => ErrorKind::Unsupported,
            Self::InteriorNul { .. }
            | Self::InvalidWireInput(_)
            | Self::InvalidLoadInput(_)
            | Self::InvalidSimulationInput(_)
            | Self::InvalidExport(_) => ErrorKind::InvalidValue,
            Self::InvalidNativeOutput { .. } | Self::InvalidBuildStamp => ErrorKind::Internal,
            Self::AbiMismatch { .. } => ErrorKind::AbiMismatch,
        }
    }

    /// Return a stable diagnostic code when the frontend or library assigns one.
    #[doc = include_str!("python_links/Error/error_code.md")]
    pub fn error_code(&self) -> Option<ErrorCode> {
        match self {
            Self::Native(error) => error.error_code(),
            Self::Compilation { code, .. } => Some(*code),
            Self::ControllerLimit { .. } | Self::SummarizedControllerLimit { .. } => {
                Some(ErrorCode::ControllerLimit)
            }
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
