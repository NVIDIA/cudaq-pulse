// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Rust frontend for CUDA-Q Pulse.
#![doc = include_str!("python_links.rs")]

#[cfg(feature = "macros")]
extern crate self as cudaq_pulse;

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
/// are reserved inside this form. A qualified call remains an ordinary
/// Rust call.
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
/// A function whose first argument is a mutable [KernelBuilder] keeps
/// the explicit builder form. Use `#[kernel(implicit)]` when the first
/// argument of a bare-operation kernel is a mutable host reference.
///
/// A statement branch records the reachable arms for a measured condition.
/// An expression such
/// as `let amplitude = if measured { 0.5 } else { 0.0 };` creates a
/// [Chosen] value. A `bool` condition uses the selected host branch.
///
/// ```compile_fail
/// use cudaq_pulse::{BuildResult, KernelBuilder, kernel};
///
/// #[kernel]
/// fn rejected(builder: &mut KernelBuilder<'_>) -> BuildResult<()> {
///     while builder.qudit_count() == 0 {}
///     Ok(())
/// }
/// ```
///
/// ```compile_fail
/// use cudaq_pulse::{BuildResult, KernelBuilder, kernel};
///
/// #[kernel]
/// fn rejected(builder: &mut KernelBuilder<'_>) -> BuildResult<()> {
///     loop {
///         let _ = builder.clock_ghz();
///         break;
///     }
///     Ok(())
/// }
/// ```
///
/// ```compile_fail
/// use cudaq_pulse::{BuildResult, KernelBuilder, kernel};
///
/// #[kernel]
/// async fn rejected(builder: &mut KernelBuilder<'_>) -> BuildResult<()> {
///     let _ = builder.clock_ghz();
///     Ok(())
/// }
/// ```
///
/// ```compile_fail
/// use cudaq_pulse::{BuildResult, KernelBuilder, kernel};
///
/// #[kernel]
/// fn rejected(builder: &mut KernelBuilder<'_>) -> BuildResult<()> {
///     let _deferred_clock = async { builder.clock_ghz() };
///     Ok(())
/// }
/// ```
///
/// ```compile_fail
/// use cudaq_pulse::{BuildResult, KernelBuilder, Measurement, kernel};
///
/// #[kernel]
/// fn rejected(builder: &mut KernelBuilder<'_>, measured: Measurement) -> BuildResult<()> {
///     if measured {
///         return Ok(());
///     }
///     Ok(())
/// }
/// ```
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
/// Pass the result to [`KernelBuilder::sync`], for example
/// `builder.sync(&mut lines![[&mut d0, &mut d1], (&mut readout,)])?`.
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

pub mod backends;
pub mod builder;
pub mod classical;
pub mod compiler;
pub mod controller;
pub mod electronics;
pub mod export;
pub mod exposure;
#[doc = include_str!("python_links/gates.md")]
pub mod gates;
pub mod gpu;
pub mod simulation;
pub mod system;
mod target;
pub mod units;
pub mod viz;
pub mod wire;

pub use builder::*;
pub use compiler::{
    Argument, CacheInfo, CompileError, CompileMetrics, CompileOptions, CompiledKernel,
    DEFAULT_PASSES, IdleAlign, IdleColour, IdleFill, IdleOutcome, IdleReplacement,
    IdleReplacementError, IdleWindow, IdleWindowStatus, Pass, Schedule, Scheduled,
    StaggeredIdleFill, StaggeredIdleReplacement, compile, load,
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
pub use module::{BackendTree, Site, SiteKind, SiteLine, SiteLineRole, SiteTree};
pub use module::{
    BuildInputs, Context, Event, EventDefinition, EventKind, EventLayout, EventTable, IrLevel,
    LoadOptions, LoadValue, LoadedArgument, LoadedArgumentKind, Module, NativeError,
    PackedParameter, ReadOptions, ScheduleOptions,
};
pub use module::{ControllerLimitReport, ControllerLimits};
pub use module::{LoopTiming, ReservedAnswer, Segment, Timing, TimingBreak, TimingLine};

use std::{ffi::CStr, fmt};

use cudaq_pulse_sys as sys;
#[doc = include_str!("python_links/ErrorCode.md")]
pub use sys::error_codes::ErrorCode;
use sys::packed_schema;

/// Major and minor version of the C ABI.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct AbiVersion {
    pub major: u32,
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
    InvalidType,
    NotFound,
    IndexOutOfRange,
    #[doc = include_str!("python_links/ErrorKind/Compilation.md")]
    Compilation,
    Timing,
    ControllerLimit,
    Unsupported,
    Execution,
    Internal,
    AbiMismatch,
    Io,
    UnknownNativeStatus,
}

/// Errors returned by the Rust frontend.
#[derive(Debug, Eq, PartialEq)]
#[non_exhaustive]
#[doc = include_str!("python_links/Error.md")]
pub enum Error {
    /// Failure reported by the native C library.
    Native(NativeError),
    /// A native diagnostic reported at a frontend compilation boundary.
    Compilation { error: NativeError, code: ErrorCode },
    /// Limit violations reported while checking a scheduled program.
    ControllerLimit { violations: Vec<String> },
    /// Other controller violations and a bounded report for a large minimum-pulse failure.
    SummarizedControllerLimit {
        violations: Vec<String>,
        minimum_pulses: controller::MinimumPulseReport,
    },
    /// The schedule cannot be represented in a controller report.
    UnsupportedControllerReport(&'static str),
    /// A string passed to the C API contains an interior NUL byte.
    InteriorNul {
        argument: &'static str,
        position: usize,
    },
    /// The native library returned an output outside its ABI contract.
    InvalidNativeOutput {
        operation: &'static str,
        reason: &'static str,
    },
    /// A classical wire value does not match its schema.
    InvalidWireInput(&'static str),
    /// Invalid options for loading an MLIR entry.
    InvalidLoadInput(&'static str),
    /// A classical service could not execute a request.
    ClassicalExecution(String),
    /// A decoder has no answer ready for the current request.
    ClassicalNotReady,
    /// A simulation option is inconsistent with the scheduled program.
    InvalidSimulationInput(String),
    /// A simulated crosstalk source has no usable dispersive resonator.
    UnsupportedReadoutCrosstalk {
        entry: usize,
        resonator_of: i64,
        qudit: i64,
        reason: &'static str,
    },
    /// The target model requires CPU simulation.
    CpuOnlySimulationModel(&'static str),
    /// The target or program cannot be represented in controller format /2.
    InvalidExport(&'static str),
    /// The linked library and the checked-in bindings disagree on the ABI version.
    AbiMismatch {
        expected: AbiVersion,
        found: AbiVersion,
    },
    /// The library returned a missing or invalid build stamp.
    InvalidBuildStamp,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Native(error) | Self::Compilation { error, .. } => error.fmt(f),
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
            Self::UnsupportedControllerReport(reason) => f.write_str(reason),
            Self::InteriorNul { argument, position } => {
                write!(f, "{argument} contains a NUL byte at offset {position}")
            }
            Self::InvalidNativeOutput { operation, reason } => write!(f, "{operation}: {reason}"),
            Self::InvalidWireInput(reason) => write!(f, "classical wire input: {reason}"),
            Self::InvalidLoadInput(reason) => write!(f, "load: {reason}"),
            Self::ClassicalExecution(reason) => write!(f, "classical execution: {reason}"),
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
            Self::Compilation { .. } => ErrorKind::Compilation,
            Self::ControllerLimit { .. } | Self::SummarizedControllerLimit { .. } => {
                ErrorKind::ControllerLimit
            }
            Self::ClassicalExecution(_) | Self::ClassicalNotReady => ErrorKind::Execution,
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
    pub fn error_code(&self) -> Option<ErrorCode> {
        match self {
            Self::Native(error) => error.error_code(),
            Self::Compilation { code, .. } => Some(*code),
            Self::ControllerLimit { .. } | Self::SummarizedControllerLimit { .. } => {
                Some(ErrorCode::LimitExceeded)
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
