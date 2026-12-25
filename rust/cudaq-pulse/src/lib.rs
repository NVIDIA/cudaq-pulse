// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Rust frontend for CUDA-Q Pulse.
#![doc = include_str!("python_links.rs")]

pub mod builder;
pub mod compiler;
pub mod export;
#[doc = include_str!("python_links/gates.md")]
pub mod gates;
pub mod gpu;
pub mod simulation;
pub mod system;
mod target;
pub mod units;
pub mod wire;

pub use builder::*;
pub use compiler::{
    Argument, CacheInfo, CompileError, CompileMetrics, CompileOptions, CompiledKernel,
    DEFAULT_PASSES, Pass, Schedule, Scheduled, compile, load,
};
pub use gates::{DragCalibration, DriveCalibration, Gate, GateCalibration, ReadoutCalibration};
pub use simulation::{SimOptions, SimulationResult, SweepResult, simulate, simulate_sweep};
pub use target::{LineGrid, LineRole, LineTones, ScheduleSettings, Target, TargetError};
pub use units::{MS, NS, RoundDirection, S, Time, US, UnitError};

mod module;

pub use module::{Acquisition, Detail, DetailLine, Pulse, PulseKind};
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

/// Errors returned by the Rust frontend.
#[derive(Debug, Eq, PartialEq)]
#[non_exhaustive]
#[doc = include_str!("python_links/Error.md")]
pub enum Error {
    /// Failure reported by the native C library.
    Native(NativeError),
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
    /// A simulation option is inconsistent with the scheduled program.
    InvalidSimulationInput(String),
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
            Self::Native(error) => error.fmt(f),
            Self::InteriorNul { argument, position } => {
                write!(f, "{argument} contains a NUL byte at offset {position}")
            }
            Self::InvalidNativeOutput { operation, reason } => write!(f, "{operation}: {reason}"),
            Self::InvalidWireInput(reason) => write!(f, "classical wire input: {reason}"),
            Self::InvalidLoadInput(reason) => write!(f, "load: {reason}"),
            Self::InvalidSimulationInput(reason) => write!(f, "simulation: {reason}"),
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
        if let Self::Native(error) = self {
            return Some(error);
        }
        None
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
    if found == EXPECTED_ABI {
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
        assert_eq!(abi_version(), EXPECTED_ABI);
        check_abi().unwrap();
        assert!(!build_stamp().unwrap().is_empty());
    }
}
