// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{
    ffi::{CStr, CString, c_char},
    fmt, mem, ptr, slice, str,
};

use cudaq_pulse_sys as sys;

use crate::{Error, ErrorKind, Target, TimingProblem, check_abi};

mod classical_report;
mod control;
mod detail;
mod limits;
mod lines;
mod load;
mod readout;
mod schedule;
mod sites;
mod timing;
mod window;

pub(crate) use control::ControlAttributes;
pub(crate) use detail::timed::TimedDetail;
pub use detail::{
    Acquisition, Detail, DetailCondition, DetailEvent, DetailExpression, DetailLine, DetailWait,
    Pulse, PulseKind, ToneChange,
};
pub(crate) use detail::{InstructionEvent, InstructionKind, independent_timelines};
pub(crate) use limits::TargetControllerLimits;
pub use limits::{ControllerLimitReport, ControllerLimits};
pub(crate) use lines::AllocatedLine;
pub(crate) use load::load_definition;
pub use load::{LoadOptions, LoadValue, LoadedArgument, LoadedArgumentKind, ReadOptions};
pub use readout::{ClassicalCallTiming, ClassicalIqCall, IqInputSource, ReadoutSignal};
pub use schedule::{
    Event, EventDefinition, EventKind, EventLayout, EventTable, ReadoutResultWait, ResultWaitLine,
    ScheduleOptions,
};
pub use sites::{BackendTree, Site, SiteKind, SiteLine, SiteLineRole, SiteTree};
pub use timing::{
    AcquisitionRound, AcquisitionWindow, LoopTiming, ReservedAnswer, Segment, Timing, TimingBreak,
    TimingLine,
};

/// Owned diagnostic from a failing native call.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct NativeError {
    /// Status from the native function that failed.
    pub status: sys::cqp_status,
    /// Structured native code, or zero when the library supplies none.
    pub code: sys::cqp_error_code,
    /// Zero-based word offset in the packed stream, if the error names one.
    pub packed_word: Option<u64>,
    /// The diagnostic copied from the C API's per-thread record.
    pub message: Option<String>,
}

impl fmt::Display for NativeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "CUDA-Q Pulse failed with native status {}", self.status)?;
        if let Some(word) = self.packed_word {
            write!(f, " at packed word {word}")?;
        }
        if let Some(message) = &self.message {
            write!(f, " ({message})")?;
        }
        Ok(())
    }
}

impl std::error::Error for NativeError {}

impl NativeError {
    /// Interpret the native status independently of any frontend boundary.
    pub const fn kind(&self) -> ErrorKind {
        match self.status {
            sys::CQP_ERR_INVALID_VALUE => ErrorKind::InvalidValue,
            sys::CQP_ERR_INVALID_TYPE => ErrorKind::InvalidType,
            sys::CQP_ERR_NOT_FOUND => ErrorKind::NotFound,
            sys::CQP_ERR_INDEX_OUT_OF_RANGE => ErrorKind::IndexOutOfRange,
            sys::CQP_ERR_PACKED | sys::CQP_ERR_COMPILATION => ErrorKind::Compilation,
            sys::CQP_ERR_TIMING => ErrorKind::Timing,
            sys::CQP_ERR_CONTROLLER_LIMIT => ErrorKind::ControllerLimit,
            sys::CQP_ERR_UNSUPPORTED => ErrorKind::Unsupported,
            sys::CQP_ERR_EXECUTION => ErrorKind::Execution,
            sys::CQP_ERR_INTERNAL => ErrorKind::Internal,
            sys::CQP_ERR_ABI => ErrorKind::AbiMismatch,
            _ => ErrorKind::UnknownNativeStatus,
        }
    }

    /// The versioned native diagnostic code, when the library recognizes it.
    pub fn error_code(&self) -> Option<crate::ErrorCode> {
        crate::ErrorCode::try_from(self.code).ok()
    }

    pub(crate) fn declared_duration_diagnostic(&self) -> Option<(&str, TimingProblem<'_>)> {
        Self::declared_duration_details(self.single_diagnostic("pulse scheduling failed")?)
    }

    pub(crate) fn classical_timing_diagnostic(&self) -> Option<TimingProblem<'_>> {
        let diagnostic = self.single_diagnostic("pulse scheduling failed")?;
        let (message, fix) = diagnostic.split_once("; ")?;
        let (_, reason) = message.strip_prefix('\'')?.split_once("' cannot ")?;
        (reason.starts_with("meet its deadline:") || reason.starts_with("react in time:"))
            .then_some(TimingProblem { message, fix })
    }

    fn program_limit_error(self) -> Error {
        if self.status != sys::CQP_ERR_CONTROLLER_LIMIT {
            return Error::Native(self);
        }
        match self.error_code() {
            Some(crate::ErrorCode::ControllerLimit) => Error::Compilation {
                error: self,
                code: crate::ErrorCode::ControllerLimit,
            },
            Some(crate::ErrorCode::ControlSystem) => {
                let violations = self
                    .message
                    .as_deref()
                    .unwrap_or_default()
                    .lines()
                    .map(str::to_owned)
                    .collect();
                Error::UnclockedAlignment {
                    error: self,
                    violations,
                }
            }
            _ => Error::Native(self),
        }
    }

    fn declared_duration_details(diagnostic: &str) -> Option<(&str, TimingProblem<'_>)> {
        let (message, fix) = diagnostic.split_once("; ")?;
        let (kernel, reason) = message.strip_prefix("kernel '")?.split_once("' ")?;
        // Controller max_program_duration uses a different diagnostic and code.
        let declared_budget = reason.starts_with("has max_duration_cycles=")
            || (reason.starts_with("takes ") && reason.contains("max_duration_cycles="));
        declared_budget.then_some((kernel, TimingProblem { message, fix }))
    }

    fn single_diagnostic(&self, heading: &str) -> Option<&str> {
        let mut lines = self.message.as_deref()?.lines();
        if lines.next()? != heading {
            return None;
        }
        let (_, diagnostic) = lines.next()?.strip_prefix("  loc(")?.split_once("): ")?;
        (!lines.any(|line| line.starts_with("  loc("))).then_some(diagnostic)
    }
}

pub(crate) fn check_status(status: sys::cqp_status) -> Result<(), Error> {
    if status == sys::CQP_OK {
        return Ok(());
    }

    let fallback = NativeError {
        status,
        code: sys::CQP_CODE_NONE,
        packed_word: None,
        message: None,
    };
    // SAFETY: Every handle was created after checking the ABI. The C API
    // provides a readable size prefix, then the rest of the record when it
    // is at least this ABI's size. The record and the NUL-terminated message
    // stay valid on this thread until another C API operation. Copy both
    // without making such a call, before a buffer or handle can be dropped.
    let error = unsafe {
        let record = sys::cqp_last_error();
        if record.is_null()
            || ptr::addr_of!((*record).size).read() < mem::size_of::<sys::cqp_error>()
        {
            fallback
        } else {
            let record = record.read();
            if record.status == status {
                NativeError {
                    status,
                    code: record.code,
                    packed_word: u64::try_from(record.packed_word).ok(),
                    message: (!record.message.is_null()).then(|| {
                        CStr::from_ptr(record.message)
                            .to_string_lossy()
                            .into_owned()
                    }),
                }
            } else {
                fallback
            }
        }
    };
    Err(Error::Native(error))
}

pub(crate) fn c_string(text: &str, argument: &'static str) -> Result<CString, Error> {
    let value = CString::new(text).map_err(|error| Error::InteriorNul {
        argument,
        position: error.nul_position(),
    })?;
    #[cfg(feature = "count-ffi")]
    sys::ffi_metrics::record_c_string_bytes(text.len());
    Ok(value)
}

fn string_pointers(strings: &[CString]) -> Vec<*const c_char> {
    strings.iter().map(|string| string.as_ptr()).collect()
}

/// One argument of a packed program.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PackedParameter<'a> {
    /// Argument name in the packed program.
    pub name: &'a str,
    /// The native type spelling, such as `f64` or `i64`.
    pub ty: &'a str,
}

/// Inputs carried alongside the packed stream.
#[derive(Clone, Copy, Debug)]
pub struct BuildInputs<'a> {
    /// Major version of the packed instruction schema.
    pub schema_major: u32,
    /// Minor version of the packed instruction schema.
    pub schema_minor: u32,
    /// Program clock rate in gigahertz.
    pub clock_ghz: f64,
    /// Span of physical carrier IDs required by the program.
    pub qudit_count: i64,
    /// Qudit transition frequencies in Hz, indexed by physical carrier ID.
    pub qudit_frequencies_hz: &'a [f64],
    /// Optional readout frequencies in Hz, indexed by physical carrier ID.
    pub readout_frequencies_hz: Option<&'a [f64]>,
    /// The program's declared value arguments, in packed argument order.
    pub parameters: &'a [PackedParameter<'a>],
    /// An absent name uses the native default `main`.
    pub name: Option<&'a str>,
    /// Number of runtime carrier slots declared by the packed program.
    pub slot_count: i64,
    /// Whether packed operations may call named calibration definitions.
    pub allow_definition_calls: bool,
    /// Packed IDs of lines and tones passed to the operation where tracing failed.
    pub lost_lines: &'a [i64],
}

impl<'a> BuildInputs<'a> {
    /// Use the current packed schema and an explicit clock and frequency table.
    pub fn new(clock_ghz: f64, qudit_count: i64, qudit_frequencies_hz: &'a [f64]) -> Self {
        Self {
            schema_major: sys::packed_schema::SCHEMA_MAJOR,
            schema_minor: sys::packed_schema::SCHEMA_MINOR,
            clock_ghz,
            qudit_count,
            qudit_frequencies_hz,
            readout_frequencies_hz: None,
            parameters: &[],
            name: None,
            slot_count: 0,
            allow_definition_calls: false,
            lost_lines: &[],
        }
    }

    /// Borrow the target's clock and resolved native frequency tables.
    /// `qudit_count` is the span of carrier IDs required by the program.
    pub fn for_target(target: &'a Target, qudit_count: i64) -> Self {
        Self {
            readout_frequencies_hz: Some(target.readout_frequencies_hz()),
            ..Self::new(
                target.clock_ghz(),
                qudit_count,
                target.qudit_frequencies_hz(),
            )
        }
    }
}

/// A lease on a native compiler context.
#[derive(Debug)]
pub struct Context {
    raw: ptr::NonNull<sys::cqp_context_s>,
}

pub(crate) struct SourceIdleDrive<'a> {
    pub bytes: &'a [u8],
    pub qudit: i64,
    pub site: i64,
    pub occurrence: usize,
    pub after: bool,
    pub marker: u32,
    pub wait_before: i64,
    pub wait_after: i64,
}

// SAFETY: The C API permits moving handles between threads. Rust ownership
// transfers the responsibility for releasing this lease exactly once.
unsafe impl Send for Context {}
// SAFETY: Native contexts enable MLIR's shared uniquers before a
// handle can access them. Releasing the lease requires exclusive ownership.
unsafe impl Sync for Context {}

impl Context {
    /// Verify the linked C ABI and acquire a context lease from the shared pool.
    pub fn acquire() -> Result<Self, Error> {
        Self::acquire_with(sys::cqp_context_acquire)
    }

    /// Acquire a private context whose compiler passes run on the calling thread.
    /// Acquire one context per worker to compile kernels in parallel.
    pub fn private() -> Result<Self, Error> {
        Self::acquire_with(sys::cqp_context_acquire_private)
    }

    fn acquire_with(
        acquire: unsafe extern "C" fn(*mut sys::cqp_context) -> sys::cqp_status,
    ) -> Result<Self, Error> {
        check_abi()?;
        let mut raw = ptr::null_mut();
        // SAFETY: The ABI was checked and `raw` is a writable handle slot.
        let status = unsafe { acquire(&mut raw) };
        check_status(status)?;
        let raw = ptr::NonNull::new(raw).ok_or(Error::InvalidNativeOutput {
            operation: "acquire context",
            reason: "missing context handle",
        })?;
        Ok(Self { raw })
    }

    /// Decode a packed program. The returned module retains its native context.
    pub fn build(&self, words: &[i64], inputs: &BuildInputs<'_>) -> Result<Module, Error> {
        let name = inputs.name.map(|name| c_string(name, "name")).transpose()?;
        self.build_named(words, inputs, name.as_deref())
    }

    fn build_named(
        &self,
        words: &[i64],
        inputs: &BuildInputs<'_>,
        name: Option<&CStr>,
    ) -> Result<Module, Error> {
        let mut param_names = Vec::with_capacity(inputs.parameters.len());
        let mut param_types = Vec::with_capacity(inputs.parameters.len());
        for parameter in inputs.parameters {
            param_names.push(c_string(parameter.name, "parameter name")?);
            param_types.push(c_string(parameter.ty, "parameter type")?);
        }
        let param_name_ptrs = string_pointers(&param_names);
        let param_type_ptrs = string_pointers(&param_types);
        let (readout_freqs, readout_freq_count) = inputs
            .readout_frequencies_hz
            .map_or((ptr::null(), 0), |frequency| {
                (frequency.as_ptr(), frequency.len())
            });
        let raw_inputs = sys::cqp_build_inputs {
            size: mem::size_of::<sys::cqp_build_inputs>(),
            schema_major: inputs.schema_major,
            schema_minor: inputs.schema_minor,
            clock_ghz: inputs.clock_ghz,
            qudit_count: inputs.qudit_count,
            qubit_freqs: inputs.qudit_frequencies_hz.as_ptr(),
            qubit_freq_count: inputs.qudit_frequencies_hz.len(),
            readout_freqs,
            readout_freq_count,
            param_names: param_name_ptrs.as_ptr(),
            param_types: param_type_ptrs.as_ptr(),
            param_count: inputs.parameters.len(),
            name: name.map_or(ptr::null(), CStr::as_ptr),
            slot_count: inputs.slot_count,
            flags: if inputs.allow_definition_calls {
                sys::CQP_BUILD_DEFINITION_CALLS
            } else {
                0
            },
            lost_lines: inputs.lost_lines.as_ptr(),
            lost_line_count: inputs.lost_lines.len(),
        };

        let mut raw = ptr::null_mut();
        // SAFETY: The context handle is live. The words, inputs, C strings
        // and pointer arrays cover the supplied lengths and outlive this call.
        // The C API borrows them only until it returns and writes one handle.
        let status = unsafe {
            sys::cqp_module_build_packed(
                self.raw.as_ptr(),
                words.as_ptr(),
                words.len(),
                &raw_inputs,
                &mut raw,
            )
        };
        check_status(status)?;
        Module::from_raw(raw, "build packed module")
    }
}

impl Drop for Context {
    fn drop(&mut self) {
        // SAFETY: This guard alone owns this context lease, and no borrows can
        // use it during Drop. Modules retain their own context independently.
        unsafe { sys::cqp_context_release(self.raw.as_ptr()) };
    }
}

/// The requested compiler IR level.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[doc = include_str!("python_links/IrLevel.md")]
pub enum IrLevel {
    /// The Pulse dialect, with schedule timing when available.
    Pulse,
    /// Quantum operators for the Hamiltonian and dissipators.
    Qop,
    /// cuDensityMat operators and time evolution.
    Cudm,
    /// The LLVM dialect for native code generation.
    Llvm,
}

impl fmt::Display for IrLevel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Pulse => "pulse",
            Self::Qop => "qop",
            Self::Cudm => "cudm",
            Self::Llvm => "llvm",
        })
    }
}

impl IrLevel {
    fn as_raw(self) -> sys::cqp_ir_level {
        match self {
            Self::Pulse => sys::CQP_IR_PULSE,
            Self::Qop => sys::CQP_IR_QOP,
            Self::Cudm => sys::CQP_IR_CUDM,
            Self::Llvm => sys::CQP_IR_LLVM,
        }
    }
}

/// An owned native pulse module.
#[derive(Debug)]
pub struct Module {
    raw: ptr::NonNull<sys::cqp_module_s>,
}

pub(crate) struct FlatIdleFill<'a> {
    pub bytes: &'a [u8],
    pub qudit: i64,
    pub start_cycles: i64,
    pub end_cycles: i64,
}

// SAFETY: The C API permits moving a module between threads. Rust ownership
// transfers responsibility for freeing the handle exactly once.
unsafe impl Send for Module {}
// SAFETY: The C API locks mutable access to each module, and the shared MLIR
// context synchronizes uniquing across different modules. Freeing a module
// requires exclusive ownership after borrowed calls have completed.
unsafe impl Sync for Module {}

fn controller_selector(controller: Option<usize>) -> Result<i64, Error> {
    match controller {
        Some(index) => {
            i64::try_from(index).map_err(|_| Error::InvalidExport("controller index is too large"))
        }
        None => Ok(-1),
    }
}

fn controller_export_input(
    options: &crate::export::ExportOptions<'_>,
    system: &std::ffi::CStr,
    schedule: &std::ffi::CStr,
) -> sys::cqp_export_options {
    let drive = options.drive_frequencies_hz;
    let readout = options.readout_frequencies_hz;
    sys::cqp_export_options {
        size: mem::size_of::<sys::cqp_export_options>(),
        quantum_system: system.as_ptr(),
        schedule: schedule.as_ptr(),
        qudits: sys::cqp_span_i64 {
            size: mem::size_of::<sys::cqp_span_i64>(),
            data: options.qudits.as_ptr(),
            count: options.qudits.len(),
        },
        drive_frequencies_hz: sys::cqp_span_f64 {
            size: mem::size_of::<sys::cqp_span_f64>(),
            data: drive.as_ptr(),
            count: drive.len(),
        },
        readout_frequencies_hz: sys::cqp_span_f64 {
            size: mem::size_of::<sys::cqp_span_f64>(),
            data: readout.as_ptr(),
            count: readout.len(),
        },
        readout_depletion_ns: sys::cqp_span_f64 {
            size: mem::size_of::<sys::cqp_span_f64>(),
            data: options.readout_depletion_ns.as_ptr(),
            count: options.readout_depletion_ns.len(),
        },
        sample: u8::from(options.sample_rate_ghz.is_some()),
        sample_rate_ghz: options.sample_rate_ghz.unwrap_or_default(),
        refused_tone_capabilities: crate::export::metadata::refused_tone_capabilities(options),
    }
}

impl Module {
    /// Copy this concrete program without its coupling lines and their tones.
    /// The retained operations keep their schedule, including rolled loops.
    /// Returns `None` when the module has no coupling lines.
    pub fn without_coupling_lines(&self) -> Result<Option<Self>, Error> {
        let mut projected = ptr::null_mut();
        // SAFETY: The module is live and the out pointer is writable for the call.
        check_status(unsafe {
            sys::cqp_module_without_coupling_lines(self.raw.as_ptr(), &mut projected)
        })?;
        Ok(ptr::NonNull::new(projected).map(|raw| Self { raw }))
    }

    pub(crate) fn insert_idle_fills(&self, fills: &[FlatIdleFill<'_>]) -> Result<Self, Error> {
        let fills: Vec<_> = fills
            .iter()
            .map(|fill| sys::cqp_idle_fill {
                size: mem::size_of::<sys::cqp_idle_fill>(),
                bytecode: fill.bytes.as_ptr().cast(),
                bytecode_size: fill.bytes.len(),
                qudit: fill.qudit,
                start_cycles: fill.start_cycles,
                end_cycles: fill.end_cycles,
            })
            .collect();
        let mut out = ptr::null_mut();
        // SAFETY: The module and the bytes borrowed by each record stay live
        // for the call. The native function returns a newly owned module.
        check_status(unsafe {
            sys::cqp_module_insert_idle_fills(
                self.raw.as_ptr(),
                fills.as_ptr(),
                fills.len(),
                &mut out,
            )
        })?;
        Self::from_raw(out, "insert idle fills")
    }

    pub(crate) fn splice_idle_drives(&self, drives: &[SourceIdleDrive<'_>]) -> Result<Self, Error> {
        let drives = drives
            .iter()
            .map(|drive| sys::cqp_idle_source_drive {
                size: mem::size_of::<sys::cqp_idle_source_drive>(),
                bytecode: drive.bytes.as_ptr().cast(),
                bytecode_size: drive.bytes.len(),
                qudit: drive.qudit,
                site: drive.site,
                occurrence: drive.occurrence,
                after: u32::from(drive.after),
                marker: drive.marker,
                wait_before_cycles: drive.wait_before,
                wait_after_cycles: drive.wait_after,
            })
            .collect::<Vec<_>>();
        let mut out = ptr::null_mut();
        // SAFETY: The source module and borrowed donor buffers stay live for
        // the call. The native function returns a newly owned candidate.
        check_status(unsafe {
            sys::cqp_module_splice_idle_drives(
                self.raw.as_ptr(),
                drives.as_ptr(),
                drives.len(),
                &mut out,
            )
        })?;
        Self::from_raw(out, "splice idle drives into the prepared source")
    }

    /// Write the scheduled module as canonical controller /2 bytes.
    pub fn export_v2(&self, options: &crate::export::ExportOptions<'_>) -> Result<Vec<u8>, Error> {
        self.export_with_schedule(options, options.schedule.as_str(), None)
    }

    /// Write controller /2 with the symbolic provenance of a specialization.
    pub fn export_v2_with_role(
        &self,
        options: &crate::export::ExportOptions<'_>,
        role: &crate::export::ExportRole<'_>,
    ) -> Result<Vec<u8>, Error> {
        self.export_with_schedule(options, options.schedule.as_str(), Some(role))
    }

    pub(crate) fn export_with_schedule(
        &self,
        options: &crate::export::ExportOptions<'_>,
        schedule: &str,
        role: Option<&crate::export::ExportRole<'_>>,
    ) -> Result<Vec<u8>, Error> {
        self.export_with_line_places(options, schedule, role, None)
    }

    pub(crate) fn export_with_line_places(
        &self,
        options: &crate::export::ExportOptions<'_>,
        schedule: &str,
        role: Option<&crate::export::ExportRole<'_>>,
        line_places: Option<&mut Vec<(i64, usize)>>,
    ) -> Result<Vec<u8>, Error> {
        use crate::export::metadata;
        metadata::qualify(options)?;
        let system = c_string(options.quantum_system, "quantum system")?;
        let schedule = c_string(schedule, "schedule policy")?;
        let native = controller_export_input(options, &system, &schedule);
        let mut out = Buffer(sys::cqp_buffer {
            data: ptr::null(),
            size: 0,
        });
        let mut places = Buffer(sys::cqp_buffer {
            data: ptr::null(),
            size: 0,
        });
        let place_out = if line_places.is_some() || metadata::needs_places(options) {
            &raw mut places.0
        } else {
            ptr::null_mut()
        };
        if let Some(role) = role {
            Self::with_export_role(role, |role| {
                // SAFETY: Both modules, role inputs and output buffers
                // remain live through the native call.
                check_status(unsafe {
                    sys::cqp_export_controller_v2_with_role(
                        self.raw.as_ptr(),
                        &native,
                        role,
                        &mut out.0,
                        place_out,
                    )
                })
            })?;
        } else {
            // SAFETY: The borrowed module and all the input slices and strings
            // outlive the call. The native function initializes the output guard.
            check_status(unsafe {
                sys::cqp_export_controller_v2(self.raw.as_ptr(), &native, &mut out.0, place_out)
            })?;
        }
        let (places, _) = places.bytes()?.as_chunks::<8>();
        let places = places
            .iter()
            .copied()
            .map(i64::from_ne_bytes)
            .collect::<Vec<_>>();
        let write_frequencies = role.is_none_or(|role| role.slot_carriers.is_empty());
        metadata::finish(
            self,
            options,
            out.bytes()?,
            &places,
            write_frequencies,
            line_places,
        )
    }

    /// Write every event occurrence as canonical controller /1 bytes.
    pub fn export_v1(
        &self,
        options: &crate::export::ExportOptions<'_>,
        controller: Option<usize>,
    ) -> Result<Vec<u8>, Error> {
        self.export_flat_with_schedule(options, options.schedule.as_str(), controller, None)
    }

    /// Write a canonical emulator artifact from a concrete schedule.
    pub fn export_emulator(
        &self,
        options: &crate::export::ExportOptions<'_>,
        controller: Option<usize>,
    ) -> Result<Vec<u8>, Error> {
        let native = controller_export_input(options, c"", c"");
        let selector = controller_selector(controller)?;
        let mut out = Buffer(sys::cqp_buffer {
            data: ptr::null_mut(),
            size: 0,
        });
        // SAFETY: The module and the inputs remain live through the call.
        check_status(unsafe {
            sys::cqp_export_emulator(self.raw.as_ptr(), &native, selector, &mut out.0)
        })?;
        crate::export::metadata::finish_emulator(options, out.bytes()?)
    }

    pub(crate) fn classical_metadata(&self) -> Result<Vec<u8>, Error> {
        let mut out = Buffer(sys::cqp_buffer {
            data: ptr::null_mut(),
            size: 0,
        });
        // SAFETY: The module is live and the output buffer is initialized by the call.
        check_status(unsafe { sys::cqp_module_classical_metadata(self.raw.as_ptr(), &mut out.0) })?;
        Ok(out.bytes()?.to_vec())
    }

    /// Write controller /1 with the symbolic provenance of a specialization.
    pub fn export_v1_with_role(
        &self,
        options: &crate::export::ExportOptions<'_>,
        controller: Option<usize>,
        role: &crate::export::ExportRole<'_>,
    ) -> Result<Vec<u8>, Error> {
        self.export_flat_with_schedule(options, options.schedule.as_str(), controller, Some(role))
    }

    pub(crate) fn export_flat_with_schedule(
        &self,
        options: &crate::export::ExportOptions<'_>,
        schedule: &str,
        controller: Option<usize>,
        role: Option<&crate::export::ExportRole<'_>>,
    ) -> Result<Vec<u8>, Error> {
        use crate::export::metadata;
        let system = c_string(options.quantum_system, "quantum system")?;
        let schedule = c_string(schedule, "schedule policy")?;
        let native = controller_export_input(options, &system, &schedule);
        let selector = controller_selector(controller)?;
        let mut out = Buffer(sys::cqp_buffer {
            data: ptr::null(),
            size: 0,
        });
        if let Some(role) = role {
            Self::with_export_role(role, |role| {
                // SAFETY: Both modules, role inputs and the output buffer
                // remain live through the native call.
                check_status(unsafe {
                    sys::cqp_export_controller_v1_with_role(
                        self.raw.as_ptr(),
                        &native,
                        selector,
                        role,
                        &mut out.0,
                    )
                })
            })?;
        } else {
            // SAFETY: The module and the inputs remain live through the call.
            check_status(unsafe {
                sys::cqp_export_controller_v1(self.raw.as_ptr(), &native, selector, &mut out.0)
            })?;
        }
        metadata::finish_flat(self, options, out.bytes()?)
    }

    fn with_export_role(
        role: &crate::export::ExportRole<'_>,
        export: impl FnOnce(&sys::cqp_export_role) -> Result<(), Error>,
    ) -> Result<(), Error> {
        use crate::export::ExportSymbolValue;
        let program_id = c_string(role.program_id, "program ID")?;
        let names = role
            .symbols
            .iter()
            .map(|symbol| {
                Ok((
                    c_string(symbol.name, "symbol name")?,
                    c_string(symbol.parameter, "symbol parameter")?,
                ))
            })
            .collect::<Result<Vec<_>, Error>>()?;
        let symbols = role
            .symbols
            .iter()
            .zip(&names)
            .map(|(symbol, (name, parameter))| {
                let index = |i| {
                    i64::try_from(i).map_err(|_| Error::InvalidExport("symbol index is too large"))
                };
                let (kind, slot, value) = match symbol.value {
                    ExportSymbolValue::Slot(slot) => {
                        (sys::CQP_EXPORT_SYMBOL_SLOT, index(slot)?, 0.0)
                    }
                    ExportSymbolValue::Float(value) => (sys::CQP_EXPORT_SYMBOL_FLOAT, -1, value),
                    ExportSymbolValue::VectorElement(value) => {
                        (sys::CQP_EXPORT_SYMBOL_VECTOR, -1, value)
                    }
                };
                Ok(sys::cqp_export_symbol {
                    size: mem::size_of::<sys::cqp_export_symbol>(),
                    name: name.as_ptr(),
                    parameter: parameter.as_ptr(),
                    kind,
                    position: symbol.position.map(index).transpose()?.unwrap_or(-1),
                    slot,
                    value,
                })
            })
            .collect::<Result<Vec<_>, Error>>()?;
        let input = sys::cqp_export_role {
            size: mem::size_of::<sys::cqp_export_role>(),
            symbolic_module: role.symbolic_module.raw.as_ptr(),
            program_id: program_id.as_ptr(),
            slot_carriers: sys::cqp_span_i64 {
                size: mem::size_of::<sys::cqp_span_i64>(),
                data: role.slot_carriers.as_ptr(),
                count: role.slot_carriers.len(),
            },
            symbols: symbols.as_ptr(),
            symbol_count: symbols.len(),
        };
        export(&input)
    }

    /// Acquire a context and build a module from the supplied packed words.
    pub fn from_packed(words: &[i64], inputs: &BuildInputs<'_>) -> Result<Self, Error> {
        Context::acquire()?.build(words, inputs)
    }

    pub(crate) fn from_recorded(
        words: &[i64],
        inputs: &BuildInputs<'_>,
        name: Result<&CStr, &std::ffi::NulError>,
        context: Option<&Context>,
    ) -> Result<Self, Error> {
        let pooled;
        let context = match context {
            Some(context) => context,
            None => {
                pooled = Context::acquire()?;
                &pooled
            }
        };
        let name = name.map_err(|error| Error::InteriorNul {
            argument: "name",
            position: error.nul_position(),
        })?;
        context.build_named(words, inputs, Some(name))
    }

    fn from_raw(raw: sys::cqp_module, operation: &'static str) -> Result<Self, Error> {
        let raw = ptr::NonNull::new(raw).ok_or(Error::InvalidNativeOutput {
            operation,
            reason: "missing module handle",
        })?;
        Ok(Self { raw })
    }

    /// Evolve the density through one interval of this scheduled Pulse module.
    pub fn propagate_cpu(
        &self,
        options: &crate::simulation::CpuProgramOptions<'_>,
    ) -> Result<crate::simulation::CpuSimulationResult, Error> {
        self.propagate_cpu_window(options, false, None)
    }

    pub(crate) fn propagate_cpu_window(
        &self,
        options: &crate::simulation::CpuProgramOptions<'_>,
        bounded_classical: bool,
        controls: Option<&crate::simulation::PreparedPairControls>,
    ) -> Result<crate::simulation::CpuSimulationResult, Error> {
        // SAFETY: Borrowing this module keeps its native handle live.
        unsafe {
            crate::simulation::propagate_cpu(
                self.raw.as_ptr(),
                options,
                bounded_classical,
                controls,
            )
        }
    }

    /// Bind flattened reply values at a classical submit site on a new module.
    /// IQ replies use interleaved I and Q components. A timed reply starts
    /// with an in-time flag of zero or one.
    pub fn bind_classical_call(&self, index: i64, values: &[f64]) -> Result<Self, Error> {
        let values = sys::cqp_span_f64 {
            size: mem::size_of::<sys::cqp_span_f64>(),
            data: values.as_ptr(),
            count: values.len(),
        };
        let mut out = ptr::null_mut();
        // SAFETY: Both the input module and values stay live, and out is
        // writable. The native API returns a separately owned module.
        check_status(unsafe {
            sys::cqp_module_bind_classical_call(self.raw.as_ptr(), index, values, &mut out)
        })?;
        Self::from_raw(out, "bind classical answer")
    }

    pub(crate) fn bind_emulation_call(
        &self,
        index: i64,
        values: &[f64],
        late_ns: f64,
    ) -> Result<Self, Error> {
        let values = sys::cqp_span_f64 {
            size: mem::size_of::<sys::cqp_span_f64>(),
            data: values.as_ptr(),
            count: values.len(),
        };
        let mut out = ptr::null_mut();
        // SAFETY: The input module and values stay live, and out is writable.
        check_status(unsafe {
            sys::cqp_module_bind_emulation_call(self.raw.as_ptr(), index, values, late_ns, &mut out)
        })?;
        Self::from_raw(out, "bind emulated classical answer")
    }

    pub(crate) fn next_measurement(
        &self,
        path: &[&[i64]],
    ) -> Result<Option<crate::simulation::MeasurementStop>, Error> {
        // SAFETY: Borrowing the module keeps the native handle live.
        unsafe { crate::simulation::next_measurement(self.raw.as_ptr(), path) }
    }

    pub(crate) fn expectation_stops(
        &self,
    ) -> Result<(f64, Vec<crate::simulation::ExpectationStop>), Error> {
        // SAFETY: Borrowing the module keeps the native handle live.
        unsafe { crate::simulation::expectation_stops(self.raw.as_ptr()) }
    }

    pub(crate) fn evolve_cpu_trajectory(
        &self,
        options: &crate::simulation::CpuProgramOptions<'_>,
        state: &mut [crate::simulation::Complex64],
        threshold: &mut f64,
        random: &mut u64,
        controls: Option<&crate::simulation::PreparedPairControls>,
    ) -> Result<(), Error> {
        // SAFETY: Borrowing the module keeps the native handle live.
        unsafe {
            crate::simulation::evolve_cpu_trajectory(
                self.raw.as_ptr(),
                options,
                state,
                threshold,
                random,
                controls,
            )
        }
    }

    pub(crate) fn cpu_trajectory_first_jumps(
        &self,
        options: &crate::simulation::CpuProgramOptions<'_>,
        state: &[crate::simulation::Complex64],
        controls: Option<&crate::simulation::PreparedPairControls>,
    ) -> Result<Vec<sys::cqp_cpu_first_jump>, Error> {
        let values: Vec<_> = state.iter().copied().map(Into::into).collect();
        let input = sys::cqp_span_complex_f64 {
            size: mem::size_of::<sys::cqp_span_complex_f64>(),
            data: values.as_ptr(),
            count: values.len(),
        };
        let mut raw = sys::cqp_cpu_first_jumps {
            size: mem::size_of::<sys::cqp_cpu_first_jumps>(),
            storage: sys::cqp_buffer {
                data: std::ptr::null(),
                size: 0,
            },
            channels: std::ptr::null(),
            count: 0,
        };
        crate::simulation::with_program_control_options(
            options,
            false,
            controls,
            &mut |settings| {
                // SAFETY: The module, settings, input and output live through the call.
                unsafe {
                    sys::cqp_module_cpu_trajectory_first_jumps(
                        self.raw.as_ptr(),
                        settings,
                        input,
                        &mut raw,
                    )
                }
            },
        )?;
        let storage = Buffer(raw.storage);
        // SAFETY: The checked native result contains initialized records in storage.
        let channels =
            unsafe { storage.column(raw.channels, raw.count, "read CPU trajectory first jumps") }?;
        Ok(channels.to_vec())
    }

    /// Evolve the density through one interval using the loaded GPU runtime.
    pub fn propagate_gpu(
        &self,
        runtime: &crate::gpu::GpuRuntime,
        options: &crate::simulation::CpuProgramOptions<'_>,
    ) -> Result<crate::simulation::DensityResult, Error> {
        // SAFETY: Borrowing this module keeps its native handle live.
        unsafe { runtime.propagate_raw(self.raw.as_ptr(), options) }
    }

    /// Merge a textual MLIR dictionary attribute into this module.
    pub fn set_attributes(&self, attributes: &str) -> Result<(), Error> {
        let attributes = c_string(attributes, "attributes")?;
        // SAFETY: The module is live and the C string remains valid for the call.
        let status =
            unsafe { sys::cqp_module_set_attributes(self.raw.as_ptr(), attributes.as_ptr()) };
        check_status(status)
    }

    /// Run the named native passes in order.
    pub fn run_passes(&self, passes: &[&str]) -> Result<(), Error> {
        let prepared = passes
            .iter()
            .map(|pass| c_string(pass, "pass name"))
            .collect::<Result<Vec<_>, _>>()?;
        let pointers = string_pointers(&prepared);
        self.run_pass_pointers(&pointers)
    }

    pub(crate) fn run_prepared_passes(&self, passes: &[&CStr]) -> Result<(), Error> {
        if let [pass] = passes {
            return self.run_pass_pointers(&[pass.as_ptr()]);
        }
        let pointers: Vec<_> = passes.iter().map(|name| name.as_ptr()).collect();
        self.run_pass_pointers(&pointers)
    }

    fn run_pass_pointers(&self, pointers: &[*const c_char]) -> Result<(), Error> {
        // SAFETY: The module and every string in the pointer array are live
        // until the call returns, and `len` bounds the whole pointer array.
        let status = unsafe {
            sys::cqp_module_run_passes(self.raw.as_ptr(), pointers.as_ptr(), pointers.len())
        };
        check_status(status).map_err(|error| match error {
            Error::Native(error) if error.code == sys::CQP_CODE_CONTROL_SYSTEM => {
                Error::Compilation {
                    error,
                    code: crate::ErrorCode::ControlSystem,
                }
            }
            error => error,
        })
    }

    /// Lower select operations while retaining the kinds evaluated at runtime.
    pub fn lower_selects(&self, runtime_kinds: &[&str]) -> Result<bool, Error> {
        let kinds = runtime_kinds
            .iter()
            .map(|kind| c_string(kind, "select kind"))
            .collect::<Result<Vec<_>, _>>()?;
        let pointers = string_pointers(&kinds);
        let mut kept = 0;
        // SAFETY: The handle and C strings stay live throughout the call.
        // `kept` is a local output and the pointer array covers its length.
        check_status(unsafe {
            sys::cqp_module_lower_selects(
                self.raw.as_ptr(),
                pointers.as_ptr(),
                pointers.len(),
                &mut kept,
            )
        })?;
        Ok(kept != 0)
    }

    /// Check the scheduled program against its attached limits.
    pub fn check_program_limits(&self, readout_latency_cycles: i64) -> Result<(), Error> {
        // SAFETY: The borrowed module owns a live native handle.
        let result = check_status(unsafe {
            sys::cqp_module_check_program_limits(self.raw.as_ptr(), readout_latency_cycles)
        });
        match result {
            Err(Error::Native(error)) => Err(error.program_limit_error()),
            result => result,
        }
    }

    pub(crate) fn apply_loaded_line_delays(
        &self,
        readout_latency_cycles: i64,
    ) -> Result<(), Error> {
        // SAFETY: The borrowed module owns a live native handle.
        check_status(unsafe {
            sys::cqp_module_apply_loaded_line_delays(self.raw.as_ptr(), readout_latency_cycles)
        })
    }

    /// Serialize the native module as Pulse MLIR bytecode.
    pub fn serialize(&self) -> Result<Vec<u8>, Error> {
        let mut out = Buffer(sys::cqp_buffer {
            data: ptr::null(),
            size: 0,
        });
        // SAFETY: The handle stays live and `out` is a writable native buffer record.
        check_status(unsafe { sys::cqp_module_serialize(self.raw.as_ptr(), &mut out.0) })?;
        Ok(out.bytes()?.to_vec())
    }

    /// Copy MLIR text at the requested level into an owned Rust string.
    pub fn print(&self, level: IrLevel) -> Result<String, Error> {
        let mut out = Buffer(sys::cqp_buffer {
            data: ptr::null(),
            size: 0,
        });
        // SAFETY: The module is live and the output points to a writable buffer
        // record. A successful call gives ownership of the allocation to `out`.
        let status =
            unsafe { sys::cqp_module_print(self.raw.as_ptr(), level.as_raw(), &mut out.0) };
        check_status(status)?;
        str::from_utf8(out.bytes()?)
            .map(str::to_owned)
            .map_err(|_| Error::InvalidNativeOutput {
                operation: "print module",
                reason: "MLIR text is not UTF-8",
            })
    }
}

impl Drop for Module {
    fn drop(&mut self) {
        // SAFETY: This guard alone owns the module, and no borrows exist in Drop.
        unsafe { sys::cqp_module_free(self.raw.as_ptr()) };
    }
}

pub(crate) struct Buffer(pub(crate) sys::cqp_buffer);

impl Buffer {
    /// Read a table column whose storage is owned by this buffer.
    ///
    /// SAFETY: `pointer` comes from the native table and points to initialized
    /// values of `T` for the supplied length. This checks its byte extent and
    /// alignment and ties the borrow to the allocation.
    unsafe fn column<T>(
        &self,
        pointer: *const T,
        len: usize,
        operation: &'static str,
    ) -> Result<&[T], Error> {
        if len == 0 {
            return Ok(&[]);
        }
        let bytes = len
            .checked_mul(mem::size_of::<T>())
            .filter(|&bytes| bytes <= isize::MAX as usize)
            .ok_or(Error::InvalidNativeOutput {
                operation,
                reason: "invalid column length",
            })?;
        let within_storage = pointer
            .addr()
            .checked_sub(self.0.data.addr())
            .and_then(|offset| offset.checked_add(bytes))
            .is_some_and(|end| end <= self.0.size);
        if self.0.data.is_null() || pointer.is_null() || !pointer.is_aligned() || !within_storage {
            return Err(Error::InvalidNativeOutput {
                operation,
                reason: "column outside the owned allocation",
            });
        }
        // SAFETY: The caller supplies the initialized column. The checks
        // above bound the borrowed values to the owned allocation.
        Ok(unsafe { slice::from_raw_parts(pointer, len) })
    }

    /// Read the packed UTF-8 string table owned by this buffer.
    ///
    /// SAFETY: `raw` is a native string table view into this allocation.
    unsafe fn table_strings(
        &self,
        raw: sys::cqp_walk_strings,
        operation: &'static str,
    ) -> Result<TableStrings<'_>, Error> {
        // SAFETY: The caller supplies the table view from the native API.
        let (bytes, offsets) = unsafe {
            (
                self.column(raw.bytes.cast::<u8>(), raw.byte_count, operation)?,
                self.column(raw.offsets, raw.count, operation)?,
            )
        };
        Ok(TableStrings {
            bytes,
            offsets,
            operation,
        })
    }

    pub(crate) fn bytes(&self) -> Result<&[u8], Error> {
        if self.0.size == 0 {
            return Ok(&[]);
        }
        if self.0.data.is_null() || self.0.size > isize::MAX as usize {
            return Err(Error::InvalidNativeOutput {
                operation: "read native buffer",
                reason: "invalid native buffer extent",
            });
        }
        // SAFETY: On success the C API gives an initialized byte buffer of
        // this size. Its allocation stays owned by `self` for the slice's
        // lifetime. A u8 slice needs no alignment beyond the byte pointer.
        Ok(unsafe { slice::from_raw_parts(self.0.data.cast::<u8>(), self.0.size) })
    }
}

impl Drop for Buffer {
    fn drop(&mut self) {
        if !self.0.data.is_null() {
            // SAFETY: The allocation came from the C API, has not been freed,
            // and no slice borrows survive this guard's Drop.
            unsafe { sys::cqp_buffer_free(self.0) };
        }
    }
}

struct TableStrings<'a> {
    bytes: &'a [u8],
    offsets: &'a [usize],
    operation: &'static str,
}

impl TableStrings<'_> {
    fn get(&self, index: usize) -> Result<&str, Error> {
        let invalid = |reason| Error::InvalidNativeOutput {
            operation: self.operation,
            reason,
        };
        let offset = self
            .offsets
            .get(index)
            .ok_or_else(|| invalid("invalid string index"))?;
        let tail = self
            .bytes
            .get(*offset..)
            .ok_or_else(|| invalid("invalid string offset"))?;
        let end = tail
            .iter()
            .position(|&byte| byte == 0)
            .ok_or_else(|| invalid("unterminated table string"))?;
        str::from_utf8(&tail[..end]).map_err(|_| invalid("table string is not UTF-8"))
    }
}
