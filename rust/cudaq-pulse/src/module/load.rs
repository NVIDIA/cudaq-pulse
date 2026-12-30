// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{collections::BTreeMap, mem, ptr, str};

use cudaq_pulse_sys as sys;

use super::{Buffer, Module, check_status};
use crate::{Error, check_abi};

/// Options for reading Pulse MLIR text or bytecode.
#[derive(Clone, Copy, Debug, Default)]
pub struct ReadOptions<'a> {
    /// Entry used when resolving calibration definitions.
    pub entry: Option<&'a str>,
    /// Calibration names and their Pulse MLIR source.
    pub definitions: Option<&'a BTreeMap<String, String>>,
    /// Drive and readout availability per physical carrier ID.
    pub lines: &'a [(bool, bool)],
}

/// Replacement for a named value in a program.
#[derive(Clone, Copy, Debug)]
pub enum LoadValue<'a> {
    /// A floating-point value.
    Float(f64),
    /// An integer value.
    Integer(i64),
    /// Real waveform samples at one sample per program cycle.
    WaveformSamples(&'a [f64]),
}

/// A value type retained by the native entry loader.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum LoadedArgumentKind {
    /// A remaining floating-point argument.
    Float,
    /// A remaining waveform argument.
    Waveform,
}

/// One named argument remaining after the entry loader folds schedule inputs.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct LoadedArgument {
    /// Argument name from the module.
    pub name: String,
    /// Type of value the argument accepts.
    pub kind: LoadedArgumentKind,
}

pub(crate) struct ClassicalDeclaration {
    pub(crate) name: String,
    pub(crate) arguments: Vec<String>,
    pub(crate) results: Vec<String>,
    pub(crate) latency_mode: String,
    pub(crate) submission_policy: String,
}

/// Load one entry from a verified module and apply its overrides.
#[derive(Clone, Copy, Debug)]
pub struct LoadOptions<'a> {
    /// Name of the entry function to load.
    pub entry: &'a str,
    /// Program clock rate on the target in gigahertz.
    pub clock_ghz: f64,
    /// Number of physical carriers on the target.
    pub qudit_count: i64,
    /// Optional schedule policy for an entry that is not already timed.
    pub schedule: Option<&'a str>,
    /// Copy called functions into the loaded module.
    pub copy_called_functions: bool,
    /// Replacement values keyed by argument name.
    pub values: &'a [(&'a str, LoadValue<'a>)],
    /// Minimum, nominal, and maximum classical latency in nanoseconds.
    pub latencies: &'a [(&'a str, [f64; 3])],
    /// Classical dispatch key overrides keyed by function name.
    pub dispatch_keys: &'a [(&'a str, i64)],
    /// Pairs of IDs present in the source module and on the target.
    pub link_ids: &'a [(i64, i64)],
}

impl<'a> LoadOptions<'a> {
    /// Create load options for the named entry and target, with no overrides.
    pub fn new(entry: &'a str, clock_ghz: f64, qudit_count: i64) -> Self {
        Self {
            entry,
            clock_ghz,
            qudit_count,
            schedule: None,
            copy_called_functions: false,
            values: &[],
            latencies: &[],
            dispatch_keys: &[],
            link_ids: &[],
        }
    }
}

fn text(value: &str) -> sys::cqp_load_text {
    sys::cqp_load_text {
        size: mem::size_of::<sys::cqp_load_text>(),
        data: value.as_ptr().cast(),
        length: value.len(),
    }
}

pub(crate) fn load_definition(name: &str, module: &str) -> sys::cqp_load_definition {
    sys::cqp_load_definition {
        size: mem::size_of::<sys::cqp_load_definition>(),
        name: text(name),
        module: text(module),
    }
}

// SAFETY: The native text view refers to initialized bytes in storage.
unsafe fn load_text_bytes<'a>(
    storage: &'a Buffer,
    text: sys::cqp_load_text,
    operation: &'static str,
) -> Result<&'a [u8], Error> {
    if text.size != mem::size_of::<sys::cqp_load_text>() {
        return Err(Error::InvalidNativeOutput {
            operation,
            reason: "a loader text record has the wrong size",
        });
    }
    // SAFETY: The caller guarantees the bytes were initialized by the library.
    unsafe { storage.column(text.data.cast::<u8>(), text.length, operation) }
}

fn load_value(name: &str, value: LoadValue<'_>) -> sys::cqp_load_value {
    let mut row = sys::cqp_load_value {
        size: mem::size_of::<sys::cqp_load_value>(),
        name: text(name),
        kind: sys::CQP_LOAD_FLOAT,
        floating: 0.0,
        integer: 0,
        samples: sys::cqp_span_f64 {
            size: mem::size_of::<sys::cqp_span_f64>(),
            data: ptr::null(),
            count: 0,
        },
    };
    match value {
        LoadValue::Float(value) => row.floating = value,
        LoadValue::Integer(value) => {
            row.kind = sys::CQP_LOAD_INTEGER;
            row.integer = value;
        }
        LoadValue::WaveformSamples(samples) => {
            row.kind = sys::CQP_LOAD_WAVEFORM;
            row.samples = sys::cqp_span_f64 {
                size: mem::size_of::<sys::cqp_span_f64>(),
                data: samples.as_ptr(),
                count: samples.len(),
            };
        }
    }
    row
}

impl ReadOptions<'_> {
    fn with_native(
        &self,
        call: &mut dyn FnMut(&sys::cqp_read_options) -> sys::cqp_status,
    ) -> sys::cqp_status {
        let definitions = self
            .definitions
            .into_iter()
            .flatten()
            .map(|(name, module)| load_definition(name, module))
            .collect::<Vec<_>>();
        let lines = self
            .lines
            .iter()
            .map(|&(drive, readout)| sys::cqp_load_qudit_lines {
                size: mem::size_of::<sys::cqp_load_qudit_lines>(),
                drive: drive.into(),
                readout: readout.into(),
            })
            .collect::<Vec<_>>();
        call(&sys::cqp_read_options {
            size: mem::size_of::<sys::cqp_read_options>(),
            version: sys::CQP_LOAD_OPTIONS_VERSION,
            entry: text(self.entry.unwrap_or_default()),
            definitions: definitions.as_ptr(),
            definition_count: definitions.len(),
            lines: lines.as_ptr(),
            line_count: lines.len(),
        })
    }
}

impl Module {
    /// Read a verified Pulse module from MLIR text or bytecode.
    pub fn read(bytes: &[u8], options: &ReadOptions<'_>) -> Result<Self, Error> {
        check_abi()?;
        let mut out = ptr::null_mut();
        let status = options.with_native(&mut |options| {
            // SAFETY: The options and borrowed byte slice stay live throughout
            // the call. `out` is a valid handle output slot.
            unsafe { sys::cqp_module_read(bytes.as_ptr().cast(), bytes.len(), options, &mut out) }
        });
        check_status(status)?;
        Self::from_raw(out, "read module")
    }

    /// Supply named calibration definitions for resolution during scheduling.
    pub fn resolve_definitions(&self, options: &ReadOptions<'_>) -> Result<(), Error> {
        let status = options.with_native(&mut |options| {
            // SAFETY: The module and options' inputs stay live. The native
            // library copies the definitions before returning.
            unsafe { sys::cqp_module_resolve_definitions(self.raw.as_ptr(), options) }
        });
        check_status(status)
    }

    /// Select and load an entry from this module without mutating it.
    pub(crate) fn swap_definitions(
        &self,
        replacement: &ReadOptions<'_>,
        clock_ghz: f64,
    ) -> Result<Self, Error> {
        let mut out = ptr::null_mut();
        let status = replacement.with_native(&mut |raw| {
            // SAFETY: The input module and replacement slices are live, and
            // the output slot receives an independently owned module.
            unsafe { sys::cqp_module_swap_definitions(self.raw.as_ptr(), raw, clock_ghz, &mut out) }
        });
        check_status(status)?;
        Self::from_raw(out, "swap loaded calibration definitions")
    }

    /// Load the selected entry and apply its overrides in an independently owned module.
    pub fn load_function(&self, options: &LoadOptions<'_>) -> Result<Self, Error> {
        let values = options
            .values
            .iter()
            .map(|&(name, value)| load_value(name, value))
            .collect::<Vec<_>>();
        let latencies = options
            .latencies
            .iter()
            .map(
                |&(name, [minimum_ns, nominal_ns, maximum_ns])| sys::cqp_load_latency {
                    size: mem::size_of::<sys::cqp_load_latency>(),
                    name: text(name),
                    minimum_ns,
                    nominal_ns,
                    maximum_ns,
                },
            )
            .collect::<Vec<_>>();
        let dispatch_keys = options
            .dispatch_keys
            .iter()
            .map(|&(name, key)| sys::cqp_load_dispatch_key {
                size: mem::size_of::<sys::cqp_load_dispatch_key>(),
                name: text(name),
                key,
            })
            .collect::<Vec<_>>();
        let link_ids = options
            .link_ids
            .iter()
            .map(|&(written_id, device_id)| sys::cqp_load_link_id {
                size: mem::size_of::<sys::cqp_load_link_id>(),
                written_id,
                device_id,
            })
            .collect::<Vec<_>>();
        let options = sys::cqp_load_options {
            size: mem::size_of::<sys::cqp_load_options>(),
            version: sys::CQP_LOAD_OPTIONS_VERSION,
            flags: if options.copy_called_functions {
                sys::CQP_LOAD_COPY_CALLED_FUNCTIONS
            } else {
                0
            },
            entry: text(options.entry),
            clock_ghz: options.clock_ghz,
            qudit_count: options.qudit_count,
            schedule: text(options.schedule.unwrap_or_default()),
            values: values.as_ptr(),
            value_count: values.len(),
            latencies: latencies.as_ptr(),
            latency_count: latencies.len(),
            dispatch_keys: dispatch_keys.as_ptr(),
            dispatch_key_count: dispatch_keys.len(),
            link_ids: link_ids.as_ptr(),
            link_id_count: link_ids.len(),
        };
        let mut out = ptr::null_mut();
        // SAFETY: The source handle and the options borrow live inputs for
        // this call. `out` receives an independently owned module.
        check_status(unsafe {
            sys::cqp_module_load_function(self.raw.as_ptr(), &options, &mut out, ptr::null_mut())
        })?;
        Self::from_raw(out, "load module function")
    }

    pub(crate) fn bind_waveform_values(
        &self,
        numbers: &[f64],
        waveforms: &[Option<&[f64]>],
    ) -> Result<Self, Error> {
        let span = |values: &[f64]| sys::cqp_span_f64 {
            size: mem::size_of::<sys::cqp_span_f64>(),
            data: values.as_ptr(),
            count: values.len(),
        };
        let rows = waveforms
            .iter()
            .map(|samples| match samples {
                Some(samples) => span(samples),
                None => sys::cqp_span_f64 {
                    size: 0,
                    data: ptr::null(),
                    count: 0,
                },
            })
            .collect::<Vec<_>>();
        let mut out = ptr::null_mut();
        // SAFETY: The module and all input spans are live through the call.
        // On success the writable slot receives an independently owned module.
        check_status(unsafe {
            sys::cqp_module_bind_waveforms(
                self.raw.as_ptr(),
                span(numbers),
                rows.as_ptr(),
                rows.len(),
                &mut out,
            )
        })?;
        Self::from_raw(out, "bind module waveform values")
    }

    pub(crate) fn classical_declarations(&self) -> Result<Vec<ClassicalDeclaration>, Error> {
        const OPERATION: &str = "read classical declarations";
        let mut out = sys::cqp_classical_declaration_table {
            size: mem::size_of::<sys::cqp_classical_declaration_table>(),
            declarations: ptr::null(),
            count: 0,
            storage: sys::cqp_buffer {
                data: ptr::null(),
                size: 0,
            },
        };
        // SAFETY: The source module is live and the output is a sized table record.
        let status = unsafe { sys::cqp_module_classical_declarations(self.raw.as_ptr(), &mut out) };
        let storage = Buffer(out.storage);
        check_status(status)?;
        // SAFETY: Successful calls return initialized rows in the owned storage.
        let rows = unsafe { storage.column(out.declarations, out.count, OPERATION)? };
        let spelling = |text: sys::cqp_load_text| -> Result<String, Error> {
            // SAFETY: Each spelling is an initialized byte string in the buffer.
            let bytes = unsafe { load_text_bytes(&storage, text, OPERATION)? };
            str::from_utf8(bytes)
                .map(str::to_owned)
                .map_err(|_| Error::InvalidNativeOutput {
                    operation: OPERATION,
                    reason: "a classical declaration contains non-UTF-8 text",
                })
        };
        let descriptors = |span: sys::cqp_load_text_span| -> Result<Vec<String>, Error> {
            if span.size != mem::size_of::<sys::cqp_load_text_span>() {
                return Err(Error::InvalidNativeOutput {
                    operation: OPERATION,
                    reason: "a descriptor span has the wrong record size",
                });
            }
            // SAFETY: Each descriptor span contains initialized views in the buffer.
            let fields = unsafe { storage.column(span.data, span.count, OPERATION)? };
            fields.iter().copied().map(spelling).collect()
        };
        rows.iter()
            .map(|row| {
                Ok(ClassicalDeclaration {
                    name: spelling(row.name)?,
                    arguments: descriptors(row.arguments)?,
                    results: descriptors(row.results)?,
                    latency_mode: spelling(row.latency_mode)?,
                    submission_policy: spelling(row.submission_policy)?,
                })
            })
            .collect()
    }

    /// Copy the remaining named value arguments in function signature order.
    pub fn loaded_arguments(&self) -> Result<Vec<LoadedArgument>, Error> {
        const OPERATION: &str = "read loaded module arguments";
        let mut out = sys::cqp_loaded_argument_table {
            size: mem::size_of::<sys::cqp_loaded_argument_table>(),
            names: ptr::null(),
            count: 0,
            storage: sys::cqp_buffer {
                data: ptr::null(),
                size: 0,
            },
        };
        // SAFETY: self owns a live handle, and out is a writable table header.
        let status = unsafe { sys::cqp_module_loaded_arguments(self.raw.as_ptr(), &mut out) };
        let storage = Buffer(out.storage);
        check_status(status)?;
        // SAFETY: Successful calls return initialized rows in the owned storage.
        let rows = unsafe { storage.column(out.names, out.count, OPERATION)? };
        rows.iter()
            .map(|row| {
                // SAFETY: Each name is an initialized byte string in the same buffer.
                let name = unsafe { load_text_bytes(&storage, row.name, OPERATION)? };
                let name = str::from_utf8(name).map_err(|_| Error::InvalidNativeOutput {
                    operation: OPERATION,
                    reason: "argument name is not UTF-8",
                })?;
                let kind = match row.kind {
                    sys::CQP_LOAD_FLOAT => LoadedArgumentKind::Float,
                    sys::CQP_LOAD_WAVEFORM => LoadedArgumentKind::Waveform,
                    _ => {
                        return Err(Error::InvalidNativeOutput {
                            operation: OPERATION,
                            reason: "unknown loaded argument kind",
                        });
                    }
                };
                Ok(LoadedArgument {
                    name: name.to_owned(),
                    kind,
                })
            })
            .collect()
    }
}

impl Module {
    pub(crate) fn held_calls(&self) -> Result<Vec<String>, Error> {
        const OPERATION: &str = "read held calibration calls";
        let mut out = sys::cqp_held_call_table {
            size: mem::size_of::<sys::cqp_held_call_table>(),
            names: ptr::null(),
            count: 0,
            storage: sys::cqp_buffer {
                data: ptr::null_mut(),
                size: 0,
            },
        };
        // SAFETY: The source module is live and the output is a sized table record.
        let status = unsafe { sys::cqp_module_held_calls(self.raw.as_ptr(), &mut out) };
        let storage = Buffer(out.storage);
        check_status(status)?;
        // SAFETY: Successful calls return initialized rows in the owned storage.
        let rows = unsafe { storage.column(out.names, out.count, OPERATION)? };
        rows.iter()
            .map(|row| {
                // SAFETY: Each name is an initialized byte string in the same buffer.
                let name = unsafe { load_text_bytes(&storage, *row, OPERATION)? };
                str::from_utf8(name)
                    .map(str::to_owned)
                    .map_err(|_| Error::InvalidNativeOutput {
                        operation: OPERATION,
                        reason: "call name is not UTF-8",
                    })
            })
            .collect()
    }
}
