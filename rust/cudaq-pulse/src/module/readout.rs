// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{
    ffi::{CStr, c_char},
    mem,
};

use cudaq_pulse_sys as sys;

use crate::{Error, simulation::Complex64};

use super::{Buffer, Module, check_status};

/// Tone and waveform data of one readout occurrence on a scheduled path.
#[derive(Clone, Debug, PartialEq)]
pub struct ReadoutSignal {
    /// Readout index in the module's path coordinates.
    pub readout: i64,
    /// Loop iterations, outermost first.
    pub iteration: Vec<i64>,
    /// Resolved physical carrier, if any.
    pub qudit: Option<i64>,
    /// Beginning of the measurement window, in program cycles.
    pub start_cycles: i64,
    /// Tone frequency during this pulse, if resolved.
    pub frequency_hz: Option<f64>,
    /// Magnitude of the envelope amplitude, if resolved.
    pub peak_amplitude: Option<f64>,
    /// Tone frequency at the beginning of the program, if resolved.
    pub initial_frequency_hz: Option<f64>,
    /// Complex probe or readout envelope, sampled at cycle midpoints.
    pub envelope: Vec<Complex64>,
    /// Acquisition start in cycles from the probe start.
    pub offset_cycles: i64,
    /// Measurement window length, in program cycles.
    pub window_cycles: i64,
    /// Complex acquisition weights, sampled at cycle midpoints.
    pub weights: Vec<Complex64>,
    /// Whether these data describe an acquisition of a probe.
    pub acquisition: bool,
}

/// Measurement occurrence supplying an IQ operand to a classical call.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct IqInputSource {
    /// Offset of the first of two consecutive I and Q placeholders.
    pub value_offset: usize,
    /// Readout index in the module's path coordinates.
    pub readout: i64,
    /// Loop iterations of the measurement, outermost first.
    pub iteration: Vec<i64>,
}

/// Service latency bounds and the scheduled take of a classical answer.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ClassicalCallTiming {
    /// Minimum service time in nanoseconds.
    pub minimum_ns: f64,
    /// Nominal service time in nanoseconds.
    pub nominal_ns: f64,
    /// Maximum service time in nanoseconds.
    pub maximum_ns: f64,
    /// Optional timeout measured against the service time.
    pub timeout_ns: Option<f64>,
    /// Scheduled time the answer is due, in nanoseconds from program start.
    pub due_ns: f64,
    /// Scheduled take in nanoseconds from program start, when present.
    pub taken_ns: Option<f64>,
}

impl ClassicalCallTiming {
    /// Probability the service time fits its timeout under the triangular model.
    pub fn in_time_probability(self) -> f64 {
        let Some(timeout) = self.timeout_ns else {
            return 1.0;
        };
        let (lo, mode, hi) = (self.minimum_ns, self.nominal_ns, self.maximum_ns);
        if timeout >= hi {
            1.0
        } else if timeout <= lo {
            0.0
        } else if timeout <= mode {
            ((timeout - lo) / (hi - lo)) * ((timeout - lo) / (mode - lo))
        } else {
            1.0 - ((hi - timeout) / (hi - lo)) * ((hi - timeout) / (hi - mode))
        }
    }
}

/// A bounded classical call whose input values may include IQ placeholders.
#[derive(Clone, Debug, PartialEq)]
pub struct ClassicalIqCall {
    /// Submit site index in the module.
    pub index: i64,
    /// Submit time in nanoseconds.
    pub start_ns: f64,
    /// Callable symbol name.
    pub function: String,
    /// Argument descriptors, in callable order.
    pub input_types: Vec<String>,
    /// Result descriptors, in callable order.
    pub result_types: Vec<String>,
    /// Flattened values with two zero placeholders for each IQ point.
    pub input_values: Vec<f64>,
    /// Measurement sources identifying the placeholders to fill.
    pub iq_inputs: Vec<IqInputSource>,
    /// Service latency and scheduled answer timing.
    pub timing: ClassicalCallTiming,
}

const SIGNAL: &str = "read path signals";
const CLASSICAL: &str = "read IQ classical call";

fn invalid(operation: &'static str, reason: &'static str) -> Error {
    Error::InvalidNativeOutput { operation, reason }
}

fn paths(path: &[&[i64]]) -> Vec<sys::cqp_span_i64> {
    path.iter()
        .map(|entry| sys::cqp_span_i64 {
            data: entry.as_ptr(),
            size: entry.len(),
        })
        .collect()
}

impl Module {
    /// Read the signals played on a path of `[readout, iteration…, outcome]` entries.
    pub fn readout_signals(&self, path: &[&[i64]]) -> Result<Vec<ReadoutSignal>, Error> {
        let path = paths(path);
        // SAFETY: Zero denotes an empty result and we set its size before calling C.
        let mut raw: sys::cqp_readout_signal_table = unsafe { mem::zeroed() };
        raw.size = mem::size_of::<sys::cqp_readout_signal_table>();
        // SAFETY: The module, path and writable result outlive the call.
        let status = unsafe {
            sys::cqp_module_readout_signals(self.raw.as_ptr(), path.as_ptr(), path.len(), &mut raw)
        };
        let storage = Buffer(raw.storage);
        check_status(status)?;
        // SAFETY: The native table uses columns in its owned buffer.
        let signals = unsafe { storage.column(raw.signals, raw.count, SIGNAL)? };
        signals
            .iter()
            .map(|signal| copy_signal(signal, &storage))
            .collect()
    }

    /// Find the next bounded call on a path and identify its pending IQ inputs.
    pub fn next_classical_call_with_iq(
        &self,
        path: &[&[i64]],
    ) -> Result<Option<ClassicalIqCall>, Error> {
        self.next_call_with_iq(path, false)
    }

    pub(crate) fn next_emulation_call(
        &self,
        path: &[&[i64]],
    ) -> Result<Option<ClassicalIqCall>, Error> {
        self.next_call_with_iq(path, true)
    }

    fn next_call_with_iq(
        &self,
        path: &[&[i64]],
        emulation: bool,
    ) -> Result<Option<ClassicalIqCall>, Error> {
        let path = paths(path);
        let read_call = if emulation {
            sys::cqp_module_next_emulation_call
        } else {
            sys::cqp_module_next_classical_call_iq
        };
        // SAFETY: Zero denotes an empty result and we set its size before calling C.
        let mut raw: sys::cqp_classical_call_iq_stop = unsafe { mem::zeroed() };
        raw.size = mem::size_of::<sys::cqp_classical_call_iq_stop>();
        // SAFETY: The module, path and writable result outlive the call.
        let status = unsafe { read_call(self.raw.as_ptr(), path.as_ptr(), path.len(), &mut raw) };
        let storage = Buffer(raw.call.storage);
        check_status(status)?;
        if raw.call.found == 0 {
            return Ok(None);
        }
        copy_classical(raw, &storage).map(Some)
    }
}

fn copy_signal(signal: &sys::cqp_readout_signal, storage: &Buffer) -> Result<ReadoutSignal, Error> {
    if signal.readout_index < 0 || signal.window_cycles < 0 || signal.acquisition > 1 {
        return Err(invalid(SIGNAL, "invalid readout signal"));
    }
    // SAFETY: These views are native columns in storage.
    let (iteration, envelope, weights) = unsafe {
        (
            storage.column(signal.iteration.data, signal.iteration.size, SIGNAL)?,
            storage.column(signal.envelope.data, signal.envelope.size, SIGNAL)?,
            storage.column(signal.weights.data, signal.weights.size, SIGNAL)?,
        )
    };
    let number = |value: f64| value.is_finite().then_some(value);
    Ok(ReadoutSignal {
        readout: signal.readout_index,
        iteration: iteration.to_vec(),
        qudit: (signal.qudit >= 0).then_some(signal.qudit),
        start_cycles: signal.start_cycles,
        frequency_hz: number(signal.frequency_hz),
        peak_amplitude: number(signal.peak_amplitude),
        initial_frequency_hz: number(signal.initial_frequency_hz),
        envelope: envelope.iter().copied().map(Complex64::from).collect(),
        offset_cycles: signal.offset_cycles,
        window_cycles: signal.window_cycles,
        weights: weights.iter().copied().map(Complex64::from).collect(),
        acquisition: signal.acquisition != 0,
    })
}

fn copy_classical(
    raw: sys::cqp_classical_call_iq_stop,
    storage: &Buffer,
) -> Result<ClassicalIqCall, Error> {
    let call = raw.call;
    if !call.start_ns.is_finite() || call.index < 0 {
        return Err(invalid(CLASSICAL, "invalid classical call"));
    }
    let timing = raw.timing;
    if !(timing.minimum_ns.is_finite()
        && timing.nominal_ns.is_finite()
        && timing.maximum_ns.is_finite()
        && 0.0 <= timing.minimum_ns
        && timing.minimum_ns <= timing.nominal_ns
        && timing.nominal_ns <= timing.maximum_ns
        && timing.timeout_ns.is_finite()
        && timing.due_ns.is_finite()
        && timing.taken_ns.is_finite())
    {
        return Err(invalid(CLASSICAL, "invalid classical call timing"));
    }
    // SAFETY: These views point into the native result storage.
    let (input, result, values, iq_sources) = unsafe {
        (
            storage.column(call.input_types, call.input_count, CLASSICAL)?,
            storage.column(call.result_types, call.result_count, CLASSICAL)?,
            storage.column(call.input_values.data, call.input_values.size, CLASSICAL)?,
            storage.column(raw.iq_inputs, raw.iq_count, CLASSICAL)?,
        )
    };
    let mut iq_inputs = Vec::with_capacity(iq_sources.len());
    for source in iq_sources {
        let end = source
            .value_offset
            .checked_add(2)
            .filter(|&end| end <= values.len());
        if end.is_none() || source.readout_index < 0 {
            return Err(invalid(CLASSICAL, "invalid IQ operand source"));
        }
        // SAFETY: The iteration span is packed inside the result storage.
        let iteration =
            unsafe { storage.column(source.iteration.data, source.iteration.size, CLASSICAL)? };
        iq_inputs.push(IqInputSource {
            value_offset: source.value_offset,
            readout: source.readout_index,
            iteration: iteration.to_vec(),
        });
    }
    let text = |pointer: *const c_char| {
        let offset = pointer
            .addr()
            .checked_sub(storage.0.data.addr())
            .filter(|&offset| offset < storage.0.size)
            .ok_or_else(|| invalid(CLASSICAL, "string is outside the result storage"))?;
        let tail = &storage.bytes()?[offset..];
        CStr::from_bytes_until_nul(tail)
            .map_err(|_| invalid(CLASSICAL, "classical call string is not terminated"))?
            .to_str()
            .map(str::to_owned)
            .map_err(|_| invalid(CLASSICAL, "classical call string is not UTF-8"))
    };
    Ok(ClassicalIqCall {
        index: call.index,
        start_ns: call.start_ns,
        function: text(call.function)?,
        input_types: input.iter().copied().map(text).collect::<Result<_, _>>()?,
        result_types: result.iter().copied().map(text).collect::<Result<_, _>>()?,
        input_values: values.to_vec(),
        iq_inputs,
        timing: ClassicalCallTiming {
            minimum_ns: timing.minimum_ns,
            nominal_ns: timing.nominal_ns,
            maximum_ns: timing.maximum_ns,
            timeout_ns: (timing.timeout_ns >= 0.0).then_some(timing.timeout_ns),
            due_ns: timing.due_ns,
            taken_ns: (timing.taken_ns >= 0.0).then_some(timing.taken_ns),
        },
    })
}
