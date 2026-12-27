// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::mem;

use cudaq_pulse_sys as sys;

use super::{Buffer, Module, TableStrings, check_status};
use crate::{
    Error,
    export::{Expression, Scalar, Waveform},
};

/// An owned snapshot of pulses and acquisitions in a scheduled program.
#[derive(Clone, Debug, PartialEq)]
#[doc = include_str!("../python_links/Detail.md")]
pub struct Detail {
    /// Program clock rate in gigahertz.
    pub clock_ghz: f64,
    /// Controller lines indexed by [`Pulse::line`].
    pub lines: Vec<DetailLine>,
    /// Drive, readout, and probe occurrences in controller walk order.
    pub pulses: Vec<Pulse>,
    /// Acquisition windows associated with the probe occurrences.
    pub acquisitions: Vec<Acquisition>,
    waveforms: Vec<Option<Waveform>>,
}

impl Detail {
    /// Look up a pulse envelope or a set of acquisition weights by index.
    pub fn waveform(&self, index: usize) -> Option<&Waveform> {
        self.waveforms.get(index)?.as_ref()
    }
}

/// A line in the schedule's controller walk.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct DetailLine {
    /// Role of the line in the controller walk.
    pub role: String,
    /// Physical carrier ID, if bound.
    pub qudit: Option<i64>,
    /// Runtime carrier slot index, if the line was allocated from a slot.
    pub slot: Option<i64>,
}

/// The operation that produces a pulse envelope on a control line.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PulseKind {
    /// A waveform on a drive line.
    Drive,
    /// A readout pulse with an associated measurement.
    Readout,
    /// A probe pulse that can anchor separate acquisition windows.
    Probe,
}

/// A pulse occurrence in the schedule, with the tone at its start.
#[derive(Clone, Debug, PartialEq)]
#[doc = include_str!("../python_links/Pulse.md")]
pub struct Pulse {
    /// Original event index in the controller walk.
    pub index: usize,
    /// The operation that produced the pulse.
    pub kind: PulseKind,
    /// Index into [`Detail::lines`], when the pulse is associated with a line.
    pub line: Option<usize>,
    /// Physical carrier ID, if bound.
    pub qudit: Option<i64>,
    /// Iteration of each enclosing loop, in outermost-first order.
    pub iteration: Vec<i64>,
    /// Start of the pulse in program cycles, when known.
    pub start_cycles: Option<i64>,
    /// Pulse duration in program cycles, when known.
    pub duration_cycles: Option<i64>,
    /// Tone frequency at the pulse start in hertz, when known.
    pub frequency_hz: Option<f64>,
    /// Tone phase at the pulse start in radians, when known.
    pub phase_rad: Option<f64>,
    /// Envelope index accepted by [`Detail::waveform`], if one is present.
    pub waveform: Option<usize>,
}

/// An acquisition window anchored to a probe occurrence.
#[derive(Clone, Debug, PartialEq)]
#[doc = include_str!("../python_links/Acquisition.md")]
pub struct Acquisition {
    /// Index into `Detail::pulses`.
    pub probe: usize,
    /// The measurement number in kernel order.
    pub index: i64,
    /// Window start relative to the probe start, in program cycles.
    pub offset_cycles: Option<i64>,
    /// When the input opens the window, in program cycles. Scheduled details
    /// include the detector return delay where the quantum system specifies one.
    pub window_start_cycles: Option<i64>,
    /// Acquisition window length in program cycles, when known.
    pub window_cycles: Option<i64>,
    /// Detector assigned to the acquired carrier by a single-controller target.
    pub detector: Option<i64>,
    /// Index of the integration weights in [`Detail::waveform`].
    pub weights: usize,
    /// One row of discriminator coefficients per level, in I, Q, offset order.
    pub levels: Vec<[f64; 3]>,
}

const OPERATION: &str = "read module detail";

fn invalid(reason: &'static str) -> Error {
    Error::InvalidNativeOutput {
        operation: OPERATION,
        reason,
    }
}

fn optional_index(value: i64) -> Option<i64> {
    (value >= 0).then_some(value)
}

fn section<T>(column: &[T], range: sys::cqp_walk_range) -> Result<&[T], Error> {
    let end = range
        .begin
        .checked_add(range.count)
        .ok_or_else(|| invalid("detail range overflows"))?;
    column
        .get(range.begin..end)
        .ok_or_else(|| invalid("detail range outside its column"))
}

fn waveform_parameter_names(shape: &str) -> &[&str] {
    match shape {
        "square" => &["duration", "amplitude", "amplitude_imag"],
        "gaussian" | "tanh_ramp" => &["duration", "amplitude", "sigma"],
        "drag" => &["duration", "amplitude", "sigma", "beta"],
        "cosine" => &["duration", "amplitude"],
        "gaussian_square" => &["duration", "amplitude", "sigma", "risefall"],
        "custom" => &["duration"],
        "scale" => &["factor"],
        _ => &[],
    }
}

fn waveform_tree(
    nodes: &[sys::cqp_waveform_node],
    strings: &TableStrings<'_>,
    integers: &[i64],
    numbers: &[f64],
) -> Result<Option<Waveform>, Error> {
    let mut built: Vec<Option<Waveform>> = Vec::with_capacity(nodes.len());
    for node in nodes {
        let operation = strings.get(node.operation)?;
        let (shape, name) = operation.split_once(':').unwrap_or((operation, ""));
        let coefficients = section(numbers, node.numbers)?;
        let operands = section(integers, node.children)?;
        let children = operands
            .iter()
            .map(|&index| {
                usize::try_from(index)
                    .ok()
                    .and_then(|index| built.get_mut(index))
                    .and_then(Option::take)
                    .ok_or_else(|| invalid("invalid postorder waveform child"))
            })
            .collect::<Result<_, _>>()?;
        let mut waveform = Waveform {
            shape: shape.to_owned(),
            name: (!name.is_empty()).then(|| name.to_owned()),
            params: None,
            of: children,
            samples: Vec::new(),
            values: Vec::new(),
            id: None,
            shape_id: None,
        };
        let names = waveform_parameter_names(shape);
        let literals = coefficients
            .iter()
            .map(|&value| (!value.is_nan()).then_some(Expression::Scalar(Scalar::Float(value))));
        if shape == "custom_samples" {
            waveform.samples = coefficients.to_vec();
        } else if !names.is_empty() && names.len() == coefficients.len() {
            waveform.params = Some(
                names
                    .iter()
                    .map(|&name| name.to_owned())
                    .zip(literals)
                    .collect(),
            );
        } else {
            waveform.values = literals.collect();
        }
        built.push(Some(waveform));
    }
    let root = built.pop().flatten();
    if built.iter().any(Option::is_some) {
        return Err(invalid("unused nodes in a waveform tree"));
    }
    Ok(root)
}

fn waveform_index(index: usize, count: usize) -> Result<Option<usize>, Error> {
    match index {
        usize::MAX => Ok(None),
        index if index < count => Ok(Some(index)),
        _ => Err(invalid("waveform index outside the detail table")),
    }
}

fn acquisition(
    raw: &sys::cqp_detail_acquisition,
    numbers: &[f64],
    waveform_count: usize,
    probe: usize,
    start: Option<i64>,
) -> Result<Acquisition, Error> {
    let offset = (raw.present & 1 != 0).then_some(raw.offset);
    let window_start = start
        .zip(offset)
        .map(|(start, offset)| {
            start
                .checked_add(offset)
                .ok_or_else(|| invalid("acquisition window start overflows"))
        })
        .transpose()?;
    let levels = section(numbers, raw.levels)?.chunks_exact(3);
    if !levels.remainder().is_empty() {
        return Err(invalid("incomplete discriminator coefficients"));
    }
    Ok(Acquisition {
        probe,
        index: raw.measurement,
        offset_cycles: offset,
        window_start_cycles: window_start,
        window_cycles: (raw.present & 2 != 0).then_some(raw.duration),
        detector: None,
        weights: waveform_index(raw.weights, waveform_count)?
            .ok_or_else(|| invalid("acquisition is missing weights"))?,
        levels: levels.map(|row| [row[0], row[1], row[2]]).collect(),
    })
}

impl Module {
    /// Read the pulse envelopes and acquisition windows in the controller walk.
    pub fn detail(&self) -> Result<Detail, Error> {
        // SAFETY: Every field has a valid zero value. The ABI receives the output size.
        let mut raw: sys::cqp_detail_table = unsafe { mem::zeroed() };
        raw.size = mem::size_of::<sys::cqp_detail_table>();
        // SAFETY: The module is live and raw is a writable, sized output record.
        let status = unsafe { sys::cqp_module_detail(self.raw.as_ptr(), 0, &mut raw) };
        let storage = Buffer(raw.storage);
        check_status(status)?;
        copy_detail(&raw, &storage)
    }
}

fn copy_detail(raw: &sys::cqp_detail_table, storage: &Buffer) -> Result<Detail, Error> {
    // SAFETY: A successful native call supplies typed columns in this live buffer.
    let (strings, lines, waveforms, nodes, acquisitions, integers, numbers) = unsafe {
        (
            storage.table_strings(raw.strings, OPERATION)?,
            storage.column(raw.lines, raw.line_count, OPERATION)?,
            storage.column(raw.waveforms, raw.waveform_count, OPERATION)?,
            storage.column(raw.waveform_nodes, raw.waveform_node_count, OPERATION)?,
            storage.column(raw.acquisitions, raw.acquisition_count, OPERATION)?,
            storage.column(raw.integers.data, raw.integers.size, OPERATION)?,
            storage.column(raw.numbers.data, raw.numbers.size, OPERATION)?,
        )
    };
    let lines = lines
        .iter()
        .map(|line| {
            Ok(DetailLine {
                role: strings.get(line.role)?.to_owned(),
                qudit: optional_index(line.qudit),
                slot: optional_index(line.slot),
            })
        })
        .collect::<Result<Vec<_>, Error>>()?;
    let waveforms = waveforms
        .iter()
        .map(|&range| waveform_tree(section(nodes, range)?, &strings, integers, numbers))
        .collect::<Result<Vec<_>, Error>>()?;

    // SAFETY: Every event column has raw.count entries in the same buffer.
    let (
        kinds,
        event_lines,
        qudits,
        starts,
        durations,
        present,
        envelopes,
        iterations,
        frequencies,
        phases,
        windows,
    ) = unsafe {
        (
            storage.column(raw.kinds, raw.count, OPERATION)?,
            storage.column(raw.event_lines, raw.count, OPERATION)?,
            storage.column(raw.qudits, raw.count, OPERATION)?,
            storage.column(raw.starts, raw.count, OPERATION)?,
            storage.column(raw.durations, raw.count, OPERATION)?,
            storage.column(raw.present, raw.count, OPERATION)?,
            storage.column(raw.waveform_indices, raw.count, OPERATION)?,
            storage.column(raw.iterations, raw.count, OPERATION)?,
            storage.column(raw.frequencies_hz, raw.count, OPERATION)?,
            storage.column(raw.phases, raw.count, OPERATION)?,
            storage.column(raw.acquisitions_by_event, raw.count, OPERATION)?,
        )
    };
    let mut pulses = Vec::new();
    let mut found = Vec::new();
    for index in 0..raw.count {
        let kind = match strings.get(kinds[index])? {
            "drive" => PulseKind::Drive,
            "readout" => PulseKind::Readout,
            "probe" => PulseKind::Probe,
            _ => continue,
        };
        let line = usize::try_from(event_lines[index]).ok();
        if line.is_some_and(|line| line >= lines.len()) {
            return Err(invalid("pulse line outside the detail table"));
        }
        let start = (present[index] & 1 != 0).then_some(starts[index]);
        for window in section(acquisitions, windows[index])? {
            found.push(acquisition(
                window,
                numbers,
                waveforms.len(),
                pulses.len(),
                start,
            )?);
        }
        pulses.push(Pulse {
            index,
            kind,
            line,
            qudit: optional_index(qudits[index]),
            iteration: section(integers, iterations[index])?.to_vec(),
            start_cycles: start,
            duration_cycles: (present[index] & 2 != 0).then_some(durations[index]),
            frequency_hz: frequencies[index].is_finite().then_some(frequencies[index]),
            phase_rad: phases[index].is_finite().then_some(phases[index]),
            waveform: waveform_index(envelopes[index], waveforms.len())?,
        });
    }
    Ok(Detail {
        clock_ghz: raw.clock_ghz,
        lines,
        pulses,
        acquisitions: found,
        waveforms,
    })
}
