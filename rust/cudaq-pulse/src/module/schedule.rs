// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{mem, ops::Range, ptr, slice, str};

use cudaq_pulse_sys as sys;

use super::{Buffer, Module, c_string, check_status};
use crate::{Error, Target};

/// Policy and resource limits for native pulse scheduling.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ScheduleOptions<'a> {
    /// Native scheduling policy: `asap`, `alap`, `rcp`, or `alap_rcp`.
    pub policy: &'a str,
    /// Drive lanes available to resource-constrained scheduling.
    pub max_drives: i64,
    /// Readout lanes available to resource-constrained scheduling.
    pub max_readouts: i64,
    /// Readout latency in program cycles.
    pub readout_latency: i64,
    /// Line switch penalty in program cycles for resource-constrained schedules.
    pub switch_penalty: i64,
}

impl Default for ScheduleOptions<'_> {
    fn default() -> Self {
        Self {
            policy: "asap",
            max_drives: 0,
            max_readouts: 0,
            readout_latency: 0,
            switch_penalty: 0,
        }
    }
}

impl ScheduleOptions<'_> {
    /// Schedule as soon as possible, using the target's resource settings.
    pub fn for_target(target: &Target) -> Self {
        let settings = target.schedule_settings();
        Self {
            max_drives: settings.drive_lanes,
            max_readouts: settings.readout_lanes,
            readout_latency: settings.readout_latency_cycles,
            switch_penalty: settings.line_switch_penalty_cycles,
            ..Self::default()
        }
    }
}

/// How the native schedule represents loops and definitions.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum EventLayout {
    /// Loops are expanded into individual timed events.
    Flat,
    /// Loops are retained as nodes with nested events.
    Loops,
    /// Loops and calls are retained, with definition ranges after the root.
    Calls,
}

/// One node of the schedule in preorder.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Event {
    pub kind: EventKind,
    /// Start in program cycles, if supplied by the compiler.
    pub start_cycles: Option<i64>,
    /// One optional start shift per enclosing loop, outermost first.
    pub shifts: Vec<Option<i64>>,
    /// Index immediately after this node and its descendants.
    pub subtree_end: usize,
}

/// Payload of a schedule node.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum EventKind {
    Timed {
        /// Native event name, such as `drive` or `readout`.
        kind: String,
        /// Native line index, or -1 if the event has no resolved line.
        line: i64,
        qudit: Option<i64>,
        duration_cycles: Option<i64>,
    },
    Loop {
        trips: i64,
    },
    Call {
        callee: String,
        lines: Vec<i64>,
    },
}

/// A scheduled definition and its preorder range in the event table.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct EventDefinition {
    pub name: String,
    pub events: Range<usize>,
}

/// An owned schedule snapshot, including any retained loops and definitions.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct EventTable {
    pub layout: EventLayout,
    events: Vec<Event>,
    root_end: usize,
    pub definitions: Vec<EventDefinition>,
    /// Physical carrier per native line. A line may have the native -1 sentinel.
    pub qudits_by_line: Vec<i64>,
}

impl EventTable {
    /// All events, with the root programs first and the definitions after them.
    pub fn events(&self) -> &[Event] {
        &self.events
    }

    /// Root-program events, including the descendants of retained loops.
    pub fn root_events(&self) -> &[Event] {
        &self.events[..self.root_end]
    }
}

impl Module {
    /// Schedule this module in place with the selected native policy.
    pub fn schedule(&self, options: &ScheduleOptions<'_>) -> Result<(), Error> {
        let policy = c_string(options.policy, "schedule policy")?;
        let raw_options = sys::cqp_schedule_options {
            size: mem::size_of::<sys::cqp_schedule_options>(),
            policy: policy.as_ptr(),
            max_drives: options.max_drives,
            max_readouts: options.max_readouts,
            readout_latency: options.readout_latency,
            switch_penalty: options.switch_penalty,
        };
        // SAFETY: The module, options record and C string remain live during
        // this call. The native function only borrows them.
        check_status(unsafe { sys::cqp_module_schedule(self.raw.as_ptr(), &raw_options) })
    }

    /// Clone the module with the supplied positional argument values bound.
    pub fn bind_values(&self, values: &[f64]) -> Result<Self, Error> {
        let mut raw = ptr::null_mut();
        // SAFETY: The module and values remain live during the call. `raw`
        // is a writable output slot and receives ownership on success.
        let status = unsafe {
            sys::cqp_module_bind(self.raw.as_ptr(), values.as_ptr(), values.len(), &mut raw)
        };
        check_status(status)?;
        let raw = ptr::NonNull::new(raw).ok_or(Error::InvalidNativeOutput {
            operation: "bind module values",
            reason: "missing module handle",
        })?;
        Ok(Self { raw })
    }

    /// Bind numeric arguments and fold a copy before scheduling its durations.
    pub fn specialize(&self, floats: &[f64], integers: &[i64]) -> Result<Self, Error> {
        let real = sys::cqp_span_f64 {
            data: floats.as_ptr(),
            size: floats.len(),
        };
        let integer = sys::cqp_span_i64 {
            data: integers.as_ptr(),
            size: integers.len(),
        };
        let mut out = ptr::null_mut();
        // SAFETY: The module and both slices stay live through the call.
        // `out` points to a writable slot for the independently owned module.
        check_status(unsafe {
            sys::cqp_module_specialize(self.raw.as_ptr(), real, integer, &mut out)
        })?;
        Self::from_raw(out, "specialize module")
    }

    /// Copy the native event table. A negative limit retains loops. A
    /// nonnegative limit bounds expansion of a schedule containing loops.
    pub fn events(&self, inline_limit: i64) -> Result<EventTable, Error> {
        // SAFETY: This C record consists entirely of integer and nullable
        // raw pointer fields. Zero initializes the storage and all columns.
        let mut table: sys::cqp_event_table = unsafe { mem::zeroed() };
        table.size = mem::size_of::<sys::cqp_event_table>();
        // SAFETY: The module is live and the output is a writable, sized
        // record. Each non-empty returned column is inside the owned storage.
        let status = unsafe { sys::cqp_module_events(self.raw.as_ptr(), inline_limit, &mut table) };
        let storage = Buffer(table.storage);
        check_status(status)?;
        copy_event_table(&table, &storage)
    }
}

fn invalid(reason: &'static str) -> Error {
    Error::InvalidNativeOutput {
        operation: "read module events",
        reason,
    }
}

/// Borrow an initialized native column for the allocation's lifetime.
///
/// SAFETY: `column` must identify a column supplied by the event table that
/// owns `storage`, with element type `T`. This checks the returned extent
/// but cannot prove that the C library initialized the requested elements.
unsafe fn column<T>(storage: &Buffer, column: *const T, len: usize) -> Result<&[T], Error> {
    if len == 0 {
        return Ok(&[]);
    }
    let bytes = len
        .checked_mul(mem::size_of::<T>())
        .filter(|&bytes| bytes <= isize::MAX as usize)
        .ok_or_else(|| invalid("invalid column length"))?;
    let start = column.addr();
    let base = storage.0.data.addr();
    let within_storage = start
        .checked_sub(base)
        .and_then(|offset| offset.checked_add(bytes))
        .is_some_and(|end| end <= storage.0.size);
    if storage.0.data.is_null() || column.is_null() || !column.is_aligned() || !within_storage {
        return Err(invalid("column outside the owned allocation"));
    }
    // SAFETY: The caller guarantees the element type and initialization.
    // The checks above bound the slice to the live allocation.
    Ok(unsafe { slice::from_raw_parts(column, len) })
}

fn copy_event_table(raw: &sys::cqp_event_table, storage: &Buffer) -> Result<EventTable, Error> {
    // The event codes are uint8_t macros in walk.h, which bindgen 0.72 does
    // not emit in the generated declarations.
    let layout = match raw.layout {
        0 => EventLayout::Flat,
        1 => EventLayout::Loops,
        2 => EventLayout::Calls,
        _ => return Err(invalid("unknown event layout")),
    };
    if raw.root_end > raw.count {
        return Err(invalid("root end outside the event table"));
    }
    let offset_count = raw
        .count
        .checked_add(1)
        .ok_or_else(|| invalid("invalid event count"))?;

    // SAFETY: The native header defines each column's element type and
    // length. The offset arrays have one extra entry, the terminal offset.
    let (
        nodes,
        ends,
        names,
        lines,
        qudits,
        starts,
        durations,
        presence,
        trips,
        shift_offsets,
        call_offsets,
        definitions,
        qudits_by_line,
        strings,
        string_offsets,
    ) = unsafe {
        (
            column(storage, raw.nodes, raw.count)?,
            column(storage, raw.subtree_ends, raw.count)?,
            column(storage, raw.names, raw.count)?,
            column(storage, raw.lines, raw.count)?,
            column(storage, raw.qudits, raw.count)?,
            column(storage, raw.starts, raw.count)?,
            column(storage, raw.durations, raw.count)?,
            column(storage, raw.present, raw.count)?,
            column(storage, raw.trips, raw.count)?,
            column(storage, raw.shift_offsets, offset_count)?,
            column(storage, raw.call_line_offsets, offset_count)?,
            column(storage, raw.definitions, raw.definition_count)?,
            column(storage, raw.qudits_by_line.data, raw.qudits_by_line.size)?,
            column(
                storage,
                raw.strings.bytes.cast::<u8>(),
                raw.strings.byte_count,
            )?,
            column(storage, raw.strings.offsets, raw.strings.count)?,
        )
    };
    let shift_count = shift_offsets[offset_count - 1];
    let line_count = call_offsets[offset_count - 1];
    // SAFETY: The C header specifies the typed columns, with lengths from
    // the terminal offsets read from the same live event table above.
    let (shifts, shift_presence, call_lines) = unsafe {
        (
            column(storage, raw.shifts, shift_count)?,
            column(storage, raw.shift_present, shift_count)?,
            column(storage, raw.call_lines, line_count)?,
        )
    };
    let name_at = |index: usize| {
        let offset = string_offsets
            .get(index)
            .ok_or_else(|| invalid("string index outside the table"))?;
        let tail = strings
            .get(*offset..)
            .ok_or_else(|| invalid("string offset outside the table"))?;
        let end = tail
            .iter()
            .position(|&byte| byte == 0)
            .ok_or_else(|| invalid("unterminated event name"))?;
        str::from_utf8(&tail[..end])
            .map(str::to_owned)
            .map_err(|_| invalid("event name is not UTF-8"))
    };

    let mut events = Vec::with_capacity(raw.count);
    for row in 0..raw.count {
        let subtree_end = ends[row];
        if subtree_end <= row || subtree_end > raw.count {
            return Err(invalid("invalid event subtree end"));
        }
        let shift_range = shift_offsets[row]..shift_offsets[row + 1];
        let row_shifts = shifts
            .get(shift_range.clone())
            .ok_or_else(|| invalid("invalid event shift range"))?;
        let row_shifts = row_shifts
            .iter()
            .zip(&shift_presence[shift_range])
            .map(|(&shift, &present)| (present != 0).then_some(shift))
            .collect();
        let present = presence[row];
        let kind = match nodes[row] {
            0 => EventKind::Timed {
                kind: name_at(names[row])?,
                line: lines[row],
                qudit: (present & 1 != 0).then_some(qudits[row]),
                duration_cycles: (present & 4 != 0).then_some(durations[row]),
            },
            1 if names[row] == usize::MAX => EventKind::Loop { trips: trips[row] },
            2 => EventKind::Call {
                callee: name_at(names[row])?,
                lines: call_lines
                    .get(call_offsets[row]..call_offsets[row + 1])
                    .ok_or_else(|| invalid("invalid call line range"))?
                    .to_vec(),
            },
            _ => return Err(invalid("invalid event node")),
        };
        events.push(Event {
            kind,
            start_cycles: (present & 2 != 0).then_some(starts[row]),
            shifts: row_shifts,
            subtree_end,
        });
    }

    let definitions = definitions
        .iter()
        .map(|definition| {
            if definition.begin < raw.root_end
                || definition.begin > definition.end
                || definition.end > raw.count
            {
                return Err(invalid("invalid definition range"));
            }
            Ok(EventDefinition {
                name: name_at(definition.name)?,
                events: definition.begin..definition.end,
            })
        })
        .collect::<Result<Vec<_>, _>>()?;
    Ok(EventTable {
        layout,
        root_end: raw.root_end,
        events,
        definitions,
        qudits_by_line: qudits_by_line.to_vec(),
    })
}
