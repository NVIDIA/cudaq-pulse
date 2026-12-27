// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{mem, ops::Range, ptr};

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
///
/// A timed node displays as a `ScheduledEvent` record.
#[derive(Clone, Debug, Eq, PartialEq)]
#[doc = include_str!("../python_links/Event.md")]
pub struct Event {
    /// The operation or structural node represented by this event.
    pub kind: EventKind,
    /// Start in program cycles, if supplied by the compiler.
    pub start_cycles: Option<i64>,
    /// One optional start shift per enclosing loop, outermost first.
    pub shifts: Vec<Option<i64>>,
    /// Index immediately after this node and its descendants.
    pub subtree_end: usize,
}

impl std::fmt::Display for Event {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        use crate::formatting::{PythonOption, PythonString};

        let EventKind::Timed {
            kind,
            line,
            qudit,
            duration_cycles,
        } = &self.kind
        else {
            return std::fmt::Debug::fmt(self, f);
        };
        write!(
            f,
            "ScheduledEvent(kind={}, line={line}, qudit={}, start_cycles={}, duration_cycles={})",
            PythonString(kind),
            qudit.unwrap_or(-1),
            PythonOption(self.start_cycles),
            PythonOption(*duration_cycles)
        )
    }
}

/// Payload of a schedule node.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum EventKind {
    /// A single scheduled operation.
    Timed {
        /// Native event name, such as `drive` or `readout`.
        kind: String,
        /// Native line index, or -1 if the event has no resolved line.
        line: i64,
        /// Physical carrier ID, when known.
        qudit: Option<i64>,
        /// Operation length in program cycles, when known.
        duration_cycles: Option<i64>,
    },
    /// A loop retained as a node with nested events.
    Loop {
        /// Number of iterations of the loop body.
        trips: i64,
    },
    /// A call retained as a reference to a scheduled definition.
    Call {
        /// Name of the scheduled definition.
        callee: String,
        /// Native line indices passed to the call.
        lines: Vec<i64>,
    },
}

/// A scheduled definition and its preorder range in the event table.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct EventDefinition {
    /// Symbol name that retained call nodes use.
    pub name: String,
    /// Range of this definition's entries in [`EventTable::events`].
    pub events: Range<usize>,
}

/// An owned schedule snapshot, including any retained loops and definitions.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct EventTable {
    /// How loops and calls are represented in this snapshot.
    pub layout: EventLayout,
    events: Vec<Event>,
    root_end: usize,
    /// Scheduled definitions referenced by retained calls.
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

    /// Count each timed operation in a retained loop once per trip.
    pub(crate) fn root_operation_count(&self) -> usize {
        if self.layout == EventLayout::Flat {
            return self.root_end;
        }
        let mut count = 0usize;
        let mut loops = Vec::<(usize, usize, usize)>::new();
        for (index, event) in self.root_events().iter().enumerate() {
            while let Some(&(end, outer_count, trips)) = loops.last() {
                if end != index {
                    break;
                }
                count = outer_count.saturating_add(count.saturating_mul(trips));
                loops.pop();
            }
            if let EventKind::Loop { trips } = event.kind {
                let trips = usize::try_from(trips).unwrap_or_default();
                loops.push((event.subtree_end, count, trips));
                count = 0;
            } else {
                count = count.saturating_add(1);
            }
        }
        for (_, outer_count, trips) in loops.into_iter().rev() {
            count = outer_count.saturating_add(count.saturating_mul(trips));
        }
        count
    }
}

impl Module {
    /// Schedule this module in place with the selected native policy.
    pub fn schedule(&self, options: &ScheduleOptions<'_>) -> Result<(), Error> {
        self.schedule_native(options, false).map(|_| ())
    }

    pub(crate) fn schedule_with_placed(
        &self,
        options: &ScheduleOptions<'_>,
    ) -> Result<Option<Self>, Error> {
        self.schedule_native(options, true)
    }

    fn schedule_native(
        &self,
        options: &ScheduleOptions<'_>,
        keep_placed: bool,
    ) -> Result<Option<Self>, Error> {
        let allocated;
        let policy = match options.policy {
            "asap" => c"asap",
            "alap" => c"alap",
            "rcp" => c"rcp",
            "alap_rcp" => c"alap_rcp",
            name => {
                allocated = c_string(name, "schedule policy")?;
                &allocated
            }
        };
        let raw_options = sys::cqp_schedule_options {
            size: mem::size_of::<sys::cqp_schedule_options>(),
            policy: policy.as_ptr(),
            max_drives: options.max_drives,
            max_readouts: options.max_readouts,
            readout_latency: options.readout_latency,
            switch_penalty: options.switch_penalty,
        };
        let mut placed = ptr::null_mut();
        // SAFETY: The module, options and C string remain live for the call.
        // The optional output slot receives an independently owned snapshot.
        let status = unsafe {
            if keep_placed {
                sys::cqp_module_schedule_with_placed(self.raw.as_ptr(), &raw_options, &mut placed)
            } else {
                sys::cqp_module_schedule(self.raw.as_ptr(), &raw_options)
            }
        };
        check_status(status).map_err(|error| match error {
            Error::Native(error) => match error.scheduling_error_code() {
                Some(code) => Error::Compilation { error, code },
                None => Error::Native(error),
            },
            error => error,
        })?;
        if placed.is_null() {
            Ok(None)
        } else {
            Self::from_raw(placed, "retain placed calibration calls").map(Some)
        }
    }

    pub(crate) fn swap_placed(
        &self,
        replacement: &Module,
        names: &[&str],
    ) -> Result<Option<Self>, Error> {
        let names = names
            .iter()
            .map(|name| c_string(name, "replacement definition name"))
            .collect::<Result<Vec<_>, _>>()?;
        let pointers = names.iter().map(|name| name.as_ptr()).collect::<Vec<_>>();
        let mut changed = ptr::null_mut();
        // SAFETY: Both modules and every name remain live for the call.
        // The optional output slot receives a new module when timing matches.
        check_status(unsafe {
            sys::cqp_module_swap_placed(
                self.raw.as_ptr(),
                replacement.raw.as_ptr(),
                pointers.as_ptr(),
                pointers.len(),
                &mut changed,
            )
        })?;
        if changed.is_null() {
            Ok(None)
        } else {
            Self::from_raw(changed, "swap placed calibration calls").map(Some)
        }
    }

    pub(crate) fn definition_from_kernel(
        &self,
        name: &str,
        returned_readouts: &[i64],
        length_defaults: &[(&str, i64)],
        schedule: &ScheduleOptions<'_>,
    ) -> Result<String, Error> {
        let name = c_string(name, "calibration name")?;
        let policy = c_string(schedule.policy, "schedule policy")?;
        let mut defaults = Vec::with_capacity(length_defaults.len());
        for &(name, cycles) in length_defaults {
            defaults.push((c_string(name, "calibration length name")?, cycles));
        }
        let rows: Vec<_> = defaults
            .iter()
            .map(|(name, cycles)| sys::cqp_calibration_length {
                name: name.as_ptr(),
                cycles: *cycles,
            })
            .collect();
        let scheduling = sys::cqp_schedule_options {
            size: mem::size_of::<sys::cqp_schedule_options>(),
            policy: policy.as_ptr(),
            max_drives: schedule.max_drives,
            max_readouts: schedule.max_readouts,
            readout_latency: schedule.readout_latency,
            switch_penalty: schedule.switch_penalty,
        };
        let options = sys::cqp_kernel_definition_options {
            size: mem::size_of::<sys::cqp_kernel_definition_options>(),
            name: name.as_ptr(),
            returned_readouts: sys::cqp_span_i64 {
                data: returned_readouts.as_ptr(),
                size: returned_readouts.len(),
            },
            length_defaults: rows.as_ptr(),
            length_default_count: rows.len(),
            schedule: &scheduling,
        };
        let mut out = super::Buffer(sys::cqp_buffer {
            data: ptr::null_mut(),
            size: 0,
        });
        // SAFETY: The module, scheduling record, and all slices are live for
        // this call. The output owns a buffer containing the copied MLIR.
        check_status(unsafe {
            sys::cqp_definition_from_kernel(self.raw.as_ptr(), &options, &mut out.0)
        })?;
        std::str::from_utf8(out.bytes()?)
            .map(str::to_owned)
            .map_err(|_| Error::InvalidNativeOutput {
                operation: "write a calibration definition",
                reason: "definition MLIR is not UTF-8",
            })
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

    pub(crate) fn amplitude_argument(&self) -> Result<Option<(usize, usize)>, Error> {
        let mut index = -1;
        let mut uses = 0;
        // SAFETY: The module and writable outputs live through the call.
        check_status(unsafe {
            sys::cqp_module_amplitude_argument(self.raw.as_ptr(), &mut index, &mut uses)
        })?;
        Ok(usize::try_from(index).ok().map(|index| (index, uses)))
    }

    pub(crate) fn rebind_amplitude(
        &self,
        previous: f64,
        replacement: f64,
        expected_uses: usize,
    ) -> Result<Option<Self>, Error> {
        let mut out = ptr::null_mut();
        // SAFETY: The module and writable output slot live through the call.
        // A non-null result is an independently owned module.
        check_status(unsafe {
            sys::cqp_module_rebind_amplitude(
                self.raw.as_ptr(),
                previous,
                replacement,
                expected_uses,
                &mut out,
            )
        })?;
        Ok(ptr::NonNull::new(out).map(|raw| Self { raw }))
    }

    /// Place the runtime qudits on a copy, retaining its numeric arguments.
    pub(crate) fn place_qudits(
        &self,
        carriers: &[i64],
        drive_frequencies_hz: &[f64],
        readout_frequencies_hz: &[f64],
    ) -> Result<Self, Error> {
        let placement = qudit_placement(carriers, drive_frequencies_hz, readout_frequencies_hz);
        let mut out = ptr::null_mut();
        // SAFETY: The module and placement borrow live inputs for this call.
        // The native function writes an independently owned handle to out.
        check_status(unsafe {
            sys::cqp_module_place_qudits(self.raw.as_ptr(), &placement, &mut out)
        })?;
        Self::from_raw(out, "place module qudits")
    }

    /// Bind runtime qudit slots and numeric arguments on a copy.
    /// Frequency tables are indexed by physical carrier ID. Missing readout
    /// entries use the corresponding drive frequency.
    pub fn specialize_placed(
        &self,
        floats: &[f64],
        integers: &[i64],
        carriers: &[i64],
        drive_frequencies_hz: &[f64],
        readout_frequencies_hz: &[f64],
    ) -> Result<Self, Error> {
        let real = sys::cqp_span_f64 {
            data: floats.as_ptr(),
            size: floats.len(),
        };
        let integer = sys::cqp_span_i64 {
            data: integers.as_ptr(),
            size: integers.len(),
        };
        let placement = qudit_placement(carriers, drive_frequencies_hz, readout_frequencies_hz);
        let mut out = ptr::null_mut();
        // SAFETY: The module, placement and slices stay live during the call.
        // The native function writes an independently owned handle to out.
        check_status(unsafe {
            sys::cqp_module_specialize_placed(
                self.raw.as_ptr(),
                real,
                integer,
                &placement,
                &mut out,
            )
        })?;
        Self::from_raw(out, "specialize placed module")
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

fn qudit_placement(
    carriers: &[i64],
    drive_frequencies_hz: &[f64],
    readout_frequencies_hz: &[f64],
) -> sys::cqp_qudit_placement {
    sys::cqp_qudit_placement {
        size: mem::size_of::<sys::cqp_qudit_placement>(),
        carriers: sys::cqp_span_i64 {
            data: carriers.as_ptr(),
            size: carriers.len(),
        },
        drive_frequencies_hz: sys::cqp_span_f64 {
            data: drive_frequencies_hz.as_ptr(),
            size: drive_frequencies_hz.len(),
        },
        readout_frequencies_hz: sys::cqp_span_f64 {
            data: readout_frequencies_hz.as_ptr(),
            size: readout_frequencies_hz.len(),
        },
    }
}

fn invalid(reason: &'static str) -> Error {
    Error::InvalidNativeOutput {
        operation: "read module events",
        reason,
    }
}

fn copy_event_table(raw: &sys::cqp_event_table, storage: &Buffer) -> Result<EventTable, Error> {
    const OPERATION: &str = "read module events";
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
    ) = unsafe {
        (
            storage.column(raw.nodes, raw.count, OPERATION)?,
            storage.column(raw.subtree_ends, raw.count, OPERATION)?,
            storage.column(raw.names, raw.count, OPERATION)?,
            storage.column(raw.lines, raw.count, OPERATION)?,
            storage.column(raw.qudits, raw.count, OPERATION)?,
            storage.column(raw.starts, raw.count, OPERATION)?,
            storage.column(raw.durations, raw.count, OPERATION)?,
            storage.column(raw.present, raw.count, OPERATION)?,
            storage.column(raw.trips, raw.count, OPERATION)?,
            storage.column(raw.shift_offsets, offset_count, OPERATION)?,
            storage.column(raw.call_line_offsets, offset_count, OPERATION)?,
            storage.column(raw.definitions, raw.definition_count, OPERATION)?,
            storage.column(raw.qudits_by_line.data, raw.qudits_by_line.size, OPERATION)?,
            storage.table_strings(raw.strings, OPERATION)?,
        )
    };
    let shift_count = shift_offsets[offset_count - 1];
    let line_count = call_offsets[offset_count - 1];
    // SAFETY: The C header specifies the typed columns, with lengths from
    // the terminal offsets read from the same live event table above.
    let (shifts, shift_presence, call_lines) = unsafe {
        (
            storage.column(raw.shifts, shift_count, OPERATION)?,
            storage.column(raw.shift_present, shift_count, OPERATION)?,
            storage.column(raw.call_lines, line_count, OPERATION)?,
        )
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
                kind: strings.get(names[row])?.to_owned(),
                line: lines[row],
                qudit: (present & 1 != 0).then_some(qudits[row]),
                duration_cycles: (present & 4 != 0).then_some(durations[row]),
            },
            1 if names[row] == usize::MAX => EventKind::Loop { trips: trips[row] },
            2 => EventKind::Call {
                callee: strings.get(names[row])?.to_owned(),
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
                name: strings.get(definition.name)?.to_owned(),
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn root_operation_count_handles_nested_and_empty_loops() {
        let event = |kind, subtree_end| Event {
            kind,
            start_cycles: None,
            shifts: Vec::new(),
            subtree_end,
        };
        let timed = || EventKind::Timed {
            kind: "drive".to_owned(),
            line: 0,
            qudit: Some(0),
            duration_cycles: Some(16),
        };
        let table = EventTable {
            layout: EventLayout::Loops,
            root_end: 8,
            definitions: Vec::new(),
            qudits_by_line: Vec::new(),
            events: vec![
                event(timed(), 1),
                event(EventKind::Loop { trips: 2 }, 5),
                event(EventKind::Loop { trips: 3 }, 4),
                event(timed(), 4),
                event(timed(), 5),
                event(EventKind::Loop { trips: 0 }, 7),
                event(timed(), 7),
                event(timed(), 8),
            ],
        };
        assert_eq!(table.root_operation_count(), 10);
    }
}
