// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::mem;

use cudaq_pulse_sys as sys;

use super::{Buffer, Module, check_status};
use crate::Error;

mod display;

/// An owned timing snapshot of a scheduled program.
///
/// Display reports whether the timing is exact and how many breaks it has.
#[derive(Clone, Debug, Eq, PartialEq)]
#[doc = include_str!("../python_links/Timing.md")]
pub struct Timing {
    /// Control lines in native event-table order.
    pub lines: Vec<TimingLine>,
    /// Points where a runtime wait can change the schedule, in program order.
    pub breaks: Vec<TimingBreak>,
    /// Timing for each counted loop retained in the module.
    pub loops: Vec<LoopTiming>,
    /// Answer reservations grouped by classical function, in first-call order.
    pub reserved: Vec<ReservedAnswer>,
}

impl Timing {
    /// Whether timing stays fixed while the program runs.
    #[doc = include_str!("../python_links/Timing/exact.md")]
    pub fn exact(&self) -> bool {
        self.breaks.is_empty()
    }

    /// The last scheduled end on any control line.
    pub fn scheduled_line_end_cycles(&self) -> i64 {
        self.lines
            .iter()
            .filter_map(|line| line.end_cycles)
            .max()
            .unwrap_or(0)
    }

    pub(crate) fn latest_end_cycles(&self, scheduled: i64) -> Result<Option<i64>, Error> {
        let mut ends: Vec<_> = self
            .lines
            .iter()
            .map(|line| line.end_cycles.unwrap_or(-1))
            .collect();
        for point in &self.breaks {
            let Some(maximum) = point.max_duration_cycles else {
                return Ok(None);
            };
            let delay = maximum
                .checked_sub(point.min_duration_cycles)
                .and_then(|shift| shift.checked_mul(point.trips))
                .filter(|&shift| shift >= 0)
                .ok_or_else(|| invalid(TIMING, "invalid cumulative timing shift"))?;
            for &line in &point.moved_lines {
                let end = usize::try_from(line)
                    .ok()
                    .and_then(|index| ends.get_mut(index))
                    .ok_or_else(|| invalid(TIMING, "shifted line is outside the timing table"))?;
                *end = end
                    .checked_add(delay)
                    .ok_or_else(|| invalid(TIMING, "latest end overflows"))?;
            }
        }
        Ok(Some(ends.into_iter().max().unwrap_or(0).max(scheduled)))
    }
}

/// One control line in the native event-table order.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct TimingLine {
    /// Role of the line, such as `"drive"` or `"readout"`.
    pub role: String,
    /// Qudit bound to the line, when available.
    pub qudit: Option<i64>,
    /// Last scheduled end cycle of a timed operation on the line, when present.
    pub end_cycles: Option<i64>,
}

/// A variable wait or blocking answer that can move part of the schedule.
#[derive(Clone, Debug, Eq, PartialEq)]
#[doc = include_str!("../python_links/TimingBreak.md")]
pub struct TimingBreak {
    /// Break kind. A variable wait uses `"wait"` and a blocking answer uses `"answer"`.
    #[doc = include_str!("../python_links/TimingBreak/cause.md")]
    pub cause: String,
    /// Source site recorded by the kernel, when supplied.
    pub site: Option<i64>,
    /// A control line for a wait or a controller link for an answer.
    pub line_or_link: Option<i64>,
    /// Classical function that supplies the answer, when identified.
    #[doc = include_str!("../python_links/TimingBreak/function.md")]
    pub function: String,
    /// Minimum duration of the wait in cycles.
    pub min_duration_cycles: i64,
    /// Maximum duration of the wait in cycles, or `None` when unbounded.
    pub max_duration_cycles: Option<i64>,
    /// Number of executions of this point, including repetitions in surrounding loops.
    pub trips: i64,
    /// First scheduled start of the point in cycles, when available.
    #[doc = include_str!("../python_links/TimingBreak/first_start_cycles.md")]
    pub first_start_cycles: Option<i64>,
    /// Control-line indices on the timeline that waits at this point.
    #[doc = include_str!("../python_links/TimingBreak/held_lines.md")]
    pub held_lines: Vec<i64>,
    /// Control-line indices whose subsequent timed operations retain their placement.
    pub free_lines: Vec<i64>,
    /// Held line indices whose scheduled ends move if the wait takes longer.
    pub moved_lines: Vec<i64>,
}

/// The timing of a counted loop retained in the module.
#[derive(Clone, Debug, Eq, PartialEq)]
#[doc = include_str!("../python_links/LoopTiming.md")]
pub struct LoopTiming {
    /// Number of rounds, when known.
    #[doc = include_str!("../python_links/LoopTiming/trips.md")]
    pub trips: Option<i64>,
    /// Period stated by the kernel.
    #[doc = include_str!("../python_links/LoopTiming/period_cycles.md")]
    pub period_cycles: Option<i64>,
    /// Scheduled start of the first round in cycles, when available.
    pub first_start_cycles: Option<i64>,
    /// Period between successive rounds in the scheduled program.
    pub repeated_period_cycles: Option<i64>,
    /// The longest one round holds a line.
    #[doc = include_str!("../python_links/LoopTiming/held_cycles.md")]
    pub held_cycles: i64,
    /// Index of the enclosing loop in `Timing::loops`.
    pub parent: Option<usize>,
    /// Source file recorded for the loop, when available.
    #[doc = include_str!("../python_links/LoopTiming/source_file.md")]
    pub source_file: Option<String>,
    /// One-based source line recorded for the loop, when available.
    #[doc = include_str!("../python_links/LoopTiming/source_line.md")]
    pub source_line: Option<u32>,
}

/// Time reserved by the scheduler between submission and receipt of an answer.
#[derive(Clone, Debug, Eq, PartialEq)]
#[doc = include_str!("../python_links/ReservedAnswer.md")]
pub struct ReservedAnswer {
    /// Name of the classical function.
    #[doc = include_str!("../python_links/ReservedAnswer/function.md")]
    pub function: String,
    /// Number of scheduled calls to the function, including loop repetitions.
    #[doc = include_str!("../python_links/ReservedAnswer/calls.md")]
    pub calls: i64,
    /// Longest reservation from the submission start to the answer due cycle.
    #[doc = include_str!("../python_links/ReservedAnswer/cycles.md")]
    pub cycles: i64,
}

/// A part of the runtime schedule opened by a timing break.
#[derive(Clone, Debug, Eq, PartialEq)]
#[doc = include_str!("../python_links/Segment.md")]
pub struct Segment {
    /// Index in the schedule's segment table, starting with the initial segment.
    #[doc = include_str!("../python_links/Segment/index.md")]
    pub index: usize,
    /// Boundary kind, one of `"start"`, `"wait"`, or `"answer"`.
    #[doc = include_str!("../python_links/Segment/opened_by.md")]
    pub opened_by: String,
    /// Control-line or link index associated with the segment boundary.
    #[doc = include_str!("../python_links/Segment/line_or_link.md")]
    pub line_or_link: Option<i64>,
    /// Start cycle with all preceding waits at their shortest durations.
    #[doc = include_str!("../python_links/Segment/start_cycles.md")]
    pub start_cycles: i64,
    /// Minimum shift from the scheduled start in cycles.
    #[doc = include_str!("../python_links/Segment/min_shift_cycles.md")]
    pub min_shift_cycles: i64,
    /// Maximum cumulative shift from the scheduled start in cycles, when bounded.
    #[doc = include_str!("../python_links/Segment/max_shift_cycles.md")]
    pub max_shift_cycles: Option<i64>,
    /// Index of the preceding segment on this timeline, when present.
    pub previous: Option<usize>,
}

/// One retained loop enclosing an acquisition.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct AcquisitionRound {
    /// The number of times the loop runs.
    pub trips: i64,
    /// The change in the window end between successive rounds, in cycles.
    pub shift_cycles: Option<i64>,
}

/// An acquisition as placed in the first round of its surrounding loops.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct AcquisitionWindow {
    /// The physical qudit, when bound to the probe's readout line.
    pub qudit: Option<i64>,
    /// End of the window in program cycles before loop shifts.
    pub end_cycles: i64,
    /// Retained loops surrounding the window, outermost first.
    pub rounds: Vec<AcquisitionRound>,
}

impl AcquisitionWindow {
    pub(crate) fn latest_end_cycles(&self) -> Result<i64, Error> {
        self.rounds
            .iter()
            .filter_map(|round| {
                let shift = round.shift_cycles.filter(|shift| *shift > 0)?;
                Some((round.trips - 1, shift))
            })
            .try_fold(self.end_cycles, |end, (repeats, shift)| {
                repeats
                    .checked_mul(shift)
                    .and_then(|delta| end.checked_add(delta))
            })
            .ok_or_else(|| Error::InvalidShotTiming("acquisition cycle count overflows".into()))
    }
}

const ACQUISITIONS: &str = "read module acquisition windows";
const TIMING: &str = "read module timing";
const SEGMENTS: &str = "read module segments";

fn invalid(operation: &'static str, reason: &'static str) -> Error {
    Error::InvalidNativeOutput { operation, reason }
}

fn nonnegative(value: i64) -> Option<i64> {
    (value >= 0).then_some(value)
}

fn indices(values: &[i64], range: sys::cqp_walk_range) -> Result<Vec<i64>, Error> {
    let end = range
        .begin
        .checked_add(range.count)
        .ok_or_else(|| invalid(TIMING, "line range overflows"))?;
    values
        .get(range.begin..end)
        .map(<[i64]>::to_vec)
        .ok_or_else(|| invalid(TIMING, "line range outside the table"))
}

impl Module {
    /// Return the latest scheduled end across all paths, in program cycles.
    pub fn duration_cycles(&self) -> Result<i64, Error> {
        let mut cycles = -1;
        // SAFETY: self owns the module and cycles is a writable output.
        check_status(unsafe { sys::cqp_module_duration_cycles(self.raw.as_ptr(), &mut cycles) })?;
        nonnegative(cycles).ok_or_else(|| invalid("read program duration", "negative cycle count"))
    }

    /// Read each scheduled acquisition once, including its surrounding loops.
    pub fn acquisition_windows(&self) -> Result<Vec<AcquisitionWindow>, Error> {
        // SAFETY: The C table has only integers and nullable raw pointers.
        let mut raw: sys::cqp_acquisition_window_table = unsafe { mem::zeroed() };
        raw.size = mem::size_of::<sys::cqp_acquisition_window_table>();
        // SAFETY: self owns the live module and raw is a writable sized output.
        let status = unsafe { sys::cqp_module_acquisition_windows(self.raw.as_ptr(), &mut raw) };
        let storage = Buffer(raw.storage);
        check_status(status)?;
        // SAFETY: The columns refer to initialized values in the owned buffer.
        let (windows, rounds) = unsafe {
            (
                storage.column(raw.windows, raw.window_count, ACQUISITIONS)?,
                storage.column(raw.rounds, raw.round_count, ACQUISITIONS)?,
            )
        };
        windows
            .iter()
            .map(|window| {
                let begin = window.rounds.begin;
                let rounds = begin
                    .checked_add(window.rounds.count)
                    .and_then(|end| rounds.get(begin..end))
                    .ok_or_else(|| invalid(ACQUISITIONS, "loop range outside the table"))?;
                let rounds = rounds
                    .iter()
                    .map(|round| {
                        if round.trips < 0 || round.has_shift > 1 {
                            return Err(invalid(ACQUISITIONS, "invalid loop record"));
                        }
                        Ok(AcquisitionRound {
                            trips: round.trips,
                            shift_cycles: (round.has_shift == 1).then_some(round.shift),
                        })
                    })
                    .collect::<Result<_, Error>>()?;
                Ok(AcquisitionWindow {
                    qudit: nonnegative(window.qudit),
                    end_cycles: window.end,
                    rounds,
                })
            })
            .collect()
    }

    /// Copy the native timing table, including retained loops and timing breaks.
    pub fn timing(&self) -> Result<Timing, Error> {
        // SAFETY: All members of the C record are integer values or nullable
        // raw pointers. The initialized size tells the C API how much to write.
        let mut raw: sys::cqp_timing_table = unsafe { mem::zeroed() };
        raw.size = mem::size_of::<sys::cqp_timing_table>();
        // SAFETY: self owns the module and raw is a writable sized output.
        let status = unsafe { sys::cqp_module_timing(self.raw.as_ptr(), &mut raw) };
        let storage = Buffer(raw.storage);
        check_status(status)?;

        // SAFETY: A successful call gives these typed views into storage.
        let (strings, lines, breaks, loops, reserved, line_lists) = unsafe {
            (
                storage.table_strings(raw.strings, TIMING)?,
                storage.column(raw.lines, raw.line_count, TIMING)?,
                storage.column(raw.breaks, raw.break_count, TIMING)?,
                storage.column(raw.loops, raw.loop_count, TIMING)?,
                storage.column(raw.reserved, raw.reserved_count, TIMING)?,
                storage.column(raw.line_lists.data, raw.line_lists.size, TIMING)?,
            )
        };
        let lines = lines
            .iter()
            .map(|line| {
                Ok(TimingLine {
                    role: strings.get(line.role)?.to_owned(),
                    qudit: nonnegative(line.qudit),
                    end_cycles: nonnegative(line.latest_end),
                })
            })
            .collect::<Result<_, Error>>()?;
        let breaks = breaks
            .iter()
            .map(|point| {
                Ok(TimingBreak {
                    cause: strings.get(point.kind)?.to_owned(),
                    site: nonnegative(point.site),
                    line_or_link: nonnegative(point.line_or_link),
                    function: strings.get(point.function)?.to_owned(),
                    min_duration_cycles: point.lowest,
                    max_duration_cycles: nonnegative(point.highest),
                    trips: point.trips,
                    first_start_cycles: nonnegative(point.first_start),
                    held_lines: indices(line_lists, point.held)?,
                    free_lines: indices(line_lists, point.free)?,
                    moved_lines: indices(line_lists, point.moved)?,
                })
            })
            .collect::<Result<_, Error>>()?;
        let loops = loops
            .iter()
            .map(|row| {
                let file = strings.get(row.source)?;
                let source_line = u32::try_from(row.source_line)
                    .ok()
                    .filter(|&line| line > 0 && !file.is_empty() && file != "-");
                Ok(LoopTiming {
                    trips: nonnegative(row.trips),
                    period_cycles: (row.stated_period != 0).then_some(row.stated_period),
                    first_start_cycles: nonnegative(row.first_start),
                    repeated_period_cycles: (row.repeated_period != 0)
                        .then_some(row.repeated_period),
                    held_cycles: row.span,
                    parent: usize::try_from(row.parent).ok(),
                    source_file: source_line.map(|_| file.to_owned()),
                    source_line,
                })
            })
            .collect::<Result<_, Error>>()?;
        let reserved = reserved
            .iter()
            .map(|row| {
                Ok(ReservedAnswer {
                    function: strings.get(row.function)?.to_owned(),
                    calls: row.calls,
                    cycles: row.cycles,
                })
            })
            .collect::<Result<_, Error>>()?;
        Ok(Timing {
            lines,
            breaks,
            loops,
            reserved,
        })
    }

    /// Return the initial segment and each segment opened by a timing break.
    /// The native segment walk supports programs with individual control lines.
    pub fn segments(&self) -> Result<Vec<Segment>, Error> {
        // SAFETY: The C record consists of integers and nullable pointers.
        let mut raw: sys::cqp_segment_table = unsafe { mem::zeroed() };
        raw.size = mem::size_of::<sys::cqp_segment_table>();
        // SAFETY: self owns the module and raw is a writable sized output.
        let status = unsafe { sys::cqp_module_segments(self.raw.as_ptr(), &mut raw) };
        let storage = Buffer(raw.storage);
        check_status(status)?;

        // SAFETY: A successful call gives these typed views into storage.
        let (strings, rows) = unsafe {
            (
                storage.table_strings(raw.strings, SEGMENTS)?,
                storage.column(raw.segments, raw.count, SEGMENTS)?,
            )
        };
        let mut segments = vec![Segment {
            index: 0,
            opened_by: "start".to_owned(),
            line_or_link: None,
            start_cycles: 0,
            min_shift_cycles: 0,
            max_shift_cycles: Some(0),
            previous: None,
        }];
        for row in rows {
            let previous = usize::try_from(row.previous)
                .ok()
                .filter(|&index| index < segments.len())
                .ok_or_else(|| invalid(SEGMENTS, "invalid segment predecessor"))?;
            let max_shift_cycles = match (
                segments[previous].max_shift_cycles,
                nonnegative(row.highest),
            ) {
                (Some(parent), Some(highest)) => {
                    let shift = highest
                        .checked_sub(row.lowest)
                        .and_then(|difference| parent.checked_add(difference))
                        .ok_or_else(|| invalid(SEGMENTS, "segment shift overflows"))?;
                    Some(shift)
                }
                _ => None,
            };
            let start_cycles = row
                .start
                .checked_add(row.lowest)
                .ok_or_else(|| invalid(SEGMENTS, "segment start overflows"))?;
            segments.push(Segment {
                index: segments.len(),
                opened_by: strings.get(row.kind)?.to_owned(),
                line_or_link: nonnegative(row.line_or_link),
                start_cycles,
                min_shift_cycles: 0,
                max_shift_cycles,
                previous: Some(previous),
            });
        }
        Ok(segments)
    }
}
