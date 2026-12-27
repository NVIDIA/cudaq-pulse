// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{mem, ops::Range};

use cudaq_pulse_sys as sys;

use super::{Buffer, Module, check_status};
use crate::Error;

/// Role of an allocated channel in the scheduled site tree.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SiteLineRole {
    /// A drive channel for a physical carrier.
    Drive,
    /// A readout channel for a physical carrier.
    Readout,
    /// A coupling channel for a physical carrier.
    Coupling,
    /// A channel that moves carriers between sites.
    Move,
}

/// One physical line in the site tree. A coupling has one line entry per qudit.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SiteLine {
    /// How the line is used.
    pub role: SiteLineRole,
    /// Bound qudit, or the move channel index for a move line.
    pub carrier: Option<i64>,
}

/// Payload of a scheduled site.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum SiteKind {
    /// A drive, readout, wait or tone update.
    Timed,
    /// A synchronization and the line indices that meet there.
    Sync(Vec<Option<usize>>),
    /// A blocking classical reply boundary.
    Barrier,
    /// A counted loop with its trip count and body in the site table.
    Loop {
        /// Number of iterations.
        trips: i64,
        /// Range of site table entries in the loop body.
        body: Range<usize>,
    },
    /// A conditional region with the two arms in the site table.
    Branch {
        /// Range of entries in the true arm.
        then_arm: Range<usize>,
        /// Range of entries in the false arm.
        else_arm: Range<usize>,
    },
    /// A move with its carriers and the source and destination sites.
    Move {
        /// Physical carrier IDs of the moved carriers, when known.
        qudits: Vec<Option<i64>>,
        /// Source site index for each moved carrier, when known.
        from_sites: Vec<Option<i64>>,
        /// Destination site index for each moved carrier, when known.
        to_sites: Vec<Option<i64>>,
    },
}

/// An operation in a scheduled site tree. Times are in program cycles.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Site {
    /// Kind and structural information.
    pub kind: SiteKind,
    /// Pulse operation name.
    pub operation: String,
    /// Stable source site when the packed input numbered the operation.
    pub number: Option<i64>,
    /// Index of the line on which it plays.
    pub line: Option<usize>,
    /// Index of the line whose tone it uses or updates.
    pub tone: Option<usize>,
    /// Start in the first iteration of the enclosing loops.
    pub start_cycles: Option<i64>,
    /// Length in program cycles if the schedule supplies one.
    pub duration_cycles: Option<i64>,
    /// Shift per iteration of each enclosing loop, outermost first.
    pub shifts: Vec<Option<i64>>,
    /// Whether the operation's length is resolved during execution.
    pub variable: bool,
    /// Index immediately after this node and its children.
    pub subtree_end: usize,
}

/// An owned site table in preorder. Its lines and operations outlive the module.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SiteTree {
    /// Lines referenced by the operations in this tree.
    pub lines: Vec<SiteLine>,
    /// Scheduled operations in preorder, including nested sites.
    pub sites: Vec<Site>,
}

/// Scheduled sites for a backend, with a known frequency or phase amount on
/// each tone update. The amount is absent for other sites and unknown values.
#[derive(Clone, Debug, PartialEq)]
pub struct BackendTree {
    /// The underlying site tree with line and timing information.
    pub sites: SiteTree,
    /// One optional tone amount per site, in hertz for frequency and radians for phase.
    pub tone_amounts: Vec<Option<f64>>,
}

const OPERATION: &str = "read scheduled site tree";

fn invalid(reason: &'static str) -> Error {
    Error::InvalidNativeOutput {
        operation: OPERATION,
        reason,
    }
}

fn range<T>(column: &[T], range: sys::cqp_walk_range) -> Result<&[T], Error> {
    let end = range
        .begin
        .checked_add(range.count)
        .ok_or_else(|| invalid("site column range overflows"))?;
    column
        .get(range.begin..end)
        .ok_or_else(|| invalid("site column range is outside its allocation"))
}

fn line_index(value: i64, count: usize) -> Result<Option<usize>, Error> {
    if value == -1 {
        return Ok(None);
    }
    usize::try_from(value)
        .ok()
        .filter(|&index| index < count)
        .map(Some)
        .ok_or_else(|| invalid("site references an invalid line"))
}

fn indices(values: &[i64]) -> Vec<Option<i64>> {
    values
        .iter()
        .map(|&value| (value >= 0).then_some(value))
        .collect()
}

impl Module {
    /// Read scheduled source sites with loops and branch arms preserved.
    /// Expand retained calibration calls before requesting a site tree.
    pub fn site_tree(&self) -> Result<SiteTree, Error> {
        // SAFETY: The C view consists of integer and nullable pointer fields.
        let mut raw: sys::cqp_site_table = unsafe { mem::zeroed() };
        raw.size = mem::size_of::<sys::cqp_site_table>();
        // SAFETY: The module is live and raw is a writable, sized view.
        let status = unsafe { sys::cqp_module_site_tree(self.raw.as_ptr(), &mut raw) };
        let storage = Buffer(raw.storage);
        check_status(status)?;
        copy_tree(&raw, &storage)
    }

    /// Read the scheduled sites and known tone changes. The tree keeps loops
    /// rolled and branch arms distinct. It requires calls to be expanded.
    pub fn backend_tree(&self) -> Result<BackendTree, Error> {
        // SAFETY: The view consists of scalars and pointers and can be zeroed.
        let mut raw: sys::cqp_site_tone_table = unsafe { mem::zeroed() };
        raw.size = mem::size_of::<sys::cqp_site_tone_table>();
        // SAFETY: The module is live and the view is sized and writable.
        let status = unsafe { sys::cqp_module_site_tree_with_tones(self.raw.as_ptr(), &mut raw) };
        let storage = Buffer(raw.sites.storage);
        check_status(status)?;
        let sites = copy_tree(&raw.sites, &storage)?;
        // SAFETY: The ABI supplies one amount per site in the same owned buffer.
        let amounts = unsafe { storage.column(raw.tone_amounts, raw.sites.row_count, OPERATION)? };
        let tone_amounts = amounts
            .iter()
            .map(|&value| (!value.is_nan()).then_some(value))
            .collect();
        Ok(BackendTree {
            sites,
            tone_amounts,
        })
    }
}

fn copy_tree(raw: &sys::cqp_site_table, storage: &Buffer) -> Result<SiteTree, Error> {
    // SAFETY: The native header associates each pointer with the initialized
    // column length supplied here, all inside the same owned buffer.
    let (lines, rows, shifts, presence, operands, strings) = unsafe {
        (
            storage.column(raw.lines, raw.line_count, OPERATION)?,
            storage.column(raw.rows, raw.row_count, OPERATION)?,
            storage.column(raw.shifts.data, raw.shifts.size, OPERATION)?,
            storage.column(raw.shift_present, raw.shifts.size, OPERATION)?,
            storage.column(raw.operands.data, raw.operands.size, OPERATION)?,
            storage.table_strings(raw.strings, OPERATION)?,
        )
    };
    let lines = lines
        .iter()
        .map(|line| {
            let role = match line.role {
                0 => SiteLineRole::Drive,
                1 => SiteLineRole::Readout,
                2 => SiteLineRole::Coupling,
                3 => SiteLineRole::Move,
                _ => return Err(invalid("unknown site line role")),
            };
            Ok(SiteLine {
                role,
                carrier: (line.carrier >= 0).then_some(line.carrier),
            })
        })
        .collect::<Result<Vec<_>, Error>>()?;

    let mut sites = Vec::with_capacity(rows.len());
    for (index, row) in rows.iter().enumerate() {
        let next = index + 1;
        if !(next <= row.body_end
            && row.body_end <= row.subtree_end
            && row.subtree_end <= rows.len())
        {
            return Err(invalid("invalid child range in site tree"));
        }
        let kind = match row.kind {
            0 if row.subtree_end == next => SiteKind::Timed,
            1 if row.subtree_end == next => SiteKind::Sync(
                range(operands, row.operands)?
                    .iter()
                    .map(|&line| line_index(line, lines.len()))
                    .collect::<Result<_, _>>()?,
            ),
            2 if row.subtree_end == next => SiteKind::Barrier,
            3 if row.trips >= 0 && row.body_end == row.subtree_end => SiteKind::Loop {
                trips: row.trips,
                body: next..row.body_end,
            },
            4 => SiteKind::Branch {
                then_arm: next..row.body_end,
                else_arm: row.body_end..row.subtree_end,
            },
            5 if row.subtree_end == next => SiteKind::Move {
                qudits: indices(range(operands, row.operands)?),
                from_sites: indices(range(operands, row.from_sites)?),
                to_sites: indices(range(operands, row.to_sites)?),
            },
            _ => return Err(invalid("invalid site node")),
        };
        let shifts = range(shifts, row.shifts)?
            .iter()
            .zip(range(presence, row.shifts)?)
            .map(|(&shift, &found)| (found != 0).then_some(shift))
            .collect();
        sites.push(Site {
            kind,
            operation: strings.get(row.operation)?.to_owned(),
            number: (row.flags & 1 != 0).then_some(row.site),
            line: line_index(row.line, lines.len())?,
            tone: line_index(row.tone, lines.len())?,
            start_cycles: (row.flags & 2 != 0).then_some(row.start),
            duration_cycles: (row.flags & 4 != 0).then_some(row.duration),
            shifts,
            variable: row.flags & 8 != 0,
            subtree_end: row.subtree_end,
        });
    }
    Ok(SiteTree { lines, sites })
}
