// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::collections::{BTreeMap, BTreeSet};

use serde_json::Value;

use crate::backends::{Backend, FlatProgram};
use crate::export::ExportOptions;
use crate::formatting::PythonString;
use crate::{Error, Scheduled, target::line_carriers};

const LINE_ROLES: [(&str, &str); 3] = [
    ("drive", "drive_lines"),
    ("readout", "readout_lines"),
    ("coupling", "coupling_lines"),
];

pub(super) struct PhysicalLine<'a> {
    pub(super) role: &'a str,
    pub(super) index: usize,
    record: &'a Value,
    pub(super) limit: u64,
}

impl PhysicalLine<'_> {
    pub(super) fn label(&self) -> String {
        let role = self.role;
        if let Some(name) = self.record["name"].as_str() {
            return format!("{role} line {}", PythonString(name));
        }
        let qudits = line_carriers(self.record)
            .map(|qudit| qudit.to_string())
            .collect::<Vec<_>>();
        match qudits.as_slice() {
            [only] => format!("{role} line of qudit {only}"),
            _ => format!("{role} line of qudits {}", qudits.join(", ")),
        }
    }
}

pub(super) fn physical_limit<'a>(
    role: &'a str,
    carriers: &[i64],
    limits: &'a Value,
    place: Option<usize>,
) -> Option<PhysicalLine<'a>> {
    let &(_, field) = LINE_ROLES.iter().find(|(name, _)| *name == role)?;
    let mut matching = limits[field]
        .as_array()?
        .iter()
        .enumerate()
        .filter(|(_, item)| {
            if role == "coupling" {
                let qudits = line_carriers(item).collect::<Vec<_>>();
                qudits.len() == carriers.len()
                    && qudits.iter().all(|qudit| carriers.contains(qudit))
            } else {
                carriers
                    .first()
                    .is_some_and(|carrier| line_carriers(item).any(|qudit| qudit == *carrier))
            }
        });
    let (index, record) = if let Some(place) = place.filter(|_| role != "coupling") {
        matching.nth(place)
    } else {
        matching.min_by_key(|(_, item)| item["name"].is_string())
    }?;
    let limit = record["max_instructions"]
        .as_u64()
        .or_else(|| limits["max_line_instructions"][role].as_u64())?;
    if limit == 0 {
        return None;
    }
    Some(PhysicalLine {
        role,
        index,
        record,
        limit,
    })
}

pub(super) fn has_named_outputs(limits: &Value) -> bool {
    ["drive_lines", "readout_lines"].into_iter().any(|field| {
        limits[field]
            .as_array()
            .is_some_and(|lines| lines.iter().any(|line| line["name"].is_string()))
    })
}

pub(super) fn has_instruction_limits(limits: &Value) -> bool {
    LINE_ROLES.into_iter().any(|(role, field)| {
        limits["max_line_instructions"][role].is_u64()
            || limits[field]
                .as_array()
                .is_some_and(|lines| lines.iter().any(|line| line["max_instructions"].is_u64()))
    })
}

#[derive(Default)]
pub(super) struct InstructionBudget {
    pub(super) violations: Vec<String>,
    pub(super) least: u64,
}

pub(super) fn backend_budget(
    scheduled: &Scheduled,
    controller: usize,
    backend: &impl Backend,
) -> Result<Option<InstructionBudget>, Error> {
    let target = scheduled.target();
    let controllers = target.export_control_system()["controllers"]
        .as_array()
        .map(Vec::as_slice)
        .unwrap_or_default();
    let Some(row) = controllers.get(controller) else {
        return Err(Error::IndexOutOfRange(format!(
            "controller {controller} is out of range for {} controllers",
            controllers.len()
        )));
    };
    let limits = &row["limits"];
    if !has_instruction_limits(limits) {
        return Ok(None);
    }
    let partition = (controllers.len() > 1).then_some(controller);
    let bytes = scheduled.export_v1(&ExportOptions::new("", target), partition)?;
    let backend_failure = |error| {
        Error::InvalidBackendInstructionCounts(format!(
            "backend {}: count_instructions(): {error}",
            PythonString(backend.name())
        ))
    };
    let program = FlatProgram::from_bytes(&bytes).map_err(backend_failure)?;
    let allocated = has_named_outputs(limits)
        .then(|| scheduled.module.allocated_lines())
        .transpose()?;
    let mut limited = Vec::new();
    for line in &program.lines {
        let mut carriers = line
            .qudits
            .as_deref()
            .filter(|qudits| !qudits.is_empty())
            .unwrap_or(std::slice::from_ref(&line.qudit));
        let place = if let Some(allocated) = &allocated {
            let origin = usize::try_from(line.line)
                .ok()
                .and_then(|index| allocated.get(index))
                .ok_or(Error::InvalidExport("native line has no placement"))?;
            if line.role != "coupling" {
                carriers = std::slice::from_ref(&line.qudit);
            }
            Some(origin.place)
        } else {
            None
        };
        if let Some(physical) = physical_limit(&line.role, carriers, limits, place) {
            limited.push((line.line, physical));
        }
    }
    if limited.is_empty() {
        return Ok(None);
    }
    let Some(reported) = backend
        .count_instructions(&program)
        .map_err(backend_failure)?
    else {
        return Ok(None);
    };
    let partition_ids = partition.map(|_| {
        program
            .lines
            .iter()
            .map(|line| line.line)
            .collect::<BTreeSet<_>>()
    });
    if let Some(line) = reported.keys().find(|&&line| {
        partition_ids.as_ref().map_or_else(
            || usize::try_from(line).map_or(true, |line| line >= program.lines.len()),
            |ids| !ids.contains(&line),
        )
    }) {
        return Err(Error::InvalidBackendInstructionCounts(format!(
            "backend {}: count_instructions() counts line {line}, and the program has {} lines",
            PythonString(backend.name()),
            program.lines.len()
        )));
    }

    let mut physical = BTreeMap::new();
    for (line, limit) in limited {
        let count = reported.get(&line).copied().unwrap_or(0);
        let (_, total) = physical
            .entry((limit.role, limit.index))
            .or_insert((limit, 0u64));
        *total = total.checked_add(count).ok_or_else(|| {
            Error::InvalidBackendInstructionCounts(format!(
                "backend {}: count_instructions() total overflows a physical line",
                PythonString(backend.name())
            ))
        })?;
    }
    let mut budget = InstructionBudget::default();
    for (line, count) in physical.into_values() {
        budget.least = budget.least.max(count.div_ceil(line.limit));
        if count > line.limit {
            budget.violations.push(format!(
                "{}: {count} instructions, as backend {} counts them; the line holds at most {}",
                line.label(),
                PythonString(backend.name()),
                line.limit
            ));
        }
    }
    Ok(Some(budget))
}
