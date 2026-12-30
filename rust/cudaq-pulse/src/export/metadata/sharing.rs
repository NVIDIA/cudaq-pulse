// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::collections::{BTreeMap, BTreeSet};

use serde_json::{Value, json};

use super::{ON_LINE, items, visit_events};
use crate::{Error, Module, export::ExportOptions};

struct PhysicalLine {
    qudits: Vec<i64>,
    tones: usize,
}

struct Handle {
    qudit: i64,
    shared: Option<usize>,
    line: usize,
}

struct WalkHandles<'a> {
    lines: &'a [Handle],
    indices: Option<&'a BTreeMap<usize, usize>>,
}

type Arms = BTreeMap<i64, bool>;

struct Placed {
    order: usize,
    handle: usize,
    start: i64,
    end: i64,
    last: i64,
    plays: bool,
    looped: bool,
    arms: Arms,
}

type Positions<'a> = BTreeMap<(&'a str, i64), Vec<Option<usize>>>;

fn physical_lines(own: &Value) -> Result<(Positions<'_>, Vec<PhysicalLine>), Error> {
    let mut positions = BTreeMap::<(&str, i64), Vec<Option<usize>>>::new();
    let mut groups = Vec::new();
    for role in ["drive", "readout"] {
        let key = format!("{role}_lines");
        for item in items(&own["limits"][key]) {
            let mut qudits = items(&item["qudits"])
                .iter()
                .filter_map(Value::as_i64)
                .collect::<Vec<_>>();
            if let Some(dedicated) = item.as_i64().or_else(|| item["qudit"].as_i64()) {
                qudits.push(dedicated);
            }
            let group = (qudits.len() > 1 && item["broadcast"] != true).then_some(groups.len());
            for &qudit in &qudits {
                positions.entry((role, qudit)).or_default().push(group);
            }
            if group.is_some() {
                let tones = item["max_concurrent_tones"].as_u64().unwrap_or(1);
                let tones = usize::try_from(tones)
                    .map_err(|_| Error::InvalidExport("shared line tone count is too large"))?;
                groups.push(PhysicalLine { qudits, tones });
            }
        }
    }
    Ok((positions, groups))
}

fn shared_group(
    matches: Option<&[Option<usize>]>,
    place: Option<usize>,
) -> Result<Option<usize>, Error> {
    let Some([first, rest @ ..]) = matches else {
        return Ok(None);
    };
    // Dedicated lines and broadcast lines all keep their native handle.
    // A placement only matters when it selects between different groups.
    if rest.iter().all(|group| group == first) {
        return Ok(*first);
    }
    match place.and_then(|index| matches.and_then(|groups| groups.get(index))) {
        Some(group) => Ok(*group),
        None => Err(Error::InvalidExport("a named line is missing its place")),
    }
}

pub(super) fn renumber(
    module: &Module,
    program: &mut Value,
    own: &Value,
    places: &[i64],
    options: &ExportOptions<'_>,
    write_frequencies: bool,
    line_places: Option<&mut Vec<(i64, usize)>>,
) -> Result<(), Error> {
    let (positions, groups) = physical_lines(own)?;
    if groups.is_empty() {
        return Ok(());
    }

    let mut shared_lines = BTreeMap::new();
    let mut handles = Vec::new();
    let mut lines = Vec::new();
    for (index, source) in items(&program["lines"]).iter().enumerate() {
        let role = source["role"].as_str().unwrap_or_default();
        let qudit = items(&source["qudits"])
            .first()
            .and_then(Value::as_i64)
            .ok_or(Error::InvalidExport("native line has no carrier"))?;
        let shared = shared_group(
            positions.get(&(role, qudit)).map(Vec::as_slice),
            places
                .get(index)
                .and_then(|&place| usize::try_from(place).ok()),
        )?;
        let line = if let Some(group) = shared {
            if let Some(&line) = shared_lines.get(&group) {
                line
            } else {
                let line = lines.len();
                shared_lines.insert(group, line);
                let physical = &groups[group];
                let source = if role == "drive" {
                    options.drive_frequencies_hz
                } else {
                    options.readout_frequencies_hz
                };
                let mut shared = json!({"line": line, "role": role, "qudits": physical.qudits,
                                        "max_concurrent_tones": physical.tones});
                if write_frequencies {
                    let frequencies = physical
                        .qudits
                        .iter()
                        .map(|id| {
                            source.get(*id as usize).ok_or(Error::InvalidExport(
                                "native frequency table does not cover a shared line",
                            ))
                        })
                        .collect::<Result<Vec<_>, _>>()?;
                    shared["native_frequencies_hz"] = json!(frequencies);
                }
                lines.push(shared);
                line
            }
        } else {
            let line = lines.len();
            let mut source = source.clone();
            source["line"] = json!(line);
            lines.push(source);
            line
        };
        handles.push(Handle {
            qudit,
            shared,
            line,
        });
    }
    if shared_lines.is_empty() {
        return Ok(());
    }
    if let Some(places) = line_places {
        // Collapsed lines keep the placement of their first contributing handle.
        let mut next = 0;
        let mut index = 0;
        places.retain(|_| {
            let keep = handles[index].line == next;
            next += usize::from(keep);
            index += 1;
            keep
        });
    }

    let mut by_line: Vec<Vec<Placed>> = (0..groups.len()).map(|_| Vec::new()).collect();
    collect(
        items(&program["events"]),
        &WalkHandles {
            lines: &handles,
            indices: None,
        },
        &mut by_line,
        &mut 0,
        0,
        &mut Vec::new(),
    )?;
    let (slots, handle_slots) = assign_slots(module, own, &groups, &by_line)?;
    program["lines"] = Value::Array(lines);
    let mut order = 0;
    visit_events(&mut program["events"], &mut |event| {
        let kind = event["kind"].as_str().unwrap_or_default();
        if kind == "sync" {
            let mut seen = BTreeSet::new();
            let lines = items(&event["lines"])
                .iter()
                .filter_map(Value::as_u64)
                .filter_map(|i| handles.get(i as usize))
                .map(|handle| handle.line)
                .filter(|index| seen.insert(*index))
                .collect::<Vec<_>>();
            event["lines"] = json!(lines);
        } else if ON_LINE.contains(&kind)
            && let Some((index, handle)) = handle(event, &handles)
        {
            event["line"] = json!(handle.line);
            if handle.shared.is_some() {
                event["tone_slot"] = json!(slots[&order]);
                event["qudits"] = json!([handles[index].qudit]);
            }
        }
        order += 1;
    });
    for key in ["frame_state", "runtime_tones"] {
        if let Some(states) = program.get_mut(key) {
            let relined = |entry: &mut Value| {
                if let Some((index, handle)) = handle(entry, &handles) {
                    entry["line"] = json!(handle.line);
                    if handle.shared.is_some() {
                        if let Some(slot) = handle_slots.get(&index) {
                            entry["tone_slot"] = json!(slot);
                        }
                        entry["qudits"] = json!([handle.qudit]);
                    }
                }
            };
            match states {
                Value::Array(rows) => rows.iter_mut().for_each(relined),
                Value::Object(rows) => rows.values_mut().for_each(relined),
                _ => {}
            }
        }
    }
    if let Some(segments) = program["segments"].as_array_mut() {
        for segment in segments {
            if segment["opened_by"] == "wait"
                && let Some((_, handle)) = handle(segment, &handles)
            {
                segment["line"] = json!(handle.line);
            }
        }
    }
    Ok(())
}

type Slots = BTreeMap<usize, usize>;

fn assign_slots(
    module: &Module,
    own: &Value,
    groups: &[PhysicalLine],
    by_line: &[Vec<Placed>],
) -> Result<(Slots, Slots), Error> {
    // Slot zero can be reused between iterations and mutually exclusive
    // branches. Check actual concurrency before using that assignment.
    if groups.iter().zip(by_line).any(|(group, placed)| {
        let mut played = placed.iter().filter(|event| event.plays);
        group.tones == 1
            && played
                .next()
                .is_some_and(|first| played.any(|event| event.handle != first.handle))
    }) {
        module.check_export_shared_tone_capacity(&own["limits"])?;
    }
    let mut slots = BTreeMap::new();
    let mut handle_slots = BTreeMap::new();
    for (group, placed) in groups.iter().zip(by_line) {
        if placed.is_empty() {
            continue;
        }
        let mut per_handle = if group.tones == 1 {
            placed.iter().map(|p| (p.handle, 0)).collect()
        } else {
            slots_by_handle(placed, group.tones, false)
        };
        let looped = placed.iter().any(|event| event.looped);
        let by_event = if per_handle.is_empty() && !looped {
            slots_by_event(placed, group.tones, false)
        } else {
            None
        };
        if per_handle.is_empty() && by_event.is_none() {
            per_handle = slots_by_handle(placed, group.tones, true);
        }
        if !per_handle.is_empty() {
            slots.extend(
                placed
                    .iter()
                    .map(|p| (p.order, per_handle.get(&p.handle).copied().unwrap_or(0))),
            );
            handle_slots.extend(per_handle);
        } else {
            if looped {
                return Err(Error::InvalidExport(
                    "a rolled shared-line event cannot keep one tone slot across its iterations",
                ));
            }
            slots.extend(
                by_event
                    .or_else(|| slots_by_event(placed, group.tones, true))
                    .ok_or(Error::InvalidExport(
                        "no shared tone slot is available on every path",
                    ))?,
            );
        }
    }

    Ok((slots, handle_slots))
}

/// Flat events keep the logical handles and global event indices.
pub(super) fn decorate_flat(
    module: &Module,
    program: &mut Value,
    own: &Value,
) -> Result<(), Error> {
    let (positions, groups) = physical_lines(own)?;
    if groups.is_empty() {
        return Ok(());
    }
    let allocated = positions
        .values()
        .any(|matches| matches.windows(2).any(|pair| pair[0] != pair[1]))
        .then(|| module.allocated_lines())
        .transpose()?;

    let mut handles = Vec::new();
    let mut indices = BTreeMap::new();
    let lines = program["lines"]
        .as_array_mut()
        .ok_or(Error::InvalidExport("flat program has no lines"))?;
    for line in lines {
        let role = line["role"].as_str().unwrap_or_default();
        let qudit = line["qudit"]
            .as_i64()
            .ok_or(Error::InvalidExport("native line has no carrier"))?;
        let native_index = line["line"]
            .as_u64()
            .and_then(|index| usize::try_from(index).ok())
            .ok_or(Error::InvalidExport("native line has no index"))?;
        indices.insert(native_index, handles.len());
        let place = allocated
            .as_deref()
            .and_then(|lines| lines.get(native_index))
            .map(|line| line.place);
        let shared = shared_group(positions.get(&(role, qudit)).map(Vec::as_slice), place)?;
        if let Some(group) = shared {
            line["qudits"] = json!(groups[group].qudits);
            line["max_concurrent_tones"] = json!(groups[group].tones);
        }
        handles.push(Handle {
            qudit,
            shared,
            line: native_index,
        });
    }

    let mut by_line: Vec<Vec<Placed>> = (0..groups.len()).map(|_| Vec::new()).collect();
    let events = program["events"]
        .as_array_mut()
        .ok_or(Error::InvalidExport("flat program has no events"))?;
    collect(
        events,
        &WalkHandles {
            lines: &handles,
            indices: Some(&indices),
        },
        &mut by_line,
        &mut 0,
        0,
        &mut Vec::new(),
    )?;
    let (slots, handle_slots) = assign_slots(module, own, &groups, &by_line)?;
    for (position, event) in events.iter_mut().enumerate() {
        if let Some(&slot) = slots.get(&position) {
            event["tone_slot"] = json!(slot);
        }
    }
    let attach = |entry: &mut Value| {
        if let Some(slot) = entry["line"]
            .as_u64()
            .and_then(|index| usize::try_from(index).ok())
            .and_then(|index| indices.get(&index))
            .and_then(|handle| handle_slots.get(handle))
        {
            entry["tone_slot"] = json!(slot);
        }
    };
    if let Some(rows) = program.get_mut("frame_state").and_then(Value::as_array_mut) {
        rows.iter_mut().for_each(attach);
    }
    if let Some(rows) = program
        .get_mut("runtime_tones")
        .and_then(Value::as_object_mut)
    {
        rows.values_mut().for_each(attach);
    }
    Ok(())
}

fn handle<'a>(event: &Value, handles: &'a [Handle]) -> Option<(usize, &'a Handle)> {
    let index = usize::try_from(event["line"].as_u64()?).ok()?;
    handles.get(index).map(|handle| (index, handle))
}

fn collect(
    events: &[Value],
    handles: &WalkHandles<'_>,
    placed: &mut [Vec<Placed>],
    order: &mut usize,
    extra: i64,
    loops: &mut Vec<(i64, i64)>,
) -> Result<(), Error> {
    let integer = |event: &Value, key: &str| {
        event[key]
            .as_i64()
            .ok_or(Error::InvalidExport("shared line needs concrete timing"))
    };
    for event in events {
        let kind = event["kind"].as_str().unwrap_or_default();
        if kind == "loop" {
            let period = integer(event, "period_cycles")?;
            let start = integer(event, "start_cycles")?;
            let trips = integer(event, "trips")?;
            let last = (trips - 1)
                .checked_mul(period)
                .and_then(|offset| extra.checked_add(offset))
                .ok_or(Error::InvalidExport("shared loop exceeds the cycle range"))?;
            loops.push((start, start.saturating_add(period)));
            collect(items(&event["body"]), handles, placed, order, last, loops)?;
            loops.pop();
            continue;
        }
        let id = *order;
        *order += 1;
        if !ON_LINE.contains(&kind) {
            continue;
        }
        let native = event["line"]
            .as_u64()
            .and_then(|index| usize::try_from(index).ok());
        let index = native.and_then(|id| {
            handles
                .indices
                .map_or(Some(id), |map| map.get(&id).copied())
        });
        let Some((index, handle)) =
            index.and_then(|id| handles.lines.get(id).map(|handle| (id, handle)))
        else {
            continue;
        };
        let Some(group) = handle.shared else { continue };
        let start = integer(event, "start_cycles")?;
        let end = start
            .checked_add(integer(event, "duration_cycles")?)
            .ok_or(Error::InvalidExport("shared line exceeds the cycle range"))?;
        let arms = if loops.iter().all(|&(lo, hi)| lo <= start && end <= hi) {
            items(&event["conditions"])
                .iter()
                .filter_map(|row| Some((row["branch"].as_i64()?, row["arm"].as_bool()?)))
                .collect()
        } else {
            BTreeMap::new()
        };
        placed[group].push(Placed {
            order: id,
            handle: index,
            start,
            end,
            last: end.saturating_add(extra),
            plays: matches!(kind, "play" | "drive" | "readout"),
            looped: !loops.is_empty(),
            arms,
        });
    }
    Ok(())
}

fn apart(a: &Arms, b: &Arms) -> bool {
    a.iter()
        .any(|(branch, arm)| b.get(branch).is_some_and(|other| arm != other))
}

fn slots_by_handle(placed: &[Placed], count: usize, separate: bool) -> BTreeMap<usize, usize> {
    let mut spans = BTreeMap::<_, (i64, i64, Arms)>::new();
    for p in placed.iter().filter(|p| p.plays) {
        let span = spans
            .entry(p.handle)
            .or_insert_with(|| (p.start, p.last, p.arms.clone()));
        span.0 = span.0.min(p.start);
        span.1 = span.1.max(p.last);
        span.2.retain(|branch, arm| p.arms.get(branch) == Some(arm));
    }
    let mut spans = spans.into_iter().collect::<Vec<_>>();
    spans.sort_unstable_by_key(|(handle, (start, _, _))| (*start, *handle));
    let mut busy = Vec::<(i64, usize, Arms)>::new();
    let mut chosen = BTreeMap::new();
    for (handle, (start, end, arms)) in spans {
        busy.retain(|(held, _, _)| *held > start);
        let taken = busy
            .iter()
            .filter(|(_, _, other)| !(separate && apart(&arms, other)))
            .map(|(_, slot, _)| *slot)
            .collect::<BTreeSet<_>>();
        let Some(slot) = (0..count).find(|slot| !taken.contains(slot)) else {
            return BTreeMap::new();
        };
        chosen.insert(handle, slot);
        busy.push((end, slot, arms));
    }
    chosen
}

fn slots_by_event(
    placed: &[Placed],
    count: usize,
    separate: bool,
) -> Option<BTreeMap<usize, usize>> {
    let mut tones = placed.iter().filter(|p| p.plays).collect::<Vec<_>>();
    tones.sort_by_key(|p| (p.start, p.handle));
    let mut beside = Vec::<Vec<usize>>::new();
    let mut active = Vec::<usize>::new();
    for (index, tone) in tones.iter().enumerate() {
        active.retain(|&earlier| tones[earlier].end > tone.start);
        beside.push(
            active
                .iter()
                .copied()
                .filter(|&earlier| !(separate && apart(&tone.arms, &tones[earlier].arms)))
                .collect(),
        );
        active.push(index);
    }

    let mut chosen = vec![None; tones.len()];
    let mut why = vec![BTreeSet::new(); tones.len()];
    let mut budget = tones.len().saturating_mul(if separate { 64 } else { 1 });
    let mut index = 0;
    while index < tones.len() {
        budget = budget.checked_sub(1)?;
        let mut held = BTreeMap::new();
        for &earlier in &beside[index] {
            held.entry(chosen[earlier]?).or_insert(earlier);
        }
        let start = chosen[index].map_or(0, |slot| slot + 1);
        if let Some(slot) = (start..count).find(|slot| !held.contains_key(slot)) {
            chosen[index] = Some(slot);
            index += 1;
        } else {
            why[index].extend(held.values().copied());
            let mut reasons = std::mem::take(&mut why[index]);
            let back = reasons.pop_last()?;
            why[back].append(&mut reasons);
            for step in (back + 1)..=index {
                chosen[step] = None;
                why[step].clear();
            }
            index = back;
        }
    }

    let mut given = tones
        .into_iter()
        .zip(chosen)
        .filter_map(|(event, slot)| Some((event.order, slot?)))
        .collect::<BTreeMap<_, _>>();
    let mut previous = BTreeMap::new();
    let mut pending = BTreeMap::<usize, Vec<usize>>::new();
    let mut events = placed.iter().collect::<Vec<_>>();
    events.sort_unstable_by_key(|p| (p.start, p.order));
    for event in events {
        if let Some(&slot) = given.get(&event.order) {
            previous.insert(event.handle, slot);
            if let Some(waiting) = pending.remove(&event.handle) {
                given.extend(waiting.into_iter().map(|id| (id, slot)));
            }
        } else if let Some(&slot) = previous.get(&event.handle) {
            given.insert(event.order, slot);
        } else {
            pending.entry(event.handle).or_default().push(event.order);
        }
    }
    given.extend(pending.into_values().flatten().map(|id| (id, 0)));
    Some(given)
}
