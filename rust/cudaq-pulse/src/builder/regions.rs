// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::collections::BTreeSet;

use super::{
    BuildError, BuildResult, Condition, ConditionKind, Duration, KernelBuilder, Line, LineKind,
    Measurement, Tone, word,
};
use crate::packed_schema as packed;

/// Scheduling policy for the body of a recorded block.
#[derive(Clone, Copy, Debug)]
pub enum BlockPolicy {
    /// Place each operation at its earliest allowed cycle.
    Asap,
    /// Place each operation as late as dependencies and the block duration allow.
    Alap,
}

/// The value of a condition that triggers a recorded loop exit.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ExitWhen {
    /// Leave when the condition is true.
    True,
    /// Leave when the condition is false.
    False,
}

/// How a counted loop handles its remaining time when an exit triggers.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum LoopExit {
    /// Finish the loop at the exit point.
    Leave,
    /// Idle through the remaining scheduled budget of the loop.
    RunOut,
}

/// A distinct name for an existing condition at a recorded loop boundary.
pub struct StandInCondition {
    alias: Condition,
    original: Condition,
}

impl StandInCondition {
    /// Return the condition under its temporary name for use at the loop boundary.
    pub fn condition(&self) -> Condition {
        self.alias
    }
}

pub(super) struct LoopState {
    pub(super) scope: usize,
    period: bool,
    leave: Option<(i64, Snapshot)>,
}

#[derive(Clone, Copy, Eq, PartialEq, Ord, PartialOrd)]
pub(super) enum Location {
    Line(usize),
    Tone(usize),
}

struct Snapshot {
    lines: Vec<i64>,
    tones: Vec<i64>,
}

#[derive(Clone, Copy)]
struct LoopCarry {
    before: i64,
    yielded: i64,
    kind: ConditionKind,
    position: usize,
}

impl Snapshot {
    fn id(&self, location: Location) -> i64 {
        match location {
            Location::Line(index) => self.lines[index],
            Location::Tone(index) => self.tones[index],
        }
    }
}

impl KernelBuilder<'_> {
    /// Give a condition a distinct name before a counted loop can rebind it.
    #[track_caller]
    pub fn stand_in_condition(
        &mut self,
        condition: impl Into<Condition>,
    ) -> BuildResult<StandInCondition> {
        let original = condition.into();
        let input = self.condition_id(original)?;
        let id = self.reserve(1)?;
        self.emit(packed::write_stand_in, &[0, input, id], 0)?;
        let alias = Condition {
            value: self.value(id),
            kind: original.kind,
            stand_in: true,
        };
        self.stand_ins.insert(id);
        Ok(StandInCondition { alias, original })
    }

    /// Resolve a temporary loop name after its last use.
    #[track_caller]
    pub fn serve_condition_stand_in(
        &mut self,
        stand_in: StandInCondition,
        twin: Option<Condition>,
    ) -> BuildResult<Condition> {
        let alias = self.condition_id(stand_in.alias)?;
        self.condition_id(stand_in.original)?;
        if twin.is_some_and(|value| value.kind != stand_in.alias.kind) {
            return Err(BuildError::InvalidInput(
                "a condition name and its twin must have the same type",
            ));
        }
        let target = twin
            .map(|value| self.condition_id(value))
            .transpose()?
            .unwrap_or(alias);
        self.emit(packed::write_stand_in, &[1, alias, target], 0)?;
        self.stand_ins.remove(&alias);
        Ok(stand_in.original)
    }

    /// Set a line's Python source name for exact carried-state ordering when porting a kernel.
    /// Unnamed states keep their acquisition order after the named states.
    #[track_caller]
    pub fn name_line<'line>(
        &mut self,
        line: impl Into<Line<'line>>,
        name: impl Into<String>,
    ) -> BuildResult<()> {
        let key = line.into().key();
        let state = self.line_state(key)?;
        let name = name.into();
        if let (LineKind::Qudit(..), Some(tone)) = (state.kind, state.tone) {
            self.carried_names
                .insert(Location::Tone(tone), format!("{name}.tone"));
        }
        self.carried_names.insert(Location::Line(key.index), name);
        Ok(())
    }

    /// Set the source name of an explicitly named tone for exact carried-state ordering.
    #[track_caller]
    pub fn name_tone(&mut self, tone: Tone, name: impl Into<String>) -> BuildResult<()> {
        self.tone_id(tone)?;
        self.carried_names
            .insert(Location::Tone(tone.index), name.into());
        Ok(())
    }

    /// Record a counted loop whose body has a fixed packed shape.
    /// Use a Rust `for` loop when each round should be emitted separately.
    #[track_caller]
    pub fn repeat(
        &mut self,
        lower: i64,
        upper: i64,
        step: i64,
        body: impl FnOnce(&mut Self) -> BuildResult<()>,
    ) -> BuildResult<()> {
        self.repeat_inner([lower, upper, step], None, None, |builder| {
            body(builder).map(|()| None)
        })?;
        Ok(())
    }

    /// Record a loop and retain the measurement of its last iteration.
    /// The empty range has no measurement.
    #[track_caller]
    pub fn repeat_measurement(
        &mut self,
        lower: i64,
        upper: i64,
        step: i64,
        body: impl FnOnce(&mut Self) -> BuildResult<Measurement>,
    ) -> BuildResult<Option<Measurement>> {
        self.repeat_measurement_inner([lower, upper, step], None, body)
    }

    /// Retain the last measurement at the position of its Python source name.
    #[track_caller]
    pub fn repeat_named_measurement(
        &mut self,
        lower: i64,
        upper: i64,
        step: i64,
        name: &str,
        body: impl FnOnce(&mut Self) -> BuildResult<Measurement>,
    ) -> BuildResult<Option<Measurement>> {
        self.repeat_measurement_inner([lower, upper, step], Some(name), body)
    }

    #[track_caller]
    fn repeat_measurement_inner(
        &mut self,
        range: [i64; 3],
        name: Option<&str>,
        body: impl FnOnce(&mut Self) -> BuildResult<Measurement>,
    ) -> BuildResult<Option<Measurement>> {
        let result = self.repeat_inner(range, None, name, |builder| {
            body(builder).map(|measurement| Some(measurement.into()))
        })?;
        Ok(result.map(|condition| Measurement(condition.value)))
    }

    /// Carry a condition from one iteration to the next and return its final value.
    #[track_caller]
    pub fn repeat_condition(
        &mut self,
        lower: i64,
        upper: i64,
        step: i64,
        entering: Condition,
        name: Option<&str>,
        body: impl FnOnce(&mut Self, Condition) -> BuildResult<Condition>,
    ) -> BuildResult<Condition> {
        let result = self.repeat_inner([lower, upper, step], Some(entering), name, |builder| {
            body(builder, entering).map(Some)
        })?;
        Ok(result.unwrap_or(entering))
    }

    #[track_caller]
    fn repeat_inner(
        &mut self,
        range: [i64; 3],
        entering: Option<Condition>,
        name: Option<&str>,
        body: impl FnOnce(&mut Self) -> BuildResult<Option<Condition>>,
    ) -> BuildResult<Option<Condition>> {
        let [lower, upper, step] = range;
        if step <= 0 {
            return Err(BuildError::InvalidInput(
                "a recorded loop needs a positive step",
            ));
        }
        let before = entering.map(|value| self.condition_id(value)).transpose()?;
        if lower >= upper {
            self.ready()?;
            return Ok(entering);
        }
        let initial = self.snapshot();
        self.op(packed::write_for_begin, &range, 0)?;
        self.loops.push(LoopState {
            scope: self.next_scope,
            period: false,
            leave: None,
        });
        // The entering ID can stand for a different value on each iteration.
        let fact = before.and_then(|id| self.branch_facts.remove_entry(&id));
        let outcome = self.in_scope(|builder| {
            body(builder)?
                .map(|condition| {
                    if entering.is_some_and(|input| input.kind != condition.kind) {
                        return Err(BuildError::InvalidInput(
                            "a counted loop needs one type for its carried condition",
                        ));
                    }
                    builder
                        .condition_id(condition)
                        .map(|id| (id, condition.kind))
                })
                .transpose()
        });
        self.branch_facts.extend(fact);
        let frame = self.loops.pop().expect("recorded loop");
        let retained = outcome?;
        let leave_value = match frame.leave.as_ref().zip(retained) {
            Some(((next_id, _), (id, _))) if id < *next_id => Some(id),
            Some(_) if before.is_none() => {
                self.aborted = true;
                return Err(BuildError::InvalidInput(
                    "the retained condition must exist at the loop exit",
                ));
            }
            Some(_) => before,
            None => None,
        };
        let final_values = self.snapshot();
        let changed = self.changed(&initial, &final_values, &initial);
        let extra = retained
            .filter(|(id, _)| Some(*id) != before)
            .map(|(yielded, kind)| {
                let position = name.map_or(0, |name| {
                    changed
                        .iter()
                        .take_while(|key| {
                            self.carried_names
                                .get(key)
                                .is_some_and(|line_name| line_name.as_str() < name)
                        })
                        .count()
                });
                LoopCarry {
                    before: before.unwrap_or(-1),
                    yielded,
                    kind,
                    position,
                }
            });
        let (payload, condition_result) = self.rejoin(&changed, &initial, &final_values, extra)?;
        self.op(packed::write_for_end, &payload, 0)?;
        if let Some((_, snapshot)) = frame.leave {
            let results = self.snapshot();
            let mut values = changed
                .iter()
                .map(|place| snapshot.id(*place))
                .collect::<Vec<_>>();
            let mut successors = changed
                .iter()
                .map(|place| results.id(*place))
                .collect::<Vec<_>>();
            if let Some((carry, result)) = extra.zip(condition_result) {
                values.insert(carry.position, leave_value.expect("condition at loop exit"));
                successors.insert(carry.position, result);
            }
            let mut payload = vec![word(values.len())?];
            payload.extend(values);
            payload.extend(successors);
            self.emit(packed::write_leave_values, &payload, 0)?;
        }
        Ok(extra
            .zip(condition_result)
            .map(|(carry, id)| Condition::new(self.value(id), carry.kind))
            .or(entering))
    }

    /// Leave the current counted loop on a condition recorded directly in its body.
    #[track_caller]
    pub fn leave_if(
        &mut self,
        condition: impl Into<Condition>,
        when: ExitWhen,
        mode: LoopExit,
    ) -> BuildResult<()> {
        let condition = self.condition_id(condition.into())?;
        let scope = self.scope();
        if !self.loops.last().is_some_and(|frame| frame.scope == scope) {
            return Err(BuildError::InvalidInput(
                "a loop exit belongs directly in its counted loop",
            ));
        }
        if self.loops.last().is_some_and(|frame| frame.leave.is_some()) {
            return Err(BuildError::InvalidInput(
                "a counted loop has one runtime exit",
            ));
        }
        self.op(
            packed::write_leave_point,
            &[
                condition,
                i64::from(when == ExitWhen::False),
                i64::from(mode == LoopExit::RunOut),
            ],
            0,
        )?;
        let there = (self.next_id, self.snapshot());
        self.loops.last_mut().expect("validated loop scope").leave = Some(there);
        Ok(())
    }

    /// State the current counted loop's period at the Rust caller's location.
    #[track_caller]
    pub fn round_period(&mut self, duration: impl Into<Duration>) -> BuildResult<()> {
        let caller = std::panic::Location::caller();
        self.round_period_at(duration, caller.file(), caller.line())
    }

    /// State a period with explicit source coordinates for a recorded kernel.
    #[track_caller]
    pub fn round_period_at(
        &mut self,
        duration: impl Into<Duration>,
        file: &str,
        line: u32,
    ) -> BuildResult<()> {
        let period = self.known_duration(duration.into(), 1)?;
        let scope = self.scope();
        match self.loops.last() {
            Some(frame) if frame.scope == scope && !frame.period => {}
            Some(frame) if frame.scope == scope => {
                return Err(BuildError::InvalidInput("a counted loop has one period"));
            }
            _ => {
                return Err(BuildError::InvalidInput(
                    "the period belongs in the body of a counted loop",
                ));
            }
        }
        let mut payload = vec![period, i64::from(line), word(file.len())?];
        payload.extend(text_words(file));
        self.emit(packed::write_loop_period, &payload, 0)?;
        self.loops.last_mut().expect("checked loop scope").period = true;
        Ok(())
    }

    /// Record a branch on a runtime condition. The authoring closure receives `true`
    /// for the then arm and `false` for the else arm.
    ///
    /// Inside an arm that already tested the same condition, the closure runs
    /// once with the known outcome and records directly in the enclosing arm.
    #[track_caller]
    pub fn if_(
        &mut self,
        condition: impl Into<Condition>,
        arm: impl FnMut(&mut Self, bool) -> BuildResult<()>,
    ) -> BuildResult<()> {
        let condition = self.condition_id(condition.into())?;
        self.if_test(condition, arm)
    }

    #[track_caller]
    pub(super) fn if_test(
        &mut self,
        condition: i64,
        mut arm: impl FnMut(&mut Self, bool) -> BuildResult<()>,
    ) -> BuildResult<()> {
        if let Some(known) = self.known_branch(condition) {
            return self.in_scope(|builder| arm(builder, known));
        }
        let initial = self.snapshot();
        self.op(packed::write_if_begin, &[condition], 0)?;
        self.in_branch_arm(condition, true, &mut arm)?;
        let then_values = self.snapshot();
        self.restore(&initial);
        self.op(packed::write_else, &[], 0)?;
        self.in_branch_arm(condition, false, &mut arm)?;
        let else_values = self.snapshot();
        let changed = self.changed(&initial, &then_values, &else_values);
        let (payload, _) = self.rejoin(&changed, &then_values, &else_values, None)?;
        self.op(packed::write_if_end, &payload, 0)
    }

    #[track_caller]
    fn in_branch_arm(
        &mut self,
        condition: i64,
        reached: bool,
        arm: impl FnOnce(&mut Self, bool) -> BuildResult<()>,
    ) -> BuildResult<()> {
        self.branch_facts.insert(condition, reached);
        let result = self.in_scope(|builder| arm(builder, reached));
        self.branch_facts.remove(&condition);
        result
    }

    /// Give the body's operations their own scheduling policy.
    #[track_caller]
    pub fn block(
        &mut self,
        policy: BlockPolicy,
        callee: &str,
        max_duration_cycles: Option<i64>,
        body: impl FnOnce(&mut Self) -> BuildResult<()>,
    ) -> BuildResult<()> {
        if max_duration_cycles.is_some_and(|cycles| cycles <= 0) {
            return Err(BuildError::InvalidInput(
                "maximum duration must be positive",
            ));
        }
        let policy = match policy {
            BlockPolicy::Asap => packed::BLOCK_POLICY_ASAP,
            BlockPolicy::Alap => packed::BLOCK_POLICY_ALAP,
        };
        let mut payload = vec![policy, word(callee.len())?];
        payload.extend(text_words(callee));
        payload.extend(max_duration_cycles);
        self.emit(packed::write_block_begin, &payload, 0)?;
        self.in_scope(body)?;
        self.emit(packed::write_block_end, &[], 0)
    }

    #[track_caller]
    pub(super) fn in_scope<T>(
        &mut self,
        body: impl FnOnce(&mut Self) -> BuildResult<T>,
    ) -> BuildResult<T> {
        let mark = self.numeric_order.len();
        self.scopes.push(self.next_scope);
        self.next_scope += 1;
        let result = body(self);
        self.scopes.pop();
        self.forget_numeric(mark);
        if result.is_err() {
            // The caller may have retained values from this block. Prevent a
            // partially recorded region from being used as a complete kernel.
            self.aborted = true;
        }
        result
    }

    fn snapshot(&self) -> Snapshot {
        Snapshot {
            lines: self.lines.iter().map(|line| line.id).collect(),
            tones: self.tones.iter().map(|tone| tone.id).collect(),
        }
    }

    #[track_caller]
    fn restore(&mut self, snapshot: &Snapshot) {
        for (line, id) in self.lines.iter_mut().zip(&snapshot.lines) {
            line.id = *id;
        }
        for (tone, id) in self.tones.iter_mut().zip(&snapshot.tones) {
            tone.id = *id;
        }
    }

    fn changed(&self, initial: &Snapshot, first: &Snapshot, second: &Snapshot) -> Vec<Location> {
        // Handles first fetched inside a region cannot be carried from its entry.
        if first.lines.starts_with(&initial.lines)
            && second.lines.starts_with(&initial.lines)
            && first.tones.starts_with(&initial.tones)
            && second.tones.starts_with(&initial.tones)
        {
            return Vec::new();
        }
        let mut locations = Vec::new();
        let mut line_tones = BTreeSet::new();
        let differs = |location| {
            initial.id(location) != first.id(location)
                || initial.id(location) != second.id(location)
        };
        for (index, line) in self.lines.iter().take(initial.lines.len()).enumerate() {
            if !self.scopes.contains(&line.scope) {
                continue;
            }
            let location = Location::Line(index);
            if differs(location) {
                locations.push(location);
            }
            if let (LineKind::Qudit(..), Some(tone)) = (line.kind, line.tone) {
                let location = Location::Tone(tone);
                if differs(location) && line_tones.insert(tone) {
                    locations.push(location);
                }
            }
        }
        for (index, tone) in self.tones.iter().take(initial.tones.len()).enumerate() {
            let location = Location::Tone(index);
            if self.scopes.contains(&tone.scope)
                && differs(location)
                && !line_tones.contains(&index)
            {
                locations.push(location);
            }
        }
        if !self.carried_names.is_empty() {
            locations.sort_by(|a, b| {
                match (self.carried_names.get(a), self.carried_names.get(b)) {
                    (Some(a), Some(b)) => a.cmp(b),
                    (Some(_), None) => std::cmp::Ordering::Less,
                    (None, Some(_)) => std::cmp::Ordering::Greater,
                    (None, None) => std::cmp::Ordering::Equal,
                }
            });
        }
        locations
    }

    #[track_caller]
    fn rejoin(
        &mut self,
        changed: &[Location],
        first: &Snapshot,
        second: &Snapshot,
        condition: Option<LoopCarry>,
    ) -> BuildResult<(Vec<i64>, Option<i64>)> {
        let count = changed.len() + usize::from(condition.is_some());
        let start = self.reserve(count)?;
        let count_word = word(count)?;
        let mut payload = Vec::with_capacity(1 + 3 * count);
        payload.push(count_word);
        let position = condition.map_or(changed.len(), |carry| carry.position);
        let (leading, trailing) = changed.split_at(position);
        for (snapshot, carried_id) in [
            (first, condition.map(|carry| carry.before)),
            (second, condition.map(|carry| carry.yielded)),
        ] {
            payload.extend(leading.iter().map(|location| snapshot.id(*location)));
            payload.extend(carried_id);
            payload.extend(trailing.iter().map(|location| snapshot.id(*location)));
        }
        payload.extend(start..start + count_word);
        let condition_result = condition
            .map(|carry| word(carry.position).map(|position| start + position))
            .transpose()?;
        for (position, location) in changed.iter().enumerate() {
            let offset = usize::from(condition.is_some_and(|carry| carry.position <= position));
            let result = start + word(position + offset)?;
            match *location {
                Location::Line(index) => self.lines[index].id = result,
                Location::Tone(index) => self.tones[index].id = result,
            }
        }
        Ok((payload, condition_result))
    }
}

pub(super) fn text_words(text: &str) -> impl Iterator<Item = i64> + '_ {
    text.as_bytes().chunks(8).map(|chunk| {
        let mut data = [0; 8];
        data[..chunk.len()].copy_from_slice(chunk);
        i64::from_ne_bytes(data)
    })
}
