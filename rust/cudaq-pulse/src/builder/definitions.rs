// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::collections::BTreeSet;

use super::{
    BuildError, BuildResult, Expr, KernelBuilder, Measurement, NumericType, Qudit,
    regions::text_words, word,
};
use crate::packed_schema as packed;

/// Ordinary lines of one qudit argument used by a calibration definition.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct DefinitionLines {
    /// The definition uses the qudit's drive line and tone.
    pub drive: bool,
    /// The definition uses the qudit's readout line and tone.
    pub readout: bool,
}

/// A definition's resolved signature in argument order.
pub struct Definition<'a> {
    /// Definition symbol published by the compile target.
    pub name: &'a str,
    /// Types of the numeric arguments in declaration order.
    pub value_types: &'a [NumericType],
    /// Line requirements of each qudit argument in declaration order.
    pub qudit_lines: &'a [DefinitionLines],
    /// For each required coupling line, the positions it reaches in the qudit argument list.
    pub coupling_lines: &'a [&'a [usize]],
    /// Number of measurement values returned to the calling kernel.
    pub measurements: usize,
    /// Number of readouts the definition records, including internal readouts.
    pub readouts: usize,
}

impl KernelBuilder<'_> {
    /// Whether the recorded kernel calls any calibration definitions.
    pub fn has_definition_calls(&self) -> bool {
        self.has_definition_calls
    }

    /// Record a named calibration call with its carrier and numeric arguments.
    #[track_caller]
    pub fn call(
        &mut self,
        definition: &Definition<'_>,
        qudits: &[Qudit],
        values: &[Expr],
    ) -> BuildResult<Vec<Measurement>> {
        self.ready()?;
        if definition.name.is_empty() || definition.name.contains('\0') {
            return Err(BuildError::InvalidInput(
                "a calibration definition needs a symbol",
            ));
        }
        if self.target.is_some_and(|target| {
            !target
                .calibration_definitions()
                .contains_key(definition.name)
        }) {
            return Err(BuildError::InvalidInput(
                "the calibration definition is absent from the target",
            ));
        }
        if qudits.len() != definition.qudit_lines.len()
            || values.len() != definition.value_types.len()
        {
            return Err(BuildError::InvalidInput(
                "the arguments do not match the calibration definition",
            ));
        }
        let mut carriers = BTreeSet::new();
        for qudit in qudits {
            self.check_scope(qudit.owner, qudit.scope)?;
            if !carriers.insert(qudit.index) {
                return Err(BuildError::InvalidInput(
                    "a calibration definition needs distinct qudits",
                ));
            }
        }
        if values.iter().any(Expr::contains_runtime_choice) {
            return Err(BuildError::InvalidInput(
                "calibration values must be known before the program runs",
            ));
        }
        for coupling in definition.coupling_lines {
            if coupling.is_empty()
                || coupling.iter().any(|place| *place >= qudits.len())
                || coupling.iter().collect::<BTreeSet<_>>().len() != coupling.len()
            {
                return Err(BuildError::InvalidInput(
                    "a calibration coupling line has invalid qudit positions",
                ));
            }
        }
        let mut arguments = Vec::with_capacity(values.len());
        for (value, &dtype) in values.iter().zip(definition.value_types) {
            arguments.push(self.numeric(value, dtype)?);
        }
        let mut states = Vec::new();
        for (qudit, lines) in qudits.iter().zip(definition.qudit_lines) {
            if lines.drive {
                let line = self.drive_line(qudit)?;
                states.extend([State::Line(line.0.index), State::Tone(line.1.index)]);
            }
            if lines.readout {
                let line = self.readout_line(qudit)?;
                states.extend([State::Line(line.0.index), State::Tone(line.1.index)]);
            }
        }
        for coupling in definition.coupling_lines {
            let reached = coupling
                .iter()
                .map(|&place| qudits[place])
                .collect::<Vec<_>>();
            let line = self.coupling_line(&reached)?;
            states.push(State::Line(line.key.index));
        }

        let result_count = states
            .len()
            .checked_add(definition.measurements)
            .ok_or(BuildError::ValueOverflow)?;
        let start = self.reserve(result_count)?;
        let mut ids = start..start + word(result_count)?;
        let mut payload = vec![
            word(definition.name.len())?,
            word(values.len())?,
            word(states.len())?,
            word(definition.measurements)?,
            word(definition.readouts)?,
        ];
        payload.extend(arguments);
        for (state, result) in states.iter().zip(ids.by_ref()) {
            let input = match *state {
                State::Line(index) => self.lines[index].id,
                State::Tone(index) => self.tones[index].id,
            };
            payload.extend([input, result]);
        }
        payload.extend(ids.clone());
        payload.extend(text_words(definition.name));
        self.op(packed::write_call_definition, &payload, 0)?;
        for (state, result) in states.into_iter().zip(start..) {
            match state {
                State::Line(index) => self.lines[index].id = result,
                State::Tone(index) => self.tones[index].id = result,
            }
        }
        self.has_definition_calls = true;
        Ok(ids.map(|id| Measurement(self.value(id))).collect())
    }
}

enum State {
    Line(usize),
    Tone(usize),
}
