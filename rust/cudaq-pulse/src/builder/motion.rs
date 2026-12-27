// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::collections::BTreeSet;

use super::{
    BuildError, BuildResult, Duration, KernelBuilder, Line, LineKey, LineKind, LineState, Qudit,
    Tone, ToneOrigin, ToneState, Waveform, float_bits, word,
};
use crate::packed_schema as packed;

/// Recorded control line for driving a carrier interaction.
#[derive(Debug)]
pub struct CouplingLine {
    pub(super) key: LineKey,
    carriers: Vec<i64>,
}

/// Recorded control line for moving a carrier between sites.
#[derive(Debug)]
pub struct MoveLine(pub(super) LineKey);

/// Placement already resolved in program-clock cycles.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct CouplingPlacement {
    /// Index of the controller driving the line, when explicitly assigned.
    pub controller: Option<i64>,
    /// Line delay expressed in program clock cycles.
    pub delay_cycles: i64,
    /// Line scheduling grid in program cycles. Zero leaves the grid unspecified.
    pub grid_cycles: u64,
}

/// A coupling tone and its signed phase multipliers in coupling order.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CouplingPump {
    /// Resolved pump carrier frequency in hertz.
    pub frequency_hz: f64,
    /// Physical carrier IDs and signed phase multipliers in coupling order.
    pub followers: [(i64, i64); 2],
}

/// A carrier's motion between sites. An unresolved source is `None`.
#[derive(Clone, Copy, Debug)]
pub struct SiteMove {
    /// Carrier to move.
    pub qudit: Qudit,
    /// Source site, when specified.
    pub source: Option<i64>,
    /// Destination site.
    pub destination: i64,
}

impl<'a> From<&'a mut CouplingLine> for Line<'a> {
    fn from(line: &'a mut CouplingLine) -> Self {
        Self::Coupling(line)
    }
}

impl<'a> From<&'a mut MoveLine> for Line<'a> {
    fn from(line: &'a mut MoveLine) -> Self {
        Self::Move(line)
    }
}

impl KernelBuilder<'_> {
    /// Acquire the single broadcast drive line declared for these physical carriers.
    /// The compiler drives all the members through one shared carrier and tone.
    #[track_caller]
    pub fn broadcast_drive_line(&mut self, qudits: &[Qudit]) -> BuildResult<super::DriveLine> {
        if qudits.len() < 2 {
            return Err(BuildError::InvalidInput(
                "a broadcast drive line requires at least two physical carriers",
            ));
        }
        for qudit in qudits {
            self.check_scope(qudit.owner, qudit.scope)?;
        }
        let mut qudits = qudits.to_vec();
        qudits.sort_unstable_by_key(|qudit| qudit.index);
        let members: Vec<_> = qudits.iter().map(|qudit| qudit.index).collect();
        if members[0] < 0 || members.windows(2).any(|pair| pair[0] == pair[1]) {
            return Err(BuildError::InvalidInput(
                "a broadcast drive line requires distinct physical carriers",
            ));
        }
        let (number, frequency) = self
            .target
            .and_then(|target| target.broadcast_drive_line(&members))
            .ok_or(BuildError::InvalidInput(
                "the target does not publish one broadcast drive line for these carriers",
            ))?;
        let line = crate::target::NamedDriveLine {
            number,
            frequency_hz: None,
            amplitude_scale_rad_per_ns: None,
            transition: None,
        };
        let (key, tone) = self.allocate_line(&qudits[0], crate::LineRole::Drive, Some(line))?;
        self.broadcast_drive_lines
            .insert(members, (number, frequency));
        Ok(super::DriveLine(key, tone))
    }

    /// Acquire the coupling line for these carriers at its default placement.
    #[track_caller]
    pub fn coupling_line(&mut self, qudits: &[Qudit]) -> BuildResult<CouplingLine> {
        self.coupling_line_with_placement(qudits, CouplingPlacement::default())
    }

    /// Acquire a coupling line for these qudits using resolved placement.
    /// An existing line must have the same placement.
    #[track_caller]
    pub fn coupling_line_with_placement(
        &mut self,
        qudits: &[Qudit],
        placement: CouplingPlacement,
    ) -> BuildResult<CouplingLine> {
        if qudits.is_empty() {
            return Err(BuildError::InvalidInput(
                "a coupling line needs at least one qudit",
            ));
        }
        if placement
            .controller
            .is_some_and(|controller| controller < 0)
        {
            return Err(BuildError::InvalidInput(
                "a controller index cannot be negative",
            ));
        }
        let mut carriers = Vec::with_capacity(qudits.len());
        for qudit in qudits {
            self.check_scope(qudit.owner, qudit.scope)?;
            carriers.push(qudit.index);
        }
        carriers.sort_unstable();
        if carriers.windows(2).any(|pair| pair[0] == pair[1]) {
            return Err(BuildError::InvalidInput(
                "a coupling line needs distinct qudits",
            ));
        }
        let kind = LineKind::Coupling(placement, qudits.len());
        if let Some(index) = self.coupling_lines.get(&carriers).and_then(|lines| {
            lines
                .iter()
                .rev()
                .copied()
                .find(|index| self.scopes.contains(&self.lines[*index].scope))
        }) {
            if self.lines[index].kind != kind {
                return Err(BuildError::InvalidInput(
                    "a coupling line already has a different placement",
                ));
            }
            return Ok(CouplingLine {
                key: LineKey {
                    owner: self.owner,
                    index,
                },
                carriers,
            });
        }
        let mut payload = vec![word(qudits.len())?, 0];
        payload.extend_from_slice(&carriers);
        if placement.controller.is_some()
            || placement.delay_cycles != 0
            || placement.grid_cycles != 0
        {
            payload.extend([placement.controller.unwrap_or(-1), placement.delay_cycles]);
        }
        if placement.grid_cycles != 0 {
            payload
                .push(i64::try_from(placement.grid_cycles).map_err(|_| BuildError::ValueOverflow)?);
        }
        if payload.len() >= packed::EXTENDED_PAYLOAD {
            return Err(BuildError::LimitExceeded(
                "coupling line exceeds the carrier limit",
            ));
        }
        let id = self.reserve(qudits.len())?;
        payload[1] = id;
        self.op(packed::write_alloc_coupling, &payload, 0)?;
        let key = self.hold_timed_line(id, kind);
        self.coupling_lines
            .entry(carriers.clone())
            .or_default()
            .push(key.index);
        self.update_cycle_limit();
        Ok(CouplingLine { key, carriers })
    }

    /// Allocate the line's own tone from the target's resolved pump facts.
    #[track_caller]
    pub fn coupling_tone(&mut self, line: &CouplingLine, pump: CouplingPump) -> BuildResult<Tone> {
        let state = self.line_state(line.key)?;
        let [(a, sa), (b, sb)] = pump.followers;
        if line.carriers.as_slice() != [a.min(b), a.max(b)] || a == b || a.min(b) < 0 {
            return Err(BuildError::InvalidInput(
                "a coupling tone needs two static qudits on its line",
            ));
        }
        if pump.frequency_hz <= 0.0 {
            return Err(BuildError::InvalidInput(
                "a coupling tone needs a positive frequency",
            ));
        }
        let frequency = float_bits(pump.frequency_hz)?;
        if let Some(index) = state
            .tone
            .filter(|index| self.scopes.contains(&self.tones[*index].scope))
        {
            if !matches!(self.tones[index].origin, ToneOrigin::Coupling(current) if current == pump)
            {
                return Err(BuildError::InvalidInput(
                    "a coupling tone already has a different pump",
                ));
            }
            return Ok(Tone {
                owner: self.owner,
                index,
            });
        }
        let id = self.reserve(1)?;
        self.op(
            packed::write_coupling_tone,
            &[id, frequency, 0, a, sa, b, sb],
            0,
        )?;
        let index = self.tones.len();
        self.tones.push(ToneState {
            id,
            scope: self.scope(),
            origin: ToneOrigin::Coupling(pump),
        });
        self.lines[line.key.index].tone = Some(index);
        Ok(Tone {
            owner: self.owner,
            index,
        })
    }

    /// Drive a coupling line at baseband with a real waveform.
    #[track_caller]
    pub fn drive_coupling(
        &mut self,
        line: &mut CouplingLine,
        waveform: Waveform,
    ) -> BuildResult<()> {
        let source = self.line_state(line.key)?.id;
        let wave = self.value_id(waveform.value)?;
        self.reject_area_on_non_drive(wave)?;
        if waveform.has_imaginary {
            return Err(BuildError::InvalidWaveform(
                "a baseband coupling drive needs a real waveform",
            ));
        }
        let result = self.reserve(1)?;
        self.op(
            packed::write_drive_coupling,
            &[
                source,
                wave,
                result,
                packed::UNSCHEDULED,
                packed::UNSCHEDULED,
            ],
            0,
        )?;
        self.lines[line.key.index].id = result;
        Ok(())
    }

    /// Drive a coupling line with its allocated pump tone and waveform.
    #[track_caller]
    pub fn drive_coupling_with_tone(
        &mut self,
        line: &mut CouplingLine,
        waveform: Waveform,
        tone: Tone,
    ) -> BuildResult<()> {
        let state = self.line_state(line.key)?;
        let wave = self.value_id(waveform.value)?;
        self.reject_area_on_non_drive(wave)?;
        let tone_id = self.tone_id(tone)?;
        if state.tone != Some(tone.index) {
            return Err(BuildError::InvalidInput(
                "a coupling drive needs the line's own tone",
            ));
        }
        let result = self.reserve(2)?;
        self.op(
            packed::write_drive_coupling_toned,
            &[
                state.id,
                wave,
                tone_id,
                result,
                result + 1,
                packed::UNSCHEDULED,
                packed::UNSCHEDULED,
            ],
            0,
        )?;
        self.lines[line.key.index].id = result;
        self.tones[tone.index].id = result + 1;
        Ok(())
    }

    /// Fetch a move line by its resolved control-system index.
    #[track_caller]
    pub fn move_line(&mut self, index: i64) -> BuildResult<MoveLine> {
        self.ready()?;
        if index < 0 {
            return Err(BuildError::InvalidInput(
                "a move line index cannot be negative",
            ));
        }
        let kind = LineKind::Move(index);
        if let Some(key) = self
            .lines
            .iter()
            .position(|line| line.kind == kind && self.scopes.contains(&line.scope))
        {
            return Ok(MoveLine(LineKey {
                owner: self.owner,
                index: key,
            }));
        }
        let id = self.reserve(1)?;
        self.op(packed::write_alloc_move, &[index, id], 0)?;
        Ok(MoveLine(self.hold_timed_line(id, kind)))
    }

    /// Record a move with its source sites and duration already resolved.
    #[track_caller]
    pub fn move_qudits(
        &mut self,
        line: &mut MoveLine,
        moves: &[SiteMove],
        duration: impl Into<Duration>,
    ) -> BuildResult<()> {
        let source = self.line_state(line.0)?.id;
        let duration = self.known_duration(duration.into(), 1)?;
        if moves.is_empty() {
            return Err(BuildError::InvalidInput("a move needs at least one qudit"));
        }
        let mut carriers = BTreeSet::new();
        let mut destinations = BTreeSet::new();
        for movement in moves {
            self.check_scope(movement.qudit.owner, movement.qudit.scope)?;
            if movement.qudit.index < 0
                || movement.source.is_some_and(|site| site < 0)
                || movement.destination < 0
            {
                return Err(BuildError::InvalidInput(
                    "a move needs a static qudit and valid sites",
                ));
            }
            if !carriers.insert(movement.qudit.index) || !destinations.insert(movement.destination)
            {
                return Err(BuildError::InvalidInput(
                    "a move needs distinct qudits and destinations",
                ));
            }
        }
        let result = self.reserve(1)?;
        let mut payload = vec![source, result, duration, word(moves.len())?];
        payload.extend(moves.iter().map(|movement| movement.qudit.index));
        payload.extend(moves.iter().map(|movement| movement.source.unwrap_or(-1)));
        payload.extend(moves.iter().map(|movement| movement.destination));
        self.op(packed::write_move, &payload, 0)?;
        self.lines[line.0.index].id = result;
        Ok(())
    }

    #[track_caller]
    fn hold_timed_line(&mut self, id: i64, kind: LineKind) -> LineKey {
        let index = self.lines.len();
        self.lines.push(LineState {
            id,
            kind,
            tone: None,
            scope: self.scope(),
            custom_drive: false,
        });
        LineKey {
            owner: self.owner,
            index,
        }
    }
}
