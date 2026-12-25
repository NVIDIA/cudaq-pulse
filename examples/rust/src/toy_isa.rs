// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Lower a flat controller part to the toy sequencer's instruction listing.

use std::{
    collections::{BTreeMap, BTreeSet},
    f64::consts::TAU,
    fmt,
    io::{Error, ErrorKind},
};

use cudaq_pulse::export::{
    Expression, ShapeKey, Waveform, WaveformSamples, sample_waveform, shape_key,
};
use serde::Deserialize;

use crate::ExampleResult;

#[derive(Deserialize)]
struct Program {
    format: String,
    limits: Option<Limits>,
    lines: Vec<Line>,
    events: Vec<Event>,
}

#[derive(Deserialize)]
struct Limits {
    cycles_per_timestep: i64,
}

#[derive(Deserialize)]
struct Line {
    line: i64,
    role: String,
    qudit: i64,
    qudits: Option<Vec<i64>>,
}

#[derive(Deserialize)]
struct Event {
    index: i64,
    kind: String,
    line: Option<i64>,
    tone_slot: Option<i64>,
    start_cycles: Option<i64>,
    duration_cycles: Option<i64>,
    frequency_hz: Option<f64>,
    phase_rad: Option<f64>,
    tone: Option<i64>,
    amplitude: Option<Gain>,
    waveform: Option<Waveform>,
    link: Option<i64>,
    wait: Option<String>,
    #[serde(default)]
    operands: Vec<Expression>,
    conditions: Vec<Condition>,
}

#[derive(Deserialize)]
struct Condition {
    branch: i64,
    arm: bool,
    test: String,
    #[serde(default)]
    answers: Vec<i64>,
    #[serde(default)]
    readouts: Vec<i64>,
    result: Option<i64>,
}

#[derive(Clone, Copy, Deserialize)]
struct Gain {
    re: f64,
    im: f64,
}

struct Wire {
    channel: usize,
    shared: bool,
    label: String,
}

#[derive(Clone, Copy, Default)]
struct Frame {
    frequency: Option<f64>,
    phase: f64,
}

/// A toy listing and its samples at unit gain.
pub struct ToyProgram {
    pub code: Vec<String>,
    pub waveforms: Vec<WaveformSamples>,
    channels: Vec<(String, i64)>,
    wires: BTreeMap<i64, Wire>,
    frames: Vec<(String, Frame)>,
    shapes: Vec<ShapeKey>,
    polls: BTreeSet<i64>,
    timestep: i64,
    now: i64,
}

fn refuse(message: impl Into<String>) -> Error {
    Error::new(ErrorKind::InvalidData, message.into())
}

fn required<T>(value: Option<T>, name: &str) -> Result<T, Error> {
    value.ok_or_else(|| refuse(format!("the toy sequencer requires {name}")))
}

fn start(event: &Event) -> Result<i64, Error> {
    required(event.start_cycles, "a scheduled start cycle")
}

fn general(value: f64) -> String {
    let scientific = format!("{value:.5e}");
    let Some((digits, exponent)) = scientific.split_once('e') else {
        return scientific;
    };
    let exponent: i32 = exponent.parse().unwrap();
    let trim = |text: String| {
        if text.contains('.') {
            text.trim_end_matches('0').trim_end_matches('.').to_owned()
        } else {
            text
        }
    };
    if !(-4..6).contains(&exponent) {
        return format!("{}e{exponent:+03}", trim(digits.to_owned()));
    }
    let places = (5 - exponent) as usize;
    trim(format!("{value:.places$}"))
}

impl Gain {
    fn written(self) -> String {
        if self.im == 0.0 {
            return general(self.re);
        }
        if self.re == 0.0 && !self.re.is_sign_negative() {
            return format!("{}j", general(self.im));
        }
        let sign = if self.im.is_sign_negative() { '-' } else { '+' };
        format!("({}{sign}{}j)", general(self.re), general(self.im.abs()))
    }

    fn normalize(self, samples: &mut WaveformSamples) {
        let scale = self.re.abs().max(self.im.abs());
        let re = self.re / scale;
        let im = self.im / scale;
        let square = re * re + im * im;
        for (x, y) in samples.re.iter_mut().zip(&mut samples.im) {
            let normalized_re = ((*x * re + *y * im) / square) / scale;
            *y = ((*y * re - *x * im) / square) / scale;
            *x = normalized_re;
        }
    }
}

impl ToyProgram {
    fn new(program: &Program) -> Result<Self, Error> {
        let mut channels = BTreeMap::new();
        let mut wires = BTreeMap::new();
        for line in &program.lines {
            let qudits = line.qudits.clone().unwrap_or_else(|| vec![line.qudit]);
            let next = channels.len();
            let shared = qudits.len() > 1;
            let channel = *channels.entry((line.role.as_str(), qudits)).or_insert(next);
            wires.insert(
                line.line,
                Wire {
                    channel,
                    shared,
                    label: format!("{} q{}", line.role, line.qudit),
                },
            );
        }
        let timestep = program
            .limits
            .as_ref()
            .map_or(1, |limits| limits.cycles_per_timestep);
        if timestep < 1 {
            return Err(refuse("the sequencer timestep must be positive"));
        }
        Ok(Self {
            code: Vec::new(),
            waveforms: Vec::new(),
            channels: Vec::new(),
            wires,
            frames: Vec::new(),
            shapes: Vec::new(),
            polls: BTreeSet::new(),
            timestep,
            now: 0,
        })
    }

    fn wait_until(&mut self, cycle: i64) -> Result<(), Error> {
        let gap = cycle
            .checked_sub(self.now)
            .filter(|gap| *gap >= 0 && gap % self.timestep == 0)
            .ok_or_else(|| refuse(format!("no wait goes from cycle {} to {cycle}", self.now)))?;
        if gap != 0 {
            self.code.push(format!("wait {}", gap / self.timestep));
        }
        self.now = cycle;
        Ok(())
    }

    fn channel(&mut self, event: &Event) -> Result<String, Error> {
        let line = required(event.line, "a pulse line")?;
        let wire = required(self.wires.get(&line), "a known pulse line")?;
        let name = if wire.shared {
            let slot = required(event.tone_slot, "a shared-line tone slot")?;
            format!("ch{}.{slot}", wire.channel)
        } else {
            format!("ch{}", wire.channel)
        };
        if let Some((_, current)) = self.channels.iter_mut().find(|(key, _)| *key == name) {
            *current = line;
        } else {
            self.channels.push((name.clone(), line));
        }
        Ok(name)
    }

    fn set_frame(&mut self, channel: &str, frequency: Option<f64>, phase: f64) {
        let previous = self.frames.iter_mut().find(|(name, _)| name == channel);
        let before = previous.as_ref().map_or(Frame::default(), |entry| entry.1);
        if let Some(hertz) = frequency
            && frequency != before.frequency
        {
            self.code.push(format!("set_freq {channel} {hertz:.0}"));
        }
        let delta = phase - before.phase;
        let shift = delta - (delta / TAU).round_ties_even() * TAU;
        if shift.abs() > 1e-9 {
            self.code.push(format!("shift_phase {channel} {shift:.6}"));
        }
        let frame = Frame { frequency, phase };
        if let Some((_, prior)) = previous {
            *prior = frame;
        } else {
            self.frames.push((channel.to_owned(), frame));
        }
    }

    fn play(&mut self, event: &Event) -> ExampleResult {
        let (Some(shape), Some(amplitude), Some(frequency), Some(phase), None) = (
            shape_key(event.waveform.as_ref()),
            event.amplitude,
            event.frequency_hz,
            event.phase_rad,
            event.tone,
        ) else {
            return Err(refuse(format!(
                "event {} has a value known only at run time",
                event.index
            ))
            .into());
        };
        self.wait_until(start(event)?)?;
        let channel = self.channel(event)?;
        self.set_frame(&channel, Some(frequency), phase);
        let wave = if let Some(index) = self.shapes.iter().position(|stored| *stored == shape) {
            index
        } else {
            let waveform = required(event.waveform.as_ref(), "a waveform")?;
            let mut samples = sample_waveform(
                waveform,
                required(event.duration_cycles, "a scheduled duration")?,
                1,
                1,
            )?;
            amplitude.normalize(&mut samples);
            let index = self.shapes.len();
            self.shapes.push(shape);
            self.waveforms.push(samples);
            index
        };
        let operands = format!("{channel} w{wave} {}", amplitude.written());
        self.code.push(if event.kind == "readout" {
            format!("acquire {operands} m{}", event.index)
        } else {
            format!("play {operands}")
        });
        Ok(())
    }

    fn emit(&mut self, event: &Event) -> ExampleResult {
        match event.kind.as_str() {
            "drive" | "readout" => self.play(event),
            "submit" => {
                let mut bits = Vec::new();
                for operand in &event.operands {
                    let Expression::Readout { readout } = operand else {
                        return Err(refuse(format!(
                            "event {} sends a value computed at run time",
                            event.index
                        ))
                        .into());
                    };
                    bits.push(format!("m{readout}"));
                }
                self.wait_until(start(event)?)?;
                let link = required(event.link, "a decoder link")?;
                self.code.push(format!("submit L{link} {}", bits.join(" ")));
                Ok(())
            }
            "answer" => {
                self.wait_until(start(event)?)?;
                let instruction = if event.wait.as_deref() == Some("timeout") {
                    self.polls.insert(event.index);
                    "poll"
                } else {
                    "answer"
                };
                let link = required(event.link, "a decoder link")?;
                self.code
                    .push(format!("{instruction} L{link} a{}", event.index));
                Ok(())
            }
            _ => Err(refuse(format!("event {} is a {}", event.index, event.kind)).into()),
        }
    }

    fn bit(&self, condition: &Condition) -> Result<String, Error> {
        if condition.test == "is_set" {
            return Ok(format!(
                "m{}",
                required(condition.readouts.first(), "a readout condition")?
            ));
        }
        let answer = required(condition.answers.first(), "an answer condition")?;
        let mut result = required(condition.result, "an answer result")?;
        if self.polls.contains(answer) {
            if result == 0 {
                return Ok(format!("a{answer}.ok"));
            }
            result -= 1;
        }
        Ok(if result == 0 {
            format!("a{answer}")
        } else {
            format!("a{answer}.{result}")
        })
    }

    fn arm(
        &mut self,
        events: &[&Event],
        first: i64,
        last: i64,
        taken: bool,
        before: &[(String, Frame)],
    ) -> ExampleResult<Vec<String>> {
        self.now = first;
        self.frames = before.to_vec();
        let begin = self.code.len();
        for event in events
            .iter()
            .filter(|event| event.conditions[0].arm == taken)
        {
            self.play(event)?;
        }
        self.wait_until(last)?;
        for (channel, frame) in self.frames.clone() {
            let phase = before
                .iter()
                .find(|(name, _)| *name == channel)
                .map_or(0.0, |entry| entry.1.phase);
            self.set_frame(&channel, frame.frequency, phase);
        }
        Ok(self.code.split_off(begin))
    }

    fn branch(&mut self, events: &[&Event]) -> ExampleResult {
        let condition = &events[0].conditions[0];
        let index = condition.branch;
        let bit = self.bit(condition)?;
        let first = start(events[0])?;
        let last = start(events[events.len() - 1])?;
        self.wait_until(first)?;
        let before = self.frames.clone();
        let taken = self.arm(events, first, last, true, &before)?;
        let other = self.arm(events, first, last, false, &before)?;
        match (taken.is_empty(), other.is_empty()) {
            (true, _) => {
                self.code.push(format!("branch {bit} end{index}"));
                self.code.extend(other);
            }
            (_, true) => {
                self.code.push(format!("branch !{bit} end{index}"));
                self.code.extend(taken);
            }
            _ => {
                self.code.push(format!("branch !{bit} else{index}"));
                self.code.extend(taken);
                self.code.push(format!("jump end{index}"));
                self.code.push(format!("else{index}:"));
                self.code.extend(other);
            }
        }
        self.code.push(format!("end{index}:"));
        self.frames = before
            .into_iter()
            .map(|(channel, frame)| {
                (
                    channel,
                    Frame {
                        frequency: None,
                        phase: frame.phase,
                    },
                )
            })
            .collect();
        Ok(())
    }
}

impl fmt::Display for ToyProgram {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut lines = Vec::new();
        for (name, line) in &self.channels {
            lines.push(format!(".chan {name} {}", self.wires[line].label));
        }
        for (index, samples) in self.waveforms.iter().enumerate() {
            lines.push(format!(".wave w{index} {}", samples.re.len()));
        }
        lines.extend(self.code.iter().cloned());
        f.write_str(&lines.join("\n"))
    }
}

/// Lower one controller part. Waits, syncs and frame changes are already
/// reflected in the pulse timings and frames read by the sequencer.
pub fn lower(json: &[u8]) -> ExampleResult<ToyProgram> {
    let program: Program = serde_json::from_slice(json)?;
    if program.format != "cudaq-pulse.controller/1" {
        return Err(refuse("the toy sequencer reads cudaq-pulse.controller/1 only").into());
    }
    let mut toy = ToyProgram::new(&program)?;
    let mut groups = BTreeMap::new();
    let mut units: Vec<Vec<&Event>> = Vec::new();
    for event in &program.events {
        if matches!(event.kind.as_str(), "wait" | "sync" | "frame_update") {
            continue;
        }
        start(event)?;
        if let Some(condition) = event.conditions.first() {
            if event.conditions.len() != 1
                || !matches!(condition.test.as_str(), "is_set" | "answer")
                || !matches!(event.kind.as_str(), "drive" | "readout")
            {
                return Err(refuse(format!(
                    "event {} is in a nested or computed branch",
                    event.index
                ))
                .into());
            }
            let unit = *groups.entry(condition.branch).or_insert_with(|| {
                units.push(Vec::new());
                units.len() - 1
            });
            units[unit].push(event);
        } else {
            units.push(vec![event]);
        }
    }
    for unit in &mut units {
        unit.sort_by_key(|event| event.start_cycles);
    }
    units.sort_by_key(|unit| unit[0].start_cycles);
    for unit in units {
        if unit[0].conditions.is_empty() {
            toy.emit(unit[0])?;
        } else {
            toy.branch(&unit)?;
        }
    }
    Ok(toy)
}
