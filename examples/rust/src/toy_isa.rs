// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Lower a flat controller part to the toy sequencer's instruction listing.

use std::{
    collections::{BTreeMap, BTreeSet},
    f64::consts::{FRAC_PI_2, TAU},
    fmt,
    io::{Error, ErrorKind},
};

use cudaq_pulse::export::{
    Expression, ShapeKey, Waveform, WaveformSamples, sample_waveform, shape_key,
};
use cudaq_pulse::{BuildResult, Kernel, Target};
use serde::Deserialize;

use crate::ExampleResult;

#[derive(Deserialize)]
struct Program {
    format: String,
    #[serde(default)]
    controller: i64,
    limits: Option<Limits>,
    lines: Vec<Line>,
    events: Vec<Event>,
}

#[derive(Deserialize)]
struct Limits {
    cycles_per_timestep: i64,
    #[serde(default)]
    feedback_latency_cycles: i64,
    #[serde(default)]
    peer_latency_cycles: Option<PeerLatency>,
}

#[derive(Clone, Deserialize)]
#[serde(untagged)]
enum PeerLatency {
    All(i64),
    Receivers(BTreeMap<i64, i64>),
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
    pub controller: i64,
    feedback_latency: i64,
    peer_latency: Option<PeerLatency>,
    channels: Vec<(String, i64)>,
    wires: BTreeMap<i64, Wire>,
    frames: Vec<(String, Frame)>,
    shapes: Vec<ShapeKey>,
    polls: BTreeSet<i64>,
    timestep: i64,
    now: i64,
}

// [docs:refuse]
fn refuse(message: impl Into<String>) -> Error {
    Error::new(ErrorKind::InvalidData, message.into())
}
// [/docs:refuse]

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
    // [docs:state]
    fn new(program: &Program) -> Result<Self, Error> {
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
            controller: program.controller,
            feedback_latency: program
                .limits
                .as_ref()
                .map_or(0, |limits| limits.feedback_latency_cycles),
            peer_latency: program
                .limits
                .as_ref()
                .and_then(|limits| limits.peer_latency_cycles.clone()),
            channels: Vec::new(),
            wires: Self::wire(&program.lines),
            frames: Vec::new(),
            shapes: Vec::new(),
            polls: BTreeSet::new(),
            timestep,
            now: 0,
        })
    }
    // [/docs:state]

    // [docs:wire]
    fn wire(lines: &[Line]) -> BTreeMap<i64, Wire> {
        let mut channels = BTreeMap::new();
        let mut wires = BTreeMap::new();
        for line in lines {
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
        wires
    }
    // [/docs:wire]

    // [docs:wait]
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
    // [/docs:wait]

    // [docs:channel]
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
    // [/docs:channel]

    // [docs:frame]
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
    // [/docs:frame]

    // [docs:play]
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
        let wave = self.store_waveform(event, shape, amplitude)?;
        let operands = format!("{channel} w{wave} {}", amplitude.written());
        self.code.push(if event.kind == "readout" {
            format!("acquire {operands} m{}", event.index)
        } else {
            format!("play {operands}")
        });
        Ok(())
    }
    // [/docs:play]

    // [docs:waveforms]
    fn store_waveform(
        &mut self,
        event: &Event,
        shape: ShapeKey,
        amplitude: Gain,
    ) -> ExampleResult<usize> {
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
        Ok(wave)
    }
    // [/docs:waveforms]

    // [docs:submit]
    fn submit(&mut self, event: &Event) -> ExampleResult {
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
    // [/docs:submit]

    // [docs:answer]
    fn answer(&mut self, event: &Event) -> ExampleResult {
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
    // [/docs:answer]

    // [docs:emit]
    fn emit(&mut self, event: &Event) -> ExampleResult {
        match event.kind.as_str() {
            "drive" | "readout" => self.play(event),
            "submit" => self.submit(event),
            "answer" => self.answer(event),
            _ => Err(refuse(format!("event {} is a {}", event.index, event.kind)).into()),
        }
    }
    // [/docs:emit]

    // [docs:tested_bit]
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
    // [/docs:tested_bit]

    // [docs:arm]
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
        self.restore_phases(before);
        Ok(self.code.split_off(begin))
    }
    // [/docs:arm]

    // [docs:restore_phases]
    fn restore_phases(&mut self, before: &[(String, Frame)]) {
        for (channel, frame) in self.frames.clone() {
            let phase = before
                .iter()
                .find(|(name, _)| *name == channel)
                .map_or(0.0, |entry| entry.1.phase);
            self.set_frame(&channel, frame.frequency, phase);
        }
    }
    // [/docs:restore_phases]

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
        self.code.extend(branch_code(index, &bit, taken, other));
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

// [docs:branch_code]
fn branch_code(index: i64, bit: &str, taken: Vec<String>, other: Vec<String>) -> Vec<String> {
    let mut code = Vec::new();
    match (taken.is_empty(), other.is_empty()) {
        (true, _) => {
            code.push(format!("branch {bit} end{index}"));
            code.extend(other);
        }
        (_, true) => {
            code.push(format!("branch !{bit} end{index}"));
            code.extend(taken);
        }
        _ => {
            code.push(format!("branch !{bit} else{index}"));
            code.extend(taken);
            code.push(format!("jump end{index}"));
            code.push(format!("else{index}:"));
            code.extend(other);
        }
    }
    code.push(format!("end{index}:"));
    code
}
// [/docs:branch_code]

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

// [docs:check]
fn check(event: &Event) -> Result<(), Error> {
    start(event)?;
    if !matches!(
        event.kind.as_str(),
        "drive" | "readout" | "submit" | "answer"
    ) {
        return Err(refuse(format!("event {} is a {}", event.index, event.kind)));
    }
    if let Some(condition) = event.conditions.first()
        && (event.conditions.len() != 1
            || !matches!(condition.test.as_str(), "is_set" | "answer")
            || !matches!(event.kind.as_str(), "drive" | "readout"))
    {
        return Err(refuse(format!(
            "event {} is in a nested or computed branch",
            event.index
        )));
    }
    Ok(())
}
// [/docs:check]

// [docs:units]
fn units(events: &[Event]) -> Result<Vec<Vec<&Event>>, Error> {
    let mut groups = BTreeMap::new();
    let mut units: Vec<Vec<&Event>> = Vec::new();
    for event in events {
        if matches!(event.kind.as_str(), "wait" | "sync" | "frame_update") {
            continue;
        }
        check(event)?;
        if let Some(condition) = event.conditions.first() {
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
    Ok(units)
}
// [/docs:units]

/// Lower one controller part. Waits, syncs and frame changes are already
/// reflected in the pulse timings and frames read by the sequencer.
// [docs:lower]
pub fn lower(json: &[u8]) -> ExampleResult<ToyProgram> {
    let program: Program = serde_json::from_slice(json)?;
    if program.format != "cudaq-pulse.controller/1" {
        return Err(refuse("the toy sequencer reads cudaq-pulse.controller/1 only").into());
    }
    let mut toy = ToyProgram::new(&program)?;
    let units = units(&program.events)?;
    for unit in units {
        if unit[0].conditions.is_empty() {
            toy.emit(unit[0])?;
        } else {
            toy.branch(&unit)?;
        }
    }
    Ok(toy)
}
// [/docs:lower]

/// A pulse or classical call read back from the instructions.
#[derive(Clone, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub struct PlayedEvent {
    pub kind: &'static str,
    pub line: i64,
    pub start_cycles: i64,
    pub duration_cycles: Option<i64>,
}

impl ToyProgram {
    fn timed_listing(&self) -> Result<Vec<(i64, &str)>, Error> {
        let mut now = 0_i64;
        let mut branched_at = 0;
        let mut found = Vec::new();
        for instruction in &self.code {
            let mut words = instruction.split_ascii_whitespace();
            let Some(op) = words.next() else { continue };
            match op {
                "wait" => self.advance(&mut now, words.next())?,
                "branch" => branched_at = now,
                label if label.starts_with("else") => now = branched_at,
                _ => found.push((now, instruction.as_str())),
            }
        }
        Ok(found)
    }

    fn advance(&self, now: &mut i64, step: Option<&str>) -> Result<(), Error> {
        let count = required(step, "a wait count")?
            .parse::<i64>()
            .map_err(|_| refuse("invalid wait count"))?;
        *now = count
            .checked_mul(self.timestep)
            .and_then(|cycles| now.checked_add(cycles))
            .ok_or_else(|| refuse("wait exceeds the cycle range"))?;
        Ok(())
    }

    fn samples(&self, operand: &str) -> Result<i64, Error> {
        let entry = operand
            .strip_prefix('w')
            .and_then(|number| number.parse::<usize>().ok())
            .and_then(|index| self.waveforms.get(index))
            .ok_or_else(|| refuse("invalid waveform table entry"))?;
        i64::try_from(entry.re.len()).map_err(|_| refuse("waveform is too long"))
    }

    // [docs:read_back]
    /// Read plays, acquisitions, calls and answers back from the listing.
    pub fn events(&self) -> Result<Vec<PlayedEvent>, Error> {
        let mut found = Vec::new();
        for (now, instruction) in self.timed_listing()? {
            let words = instruction.split_ascii_whitespace().collect::<Vec<_>>();
            let (kind, line, duration) = match words.as_slice() {
                [op @ ("play" | "acquire"), channel, waveform, ..] => {
                    let line = self
                        .channels
                        .iter()
                        .find(|(name, _)| name == channel)
                        .map(|(_, line)| *line);
                    let kind = if *op == "play" { "drive" } else { "readout" };
                    (
                        kind,
                        required(line, "a known channel")?,
                        Some(self.samples(waveform)?),
                    )
                }
                [op @ ("submit" | "answer" | "poll"), link, ..] => {
                    let line = link.strip_prefix('L').and_then(|id| id.parse().ok());
                    let kind = if *op == "submit" { "submit" } else { "answer" };
                    (kind, required(line, "a known decoder link")?, None)
                }
                _ => continue,
            };
            found.push(PlayedEvent {
                kind,
                line,
                start_cycles: now,
                duration_cycles: duration,
            });
        }
        Ok(found)
    }
    // [/docs:read_back]

    fn ready_bits(&self) -> Result<BTreeMap<&str, i64>, Error> {
        let mut ready = BTreeMap::new();
        for (start, instruction) in self.timed_listing()? {
            let words = instruction.split_ascii_whitespace().collect::<Vec<_>>();
            if let ["acquire", _, waveform, _, bit] = words.as_slice() {
                let at = start
                    .checked_add(self.samples(waveform)?)
                    .and_then(|end| end.checked_add(self.feedback_latency))
                    .ok_or_else(|| refuse("feedback falls outside the cycle range"))?;
                ready.insert(*bit, at);
            }
        }
        Ok(ready)
    }

    fn peer_latency(&self, receiver: i64) -> i64 {
        match &self.peer_latency {
            Some(PeerLatency::All(cycles)) => *cycles,
            Some(PeerLatency::Receivers(peers)) => peers.get(&receiver).copied().unwrap_or(0),
            None => 0,
        }
    }
}

/// An instruction issued by one sequencer during a shot.
#[derive(Debug, Eq, PartialEq)]
pub struct Issued<'a> {
    pub controller: i64,
    pub start_cycles: i64,
    pub counter: usize,
    pub instruction: &'a str,
}

impl Issued<'_> {
    pub fn plays(&self) -> bool {
        self.instruction.starts_with("play ") || self.instruction.starts_with("acquire ")
    }
}

impl fmt::Display for Issued<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "controller {} at {:>3}: {}",
            self.controller, self.start_cycles, self.instruction
        )
    }
}

/// Emulate the toy controllers with fixed measurement and decoder outcomes.
pub fn run<'a>(
    programs: &'a [ToyProgram],
    outcomes: &BTreeMap<&str, bool>,
) -> Result<Vec<Issued<'a>>, Error> {
    let mut ready = BTreeMap::new();
    for program in programs {
        for (bit, at) in program.ready_bits()? {
            ready.insert(bit, (program, at));
        }
    }

    let mut issued = Vec::new();
    for program in programs {
        let targets: BTreeMap<_, _> = program
            .code
            .iter()
            .enumerate()
            .filter_map(|(index, opcode)| opcode.strip_suffix(':').map(|label| (label, index)))
            .collect();
        let mut now = 0;
        let mut counter = 0;
        while let Some(instruction) = program.code.get(counter) {
            let mut words = instruction.split_ascii_whitespace();
            let Some(op) = words.next() else {
                counter += 1;
                continue;
            };
            if !instruction.ends_with(':') {
                issued.push(Issued {
                    controller: program.controller,
                    start_cycles: now,
                    counter,
                    instruction,
                });
            }
            let next = counter + 1;
            let jump = |label: Option<&str>| -> Result<usize, Error> {
                required(
                    label
                        .and_then(|label| targets.get(label))
                        .copied()
                        .filter(|jump| *jump >= next),
                    "a forward jump target",
                )
            };
            counter = match op {
                "wait" => {
                    program.advance(&mut now, words.next())?;
                    next
                }
                "jump" => jump(words.next())?,
                "branch" => {
                    let bit = required(words.next(), "a branch bit")?;
                    let inverted = bit.starts_with('!');
                    let bit = bit.trim_start_matches('!');
                    if let Some((sender, at)) = ready.get(bit) {
                        let latency = if sender.controller == program.controller {
                            0
                        } else {
                            sender.peer_latency(program.controller)
                        };
                        let ready_at = at
                            .checked_add(latency)
                            .ok_or_else(|| refuse("feedback falls outside the cycle range"))?;
                        if now < ready_at {
                            return Err(refuse(format!(
                                "controller {} branches on {bit} at cycle {now}, before cycle {ready_at}, when it has it",
                                program.controller
                            )));
                        }
                    }
                    if outcomes.get(bit).copied().unwrap_or_default() != inverted {
                        jump(words.next())?
                    } else {
                        next
                    }
                }
                _ => next,
            };
        }
    }
    issued.sort_by_key(|step| (step.start_cycles, step.controller));
    Ok(issued)
}

// [docs:backend]
/// The toy pass and its instruction reader.
pub struct ToyBackend;

impl ToyBackend {
    pub fn emit(&self, bytes: &[u8]) -> ExampleResult<ToyProgram> {
        lower(bytes)
    }

    pub fn events(&self, artifact: &ToyProgram) -> Result<Vec<PlayedEvent>, Error> {
        artifact.events()
    }

    pub fn run<'a>(&self, artifact: &'a ToyProgram) -> Result<Vec<Issued<'a>>, Error> {
        run(std::slice::from_ref(artifact), &BTreeMap::new())
    }
}
// [/docs:backend]

// [docs:target]
/// The toy QPU, with its wired controllers and decoder link.
pub fn target() -> ExampleResult<Target> {
    let fixture: serde_json::Value =
        serde_json::from_str(include_str!("../../../docs/rust/targets/isa_limits.json"))?;
    Ok(Target::from_json(fixture["clocked"].to_string())?)
}
// [/docs:target]

// [docs:ramsey]
pub fn ramsey_then_reset(target: &Target) -> BuildResult<Kernel<'_>> {
    Kernel::new("ramsey_then_reset", target, |kernel| {
        let qudit = kernel.qudit(0)?;
        let mut drive = kernel.drive_line(&qudit)?;
        let mut readout = kernel.readout_line(&qudit)?;
        let half = kernel.gaussian(40, 0.25, 10)?;
        let flip = kernel.gaussian(40, 0.5, 10)?;
        let probe = kernel.square(200, 0.05)?;

        kernel.drive(&mut drive, half)?;
        kernel.shift_frequency(drive.tone(), 2.0e6)?;
        kernel.wait(&mut drive, 100)?;
        kernel.shift_phase(drive.tone(), FRAC_PI_2)?;
        kernel.drive(&mut drive, half)?;
        kernel.shift_frequency(drive.tone(), -2.0e6)?;

        kernel.sync(&mut [(&mut drive).into(), (&mut readout).into()])?;
        let outcome = kernel.readout(&mut readout, probe)?;
        kernel.sync(&mut [(&mut drive).into(), (&mut readout).into()])?;
        kernel.if_(outcome, |kernel, excited| {
            if excited {
                kernel.drive(&mut drive, flip)?;
            }
            Ok(())
        })
    })
}
// [/docs:ramsey]

#[derive(Deserialize)]
struct ValidationFixture {
    cases: Vec<ValidationCase>,
}

#[derive(Deserialize)]
struct ValidationCase {
    name: String,
    #[serde(flatten)]
    outcome: ValidationOutcome,
}

#[derive(Deserialize)]
#[serde(tag = "status", rename_all = "snake_case")]
enum ValidationOutcome {
    Pass {
        program: serde_json::Value,
        expected_program_count: usize,
        expected_events: Vec<ValidationEvent>,
    },
    Refused {
        program: serde_json::Value,
        detail: String,
    },
    Skip,
}

#[derive(Deserialize)]
struct ValidationEvent {
    kind: String,
    line: i64,
    start_cycles: i64,
    duration_cycles: Option<i64>,
}

/// The result of replaying the Python toy backend validation corpus.
pub struct Validation {
    passed: usize,
    pub skipped: Vec<String>,
}

impl fmt::Display for Validation {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "backend 'toy': {} passed, {} skipped",
            self.passed,
            self.skipped.len()
        )
    }
}

fn event_group(kind: &str, line: i64) -> (bool, i64) {
    (matches!(kind, "call" | "submit" | "answer"), line)
}

fn same_timing(mut played: Vec<PlayedEvent>, mut expected: Vec<ValidationEvent>) -> bool {
    played.sort_by_key(|row| event_group(row.kind, row.line));
    expected.sort_by_key(|row| event_group(&row.kind, row.line));
    played.len() == expected.len()
        && played.iter().zip(&expected).all(|(event, reference)| {
            let kind = if reference.kind == "call" {
                "submit"
            } else {
                &reference.kind
            };
            event.kind == kind
                && event.line == reference.line
                && event.start_cycles == reference.start_cycles
                && (event.duration_cycles == reference.duration_cycles
                    || (event_group(kind, event.line).0 && event.duration_cycles.is_none()))
        })
}

impl ToyBackend {
    /// Replay the reference controller exports and compare the events read
    /// back from the emitted code. Return the reference compiler's skips.
    pub fn validate(&self) -> ExampleResult<Validation> {
        let fixture: ValidationFixture = serde_json::from_str(include_str!(
            "../../../tests/parity/toy_backend_validation.json"
        ))?;
        let mut report = Validation {
            passed: 0,
            skipped: Vec::new(),
        };
        for ValidationCase { name, outcome } in fixture.cases {
            match outcome {
                ValidationOutcome::Pass {
                    program,
                    expected_program_count,
                    expected_events,
                } => {
                    let bytes = serde_json::to_vec(&program)?;
                    let artifact = self
                        .emit(&bytes)
                        .map_err(|error| refuse(format!("{name}: {error}")))?;
                    if expected_program_count != 1
                        || !same_timing(self.events(&artifact)?, expected_events)
                    {
                        return Err(refuse(format!(
                            "{name}: listing differs from the controller schedule"
                        ))
                        .into());
                    }
                    report.passed += 1;
                }
                ValidationOutcome::Refused { program, detail } => {
                    let bytes = serde_json::to_vec(&program)?;
                    match self.emit(&bytes) {
                        Err(error) if detail.ends_with(&error.to_string()) => report.passed += 1,
                        Err(error) => {
                            return Err(
                                refuse(format!("{name}: unexpected refusal {error}")).into()
                            );
                        }
                        Ok(_) => {
                            return Err(refuse(format!(
                                "{name}: the sequencer accepted a refusal probe"
                            ))
                            .into());
                        }
                    }
                }
                ValidationOutcome::Skip => report.skipped.push(name),
            }
        }
        Ok(report)
    }
}
