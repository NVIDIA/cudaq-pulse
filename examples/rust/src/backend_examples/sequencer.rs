// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Lower independent channels to a small sequencer instruction set.

// [docs:sequencer_imports]
use std::{
    collections::{BTreeMap, BTreeSet},
    fmt::{self, Write},
};

use cudaq_pulse::{
    backends::{Backend, BackendError, FlatEvent, FlatGain, FlatProgram, TimedInstruction},
    export::{
        Expression, Scalar, ShapeKey, Waveform, WaveformSamples, evaluate_expression,
        sample_waveform, shape_key,
    },
};
use serde_json::{Value, json};

use super::{general, incompatible, needed};
// [/docs:sequencer_imports]

// [docs:sequencer_records]
#[derive(Clone, Copy, Eq, PartialEq)]
struct Guard {
    readout: i64,
    arm: bool,
}

impl fmt::Display for Guard {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let test = if self.arm { "" } else { "not " };
        write!(f, "if {test}m{}: ", self.readout)
    }
}

struct Pulse<'a> {
    frequency: f64,
    phase: f64,
    gain: FlatGain,
    waveform: &'a Waveform,
}

enum StepKind<'a> {
    Play(Pulse<'a>, Option<i64>),
    Wait,
    WaitRegister {
        answer: i64,
        max_length: i64,
    },
    Send {
        function: &'a str,
        measurements: &'a [i64],
    },
    Receive(i64),
}

struct Step<'a> {
    index: i64,
    lane: Lane,
    start: i64,
    length: i64,
    guard: Option<Guard>,
    kind: StepKind<'a>,
}
// [/docs:sequencer_records]

#[derive(Clone, Copy, Eq, Ord, PartialEq, PartialOrd)]
enum Lane {
    Pulse(i64),
    Link(i64),
}

impl Lane {
    fn id(self) -> i64 {
        match self {
            Self::Pulse(line) | Self::Link(line) => line,
        }
    }

    fn unit(self, timestep: i64) -> i64 {
        match self {
            Self::Pulse(_) => timestep,
            Self::Link(_) => 1,
        }
    }
}

fn channel_rows(program: &FlatProgram) -> Result<Vec<Channel>, BackendError> {
    let mut channels = Vec::new();
    let mut names = BTreeSet::new();
    for line in &program.lines {
        let name = format!("{}{}", line.role, line.qudit);
        if !names.insert(name.clone()) {
            return Err(incompatible(format!(
                "line {} is a second {} line of qudit {}; this box has one channel per role and qudit",
                line.line, line.role, line.qudit
            )));
        }
        channels.push(Channel {
            name,
            lane: Lane::Pulse(line.line),
            code: Vec::new(),
        });
    }
    for (&id, link) in &program.links {
        channels.push(Channel {
            name: format!("link:{}", link.name.as_deref().unwrap_or("None")),
            lane: Lane::Link(id),
            code: Vec::new(),
        });
    }
    Ok(channels)
}

fn guard(event: &FlatEvent) -> Result<Option<Guard>, BackendError> {
    match event.conditions.as_slice() {
        [] => Ok(None),
        [condition] if condition.test == "is_set" => match condition.readouts.as_slice() {
            [readout] if condition.answers.is_empty() => Ok(Some(Guard {
                readout: *readout,
                arm: condition.arm,
            })),
            _ => Err(incompatible(format!(
                "event {} needs one measurement register",
                event.index
            ))),
        },
        _ => Err(incompatible(format!(
            "event {} tests more than one measurement register",
            event.index
        ))),
    }
}

fn expression_answers(expression: &Expression, answers: &mut BTreeSet<usize>) {
    match expression {
        Expression::Answer { answer, .. } => {
            answers.insert(*answer);
        }
        Expression::Operation(operation) => {
            for child in operation
                .of
                .iter()
                .chain(operation.terms.iter().flat_map(|term| &term.of))
            {
                expression_answers(child, answers);
            }
        }
        _ => {}
    }
}

fn register_wait(
    event: &FlatEvent,
    length: i64,
    expression: &Expression,
) -> Result<StepKind<'static>, BackendError> {
    let mut answers = BTreeSet::new();
    expression_answers(expression, &mut answers);
    let (1, Some(answer), Some(max_length)) =
        (answers.len(), answers.first().copied(), event.max_cycles)
    else {
        return Err(incompatible(format!(
            "the wait {} needs one answer and an upper bound",
            event.index
        )));
    };
    if max_length < length {
        return Err(incompatible(format!(
            "wait {} has reversed bounds",
            event.index
        )));
    }
    for value in [length, max_length] {
        let answers = BTreeMap::from([(answer, vec![Scalar::Float(value as f64)])]);
        let computed = evaluate_expression(expression, &BTreeMap::new(), &answers);
        if !matches!(computed, Ok(Scalar::Int(cycles)) if cycles == value)
            && !matches!(computed, Ok(Scalar::Float(cycles)) if cycles == value as f64)
        {
            return Err(incompatible(format!(
                "the wait {} is not its answer in clock cycles",
                event.index
            )));
        }
    }
    Ok(StepKind::WaitRegister {
        answer: answer as i64,
        max_length,
    })
}

// [docs:sequencer_reader]
fn read_steps(program: &FlatProgram) -> Result<Vec<Step<'_>>, BackendError> {
    let mut steps = Vec::new();
    for event in &program.events {
        let kind = event.kind.as_str();
        if kind == "sync" {
            continue;
        }
        if !matches!(kind, "drive" | "readout" | "wait" | "submit" | "answer") {
            return Err(incompatible(format!("no instruction for a {kind}")));
        }
        let guard = guard(event)?;
        let start = needed(event.start_cycles, "a start cycle")?;
        let length = needed(event.duration_cycles, "a duration")?;
        let lane = if matches!(kind, "submit" | "answer") {
            Lane::Link(needed(event.link, "a link index")?)
        } else {
            Lane::Pulse(needed(event.line, "a line index")?)
        };

        let kind = match kind {
            "drive" | "readout" => {
                let (Some(frequency), None) = (event.frequency_hz, event.tone) else {
                    return Err(incompatible(format!(
                        "event {} changes a tone at run time",
                        event.index
                    )));
                };
                let pulse = Pulse {
                    frequency,
                    phase: needed(event.phase_rad, "a phase")?,
                    gain: needed(event.amplitude, "a pulse gain")?,
                    waveform: needed(event.waveform.as_ref(), "a waveform")?,
                };
                StepKind::Play(pulse, (kind == "readout").then_some(event.index))
            }
            "wait" => match &event.length {
                Some(expression) => register_wait(event, length, expression)?,
                None => StepKind::Wait,
            },
            "submit" => StepKind::Send {
                function: needed(event.function.as_deref(), "a function name")?,
                measurements: &event.measurements,
            },
            "answer" => StepKind::Receive(event.index),
            _ => unreachable!(),
        };
        steps.push(Step {
            index: event.index,
            lane,
            start,
            length,
            guard,
            kind,
        });
    }
    steps.sort_by_key(|step| (step.start, step.index));
    Ok(steps)
}
// [/docs:sequencer_reader]

enum Operation {
    Play {
        wave: usize,
        gain: f64,
        phase: f64,
        register: Option<i64>,
    },
    Wait,
    WaitRegister {
        answer: i64,
        unit: i64,
        max_ticks: i64,
    },
    Send {
        function: String,
        measurements: Vec<i64>,
    },
    Receive(i64),
}

struct Run {
    guard: Option<Guard>,
    operation: Operation,
    ticks: i64,
}

impl Run {
    fn kind(&self) -> &'static str {
        match self.operation {
            Operation::Play {
                register: Some(_), ..
            } => "readout",
            Operation::Play { register: None, .. } => "drive",
            Operation::Wait | Operation::WaitRegister { .. } => "wait",
            Operation::Send { .. } => "submit",
            Operation::Receive(_) => "answer",
        }
    }

    fn register(&self) -> Option<i64> {
        match self.operation {
            Operation::Play { register, .. } => register,
            _ => None,
        }
    }
}

impl fmt::Display for Run {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if let Some(guard) = self.guard {
            write!(f, "{guard}")?;
        }
        let ticks = self.ticks;
        match &self.operation {
            Operation::Play {
                wave,
                gain,
                phase,
                register,
            } => {
                let name = if register.is_some() {
                    "acquire"
                } else {
                    "drive"
                };
                write!(
                    f,
                    "{name} w{wave} gain={} phase={} for {ticks}",
                    general(*gain),
                    general(*phase)
                )?;
                if let Some(register) = register {
                    write!(f, " into m{register}")?;
                }
                Ok(())
            }
            Operation::Wait => write!(f, "wait {ticks}"),
            Operation::WaitRegister {
                answer,
                unit,
                max_ticks,
            } => {
                write!(f, "wait_reg r{answer}/{unit} min={ticks} max={max_ticks}")
            }
            Operation::Send {
                function,
                measurements,
            } => {
                let arguments = measurements
                    .iter()
                    .map(|value| format!("m{value}"))
                    .collect::<Vec<_>>();
                write!(f, "send {function}({}) for {ticks}", arguments.join(", "))
            }
            Operation::Receive(register) => write!(f, "recv r{register}"),
        }
    }
}

struct Arm {
    lead: i64,
    run: Run,
}

enum Instruction {
    Frequency(f64),
    Idle(i64),
    Timed {
        primary: Run,
        alternate: Option<Arm>,
    },
}

struct Channel {
    name: String,
    lane: Lane,
    code: Vec<Instruction>,
}

// [docs:sequencer_listing]
/// Waveform memory and the instructions for each physical channel and link.
pub struct Listing {
    timestep: i64,
    pub waveforms: Vec<WaveformSamples>,
    channels: Vec<Channel>,
}
// [/docs:sequencer_listing]

impl Listing {
    /// Deliberately move instructions earlier for the tutorial's validation example.
    pub fn shorten_idles(&mut self) {
        for instruction in self
            .channels
            .iter_mut()
            .flat_map(|channel| &mut channel.code)
        {
            if let Instruction::Idle(ticks) = instruction {
                *ticks -= 1;
            }
        }
    }

    pub fn text(&self) -> String {
        let mut output = format!("timestep: {} cycles", self.timestep);
        for (index, samples) in self.waveforms.iter().enumerate() {
            write!(output, "\nw{index}: {} samples", samples.re.len()).unwrap();
        }
        for channel in &self.channels {
            let unit = if matches!(channel.lane, Lane::Link(_)) {
                "clock cycles"
            } else {
                "timesteps"
            };
            write!(output, "\n{} (times in {unit}):", channel.name).unwrap();
            for instruction in &channel.code {
                match instruction {
                    Instruction::Frequency(value) => {
                        write!(output, "\n    set_freq {value:.0}").unwrap()
                    }
                    Instruction::Idle(ticks) => write!(output, "\n    idle {ticks}").unwrap(),
                    Instruction::Timed { primary, alternate } => {
                        write!(output, "\n    {primary}").unwrap();
                        if let Some(arm) = alternate {
                            output.push_str(" else: ");
                            if arm.lead > 0 {
                                write!(output, "idle {}; ", arm.lead).unwrap();
                            }
                            write!(output, "{}", arm.run).unwrap();
                        }
                    }
                }
            }
        }
        output
    }

    // [docs:sequencer_readback]
    /// Read back timing directly from the emitted instructions.
    pub fn read_back(&self) -> Vec<TimedInstruction> {
        let mut events = Vec::new();
        for channel in &self.channels {
            let mut cursor = 0;
            let unit = channel.lane.unit(self.timestep);
            let mut record = |run: &Run, start_cycles| {
                events.push(TimedInstruction {
                    kind: run.kind().into(),
                    line: channel.lane.id(),
                    start_cycles,
                    duration_cycles: run.ticks * unit,
                });
            };
            for instruction in &channel.code {
                match instruction {
                    Instruction::Frequency(_) => {}
                    Instruction::Idle(ticks) => cursor += *ticks * unit,
                    Instruction::Timed { primary, alternate } => {
                        record(primary, cursor);
                        let ticks = if let Some(arm) = alternate {
                            record(&arm.run, cursor + arm.lead * unit);
                            primary.ticks.max(arm.lead + arm.run.ticks)
                        } else {
                            primary.ticks
                        };
                        cursor += ticks * unit;
                    }
                }
            }
        }
        events.sort_by_key(|event| event.start_cycles);
        events
    }
    // [/docs:sequencer_readback]
}

#[derive(Default)]
struct Placement {
    cursor: i64,
    previous_start: i64,
    frequency: Option<f64>,
    previous_frequency: Option<f64>,
}

#[derive(Default)]
struct Waveforms {
    samples: Vec<WaveformSamples>,
    shapes: Vec<(ShapeKey, bool)>,
}

impl Waveforms {
    fn store(
        &mut self,
        pulse: &Pulse<'_>,
        length: i64,
        samples_per_cycle: i64,
    ) -> Result<usize, BackendError> {
        let shape = needed(
            shape_key(Some(pulse.waveform)),
            "a waveform with a known shape",
        )?;
        let key = (shape, pulse.gain.magnitude() == 0.0);
        if let Some(index) = self.shapes.iter().position(|stored| *stored == key) {
            return Ok(index);
        }
        let mut samples = sample_waveform(pulse.waveform, length, samples_per_cycle, 1)
            .map_err(|error| incompatible(error.to_string()))?;
        pulse.gain.normalize(&mut samples);
        let index = self.samples.len();
        self.shapes.push(key);
        self.samples.push(samples);
        Ok(index)
    }
}

fn operation(
    step: &Step<'_>,
    unit: i64,
    sample_rate: i64,
    waveforms: &mut Waveforms,
) -> Result<(Operation, Option<f64>), BackendError> {
    let (operation, frequency) = match &step.kind {
        StepKind::Play(pulse, register) => (
            Operation::Play {
                wave: waveforms.store(pulse, step.length, sample_rate)?,
                gain: pulse.gain.magnitude(),
                phase: pulse.phase,
                register: *register,
            },
            Some(pulse.frequency),
        ),
        StepKind::Wait => (Operation::Wait, None),
        StepKind::WaitRegister { answer, max_length } => (
            Operation::WaitRegister {
                answer: *answer,
                unit,
                max_ticks: max_length / unit,
            },
            None,
        ),
        StepKind::Send {
            function,
            measurements,
        } => (
            Operation::Send {
                function: (*function).into(),
                measurements: measurements.to_vec(),
            },
            None,
        ),
        StepKind::Receive(register) => (Operation::Receive(*register), None),
    };
    Ok((operation, frequency))
}

fn place(
    step: Step<'_>,
    channel: &mut Channel,
    placement: &mut Placement,
    timestep: i64,
    samples_per_cycle: i64,
    waveforms: &mut Waveforms,
) -> Result<(), BackendError> {
    let unit = step.lane.unit(timestep);
    if step.start < 0 || step.length < 0 || step.start % unit != 0 || step.length % unit != 0 {
        return Err(incompatible(format!(
            "step {} is off the timestep",
            step.index
        )));
    }
    let end = needed(step.start.checked_add(step.length), "an end cycle in range")?;
    let (operation, frequency) = operation(&step, unit, samples_per_cycle, waveforms)?;
    let run = Run {
        guard: step.guard,
        operation,
        ticks: step.length / unit,
    };
    if step.start < placement.cursor {
        let busy = || {
            incompatible(format!(
                "step {} starts at cycle {} while its channel is busy until cycle {}; a channel runs one instruction at a time",
                step.index, step.start, placement.cursor
            ))
        };
        let Some(Instruction::Timed { primary, alternate }) = channel.code.last_mut() else {
            return Err(busy());
        };
        let opposite = matches!((primary.guard, run.guard), (Some(a), Some(b)) if a.readout == b.readout && a.arm != b.arm);
        if alternate.is_some() || !opposite || placement.previous_frequency != frequency {
            return Err(busy());
        }
        let lead = (step.start - placement.previous_start) / unit;
        let mut run = run;
        run.guard = None;
        *alternate = Some(Arm { lead, run });
        placement.cursor = placement.cursor.max(end);
        return Ok(());
    }
    if step.start > placement.cursor {
        channel
            .code
            .push(Instruction::Idle((step.start - placement.cursor) / unit));
    }
    if let Some(frequency) = frequency
        && Some(frequency) != placement.frequency
    {
        channel.code.push(Instruction::Frequency(frequency));
        placement.frequency = Some(frequency);
    }
    channel.code.push(Instruction::Timed {
        primary: run,
        alternate: None,
    });
    placement.cursor = end;
    placement.previous_start = step.start;
    placement.previous_frequency = frequency;
    Ok(())
}

// [docs:sequencer_lower]
fn lower(program: &FlatProgram, timestep: i64) -> Result<Listing, BackendError> {
    let mut channels = channel_rows(program)?;
    let steps = read_steps(program)?;
    let sample_rate = program
        .limits
        .as_ref()
        .and_then(|limits| limits.sample_rate_ghz);
    let samples_per_cycle = sample_rate.map_or(1.0, |rate| rate / program.clock_ghz);
    if timestep <= 0
        || !(1.0..i64::MAX as f64).contains(&samples_per_cycle)
        || samples_per_cycle.fract() != 0.0
    {
        return Err(incompatible(
            "the sequencer needs a positive timestep and whole samples per cycle",
        ));
    }
    let mut waveforms = Waveforms::default();
    let mut placements: BTreeMap<_, _> = channels
        .iter()
        .enumerate()
        .map(|(index, channel)| (channel.lane, (index, Placement::default())))
        .collect();
    for step in steps {
        let (index, placement) =
            needed(placements.get_mut(&step.lane), "a known sequencer channel")?;
        place(
            step,
            &mut channels[*index],
            placement,
            timestep,
            samples_per_cycle as i64,
            &mut waveforms,
        )?;
    }
    Ok(Listing {
        timestep,
        waveforms: waveforms.samples,
        channels,
    })
}
// [/docs:sequencer_lower]

/// The dry-run hardware adapter cycles through fixed measurement outcomes.
pub struct SequencerBackend {
    timestep: i64,
    outcomes: Vec<i64>,
}

impl Default for SequencerBackend {
    fn default() -> Self {
        Self {
            timestep: 4,
            outcomes: vec![0],
        }
    }
}

impl SequencerBackend {
    pub fn with_outcomes(mut self, outcomes: Vec<i64>) -> Self {
        self.outcomes = outcomes;
        self
    }
}

// [docs:sequencer_backend]
impl Backend for SequencerBackend {
    type Artifact = Listing;
    type Output = Vec<BTreeMap<String, i64>>;

    fn name(&self) -> &str {
        "sequencer"
    }

    // [docs:sequencer_control_system]
    fn control_system(&self) -> Value {
        json!({
            "controllers": [{
                "clock_ghz": 1.0,
                "cycles_per_timestep": self.timestep,
                "sample_rate_ghz": 1.0,
                "min_pulse_cycles": 16,
                "waveform_memory_samples": 16384,
                "max_frequencies_per_line": 4,
                "max_amplitude": 1.0,
                "feedback_latency_cycles": 200,
            }],
        })
    }
    // [/docs:sequencer_control_system]

    fn emit(&self, program: &FlatProgram) -> Result<Listing, BackendError> {
        FlatProgram::check_format(&program.format)?;
        lower(program, self.timestep)
    }

    // [docs:sequencer_dry_run]
    fn run(&self, listing: &Listing, shots_count: usize) -> Result<Self::Output, BackendError> {
        let mut registers = Vec::new();
        for instruction in listing.channels.iter().flat_map(|channel| &channel.code) {
            if let Instruction::Timed { primary, alternate } = instruction {
                registers.extend(primary.register());
                registers.extend(alternate.as_ref().and_then(|arm| arm.run.register()));
            }
        }
        let mut outcomes = self.outcomes.iter().copied().cycle();
        Ok((0..shots_count)
            .map(|_| {
                registers
                    .iter()
                    .map(|register| (format!("m{register}"), outcomes.next().unwrap_or(0)))
                    .collect()
            })
            .collect())
    }
    // [/docs:sequencer_dry_run]

    fn events(&self, listing: &Listing) -> Option<Vec<Vec<TimedInstruction>>> {
        Some(vec![listing.read_back()])
    }
}
// [/docs:sequencer_backend]
