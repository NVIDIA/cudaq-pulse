// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Compose the integer-MHz instruments used by the hardware wiring examples.

use std::{collections::BTreeMap, rc::Rc};

use serde_json::{Value, json};

use crate::ExampleResult;

#[derive(Debug)]
pub struct Reference {
    pub name: String,
    pub mhz: u64,
}

#[derive(Debug)]
pub struct Sequencer {
    pub name: String,
    pub clock_mhz: u64,
    pub reference: Rc<Reference>,
    pub issue_cycles: u64,
}

#[derive(Debug)]
pub struct Tones {
    pub name: String,
    pub count: u64,
}

#[derive(Debug)]
pub struct Memory {
    pub name: String,
    pub samples: u64,
}

#[derive(Clone, Debug)]
pub struct Dac {
    pub name: String,
    pub rate_mhz: u64,
    pub grid_samples: u64,
    pub min_samples: u64,
}

#[derive(Clone, Debug)]
pub struct Output {
    pub name: String,
    pub sequencer: Rc<Sequencer>,
    pub dacs: Vec<Dac>,
    pub tones: Rc<Tones>,
    pub memory: Rc<Memory>,
}

#[derive(Debug)]
pub struct Input {
    pub name: String,
    pub sequencer: Rc<Sequencer>,
    pub adc_name: String,
    pub adc_rate_mhz: u64,
    pub adc_pipeline_ns: f64,
    pub discriminator: String,
    pub discriminator_latency_ns: f64,
    pub tones: Rc<Tones>,
}

#[derive(Clone, Copy, Debug)]
pub enum Stage {
    Cable { delay_ns: f64, loss_db: f64 },
    Attenuator(f64),
    Amplifier(f64),
}

impl Stage {
    fn delay(self) -> f64 {
        match self {
            Self::Cable { delay_ns, .. } => delay_ns,
            Self::Attenuator(_) | Self::Amplifier(_) => 0.0,
        }
    }

    fn gain(self) -> f64 {
        match self {
            Self::Cable { loss_db, .. } | Self::Attenuator(loss_db) => -loss_db,
            Self::Amplifier(gain_db) => gain_db,
        }
    }

    fn description(self) -> String {
        let kind = match self {
            Self::Cable { .. } => "Cable",
            Self::Attenuator(_) => "Attenuator",
            Self::Amplifier(_) => "Amplifier",
        };
        format!("{kind} {}", numeric(self.delay()))
    }
}

#[derive(Clone, Debug)]
pub enum Line {
    Drive {
        output: Rc<Output>,
        element: i64,
        stages: Vec<Stage>,
    },
    Probe {
        output: Rc<Output>,
        element: i64,
        stages: Vec<Stage>,
    },
    Return {
        input: Rc<Input>,
        element: i64,
        stages: Vec<Stage>,
    },
}

impl Line {
    fn kind(&self) -> &'static str {
        match self {
            Self::Drive { .. } => "drive",
            Self::Probe { .. } => "probe",
            Self::Return { .. } => "return",
        }
    }

    fn element(&self) -> i64 {
        match self {
            Self::Drive { element, .. }
            | Self::Probe { element, .. }
            | Self::Return { element, .. } => *element,
        }
    }

    fn output(&self) -> Option<&Rc<Output>> {
        match self {
            Self::Drive { output, .. } | Self::Probe { output, .. } => Some(output),
            Self::Return { .. } => None,
        }
    }

    fn input(&self) -> Option<&Rc<Input>> {
        match self {
            Self::Return { input, .. } => Some(input),
            _ => None,
        }
    }

    fn stages(&self) -> &[Stage] {
        match self {
            Self::Drive { stages, .. }
            | Self::Probe { stages, .. }
            | Self::Return { stages, .. } => stages,
        }
    }

    fn delay(&self) -> f64 {
        self.stages().iter().copied().map(Stage::delay).sum()
    }

    fn description(&self) -> String {
        let element = self.element();
        let ends = match self {
            Self::Drive { output, .. } => format!("{} -> element {element} drive", output.name),
            Self::Probe { output, .. } => format!("{} -> element {element} readout", output.name),
            Self::Return { input, .. } => format!("element {element} readout -> {}", input.name),
        };
        // A lossless line reports positive zero even when its cable carries zero loss.
        let gain = self.stages().iter().copied().map(Stage::gain).sum::<f64>() + 0.0;
        format!(
            "{ends} via {}: {}, {gain:+} dB",
            stages_text(self.stages(), ", "),
            ns(self.delay())
        )
    }
}

#[derive(Clone, Debug)]
pub struct Wire {
    pub source: Rc<Input>,
    pub from_discriminator: bool,
    pub target: Rc<Sequencer>,
    pub link_ns: f64,
    pub measured_ns: Option<f64>,
}

impl Wire {
    fn description(&self) -> String {
        let name = if self.from_discriminator {
            &self.source.discriminator
        } else {
            &self.source.name
        };
        format!(
            "{name} -> {} via link {}",
            self.target.name,
            ns(self.link_ns)
        )
    }
}

#[derive(Clone, Debug)]
pub struct Rack {
    pub sequencers: Vec<Rc<Sequencer>>,
    pub lines: Vec<Line>,
    pub wires: Vec<Wire>,
}

pub struct DerivedRack {
    pub control_system: Value,
    pub round_trips_ns: BTreeMap<i64, f64>,
    pub graph: String,
    pub explanation: String,
}

fn unique<T>(parts: impl IntoIterator<Item = Rc<T>>) -> Vec<Rc<T>> {
    let mut result = Vec::new();
    for part in parts {
        if !result.iter().any(|previous| Rc::ptr_eq(previous, &part)) {
            result.push(part);
        }
    }
    result
}

fn stages_text(stages: &[Stage], separator: &str) -> String {
    if stages.is_empty() {
        "no stages".into()
    } else {
        stages
            .iter()
            .copied()
            .map(Stage::description)
            .collect::<Vec<_>>()
            .join(separator)
    }
}

fn numeric(value: f64) -> String {
    if value == 0.0 {
        return "0".into();
    }
    let places = (5 - value.abs().log10().floor() as i32).clamp(0, 12) as usize;
    let text = format!("{value:.places$}");
    if text.contains('.') {
        text.trim_end_matches('0').trim_end_matches('.').into()
    } else {
        text
    }
}

fn ns(value: f64) -> String {
    format!("{} ns", numeric(value))
}

fn ghz(mhz: u64) -> f64 {
    mhz as f64 / 1000.0
}

fn cycles(time_ns: f64, clock_mhz: u64) -> u64 {
    (time_ns * ghz(clock_mhz) - 1e-9).ceil().max(0.0) as u64
}

fn gcd(mut left: u64, mut right: u64) -> u64 {
    while right != 0 {
        (left, right) = (right, left % right);
    }
    left
}

fn lcm(left: u64, right: u64) -> ExampleResult<u64> {
    (left / gcd(left, right))
        .checked_mul(right)
        .ok_or_else(|| "controller timestep is too large".into())
}

fn samples_per_cycle(dac: &Dac, seq: &Sequencer) -> String {
    let gcd = gcd(dac.rate_mhz, seq.clock_mhz);
    let top = dac.rate_mhz / gcd;
    let bottom = seq.clock_mhz / gcd;
    if bottom == 1 {
        top.to_string()
    } else {
        format!("{top}/{bottom}")
    }
}

struct ControllerWiring<'a> {
    sequencer: &'a Rc<Sequencer>,
    outputs: Vec<Rc<Output>>,
    inputs: Vec<Rc<Input>>,
}

fn shared(graph: &mut Vec<String>, part: &str, names: Vec<&str>) {
    if names.len() > 1 {
        graph.push(format!("  {part}: {}", names.join(", ")));
    }
}

impl ControllerWiring<'_> {
    fn names(&self) -> Vec<&str> {
        self.outputs
            .iter()
            .map(|o| o.name.as_str())
            .chain(self.inputs.iter().map(|i| i.name.as_str()))
            .collect()
    }

    fn banks(&self) -> Vec<Rc<Tones>> {
        unique(
            self.outputs
                .iter()
                .map(|o| o.tones.clone())
                .chain(self.inputs.iter().map(|i| i.tones.clone())),
        )
    }

    fn users_of_bank(&self, bank: &Rc<Tones>) -> Vec<&str> {
        self.outputs
            .iter()
            .filter(|o| Rc::ptr_eq(&o.tones, bank))
            .map(|o| o.name.as_str())
            .chain(
                self.inputs
                    .iter()
                    .filter(|i| Rc::ptr_eq(&i.tones, bank))
                    .map(|i| i.name.as_str()),
            )
            .collect()
    }

    fn memories(&self) -> Vec<Rc<Memory>> {
        unique(self.outputs.iter().map(|o| o.memory.clone()))
    }

    fn users_of_memory(&self, memory: &Rc<Memory>) -> Vec<&str> {
        self.outputs
            .iter()
            .filter(|o| Rc::ptr_eq(&o.memory, memory))
            .map(|o| o.name.as_str())
            .collect()
    }
}

struct ControllerTiming {
    rate_mhz: u64,
    step: u64,
    min_pulse: u64,
}

fn controller_timing(
    wiring: &ControllerWiring<'_>,
    report: &mut Vec<String>,
) -> ExampleResult<ControllerTiming> {
    let seq = wiring.sequencer;
    let dacs: Vec<_> = wiring
        .outputs
        .iter()
        .flat_map(|output| &output.dacs)
        .collect();
    let converters: Vec<_> = dacs
        .iter()
        .map(|dac| (dac.name.as_str(), dac.rate_mhz))
        .chain(
            wiring
                .inputs
                .iter()
                .map(|input| (input.adc_name.as_str(), input.adc_rate_mhz)),
        )
        .collect();
    let &(first, rate_mhz) = converters.first().ok_or("a sequencer needs a converter")?;
    for &(converter, rate) in &converters {
        if rate == 0 || rate != rate_mhz {
            return Err(
                format!("{}: {first} and {converter} need one sample rate", seq.name).into(),
            );
        }
    }
    report.push(format!(
        "  sample rate {} GHz <- {}",
        numeric(ghz(rate_mhz)),
        converters
            .iter()
            .map(|&(name, _)| name)
            .collect::<Vec<_>>()
            .join(", "),
    ));
    let mut step = seq.issue_cycles;
    let mut reasons = Vec::new();
    let mut shortest = None;
    for &dac in &dacs {
        if dac.grid_samples == 0 {
            return Err(format!("{} has a zero sample grid", dac.name).into());
        }
        let numerator = dac
            .grid_samples
            .checked_mul(seq.clock_mhz)
            .ok_or("converter grid is too large")?;
        let grid = numerator / gcd(numerator, rate_mhz);
        step = lcm(step, grid)?;
        reasons.push(format!(
            "{}-sample grid of {} at {} samples per cycle = {grid}",
            dac.grid_samples,
            dac.name,
            samples_per_cycle(dac, seq),
        ));
        let min = dac
            .min_samples
            .checked_mul(seq.clock_mhz)
            .ok_or("minimum pulse is too long")?
            .div_ceil(rate_mhz);
        if min > 0 && shortest.is_none_or(|(previous, _)| min > previous) {
            shortest = Some((min, dac));
        }
    }
    reasons.push(format!("issue every {}", seq.issue_cycles));
    report.push(format!(
        "  timestep {step} cycles <- lcm of {}",
        reasons.join("; ")
    ));
    report.push(format!(
        "  line delays on timesteps of {} at a program clock that is a whole multiple of {} GHz; at another, the program compiles them on the fewest whole program cycles that are whole timesteps",
        ns(step as f64 / ghz(seq.clock_mhz)), numeric(ghz(seq.clock_mhz) / step as f64)
    ));
    let mut min_pulse = 0;
    if let Some((shortest, dac)) = shortest {
        min_pulse = shortest
            .div_ceil(step)
            .checked_mul(step)
            .ok_or("minimum pulse is too long")?;
        let samples = samples_per_cycle(dac, seq);
        let rounded = if min_pulse == shortest {
            String::new()
        } else {
            let count = numeric(min_pulse as f64 * rate_mhz as f64 / seq.clock_mhz as f64);
            format!(", rounded up to whole {step}-cycle timesteps ({count} samples)")
        };
        report.push(format!(
            "  shortest pulse {min_pulse} cycles <- {} samples of {} at {samples} samples per cycle{rounded}",
            dac.min_samples, dac.name
        ));
    }
    Ok(ControllerTiming {
        rate_mhz,
        step,
        min_pulse,
    })
}

struct Readouts<'a> {
    probes: BTreeMap<i64, &'a Line>,
    returns: BTreeMap<i64, &'a Line>,
}

impl Readouts<'_> {
    fn trip(&self, element: i64) -> f64 {
        self.probes[&element].delay() + self.returns[&element].delay()
    }

    fn local(&self, input: &Rc<Input>, describe_halves: bool) -> (f64, String) {
        let element = self
            .returns
            .iter()
            .filter(|(_, line)| line.input().is_some_and(|own| Rc::ptr_eq(own, input)))
            .map(|(&element, _)| element)
            .max_by(|&a, &b| self.trip(a).total_cmp(&self.trip(b)))
            .expect("a wired input has a returned signal");
        let trip = self.trip(element);
        let path = if describe_halves {
            format!(
                "probe line {} + return line {}",
                numeric(self.probes[&element].delay()),
                numeric(self.returns[&element].delay())
            )
        } else {
            format!("round trip {}", numeric(trip))
        };
        (
            trip + input.adc_pipeline_ns + input.discriminator_latency_ns,
            format!(
                "{path} + ADC {} + discriminator {}",
                numeric(input.adc_pipeline_ns),
                numeric(input.discriminator_latency_ns)
            ),
        )
    }
}

fn finite_nonnegative(value: f64) -> bool {
    value.is_finite() && value >= 0.0
}

fn feedback(
    wiring: &ControllerWiring<'_>,
    controllers: &[ControllerWiring<'_>],
    wires: &[Wire],
    readouts: &Readouts<'_>,
    controller: &mut Value,
    report: &mut Vec<String>,
) -> ExampleResult {
    let seq = wiring.sequencer;
    let Some((mut latency, mut source)) = wiring
        .inputs
        .iter()
        .map(|input| {
            let (latency, why) = readouts.local(input, false);
            (latency, format!("{why} ({})", input.name))
        })
        .max_by(|a, b| a.0.total_cmp(&b.0))
    else {
        return Ok(());
    };
    let mut peers = BTreeMap::<usize, u64>::new();
    let mut descriptions = Vec::new();
    for wire in wires.iter().filter(|wire| {
        wiring
            .inputs
            .iter()
            .any(|input| Rc::ptr_eq(input, &wire.source))
    }) {
        let (time, text) = readouts.local(&wire.source, wire.measured_ns.is_some());
        let derived = time + wire.link_ns;
        let why = format!("{text} + link {}", numeric(wire.link_ns));
        let (used, description) = if let Some(measured) = wire.measured_ns {
            if measured < derived - 1e-9 {
                return Err(format!(
                    "wire {}: measured {}, below the {} its parts take ({why}); a measured latency is at least what the parts derive: check the measurement or the parts",
                    wire.description(), ns(measured), ns(derived)
                ).into());
            }
            (
                measured,
                format!(
                    "measured {}, {} above the {} derived ({why})",
                    ns(measured),
                    ns(measured - derived),
                    ns(derived)
                ),
            )
        } else {
            (
                derived,
                format!("{} derived ({why}), not measured", ns(derived)),
            )
        };
        let line = format!("  wire {}: {description}", wire.description());
        if Rc::ptr_eq(&wire.target, seq) {
            if used > latency {
                latency = used;
                source = format!("wire {}, {description}", wire.description());
            }
            descriptions.push(format!(
                "{line}; to its own sequencer, in the feedback latency"
            ));
        } else if let Some(target) = controllers
            .iter()
            .position(|own| Rc::ptr_eq(own.sequencer, &wire.target))
        {
            let total = cycles(used, seq.clock_mhz);
            peers
                .entry(target)
                .and_modify(|old| *old = (*old).max(total))
                .or_insert(total);
            descriptions.push(format!("{line}; using {} = {total} cycles", ns(used)));
        } else {
            descriptions.push(format!("{line}; its target plays no line, not lowered"));
        }
    }
    let feedback = cycles(latency, seq.clock_mhz);
    controller["feedback_latency_cycles"] = json!(feedback);
    report.push(format!(
        "  feedback {} = {feedback} cycles <- {source}",
        ns(latency)
    ));
    report.extend(descriptions);
    if !peers.is_empty() {
        let after: BTreeMap<_, _> = peers
            .into_iter()
            .map(|(id, total)| (id, total.saturating_sub(feedback)))
            .collect();
        controller["peer_latency_cycles"] = json!(after);
        report.push(format!(
            "  peer latency, cycles after the feedback latency <- {}",
            after
                .iter()
                .map(|(id, time)| format!("controllers[{id}] {time}"))
                .collect::<Vec<_>>()
                .join(", ")
        ));
    }
    Ok(())
}

impl Rack {
    /// Derive the controller dictionaries and the graph and latency explanations.
    pub fn derive(&self) -> ExampleResult<DerivedRack> {
        let mut seen = BTreeMap::new();
        for line in &self.lines {
            if line.element() < 0 || seen.insert((line.kind(), line.element()), line).is_some() {
                return Err(format!(
                    "invalid or repeated {} line of element {}",
                    line.kind(),
                    line.element()
                )
                .into());
            }
            if line
                .stages()
                .iter()
                .any(|stage| !finite_nonnegative(stage.delay()) || !stage.gain().is_finite())
            {
                return Err(format!("invalid stage on {}", line.description()).into());
            }
        }
        let readouts = Readouts {
            probes: self
                .lines
                .iter()
                .filter(|line| line.kind() == "probe")
                .map(|line| (line.element(), line))
                .collect(),
            returns: self
                .lines
                .iter()
                .filter(|line| line.kind() == "return")
                .map(|line| (line.element(), line))
                .collect(),
        };
        for (&element, probe) in &readouts.probes {
            let input = readouts
                .returns
                .get(&element)
                .and_then(|line| line.input())
                .ok_or_else(|| format!("element {element} has no return line"))?;
            let output = probe.output().expect("the probe has an output");
            if !Rc::ptr_eq(&input.sequencer, &output.sequencer) {
                return Err(
                    format!("element {element}: probe and return need one sequencer").into(),
                );
            }
        }
        if readouts.probes.len() != readouts.returns.len() {
            return Err("each return line needs a probe".into());
        }
        let outputs = unique(self.lines.iter().filter_map(Line::output).cloned());
        let inputs = unique(self.lines.iter().filter_map(Line::input).cloned());
        for seq in &self.sequencers {
            if seq.clock_mhz == 0
                || seq.reference.mhz == 0
                || seq.issue_cycles == 0
                || seq.clock_mhz % seq.reference.mhz != 0
            {
                return Err(format!(
                    "{}: its clock must be a whole multiple of its reference",
                    seq.name
                )
                .into());
            }
        }
        let attached = |seq: &Rc<Sequencer>| self.sequencers.iter().any(|own| Rc::ptr_eq(own, seq));
        if outputs
            .iter()
            .any(|o| o.dacs.is_empty() || !attached(&o.sequencer))
            || inputs.iter().any(|i| {
                !attached(&i.sequencer)
                    || !finite_nonnegative(i.adc_pipeline_ns)
                    || !finite_nonnegative(i.discriminator_latency_ns)
            })
        {
            return Err(
                "all outputs and inputs need a declared sequencer and valid converters".into(),
            );
        }
        for wire in &self.wires {
            if !attached(&wire.target)
                || !inputs.iter().any(|input| Rc::ptr_eq(input, &wire.source))
                || !finite_nonnegative(wire.link_ns)
                || wire
                    .measured_ns
                    .is_some_and(|time| !finite_nonnegative(time))
            {
                return Err(
                    format!("invalid or unwired digital link {}", wire.description()).into(),
                );
            }
        }
        let wiring: Vec<_> = self
            .sequencers
            .iter()
            .map(|seq| ControllerWiring {
                sequencer: seq,
                outputs: outputs
                    .iter()
                    .filter(|o| Rc::ptr_eq(&o.sequencer, seq))
                    .cloned()
                    .collect(),
                inputs: inputs
                    .iter()
                    .filter(|i| Rc::ptr_eq(&i.sequencer, seq))
                    .cloned()
                    .collect(),
            })
            .filter(|controller| !controller.outputs.is_empty() || !controller.inputs.is_empty())
            .collect();
        let longest = self
            .lines
            .iter()
            .filter(|line| line.output().is_some())
            .reduce(|a, b| if b.delay() > a.delay() { b } else { a })
            .ok_or("the rack needs a drive or probe line")?;
        let reference = &wiring[0].sequencer.reference;
        let common_reference = wiring
            .iter()
            .all(|own| Rc::ptr_eq(reference, &own.sequencer.reference));
        let mut report = vec![format!(
            "line delays: each controller adds to a line the longest line's {} ({} line of element {}) minus its own, so that every line reaches its element at once",
            ns(longest.delay()),
            longest.kind(),
            longest.element()
        )];
        let mut graph = vec!["shared (one object, used by several):".to_owned()];
        for controller in &wiring {
            shared(&mut graph, &controller.sequencer.name, controller.names());
            for bank in controller.banks() {
                let users = controller.users_of_bank(&bank);
                if users.len() > 1 {
                    report.push(format!(
                        "{}: one bank of {} tones shared by {}; each line is held to {} (max_frequencies_per_line); the check of the tones they use at once comes in a later release",
                        bank.name, bank.count, users.join(", "), bank.count
                    ));
                }
                shared(&mut graph, &bank.name, users);
            }
            for memory in controller.memories() {
                shared(
                    &mut graph,
                    &memory.name,
                    controller.users_of_memory(&memory),
                );
            }
        }
        if graph.len() == 1 {
            graph.push("  none".into());
        }
        graph.push("wires:".into());
        for wire in &self.wires {
            graph.push(format!("  {}", wire.description()));
        }
        if self.wires.is_empty() {
            graph.push("  none".into());
        }
        graph.push("lines:".into());
        for line in &self.lines {
            graph.push(format!("  {}", line.description()));
        }

        let mut controllers = Vec::new();
        for (index, own) in wiring.iter().enumerate() {
            controllers.push(self.controller(
                own,
                index,
                &wiring,
                &readouts,
                longest.delay(),
                &mut report,
            )?);
        }
        let reference_clock_ghz = common_reference.then(|| ghz(reference.mhz));
        if common_reference {
            report.push(format!(
                "reference clock {} GHz <- {}, shared by every sequencer",
                numeric(ghz(reference.mhz)),
                reference.name
            ));
        } else {
            report.push("reference clock none: the sequencers share no one Reference, so each controller's start is known to one of its own cycles".into());
        }
        let control_system =
            json!({"controllers": controllers, "reference_clock_ghz": reference_clock_ghz});
        let round_trips_ns = readouts
            .probes
            .keys()
            .map(|&element| (element, readouts.trip(element)))
            .collect();
        Ok(DerivedRack {
            control_system,
            round_trips_ns,
            graph: graph.join("\n"),
            explanation: report.join("\n"),
        })
    }

    fn controller(
        &self,
        own: &ControllerWiring<'_>,
        index: usize,
        wiring: &[ControllerWiring<'_>],
        readouts: &Readouts<'_>,
        longest: f64,
        report: &mut Vec<String>,
    ) -> ExampleResult<Value> {
        let seq = own.sequencer;
        report.push(format!(
            "{} -> controllers[{index}] at {} GHz",
            seq.name,
            numeric(ghz(seq.clock_mhz))
        ));
        let timing = controller_timing(own, report)?;
        let mut controller = json!({
            "model": seq.name,
            "clock_ghz": ghz(seq.clock_mhz),
            "sample_rate_ghz": ghz(timing.rate_mhz),
            "cycles_per_timestep": timing.step,
        });
        if timing.min_pulse > 0 {
            controller["min_pulse_cycles"] = json!(timing.min_pulse);
        }
        let memories = own.memories();
        if let Some(samples) = memories.iter().map(|m| m.samples).min() {
            controller["waveform_memory_samples"] = json!(samples);
            let mut sharing = Vec::new();
            for memory in &memories {
                if wiring.iter().any(|peer| {
                    !Rc::ptr_eq(peer.sequencer, seq)
                        && peer.outputs.iter().any(|o| Rc::ptr_eq(&o.memory, memory))
                }) {
                    return Err(format!("{} is used by different sequencers", memory.name).into());
                }
                let users = own.users_of_memory(memory);
                if users.len() > 1 {
                    sharing.push(format!("{} used by {}", memory.name, users.join(", ")));
                }
            }
            let (ownership, details) = if sharing.is_empty() {
                (
                    "per_line",
                    memories
                        .iter()
                        .map(|m| m.name.as_str())
                        .collect::<Vec<_>>()
                        .join(", "),
                )
            } else {
                ("shared", sharing.join(", "))
            };
            controller["waveform_memory"] = json!(ownership);
            report.push(format!(
                "  waveform memory {}, {samples} samples <- {details}",
                ownership.replace('_', " ")
            ));
        }
        let banks = own.banks();
        let tones = banks[0].count;
        if tones == 0 || banks.iter().any(|bank| bank.count != tones) {
            return Err(format!(
                "{}: every tone bank needs the same positive count",
                seq.name
            )
            .into());
        }
        controller["max_frequencies_per_line"] = json!(tones);
        report.push(format!(
            "  tones per line {tones} <- {}",
            banks
                .iter()
                .map(|bank| format!("{} ({})", bank.name, bank.count))
                .collect::<Vec<_>>()
                .join(", ")
        ));
        let step_ns = timing.step as f64 / ghz(seq.clock_mhz);
        let mut drives = Vec::new();
        let mut probes = Vec::new();
        for output in &own.outputs {
            let group: Vec<_> = self
                .lines
                .iter()
                .filter(|line| line.output().is_some_and(|port| Rc::ptr_eq(port, output)))
                .collect();
            let kind = group[0].kind();
            let own_delay = group[0].delay();
            if group
                .iter()
                .any(|line| line.kind() != kind || (line.delay() - own_delay).abs() > 1e-9)
            {
                return Err(format!("{} needs one role and propagation delay", output.name).into());
            }
            let delay = longest - own_delay;
            let steps = (delay / step_ns).round();
            if (delay - steps * step_ns).abs() > 1e-9 {
                return Err(format!(
                    "{} needs a fine delay to place {} on its {} grid",
                    output.name,
                    ns(delay),
                    ns(step_ns)
                )
                .into());
            }
            let elements: Vec<_> = group.iter().map(|line| line.element()).collect();
            let suffix = if delay > 0.0 {
                format!(" = {steps} timesteps of {}", ns(step_ns))
            } else {
                String::new()
            };
            let elements_text = elements
                .iter()
                .map(i64::to_string)
                .collect::<Vec<_>>()
                .join(", ");
            let plural = if elements.len() > 1 { "s" } else { "" };
            report.push(format!(
                "  {kind} line of element{plural} {elements_text}: {} <- {}; delay {} = {} - {}{suffix}",
                ns(own_delay), stages_text(group[0].stages(), " + "), ns(delay), ns(longest), ns(own_delay)
            ));
            let mut line = if elements.len() == 1 {
                if delay > 0.0 {
                    json!({"qudit": elements[0], "delay_ns": delay})
                } else {
                    json!(elements[0])
                }
            } else {
                json!({"qudits": elements, "delay_ns": delay, "max_concurrent_tones": (elements.len() as u64).min(tones)})
            };
            if kind == "probe" {
                let mut round_trips = BTreeMap::new();
                for &element in &elements {
                    let back = readouts.returns[&element].delay();
                    let trip = readouts.trip(element);
                    round_trips.insert(element, trip);
                    report.push(format!(
                        "    round trip of element {element}: {} = probe {} derived + return {} derived; return delay {}",
                        ns(trip), ns(own_delay), ns(back), ns(trip)
                    ));
                }
                if !line.is_object() {
                    line = json!({"qudit": elements[0]});
                }
                line["return_delay_ns"] = json!(round_trips);
                probes.push(line);
            } else {
                drives.push(line);
            }
        }
        controller["drive_lines"] = json!(drives);
        controller["readout_lines"] = json!(probes);
        feedback(own, wiring, &self.wires, readouts, &mut controller, report)?;
        Ok(controller)
    }
}

// [docs:awg_core]
/// Construct each AWG core separately to give it its own tone bank and memory.
pub fn awg_core(
    index: usize,
    reference: &Rc<Reference>,
    clock_mhz: u64,
    rate_mhz: u64,
    grid_samples: u64,
) -> Output {
    let core = format!("awg.cores[{index}]");
    Output {
        name: format!("{core}.out"),
        sequencer: Rc::new(Sequencer {
            name: format!("{core}.sequencer"),
            clock_mhz,
            reference: reference.clone(),
            issue_cycles: 1,
        }),
        dacs: ["i", "q"]
            .map(|channel| Dac {
                name: format!("{core}.{channel}"),
                rate_mhz,
                grid_samples,
                min_samples: 32,
            })
            .to_vec(),
        tones: Rc::new(Tones {
            name: format!("{core}.tones"),
            count: 4,
        }),
        memory: Rc::new(Memory {
            name: format!("{core}.memory"),
            samples: 64_000_000,
        }),
    }
}

// [/docs:awg_core]

// [docs:readout_unit]
/// The probe and demodulator share a sequencer and a tone bank.
pub fn readout_unit(reference: &Rc<Reference>) -> (Rc<Output>, Rc<Input>) {
    let seq = Rc::new(Sequencer {
        name: "qa.sequencer".into(),
        clock_mhz: 500,
        reference: reference.clone(),
        issue_cycles: 4,
    });
    let tones = Rc::new(Tones {
        name: "qa.tones".into(),
        count: 8,
    });
    let probe = Rc::new(Output {
        name: "qa.probe".into(),
        sequencer: seq.clone(),
        dacs: vec![Dac {
            name: "qa.probe.dacs[0]".into(),
            rate_mhz: 2000,
            grid_samples: 1,
            min_samples: 0,
        }],
        tones: tones.clone(),
        memory: Rc::new(Memory {
            name: "qa.probe.memory".into(),
            samples: 1 << 20,
        }),
    });
    let input = Rc::new(Input {
        name: "qa.read".into(),
        sequencer: seq,
        adc_name: "qa.read.adc".into(),
        adc_rate_mhz: 2000,
        adc_pipeline_ns: 60.0,
        discriminator: "qa.discriminator".into(),
        discriminator_latency_ns: 140.0,
        tones,
    });
    (probe, input)
}

// [/docs:readout_unit]

impl DerivedRack {
    /// Compare the derived source settings with the control metadata in a calibrated target.
    pub fn check_target(&self, target: &cudaq_pulse::Target) -> ExampleResult {
        let target: Value = serde_json::from_str(&target.canonical_json())?;
        let control = &target["control_system"];
        assert_eq!(
            control["reference_clock_ghz"],
            self.control_system["reference_clock_ghz"]
        );
        let expected = control["controllers"]
            .as_array()
            .ok_or("target has no controller table")?;
        let actual = self.control_system["controllers"]
            .as_array()
            .ok_or("rack has no controller table")?;
        assert_eq!(actual.len(), expected.len());
        for (got, expected) in actual.iter().zip(expected) {
            let mut source = got.clone();
            for line in source["readout_lines"]
                .as_array_mut()
                .expect("derived readout lines")
            {
                if let Some(object) = line.as_object_mut() {
                    object.remove("return_delay_ns");
                    if object.len() == 1 && object.contains_key("qudit") {
                        *line = object["qudit"].clone();
                    }
                }
            }
            for (name, value) in source.as_object().expect("derived controller") {
                assert_eq!(
                    &expected["limits"][name], value,
                    "{} setting {name}",
                    got["model"]
                );
            }
        }
        Ok(())
    }
}

pub struct TimedEvent {
    pub kind: String,
    pub qudit: i64,
    pub start: i64,
    pub end: i64,
}

/// Report pulse and wait times in the public schedule's program cycles.
pub fn scheduled_events(program: &cudaq_pulse::Scheduled) -> ExampleResult<Vec<TimedEvent>> {
    use cudaq_pulse::EventKind;
    let events = program.events(-1)?;
    let mut rows = Vec::new();
    for event in events.root_events() {
        let (
            EventKind::Timed {
                kind,
                qudit: Some(qudit),
                duration_cycles: Some(duration),
                ..
            },
            Some(start),
        ) = (&event.kind, event.start_cycles)
        else {
            continue;
        };
        if matches!(kind.as_str(), "drive" | "readout" | "wait") {
            rows.push(TimedEvent {
                kind: kind.clone(),
                qudit: *qudit,
                start,
                end: start + duration,
            });
        }
    }
    rows.sort_by_key(|row| row.start);
    Ok(rows)
}
