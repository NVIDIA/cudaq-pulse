// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Compose control electronics from shared parts and derive controller timing.
//!
//! Reuse an [`Rc`] to share an instrument part between lines. The wiring keeps
//! each physical converter, sequencer, tone bank and memory distinct by identity.
//! [`Rack::derive`] returns a [`System`] with a control-system description and
//! the derivation of its delays and resource limits.

use std::{collections::BTreeMap, fmt, rc::Rc};

use serde_json::{Value, json};

use crate::system::controller_ratio;

mod analog;
mod components;
mod digital;
mod display;
mod measurements;
mod ports;

pub use analog::{Amplifier, Attenuator, Cable, Stage};
pub use components::{Component, ComponentField, Part, Parts, replace, replace_many};
#[cfg(feature = "macros")]
pub use cudaq_pulse_macros::Component;
pub use digital::{DigitalLink, Wire, WireSource, WireTarget};
pub use ports::{LineEnd, Port, PortPart, QuantumElement};

/// Measured wire and analog path latencies, in nanoseconds.
pub type Measurements = BTreeMap<MeasurementPoint, f64>;

use measurements::Readouts;

/// A wiring or instrument setting that does not describe a valid control system.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ElectronicsError(String);

impl fmt::Display for ElectronicsError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for ElectronicsError {}

impl From<String> for ElectronicsError {
    fn from(message: String) -> Self {
        Self(message)
    }
}

impl From<&str> for ElectronicsError {
    fn from(message: &str) -> Self {
        Self(message.into())
    }
}

type Result<T = ()> = std::result::Result<T, ElectronicsError>;

#[derive(Clone, Debug)]
#[doc = include_str!("python_links/electronics/Reference.md")]
pub struct Reference {
    /// Reference name used in wiring descriptions.
    pub name: String,
    /// Frequency distributed to the sequencers, in GHz.
    pub ghz: f64,
}

#[derive(Clone, Debug)]
#[doc = include_str!("python_links/electronics/Sequencer.md")]
pub struct Sequencer {
    /// Sequencer name used in wiring descriptions.
    pub name: String,
    /// Instructions are timed against this clock, in GHz.
    pub clock_ghz: f64,
    /// Shared reference, when present. The sequencer clock must be a whole multiple of it.
    pub reference: Option<Rc<Reference>>,
    /// Positive number of sequencer cycles between instruction issue points.
    pub issue_cycles: u64,
}

#[derive(Clone, Debug)]
#[doc = include_str!("python_links/electronics/Tones.md")]
pub struct Tones {
    /// Tone bank name used in wiring descriptions.
    pub name: String,
    /// Number of oscillators available to the inputs and outputs that share this bank.
    pub count: u64,
}

#[derive(Clone, Debug)]
#[doc = include_str!("python_links/electronics/Memory.md")]
pub struct Memory {
    /// Waveform memory name used in wiring descriptions.
    pub name: String,
    /// Capacity in waveform samples.
    pub samples: u64,
}

#[derive(Clone, Debug)]
#[doc = include_str!("python_links/electronics/Dac.md")]
pub struct Dac {
    /// Converter name used in wiring descriptions.
    pub name: String,
    /// Conversion rate in samples per nanosecond.
    pub rate_ghz: f64,
    /// Waveform starts and lengths must fall on whole multiples of this sample count.
    pub grid_samples: u64,
    /// Minimum waveform length in samples. Zero permits any length on the sample grid.
    pub min_samples: u64,
}

/// Digitizes a received readout at the specified rate.
#[derive(Clone, Debug)]
#[doc = include_str!("python_links/electronics/Adc.md")]
pub struct Adc {
    /// Converter name used in wiring descriptions.
    pub name: String,
    /// Acquisition rate in samples per nanosecond.
    pub rate_ghz: f64,
    /// Delay before acquired samples reach the discriminator, in nanoseconds.
    pub pipeline_ns: f64,
}

/// Produces a measured bit after the last ADC sample arrives.
#[derive(Clone, Debug)]
#[doc = include_str!("python_links/electronics/Discriminator.md")]
pub struct Discriminator {
    /// Discriminator name used in wiring descriptions.
    pub name: String,
    /// Time from receiving the last sample to producing the bit, in nanoseconds.
    pub latency_ns: f64,
}

/// An analog output's independent delay below one controller timestep.
#[derive(Clone, Debug)]
#[doc = include_str!("python_links/electronics/FineDelay.md")]
pub struct FineDelay {
    /// Fine-delay unit name used in wiring descriptions.
    pub name: String,
    /// Resolution of the additional delay, in nanoseconds.
    pub step_ns: f64,
    /// Maximum additional delay, in nanoseconds.
    pub range_ns: f64,
}

#[derive(Clone, Debug)]
#[doc = include_str!("python_links/electronics/Output.md")]
pub struct Output {
    /// Output name used in wiring descriptions.
    pub name: String,
    /// Sequencer that issues this output's waveforms.
    pub sequencer: Rc<Sequencer>,
    /// Converters used by this output, such as the I and Q pair.
    pub dacs: Vec<Rc<Dac>>,
    /// Shared oscillator bank used to modulate the waveforms.
    pub tones: Rc<Tones>,
    /// Shared sample memory used to store the waveforms.
    pub memory: Rc<Memory>,
    /// Optional adjustment finer than the sequencer's timestep.
    pub fine_delay: Option<Rc<FineDelay>>,
}

#[derive(Clone, Debug)]
#[doc = include_str!("python_links/electronics/Input.md")]
pub struct Input {
    /// Input name used in wiring descriptions.
    pub name: String,
    /// Sequencer that times this input's acquisitions.
    pub sequencer: Rc<Sequencer>,
    /// Converter that digitizes the incoming readout signal.
    pub adc: Rc<Adc>,
    /// Discriminator that turns acquired samples into a measured bit.
    pub discriminator: Rc<Discriminator>,
    /// Shared oscillator bank used to demodulate the acquired signal.
    pub tones: Rc<Tones>,
}

#[derive(Clone, Debug)]
#[doc = include_str!("python_links/electronics/Line.md")]
pub enum Line {
    /// An analog output drives an element's drive port.
    Drive {
        /// Output that sends the drive waveform.
        output: Rc<Output>,
        /// Physical index of the driven element.
        element: i64,
        /// Analog stages in the order traversed by the drive signal.
        stages: Vec<Stage>,
    },
    /// An analog output sends a probe to an element's readout port.
    Probe {
        /// Output that sends the readout probe.
        output: Rc<Output>,
        /// Physical index of the probed element.
        element: i64,
        /// Analog stages in the order traversed by the probe signal.
        stages: Vec<Stage>,
    },
    /// An element's readout signal travels back to an analog input.
    Return {
        /// Input that receives the readout signal.
        input: Rc<Input>,
        /// Physical index of the measured element.
        element: i64,
        /// Analog stages in the order traversed by the returning signal.
        stages: Vec<Stage>,
    },
}

impl Line {
    #[doc = include_str!("python_links/electronics/Line/kind.md")]
    pub fn kind(&self) -> &'static str {
        match self {
            Self::Drive { .. } => "drive",
            Self::Probe { .. } => "probe",
            Self::Return { .. } => "return",
        }
    }

    #[doc = include_str!("python_links/electronics/Line/element.md")]
    pub fn element(&self) -> i64 {
        match self {
            Self::Drive { element, .. }
            | Self::Probe { element, .. }
            | Self::Return { element, .. } => *element,
        }
    }

    /// Return the output that sources a drive or probe line, or `None` for a return line.
    pub fn output(&self) -> Option<&Rc<Output>> {
        match self {
            Self::Drive { output, .. } | Self::Probe { output, .. } => Some(output),
            Self::Return { .. } => None,
        }
    }

    /// Return the input that receives a return line, or `None` for a drive or probe line.
    pub fn input(&self) -> Option<&Rc<Input>> {
        match self {
            Self::Return { input, .. } => Some(input),
            _ => None,
        }
    }

    #[doc = include_str!("python_links/electronics/Line/stages.md")]
    pub fn stages(&self) -> &[Stage] {
        match self {
            Self::Drive { stages, .. }
            | Self::Probe { stages, .. }
            | Self::Return { stages, .. } => stages,
        }
    }

    #[doc = include_str!("python_links/electronics/Line/delay_ns.md")]
    pub fn delay_ns(&self) -> f64 {
        analog::sum_stages(self.stages().iter().copied().map(Stage::delay_ns))
    }

    #[doc = include_str!("python_links/electronics/Line/gain_db.md")]
    pub fn gain_db(&self) -> f64 {
        analog::sum_stages(self.stages().iter().copied().map(Stage::gain_db))
    }

    fn description(&self) -> String {
        let element = self.element();
        let ends = match self {
            Self::Drive { output, .. } => format!("{} -> element {element} drive", output.name),
            Self::Probe { output, .. } => format!("{} -> element {element} readout", output.name),
            Self::Return { input, .. } => format!("element {element} readout -> {}", input.name),
        };
        // A lossless line reports positive zero even when its cable carries zero loss.
        let gain = self.gain_db() + 0.0;
        format!(
            "{ends} via {}: {}, {gain:+} dB",
            stages_text(self.stages(), ", "),
            ns(self.delay_ns())
        )
    }
}

/// The analog and digital wiring from which controller settings are derived.
#[derive(Clone, Debug)]
pub struct Rack {
    /// Sequencers declared for this rack, including those without analog lines.
    pub sequencers: Vec<Rc<Sequencer>>,
    /// Drive, probe, and return paths through the analog stages.
    pub lines: Vec<Line>,
    /// Digital paths that carry measured bits to feedback destinations.
    pub wires: Vec<Wire>,
}

/// Where a measured latency replaces the estimate from component settings.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub enum MeasurementPoint {
    /// The digital feedback wire at this index in the rack's wire list.
    Wire(usize),
    /// The probe path to this element, before its return path.
    Probe(i64),
    /// The complete probe and return path of this element.
    Readout(i64),
}

/// The derived controller description accepted by the quantum-system reader.
#[derive(Clone, Debug)]
pub struct ControlSystem(Value);

impl ControlSystem {
    /// Return a copy of the controller description for a quantum system's `control_system` field.
    pub fn as_dict(&self) -> Value {
        self.0.clone()
    }
}

/// Controller settings and their derivation for a wired rack.
#[doc = include_str!("python_links/electronics/System.md")]
#[derive(Debug)]
pub struct System {
    rack: Rack,
    parts: Parts,
    declared_inputs: Vec<Rc<Input>>,
    measured: Measurements,
    control_system: ControlSystem,
    round_trips_ns: BTreeMap<i64, f64>,
    graph: String,
    explanation: String,
}

impl System {
    #[doc = include_str!("python_links/electronics/System/lines.md")]
    pub fn lines(&self) -> &[Line] {
        &self.rack.lines
    }

    #[doc = include_str!("python_links/electronics/System/wires.md")]
    pub fn wires(&self) -> &[Wire] {
        &self.rack.wires
    }

    #[doc = include_str!("python_links/electronics/System/measured.md")]
    pub fn measured(&self) -> &Measurements {
        &self.measured
    }

    /// Re-derive the controller settings with these measurements merged in.
    #[doc = include_str!("python_links/electronics/System/with_measured.md")]
    pub fn with_measured(
        &self,
        updates: impl IntoIterator<Item = (MeasurementPoint, f64)>,
    ) -> Result<Self> {
        let mut measured = self.measured.clone();
        measured.extend(updates);
        let mut system = self.rack.derive_wiring(measured, &self.declared_inputs)?;
        system.parts = self.parts.clone();
        Ok(system)
    }

    #[doc = include_str!("python_links/electronics/System/control_system.md")]
    pub fn control_system(&self) -> &ControlSystem {
        &self.control_system
    }

    /// Return the measured or estimated analog readout round trip per physical element.
    ///
    /// The values are in nanoseconds and cover the probe and return paths.
    pub fn round_trips_ns(&self) -> &BTreeMap<i64, f64> {
        &self.round_trips_ns
    }

    #[doc = include_str!("python_links/electronics/System/graph.md")]
    pub fn graph(&self) -> &str {
        &self.graph
    }

    #[doc = include_str!("python_links/electronics/System/explain.md")]
    pub fn explain(&self) -> &str {
        &self.explanation
    }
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

fn cycles(time_ns: f64, clock_ghz: f64) -> u64 {
    let delay = time_ns * clock_ghz;
    (delay - slack(delay)).ceil().max(0.0) as u64
}

fn slack(value: f64) -> f64 {
    1e-9 * value.abs().max(1.0)
}

fn gcd(mut left: u64, mut right: u64) -> u64 {
    while right != 0 {
        (left, right) = (right, left % right);
    }
    left
}

fn lcm(left: u64, right: u64) -> Result<u64> {
    (left / gcd(left, right))
        .checked_mul(right)
        .ok_or_else(|| "controller timestep is too large".into())
}

fn fraction_text([top, bottom]: [u64; 2]) -> String {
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

    fn shared_converters(&self, graph: &mut Vec<String>) {
        for dac in unique(self.outputs.iter().flat_map(|output| &output.dacs).cloned()) {
            shared(
                graph,
                &dac.name,
                self.outputs
                    .iter()
                    .filter(|output| output.dacs.iter().any(|owned| Rc::ptr_eq(&dac, owned)))
                    .map(|output| output.name.as_str())
                    .collect(),
            );
        }
        for adc in unique(self.inputs.iter().map(|input| input.adc.clone())) {
            shared(
                graph,
                &adc.name,
                self.inputs
                    .iter()
                    .filter(|input| Rc::ptr_eq(&adc, &input.adc))
                    .map(|input| input.name.as_str())
                    .collect(),
            );
        }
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

fn check_converter_owners(outputs: &[Rc<Output>], inputs: &[Rc<Input>]) -> Result {
    let converters = outputs
        .iter()
        .flat_map(|output| {
            output.dacs.iter().map(|dac| {
                (
                    Rc::as_ptr(dac) as usize,
                    "DAC",
                    &dac.name,
                    &output.name,
                    &output.sequencer,
                )
            })
        })
        .chain(inputs.iter().map(|input| {
            (
                Rc::as_ptr(&input.adc) as usize,
                "ADC",
                &input.adc.name,
                &input.name,
                &input.sequencer,
            )
        }));
    let mut owners = BTreeMap::new();
    for (key, kind, name, port, seq) in converters {
        let (first_port, first_seq) = *owners.entry(key).or_insert((port, seq));
        if !Rc::ptr_eq(first_seq, seq) {
            return Err(format!(
                "{name} is in {first_port} on {} and in {port} on {}; a {kind} samples for one sequencer: give each sequencer its own",
                first_seq.name, seq.name
            ).into());
        }
    }
    Ok(())
}

struct ControllerTiming {
    rate_ghz: f64,
    step: u64,
    min_pulse: u64,
}

fn controller_timing(
    wiring: &ControllerWiring<'_>,
    report: &mut Vec<String>,
) -> Result<ControllerTiming> {
    let seq = wiring.sequencer;
    let dacs = unique(
        wiring
            .outputs
            .iter()
            .flat_map(|output| &output.dacs)
            .cloned(),
    );
    let adcs = unique(wiring.inputs.iter().map(|input| input.adc.clone()));
    let converters: Vec<_> = dacs
        .iter()
        .map(|dac| (dac.name.as_str(), dac.rate_ghz))
        .chain(adcs.iter().map(|adc| (adc.name.as_str(), adc.rate_ghz)))
        .collect();
    let &(first, rate_ghz) = converters.first().ok_or("a sequencer needs a converter")?;
    for &(converter, rate) in &converters {
        if controller_ratio(rate, rate_ghz) != Some([1, 1]) {
            return Err(
                format!("{}: {first} and {converter} need one sample rate", seq.name).into(),
            );
        }
        if controller_ratio(rate, seq.clock_ghz).is_none() {
            return Err(format!(
                "{converter}: its rate must have a ratio to {} with a denominator up to 10,000",
                seq.name
            )
            .into());
        }
    }
    report.push(format!(
        "  sample rate {} GHz <- {}",
        numeric(rate_ghz),
        converters
            .iter()
            .map(|&(name, _)| name)
            .collect::<Vec<_>>()
            .join(", "),
    ));
    let mut step = seq.issue_cycles;
    let mut reasons = Vec::new();
    let mut shortest = None;
    for dac in &dacs {
        if dac.grid_samples == 0 {
            return Err(format!("{} has a zero sample grid", dac.name).into());
        }
        let ratio =
            controller_ratio(dac.rate_ghz, seq.clock_ghz).expect("validated converter ratio");
        let [samples, clock] = ratio;
        let numerator = dac
            .grid_samples
            .checked_mul(clock)
            .ok_or("converter grid is too large")?;
        let grid = numerator / gcd(numerator, samples);
        step = lcm(step, grid)?;
        reasons.push(format!(
            "{}-sample grid of {} at {} samples per cycle = {grid}",
            dac.grid_samples,
            dac.name,
            fraction_text(ratio),
        ));
        let min = dac
            .min_samples
            .checked_mul(clock)
            .ok_or("minimum pulse is too long")?
            .div_ceil(samples);
        if min > 0 && shortest.is_none_or(|(previous, _, _)| min > previous) {
            shortest = Some((min, dac, ratio));
        }
    }
    reasons.push(format!("issue every {}", seq.issue_cycles));
    report.push(format!(
        "  timestep {step} cycles <- lcm of {}",
        reasons.join("; ")
    ));
    report.push(format!(
        "  line delays on timesteps of {} at a program clock that is a whole multiple of {} GHz; at another, the program compiles them on the fewest whole program cycles that are whole timesteps",
        ns(step as f64 / seq.clock_ghz), numeric(seq.clock_ghz / step as f64)
    ));
    let mut min_pulse = 0;
    if let Some((shortest, dac, ratio)) = shortest {
        min_pulse = shortest
            .div_ceil(step)
            .checked_mul(step)
            .ok_or("minimum pulse is too long")?;
        let samples = fraction_text(ratio);
        let rounded = if min_pulse == shortest {
            String::new()
        } else {
            let count = u128::from(min_pulse / ratio[1]) * u128::from(ratio[0]);
            format!(", rounded up to whole {step}-cycle timesteps ({count} samples)")
        };
        report.push(format!(
            "  shortest pulse {min_pulse} cycles <- {} samples of {} at {samples} samples per cycle{rounded}",
            dac.min_samples, dac.name
        ));
    }
    Ok(ControllerTiming {
        rate_ghz,
        step,
        min_pulse,
    })
}

fn finite_nonnegative(value: f64) -> bool {
    value.is_finite() && value >= 0.0
}

fn fine_delay_grid<'a>(
    wiring: &'a ControllerWiring<'_>,
    controller: &mut Value,
    report: &mut Vec<String>,
) -> Result<Option<&'a FineDelay>> {
    let ranges: Vec<_> = wiring
        .outputs
        .iter()
        .filter_map(|output| output.fine_delay.as_deref())
        .collect();
    let Some(limit) = ranges
        .iter()
        .copied()
        .min_by(|a, b| a.range_ns.total_cmp(&b.range_ns))
    else {
        return Ok(None);
    };
    if ranges.iter().any(|fine| fine.step_ns != limit.step_ns) {
        return Err(format!(
            "{}: its outputs' fine delays come in different steps ({}); a controller states one step (fine_delay_step_ns): give the outputs of one sequencer one step",
            wiring.sequencer.name,
            ranges.iter().map(|f| format!("{} {}", f.name, ns(f.step_ns))).collect::<Vec<_>>().join(", "),
        ).into());
    }
    controller["max_fine_delay_ns"] = json!(limit.range_ns);
    controller["fine_delay_step_ns"] = json!(limit.step_ns);
    report.push(format!(
        "  fine delay up to {} in steps of {} <- {}",
        ns(limit.range_ns),
        ns(limit.step_ns),
        ranges
            .iter()
            .map(|f| format!("{} ({})", f.name, ns(f.range_ns)))
            .collect::<Vec<_>>()
            .join(", "),
    ));
    Ok(Some(limit))
}

fn split_delay(
    what: &str,
    output: &Output,
    delay: f64,
    step_ns: f64,
    limit: Option<&FineDelay>,
) -> Result<String> {
    if delay == 0.0 {
        return Ok(String::new());
    }
    let steps = (delay / step_ns + 1e-9).floor();
    let coarse = steps * step_ns;
    let rest = delay - coarse;
    let grid = format!("{steps} timesteps of {}", ns(step_ns));
    if rest < slack(delay) {
        return Ok(format!(" = {grid}"));
    }
    let prefix = format!(
        "the {what} is delayed {}, {} past {grid}",
        ns(delay),
        ns(rest)
    );
    let (Some(fine), Some(limit)) = (&output.fine_delay, limit) else {
        return Err(format!(
            "{prefix}, and {} has no FineDelay to add the rest; give it a FineDelay, or calibrate the delay to {} or {} ns",
            output.name, numeric(coarse), numeric(coarse + step_ns)
        ).into());
    };
    let top = (limit.range_ns / fine.step_ns + 1e-9).floor() * fine.step_ns;
    let added = ((rest / fine.step_ns + 0.5 + 1e-9).floor() * fine.step_ns).min(top);
    let residual = rest - added;
    if residual.abs() > fine.step_ns / 2.0 + slack(rest.max(limit.range_ns)) {
        return Err(format!(
            "{prefix}, more than half a step from the fine delay its controller adds, up to {} in steps of {} (the range of {}, the shortest of its sequencer's); calibrate the delay to {} or {} ns, or give its outputs a FineDelay of a longer range",
            ns(top), ns(fine.step_ns), limit.name, numeric(coarse + top), numeric(coarse + step_ns)
        ).into());
    }
    let mut text = format!(" = {grid} + {} fine delay ({})", ns(added), fine.name);
    if residual.abs() > slack(rest) {
        text.push_str(&format!(
            ", {} from the delay at its nearest step of {}",
            ns(residual),
            ns(fine.step_ns)
        ));
    }
    Ok(text)
}

struct WireTiming<'a> {
    wire: &'a Wire,
    reader: &'a Rc<Input>,
    used: f64,
    description: String,
    active: bool,
}

fn wire_timing<'a>(
    wire: &'a Wire,
    reader: &'a Rc<Input>,
    readouts: &Readouts<'_>,
    measured: Option<f64>,
    active: bool,
) -> Result<WireTiming<'a>> {
    let (time, text) = readouts.local(reader, measured.is_some());
    let derived = time + wire.latency_ns();
    let why = format!("{text} + link {}", numeric(wire.latency_ns()));
    let (used, description) = if let Some(measured) = measured {
        if measured < derived - slack(derived) {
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
    Ok(WireTiming {
        wire,
        reader,
        used,
        description,
        active,
    })
}

fn feedback(
    wiring: &ControllerWiring<'_>,
    controllers: &[ControllerWiring<'_>],
    wires: &[WireTiming<'_>],
    readouts: &Readouts<'_>,
    controller: &mut Value,
    report: &mut Vec<String>,
) {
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
        return;
    };
    let mut peers = BTreeMap::<usize, u64>::new();
    let mut descriptions = Vec::new();
    for timing in wires
        .iter()
        .filter(|wire| wire.active && Rc::ptr_eq(&wire.reader.sequencer, seq))
    {
        let WireTiming {
            wire,
            used,
            description,
            ..
        } = timing;
        let used = *used;
        let line = format!("  wire {}: {description}", wire.description());
        if Rc::ptr_eq(wire.sequencer(), seq) {
            if used > latency {
                latency = used;
                source = format!("wire {}, {description}", wire.description());
            }
            descriptions.push(format!(
                "{line}; to its own sequencer, in the feedback latency"
            ));
        } else if let Some(target) = controllers
            .iter()
            .position(|own| Rc::ptr_eq(own.sequencer, wire.sequencer()))
        {
            let total = cycles(used, seq.clock_ghz);
            peers
                .entry(target)
                .and_modify(|old| *old = (*old).max(total))
                .or_insert(total);
            descriptions.push(format!("{line}; using {} = {total} cycles", ns(used)));
        } else {
            descriptions.push(format!("{line}; its target plays no line, not lowered"));
        }
    }
    let feedback = cycles(latency, seq.clock_ghz);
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
}

impl Rack {
    /// Derive the controller dictionaries and the graph and latency explanations.
    pub fn derive(&self) -> Result<System> {
        self.derive_with_measurements([])
    }

    /// Derive the rack using measured wire, probe or round-trip latencies in ns.
    pub fn derive_with_measurements(
        &self,
        measurements: impl IntoIterator<Item = (MeasurementPoint, f64)>,
    ) -> Result<System> {
        self.derive_wiring(measurements, &[])
    }

    fn derive_wiring(
        &self,
        measurements: impl IntoIterator<Item = (MeasurementPoint, f64)>,
        declared_inputs: &[Rc<Input>],
    ) -> Result<System> {
        let mut measured: Measurements = self
            .wires
            .iter()
            .enumerate()
            .filter_map(|(index, wire)| {
                wire.measured_ns
                    .map(|time| (MeasurementPoint::Wire(index), time))
            })
            .collect();
        measured.extend(measurements);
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
            if !line.delay_ns().is_finite()
                || !line.gain_db().is_finite()
                || line.stages().iter().any(|stage| !stage.valid())
            {
                return Err(format!("invalid stage on {}", line.description()).into());
            }
        }
        let readouts = Readouts::new(&self.lines, &measured, self.wires.len())?;
        let outputs = unique(self.lines.iter().filter_map(Line::output).cloned());
        let inputs = unique(self.lines.iter().filter_map(Line::input).cloned());
        let all_inputs = if declared_inputs.is_empty() {
            &inputs
        } else {
            declared_inputs
        };
        for seq in &self.sequencers {
            if !seq.clock_ghz.is_finite() || seq.clock_ghz <= 0.0 || seq.issue_cycles == 0 {
                return Err(
                    format!("{} needs a finite positive clock and issue grid", seq.name).into(),
                );
            }
            if seq.reference.as_ref().is_some_and(|reference| {
                !reference.ghz.is_finite()
                    || reference.ghz <= 0.0
                    || controller_ratio(seq.clock_ghz, reference.ghz)
                        .is_none_or(|ratio| ratio[1] != 1)
            }) {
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
            || all_inputs.iter().any(|i| {
                !attached(&i.sequencer)
                    || !finite_nonnegative(i.adc.pipeline_ns)
                    || !finite_nonnegative(i.discriminator.latency_ns)
            })
        {
            return Err(
                "all outputs and inputs need a declared sequencer and valid converters".into(),
            );
        }
        check_converter_owners(&outputs, all_inputs)?;
        for output in &outputs {
            if let Some(fine) = &output.fine_delay
                && (!fine.step_ns.is_finite()
                    || !fine.range_ns.is_finite()
                    || fine.step_ns <= 0.0
                    || fine.step_ns > fine.range_ns)
            {
                return Err(format!(
                    "{} needs a finite positive step no greater than its range",
                    fine.name
                )
                .into());
            }
        }
        let mut resolved_wires = Vec::new();
        for (index, wire) in self.wires.iter().enumerate() {
            let reader = wire
                .reader(all_inputs.iter())
                .ok_or_else(|| format!("invalid or unwired digital link {}", wire.description()))?;
            if !attached(wire.sequencer()) || !finite_nonnegative(wire.latency_ns()) {
                return Err(
                    format!("invalid or unwired digital link {}", wire.description()).into(),
                );
            }
            resolved_wires.push(wire_timing(
                wire,
                reader,
                &readouts,
                measured.get(&MeasurementPoint::Wire(index)).copied(),
                inputs.iter().any(|active| Rc::ptr_eq(reader, active)),
            )?);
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
        let (longest_delay, longest_line) = ["drive", "probe"]
            .into_iter()
            .flat_map(|kind| self.lines.iter().filter(move |line| line.kind() == kind))
            .map(|line| (readouts.propagation(line), line))
            .reduce(|a, b| if b.0 > a.0 { b } else { a })
            .ok_or("the rack needs a drive or probe line")?;
        let common_reference = wiring[0].sequencer.reference.as_ref().filter(|reference| {
            wiring.iter().all(|own| {
                own.sequencer
                    .reference
                    .as_ref()
                    .is_some_and(|other| Rc::ptr_eq(reference, other))
            })
        });
        let mut report = vec![format!(
            "line delays: each controller adds to a line the longest line's {} ({} line of element {}) minus its own, so that every line reaches its element at once",
            ns(longest_delay),
            longest_line.kind(),
            longest_line.element()
        )];
        let mut graph = vec!["shared (one object, used by several):".to_owned()];
        for controller in &wiring {
            shared(&mut graph, &controller.sequencer.name, controller.names());
            controller.shared_converters(&mut graph);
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
        for own in &wiring {
            controllers.push(self.controller(
                own,
                &wiring,
                &resolved_wires,
                &readouts,
                longest_delay,
                &mut report,
            )?);
        }
        for timing in resolved_wires.iter().filter(|wire| !wire.active) {
            report.push(format!(
                "wire {}: {}; its source reads no line, not lowered",
                timing.wire.description(),
                timing.description
            ));
        }
        let reference_clock_ghz = common_reference.map(|reference| reference.ghz);
        if let Some(reference) = common_reference {
            report.push(format!(
                "reference clock {} GHz <- {}, shared by every sequencer",
                numeric(reference.ghz),
                reference.name
            ));
        } else {
            report.push("reference clock none: the sequencers share no one Reference, so each controller's start is known to one of its own cycles".into());
        }
        let mut control_system = json!({
            "controllers": controllers,
            "links": {},
            "line_switch_penalty_cycles": 0,
            "max_concurrent_drives": null,
            "max_concurrent_readouts": null,
        });
        if let Some(frequency) = reference_clock_ghz {
            control_system["reference_clock_ghz"] = json!(frequency);
        }
        let round_trips_ns = readouts.round_trips();
        Ok(System {
            rack: self.clone(),
            parts: Parts::default(),
            declared_inputs: declared_inputs.to_vec(),
            measured,
            control_system: ControlSystem(control_system),
            round_trips_ns,
            graph: graph.join("\n"),
            explanation: report.join("\n"),
        })
    }

    fn controller(
        &self,
        own: &ControllerWiring<'_>,
        wiring: &[ControllerWiring<'_>],
        wires: &[WireTiming<'_>],
        readouts: &Readouts<'_>,
        longest: f64,
        report: &mut Vec<String>,
    ) -> Result<Value> {
        let seq = own.sequencer;
        let index = wiring
            .iter()
            .position(|candidate| std::ptr::eq(candidate, own))
            .expect("controller from this rack");
        report.push(format!(
            "{} -> controllers[{index}] at {} GHz",
            seq.name,
            numeric(seq.clock_ghz)
        ));
        let timing = controller_timing(own, report)?;
        let mut controller = json!({
            "model": seq.name,
            "clock_ghz": seq.clock_ghz,
            "sample_rate_ghz": timing.rate_ghz,
            "cycles_per_timestep": timing.step,
            "alignment_tolerance_cycles": 0,
            "backend": null,
            "clock_skew_cycles": 0,
            "detector_recovery_cycles": 0,
            "detectors": {},
            "feedback_latency_cycles": 0,
            "instruction_cycles": 1,
            "max_fine_delay_ns": 0.0,
            "max_pulses": null,
            "min_idle_cycles": 0,
            "supports": null,
            "supports_timeouts": true,
            "version": null,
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
            if ownership == "shared" {
                controller["waveform_memory"] = json!(ownership);
            }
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
        let step_ns = timing.step as f64 / seq.clock_ghz;
        let fine_delay = fine_delay_grid(own, &mut controller, report)?;
        let mut drives = Vec::new();
        let mut probes = Vec::new();
        for output in &own.outputs {
            let group: Vec<_> = self
                .lines
                .iter()
                .filter(|line| line.output().is_some_and(|port| Rc::ptr_eq(port, output)))
                .collect();
            let kind = group[0].kind();
            let own_delay = readouts.propagation(group[0]);
            if group.iter().any(|line| {
                line.kind() != kind
                    || (readouts.propagation(line) - own_delay).abs() > slack(own_delay)
            }) {
                return Err(format!("{} needs one role and propagation delay", output.name).into());
            }
            let difference = longest - own_delay;
            let delay = if difference < slack(longest) {
                0.0
            } else {
                difference
            };
            let mut elements: Vec<_> = group.iter().map(|line| line.element()).collect();
            let elements_text = elements
                .iter()
                .map(i64::to_string)
                .collect::<Vec<_>>()
                .join(", ");
            let plural = if elements.len() > 1 { "s" } else { "" };
            let what = format!("{kind} line of element{plural} {elements_text}");
            let suffix = split_delay(&what, output, delay, step_ns, fine_delay)?;
            let original = group[0].delay_ns();
            let stages = if own_delay != original {
                format!("measured (its stages derive {})", ns(original))
            } else {
                stages_text(group[0].stages(), " + ")
            };
            report.push(format!(
                "  {what}: {} <- {stages}; delay {} = {} - {}{suffix}",
                ns(own_delay),
                ns(delay),
                ns(longest),
                ns(own_delay)
            ));
            elements.sort_unstable();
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
                for entry in group {
                    let element = entry.element();
                    let (trip, explanation) = readouts.trip(element);
                    round_trips.insert(element, trip);
                    report.push(format!(
                        "    round trip of element {element}: {explanation}; return delay {}",
                        ns(trip)
                    ));
                }
                if !line.is_object() {
                    line = json!({"qudit": elements[0]});
                }
                let shared_delay = round_trips
                    .values()
                    .next()
                    .copied()
                    .filter(|first| round_trips.values().all(|delay| delay == first));
                line["return_delay_ns"] =
                    shared_delay.map_or_else(|| json!(round_trips), |delay| json!(delay));
                probes.push(line);
            } else {
                drives.push(line);
            }
        }
        controller["drive_lines"] = json!(drives);
        controller["readout_lines"] = json!(probes);
        feedback(own, wiring, wires, readouts, &mut controller, report);
        Ok(controller)
    }
}
