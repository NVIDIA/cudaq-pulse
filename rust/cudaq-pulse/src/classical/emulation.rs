// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Run scheduled pulse programs against classical services in virtual time.
//! Supply [`EmulationRandom`] to replay Python measurement levels and jitter
//! draws exactly. A seed reproduces the Rust sampler's stream.

use std::{
    collections::BTreeMap,
    fmt,
    time::{Instant, SystemTime, UNIX_EPOCH},
};

use serde::Deserialize;

use crate::{
    ClassicalIqCall, Error, Module, Scheduled,
    export::{CallManifest, ControllerCall, ExportOptions, ManifestFunction},
    formatting::{PythonFloat, PythonGeneral},
    simulation::{ClassicalHandler, ClassicalStop, Measurement, Sampler},
    wire::{Part, Request, Response, Schema, Value},
};

mod udp;

pub use udp::UdpChannel;

const NOT_READY: i32 = 4;

/// The delay for one direction of a classical link.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[doc = include_str!("../python_links/classical/emulation/Transport.md")]
pub struct Transport {
    /// Fixed overhead in nanoseconds.
    #[doc = include_str!("../python_links/classical/emulation/Transport/fixed_ns.md")]
    pub fixed_ns: f64,
    /// Throughput in bytes per nanosecond, or zero for unlimited throughput.
    #[doc = include_str!("../python_links/classical/emulation/Transport/bytes_per_ns.md")]
    pub bytes_per_ns: f64,
    /// Mean exponential jitter in nanoseconds, or zero for no jitter.
    #[doc = include_str!("../python_links/classical/emulation/Transport/jitter_ns.md")]
    pub jitter_ns: f64,
}

impl fmt::Display for Transport {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "Transport(fixed_ns={}, bytes_per_ns={}, jitter_ns={})",
            PythonFloat(self.fixed_ns),
            PythonFloat(self.bytes_per_ns),
            PythonFloat(self.jitter_ns)
        )
    }
}

impl Transport {
    /// Draw the time to transfer one request or answer.
    #[doc = include_str!("../python_links/classical/emulation/Transport/delay_ns.md")]
    pub fn delay_ns(
        self,
        byte_count: usize,
        random: &mut dyn EmulationRandom,
    ) -> Result<f64, Error> {
        self.validate()?;
        let transfer = if self.bytes_per_ns > 0.0 {
            byte_count as f64 / self.bytes_per_ns
        } else {
            0.0
        };
        let jitter = if self.jitter_ns > 0.0 {
            random.exponential(self.jitter_ns)?
        } else {
            0.0
        };
        let delay = self.fixed_ns + transfer + jitter;
        if !jitter.is_finite() || jitter < 0.0 || !delay.is_finite() {
            return Err(invalid("transport drew an invalid delay"));
        }
        Ok(delay)
    }

    fn validate(self) -> Result<(), Error> {
        for (name, value) in [
            ("fixed_ns", self.fixed_ns),
            ("bytes_per_ns", self.bytes_per_ns),
            ("jitter_ns", self.jitter_ns),
        ] {
            if !value.is_finite() || value < 0.0 {
                return Err(invalid(format!(
                    "transport {name} must be finite and nonnegative"
                )));
            }
        }
        Ok(())
    }
}

/// Select the link whose transport should override the run's default.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub enum LinkSelector<'a> {
    /// Match the numeric link ID in the schedule.
    Id(i64),
    /// Match the configured link name.
    Name(&'a str),
}

/// Include or disregard service execution time in the virtual clock.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum ServiceTime {
    /// Add the time reported by the service to each call's virtual round-trip latency.
    #[default]
    Measured,
    /// Model link transport as the entire round-trip latency.
    None,
}

/// The sources of measurement levels, transport jitter, and controller randomness.
pub trait EmulationRandom {
    /// Supply the level reported by a measurement on the current shot.
    fn outcome(&mut self, measurement: &Measurement) -> Result<i64, Error>;

    /// Draw an exponential delay with the given positive mean in nanoseconds.
    fn exponential(&mut self, mean_ns: f64) -> Result<f64, Error>;

    /// Draw a value in `0..count` for a controller random source.
    fn random_index(&mut self, _count: i64) -> Result<i64, Error> {
        Err(invalid(
            "this emulation source does not supply controller random indices",
        ))
    }
}

impl EmulationRandom for Sampler {
    fn outcome(&mut self, _measurement: &Measurement) -> Result<i64, Error> {
        Ok(i64::from(self.unit() >= 0.5))
    }

    fn exponential(&mut self, mean_ns: f64) -> Result<f64, Error> {
        Ok(-mean_ns * (-self.unit()).ln_1p())
    }

    fn random_index(&mut self, count: i64) -> Result<i64, Error> {
        Ok(self.index(count))
    }
}

/// One classical call on an emulated shot.
#[derive(Clone, Debug, PartialEq)]
#[doc = include_str!("../python_links/classical/emulation/CallTrace.md")]
pub struct CallTrace {
    /// Name of the invoked classical function in the compiled program.
    #[doc = include_str!("../python_links/classical/emulation/CallTrace/function.md")]
    pub function: String,
    /// Virtual submission time since the start of the shot, in nanoseconds.
    #[doc = include_str!("../python_links/classical/emulation/CallTrace/submit_ns.md")]
    pub submit_ns: f64,
    /// Virtual round-trip latency in nanoseconds, including service time when configured.
    #[doc = include_str!("../python_links/classical/emulation/CallTrace/latency_ns.md")]
    pub latency_ns: f64,
    /// Nanoseconds budgeted for the transport and service, excluding feedback delay.
    #[doc = include_str!("../python_links/classical/emulation/CallTrace/budget_ns.md")]
    pub budget_ns: f64,
    /// Whether the service supplied a ready answer within the call's budget.
    #[doc = include_str!("../python_links/classical/emulation/CallTrace/in_time.md")]
    pub in_time: bool,
    /// Decoded classical arguments in the function's declaration order.
    #[doc = include_str!("../python_links/classical/emulation/CallTrace/inputs.md")]
    pub inputs: Vec<Value>,
    /// The answer from the service, including an answer that came late.
    #[doc = include_str!("../python_links/classical/emulation/CallTrace/answer.md")]
    pub answer: Vec<Value>,
    /// Whether the program waits for this call.
    pub waited: bool,
}

/// Per-shot outcomes, classical calls and final times from an emulation.
#[derive(Clone, Debug, Default, PartialEq)]
#[doc = include_str!("../python_links/classical/emulation/EmulationResult.md")]
pub struct EmulationResult {
    /// Measurement levels reported for each shot, in execution order.
    #[doc = include_str!("../python_links/classical/emulation/EmulationResult/outcomes.md")]
    pub outcomes: Vec<Vec<i64>>,
    /// Classical calls made on each shot, in submission order.
    #[doc = include_str!("../python_links/classical/emulation/EmulationResult/calls.md")]
    pub calls: Vec<Vec<CallTrace>>,
    /// Virtual duration of each completed shot, in nanoseconds.
    #[doc = include_str!("../python_links/classical/emulation/EmulationResult/ends_ns.md")]
    pub ends_ns: Vec<f64>,
    /// Measured wall-clock time of the run, in seconds.
    pub wall_s: f64,
}

impl fmt::Display for EmulationResult {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let shots = self.calls.len();
        let calls: usize = self.calls.iter().map(Vec::len).sum();
        let late = self
            .calls
            .iter()
            .flatten()
            .filter(|call| call.waited && !call.in_time)
            .count();
        let shot_label = if shots == 1 { "shot" } else { "shots" };
        let call_label = if calls == 1 { "call" } else { "calls" };
        write!(
            f,
            "<EmulationResult {shots} {shot_label}, {calls} {call_label}, {late} late, {} s wall>",
            PythonGeneral(self.wall_s),
        )
    }
}

impl EmulationResult {
    /// Fraction of calls waited on by the program whose answers missed their budget.
    #[doc = include_str!("../python_links/classical/emulation/EmulationResult/late_fraction.md")]
    pub fn late_fraction(&self) -> f64 {
        let mut wait_count = 0;
        let mut late_count = 0;
        for call in self.calls.iter().flatten().filter(|call| call.waited) {
            wait_count += 1;
            late_count += usize::from(!call.in_time);
        }
        if wait_count == 0 {
            0.0
        } else {
            late_count as f64 / wait_count as f64
        }
    }

    /// Calls made by all shots per second of wall-clock time.
    pub fn calls_per_second(&self) -> f64 {
        if self.wall_s > 0.0 {
            self.calls.iter().map(Vec::len).sum::<usize>() as f64 / self.wall_s
        } else {
            f64::INFINITY
        }
    }
}

/// A channel's wire answer and the service time it reports.
#[derive(Clone, Debug, PartialEq)]
pub struct ChannelReply {
    /// Encoded wire response, including its header and payload.
    pub bytes: Vec<u8>,
    /// Nonnegative time spent in the service, in nanoseconds.
    pub service_ns: f64,
}

/// Exchange wire requests and answers with a classical service.
pub trait Channel {
    /// Send the encoded request described by `function` and `schema` and return its response.
    ///
    /// `history` contains calls already completed on the current shot.
    fn call(
        &mut self,
        function: &ManifestFunction,
        schema: &Schema,
        request: &[u8],
        history: &[CallTrace],
    ) -> Result<ChannelReply, Error>;
}

/// A channel that runs named Rust callbacks in this process.
#[doc = include_str!("../python_links/classical/emulation/InProcess.md")]
pub struct InProcess<'a> {
    handlers: BTreeMap<&'a str, &'a crate::simulation::CallHandler<'a>>,
}

impl fmt::Display for InProcess<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.handlers.is_empty() {
            return f.write_str("<InProcess serving nothing>");
        }
        let names = self.handlers.keys().copied().collect::<Vec<_>>().join(", ");
        write!(f, "<InProcess serving {names}>")
    }
}

impl<'a> InProcess<'a> {
    /// Bind named callback handlers to an in-process channel.
    ///
    /// # Errors
    ///
    /// Returns an error if a handler name is empty or appears more than once.
    pub fn new(handlers: &[ClassicalHandler<'a>]) -> Result<Self, Error> {
        let mut by_name = BTreeMap::new();
        for handler in handlers {
            if handler.function.is_empty()
                || by_name.insert(handler.function, handler.handle).is_some()
            {
                return Err(invalid("handler names must be nonempty and distinct"));
            }
        }
        Ok(Self { handlers: by_name })
    }
}

impl Channel for InProcess<'_> {
    fn call(
        &mut self,
        function: &ManifestFunction,
        schema: &Schema,
        request: &[u8],
        _history: &[CallTrace],
    ) -> Result<ChannelReply, Error> {
        let handler = self.handlers.get(function.name.as_str()).ok_or_else(|| {
            Error::ClassicalExecution(format!("no service for {:?}", function.name))
        })?;
        let request = Request::decode(request, Some(function.dispatch_key))?;
        let inputs = schema.unpack(Part::Arguments, request.payload)?;
        let start = Instant::now();
        let answer = handler(&inputs);
        let service_ns = start.elapsed().as_secs_f64() * 1e9;
        let (status, payload) = match answer {
            Ok(answer) => {
                let payload = pack(schema, Part::Results, &answer).map_err(|error| {
                    schema
                        .answer_length_mismatch(&function.name, &answer)
                        .map_or(error, invalid)
                })?;
                (0, payload)
            }
            Err(Error::ClassicalNotReady) => (NOT_READY, Vec::new()),
            Err(error) => return Err(error),
        };
        let bytes = Response {
            status,
            request_id: request.request_id,
            timestamp: request.timestamp,
            payload: &payload,
        }
        .encode()?;
        Ok(ChannelReply { bytes, service_ns })
    }
}

/// Configuration for virtual-time classical emulation.
pub struct EmulationOptions<'a> {
    /// Number of shots to emulate.
    pub shots_count: usize,
    /// Handlers for classical calls when using the in-process channel.
    pub handlers: &'a [ClassicalHandler<'a>],
    /// The transport used by links with no override.
    pub transport: Transport,
    /// Link IDs take precedence over their names.
    pub link_transports: &'a [(LinkSelector<'a>, Transport)],
    /// Whether to include measured service time in the virtual schedule.
    pub service_time: ServiceTime,
    /// Seed of the Rust measurement, jitter, and controller randomness sampler.
    pub seed: Option<u64>,
}

impl Default for EmulationOptions<'_> {
    fn default() -> Self {
        Self {
            shots_count: 1,
            handlers: &[],
            transport: Transport::default(),
            link_transports: &[],
            service_time: ServiceTime::Measured,
            seed: None,
        }
    }
}

#[derive(Deserialize)]
pub(crate) struct EmulationMetadata {
    clock_ghz: f64,
    pub(crate) calls: Vec<ControllerCall>,
    links: BTreeMap<i64, EmulationLink>,
    pub(crate) manifest: CallManifest,
}

#[derive(Deserialize)]
struct EmulationLink {
    name: Option<String>,
    feedback_ns: f64,
}

fn invalid(reason: impl Into<String>) -> Error {
    Error::InvalidSimulationInput(reason.into())
}

fn native(reason: &'static str) -> Error {
    Error::InvalidNativeOutput {
        operation: "classical emulation",
        reason,
    }
}

fn pack(schema: &Schema, part: Part, values: &[Value]) -> Result<Vec<u8>, Error> {
    schema.pack(
        part,
        &values.iter().map(Value::as_field).collect::<Vec<_>>(),
    )
}

fn seed(options: &EmulationOptions<'_>) -> u64 {
    options.seed.unwrap_or_else(|| {
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |time| time.as_nanos() as u64)
    })
}

/// Emulate concrete classical calls using the supplied Rust handlers.
#[doc = include_str!("../python_links/classical/emulation/emulate.md")]
pub fn emulate(
    program: &Scheduled,
    options: &EmulationOptions<'_>,
) -> Result<EmulationResult, Error> {
    let mut channel = InProcess::new(options.handlers)?;
    emulate_with(program, options, &mut channel, &mut Sampler(seed(options)))
}

/// Emulate using a supplied wire channel and source of measurements and jitter.
pub fn emulate_with(
    program: &Scheduled,
    options: &EmulationOptions<'_>,
    channel: &mut dyn Channel,
    random: &mut dyn EmulationRandom,
) -> Result<EmulationResult, Error> {
    if options.shots_count == 0 {
        return Err(invalid("shots_count must be positive"));
    }
    options.transport.validate()?;
    let prepared = if program.random_indices().is_empty() {
        None
    } else {
        program.prepare_classical_loops()?
    };
    let program = prepared.as_ref().unwrap_or(program);
    let metadata = read_metadata(program)?;
    let mut transports = BTreeMap::new();
    for &(selector, transport) in options.link_transports {
        transport.validate()?;
        let known = match selector {
            LinkSelector::Id(id) => {
                metadata.links.contains_key(&id) || program.link_names().contains_key(&id)
            }
            LinkSelector::Name(name) => {
                metadata
                    .links
                    .values()
                    .any(|link| link.name.as_deref() == Some(name))
                    || program.link_names().values().any(|link| link == name)
            }
        };
        if !known || transports.insert(selector, transport).is_some() {
            return Err(invalid(format!(
                "unknown or repeated transport link {selector:?}"
            )));
        }
    }
    let mut run = Run {
        program,
        options,
        metadata,
        transports,
        channel,
        random,
        request_id: 0,
    };
    let start = Instant::now();
    let mut result = EmulationResult::default();
    for _ in 0..options.shots_count {
        run.shot(&mut result)?;
    }
    result.wall_s = start.elapsed().as_secs_f64();
    Ok(result)
}

pub(crate) fn read_metadata(program: &Scheduled) -> Result<EmulationMetadata, Error> {
    let mut metadata: EmulationMetadata = serde_json::from_slice(&program.export_emulator(
        &ExportOptions {
            quantum_system: "",
            drive_frequencies_hz: &[],
            readout_frequencies_hz: &[],
            readout_depletion_ns: &[],
            target: None,
            qudits: &[],
            sample_rate_ghz: None,
            schedule: crate::Schedule::default(),
        },
        None,
    )?)
    .map_err(|_| native("invalid native emulator metadata"))?;
    for function in &mut metadata.manifest.functions {
        if let Some(name) = program.link_names().get(&function.link) {
            function.link_name = Some(name.clone());
        }
    }
    for (id, link) in &mut metadata.links {
        if let Some(name) = program.link_names().get(id) {
            link.name = Some(name.clone());
        }
    }
    Ok(metadata)
}

struct Run<'a, 'b> {
    program: &'a Scheduled,
    options: &'a EmulationOptions<'b>,
    metadata: EmulationMetadata,
    transports: BTreeMap<LinkSelector<'b>, Transport>,
    channel: &'a mut dyn Channel,
    random: &'a mut dyn EmulationRandom,
    request_id: u32,
}

impl Run<'_, '_> {
    fn shot(&mut self, result: &mut EmulationResult) -> Result<(), Error> {
        let mut bound = None;
        let mut path = Vec::<Vec<i64>>::new();
        let mut outcomes = Vec::new();
        let mut traces = Vec::new();
        loop {
            let module = bound
                .as_ref()
                .unwrap_or_else(|| self.program.simulation_module());
            let entries = path.iter().map(Vec::as_slice).collect::<Vec<_>>();
            let measurement = module.next_measurement(&entries)?;
            let call = module.next_emulation_call(&entries)?;
            if let Some(call) = call.filter(|call| {
                measurement
                    .as_ref()
                    .is_none_or(|stop| call.start_ns < stop.measurement.end_ns - 1e-9)
            }) {
                bound = Some(self.bind(module, call, &mut traces)?);
            } else if let Some(stop) = measurement {
                let level = self.random.outcome(&stop.measurement)?;
                if level < 0 {
                    return Err(invalid("a measurement level must be nonnegative"));
                }
                let mut entry = Vec::with_capacity(stop.iteration.len() + 2);
                entry.push(stop.index);
                entry.extend(stop.iteration);
                entry.push(level);
                path.push(entry);
                outcomes.push(level);
            } else {
                result
                    .ends_ns
                    .push(module.duration_cycles()? as f64 / self.metadata.clock_ghz);
                result.outcomes.push(outcomes);
                result.calls.push(traces);
                return Ok(());
            }
        }
    }

    fn bind(
        &mut self,
        module: &Module,
        call: ClassicalIqCall,
        traces: &mut Vec<CallTrace>,
    ) -> Result<Module, Error> {
        if !call.iq_inputs.is_empty() {
            return Err(invalid(
                "virtual-time emulation requires an IQ source for IQ arguments",
            ));
        }
        let function = self
            .metadata
            .manifest
            .functions
            .iter()
            .find(|function| function.name == call.function)
            .ok_or_else(|| native("call is absent from the manifest"))?;
        let link = self
            .metadata
            .links
            .get(&function.link)
            .ok_or_else(|| native("call link is absent from the manifest"))?;
        let baseline = usize::try_from(call.index)
            .ok()
            .and_then(|i| self.metadata.calls.get(i))
            .filter(|baseline| baseline.function == call.function && baseline.iteration.is_empty())
            .ok_or_else(|| native("call site is absent from the original schedule"))?;
        let relative_due = baseline
            .due_cycles
            .zip(baseline.submit_cycles)
            .map(|(due, start)| (due - start) as f64 / self.metadata.clock_ghz)
            .ok_or_else(|| native("call site has no original timing"))?;
        let budget_ns = relative_due - link.feedback_ns;
        if let Some(count) = function.random {
            let value = self.random.random_index(count)?;
            if !(0..count).contains(&value) {
                return Err(invalid(
                    "controller random index is outside its declared range",
                ));
            }
            let waited = call.timing.taken_ns.is_some();
            let values = match (waited, call.timing.timeout_ns) {
                (false, _) => Vec::new(),
                (true, Some(_)) => vec![1.0, value as f64],
                (true, None) => vec![value as f64],
            };
            let bound = module.bind_emulation_call(call.index, &values, 0.0)?;
            if waited {
                bound.schedule(self.program.simulation_schedule())?;
            }
            traces.push(CallTrace {
                function: call.function,
                submit_ns: call.start_ns,
                latency_ns: call.timing.nominal_ns,
                budget_ns,
                in_time: true,
                inputs: Vec::new(),
                answer: vec![Value::I64(vec![value])],
                waited,
            });
            return Ok(bound);
        }
        let transport = self
            .transports
            .get(&LinkSelector::Id(function.link))
            .or_else(|| {
                link.name
                    .as_deref()
                    .and_then(|name| self.transports.get(&LinkSelector::Name(name)))
            })
            .copied()
            .unwrap_or(self.options.transport);
        let schema = ClassicalStop::schema(&call)?;
        let stop = ClassicalStop::decode(&schema, &call.input_values)?;
        let input_bytes = pack(&schema, Part::Arguments, &stop.arguments)?;
        let request = Request {
            dispatch_key: function.dispatch_key,
            request_id: self.request_id,
            timestamp: 0,
            payload: &input_bytes,
        }
        .encode()?;
        let reply = self.channel.call(function, &schema, &request, traces)?;
        let response = Response::decode(&reply.bytes)?;
        if response.request_id != self.request_id {
            return Err(Error::ClassicalExecution(format!(
                "{:?} sent request {} and got the answer to request {}",
                call.function, self.request_id, response.request_id
            )));
        }
        let ready = response.status == 0;
        if !ready
            && (response.status != NOT_READY
                || !super::qec::is_decoder_dispatch_key(function.dispatch_key))
        {
            return Err(Error::ClassicalExecution(format!(
                "{:?} answered request {} with status {}",
                call.function, response.request_id, response.status
            )));
        }
        self.request_id = self
            .request_id
            .checked_add(1)
            .ok_or_else(|| invalid("classical request count exceeds the wire ID space"))?;
        let mut latency_ns = transport.delay_ns(request.len(), self.random)?
            + transport.delay_ns(reply.bytes.len(), self.random)?;
        if self.options.service_time == ServiceTime::Measured {
            if !reply.service_ns.is_finite() || reply.service_ns < 0.0 {
                return Err(invalid("service time must be finite and nonnegative"));
            }
            latency_ns += reply.service_ns;
        }
        if !latency_ns.is_finite() {
            return Err(invalid(
                "classical answer latency is outside the finite range",
            ));
        }
        let in_time = ready && latency_ns <= budget_ns;
        let waited = call.timing.taken_ns.is_some();
        let timeout = call.timing.timeout_ns.is_some();
        if waited && !ready && !timeout {
            return Err(Error::ClassicalExecution(format!(
                "decoder call {:?} answered request {} with NOT_READY and has no timeout",
                call.function, response.request_id
            )));
        }
        let answer = if ready {
            schema.unpack(Part::Results, response.payload)?
        } else {
            Vec::new()
        };
        let mut values = Vec::new();
        if waited {
            if timeout {
                values.push(if in_time { 1.0 } else { 0.0 });
            }
            if timeout && !in_time {
                let answer_count = schema
                    .fields(Part::Results)
                    .iter()
                    .map(|field| field.num_elements as usize)
                    .sum::<usize>();
                values.resize(1 + answer_count, 0.0);
            } else {
                values.extend(stop.answer(&call.function, &answer)?);
            }
        }
        let bound =
            module.bind_emulation_call(call.index, &values, (latency_ns - budget_ns).max(0.0))?;
        if waited {
            bound.schedule(self.program.simulation_schedule())?;
        }
        traces.push(CallTrace {
            function: call.function,
            submit_ns: call.start_ns,
            latency_ns,
            budget_ns,
            in_time,
            inputs: stop.arguments,
            answer,
            waited,
        });
        Ok(bound)
    }
}
