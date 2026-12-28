// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Adapt Lab's saved wiring document and controller export to the pinned SDK.

use std::{
    cell::RefCell,
    collections::{BTreeMap, BTreeSet},
    rc::Rc,
};

use cudaq_pulse::electronics::{
    Adc, Amplifier, Attenuator, Cable, Dac, DigitalLink, Discriminator, ElectronicsError,
    FineDelay, Input, Line, MeasurementPoint, Memory, Output, Part, Parts, Reference, Sequencer,
    Stage, System, Tones, Wire, WireSource, WireTarget,
};
use cudaq_pulse::export::decorate_flat_shared_outputs;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

type Result<T> = std::result::Result<T, String>;

fn one() -> u64 {
    1
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct DocumentPart {
    id: String,
    kind: String,
    fields: Value,
}

struct PartRow {
    id: String,
    specification: PartSpec,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
enum PartSpec {
    Reference {
        ghz: f64,
    },
    Sequencer {
        clock_ghz: f64,
        reference: Option<String>,
        #[serde(default = "one")]
        issue_cycles: u64,
    },
    #[serde(rename = "DAC")]
    Dac {
        rate_ghz: f64,
        #[serde(default = "one")]
        grid_samples: u64,
        #[serde(default)]
        min_samples: u64,
    },
    #[serde(rename = "ADC")]
    Adc {
        rate_ghz: f64,
        #[serde(default)]
        pipeline_ns: f64,
    },
    Tones {
        count: u64,
    },
    Memory {
        samples: u64,
    },
    Discriminator {
        latency_ns: f64,
    },
    DigitalLink {
        latency_ns: f64,
    },
    FineDelay {
        step_ns: f64,
        range_ns: f64,
    },
    Output {
        sequencer: String,
        dacs: Vec<String>,
        tones: String,
        memory: String,
        fine_delay: Option<String>,
    },
    Input {
        sequencer: String,
        adc: String,
        discriminator: String,
        tones: String,
    },
    Stage {
        #[serde(default)]
        delay_ns: f64,
        #[serde(default)]
        gain_db: f64,
        band_hz: Option<[f64; 2]>,
    },
    Cable {
        delay_ns: f64,
        #[serde(default)]
        loss_db: f64,
        band_hz: Option<[f64; 2]>,
    },
    Attenuator {
        db: f64,
        band_hz: Option<[f64; 2]>,
    },
    Amplifier {
        gain_db: f64,
        #[serde(default)]
        delay_ns: f64,
        band_hz: Option<[f64; 2]>,
    },
}

impl PartSpec {
    fn stage(&self) -> Option<Stage> {
        match *self {
            Self::Stage {
                delay_ns,
                gain_db,
                band_hz,
            } => Some(Stage::Custom {
                delay_ns,
                gain_db,
                band_hz,
            }),
            Self::Cable {
                delay_ns,
                loss_db,
                band_hz,
            } => Some(Stage::Cable(Cable {
                delay_ns,
                loss_db,
                band_hz,
            })),
            Self::Attenuator { db, band_hz } => Some(Stage::Attenuator(Attenuator { db, band_hz })),
            Self::Amplifier {
                gain_db,
                delay_ns,
                band_hz,
            } => Some(Stage::Amplifier(Amplifier {
                gain_db,
                delay_ns,
                band_hz,
            })),
            _ => None,
        }
    }
}

#[derive(Deserialize)]
#[serde(rename_all = "snake_case")]
enum LineKind {
    Drive,
    Probe,
    Return,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct LineRow {
    id: String,
    kind: LineKind,
    carrier: i64,
    terminal: String,
    stages: Vec<String>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct WireRow {
    id: String,
    source: String,
    target: String,
    via: Option<String>,
}

#[derive(Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
enum Delay {
    Wire { wire: String, ns: f64 },
    RoundTrip { carrier: i64, ns: f64 },
    Probe { carrier: i64, ns: f64 },
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Document {
    version: u8,
    parts: Vec<DocumentPart>,
    lines: Vec<LineRow>,
    #[serde(default)]
    wires: Vec<WireRow>,
    #[serde(default)]
    measurements: Vec<Value>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct SharedOutputExport {
    program: Value,
    #[serde(default)]
    drive_lines: Vec<SharedLine>,
    #[serde(default)]
    readout_lines: Vec<SharedLine>,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct SharedLine {
    qudits: Vec<i64>,
    max_concurrent_tones: usize,
}

fn id(value: &str) -> Result<()> {
    if value.is_empty() || value.trim() != value || value.chars().any(char::is_control) {
        return Err("Use nonempty printable IDs without surrounding spaces.".into());
    }
    Ok(())
}

struct PartsBuilder<'a> {
    specs: BTreeMap<&'a str, &'a PartSpec>,
    resolved: BTreeMap<String, Part>,
    visiting: BTreeSet<String>,
}

impl<'a> PartsBuilder<'a> {
    fn new(rows: &'a [PartRow]) -> Result<Self> {
        let mut specs = BTreeMap::new();
        for row in rows {
            id(&row.id)?;
            if specs.insert(row.id.as_str(), &row.specification).is_some() {
                return Err(format!("Duplicate part ID {:?}.", row.id));
            }
        }
        Ok(Self {
            specs,
            resolved: BTreeMap::new(),
            visiting: BTreeSet::new(),
        })
    }

    fn typed<T: TryFrom<Part, Error = ElectronicsError>>(&mut self, name: &str) -> Result<T> {
        T::try_from(self.part(name)?).map_err(|error| format!("Part {name:?}: {error}."))
    }

    fn optional<T: TryFrom<Part, Error = ElectronicsError>>(
        &mut self,
        name: &Option<String>,
    ) -> Result<Option<T>> {
        name.as_deref().map(|key| self.typed(key)).transpose()
    }

    fn part(&mut self, name: &str) -> Result<Part> {
        if let Some(part) = self.resolved.get(name) {
            return Ok(part.clone());
        }
        let specification = self
            .specs
            .get(name)
            .copied()
            .ok_or_else(|| format!("Unknown part {name:?}."))?;
        if !self.visiting.insert(name.into()) {
            return Err(format!(
                "Electronics part references form a cycle at {name:?}."
            ));
        }
        let part = self
            .make_part(name, specification)
            .map_err(|error| format!("Part {name:?}: {error}"))?;
        self.visiting.remove(name);
        self.resolved.insert(name.into(), part.clone());
        Ok(part)
    }

    fn make_part(&mut self, id: &str, spec: &PartSpec) -> Result<Part> {
        let name = id.to_owned();
        Ok(match spec {
            PartSpec::Reference { ghz } => Rc::new(Reference { name, ghz: *ghz }).into(),
            PartSpec::Sequencer {
                clock_ghz,
                reference,
                issue_cycles,
            } => Rc::new(Sequencer {
                name,
                clock_ghz: *clock_ghz,
                reference: self.optional(reference)?,
                issue_cycles: *issue_cycles,
            })
            .into(),
            PartSpec::Dac {
                rate_ghz,
                grid_samples,
                min_samples,
            } => Rc::new(Dac {
                name,
                rate_ghz: *rate_ghz,
                grid_samples: *grid_samples,
                min_samples: *min_samples,
            })
            .into(),
            PartSpec::Adc {
                rate_ghz,
                pipeline_ns,
            } => Rc::new(Adc {
                name,
                rate_ghz: *rate_ghz,
                pipeline_ns: *pipeline_ns,
            })
            .into(),
            PartSpec::Tones { count } => Rc::new(Tones {
                name,
                count: *count,
            })
            .into(),
            PartSpec::Memory { samples } => Rc::new(Memory {
                name,
                samples: *samples,
            })
            .into(),
            PartSpec::Discriminator { latency_ns } => Rc::new(Discriminator {
                name,
                latency_ns: *latency_ns,
            })
            .into(),
            PartSpec::DigitalLink { latency_ns } => Rc::new(DigitalLink {
                latency_ns: *latency_ns,
            })
            .into(),
            PartSpec::FineDelay { step_ns, range_ns } => Rc::new(FineDelay {
                name,
                step_ns: *step_ns,
                range_ns: *range_ns,
            })
            .into(),
            PartSpec::Output {
                sequencer,
                dacs,
                tones,
                memory,
                fine_delay,
            } => Rc::new(Output {
                name,
                sequencer: self.typed(sequencer)?,
                dacs: dacs
                    .iter()
                    .map(|key| self.typed(key))
                    .collect::<Result<_>>()?,
                tones: self.typed(tones)?,
                memory: self.typed(memory)?,
                fine_delay: self.optional(fine_delay)?,
            })
            .into(),
            PartSpec::Input {
                sequencer,
                adc,
                discriminator,
                tones,
            } => Rc::new(Input {
                name,
                sequencer: self.typed(sequencer)?,
                adc: self.typed(adc)?,
                discriminator: self.typed(discriminator)?,
                tones: self.typed(tones)?,
            })
            .into(),
            _ => return Err("An analog stage can only be placed on an analog line.".into()),
        })
    }

    fn named_parts(&mut self, rows: &[PartRow]) -> Result<Parts> {
        let mut parts = Parts::default();
        for row in rows {
            if row.specification.stage().is_none() {
                parts.insert(row.id.as_str(), self.part(&row.id)?);
            }
        }
        Ok(parts)
    }

    fn line(&mut self, row: &LineRow) -> Result<Line> {
        let element = row.carrier;
        let stages = row
            .stages
            .iter()
            .map(|name| {
                self.specs
                    .get(name.as_str())
                    .and_then(|part| part.stage())
                    .ok_or_else(|| format!("Choose an analog stage for {name:?}."))
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(match row.kind {
            LineKind::Drive => Line::Drive {
                output: self.typed(&row.terminal)?,
                element,
                stages,
            },
            LineKind::Probe => Line::Probe {
                output: self.typed(&row.terminal)?,
                element,
                stages,
            },
            LineKind::Return => Line::Return {
                input: self.typed(&row.terminal)?,
                element,
                stages,
            },
        })
    }

    fn wire(&mut self, row: &WireRow) -> Result<Rc<Wire>> {
        let source = match self.part(&row.source)? {
            Part::Input(input) => WireSource::Input(input),
            Part::Discriminator(discriminator) => WireSource::Discriminator(discriminator),
            _ => {
                return Err(format!(
                    "Wire {:?}: choose an input or discriminator.",
                    row.id
                ));
            }
        };
        let target = match self.part(&row.target)? {
            Part::Sequencer(sequencer) => WireTarget::Sequencer(sequencer),
            Part::Output(output) => WireTarget::Output(output),
            _ => return Err(format!("Wire {:?}: choose a sequencer or output.", row.id)),
        };
        Ok(Rc::new(Wire::new(source, target, self.optional(&row.via)?)))
    }
}

fn derive(text: &[u8]) -> Result<Value> {
    let document: Document = serde_json::from_slice(text).map_err(|error| error.to_string())?;
    if document.version != 1 {
        return Err("Choose a version 1 control electronics document.".into());
    }
    if document.parts.len() > 512
        || document.lines.len() > 512
        || document.wires.len() > 512
        || document.measurements.len() > 1024
    {
        return Err("This rack exceeds the browser composition size limit.".into());
    }
    let rows = document
        .parts
        .into_iter()
        .map(|row| {
            let specification = serde_json::from_value(json!({ (row.kind): row.fields }))
                .map_err(|error| format!("Part {:?}: {error}", row.id))?;
            Ok(PartRow {
                id: row.id,
                specification,
            })
        })
        .collect::<Result<Vec<_>>>()?;
    let mut builder = PartsBuilder::new(&rows)?;
    let parts = builder.named_parts(&rows)?;
    let mut line_ids = BTreeSet::new();
    let mut lines = Vec::new();
    for row in &document.lines {
        id(&row.id)?;
        if !line_ids.insert(&row.id) {
            return Err(format!("Duplicate analog line ID {:?}.", row.id));
        }
        lines.push(
            builder
                .line(row)
                .map_err(|error| format!("Line {:?}: {error}", row.id))?,
        );
    }
    let mut wire_ids = BTreeMap::new();
    let mut wires = Vec::new();
    for row in &document.wires {
        id(&row.id)?;
        if wire_ids.insert(row.id.as_str(), wires.len()).is_some() {
            return Err(format!("Duplicate wire ID {:?}.", row.id));
        }
        wires.push(builder.wire(row)?);
    }
    let mut measured = BTreeMap::new();
    for delay in document.measurements {
        let Value::Object(mut fields) = delay else {
            return Err("Choose a measured delay object.".into());
        };
        let Some(Value::String(kind)) = fields.remove("kind") else {
            return Err("Choose a measured delay kind.".into());
        };
        let delay =
            serde_json::from_value(json!({ (kind): fields })).map_err(|error| error.to_string())?;
        let (point, ns) =
            match delay {
                Delay::Wire { wire, ns } => (
                    MeasurementPoint::Wire(*wire_ids.get(wire.as_str()).ok_or_else(|| {
                        format!("Measured delay refers to unknown wire {wire:?}.")
                    })?),
                    ns,
                ),
                Delay::RoundTrip { carrier, ns } => (MeasurementPoint::Readout(carrier), ns),
                Delay::Probe { carrier, ns } => (MeasurementPoint::Probe(carrier), ns),
            };
        if ns < 0.0 || !ns.is_finite() {
            return Err("Measured delays must be finite and nonnegative.".into());
        }
        if measured.insert(point, ns).is_some() {
            return Err("Each measured delay needs a distinct point.".into());
        }
    }
    let mut system = System::from_parts(parts, lines, wires).map_err(|error| error.to_string())?;
    if !measured.is_empty() {
        system = system
            .with_measured(measured)
            .map_err(|error| error.to_string())?;
    }
    Ok(json!({
        "control_system": system.control_system().as_dict(),
        "graph": system.graph(),
        "explanation": system.explain(),
    }))
}

fn decorate_shared_outputs(text: &[u8]) -> Result<Value> {
    let SharedOutputExport {
        mut program,
        drive_lines,
        readout_lines,
    } = serde_json::from_slice(text).map_err(|error| error.to_string())?;
    if program.get("format").and_then(Value::as_str) != Some("cudaq-pulse.controller/1") {
        return Err("Shared output decoration needs a controller format /1 artifact.".into());
    }
    for (role, lines) in [("drive", &drive_lines), ("readout", &readout_lines)] {
        let mut carriers = BTreeSet::new();
        for line in lines {
            if !(2..=512).contains(&line.qudits.len())
                || !(1..=line.qudits.len()).contains(&line.max_concurrent_tones)
            {
                return Err(format!(
                    "A shared {role} line needs distinct carriers and a supported tone capacity."
                ).into());
            }
            for &qudit in &line.qudits {
                if qudit < 0 || !carriers.insert(qudit) {
                    return Err(format!(
                        "A carrier can belong to only one shared {role} line in the export."
                    ).into());
                }
            }
        }
    }
    decorate_flat_shared_outputs(&mut program, json!(drive_lines), json!(readout_lines))
        .map_err(|error| error.to_string())?;
    Ok(program)
}

fn prepare_input(len: usize, limit: usize) -> *mut u8 {
    if len == 0 || len > limit {
        return std::ptr::null_mut();
    }
    INPUT.with_borrow_mut(|bytes| {
        bytes.resize(len, 0);
        bytes.as_mut_ptr()
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn pulse_electronics_prepare(len: usize) -> *mut u8 {
    prepare_input(len, 2 * 1024 * 1024)
}

#[unsafe(no_mangle)]
pub extern "C" fn pulse_electronics_prepare_controller(len: usize) -> *mut u8 {
    prepare_input(len, 16 * 1024 * 1024)
}

thread_local! {
    static INPUT: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
    static OUTPUT: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
}

/// Return a packed Wasm address and length. The bytes live until the next call.
#[unsafe(no_mangle)]
pub extern "C" fn pulse_electronics_derive() -> u64 {
    respond(INPUT.with_borrow(|document| derive(document)))
}

/// Decorate a validated controller export with the selected controller's shared outputs.
#[unsafe(no_mangle)]
pub extern "C" fn pulse_electronics_decorate_shared_drives() -> u64 {
    respond(INPUT.with_borrow(|document| decorate_shared_outputs(document)))
}

fn respond(value: Result<Value>) -> u64 {
    let result = match value {
        Ok(value) => json!({ "result": value }),
        Err(error) => json!({ "error": error }),
    };
    OUTPUT.with_borrow_mut(|bytes| {
        bytes.clear();
        serde_json::to_writer(&mut *bytes, &result).expect("a JSON response");
        ((bytes.as_ptr() as usize as u64) << 32) | bytes.len() as u64
    })
}
