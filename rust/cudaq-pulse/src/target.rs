// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{
    collections::{BTreeMap, BTreeSet},
    fmt::{self, Write},
    fs, io,
    path::Path,
    sync::Arc,
};

use serde::Deserialize;
use serde_json::{Number, Value};

use crate::ErrorKind;
use crate::formatting::write_python_float;
use crate::gates::{Gate, GateCalibration};
use crate::module::ControlAttributes;
use crate::simulation::SystemReadoutCrosstalk;

const FORMAT: &str = "cudaq-pulse.target/1";
const GATE_COUNT: usize = Gate::Z as usize + 1;

/// Failure to read or validate a compile target.
#[derive(Debug)]
#[non_exhaustive]
pub enum TargetError {
    /// The target file could not be read.
    Io(io::Error),
    /// The JSON syntax or field types are invalid.
    Json(serde_json::Error),
    /// The reader does not support this target format.
    UnsupportedFormat(String),
    /// The target fields disagree or contain invalid values.
    Invalid(String),
}

impl TargetError {
    /// Return the category of a target read or validation failure.
    pub const fn kind(&self) -> ErrorKind {
        match self {
            Self::Io(_) => ErrorKind::Io,
            Self::Json(_) | Self::Invalid(_) => ErrorKind::InvalidValue,
            Self::UnsupportedFormat(_) => ErrorKind::Unsupported,
        }
    }
}

impl fmt::Display for TargetError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(error) => write!(f, "could not read compile target: {error}"),
            Self::Json(error) => write!(f, "invalid compile target JSON: {error}"),
            Self::UnsupportedFormat(format) => {
                write!(f, "unsupported compile target format {format}")
            }
            Self::Invalid(message) => write!(f, "invalid compile target: {message}"),
        }
    }
}

impl std::error::Error for TargetError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(error) => Some(error),
            Self::Json(error) => Some(error),
            _ => None,
        }
    }
}

fn invalid(message: impl Into<String>) -> TargetError {
    TargetError::Invalid(message.into())
}

/// A drive or readout line in a compile target.
#[derive(Clone, Copy, Debug, Deserialize, Eq, Ord, PartialEq, PartialOrd)]
#[serde(rename_all = "snake_case")]
pub enum LineRole {
    /// Line used to drive a carrier transition.
    Drive,
    /// Line used to measure a carrier.
    Readout,
}

/// The cycle grid and sample rate of a line.
#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq)]
pub struct LineGrid {
    /// Number of program-clock cycles between placements on this line.
    pub grid_cycles: u64,
    /// Samples per program-clock cycle as a numerator and denominator.
    pub sample_rate: [u64; 2],
}

/// The default and explicitly available tones of a line.
#[derive(Clone, Debug, PartialEq)]
pub struct LineTones {
    /// Levels of the default transition, lower level first.
    pub default_transition: [i64; 2],
    /// Resolved frequency in Hz for each transition.
    pub frequencies_hz: BTreeMap<[i64; 2], f64>,
}

/// Default scheduling scalars from a compile target.
#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq)]
pub struct ScheduleSettings {
    /// Number of concurrent drive lanes available for scheduling.
    pub drive_lanes: i64,
    /// Number of concurrent readout lanes available for scheduling.
    pub readout_lanes: i64,
    /// Readout latency in program clock cycles.
    pub readout_latency_cycles: i64,
    /// Cost to switch lines, in program clock cycles.
    pub line_switch_penalty_cycles: i64,
}

#[derive(Deserialize)]
struct Frequency {
    qudit: i64,
    frequency_hz: f64,
}

#[derive(Deserialize)]
struct Tone {
    transition: [i64; 2],
    frequency_hz: Option<f64>,
}

#[derive(Deserialize)]
struct ToneRow {
    qudit: i64,
    is_readout: bool,
    default_transition: [i64; 2],
    tones: Vec<Tone>,
}

#[derive(Deserialize)]
struct DerivedTone {
    qudit: i64,
    is_readout: bool,
    transition: [i64; 2],
    frequency_hz: f64,
}

#[derive(Deserialize)]
struct DerivedNumeric {
    qudit_frequencies_hz: Vec<Frequency>,
    readout_frequencies_hz: Vec<Frequency>,
    line_tones: Vec<DerivedTone>,
}

#[derive(Deserialize)]
struct GridRow {
    qudit: i64,
    role: LineRole,
    #[serde(flatten)]
    grid: LineGrid,
}

#[derive(Deserialize)]
struct GateCalibrationRow {
    qudit: i64,
    gate: Gate,
    transition: [i64; 2],
    pulse: GateCalibration,
}

#[derive(Deserialize)]
struct NamedDriveData {
    transition: Option<[i64; 2]>,
    amplitude_scale_rad_per_ns: Option<f64>,
}

#[derive(Clone, Copy)]
pub(crate) struct NamedDriveLine {
    pub(crate) number: i64,
    pub(crate) frequency_hz: Option<f64>,
    pub(crate) amplitude_scale_rad_per_ns: Option<f64>,
    pub(crate) transition: Option<[i64; 2]>,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct LinearDrive {
    pub(crate) scale: f64,
    pub(crate) anharmonicity_rad_per_ns: Option<f64>,
    pub(crate) ladder: bool,
}

#[derive(Deserialize)]
struct WireControlSystem {
    #[serde(flatten)]
    schedule: ScheduleSettings,
    #[serde(default)]
    native: ControlAttributes,
}

#[derive(Deserialize)]
struct WireTarget {
    carrier_count: usize,
    carrier_ids: Vec<i64>,
    clock_ghz: f64,
    clock_ratio: [Number; 2],
    layout: Vec<i64>,
    own_carrier: bool,
    qudit_frequencies_hz: Vec<Option<f64>>,
    readout_frequencies_hz: Vec<Option<f64>>,
    #[serde(default)]
    readout_depletion_ns: Vec<f64>,
    line_tones: Vec<ToneRow>,
    line_grids: Vec<GridRow>,
    control_system: WireControlSystem,
    calibration_definitions: BTreeMap<String, String>,
    #[serde(default)]
    gate_calibrations: Vec<GateCalibrationRow>,
    derived_numeric: DerivedNumeric,
}

/// Compilation data exported by a quantum system.
///
/// A target retains its versioned data and resolves derived frequencies for
/// the native compiler. Frequency slices are indexed by physical carrier ID.
#[derive(Clone, Debug)]
pub struct Target {
    data: Arc<TargetData>,
    calibration_definitions: Arc<BTreeMap<String, String>>,
    bare_unit_reference_hz: Option<f64>,
    pub(crate) acquisition_timing: crate::controller::acquisition::AcquisitionTiming,
    pub(crate) shot_hardware: Option<Arc<crate::compiler::ShotHardware>>,
    system_readout_crosstalk: Option<Arc<SystemReadoutCrosstalk>>,
    // The physical drive model is supplied by the system, outside the target document.
    linear_drives: Option<Arc<BTreeMap<i64, LinearDrive>>>,
    rabi_responses: crate::system::RabiResponses,
}

#[derive(Clone, Debug)]
struct TargetData {
    document: Value,
    carrier_count: usize,
    carrier_ids: Vec<i64>,
    clock_ghz: f64,
    clock_ratio: [Number; 2],
    layout: Vec<i64>,
    own_carrier: bool,
    qudit_frequencies_hz: Vec<f64>,
    readout_frequencies_hz: Vec<f64>,
    readout_depletion_ns: Vec<f64>,
    tones: BTreeMap<(i64, bool), LineTones>,
    grids: BTreeMap<(i64, LineRole), LineGrid>,
    schedule: ScheduleSettings,
    native_control: ControlAttributes,
    first_transition_gates: Vec<[Option<GateCalibration>; GATE_COUNT]>,
    gate_calibrations: BTreeMap<(i64, Gate, [i64; 2]), GateCalibration>,
}

impl Target {
    pub(crate) fn cpu_only_model(&self) -> Option<&'static str> {
        (self.data.document["simulation_model"].as_str() == Some("neutral_atom"))
            .then_some("NeutralAtomModel")
    }

    pub(crate) fn export_control_system(&self) -> &Value {
        &self.data.document["control_system"]
    }

    pub(crate) fn export_coupling_lines(&self) -> &[Value] {
        self.data.document["coupling_lines"]
            .as_array()
            .expect("validated target coupling lines")
    }

    pub(crate) fn processor_dispatch_key(&self, link: u32, function: &str) -> Option<u32> {
        let row = self.export_control_system()["links"]
            .as_array()?
            .iter()
            .find(|row| row["id"].as_u64() == Some(u64::from(link)))?;
        u32::try_from(row["dispatch_keys"][function]["key"].as_u64()?).ok()
    }

    pub(crate) fn line_availability(&self, carriers: &[i64]) -> Vec<(bool, bool)> {
        let owners = self.export_control_system()["line_owners"]
            .as_array()
            .expect("validated line owners");
        if owners.is_empty() {
            return Vec::new();
        }
        carriers
            .iter()
            .map(|&carrier| {
                let has_line = |role| {
                    owners.iter().any(|row| {
                        row["qudit"].as_i64() == Some(carrier) && row["role"].as_str() == Some(role)
                    })
                };
                (has_line("drive"), has_line("readout"))
            })
            .collect()
    }

    fn single_controller_drive_lines(&self) -> Option<&[Value]> {
        let [controller] = self.export_control_system()["controllers"]
            .as_array()?
            .as_slice()
        else {
            return None;
        };
        controller["limits"]["drive_lines"]
            .as_array()
            .map(Vec::as_slice)
    }

    fn drive_lines_on(&self, qudit: i64) -> impl Iterator<Item = &Value> {
        self.single_controller_drive_lines()
            .into_iter()
            .flatten()
            .filter(move |line| line_carriers(line).any(|carrier| carrier == qudit))
    }

    pub(crate) fn set_linear_drives(&mut self, drives: BTreeMap<i64, LinearDrive>) {
        self.linear_drives = (!drives.is_empty()).then(|| Arc::new(drives));
    }

    pub(crate) fn linear_drive(&self, carrier: i64) -> Option<LinearDrive> {
        self.linear_drives.as_ref()?.get(&carrier).copied()
    }

    pub(crate) fn rabi_response(&self, carrier: i64) -> Option<&crate::system::RabiResponse> {
        self.rabi_responses.get(carrier)
    }

    pub(crate) fn default_linear_drive(&self, carrier: i64) -> Option<LinearDrive> {
        let drive = self.linear_drive(carrier)?;
        let tones = self.line_tones(carrier, LineRole::Drive)?;
        let broadcast = self
            .drive_controller(carrier)
            .and_then(|controller| controller["limits"]["drive_lines"].as_array())
            .and_then(|lines| {
                lines
                    .iter()
                    .find(|line| line_carriers(line).any(|qudit| qudit == carrier))
            })
            .is_some_and(|line| line["broadcast"] == true);
        (tones.default_transition == [0, 1] && !broadcast).then_some(drive)
    }

    fn drive_controller(&self, carrier: i64) -> Option<&Value> {
        let control = self.export_control_system();
        let controllers = control["controllers"].as_array()?;
        if let [controller] = controllers.as_slice() {
            return Some(controller);
        }
        let owner = control["line_owners"]
            .as_array()?
            .iter()
            .find(|row| row["role"] == "drive" && row["qudit"].as_i64() == Some(carrier))?;
        controllers.get(usize::try_from(owner["controller"].as_u64()?).ok()?)
    }

    pub(crate) fn drive_amplitude_limit(&self, carrier: i64) -> Option<f64> {
        self.drive_controller(carrier)?["limits"]["max_amplitude"].as_f64()
    }

    fn resolve_named_drive_line(
        &self,
        qudit: i64,
        number: usize,
        line: &Value,
    ) -> Option<NamedDriveLine> {
        line["name"].as_str()?;
        if line["qudit"].as_i64() != Some(qudit) || !line["calibrations"].is_null() {
            return None;
        }
        let data = NamedDriveData::deserialize(line).ok()?;
        let number = i64::try_from(number).ok()?;
        let mut frequency_hz = None;
        if let Some([lower, upper]) = data.transition {
            if !(0..=0x3fff).contains(&lower) || !(lower + 1..=0xffff).contains(&upper) {
                return None;
            }
            let tones = self.line_tones(qudit, LineRole::Drive)?;
            let transition = [lower, upper];
            if transition != tones.default_transition {
                // Placement zero shares the default acquisition and its carrier.
                if number == 0 {
                    return None;
                }
                frequency_hz = Some(*tones.frequencies_hz.get(&transition)?);
            }
        }
        if data
            .amplitude_scale_rad_per_ns
            .is_some_and(|scale| !scale.is_finite() || scale <= 0.0)
        {
            return None;
        }
        Some(NamedDriveLine {
            number,
            frequency_hz,
            amplitude_scale_rad_per_ns: data.amplitude_scale_rad_per_ns,
            transition: data.transition,
        })
    }

    pub(crate) fn named_drive_line(&self, qudit: i64, name: &str) -> Option<NamedDriveLine> {
        let (number, line) = self
            .drive_lines_on(qudit)
            .enumerate()
            .find(|(_, line)| line["name"].as_str() == Some(name))?;
        self.resolve_named_drive_line(qudit, number, line)
    }

    pub(crate) fn named_drive_specification(
        &self,
        qudit: i64,
        number: usize,
    ) -> Option<NamedDriveLine> {
        let line = self.drive_lines_on(qudit).nth(number)?;
        self.resolve_named_drive_line(qudit, number, line)
    }

    pub(crate) fn named_drive_frequency(&self, qudit: i64, number: usize) -> Option<f64> {
        self.named_drive_specification(qudit, number)?.frequency_hz
    }

    pub(crate) fn broadcast_drive_calibration(
        &self,
        anchor: i64,
        number: usize,
    ) -> Option<Option<f64>> {
        let line = self.drive_lines_on(anchor).nth(number)?;
        if line["broadcast"] != true {
            return None;
        }
        let data = NamedDriveData::deserialize(line).ok()?;
        // The shared line is placed with its default transition.
        if data
            .transition
            .is_some_and(|transition| transition != [0, 1])
            || data
                .amplitude_scale_rad_per_ns
                .is_some_and(|scale| !scale.is_finite() || scale <= 0.0)
        {
            return None;
        }
        Some(data.amplitude_scale_rad_per_ns)
    }

    pub(crate) fn broadcast_drive_line(&self, members: &[i64]) -> Option<(i64, f64)> {
        let [first, rest @ ..] = members else {
            return None;
        };
        let mut lines = self.drive_lines_on(*first).enumerate().filter(|(_, line)| {
            line["broadcast"] == true
                && line["qudits"].as_array().is_some_and(|qudits| {
                    qudits
                        .iter()
                        .map(Value::as_i64)
                        .eq(members.iter().copied().map(Some))
                })
        });
        let (number, line) = lines.next()?;
        let number = i64::try_from(number).ok()?;
        if lines.next().is_some() {
            return None;
        }
        if self.data.own_carrier {
            return line["frequency_hz"].is_null().then_some((number, 0.0));
        }
        if let Some(frequency) = line["frequency_hz"].as_f64() {
            return Some((number, frequency));
        }
        let frequency_at = |carrier: i64| {
            self.data
                .qudit_frequencies_hz
                .get(usize::try_from(carrier).ok()?)
                .copied()
        };
        let frequency = frequency_at(*first)?;
        rest.iter()
            .all(|&carrier| frequency_at(carrier) == Some(frequency))
            .then_some((number, frequency))
    }

    pub(crate) fn single_controller_detectors(&self) -> Option<BTreeMap<i64, i64>> {
        let [controller] = self.export_control_system()["controllers"]
            .as_array()?
            .as_slice()
        else {
            return None;
        };
        let assignments = controller["limits"]["detectors"].as_object()?;
        let detectors: BTreeMap<_, _> = assignments
            .iter()
            .filter_map(|(qudit, detector)| Some((qudit.parse().ok()?, detector.as_i64()?)))
            .collect();
        (!detectors.is_empty()).then_some(detectors)
    }

    /// Read a target from a JSON file.
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self, TargetError> {
        let bytes = fs::read(path).map_err(TargetError::Io)?;
        Self::from_json(bytes)
    }

    /// Read target JSON and validate the tables passed to the native compiler.
    pub fn from_json(json: impl AsRef<[u8]>) -> Result<Self, TargetError> {
        let mut document: Value =
            serde_json::from_slice(json.as_ref()).map_err(TargetError::Json)?;
        let format = document
            .get("format")
            .and_then(Value::as_str)
            .ok_or_else(|| invalid("format must be a string"))?;
        if format != FORMAT {
            return Err(TargetError::UnsupportedFormat(format.to_owned()));
        }
        let wire = WireTarget::deserialize(&document).map_err(TargetError::Json)?;
        validate_document(&document)?;
        check_clock(wire.clock_ghz, &wire.clock_ratio)?;

        let ids = &wire.carrier_ids;
        if ids.first().is_some_and(|id| *id < 0) || ids.windows(2).any(|pair| pair[0] >= pair[1]) {
            return Err(invalid(
                "carrier_ids must be increasing nonnegative indices",
            ));
        }
        let carrier_count = ids
            .iter()
            .zip(0..)
            .take_while(|(id, index)| **id == *index)
            .count();
        if wire.carrier_count != carrier_count {
            return Err(invalid(
                "carrier_count does not match the contiguous prefix of carrier_ids",
            ));
        }
        if wire.layout.iter().any(|id| ids.binary_search(id).is_err())
            || wire.layout.iter().collect::<BTreeSet<_>>().len() != wire.layout.len()
        {
            return Err(invalid("layout must contain distinct physical carrier IDs"));
        }

        let derived = wire.derived_numeric;
        let qudit_frequencies_hz = resolve_frequencies(
            "qudit_frequencies_hz",
            ids,
            wire.qudit_frequencies_hz,
            derived.qudit_frequencies_hz,
        )?;
        let readout_frequencies_hz = resolve_frequencies(
            "readout_frequencies_hz",
            ids,
            wire.readout_frequencies_hz,
            derived.readout_frequencies_hz,
        )?;
        let tones = resolve_tones(ids, wire.line_tones, derived.line_tones)?;
        let grids = resolve_grids(ids, wire.line_grids)?;
        if !wire.readout_depletion_ns.is_empty()
            && (wire.readout_depletion_ns.len() != readout_frequencies_hz.len()
                || wire
                    .readout_depletion_ns
                    .iter()
                    .any(|value| !value.is_finite() || *value < 0.0))
        {
            return Err(invalid(
                "readout depletion times must cover the frequency table and be finite and nonnegative",
            ));
        }
        let first_transition_carriers = wire
            .gate_calibrations
            .iter()
            .filter(|row| row.transition == [0, 1])
            .map(|row| row.qudit as usize)
            .filter(|&carrier| carrier < carrier_count)
            .max()
            .map_or(0, |last| last + 1);
        let mut first_transition_gates = vec![[None; GATE_COUNT]; first_transition_carriers];
        let mut gate_calibrations = BTreeMap::new();
        for row in wire.gate_calibrations {
            let [lower, upper] = row.transition;
            if ids.binary_search(&row.qudit).is_err()
                || lower < 0
                || upper <= lower
                || !row.pulse.valid_for(row.gate)
            {
                return Err(invalid(format!(
                    "invalid or duplicate {:?} calibration for carrier {}",
                    row.gate, row.qudit
                )));
            }
            let previous = if row.transition == [0, 1]
                && let Some(gates) = first_transition_gates.get_mut(row.qudit as usize)
                && let Some(gate) = gates.get_mut(row.gate as usize)
            {
                gate.replace(row.pulse)
            } else {
                gate_calibrations.insert((row.qudit, row.gate, row.transition), row.pulse)
            };
            if previous.is_some() {
                return Err(invalid(format!(
                    "invalid or duplicate {:?} calibration for carrier {}",
                    row.gate, row.qudit
                )));
            }
        }
        let WireControlSystem { schedule, native } = wire.control_system;
        if schedule.drive_lanes <= 0
            || schedule.readout_lanes <= 0
            || schedule.readout_latency_cycles < 0
            || schedule.line_switch_penalty_cycles < 0
        {
            return Err(invalid(
                "control_system contains invalid scheduling scalars",
            ));
        }

        // Keep the key for canonical serialization and share the rest of the
        // target when a caller replaces its definitions.
        document["calibration_definitions"] = Value::Null;
        Ok(Self {
            calibration_definitions: Arc::new(wire.calibration_definitions),
            bare_unit_reference_hz: None,
            acquisition_timing: Default::default(),
            shot_hardware: crate::compiler::ShotHardware::from_target(
                &document["control_system"],
                &wire.readout_depletion_ns,
            )
            .map(Arc::new),
            system_readout_crosstalk: None,
            linear_drives: None,
            rabi_responses: Default::default(),
            data: Arc::new(TargetData {
                document,
                carrier_count,
                carrier_ids: wire.carrier_ids,
                clock_ghz: wire.clock_ghz,
                clock_ratio: wire.clock_ratio,
                layout: wire.layout,
                own_carrier: wire.own_carrier,
                qudit_frequencies_hz,
                readout_frequencies_hz,
                readout_depletion_ns: wire.readout_depletion_ns,
                tones,
                grids,
                schedule,
                native_control: native,
                first_transition_gates,
                gate_calibrations,
            }),
        })
    }

    /// Return the canonical `cudaq-pulse.target/1` JSON without a trailing newline.
    pub fn canonical_json(&self) -> String {
        let mut result = String::new();
        let fields = self.data.document.as_object().expect("validated target");
        write_json_object(fields, &mut result, |key, value, out| {
            if key == "calibration_definitions" {
                out.push('{');
                for (index, (name, source)) in self.calibration_definitions.iter().enumerate() {
                    if index != 0 {
                        out.push(',');
                    }
                    write_string(name, out);
                    out.push(':');
                    write_string(source, out);
                }
                out.push('}');
            } else {
                write_json(value, out);
            }
        });
        result
    }

    pub(crate) fn same_recording_document(&self, other: &Self) -> bool {
        (Arc::ptr_eq(&self.data, &other.data) || self.data.document == other.data.document)
            && (Arc::ptr_eq(
                &self.calibration_definitions,
                &other.calibration_definitions,
            ) || self.calibration_definitions == other.calibration_definitions)
            && self.rabi_responses.same_as(&other.rabi_responses)
    }

    /// The program clock in GHz.
    pub fn clock_ghz(&self) -> f64 {
        self.data.clock_ghz
    }

    /// The exact program clock numerator and denominator as decimal integers.
    pub fn clock_ratio(&self) -> [&str; 2] {
        [
            self.data.clock_ratio[0].as_str(),
            self.data.clock_ratio[1].as_str(),
        ]
    }

    /// Length of the contiguous prefix of physical carrier IDs starting at zero.
    pub fn carrier_count(&self) -> usize {
        self.data.carrier_count
    }

    /// The sorted physical carrier IDs, including those past a gap.
    pub fn carrier_ids(&self) -> &[i64] {
        &self.data.carrier_ids
    }

    /// Physical carrier IDs in logical register order.
    pub fn layout(&self) -> &[i64] {
        &self.data.layout
    }

    /// Whether any qudit uses its own carrier.
    pub fn has_own_carrier(&self) -> bool {
        self.data.own_carrier
    }

    /// Dense resolved 0–1 transition frequencies in Hz.
    pub fn qudit_frequencies_hz(&self) -> &[f64] {
        &self.data.qudit_frequencies_hz
    }

    pub(crate) fn set_unit_warning_carriers(&mut self, carriers: impl Iterator<Item = f64>) {
        self.bare_unit_reference_hz = Some(self.lowest_carrier_or_clock(carriers));
    }

    pub(crate) fn system_readout_crosstalk(&self) -> Option<Arc<SystemReadoutCrosstalk>> {
        self.system_readout_crosstalk.clone()
    }

    pub(crate) fn set_system_readout_crosstalk(
        &mut self,
        data: Option<Arc<SystemReadoutCrosstalk>>,
    ) {
        self.system_readout_crosstalk = data;
    }

    pub(crate) fn set_shot_system(&mut self, system: &crate::system::QuantumSystem) {
        let hardware = self.shot_hardware.get_or_insert_with(Default::default);
        Arc::make_mut(hardware).set_system(system);
        self.rabi_responses = system.rabi_responses().clone();
    }

    pub(crate) fn unit_warning_carrier_hz(&self) -> f64 {
        self.bare_unit_reference_hz.unwrap_or_else(|| {
            self.lowest_carrier_or_clock(self.qudit_frequencies_hz().iter().copied())
        })
    }

    fn lowest_carrier_or_clock(&self, carriers: impl Iterator<Item = f64>) -> f64 {
        carriers
            .filter(|frequency| *frequency > 0.0)
            .reduce(f64::min)
            .unwrap_or(self.clock_ghz() * 1e9)
    }

    /// Dense resolved readout frequencies in Hz.
    pub fn readout_frequencies_hz(&self) -> &[f64] {
        &self.data.readout_frequencies_hz
    }

    /// Readout depletion in ns, indexed by carrier. An empty table means zero.
    pub fn readout_depletion_ns(&self) -> &[f64] {
        &self.data.readout_depletion_ns
    }

    /// Frequencies of the transitions available on a drive or readout line.
    pub fn line_tones(&self, qudit: i64, role: LineRole) -> Option<&LineTones> {
        self.data.tones.get(&(qudit, role == LineRole::Readout))
    }

    /// Cycle grid and sample rate for a drive or readout line.
    pub fn line_grid(&self, qudit: i64, role: LineRole) -> Option<LineGrid> {
        self.data.grids.get(&(qudit, role)).copied()
    }

    /// Scheduling defaults read from the control system.
    pub fn schedule_settings(&self) -> ScheduleSettings {
        self.data.schedule
    }

    pub(crate) fn native_control(&self) -> &ControlAttributes {
        &self.data.native_control
    }

    /// Pulse MLIR text of each named calibration definition.
    pub fn calibration_definitions(&self) -> &BTreeMap<String, String> {
        &self.calibration_definitions
    }

    pub(crate) fn replace_layout(&mut self, layout: &[i64]) {
        let data = Arc::make_mut(&mut self.data);
        data.document["layout"] = serde_json::json!(layout);
        data.layout = layout.to_vec();
    }

    pub(crate) fn replace_calibration_definitions(
        &mut self,
        definitions: BTreeMap<String, String>,
    ) {
        self.calibration_definitions = Arc::new(definitions);
    }

    /// Get the resolved gate pulse for a physical carrier and transition.
    #[inline]
    pub fn gate_calibration(
        &self,
        qudit: i64,
        gate: Gate,
        transition: [i64; 2],
    ) -> Option<GateCalibration> {
        if transition == [0, 1]
            && let Some(gates) = self.data.first_transition_gates.get(qudit as usize)
            && let Some(Some(pulse)) = gates.get(gate as usize)
        {
            return Some(*pulse);
        }
        if let Some(pulse) = self.data.gate_calibrations.get(&(qudit, gate, transition)) {
            return Some(*pulse);
        }
        let [lower, upper] = transition;
        if self.data.carrier_ids.binary_search(&qudit).is_err() || lower < 0 || upper <= lower {
            return None;
        }
        let phase_rad = match gate {
            Gate::Z => std::f64::consts::PI,
            Gate::S => std::f64::consts::FRAC_PI_2,
            Gate::T => std::f64::consts::FRAC_PI_4,
            _ => return None,
        };
        Some(GateCalibration::VirtualZ { phase_rad })
    }
}

pub(crate) fn line_carriers(line: &Value) -> impl Iterator<Item = i64> {
    line.as_i64()
        .or_else(|| line["qudit"].as_i64())
        .into_iter()
        .chain(
            line["qudits"]
                .as_array()
                .into_iter()
                .flatten()
                .filter_map(Value::as_i64),
        )
}

fn check_clock(clock: f64, ratio: &[Number; 2]) -> Result<(), TargetError> {
    if !clock.is_finite() || clock <= 0.0 {
        return Err(invalid("clock_ghz must be finite and positive"));
    }
    let bits = clock.to_bits();
    let exponent = ((bits >> 52) & 0x7ff) as i32;
    let mantissa = (bits & ((1 << 52) - 1)) | if exponent == 0 { 0 } else { 1 << 52 };
    let zeros = mantissa.trailing_zeros();
    let power = exponent.max(1) - 1075 + zeros as i32;
    let numerator = integer_with_shift(mantissa >> zeros, power.max(0) as u32);
    let denominator = integer_with_shift(1, (-power).max(0) as u32);
    if ratio[0].as_str() != numerator || ratio[1].as_str() != denominator {
        return Err(invalid(
            "clock_ratio does not equal the exact clock_ghz ratio",
        ));
    }
    Ok(())
}

fn integer_with_shift(integer: u64, shift: u32) -> String {
    if let Some(result) = (1_u128)
        .checked_shl(shift)
        .and_then(|power| power.checked_mul(integer.into()))
    {
        return result.to_string();
    }

    // A Python float ratio can exceed u128. Double the little-endian
    // decimal digits when its exponent cannot fit in a native integer.
    let mut digits = integer
        .to_string()
        .bytes()
        .rev()
        .map(|b| b - b'0')
        .collect::<Vec<_>>();
    for _ in 0..shift {
        let mut carry = 0;
        for digit in &mut digits {
            let value = 2 * *digit + carry;
            *digit = value % 10;
            carry = value / 10;
        }
        if carry != 0 {
            digits.push(carry);
        }
    }
    digits
        .into_iter()
        .rev()
        .map(|digit| char::from(b'0' + digit))
        .collect()
}

fn resolve_frequencies(
    name: &str,
    ids: &[i64],
    mut frequencies: Vec<Option<f64>>,
    derived: Vec<Frequency>,
) -> Result<Vec<f64>, TargetError> {
    let size = ids.last().map_or(0, |id| *id as usize + 1);
    if frequencies.len() != size {
        return Err(invalid(format!(
            "{name} must extend to the last carrier ID"
        )));
    }
    for row in derived {
        if ids.binary_search(&row.qudit).is_err() || frequencies[row.qudit as usize].is_some() {
            return Err(invalid(format!(
                "unexpected derived {name} value for carrier {}",
                row.qudit
            )));
        }
        frequencies[row.qudit as usize] = Some(row.frequency_hz);
    }
    frequencies
        .into_iter()
        .zip(0..)
        .map(|(frequency, id)| match frequency {
            Some(value)
                if value.is_finite() && (value == 0.0 || ids.binary_search(&id).is_ok()) =>
            {
                Ok(value)
            }
            _ => Err(invalid(format!(
                "invalid or unresolved {name} value for carrier {id}"
            ))),
        })
        .collect()
}

fn valid_transition([low, high]: [i64; 2]) -> bool {
    0 <= low && low < high
}

fn resolve_tones(
    ids: &[i64],
    rows: Vec<ToneRow>,
    derived: Vec<DerivedTone>,
) -> Result<BTreeMap<(i64, bool), LineTones>, TargetError> {
    let mut replacements = BTreeMap::new();
    for tone in derived {
        let key = (tone.qudit, tone.is_readout, tone.transition);
        if replacements.insert(key, tone.frequency_hz).is_some() {
            return Err(invalid(format!("duplicate derived line tone {key:?}")));
        }
    }

    let mut result = BTreeMap::new();
    for row in rows {
        if ids.binary_search(&row.qudit).is_err() || !valid_transition(row.default_transition) {
            return Err(invalid(format!(
                "invalid line tone row for carrier {}",
                row.qudit
            )));
        }
        let mut frequencies_hz = BTreeMap::new();
        for tone in row.tones {
            let key = (row.qudit, row.is_readout, tone.transition);
            let replacement = replacements.remove(&key);
            let frequency = match (tone.frequency_hz, replacement) {
                (Some(frequency), None) | (None, Some(frequency)) => frequency,
                _ => {
                    return Err(invalid(format!(
                        "missing or duplicate frequency for line tone {key:?}"
                    )));
                }
            };
            if !valid_transition(tone.transition)
                || !frequency.is_finite()
                || frequencies_hz.insert(tone.transition, frequency).is_some()
            {
                return Err(invalid(format!("invalid or duplicate line tone {key:?}")));
            }
        }
        let key = (row.qudit, row.is_readout);
        let tones = LineTones {
            default_transition: row.default_transition,
            frequencies_hz,
        };
        if result.insert(key, tones).is_some() {
            return Err(invalid(format!("duplicate line tone row {key:?}")));
        }
    }
    if !replacements.is_empty() || result.len() != 2 * ids.len() {
        return Err(invalid(
            "incomplete line tone table or unused derived tones",
        ));
    }
    Ok(result)
}

fn resolve_grids(
    ids: &[i64],
    rows: Vec<GridRow>,
) -> Result<BTreeMap<(i64, LineRole), LineGrid>, TargetError> {
    let mut result = BTreeMap::new();
    for row in rows {
        if ids.binary_search(&row.qudit).is_err()
            || row.grid.grid_cycles == 0
            || row.grid.sample_rate.contains(&0)
            || result.insert((row.qudit, row.role), row.grid).is_some()
        {
            return Err(invalid(format!(
                "invalid or duplicate line grid for carrier {}",
                row.qudit
            )));
        }
    }
    if result.len() != 2 * ids.len() {
        return Err(invalid("incomplete line grid table"));
    }
    Ok(result)
}

fn float_lexeme(number: &Number) -> bool {
    number.as_str().contains(['.', 'e', 'E'])
}

fn validate_document(document: &Value) -> Result<(), TargetError> {
    for key in ["coupling_lines", "move_lines", "sites"] {
        if !document.get(key).is_some_and(Value::is_array) {
            return Err(invalid(format!("{key} must be an array")));
        }
    }
    for key in ["controllers", "links", "line_owners"] {
        if !document["control_system"]
            .get(key)
            .is_some_and(Value::is_array)
        {
            return Err(invalid(format!("control_system.{key} must be an array")));
        }
    }
    if !document.get("zones").is_some_and(Value::is_object) {
        return Err(invalid("zones must be an object"));
    }
    for key in ["written_by", "system_format"] {
        if !document.get(key).is_some_and(Value::is_string) {
            return Err(invalid(format!("{key} must be a string")));
        }
    }
    validate_numbers(document)
}

fn validate_numbers(value: &Value) -> Result<(), TargetError> {
    match value {
        Value::Array(items) => items.iter().try_for_each(validate_numbers),
        Value::Object(fields) => fields.values().try_for_each(validate_numbers),
        Value::Number(n) if float_lexeme(n) && !n.as_f64().is_some_and(f64::is_finite) => {
            Err(invalid("non-finite floating-point value"))
        }
        _ => Ok(()),
    }
}

pub(crate) fn write_json(value: &Value, out: &mut String) {
    match value {
        Value::Null => out.push_str("null"),
        Value::Bool(value) => out.push_str(if *value { "true" } else { "false" }),
        Value::Number(number) if float_lexeme(number) => {
            write_python_float(number.as_f64().expect("target floats are validated"), out);
        }
        Value::Number(number) => out.push_str(if number.as_str() == "-0" {
            "0"
        } else {
            number.as_str()
        }),
        Value::String(value) => write_string(value, out),
        Value::Array(values) => {
            out.push('[');
            for (index, value) in values.iter().enumerate() {
                if index != 0 {
                    out.push(',');
                }
                write_json(value, out);
            }
            out.push(']');
        }
        Value::Object(fields) => {
            write_json_object(fields, out, |_, value, out| write_json(value, out));
        }
    }
}

fn write_json_object(
    fields: &serde_json::Map<String, Value>,
    out: &mut String,
    write_field: impl Fn(&str, &Value, &mut String),
) {
    out.push('{');
    // Sort explicitly to keep the representation stable even when
    // serde_json's preserve_order feature is enabled by a caller.
    let mut fields = fields.iter().collect::<Vec<_>>();
    fields.sort_unstable_by_key(|(key, _)| *key);
    for (index, (key, value)) in fields.into_iter().enumerate() {
        if index != 0 {
            out.push(',');
        }
        write_string(key, out);
        out.push(':');
        write_field(key, value, out);
    }
    out.push('}');
}

fn write_string(value: &str, out: &mut String) {
    out.push('"');
    for unit in value.encode_utf16() {
        match unit {
            0x22 => out.push_str("\\\""),
            0x5c => out.push_str("\\\\"),
            0x08 => out.push_str("\\b"),
            0x09 => out.push_str("\\t"),
            0x0a => out.push_str("\\n"),
            0x0c => out.push_str("\\f"),
            0x0d => out.push_str("\\r"),
            0x20..=0x7e => out.push(char::from(unit as u8)),
            _ => write!(out, "\\u{unit:04x}").expect("writing to a String"),
        }
    }
    out.push('"');
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn calibration_lookup_preserves_resolved_rows_and_rejects_duplicates() {
        let source = include_str!("../../../tests/parity/targets/transmon_surface17.json");
        let target = Target::from_json(source).unwrap();
        let mut document: Value = serde_json::from_str(source).unwrap();
        let rows = document["gate_calibrations"].as_array_mut().unwrap();
        for value in rows.iter() {
            let row = GateCalibrationRow::deserialize(value).unwrap();
            assert_eq!(
                target.gate_calibration(row.qudit, row.gate, row.transition),
                Some(row.pulse)
            );
        }
        assert_eq!(target.gate_calibration(-1, Gate::X, [0, 1]), None);
        rows.push(rows[0].clone());
        assert!(Target::from_json(serde_json::to_vec(&document).unwrap()).is_err());
    }
}
