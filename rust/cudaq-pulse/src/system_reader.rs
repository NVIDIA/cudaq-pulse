// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::{
    BACKEND_FORMAT, CALIBRATION_FORMAT, Calibration, CatBuffer, CatModel, CompileData, Coupling,
    DispersiveReadout, Drive, FluorescenceReadout, Frequency, MeasurementCalibration, ModelKind,
    NeutralAtomModel, PhysicalQudit, Problem, ProblemKind, QuantumSystem, ReadoutChi,
    ReadoutCrosstalk, RegisteredMeasurement, ResidualZZ, SYSTEM_FORMAT, SiteGeometry,
    SourceCalibration, SystemError, SystemModel, derive_spectrum, frequency_value,
};
use crate::{
    controller::acquisition::{return_delay_file_value, return_delays_ns},
    target::line_carriers,
};
use cudaq_pulse_sys as sys;
use serde_json::{Map, Value, json};
use std::{
    collections::{BTreeMap, BTreeSet},
    sync::Arc,
};

pub(super) const BUILD_IN_PYTHON: &str =
    "build this system in Python and export its target: `python -m cudaq_pulse._target …`";

const TOP: &[&str] = &[
    "format",
    "written_by",
    "name",
    "qudits",
    "couplings",
    "residual_zz",
    "model",
    "attribution",
    "layout",
    "calibration",
    "measurement_run",
    "control_system",
    "clock_ghz",
    "frames",
    "readout_crosstalk",
    "sites",
    "zones",
    "calibrations",
    "tunings",
    "controls",
    "interactions",
    "calibrated",
];
const REFUSED: &[&str] = &["tunings", "controls", "interactions", "calibrated"];
const QUDIT: &[&str] = &[
    "index",
    "frequency_hz",
    "anharmonicity_hz",
    "t1_us",
    "t2_star_us",
    "label",
    "drive",
    "readout",
    "t2_echo_us",
    "thermal_population",
    "calibrations",
    "metadata",
    "site",
];
const QUDIT_REQUIRED: &[(&str, &str)] = &[
    ("index", "give the qudit's index as an int, 0 or more"),
    (
        "frequency_hz",
        "give the 0-1 frequency in Hz, or null for the qudit's own carrier",
    ),
    (
        "t1_us",
        "give T1 in microseconds, 0 or more (0 is no decay)",
    ),
    (
        "t2_star_us",
        "give T2* in microseconds, 0 or more (0 is no decay)",
    ),
];
const READOUT: &[&str] = &[
    "kind",
    "frequency_hz",
    "dispersive_shift_hz",
    "linewidth_hz",
    "efficiency",
    "confusion",
    "depletion_ns",
    "phase_rad",
    "delay_ns",
    "loss_db",
    "amplifiers",
    "photons_at_unit_amplitude",
];
const READOUT_CROSSTALK: &[&str] = &["resonator_of", "qudit", "chi_hz"];
const DRIVE_GATES: &[&str] = &["x", "x90", "y", "y90"];
const PHASE_GATES: &[&str] = &["z", "s", "t"];

struct Connection<'a> {
    path: String,
    qudits: [i64; 2],
    strength: Option<f64>,
    fields: &'a Map<String, Value>,
}

#[derive(Default)]
struct Reader {
    problems: Vec<Problem>,
    rejected_qudits: BTreeSet<i64>,
}

impl Reader {
    fn invalid(&mut self, path: &str, message: &str) {
        self.record(path, ProblemKind::Invalid, message, None);
    }

    fn unsupported(&mut self, path: &str, message: &str) {
        self.record(
            path,
            ProblemKind::Unsupported,
            message,
            Some(BUILD_IN_PYTHON),
        );
    }

    fn legacy(&mut self, path: &str) {
        self.record(
            path,
            ProblemKind::Unsupported,
            "legacy system-file entry",
            Some("re-save this system with Python"),
        );
    }

    fn record(&mut self, path: &str, kind: ProblemKind, message: &str, fix: Option<&str>) {
        self.problems.push(Problem {
            path: path.into(),
            kind,
            message: message.into(),
            fix: fix.map(str::to_owned),
        });
    }

    fn keys(&mut self, object: &Map<String, Value>, path: &str, known: &[&str]) -> bool {
        let mut valid = true;
        for key in object.keys() {
            if !known.contains(&key.as_str()) {
                let path = if path.is_empty() {
                    key.clone()
                } else {
                    format!("{path}.{key}")
                };
                let fix = closest(key, known).map_or_else(
                    || format!("the keys are {}", known.join(", ")),
                    |hint| format!("did you mean '{hint}'?"),
                );
                self.record(
                    &path,
                    ProblemKind::Invalid,
                    "is not a known key",
                    Some(&fix),
                );
                valid = false;
            }
        }
        valid
    }

    fn required(
        &mut self,
        object: &Map<String, Value>,
        path: &str,
        fields: &[(&str, &str)],
        known: &[&str],
    ) -> bool {
        let suggested: BTreeSet<_> = object
            .keys()
            .filter(|key| !known.contains(&key.as_str()))
            .filter_map(|key| closest(key, known))
            .collect();
        let mut valid = true;
        for (key, fix) in fields {
            if !object.contains_key(*key) {
                if !suggested.contains(key) {
                    self.record(
                        &format!("{path}.{key}"),
                        ProblemKind::Invalid,
                        "is missing",
                        Some(fix),
                    );
                }
                valid = false;
            }
        }
        valid
    }

    fn object<'a>(&mut self, data: &'a Value, path: &str) -> Option<&'a Map<String, Value>> {
        let object = data.as_object();
        if object.is_none() {
            self.invalid(path, "must be a mapping");
        }
        object
    }

    fn list<'a>(&mut self, data: &'a Value, path: &str) -> &'a [Value] {
        if let Some(items) = data.as_array() {
            items
        } else {
            self.invalid(path, "must be a list");
            &[]
        }
    }

    fn number(&mut self, value: &Value, path: &str) -> Option<f64> {
        let number = value.as_f64().filter(|v| v.is_finite());
        if number.is_none() {
            self.invalid(path, "must be a finite number");
        }
        number
    }

    fn site_geometry(
        &mut self,
        system: &Map<String, Value>,
        positions: &BTreeMap<i64, usize>,
        qudits: &mut BTreeMap<i64, PhysicalQudit>,
    ) -> SiteGeometry {
        let mut geometry = SiteGeometry::default();
        let rows = system["qudits"].as_array().map_or(&[][..], Vec::as_slice);
        let mut starting_sites: Vec<_> = positions
            .iter()
            .filter_map(|(&id, &row)| {
                let site = rows[row].get("site").filter(|site| !site.is_null())?;
                Some((id, row, site))
            })
            .collect();
        // Keep the first occupant in the file's order, even with sparse carrier IDs.
        starting_sites.sort_unstable_by_key(|&(_, row, _)| row);
        let zones = system.get("zones").filter(|zones| !zones.is_null());
        let Some(sites) = system.get("sites").filter(|sites| !sites.is_null()) else {
            if zones.is_some() {
                self.invalid("zones", "are sets of sites, and the system has none");
            }
            for (_, row, site) in starting_sites {
                self.invalid(
                    &format!("qudits[{row}].site"),
                    &format!("is {site}, and the system has no sites"),
                );
            }
            return geometry;
        };
        let Some(sites) = sites.as_array() else {
            self.invalid("sites", "must be a list of positions");
            return geometry;
        };
        if sites.is_empty() {
            self.invalid("sites", "is empty");
            return geometry;
        }

        geometry.sites = self.site_positions(sites);
        if let Some(zones) = zones {
            geometry.zones = self.site_zones(zones, sites.len());
        }

        let mut occupied = BTreeMap::new();
        for (id, row, given) in starting_sites {
            let path = format!("qudits[{row}].site");
            let Some(site) = given.as_i64() else {
                self.invalid(&path, "is not a site index, an int");
                continue;
            };
            if !site_in_range(site, sites.len()) {
                self.invalid(&path, &format!("site {site} is not a site of the system"));
            } else if let Some(other) = occupied.get(&site) {
                self.invalid(
                    &path,
                    &format!("site {site} is where qudit {other} starts; a site holds one qudit"),
                );
            } else {
                occupied.insert(site, id);
                qudits.get_mut(&id).expect("carrier in file").site = Some(site);
            }
        }
        geometry
    }

    fn site_positions(&mut self, sites: &[Value]) -> Vec<Vec<f64>> {
        let mut positions = Vec::new();
        let mut seen = BTreeMap::new();
        let mut dimensions = None;
        for (index, value) in sites.iter().enumerate() {
            let path = format!("sites[{index}]");
            let point = value
                .as_array()
                .filter(|point| matches!(point.len(), 2 | 3))
                .and_then(|point| point.iter().map(finite).collect::<Option<Vec<_>>>());
            let Some(point) = point else {
                self.invalid(&path, "is not a position: 2 or 3 finite numbers, in um");
                continue;
            };
            let dimension = *dimensions.get_or_insert(point.len());
            if point.len() != dimension {
                self.invalid(
                    &path,
                    &format!(
                        "has {} coordinates and the first site has {dimension}",
                        point.len()
                    ),
                );
                continue;
            }
            let key: Vec<_> = point
                .iter()
                .map(|&coordinate| {
                    if coordinate == 0.0 {
                        0
                    } else {
                        coordinate.to_bits()
                    }
                })
                .collect();
            if let Some(other) = seen.get(&key) {
                self.invalid(&path, &format!("is at {point:?}, where site {other} is"));
                continue;
            }
            seen.insert(key, index);
            positions.push(point);
        }
        positions
    }

    fn site_zones(&mut self, zones: &Value, count: usize) -> BTreeMap<String, BTreeSet<i64>> {
        let mut result = BTreeMap::new();
        let Some(zones) = zones.as_object() else {
            self.invalid("zones", "must map each zone's name to its sites");
            return result;
        };
        for (name, members) in zones {
            if name.is_empty() {
                self.invalid("zones", "a zone name must be a nonempty string");
                continue;
            }
            let path = format!("zones.{name}");
            let Some(members) = members.as_array() else {
                self.invalid(&path, "must be the zone's sites");
                continue;
            };
            let mut sites = BTreeSet::new();
            for member in members {
                match member.as_i64() {
                    Some(site) if site_in_range(site, count) => {
                        sites.insert(site);
                    }
                    Some(site) => {
                        self.invalid(&path, &format!("site {site} is not a site of the system"))
                    }
                    None => self.invalid(&path, "is not a site index, a whole number"),
                }
            }
            result.insert(name.clone(), sites);
        }
        result
    }

    fn readout_crosstalk(
        &mut self,
        value: Option<&Value>,
        qudits: &BTreeMap<i64, PhysicalQudit>,
    ) -> Vec<ReadoutCrosstalk> {
        let Some(value) = value.filter(|value| !value.is_null()) else {
            return Vec::new();
        };
        let mut entries = Vec::new();
        let before = self.problems.len();
        let items = self.list(value, "readout_crosstalk");
        for (index, item) in items.iter().enumerate() {
            let path = format!("readout_crosstalk[{index}]");
            let Some(fields) = self.object(item, &path) else {
                continue;
            };
            self.keys(fields, &path, READOUT_CROSSTALK);
            for field in READOUT_CROSSTALK {
                if !fields.contains_key(*field) {
                    self.invalid(&path, &format!("{field} is missing"));
                }
            }
        }
        if self.problems.len() != before {
            return entries;
        }

        let mut seen = BTreeMap::new();
        for (index, item) in items.iter().enumerate() {
            let path = format!("readout_crosstalk[{index}]");
            let mut index_at = |field: &str| {
                let field_path = format!("{path}.{field}");
                let Some(id) = item[field].as_i64() else {
                    self.invalid(&field_path, "must be a qudit index (an int)");
                    return None;
                };
                if !qudits.contains_key(&id) {
                    self.invalid(
                        &field_path,
                        &format!("{id} is not a qudit of the quantum system"),
                    );
                    return None;
                }
                Some(id)
            };
            let resonator_of = index_at("resonator_of");
            let qudit = index_at("qudit");
            if let (Some(source), Some(dest)) = (resonator_of, qudit) {
                if source == dest {
                    self.invalid(
                        &path,
                        &format!(
                            "names qudit {source} as both the qudit read out and the one shifted"
                        ),
                    );
                } else if let Some(first) = seen.get(&(source, dest)) {
                    self.invalid(
                        &path,
                        &format!("names the same qudits as readout_crosstalk[{first}]"),
                    );
                } else {
                    seen.insert((source, dest), index);
                }
            }
            let chi_path = format!("{path}.chi_hz");
            let chi = match &item["chi_hz"] {
                Value::Array(values) => {
                    if values.is_empty() {
                        self.invalid(&chi_path, "is an empty tuple");
                    }
                    let shifts = values
                        .iter()
                        .enumerate()
                        .filter_map(|(level, value)| {
                            self.number(value, &format!("{chi_path}[{level}]"))
                        })
                        .collect();
                    Some(ReadoutChi::ByLevel(shifts))
                }
                value => self.number(value, &chi_path).map(ReadoutChi::Constant),
            };
            if let (Some(resonator_of), Some(qudit), Some(chi_hz)) = (resonator_of, qudit, chi) {
                entries.push(ReadoutCrosstalk {
                    resonator_of,
                    qudit,
                    chi_hz,
                });
            }
        }
        entries
    }

    fn frequency(&mut self, data: &Value, path: &str) -> Option<Frequency> {
        if data.is_null() {
            return Some(Frequency::OwnCarrier);
        }
        if let Some(offset) = data.as_object().filter(|rows| rows.len() == 1) {
            if let Some(hz) = offset.get("offset_hz").and_then(finite) {
                return Some(Frequency::Offset(hz));
            }
        }
        if let Some(hz) = finite(data).filter(|&hz| hz > 0.0) {
            return Some(Frequency::Absolute(hz));
        }
        self.record(
            path, ProblemKind::Invalid, "invalid frequency",
            Some("give the 0-1 frequency in Hz, more than 0; or, for a system that does not state it, Offset(hz) from a reference its qudits share, or None (null in a file) for each qudit's own carrier"),
        );
        None
    }

    fn decay(&mut self, data: &Value, path: &str, nullable: bool, fix: &str) {
        if nullable && data.is_null() {
            return;
        }
        if let Some(transitions) = data.as_object() {
            if transitions.iter().all(|(pair, value)| {
                pair_text(pair).is_some() && finite(value).is_some_and(|n| n >= 0.0)
            }) {
                return;
            }
        } else if finite(data).is_some_and(|n| n >= 0.0) {
            return;
        }
        self.record(path, ProblemKind::Invalid, "invalid decay time", Some(fix));
    }

    fn drive(&mut self, data: &Value, path: &str) -> Option<Drive> {
        if data.is_null() {
            return None;
        }
        let fields = self.object(data, path)?;
        let microwave = match fields.get("kind").and_then(Value::as_str) {
            Some("microwave") => true,
            Some("drive") => false,
            _ => {
                self.record(
                    &format!("{path}.kind"),
                    ProblemKind::Invalid,
                    "is not a drive kind",
                    Some("the kinds are microwave, drive"),
                );
                return None;
            }
        };
        self.keys(fields, path, &["kind", "amplitude_scale_rad_per_ns"]);
        let scale = fields
            .get("amplitude_scale_rad_per_ns")
            .filter(|v| !v.is_null())
            .and_then(|value| {
                let field = format!("{path}.amplitude_scale_rad_per_ns");
                let number = self.number(value, &field)?;
                if number < 0.0 {
                    self.invalid(&field, "must not be negative");
                }
                Some(number)
            });
        Some(Drive {
            microwave,
            amplitude_scale_rad_per_ns: scale,
        })
    }

    fn fluorescence_readout(&mut self, data: &Value, path: &str) -> Option<FluorescenceReadout> {
        let fields = self.object(data, path)?;
        self.keys(fields, path, &["kind", "error_1to0", "error_0to1"]);
        let mut probability = |name: &str| {
            let Some(value) = fields.get(name) else {
                return Some(0.0);
            };
            let error = finite(value).filter(|rate| (0.0..=1.0).contains(rate));
            if error.is_none() {
                self.record(
                    &format!("{path}.{name}"),
                    ProblemKind::Invalid,
                    "is not a finite number in [0, 1]",
                    Some("give the assignment error as a fraction from 0 to 1"),
                );
            }
            error
        };
        let error_1to0 = probability("error_1to0");
        let error_0to1 = probability("error_0to1");
        FluorescenceReadout::new(error_1to0?, error_0to1?).ok()
    }

    fn readout(&mut self, data: &Value, path: &str) -> Option<DispersiveReadout> {
        if data.is_null() {
            return None;
        }
        let fields = self.object(data, path)?;
        match fields.get("kind").and_then(Value::as_str) {
            Some("dispersive") => {}
            _ => {
                self.record(
                    &format!("{path}.kind"),
                    ProblemKind::Invalid,
                    "is not a readout kind",
                    Some("the kinds are dispersive, fluorescence"),
                );
                return None;
            }
        }
        if fields.contains_key("error_1to0") || fields.contains_key("error_0to1") {
            self.legacy(path);
            return None;
        }
        self.keys(fields, path, READOUT);
        let before = self.problems.len();
        if let Some(value) = fields.get("depletion_ns").filter(|v| !v.is_null()) {
            if !finite(value).is_some_and(|ns| ns >= 0.0) {
                self.invalid(&format!("{path}.depletion_ns"), "invalid depletion time");
            }
        }
        let mut matrix = None;
        if let Some(value) = fields.get("confusion").filter(|v| !v.is_null()) {
            matrix = confusion_numbers(value);
            if matrix.is_none() {
                self.invalid(&format!("{path}.confusion"), "must be a matrix of numbers");
            }
        }
        if self.problems.len() != before {
            return None;
        }
        let frequency = fields
            .get("frequency_hz")
            .filter(|v| !v.is_null())
            .and_then(|value| self.frequency(value, &format!("{path}.frequency_hz")));
        let mut normalized = json!({
            "kind": "dispersive",
            "frequency_hz": frequency.map(frequency_value),
            "dispersive_shift_hz": null,
            "linewidth_hz": null,
            "confusion": null,
            "depletion_ns": null,
        });
        for key in [
            "dispersive_shift_hz",
            "linewidth_hz",
            "efficiency",
            "depletion_ns",
            "phase_rad",
            "delay_ns",
            "loss_db",
            "photons_at_unit_amplitude",
        ] {
            if let Some(value) = fields.get(key).filter(|v| !v.is_null()) {
                if let Some(number) = self.number(value, &format!("{path}.{key}")) {
                    let valid = match key {
                        "linewidth_hz" | "photons_at_unit_amplitude" => number > 0.0,
                        "depletion_ns" | "delay_ns" | "loss_db" => number >= 0.0,
                        "efficiency" => number > 0.0 && number <= 1.0,
                        _ => true,
                    };
                    if !valid {
                        self.invalid(&format!("{path}.{key}"), "is outside its allowed range");
                    }
                    if !matches!(key, "phase_rad" | "delay_ns" | "loss_db") || number != 0.0 {
                        normalized[key] = value.clone();
                    }
                }
            }
        }
        if let Some(matrix) = matrix {
            if !confusion(&matrix) {
                self.invalid(&format!("{path}.confusion"), "invalid confusion matrix");
            }
            normalized["confusion"] = json!(matrix);
        }
        if let Some(value) = fields.get("amplifiers") {
            let stages = self.list(value, &format!("{path}.amplifiers"));
            for (index, stage) in stages.iter().enumerate() {
                let stage_path = format!("{path}.amplifiers[{index}]");
                if let Some(stage_fields) = self.object(stage, &stage_path) {
                    self.keys(
                        stage_fields,
                        &stage_path,
                        &["gain_db", "noise_temperature_k"],
                    );
                    if stage_fields.get("gain_db").and_then(finite).is_none()
                        || !stage_fields
                            .get("noise_temperature_k")
                            .and_then(finite)
                            .is_some_and(|n| n >= 0.0)
                    {
                        self.invalid(&stage_path, "invalid amplifier gain or noise temperature");
                    }
                }
            }
            if !stages.is_empty() {
                normalized["amplifiers"] = value.clone();
                if !normalized["efficiency"].is_null() {
                    self.invalid(
                        &format!("{path}.efficiency"),
                        "efficiency is also stated by the amplifiers",
                    );
                }
            }
        }
        Some(DispersiveReadout {
            frequency,
            fields: normalized.as_object().unwrap().clone(),
            phase_rad: fields.get("phase_rad").and_then(finite).unwrap_or_default(),
            delay_ns: fields.get("delay_ns").and_then(finite).unwrap_or_default(),
            loss_db: fields.get("loss_db").and_then(finite).unwrap_or_default(),
        })
    }

    fn calibrations(
        &mut self,
        data: Option<&Value>,
        path: &str,
        coupling: bool,
    ) -> Vec<Calibration> {
        let Some(data) = data else { return Vec::new() };
        let mut rows: Vec<Calibration> = Vec::new();
        for (index, item) in self.list(data, path).iter().enumerate() {
            let path = format!("{path}[{index}]");
            let Some(fields) = self.object(item, &path) else {
                continue;
            };
            let Some(gate) = fields.get("gate").and_then(Value::as_str) else {
                self.invalid(&format!("{path}.gate"), "is missing or is not a gate");
                continue;
            };
            let (parameters, required): (&[&str], &[&str]) = if coupling && gate == "cz" {
                (
                    &["duration_ns", "buffer_ns", "interaction_frequency_hz"],
                    &["duration_ns"],
                )
            } else if !coupling && DRIVE_GATES.contains(&gate) {
                (
                    &[
                        "duration_ns",
                        "sigma_ns",
                        "amplitude",
                        "beta_ns",
                        "phase_rad",
                        "area_rad",
                    ],
                    &["duration_ns", "sigma_ns"],
                )
            } else if !coupling && PHASE_GATES.contains(&gate) {
                (&["phase_rad"], &["phase_rad"])
            } else if !coupling && gate == "readout" {
                if fields.contains_key("photon_number") {
                    self.legacy(&path);
                    continue;
                }
                (
                    &["duration_ns", "amplitude", "sigma_ns", "integration_ns"],
                    &[],
                )
            } else {
                self.invalid(&format!("{path}.gate"), "is not a gate of this component");
                continue;
            };
            let keys: Vec<_> = ["gate", "transition"]
                .into_iter()
                .chain(parameters.iter().copied())
                .collect();
            self.keys(fields, &path, &keys);
            let transition = if let Some(value) = fields.get("transition").filter(|v| !v.is_null())
            {
                match pair(value)
                    .and_then(|[a, b]| Some([usize::try_from(a).ok()?, usize::try_from(b).ok()?]))
                {
                    Some([a, b]) if a < b => (a != 0 || b != 1).then_some([a, b]),
                    _ => {
                        self.invalid(&format!("{path}.transition"), "invalid transition");
                        continue;
                    }
                }
            } else {
                None
            };
            let mut parsed = Map::new();
            for &key in parameters {
                if let Some(value) = fields.get(key) {
                    if !value.is_null() && self.number(value, &format!("{path}.{key}")).is_none() {
                        continue;
                    }
                    if key != "area_rad" || !value.is_null() {
                        parsed.insert(key.into(), value.clone());
                    }
                } else if required.contains(&key) {
                    self.invalid(&path, "pulse is missing a required field");
                } else if key != "area_rad" {
                    let default = if matches!(key, "beta_ns" | "phase_rad") {
                        json!(0.0)
                    } else {
                        Value::Null
                    };
                    parsed.insert(key.into(), default);
                }
            }
            if parsed.get("amplitude").is_some_and(|v| !v.is_null())
                && parsed.contains_key("area_rad")
            {
                self.invalid(&path, "a DRAG pulse uses amplitude or area_rad");
            }
            let calibration = Calibration {
                gate: gate.into(),
                transition,
                fields: parsed,
            };
            if let Some(old) = rows
                .iter_mut()
                .find(|old| old.gate == gate && old.transition == transition)
            {
                *old = calibration;
            } else {
                rows.push(calibration);
            }
        }
        rows
    }

    fn qudit(&mut self, data: &Value, row: usize) -> Option<PhysicalQudit> {
        let path = format!("qudits[{row}]");
        let fields = self.object(data, &path)?;
        let known = self.keys(fields, &path, QUDIT);
        let supplied = self.required(fields, &path, QUDIT_REQUIRED, QUDIT);
        let drive = fields
            .get("drive")
            .and_then(|v| self.drive(v, &format!("{path}.drive")));
        let mut readout = None;
        let mut fluorescence_readout = None;
        if let Some(value) = fields.get("readout") {
            let readout_path = format!("{path}.readout");
            if value.get("kind").and_then(Value::as_str) == Some("fluorescence") {
                fluorescence_readout = self.fluorescence_readout(value, &readout_path);
            } else {
                readout = self.readout(value, &readout_path);
            }
        }
        let calibrations = self.calibrations(
            fields.get("calibrations"),
            &format!("{path}.calibrations"),
            false,
        );
        let index = fields.get("index").and_then(Value::as_i64);
        if !known || !supplied {
            if let Some(index) = index {
                self.rejected_qudits.insert(index);
            }
            return None;
        }
        let index = match index.filter(|&id| id >= 0) {
            Some(id) => id,
            None => {
                self.record(
                    &format!("{path}.index"),
                    ProblemKind::Invalid,
                    "invalid qudit index",
                    Some("give each qudit its index as an int, 0 or more"),
                );
                return None;
            }
        };
        let frequency = self.frequency(&fields["frequency_hz"], &format!("{path}.frequency_hz"));
        let alpha = fields.get("anharmonicity_hz").filter(|v| !v.is_null()).and_then(|v| {
            let value = finite(v);
            if value.is_none() {
                self.record(
                    &format!("{path}.anharmonicity_hz"), ProblemKind::Invalid, "invalid anharmonicity",
                    Some("give the anharmonicity in Hz, or None (null in a file) if it is not known"),
                );
            }
            value
        });
        for (key, nullable, fix) in [
            (
                "t1_us",
                false,
                "give T1 in microseconds, 0 or more (0 is no decay)",
            ),
            (
                "t2_star_us",
                false,
                "give T2* in microseconds, 0 or more (0 is no decay)",
            ),
            (
                "t2_echo_us",
                true,
                "give the Hahn-echo T2 in microseconds, 0 or more, or None (null in a file) if it is not measured",
            ),
        ] {
            self.decay(
                fields.get(key).unwrap_or(&Value::Null),
                &format!("{path}.{key}"),
                nullable,
                fix,
            );
        }
        let population = match fields.get("thermal_population") {
            None => 0.0,
            Some(v) => match finite(v).filter(|&f| (0.0..1.0).contains(&f)) {
                Some(f) => f,
                None => {
                    self.record(
                        &format!("{path}.thermal_population"), ProblemKind::Invalid, "invalid thermal population",
                        Some("give the excited-state population as a fraction, 0 or more and less than 1"),
                    );
                    0.0
                }
            },
        };
        let label = fields.get("label").map_or("", |value| {
            value.as_str().unwrap_or_else(|| {
                self.invalid(&format!("{path}.label"), "a label must be a string");
                ""
            })
        });
        let metadata = fields
            .get("metadata")
            .filter(|v| !v.is_null())
            .and_then(|v| self.object(v, &format!("{path}.metadata")))
            .cloned()
            .unwrap_or_default();
        let Some(frequency) = frequency else {
            self.rejected_qudits.insert(index);
            return None;
        };
        Some(PhysicalQudit {
            index,
            frequency,
            anharmonicity_hz: alpha,
            label: label.into(),
            drive,
            readout,
            fluorescence_readout,
            calibrations,
            t1_us: fields["t1_us"].clone(),
            t2_star_us: fields["t2_star_us"].clone(),
            t2_echo_us: fields.get("t2_echo_us").cloned().unwrap_or(Value::Null),
            thermal_population: population,
            metadata,
            site: None,
        })
    }

    fn model(&mut self, value: Option<&Value>) -> SystemModel {
        let mut model = SystemModel {
            kind: Some(ModelKind::Transmon),
            levels: BTreeMap::new(),
            neutral_atom: None,
            cat: None,
        };
        let Some(value) = value else { return model };
        if value.is_null() {
            model.kind = None;
            return model;
        }
        let Some(fields) = self.object(value, "model") else {
            return model;
        };
        model.kind = match fields.get("kind").and_then(Value::as_str) {
            Some("transmon") => Some(ModelKind::Transmon),
            Some("oscillator") => Some(ModelKind::Oscillator),
            Some("generic") => Some(ModelKind::Generic),
            Some("neutral_atom") => {
                self.keys(fields, "model", &["kind", "c6_hz_um6"]);
                let path = "model.c6_hz_um6";
                let fix = "give the van der Waals coefficient C6 / h in Hz um^6";
                if let Some(value) = fields.get("c6_hz_um6") {
                    model.neutral_atom = finite(value)
                        .and_then(|coefficient| NeutralAtomModel::new(coefficient).ok());
                    if model.neutral_atom.is_none() {
                        self.record(
                            path,
                            ProblemKind::Invalid,
                            "must be a positive finite number",
                            Some(fix),
                        );
                    }
                } else {
                    self.record(path, ProblemKind::Invalid, "is missing", Some(fix));
                }
                model.kind = Some(ModelKind::NeutralAtom);
                return model;
            }
            Some("cat") => {
                model.cat = self.cat_model(fields);
                Some(ModelKind::Cat)
            }
            _ => {
                self.invalid("model.kind", "unknown system model");
                return model;
            }
        };
        if model.kind != Some(ModelKind::Cat) {
            self.keys(fields, "model", &["kind", "levels"]);
        }
        if let Some(value) = fields.get("levels").filter(|v| !v.is_null()) {
            if let Some(levels) = self.object(value, "model.levels") {
                for (key, value) in levels {
                    let id = if model.kind == Some(ModelKind::Cat) {
                        model_index(key)
                    } else {
                        key.parse::<i64>().ok().filter(|&q| q >= 0)
                    };
                    let count = value
                        .as_u64()
                        .and_then(|n| usize::try_from(n).ok())
                        .filter(|&n| n >= 2);
                    match (id, count) {
                        (Some(id), Some(count)) => {
                            model.levels.insert(id, count);
                        }
                        (None, _) => self.invalid("model.levels", "keys must be qudit indices"),
                        (_, None) => self.invalid("model", "qudits need at least two levels"),
                    }
                }
            }
        }
        if let Some(cat) = &mut model.cat {
            cat.levels.clone_from(&model.levels);
        }
        model
    }

    fn cat_model(&mut self, fields: &Map<String, Value>) -> Option<CatModel> {
        let known = &["kind", "cats", "photons", "levels", "dense_up_to", "buffer"];
        self.keys(fields, "model", known);
        if !self.required(
            fields,
            "model",
            &[
                (
                    "cats",
                    r#"give each storage's buffer by qudit index, as {"0": 1}"#,
                ),
                ("photons", "give |alpha|^2 of the code states, as 4.0"),
            ],
            known,
        ) {
            return None;
        }
        let cats = fields["cats"].as_object();
        let by_storage = fields["photons"].as_object();
        let bad_keys = [("cats", cats), ("photons", by_storage)]
            .into_iter()
            .filter(|(_, rows)| {
                rows.is_some_and(|rows| rows.keys().any(|key| model_index(key).is_none()))
            })
            .map(|(field, _)| field)
            .collect::<Vec<_>>();
        if !bad_keys.is_empty() {
            for field in bad_keys {
                self.invalid(&format!("model.{field}"), "keys must be qudit indices");
            }
            return None;
        }
        let Some(cats) = cats.filter(|rows| !rows.is_empty()) else {
            self.invalid(
                "model",
                "cats must map at least one storage index to its buffer",
            );
            return None;
        };
        let mut pairs = BTreeMap::new();
        let mut seen = BTreeSet::new();
        for (storage, buffer) in cats {
            let storage = model_index(storage).expect("validated storage key");
            let Some(buffer) = buffer.as_i64().filter(|&value| value >= 0) else {
                self.invalid("model", "cats holds qudit indices (ints from 0)");
                return None;
            };
            if !seen.insert(storage) || !seen.insert(buffer) {
                self.invalid("model", "a qudit belongs to one cat");
                return None;
            }
            pairs.insert(storage, buffer);
        }
        let photon_count = |value: &Value| finite(value).filter(|&count| count > 0.0);
        let photons = if let Some(by_storage) = by_storage {
            let data: Option<BTreeMap<_, _>> = by_storage
                .iter()
                .map(|(key, count)| {
                    Some((
                        model_index(key).expect("validated storage key"),
                        photon_count(count)?,
                    ))
                })
                .collect();
            data.filter(|counts| counts.keys().eq(pairs.keys()))
        } else {
            photon_count(&fields["photons"])
                .map(|count| pairs.keys().map(|&storage| (storage, count)).collect())
        };
        let Some(photons) = photons else {
            self.invalid(
                "model",
                "photons must state a positive finite count for every storage",
            );
            return None;
        };
        let dense = fields.get("dense_up_to").map_or(Some(512), |value| {
            value.as_u64().and_then(|limit| usize::try_from(limit).ok())
        });
        let Some(dense_up_to) = dense else {
            self.invalid("model", "dense_up_to must be an int of 0 or more");
            return None;
        };
        let buffer = match fields.get("buffer").map_or(Some("modeled"), Value::as_str) {
            Some("modeled") => CatBuffer::Modeled,
            Some("eliminated") => CatBuffer::Eliminated,
            _ => {
                self.invalid("model", "buffer must be modeled or eliminated");
                return None;
            }
        };
        Some(CatModel {
            cats: pairs,
            photons,
            levels: BTreeMap::new(),
            dense_up_to,
            buffer,
        })
    }

    fn check_cat_pairs(
        &mut self,
        model: &SystemModel,
        qudits: &BTreeMap<i64, PhysicalQudit>,
        couplings: &[Coupling],
    ) {
        let Some(cat) = model.cat() else {
            return;
        };
        for (&storage, &buffer) in cat.cats() {
            let mut all_known = true;
            for (role, id) in [("storage", storage), ("buffer", buffer)] {
                if !qudits.contains_key(&id) {
                    all_known = false;
                    if !self.rejected_qudits.contains(&id) {
                        self.invalid(
                            "model.cats",
                            &format!("names the {role} {id}, which is not a qudit of the system"),
                        );
                    }
                }
            }
            if all_known {
                match couplings.iter().position(|coupling| coupling.qudits == [storage, buffer] || coupling.qudits == [buffer, storage]) {
                    Some(index) if couplings[index].qudits == [buffer, storage] => {
                        self.invalid(&format!("couplings[{index}].qudits"), "a cat's coupling names its storage first");
                    }
                    None => self.invalid("model.cats", &format!("names the cat of storage {storage} and buffer {buffer}, which no coupling of the system joins")),
                    Some(_) => {}
                }
            }
        }
    }

    fn connection<'a>(
        &mut self,
        data: &'a Value,
        row: usize,
        residual: bool,
    ) -> Option<Connection<'a>> {
        let path = format!(
            "{}[{row}]",
            if residual { "residual_zz" } else { "couplings" }
        );
        let fields = self.object(data, &path)?;
        let name = if residual { "rate_hz" } else { "strength_hz" };
        let extra = if residual { "levels" } else { "calibrations" };
        let known = ["qudits", name, extra];
        self.keys(fields, &path, &known);
        let required = if residual {
            "give the ZZ rate in Hz"
        } else {
            "give the strength in Hz, or null if it is not measured yet"
        };
        if !self.required(
            fields,
            &path,
            &[
                ("qudits", "give the indices of the two qudits, as [0, 1]"),
                (name, required),
            ],
            &known,
        ) {
            return None;
        }
        let Some(qudits) = pair(&fields["qudits"]) else {
            self.invalid(&path, "a connection needs two qudit indices");
            return None;
        };
        let strength = if residual || !fields[name].is_null() {
            self.number(&fields[name], &format!("{path}.{name}"))
        } else {
            None
        };
        Some(Connection {
            path,
            qudits,
            strength,
            fields,
        })
    }
}

/// Rank short field names by the matching-block score used by the Python reader.
pub(super) fn closest<'a>(name: &str, known: &[&'a str]) -> Option<&'a str> {
    let name_len = name.chars().count();
    let mut best = None::<(f64, &str)>;
    for &key in known {
        let key_len = key.chars().count();
        if 10 * name_len.min(key_len) < 3 * (name_len + key_len) {
            continue;
        }
        let a: Vec<_> = key.chars().collect();
        let b: Vec<_> = name.chars().collect();
        let score = 2.0 * matching_chars(&a, &b) as f64 / (a.len() + b.len()) as f64;
        if score >= 0.6 && best.is_none_or(|(old, spelling)| (score, key) > (old, spelling)) {
            best = Some((score, key));
        }
    }
    best.map(|(_, key)| key)
}

fn matching_chars(a: &[char], b: &[char]) -> usize {
    let mut pending = vec![(a, b)];
    let mut count = 0;
    while let Some((a, b)) = pending.pop() {
        let mut best = (0, 0, 0);
        for (i, &left) in a.iter().enumerate() {
            for (j, &right) in b.iter().enumerate() {
                if left != right {
                    continue;
                }
                let same = a[i..]
                    .iter()
                    .zip(&b[j..])
                    .take_while(|(x, y)| x == y)
                    .count();
                if same > best.2 {
                    best = (i, j, same);
                }
            }
        }
        let (i, j, matched) = best;
        if matched != 0 {
            count += matched;
            pending.push((&a[..i], &b[..j]));
            pending.push((&a[(i + matched)..], &b[(j + matched)..]));
        }
    }
    count
}

fn finite(value: &Value) -> Option<f64> {
    value.as_f64().filter(|v| v.is_finite())
}

fn site_in_range(site: i64, count: usize) -> bool {
    usize::try_from(site).is_ok_and(|site| site < count)
}

fn pair(value: &Value) -> Option<[i64; 2]> {
    let [a, b] = value.as_array()?.as_slice() else {
        return None;
    };
    Some([a.as_i64()?, b.as_i64()?])
}

fn pair_text(value: &str) -> Option<[i64; 2]> {
    let value = value.strip_prefix('(')?.strip_suffix(')')?;
    let (a, b) = value.split_once(',')?;
    let [a, b] = [a.trim().parse().ok()?, b.trim().parse().ok()?];
    (a != b && a >= 0 && b >= 0).then_some([a, b])
}

pub(super) fn confusion_numbers(data: &Value) -> Option<Vec<Vec<f64>>> {
    data.as_array()?
        .iter()
        .map(|row| row.as_array()?.iter().map(Value::as_f64).collect())
        .collect()
}

fn confusion(matrix: &[Vec<f64>]) -> bool {
    let Some(width) = matrix.first().map(Vec::len).filter(|&width| width > 0) else {
        return false;
    };
    matrix.iter().all(|row| {
        row.len() == width
            && row.iter().all(|v| (0.0..=1.0).contains(v))
            && (row.iter().sum::<f64>() - 1.0).abs() <= 1e-9
    })
}

const CONTROL: &[&str] = &[
    "controllers",
    "links",
    "max_concurrent_drives",
    "max_concurrent_readouts",
    "line_switch_penalty_cycles",
    "reference_clock_ghz",
];
const LINK: &[&str] = &[
    "fixed_ns",
    "bytes_per_ns",
    "feedback_ns",
    "slots",
    "slot_bytes",
    "controllers",
    "per_controller",
];
const CONTROLLER: &[&str] = &[
    "clock_ghz",
    "cycles_per_timestep",
    "instruction_cycles",
    "min_idle_cycles",
    "min_pulse_cycles",
    "max_pulse_cycles",
    "sample_rate_ghz",
    "waveform_memory_samples",
    "max_frequencies_per_line",
    "max_amplitude",
    "detectors",
    "detector_recovery_cycles",
    "feedback_latency_cycles",
    "acquisition_stop_dead_cycles",
    "max_pulses",
    "max_fine_delay_ns",
    "fine_delay_step_ns",
    "alignment_tolerance_cycles",
    "supports_timeouts",
    "max_instructions",
    "max_program_duration",
    "waveform_memory",
    "persistent_frames",
    "blocks_on_calls",
    "drive_lines",
    "readout_lines",
    "update_buses",
    "space_updates",
    "peer_latency_cycles",
    "clock_skew_cycles",
    "supports",
    "processors",
    "backend",
    "model",
    "version",
    "coupling_lines",
    "move_lines",
    "max_line_instructions",
    "max_condition_readouts",
    "max_slew_per_ns",
    "max_frequency_offset_hz",
    "shot",
];

impl Reader {
    fn check_reference(&mut self, capture: f64, reference: f64, path: &str) {
        let ratio = capture / reference;
        if ratio.round() < 1.0 || (ratio - ratio.round()).abs() > 1e-9 * ratio {
            self.record(
                path, ProblemKind::Invalid, "clock is not a whole multiple of the reference clock",
                Some("give it a clock the reference clock divides, or change the control system's reference_clock_ghz"),
            );
        }
    }

    fn check_line_records(
        &mut self,
        input: &Value,
        path: &str,
        qudits: &BTreeMap<i64, PhysicalQudit>,
        readout: bool,
    ) -> Vec<Value> {
        let mut unnamed_carriers = BTreeSet::new();
        let mut names = BTreeSet::new();
        let mut lines = self.list(input, path).to_vec();
        for (index, item) in lines.iter_mut().enumerate() {
            let location = format!("{path}[{index}]");
            let carriers = line_carriers(item).collect::<Vec<_>>();
            if carriers.is_empty() {
                self.invalid(&location, "invalid line record");
                continue;
            }
            let named = if let Some(name) = item["name"].as_str() {
                if !names.insert(name.to_owned()) {
                    self.invalid(&format!("{location}.name"), "line name is already used");
                }
                true
            } else {
                false
            };
            if let Some(line) = item.as_object_mut() {
                if let Some(delay) = line.get_mut("delay_ns") {
                    match finite(delay) {
                        Some(ns) if ns > 0.0 => *delay = json!(ns),
                        Some(0.0) => {}
                        _ => self.invalid(&location, "delay_ns must be a finite time, 0 or more"),
                    }
                }
                if let Some(value) = line.get("return_delay_ns") {
                    if !readout {
                        self.invalid(&format!("{location}.return_delay_ns"), "is not a known key");
                    } else {
                        match return_delays_ns(Some(value), &carriers) {
                            Ok(delays) => {
                                match return_delay_file_value(&delays) {
                                    Some(value) => {
                                        line.insert("return_delay_ns".into(), value);
                                    }
                                    None => {
                                        line.remove("return_delay_ns");
                                    }
                                }
                                if line.get("delay_ns").and_then(finite) == Some(0.0) {
                                    line.remove("delay_ns");
                                }
                                if line.len() == 1 {
                                    if let Some(id) = line.get("qudit").and_then(Value::as_i64) {
                                        *item = json!(id);
                                    }
                                }
                            }
                            Err((field, message)) => {
                                self.invalid(&format!("{location}{field}"), message)
                            }
                        }
                    }
                }
            }
            for (position, &id) in carriers.iter().enumerate() {
                if !qudits.contains_key(&id) && !self.rejected_qudits.contains(&id) {
                    self.invalid(&location, "line reaches a qudit outside the system");
                }
                if (!named && !unnamed_carriers.insert(id))
                    || (named && carriers[..position].contains(&id))
                {
                    self.invalid(&location, "qudit is already reached by this kind of line");
                }
            }
        }
        lines
    }

    fn control(
        &mut self,
        input: Option<&Value>,
        declared: Option<f64>,
        qudits: &BTreeMap<i64, PhysicalQudit>,
        backend_given: &dyn Fn(&str, &str) -> bool,
    ) -> (Option<Value>, f64) {
        let mut clock = declared.unwrap_or(2.0);
        let Some(input) = input.filter(|value| !value.is_null()) else {
            return (None, clock);
        };
        let Some(fields) = self.object(input, "control_system") else {
            return (None, clock);
        };
        self.keys(fields, "control_system", CONTROL);
        let mut normalized = input.clone();
        let controllers = fields
            .get("controllers")
            .map_or(&[][..], |v| self.list(v, "control_system.controllers"));
        if controllers.len() > 1 {
            self.unsupported("control_system.controllers", "several controllers");
            return (None, clock);
        }
        if let Some(value) = controllers.first() {
            let base = "control_system.controllers[0]";
            if let Some(controller) = self.object(value, base) {
                self.keys(controller, base, CONTROLLER);
                if let Some(shot) = controller.get("shot").filter(|shot| !shot.is_null()) {
                    if let Err(error) = crate::controller::Shot::from_dict(shot) {
                        self.invalid(&format!("{base}.shot"), &error.to_string());
                    }
                }
                if controller.contains_key("coupling_lines") {
                    self.unsupported(&format!("{base}.coupling_lines"), "declared coupling lines");
                }
                if let Some(lines) = controller.get("move_lines") {
                    let path = format!("{base}.move_lines");
                    match lines {
                        Value::Array(lines) if lines.is_empty() => {}
                        Value::Object(lines) if lines.is_empty() => {}
                        Value::String(lines) if lines.is_empty() => {}
                        Value::Array(_) => self.invalid(
                            &format!("{path}[0]"),
                            "a move line must be a MoveLine whose rules are code",
                        ),
                        _ => self
                            .invalid(&path, "a system file can only give an empty move-line list"),
                    }
                }
                if let Some(backend) = controller
                    .get("backend")
                    .filter(|value| !value.is_null() && !value.is_string())
                {
                    let path = format!("{base}.backend");
                    let identity = backend
                        .as_object()
                        .filter(|record| record.len() == 2)
                        .and_then(|record| {
                            Some((record.get("name")?.as_str()?, record.get("id")?.as_str()?))
                        });
                    if let Some((name, id)) = identity {
                        if !backend_given(name, id) {
                            self.record(
                                &path,
                                ProblemKind::Invalid,
                                &format!("backend {name:?} of {id} is not given"),
                                Some("supply that backend to from_dict_with_backends or load_with_backends"),
                            );
                        }
                    } else {
                        self.invalid(
                            &path,
                            "must be a backend name or an object with string name and id",
                        );
                    }
                }
                for field in ["model", "version"] {
                    if controller
                        .get(field)
                        .is_some_and(|value| !value.is_null() && !value.is_string())
                    {
                        self.invalid(&format!("{base}.{field}"), "must be a string or null");
                    }
                }
                if controller
                    .get("acquisition_stop_dead_cycles")
                    .is_some_and(|value| crate::controller::nonnegative_count(value).is_none())
                {
                    self.invalid(
                        &format!("{base}.acquisition_stop_dead_cycles"),
                        "must be a nonnegative whole number of cycles",
                    );
                }
                if let Some(value) = controller.get("waveform_memory") {
                    use crate::controller::WaveformMemoryScope;
                    match WaveformMemoryScope::from_value(value) {
                        Some(WaveformMemoryScope::PerLine) => {
                            if let Some(fields) = normalized["controllers"][0].as_object_mut() {
                                fields.remove("waveform_memory");
                            }
                        }
                        Some(WaveformMemoryScope::Shared) => {}
                        None => self.invalid(
                            &format!("{base}.waveform_memory"),
                            "must be 'per_line' or 'shared'",
                        ),
                    }
                }
                for (field, unit) in [
                    ("waveform_memory_samples", "samples"),
                    ("max_frequencies_per_line", "frequencies"),
                    ("max_pulses", "pulses"),
                ] {
                    let Some(value) = controller.get(field).filter(|value| !value.is_null()) else {
                        continue;
                    };
                    let count = crate::controller::nonnegative_count(value)
                        .and_then(|count| i64::try_from(count).ok())
                        .filter(|&count| count > 0);
                    if let Some(count) = count {
                        normalized["controllers"][0][field] = json!(count);
                    } else {
                        self.invalid(
                            &format!("{base}.{field}"),
                            &format!("must be a positive whole number of {unit} or null"),
                        );
                    }
                }
                if controller
                    .get("max_amplitude")
                    .filter(|value| !value.is_null())
                    .is_some_and(|value| {
                        !value
                            .as_f64()
                            .is_some_and(|bound| bound.is_finite() && bound > 0.0)
                    })
                {
                    self.invalid(
                        &format!("{base}.max_amplitude"),
                        "must be a finite positive number or null",
                    );
                }
                for field in ["drive_lines", "readout_lines"] {
                    if let Some(value) = controller.get(field) {
                        let lines = self.check_line_records(
                            value,
                            &format!("{base}.{field}"),
                            qudits,
                            field == "readout_lines",
                        );
                        normalized["controllers"][0][field] = Value::Array(lines);
                    }
                }
                if controller
                    .get("space_updates")
                    .is_some_and(|value| !value.is_boolean())
                {
                    self.invalid(&format!("{base}.space_updates"), "must be a boolean");
                }
                if let Some(value) = controller.get("update_buses") {
                    match crate::controller::file::update_buses(value) {
                        Ok(buses) => normalized["controllers"][0]["update_buses"] = buses,
                        Err((field, message)) => self.invalid(&format!("{base}.{field}"), message),
                    }
                }
                if let Some(value) = controller.get("processors") {
                    let links = fields.get("links").and_then(Value::as_object);
                    match crate::controller::file::processors(value, links) {
                        Ok(processors) => normalized["controllers"][0]["processors"] = processors,
                        Err((field, message)) => self.invalid(&format!("{base}.{field}"), message),
                    }
                }
                let own = controller
                    .get("clock_ghz")
                    .filter(|v| !v.is_null())
                    .and_then(|v| {
                        let hz = self.number(v, &format!("{base}.clock_ghz"))?;
                        if hz <= 0.0 {
                            self.invalid(&format!("{base}.clock_ghz"), "clock must be positive");
                            return None;
                        }
                        Some(hz)
                    });
                if declared.is_none() {
                    clock = own.unwrap_or(clock);
                } else if let Some(own) = own {
                    if super::target::controller_ratio(own, clock).is_none() {
                        self.invalid(
                            "clock_ghz",
                            "controller clock has no whole-cycle ratio to the program clock",
                        );
                    }
                }
                if let Some(reference) = fields.get("reference_clock_ghz").filter(|v| !v.is_null())
                {
                    let path = "control_system.reference_clock_ghz";
                    if let Some(reference) = self.number(reference, path) {
                        if reference > 0.0 {
                            self.check_reference(
                                own.unwrap_or(clock),
                                reference,
                                &format!("{base}.clock_ghz"),
                            );
                        } else {
                            self.invalid(path, "reference clock must be positive");
                        }
                    }
                }
                for field in [
                    "cycles_per_timestep",
                    "instruction_cycles",
                    "min_idle_cycles",
                    "feedback_latency_cycles",
                    "detector_recovery_cycles",
                    "clock_skew_cycles",
                ] {
                    if let Some(value) = controller.get(field) {
                        let min = if matches!(field, "cycles_per_timestep" | "instruction_cycles") {
                            1
                        } else {
                            0
                        };
                        if !value.as_i64().is_some_and(|n| n >= min) {
                            self.invalid(
                                &format!("{base}.{field}"),
                                "invalid controller cycle count",
                            );
                        }
                    }
                }
            }
        }
        if let Some(links) = fields.get("links") {
            if let Some(links) = self.object(links, "control_system.links") {
                for (name, link) in links {
                    let path = format!("control_system.links.{name}");
                    let Some(row) = self.object(link, &path) else {
                        continue;
                    };
                    self.keys(row, &path, LINK);
                    for field in ["fixed_ns", "bytes_per_ns", "feedback_ns"] {
                        if row
                            .get(field)
                            .is_some_and(|v| !finite(v).is_some_and(|n| n >= 0.0))
                        {
                            self.invalid(&path, "link has a negative or invalid cost");
                        }
                    }
                    for (field, min) in [("slots", 1), ("slot_bytes", 25)] {
                        if row
                            .get(field)
                            .is_some_and(|v| !v.as_u64().is_some_and(|n| n >= min))
                        {
                            self.invalid(&path, "link has an invalid slot count or size");
                        }
                    }
                }
            }
        }
        (Some(normalized), clock)
    }

    fn layout(&mut self, input: Option<&Value>, qudits: &BTreeMap<i64, PhysicalQudit>) -> Vec<i64> {
        let Some(layout) = input.filter(|v| !v.is_null()) else {
            return qudits.keys().copied().collect();
        };
        let mut ids = Vec::new();
        let mut seen = BTreeSet::new();
        for (i, value) in self.list(layout, "layout").iter().enumerate() {
            let path = format!("layout[{i}]");
            if let Some(id) = value.as_i64() {
                if !qudits.contains_key(&id) && !self.rejected_qudits.contains(&id) {
                    self.invalid(&path, "carrier is not in the system");
                } else if !seen.insert(id) {
                    self.record(
                        &path,
                        ProblemKind::Invalid,
                        "duplicate carrier",
                        Some("each qudit names a different carrier"),
                    );
                }
                ids.push(id);
            } else {
                self.invalid(&path, "must be a carrier index");
            }
        }
        if ids.is_empty() && layout.as_array().is_some_and(Vec::is_empty) {
            self.invalid("layout", "layout needs a qudit");
        }
        ids
    }
}

fn check_connection(
    reader: &mut Reader,
    path: &str,
    pair: [i64; 2],
    known: &BTreeMap<i64, PhysicalQudit>,
    previous: &mut BTreeSet<[i64; 2]>,
) {
    if pair[0] == pair[1] {
        reader.invalid(
            &format!("{path}.qudits"),
            "connection requires distinct qudits",
        );
    }
    for (i, id) in pair.into_iter().enumerate() {
        if !known.contains_key(&id) && !reader.rejected_qudits.contains(&id) {
            reader.invalid(
                &format!("{path}.qudits[{i}]"),
                "connection uses a missing qudit",
            );
        }
    }
    let mut key = pair;
    key.sort_unstable();
    if !previous.insert(key) {
        reader.invalid(&format!("{path}.qudits"), "duplicate connection");
    }
}

fn definition_name(name: &str) -> bool {
    let mut bytes = name.bytes();
    bytes
        .next()
        .is_some_and(|c| c.is_ascii_alphabetic() || c == b'_')
        && bytes.all(|c| c.is_ascii_alphanumeric() || matches!(c, b'_' | b'$' | b'.'))
}

fn bad_definition_name(reader: &mut Reader, path: &str) {
    reader.record(
        path,
        ProblemKind::Invalid,
        "is not a name of a definition",
        Some("a letter or _, then letters, digits, _, $ and ."),
    );
}

fn read_definitions(fields: &Map<String, Value>, reader: &mut Reader) -> BTreeMap<String, String> {
    let mut definitions = BTreeMap::new();
    let Some(block) = fields.get("calibrations") else {
        return definitions;
    };
    if !matches!(
        fields.get("format").and_then(Value::as_str),
        Some(CALIBRATION_FORMAT | BACKEND_FORMAT)
    ) {
        reader.record(
            "calibrations",
            ProblemKind::Invalid,
            "is read from system files of format cudaq-pulse.system/2 or /3",
            Some("state \"format\": \"cudaq-pulse.system/2\""),
        );
        return definitions;
    }
    let Some(block) = reader.object(block, "calibrations") else {
        return definitions;
    };
    reader.keys(block, "calibrations", &["format", "definitions"]);
    if block.get("format").and_then(Value::as_str) != Some("cudaq-pulse.calibrations/1") {
        reader.invalid(
            "calibrations.format",
            "unknown calibration definition format",
        );
    }
    let Some(data) = block.get("definitions").and_then(Value::as_object) else {
        reader.record(
            "calibrations.definitions",
            ProblemKind::Invalid,
            "must be a mapping",
            Some("map each definition's name to its Pulse MLIR text"),
        );
        return definitions;
    };
    for (name, value) in data {
        let path = format!("calibrations.definitions.{name}");
        if !definition_name(name) {
            bad_definition_name(reader, &path);
        } else if let Some(text) = value.as_str() {
            definitions.insert(name.clone(), text.into());
        } else if let Some(lines) = value
            .as_array()
            .and_then(|lines| lines.iter().map(Value::as_str).collect::<Option<Vec<_>>>())
        {
            definitions.insert(name.clone(), lines.join("\n"));
        } else {
            reader.invalid(&path, "definition must be MLIR text or lines of text");
        }
    }
    definitions
}

pub(super) fn check_definitions(
    definitions: &BTreeMap<String, String>,
    clock_ghz: f64,
) -> Result<(), SystemError> {
    if definitions.is_empty() {
        return Ok(());
    }
    let mut reader = Reader::default();
    for name in definitions.keys() {
        if !definition_name(name) {
            bad_definition_name(&mut reader, &format!("calibrations.definitions.{name}"));
        }
    }
    if !reader.problems.is_empty() {
        return Err(SystemError::Definition(reader.problems));
    }
    crate::check_abi().map_err(SystemError::Native)?;
    for (name, module) in definitions {
        let slice = |text: &str| sys::cqp_load_text {
            data: text.as_ptr().cast(),
            size: text.len(),
        };
        let input = sys::cqp_load_definition {
            name: slice(name),
            module: slice(module),
        };
        // SAFETY: Input and both byte slices are borrowed only for this call.
        let status = unsafe { sys::cqp_check_calibration_definition(&input, clock_ghz) };
        match crate::module::check_status(status) {
            Ok(()) => {}
            Err(crate::Error::Native(error)) if status == sys::CQP_ERR_INVALID_VALUE => {
                reader.invalid(
                    &format!("calibrations.definitions.{name}"),
                    &error
                        .message
                        .unwrap_or_else(|| "invalid calibration definition".into()),
                );
            }
            Err(error) => return Err(SystemError::Native(error)),
        }
    }
    if reader.problems.is_empty() {
        Ok(())
    } else {
        Err(SystemError::Definition(reader.problems))
    }
}

fn model_index(key: &str) -> Option<i64> {
    key.parse::<i64>()
        .ok()
        .filter(|&id| id >= 0 && id.to_string() == key)
}

fn same_frequency_kind(a: Frequency, b: Frequency) -> bool {
    std::mem::discriminant(&a) == std::mem::discriminant(&b)
}

fn legacy_peer_writer(value: Option<&Value>) -> bool {
    let Some(version) = value
        .and_then(Value::as_str)
        .and_then(|s| s.strip_prefix("cudaq-pulse "))
    else {
        return false;
    };
    let numbers: Vec<_> = version
        .split('.')
        .take(3)
        .map(|part| {
            let end = part
                .find(|c: char| !c.is_ascii_digit())
                .unwrap_or(part.len());
            part[..end].parse::<u32>().ok()
        })
        .collect();
    let [Some(major), Some(minor), Some(patch)] = numbers.as_slice() else {
        return false;
    };
    let release = (*major, *minor, *patch);
    (0, 0, 0) < release && release < (0, 1, 1)
}

fn calibration_reference(
    fields: &Map<String, Value>,
    reader: &mut Reader,
) -> Option<(&'static str, &'static str)> {
    let run = fields
        .get("measurement_run")
        .filter(|value| !value.is_null());
    let Some(calibration) = fields.get("calibration").filter(|value| !value.is_null()) else {
        if run.is_some() {
            reader.invalid(
                "measurement_run",
                "measurement_run is given without a calibration",
            );
        }
        return None;
    };
    let name = calibration.as_str()?;
    let (name, metadata) = super::target::registered_calibration(name)?;
    let Some(run) = run else {
        return Some((name, &metadata.default_run));
    };
    if let Some(run) = metadata
        .runs
        .iter()
        .find(|candidate| run.as_str() == Some(candidate))
    {
        return Some((name, run));
    }
    reader.invalid(
        "measurement_run",
        "this calibration has no measurement run of that name",
    );
    None
}

pub(super) fn read_drifted_qudit(
    input: &Value,
    carrier: i64,
) -> Result<PhysicalQudit, SystemError> {
    let mut reader = Reader::default();
    let qudit = reader.qudit(input, carrier as usize);
    match qudit {
        Some(qudit) if reader.problems.is_empty() => Ok(qudit),
        _ => Err(SystemError::Definition(reader.problems)),
    }
}

pub(super) fn read_dispersive(input: &Value) -> Result<DispersiveReadout, SystemError> {
    let mut reader = Reader::default();
    let readout = reader.readout(input, "readout");
    match readout {
        Some(readout) if reader.problems.is_empty() => Ok(readout),
        _ => Err(SystemError::Definition(reader.problems)),
    }
}

pub(super) fn read(input: &Value) -> Result<QuantumSystem, SystemError> {
    read_with_backends(input, &|_, _| false)
}

pub(super) fn read_with_backends(
    input: &Value,
    backend_given: &dyn Fn(&str, &str) -> bool,
) -> Result<QuantumSystem, SystemError> {
    read_definition(input, None, backend_given)
}

fn read_definition(
    input: &Value,
    preset: Option<CompileData>,
    backend_given: &dyn Fn(&str, &str) -> bool,
) -> Result<QuantumSystem, SystemError> {
    let mut reader = Reader::default();
    let Some(fields) = reader.object(input, "") else {
        return Err(SystemError::Definition(reader.problems));
    };
    reader.keys(fields, "", TOP);
    for field in REFUSED {
        if fields.contains_key(*field) {
            reader.unsupported(field, "system-file component uses Python target data");
        }
    }
    let format = fields
        .get("format")
        .and_then(Value::as_str)
        .unwrap_or(SYSTEM_FORMAT);
    match format {
        SYSTEM_FORMAT | CALIBRATION_FORMAT | BACKEND_FORMAT => {}
        _ => reader.invalid("format", "unknown system-file format"),
    }
    if fields
        .get("format")
        .is_some_and(|value| !value.is_null() && !value.is_string())
    {
        reader.invalid("format", "the system format must be a string");
    }
    let name = if let Some(name) = fields.get("name").and_then(Value::as_str) {
        name.to_owned()
    } else {
        reader.record(
            "name",
            ProblemKind::Invalid,
            "is missing or is not a label",
            Some("give the quantum system's name"),
        );
        String::new()
    };
    if !fields.contains_key("qudits") {
        let calibration = calibration_reference(fields, &mut reader);
        if !reader.problems.is_empty() {
            return Err(SystemError::Definition(reader.problems));
        }
        if fields.keys().all(|key| {
            matches!(
                key.as_str(),
                "name" | "format" | "written_by" | "layout" | "calibration" | "measurement_run"
            )
        }) {
            if let Some(preset) = super::target::registered(&name) {
                let mut target =
                    crate::Target::from_json(preset.target).map_err(SystemError::Target)?;
                target.set_unit_warning_carriers(preset.frame_frequencies.iter().copied());
                let mut description = preset.description.clone();
                let layout = fields.get("layout").filter(|layout| !layout.is_null());
                if let Some(layout) = layout {
                    description["layout"] = layout.clone();
                }
                if let Some(value) = fields.get("written_by") {
                    description["written_by"] = value.clone();
                }
                if calibration.is_none() {
                    for key in ["calibration", "measurement_run"] {
                        if let Some(value) = fields.get(key) {
                            description[key] = value.clone();
                        }
                    }
                }
                let calibration = calibration
                    .map(|(name, run)| RegisteredMeasurement::new(name, run, true))
                    .or_else(|| {
                        if name == "transmon_surface17"
                            && fields.get("calibration").is_none_or(Value::is_null)
                        {
                            let (name, metadata) = super::target::registered_calibration(&name)?;
                            Some(RegisteredMeasurement::new(
                                name,
                                &metadata.default_run,
                                false,
                            ))
                        } else {
                            None
                        }
                    });
                return read_definition(
                    &description,
                    Some(CompileData::Registered {
                        target: Box::new(target),
                        layout_explicit: layout.is_some(),
                        calibration,
                    }),
                    backend_given,
                );
            }
        }
        reader.unsupported(
            "name",
            "the registered system or its overrides require a Python target",
        );
        return Err(SystemError::Definition(reader.problems));
    }
    if let Some(value) = fields.get("clock_ghz") {
        let description_rejects = match value {
            Value::Bool(b) => !b,
            Value::Number(n) => n.as_f64().is_some_and(|f| f <= 0.0),
            _ => true,
        };
        if description_rejects && fields.contains_key("name") {
            reader.invalid("name", "the description has an invalid program clock");
        }
    }
    let declared = fields
        .get("clock_ghz")
        .filter(|value| !value.is_null())
        .and_then(|value| {
            let frequency = reader.number(value, "clock_ghz")?;
            if frequency <= 0.0 {
                reader.invalid("clock_ghz", "program clock must be positive");
                None
            } else {
                Some(frequency)
            }
        });
    let model = reader.model(fields.get("model"));
    let mut qudits = BTreeMap::new();
    let mut positions = BTreeMap::new();
    let mut labels = BTreeMap::new();
    let mut first_frequency = None;
    let mut different = false;
    for (i, item) in reader.list(&fields["qudits"], "qudits").iter().enumerate() {
        if let Some(qudit) = reader.qudit(item, i) {
            if let Some(first) = first_frequency {
                if !different && !same_frequency_kind(first, qudit.frequency) {
                    reader.record(
                        &format!("qudits[{i}].frequency_hz"), ProblemKind::Invalid,
                        "qudits give frequencies in more than one way",
                        Some("give every qudit its 0-1 frequency, every qudit an Offset from one shared reference, or None to all of them"),
                    );
                    different = true;
                }
            } else {
                first_frequency = Some(qudit.frequency);
            }
            if !qudit.label.is_empty() && labels.insert(qudit.label.clone(), i).is_some() {
                reader.invalid(&format!("qudits[{i}].label"), "duplicate label");
            }
            positions.insert(qudit.index, i);
            qudits.insert(qudit.index, qudit);
        }
    }
    let mut couplings = Vec::new();
    let mut previous = BTreeSet::new();
    if let Some(values) = fields.get("couplings") {
        for (i, item) in reader.list(values, "couplings").iter().enumerate() {
            if let Some(Connection {
                path,
                qudits: pair,
                strength: strength_hz,
                fields: row,
            }) = reader.connection(item, i, false)
            {
                check_connection(&mut reader, &path, pair, &qudits, &mut previous);
                let calibrations = reader.calibrations(
                    row.get("calibrations"),
                    &format!("{path}.calibrations"),
                    true,
                );
                couplings.push(Coupling {
                    qudits: pair,
                    strength_hz,
                    calibrations,
                });
            }
        }
    }
    reader.check_cat_pairs(&model, &qudits, &couplings);
    let mut residual_zz = Vec::new();
    previous.clear();
    if let Some(values) = fields.get("residual_zz") {
        for (i, item) in reader.list(values, "residual_zz").iter().enumerate() {
            if let Some(Connection {
                path,
                qudits: pair,
                strength: rate,
                fields: row,
            }) = reader.connection(item, i, true)
            {
                check_connection(&mut reader, &path, pair, &qudits, &mut previous);
                let levels = row.get("levels").filter(|v| !v.is_null()).and_then(|v| {
                    let result = self::pair(v).and_then(|[a, b]| {
                        Some([usize::try_from(a).ok()?, usize::try_from(b).ok()?])
                    });
                    if result.is_none() {
                        reader.invalid(&format!("{path}.levels"), "invalid residual ZZ levels");
                    }
                    result
                });
                if let Some(rate_hz) = rate {
                    residual_zz.push(ResidualZZ {
                        qudits: pair,
                        rate_hz,
                        levels,
                    });
                }
            }
        }
    }
    let own = first_frequency == Some(Frequency::OwnCarrier) && !different;
    if own && !couplings.is_empty() {
        reader.record(
            "couplings", ProblemKind::Invalid, "exchange couplings need stated carrier frequencies",
            Some("give the qudits their frequencies, or state the interaction as a number: residual_zz=[ResidualZZ((a, b), rate_hz=...)]"),
        );
    }
    if !different {
        for (&id, row) in &qudits {
            if let (Some(first), Some(readout)) = (
                first_frequency,
                row.readout.as_ref().and_then(|r| r.frequency),
            ) {
                if !same_frequency_kind(first, readout) {
                    reader.invalid(
                        &format!("qudits[{}].readout.frequency_hz", positions[&id]),
                        "readout frequency has a different reference",
                    );
                }
            }
        }
    }
    let layout = reader.layout(fields.get("layout"), &qudits);
    let geometry = reader.site_geometry(fields, &positions, &mut qudits);
    let readout_crosstalk = reader.readout_crosstalk(fields.get("readout_crosstalk"), &qudits);
    let dress = match fields.get("frames") {
        None => true,
        Some(value) if value.as_str() == Some("dressed") => true,
        Some(value) if value.as_str() == Some("bare") => false,
        Some(_) => {
            reader.invalid("frames", "must be dressed or bare");
            true
        }
    };
    let (control_system, clock_ghz) = reader.control(
        fields.get("control_system"),
        declared,
        &qudits,
        backend_given,
    );
    if legacy_peer_writer(fields.get("written_by"))
        && control_system
            .as_ref()
            .and_then(|v| v["controllers"].as_array())
            .and_then(|rows| rows.first())
            .and_then(|row| row["peer_latency_cycles"].as_i64())
            == Some(0)
    {
        reader.legacy("control_system.controllers[0].peer_latency_cycles");
    }
    let definitions = read_definitions(fields, &mut reader);
    if !reader.problems.is_empty() {
        return Err(SystemError::Definition(reader.problems));
    }
    check_definitions(&definitions, clock_ghz)?;
    let source_calibration = MeasurementCalibration::for_system(fields)?
        .map(|calibration| SourceCalibration::apply(calibration, &mut qudits, &mut couplings))
        .transpose()?
        .map(Arc::new);
    let compile_data = match preset {
        Some(CompileData::Registered {
            mut target,
            layout_explicit,
            calibration,
        }) => {
            if target.layout() != layout {
                target.replace_layout(&layout);
            }
            CompileData::Registered {
                target,
                layout_explicit,
                calibration,
            }
        }
        _ => CompileData::Inline(derive_spectrum(&model, &qudits, &couplings, dress)?),
    };
    let link_order = control_system
        .as_ref()
        .and_then(|value| value["links"].as_object())
        .map(|links| links.keys().cloned().collect())
        .unwrap_or_default();
    let mut system = QuantumSystem {
        name,
        model,
        qudits,
        layout,
        geometry,
        couplings,
        residual_zz,
        readout_crosstalk,
        dress,
        clock_ghz,
        attribution: fields
            .get("attribution")
            .and_then(Value::as_str)
            .unwrap_or("")
            .into(),
        written_by: fields
            .get("written_by")
            .and_then(Value::as_str)
            .map(str::to_owned),
        control_system,
        link_order,
        definitions,
        source_calibration,
        rabi_responses: Default::default(),
        compile_data,
    };
    let calibrated = match &system.compile_data {
        CompileData::Registered { target, .. } => {
            super::target::registered_measurements(&system, target)?
        }
        CompileData::Inline(_) => None,
    };
    if let (Some(calibrated), CompileData::Registered { target, .. }) =
        (calibrated, &mut system.compile_data)
    {
        **target = calibrated;
    }
    Ok(system)
}
