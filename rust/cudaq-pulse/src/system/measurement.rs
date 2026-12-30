// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{
    collections::BTreeMap,
    fmt::Write,
    fs,
    path::Path,
    sync::{Arc, LazyLock, OnceLock},
};

use blake2::{Blake2b, Digest, digest::consts::U16};
use serde_json::{Map, Value, json};

use super::{
    Calibration, Coupling, PhysicalQudit, Problem, ProblemKind, SystemError, dressing,
    tuning::{ChargeCoupledPair, FluxTuning, TransmonCircuit},
};
use crate::formatting::PythonString;

/// A run selected from a calibration document and its published values.
#[derive(Clone, Debug)]
#[doc = include_str!("../python_links/system/MeasurementCalibration.md")]
pub struct MeasurementCalibration {
    name: String,
    run: String,
    document: Arc<Value>,
    shipped: bool,
    fingerprint: OnceLock<String>,
}

impl MeasurementCalibration {
    /// Select a named run from an inline calibration document.
    /// An omitted run selects the document's default.
    pub fn from_dict(
        data: &Value,
        name: &str,
        measurement_run: Option<&str>,
    ) -> Result<Self, SystemError> {
        if !data.is_object() {
            return Err(invalid("calibration", "the data must be a mapping"));
        }
        Self::select_run(
            name.into(),
            data.clone(),
            false,
            measurement_run,
            "calibration",
        )
    }

    /// Load a shipped calibration name or a path to a calibration document.
    /// The default source is `transmon_surface17`.
    #[doc = include_str!("../python_links/system/MeasurementCalibration/load.md")]
    pub fn load(source: Option<&Path>, measurement_run: Option<&str>) -> Result<Self, SystemError> {
        let (name, document, shipped) =
            Self::read_source(source.unwrap_or_else(|| Path::new("transmon_surface17")))?;
        Self::select_run(name, document, shipped, measurement_run, "measurement_run")
    }

    /// The shipped name, file stem, or inline calibration name.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Identifier of the measurement run selected from the calibration document.
    pub fn measurement_run(&self) -> &str {
        &self.run
    }

    /// The content identity of the calibration document and selected run.
    #[doc = include_str!("../python_links/system/MeasurementCalibration/fingerprint.md")]
    pub fn fingerprint(&self) -> &str {
        self.fingerprint.get_or_init(|| {
            let mut content = String::new();
            write_fingerprint_json(&self.document, &mut content);
            content.push_str(&self.run);
            let digest = Blake2b::<U16>::digest(content.as_bytes());
            let mut hex = String::with_capacity(digest.len() * 2);
            for byte in digest {
                write!(hex, "{byte:02x}").expect("writing to a String");
            }
            hex
        })
    }

    /// The name of the quantum system in the calibration schema, when present.
    #[doc = include_str!("../python_links/system/MeasurementCalibration/quantum_system.md")]
    pub fn quantum_system(&self) -> Option<&str> {
        self.document["_schema"]["quantum_system"].as_str()
    }

    /// Labels of qudits with calibrated flux circuits, in file order.
    #[doc = include_str!("../python_links/system/MeasurementCalibration/flux_qudits.md")]
    pub fn flux_qudits(&self) -> impl Iterator<Item = &str> {
        self.document["qudits"]
            .as_object()
            .into_iter()
            .flatten()
            .filter_map(|(name, qudit)| {
                (qudit["flux_quanta_capable"].as_bool() == Some(true)).then_some(name.as_str())
            })
    }

    /// Coupled-pair labels in file order, with the auxiliary label first.
    #[doc = include_str!("../python_links/system/MeasurementCalibration/pairs.md")]
    pub fn pairs(&self) -> impl Iterator<Item = &str> {
        self.document["coupling"]["charge_coupling_g_c"]["idle_exchange"]
            .as_object()
            .into_iter()
            .flatten()
            .map(|(name, _)| name.as_str())
    }

    /// The asymmetric-SQUID circuit fitted for a flux-tunable qudit.
    #[doc = include_str!("../python_links/system/MeasurementCalibration/circuit.md")]
    pub fn circuit(&self, qudit: &str) -> Result<TransmonCircuit, SystemError> {
        let circuit = self.circuit_parameters(qudit)?;
        TransmonCircuit::new(circuit.ec_hz, circuit.ej_max_hz, circuit.asymmetry, qudit)
            .map_err(|error| invalid("calibration", error.to_string()))
    }

    /// The system-wide charge coupling for a measured pair, in hertz.
    #[doc = include_str!("../python_links/system/MeasurementCalibration/charge_coupling_hz.md")]
    pub fn charge_coupling_hz(&self, pair: &str) -> Result<f64, SystemError> {
        let couplings = &self.document["coupling"]["charge_coupling_g_c"];
        if couplings["idle_exchange"].get(pair).is_none() {
            return Err(invalid(
                "calibration",
                format!(
                    "calibration {} has no coupling for pair {}",
                    PythonString(&self.name),
                    PythonString(pair),
                ),
            ));
        }
        let used = couplings["used"]
            .as_str()
            .ok_or_else(|| invalid("calibration", "the fitted charge coupling is missing"))?;
        number(&couplings[used])
    }

    /// Construct the calibrated pair in `(data, auxiliary)` order.
    /// An omitted level count retains five levels per circuit.
    #[doc = include_str!("../python_links/system/MeasurementCalibration/pair.md")]
    pub fn pair(
        &self,
        pair: &str,
        level_count: Option<usize>,
    ) -> Result<ChargeCoupledPair, SystemError> {
        let coupling = self.charge_coupling_hz(pair)?;
        let (auxiliary, data) = pair_names(pair)?;
        ChargeCoupledPair::new(
            self.circuit(data)?,
            self.circuit(auxiliary)?,
            coupling,
            level_count.unwrap_or(5),
        )
        .map_err(|error| invalid("calibration", error.to_string()))
    }

    /// The full provenance record at a path such as `["qudits", "D4", "ec"]`.
    #[doc = include_str!("../python_links/system/MeasurementCalibration/entry.md")]
    pub fn entry(&self, path: &[&str]) -> Option<&Map<String, Value>> {
        let mut node = self.document.as_ref();
        for key in path {
            node = node.get(key)?;
        }
        node.as_object()
            .filter(|fields| fields.contains_key("value"))
    }

    /// The measured value, with its JSON type preserved.
    #[doc = include_str!("../python_links/system/MeasurementCalibration/value.md")]
    pub fn value(&self, path: &[&str]) -> Option<&Value> {
        self.entry(path)?.get("value")
    }

    #[doc = include_str!("../python_links/system/MeasurementCalibration/measurement_runs.md")]
    pub fn measurement_runs(&self) -> &Map<String, Value> {
        self.document["measurement_runs"]
            .as_object()
            .expect("validated measurement runs")
    }

    /// Flux-induced frequency change from the calibrated idle point, in Hz.
    #[doc = include_str!("../python_links/system/MeasurementCalibration/detuning_for_flux.md")]
    pub fn detuning_for_flux(&self, qudit: &str, flux: f64) -> Result<f64, SystemError> {
        require_finite("flux", flux)?;
        let circuit = self.circuit_parameters(qudit)?;
        let idle = self.idle_flux(qudit)?;
        Ok(circuit.transition(flux)?.0 - circuit.transition(idle)?.0)
    }

    /// Flux in quanta, between the two sweet spots, for a detuning in Hz.
    #[doc = include_str!("../python_links/system/MeasurementCalibration/flux_for_detuning.md")]
    pub fn flux_for_detuning(&self, qudit: &str, detuning_hz: f64) -> Result<f64, SystemError> {
        require_finite("detuning_hz", detuning_hz)?;
        let circuit = self.circuit_parameters(qudit)?;
        let idle = self.idle_flux(qudit)?;
        circuit.flux_for(circuit.transition(idle)?.0 + detuning_hz)
    }

    /// The 0-1 exchange of a pair, using its idle points for omitted frequencies.
    #[doc = include_str!("../python_links/system/MeasurementCalibration/exchange_hz.md")]
    pub fn exchange_hz<A: Into<Option<f64>>, D: Into<Option<f64>>>(
        &self,
        pair: &str,
        auxiliary_hz: A,
        data_hz: D,
    ) -> Result<f64, SystemError> {
        let auxiliary_hz = auxiliary_hz.into();
        let data_hz = data_hz.into();
        if let Some(hz) = auxiliary_hz {
            require_finite("auxiliary_hz", hz)?;
        }
        if let Some(hz) = data_hz {
            require_finite("data_hz", hz)?;
        }
        let coupling = self.charge_coupling_hz(pair)?;
        let (auxiliary, data) = pair_names(pair)?;
        self.exchange(auxiliary, data, coupling, auxiliary_hz, data_hz)
    }

    /// The static ZZ of a charge-coupled pair at its calibrated idle points.
    #[doc = include_str!("../python_links/system/MeasurementCalibration/idle_zz_hz.md")]
    pub fn idle_zz_hz(&self, pair: &str) -> Result<f64, SystemError> {
        let coupling = self.charge_coupling_hz(pair)?;
        let (auxiliary, data) = pair_names(pair)?;
        let auxiliary_circuit = self.circuit_parameters(auxiliary)?;
        let data_circuit = self.circuit_parameters(data)?;
        let auxiliary_ej = auxiliary_circuit.josephson_energy(self.idle_flux(auxiliary)?);
        let data_ej = data_circuit.josephson_energy(self.idle_flux(data)?);
        dressing::transmon_idle_zz(
            (data_circuit.ec_hz, data_ej),
            (auxiliary_circuit.ec_hz, auxiliary_ej),
            coupling,
        )
        .map_err(|error| invalid("calibration", error.to_string()))
    }

    pub(super) fn has_flux_qudit(&self, qudit: &str) -> bool {
        self.document["qudits"][qudit]["flux_quanta_capable"].as_bool() == Some(true)
    }

    fn replaces_tuning(&self, qudit: &str) -> bool {
        let gates = &self.document["single_qubit_gates"];
        self.has_flux_qudit(qudit)
            || (!self.document["qudits"][qudit].is_null()
                && (gates["x"].get(qudit).is_some() || gates["x12"].get(qudit).is_some()))
    }

    pub(super) fn is_shipped(&self) -> bool {
        self.shipped
    }

    fn flux_tuning(&self, label: &str) -> Result<FluxTuning, SystemError> {
        let circuit = self.circuit_parameters(label)?;
        let name = if self.shipped {
            format!("{} calibration", self.name)
        } else {
            "calibration".into()
        };
        FluxTuning::new(
            circuit.ec_hz,
            circuit.ej_max_hz,
            circuit.asymmetry,
            self.idle_flux(label)?,
            format!("{name}, qudits.{label}: ec, ej_max, asymmetry_d, sweet_spot_idle"),
        )
        .map_err(|error| invalid("calibration", error.to_string()))
    }

    pub(super) fn fitted_charge_coupling(&self, a: &str, b: &str) -> Option<f64> {
        if !self.has_flux_qudit(a) || !self.has_flux_qudit(b) {
            return None;
        }
        self.charge_coupling_hz(&format!("{a}-{b}"))
            .or_else(|_| self.charge_coupling_hz(&format!("{b}-{a}")))
            .ok()
    }

    fn circuit_parameters(&self, qudit: &str) -> Result<Circuit, SystemError> {
        if !self.has_flux_qudit(qudit) {
            return Err(invalid(
                "calibration",
                format!("no calibrated circuit for qudit {qudit:?}"),
            ));
        }
        let parameters = &self.document["qudits"][qudit];
        Ok(Circuit {
            ec_hz: number(&parameters["ec"])?,
            ej_max_hz: number(&parameters["ej_max"])?,
            asymmetry: number(&parameters["asymmetry_d"])?,
        })
    }

    /// Flux in flux quanta at the qudit's calibrated idle sweet spot.
    #[doc = include_str!("../python_links/system/MeasurementCalibration/idle_flux.md")]
    pub fn idle_flux(&self, qudit: &str) -> Result<f64, SystemError> {
        let entry = self.document["qudits"].get(qudit).ok_or_else(|| {
            invalid(
                "calibration",
                format!(
                    "calibration {} has no idle flux for qudit {}",
                    PythonString(&self.name),
                    PythonString(qudit),
                ),
            )
        })?;
        match entry["sweet_spot_idle"].as_str() {
            Some("upper") => Ok(0.0),
            Some("lower") => Ok(0.5),
            _ => Err(invalid(
                "calibration",
                format!("qudit {qudit:?} has no calibrated idle sweet spot"),
            )),
        }
    }

    fn exchange(
        &self,
        auxiliary: &str,
        data: &str,
        charge_coupling: f64,
        auxiliary_hz: Option<f64>,
        data_hz: Option<f64>,
    ) -> Result<f64, SystemError> {
        let circuit_a = self.circuit_parameters(auxiliary)?;
        let circuit_b = self.circuit_parameters(data)?;
        let flux_a = match auxiliary_hz {
            Some(hz) => circuit_a.flux_for(hz)?,
            None => self.idle_flux(auxiliary)?,
        };
        let flux_b = match data_hz {
            Some(hz) => circuit_b.flux_for(hz)?,
            None => self.idle_flux(data)?,
        };
        let (_, a) = circuit_a.transition(flux_a)?;
        let (_, b) = circuit_b.transition(flux_b)?;
        Ok(charge_coupling * b * a)
    }

    pub(super) fn file_value(&self) -> Value {
        if self.shipped {
            json!(self.name)
        } else {
            self.document.as_ref().clone()
        }
    }

    pub(super) fn for_system(fields: &Map<String, Value>) -> Result<Option<Self>, SystemError> {
        let run = fields.get("measurement_run").filter(|run| !run.is_null());
        let Some(calibration) = fields.get("calibration").filter(|value| !value.is_null()) else {
            return if run.is_some() {
                Err(invalid(
                    "measurement_run",
                    "measurement_run is given without a calibration",
                ))
            } else {
                Ok(None)
            };
        };
        let (name, document, shipped) = match calibration {
            Value::Object(_) => ("inline".into(), calibration.clone(), false),
            Value::String(source) => Self::read_source(Path::new(source))?,
            _ => {
                return Err(invalid(
                    "calibration",
                    "must be a calibration name, file path, or mapping",
                ));
            }
        };
        let error_path = if calibration.is_object() {
            "calibration"
        } else {
            "measurement_run"
        };
        let requested = run
            .map(|value| {
                value.as_str().ok_or_else(|| {
                    invalid(
                        error_path,
                        "the calibration has no measurement run of that name",
                    )
                })
            })
            .transpose()?;
        Self::select_run(name, document, shipped, requested, error_path).map(Some)
    }

    fn read_source(source: &Path) -> Result<(String, Value, bool), SystemError> {
        if let Some(name) = source
            .to_str()
            .filter(|name| super::target::registered_calibration(name).is_some())
        {
            let data = match name {
                "transmon_surface17" => include_str!(concat!(
                    env!("CARGO_MANIFEST_DIR"),
                    "/../../core/frontend/cudaq_pulse/quantum_systems/calibrations/transmon_surface17.json"
                )),
                _ => {
                    return Err(invalid(
                        "calibration",
                        "shipped calibration data is unavailable",
                    ));
                }
            };
            let document = serde_json::from_str(data).map_err(SystemError::Json)?;
            return Ok((name.into(), document, true));
        }
        let name = source.file_stem().unwrap_or(source.as_os_str());
        let bytes = fs::read(source)
            .map_err(|error| invalid("calibration", format!("cannot read {source:?}: {error}")))?;
        let document = serde_json::from_slice(&bytes)
            .map_err(|error| invalid("calibration", format!("cannot parse {source:?}: {error}")))?;
        Ok((name.to_string_lossy().into_owned(), document, false))
    }

    fn select_run(
        name: String,
        document: Value,
        shipped: bool,
        requested: Option<&str>,
        error_path: &str,
    ) -> Result<Self, SystemError> {
        let Some(runs) = document.get("measurement_runs").and_then(Value::as_object) else {
            return Err(invalid(
                "calibration",
                "the document must name its measurement runs",
            ));
        };
        let Some(run) = requested
            .or_else(|| document["_schema"]["default_measurement_run"].as_str())
            .filter(|run| runs.contains_key(*run))
        else {
            return Err(invalid(
                error_path,
                "the calibration has no measurement run of that name",
            ));
        };
        Ok(Self {
            name,
            run: run.into(),
            document: Arc::new(document),
            shipped,
            fingerprint: OnceLock::new(),
        })
    }

    fn apply_qudit(&self, qudit: &mut PhysicalQudit) -> Result<(), SystemError> {
        let label = &qudit.label;
        let data = self.document.as_ref();
        let circuit = &data["qudits"][label];
        if circuit.is_null() {
            return Ok(());
        }

        let gates = &data["single_qubit_gates"];
        if let Some(x) = gates["x"].get(label) {
            let beta_ns = number(&x["beta"])? * 1e9;
            for pulse in &mut qudit.calibrations {
                if pulse.transition.is_none() && pulse.fields.contains_key("beta_ns") {
                    pulse.fields.insert("beta_ns".into(), json!(beta_ns));
                }
            }
        }
        if let Some(x12) = gates["x12"].get(label) {
            let duration_ns = number(&gates["x12"]["duration"])? * 1e9;
            let sigma_ns = number(&gates["x12"]["sigma"])? * 1e9;
            let amplitude = number(&x12["amplitude"])? * 1e-9;
            let beta_ns = number(&x12["beta"])? * 1e9;
            if duration_ns <= 0.0 || sigma_ns <= 0.0 {
                return Err(invalid(
                    "calibration",
                    "calibrated 1-2 pulse lengths must be positive",
                ));
            }
            let fields = Map::from_iter([
                ("duration_ns".into(), json!(duration_ns)),
                ("sigma_ns".into(), json!(sigma_ns)),
                ("amplitude".into(), json!(amplitude)),
                ("beta_ns".into(), json!(beta_ns)),
                ("phase_rad".into(), json!(0.0)),
            ]);
            let pulse = Calibration {
                gate: "x".into(),
                transition: Some([1, 2]),
                fields,
            };
            if let Some(existing) = qudit
                .calibrations
                .iter_mut()
                .find(|row| row.gate == "x" && row.transition == Some([1, 2]))
            {
                *existing = pulse;
            } else {
                qudit.calibrations.push(pulse);
            }
        }

        if let Some(assignment) = data["readout"]["assignment"].get(label)
            && let Some(readout) = qudit.readout.as_mut()
        {
            let e01 = number(&assignment["error_0to1"])?;
            let e10 = number(&assignment["error_1to0"])?;
            if !(0.0..=1.0).contains(&e01) || !(0.0..=1.0).contains(&e10) {
                return Err(invalid(
                    "calibration",
                    "assignment errors must be in [0, 1]",
                ));
            }
            let confusion = if e01 == 0.0 && e10 == 0.0 {
                Value::Null
            } else {
                json!([[1.0 - e01, e01], [e10, 1.0 - e10]])
            };
            readout.fields.insert("confusion".into(), confusion);
        }
        Ok(())
    }

    fn apply_coupling(
        &self,
        qudits: &BTreeMap<i64, PhysicalQudit>,
        coupling: &mut Coupling,
    ) -> Result<(), SystemError> {
        let [a, b] = coupling.qudits.map(|index| &qudits[&index]);
        let entries = &self.document["coupling"]["charge_coupling_g_c"]["idle_exchange"];
        for (first, second) in [(a, b), (b, a)] {
            let name = format!("{}-{}", first.label, second.label);
            let Some(entry) = entries.get(&name) else {
                continue;
            };
            let stored = entry["idle_frequencies_hz"]
                .as_array()
                .filter(|freqs| freqs.len() == 2);
            let here = [
                first.frequency.compiler_hz(),
                second.frequency.compiler_hz(),
            ];
            let at_idle = stored.is_some_and(|stored| {
                stored.iter().zip(here).all(|(stored, here)| {
                    stored
                        .as_f64()
                        .is_some_and(|stored| (stored - here).abs() < 1e3)
                })
            });
            let strength_hz = if at_idle {
                number(entry)?
            } else {
                self.exchange(
                    &first.label,
                    &second.label,
                    self.charge_coupling_hz(&name)?,
                    Some(here[0]),
                    Some(here[1]),
                )?
            };
            coupling.strength_hz = Some(strength_hz);
            break;
        }
        Ok(())
    }
}

fn write_fingerprint_json(value: &Value, out: &mut String) {
    match value {
        Value::Object(fields) => {
            let mut fields = fields.iter().collect::<Vec<_>>();
            fields.sort_unstable_by(|left, right| left.0.cmp(right.0));
            out.push('{');
            for (index, (name, value)) in fields.into_iter().enumerate() {
                if index != 0 {
                    out.push_str(", ");
                }
                write_fingerprint_string(name, out);
                out.push_str(": ");
                write_fingerprint_json(value, out);
            }
            out.push('}');
        }
        Value::Array(values) => {
            out.push('[');
            for (index, value) in values.iter().enumerate() {
                if index != 0 {
                    out.push_str(", ");
                }
                write_fingerprint_json(value, out);
            }
            out.push(']');
        }
        Value::String(value) => write_fingerprint_string(value, out),
        Value::Number(value) if value.as_str().contains(['.', 'e', 'E']) => {
            let number = value.as_str().parse::<f64>().expect("JSON number");
            if number.is_finite() {
                crate::formatting::write_python_float(number, out);
            } else if number.is_sign_negative() {
                out.push_str("-Infinity");
            } else {
                out.push_str("Infinity");
            }
        }
        Value::Number(value) if value.as_str() == "-0" => out.push('0'),
        Value::Number(value) => out.push_str(value.as_str()),
        Value::Bool(value) => out.push_str(if *value { "true" } else { "false" }),
        Value::Null => out.push_str("null"),
    }
}

fn write_fingerprint_string(value: &str, out: &mut String) {
    let escaped = serde_json::to_string(value).expect("JSON string");
    for unit in escaped.encode_utf16() {
        if unit < 0x7f {
            out.push(char::from(unit as u8));
        } else {
            write!(out, "\\u{unit:04x}").expect("writing to a String");
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub(super) struct Circuit {
    pub(super) ec_hz: f64,
    pub(super) ej_max_hz: f64,
    pub(super) asymmetry: f64,
}

impl Circuit {
    pub(super) fn josephson_energy(&self, flux: f64) -> f64 {
        let x = std::f64::consts::PI * flux;
        self.ej_max_hz * (x.cos().powi(2) + self.asymmetry.powi(2) * x.sin().powi(2)).sqrt()
    }

    fn transition(&self, flux: f64) -> Result<(f64, f64), SystemError> {
        self.raw_transition(flux)
            .map_err(|error| invalid("calibration", error.to_string()))
    }

    fn flux_for(&self, frequency_hz: f64) -> Result<f64, SystemError> {
        self.invert_frequency(frequency_hz)
            .map_err(|error| invalid("calibration", error.to_string()))?
            .ok_or_else(|| {
                invalid(
                    "calibration",
                    "the requested frequency is outside the calibrated tuning range",
                )
            })
    }

    pub(super) fn raw_transition(&self, flux: f64) -> Result<(f64, f64), dressing::SpectrumError> {
        dressing::transmon_transition(self.ec_hz, self.josephson_energy(flux))
    }

    pub(super) fn invert_frequency(
        &self,
        frequency_hz: f64,
    ) -> Result<Option<f64>, dressing::SpectrumError> {
        invert_flux(|flux| Ok(self.raw_transition(flux)?.0), frequency_hz, 1e-9)
    }
}

pub(super) fn invert_flux<E>(
    frequency: impl Fn(f64) -> Result<f64, E>,
    frequency_hz: f64,
    tolerance: f64,
) -> Result<Option<f64>, E> {
    let (mut low, mut high) = (0.0, 0.5);
    let f_low = frequency(low)?;
    let f_high = frequency(high)?;
    for (flux, edge) in [(low, f_low), (high, f_high)] {
        if (frequency_hz - edge).abs() < 1.0 {
            return Ok(Some(flux));
        }
    }
    if !(f_low.min(f_high)..=f_low.max(f_high)).contains(&frequency_hz) {
        return Ok(None);
    }
    while high - low > tolerance {
        let mid = 0.5 * (low + high);
        if mid == low || mid == high {
            break;
        }
        if (frequency(mid)? - frequency_hz) * (f_low - frequency_hz) > 0.0 {
            low = mid;
        } else {
            high = mid;
        }
    }
    Ok(Some(0.5 * (low + high)))
}

#[derive(Clone, Debug)]
pub(super) struct RegisteredMeasurement {
    pub name: &'static str,
    pub run: &'static str,
    pub explicit: bool,
    loaded: OnceLock<MeasurementCalibration>,
}

impl RegisteredMeasurement {
    pub fn new(name: &'static str, run: &'static str, explicit: bool) -> Self {
        Self {
            name,
            run,
            explicit,
            loaded: OnceLock::new(),
        }
    }

    pub fn get(&self) -> &MeasurementCalibration {
        self.loaded.get_or_init(|| {
            let fields = Map::from_iter([
                ("calibration".into(), json!(self.name)),
                ("measurement_run".into(), json!(self.run)),
            ]);
            MeasurementCalibration::for_system(&fields)
                .expect("published measurement calibration is valid")
                .expect("published measurement calibration is present")
        })
    }
}

pub(super) struct SourceCalibration {
    pub calibration: MeasurementCalibration,
    pub qudits: BTreeMap<i64, PhysicalQudit>,
    pub couplings: Vec<Coupling>,
    // Pulse-only calibration drops an inherited circuit for the same qudit.
    pub tunings: BTreeMap<i64, Option<FluxTuning>>,
}

impl SourceCalibration {
    pub(super) fn apply(
        calibration: MeasurementCalibration,
        qudits: &mut BTreeMap<i64, PhysicalQudit>,
        couplings: &mut [Coupling],
    ) -> Result<Self, SystemError> {
        let mut source = Self {
            calibration,
            qudits: qudits.clone(),
            couplings: couplings.to_vec(),
            tunings: BTreeMap::new(),
        };
        for (&carrier, qudit) in &mut *qudits {
            let calibration = &source.calibration;
            calibration.apply_qudit(qudit)?;
            if calibration.replaces_tuning(&qudit.label) {
                let tuning = calibration
                    .has_flux_qudit(&qudit.label)
                    .then(|| calibration.flux_tuning(&qudit.label))
                    .transpose()?;
                source.tunings.insert(carrier, tuning);
            }
        }
        for coupling in couplings {
            source.calibration.apply_coupling(qudits, coupling)?;
        }
        Ok(source)
    }
}

pub(super) fn surface17_measurement() -> &'static MeasurementCalibration {
    static CALIBRATION: LazyLock<MeasurementCalibration> = LazyLock::new(|| {
        MeasurementCalibration::load(None, None).expect("shipped Surface17 calibration is valid")
    });
    &CALIBRATION
}

pub(super) fn surface17_flux_tuning(label: &str) -> Option<&'static FluxTuning> {
    static TUNINGS: LazyLock<BTreeMap<&'static str, FluxTuning>> = LazyLock::new(|| {
        let calibration = surface17_measurement();
        calibration
            .flux_qudits()
            .map(|label| {
                let tuning = calibration
                    .flux_tuning(label)
                    .expect("shipped Surface17 tuning is valid");
                (label, tuning)
            })
            .collect()
    });
    TUNINGS.get(label)
}

fn pair_names(pair: &str) -> Result<(&str, &str), SystemError> {
    pair.split_once('-').ok_or_else(|| {
        invalid(
            "calibration",
            "a calibrated pair must name its auxiliary and data qudits",
        )
    })
}

fn number(entry: &Value) -> Result<f64, SystemError> {
    entry["value"]
        .as_f64()
        .filter(|value| value.is_finite())
        .ok_or_else(|| {
            invalid(
                "calibration",
                "a calibrated measurement must be a finite number",
            )
        })
}

fn require_finite(path: &str, value: f64) -> Result<(), SystemError> {
    if value.is_finite() {
        Ok(())
    } else {
        Err(invalid(
            path,
            format!("must be a finite number, got {value}"),
        ))
    }
}

fn invalid(path: &str, message: impl Into<String>) -> SystemError {
    SystemError::Definition(vec![Problem {
        path: path.into(),
        kind: ProblemKind::Invalid,
        message: message.into(),
        value: None,
        fix: None,
    }])
}
