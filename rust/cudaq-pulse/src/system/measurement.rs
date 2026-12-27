// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{
    collections::BTreeMap,
    fs,
    path::Path,
    sync::{Arc, OnceLock},
};

use serde_json::{Map, Value, json};

use super::{Calibration, Coupling, PhysicalQudit, Problem, ProblemKind, SystemError, dressing};

/// A run selected from a calibration document and its published values.
#[derive(Clone, Debug)]
pub struct MeasurementCalibration {
    name: String,
    run: String,
    document: Arc<Value>,
    shipped: bool,
}

impl MeasurementCalibration {
    /// The shipped name, file stem, or inline calibration name.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Identifier of the measurement run selected from the calibration document.
    pub fn measurement_run(&self) -> &str {
        &self.run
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
        let circuit = self.circuit(qudit)?;
        let idle = self.idle_flux(qudit)?;
        Ok(circuit.transition(flux)?.0 - circuit.transition(idle)?.0)
    }

    /// Flux in quanta, between the two sweet spots, for a detuning in Hz.
    #[doc = include_str!("../python_links/system/MeasurementCalibration/flux_for_detuning.md")]
    pub fn flux_for_detuning(&self, qudit: &str, detuning_hz: f64) -> Result<f64, SystemError> {
        let circuit = self.circuit(qudit)?;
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
        let (auxiliary, data) = pair_names(pair)?;
        self.exchange(auxiliary, data, auxiliary_hz.into(), data_hz.into())
    }

    /// The static ZZ of a charge-coupled pair at its calibrated idle points.
    #[doc = include_str!("../python_links/system/MeasurementCalibration/idle_zz_hz.md")]
    pub fn idle_zz_hz(&self, pair: &str) -> Result<f64, SystemError> {
        let (auxiliary, data) = pair_names(pair)?;
        let coupling = self.charge_coupling(auxiliary, data)?;
        let auxiliary_circuit = self.circuit(auxiliary)?;
        let data_circuit = self.circuit(data)?;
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

    pub(super) fn replaces_tuning(&self, qudit: &str) -> bool {
        let gates = &self.document["single_qubit_gates"];
        self.has_flux_qudit(qudit)
            || gates["x"].get(qudit).is_some()
            || gates["x12"].get(qudit).is_some()
    }

    fn circuit(&self, qudit: &str) -> Result<Circuit, SystemError> {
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

    fn idle_flux(&self, qudit: &str) -> Result<f64, SystemError> {
        match self.document["qudits"][qudit]["sweet_spot_idle"].as_str() {
            Some("upper") => Ok(0.0),
            Some("lower") => Ok(0.5),
            _ => Err(invalid(
                "calibration",
                format!("qudit {qudit:?} has no calibrated idle sweet spot"),
            )),
        }
    }

    fn charge_coupling(&self, auxiliary: &str, data: &str) -> Result<f64, SystemError> {
        let couplings = &self.document["coupling"]["charge_coupling_g_c"];
        let pair = format!("{auxiliary}-{data}");
        if couplings["idle_exchange"].get(&pair).is_none() {
            return Err(invalid(
                "calibration",
                format!("no measured charge coupling for {pair:?}"),
            ));
        }
        let used = couplings["used"]
            .as_str()
            .ok_or_else(|| invalid("calibration", "the fitted charge coupling is missing"))?;
        number(&couplings[used])
    }

    fn exchange(
        &self,
        auxiliary: &str,
        data: &str,
        auxiliary_hz: Option<f64>,
        data_hz: Option<f64>,
    ) -> Result<f64, SystemError> {
        let charge_coupling = self.charge_coupling(auxiliary, data)?;
        let circuit_a = self.circuit(auxiliary)?;
        let circuit_b = self.circuit(data)?;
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
            Value::String(name) if super::target::registered_calibration(name).is_some() => {
                let data = match name.as_str() {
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
                (name.clone(), document, true)
            }
            Value::String(source) => {
                let path = Path::new(source);
                let name = path
                    .file_stem()
                    .and_then(|name| name.to_str())
                    .unwrap_or(source);
                let bytes = fs::read(path).map_err(|error| {
                    invalid("calibration", format!("cannot read {source:?}: {error}"))
                })?;
                let document = serde_json::from_slice(&bytes).map_err(|error| {
                    invalid("calibration", format!("cannot parse {source:?}: {error}"))
                })?;
                (name.into(), document, false)
            }
            _ => {
                return Err(invalid(
                    "calibration",
                    "must be a calibration name, file path, or mapping",
                ));
            }
        };
        let Some(runs) = document.get("measurement_runs").and_then(Value::as_object) else {
            return Err(invalid(
                "calibration",
                "the document must name its measurement runs",
            ));
        };
        let requested = run.or_else(|| document["_schema"].get("default_measurement_run"));
        let Some(run) = requested
            .and_then(Value::as_str)
            .filter(|run| runs.contains_key(*run))
        else {
            let path = if calibration.is_object() {
                "calibration"
            } else {
                "measurement_run"
            };
            return Err(invalid(
                path,
                "the calibration has no measurement run of that name",
            ));
        };
        Ok(Some(Self {
            name,
            run: run.into(),
            document: Arc::new(document),
            shipped,
        }))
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

        if let Some(assignment) = data["readout"]["assignment"].get(label) {
            if let Some(readout) = qudit.readout.as_mut() {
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
                self.exchange(&first.label, &second.label, Some(here[0]), Some(here[1]))?
            };
            coupling.strength_hz = Some(strength_hz);
            break;
        }
        Ok(())
    }
}

struct Circuit {
    ec_hz: f64,
    ej_max_hz: f64,
    asymmetry: f64,
}

impl Circuit {
    fn josephson_energy(&self, flux: f64) -> f64 {
        let x = std::f64::consts::PI * flux;
        self.ej_max_hz * (x.cos().powi(2) + self.asymmetry.powi(2) * x.sin().powi(2)).sqrt()
    }

    fn transition(&self, flux: f64) -> Result<(f64, f64), SystemError> {
        dressing::transmon_transition(self.ec_hz, self.josephson_energy(flux))
            .map_err(|error| invalid("calibration", error.to_string()))
    }

    fn flux_for(&self, frequency_hz: f64) -> Result<f64, SystemError> {
        let (mut low, mut high) = (0.0, 0.5);
        let f_low = self.transition(low)?.0;
        let f_high = self.transition(high)?.0;
        for (flux, edge) in [(low, f_low), (high, f_high)] {
            if (frequency_hz - edge).abs() < 1.0 {
                return Ok(flux);
            }
        }
        if !(f_low.min(f_high)..=f_low.max(f_high)).contains(&frequency_hz) {
            return Err(invalid(
                "calibration",
                "the requested frequency is outside the calibrated tuning range",
            ));
        }
        while high - low > 1e-9 {
            let mid = 0.5 * (low + high);
            if (self.transition(mid)?.0 - frequency_hz) * (f_low - frequency_hz) > 0.0 {
                low = mid;
            } else {
                high = mid;
            }
        }
        Ok(0.5 * (low + high))
    }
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
}

impl SourceCalibration {
    pub(super) fn apply(
        calibration: MeasurementCalibration,
        qudits: &mut BTreeMap<i64, PhysicalQudit>,
        couplings: &mut [Coupling],
    ) -> Result<Self, SystemError> {
        let source = Self {
            calibration,
            qudits: qudits.clone(),
            couplings: couplings.to_vec(),
        };
        for qudit in qudits.values_mut() {
            source.calibration.apply_qudit(qudit)?;
        }
        for coupling in couplings {
            source.calibration.apply_coupling(qudits, coupling)?;
        }
        Ok(source)
    }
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

fn invalid(path: &str, message: impl Into<String>) -> SystemError {
    SystemError::Definition(vec![Problem {
        path: path.into(),
        kind: ProblemKind::Invalid,
        message: message.into(),
        fix: None,
    }])
}
