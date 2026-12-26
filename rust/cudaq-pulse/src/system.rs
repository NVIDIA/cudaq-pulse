// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Inline quantum-system inputs and their compile-facing spectral data.

mod cat;
mod crosstalk;
pub mod drift;
mod measurement;
mod neutral_atom;
pub(crate) mod stagger;

#[path = "dressing.rs"]
mod dressing;
#[path = "system_reader.rs"]
mod reader;
#[path = "system_target.rs"]
mod target;

pub(crate) use target::controller_ratio;

pub use cat::{CatBuffer, CatModel};
pub use crosstalk::{ReadoutChi, ReadoutCrosstalk};
use dressing::{BareQudit, Exchange, Spectrum};
pub use dressing::{Frequency, ModelKind};
pub use measurement::MeasurementCalibration;
use measurement::{RegisteredMeasurement, SourceCalibration};
pub use neutral_atom::{FluorescenceReadout, NeutralAtomModel};
use serde_json::{Map, Value, json};
use std::{
    collections::{BTreeMap, BTreeSet},
    env,
    ffi::OsStr,
    fmt, fs, io,
    path::Path,
    sync::Arc,
};

const SYSTEM_FORMAT: &str = "cudaq-pulse.system/1";
const CALIBRATION_FORMAT: &str = "cudaq-pulse.system/2";
const BACKEND_FORMAT: &str = "cudaq-pulse.system/3";
const PROCESS_SYSTEM_ENV: &str = "CUDAQ_PULSE_QUANTUM_SYSTEM";

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ProblemKind {
    Invalid,
    Unsupported,
}

#[derive(Clone, Debug, Eq, PartialEq)]
#[doc = include_str!("python_links/system/Problem.md")]
pub struct Problem {
    pub path: String,
    pub kind: ProblemKind,
    pub message: String,
    pub fix: Option<String>,
}

#[derive(Debug)]
#[non_exhaustive]
pub enum SystemError {
    /// No process quantum system was configured.
    NoProcessSystem,
    Io(io::Error),
    Json(serde_json::Error),
    #[doc = include_str!("python_links/system/SystemError/Definition.md")]
    Definition(Vec<Problem>),
    Target(crate::TargetError),
    Native(crate::Error),
}

impl SystemError {
    pub fn problems(&self) -> &[Problem] {
        match self {
            Self::Definition(problems) => problems,
            _ => &[],
        }
    }
}

impl fmt::Display for SystemError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NoProcessSystem => write!(
                f,
                "no process quantum system is configured; set {PROCESS_SYSTEM_ENV} to a system name or file"
            ),
            Self::Io(error) => write!(f, "could not read quantum system: {error}"),
            Self::Json(error) => write!(f, "invalid quantum system JSON: {error}"),
            Self::Target(error) => write!(f, "{error}"),
            Self::Native(error) => write!(f, "could not validate calibration definitions: {error}"),
            Self::Definition(problems) => {
                write!(f, "{} quantum system problem(s)", problems.len())?;
                for problem in problems {
                    write!(f, "\n{}: {}", problem.path, problem.message)?;
                    if let Some(fix) = &problem.fix {
                        write!(f, " ({fix})")?;
                    }
                }
                Ok(())
            }
        }
    }
}

impl std::error::Error for SystemError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(error) => Some(error),
            Self::Json(error) => Some(error),
            Self::Target(error) => Some(error),
            Self::Native(error) => Some(error),
            Self::NoProcessSystem | Self::Definition(_) => None,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
#[doc = include_str!("python_links/system/Drive.md")]
pub struct Drive {
    /// Whether the named kind is a microwave drive.
    pub microwave: bool,
    /// The amplitude scale, if published, in radians per nanosecond.
    pub amplitude_scale_rad_per_ns: Option<f64>,
}

#[derive(Clone, Debug, PartialEq)]
#[doc = include_str!("python_links/system/DispersiveReadout.md")]
pub struct DispersiveReadout {
    pub frequency: Option<Frequency>,
    fields: Map<String, Value>,
}

impl DispersiveReadout {
    /// Read the validated component fields in their system-file form.
    pub fn fields(&self) -> &Map<String, Value> {
        &self.fields
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Calibration {
    pub gate: String,
    pub transition: Option<[usize; 2]>,
    fields: Map<String, Value>,
}

impl Calibration {
    /// Read the validated pulse fields in their system-file form.
    pub fn fields(&self) -> &Map<String, Value> {
        &self.fields
    }

    fn as_value(&self) -> Value {
        let mut fields = self.fields.clone();
        fields.insert("gate".into(), json!(self.gate));
        if let Some(transition) = self.transition {
            fields.insert("transition".into(), json!(transition));
        }
        Value::Object(fields)
    }
}

#[derive(Clone, Debug, PartialEq)]
#[doc = include_str!("python_links/system/PhysicalQudit.md")]
pub struct PhysicalQudit {
    pub index: i64,
    pub frequency: Frequency,
    pub anharmonicity_hz: Option<f64>,
    pub label: String,
    pub drive: Option<Drive>,
    pub readout: Option<DispersiveReadout>,
    /// Assignment errors for a fluorescence image, when the qudit uses imaging.
    pub fluorescence_readout: Option<FluorescenceReadout>,
    pub calibrations: Vec<Calibration>,
    /// The index of the site where this carrier starts, when stated.
    pub site: Option<i64>,
    /// The decay and dephasing specifications preserve their scalar or
    /// per-transition form.
    pub t1_us: Value,
    pub t2_star_us: Value,
    pub t2_echo_us: Value,
    pub thermal_population: f64,
    pub metadata: Map<String, Value>,
}

impl PhysicalQudit {
    pub fn gate(&self, gate: &str, transition: [usize; 2]) -> Option<&Calibration> {
        self.calibrations
            .iter()
            .rev()
            .find(|row| row.gate == gate && row.transition.unwrap_or([0, 1]) == transition)
    }

    fn as_value(&self) -> Value {
        let drive = self.drive.as_ref().map(|drive| {
            json!({
                "kind": if drive.microwave { "microwave" } else { "drive" },
                "amplitude_scale_rad_per_ns": drive.amplitude_scale_rad_per_ns
            })
        });
        let readout = self.fluorescence_readout.map_or_else(
            || json!(self.readout.as_ref().map(|readout| &readout.fields)),
            FluorescenceReadout::as_value,
        );
        let mut fields = json!({
            "index": self.index,
            "frequency_hz": frequency_value(self.frequency),
            "anharmonicity_hz": self.anharmonicity_hz,
            "t1_us": self.t1_us,
            "t2_star_us": self.t2_star_us,
            "t2_echo_us": self.t2_echo_us,
            "thermal_population": self.thermal_population,
            "label": self.label,
            "drive": drive,
            "readout": readout
        });
        if !self.metadata.is_empty() {
            fields["metadata"] = json!(self.metadata);
        }
        if let Some(site) = self.site {
            fields["site"] = json!(site);
        }
        if !self.calibrations.is_empty() {
            fields["calibrations"] = Value::Array(
                self.calibrations
                    .iter()
                    .map(Calibration::as_value)
                    .collect(),
            );
        }
        fields
    }
}

#[derive(Clone, Debug, PartialEq)]
#[doc = include_str!("python_links/system/Coupling.md")]
pub struct Coupling {
    pub qudits: [i64; 2],
    pub strength_hz: Option<f64>,
    pub calibrations: Vec<Calibration>,
}

impl Coupling {
    fn as_value(&self) -> Value {
        let mut value = json!({"qudits": self.qudits, "strength_hz": self.strength_hz});
        if !self.calibrations.is_empty() {
            value["calibrations"] = Value::Array(
                self.calibrations
                    .iter()
                    .map(Calibration::as_value)
                    .collect(),
            );
        }
        value
    }
}

#[derive(Clone, Debug, PartialEq)]
#[doc = include_str!("python_links/system/ResidualZZ.md")]
pub struct ResidualZZ {
    pub qudits: [i64; 2],
    pub rate_hz: f64,
    pub levels: Option<[usize; 2]>,
}

impl ResidualZZ {
    fn as_value(&self) -> Value {
        let mut value = json!({"qudits": self.qudits, "rate_hz": self.rate_hz});
        if let Some(levels) = self.levels {
            value["levels"] = json!(levels);
        }
        value
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct SystemModel {
    pub kind: Option<ModelKind>,
    pub levels: BTreeMap<i64, usize>,
    pub(super) neutral_atom: Option<NeutralAtomModel>,
    pub(super) cat: Option<CatModel>,
}

impl SystemModel {
    pub fn levels_of(&self, qudit: i64) -> usize {
        self.levels
            .get(&qudit)
            .copied()
            .unwrap_or_else(|| self.kind.unwrap_or(ModelKind::Generic).default_levels())
    }

    /// The neutral-atom parameters of this system, if it uses that model.
    pub fn neutral_atom(&self) -> Option<NeutralAtomModel> {
        self.neutral_atom
    }

    /// The storage–buffer parameters of a cat system.
    pub fn cat(&self) -> Option<&CatModel> {
        self.cat.as_ref()
    }

    fn as_value(&self) -> Value {
        let Some(kind) = self.kind else {
            return Value::Null;
        };
        let mut model = match kind {
            ModelKind::Cat => self.cat.as_ref().expect("validated CatModel").as_value(),
            ModelKind::Generic => json!({"kind": "generic"}),
            ModelKind::NeutralAtom => json!({"kind": "neutral_atom"}),
            ModelKind::Oscillator => json!({"kind": "oscillator"}),
            ModelKind::Transmon => json!({"kind": "transmon"}),
        };
        if let Some(atoms) = self.neutral_atom {
            model["c6_hz_um6"] = json!(atoms.c6_hz_um6());
        }
        if !self.levels.is_empty() {
            model["levels"] = json!(self.levels);
        }
        model
    }
}

#[derive(Clone)]
enum CompileData {
    Inline(Spectrum),
    Registered {
        target: Box<crate::Target>,
        layout_explicit: bool,
        calibration: Option<RegisteredMeasurement>,
    },
}

/// A validated quantum-system input and its compiler-facing definitions.
/// Physical descriptions are available for inline systems and embedded presets.
#[doc = include_str!("python_links/system/QuantumSystem.md")]
#[derive(Clone)]
pub struct QuantumSystem {
    name: String,
    attribution: String,
    model: SystemModel,
    qudits: BTreeMap<i64, PhysicalQudit>,
    layout: Vec<i64>,
    geometry: SiteGeometry,
    couplings: Vec<Coupling>,
    residual_zz: Vec<ResidualZZ>,
    readout_crosstalk: Vec<ReadoutCrosstalk>,
    dress: bool,
    clock_ghz: f64,
    written_by: Option<String>,
    control_system: Option<Value>,
    link_order: Vec<String>,
    definitions: BTreeMap<String, String>,
    source_calibration: Option<Arc<SourceCalibration>>,
    compile_data: CompileData,
}

#[derive(Clone, Debug, Default)]
struct SiteGeometry {
    sites: Vec<Vec<f64>>,
    zones: BTreeMap<String, BTreeSet<i64>>,
}

impl QuantumSystem {
    #[doc = include_str!("python_links/system/QuantumSystem/from_dict.md")]
    pub fn from_dict(input: &Value) -> Result<Self, SystemError> {
        reader::read(input)
    }

    /// Read a system with backend bindings resolved against the supplied instances.
    pub fn from_dict_with_backends<B: crate::backends::Backend>(
        input: &Value,
        backends: &[&B],
    ) -> Result<Self, SystemError> {
        reader::read_with_backends(input, &|name, id| {
            backends
                .iter()
                .any(|backend| backend.name() == name && backend.backend_id() == Some(id))
        })
    }

    #[doc = include_str!("python_links/system/QuantumSystem/load.md")]
    pub fn load(path: impl AsRef<Path>) -> Result<Self, SystemError> {
        let data = fs::read(path).map_err(SystemError::Io)?;
        let value = serde_json::from_slice(&data).map_err(SystemError::Json)?;
        Self::from_dict(&value)
    }

    /// Read the system named by `CUDAQ_PULSE_QUANTUM_SYSTEM`.
    ///
    /// Set it to an embedded preset name or to the path of a system file
    /// before running the Rust program. An unset or empty variable is an error.
    pub fn from_env() -> Result<Self, SystemError> {
        let spec = env::var_os(PROCESS_SYSTEM_ENV)
            .filter(|spec| !spec.is_empty())
            .ok_or(SystemError::NoProcessSystem)?;
        Self::from_spec(spec)
    }

    /// Resolve an embedded preset or read a quantum-system file.
    ///
    /// An embedded preset takes precedence over a same-named file. All other
    /// existing files and paths with a `.json` extension use the file reader.
    pub fn from_spec(spec: impl AsRef<OsStr>) -> Result<Self, SystemError> {
        let spec = spec.as_ref();
        let path = Path::new(spec);
        if let Some(name) = spec.to_str() {
            let json_path = path
                .extension()
                .is_some_and(|extension| extension.eq_ignore_ascii_case("json"));
            if target::registered(name).is_some() || (!json_path && !path.is_file()) {
                return Self::from_dict(&json!({"name": name}));
            }
        }
        Self::load(path)
    }

    /// Read a system file with backend bindings resolved against supplied instances.
    pub fn load_with_backends<B: crate::backends::Backend>(
        path: impl AsRef<Path>,
        backends: &[&B],
    ) -> Result<Self, SystemError> {
        let data = fs::read(path).map_err(SystemError::Io)?;
        let value = serde_json::from_slice(&data).map_err(SystemError::Json)?;
        Self::from_dict_with_backends(&value, backends)
    }

    pub fn name(&self) -> &str {
        &self.name
    }

    pub fn clock_ghz(&self) -> f64 {
        self.clock_ghz
    }

    pub fn model(&self) -> &SystemModel {
        &self.model
    }

    #[doc = include_str!("python_links/system/QuantumSystem/qudits.md")]
    pub fn qudits(&self) -> &BTreeMap<i64, PhysicalQudit> {
        &self.qudits
    }

    pub fn qudit(&self, index: i64) -> Option<&PhysicalQudit> {
        self.qudits.get(&index)
    }

    /// Whether each transition of the drive line uses its own carrier.
    pub fn per_transition_carrier(&self, id: i64) -> Option<bool> {
        let qudit = self.qudit(id)?;
        Some(
            BareQudit {
                frequency: qudit.frequency,
                anharmonicity_hz: qudit.anharmonicity_hz,
                levels: self.model.levels_of(id),
            }
            .per_transition(self.model.kind.unwrap_or(ModelKind::Generic)),
        )
    }

    pub fn layout(&self) -> &[i64] {
        &self.layout
    }

    /// Site positions in micrometres, in site-index order.
    pub fn sites(&self) -> &[Vec<f64>] {
        &self.geometry.sites
    }

    /// The sites belonging to each named zone.
    pub fn zones(&self) -> &BTreeMap<String, BTreeSet<i64>> {
        &self.geometry.zones
    }

    pub fn register(&self, layout_indices: &[usize]) -> Option<Register<'_>> {
        let carriers = layout_indices
            .iter()
            .map(|&index| {
                self.layout
                    .get(index)
                    .copied()
                    .filter(|id| self.qudits.contains_key(id))
            })
            .collect::<Option<Vec<_>>>()?;
        Some(Register {
            system: self,
            carriers,
        })
    }

    #[doc = include_str!("python_links/system/QuantumSystem/coupling.md")]
    pub fn coupling(&self, a: i64, b: i64) -> Option<&Coupling> {
        self.couplings
            .iter()
            .find(|c| c.qudits == [a, b] || c.qudits == [b, a])
    }

    #[doc = include_str!("python_links/system/QuantumSystem/residual_zz.md")]
    pub fn residual_zz(&self) -> &[ResidualZZ] {
        &self.residual_zz
    }

    /// Directed resonator shifts in system-file order.
    pub fn readout_crosstalk(&self) -> &[ReadoutCrosstalk] {
        &self.readout_crosstalk
    }

    pub fn control_system(&self) -> Option<&Value> {
        self.control_system.as_ref()
    }

    /// Select the backend this controller names from the supplied instances.
    pub fn controller_backend<'a, B: crate::backends::Backend>(
        &self,
        controller: usize,
        backends: &[&'a B],
    ) -> Option<&'a B> {
        let record = self.control_system.as_ref()?["controllers"].get(controller)?;
        let backend = &record["backend"];
        if let Some(name) = backend.as_str() {
            return backends
                .iter()
                .copied()
                .find(|backend| backend.name() == name);
        }
        let (name, id) = (backend["name"].as_str()?, backend["id"].as_str()?);
        backends
            .iter()
            .copied()
            .find(|backend| backend.name() == name && backend.backend_id() == Some(id))
    }

    fn system_format(&self) -> &'static str {
        let has_backend = self
            .control_system()
            .and_then(|control| control["controllers"].as_array())
            .is_some_and(|controllers| controllers.iter().any(|row| row["backend"].is_object()));
        if has_backend {
            BACKEND_FORMAT
        } else if self.definitions.is_empty() {
            SYSTEM_FORMAT
        } else {
            CALIBRATION_FORMAT
        }
    }

    /// The acquisition tail stated by this controller, in cycles.
    #[doc = include_str!("python_links/system/QuantumSystem/controller_acquisition_stop_dead_cycles.md")]
    pub fn controller_acquisition_stop_dead_cycles(&self, index: usize) -> Option<u64> {
        let controller = self.control_system.as_ref()?["controllers"].get(index)?;
        controller
            .get("acquisition_stop_dead_cycles")
            .map_or(Some(0), crate::controller::acquisition_stop_dead_cycles)
    }

    /// Read the shot settings declared by a controller in this system.
    #[doc = include_str!("python_links/system/QuantumSystem/controller_shot.md")]
    pub fn controller_shot(&self, index: usize) -> Option<crate::controller::Shot> {
        let controller = self.control_system.as_ref()?["controllers"].get(index)?;
        let data = controller.get("shot")?;
        crate::controller::Shot::from_dict(data)
            .ok()
            .filter(|shot| shot != &crate::controller::Shot::default())
    }

    /// Measurement data applied while reading the system.
    pub fn measurement_calibration(&self) -> Option<&MeasurementCalibration> {
        if let Some(source) = &self.source_calibration {
            return Some(&source.calibration);
        }
        match &self.compile_data {
            CompileData::Registered { calibration, .. } => {
                calibration.as_ref().map(RegisteredMeasurement::get)
            }
            CompileData::Inline(_) => None,
        }
    }

    /// Named calibration definitions published with the system.
    #[doc = include_str!("python_links/system/QuantumSystem/mlir_definitions.md")]
    pub fn mlir_definitions(&self) -> &BTreeMap<String, String> {
        match &self.compile_data {
            CompileData::Inline(_) => &self.definitions,
            CompileData::Registered { target, .. } => target.calibration_definitions(),
        }
    }

    /// Replace the definitions after checking each callee.
    ///
    /// Use the compile target to serialize replacements on a registered system.
    #[doc = include_str!("python_links/system/QuantumSystem/replace_mlir_definitions.md")]
    pub fn replace_mlir_definitions(
        &mut self,
        definitions: BTreeMap<String, String>,
    ) -> Result<(), SystemError> {
        reader::check_definitions(&definitions, self.clock_ghz)?;
        match &mut self.compile_data {
            CompileData::Inline(_) => self.definitions = definitions,
            CompileData::Registered { target, .. } => {
                target.replace_calibration_definitions(definitions);
            }
        }
        Ok(())
    }

    /// The bare 0-1 transition frequencies in Hz, in logical layout order.
    #[doc = include_str!("python_links/system/QuantumSystem/qudit_freq.md")]
    pub fn qudit_freq(&self) -> Vec<f64> {
        self.layout
            .iter()
            .filter_map(|id| {
                self.qudits
                    .get(id)
                    .map(|qudit| qudit.frequency.compiler_hz())
            })
            .collect()
    }

    /// The compiler's possibly dressed frequency of one physical carrier.
    pub fn carrier_frequency(&self, id: i64) -> Option<f64> {
        match &self.compile_data {
            CompileData::Inline(spectrum) => spectrum.frequency(id),
            CompileData::Registered { target, .. } => {
                target.carrier_ids().binary_search(&id).ok()?;
                target
                    .qudit_frequencies_hz()
                    .get(usize::try_from(id).ok()?)
                    .copied()
            }
        }
    }

    /// The compiler's tone table of one physical drive line, ordered by transition.
    pub fn line_tones(&self, id: i64) -> Result<BTreeMap<[usize; 2], f64>, SystemError> {
        match &self.compile_data {
            CompileData::Inline(spectrum) => spectrum.transition_frequencies(id),
            CompileData::Registered { target, .. } => target
                .line_tones(id, crate::LineRole::Drive)
                .ok_or(dressing::SpectrumError::MissingCarrier(id))
                .map(|tones| {
                    tones
                        .frequencies_hz
                        .iter()
                        .map(|(&transition, &hz)| (transition.map(|level| level as usize), hz))
                        .collect()
                }),
        }
        .map_err(|error| spectral_problem(id, error))
    }

    pub fn target(&self) -> Result<crate::Target, SystemError> {
        let spectrum = match &self.compile_data {
            CompileData::Inline(spectrum) => spectrum,
            CompileData::Registered { target, .. } => return Ok(target.as_ref().clone()),
        };
        let value = target::document(self, spectrum)?;
        let bytes = serde_json::to_vec(&value).map_err(SystemError::Json)?;
        let mut target = crate::Target::from_json(bytes).map_err(SystemError::Target)?;
        target.set_unit_warning_carriers(self.qudits.values().map(|q| q.frequency.compiler_hz()));
        target.set_system_readout_crosstalk(self.simulation_readout_crosstalk());
        Ok(target)
    }

    /// Return the inline definition or registered reference as system-file data.
    #[doc = include_str!("python_links/system/QuantumSystem/as_dict.md")]
    pub fn as_dict(&self) -> Value {
        if let CompileData::Registered {
            layout_explicit,
            ref calibration,
            ..
        } = self.compile_data
        {
            let mut fields = json!({"format": SYSTEM_FORMAT, "name": self.name});
            if layout_explicit {
                fields["layout"] = json!(self.layout);
            }
            if let Some(calibration) = calibration
                .as_ref()
                .filter(|calibration| calibration.explicit)
            {
                fields["calibration"] = json!(calibration.name);
                fields["measurement_run"] = json!(calibration.run);
            }
            if let Some(source) = &self.source_calibration {
                fields["calibration"] = source.calibration.file_value();
                fields["measurement_run"] = json!(source.calibration.measurement_run());
            }
            if let Some(writer) = &self.written_by {
                fields["written_by"] = json!(writer);
            }
            return fields;
        }
        let (qudits, couplings) = self
            .source_calibration
            .as_ref()
            .map_or((&self.qudits, &self.couplings), |source| {
                (&source.qudits, &source.couplings)
            });
        let mut fields = json!({
            "format": self.system_format(),
            "name": self.name,
            "model": self.model.as_value(),
            "attribution": self.attribution,
            "qudits": qudits.values().map(PhysicalQudit::as_value).collect::<Vec<_>>(),
            "couplings": couplings.iter().map(Coupling::as_value).collect::<Vec<_>>(),
            "residual_zz": self.residual_zz.iter().map(ResidualZZ::as_value).collect::<Vec<_>>(),
            "layout": self.layout,
            "clock_ghz": self.clock_ghz,
        });
        if let Some(writer) = &self.written_by {
            fields["written_by"] = json!(writer);
        }
        if let Some(calibration) = self.measurement_calibration() {
            fields["calibration"] = calibration.file_value();
            fields["measurement_run"] = json!(calibration.measurement_run());
        }
        if let Some(control) = &self.control_system {
            fields["control_system"] = target::system_control(control);
        }
        if !self.definitions.is_empty() {
            let definitions: BTreeMap<_, _> = self
                .definitions
                .iter()
                .map(|(name, source)| (name, source.split('\n').collect::<Vec<_>>()))
                .collect();
            fields["calibrations"] = json!({
                "format": "cudaq-pulse.calibrations/1",
                "definitions": definitions,
            });
        }
        if !self.dress && !self.couplings.is_empty() {
            fields["frames"] = json!("bare");
        }
        if !self.readout_crosstalk.is_empty() {
            fields["readout_crosstalk"] = json!(
                self.readout_crosstalk
                    .iter()
                    .map(ReadoutCrosstalk::as_value)
                    .collect::<Vec<_>>()
            );
        }
        if !self.sites().is_empty() {
            fields["sites"] = json!(self.sites());
        }
        if !self.zones().is_empty() {
            fields["zones"] = json!(self.zones());
        }
        fields
    }
}

/// A sequence of logical qudits from a system, retaining their carrier IDs.
pub struct Register<'a> {
    system: &'a QuantumSystem,
    carriers: Vec<i64>,
}

impl<'a> Register<'a> {
    pub fn carriers(&self) -> &[i64] {
        &self.carriers
    }

    pub fn qudits(&self) -> impl ExactSizeIterator<Item = &'a PhysicalQudit> + '_ {
        let system = self.system;
        self.carriers.iter().map(move |id| &system.qudits[id])
    }
}

fn spectral_problem(id: i64, error: dressing::SpectrumError) -> SystemError {
    SystemError::Definition(vec![Problem {
        path: format!("qudits[{id}]"),
        kind: ProblemKind::Invalid,
        message: error.to_string(),
        fix: None,
    }])
}

fn frequency_value(frequency: Frequency) -> Value {
    match frequency {
        Frequency::Absolute(value) => json!(value),
        Frequency::Offset(value) => json!({"offset_hz": value}),
        Frequency::OwnCarrier => Value::Null,
    }
}

fn derive_spectrum(
    model: &SystemModel,
    qudits: &BTreeMap<i64, PhysicalQudit>,
    couplings: &[Coupling],
    dress: bool,
) -> Result<Spectrum, SystemError> {
    let bare = qudits
        .iter()
        .map(|(&index, qudit)| {
            (
                index,
                BareQudit {
                    frequency: qudit.frequency,
                    anharmonicity_hz: qudit.anharmonicity_hz,
                    levels: model.levels_of(index),
                },
            )
        })
        .collect();
    let exchanges = couplings
        .iter()
        .filter(|coupling| {
            model.cat().is_none_or(|cat| {
                cat.cats().get(&coupling.qudits[0]).copied() != Some(coupling.qudits[1])
            })
        })
        .filter_map(|row| {
            Some(Exchange {
                qudits: row.qudits,
                strength_hz: row.strength_hz?,
            })
        })
        .collect();
    Spectrum::new(
        model.kind.unwrap_or(ModelKind::Generic),
        bare,
        exchanges,
        dress,
    )
    .map_err(|error| {
        SystemError::Definition(vec![Problem {
            path: "couplings".into(),
            kind: ProblemKind::Invalid,
            message: error.to_string(),
            fix: None,
        }])
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn registered_system_references_reuse_embedded_targets() {
        for (name, count) in [
            ("atom_array:4:grid", 4),
            ("cat_chain:2", 5),
            ("transmon_lattice:4", 4),
            ("transmon_surface17", 17),
        ] {
            let reference = json!({"name": name, "format": SYSTEM_FORMAT});
            let system = QuantumSystem::from_dict(&reference).unwrap();
            let target = system.target().unwrap();
            assert_eq!(system.name(), name);
            assert_eq!(system.layout(), target.layout());
            assert_eq!(target.carrier_count(), count);
            let preset = super::target::registered(name).unwrap();
            assert_eq!(target.canonical_json(), preset.target);
            assert_eq!(system.qudit_freq(), preset.frame_frequencies);
            assert_eq!(system.as_dict(), reference);
            for &id in target.carrier_ids() {
                assert_eq!(
                    system.carrier_frequency(id),
                    Some(target.qudit_frequencies_hz()[id as usize])
                );
                assert!(!system.line_tones(id).unwrap().is_empty());
            }
        }
    }

    #[test]
    fn registered_overrides_and_unembedded_names_require_python() {
        for data in [
            json!({"name": "transmon_lattice:4", "clock_ghz": 2.0}),
            json!({"name": "transmon_lattice:12"}),
        ] {
            let error = QuantumSystem::from_dict(&data).err().unwrap();
            assert_eq!(error.problems()[0].path, "name");
            assert_eq!(error.problems()[0].kind, ProblemKind::Unsupported);
        }
    }

    fn calibration_input() -> Value {
        serde_json::from_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../tests/parity/systems/calibration.json",
        )))
        .unwrap()
    }

    #[test]
    fn registered_system_replacement_updates_its_compile_target_atomically() {
        let mut system = QuantumSystem::from_dict(&json!({"name": "transmon_surface17"})).unwrap();
        let original = system.target().unwrap();
        let source = QuantumSystem::from_dict(&calibration_input()).unwrap();
        let definitions = source.mlir_definitions().clone();
        system
            .replace_mlir_definitions(definitions.clone())
            .unwrap();
        let updated = system.target().unwrap();
        let persisted = crate::Target::from_json(updated.canonical_json()).unwrap();
        assert_eq!(system.mlir_definitions(), &definitions);
        assert_eq!(persisted.calibration_definitions(), &definitions);
        assert_eq!(
            updated.qudit_frequencies_hz(),
            original.qudit_frequencies_hz()
        );
        assert!(!original.calibration_definitions().contains_key("gate"));

        let invalid = BTreeMap::from([("gate".to_owned(), "module {}".to_owned())]);
        assert!(system.replace_mlir_definitions(invalid).is_err());
        assert_eq!(
            system.target().unwrap().canonical_json(),
            persisted.canonical_json()
        );
    }

    #[test]
    fn checks_calibration_callees_and_replaces_definitions_atomically() {
        let mut input = calibration_input();
        let mut system = QuantumSystem::from_dict(&input).unwrap();
        let definitions = system.mlir_definitions().clone();
        assert!(definitions.contains_key("gate"));
        let rejects = BTreeMap::from([
            ("empty".into(), "module {}".into()),
            ("syntax".into(), "malformed".into()),
        ]);
        let error = system.replace_mlir_definitions(rejects).unwrap_err();
        let paths: Vec<_> = error
            .problems()
            .iter()
            .map(|problem| problem.path.as_str())
            .collect();
        assert_eq!(
            paths,
            [
                "calibrations.definitions.empty",
                "calibrations.definitions.syntax"
            ]
        );
        assert_eq!(system.mlir_definitions(), &definitions);
        system.replace_mlir_definitions(BTreeMap::new()).unwrap();
        assert_eq!(system.as_dict()["format"], SYSTEM_FORMAT);

        let wrong_clock = definitions["gate"].replacen(
            "module {",
            "module attributes {pulse.control_system = #pulse.control_system<clock_period_fs = 1000000>} {",
            1,
        );
        input["calibrations"]["definitions"]["gate"] = json!(wrong_clock);
        let error = QuantumSystem::from_dict(&input).err().unwrap();
        assert_eq!(error.problems()[0].path, "calibrations.definitions.gate");
        assert!(
            error.problems()[0]
                .message
                .contains("program clock is 2 GHz")
        );
    }

    #[test]
    fn calibration_blocks_require_the_format_and_definition_names() {
        let mut input = calibration_input();
        input["calibrations"]["definitions"]["bad-name"] = json!("module {}");
        let error = QuantumSystem::from_dict(&input).err().unwrap();
        assert_eq!(
            error.problems()[0].path,
            "calibrations.definitions.bad-name"
        );
        input["format"] = json!(SYSTEM_FORMAT);
        let error = QuantumSystem::from_dict(&input).err().unwrap();
        assert_eq!(error.problems()[0].path, "calibrations");
    }
}
