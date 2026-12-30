// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Inline quantum-system inputs and their compile-facing spectral data.

mod cat;
mod controls;
mod crosstalk;
mod description;
mod display;
pub mod drift;
mod factories;
mod file_diagnostics;
mod measurement;
mod neutral_atom;
mod operator;
mod pair_control;
mod pulses;
mod register;
mod registry;
mod replacement;
mod spectra;
pub(crate) mod stagger;
pub mod transmon;
pub mod tuning;
mod upgrade_notice;

pub use operator::CouplingOperatorInput;
pub(crate) use operator::CustomCouplingOperator;
pub use pair_control::CouplingControlSamples;
pub(crate) use pair_control::PairControlCallback;
pub use replacement::SystemReplacement;

#[path = "dressing.rs"]
mod dressing;
#[path = "system_reader.rs"]
mod reader;
#[path = "system_target.rs"]
mod target;

pub(crate) use dressing::{
    dressed_second_level, noise_coordinates, project_layout_anharmonicities,
    project_layout_frequencies,
};
pub(crate) use reader::pair_text;
pub(crate) use reader::{CONTROLLER_FIELDS, normalize_controller_record};
pub(crate) use target::controller_ratio;

pub(crate) use cat::CatSimulation;
#[cfg(feature = "macros")]
pub use cat::pump_fill;
pub use cat::{CatBuffer, CatModel, two_photon_exchange};
pub use controls::{BackendReference, ControlSystem, ControllerConfiguration};
pub use crosstalk::{ReadoutChi, ReadoutCrosstalk};
use dressing::{Exchange, Spectrum, bare_qudit};
pub use dressing::{Frequency, ModelKind};
pub use factories::{LatticeTopology, atom_array, cat_chain, transmon_lattice};
pub use file_diagnostics::{FileDiagnostics, LocatedProblem};
pub use measurement::MeasurementCalibration;
use measurement::{RegisteredMeasurement, SourceCalibration};
pub use neutral_atom::{FluorescenceReadout, NeutralAtomModel};
pub use pulses::{CalibrationEdit, CalibrationPulse, DragPulse, FluxCZ, VirtualZ};
pub use register::{QuditHandle, RegisterCompileError, RegisterKernel};
pub use registry::{available_quantum_systems, register_quantum_system};
use serde_json::{Map, Value, json};
use std::{
    collections::{BTreeMap, BTreeSet},
    env,
    ffi::OsStr,
    fmt, io,
    path::Path,
    sync::{Arc, OnceLock},
};
pub use transmon::{Surface17Calibration, transmon_surface17};
pub use upgrade_notice::UpgradeNotice;

use crate::{
    Error,
    formatting::{PythonString, closest},
};

const SYSTEM_FORMAT: &str = "cudaq-pulse.system/1";
const CALIBRATION_FORMAT: &str = "cudaq-pulse.system/2";
const BACKEND_FORMAT: &str = "cudaq-pulse.system/3";
const PROCESS_SYSTEM_ENV: &str = "CUDAQ_PULSE_QUANTUM_SYSTEM";

#[doc(inline)]
pub use cudaq_pulse_codec::system::{Problem, ProblemKind};

/// An error loading or validating a system or deriving its compile target.
#[derive(Debug)]
#[non_exhaustive]
pub enum SystemError {
    /// No process quantum system was configured.
    #[doc = include_str!("python_links/system/SystemError/NoProcessSystem.md")]
    NoProcessSystem,
    /// Reading the system file failed.
    Io(io::Error),
    /// The system file could not be decoded as JSON.
    Json(serde_json::Error),
    /// An in-memory system definition is not a mapping. Contains its input type.
    #[doc = include_str!("python_links/system/SystemError/InvalidType.md")]
    InvalidType(&'static str),
    /// A system specification has no known registered name.
    #[doc = include_str!("python_links/system/SystemError/UnknownSystem.md")]
    UnknownSystem(String),
    #[doc = include_str!("python_links/system/SystemError/Definition.md")]
    Definition(Vec<Problem>),
    /// Definition problems with a caller-supplied summary.
    DefinitionWithMessage {
        /// Summary displayed before the individual problems.
        message: String,
        /// Validation problems in reporting order.
        problems: Vec<Problem>,
    },
    /// A quantum-system file contains invalid UTF-8, malformed JSON, or invalid definitions.
    FileDefinition(Box<FileDiagnostics>),
    /// The system could not be converted into a compile target.
    Target(crate::TargetError),
    /// The native library rejected a calibration definition.
    Native(crate::Error),
}

impl SystemError {
    /// Report definition problems with a custom summary.
    /// An empty summary uses the standard problem count.
    pub fn definition_with_message(message: impl Into<String>, problems: Vec<Problem>) -> Self {
        let message = message.into();
        if message.is_empty() {
            Self::Definition(problems)
        } else {
            Self::DefinitionWithMessage { message, problems }
        }
    }

    /// Return the validation problems, or an empty slice for other errors.
    #[doc = include_str!("python_links/system/SystemError/problems.md")]
    pub fn problems(&self) -> &[Problem] {
        match self {
            Self::Definition(problems) | Self::DefinitionWithMessage { problems, .. } => problems,
            Self::FileDefinition(report) => report.problems(),
            _ => &[],
        }
    }

    /// The first problem with a source location, when a file supplied it.
    #[doc = include_str!("python_links/system/SystemError/location.md")]
    pub fn location(&self) -> Option<LocatedProblem<'_>> {
        self.located_problems().next()
    }

    /// Problems located in a system file, in reporting order.
    pub fn located_problems(&self) -> impl Iterator<Item = LocatedProblem<'_>> {
        let report = match self {
            Self::FileDefinition(report) => Some(report.as_ref()),
            _ => None,
        };
        report.into_iter().flat_map(FileDiagnostics::locations)
    }
}

impl fmt::Display for SystemError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NoProcessSystem => write!(
                f,
                concat!(
                    "quantum_system() with no argument returns the process quantum system, and none is ",
                    "configured: name one, as quantum_system(\"transmon_surface17\"), or set one of:\n",
                    "    {env}=transmon_surface17 python script.py\n",
                    "    python -m cudaq_pulse --quantum-system transmon_surface17 script.py\n",
                    "Available quantum systems: {}",
                ),
                available_quantum_systems().join(", "),
                env = PROCESS_SYSTEM_ENV,
            ),
            Self::Io(error) => write!(f, "could not read quantum system: {error}"),
            Self::Json(error) => write!(f, "invalid quantum system JSON: {error}"),
            Self::InvalidType(input_type) => {
                write!(f, "quantum system data must be a mapping, got {input_type}")
            }
            Self::UnknownSystem(spec) => {
                let names = available_quantum_systems();
                let candidates: Vec<_> = names.iter().map(String::as_str).collect();
                let name = spec.split_once(':').map_or(spec.as_str(), |(name, _)| name);
                let hint = closest(name, &candidates).map_or(String::new(), |near| {
                    let suggestion = format!("{near}{}", &spec[name.len()..]);
                    format!("did you mean {}? ", PythonString(&suggestion))
                });
                write!(
                    f,
                    "no registered quantum system {}; {hint}the registered names are {}",
                    PythonString(spec),
                    names.join(", ")
                )
            }
            Self::Target(error) => write!(f, "{error}"),
            Self::Native(error) => write!(f, "could not validate calibration definitions: {error}"),
            Self::Definition(problems) => write_problems(
                f,
                "the quantum system definition",
                problems.len(),
                problems.iter(),
            ),
            Self::DefinitionWithMessage { message, problems } => {
                f.write_str(message)?;
                write_problem_lines(f, problems.len(), problems.iter())
            }
            Self::FileDefinition(report) => report.fmt(f),
        }
    }
}

fn write_problems(
    f: &mut fmt::Formatter<'_>,
    context: impl fmt::Display,
    count: usize,
    problems: impl Iterator<Item = impl fmt::Display>,
) -> fmt::Result {
    let noun = if count == 1 { "problem" } else { "problems" };
    write!(f, "{count} {noun} in {context}")?;
    write_problem_lines(f, count, problems)
}

pub(crate) fn write_problem_lines(
    f: &mut fmt::Formatter<'_>,
    count: usize,
    problems: impl Iterator<Item = impl fmt::Display>,
) -> fmt::Result {
    const SHOWN: usize = 10;
    if count == 0 {
        return Ok(());
    }
    f.write_str(":")?;
    for problem in problems.take(SHOWN) {
        write!(f, "\n  {problem}")?;
    }
    if count > SHOWN {
        write!(f, "\n  ... and {} more", count - SHOWN)?;
    }
    Ok(())
}

impl std::error::Error for SystemError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(error) => Some(error),
            Self::Json(error) => Some(error),
            Self::FileDefinition(report) => report.decode_error(),
            Self::Target(error) => Some(error),
            Self::Native(error) => Some(error),
            Self::NoProcessSystem
            | Self::InvalidType(_)
            | Self::UnknownSystem(_)
            | Self::Definition(_)
            | Self::DefinitionWithMessage { .. } => None,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
#[doc = include_str!("python_links/system/Drive.md")]
pub struct Drive {
    /// Whether the named kind is a microwave drive.
    pub microwave: bool,
    /// The amplitude scale, if published, in radians per nanosecond.
    #[doc = include_str!("python_links/system/Drive/amplitude_scale_rad_per_ns.md")]
    pub amplitude_scale_rad_per_ns: Option<f64>,
}

impl Drive {
    /// Rabi response in radians per nanosecond for an amplitude and transition.
    /// An omitted transition uses levels zero and one. When this drive has no
    /// explicit scale, the qudit's published X calibration supplies it.
    #[doc = include_str!("python_links/system/Drive/rabi_rate_rad_per_ns.md")]
    pub fn rabi_rate_rad_per_ns(
        &self,
        amplitude: f64,
        qudit: &PhysicalQudit,
        transition: Option<[usize; 2]>,
    ) -> Result<f64, SystemError> {
        let transition = transition.unwrap_or([0, 1]);
        let [lower, upper] = transition;
        if lower >= upper {
            return Err(SystemError::Definition(vec![Problem {
                path: "transition".into(),
                kind: ProblemKind::Invalid,
                message: format!(
                    "a transition is (lower, upper) levels, 0 <= lower < upper, as (1, 2); got ({lower}, {upper})"
                ),
                value: Some(json!(transition)),
                fix: None,
            }]));
        }
        let scale = target::scale_for_drive(qudit, self)?;
        Ok(amplitude * target::scale_for_transition(qudit, transition, scale))
    }
}

#[derive(Clone)]
pub(crate) struct RabiResponse {
    callback: Arc<dyn Fn(f64, [i64; 2]) -> f64 + Send + Sync>,
    pub(crate) anharmonicity_rad_per_ns: Option<f64>,
}

impl RabiResponse {
    pub(crate) fn rate(&self, amplitude: f64, transition: [i64; 2]) -> f64 {
        (self.callback)(amplitude, transition)
    }
}

impl fmt::Debug for RabiResponse {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RabiResponse").finish_non_exhaustive()
    }
}

#[derive(Clone, Debug, Default)]
pub(crate) struct RabiResponses(Option<Arc<BTreeMap<i64, RabiResponse>>>);

impl RabiResponses {
    fn insert(&mut self, carrier: i64, response: RabiResponse) {
        Arc::make_mut(self.0.get_or_insert_with(Default::default)).insert(carrier, response);
    }

    pub(crate) fn get(&self, carrier: i64) -> Option<&RabiResponse> {
        self.0.as_ref()?.get(&carrier)
    }

    pub(crate) fn same_as(&self, other: &Self) -> bool {
        match (&self.0, &other.0) {
            (None, None) => true,
            (Some(left), Some(right)) => Arc::ptr_eq(left, right),
            _ => false,
        }
    }
}

/// One stage of a readout receiver's amplifier chain.
#[derive(Clone, Copy, Debug, PartialEq)]
#[doc = include_str!("python_links/system/Amplifier.md")]
pub struct Amplifier {
    /// The stage's power gain in decibels.
    #[doc = include_str!("python_links/system/Amplifier/gain_db.md")]
    pub gain_db: f64,
    /// The input-referred noise temperature in kelvin.
    #[doc = include_str!("python_links/system/Amplifier/noise_temperature_k.md")]
    pub noise_temperature_k: f64,
}

impl Amplifier {
    /// Describe amplifier gain and added noise.
    #[doc = include_str!("python_links/system/Amplifier/new.md")]
    pub const fn new(gain_db: f64, noise_temperature_k: f64) -> Self {
        Self {
            gain_db,
            noise_temperature_k,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
#[doc = include_str!("python_links/system/DispersiveReadout.md")]
pub struct DispersiveReadout {
    /// The resonator frequency when the system specifies it.
    #[doc = include_str!("python_links/system/DispersiveReadout/frequency.md")]
    pub frequency: Option<Frequency>,
    fields: Map<String, Value>,
    phase_rad: f64,
    delay_ns: f64,
    loss_db: f64,
}

impl DispersiveReadout {
    /// Read the validated component fields in their system-file form.
    pub fn fields(&self) -> &Map<String, Value> {
        &self.fields
    }

    /// Dispersive resonator shift in hertz, when specified.
    #[doc = include_str!("python_links/system/DispersiveReadout/dispersive_shift_hz.md")]
    pub fn dispersive_shift_hz(&self) -> Option<f64> {
        self.number("dispersive_shift_hz")
    }

    /// Full-width resonator linewidth in hertz, when specified.
    #[doc = include_str!("python_links/system/DispersiveReadout/linewidth_hz.md")]
    pub fn linewidth_hz(&self) -> Option<f64> {
        self.number("linewidth_hz")
    }

    /// Explicit measurement efficiency. A receiver can derive an effective efficiency.
    #[doc = include_str!("python_links/system/DispersiveReadout/efficiency.md")]
    pub fn efficiency(&self) -> Option<f64> {
        self.number("efficiency")
    }

    /// Assignment probabilities by true level and then reported level.
    #[doc = include_str!("python_links/system/DispersiveReadout/confusion.md")]
    pub fn confusion(&self) -> Option<Vec<Vec<f64>>> {
        reader::confusion_numbers(self.fields.get("confusion")?)
    }

    /// Explicit resonator depletion time in nanoseconds.
    #[doc = include_str!("python_links/system/DispersiveReadout/depletion_ns.md")]
    pub fn depletion_ns(&self) -> Option<f64> {
        self.number("depletion_ns")
    }

    /// Phase shift through the readout receiver, in radians.
    #[doc = include_str!("python_links/system/DispersiveReadout/phase_rad.md")]
    pub fn phase_rad(&self) -> f64 {
        self.phase_rad
    }

    /// Propagation delay through the readout receiver, in nanoseconds.
    #[doc = include_str!("python_links/system/DispersiveReadout/delay_ns.md")]
    pub fn delay_ns(&self) -> f64 {
        self.delay_ns
    }

    /// Power loss before the first amplifier, in decibels.
    #[doc = include_str!("python_links/system/DispersiveReadout/loss_db.md")]
    pub fn loss_db(&self) -> f64 {
        self.loss_db
    }

    /// Explicit steady-state resonator photon number at unit drive amplitude.
    #[doc = include_str!("python_links/system/DispersiveReadout/photons_at_unit_amplitude.md")]
    pub fn photons_at_unit_amplitude(&self) -> Option<f64> {
        self.number("photons_at_unit_amplitude")
    }

    /// Amplifier stages, in the order the received signal passes through them.
    #[doc = include_str!("python_links/system/DispersiveReadout/amplifiers.md")]
    pub fn amplifiers(&self) -> impl Iterator<Item = Amplifier> + '_ {
        self.fields
            .get("amplifiers")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
            .filter_map(|stage| {
                Some(Amplifier::new(
                    stage["gain_db"].as_f64()?,
                    stage["noise_temperature_k"].as_f64()?,
                ))
            })
    }

    /// Revalidate a copy of this readout with the given system-file fields replaced.
    #[doc = include_str!("python_links/system/DispersiveReadout/replace.md")]
    pub fn replace(&self, fields: &Map<String, Value>) -> Result<Self, SystemError> {
        let mut updated = self.input_fields();
        updated.extend(
            fields
                .iter()
                .map(|(name, value)| (name.clone(), value.clone())),
        );
        reader::read_dispersive(&Value::Object(updated))
    }

    fn number(&self, field: &str) -> Option<f64> {
        self.fields.get(field)?.as_f64()
    }

    fn input_fields(&self) -> Map<String, Value> {
        let mut fields = self.fields.clone();
        for (name, value) in [
            ("phase_rad", self.phase_rad),
            ("delay_ns", self.delay_ns),
            ("loss_db", self.loss_db),
        ] {
            if value == 0.0 && value.is_sign_negative() {
                fields.insert(name.into(), json!(value));
            }
        }
        fields
    }
}

/// The readout modality configured for a physical qudit.
#[doc = include_str!("python_links/system/Readout.md")]
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub enum Readout<'a> {
    /// A dispersive receiver with a readout resonator.
    Dispersive(&'a DispersiveReadout),
    /// Fluorescence imaging with assignment errors.
    Fluorescence(&'a FluorescenceReadout),
}

/// An owned, file-backed readout component that can be applied to a qudit.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub enum OwnedReadout {
    /// A dispersive receiver with a readout resonator.
    Dispersive(DispersiveReadout),
    /// Fluorescence imaging with assignment errors.
    Fluorescence(FluorescenceReadout),
}

impl OwnedReadout {
    /// Borrow this component through the ordinary readout view.
    pub fn as_readout(&self) -> Readout<'_> {
        match self {
            Self::Dispersive(readout) => Readout::Dispersive(readout),
            Self::Fluorescence(readout) => Readout::Fluorescence(readout),
        }
    }

    /// Write the component in the form accepted by [`PhysicalQudit::replace`].
    pub fn as_value(&self) -> Value {
        match self {
            Self::Dispersive(readout) => Value::Object(readout.input_fields()),
            Self::Fluorescence(readout) => readout.as_value(),
        }
    }
}

impl Readout<'_> {
    /// Validate an owned copy with the given system-file fields replaced.
    /// The result keeps the receiver's readout modality.
    #[doc = include_str!("python_links/system/Readout/replace.md")]
    pub fn replace(self, fields: &Map<String, Value>) -> Result<OwnedReadout, SystemError> {
        match self {
            Self::Dispersive(readout) => readout.replace(fields).map(OwnedReadout::Dispersive),
            Self::Fluorescence(readout) => readout.replace(fields).map(OwnedReadout::Fluorescence),
        }
    }

    /// The default readout frequency, preserving absolute and offset values.
    /// An absent frequency lets the readout line use the qudit's frequency.
    #[doc = include_str!("python_links/system/Readout/frequency.md")]
    pub fn frequency(self) -> Option<Frequency> {
        match self {
            Self::Dispersive(readout) => readout.frequency,
            Self::Fluorescence(_) => None,
        }
    }
}

impl fmt::Display for Readout<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Dispersive(readout) => readout.fmt(f),
            Self::Fluorescence(readout) => readout.fmt(f),
        }
    }
}

/// A calibrated pulse for a gate on a qudit or coupling.
#[derive(Clone, Debug, PartialEq)]
pub struct Calibration {
    /// Name of the gate the pulse implements.
    pub gate: String,
    /// The two levels of the calibrated transition, when given.
    pub transition: Option<[usize; 2]>,
    fields: Map<String, Value>,
}

impl Calibration {
    /// Read the validated pulse fields in their system-file form.
    pub fn fields(&self) -> &Map<String, Value> {
        &self.fields
    }

    /// Write the gate, transition, and pulse fields in system-file form.
    pub fn as_value(&self) -> Value {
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
    /// The physical carrier ID in the system.
    #[doc = include_str!("python_links/system/PhysicalQudit/index.md")]
    pub index: i64,
    /// Frequency of the transition from level zero to level one.
    #[doc = include_str!("python_links/system/PhysicalQudit/frequency.md")]
    pub frequency: Frequency,
    /// Deviation from equally spaced levels, in hertz.
    #[doc = include_str!("python_links/system/PhysicalQudit/anharmonicity_hz.md")]
    pub anharmonicity_hz: Option<f64>,
    /// The qudit's human-readable label.
    #[doc = include_str!("python_links/system/PhysicalQudit/label.md")]
    pub label: String,
    /// The drive component, when the system provides one.
    #[doc = include_str!("python_links/system/PhysicalQudit/drive.md")]
    pub drive: Option<Drive>,
    /// The dispersive readout component, when the system provides one.
    pub readout: Option<DispersiveReadout>,
    /// Assignment errors for a fluorescence image, when the qudit uses imaging.
    pub fluorescence_readout: Option<FluorescenceReadout>,
    /// Pulse calibrations in system-file order.
    pub calibrations: Vec<Calibration>,
    /// The index of the site where this carrier starts, when stated.
    #[doc = include_str!("python_links/system/PhysicalQudit/site.md")]
    pub site: Option<i64>,
    /// Energy relaxation time in microseconds, as a scalar or per-transition map.
    #[doc = include_str!("python_links/system/PhysicalQudit/t1_us.md")]
    pub t1_us: Value,
    /// Ramsey coherence time in microseconds, as a scalar or per-transition map.
    #[doc = include_str!("python_links/system/PhysicalQudit/t2_star_us.md")]
    pub t2_star_us: Value,
    /// Echo coherence time in microseconds, as a scalar or per-transition map.
    #[doc = include_str!("python_links/system/PhysicalQudit/t2_echo_us.md")]
    pub t2_echo_us: Value,
    /// Equilibrium population of the first excited state for a two-level qudit.
    #[doc = include_str!("python_links/system/PhysicalQudit/thermal_population.md")]
    pub thermal_population: f64,
    /// User-supplied JSON metadata for this qudit.
    #[doc = include_str!("python_links/system/PhysicalQudit/metadata.md")]
    pub metadata: Map<String, Value>,
}

impl PhysicalQudit {
    /// Validate a copy with the given system-file fields and calibration edits.
    /// Calibration edits address a single gate and transition, preserving the other entries.
    #[doc = include_str!("python_links/system/PhysicalQudit/replace.md")]
    pub fn replace(
        &self,
        fields: &Map<String, Value>,
        edits: &[CalibrationEdit],
    ) -> Result<Self, SystemError> {
        let mut input = self.as_value();
        if let Some(Readout::Dispersive(readout)) = self.readout() {
            input["readout"] = Value::Object(readout.input_fields());
        }
        merge_record_fields(&mut input, fields);
        let mut updated = reader::read_qudit_replacement(&input)?;
        pulses::edit_calibrations(&mut updated.calibrations, edits, false)?;
        Ok(updated)
    }

    /// Borrow the configured readout component, regardless of its modality.
    #[doc = include_str!("python_links/system/PhysicalQudit/readout.md")]
    pub fn readout(&self) -> Option<Readout<'_>> {
        if let Some(readout) = &self.fluorescence_readout {
            return Some(Readout::Fluorescence(readout));
        }
        self.readout.as_ref().map(Readout::Dispersive)
    }

    /// Time to wait between readouts, in nanoseconds.
    /// When no delay is supplied, a resonator's linewidth determines the time
    /// for its photon population to fall to one percent.
    #[doc = include_str!("python_links/system/PhysicalQudit/depletion_ns.md")]
    pub fn depletion_ns(&self) -> f64 {
        let Some(readout) = &self.readout else {
            return 0.0;
        };
        readout.depletion_ns().unwrap_or_else(|| {
            readout
                .linewidth_hz()
                .filter(|width| *width > 0.0)
                .map_or(0.0, |width| {
                    100.0_f64.ln() / (2.0 * std::f64::consts::PI * width * 1e-9)
                })
        })
    }

    /// Find the last calibration for the gate and transition. An omitted
    /// transition in a calibration applies to levels zero and one.
    pub fn gate(&self, gate: &str, transition: [usize; 2]) -> Option<&Calibration> {
        self.calibrations
            .iter()
            .rev()
            .find(|row| row.gate == gate && row.transition.unwrap_or([0, 1]) == transition)
    }

    pub(crate) fn readout_unit_photons(&self) -> Option<f64> {
        let readout = self.readout.as_ref()?;
        Some(readout.photons_at_unit_amplitude().unwrap_or_else(|| {
            let amplitude = self
                .gate("readout", [0, 1])
                .and_then(|pulse| pulse.fields().get("amplitude"))
                .and_then(Value::as_f64)
                .filter(|amplitude| *amplitude != 0.0)
                .unwrap_or(1.0);
            4.0 / amplitude.powi(2)
        }))
    }

    /// Write this physical carrier in system-file form.
    pub fn as_value(&self) -> Value {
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
    /// The physical carrier IDs of the two coupled qudits.
    #[doc = include_str!("python_links/system/Coupling/qudits.md")]
    pub qudits: [i64; 2],
    /// Coupling strength in hertz, when the system specifies it.
    #[doc = include_str!("python_links/system/Coupling/strength_hz.md")]
    pub strength_hz: Option<f64>,
    /// Gate calibrations for this pair, in system-file order.
    pub calibrations: Vec<Calibration>,
}

impl Coupling {
    /// Validate a copy with the given system-file fields and calibration edits.
    /// Calibration edits address a single gate and transition, preserving the other entries.
    #[doc = include_str!("python_links/system/Coupling/replace.md")]
    pub fn replace(
        &self,
        fields: &Map<String, Value>,
        edits: &[CalibrationEdit],
    ) -> Result<Self, SystemError> {
        let mut input = self.as_value();
        merge_record_fields(&mut input, fields);
        let mut updated = reader::read_coupling_replacement(&input)?;
        pulses::edit_calibrations(&mut updated.calibrations, edits, true)?;
        Ok(updated)
    }

    /// Read the published controlled-Z pulse for the selected transition.
    #[doc = include_str!("python_links/system/Coupling/get_calibration.md")]
    pub fn get_calibration(&self, gate: crate::Gate, transition: [usize; 2]) -> Option<FluxCZ> {
        if gate != crate::Gate::Cz {
            return None;
        }
        let calibration = self
            .calibrations
            .iter()
            .rev()
            .find(|row| row.gate == "cz" && row.transition.unwrap_or([0, 1]) == transition)?;
        match calibration.pulse()? {
            CalibrationPulse::FluxCZ(pulse) => Some(pulse),
            _ => None,
        }
    }

    /// Write this coupling in system-file form.
    pub fn as_value(&self) -> Value {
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

fn merge_record_fields(input: &mut Value, fields: &Map<String, Value>) {
    input
        .as_object_mut()
        .expect("system records are mappings")
        .extend(
            fields
                .iter()
                .map(|(key, value)| (key.clone(), value.clone())),
        );
}

#[derive(Clone, Debug, PartialEq)]
#[doc = include_str!("python_links/system/ResidualZZ.md")]
pub struct ResidualZZ {
    /// The physical carrier IDs in the order used by `levels`.
    #[doc = include_str!("python_links/system/ResidualZZ/qudits.md")]
    pub qudits: [i64; 2],
    /// The residual frequency shift in hertz.
    #[doc = include_str!("python_links/system/ResidualZZ/rate_hz.md")]
    pub rate_hz: f64,
    /// Restrict the shift to this pair of levels. `None` applies the product
    /// of the two qudits' occupation numbers.
    #[doc = include_str!("python_links/system/ResidualZZ/levels.md")]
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

/// The system's model and its level counts for simulation and spectral data.
#[doc = include_str!("python_links/system/SystemModel.md")]
#[derive(Clone, Debug, PartialEq)]
pub struct SystemModel {
    /// The model selected in the system document, if any.
    pub kind: Option<ModelKind>,
    /// Level counts explicitly supplied for individual physical carrier IDs.
    pub levels: BTreeMap<i64, usize>,
    pub(super) neutral_atom: Option<NeutralAtomModel>,
    pub(super) cat: Option<CatModel>,
}

impl SystemModel {
    /// Return the qudit's level count, using the model's default if omitted.
    /// A system with no model uses the generic default.
    #[doc = include_str!("python_links/system/SystemModel/levels_of.md")]
    pub fn levels_of(&self, qudit: i64) -> usize {
        self.levels
            .get(&qudit)
            .copied()
            .unwrap_or_else(|| self.default_levels())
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
    Inline(InlineSpectrum),
    Registered {
        target: Box<crate::Target>,
        write_reference: bool,
        layout_explicit: bool,
        calibration: Option<RegisteredMeasurement>,
    },
}

#[derive(Clone)]
enum InlineSpectrum {
    Prepared(Arc<Spectrum>),
    Deferred(Arc<OnceLock<Result<Spectrum, dressing::SpectrumError>>>),
}

impl CompileData {
    fn inline(spectrum: Spectrum) -> Self {
        Self::Inline(InlineSpectrum::Prepared(Arc::new(spectrum)))
    }
}

impl InlineSpectrum {
    fn get(&self, system: &QuantumSystem) -> Result<&Spectrum, SystemError> {
        match self {
            Self::Prepared(spectrum) => Ok(spectrum),
            Self::Deferred(spectrum) => spectrum
                .get_or_init(|| {
                    prepare_spectrum(
                        &system.model,
                        &system.qudits,
                        system.exchange_couplings(&system.couplings),
                        system.dress,
                    )
                })
                .as_ref()
                .map_err(|&error| spectrum_preparation_error(error)),
        }
    }
}

/// A validated quantum-system input and its compiler-facing definitions.
/// Physical descriptions are available for inline systems and embedded presets.
#[doc = include_str!("python_links/system/QuantumSystem.md")]
#[derive(Clone)]
pub struct QuantumSystem {
    name: String,
    // In-memory data uses a static label. Copies share all other source labels.
    source: Option<Arc<str>>,
    factory_reference: bool,
    attribution: String,
    model: SystemModel,
    // Physical qudits are fully initialized by the reader. Copies used for
    // calibration definition replacement can share this map.
    qudits: Arc<BTreeMap<i64, PhysicalQudit>>,
    layout: Vec<i64>,
    geometry: SiteGeometry,
    couplings: Vec<Coupling>,
    coupling_operators: BTreeMap<[i64; 2], CustomCouplingOperator>,
    coupling_control_callbacks: BTreeMap<[i64; 2], PairControlCallback>,
    tuning_curves: tuning::SystemCurves,
    residual_zz: Vec<ResidualZZ>,
    readout_crosstalk: Vec<ReadoutCrosstalk>,
    dress: bool,
    clock_ghz: f64,
    written_by: Option<String>,
    control_system: Option<Value>,
    upgrade_notices: Vec<UpgradeNotice>,
    controller_move_rules: BTreeMap<usize, Vec<crate::controller::MoveLine>>,
    link_order: Vec<String>,
    definitions: BTreeMap<String, String>,
    reference_definitions: bool,
    source_calibration: Option<Arc<SourceCalibration>>,
    rabi_responses: RabiResponses,
    compile_data: CompileData,
}

#[derive(Clone, Debug, Default)]
struct SiteGeometry {
    sites: Vec<Vec<f64>>,
    zones: BTreeMap<String, BTreeSet<i64>>,
}

impl QuantumSystem {
    /// Register a physical carrier's nonlinear Rabi response for area pulses.
    ///
    /// The response maps amplitude and drive transition to radians per nanosecond.
    /// Its positive branch must be finite and nondecreasing. The recorder uses
    /// that branch during compilation for literal rotations and reverses the
    /// amplitude for negative rotations. Register the callback after loading a
    /// system definition.
    pub fn set_rabi_response(
        &mut self,
        carrier: i64,
        response: impl Fn(f64, &PhysicalQudit, [i64; 2]) -> f64 + Send + Sync + 'static,
    ) -> Result<(), SystemError> {
        let qudit = self.qudit(carrier).cloned().ok_or_else(|| {
            SystemError::Definition(vec![Problem {
                path: format!("qudits[{carrier}].drive"),
                kind: ProblemKind::Invalid,
                message: "cannot register a Rabi response for an unknown physical carrier".into(),
                value: None,
                fix: None,
            }])
        })?;
        let anharmonicity_rad_per_ns = qudit
            .anharmonicity_hz
            .filter(|&hz| hz != 0.0)
            .map(|hz| std::f64::consts::TAU * hz * 1e-9);
        self.rabi_responses.insert(
            carrier,
            RabiResponse {
                callback: Arc::new(move |amplitude, transition| {
                    response(amplitude, &qudit, transition)
                }),
                anharmonicity_rad_per_ns,
            },
        );
        Ok(())
    }

    pub(crate) fn rabi_responses(&self) -> &RabiResponses {
        &self.rabi_responses
    }

    #[doc = include_str!("python_links/system/QuantumSystem/from_dict.md")]
    pub fn from_dict(input: &Value) -> Result<Self, SystemError> {
        check_dict_type(input)?;
        reader::read(input, None)
    }

    /// Read a system with backend bindings resolved against the supplied instances.
    pub fn from_dict_with_backends<B: crate::backends::Backend>(
        input: &Value,
        backends: &[&B],
    ) -> Result<Self, SystemError> {
        check_dict_type(input)?;
        Self::read_with_backends(input, None, backends)
    }

    fn read_with_backends<B: crate::backends::Backend>(
        input: &Value,
        file: Option<&Path>,
        backends: &[&B],
    ) -> Result<Self, SystemError> {
        reader::read_with_backends(input, file, &|name, id| {
            backends
                .iter()
                .any(|backend| backend.name() == name && backend.backend_id() == Some(id))
        })
    }

    #[doc = include_str!("python_links/system/QuantumSystem/load.md")]
    pub fn load(path: impl AsRef<Path>) -> Result<Self, SystemError> {
        let path = path.as_ref();
        file_diagnostics::read(path, |value| reader::read(value, Some(path)))
    }

    /// Read the system named by `CUDAQ_PULSE_QUANTUM_SYSTEM`.
    ///
    /// Set it to a registered name or to the path of a system file before
    /// running the Rust program. An unset or empty variable is an error.
    pub fn from_env() -> Result<Self, SystemError> {
        let spec = env::var_os(PROCESS_SYSTEM_ENV)
            .filter(|spec| !spec.is_empty())
            .ok_or(SystemError::NoProcessSystem)?;
        if let Some(result) = spec.to_str().and_then(|name| registry::resolve(name, true)) {
            return result;
        }
        Self::from_spec(spec)
    }

    /// Resolve a registered factory, an embedded preset, or a quantum-system file.
    ///
    /// A registered factory or embedded preset takes precedence over a
    /// same-named file. Other existing files and `.json` paths use the file reader.
    pub fn from_spec(spec: impl AsRef<OsStr>) -> Result<Self, SystemError> {
        let spec = spec.as_ref();
        let path = Path::new(spec);
        if let Some(name) = spec.to_str() {
            if let Some(result) = registry::resolve(name, false) {
                return result;
            }
            let json_path = path
                .extension()
                .is_some_and(|extension| extension.eq_ignore_ascii_case("json"));
            let registered = target::registered(name).is_some();
            if registered || (!json_path && !path.is_file()) {
                let stem = name.split_once(':').map_or(name, |(stem, _)| stem);
                if !registered && !target::registered_names().contains(&stem) {
                    return Err(SystemError::UnknownSystem(name.to_owned()));
                }
                return Self::from_dict(&json!({"name": name}))
                    .map(|system| system.with_registered_source(name));
            }
        }
        Self::load(path)
    }

    /// Read a system file with backend bindings resolved against supplied instances.
    pub fn load_with_backends<B: crate::backends::Backend>(
        path: impl AsRef<Path>,
        backends: &[&B],
    ) -> Result<Self, SystemError> {
        let path = path.as_ref();
        file_diagnostics::read(path, |value| {
            Self::read_with_backends(value, Some(path), backends)
        })
    }

    /// Controller description version notices reported by this system read.
    /// Each model and saved/installed version pair is reported once per process.
    /// The controller continues to use its saved settings.
    pub fn upgrade_notices(&self) -> &[UpgradeNotice] {
        &self.upgrade_notices
    }

    /// The system's name.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// The source label for this system, such as its registered name or the file it came from.
    /// The label is excluded from the serialized definition and compile target.
    pub fn source(&self) -> &str {
        self.source.as_deref().unwrap_or("data")
    }

    /// Use a caller-supplied source label. The label identifies provenance
    /// while preserving the system's serialized and compiler-facing data.
    pub fn with_source(mut self, source: impl Into<Arc<str>>) -> Self {
        self.source = Some(source.into());
        self
    }

    fn with_registered_source(self, spec: &str) -> Self {
        self.with_source(format!("quantum system {spec}"))
    }

    fn with_replacement_source(mut self) -> Self {
        self.source = Some(format!("{}.replace()", self.name()).into());
        self
    }

    fn replace_name_layout(
        &self,
        name: Option<&str>,
        layout: Option<&[i64]>,
    ) -> Result<Self, SystemError> {
        if name == Some("") {
            return Err(SystemError::definition_with_message(
                "QuantumSystem.replace(): name must not be empty",
                Vec::new(),
            ));
        }
        let layout = layout
            .map(|layout| reader::replacement_layout(layout, self.qudits()))
            .transpose()?;
        let mut variant = self.clone().with_replacement_source();
        if let Some(name) = name {
            variant.name = name.to_owned();
        }
        if let Some(layout) = layout {
            variant.layout = layout;
        }
        if self.source_calibration.is_some() || self.is_registered_surface17() {
            for &carrier in self.qudits.keys() {
                if let Some(tuning) = self.qudit_flux_tuning(carrier) {
                    variant
                        .tuning_curves
                        .qudits
                        .entry(carrier)
                        .or_insert_with(|| tuning::QuditTuning::Flux(tuning.clone()));
                }
            }
        }
        variant.factory_reference = false;
        variant.source_calibration = None;
        if let CompileData::Registered {
            target,
            write_reference,
            calibration,
            ..
        } = &mut variant.compile_data
        {
            *write_reference = false;
            *calibration = None;
            if variant.layout != target.layout() {
                target.replace_layout(&variant.layout);
            }
        }
        Ok(variant)
    }

    /// The program clock rate in gigahertz.
    pub fn clock_ghz(&self) -> f64 {
        self.clock_ghz
    }

    /// The model and level counts attached to this system.
    #[doc = include_str!("python_links/system/QuantumSystem/model.md")]
    pub fn model(&self) -> &SystemModel {
        &self.model
    }

    #[doc = include_str!("python_links/system/QuantumSystem/qudits.md")]
    pub fn qudits(&self) -> &BTreeMap<i64, PhysicalQudit> {
        &self.qudits
    }

    /// Look up a qudit by physical carrier ID.
    pub fn qudit(&self, index: i64) -> Option<&PhysicalQudit> {
        self.qudits.get(&index)
    }

    /// Look up a qudit by its logical index. Negative indices count from the end.
    pub fn qudit_at(&self, index: isize) -> Result<&PhysicalQudit, Error> {
        let count = self.layout.len();
        let position = if index < 0 {
            count.checked_sub(index.unsigned_abs())
        } else {
            Some(index as usize)
        };
        if let Some(carrier) = position.and_then(|position| self.layout.get(position)) {
            return Ok(&self.qudits[carrier]);
        }

        let owner = if count == 0 {
            "the quantum system has no qudits".to_owned()
        } else {
            let noun = if count == 1 { "qudit" } else { "qudits" };
            format!(
                "quantum system {} has {count} {noun}, indexed 0 to {} (or -{count} to -1)",
                PythonString(&self.name),
                count - 1
            )
        };
        Err(Error::IndexOutOfRange(format!(
            "qudit index {index} is out of range: {owner}"
        )))
    }

    /// Look up a labelled qudit in the logical layout.
    #[doc = include_str!("python_links/system/QuantumSystem/qudit_by_label.md")]
    pub fn qudit_by_label(&self, label: &str) -> Result<&PhysicalQudit, Error> {
        let qudits = self.layout.iter().map(|carrier| &self.qudits[carrier]);
        if !label.is_empty() {
            if let Some(qudit) = qudits.clone().find(|qudit| qudit.label == label) {
                return Ok(qudit);
            }
            if let Some(qudit) = self.qudits.values().find(|qudit| qudit.label == label) {
                return Err(Error::NotFound(format!(
                    "qudit {} is carrier {} of {}, which the layout of quantum system {} leaves out",
                    PythonString(label),
                    qudit.index,
                    self.name,
                    PythonString(&self.name)
                )));
            }
        }
        let labels: Vec<_> = qudits
            .map(|qudit| qudit.label.as_str())
            .filter(|label| !label.is_empty())
            .collect();
        let wanted = label.to_lowercase();
        let hint = labels
            .iter()
            .copied()
            .find(|candidate| candidate.to_lowercase() == wanted)
            .or_else(|| closest(label, &labels))
            .map_or(String::new(), |near| {
                format!("did you mean {}? ", PythonString(near))
            });
        let known = if labels.is_empty() {
            "its qudits have no labels".to_owned()
        } else {
            format!("its labels are {}", labels.join(", "))
        };
        Err(Error::NotFound(format!(
            "quantum system {} has no qudit labelled {}; {hint}{known}",
            PythonString(&self.name),
            PythonString(label)
        )))
    }

    /// Whether each transition of the drive line uses its own carrier.
    pub fn per_transition_carrier(&self, id: i64) -> Option<bool> {
        let qudit = self.qudit(id)?;
        Some(
            self.model
                .per_transition_carrier(qudit, self.model.levels_of(id)),
        )
    }

    /// Physical carrier IDs in logical layout order.
    pub fn layout(&self) -> &[i64] {
        &self.layout
    }

    /// Site positions in micrometres, in site-index order.
    #[doc = include_str!("python_links/system/QuantumSystem/sites.md")]
    pub fn sites(&self) -> &[Vec<f64>] {
        &self.geometry.sites
    }

    /// The sites belonging to each named zone.
    #[doc = include_str!("python_links/system/QuantumSystem/zones.md")]
    pub fn zones(&self) -> &BTreeMap<String, BTreeSet<i64>> {
        &self.geometry.zones
    }

    /// Select qudits by their positions in the layout and preserve the requested
    /// order. Return `None` if any position or its carrier is missing.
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

    /// Find the coupling of two carriers, in either order.
    #[doc = include_str!("python_links/system/QuantumSystem/coupling.md")]
    pub fn coupling(&self, a: i64, b: i64) -> Option<&Coupling> {
        self.couplings
            .iter()
            .find(|c| c.qudits == [a, b] || c.qudits == [b, a])
    }

    /// Measured frequency curve for a physical qudit.
    #[doc = include_str!("python_links/system/QuantumSystem/qudit_tuning.md")]
    pub fn qudit_tuning(&self, carrier: i64) -> Option<&tuning::Table> {
        match self.tuning_curves.qudits.get(&carrier)? {
            tuning::QuditTuning::Table(table) => Some(table),
            tuning::QuditTuning::Flux(_) => None,
        }
    }

    /// Circuit model for a flux-tunable physical qudit.
    pub fn qudit_flux_tuning(&self, carrier: i64) -> Option<&tuning::FluxTuning> {
        if let Some(tuning) = self.tuning_curves.qudits.get(&carrier) {
            return match tuning {
                tuning::QuditTuning::Flux(flux) => Some(flux),
                tuning::QuditTuning::Table(_) => None,
            };
        }
        if let Some(tuning) = self
            .source_calibration
            .as_ref()
            .and_then(|source| source.tunings.get(&carrier))
        {
            return tuning.as_ref();
        }
        if self.is_registered_surface17() {
            return measurement::surface17_flux_tuning(&self.qudit(carrier)?.label);
        }
        None
    }

    fn is_registered_surface17(&self) -> bool {
        self.name == "transmon_surface17"
            && matches!(
                self.compile_data,
                CompileData::Registered {
                    write_reference: true,
                    ..
                }
            )
    }

    fn has_qudit_tuning(&self, carrier: i64) -> bool {
        self.tuning_curves.qudits.contains_key(&carrier)
            || self.qudit_flux_tuning(carrier).is_some()
    }

    /// Measured exchange control for a pair, in either order.
    #[doc = include_str!("python_links/system/QuantumSystem/coupling_control.md")]
    pub fn coupling_control(&self, a: i64, b: i64) -> Option<&tuning::CouplingControl> {
        self.tuning_curves.controls.get(&[a.min(b), a.max(b)])
    }

    #[doc = include_str!("python_links/system/QuantumSystem/residual_zz.md")]
    pub fn residual_zz(&self) -> &[ResidualZZ] {
        &self.residual_zz
    }

    pub(crate) fn simulation_interactions(&self) -> crate::target::SimulationInteractions {
        use crate::target::SimulationFrequencyReference;

        let exchange = match self.model.kind {
            Some(ModelKind::Oscillator | ModelKind::Transmon) => self
                .exchange_couplings(&self.couplings)
                .map(|coupling| Coupling {
                    qudits: coupling.qudits,
                    strength_hz: coupling.strength_hz,
                    calibrations: Vec::new(),
                })
                .collect(),
            _ => Vec::new(),
        };
        crate::target::SimulationInteractions {
            exchange,
            operators: self.coupling_operators.values().cloned().collect(),
            control_callbacks: self.coupling_control_callbacks.values().cloned().collect(),
            residual_zz: self.residual_zz.clone(),
            cat: self
                .model
                .cat()
                .map(|model| CatSimulation::new(self, model)),
            dressed_frames: self.dress,
            reference: match self.qudits.values().next().map(|qudit| qudit.frequency) {
                Some(Frequency::Offset(_)) => SimulationFrequencyReference::SharedReference,
                Some(Frequency::OwnCarrier) => SimulationFrequencyReference::OwnCarrier,
                _ => SimulationFrequencyReference::Absolute,
            },
        }
    }

    /// Directed resonator shifts in system-file order.
    #[doc = include_str!("python_links/system/QuantumSystem/readout_crosstalk.md")]
    pub fn readout_crosstalk(&self) -> &[ReadoutCrosstalk] {
        &self.readout_crosstalk
    }

    /// The validated controller configuration in its system-file form, if present.
    pub fn control_system(&self) -> Option<&Value> {
        self.control_system.as_ref()
    }

    /// Read the scalar settings of a controller by its zero-based index.
    pub fn controller_settings(
        &self,
        index: usize,
    ) -> Result<Option<crate::controller::ControllerSettings>, SystemError> {
        self.control_configuration()
            .and_then(|control| control.controller(index))
            .map(|controller| controller.settings())
            .transpose()
    }

    /// Read a named classical link from the configured control system.
    pub fn classical_link(
        &self,
        name: &str,
    ) -> Result<Option<crate::classical::Link>, crate::classical::LinkError> {
        self.control_configuration()
            .map_or(Ok(None), |control| control.link(name))
    }

    /// Select the backend this controller names from the supplied instances.
    pub fn controller_backend<'a, B: crate::backends::Backend>(
        &self,
        controller: usize,
        backends: &[&'a B],
    ) -> Option<&'a B> {
        let identity = self
            .control_configuration()?
            .controller(controller)?
            .backend()?;
        backends.iter().copied().find(|backend| {
            backend.name() == identity.name
                && identity
                    .id
                    .is_none_or(|id| backend.backend_id() == Some(id))
        })
    }

    fn system_format(&self) -> &'static str {
        let has_backend = self
            .control_system()
            .and_then(|control| control["controllers"].as_array())
            .is_some_and(|controllers| controllers.iter().any(|row| row["backend"].is_object()));
        if has_backend {
            BACKEND_FORMAT
        } else if self.mlir_definitions().is_empty() {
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
            .map_or(Some(0), crate::controller::nonnegative_count)
    }

    /// Which lines share this controller's waveform storage.
    #[doc = include_str!("python_links/system/QuantumSystem/controller_waveform_memory.md")]
    pub fn controller_waveform_memory(
        &self,
        index: usize,
    ) -> Option<crate::controller::WaveformMemoryScope> {
        let controller = self.control_system.as_ref()?["controllers"].get(index)?;
        controller.get("waveform_memory").map_or(
            Some(crate::controller::WaveformMemoryScope::default()),
            crate::controller::waveform_memory_scope,
        )
    }

    /// Maximum waveform samples per storage bank, when bounded.
    #[doc = include_str!("python_links/system/QuantumSystem/controller_waveform_memory_samples.md")]
    pub fn controller_waveform_memory_samples(&self, index: usize) -> Option<i64> {
        self.control_system.as_ref()?["controllers"].get(index)?["waveform_memory_samples"].as_i64()
    }

    /// Maximum number of distinct tone frequencies on one line, when bounded.
    #[doc = include_str!("python_links/system/QuantumSystem/controller_max_frequencies_per_line.md")]
    pub fn controller_max_frequencies_per_line(&self, index: usize) -> Option<i64> {
        self.control_system.as_ref()?["controllers"].get(index)?["max_frequencies_per_line"]
            .as_i64()
    }

    /// Maximum drives and readouts per controller program, when bounded.
    #[doc = include_str!("python_links/system/QuantumSystem/controller_max_pulses.md")]
    pub fn controller_max_pulses(&self, index: usize) -> Option<i64> {
        self.control_system.as_ref()?["controllers"].get(index)?["max_pulses"].as_i64()
    }

    /// Maximum waveform envelope magnitude on this controller, when bounded.
    #[doc = include_str!("python_links/system/QuantumSystem/controller_max_amplitude.md")]
    pub fn controller_max_amplitude(&self, index: usize) -> Option<f64> {
        self.control_system.as_ref()?["controllers"].get(index)?["max_amplitude"].as_f64()
    }

    /// Read a physical drive line by controller index and its index in that controller.
    pub fn controller_drive_line(
        &self,
        controller: usize,
        line: usize,
    ) -> Result<Option<crate::controller::DriveLine>, crate::controller::LineError> {
        self.controller_line_record(controller, "drive_lines", line)
            .map(crate::controller::DriveLine::from_dict)
            .transpose()
    }

    /// Read a physical readout line by controller index and its index in that controller.
    pub fn controller_readout_line(
        &self,
        controller: usize,
        line: usize,
    ) -> Result<Option<crate::controller::ReadoutLine>, crate::controller::LineError> {
        self.controller_line_record(controller, "readout_lines", line)
            .map(crate::controller::ReadoutLine::from_dict)
            .transpose()
    }

    fn controller_line_record(&self, controller: usize, role: &str, line: usize) -> Option<&Value> {
        self.control_system()?
            .get("controllers")?
            .get(controller)?
            .get(role)?
            .get(line)
    }

    /// The return delay in nanoseconds for each qudit reached by a readout line.
    #[doc = include_str!("python_links/system/QuantumSystem/readout_return_delays_ns.md")]
    pub fn readout_return_delays_ns(
        &self,
        controller: usize,
        line: usize,
    ) -> Option<BTreeMap<i64, f64>> {
        let line = self.controller_line_record(controller, "readout_lines", line)?;
        let qudits = crate::target::line_carriers(line).collect::<Vec<_>>();
        crate::controller::acquisition::return_delays_ns(line.get("return_delay_ns"), &qudits).ok()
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

    /// Read the measured charge coupling in hertz for two coupled physical carriers.
    /// Carrier order is independent of the auxiliary-first labels in the calibration.
    #[doc = include_str!("python_links/system/QuantumSystem/measured_charge_coupling_hz.md")]
    pub fn measured_charge_coupling_hz(&self, a: i64, b: i64) -> Option<f64> {
        let coupling = self.coupling(a, b)?;
        let a = &self.qudit(a)?.label;
        let b = &self.qudit(b)?.label;
        self.measurement_calibration()?
            .fitted_charge_coupling(a, b)
            .or_else(|| {
                let source = self.source_calibration.as_ref()?;
                if self.is_registered_surface17() && source.couplings.contains(coupling) {
                    measurement::surface17_measurement().fitted_charge_coupling(a, b)
                } else {
                    None
                }
            })
    }

    /// Named calibration definitions published with the system.
    #[doc = include_str!("python_links/system/QuantumSystem/mlir_definitions.md")]
    pub fn mlir_definitions(&self) -> &BTreeMap<String, String> {
        match &self.compile_data {
            CompileData::Inline(_) => &self.definitions,
            CompileData::Registered { target, .. } => target.calibration_definitions(),
        }
    }

    /// Look up a calibration name to pass to the kernel's `call_gate` operation.
    #[doc = include_str!("python_links/system/QuantumSystem/gate.md")]
    pub fn gate(&self, name: &str) -> Result<crate::StoredGate, crate::Error> {
        crate::StoredGate::find(name, self.name(), self.mlir_definitions())
    }

    /// Replace the definitions after checking each callee.
    ///
    /// Use the compile target to serialize replacements on a registered system.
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
            CompileData::Inline(spectrum) => spectrum.get(self).ok()?.frequency(id),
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
            CompileData::Inline(spectrum) => spectrum.get(self)?.transition_frequencies(id),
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

    /// Build a compile target from the system's spectral data, layout, and calibrations.
    pub fn target(&self) -> Result<crate::Target, SystemError> {
        use crate::compiler::ScheduledLineComponent;

        let mut line_components: BTreeMap<_, _> = self
            .tuning_curves
            .qudits
            .iter()
            .map(|(&carrier, tuning)| {
                let component = match tuning {
                    tuning::QuditTuning::Table(table) => {
                        ScheduledLineComponent::TuningTable(table.clone())
                    }
                    tuning::QuditTuning::Flux(flux) => {
                        ScheduledLineComponent::FluxTuning(flux.clone())
                    }
                };
                (vec![carrier], component)
            })
            .chain(self.tuning_curves.controls.iter().map(|(pair, control)| {
                (
                    pair.to_vec(),
                    ScheduledLineComponent::CouplingControl(control.clone()),
                )
            }))
            .collect();
        if self.source_calibration.is_some() || self.is_registered_surface17() {
            line_components.extend(
                self.qudits
                    .keys()
                    .filter(|&carrier| !self.tuning_curves.qudits.contains_key(carrier))
                    .filter_map(|&carrier| {
                        let flux = self.qudit_flux_tuning(carrier)?;
                        Some((
                            vec![carrier],
                            ScheduledLineComponent::FluxTuning(flux.clone()),
                        ))
                    }),
            );
        }
        let linear_drives = self
            .qudits
            .values()
            .filter_map(|qudit| {
                let scale = target::linear_drive_scale(qudit).ok()??;
                if !scale.is_finite() || scale == 0.0 {
                    return None;
                }
                Some((
                    qudit.index,
                    crate::target::LinearDrive {
                        scale,
                        anharmonicity_rad_per_ns: qudit
                            .anharmonicity_hz
                            .filter(|&hz| hz != 0.0)
                            .map(|hz| std::f64::consts::TAU * hz * 1e-9),
                        ladder: qudit.frequency != Frequency::OwnCarrier
                            || qudit.anharmonicity_hz.is_some(),
                    },
                ))
            })
            .collect();
        let (mut target, is_inline) = match &self.compile_data {
            CompileData::Inline(spectrum) => {
                let value = target::document(self, spectrum.get(self)?)?;
                let bytes = serde_json::to_vec(&value).map_err(SystemError::Json)?;
                let mut target = crate::Target::from_json(bytes).map_err(SystemError::Target)?;
                target.set_system_name(&self.name);
                target.set_unit_warning_carriers(
                    self.qudits.values().map(|q| q.frequency.compiler_hz()),
                );
                target.set_system_readout_crosstalk(self.simulation_readout_crosstalk());
                (target, true)
            }
            CompileData::Registered {
                target,
                write_reference,
                ..
            } => {
                let mut target = target.as_ref().clone();
                target.set_system_name(&self.name);
                if !*write_reference {
                    target.set_system_format(self.system_format());
                }
                (target, false)
            }
        };
        target.set_shot_system(self);
        target.set_linear_drives(linear_drives);
        target.set_line_components(line_components);
        if !self.sites().is_empty() {
            target
                .set_move_sites(
                    self.qudits
                        .values()
                        .filter_map(|qudit| qudit.site.map(|site| (qudit.index, site))),
                )
                .map_err(SystemError::Target)?;
        }
        if !is_inline {
            return Ok(target);
        }
        for (index, (_, line)) in self.authored_move_lines().enumerate() {
            let index = i64::try_from(index).expect("move lines fit the target index");
            target
                .attach_move_rule(index, line.clone())
                .map_err(SystemError::Target)?;
        }
        let mut stop_dead_cycles = 0;
        let mut round_trip_ns = BTreeMap::new();
        let controllers = self
            .control_system()
            .and_then(|system| system["controllers"].as_array());
        for (index, controller) in controllers.into_iter().flatten().enumerate() {
            stop_dead_cycles = stop_dead_cycles.max(
                self.controller_acquisition_stop_dead_cycles(index)
                    .unwrap_or_default(),
            );
            for (position, line) in controller["readout_lines"]
                .as_array()
                .into_iter()
                .flatten()
                .enumerate()
            {
                if line.get("return_delay_ns").is_none() {
                    continue;
                }
                for (qudit, returned) in self
                    .readout_return_delays_ns(index, position)
                    .into_iter()
                    .flatten()
                {
                    if returned > 0.0 {
                        let fine = target.native_control().readout_fine_delay_ns(qudit);
                        round_trip_ns
                            .entry(qudit)
                            .and_modify(|ns: &mut f64| *ns = ns.max(returned + fine))
                            .or_insert(returned + fine);
                    }
                }
            }
        }
        target.acquisition_timing =
            crate::controller::acquisition::AcquisitionTiming::new(stop_dead_cycles, round_trip_ns);
        Ok(target)
    }

    /// Return the inline definition or registered reference as system-file data.
    ///
    /// Rust callbacks registered in memory are outside the system-file format.
    /// Use [Self::try_as_dict] to reject systems with custom coupling callbacks.
    #[doc = include_str!("python_links/system/QuantumSystem/as_dict.md")]
    pub fn as_dict(&self) -> Value {
        if self.factory_reference {
            let mut fields =
                json!({"format": SYSTEM_FORMAT, "name": self.name, "layout": self.layout});
            if let Some(writer) = &self.written_by {
                fields["written_by"] = json!(writer);
            }
            if self.reference_definitions {
                self.write_definitions(&mut fields);
            }
            return fields;
        }
        if let CompileData::Registered {
            write_reference: true,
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
            if self.reference_definitions {
                self.write_definitions(&mut fields);
            }
            return fields;
        }
        let (qudits, couplings) = self
            .source_calibration
            .as_ref()
            .map_or((self.qudits(), &self.couplings), |source| {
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
        self.tuning_curves.write(&mut fields, couplings);
        self.write_definitions(&mut fields);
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

    fn write_definitions(&self, fields: &mut Value) {
        if self.mlir_definitions().is_empty() {
            return;
        }
        fields["format"] = json!(self.system_format());
        let definitions: BTreeMap<_, _> = self
            .mlir_definitions()
            .iter()
            .map(|(name, source)| (name, source.split('\n').collect::<Vec<_>>()))
            .collect();
        fields["calibrations"] = json!({
            "format": "cudaq-pulse.calibrations/1",
            "definitions": definitions,
        });
    }
}

/// A sequence of logical qudits from a system, retaining their carrier IDs.
#[doc = include_str!("python_links/system/Register.md")]
pub struct Register<'a> {
    system: &'a QuantumSystem,
    carriers: Vec<i64>,
}

impl<'a> Register<'a> {
    /// The physical carrier IDs in register order.
    pub fn carriers(&self) -> &[i64] {
        &self.carriers
    }

    /// Iterate through the physical qudits in register order.
    pub fn qudits(&self) -> impl ExactSizeIterator<Item = &'a PhysicalQudit> + '_ {
        let system = self.system;
        self.carriers.iter().map(move |id| &system.qudits[id])
    }
}

fn check_dict_type(input: &Value) -> Result<(), SystemError> {
    let input_type = match input {
        Value::Object(_) => return Ok(()),
        Value::Array(_) => "list",
        Value::String(_) => "str",
        Value::Bool(_) => "bool",
        Value::Number(number) if number.as_str().contains(['.', 'e', 'E']) => "float",
        Value::Number(_) => "int",
        Value::Null => "NoneType",
    };
    Err(SystemError::InvalidType(input_type))
}

fn spectral_problem(id: i64, error: dressing::SpectrumError) -> SystemError {
    SystemError::Definition(vec![Problem {
        path: format!("qudits[{id}]"),
        kind: ProblemKind::Invalid,
        message: error.to_string(),
        value: None,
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

fn derive_spectrum<'a>(
    model: &SystemModel,
    qudits: &BTreeMap<i64, PhysicalQudit>,
    couplings: impl IntoIterator<Item = &'a Coupling>,
    dress: bool,
) -> Result<Spectrum, SystemError> {
    prepare_spectrum(model, qudits, couplings, dress).map_err(spectrum_preparation_error)
}

fn prepare_spectrum<'a>(
    model: &SystemModel,
    qudits: &BTreeMap<i64, PhysicalQudit>,
    couplings: impl IntoIterator<Item = &'a Coupling>,
    dress: bool,
) -> Result<Spectrum, dressing::SpectrumError> {
    let bare = qudits
        .iter()
        .map(|(&index, qudit)| (index, bare_qudit(qudit, model.levels_of(index))))
        .collect();
    let exchanges = couplings
        .into_iter()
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
        model.kind.unwrap_or(ModelKind::Generic).spectral_ladder(),
        bare,
        exchanges,
        dress,
    )
}

fn spectrum_preparation_error(error: dressing::SpectrumError) -> SystemError {
    SystemError::Definition(vec![Problem {
        path: "couplings".into(),
        kind: ProblemKind::Invalid,
        message: error.to_string(),
        value: None,
        fix: None,
    }])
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
            assert_eq!(system.qudit_freq(), preset.carrier_frequencies);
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
    fn registered_overrides_still_use_the_system_file_rules() {
        let error = QuantumSystem::from_dict(&json!({
            "name": "transmon_lattice:4", "clock_ghz": 2.0
        }))
        .err()
        .unwrap();
        assert_eq!(error.problems()[0].path, "name");
        assert_eq!(error.problems()[0].kind, ProblemKind::Unsupported);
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
        assert!(updated.same_recording_document(&persisted));
        assert!(!original.same_recording_document(&updated));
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
        let original = QuantumSystem::from_dict(&input).unwrap();
        let mut system = original.clone();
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
        assert!(std::ptr::eq(system.qudits(), original.qudits()));
        assert!(system.mlir_definitions().is_empty());
        assert_eq!(original.mlir_definitions(), &definitions);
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
