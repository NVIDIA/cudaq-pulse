// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::fmt::{self, Display};

use serde_json::Value;

use super::{
    Amplifier, Calibration, Coupling, DispersiveReadout, Drive, Frequency, MeasurementCalibration,
    PhysicalQudit, Problem, QuantumSystem, QuditHandle, ReadoutChi, ReadoutCrosstalk, Register,
    ResidualZZ,
};
use crate::formatting::{PythonFloat, PythonOption, PythonString, PythonTuple};

impl Display for QuantumSystem {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let count = self.layout().len();
        let units = if count == 1 { "qudit" } else { "qudits" };
        write!(f, "<QuantumSystem {} ({count} {units})>", self.name())
    }
}

impl Display for Register<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("Register([")?;
        for (index, carrier) in self.carriers().iter().enumerate() {
            let logical = self
                .system
                .layout()
                .iter()
                .position(|candidate| candidate == carrier)
                .ok_or(fmt::Error)?;
            if index > 0 {
                f.write_str(", ")?;
            }
            write!(f, "{logical}")?;
        }
        f.write_str("])")
    }
}

impl Display for QuditHandle<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "<Qudit {} -> {} {} of {}>",
            self.logical(),
            self.carrier_kind(),
            self.carrier(),
            self.system().name(),
        )
    }
}

impl Display for MeasurementCalibration {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "<Calibration {} ({})>",
            self.name(),
            self.measurement_run()
        )
    }
}

impl Display for PhysicalQudit {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "PhysicalQudit(index={}, frequency_hz={}, t1_us=",
            self.index, self.frequency
        )?;
        write_decay(f, &self.t1_us)?;
        f.write_str(", t2_star_us=")?;
        write_decay(f, &self.t2_star_us)?;
        write!(
            f,
            ", anharmonicity_hz={}, label={}, drive={}, readout=",
            PythonOption(self.anharmonicity_hz.map(PythonFloat)),
            PythonString(&self.label),
            PythonOption(self.drive.as_ref()),
        )?;
        if let Some(readout) = &self.fluorescence_readout {
            write!(f, "{readout}")?;
        } else {
            write!(f, "{}", PythonOption(self.readout.as_ref()))?;
        }
        f.write_str(", t2_echo_us=")?;
        write_decay(f, &self.t2_echo_us)?;
        write!(
            f,
            ", thermal_population={}, calibrations=",
            PythonFloat(self.thermal_population)
        )?;
        write_calibrations(f, &self.calibrations)?;
        f.write_str(", metadata=")?;
        write_dictionary(f, &self.metadata, false)?;
        if let Some(site) = self.site {
            write!(f, ", site={site}")?;
        }
        f.write_str(")")
    }
}

fn write_decay(f: &mut fmt::Formatter<'_>, value: &Value) -> fmt::Result {
    match value {
        Value::Object(entries) => write_dictionary(f, entries, true),
        value => write_json(f, value),
    }
}

fn write_dictionary(
    f: &mut fmt::Formatter<'_>,
    entries: &serde_json::Map<String, Value>,
    transition_keys: bool,
) -> fmt::Result {
    f.write_str("{")?;
    for (index, (key, value)) in entries.iter().enumerate() {
        if index != 0 {
            f.write_str(", ")?;
        }
        if transition_keys {
            f.write_str(key)?;
        } else {
            write!(f, "{}", PythonString(key))?;
        }
        f.write_str(": ")?;
        write_json(f, value)?;
    }
    f.write_str("}")
}

fn write_json(f: &mut fmt::Formatter<'_>, value: &Value) -> fmt::Result {
    match value {
        Value::Null => f.write_str("None"),
        Value::Bool(true) => f.write_str("True"),
        Value::Bool(false) => f.write_str("False"),
        Value::Number(_) => write_number(f, value),
        Value::String(value) => write!(f, "{}", PythonString(value)),
        Value::Array(values) => {
            f.write_str("[")?;
            for (index, value) in values.iter().enumerate() {
                if index != 0 {
                    f.write_str(", ")?;
                }
                write_json(f, value)?;
            }
            f.write_str("]")
        }
        Value::Object(entries) => write_dictionary(f, entries, false),
    }
}

impl Display for Problem {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if !self.path.is_empty() {
            write!(f, "{}: ", self.path)?;
        }
        f.write_str(&self.message)?;
        if let Some(fix) = self.fix.as_deref().filter(|fix| !fix.is_empty()) {
            write!(f, "; {fix}")?;
        }
        Ok(())
    }
}

impl Display for Drive {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let kind = if self.microwave {
            "MicrowaveDrive"
        } else {
            "Drive"
        };
        write!(f, "{kind}(")?;
        if let Some(scale) = self.amplitude_scale_rad_per_ns {
            write!(f, "amplitude_scale_rad_per_ns={}", PythonFloat(scale))?;
        }
        f.write_str(")")
    }
}

impl Display for Amplifier {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "Amplifier(gain_db={}, noise_temperature_k={})",
            PythonFloat(self.gain_db),
            PythonFloat(self.noise_temperature_k),
        )
    }
}

impl Display for DispersiveReadout {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("DispersiveReadout(")?;
        let mut separator = "";
        if let Some(frequency) = self
            .frequency
            .filter(|value| *value != Frequency::OwnCarrier)
        {
            write!(f, "frequency_hz={frequency}")?;
            separator = ", ";
        }
        let fields = self.fields();
        for name in [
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
        ] {
            let Some(value) = fields.get(name).filter(|value| !value.is_null()) else {
                continue;
            };
            write!(f, "{separator}{name}=")?;
            match name {
                "confusion" => write_tuple(f, value, |f, row| write_tuple(f, row, write_number))?,
                "amplifiers" => write_tuple(f, value, write_amplifier)?,
                _ => write_number(f, value)?,
            }
            separator = ", ";
        }
        f.write_str(")")
    }
}

fn write_tuple(
    f: &mut fmt::Formatter<'_>,
    value: &Value,
    write_element: impl Fn(&mut fmt::Formatter<'_>, &Value) -> fmt::Result,
) -> fmt::Result {
    let values = value.as_array().ok_or(fmt::Error)?;
    f.write_str("(")?;
    for (index, element) in values.iter().enumerate() {
        if index != 0 {
            f.write_str(", ")?;
        }
        write_element(f, element)?;
    }
    if values.len() == 1 {
        f.write_str(",")?;
    }
    f.write_str(")")
}

fn write_amplifier(f: &mut fmt::Formatter<'_>, stage: &Value) -> fmt::Result {
    f.write_str("Amplifier(gain_db=")?;
    write_number(f, &stage["gain_db"])?;
    f.write_str(", noise_temperature_k=")?;
    write_number(f, &stage["noise_temperature_k"])?;
    f.write_str(")")
}

fn write_number(f: &mut fmt::Formatter<'_>, value: &Value) -> fmt::Result {
    let number = value.as_number().ok_or(fmt::Error)?;
    if number.is_f64() {
        write!(f, "{}", PythonFloat(number.as_f64().ok_or(fmt::Error)?))
    } else if number.as_str() == "-0" {
        f.write_str("0")
    } else {
        f.write_str(number.as_str())
    }
}

impl Display for Calibration {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let (name, fields): (&str, &[&str]) = match self.gate.as_str() {
            "x" | "x90" | "y" | "y90" => (
                "DragPulse",
                &[
                    "duration_ns",
                    "sigma_ns",
                    "amplitude",
                    "beta_ns",
                    "phase_rad",
                    "area_rad",
                ],
            ),
            "z" | "s" | "t" => ("VirtualZ", &["phase_rad"]),
            "readout" => (
                "ReadoutPulse",
                &["duration_ns", "amplitude", "sigma_ns", "integration_ns"],
            ),
            "cz" => (
                "FluxCZ",
                &["duration_ns", "buffer_ns", "interaction_frequency_hz"],
            ),
            gate => return write!(f, "Calibration(gate={})", PythonString(gate)),
        };
        write!(f, "{name}(")?;
        let mut separator = "";
        for &field in fields {
            let Some(value) = self.fields().get(field).filter(|value| !value.is_null()) else {
                continue;
            };
            if name == "DragPulse"
                && matches!(field, "beta_ns" | "phase_rad")
                && value.as_f64() == Some(0.0)
            {
                continue;
            }
            write!(f, "{separator}{field}=")?;
            write_number(f, value)?;
            separator = ", ";
        }
        f.write_str(")")
    }
}

impl Display for Coupling {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "Coupling(qudits={}, strength_hz={}, calibrations=",
            PythonTuple(&self.qudits),
            PythonOption(self.strength_hz.map(PythonFloat)),
        )?;
        write_calibrations(f, &self.calibrations)?;
        f.write_str(")")
    }
}

fn write_calibrations(f: &mut fmt::Formatter<'_>, calibrations: &[Calibration]) -> fmt::Result {
    f.write_str("{")?;
    for (index, calibration) in calibrations.iter().enumerate() {
        if index != 0 {
            f.write_str(", ")?;
        }
        let gate = PythonString(&calibration.gate);
        if let Some(transition) = calibration.transition.filter(|&pair| pair != [0, 1]) {
            write!(f, "({gate}, {})", PythonTuple(&transition))?;
        } else {
            write!(f, "{gate}")?;
        }
        write!(f, ": {calibration}")?;
    }
    f.write_str("}")
}

impl Display for ResidualZZ {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "ResidualZZ(qudits={}, rate_hz={}",
            PythonTuple(&self.qudits),
            PythonFloat(self.rate_hz)
        )?;
        if let Some(levels) = self.levels {
            write!(f, ", levels={}", PythonTuple(&levels))?;
        }
        f.write_str(")")
    }
}

impl Display for ReadoutCrosstalk {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "ReadoutCrosstalk(resonator_of={}, qudit={}, chi_hz=",
            self.resonator_of, self.qudit
        )?;
        match &self.chi_hz {
            ReadoutChi::Constant(value) => write!(f, "{}", PythonFloat(*value))?,
            ReadoutChi::ByLevel(values) => {
                let values: Vec<_> = values.iter().copied().map(PythonFloat).collect();
                write!(f, "{}", PythonTuple(&values))?;
            }
        }
        f.write_str(")")
    }
}
