// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::fmt::{self, Display};

use super::{
    Adc, Amplifier, Attenuator, Cable, Dac, DigitalLink, Discriminator, FineDelay, Input, Line,
    LineEnd, Memory, Output, Port, QuantumElement, Reference, Sequencer, Stage, System, Tones,
    Wire, WireSource, WireTarget,
};
use crate::formatting::{PythonFloat, PythonString};

impl Display for Reference {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Reference(ghz={})", PythonFloat(self.ghz))
    }
}

impl Display for Sequencer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "Sequencer(clock_ghz={}, reference=",
            PythonFloat(self.clock_ghz)
        )?;
        write_optional(f, self.reference.as_deref())?;
        write!(f, ", issue_cycles={})", self.issue_cycles)
    }
}

impl Display for Dac {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "DAC(rate_ghz={}, grid_samples={}, min_samples={})",
            PythonFloat(self.rate_ghz),
            self.grid_samples,
            self.min_samples
        )
    }
}

impl Display for Adc {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "ADC(rate_ghz={}, pipeline_ns={})",
            PythonFloat(self.rate_ghz),
            PythonFloat(self.pipeline_ns)
        )
    }
}

impl Display for Tones {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Tones(count={})", self.count)
    }
}

impl Display for Memory {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Memory(samples={})", self.samples)
    }
}

impl Display for Discriminator {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "Discriminator(latency_ns={})",
            PythonFloat(self.latency_ns)
        )
    }
}

impl Display for DigitalLink {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "DigitalLink(latency_ns={})",
            PythonFloat(self.latency_ns)
        )
    }
}

impl Display for FineDelay {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "FineDelay(step_ns={}, range_ns={})",
            PythonFloat(self.step_ns),
            PythonFloat(self.range_ns)
        )
    }
}

fn write_band(f: &mut fmt::Formatter<'_>, band: Option<[f64; 2]>) -> fmt::Result {
    if let Some([low, high]) = band {
        write!(f, ", band_hz=({}, {})", PythonFloat(low), PythonFloat(high))?;
    }
    f.write_str(")")
}

impl Display for Cable {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "Cable(delay_ns={}, loss_db={}",
            PythonFloat(self.delay_ns),
            PythonFloat(self.loss_db)
        )?;
        write_band(f, self.band_hz)
    }
}

impl Display for Attenuator {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Attenuator(db={}", PythonFloat(self.db))?;
        write_band(f, self.band_hz)
    }
}

impl Display for Amplifier {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "Amplifier(gain_db={}, delay_ns={}",
            PythonFloat(self.gain_db),
            PythonFloat(self.delay_ns)
        )?;
        write_band(f, self.band_hz)
    }
}

impl Display for Stage {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Cable(value) => value.fmt(f),
            Self::Attenuator(value) => value.fmt(f),
            Self::Amplifier(value) => value.fmt(f),
            Self::Custom {
                delay_ns,
                gain_db,
                band_hz,
            } => {
                write!(
                    f,
                    "Stage(delay_ns={}, gain_db={}",
                    PythonFloat(*delay_ns),
                    PythonFloat(*gain_db)
                )?;
                match band_hz {
                    Some(_) => write_band(f, *band_hz),
                    None => f.write_str(", band_hz=None)"),
                }
            }
        }
    }
}

impl Display for Output {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Output(sequencer={}, dacs=(", self.sequencer)?;
        for (index, dac) in self.dacs.iter().enumerate() {
            if index != 0 {
                f.write_str(", ")?;
            }
            dac.fmt(f)?;
        }
        if self.dacs.len() == 1 {
            f.write_str(",")?;
        }
        write!(
            f,
            "), tones={}, memory={}, fine_delay=",
            self.tones, self.memory
        )?;
        write_optional(f, self.fine_delay.as_deref())?;
        f.write_str(")")
    }
}

impl Display for Input {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "Input(sequencer={}, adc={}, discriminator={}, tones={})",
            self.sequencer, self.adc, self.discriminator, self.tones
        )
    }
}

impl Display for Wire {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("Wire(source=")?;
        match &self.source {
            WireSource::Input(input) => input.fmt(f)?,
            WireSource::Discriminator(discriminator) => discriminator.fmt(f)?,
        }
        f.write_str(", target=")?;
        match &self.target {
            WireTarget::Sequencer(sequencer) => sequencer.fmt(f)?,
            WireTarget::Output(output) => output.fmt(f)?,
        }
        f.write_str(", via=")?;
        write_optional(f, self.via.as_deref())?;
        f.write_str(")")
    }
}

impl Display for QuantumElement {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "QuantumElement({})", self.index)
    }
}

impl Display for Port {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let name = self.name();
        match self {
            Self::Drive(index) | Self::Readout(index) => {
                write!(f, "{}.{name}", QuantumElement { index: *index })
            }
            Self::Probe(index) => {
                write!(f, "{}.readout.probe", QuantumElement { index: *index })
            }
            Self::Tone { bank, index } => write!(f, "{bank}.{name}[{index}]"),
        }
    }
}

impl Display for LineEnd {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Output(output) => output.fmt(f),
            Self::Input(input) => input.fmt(f),
            Self::Element(port) => port.fmt(f),
        }
    }
}

impl Display for Line {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Line({}", self.source())?;
        for stage in self.stages() {
            write!(f, ", {stage}")?;
        }
        write!(f, ", {})", self.target())
    }
}

fn write_optional(f: &mut fmt::Formatter<'_>, value: Option<&impl Display>) -> fmt::Result {
    match value {
        Some(value) => value.fmt(f),
        None => f.write_str("None"),
    }
}

impl Display for System {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("System(parts=[")?;
        for (index, name) in self.parts().declared_names().enumerate() {
            if index != 0 {
                f.write_str(", ")?;
            }
            write!(f, "{}", PythonString(name))?;
        }
        write!(
            f,
            "], lines={}, wires={})",
            self.lines().len(),
            self.wires().len()
        )
    }
}
