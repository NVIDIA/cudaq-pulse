// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::rc::Rc;

use super::{Input, Line, MeasurementPoint, Output, Result, Stage, Tones};

/// The ports of one physical element.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[doc = include_str!("../python_links/electronics/QuantumElement.md")]
pub struct QuantumElement {
    /// Nonnegative physical carrier index.
    pub index: i64,
}

impl QuantumElement {
    /// Create an element with drive and readout ports for the given physical carrier.
    ///
    /// # Errors
    ///
    /// Returns an error if the index is negative.
    pub fn new(index: i64) -> Result<Self> {
        if index < 0 {
            return Err("an element needs a nonnegative index".into());
        }
        Ok(Self { index })
    }

    #[doc = include_str!("../python_links/electronics/QuantumElement/drive.md")]
    pub const fn drive(self) -> Port {
        Port::Drive(self.index)
    }

    #[doc = include_str!("../python_links/electronics/QuantumElement/readout.md")]
    pub const fn readout(self) -> Port {
        Port::Readout(self.index)
    }
}

/// An element's analog port or an oscillator in a shared tone bank.
#[derive(Clone, Debug)]
#[doc = include_str!("../python_links/electronics/Port.md")]
pub enum Port {
    /// Drive port of the identified physical element.
    Drive(i64),
    /// Bidirectional readout port of the identified physical element.
    Readout(i64),
    /// Outward half of the identified element's readout path, used to measure delay.
    Probe(i64),
    /// One oscillator in an instrument's tone bank.
    Tone {
        /// Shared physical tone bank that owns the oscillator.
        bank: Rc<Tones>,
        /// Zero-based oscillator index within the bank.
        index: u64,
    },
}

/// An element or tone bank that owns a port.
#[derive(Clone, Debug)]
pub enum PortPart {
    /// The element that owns an analog port.
    Element(QuantumElement),
    /// The shared bank that owns an oscillator port.
    Tones(Rc<Tones>),
}

impl PartialEq for Port {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Drive(a), Self::Drive(b))
            | (Self::Readout(a), Self::Readout(b))
            | (Self::Probe(a), Self::Probe(b)) => a == b,
            (Self::Tone { bank: a, index: x }, Self::Tone { bank: b, index: y }) => {
                Rc::ptr_eq(a, b) && x == y
            }
            _ => false,
        }
    }
}

impl Eq for Port {}

impl Port {
    #[doc = include_str!("../python_links/electronics/Port/name.md")]
    pub const fn name(&self) -> &'static str {
        match self {
            Self::Drive(_) => "drive",
            Self::Readout(_) => "readout",
            Self::Probe(_) => "probe",
            Self::Tone { .. } => "tone",
        }
    }

    #[doc = include_str!("../python_links/electronics/Port/index.md")]
    pub const fn index(&self) -> Option<u64> {
        match self {
            Self::Tone { index, .. } => Some(*index),
            _ => None,
        }
    }

    #[doc = include_str!("../python_links/electronics/Port/part.md")]
    pub fn part(&self) -> PortPart {
        match self {
            Self::Drive(index) | Self::Readout(index) | Self::Probe(index) => {
                PortPart::Element(QuantumElement { index: *index })
            }
            Self::Tone { bank, .. } => PortPart::Tones(bank.clone()),
        }
    }

    /// The outward half of a readout path, for measuring its propagation delay.
    #[doc = include_str!("../python_links/electronics/Port/probe.md")]
    pub fn probe(&self) -> Result<Self> {
        match self {
            Self::Readout(element) => Ok(Self::Probe(*element)),
            _ => Err("only an element's readout port has a probe half".into()),
        }
    }
}

impl TryFrom<&Port> for MeasurementPoint {
    type Error = super::ElectronicsError;

    fn try_from(port: &Port) -> Result<Self> {
        match port {
            Port::Readout(element) => Ok(Self::Readout(*element)),
            Port::Probe(element) => Ok(Self::Probe(*element)),
            _ => Err("measure the readout port or its probe half".into()),
        }
    }
}

impl Tones {
    /// Return the oscillator port at the given zero-based index.
    ///
    /// # Errors
    ///
    /// Returns an error if the index is outside this bank.
    pub fn tone(self: &Rc<Self>, index: u64) -> Result<Port> {
        if index >= self.count {
            return Err(format!(
                "tone {index} of {} is out of range: this bank has {} tones",
                self.name, self.count
            )
            .into());
        }
        Ok(Port::Tone {
            bank: self.clone(),
            index,
        })
    }
}

/// The source or destination of an analog line.
#[derive(Clone, Debug)]
pub enum LineEnd {
    /// An instrument output that transmits a drive or probe waveform.
    Output(Rc<Output>),
    /// An instrument input that receives a readout signal.
    Input(Rc<Input>),
    /// An element port that receives a drive or probe or returns a readout signal.
    Element(Port),
}

impl From<Rc<Output>> for LineEnd {
    fn from(value: Rc<Output>) -> Self {
        Self::Output(value)
    }
}

impl From<Rc<Input>> for LineEnd {
    fn from(value: Rc<Input>) -> Self {
        Self::Input(value)
    }
}

impl From<Port> for LineEnd {
    fn from(value: Port) -> Self {
        Self::Element(value)
    }
}

impl Line {
    #[doc = include_str!("../python_links/electronics/Line/source.md")]
    pub fn source(&self) -> LineEnd {
        match self {
            Self::Drive { output, .. } | Self::Probe { output, .. } => output.clone().into(),
            Self::Return { element, .. } => Port::Readout(*element).into(),
        }
    }

    #[doc = include_str!("../python_links/electronics/Line/target.md")]
    pub fn target(&self) -> LineEnd {
        match self {
            Self::Drive { element, .. } => Port::Drive(*element).into(),
            Self::Probe { element, .. } => Port::Readout(*element).into(),
            Self::Return { input, .. } => input.clone().into(),
        }
    }

    #[doc = include_str!("../python_links/electronics/Line/hardware.md")]
    pub fn hardware(&self) -> LineEnd {
        match self {
            Self::Drive { output, .. } | Self::Probe { output, .. } => output.clone().into(),
            Self::Return { input, .. } => input.clone().into(),
        }
    }

    /// Connect a drive, probe or return path through the given analog stages.
    pub fn connect(
        source: impl Into<LineEnd>,
        stages: Vec<Stage>,
        target: impl Into<LineEnd>,
    ) -> Result<Self> {
        match (source.into(), target.into()) {
            (LineEnd::Output(output), LineEnd::Element(Port::Drive(element))) => {
                Ok(Self::Drive { output, element, stages })
            }
            (LineEnd::Output(output), LineEnd::Element(Port::Readout(element))) => {
                Ok(Self::Probe { output, element, stages })
            }
            (LineEnd::Element(Port::Readout(element)), LineEnd::Input(input)) => {
                Ok(Self::Return { input, element, stages })
            }
            _ => Err("a line connects an output to an element's drive or readout port, or a readout port to an input".into()),
        }
    }
}
