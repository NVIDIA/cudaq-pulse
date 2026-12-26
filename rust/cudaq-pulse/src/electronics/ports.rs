// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::rc::Rc;

use super::{Input, Line, MeasurementPoint, Output, Result, Stage, Tones};

/// The ports of one physical element.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct QuantumElement {
    pub index: i64,
}

impl QuantumElement {
    pub fn new(index: i64) -> Result<Self> {
        if index < 0 {
            return Err("an element needs a nonnegative index".into());
        }
        Ok(Self { index })
    }

    pub const fn drive(self) -> Port {
        Port::Drive(self.index)
    }

    pub const fn readout(self) -> Port {
        Port::Readout(self.index)
    }
}

/// An element's analog port or an oscillator in a shared tone bank.
#[derive(Clone, Debug)]
pub enum Port {
    Drive(i64),
    Readout(i64),
    Probe(i64),
    Tone { bank: Rc<Tones>, index: u64 },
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
    /// The outward half of a readout path, for measuring its propagation delay.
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
    Output(Rc<Output>),
    Input(Rc<Input>),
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
