// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::rc::Rc;

use super::{Discriminator, Input, Output, Sequencer, ns};

/// A transport that carries a measured bit to another instrument.
#[derive(Clone, Copy, Debug)]
#[doc = include_str!("../python_links/electronics/DigitalLink.md")]
pub struct DigitalLink {
    /// End-to-end transport latency, in nanoseconds.
    pub latency_ns: f64,
}

/// The instrument that supplies the measured bit on a feedback wire.
#[derive(Clone, Debug)]
pub enum WireSource {
    /// The input that produced the readout.
    Input(Rc<Input>),
    /// The discriminator that determined the measured bit.
    Discriminator(Rc<Discriminator>),
}

/// The instrument that receives the measured bit on a feedback wire.
#[derive(Clone, Debug)]
pub enum WireTarget {
    /// Deliver the bit directly to the receiving sequencer.
    Sequencer(Rc<Sequencer>),
    /// Deliver the bit to the sequencer that controls this output.
    Output(Rc<Output>),
}

impl From<Rc<Input>> for WireSource {
    fn from(input: Rc<Input>) -> Self {
        Self::Input(input)
    }
}

impl From<Rc<Discriminator>> for WireSource {
    fn from(discriminator: Rc<Discriminator>) -> Self {
        Self::Discriminator(discriminator)
    }
}

impl From<Rc<Sequencer>> for WireTarget {
    fn from(sequencer: Rc<Sequencer>) -> Self {
        Self::Sequencer(sequencer)
    }
}

impl From<Rc<Output>> for WireTarget {
    fn from(output: Rc<Output>) -> Self {
        Self::Output(output)
    }
}

/// The measured bit of a readout input or discriminator reaches an instrument.
#[derive(Clone, Debug)]
#[doc = include_str!("../python_links/electronics/Wire.md")]
pub struct Wire {
    /// Input or discriminator that produces the measured bit.
    pub source: WireSource,
    /// Sequencer or output that consumes the bit.
    pub target: WireTarget,
    /// Optional transport. A direct connection adds zero transport latency.
    pub via: Option<Rc<DigitalLink>>,
    /// Optional measured end-to-end feedback latency, in nanoseconds.
    pub measured_ns: Option<f64>,
}

impl Wire {
    /// Connect a bit source to a feedback destination using the estimated latency.
    pub fn new(
        source: impl Into<WireSource>,
        target: impl Into<WireTarget>,
        via: Option<Rc<DigitalLink>>,
    ) -> Self {
        Self {
            source: source.into(),
            target: target.into(),
            via,
            measured_ns: None,
        }
    }

    pub(super) fn latency_ns(&self) -> f64 {
        self.via.as_ref().map_or(0.0, |link| link.latency_ns)
    }

    pub(super) fn sequencer(&self) -> &Rc<Sequencer> {
        match &self.target {
            WireTarget::Sequencer(sequencer) => sequencer,
            WireTarget::Output(output) => &output.sequencer,
        }
    }

    pub(super) fn reader<'a>(
        &self,
        mut inputs: impl Iterator<Item = &'a Rc<Input>>,
    ) -> Option<&'a Rc<Input>> {
        match &self.source {
            WireSource::Input(source) => inputs.find(|input| Rc::ptr_eq(input, source)),
            WireSource::Discriminator(source) => {
                inputs.find(|input| Rc::ptr_eq(&input.discriminator, source))
            }
        }
    }

    pub(super) fn description(&self) -> String {
        let source = match &self.source {
            WireSource::Input(input) => &input.name,
            WireSource::Discriminator(discriminator) => &discriminator.name,
        };
        let target = match &self.target {
            WireTarget::Sequencer(sequencer) => &sequencer.name,
            WireTarget::Output(output) => &output.name,
        };
        format!("{source} -> {target} via link {}", ns(self.latency_ns()))
    }
}
