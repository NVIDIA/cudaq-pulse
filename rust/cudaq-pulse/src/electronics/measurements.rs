// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{collections::BTreeMap, rc::Rc};

use super::{Input, Line, MeasurementPoint, Result, finite_nonnegative, ns, numeric, slack};

struct ReadoutPath<'a> {
    probe: &'a Line,
    returned: &'a Line,
    probe_ns: f64,
    trip_ns: f64,
    explanation: String,
}

impl<'a> ReadoutPath<'a> {
    fn new(probe: &'a Line, returned: &'a Line, measured: &Measurements) -> Result<Self> {
        let element = probe.element();
        let estimate = probe.delay_ns();
        let (probe_ns, forward) = match measured.get(&MeasurementPoint::Probe(element)) {
            Some(&latency) => {
                if latency < estimate - slack(estimate) {
                    return Err(format!(
                        "element {element}: measured probe {}, below the {} its probe line takes; a measured probe is at least what the line derives: check the measurement or the line",
                        ns(latency), ns(estimate)
                    ).into());
                }
                (
                    latency,
                    format!(
                        "probe {} measured, {} above the {} derived",
                        ns(latency),
                        ns(latency - estimate),
                        ns(estimate)
                    ),
                )
            }
            None => (estimate, format!("probe {} derived", ns(estimate))),
        };
        let estimate = returned.delay_ns();
        let (back_ns, back) = match measured.get(&MeasurementPoint::Readout(element)) {
            Some(&trip) => {
                let lower = probe_ns + estimate;
                if trip < lower - slack(lower) {
                    return Err(format!(
                        "element {element}: measured round trip {}, below the {} its halves take ({forward} + return {} derived); a measured round trip is at least what its halves take: check the measurements or the lines",
                        ns(trip), ns(lower), ns(estimate)
                    ).into());
                }
                let latency = estimate.max(trip - probe_ns);
                (
                    latency,
                    format!(
                        "return {} of the measured round trip {}, {} above the {} derived",
                        ns(latency),
                        ns(trip),
                        ns(latency - estimate),
                        ns(estimate)
                    ),
                )
            }
            None => (estimate, format!("return {} derived", ns(estimate))),
        };
        let trip_ns = probe_ns + back_ns;
        Ok(Self {
            probe,
            returned,
            probe_ns,
            trip_ns,
            explanation: format!("{} = {forward} + {back}", ns(trip_ns)),
        })
    }

    fn feedback(&self, derived: bool) -> (f64, String) {
        let (mut trip, mut text) = if derived {
            let probe = self.probe.delay_ns();
            let returned = self.returned.delay_ns();
            (
                probe + returned,
                format!(
                    "probe line {} + return line {}",
                    numeric(probe),
                    numeric(returned)
                ),
            )
        } else {
            (
                self.trip_ns,
                format!("round trip {}", numeric(self.trip_ns)),
            )
        };
        if let Some(fine) = &self
            .probe
            .output()
            .expect("readout probe has an output")
            .fine_delay
        {
            trip += fine.range_ns;
            text.push_str(&format!(" + fine delay up to {}", numeric(fine.range_ns)));
        }
        (trip, text)
    }
}

pub(super) type Measurements = BTreeMap<MeasurementPoint, f64>;

pub(super) struct Readouts<'a> {
    paths: BTreeMap<i64, ReadoutPath<'a>>,
    pub(super) measurements: &'a Measurements,
}

impl<'a> Readouts<'a> {
    pub(super) fn new(
        lines: &'a [Line],
        measurements: &'a Measurements,
        wires: usize,
    ) -> Result<Self> {
        let returns: BTreeMap<_, _> = lines
            .iter()
            .filter(|line| line.kind() == "return")
            .map(|line| (line.element(), line))
            .collect();
        for (&point, &latency) in measurements {
            let exists = match point {
                MeasurementPoint::Wire(index) => index < wires,
                MeasurementPoint::Probe(element) | MeasurementPoint::Readout(element) => {
                    returns.contains_key(&element)
                }
            };
            if !exists || !finite_nonnegative(latency) {
                return Err(
                    format!("invalid measurement of {point:?}: {} ns", numeric(latency)).into(),
                );
            }
        }
        let mut paths = BTreeMap::new();
        for line in lines {
            if let Line::Probe {
                element, output, ..
            } = line
            {
                let returned = returns
                    .get(element)
                    .ok_or_else(|| format!("element {element} has no return line"))?;
                let input = returned.input().expect("readout return has an input");
                if !Rc::ptr_eq(&output.sequencer, &input.sequencer) {
                    return Err(
                        format!("element {element}: probe and return need one sequencer").into(),
                    );
                }
                paths.insert(*element, ReadoutPath::new(line, returned, measurements)?);
            }
        }
        if paths.len() != returns.len() {
            return Err("each return line needs a probe".into());
        }
        Ok(Self {
            paths,
            measurements,
        })
    }

    pub(super) fn propagation(&self, line: &Line) -> f64 {
        match line {
            Line::Probe { element, .. } => self.paths[element].probe_ns,
            _ => line.delay_ns(),
        }
    }

    pub(super) fn trip(&self, element: i64) -> (f64, &str) {
        let path = &self.paths[&element];
        (path.trip_ns, &path.explanation)
    }

    pub(super) fn round_trips(&self) -> BTreeMap<i64, f64> {
        self.paths
            .iter()
            .map(|(&element, path)| (element, path.trip_ns))
            .collect()
    }

    pub(super) fn local(&self, input: &Rc<Input>, derived: bool) -> (f64, String) {
        let (trip, why) = self
            .paths
            .values()
            .filter(|path| {
                path.returned
                    .input()
                    .is_some_and(|own| Rc::ptr_eq(own, input))
            })
            .map(|path| path.feedback(derived))
            .max_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)))
            .expect("a wired input has a returned signal");
        (
            trip + input.adc.pipeline_ns + input.discriminator.latency_ns,
            format!(
                "{why} + ADC {} + discriminator {}",
                numeric(input.adc.pipeline_ns),
                numeric(input.discriminator.latency_ns)
            ),
        )
    }
}
