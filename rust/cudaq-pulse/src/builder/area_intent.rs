// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{cmp::Ordering, sync::Arc};

use super::{
    BuildError, BuildResult, KernelBuilder, LineKind, LineState, Tone, ToneOrigin, Waveform,
};
use crate::{LineRole, system::RabiResponse, target::LinearDrive};

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum AreaCarriers {
    One(i64),
    Several(Arc<[i64]>),
}

impl AreaCarriers {
    pub(super) fn as_slice(&self) -> &[i64] {
        match self {
            Self::One(carrier) => std::slice::from_ref(carrier),
            Self::Several(carriers) => carriers,
        }
    }

    fn union(self, other: Self) -> Self {
        if self == other {
            return self;
        }
        let mut carriers = self.as_slice().to_vec();
        carriers.extend_from_slice(other.as_slice());
        carriers.sort_unstable();
        carriers.dedup();
        Self::Several(carriers.into())
    }
}

#[derive(Clone)]
pub(super) struct AreaIntent {
    carriers: AreaCarriers,
    rates: AreaRates,
    scalable: bool,
    peak: Option<(f64, f64)>,
}

#[derive(Clone, Copy, PartialEq)]
pub(super) enum AreaRate {
    Linear(f64),
    Nonlinear([i64; 2]),
}

impl AreaRate {
    fn order(&self, other: &Self) -> Ordering {
        match (self, other) {
            (Self::Linear(left), Self::Linear(right)) => left.total_cmp(right),
            (Self::Nonlinear(left), Self::Nonlinear(right)) => left.cmp(right),
            (Self::Linear(_), Self::Nonlinear(_)) => Ordering::Less,
            (Self::Nonlinear(_), Self::Linear(_)) => Ordering::Greater,
        }
    }
}

#[derive(Clone, PartialEq)]
enum AreaRates {
    One(AreaRate),
    Several(Arc<[AreaRate]>),
}

impl AreaRates {
    fn as_slice(&self) -> &[AreaRate] {
        match self {
            Self::One(rate) => std::slice::from_ref(rate),
            Self::Several(rates) => rates,
        }
    }

    fn from_rates(mut rates: Vec<AreaRate>) -> Self {
        rates.sort_unstable_by(AreaRate::order);
        rates.dedup();
        match rates.as_slice() {
            [rate] => Self::One(*rate),
            _ => Self::Several(rates.into()),
        }
    }

    fn union(self, other: Self) -> Self {
        if self == other {
            return self;
        }
        let mut rates = self.as_slice().to_vec();
        rates.extend_from_slice(other.as_slice());
        Self::from_rates(rates)
    }

    fn has_nonlinear(&self) -> bool {
        self.as_slice()
            .iter()
            .any(|rate| matches!(rate, AreaRate::Nonlinear(_)))
    }
}

impl From<f64> for AreaRate {
    fn from(rate: f64) -> Self {
        Self::Linear(rate)
    }
}

#[derive(Clone)]
pub(super) enum AreaResponse {
    Linear(f64),
    Nonlinear {
        response: RabiResponse,
        transition: [i64; 2],
    },
}

impl AreaResponse {
    pub(super) fn identity(&self) -> AreaRate {
        match self {
            Self::Linear(rate) => AreaRate::Linear(*rate),
            Self::Nonlinear { transition, .. } => AreaRate::Nonlinear(*transition),
        }
    }
}

pub(super) struct AreaCalibration {
    pub(super) response: AreaResponse,
    pub(super) anharmonicity_rad_per_ns: Option<f64>,
}

impl LinearDrive {
    pub(super) fn rate(self, [lower, upper]: [i64; 2]) -> f64 {
        if self.ladder && upper == lower + 1 {
            self.scale * (upper as f64).sqrt()
        } else {
            self.scale
        }
    }
}

impl KernelBuilder<'_> {
    fn area_intent(&self, id: i64) -> Option<AreaIntent> {
        self.diagnostics.as_ref()?.area_intents.get(&id).cloned()
    }

    pub(super) fn record_area_intent(
        &mut self,
        waveform: Waveform,
        carriers: AreaCarriers,
        rate: impl Into<AreaRate>,
        peak: Option<(f64, f64)>,
    ) -> Waveform {
        self.diagnostics
            .get_or_insert_with(Default::default)
            .area_intents
            .insert(
                waveform.value.id,
                AreaIntent {
                    carriers,
                    rates: AreaRates::One(rate.into()),
                    scalable: true,
                    peak,
                },
            );
        waveform
    }

    pub(super) fn carry_area_intent(
        &mut self,
        source: i64,
        result: i64,
        keeps_scaling: bool,
        keeps_peak: bool,
    ) {
        if let Some(diagnostics) = &mut self.diagnostics {
            if let Some(mut intent) = diagnostics.area_intents.get(&source).cloned() {
                intent.scalable &= keeps_scaling;
                if !keeps_peak {
                    intent.peak = None;
                }
                diagnostics.area_intents.insert(result, intent);
            }
        }
    }

    pub(super) fn combine_area_intents(
        &mut self,
        left: i64,
        right: i64,
        result: i64,
        keeps_scaling: bool,
    ) {
        let Some(diagnostics) = &mut self.diagnostics else {
            return;
        };
        let left = diagnostics.area_intents.get(&left).cloned();
        let right = diagnostics.area_intents.get(&right).cloned();
        let intent = match (left, right) {
            (Some(left), Some(right)) => {
                let rates = left.rates.union(right.rates);
                AreaIntent {
                    carriers: left.carriers.union(right.carriers),
                    scalable: keeps_scaling
                        && matches!(rates, AreaRates::One(_))
                        && left.scalable
                        && right.scalable,
                    rates,
                    peak: None,
                }
            }
            (Some(intent), None) | (None, Some(intent)) => AreaIntent {
                scalable: false,
                peak: None,
                ..intent
            },
            (None, None) => return,
        };
        diagnostics.area_intents.insert(result, intent);
    }

    pub(super) fn reject_area_on_non_drive(&self, waveform: i64) -> BuildResult<()> {
        if self.area_intent(waveform).is_some() {
            return Err(BuildError::InvalidInput(
                "an area waveform can only play on a drive line",
            ));
        }
        Ok(())
    }

    pub(super) fn area_broadcast_members(&self, line: LineState) -> Option<&[i64]> {
        let LineKind::Qudit(anchor, LineRole::Drive, number) = line.kind else {
            return None;
        };
        self.broadcast_drive_lines
            .iter()
            .find_map(|(members, &(placement, _))| {
                (members[0] == anchor && placement == number).then_some(members.as_slice())
            })
    }

    fn area_drive_reaches(&self, line: LineState, carrier: i64) -> bool {
        match self.area_broadcast_members(line) {
            Some(members) => members.binary_search(&carrier).is_ok(),
            None => {
                matches!(line.kind, LineKind::Qudit(qudit, LineRole::Drive, _) if qudit == carrier)
            }
        }
    }

    pub(super) fn area_line_calibration(
        &self,
        line: LineState,
        tone: Tone,
    ) -> BuildResult<(AreaCarriers, AreaCalibration)> {
        let LineKind::Qudit(carrier, LineRole::Drive, _) = line.kind else {
            return Err(BuildError::InvalidInput(
                "an area waveform can only play on a drive line",
            ));
        };
        match self.area_broadcast_members(line) {
            Some(members) => {
                let drive = shared_area_calibration(members, |carrier| {
                    self.area_drive_response(line, tone, carrier)
                })?;
                Ok((AreaCarriers::Several(members.into()), drive))
            }
            None => {
                let drive = self.area_drive_response(line, tone, carrier)?;
                Ok((AreaCarriers::One(carrier), drive))
            }
        }
    }

    pub(super) fn area_amplitude_limit(&self, carriers: &AreaCarriers) -> Option<f64> {
        let target = self.target?;
        carriers
            .as_slice()
            .iter()
            .filter_map(|&carrier| target.drive_amplitude_limit(carrier))
            .reduce(f64::min)
    }

    pub(super) fn area_drive_response(
        &self,
        line: LineState,
        tone: Tone,
        carrier: i64,
    ) -> BuildResult<AreaCalibration> {
        if !self.area_drive_reaches(line, carrier) {
            return Err(BuildError::InvalidInput(
                "the drive line does not reach the selected physical carrier",
            ));
        }
        let (source, transition) = match self.tones[tone.index].origin {
            ToneOrigin::DriveLine(index) => (self.lines[index], None),
            ToneOrigin::DriveTransition(qudit, transition)
                if self.area_drive_reaches(line, qudit) =>
            {
                (line, Some(transition))
            }
            ToneOrigin::Explicit => (line, None),
            _ => {
                return Err(BuildError::InvalidInput(
                    "an area waveform needs a drive tone of its physical carrier",
                ));
            }
        };
        if !self.area_drive_reaches(source, carrier) {
            return Err(BuildError::InvalidInput(
                "an area waveform needs a drive tone of its physical carrier",
            ));
        }
        self.area_source_response(source, transition, carrier)
    }

    pub(super) fn area_source_response(
        &self,
        source: LineState,
        transition: Option<[i64; 2]>,
        carrier: i64,
    ) -> BuildResult<AreaCalibration> {
        let LineKind::Qudit(anchor, LineRole::Drive, number) = source.kind else {
            unreachable!("drive tone's source is a drive line")
        };
        let target = self.target.ok_or(BuildError::Calibration(
            "an area waveform needs the quantum system's linear Rabi rate",
        ))?;
        let linear = target.linear_drive(carrier);
        let nonlinear = target.rabi_response(carrier);
        let default_transition = target
            .line_tones(carrier, LineRole::Drive)
            .ok_or(BuildError::Calibration(
                "the target needs drive transition tones",
            ))?
            .default_transition;
        let (default_transition, scale) = if self.area_broadcast_members(source).is_some() {
            let scale = usize::try_from(number)
                .ok()
                .filter(|_| default_transition == [0, 1])
                .and_then(|number| target.broadcast_drive_calibration(anchor, number))
                .ok_or(BuildError::Calibration(
                    "an area waveform needs a broadcast line calibrated for its default transition",
                ))?;
            ([0, 1], scale)
        } else if source.custom_drive {
            let named = usize::try_from(number)
                .ok()
                .and_then(|number| target.named_drive_specification(carrier, number))
                .ok_or(BuildError::Calibration(
                    "an area waveform needs a dedicated calibrated drive line",
                ))?;
            (
                named.transition.unwrap_or(default_transition),
                named
                    .amplitude_scale_rad_per_ns
                    .filter(|_| named.transition.is_some() || default_transition == [0, 1]),
            )
        } else {
            (default_transition, None)
        };
        let transition = transition.unwrap_or(default_transition);
        let response = match (
            scale.filter(|_| transition == default_transition),
            nonlinear,
        ) {
            (Some(rate), _) => AreaResponse::Linear(rate),
            (None, Some(response)) => AreaResponse::Nonlinear {
                response: response.clone(),
                transition,
            },
            (None, None) => {
                let rate = linear.map(|drive| drive.rate(transition))
                    .filter(|rate| rate.is_finite() && *rate != 0.0)
                    .ok_or(BuildError::Calibration(
                        "an area waveform needs the selected physical carrier's finite nonzero Rabi rate",
                    ))?;
                AreaResponse::Linear(rate)
            }
        };
        let anharmonicity_rad_per_ns = match nonlinear {
            Some(response) => response.anharmonicity_rad_per_ns,
            None => linear.and_then(|drive| drive.anharmonicity_rad_per_ns),
        };
        Ok(AreaCalibration {
            response,
            anharmonicity_rad_per_ns,
        })
    }

    #[track_caller]
    pub(super) fn retarget_area_waveform(
        &mut self,
        line: LineState,
        tone: Tone,
        waveform: Waveform,
        id: i64,
    ) -> BuildResult<i64> {
        let Some(intent) = self.area_intent(id) else {
            return Ok(id);
        };
        let carriers = intent.carriers.as_slice();
        if !carriers
            .iter()
            .all(|&carrier| self.area_drive_reaches(line, carrier))
        {
            return Err(BuildError::InvalidInput(
                "an area waveform must play on a drive line reaching all its physical carriers",
            ));
        }
        let response = |carrier| {
            self.area_drive_response(line, tone, carrier)
                .map(|calibration| calibration.response.identity())
        };
        let rates = if let [carrier] = carriers {
            AreaRates::One(response(*carrier)?)
        } else {
            AreaRates::from_rates(
                carriers
                    .iter()
                    .copied()
                    .map(response)
                    .collect::<BuildResult<_>>()?,
            )
        };
        if intent.rates == rates {
            return Ok(id);
        }
        if intent.rates.has_nonlinear() || rates.has_nonlinear() {
            return Err(BuildError::InvalidInput(
                "an area waveform cannot be retargeted across nonlinear drive responses",
            ));
        }
        let (AreaRates::One(AreaRate::Linear(prior)), AreaRates::One(AreaRate::Linear(rate)), true) =
            (intent.rates, rates, intent.scalable)
        else {
            return Err(BuildError::InvalidInput(
                "an area waveform with mixed terms or rates cannot be moved to another Rabi rate",
            ));
        };
        let factor = prior / rate;
        if !factor.is_finite() || factor == 0.0 {
            return Err(BuildError::Calibration(
                "retargeting an area waveform needs a finite nonzero Rabi-rate ratio",
            ));
        }
        if intent
            .peak
            .is_some_and(|(peak, ceiling)| peak * factor.abs() > ceiling)
        {
            return Err(BuildError::InvalidInput(
                "retargeting an area waveform would exceed its amplitude ceiling",
            ));
        }
        let scaled = self.wf_scale(waveform, factor)?;
        Ok(self
            .record_area_intent(scaled, intent.carriers, rate, None)
            .value
            .id)
    }
}

pub(super) fn shared_area_calibration(
    carriers: &[i64],
    response: impl Fn(i64) -> BuildResult<AreaCalibration>,
) -> BuildResult<AreaCalibration> {
    let (&first, rest) = carriers
        .split_first()
        .expect("an area has physical carriers");
    let mut drive = response(first)?;
    for &carrier in rest {
        let other = response(carrier)?;
        let (AreaResponse::Linear(rate), AreaResponse::Linear(other_rate)) =
            (&drive.response, &other.response)
        else {
            return Err(BuildError::InvalidInput(
                "broadcast area needs one physical carrier when a drive response is nonlinear",
            ));
        };
        if rate != other_rate {
            return Err(BuildError::InvalidInput(
                "the broadcast line's linear Rabi rates differ; select a physical carrier with area_pulse_for_qudit",
            ));
        }
        drive.anharmonicity_rad_per_ns = drive
            .anharmonicity_rad_per_ns
            .zip(other.anharmonicity_rad_per_ns)
            .map(|(a, b)| if a.abs() <= b.abs() { a } else { b });
    }
    Ok(drive)
}
