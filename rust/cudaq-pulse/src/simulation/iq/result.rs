// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{
    collections::BTreeMap,
    fmt,
    sync::{Arc, OnceLock},
};

use crate::ReadoutSignal;

use super::{
    CallbackPoint, Complex64, DrawnIq, Error, IqCallbackModel, Sampler, callback::PreparedIq,
    invalid,
};

/// One shot's demodulated signal for a measurement, sampled each cycle.
#[derive(Debug, PartialEq)]
pub struct IqTrace<'a> {
    /// Complex trace values in cycle order.
    pub samples: Vec<Complex64>,
    /// Integration weights for this particular path's window.
    pub weights: &'a [Complex64],
    /// Duration of one cycle in nanoseconds.
    pub dt_ns: f64,
}

type SignalEntries = Vec<(ReadoutSignal, Arc<PreparedIq>)>;

#[derive(Default)]
pub(in crate::simulation) struct IqSources {
    signals: BTreeMap<i64, SignalEntries>,
}

impl IqSources {
    pub(in crate::simulation) fn point(
        &mut self,
        reading: &ReadoutSignal,
        model: &IqCallbackModel<'_>,
        clock: f64,
        level: usize,
        populations: &[f64],
    ) -> Result<CallbackPoint, Error> {
        let entries = self.signals.entry(model.qudit).or_default();
        // Absolute placement is irrelevant to the demodulated window.
        let same_signal = |signal: &ReadoutSignal| {
            signal.acquisition == reading.acquisition
                && signal.offset_cycles == reading.offset_cycles
                && signal.window_cycles == reading.window_cycles
                && signal.frequency_hz == reading.frequency_hz
                && signal.initial_frequency_hz == reading.initial_frequency_hz
                && signal.weights == reading.weights
                && signal.envelope == reading.envelope
        };
        let response =
            if let Some((_, response)) = entries.iter().find(|(signal, _)| same_signal(signal)) {
                Arc::clone(response)
            } else {
                let response = Arc::new(model.prepare(reading, clock, populations.len())?);
                entries.push((reading.clone(), Arc::clone(&response)));
                response
            };
        CallbackPoint::new(response, level, populations)
    }
}

type Points = Vec<Vec<Option<Complex64>>>;
type Windows = Vec<Option<CallbackPoint>>;

#[derive(Clone, PartialEq)]
struct Shot {
    branch: usize,
    path: usize,
    id: usize,
    fed: Vec<(usize, DrawnIq)>,
}

#[derive(Clone)]
pub(in crate::simulation) struct IqResult {
    seed: u64,
    columns: usize,
    paths: Arc<[Windows]>,
    shots: Vec<Shot>,
    points: OnceLock<Arc<Points>>,
}

impl PartialEq for IqResult {
    fn eq(&self, other: &Self) -> bool {
        self.seed == other.seed
            && self.columns == other.columns
            && self.paths == other.paths
            && self.shots == other.shots
    }
}

impl fmt::Debug for IqResult {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("IqResult")
            .field("measurements", &self.columns)
            .field("shots", &self.shots.len())
            .finish_non_exhaustive()
    }
}

impl IqResult {
    pub(in crate::simulation) fn new(
        seed: u64,
        columns: usize,
        paths: Vec<Windows>,
        branches: &[usize],
        mut fed: Option<Vec<Vec<(usize, DrawnIq)>>>,
    ) -> Self {
        let shots = branches
            .iter()
            .copied()
            .enumerate()
            .map(|(id, branch)| Shot {
                branch,
                path: branch,
                id,
                fed: fed
                    .as_mut()
                    .map_or_else(Vec::new, |rows| std::mem::take(&mut rows[id])),
            })
            .collect();
        Self {
            seed,
            columns,
            paths: paths.into(),
            shots,
            points: OnceLock::new(),
        }
    }

    pub(in crate::simulation) fn branch(&self, shot: usize) -> Option<usize> {
        self.shots.get(shot).map(|shot| shot.branch)
    }

    pub(in crate::simulation) fn select(&self, rows: &[(usize, usize)]) -> Self {
        let shots = rows
            .iter()
            .map(|&(row, branch)| Shot {
                branch,
                ..self.shots[row].clone()
            })
            .collect();
        Self {
            seed: self.seed,
            columns: self.columns,
            paths: Arc::clone(&self.paths),
            shots,
            points: OnceLock::new(),
        }
    }

    fn draws(&self, shot: &Shot, measurement: usize) -> Option<(&CallbackPoint, DrawnIq, Sampler)> {
        let model = self.paths[shot.path][measurement].as_ref()?;
        let seed = self.seed
            ^ (shot.id as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)
            ^ (measurement as u64).wrapping_mul(0xd1b5_4a32_d192_ed03);
        let draw = shot
            .fed
            .iter()
            .rev()
            .find(|(column, _)| *column == measurement)
            .map_or_else(
                || model.sample(&mut Sampler(seed ^ 0x461c_c51e_6aa2_e8a5)),
                |(_, draw)| draw.clone(),
            );
        Some((model, draw, Sampler(seed ^ 0x14ef_2a93_4f2d_ecb1)))
    }

    pub(in crate::simulation) fn points(&self) -> &[Vec<Option<Complex64>>] {
        self.points.get_or_init(|| {
            Arc::new(
                self.shots
                    .iter()
                    .map(|shot| {
                        (0..self.columns)
                            .map(|column| self.draws(shot, column).map(|(_, draw, _)| draw.point))
                            .collect()
                    })
                    .collect(),
            )
        })
    }

    pub(in crate::simulation) fn traces(
        &self,
        measurement: usize,
    ) -> Result<impl ExactSizeIterator<Item = Option<IqTrace<'_>>> + '_, Error> {
        if measurement >= self.columns {
            return Err(invalid("IQ measurement index is out of range"));
        }
        Ok(self.shots.iter().map(move |shot| {
            self.draws(shot, measurement)
                .map(|(model, draw, noise)| model.trace(draw, noise))
        }))
    }
}
