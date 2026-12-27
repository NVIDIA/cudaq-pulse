// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{collections::BTreeMap, sync::Arc};

use super::{Error, Sampler, Signal, SimulationResult, invalid};

mod population;
use population::PopulationRelaxation;

/// Reconstruct a qudit's state history under scalar T1 and thermal excitation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct IqRelaxation {
    /// The qudit's T1 in nanoseconds, as used by the simulation.
    pub t1_ns: f64,
    /// Thermal parameter `p` used by the simulation. For a qubit this is the
    /// equilibrium population of level one. On the ladder, the factors for
    /// raising and lowering are `p` and `1 - p`.
    pub thermal_population: f64,
    /// Change level partway through the window when its inferred start and end
    /// levels differ. Otherwise, hold the inferred start level throughout.
    pub during_window: bool,
}

/// Relaxation time for one directed transition between energy levels.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct IqTransition {
    /// Source level.
    pub from: usize,
    /// Destination level.
    pub to: usize,
    /// Transition time constant in nanoseconds. Zero omits the transition.
    pub t1_ns: f64,
}

/// Per-transition relaxation used to reconstruct IQ from simulated populations.
#[derive(Clone, Copy, Debug)]
pub struct IqTransitionRelaxation<'a> {
    /// Directed transitions used by the simulation's collapse operators.
    /// Only levels included in the simulated register participate.
    pub transitions: &'a [IqTransition],
    /// Draw changes between inferred starting and measured levels.
    pub during_window: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub(super) enum Changes {
    None,
    One((i64, usize)),
    Cascade(Arc<[(i64, usize)]>),
}

#[derive(Clone, Debug, PartialEq)]
pub(super) struct History {
    pub(super) level: usize,
    changes: Changes,
}

impl History {
    pub(super) fn fixed(level: usize) -> Self {
        Self {
            level,
            changes: Changes::None,
        }
    }

    pub(super) fn changes(&self) -> &[(i64, usize)] {
        match &self.changes {
            Changes::None => &[],
            Changes::One(change) => std::slice::from_ref(change),
            Changes::Cascade(changes) => changes,
        }
    }
}

#[derive(PartialEq)]
pub(super) enum PreparedRelaxation {
    Pair {
        settings: IqRelaxation,
        duration: f64,
    },
    Population(PopulationRelaxation),
}

impl PreparedRelaxation {
    pub(super) fn new(
        scalar: Option<IqRelaxation>,
        transitions: Option<IqTransitionRelaxation<'_>>,
        levels: usize,
        duration: f64,
    ) -> Result<Option<Self>, Error> {
        if let Some(transitions) = transitions {
            if scalar.is_some() {
                return Err(invalid("choose scalar or per-transition IQ relaxation"));
            }
            if !(duration.is_finite() && duration > 0.0) {
                return Err(invalid(
                    "IQ relaxation needs a positive finite window duration",
                ));
            }
            return Ok(
                PopulationRelaxation::with_transitions(transitions, levels, duration)?
                    .map(Self::Population),
            );
        }
        let Some(settings) = scalar else {
            return Ok(None);
        };
        settings.validate(duration)?;
        Ok(match levels {
            0 | 1 => None,
            2 => Some(Self::Pair { settings, duration }),
            _ => Some(Self::Population(PopulationRelaxation::new(
                settings, levels, duration,
            )?)),
        })
    }

    pub(super) fn starts(&self, end: usize, populations: &[f64]) -> Vec<f64> {
        match self {
            Self::Pair { .. } => Vec::new(),
            Self::Population(model) => model.starts(end, populations),
        }
    }

    pub(super) fn draw(
        &self,
        signal: &Signal,
        end: usize,
        excited_at_end: f64,
        starts: &[f64],
        random: &mut Sampler,
    ) -> History {
        match self {
            Self::Pair { settings, duration } => {
                settings.draw(signal, *duration, excited_at_end, end, random)
            }
            Self::Population(model) => model.draw(signal, end, starts, random),
        }
    }

    pub(super) fn histories(
        &self,
        result: &SimulationResult,
        column: usize,
        signal: &Signal,
        levels: &[usize],
        seed: u64,
        level_count: usize,
    ) -> Result<Vec<History>, Error> {
        // Branch probabilities before projection at this readout, conditioned
        // on earlier reported and true outcomes. Later outcomes sum out.
        let mut populations = BTreeMap::new();
        for branch in &result.branches {
            let truth = branch.true_levels();
            if let Some(level) = truth
                .get(column)
                .and_then(|&level| usize::try_from(level).ok())
                .filter(|&level| level < level_count)
            {
                let key = prefix(&branch.levels, truth, column)?;
                populations
                    .entry(key)
                    .or_insert_with(|| vec![0.0; level_count])[level] += branch.probability;
            }
        }
        let reported = result
            .records
            .as_deref()
            .ok_or_else(|| invalid("IQ relaxation needs simulated shots"))?;
        let truth = result
            .true_records()
            .ok_or_else(|| invalid("IQ relaxation needs true shot levels"))?;
        if reported.len() != levels.len() || truth.len() != levels.len() {
            return Err(invalid("IQ shot record counts differ"));
        }
        let mut random = Sampler(seed ^ 0x0681_47d0_aa6c_039d);
        let mut histories = Vec::with_capacity(levels.len());
        for ((reported, truth), &end) in reported.iter().zip(truth).zip(levels) {
            let key = prefix(reported, truth, column)?;
            let end_population = populations
                .get(&key)
                .filter(|p| p[end] > 0.0)
                .ok_or_else(|| invalid("IQ shot has no corresponding measurement branch"))?;
            let excited =
                end_population.get(1).copied().unwrap_or(0.0) / end_population.iter().sum::<f64>();
            let history = self.draw(
                signal,
                end,
                excited,
                &self.starts(end, end_population),
                &mut random,
            );
            histories.push(history);
        }
        Ok(histories)
    }
}

impl IqRelaxation {
    fn validate(&self, duration: f64) -> Result<(), Error> {
        if !(self.t1_ns.is_finite()
            && self.t1_ns > 0.0
            && (0.0..=1.0).contains(&self.thermal_population)
            && duration.is_finite()
            && duration > 0.0)
        {
            return Err(invalid("invalid IQ relaxation parameters"));
        }
        Ok(())
    }

    fn draw(
        &self,
        signal: &Signal,
        duration: f64,
        excited_at_end: f64,
        end: usize,
        random: &mut Sampler,
    ) -> History {
        let moved = -(-duration / self.t1_ns).exp_m1();
        let relaxation = 1.0 - moved;
        let excitation = self.thermal_population * moved;
        let decay = (1.0 - self.thermal_population) * moved;
        let leave = [
            self.thermal_population / self.t1_ns,
            (1.0 - self.thermal_population) / self.t1_ns,
        ];
        // Invert two-state thermal relaxation to infer the population at
        // the start. Where the direction decayed below the inverse cutoff,
        // Python's model uses the stationary population.
        let excited_at_start = if relaxation > 1e-6 {
            ((excited_at_end - excitation) / relaxation).clamp(0.0, 1.0)
        } else {
            self.thermal_population
        };
        let (ground_joint, excited_joint) = if end == 0 {
            (
                (1.0 - excited_at_start) * (1.0 - excitation),
                excited_at_start * decay,
            )
        } else {
            (
                (1.0 - excited_at_start) * excitation,
                excited_at_start * (1.0 - decay),
            )
        };
        let total = ground_joint + excited_joint;
        let opposite = if end == 0 {
            excited_joint
        } else {
            ground_joint
        };
        let start = if opposite > 1e-15 * total && random.unit() < opposite / total {
            1 - end
        } else {
            end
        };
        let mut history = History::fixed(start);
        if self.during_window && start != end {
            let at = conditional_jump_time(random.unit(), leave[start] - leave[end], duration);
            history.changes = Changes::One((
                signal.offset.saturating_add((at / signal.dt_ns) as i64),
                end,
            ));
        } else if self.during_window
            && !signal.acquisition
            && signal.weights.len() as f64 * signal.dt_ns > duration
            && leave[end] > 0.0
        {
            let at = duration - (-random.unit()).ln_1p() / leave[end];
            history.changes = Changes::One(((at / signal.dt_ns) as i64, 1 - end));
        }
        history
    }
}

fn conditional_jump_time(uniform: f64, rate: f64, duration: f64) -> f64 {
    let exponent = -rate * duration;
    if uniform == 0.0 || exponent.abs() <= 1e-12 {
        uniform * duration
    } else if exponent > 50.0 {
        duration - (uniform + (1.0 - uniform) * (-exponent).exp()).ln() / rate
    } else {
        -(uniform * exponent.exp_m1()).ln_1p() / rate
    }
}

fn prefix(reported: &[i64], truth: &[i64], column: usize) -> Result<Vec<(i64, i64)>, Error> {
    let a = reported
        .get(..column)
        .ok_or_else(|| invalid("IQ reported path is incomplete"))?;
    let b = truth
        .get(..column)
        .ok_or_else(|| invalid("IQ true path is incomplete"))?;
    Ok(a.iter().copied().zip(b.iter().copied()).collect())
}
