// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::collections::BTreeMap;

use super::{Error, Measurement, Sampler, Signal, SimulationResult, invalid};

/// Reconstruct a two-level qudit's state history during a readout.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct IqRelaxation {
    /// The qudit's T1 in nanoseconds, as used by the simulation.
    pub t1_ns: f64,
    /// Equilibrium population of level one, as used by the simulation.
    pub thermal_population: f64,
    /// Change level partway through the window when its inferred start and end
    /// levels differ. Otherwise, hold the inferred start level throughout.
    pub during_window: bool,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct History {
    pub(super) level: usize,
    /// The probe cycle of a jump and the level held from that boundary.
    pub(super) change: Option<(i64, usize)>,
}

impl History {
    pub(super) fn fixed(level: usize) -> Self {
        Self {
            level,
            change: None,
        }
    }
}

impl IqRelaxation {
    pub(super) fn histories(
        &self,
        result: &SimulationResult,
        measurement: &Measurement,
        column: usize,
        signal: &Signal,
        levels: &[usize],
        seed: u64,
    ) -> Result<Vec<History>, Error> {
        let duration = measurement.end_ns - measurement.start_ns;
        self.validate(duration)?;

        // Branch probabilities before projection at this readout, conditioned
        // on earlier reported and true outcomes. Later outcomes sum out.
        let mut populations = BTreeMap::new();
        for branch in &result.branches {
            let truth = branch.true_levels();
            if let Some(&level @ (0 | 1)) = truth.get(column) {
                let key = prefix(&branch.levels, truth, column)?;
                populations.entry(key).or_insert([0.0; 2])[level as usize] += branch.probability;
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
            histories.push(self.draw(
                signal,
                duration,
                end_population[1] / end_population.iter().sum::<f64>(),
                end,
                &mut random,
            ));
        }
        Ok(histories)
    }

    pub(super) fn validate(&self, duration: f64) -> Result<(), Error> {
        if !(self.t1_ns.is_finite()
            && self.t1_ns > 0.0
            && (0.0..=1.0).contains(&self.thermal_population)
            && duration.is_finite()
            && duration > 0.0)
        {
            return Err(invalid("invalid two-level IQ relaxation parameters"));
        }
        Ok(())
    }

    pub(super) fn draw(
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
            history.change = Some((
                signal.offset.saturating_add((at / signal.dt_ns) as i64),
                end,
            ));
        } else if self.during_window
            && !signal.acquisition
            && signal.weights.len() as f64 * signal.dt_ns > duration
            && leave[end] > 0.0
        {
            let at = duration - (-random.unit()).ln_1p() / leave[end];
            history.change = Some(((at / signal.dt_ns) as i64, 1 - end));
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
