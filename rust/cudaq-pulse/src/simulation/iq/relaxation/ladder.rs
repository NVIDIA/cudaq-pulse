// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::{
    Changes, Error, History, IqRelaxation, Sampler, Signal, conditional_jump_time, invalid,
};
use crate::simulation::ensemble::thermal_weights;

#[derive(PartialEq)]
pub(in crate::simulation::iq) struct Ladder {
    duration: f64,
    during_window: bool,
    down: Vec<f64>,
    up: Vec<f64>,
    transition: Vec<f64>,
    inverse: Vec<f64>,
    stationary: Vec<f64>,
}

impl Ladder {
    pub(super) fn new(settings: IqRelaxation, levels: usize, duration: f64) -> Result<Self, Error> {
        let down: Vec<_> = (0..levels)
            .map(|level| level as f64 * (1.0 - settings.thermal_population) / settings.t1_ns)
            .collect();
        let up: Vec<_> = (0..levels)
            .map(|level| {
                if level + 1 == levels {
                    0.0
                } else {
                    (level + 1) as f64 * settings.thermal_population / settings.t1_ns
                }
            })
            .collect();
        let transition = window_transition(&down, &up, duration)?;
        let inverse = population_inverse(&transition, levels);
        let stationary = thermal_weights(levels, settings.thermal_population);
        Ok(Self {
            duration,
            during_window: settings.during_window,
            down,
            up,
            transition,
            inverse,
            stationary,
        })
    }

    pub(in crate::simulation::iq) fn starts(&self, end: usize, populations: &[f64]) -> Vec<f64> {
        let levels = self.stationary.len();
        let total = populations.iter().sum::<f64>();
        if total <= 0.0 {
            return Vec::new();
        }
        let mut joint = Vec::with_capacity(levels);
        for level in 0..levels {
            let row = &self.inverse[level * levels..][..levels];
            let displacement: f64 = row
                .iter()
                .zip(populations.iter().zip(&self.stationary))
                .map(|(&inverse, (&population, &stationary))| {
                    inverse * (population / total - stationary)
                })
                .sum();
            let start = (self.stationary[level] + displacement).max(0.0);
            joint.push(self.transition[end * levels + level] * start);
        }
        let weight = joint.iter().sum::<f64>();
        if weight <= 0.0 || joint[end] >= weight {
            return Vec::new();
        }
        for probability in &mut joint {
            *probability = if *probability > 1e-15 * weight {
                *probability / weight
            } else {
                0.0
            };
        }
        joint
    }

    pub(in crate::simulation::iq) fn draw(
        &self,
        signal: &Signal,
        end: usize,
        probabilities: &[f64],
        random: &mut Sampler,
    ) -> History {
        let mut start = end;
        if !probabilities.is_empty() {
            let mut choice = random.unit();
            for (level, &probability) in probabilities.iter().enumerate() {
                if level != end && probability > 0.0 {
                    choice -= probability;
                    if choice < 0.0 {
                        start = level;
                        break;
                    }
                }
            }
        }
        let mut history = History::fixed(start);
        if !self.during_window {
            return history;
        }
        if start != end {
            let count = start.abs_diff(end);
            let level = |step| {
                if start > end {
                    start - step
                } else {
                    start + step
                }
            };
            let slope = |step| self.leaving(level(step)) - self.leaving(level(step + 1));
            if count == 1 {
                let time = conditional_jump_time(random.unit(), slope(0), self.duration);
                history.changes = Changes::One((cycle(signal, time), end));
            } else {
                let mut times = vec![0.0; count];
                for _ in 0..64 {
                    for (step, time) in times.iter_mut().enumerate() {
                        *time = conditional_jump_time(random.unit(), slope(step), self.duration);
                    }
                    if times.windows(2).all(|pair| pair[0] <= pair[1]) {
                        break;
                    }
                }
                times.sort_by(f64::total_cmp);
                history.changes = Changes::Cascade(
                    times
                        .into_iter()
                        .enumerate()
                        .map(|(step, time)| (cycle(signal, time), level(step + 1)))
                        .collect(),
                );
            }
        } else if !signal.acquisition
            && signal.weights.len() as f64 * signal.dt_ns - self.duration > 1e-9
            && self.leaving(end) > 0.0
        {
            let rate = self.leaving(end);
            let time = self.duration - (-random.unit()).ln_1p() / rate;
            let down = self.down[end] > 0.0
                && (self.up[end] == 0.0 || random.unit() < self.down[end] / rate);
            let next = if down { end - 1 } else { end + 1 };
            history.changes = Changes::One((cycle(signal, time), next));
        }
        history
    }

    fn leaving(&self, level: usize) -> f64 {
        self.down[level] + self.up[level]
    }
}

fn cycle(signal: &Signal, time: f64) -> i64 {
    signal.offset.saturating_add((time / signal.dt_ns) as i64)
}

fn identity(n: usize) -> Vec<f64> {
    let mut matrix = vec![0.0; n * n];
    for i in 0..n {
        matrix[i * n + i] = 1.0;
    }
    matrix
}

fn square(matrix: &[f64], n: usize, result: &mut [f64]) {
    result.fill(0.0);
    for (row, output) in matrix.chunks_exact(n).zip(result.chunks_exact_mut(n)) {
        for (&factor, source) in row.iter().zip(matrix.chunks_exact(n)) {
            if factor != 0.0 {
                for (out, &value) in output.iter_mut().zip(source) {
                    *out += factor * value;
                }
            }
        }
    }
}

// Uniformization represents exp(G t) as the average of stochastic steps
// I + G / rate over a Poisson count. Squaring keeps the Poisson mean small.
fn window_transition(down: &[f64], up: &[f64], time: f64) -> Result<Vec<f64>, Error> {
    let n = down.len();
    let rate = down.iter().zip(up).map(|(a, b)| a + b).fold(0.0, f64::max);
    let lambda = rate * time;
    if !lambda.is_finite() {
        return Err(invalid("IQ relaxation rate is outside the finite range"));
    }
    let mut term = identity(n);
    if lambda == 0.0 {
        return Ok(term);
    }
    let squarings = lambda.log2().ceil().max(0.0) as i32;
    let mean = lambda * 2.0_f64.powi(-squarings);
    let mut factor = (-mean).exp();
    let mut total: Vec<_> = term.iter().map(|x| x * factor).collect();
    let mut next = vec![0.0; n * n];
    for count in 1..=32 {
        factor *= mean / f64::from(count);
        for col in 0..n {
            let lower = down[col] / rate;
            let raise = up[col] / rate;
            for row in 0..n {
                let at = row * n + col;
                let mut value = term[at] * (1.0 - lower - raise).max(0.0);
                if col > 0 {
                    value += term[at - 1] * lower;
                }
                if col + 1 < n {
                    value += term[at + 1] * raise;
                }
                next[at] = value;
                total[at] += factor * value;
            }
        }
        std::mem::swap(&mut term, &mut next);
        if factor < f64::EPSILON * 0.01 {
            break;
        }
    }
    for _ in 0..squarings {
        square(&total, n, &mut next);
        for col in 0..n {
            let mass = next[col..].iter().step_by(n).sum::<f64>();
            for cell in next[col..].iter_mut().step_by(n) {
                *cell /= mass;
            }
        }
        let settled = total
            .iter()
            .zip(&next)
            .all(|(a, b)| (a - b).abs() <= 2.0 * f64::EPSILON);
        std::mem::swap(&mut total, &mut next);
        if settled {
            break;
        }
    }
    Ok(total)
}

// Restricted pseudoinverse on an orthonormal basis of zero-total population
// shifts. A one-sided Jacobi SVD keeps the small singular values accurate.
fn population_inverse(transition: &[f64], n: usize) -> Vec<f64> {
    let mut basis = Vec::with_capacity(n - 1);
    let mut moved: Vec<Vec<f64>> = Vec::with_capacity(n - 1);
    for col in 0..n - 1 {
        let scale = (((col + 1) * (col + 2)) as f64).sqrt().recip();
        let mut vector = vec![0.0; n];
        vector[..=col].fill(scale);
        vector[col + 1] = -scale * (col + 1) as f64;
        moved.push(
            transition
                .chunks_exact(n)
                .map(|row| dot(row, &vector))
                .collect(),
        );
        basis.push(vector);
    }

    for _ in 0..32 {
        let mut changed = false;
        for right in 1..moved.len() {
            for left in 0..right {
                let a = dot(&moved[left], &moved[left]);
                let b = dot(&moved[right], &moved[right]);
                let both = dot(&moved[left], &moved[right]);
                if both.abs() <= 8.0 * f64::EPSILON * (a * b).sqrt() {
                    continue;
                }
                let ratio = (b - a) / (2.0 * both);
                let tangent = ratio.signum() / (ratio.abs() + ratio.hypot(1.0));
                let cosine = tangent.hypot(1.0).recip();
                let sine = cosine * tangent;
                rotate(&mut moved, left, right, cosine, sine);
                rotate(&mut basis, left, right, cosine, sine);
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    let mut inverse = vec![0.0; n * n];
    for (source, evolved) in basis.iter().zip(&moved) {
        let norm2 = dot(evolved, evolved);
        if norm2 > 1e-12 {
            for (&value, row) in source.iter().zip(inverse.chunks_exact_mut(n)) {
                for (out, &component) in row.iter_mut().zip(evolved) {
                    *out += value * component / norm2;
                }
            }
        }
    }
    inverse
}

fn dot(left: &[f64], right: &[f64]) -> f64 {
    left.iter().zip(right).map(|(a, b)| a * b).sum()
}

fn rotate(columns: &mut [Vec<f64>], left: usize, right: usize, cosine: f64, sine: f64) {
    let (before, after) = columns.split_at_mut(right);
    for (a, b) in before[left].iter_mut().zip(&mut after[0]) {
        let rotated = cosine * *a - sine * *b;
        *b = sine * *a + cosine * *b;
        *a = rotated;
    }
}

#[cfg(test)]
mod tests {
    use super::{IqRelaxation, Ladder};

    #[test]
    fn cascade_inverts_the_cold_ladder_and_uses_thermal_equilibrium_for_long_windows() {
        let settings = IqRelaxation {
            t1_ns: 100.0,
            thermal_population: 0.0,
            during_window: true,
        };
        let cold = Ladder::new(settings, 3, 100.0).unwrap();
        let survive = (-1.0_f64).exp();
        let expected = [
            (1.0 - survive).powi(2),
            2.0 * survive * (1.0 - survive),
            survive.powi(2),
        ];
        for (level, probability) in expected.into_iter().enumerate() {
            assert!((cold.transition[3 * level + 2] - probability).abs() < 1e-13);
            let inferred = cold.starts(level, &expected);
            if level != 2 {
                assert!((inferred[2] - 1.0).abs() < 1e-13);
            }
        }

        let warm = Ladder::new(
            IqRelaxation {
                thermal_population: 0.2,
                ..settings
            },
            3,
            1e6,
        )
        .unwrap();
        let inferred = warm.starts(0, &warm.stationary);
        for (start, stationary) in inferred.iter().zip(&warm.stationary) {
            assert!((start - stationary).abs() < 1e-13);
        }
    }

    #[test]
    fn warm_qutrit_start_probabilities_match_python() {
        let model = Ladder::new(
            IqRelaxation {
                t1_ns: 150.0,
                thermal_population: 0.19,
                during_window: true,
            },
            3,
            200.0,
        )
        .unwrap();
        // IQModel.window_starts for an initial population of [0.15, 0.20, 0.65].
        let end = [0.4748283533063191, 0.3700547853079983, 0.15511686138568268];
        let expected = [
            [0.2695558341295872, 0.22712359303317967, 0.5033205728372331],
            [0.05126992885998151, 0.19460248448832285, 0.7541275866516957],
            [
                0.019563086898126424,
                0.12984853823751513,
                0.8505883748643585,
            ],
        ];
        for (level, weights) in expected.into_iter().enumerate() {
            let starts = model.starts(level, &end);
            assert_eq!(starts.len(), 3);
            for (actual, expected) in starts.iter().zip(weights) {
                assert!(
                    (actual - expected).abs() < 1e-10,
                    "level {level}: {actual} versus {expected}"
                );
            }
        }
    }
}
