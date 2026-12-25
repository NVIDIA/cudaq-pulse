// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Ported from NumPy 2.5.3, numpy/random/src/philox/philox.h and
// numpy/random/src/distributions/distributions.c. See the crate's
// THIRD_PARTY_NOTICES for the original copyright and license terms.

use super::ziggurat::{ADMISSION, DENSITY, WIDTH};

pub(super) struct Generator {
    counter: [u64; 4],
    key: [u64; 2],
    block: [u64; 4],
    next: usize,
}

impl Generator {
    pub(super) fn new(key: [u64; 2], purpose: u64, first: u64, second: u64) -> Self {
        Self {
            counter: [0, second, first, purpose],
            key,
            block: [0; 4],
            next: 4,
        }
    }

    fn next_u64(&mut self) -> u64 {
        if self.next == 4 {
            for word in &mut self.counter {
                *word = word.wrapping_add(1);
                if *word != 0 {
                    break;
                }
            }
            let mut block = self.counter;
            let mut key = self.key;
            for _ in 0..10 {
                let first = u128::from(block[0]) * 0xd2e7_470e_e14c_6c93;
                let second = u128::from(block[2]) * 0xca5a_8263_9512_1157;
                block = [
                    (second >> 64) as u64 ^ block[1] ^ key[0],
                    second as u64,
                    (first >> 64) as u64 ^ block[3] ^ key[1],
                    first as u64,
                ];
                key[0] = key[0].wrapping_add(0x9e37_79b9_7f4a_7c15);
                key[1] = key[1].wrapping_add(0xbb67_ae85_84ca_a73b);
            }
            self.block = block;
            self.next = 0;
        }
        let word = self.block[self.next];
        self.next += 1;
        word
    }

    pub(super) fn uniform(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 * (1.0 / 9_007_199_254_740_992.0)
    }

    pub(super) fn normal(&mut self) -> f64 {
        const EDGE: f64 = 3.654_152_885_361_009;
        const INVERSE_EDGE: f64 = 0.273_661_237_329_758_3;
        loop {
            let bits = self.next_u64();
            let row = (bits & 0xff) as usize;
            let magnitude = (bits >> 9) & 0x000f_ffff_ffff_ffff;
            let value = magnitude as f64 * WIDTH[row];
            let signed = if bits & 0x100 == 0 { value } else { -value };
            if magnitude < ADMISSION[row] {
                return signed;
            }
            if row == 0 {
                loop {
                    let x = -INVERSE_EDGE * (-self.uniform()).ln_1p();
                    let y = -(-self.uniform()).ln_1p();
                    if y + y > x * x {
                        let tail = EDGE + x;
                        return if magnitude & 0x100 == 0 { tail } else { -tail };
                    }
                }
            }
            let sample = (DENSITY[row - 1] - DENSITY[row]) * self.uniform() + DENSITY[row];
            if sample < (-0.5 * signed * signed).exp() {
                return signed;
            }
        }
    }

    /// A Poisson variate at the large mean of one top-level telegraph window.
    pub(super) fn poisson_window(&mut self, mean: f64) -> u64 {
        let log_mean = mean.ln();
        let b = 0.931 + 2.53 * mean.sqrt();
        let a = -0.059 + 0.02483 * b;
        let alpha = 1.1239 + 1.1328 / (b - 3.4);
        let quick = 0.9277 - 3.6224 / (b - 2.0);
        loop {
            let u = self.uniform() - 0.5;
            let v = self.uniform();
            let distance = 0.5 - u.abs();
            if distance == 0.0 {
                continue;
            }
            let candidate = ((2.0 * a / distance + b) * u + mean + 0.43).floor();
            if distance >= 0.07 && v <= quick {
                return candidate as u64;
            }
            if candidate < 0.0 || (distance < 0.013 && v > distance) {
                continue;
            }
            if v.ln() + alpha.ln() - (a / (distance * distance) + b).ln()
                <= -mean + candidate * log_mean - log_gamma(candidate + 1.0)
            {
                return candidate as u64;
            }
        }
    }

    pub(super) fn binomial(&mut self, count: u64, probability: f64) -> u64 {
        if count == 0 || probability == 0.0 {
            return 0;
        }
        let p = probability.min(1.0 - probability);
        let value = if count as f64 * p <= 30.0 {
            self.binomial_inversion(count, p)
        } else {
            self.binomial_btpe(count, p)
        };
        if probability > 0.5 {
            count - value
        } else {
            value
        }
    }

    fn binomial_inversion(&mut self, n: u64, p: f64) -> u64 {
        let q = 1.0 - p;
        let initial = (n as f64 * (-p).ln_1p()).exp();
        let mean = n as f64 * p;
        let bound = n.min((mean + 10.0 * (mean * q + 1.0).sqrt()) as u64);
        let mut count = 0;
        let mut mass = initial;
        let mut sample = self.uniform();
        while sample > mass {
            count += 1;
            if count > bound {
                count = 0;
                mass = initial;
                sample = self.uniform();
            } else {
                sample -= mass;
                mass = ((n - count + 1) as f64 * p * mass) / (count as f64 * q);
            }
        }
        count
    }

    // Kachitvichyanukul and Schmeiser's triangle, parallelogram and two exponential tails.
    fn binomial_btpe(&mut self, count: u64, p: f64) -> u64 {
        let n = count as f64;
        let q = 1.0 - p;
        let variance = n * p * q;
        let mode = n * p + p;
        let m = mode.floor();
        let middle = m + 0.5;
        let triangle = (2.195 * variance.sqrt() - 4.6 * q).floor() + 0.5;
        let left = middle - triangle;
        let right = middle + triangle;
        let c = 0.134 + 20.5 / (15.3 + m);
        let a = (mode - left) / (mode - left * p);
        let left_rate = a * (1.0 + a / 2.0);
        let a = (right - mode) / (right * q);
        let right_rate = a * (1.0 + a / 2.0);
        let parallelogram = triangle * (1.0 + 2.0 * c);
        let left_tail = parallelogram + c / left_rate;
        let right_tail = left_tail + c / right_rate;

        loop {
            let u = self.uniform() * right_tail;
            let v = self.uniform();
            if u <= triangle {
                return (middle - triangle * v + u).floor() as u64;
            }
            let (candidate, weight) = if u <= parallelogram {
                let x = left + (u - triangle) / c;
                let weight = v * c + 1.0 - (m - x + 0.5).abs() / triangle;
                if weight > 1.0 {
                    continue;
                }
                (x.floor(), weight)
            } else if u <= left_tail {
                if v == 0.0 {
                    continue;
                }
                (
                    (left + v.ln() / left_rate).floor(),
                    v * (u - parallelogram) * left_rate,
                )
            } else {
                if v == 0.0 {
                    continue;
                }
                (
                    (right - v.ln() / right_rate).floor(),
                    v * (u - left_tail) * right_rate,
                )
            };
            if candidate < 0.0 || candidate > n {
                continue;
            }
            if accepts_binomial(n, p, m, variance, candidate, weight) {
                return candidate as u64;
            }
        }
    }
}

fn accepts_binomial(n: f64, p: f64, mode: f64, variance: f64, candidate: f64, weight: f64) -> bool {
    let q = 1.0 - p;
    let distance = (candidate - mode).abs();
    if distance <= 20.0 || distance >= variance / 2.0 - 1.0 {
        let slope = p / q;
        let numerator = slope * (n + 1.0);
        let mut ratio = 1.0;
        if mode < candidate {
            for i in mode as u64 + 1..=candidate as u64 {
                ratio *= numerator / i as f64 - slope;
            }
        } else {
            for i in candidate as u64 + 1..=mode as u64 {
                ratio /= numerator / i as f64 - slope;
            }
        }
        return weight <= ratio;
    }

    let margin = (distance / variance)
        * ((distance * (distance / 3.0 + 0.625) + 1.0 / 6.0) / variance + 0.5);
    let approximation = -distance * distance / (2.0 * variance);
    let log_weight = weight.ln();
    if log_weight < approximation - margin {
        return true;
    }
    if log_weight > approximation + margin {
        return false;
    }

    let shifted_candidate = candidate + 1.0;
    let shifted_mode = mode + 1.0;
    let mode_complement = n + 1.0 - mode;
    let candidate_complement = n - candidate + 1.0;
    let limit = (mode + 0.5) * (shifted_mode / shifted_candidate).ln()
        + (n - mode + 0.5) * (mode_complement / candidate_complement).ln()
        + (candidate - mode) * (candidate_complement * p / (shifted_candidate * q)).ln()
        + stirling_correction(shifted_mode)
        + stirling_correction(mode_complement)
        - stirling_correction(shifted_candidate)
        - stirling_correction(candidate_complement);
    log_weight <= limit
}

fn stirling_correction(x: f64) -> f64 {
    let squared = x * x;
    (13_860.0 - (462.0 - (132.0 - (99.0 - 140.0 / squared) / squared) / squared) / squared)
        / x
        / 166_320.0
}

fn log_gamma(x: f64) -> f64 {
    if x == 1.0 || x == 2.0 {
        return 0.0;
    }
    let shifts = (7.0 - x).max(0.0) as usize;
    let mut shifted = x + shifts as f64;
    let square_inverse = (1.0 / shifted) * (1.0 / shifted);
    let coefficients = [
        8.333_333_333_333_333e-2,
        -2.777_777_777_777_778e-3,
        7.936_507_936_507_937e-4,
        -5.952_380_952_380_952e-4,
        8.417_508_417_508_418e-4,
        -1.917_526_917_526_918e-3,
        6.410_256_410_256_41e-3,
        -2.955_065_359_477_124e-2,
        1.796_443_723_688_307e-1,
        -1.392_432_216_905_90,
    ];
    let remainder = coefficients
        .into_iter()
        .rev()
        .reduce(|tail, term| tail * square_inverse + term)
        .unwrap();
    let mut value =
        remainder / shifted + 0.918_938_533_204_672_7 + (shifted - 0.5) * shifted.ln() - shifted;
    for _ in 0..shifts {
        value -= (shifted - 1.0).ln();
        shifted -= 1.0;
    }
    value
}
