// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/// NumPy's PCG64 stream, initialized from the seeded state in a Python oracle.
#[derive(Clone, Copy)]
pub struct Pcg64 {
    state: u128,
    increment: u128,
}

impl Pcg64 {
    pub fn from_state(state: u128, increment: u128) -> Self {
        Self { state, increment }
    }

    pub fn draw(&mut self) -> f64 {
        const MULTIPLIER: u128 = 47_026_247_687_942_121_848_144_207_491_837_523_525;
        self.state = self
            .state
            .wrapping_mul(MULTIPLIER)
            .wrapping_add(self.increment);
        let word = (self.state >> 64) as u64 ^ self.state as u64;
        let rotation = (self.state >> 122) as u32;
        (word.rotate_right(rotation) >> 11) as f64 * (1.0 / 9_007_199_254_740_992.0)
    }
}
