# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Record the Python host calibration functions for Rust differential tests."""

import json
import math
import os
from pathlib import Path

from cudaq_pulse.classical import calibration as cal

from tests.parity.make_goldens import UPDATE_VAR

GOLDEN = Path(__file__).with_name("host_calibration.json")


def payload() -> str:
    data = {
        "t1": [
            [alpha, beta, survived, wait, *cal.t1_update(alpha, beta, survived, wait)]
            for alpha, beta in [(2.0, 40_000.0), (3.0, 450_000.0), (0.75, 2000.0)]
            for survived in [False, True]
            for wait in [-1.0, 0.0, 1e-18, 1e-4, 20_000.0, 1e7]
        ],
        "adaptive_t1": [
            [
                3.0,
                450_000.0,
                excited,
                wait,
                e10,
                e01,
                *cal.adaptive_t1_update(3.0, 450_000.0, excited, wait, e10, e01),
            ]
            for e10, e01 in [(0.0, 0.0), (0.11, 0.14), (0.02, 0.01), (0.0, 1.0)]
            for excited in [False, True]
            for wait in [0.0, 1e-16, 0.1, 50_000.0, 1e8]
        ],
        "t1_settings": [
            [a, b, scale, cal.t1_wait(a, b, scale), cal.adaptive_t1_wait(a, b, scale)]
            for a, b, scale in [(2.0, 40_000.0, 1.0), (3.0, 450_000.0, 0.51), (2.5, 875.0, 0.2)]
        ],
        "frequency": [
            [
                mean,
                sigma,
                excited,
                wait,
                phase,
                *cal.frequency_update(mean, sigma, excited, wait, phase),
            ]
            for mean, sigma in [(0.0, 2e6), (300e3, 200e3), (-400e3, 7e6)]
            for excited in [False, True]
            for wait, phase in [(0.0, 0.0), (25.0, 1.0), (200.0, 1.5), (2000.0, 10.0)]
        ],
        "ramsey_settings": [
            [mean, sigma, scale, cap, *cal.ramsey_setting(mean, sigma, scale, cap)]
            for mean, sigma in [(0.0, 2e6), (5e6, 120e3), (-9e6, 7e3)]
            for scale, cap in [(0.1, None), (0.155, 2000.0), (0.1, 50.0)]
        ],
        "binary_search": [
            [
                mean,
                sigma,
                outcome,
                wait,
                offset,
                contrast,
                coherence,
                *cal.binary_search_update(mean, sigma, outcome, wait, offset, contrast, coherence),
                cal.binary_search_wait(sigma, coherence),
                cal.binary_search_phase(mean, wait),
            ]
            for mean, sigma, wait in [
                (0.0, 2e6, 100.0),
                (300e3, 200e3, 700.0),
                (-800e3, 200.0, 1200.0),
            ]
            for offset, contrast, coherence in [(-0.02, 0.6, 10_000.0), (0.1, 0.95, 20_000.0)]
            for outcome in [-1, 1]
        ],
        "probabilities": [
            [
                wait,
                phase,
                detuning,
                t1,
                angle,
                scale,
                cal.survival_probability(wait, t1),
                cal.ramsey_probability(wait, phase, detuning),
                cal.rabi_probability(angle, scale),
            ]
            for wait, phase, detuning, t1, angle, scale in [
                (10_000.0, 1.0, 100e3, 20.0, 1.57, 0.9),
                (200.0, 0.5, -200e3, 0.0, 3.14, 1.1),
                (0.0, 0.0, 0.0, 100.0, 0.0, 1.0),
            ]
        ],
        "fringes": [
            [
                a,
                b,
                c,
                spacing,
                theta,
                delta,
                cal.three_point_decay(a, b, c, spacing),
                cal.three_point_phase(a, b, c, theta, delta),
            ]
            for a, b, c, spacing, theta, delta in [
                (0.9, 0.65, 0.52, 5000.0, 1.57, 0.1),
                (0.7, 0.55, 0.48, 2000.0, -0.7, 0.25),
            ]
        ],
        "bit_counts": [[bits, cal.count_ones(bits)] for bits in ([], [0], [1], [1, 0, 1, 1])],
        "decay_estimates": [
            [p0, p1, p3, spacing, shots, *cal.decay_time(p0, p1, p3, spacing, shots)]
            for p0, p1, p3, spacing, shots in [
                (0.95, 0.05 + 0.9 * math.exp(-0.25), 0.05 + 0.9 * math.exp(-0.75), 5000.0, 1000),
                (0.6, 0.55, 0.51, 20.0, 50),
                (0.6, 0.6, 0.6, 20.0, 50),
                (0.6, 0.55, 0.45, 20.0, 50),
            ]
        ],
        "sparse_phases": [
            [minus, zero, plus, shots, *cal.sparse_phase(minus, zero, plus, shots)]
            for minus, zero, plus, shots in [
                (0.1, 0.8, 0.4, 50),
                (0.7, 0.2, 0.45, 1000),
                (0.5, 0.5, 0.5, 30),
            ]
        ],
        "pi_train_corrections": [
            [amplitude, theta, turns, cal.pi_train_amplitude(amplitude, theta, turns)]
            for amplitude, theta, turns in [
                (math.pi / 20, -0.2, 21),
                (0.15, 0.4, 21),
                (0.1, 0.0, 1),
            ]
        ],
        "ramsey_detunings": [
            [mean, theta, wait, cal.ramsey_detuning(mean, theta, wait)]
            for mean, theta, wait in [
                (0.0, math.pi, 2000.0),
                (60e3, -0.14, 2000.0),
                (-20e3, 0.9, 1600.0),
            ]
        ],
    }
    return json.dumps(data, separators=(",", ":"), allow_nan=False, sort_keys=True) + "\n"


if __name__ == "__main__":
    if os.environ.get(UPDATE_VAR) != "1":
        raise SystemExit(f"Set {UPDATE_VAR}=1 to record the Python calibration data.")
    GOLDEN.write_text(payload(), encoding="utf-8")
