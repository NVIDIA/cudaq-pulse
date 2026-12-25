# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Record Python telegraph and Ornstein–Uhlenbeck histories for Rust."""

import json
from pathlib import Path

import cudaq_pulse as pulse
from cudaq_pulse.quantum_systems.drift import OrnsteinUhlenbeck, Telegraph, _key

GOLDEN = Path(__file__).with_name("drift.json")


def sample(seed, qudit, field, calibrated, law, ages):
    path = law._path(_key(seed, (qudit, field)))
    return [[age, law._value(calibrated, age, path)] for age in ages]


def fixture():
    # Include reversals, window boundaries, and a short dwell read an hour later.
    telegraph_inputs = [
        (
            11,
            0,
            29.1,
            0.25,
            600.0,
            [3600, 0, 7200, 3600, 0.25, 599.5, 600, 600.5, 600 * 1024**3, 600 * 1024**3 + 1234.5],
        ),
        (79, 4, 18.5, 0.55, 1e-6, [3600, 0, 1e-6, 100.055, 3600, 0.5e-6, 6e-6, 39.2e-6]),
    ]
    # The second history crosses a coarse-grid block as well as bridge boundaries.
    ou_inputs = [
        (11, 0, 0.0, 20e3, 3600.0, [3600, 0, 7200, 3600, 5.5, 3599.5, 3600.5, 43200]),
        (
            4,
            9,
            0.0,
            0.75,
            1.25,
            [20480, 0, 5.25, 20480 * 259 + 0.125, 5.25, 20479.5, 20480.5, 40960, 20480 * 256],
        ),
    ]
    return {
        "telegraphs": [
            {
                "seed": seed,
                "qudit": qudit,
                "calibrated": calibrated,
                "low_fraction": low,
                "dwell_seconds": dwell,
                "points": sample(
                    seed, qudit, "t1_us", calibrated, Telegraph(low, dwell * pulse.s), ages
                ),
            }
            for seed, qudit, calibrated, low, dwell, ages in telegraph_inputs
        ],
        "ou": [
            {
                "seed": seed,
                "qudit": qudit,
                "calibrated": calibrated,
                "sigma": sigma,
                "correlation_seconds": tau,
                "points": sample(
                    seed,
                    qudit,
                    "frequency_hz",
                    calibrated,
                    OrnsteinUhlenbeck(sigma, tau * pulse.s),
                    ages,
                ),
            }
            for seed, qudit, calibrated, sigma, tau, ages in ou_inputs
        ],
    }


if __name__ == "__main__":
    GOLDEN.write_text(json.dumps(fixture(), sort_keys=True, indent=2, allow_nan=False) + "\n")
