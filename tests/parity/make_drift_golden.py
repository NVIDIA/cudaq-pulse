# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Record named Python drift histories for Rust."""

import json
import math
from fractions import Fraction
from pathlib import Path

import cudaq_pulse as pulse
from cudaq_pulse.ops import drive, get_drive_line, square, wait
from cudaq_pulse.quantum_systems import MicrowaveDrive, PhysicalQudit
from cudaq_pulse.quantum_systems.drift import (
    ConstantRate,
    Drift,
    LogWalk,
    OrnsteinUhlenbeck,
    ParameterDrift,
    RandomWalk,
    Telegraph,
    _key,
)
from cudaq_pulse.systems import transmon_surface17

GOLDEN = Path(__file__).with_name("drift.json")
NESTED_GOLDEN = Path(__file__).with_name("nested_drift.json")


@pulse.kernel
def drifted_ramsey(qubit):
    line = get_drive_line(qubit)
    half_pi = square(40, math.pi / 40)
    drive(line, half_pi)
    wait(line, 2000)
    drive(line, half_pi)


def sample(seed, qudit, field, calibrated, law, ages):
    return named_samples(seed, (qudit, field), calibrated, law, ages)


def named_samples(seed, name, calibrated, law, ages):
    path = law._path(_key(seed, name))
    return [[age, law._value(calibrated, age, path)] for age in ages]


def parameter_defaults():
    qudit = PhysicalQudit(
        index=0,
        frequency_hz=5e9,
        anharmonicity_hz=-200e6,
        t1_us=30.0,
        t2_star_us=20.0,
        drive=MicrowaveDrive(amplitude_scale_rad_per_ns=1.25),
    )
    system = pulse.quantum_system(name="parameter-drift-reference", qudits={0: qudit})
    seed = 401
    drift = Drift({0: ParameterDrift()}, seed=seed)
    points = []
    for age in [3600.0, 0.0, 7200.0, 600.0, 3600.0, 0.5]:
        true = drift(system, age * pulse.s).true_qudits[0]
        points.append([age, true.frequency_hz, true.t1_us, true.drive.amplitude_scale_rad_per_ns])
    return {
        "seed": seed,
        "points": points,
        "snapshot": str(drift(system, 1.25 * pulse.s)),
    }


def law_display():
    fractional = pulse.Time(Fraction(1230001, 1000))
    return [
        repr(Telegraph(0.25, fractional)),
        repr(OrnsteinUhlenbeck(20e3, fractional)),
        repr(RandomWalk(12.5, fractional)),
        repr(LogWalk(0.15, fractional)),
        repr(ConstantRate(3e-5, fractional)),
        repr(ParameterDrift()),
        repr(ParameterDrift(frequency=None, t1=Telegraph(0.25, fractional), amplitude=None)),
    ]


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
        "law_display": law_display(),
        "parameter_defaults": parameter_defaults(),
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


def nested_fixture():
    qs = transmon_surface17()
    (coupling,) = [coupling for coupling in qs.couplings if coupling.qudits == (14, 4)]
    frequency = qs.physical_qudits[0].frequency_hz
    shift = qs.physical_qudits[3].readout.dispersive_shift_hz
    drift = Drift(
        {
            0: {"frequency_hz": OrnsteinUhlenbeck(200e3, 10 * pulse.s)},
            3: {"readout": {"dispersive_shift_hz": RandomWalk(20e3, 3600 * pulse.s)}},
            (4, 14): {"strength_hz": OrnsteinUhlenbeck(5e4, 3600 * pulse.s)},
        },
        seed=5,
    )
    probe_qudit = PhysicalQudit(
        index=0,
        frequency_hz=frequency,
        anharmonicity_hz=-184e6,
        t1_us=0.0,
        t2_star_us=0.0,
        drive=MicrowaveDrive(amplitude_scale_rad_per_ns=1.0),
    )
    probe = pulse.quantum_system(name="drift-probe", qudits={0: probe_qudit})
    fixed_program = drifted_ramsey.lower(probe.qudits[0])
    points = []
    age = 0 * pulse.s
    for _ in range(100):
        true = drift(qs, age)
        (true_coupling,) = [c for c in true.true_couplings if c.qudits == coupling.qudits]
        true_frequency = true.true_qudits[0].frequency_hz
        true_probe = probe.replace(qudits={0: probe_qudit.replace(frequency_hz=true_frequency)})
        result = pulse.simulate(
            fixed_program,
            quantum_system=true_probe,
            initial_state=[1.0, 0.0],
            levels=2,
            dt_ns=0.25,
            shots_count=400,
            seed=5,
        )
        points.append(
            [
                age / pulse.s,
                true_frequency,
                true.true_qudits[3].readout.dispersive_shift_hz,
                true_coupling.strength_hz,
                result.level_population(1),
            ]
        )
        age += 20 * pulse.ms
    step = 2**16 * 0.5
    return {
        "guide": {
            "calibrated": [frequency, shift, coupling.strength_hz],
            "points": points,
        },
        "walk": named_samples(
            17,
            (3, "readout", "dispersive_shift_hz"),
            -4000.0,
            RandomWalk(12.5, 0.5 * pulse.s),
            [0.01, 0.0, step, step + 0.125, step * 256 - 0.01, step * 259 + 0.125, 0.01],
        ),
        "log_walk": named_samples(
            71,
            (3, "readout", "amplifiers", 1, "noise_temperature_k"),
            3.0,
            LogWalk(0.15, 3600 * pulse.s),
            [3600.0, 1800.25, 0.0, 7200.0, 1800.25],
        ),
        "constant_rate": named_samples(
            71,
            (3, "readout", "amplifiers", 0, "gain_db"),
            20.0,
            ConstantRate(0.3, 3600 * pulse.s),
            [3600.0, 1800.25, 0.0, 7200.0, 1800.25],
        ),
    }


if __name__ == "__main__":
    GOLDEN.write_text(json.dumps(fixture(), sort_keys=True, indent=2, allow_nan=False) + "\n")
    NESTED_GOLDEN.write_text(
        json.dumps(nested_fixture(), sort_keys=True, indent=2, allow_nan=False) + "\n"
    )
