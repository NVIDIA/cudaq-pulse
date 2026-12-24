#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A driven oscillator that loses photons, against its closed form.

Demonstrates:
  - A linear mode of many levels: an ``OscillatorModel`` qudit that gives no
    ``anharmonicity_hz``, with its levels set by the model
  - A resonant drive and single-photon loss (the qudit's ``t1_us``) together
  - The mean photon number and the level populations of the final state,
    from ``level_populations()``, against the closed form
  - Choosing the number of levels: the population of the highest level and
    the error against the closed form as the levels grow

A resonant drive of Rabi rate ``A`` (in rad/ns, with an amplitude scale of
1 rad/ns) displaces the mode, and its ``t1_us`` removes one photon at a time
at the rate ``kappa = 1 / T1``. Together they keep the vacuum a coherent
state, of amplitude ``beta(t) = -i (A / kappa) (1 - e^{-kappa t / 2})``: its
level populations are a Poisson distribution of mean ``|beta(t)|^2``, which
rises to ``(A / kappa)^2`` as the drive and the loss balance.

The numbers are illustrative, not those of a device.
"""

# [start oscillator]
# A linear mode with a T1 of 1 us, no dephasing beyond it (T2* = 2 T1), and 16 levels
import math

import cudaq_pulse as pulse
import numpy as np
from cudaq_pulse.quantum_systems import MicrowaveDrive, OscillatorModel, PhysicalQudit

T1_US = 1.0
model = OscillatorModel(levels={0: 16})
system = pulse.quantum_system(
    name="driven-lossy-mode",
    qudits={
        0: PhysicalQudit(
            0,
            4.0e9,
            T1_US,
            2 * T1_US,
            label="mode",
            drive=MicrowaveDrive(amplitude_scale_rad_per_ns=1.0),
        )
    },
    model=model,
)
mode = system.qudit("mode")
print(model, model.levels_of(0), "levels")
# [end oscillator]


# [start drive with loss]
# Drive the mode on resonance while it loses photons, and read the final populations
@pulse.kernel
def drive_with_loss(mode, duration_ns: float, amplitude: float):
    drive(get_drive_line(mode), square(duration_ns * pulse.ns, amplitude))


AMPLITUDE = 0.002  # rad/ns: (A / kappa)^2 = 4 photons once the drive and the loss balance
KAPPA = 1.0 / (1000.0 * T1_US)  # per ns


def closed_form(t_ns: float) -> float:
    """The mean photon number after a drive of *t_ns* from the vacuum."""
    return (AMPLITUDE / KAPPA * (1.0 - math.exp(-KAPPA * t_ns / 2))) ** 2


def poisson(mean: float, levels: int) -> list[float]:
    return [math.exp(-mean) * mean**n / math.factorial(n) for n in range(levels)]


# An array of durations sweeps duration_ns: one call, a result per duration.
durations_ns = np.array([1000.0, 2000.0, 4000.0])
driven = pulse.simulate(drive_with_loss, mode, durations_ns, AMPLITUDE, dt_ns=0.5)
for t_ns, populations in zip(durations_ns, driven.level_populations(), strict=True):
    photons = sum(n * p for n, p in enumerate(populations))
    expected = poisson(closed_form(t_ns), len(populations))
    off_poisson = max(abs(p - q) for p, q in zip(populations, expected, strict=True))
    assert abs(photons - closed_form(t_ns)) < 1e-5
    assert off_poisson < 1e-6
    print(
        f"t = {t_ns:.0f} ns: <n> = {photons:.5f} (closed form {closed_form(t_ns):.5f}), "
        "populations Poisson within 1e-6"
    )
# [end drive with loss]


# [start levels]
# How many levels: the highest level's population and the error, as the levels grow
errors = []
for levels in (6, 8, 12, 16, 20):
    result = pulse.simulate(drive_with_loss, mode, 4000.0, AMPLITUDE, levels=levels, dt_ns=0.5)
    populations = result.level_populations()
    errors.append(abs(sum(n * p for n, p in enumerate(populations)) - closed_form(4000)))
    print(
        f"{levels:2d} levels ({levels**2:3d} density-matrix entries): "
        f"highest level holds {populations[-1]:.1e}, <n> off by {errors[-1]:.1e}"
    )
assert errors == sorted(errors, reverse=True) and errors[3] < 1e-5
# [end levels]
