#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Single-photon loss of a storage mode.

Demonstrates:
  - A storage mode whose t1_us is its single-photon loss
  - A coherent state given as the initial state
  - Its amplitude and photon number while it idles, against the closed forms

A qudit's ``t1_us`` is the loss of one photon at a time: on a linear mode it
keeps a coherent state pure and coherent, with its amplitude falling as
``beta e^{-t / (2 T1)}`` and its mean photon number as ``|beta|^2 e^{-t / T1}``.
This loss is what flips the photon-number parity of a cat, its phase flips.

The numbers are illustrative (those of the physics tests' references), not
those of a device.
"""

# [start lossy mode]
# A storage mode with a T1 of 1 us and no dephasing beyond it (T2 = 2 T1)
import math

import cudaq_pulse as pulse
import numpy as np
from cudaq_pulse.quantum_systems import (
    MicrowaveDrive,
    OscillatorModel,
    PhysicalQudit,
)

LEVELS, T1_US = 30, 1.0
system = pulse.quantum_system(
    name="lossy-storage-mode",
    qudits={
        0: PhysicalQudit(
            0,
            4.0e9,
            T1_US,
            2 * T1_US,
            label="storage",
            drive=MicrowaveDrive(amplitude_scale_rad_per_ns=1.0),
        )
    },
    model=OscillatorModel(levels={0: LEVELS}),
)
storage = system.qudit("storage")
# [end lossy mode]


# [start coherent state]
# A coherent state of amplitude 2 (4 photons), as the initial state


def coherent(beta: complex, levels: int) -> np.ndarray:
    amplitudes = np.zeros(levels, dtype=complex)
    amplitudes[0] = 1.0
    for n in range(1, levels):
        amplitudes[n] = amplitudes[n - 1] * beta / math.sqrt(n)
    return amplitudes / np.linalg.norm(amplitudes)


BETA = 2.0
lowering = np.diag(np.sqrt(np.arange(1, LEVELS)), 1)
number = np.diag(np.arange(LEVELS, dtype=float))
# [end coherent state]


# [start idle]
# Idle for a time t and compare with the closed forms


@pulse.kernel
def idle_mode(mode, wait_ns: float):
    wait(get_drive_line(mode), wait_ns * pulse.ns)


# One simulation per wait, from one call: an array sweeps wait_ns.
waits_ns = np.array([250.0, 500.0, 1000.0])
idled = pulse.simulate(
    idle_mode,
    storage,
    waits_ns,
    initial_state=coherent(BETA, LEVELS),
    dt_ns=1.0,
)
for wait_ns, rho in zip(waits_ns, idled.density_matrix, strict=True):
    mean = np.real(np.trace(rho @ number))
    amplitude = np.trace(rho @ lowering)
    purity = np.real(np.trace(rho @ rho))
    t_over_t1 = wait_ns / (1000.0 * T1_US)
    print(
        f"t = {wait_ns:6.0f} ns: <n> = {mean:.6f} (closed form "
        f"{BETA**2 * math.exp(-t_over_t1):.6f}), "
        f"<a> = {amplitude.real:.6f} (closed form "
        f"{BETA * math.exp(-t_over_t1 / 2):.6f}), purity {purity:.9f}"
    )
    assert abs(mean - BETA**2 * math.exp(-t_over_t1)) < 1e-6
    assert abs(amplitude - BETA * math.exp(-t_over_t1 / 2)) < 1e-6
    assert abs(purity - 1.0) < 1e-6
# [end idle]
