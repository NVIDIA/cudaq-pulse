# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Coherence: T1, Ramsey and Echo (Neutral Atoms): the code of the tutorial, as one script.

https://nvidia.github.io/cudaq-pulse/tutorials/coherence.html?target=neutral-atoms

Generated from docs/tutorials/coherence.rst by tools/tutorial-scripts.py: edit
the page, not this file.
"""

# %% What the model knows
import math

import numpy as np

import cudaq_pulse as pulse

system = pulse.quantum_system("atom_array:1")
atom = system.qudits[0]
physical = system.physical_qudits[atom.index]
scale = system.drive_amplitude_scale(atom.index)
flip = math.pi / (scale * 250)
print(f"T1: {physical.t1_us} µs, T2*: {physical.t2_star_us} µs")
print(f"π pulse amplitude: {flip:.4f}")

# Prints:
#   T1: 150.0 µs, T2*: 4.0 µs
#   π pulse amplitude: 1.0000


# %% Measure T1
@pulse.kernel
def t1(qudit, amplitude: float, wait_ns: float):
    line = get_drive_line(qudit)
    drive(line, square(250 * pulse.ns, amplitude))
    wait(line, wait_ns * pulse.ns)


waits = np.linspace(0, 300_000, 7)
populations = pulse.simulate(t1, atom, flip, waits).level_population(1)
print("excited:", populations.round(3).tolist())

# Prints:
#   excited: [0.984, 0.705, 0.505, 0.362, 0.259, 0.186, 0.133]


# %% Fit T1
def fit_us(waits_ns, signal):
    slope, _ = np.polyfit(waits_ns, np.log(signal), 1)
    return -1 / slope / 1000


excess = populations - physical.thermal_population
fitted_t1_us = fit_us(waits, excess)
assert np.isclose(fitted_t1_us, physical.t1_us, rtol=0.1)


print(f"fitted T1: {fitted_t1_us:.1f} µs")

# Prints:
#   fitted T1: 150.0 µs


# %% Ramsey fringes
@pulse.kernel
def ramsey(
    qudit,
    amplitude: float,
    tau_ns: float,
    last: int,
    refocus: int,
    detuning_hz: float,
):
    line = get_drive_line(qudit)
    shift_frequency(line.tone, detuning_hz)
    drive(line, square(250 * pulse.ns, amplitude / 2))
    wait(line, tau_ns / 2 * pulse.ns)
    if refocus:
        drive(line, square(250 * pulse.ns, amplitude))
    wait(line, tau_ns / 2 * pulse.ns)
    drive(line, square(250 * pulse.ns, last * amplitude / 2))


ramsey_waits = np.linspace(0, 8_000, 9)
plus, minus = (
    pulse.simulate(ramsey, atom, flip, ramsey_waits, last, 0, 0.0)
    .level_population(1)
    for last in (1, -1)
)
contrast = plus - minus
print("contrast:", contrast[::2].round(3).tolist())

# Prints:
#   contrast: [0.939, 0.57, 0.346, 0.21, 0.127]


# %% Fit the Ramsey contrast
fitted_t2_us = fit_us(ramsey_waits, contrast)
assert np.isclose(fitted_t2_us, physical.t2_star_us, rtol=0.1)


print(f"fitted T2*: {fitted_t2_us:.1f} µs")

# Prints:
#   fitted T2*: 4.0 µs


# %% Cancel the detuning with an echo
detunings = np.array([0.0, 250e3])
plain, echoed = (
    pulse.simulate(ramsey, atom, flip, 2000.0, 1, refocus, detunings)
    .level_population(1)
    for refocus in (0, 1)
)
print("Ramsey:", plain.round(3).tolist())
print("echo:", echoed.round(3).tolist())
assert np.ptp(echoed) < np.ptp(plain) / 10

# Prints:
#   Ramsey: [0.784, 0.248]
#   echo: [0.224, 0.233]


# %% Any detuning, not only this one
detunings = np.linspace(0, 500e3, 5)
for refocus in (0, 1):
    sweep = pulse.simulate(
        ramsey, atom, flip, 2000.0, 1, refocus, detunings
    )
    excited = sweep.level_population(1)
    print("echo" if refocus else "Ramsey", excited.round(3).tolist())

# Prints:
#   Ramsey [0.784, 0.429, 0.248, 0.689, 0.655]
#   echo [0.224, 0.229, 0.233, 0.223, 0.26]


# %% Fit the echo's T2
minus, plus = (
    pulse.simulate(ramsey, atom, flip, ramsey_waits, last, 1, 0.0)
    .level_population(1)
    for last in (-1, 1)
)
echo_us = fit_us(ramsey_waits, minus - plus)
print(f"echo T2: {echo_us:.1f} µs")
assert np.isclose(echo_us, physical.t2_star_us, rtol=0.1)

# Prints:
#   echo T2: 4.0 µs
