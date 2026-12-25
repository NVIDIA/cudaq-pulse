# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Coherence: T1, Ramsey and Echo (Cat Qubits): the code of the tutorial, as one script.

https://nvidia.github.io/cudaq-pulse/tutorials/coherence.html?target=cat-qubits

Generated from docs/tutorials/coherence.rst by tools/tutorial-scripts.py: edit
the page, not this file.
"""

# %% What the model knows
import numpy as np

import cudaq_pulse as pulse

system = pulse.quantum_system("cat_chain:1")
storage = system.qudit("C0")
physical = system.physical_qudits[storage.index]
scale = system.drive_amplitude_scale(storage.index)
amplitude = 2 * 2.0 / (scale * 40)
print(f"T1: {physical.t1_us} µs, T2*: {physical.t2_star_us} µs")
print(f"displacement amplitude: {amplitude:.4f}")

# Prints:
#   T1: 100.0 µs, T2*: 150.0 µs
#   displacement amplitude: 0.7958


# %% Measure T1
@pulse.kernel
def photon_decay(mode, amplitude: float, wait_ns: float):
    line = get_drive_line(mode)
    drive(line, square(40 * pulse.ns, amplitude))
    wait(line, wait_ns * pulse.ns)


def mean_photons(sweep):
    levels = sweep.level_populations(storage)
    return levels @ np.arange(levels.shape[-1])


waits = np.linspace(0, 200_000, 5)
sweep = pulse.simulate(photon_decay, storage, amplitude, waits)
populations = mean_photons(sweep)
print("mean photons:", populations.round(3).tolist())

# Prints:
#   mean photons: [3.999, 2.426, 1.471, 0.892, 0.541]


# %% Fit T1
def fit_us(waits_ns, signal):
    slope, _ = np.polyfit(waits_ns, np.log(signal), 1)
    return -1 / slope / 1000


excess = populations - physical.thermal_population
fitted_t1_us = fit_us(waits, excess)
assert np.isclose(fitted_t1_us, physical.t1_us, rtol=0.1)


print(f"fitted T1: {fitted_t1_us:.1f} µs")

# Prints:
#   fitted T1: 100.0 µs


# %% Ramsey fringes
@pulse.kernel
def ramsey(mode, amplitude: float, tau_ns: float, last: int):
    line = get_drive_line(mode)
    drive(line, square(40 * pulse.ns, amplitude))
    wait(line, tau_ns * pulse.ns)
    drive(line, square(40 * pulse.ns, last * amplitude))


probe = 2 * 0.1 / (scale * 40)
ramsey_waits = np.linspace(0, 225_000, 10)
plus, minus = (
    mean_photons(
        pulse.simulate(ramsey, storage, probe, ramsey_waits, last)
    )
    for last in (1, -1)
)
contrast = plus - minus
print("contrast:", contrast[::3].round(4).tolist())

# Prints:
#   contrast: [0.04, 0.024, 0.0145, 0.0088]


# %% Fit the Ramsey contrast
fitted_t2_us = fit_us(ramsey_waits, contrast)
assert np.isclose(fitted_t2_us, physical.t2_star_us, rtol=0.1)


print(f"fitted T2*: {fitted_t2_us:.1f} µs")

# Prints:
#   fitted T2*: 149.6 µs
