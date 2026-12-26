# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A Rabi Chevron: Sweeping Two Values (Neutral Atoms): the code of the tutorial, as one script.

https://nvidia.github.io/cudaq-pulse/tutorials/rabi_chevron.html?target=neutral-atoms

Generated from docs/tutorials/rabi_chevron.rst by tools/tutorial-scripts.py: edit
the page, not this file.
"""

# %% The kernel
import math

import numpy as np

import cudaq_pulse as pulse
from cudaq_pulse.quantum_systems import Drive, PhysicalQudit
from cudaq_pulse.quantum_systems.neutral_atom import (
    FluorescenceReadout,
    NeutralAtomModel,
)

system = pulse.quantum_system(
    name="one-atom",
    qudits={
        0: PhysicalQudit(
            0,
            None,
            t1_us=150.0,
            t2_star_us=4.0,
            drive=Drive(
                amplitude_scale_rad_per_ns=2 * math.pi * 2e6 * 1e-9
            ),
            readout=FluorescenceReadout(
                error_1to0=0.02, error_0to1=0.01
            ),
            site=0,
        )
    },
    sites=[(0.0, 0.0)],
    model=NeutralAtomModel(c6_hz_um6=862.69e9),
    clock_ghz=1.0,
)
qubit = system.qudits[0]
laser = system.physical_qudits[0].drive
assert laser is not None
assert laser.amplitude_scale_rad_per_ns is not None
scale: float = laser.amplitude_scale_rad_per_ns
print(f"π pulse at amplitude 1: {math.pi / scale:.1f} ns")


@pulse.kernel
def chevron(qudit, amplitude: float, detuning_hz: float):
    drive_line = get_drive_line(qudit)
    shift_frequency(drive_line.tone, detuning_hz)
    drive(drive_line, square(250 * pulse.ns, amplitude))

# Prints:
#   π pulse at amplitude 1: 250.0 ns


# %% The grid
amplitudes = np.linspace(0.0, 2.0, 17)
detunings_hz = np.linspace(-4e6, 4e6, 9)
grid_amplitudes, grid_detunings = np.meshgrid(
    amplitudes, detunings_hz, indexing="ij"
)

grid = pulse.simulate(chevron, qubit, grid_amplitudes, grid_detunings)
print(grid)
print("compilations:", chevron.cache_info().compiled)

# Prints:
#   <SweepResult of 153 members, shape (17, 9), qudits (0,), dims (2,)>
#   compilations: 1


# %% Reading the grid
excited = grid.level_population(1)
print(excited.shape)
print(excited[::4].round(2))

# Prints:
#   (17, 9)
#   [[0.   0.   0.   0.   0.   0.   0.   0.   0.  ]
#    [0.   0.04 0.19 0.39 0.49 0.39 0.19 0.04 0.  ]
#    [0.03 0.04 0.32 0.77 0.98 0.77 0.32 0.04 0.03]
#    [0.18 0.04 0.08 0.35 0.5  0.35 0.08 0.04 0.18]
#    [0.46 0.32 0.12 0.03 0.02 0.03 0.12 0.32 0.46]]


on_resonance = excited[:, 4]
best = int(np.argmax(on_resonance))
print(f"π amplitude {amplitudes[best]:.2f}: P(1) {on_resonance[best]:.3f}")
for detuning_hz, p in zip(detunings_hz, excited[best], strict=True):
    print(f"  {detuning_hz / 1e6:+3.0f} MHz: P(1) {p:.3f}")
assert on_resonance[best] > 0.9
assert np.argmax(excited[best]) == 4
assert excited[best, 0] < 0.5 and excited[best, -1] < 0.5

# Prints:
#   π amplitude 1.00: P(1) 0.984
#      -4 MHz: P(1) 0.034
#      -3 MHz: P(1) 0.043
#      -2 MHz: P(1) 0.325
#      -1 MHz: P(1) 0.766
#      +0 MHz: P(1) 0.984
#      +1 MHz: P(1) 0.766
#      +2 MHz: P(1) 0.325
#      +3 MHz: P(1) 0.043
#      +4 MHz: P(1) 0.034


assert np.allclose(excited, excited[:, ::-1], atol=1e-9)


# %% One member
member = grid[best, 2]
alone = pulse.simulate(chevron, qubit, amplitudes[best], detunings_hz[2])
print(member)
difference = abs(member.level_population(1) - alone.level_population(1))
print("the member is the simulation alone:", difference < 1e-12)
assert difference < 1e-12

# Prints:
#   <SimulationResult qudits (0,), dims (2,), 0 measurements, 1 branch, no records, 0.0 to 250.0 ns>
#   the member is the simulation alone: True


# %% The same grid, and a row of it
same = pulse.simulate(chevron, qubit, amplitudes[:, None], detunings_hz)
row = pulse.simulate(chevron, qubit, amplitudes[best], detunings_hz)
print(same.shape, row.shape)
assert np.allclose(same.level_population(1), excited, atol=1e-12)
assert np.allclose(row.level_population(1), excited[best], atol=1e-12)

# Prints:
#   (17, 9) (9,)


try:
    pulse.simulate(chevron, qubit, amplitudes, detunings_hz)
except pulse.InvalidValueError as error:
    print(error)

# Prints:
#   the swept arguments do not broadcast together: amplitude (17,), detuning_hz (9,). Arrays broadcast as NumPy's do: give arrays of the same shape, or a grid from np.meshgrid (or a[:, None] against b) to sweep every pair
