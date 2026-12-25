# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Measure and React: Active Qubit Reset (Neutral Atoms): the code of the tutorial, as one script.

https://nvidia.github.io/cudaq-pulse/tutorials/measure_and_react.html?target=neutral-atoms

Generated from docs/tutorials/measure_and_react.rst by tools/tutorial-scripts.py: edit
the page, not this file.
"""

# %% Outcomes and shots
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


@pulse.kernel
def measure_superposition(qudit):
    drive_line = get_drive_line(qudit)
    readout_line = get_readout_line(qudit)

    drive(drive_line, square(125 * pulse.ns, 1.0))
    sync(drive_line, readout_line)
    return readout(readout_line, square(10 * pulse.us, 0.1))


result = pulse.simulate(
    measure_superposition,
    qubit,
    shots_count=1000,
    seed=7,
)
records = np.asarray(result.records)

print("first five shots:", records[:5, 0].tolist())
print("fraction that read 1:", records.mean())

# Prints:
#   first five shots: [1, 1, 0, 1, 1]
#   fraction that read 1: 0.463


# %% Branch on the outcome
@pulse.kernel
def active_reset(qudit):
    drive_line = get_drive_line(qudit)
    readout_line = get_readout_line(qudit)
    image = square(10 * pulse.us, 0.1)

    drive(drive_line, square(125 * pulse.ns, 1.0))
    sync(drive_line, readout_line)
    outcome = readout(readout_line, image)

    sync(drive_line, readout_line)
    if outcome:
        drive(drive_line, square(250 * pulse.ns, 1.0))

    sync(drive_line, readout_line)
    return readout(readout_line, image)


result = pulse.simulate(
    active_reset,
    qubit,
    shots_count=1000,
    seed=7,
)
records = np.asarray(result.records)
first, second = records.mean(axis=0)

print(f"first image read 1:  {first:.3f}")
print(f"second image read 1: {second:.3f}")
print(f"ground level at the end: {result.level_population(0):.3f}")

# Prints:
#   first image read 1:  0.463
#   second image read 1: 0.005
#   ground level at the end: 0.993


# %% How the simulator follows both outcomes
for branch in result.branches:
    if branch.probability < 0.01:
        continue
    probability = round(branch.probability, 3)
    print(f"images {branch.levels}: {probability}")

# Prints:
#   images (0, 0): 0.537
#   images (1, 0): 0.456


# %% See the branch in the schedule
scheduled = active_reset.lower(qubit)

print(f"{'kind':8} {'start':>6} {'length':>6}")
for event in scheduled.schedule:
    start = event.start_cycles
    length = event.duration_cycles
    print(f"{event.kind:8} {start:>6} {length:>6}")

# Prints:
#   kind      start length
#   drive         0    125
#   readout     125  10000
#   drive     10125    250
#   readout   10375  10000


# %% With a controller's feedback latency
controller = pulse.Controller(feedback_latency_cycles=200)
control_system = pulse.ControlSystem(controllers=[controller])
controlled = system.replace(control_system=control_system)

compiled = pulse.compile(active_reset, quantum_system=controlled)
delayed = compiled.lower(controlled.qudits[0])

print(f"{'kind':8} {'start':>6} {'length':>6}")
for event in delayed.schedule:
    start = event.start_cycles
    length = event.duration_cycles
    print(f"{event.kind:8} {start:>6} {length:>6}")

# Prints:
#   kind      start length
#   drive         0    125
#   readout     125  10000
#   drive     10325    250
#   readout   10575  10000


for name, program in (
    ("no control system", scheduled),
    ("200 ns feedback", delayed),
):
    ground = pulse.simulate(program).level_population(0)
    print(f"{name:18} ground level at the end: {ground:.4f}")

# Prints:
#   no control system  ground level at the end: 0.9932
#   200 ns feedback    ground level at the end: 0.9926
