# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Sizing a Simulation Before It Runs (Transmons): the code of the tutorial, as one script.

https://nvidia.github.io/cudaq-pulse/tutorials/simulation_size.html?target=transmons

Generated from docs/tutorials/simulation_size.rst by tools/tutorial-scripts.py: edit
the page, not this file.
"""

# %% What is simulated
import math

import cudaq_pulse as pulse
from cudaq_pulse.quantum_systems import SimulationModel
from cudaq_pulse.quantum_systems.transmon import CZ_LAYERS

system = pulse.quantum_system("transmon_surface17")
names = {q.index: q.label for q in system.physical_qudits.values()}
ancilla = system.qudit("Z2")
data = [
    system.qudit(names[d])
    for layer in CZ_LAYERS
    for a, d in layer
    if a == ancilla.index
]
cz_ns = max(
    c.get_calibration(pulse.gates.CZ).duration_ns
    for c in system.couplings
)


@pulse.kernel
def check(ancilla, *data):
    a = get_drive_line(ancilla)
    r = get_readout_line(ancilla)
    lines = [get_drive_line(q) for q in data]
    half = a.get_calibration(pulse.gates.X90)

    drive(a, half)
    for line in lines:
        sync(a, line)
        wait(a, cz_ns * pulse.ns)
        wait(line, cz_ns * pulse.ns)
        sync(a, line)
    drive(a, half)
    for line in lines:
        drive(line, line.get_calibration(pulse.gates.X))
    sync(a, r)
    readout(r, r.get_calibration(pulse.gates.READOUT))


program = check.lower(ancilla, *data)
model = system.model
assert isinstance(model, SimulationModel)
dims = [model.levels_of(q) for q in program.qudits]
dimension = math.prod(dims)

print([names[q] for q in program.qudits], dims)
print(dimension, "dimensions,", 16 * dimension**2 / 1e6, "MB")

# Prints:
#   ['D4', 'D5', 'D7', 'D8', 'Z2'] [3, 3, 3, 3, 3]
#   243 dimensions, 0.944784 MB


print(f"{16 * (3**17) ** 2 / 1e15:,.0f} PB")  # 267 PB


# %% How many steps
steps = math.ceil(float(program.duration) / 0.05)
print(float(program.duration), "ns:", steps, "steps or more")

# Prints:
#   672.0 ns: 13440 steps or more


# %% How many branches
@pulse.kernel
def read_all(qudits):
    for qudit in qudits:
        drive_line = get_drive_line(qudit)
        line = get_readout_line(qudit)
        drive(drive_line, drive_line.get_calibration(pulse.gates.X90))
        sync(drive_line, line)
        readout(line, line.get_calibration(pulse.gates.READOUT))


for n in (1, 2, 3):
    every = pulse.simulate(read_all, system.qudits[0:n], levels=2)
    print(n, "readouts:", len(every.branches), "branches")

# Prints:
#   1 readouts: 2 branches
#   2 readouts: 4 branches
#   3 readouts: 8 branches


# %% How long it takes
import time


@pulse.kernel
def flip_all(qudits):
    for qudit in qudits:
        line = get_drive_line(qudit)
        drive(line, line.get_calibration(pulse.gates.X))


def time_flips(k, levels):
    flips = flip_all.lower(system.qudits[0:k])
    started = time.perf_counter()
    pulse.simulate(flips, levels=levels)
    seconds = time.perf_counter() - started
    print(
        f"{k} qudits of {levels} levels, "
        f"D = {levels**k}: {seconds:.3f} s"
    )


for levels, count in ((2, 4), (3, 3)):
    for k in range(1, count + 1):
        time_flips(k, levels)


time_flips(4, 3)


# %% On a GPU
gpu_bytes = 80e9
for levels in (2, 3):
    most = max(
        k for k in range(1, 30) if 16 * (levels**k) ** 2 <= gpu_bytes
    )
    print(
        f"{levels} levels: up to {most} qudits in 80 GB, "
        "the state alone"
    )

# Prints:
#   2 levels: up to 16 qudits in 80 GB, the state alone
#   3 levels: up to 10 qudits in 80 GB, the state alone


# %% A state vector instead
chip_vector = 16 * 3**17
print(f"{chip_vector / 1e9:.2f} GB")  # 2.07 GB, for the 17-qudit chip
