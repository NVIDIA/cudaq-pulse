# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Sizing a Simulation Before It Runs (Neutral Atoms): the code of the tutorial, as one script.

https://nvidia.github.io/cudaq-pulse/tutorials/simulation_size.html?target=neutral-atoms

Generated from docs/tutorials/simulation_size.rst by tools/tutorial-scripts.py: edit
the page, not this file.
"""

# %% What is simulated
import math

import cudaq_pulse as pulse
from cudaq_pulse.quantum_systems import Drive, PhysicalQudit
from cudaq_pulse.quantum_systems.neutral_atom import (
    FluorescenceReadout,
    NeutralAtomModel,
)

model = NeutralAtomModel(c6_hz_um6=862.69e9)


def atom_row(n, spacing_um=3.0):
    """*n* atoms in a row, *spacing_um* apart."""
    return pulse.quantum_system(
        name="atom-row",
        qudits={
            k: PhysicalQudit(
                k,
                None,
                t1_us=150.0,
                t2_star_us=4.0,
                label=f"A{k + 1}",
                drive=Drive(
                    amplitude_scale_rad_per_ns=2 * math.pi * 2e6 * 1e-9
                ),
                readout=FluorescenceReadout(
                    error_1to0=0.02, error_0to1=0.01
                ),
                site=k,
            )
            for k in range(n)
        },
        sites=[(spacing_um * k, 0.0) for k in range(n)],
        model=model,
        clock_ghz=1.0,
    )


@pulse.kernel
def check(a, b):
    da, db = get_drive_line(a), get_drive_line(b)
    ra, rb = get_readout_line(a), get_readout_line(b)
    drive(da, square(250 * pulse.ns, 1.0))
    drive(db, square(250 * pulse.ns, 1.0))
    sync(da, db, ra, rb)
    readout(ra, square(10 * pulse.us, 0.1))
    readout(rb, square(10 * pulse.us, 0.1))


system = atom_row(2)
names = {q.index: q.label for q in system.physical_qudits.values()}
program = check.lower(*system.qudits)
dims = [model.levels_of(q) for q in program.qudits]
dimension = math.prod(dims)

print([names[q] for q in program.qudits], dims)
print(dimension, "dimensions,", 16 * dimension**2, "bytes")

# Prints:
#   ['A1', 'A2'] [2, 2]
#   4 dimensions, 256 bytes


# %% How many steps
def step_ns(system, qudits):
    """The default step: 0.05 ns, or 20 steps per period of the sum
    of the pair terms, as a whole fraction of a clock cycle."""
    sites = [
        system.sites[system.physical_qudits[q].site] for q in qudits
    ]
    pairs = sum(
        system.model.interaction_hz(math.dist(sites[i], sites[j]))
        for i in range(len(sites))
        for j in range(i + 1, len(sites))
    )
    step = 0.05 if pairs == 0 else min(0.05, 1e9 / (20 * pairs))
    cycle = 1 / system.clock_ghz
    return cycle / math.ceil(cycle / step - 1e-9)


step = step_ns(system, program.qudits)
steps = math.ceil(float(program.duration) / step)
print(
    f"{float(program.duration):g} ns at {step:.4f} ns a step: "
    f"{steps} steps"
)

# Prints:
#   10250 ns at 0.0417 ns a step: 246000 steps


# %% How many branches
@pulse.kernel
def reads(a, n: int):
    d = get_drive_line(a)
    r = get_readout_line(a)
    for _ in range(n):
        drive(d, square(125 * pulse.ns, 1.0))
        sync(d, r)
        readout(r, square(10 * pulse.us, 0.1))
        sync(d, r)


for n in (1, 2, 3):
    every = pulse.simulate(reads, system.qudits[0], n)
    print(n, "readouts:", len(every.branches), "branches")

# Prints:
#   1 readouts: 2 branches
#   2 readouts: 4 branches
#   3 readouts: 8 branches


# %% How long it takes
import time


@pulse.kernel
def drive_all(qudits):
    for qudit in qudits:
        drive(get_drive_line(qudit), square(250 * pulse.ns, 1.0))


for k in (1, 2, 3, 4, 5):
    row_of = atom_row(k)
    driven = drive_all.lower(row_of.qudits[0:k])
    steps = math.ceil(250 / step_ns(row_of, driven.qudits))
    started = time.perf_counter()
    pulse.simulate(driven)
    seconds = time.perf_counter() - started
    print(f"{k} atoms, D = {2**k}, {steps} steps: {seconds:.3f} s")


# %% On a GPU
try:
    pulse.simulate(program, backend="gpu")
except pulse.UnsupportedError as error:
    print(str(error).split(";")[0])

# Prints:
#   NeutralAtomModel simulates on the CPU only


# %% A state vector instead
print(f"{16 * 2**20 / 1e6:.2f} MB")  # 16.78 MB, for 20 atoms
