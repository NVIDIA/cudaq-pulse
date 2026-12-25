# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Sizing a Simulation Before It Runs (Cat Qubits): the code of the tutorial, as one script.

https://nvidia.github.io/cudaq-pulse/tutorials/simulation_size.html?target=cat-qubits

Generated from docs/tutorials/simulation_size.rst by tools/tutorial-scripts.py: edit
the page, not this file.
"""

# %% What is simulated
import math

import cudaq_pulse as pulse
from cudaq_pulse.quantum_systems.cat import CatModel

system = pulse.quantum_system("cat_chain:2")
model = system.model
assert isinstance(model, CatModel)
names = {q.index: q.label for q in system.physical_qudits.values()}
quarter_ns, wait_ns = 20.0, 480.0
# A quarter turn of the ancilla: amplitude times scale times time.
scale = system.drive_amplitude_scale(system.qudit("A01").index)
quarter_rate = (math.pi / 2) / quarter_ns / scale


def with_storage_levels(levels, buffer="modeled"):
    """cat_chain:2 with the storage C0 cut off at *levels*."""
    model = system.model
    assert isinstance(model, CatModel)
    kept = {q: model.levels_of(q) for q in system.physical_qudits}
    return system.replace(
        model=CatModel(
            cats=model.cats,
            photons=model.photons,
            levels={**kept, 0: levels},
            buffer=buffer,
        )
    )


@pulse.kernel
def check(mode, aux):
    s = get_drive_line(mode)
    d = get_drive_line(aux)
    r = get_readout_line(aux)
    quarter = square(quarter_ns * pulse.ns, quarter_rate)

    drive(s, square(40 * pulse.ns, 0.05))
    drive(d, quarter)
    sync(s, d)
    wait(d, wait_ns * pulse.ns)
    drive(d, quarter)
    sync(s, d, r)
    readout(r, square(200 * pulse.ns, 0.05))


program = check.lower(system.qudit("C0"), system.qudit("A01"))
dims = [model.levels_of(q) for q in program.qudits]
dimension = math.prod(dims)

print([names[q] for q in program.qudits], dims)
print(dimension, "dimensions,", 16 * dimension**2 / 1e6, "MB")

# Prints:
#   ['C0', 'A01'] [20, 2]
#   40 dimensions, 0.0256 MB


control, photons = system.couplings[0].control, model.photons
assert control is not None and isinstance(photons, float)  # one cat, one size
g2_hz = control(1.0)  # the pump at amplitude 1
# eps / 2 pi at amplitude 1
drive_hz = system.drive_amplitude_scale(system.qudit("B0").index) / 2 / (2 * math.pi) * 1e9
buffer_amplitude = -photons * g2_hz / drive_hz


@pulse.kernel
def hold(mode, buffer, pump: float, buffer_drive: float, duration):
    mode_line, buffer_line = get_drive_line(mode), get_drive_line(buffer)
    pump_line = get_coupling_line(mode, buffer)
    sync(mode_line, buffer_line, pump_line)
    drive(pump_line, square(duration, pump), tone=pump_line.tone)
    drive(buffer_line, square(duration, buffer_drive))


c0, b0 = system.qudit("C0"), system.qudit("B0")
held = hold.lower(c0, b0, 1.0, buffer_amplitude, 200 * pulse.ns)
held_dims = [model.levels_of(q) for q in held.qudits]
print("buffer modeled:", [names[q] for q in held.qudits], held_dims)

# Prints:
#   buffer modeled: ['C0', 'B0'] [20, 4]


reduced = with_storage_levels(20, buffer="eliminated")
r0, r1 = reduced.qudit("C0"), reduced.qudit("B0")
eliminated = pulse.simulate(
    hold, r0, r1, 1.0, buffer_amplitude, 200 * pulse.ns
)
print("buffer eliminated:", list(eliminated.dims))

# Prints:
#   buffer eliminated: [20]


# %% How many steps
steps = math.ceil(float(program.duration) / 0.05)
print(float(program.duration), "ns:", steps, "steps or more")

# Prints:
#   740.0 ns: 14800 steps or more


# %% How many branches
@pulse.kernel
def reads(aux, n: int):
    r = get_readout_line(aux)
    d = get_drive_line(aux)
    for _ in range(n):
        drive(d, square(quarter_ns * pulse.ns, quarter_rate))
        sync(d, r)
        readout(r, square(200 * pulse.ns, 0.05))
        sync(d, r)


for n in (1, 2, 3):
    every = pulse.simulate(reads, system.qudit("A01"), n)
    print(n, "readouts:", len(every.branches), "branches")

# Prints:
#   1 readouts: 2 branches
#   2 readouts: 4 branches
#   3 readouts: 8 branches


# %% How long it takes
import time


@pulse.kernel
def displace(mode):
    line = get_drive_line(mode)
    drive(line, square(40 * pulse.ns, 0.4))
    wait(line, 250 * pulse.ns)


def time_storage(levels):
    mode = with_storage_levels(levels).qudit("C0")
    started = time.perf_counter()
    pulse.simulate(displace, mode)
    seconds = time.perf_counter() - started
    print(f"{levels} levels: {seconds:.3f} s")


for levels in (10, 20, 40):
    time_storage(levels)


time_storage(80)


# %% On a GPU
gpu_bytes = 80e9
most = max(
    n for n in range(2, 100_000) if 16 * (2 * n) ** 2 <= gpu_bytes
)
print(
    f"a storage mode of up to {most:,} levels with its ancilla in 80 GB"
)

# Prints:
#   a storage mode of up to 35,355 levels with its ancilla in 80 GB


# %% A state vector instead
print(
    16 * dimension, "bytes"
)  # 640 bytes, for the mode and its ancilla
