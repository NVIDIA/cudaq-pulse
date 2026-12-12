# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Several Qubits: Registers, Sync and Scheduling (Cat Qubits): the code of the tutorial, as one script.

https://nvidia.github.io/cudaq-pulse/tutorials/several_qubits.html?target=cat-qubits

Generated from docs/tutorials/several_qubits.rst by tools/tutorial-scripts.py: edit
the page, not this file.
"""

# %% A register of qubits
import math

import cudaq_pulse as pulse
from cudaq_pulse.quantum_systems.cat import CatModel

chain = pulse.quantum_system("cat_chain:3")
model = chain.model
assert isinstance(model, CatModel)
levels = {q: 8 if q in model.cats else model.levels_of(q) for q in chain.physical_qudits}
model = CatModel(cats=model.cats, photons=model.photons, levels=levels, buffer="eliminated")
system = chain.replace(model=model)
storages = system.qudits[0:6:2]
print([system.physical_qudits[q.index].label for q in storages])

# Prints:
#   ['C0', 'C1', 'C2']


scale = system.drive_amplitude_scale(storages[0].index)
amplitude = 2 * 1.0 / (scale * 20)


@pulse.kernel
def displace_all(storages, amplitude: float):
    for qudit in storages:
        drive_line = get_drive_line(qudit)
        drive(drive_line, square(20 * pulse.ns, amplitude))


scheduled = displace_all.lower(storages, amplitude)

print(f"{'kind':6} {'qudit':>5} {'start':>6}")
for event in scheduled.schedule:
    start = event.start_cycles
    print(f"{event.kind:6} {event.qudit:>5} {start:>6}")

# Prints:
#   kind   qudit  start
#   drive      0      0
#   drive      2      0
#   drive      4      0


result = pulse.simulate(displace_all, storages, amplitude)
print("levels simulated:", result.dims)
for qudit in storages:
    label = system.physical_qudits[qudit.index].label
    levels = result.level_populations(qudit)
    photons = sum(n * population for n, population in enumerate(levels))
    print(f"{label} mean photon number: {photons:.3f}")

# Prints:
#   levels simulated: (8, 8, 8)
#   C0 mean photon number: 1.000
#   C1 mean photon number: 1.000
#   C2 mean photon number: 1.000


# %% Line pulses up with sync
@pulse.kernel
def uneven(first, second, amplitude: float):
    first_drive = get_drive_line(first)
    second_drive = get_drive_line(second)
    first_readout = get_readout_line(first)
    second_readout = get_readout_line(second)
    push = square(20 * pulse.ns, amplitude)
    count = square(200 * pulse.ns, 0.05)

    for _ in range(3):
        drive(first_drive, push)
    drive(second_drive, push)

    # Both readouts start after the last pulse.
    sync(first_drive, second_drive, first_readout, second_readout)
    readout(first_readout, count)
    readout(second_readout, count)


# %% Two scheduling policies
for policy in ("alap", "asap"):
    compiled = pulse.compile(uneven, schedule=policy)
    program = compiled.lower(storages[0], storages[1], amplitude)
    starts = []
    for event in program.schedule:
        if event.qudit == storages[1].index and event.kind == "drive":
            starts.append(event.start_cycles)
    print(f"{policy}: second mode's pulse at cycle {starts}")

# Prints:
#   alap: second mode's pulse at cycle [40]
#   asap: second mode's pulse at cycle [0]


# %% Two coupled qubits
ancilla = system.qudit("A01")
for entry in system.residual_zz:
    a, b = (system.physical_qudits[q].label for q in entry.qudits)
    print(f"{a} shifts {b}: {entry.rate_hz / 1e6:g} MHz per photon")
chi = system.residual_zz[0].rate_hz

# Prints:
#   C0 shifts A01: 1 MHz per photon
#   C1 shifts A01: 1 MHz per photon
#   C1 shifts A12: 1 MHz per photon
#   C2 shifts A12: 1 MHz per photon


# %% A Ramsey sequence sees it
import cmath

import numpy as np


@pulse.kernel
def idle(mode, aux, wait_ns: float):
    wait(get_drive_line(mode), wait_ns * pulse.ns)
    wait(get_drive_line(aux), wait_ns * pulse.ns)


mode, wait_ns = storages[0], 200.0
size = model.levels_of(mode.index)
phases = []
for k in (0, 1):
    # The register is (C0, A01); the state's index counts C0 fastest.
    psi = np.zeros(2 * size, dtype=complex)
    psi[k * size] = psi[k * size + 1] = 1.0 / math.sqrt(2.0)
    rho = pulse.simulate(
        idle, mode, ancilla, wait_ns, initial_state=psi
    ).density_matrix
    phases.append(cmath.phase(rho[k * size, k * size + 1]))
chi_ramsey = (phases[1] - phases[0]) / (2 * math.pi * wait_ns * 1e-9)
print(f"chi, residual_zz:      {chi / 1e6:.4f} MHz")
print(f"chi, simulated Ramsey: {chi_ramsey / 1e6:.4f} MHz")
assert abs(chi_ramsey / chi - 1) < 1e-3

# Prints:
#   chi, residual_zz:      1.0000 MHz
#   chi, simulated Ramsey: 1.0000 MHz
