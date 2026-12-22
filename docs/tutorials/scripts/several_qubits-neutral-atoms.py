# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Several Qubits: Registers, Sync and Scheduling (Neutral Atoms): the code of the tutorial, as one script.

https://nvidia.github.io/cudaq-pulse/tutorials/several_qubits.html?target=neutral-atoms

Generated from docs/tutorials/several_qubits.rst by tools/tutorial-scripts.py: edit
the page, not this file.
"""

# %% A register of qubits
import math

import cudaq_pulse as pulse
from cudaq_pulse.quantum_systems import Drive, PhysicalQudit
from cudaq_pulse.quantum_systems.neutral_atom import (
    FluorescenceReadout,
    NeutralAtomModel,
)

system = pulse.quantum_system(
    name="three-atoms",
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
        for k in range(3)
    },
    sites=[(0.0, 0.0), (20.0, 0.0), (40.0, 0.0)],
    model=NeutralAtomModel(c6_hz_um6=862.69e9),
    clock_ghz=1.0,
)
data = system.qudits[0:3]


@pulse.kernel
def flip_all(qudits):
    for qudit in qudits:
        drive(get_drive_line(qudit), square(250 * pulse.ns, 1.0))


scheduled = flip_all.lower(data)

print(f"{'kind':6} {'qudit':>5} {'start':>6}")
for event in scheduled.schedule:
    start = event.start_cycles
    print(f"{event.kind:6} {event.qudit:>5} {start:>6}")

# Prints:
#   kind   qudit  start
#   drive      0      0
#   drive      1      0
#   drive      2      0


result = pulse.simulate(flip_all, data)
for qudit in data:
    label = system.physical_qudits[qudit.index].label
    rydberg = result.level_populations(qudit)[1]
    print(f"{label} Rydberg: {rydberg:.3f}")

# Prints:
#   A1 Rydberg: 0.984
#   A2 Rydberg: 0.984
#   A3 Rydberg: 0.984


# %% Line pulses up with sync
@pulse.kernel
def uneven(first, second):
    first_drive = get_drive_line(first)
    second_drive = get_drive_line(second)
    first_readout = get_readout_line(first)
    second_readout = get_readout_line(second)
    flip = square(250 * pulse.ns, 1.0)
    image = square(10 * pulse.us, 0.1)

    for _ in range(3):
        drive(first_drive, flip)
    drive(second_drive, flip)

    # Both images start after the last pulse.
    sync(first_drive, second_drive, first_readout, second_readout)
    readout(first_readout, image)
    readout(second_readout, image)


# %% Two scheduling policies
for policy in ("alap", "asap"):
    compiled = pulse.compile(uneven, schedule=policy)
    program = compiled.lower(data[0], data[1])
    starts = []
    for event in program.schedule:
        if event.qudit == 1 and event.kind == "drive":
            starts.append(event.start_cycles)
    print(f"{policy}: second atom's pulse at cycle {starts}")

# Prints:
#   alap: second atom's pulse at cycle [500]
#   asap: second atom's pulse at cycle [0]


# %% Two coupled qubits
# Two atoms at sites, driven by one global laser
import math

import cudaq_pulse as pulse
import numpy as np
from cudaq_pulse.controller import DriveLine
from cudaq_pulse.quantum_systems import Drive, PhysicalQudit
from cudaq_pulse.quantum_systems.neutral_atom import NeutralAtomModel

C6_HZ_UM6 = 862.69e9
RABI_HZ = 1.0e6  # at amplitude 1
SCALE = 2 * math.pi * RABI_HZ * 1e-9  # rad/ns
model = NeutralAtomModel(c6_hz_um6=C6_HZ_UM6)


def pair(distance_um: float):
    """Two atoms *distance_um* apart, with one drive line that reaches
    both."""
    return pulse.quantum_system(
        name="atom-pair",
        qudits={
            k: PhysicalQudit(
                k,
                None,
                t1_us=0.0,
                t2_star_us=0.0,
                drive=Drive(amplitude_scale_rad_per_ns=SCALE),
                site=k,
            )
            for k in range(2)
        },
        sites=[(0.0, 0.0), (distance_um, 0.0)],
        model=model,
        control_system=pulse.ControlSystem(
            controllers=[
                pulse.Controller(
                    clock_ghz=1.0,
                    drive_lines=[DriveLine(range(2), broadcast=True)],
                )
            ]
        ),
    )


@pulse.kernel
def global_laser(atoms, duration_ns: float):
    drive(get_drive_line(*atoms), square(duration_ns * pulse.ns, 1.0))


print(
    f"blockade radius at {RABI_HZ / 1e6:g} MHz: "
    f"{model.blockade_radius_um(RABI_HZ):.2f} um"
)

# Prints:
#   blockade radius at 1 MHz: 9.76 um


# The same Hamiltonian in numpy, from the positions alone
def reference(distance_um: float, duration_ns: float) -> np.ndarray:
    """The populations of |00>, |01>, |10>, |11> (atom 0 the last
    digit)."""
    w, v = SCALE, 2 * math.pi * C6_HZ_UM6 / distance_um**6 * 1e-9
    h = np.diag([0.0, 0.0, 0.0, v]).astype(complex)
    for index in range(4):
        for k in range(2):
            h[index ^ (1 << k), index] += w / 2
    energies, vectors = np.linalg.eigh(h)
    psi = vectors @ (
        np.exp(-1j * energies * duration_ns) * vectors.conj()[0]
    )
    return np.abs(psi) ** 2


# A collective pi pulse: blockaded at 5 um, free at 20 um
collective_pi_ns = round(math.pi / (math.sqrt(2) * SCALE))
for distance in (5.0, 20.0):
    system = pair(distance)
    result = pulse.simulate(
        global_laser, system.qudits[0:2], float(collective_pi_ns)
    )
    simulated = np.real(np.diag(result.density_matrix))
    assert np.allclose(
        simulated, reference(distance, collective_pi_ns), atol=1e-9
    )
    one, both = simulated[1] + simulated[2], simulated[3]
    v_mhz = model.interaction_hz(distance) / 1e6
    print(
        f"{distance:4.1f} um (V = {v_mhz:9.4f} MHz): "
        f"one excited {one:.3f}, both {both:.4f}"
    )

# Prints:
#    5.0 um (V =   55.2122 MHz): one excited 1.000, both 0.0002
#   20.0 um (V =    0.0135 MHz): one excited 0.315, both 0.6463


# %% A Ramsey sequence sees it
# The blockaded pair oscillates sqrt(2) faster than one atom
system = pair(5.0)
durations = np.arange(20.0, 1201.0, 20.0)
# An array of durations sweeps duration_ns: one call, 60 simulations.
rho = pulse.simulate(
    global_laser, system.qudits[0:2], durations
).density_matrix
one = rho[:, 1, 1].real + rho[:, 2, 2].real
rates = np.linspace(1.2, 1.6, 4001) * SCALE
misfit = [
    np.sum((np.sin(r * durations / 2) ** 2 - one) ** 2) for r in rates
]
ratio = rates[int(np.argmin(misfit))] / SCALE
assert abs(ratio - math.sqrt(2)) < 1e-3, ratio
print(
    f"collective rate / one atom's rate: {ratio:.4f} "
    f"(sqrt(2) = {math.sqrt(2):.4f})"
)

# Prints:
#   collective rate / one atom's rate: 1.4141 (sqrt(2) = 1.4142)
