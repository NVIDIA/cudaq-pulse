#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The Rydberg blockade of two atoms under one global laser.

Demonstrates:
  - Atoms at sites, simulated by NeutralAtomModel with a van der Waals C6
  - One drive line that reaches every atom: the global laser
  - The blockade: two close atoms share one Rydberg excitation
  - Their collective Rabi oscillation, sqrt(2) faster than one atom's
  - The populations checked against the same Hamiltonian propagated in
    numpy, and the collective rate against sqrt(2)

Two atoms in their Rydberg level 1, r um apart, are raised by h C6 / r^6.
Closer than the blockade radius, where that is above the Rabi rate, the
laser cannot excite both: from |00> it drives the pair to
(|01> + |10>) / sqrt(2), at sqrt(2) times one atom's Rabi rate. Far apart,
each atom flips on its own.

C6 is that of 87Rb in its 70S level; the Rabi rate and the distances are
illustrative, not those of a device.
"""

# [start system]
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
# [end system]


# [start blockade]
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
# [end blockade]


# [start rate]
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
# [end rate]
