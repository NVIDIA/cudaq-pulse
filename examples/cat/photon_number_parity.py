#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The photon-number parity of a storage mode, read through an ancilla.

Demonstrates:
  - A storage mode and a two-level ancilla joined by a residual_zz entry
  - The parity measurement: a quarter turn, a wait, a quarter turn, a readout
  - The parity of an even cat, an odd cat and a coherent state
  - X as a phase change of the storage tone by pi

A cat qubit's ``X`` is the photon-number parity of its storage mode: the
even cat has only even photon numbers, the odd cat only odd ones. An
ancilla whose frequency moves by chi per photon (a ``residual_zz`` entry of
``rate_hz`` chi) reads it: a quarter turn, a wait of ``1 / (2 chi)``, a
quarter turn and a readout give 1 for an even photon number and 0 for an odd
one.

The last part shows the cat qubit's other single-qubit operation that runs
today: a phase change of the storage tone by pi takes ``|beta>`` to
``|-beta>`` for every later pulse.

There is no stabilization here (the buffer and the nonlinear element are not
built yet): the cats are given as initial states. The numbers are
illustrative (those of the physics tests' references), not those of a device.
"""

# [start system]
# A storage mode (20 levels) and a two-level ancilla, with a residual ZZ
import math

import cudaq_pulse as pulse
import numpy as np
from cudaq_pulse.quantum_systems import (
    MicrowaveDrive,
    OscillatorModel,
    PhysicalQudit,
    ResidualZZ,
)

MODE_LEVELS, CHI = 20, 1.0e6
system = pulse.quantum_system(
    name="mode-and-ancilla",
    qudits={
        0: PhysicalQudit(
            0,
            4.0e9,
            0.0,
            0.0,
            label="storage",
            drive=MicrowaveDrive(amplitude_scale_rad_per_ns=1.0),
        ),
        1: PhysicalQudit(
            1,
            5.0e9,
            0.0,
            0.0,
            anharmonicity_hz=-200.0e6,
            label="ancilla",
            drive=MicrowaveDrive(amplitude_scale_rad_per_ns=1.0),
        ),
    },
    residual_zz=[ResidualZZ((0, 1), CHI)],
    model=OscillatorModel(levels={0: MODE_LEVELS, 1: 2}),
)
storage, ancilla = system.qudit("storage"), system.qudit("ancilla")
# [end system]


# [start parity]
# The parity measurement: a quarter turn, a wait, a quarter turn, a readout.
# The two pulses and the wait together last about 1 / (2 chi) = 500 ns.
QUARTER_NS, WAIT_NS = 20.0, 480.0


@pulse.kernel
def parity(mode, aux):
    s = get_drive_line(mode)
    d = get_drive_line(aux)
    r = get_readout_line(aux)
    quarter = square(QUARTER_NS * pulse.ns, (math.pi / 2) / QUARTER_NS)
    drive(d, quarter)
    wait(d, WAIT_NS * pulse.ns)
    drive(d, quarter)
    sync(d, r, s)
    return readout(r, square(200 * pulse.ns, 0.05))


# [end parity]


# [start three states]
# Three states of the storage: the even cat, the odd cat and a coherent
# state


def coherent_state(beta: float, levels: int) -> np.ndarray:
    amplitudes = np.zeros(levels, dtype=complex)
    amplitudes[0] = 1.0
    for n in range(1, levels):
        amplitudes[n] = amplitudes[n - 1] * beta / math.sqrt(n)
    return amplitudes / np.linalg.norm(amplitudes)


BETA = 1.5
plus, minus = (
    coherent_state(BETA, MODE_LEVELS),
    coherent_state(-BETA, MODE_LEVELS),
)
states = {
    "even cat": (plus + minus) / np.linalg.norm(plus + minus),
    "odd cat": (plus - minus) / np.linalg.norm(plus - minus),
    "coherent": plus,
}
ancilla_ground = np.array([1.0, 0.0], dtype=complex)
read_one = {}
for name, state in states.items():
    # Digit 0 of the state index is the storage, digit 1 the ancilla.
    result = pulse.simulate(
        parity,
        storage,
        ancilla,
        initial_state=np.kron(ancilla_ground, state),
        dt_ns=0.25,
    )
    read_one[name] = sum(
        b.probability for b in result.branches if b.levels[0] == 1
    )
    print(f"{name:9s}: P(ancilla reads 1) = {read_one[name]:.4f}")

# The pulses take time while the shift acts, so the even cat reads 1 a
# little less than always; the coherent state reads (1 + e^{-2 beta^2}) / 2
# ideally.
assert read_one["even cat"] > 0.99
assert read_one["odd cat"] < 0.01
assert abs(read_one["coherent"] - (1 + math.exp(-2 * BETA**2)) / 2) < 0.01
# [end three states]


# [start phase change]
# A phase change of the storage tone by pi: the same pulse that displaced
# the vacuum by beta now displaces by -beta, and takes the mode back to the
# vacuum.
DISPLACE_NS, RATE = 20.0, 2 * BETA / 20.0


@pulse.kernel
def there_and_back(mode, turn: float):
    s = get_drive_line(mode)
    push = square(DISPLACE_NS * pulse.ns, RATE)
    drive(s, push)
    shift_phase(s.tone, turn)
    drive(s, push)


number = np.diag(np.arange(40, dtype=float))
turns = np.array([0.0, math.pi])  # an array sweeps turn: one call
pushed = pulse.simulate(there_and_back, storage, turns, levels={0: 40})
for turn, rho in zip(turns, pushed.density_matrix, strict=True):
    photons = abs(np.real(np.trace(rho @ number)))
    print(
        f"tone turned by {turn:.4f} rad: mean photon number {photons:.6f}"
    )
    expected = (2 * BETA) ** 2 if turn == 0.0 else 0.0
    assert abs(photons - expected) < 1e-6
# [end phase change]
