# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Write scheduled measurement and expectation references using Python simulation."""

import json
import math
from pathlib import Path

import cudaq_pulse as pulse
import numpy as np
from cudaq_pulse import _target
from cudaq_pulse.ops import expectation  # noqa: F401 - resolved by the kernel tracer
from cudaq_pulse.quantum_systems import MicrowaveDrive, PhysicalQudit

GOLDEN = Path(__file__).with_name("simulation_ensemble.json")
SYSTEM = pulse.quantum_system(
    name="simulation-ensemble",
    clock_ghz=2.0,
    qudits={
        0: PhysicalQudit(
            0,
            4.0e9,
            0.0,
            0.0,
            anharmonicity_hz=-2.0e8,
            drive=MicrowaveDrive(amplitude_scale_rad_per_ns=1.0),
        )
    },
)


def pauli_z(a):
    return np.eye(len(a)) - 2 * a.conj().T @ a


def oracle(angle):
    """Run a resonant turn on a qubit with one expectation on each side of a readout."""

    @pulse.kernel
    def turn_and_read(q):
        d = get_drive_line(q)
        r = get_readout_line(q)
        drive(d, square(40, angle / 20.0))
        before = expectation(q, pauli_z)
        sync(d, r)
        outcome = readout(r, square(32, 0.05))
        after = expectation(q, pauli_z)
        return outcome, before, after

    result = pulse.simulate(turn_and_read, SYSTEM.qudits[0], levels=2, dt_ns=0.05)
    return {
        "angle": angle,
        "measurements": [
            [m.readout, list(m.iteration), m.qudit, m.start_ns, m.end_ns]
            for m in result.measurements
        ],
        "branches": [
            [list(branch.levels), branch.probability, list(branch.values)]
            for branch in result.branches
        ],
        "density": [[float(z.real), float(z.imag)] for z in result.density_matrix.flat],
    }


if __name__ == "__main__":
    fixture = {
        "target": _target.export(SYSTEM),
        "cases": [oracle(angle) for angle in (math.pi / 3, math.pi / 2, 2.0)],
    }
    GOLDEN.write_text(json.dumps(fixture, sort_keys=True, separators=(",", ":")) + "\n")
