# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Write Python's conditional states for two readouts followed by a coherent turn."""

import json
import math
from pathlib import Path

import cudaq_pulse as pulse
from cudaq_pulse.ops import expectation  # noqa: F401 - resolved by the kernel tracer

from .make_simulation_ensemble_goldens import SYSTEM, pauli_z

GOLDEN = Path(__file__).with_name("simulation_postselect.json")


def _snapshot(result):
    return {
        "acceptance": result.acceptance,
        "density": [[float(value.real), float(value.imag)] for value in result.density_matrix.flat],
        "branches": [
            [list(branch.levels), branch.probability, list(branch.values)]
            for branch in result.branches
        ],
    }


def oracle():
    @pulse.kernel
    def measure_twice_and_turn(qudit):
        d = get_drive_line(qudit)
        r = get_readout_line(qudit)
        for angle in (math.pi / 3, math.pi / 2):
            drive(d, square(40, angle / 20))
            sync(d, r)
            readout(r, square(32, 0.05))
            sync(d, r)
        z = expectation(qudit, pauli_z)
        drive(d, square(40, math.pi / 2 / 20))
        return z

    result = pulse.simulate(
        measure_twice_and_turn, SYSTEM.qudits[0], levels=2, backend="cpu", dt_ns=0.05
    )
    first = result.postselect(lambda branch: branch.levels[0] == 1)
    both = first.postselect(lambda branch: branch.levels[1] == 0)
    return {"first": _snapshot(first), "both": _snapshot(both)}


if __name__ == "__main__":
    GOLDEN.write_text(json.dumps(oracle(), sort_keys=True, separators=(",", ":")) + "\n")
