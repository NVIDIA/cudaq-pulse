# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Record Python exposure and the exact scheduled module each report reads."""

from dataclasses import asdict
from pathlib import Path

import cudaq_pulse as pulse
from cudaq_pulse._target import canonical_bytes

from tests.test_coupling_lines_kernel import A, D, detune
from tests.test_exposure import (
    Q,
    beside_a_loop,
    held,
    loop_in_an_arm_in_a_loop,
    measured_branch,
    middle_tone,
    nested_loops,
    only_read,
    ramsey,
    rounds,
    tone_in_an_inner_loop,
    two_loops_at_once,
)

HERE = Path(__file__).resolve().parent


def fixture():
    programs = {
        kernel.__name__: pulse.compile(kernel).lower(Q[0], Q[1], *args)
        for kernel, args in (
            (rounds, (1_000_000,)),
            (beside_a_loop, ()),
            (two_loops_at_once, ()),
            (tone_in_an_inner_loop, ()),
            (ramsey, ()),
            (nested_loops, ()),
            (middle_tone, ()),
            (only_read, ()),
            (measured_branch, ()),
            (loop_in_an_arm_in_a_loop, ()),
            (held, ()),
        )
    }
    programs["coupling"] = detune.lower(A, D, 0.31)
    result = {}
    for name, program in programs.items():
        exposure = program.exposure
        qudits = program.quantum_system.physical_qudits
        result[name] = {
            "module": program.mlir("pulse"),
            "clock_ghz": program.quantum_system.clock_ghz,
            "coherence": {
                str(row.qudit): [qudits[row.qudit].t1_us, qudits[row.qudit].t2_star_us]
                for row in exposure
            },
            "rows": [asdict(row) for row in exposure],
            "table": str(exposure),
        }
    return result


if __name__ == "__main__":
    (HERE / "exposure.json").write_bytes(canonical_bytes(fixture()) + b"\n")
