# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Generate schedule and population references for the Rust transition-carriers example."""

import json
import math
from pathlib import Path

import cudaq_pulse as pulse
import numpy as np
from cudaq_pulse._target import export
from cudaq_pulse.quantum_systems import Drive, PhysicalQudit, TransmonModel

GOLDEN = Path(__file__).with_name("transition_carriers.json")
PI_NS = 100
DT_NS = 0.1


@pulse.kernel
def to_rydberg(atom):
    line = get_drive_line(atom)
    drive(line, square(PI_NS, 1.0))
    drive(line, square(PI_NS, 1.0), tone=line.tones[(1, 2)])


@pulse.kernel
def rydberg_tone(atom, duration: int):
    line = get_drive_line(atom)
    drive(line, square(duration, 1.0), tone=line.tones[(1, 2)])


def fixture():
    system = pulse.quantum_system(
        name="one-atom",
        clock_ghz=1.0,
        qudits={
            0: PhysicalQudit(
                0,
                None,
                t1_us={},
                t2_star_us={},
                label="atom",
                drive=Drive(amplitude_scale_rad_per_ns=math.pi / PI_NS),
            )
        },
        model=TransmonModel(levels={0: 3}),
    )
    cases = []
    for kernel, args, start, ideal in (
        (to_rydberg, (), 0, [0.0, 0.0, 1.0]),
        (rydberg_tone, (PI_NS,), 0, [1.0, 0.0, 0.0]),
        (rydberg_tone, (PI_NS // 2,), 1, [0.0, 0.5, 0.5]),
    ):
        program = pulse.compile(kernel, quantum_system=system).lower(system.qudit("atom"), *args)
        initial = np.zeros(3, dtype=complex)
        initial[start] = 1
        result = pulse.simulate(program, initial_state=initial, dt_ns=DT_NS, backend="cpu")
        populations = list(result.level_populations())
        np.testing.assert_allclose(populations, ideal, atol=1e-6, rtol=0)
        windows = [
            [event.qudit, event.start_cycles, event.duration_cycles]
            for event in program.schedule
            if event.kind == "drive"
        ]
        cases.append({"windows": windows, "populations": populations})
    return {"target": export(system), "cases": cases}


if __name__ == "__main__":
    GOLDEN.write_text(
        json.dumps(fixture(), sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
    )
