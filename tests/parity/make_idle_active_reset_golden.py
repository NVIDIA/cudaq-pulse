# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Record the schedule and branch probabilities of a single idle active reset."""

import json
import math
from pathlib import Path

import cudaq_pulse as pulse
from cudaq_pulse.quantum_systems import MicrowaveDrive, OscillatorModel, PhysicalQudit

SCALE = math.pi / 4.0


@pulse.kernel
def host(a, b):
    da, db, ra = get_drive_line(a), get_drive_line(b), get_readout_line(a)
    drive(da, square(40, 0.1))
    drive(db, square(40, 0.1))
    sync(da, db, ra)
    drive(db, square(2000, 0.01))
    sync(da, db, ra)
    drive(da, square(40, 0.05))
    sync(da, ra)
    return readout(ra, square(200, 0.05))


@pulse.kernel
def reset(a, _window):
    d, r = get_drive_line(a), get_readout_line(a)
    sync(d, r)
    outcome = readout(r, square(200, 0.05))
    sync(d, r)
    if outcome:
        drive(d, square(40, 0.2))


def main():
    system = pulse.quantum_system(
        name="idle reset reference",
        qudits={
            index: PhysicalQudit(
                index,
                5e9 + index * 1e8,
                0.0,
                0.0,
                drive=MicrowaveDrive(amplitude_scale_rad_per_ns=SCALE),
            )
            for index in range(2)
        },
        clock_ghz=2.0,
        model=OscillatorModel(levels={0: 2, 1: 2}),
    )
    compiled = pulse.compile(host, quantum_system=system, schedule="asap")
    rule = pulse.IdleReplacement(reset, threshold=100, align="start", qudits=[system.qudits[0]])
    program = compiled.replace_idle(rule).lower(*system.qudits)
    result = pulse.simulate(program, dt_ns=0.25)
    output = {
        "pulses": sorted(
            (e.kind, e.qudit, e.start, e.end)
            for e in program.schedule
            if e.kind in ("drive", "readout")
        ),
        "branches": sorted((list(b.levels), b.probability) for b in result.branches),
    }
    Path(__file__).with_name("idle_active_reset.json").write_text(
        json.dumps(output, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
