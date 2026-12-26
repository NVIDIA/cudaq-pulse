# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Record Python load schedules for compile targets with calibrated line delays."""

from pathlib import Path

import cudaq_pulse as pulse
from cudaq_pulse._target import canonical_bytes, export
from cudaq_pulse.controller import DriveLine

HERE = Path(__file__).resolve().parent


def fixture():
    system = pulse.quantum_system("transmon_lattice:2")
    delayed = DriveLine(0, delay_ns=4.0)
    single = pulse.Controller(clock_ghz=1.0, drive_lines=[delayed, DriveLine(1)])
    mixed = pulse.ControlSystem(
        controllers=[
            pulse.Controller(clock_ghz=1.0, drive_lines=[delayed]),
            pulse.Controller(clock_ghz=0.5, drive_lines=[DriveLine(1)]),
        ],
        reference_clock_ghz=0.5,
    )
    source = (HERE / "fixtures/load_width.mlir").read_text(encoding="utf-8")
    result = {}
    for name, control in (("single", single), ("mixed", mixed)):
        schedules = {}
        for policy in ("asap", "rcp"):
            scheduled = pulse.load(
                source,
                entry="shot",
                qudits=system.qudits,
                control_system=control,
                schedule=policy,
                values={"width": 16},
            )
            schedules[policy] = [
                [event.kind, event.qudit, event.start_cycles, event.duration_cycles]
                for event in scheduled.schedule
            ]
        result[name] = {"target": export(system, control), "schedules": schedules}
    return result


if __name__ == "__main__":
    (HERE / "line_delays.json").write_bytes(canonical_bytes(fixture()) + b"\n")
