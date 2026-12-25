# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Python controller-oracle inputs for the Rust `/2` metadata checks."""

from __future__ import annotations

import json
from pathlib import Path

import cudaq_pulse as pulse
import pytest
from cudaq_pulse._target import canonical_bytes
from cudaq_pulse._target import export as export_target
from cudaq_pulse.classical import Link
from cudaq_pulse.controller import ReadoutLine
from cudaq_pulse.quantum_systems import DispersiveReadout, PhysicalQudit

from tests._handles import ladder_target

from .plugin import GOLDENS, canonical, compare_golden, golden_path, record_golden

DIRECTORY = Path(__file__).with_name("rust_metadata")


@pulse.kernel
def multiplexed(first, second):
    first_line = get_readout_line(first)
    second_line = get_readout_line(second)
    sync(first_line, second_line)
    readout(first_line, square(80, 0.05))
    readout(second_line, square(80, 0.05))


@pulse.classical(link="feedback", max_latency_ns=20.0)
def decide(bits: pulse.Bits) -> bool:
    return bool(bits[0])


@pulse.kernel
def feedback(q):
    reader = get_readout_line(q)
    output = get_drive_line(q)
    measured = readout(reader, square(80, 0.05))
    answer = decide.submit([measured]).result()
    sync(reader, output)
    if answer:
        drive(output, square(40, 0.25))


def fixture(name):
    if name == "multiplexed":
        controller = pulse.Controller(
            drive_lines=[0, 1],
            readout_lines=[ReadoutLine([0, 1], max_concurrent_tones=2)],
            sample_rate_ghz=4.0,
        )
        control = pulse.ControlSystem(controllers=[controller])
        target = ladder_target(2, control_system=control)
        return target, pulse.compile(multiplexed, quantum_system=target).lower(*target.qudits), 4.0
    control = pulse.ControlSystem(links={"feedback": Link(fixed_ns=4, feedback_ns=8)})
    target = pulse.quantum_system(
        name="feedback",
        qudits={
            0: PhysicalQudit(
                0,
                5.0e9,
                60.0,
                40.0,
                anharmonicity_hz=-3.0e8,
                readout=DispersiveReadout(frequency_hz=5.0e9, depletion_ns=16.0),
            )
        },
        clock_ghz=2.0,
        control_system=control,
    )
    return target, pulse.compile(feedback, quantum_system=target).lower(target.qudits[0]), None


CASES = ("multiplexed", "feedback")


def regenerate():
    DIRECTORY.mkdir(parents=True, exist_ok=True)
    for name in CASES:
        target, scheduled, rate = fixture(name)
        program = scheduled.export_to_controller(version=2, sample_rate_ghz=rate)
        payload = canonical(program)
        golden = golden_path(GOLDENS, payload)
        record_golden(golden, payload)
        (DIRECTORY / f"{name}.mlir").write_text(
            "// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. "
            "All rights reserved.\n"
            "// SPDX-License-Identifier: Apache-2.0\n" + scheduled.mlir().rstrip() + "\n",
            encoding="utf-8",
        )
        target_bytes = canonical_bytes(export_target(target))
        (DIRECTORY / f"{name}.target.json").write_bytes(target_bytes + b"\n")
        recorded = {
            "golden": golden.name,
            "target": target.name,
            "rate": rate,
            "qudits": list(scheduled.qudits),
        }
        (DIRECTORY / f"{name}.json").write_text(
            json.dumps(recorded, indent=2) + "\n",
            encoding="utf-8",
        )


@pytest.mark.level1
@pytest.mark.parametrize("name", CASES)
def test_rust_export_inputs_agree_with_python(name):
    target, scheduled, rate = fixture(name)
    recorded = json.loads((DIRECTORY / f"{name}.json").read_text(encoding="utf-8"))
    target_bytes = (DIRECTORY / f"{name}.target.json").read_bytes().rstrip(b"\n")
    assert canonical_bytes(export_target(target)) == target_bytes
    source = (DIRECTORY / f"{name}.mlir").read_text(encoding="utf-8").split("\n", 2)[2]
    assert scheduled.mlir().rstrip() == source.rstrip()
    program = scheduled.export_to_controller(version=2, sample_rate_ghz=rate)
    compare_golden(GOLDENS / recorded["golden"], canonical(program))


if __name__ == "__main__":
    regenerate()
