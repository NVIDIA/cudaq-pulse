# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Python oracle for diagnostic kinds and codes also checked by the Rust frontend."""

import json
from pathlib import Path

import cudaq_pulse as pulse
import pytest
from cudaq_pulse.ops import drive, get_drive_line, square

from tests.test_load import MODULE

FIXTURES = Path(__file__).with_name("fixtures")
EXPECTED = json.loads((FIXTURES / "frontend_diagnostics.json").read_bytes())


def compile_missing_value(system):
    @pulse.kernel
    def rabi(qudit: pulse.Qudit, amplitude: float):
        drive(get_drive_line(qudit), square(40, amplitude))

    pulse.compile(rabi).lower(system.qudits[0])


def load_duplicate_carrier(system):
    pulse.load(MODULE, entry="round", qudits=[system.qudits[0], system.qudits[0]])


def load_missing_entry(system):
    pulse.load(MODULE, entry="missing", qudits=system.qudits[:2])


def load_overlapping_events(system):
    module = MODULE.replace("start_cycles = 16 : i64", "start_cycles = 0 : i64").replace(
        "%db1, %tb1 = pulse.drive %db, %w, %tb", "%db1, %tb1 = pulse.drive %da1, %w, %ta1"
    )
    pulse.load(module, entry="round", qudits=system.qudits[:2])


def load_unscheduled_entry(system):
    pulse.load(
        (FIXTURES / "load_width.mlir").read_bytes(),
        entry="shot",
        qudits=system.qudits[:2],
        values={"width": 16},
    )


@pytest.mark.parametrize(
    "case",
    [
        compile_missing_value,
        load_duplicate_carrier,
        load_missing_entry,
        load_overlapping_events,
        load_unscheduled_entry,
    ],
    ids=lambda case: case.__name__,
)
def test_frontend_diagnostic_oracle(case):
    system = pulse.quantum_system("transmon_surface17")
    with pytest.raises((pulse.PulseError, TypeError)) as raised:
        case(system)
    error = raised.value
    assert {"kind": type(error).__name__, "code": getattr(error, "code", None)} == EXPECTED[
        case.__name__
    ]
