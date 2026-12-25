# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Python is the oracle for the versioned compile-target data."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import cudaq_pulse as pulse
import pytest
from cudaq_pulse._target import FORMAT, canonical_bytes, export
from cudaq_pulse.controller import DriveLine

TARGETS = Path(__file__).with_name("targets")
SHIPPED = {
    "atom_array.json": "atom_array:4:grid",
    "cat_chain.json": "cat_chain:2",
    "transmon_lattice.json": "transmon_lattice:4",
    "transmon_surface17.json": "transmon_surface17",
}


def _compare_derived(actual, expected):
    assert actual.keys() == expected.keys()
    for kind, rows in actual.items():
        reference = expected[kind]
        assert len(rows) == len(reference)
        for value, saved in zip(rows, reference, strict=True):
            assert {k: v for k, v in value.items() if k != "frequency_hz"} == {
                k: v for k, v in saved.items() if k != "frequency_hz"
            }
            assert value["frequency_hz"] == pytest.approx(saved["frequency_hz"], rel=1e-12, abs=0)


@pytest.mark.parametrize("filename,name", SHIPPED.items())
def test_shipped_target_matches_python(filename, name):
    raw = (TARGETS / filename).read_bytes()
    saved = json.loads(raw)
    assert canonical_bytes(saved) == raw
    current = export(pulse.quantum_system(name))
    _compare_derived(current.pop("derived_numeric"), saved.pop("derived_numeric"))
    assert canonical_bytes(current) == canonical_bytes(saved)


def test_target_control_fields_are_compile_values():
    system = pulse.quantum_system("transmon_lattice:2")
    controller = pulse.Controller(
        drive_lines=[0, 1],
        readout_lines=[0, 1],
        clock_ghz=1.0,
        sample_rate_ghz=1.0,
        feedback_latency_cycles=2,
        max_program_duration=12.0,
    )
    control = pulse.ControlSystem(
        controllers=[controller],
        max_concurrent_drives=2,
        max_concurrent_readouts=1,
        line_switch_penalty_cycles=3,
        links={"host": pulse.classical.Link(fixed_ns=4.0, slots=2)},
    )
    data = export(system, control)
    assert data["format"] == FORMAT
    assert data["clock_ratio"] == list(system.clock_ghz.as_integer_ratio())
    assert data["qudit_frequencies_hz"] == list(system._frequency_tables(2)[1])
    assert data["control_system"]["drive_lanes"] == 2
    assert data["control_system"]["readout_lanes"] == 1
    assert data["control_system"]["line_switch_penalty_cycles"] == 3
    assert data["control_system"]["readout_latency_cycles"] == round(2 * system.clock_ghz)
    assert data["control_system"]["links"][0]["name"] == "host"
    assert data["control_system"]["links"][0]["slots"] == 2
    assert data["control_system"]["controllers"][0]["max_program_duration_cycles"] == round(
        12 * system.clock_ghz
    )
    grid = data["line_grids"][0]
    assert grid["grid_cycles"] == round(system.clock_ghz)
    assert grid["sample_rate"] == [1, round(system.clock_ghz)]


def test_target_refuses_line_delays():
    system = pulse.quantum_system("transmon_lattice:2")
    delayed = pulse.Controller(drive_lines=[DriveLine(0, delay_ns=1.0)])
    with pytest.raises(pulse.UnsupportedError, match="line delays"):
        export(system, delayed)


def test_canonical_numeric_spelling():
    assert canonical_bytes({"z": 1e16, "b": 1e-5, "a": 1.0}) == (b'{"a":1.0,"b":1e-05,"z":1e+16}')
    with pytest.raises(ValueError):
        canonical_bytes({"frequency": float("inf")})


def test_target_cli_accepts_a_system_file(tmp_path):
    system = pulse.quantum_system("transmon_lattice:2")
    path = tmp_path / "system.json"
    path.write_text(json.dumps(system.as_dict()), encoding="utf-8")
    command = [sys.executable, "-m", "cudaq_pulse._target", str(path)]
    result = subprocess.run(command, check=True, capture_output=True)
    assert result.stdout == canonical_bytes(export(system))
