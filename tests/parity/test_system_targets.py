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
from cudaq_pulse.controller import DriveLine, ReadoutLine

from .make_line_delay_golden import fixture as line_delay_fixture
from .make_system_goldens import (
    BOUND_BACKEND_GOLDEN,
    CALIBRATIONS,
    MEASUREMENT_CIRCUIT,
    REGISTERED,
    REGISTERED_MEASUREMENT,
    SHIPPED,
    SYSTEMS,
    bound_backend_system_data,
    measurement_circuit_data,
    registered_calibration_data,
    registered_measurement_data,
    registered_system_data,
    system_data,
)

TARGETS = Path(__file__).with_name("targets")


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


def test_registered_system_descriptions_match_python():
    assert canonical_bytes(registered_system_data()) == REGISTERED.read_bytes()


@pytest.mark.parametrize("name", SHIPPED.values())
def test_registered_calibration_references_match_python(name):
    from cudaq_pulse import QuantumSystem
    from cudaq_pulse._system import _quantum_data

    calibration_data = registered_calibration_data()
    assert canonical_bytes(calibration_data) == CALIBRATIONS.read_bytes()
    baseline = pulse.quantum_system(name)
    target = canonical_bytes(export(baseline))
    description = canonical_bytes(_quantum_data(baseline._description))
    for calibration, data in calibration_data.items():
        for run in data["runs"]:
            system = QuantumSystem.from_dict(
                {"name": name, "calibration": calibration, "measurement_run": run}
            )
            assert system.as_dict()["measurement_run"] == run
            assert canonical_bytes(export(system)) == target
            assert canonical_bytes(_quantum_data(system._description)) == description


def test_registered_custom_measurements_match_python():
    assert canonical_bytes(registered_measurement_data()) == REGISTERED_MEASUREMENT.read_bytes()


def test_measurement_circuit_values_match_python():
    assert canonical_bytes(measurement_circuit_data()) == MEASUREMENT_CIRCUIT.read_bytes()


def test_inline_and_file_measurements_preserve_the_original_description(tmp_path):
    fixture = SYSTEMS / "measurement-data.json"
    source = json.loads(fixture.read_bytes())
    calibration_file = tmp_path / "measurement.json"
    calibration_file.write_text(json.dumps(source["calibration"]), encoding="utf-8")
    for calibration in (source["calibration"], str(calibration_file)):
        system = pulse.QuantumSystem.from_dict({**source, "calibration": calibration})
        assert canonical_bytes(export(system)) == fixture.with_suffix(".target.json").read_bytes()
        assert (
            canonical_bytes(system_data(system, source))
            == fixture.with_suffix(".system.json").read_bytes()
        )


def test_system_with_bound_backend_matches_python():
    assert canonical_bytes(bound_backend_system_data()) == BOUND_BACKEND_GOLDEN.read_bytes()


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


def test_target_preserves_line_delays_and_fine_readout_delay():
    system = pulse.quantum_system("transmon_lattice:2")
    controller = pulse.Controller(
        clock_ghz=1.0,
        cycles_per_timestep=4,
        max_fine_delay_ns=1.0,
        fine_delay_step_ns=0.25,
        drive_lines=[DriveLine(0, delay_ns=4.0), DriveLine(1)],
        readout_lines=[ReadoutLine(0, delay_ns=4.75), ReadoutLine(1)],
    )
    control = pulse.ControlSystem(controllers=[controller], reference_clock_ghz=1.0)

    target = export(system, control)["control_system"]
    coarse = round(4 * system.clock_ghz)
    assert target["native"]["lines"] == [
        (False, 0, 0, coarse, 0.0),
        (True, 0, 0, coarse, 0.75),
    ]
    assert [(row["role"], row["qudit"]) for row in target["line_owners"]] == [
        ("drive", 0),
        ("drive", 1),
        ("readout", 0),
        ("readout", 1),
    ]


def test_line_delay_schedule_fixture_matches_python():
    saved = TARGETS.parent / "line_delays.json"
    assert saved.read_bytes() == canonical_bytes(line_delay_fixture()) + b"\n"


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
