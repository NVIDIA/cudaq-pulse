# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The system file reader reports each of these mistakes as one problem at its
key, and every problem of a file at once (#991, #992, #993).

- #991: ``couplings``, ``residual_zz`` and a control system's ``controllers``
  that are not lists.
- #992: a misspelled key of a coupling or residual ZZ entry, reported once, as
  a qudit's is.
- #993: a drive's ``amplitude_scale_rad_per_ns``, a readout's
  ``depletion_ns``, ``frequency_hz`` given as a mapping and ``confusion``, and
  a controller's ``supports_timeouts``.
"""

from __future__ import annotations

import math

import cudaq_pulse as pulse
import pytest
from cudaq_pulse import QuantumSystemDefinitionError
from cudaq_pulse.quantum_systems import (
    Coupling,
    DispersiveReadout,
    MicrowaveDrive,
    PhysicalQudit,
    ResidualZZ,
)

_FIRST = "control_system.controllers[0]"


def _data():
    """The data of a small system with a drive, a readout, a coupling, a
    residual ZZ entry and a controller, as a system file holds it."""
    return pulse.quantum_system(
        name="small",
        qudits={
            0: PhysicalQudit(
                0,
                5.0e9,
                50.0,
                30.0,
                drive=MicrowaveDrive(amplitude_scale_rad_per_ns=0.3),
                readout=DispersiveReadout(frequency_hz=7.0e9, depletion_ns=200.0),
            ),
            1: PhysicalQudit(1, 5.1e9, 50.0, 30.0),
        },
        couplings=[Coupling((0, 1), 3.0e6)],
        residual_zz=[ResidualZZ((0, 1), -2.0e4)],
        layout=[0, 1],
        control_system=pulse.ControlSystem(controllers=[pulse.Controller(drive_lines=[0, 1])]),
    ).as_dict()


def _problems(data):
    with pytest.raises(QuantumSystemDefinitionError) as raised:
        pulse.QuantumSystem.from_dict(data)
    return raised.value.problems


def test_the_data_reads_back():
    data = _data()
    assert pulse.QuantumSystem.from_dict(data).as_dict() == data


# ── #991: a section that is not a list ─────────────────────────────────────


@pytest.mark.parametrize(
    ("change", "path", "message"),
    [
        (lambda d: d.update(couplings=None), "couplings", "must be a list of couplings"),
        (lambda d: d.update(couplings="x"), "couplings", "must be a list of couplings"),
        (lambda d: d.update(residual_zz=2.5), "residual_zz", "must be a list of residual ZZ"),
        (
            lambda d: d["control_system"].update(controllers=None),
            "control_system.controllers",
            "must be a list of controllers",
        ),
    ],
    ids=["couplings-null", "couplings-a-string", "residual-zz-a-number", "controllers-null"],
)
def test_a_section_that_is_not_a_list_is_one_problem_at_its_key(change, path, message):
    data = _data()
    change(data)
    problems = _problems(data)
    assert [p.path for p in problems] == [path]
    assert message in str(problems[0])


def test_every_section_that_is_not_a_list_is_reported_at_once():
    data = _data()
    data.update(couplings=None, residual_zz=2.5)
    data["control_system"].update(controllers=None)
    assert sorted(p.path for p in _problems(data)) == [
        "control_system.controllers",
        "couplings",
        "residual_zz",
    ]


# ── #992: a misspelled key of a coupling or residual ZZ entry ──────────────


@pytest.mark.parametrize(
    ("section", "key", "misspelled"),
    [
        ("couplings", "strength_hz", "strength_hzz"),
        ("couplings", "qudits", "qudit"),
        ("residual_zz", "rate_hz", "rate_hzz"),
        ("residual_zz", "qudits", "qudit"),
    ],
)
def test_a_misspelled_key_of_an_entry_is_one_problem(section, key, misspelled):
    data = _data()
    entry = data[section][0]
    entry[misspelled] = entry.pop(key)
    problems = _problems(data)
    assert [p.path for p in problems] == [f"{section}[0].{misspelled}"]
    assert f"did you mean {key!r}?" in str(problems[0])


def test_a_key_left_out_of_an_entry_is_still_missing():
    data = _data()
    del data["couplings"][0]["strength_hz"]
    assert [p.path for p in _problems(data)] == ["couplings[0].strength_hz"]


# ── #993: drive, readout and controller values ──────────────────────────────


@pytest.mark.parametrize(
    ("member", "key", "value", "message"),
    [
        ("drive", "amplitude_scale_rad_per_ns", "x", "must be a number, got str"),
        ("drive", "amplitude_scale_rad_per_ns", -1.0, "must not be negative"),
        ("drive", "amplitude_scale_rad_per_ns", math.inf, "must be a finite number"),
        ("readout", "depletion_ns", "x", "must be a number, got str"),
        ("readout", "depletion_ns", -1.0, "must not be negative"),
        ("readout", "frequency_hz", {"a": 1}, "must be a number, got dict"),
        ("readout", "confusion", "x", "DispersiveReadout.confusion is a matrix of numbers"),
    ],
    ids=[
        "scale-a-string",
        "scale-negative",
        "scale-infinite",
        "depletion-a-string",
        "depletion-negative",
        "frequency-a-mapping",
        "confusion-a-string",
    ],
)
def test_a_bad_component_value_is_one_problem_at_its_key(member, key, value, message):
    data = _data()
    data["qudits"][0][member][key] = value
    problems = _problems(data)
    assert [p.path for p in problems] == [f"qudits[0].{member}.{key}"]
    assert message in str(problems[0])


def test_an_offset_frequency_that_is_not_a_number_is_a_problem_at_the_offset():
    data = _data()
    data["qudits"][0]["readout"]["frequency_hz"] = {"offset_hz": "x"}
    problems = _problems(data)
    assert [p.path for p in problems] == ["qudits[0].readout.frequency_hz.offset_hz"]
    assert "must be a number, got str" in str(problems[0])


def test_every_bad_component_value_is_reported_at_once():
    data = _data()
    data["qudits"][0]["drive"]["amplitude_scale_rad_per_ns"] = "x"
    readout = data["qudits"][0]["readout"]
    readout.update(depletion_ns=-1.0, frequency_hz={"a": 1}, confusion="x")
    assert [p.path for p in _problems(data)] == [
        "qudits[0].drive.amplitude_scale_rad_per_ns",
        "qudits[0].readout.depletion_ns",
        "qudits[0].readout.frequency_hz",
        "qudits[0].readout.confusion",
    ]


@pytest.mark.parametrize("value", ["x", [1], 1, None])
def test_a_supports_timeouts_that_is_not_a_bool_is_a_problem_at_its_key(value):
    data = _data()
    data["control_system"]["controllers"][0]["supports_timeouts"] = value
    problems = _problems(data)
    assert [p.path for p in problems] == [f"{_FIRST}.supports_timeouts"]
    assert "must be a bool" in str(problems[0])


@pytest.mark.parametrize("value", [True, False])
def test_a_supports_timeouts_bool_reads(value):
    data = _data()
    data["control_system"]["controllers"][0]["supports_timeouts"] = value
    read = pulse.QuantumSystem.from_dict(data)
    assert read.as_dict()["control_system"]["controllers"][0]["supports_timeouts"] is value


def test_a_controller_takes_only_a_bool_for_supports_timeouts():
    with pytest.raises(pulse.InvalidValueError, match="supports_timeouts must be a bool"):
        pulse.Controller(supports_timeouts="yes")  # type: ignore[arg-type]
