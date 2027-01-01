# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Malformed links, couplings and residual ZZ entries report a PulseError at
their key, not a bare TypeError or ValueError."""

from __future__ import annotations

import cudaq_pulse as pulse
import pytest
from cudaq_pulse import QuantumSystemDefinitionError
from cudaq_pulse.quantum_systems import PhysicalQudit


def _data():
    """The data of a small system with one controller and one link."""
    controller = pulse.Controller(drive_lines=[0])
    return pulse.quantum_system(
        name="small",
        qudits={0: PhysicalQudit(0, 5.0e9, 50.0, 30.0)},
        layout=[0],
        control_system=pulse.ControlSystem(
            controllers=[controller],
            links={"channel": pulse.Link(controllers=(controller,))},
        ),
    ).as_dict()


def _problems(data):
    with pytest.raises(QuantumSystemDefinitionError) as raised:
        pulse.QuantumSystem.from_dict(data)
    return raised.value.problems


def test_the_data_reads_back():
    data = _data()
    assert pulse.QuantumSystem.from_dict(data).as_dict() == data


@pytest.mark.parametrize(
    ("value", "type_name"),
    [
        (None, "NoneType"),
        ([], "list"),
        ("x", "str"),
        (2.5, "float"),
        (True, "bool"),
        ([None], "list"),
        ([{}], "list"),
    ],
    ids=[
        "null",
        "a-list",
        "a-string",
        "a-number",
        "a-bool",
        "a-list-with-null",
        "a-list-with-a-mapping",
    ],
)
def test_links_that_is_not_a_mapping_is_one_problem(value, type_name):
    data = _data()
    data["control_system"]["links"] = value
    problems = _problems(data)
    assert [p.path for p in problems] == ["control_system.links"]
    assert f"must be a mapping, got {type_name}" in str(problems[0])


@pytest.mark.parametrize(
    ("value", "type_name"),
    [(2.5, "float"), (True, "bool"), ("channel", "str")],
    ids=["a-number", "a-bool", "a-string"],
)
def test_a_link_controllers_that_is_not_a_list_is_one_problem(value, type_name):
    data = _data()
    data["control_system"]["links"]["channel"]["controllers"] = value
    problems = _problems(data)
    assert [p.path for p in problems] == ["control_system.links.channel.controllers"]
    assert f"must be a list of controller indices, got {type_name}" in str(problems[0])


def test_a_link_without_controllers_reads():
    data = _data()
    data["control_system"]["links"]["channel"]["controllers"] = None
    read = pulse.QuantumSystem.from_dict(data)
    assert read.control_system.links["channel"].controllers is None


@pytest.mark.parametrize(
    ("path", "expected", "message"),
    [
        (
            ("control_system", "controllers", 0, "detectors"),
            "control_system.controllers[0].detectors",
            "is keyed by integers",
        ),
        (
            ("control_system", "controllers", 0, "peer_latency_cycles"),
            "control_system.controllers[0].peer_latency_cycles",
            "is keyed by integers",
        ),
    ],
    ids=["detectors", "peer-latency-cycles"],
)
def test_a_mapping_with_a_null_key_is_one_problem(path, expected, message):
    data = _data()
    entry = data
    for key in path[:-1]:
        entry = entry[key]
    entry[path[-1]] = {None: 1}
    problems = _problems(data)
    assert [p.path for p in problems] == [expected]
    assert message in str(problems[0])


def test_a_line_return_delay_ns_with_a_null_key_is_one_problem():
    data = _data()
    data["control_system"]["controllers"][0]["readout_lines"] = [
        {"qudit": 0, "return_delay_ns": {None: 1.0}}
    ]
    problems = _problems(data)
    assert [p.path for p in problems] == [
        "control_system.controllers[0].readout_lines[0].return_delay_ns"
    ]
    assert "is keyed by qudits" in str(problems[0])


def test_both_mistakes_are_reported_at_once():
    data = _data()
    data["control_system"]["links"] = {"channel": {"controllers": 2.5}}
    assert [p.path for p in _problems(data)] == ["control_system.links.channel.controllers"]


@pytest.mark.parametrize(
    ("arg", "kind", "value", "type_name"),
    [
        ("couplings", "couplings", None, "NoneType"),
        ("couplings", "couplings", 2.5, "float"),
        ("couplings", "couplings", True, "bool"),
        ("residual_zz", "residual ZZ entries", None, "NoneType"),
        ("residual_zz", "residual ZZ entries", 2.5, "float"),
    ],
    ids=[
        "couplings-null",
        "couplings-a-number",
        "couplings-a-bool",
        "residual-zz-null",
        "residual-zz-a-number",
    ],
)
def test_quantum_system_refuses_a_section_that_is_not_iterable(arg, kind, value, type_name):
    with pytest.raises(pulse.InvalidTypeError) as raised:
        pulse.quantum_system(
            name="small",
            qudits={0: PhysicalQudit(0, 5.0e9, 50.0, 30.0)},
            **{arg: value},
        )
    assert f"pulse.quantum_system's {arg} must be an iterable of {kind}, got {type_name}" in str(
        raised.value
    )


@pytest.mark.parametrize("arg", ["couplings", "residual_zz"])
def test_quantum_system_accepts_a_generator_for_a_section(arg):
    pulse.quantum_system(
        name="small",
        qudits={0: PhysicalQudit(0, 5.0e9, 50.0, 30.0)},
        **{arg: (x for x in ())},
    )


@pytest.mark.parametrize(
    ("value", "type_name"),
    [(2.5, "float"), (True, "bool")],
    ids=["a-number", "a-bool"],
)
def test_link_refuses_controllers_that_is_not_a_sequence(value, type_name):
    with pytest.raises(pulse.InvalidTypeError) as raised:
        pulse.Link(controllers=value)
    assert "Link.controllers must be a sequence of pulse.Controller objects, " in str(raised.value)
    assert f"got {type_name}" in str(raised.value)
