# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``rebind`` of a program with ``list[float]`` parameters: each item is a
value by the name ``generic.parameters`` gives it (``amps[0]``), and the
rebound program is the one ``generic.bind`` and a fresh ``lower`` give."""

from __future__ import annotations

import pickle

import cudaq_pulse as pulse
import pytest
from cudaq_pulse.ops import drive, gaussian, get_drive_line, shift_phase, wait

from tests.test_rebind_lengths import POLICIES, assert_same

qs = pulse.quantum_system("transmon_surface17")


@pulse.kernel
def _pulses(q, amps: list[float], phase: float):
    d = get_drive_line(q)
    for amp in amps:
        drive(d, gaussian(40, amp, 10))
        shift_phase(d.tone, phase)


@pulse.kernel
def _waits(q, amps: list[float], taus: list[float]):
    d = get_drive_line(q)
    for k in range(2):
        drive(d, gaussian(40, amps[k], 10))
        wait(d, taus[k] * pulse.ns)
    drive(d, gaussian(40, 0.1, 10))


def test_one_item_rebinds_and_the_others_stay():
    program = _pulses.lower(qs.qudits[0], [0.2, 0.1], 0.5)
    assert program.generic.parameters == ("amps[0]", "amps[1]", "phase")

    rebound = program.rebind({"amps[0]": 0.3})
    assert rebound.arguments == (0.3, 0.1, 0.5)
    assert_same(rebound, program.generic.bind([0.3, 0.1, 0.5]))
    assert_same(rebound, _pulses.lower(qs.qudits[0], [0.3, 0.1], 0.5))
    assert rebound.export_to_controller() != program.export_to_controller()
    # The program itself is unchanged, and shares its module.
    assert program.arguments == (0.2, 0.1, 0.5)
    assert rebound.generic is program.generic

    # A program a rebind gave rebinds, by a list's item or a plain float.
    again = rebound.rebind({"phase": 0.7, "amps[1]": 0.4})
    assert_same(again, _pulses.lower(qs.qudits[0], [0.3, 0.4], 0.7))


def test_nothing_new_is_the_program_itself():
    program = _pulses.lower(qs.qudits[0], [0.2, 0.1], 0.5)
    assert program.rebind({}) is program
    assert program.rebind({"amps[1]": 0.1}) is program


def test_a_module_without_values_takes_all_of_them():
    generic = _pulses.lower(qs.qudits[0], [0.2, 0.1], 0.5).generic
    given = {"phase": 0.7, "amps[1]": 0.4, "amps[0]": 0.3}
    assert_same(generic.rebind(given), generic.bind([0.3, 0.4, 0.7]))
    with pytest.raises(pulse.InvalidTypeError, match=r"'amps\[1\]', 'phase' are not given"):
        generic.rebind({"amps[0]": 0.3})


@pytest.mark.parametrize("policy", POLICIES)
def test_an_item_that_sets_a_length_schedules_the_program_again(policy):
    compiled = pulse.compile(_waits, schedule=policy)
    program = compiled.lower(qs.qudits[0], [0.2, 0.1], [20.0, 30.0])
    rebound = program.rebind({"taus[0]": 60.0, "amps[1]": 0.3})
    assert_same(rebound, compiled.lower(qs.qudits[0], [0.2, 0.3], [60.0, 30.0]))
    assert rebound.duration > program.duration


def test_a_new_item_is_checked_against_the_control_system():
    machine = pulse.ControlSystem(controllers=[pulse.Controller(max_amplitude=0.5)])
    compiled = pulse.compile(_pulses, control_system=machine)
    program = compiled.lower(qs.qudits[0], [0.2, 0.1], 0.5)
    assert_same(program.rebind({"amps[1]": 0.4}), compiled.lower(qs.qudits[0], [0.2, 0.4], 0.5))
    with pytest.raises(pulse.PulseError) as fresh:
        compiled.lower(qs.qudits[0], [0.2, 0.9], 0.5)
    with pytest.raises(type(fresh.value)) as rebound:
        program.rebind({"amps[1]": 0.9})
    assert str(rebound.value) == str(fresh.value)


def test_a_pickled_program_rebinds():
    program = pickle.loads(pickle.dumps(_pulses.lower(qs.qudits[0], [0.2, 0.1], 0.5)))
    assert_same(program.rebind({"amps[1]": 0.4}), _pulses.lower(qs.qudits[0], [0.2, 0.4], 0.5))


@pytest.mark.parametrize("name", ("amps", "amps[2]", "amps[-1]", "amps[ 0]"))
def test_a_name_the_program_does_not_have_is_refused(name):
    program = _pulses.lower(qs.qudits[0], [0.2, 0.1], 0.5)
    with pytest.raises(pulse.InvalidValueError) as refused:
        program.rebind({name: 0.3})
    message = str(refused.value)
    assert f"no value named {name!r}" in message
    assert "its values are 'amps[0]', 'amps[1]', 'phase'" in message


@pytest.mark.parametrize(
    ("value", "error"),
    [
        ("0.3", pulse.InvalidTypeError),
        (True, pulse.InvalidTypeError),
        (None, pulse.InvalidTypeError),
        (float("nan"), pulse.InvalidValueError),
        (float("inf"), pulse.InvalidValueError),
    ],
)
def test_a_value_that_is_not_a_finite_number_names_its_item(value, error):
    program = _pulses.lower(qs.qudits[0], [0.2, 0.1], 0.5)
    with pytest.raises(error, match=r"the value of 'amps\[1\]'"):
        program.rebind({"amps[1]": value})


def test_qudit_parameters_are_refused_by_name():
    @pulse.kernel
    def one(target: pulse.Qudit, amps: list[float]):
        for amp in amps:
            drive(get_drive_line(target), gaussian(40, amp, 10))

    @pulse.kernel
    def two(a: pulse.Qudit, b: pulse.Qudit, amp: float):
        drive(get_drive_line(a), gaussian(40, amp, 10))
        drive(get_drive_line(b), gaussian(40, amp, 10))

    program = one.lower(qs.qudits[0], [0.2, 0.1])
    for each in (program, program.generic):
        with pytest.raises(pulse.UnsupportedError, match="yet, and 'target' is one; lower the"):
            each.rebind({"amps[0]": 0.3})
    with pytest.raises(pulse.UnsupportedError, match="yet, and 'a', 'b' are; lower the"):
        two.lower(qs.qudits[0], qs.qudits[1], 0.2).rebind({"amp": 0.3})
