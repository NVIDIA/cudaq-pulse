# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The int lengths of a definition kernel, called through a stored gate.

A length the call leaves out is the one the definition is written at; one
it gives re-times the definition, also where the kernel's back-to-back
drives fuse at the written lengths. A length the definition computes from
the given ones is a whole number: below 0 for a wait, or below 1 for a
waveform, it is refused as the kernel written with those lengths refuses
it, naming the line that calls the gate. Two calls that give one value two
numbers are named by their own lines. A kernel kept again by ``replace``
is not compiled again, and a definition kernel whose default is not a
length, or that computes a length with ``//``, is refused saying so.
"""

from __future__ import annotations

import inspect

import cudaq_pulse as pulse
import pytest
from cudaq_pulse import CompilationError, QuantumSystemDefinitionError, Qudit
from cudaq_pulse.ops import drive, get_drive_line, square, wait

DEVICE = pulse.quantum_system("transmon_surface17")


@pulse.kernel
def wide(q: Qudit, amp: float, width: int = 40):
    drive(get_drive_line(q), square(width, amp))


@pulse.kernel
def twice(q: Qudit, amp: float, width: int = 40):
    d = get_drive_line(q)
    drive(d, square(width, amp))
    drive(d, square(width, amp))


@pulse.kernel
def then_short(q: Qudit, amp: float, width: int = 40):
    d = get_drive_line(q)
    drive(d, square(width, amp))
    drive(d, square(8, amp))


@pulse.kernel
def padded(q: Qudit, amp: float, width: int = 40):
    d = get_drive_line(q)
    drive(d, square(width - 8, amp))
    wait(d, 48 - width)
    drive(d, square(8, amp * 0.5))


KEPT = DEVICE.replace(
    mlir_definitions={"w": wide, "twice": twice, "short": then_short, "padded": padded}
)


def _rows(program):
    return [(e.kind, e.start_cycles, e.duration_cycles) for e in program.schedule]


def _shot(gate_name, system=KEPT, **values):
    gate = system.gate(gate_name)

    @pulse.kernel
    def shot(q):
        gate(q, amp=0.2, **values)

    return pulse.compile(shot, schedule="asap").lower(system.qudits[0])


def _inline(body):
    @pulse.kernel
    def shot(q):
        body(get_drive_line(q))

    return pulse.compile(shot, schedule="asap", quantum_system=KEPT).lower(KEPT.qudits[0])


def test_a_length_the_call_leaves_out_is_the_one_the_definition_is_written_at():
    assert _rows(_shot("w")) == _rows(_shot("w", width=40)) == [("drive", 0, 40)]
    assert _rows(_shot("w", width=24)) == [("drive", 0, 24)]
    # The written length travels with the stored definition.
    back = pulse.QuantumSystem.from_dict(KEPT.as_dict())
    assert back == KEPT
    assert _rows(_shot("w", back)) == [("drive", 0, 40)]


def test_drives_that_fuse_at_the_written_lengths_are_retimed():
    assert _rows(_shot("twice")) == [("drive", 0, 40), ("drive", 40, 40)]
    assert _rows(_shot("twice", width=24)) == [("drive", 0, 24), ("drive", 24, 24)]
    assert _rows(_shot("short", width=16)) == [("drive", 0, 16), ("drive", 16, 8)]


@pytest.mark.parametrize("width", [9, 40, 48])
def test_a_computed_length_is_the_one_the_kernel_computes(width):
    def body(d):
        drive(d, square(width - 8, 0.2))
        wait(d, 48 - width)
        drive(d, square(8, 0.1))

    assert _rows(_shot("padded", width=width)) == _rows(_inline(body))


@pytest.mark.parametrize(
    ("width", "said"),
    [
        (49, "make its wait -1 cycles long; a wait cannot be negative"),
        (60, "make its wait -12 cycles long; a wait cannot be negative"),
        (8, "make its drive 0 cycles long; a waveform lasts at least 1 cycle"),
    ],
)
def test_a_computed_length_out_of_range_is_refused_naming_the_calling_line(width, said):
    gate = KEPT.gate("padded")

    @pulse.kernel
    def shot(q):
        gate(q, amp=0.2, width=width)

    line = inspect.getsourcelines(shot.__wrapped__)[1] + 2
    with pytest.raises(CompilationError) as raised:
        pulse.compile(shot, schedule="asap").lower(KEPT.qudits[0])
    message = str(raised.value).splitlines()[0]
    assert message.startswith(f"shot(): the kernel calls padded (the call at line {line}) with")
    assert said in message


def test_two_calls_that_give_a_value_two_numbers_are_named_by_their_lines():
    gate = KEPT.gate("w")

    @pulse.kernel
    def shot(q):
        gate(q, amp=0.1)
        gate(q, amp=0.2)

    first = inspect.getsourcelines(shot.__wrapped__)[1] + 2
    with pytest.raises(CompilationError) as raised:
        pulse.compile(shot, schedule="asap").lower(KEPT.qudits[0])
    message = str(raised.value)
    assert f"is 0.1 in the call at line {first} and 0.2 in the call at line {first + 1}" in message
    assert "_stored_gate.py" not in message


def test_a_gate_called_outside_a_kernel_is_named():
    with pytest.raises(CompilationError, match=r"the gate 'w' \(QuantumSystem.gate\) must be"):
        KEPT.gate("w")(KEPT.qudits[0], amp=0.1)


def test_a_kernel_kept_again_is_not_compiled_again():
    from cudaq_pulse._calibration_definitions import _COPIES

    @pulse.kernel
    def again(q: Qudit, amp: float, width: int = 16):
        drive(get_drive_line(q), square(width, amp))

    first = DEVICE.replace(mlir_definitions={"a": again})
    second = DEVICE.replace(mlir_definitions={"a": again})
    assert first.mlir_definitions == second.mlir_definitions
    assert {made._dispatch.misses for made in _COPIES[again].values()} == {1}


@pulse.kernel
def default_true(q: Qudit, amp: float, width: int = True):
    drive(get_drive_line(q), square(width, amp))


@pulse.kernel
def default_zero(q: Qudit, amp: float, width: int = 0):
    drive(get_drive_line(q), square(width, amp))


@pulse.kernel
def halved(q: Qudit, amp: float, width: int = 40):
    drive(get_drive_line(q), square(width // 2, amp))


@pytest.mark.parametrize(
    ("kernel", "said"),
    [
        (default_true, "takes the length 'width' with the default True, which is not an int"),
        (default_zero, "takes the length 'width' with the default 0, below 1 cycle"),
        (halved, "needs the length 'width' while it traces: a definition computes a length"),
    ],
    ids=["true", "zero", "floor_division"],
)
def test_a_length_that_is_not_one_is_refused_saying_why(kernel, said):
    with pytest.raises(QuantumSystemDefinitionError) as raised:
        DEVICE.replace(mlir_definitions={"k": kernel})
    [problem] = raised.value.problems
    assert said in problem.message
