# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A line first fetched in an arm of an if, and again after the if.

A line a kernel fetches in an arm and uses there only is that arm's: the
program is the one the trace wrote, as on main. Fetched first in an arm, by
``get_drive_line``, ``get_readout_line``, ``get_coupling_line``, a named
line, a move line or a call that takes the line, and fetched again after
the if, the arm's fetch is moved before the outermost if around it
(kernel/_arm_lines.py): the program is the one whose kernel fetches the line
before the if itself, and the kernel's own Python runs once, as in any if.
A qudit made inside the if has no line before it: its line fetched again
after the if is refused, saying to fetch the line before the if."""

from __future__ import annotations

import importlib
import inspect
import random
import re
import sys
import threading
from types import SimpleNamespace

import cudaq_pulse as pulse
import pytest
from cudaq_pulse import CompilationError
from cudaq_pulse.ops import (
    call,
    drive,
    gaussian,
    get_coupling_line,
    get_drive_line,
    get_readout_line,
    readout,
    square,
    sync,
    wait,
)

from tests._coupling_definition_cases import Definition, control_system_of, system_of
from tests._handles import Q, ladder_target
from tests.kernel.test_settled_tests import _five as five
from tests.test_kernel_calls import events, lengths, plain  # noqa: F401
from tests.test_qudit_handles_in_kernels import CS

REFUSED = (
    r"the line was first fetched in an arm of an if, which holds it for that arm only; "
    r"fetch it before the if"
)
POLICIES = ("asap", "alap")


def program(kernel, *args, **options):
    """The kernel's module as text, its name left out."""
    text = pulse.compile(kernel, **options).lower(*args).mlir()
    return re.sub(r"^module @\w+", "module", text, count=1)


@pulse.kernel
def rz_in_an_arm_then_mix(a, b):
    m = call("mz", a, amp=0.1)
    if m:
        call("rz", b, phi=0.5)
    call("mix", a, b, n1=24, amp=0.1, n2=32)


@pulse.kernel
def rz_in_an_arm_then_mix_fetched_before(a, b):
    m = call("mz", a, amp=0.1)
    get_drive_line(b)
    if m:
        call("rz", b, phi=0.5)
    call("mix", a, b, n1=24, amp=0.1, n2=32)


@pulse.kernel
def drive_in_an_arm_then_rz(a, b):
    m = call("mz", a, amp=0.1)
    if m:
        drive(get_drive_line(b), square(16, 0.1))
    call("rz", b, phi=0.5)


@pulse.kernel
def drive_in_an_arm_then_rz_fetched_before(a, b):
    m = call("mz", a, amp=0.1)
    d = get_drive_line(b)
    if m:
        drive(d, square(16, 0.1))
    call("rz", b, phi=0.5)


@pulse.kernel
def rz_in_both_arms_then_drive(a, b):
    m = call("mz", a, amp=0.1)
    if m:
        call("rz", b, phi=0.5)
    else:
        drive(get_drive_line(b), square(16, 0.1))
    drive(get_drive_line(b), square(16, 0.1))


@pulse.kernel
def rz_in_both_arms_then_drive_fetched_before(a, b):
    m = call("mz", a, amp=0.1)
    d = get_drive_line(b)
    if m:
        call("rz", b, phi=0.5)
    else:
        drive(d, square(16, 0.1))
    drive(d, square(16, 0.1))


@pulse.kernel
def rz_in_a_nested_arm_then_rz(a, b):
    m = call("mz", a, amp=0.1)
    n = call("mz", a, amp=0.1)
    if m:
        if n:
            call("rz", b, phi=0.5)
        call("rz", b, phi=0.5)
    call("rz", b, phi=0.5)


@pulse.kernel
def rz_in_a_nested_arm_then_rz_fetched_before(a, b):
    m = call("mz", a, amp=0.1)
    n = call("mz", a, amp=0.1)
    get_drive_line(b)
    if m:
        if n:
            call("rz", b, phi=0.5)
        call("rz", b, phi=0.5)
    call("rz", b, phi=0.5)


@pulse.kernel
def readout_line_in_an_elif_chain_then_again(a, b):
    m = call("mz", a, amp=0.1)
    n = call("mz", a, amp=0.1)
    if m:
        call("rz", b, phi=0.5)
    elif n:
        readout(get_readout_line(b), square(64, 0.1))
    readout(get_readout_line(b), square(64, 0.1))
    call("rz", b, phi=0.5)


@pulse.kernel
def readout_line_in_an_elif_chain_then_again_fetched_before(a, b):
    m = call("mz", a, amp=0.1)
    n = call("mz", a, amp=0.1)
    get_drive_line(b)
    get_readout_line(b)
    if m:
        call("rz", b, phi=0.5)
    elif n:
        readout(get_readout_line(b), square(64, 0.1))
    readout(get_readout_line(b), square(64, 0.1))
    call("rz", b, phi=0.5)


@pulse.kernel
def rz_in_two_ifs(a, b):
    m = call("mz", a, amp=0.1)
    if m:
        call("rz", b, phi=0.5)
    if m:
        call("rz", b, phi=0.5)


@pulse.kernel
def rz_in_two_ifs_fetched_before(a, b):
    m = call("mz", a, amp=0.1)
    get_drive_line(b)
    if m:
        call("rz", b, phi=0.5)
    if m:
        call("rz", b, phi=0.5)


@pulse.kernel
def rz_in_an_arm_then_mix_in_a_loop(a, b):
    for _ in range(3):
        m = call("mz", a, amp=0.1)
        if m:
            call("rz", b, phi=0.5)
        call("mix", a, b, n1=24, amp=0.1, n2=32)
    drive(get_drive_line(b), square(16, 0.1))


@pulse.kernel
def rz_in_an_arm_then_mix_in_a_loop_fetched_before(a, b):
    for _ in range(3):
        m = call("mz", a, amp=0.1)
        get_drive_line(b)
        if m:
            call("rz", b, phi=0.5)
        call("mix", a, b, n1=24, amp=0.1, n2=32)
    drive(get_drive_line(b), square(16, 0.1))


@pulse.kernel
def rz_in_an_arm_in_a_loop_of_lists(a, b):
    outcomes = []
    for _ in range(3):
        m = call("mz", a, amp=0.1)
        outcomes.append(m)
        if m:
            call("rz", b, phi=0.5)
    call("rz", b, phi=0.5)
    return outcomes


@pulse.kernel
def rz_in_an_arm_in_a_loop_of_lists_fetched_before(a, b):
    outcomes = []
    for _ in range(3):
        m = call("mz", a, amp=0.1)
        outcomes.append(m)
        get_drive_line(b)
        if m:
            call("rz", b, phi=0.5)
    call("rz", b, phi=0.5)
    return outcomes


@pulse.kernel
def rz_under_a_loop_and_an_if_in_an_arm(a, b):
    m = call("mz", a, amp=0.1)
    if m:
        for _ in range(2):
            n = call("mz", a, amp=0.1)
            if n:
                call("rz", b, phi=0.5)
            else:
                drive(get_drive_line(a), square(16, 0.1))
            call("rz", a, phi=0.25)
    call("rz", b, phi=0.5)


@pulse.kernel
def rz_under_a_loop_and_an_if_in_an_arm_fetched_before(a, b):
    m = call("mz", a, amp=0.1)
    get_drive_line(b)
    if m:
        for _ in range(2):
            n = call("mz", a, amp=0.1)
            if n:
                call("rz", b, phi=0.5)
            else:
                drive(get_drive_line(a), square(16, 0.1))
            call("rz", a, phi=0.25)
    call("rz", b, phi=0.5)


PAIRS = [
    (rz_in_an_arm_then_mix, rz_in_an_arm_then_mix_fetched_before),
    (drive_in_an_arm_then_rz, drive_in_an_arm_then_rz_fetched_before),
    (rz_in_both_arms_then_drive, rz_in_both_arms_then_drive_fetched_before),
    (rz_in_a_nested_arm_then_rz, rz_in_a_nested_arm_then_rz_fetched_before),
    (
        readout_line_in_an_elif_chain_then_again,
        readout_line_in_an_elif_chain_then_again_fetched_before,
    ),
    (rz_in_two_ifs, rz_in_two_ifs_fetched_before),
    (rz_in_an_arm_then_mix_in_a_loop, rz_in_an_arm_then_mix_in_a_loop_fetched_before),
    (rz_in_an_arm_in_a_loop_of_lists, rz_in_an_arm_in_a_loop_of_lists_fetched_before),
    (rz_under_a_loop_and_an_if_in_an_arm, rz_under_a_loop_and_an_if_in_an_arm_fetched_before),
]


@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize(("kernel", "fetched_before"), PAIRS, ids=[k.__name__ for k, _ in PAIRS])
def test_a_line_first_fetched_in_an_arm_is_fetched_before_the_if(
    lengths,  # noqa: F811
    kernel,
    fetched_before,
    policy,
):
    """By a call or get_drive_line / get_readout_line, in one arm, both
    arms, a nested if, an elif chain, two ifs, an if in a loop, or under a
    loop traced as one body in an arm, and fetched again after the if: the
    schedule is the one of the kernel that fetches the line before the if.
    The ifs may yield their lines in another order, and an if whose arm is
    the line's last use need not yield it."""
    a, b = lengths.qudits[0], lengths.qudits[1]
    low = pulse.compile(kernel, schedule=policy).lower(a, b)
    assert events(low)
    assert events(low) == events(pulse.compile(fetched_before, schedule=policy).lower(a, b))


@pytest.mark.parametrize(("kernel", "fetched_before"), PAIRS, ids=[k.__name__ for k, _ in PAIRS])
def test_a_fetch_moved_before_the_if_counts_as_one_written_there(
    lengths,  # noqa: F811
    kernel,
    fetched_before,
):
    """Under nested ifs and loops, a loop traced again included: the
    builder counts the ops of the kernel that fetches the line before the
    if, and the program holds the line once."""
    a, b = lengths.qudits[0], lengths.qudits[1]
    traced = [pulse.compile(k).lower(a, b) for k in (kernel, fetched_before)]
    assert traced[0].metrics.op_count == traced[1].metrics.op_count


@pytest.mark.parametrize(
    "fetched_before", [k for _, k in PAIRS], ids=[k.__name__ for _, k in PAIRS]
)
def test_a_kernel_whose_arms_fetch_no_line_first_moves_nothing(
    lengths,  # noqa: F811
    fetched_before,
    monkeypatch,
):
    """Ifs, nested and in loops, whose arms take lines fetched before them:
    no fetch is moved, and the builder gives its records as written, word
    for word, through its own buffer and rollback."""
    arm_lines = importlib.import_module("cudaq_pulse.kernel._arm_lines")
    packed = importlib.import_module("cudaq_pulse.kernel.packed_ir_builder")

    def moved(*args):
        raise AssertionError("a fetch was moved before an if")

    monkeypatch.setattr(arm_lines, "_materialized", moved)
    builders = []
    get_buffer = packed.PackedIRBuilder.get_buffer

    def given(self):
        builders.append(self)
        return get_buffer(self)

    monkeypatch.setattr(packed.PackedIRBuilder, "get_buffer", given)
    a, b = lengths.qudits[0], lengths.qudits[1]
    assert events(pulse.compile(fetched_before).lower(a, b))
    assert builders
    for builder in builders:
        assert not {"_splices", "get_buffer"} & set(vars(builder))
        assert not hasattr(vars(builder).get("rollback"), "drops_moved")


# A kernel whose arm runs Python of its own as it first fetches a line, and
# the kernel that fetches the line before the if: the same program, and the
# Python runs once (an iterator, print and random).
def _host_code_in_the_arm(fetched_before):
    amps = iter([0.25, 0.5])
    draws = random.Random(7)

    if fetched_before:

        @pulse.kernel
        def kernel(a, b):
            m = call("mz", a, amp=0.1)
            get_drive_line(b)
            if m:
                print("in the arm")
                drive(get_drive_line(b), square(16, next(amps)))
                drive(get_drive_line(b), square(8, draws.random()))
            call("rz", b, phi=0.5)

    else:

        @pulse.kernel
        def kernel(a, b):
            m = call("mz", a, amp=0.1)
            if m:
                print("in the arm")
                drive(get_drive_line(b), square(16, next(amps)))
                drive(get_drive_line(b), square(8, draws.random()))
            call("rz", b, phi=0.5)

    return kernel, amps, draws


@pytest.mark.parametrize("policy", POLICIES)
def test_the_python_of_an_arm_that_first_fetches_a_line_runs_once(
    lengths,  # noqa: F811
    policy,
    capsys,
):
    a, b = lengths.qudits[0], lengths.qudits[1]
    texts = []
    for fetched_before in (False, True):
        kernel, amps, draws = _host_code_in_the_arm(fetched_before)
        texts.append(program(kernel, a, b, schedule=policy))
        assert capsys.readouterr().out == "in the arm\n"
        assert next(amps) == 0.5
        first = random.Random(7)
        first.random()
        assert draws.random() == first.random()
    assert texts[0] == texts[1]


@pulse.kernel
def rz_in_an_arm_that_returns(a, b):
    m = call("mz", a, amp=0.1)
    if m:
        call("rz", b, phi=0.5)
        return m
    call("rz", b, phi=0.5)
    return m


@pulse.kernel
def rz_in_an_arm_that_returns_fetched_before(a, b):
    m = call("mz", a, amp=0.1)
    get_drive_line(b)
    if m:
        call("rz", b, phi=0.5)
        return m
    call("rz", b, phi=0.5)
    return m


@pulse.kernel
def two_ifs_each_fetching_a_line(a, b, c):
    m = call("mz", a, amp=0.1)
    if m:
        call("rz", b, phi=0.5)
    n = call("mz", a, amp=0.1)
    if n:
        drive(get_drive_line(c), square(16, 0.1))
    call("rz", c, phi=0.5)
    call("rz", b, phi=0.5)


@pulse.kernel
def two_ifs_each_fetching_a_line_fetched_before(a, b, c):
    m = call("mz", a, amp=0.1)
    get_drive_line(b)
    if m:
        call("rz", b, phi=0.5)
    n = call("mz", a, amp=0.1)
    get_drive_line(c)
    if n:
        drive(get_drive_line(c), square(16, 0.1))
    call("rz", c, phi=0.5)
    call("rz", b, phi=0.5)


@pulse.kernel
def lines_of_two_qudits_in_nested_arms(a, b, c):
    m = call("mz", a, amp=0.1)
    n = call("mz", a, amp=0.1)
    if m:
        if n:
            call("rz", c, phi=0.5)
        else:
            call("rz", b, phi=0.5)
        drive(get_drive_line(c), square(16, 0.1))
    call("rz", b, phi=0.5)
    call("rz", c, phi=0.5)


@pulse.kernel
def lines_of_two_qudits_in_nested_arms_fetched_before(a, b, c):
    m = call("mz", a, amp=0.1)
    n = call("mz", a, amp=0.1)
    get_drive_line(c)
    get_drive_line(b)
    if m:
        if n:
            call("rz", c, phi=0.5)
        else:
            call("rz", b, phi=0.5)
        drive(get_drive_line(c), square(16, 0.1))
    call("rz", b, phi=0.5)
    call("rz", c, phi=0.5)


@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize(
    ("kernel", "fetched_before", "count", "more"),
    [
        (rz_in_an_arm_that_returns, rz_in_an_arm_that_returns_fetched_before, 2, 1),
        (two_ifs_each_fetching_a_line, two_ifs_each_fetching_a_line_fetched_before, 3, 0),
        (
            lines_of_two_qudits_in_nested_arms,
            lines_of_two_qudits_in_nested_arms_fetched_before,
            3,
            0,
        ),
    ],
)
def test_a_returning_arm_and_several_lines_moved_before_their_ifs(
    lengths,  # noqa: F811
    kernel,
    fetched_before,
    count,
    more,
    policy,
):
    """Two ifs one after the other, each first fetching another qudit's
    line in its arm, and two lines first fetched in nested arms, each
    fetched again after its if: moved before the outermost if, one fetch
    each. An arm that returns as it first fetches a line leaves the rest of
    the kernel as the if's other arm, so the line is fetched in each arm and
    never after the if: one fetch more (*more*), as on main. The schedule is
    the one of the kernel that fetches the lines before the ifs."""
    qudits = lengths.qudits[0:count]
    traced = [pulse.compile(k, schedule=policy).lower(*qudits) for k in (kernel, fetched_before)]
    assert traced[0].metrics.op_count == traced[1].metrics.op_count + more
    assert events(traced[0]) == events(traced[1])


@pulse.kernel
def idle_then_a_line_first_fetched_in_an_arm(a, b, c):
    """a idles from 40 to 3040 while c reads out; b's line is first
    fetched in an arm of the if on c's measurement."""
    la = get_drive_line(a)
    r = get_readout_line(c)
    drive(la, square(40, 0.1))
    sync(la, r)
    m = readout(r, square(3000, 0.01))
    sync(la, r)
    if m:
        drive(get_drive_line(b), square(40, 0.1))
    drive(la, square(40, 0.1))
    drive(get_drive_line(b), square(40, 0.1))


@pulse.kernel
def idle_then_a_line_fetched_before_the_if(a, b, c):
    la = get_drive_line(a)
    r = get_readout_line(c)
    drive(la, square(40, 0.1))
    sync(la, r)
    m = readout(r, square(3000, 0.01))
    sync(la, r)
    get_drive_line(b)
    if m:
        drive(get_drive_line(b), square(40, 0.1))
    drive(la, square(40, 0.1))
    drive(get_drive_line(b), square(40, 0.1))


@pulse.kernel
def flips(qudit, window):
    line = get_drive_line(qudit)
    drive(line, square(40, 0.1))
    wait(line, 196)
    drive(line, square(40, 0.1))


@pytest.mark.parametrize("schedule", ["asap", "alap"])
def test_idle_replacement_of_a_kernel_whose_arm_first_fetches_a_line(schedule):
    """The fill goes where the kernel that fetches the line before the if
    has it, and the programs are the same."""
    rule = pulse.IdleReplacement(flips, threshold=400, qudits=[Q[0]], align="start")
    idled = [
        pulse.compile(kernel, schedule=schedule).replace_idle(rule).lower(Q[0], Q[1], Q[2])
        for kernel in (
            idle_then_a_line_first_fetched_in_an_arm,
            idle_then_a_line_fetched_before_the_if,
        )
    ]
    assert [w.filled for w in idled[0].idle_windows] == [True]
    assert [(w.qudit, w.start, w.end, w.result) for w in idled[0].idle_windows] == [
        (w.qudit, w.start, w.end, w.result) for w in idled[1].idle_windows
    ]
    texts = [re.sub(r"^module @\w+", "module", low.mlir(), count=1) for low in idled]
    assert texts[0] == texts[1]
    assert events(idled[0]) == events(idled[1])


def rejected_in_the_arm(a, b):
    m = readout(get_readout_line(a), square(64, 0.1))
    if m:
        wave = gaussian(40, 0.1, 0.0)
        drive(get_drive_line(b), wave)
    drive(get_drive_line(b), square(16, 0.1))


def rejected_after_the_if(a, b):
    m = readout(get_readout_line(a), square(64, 0.1))
    if m:
        drive(get_drive_line(b), square(16, 0.1))
        drive(get_drive_line(b), square(16, 0.1))
    drive(get_drive_line(b), gaussian(40, 0.1, 0.0))


@pytest.mark.parametrize(
    ("function", "line"), [(rejected_in_the_arm, 3), (rejected_after_the_if, 5)]
)
def test_a_value_the_program_rejects_after_a_moved_fetch_names_its_line(function, line):
    """The record the module refuses, in the arm before the fetch or after
    the if, is found where the trace wrote it, before the fetch was moved:
    the error names the kernel's line."""
    with pytest.raises(CompilationError) as raised:
        pulse.kernel(function).lower(Q[0], Q[1])
    assert str(raised.value).startswith("gaussian sigma must be positive, got 0.0")
    first = inspect.getsourcelines(function)[1]
    note = "\n".join(getattr(raised.value, "__notes__", []))
    assert f"line {first + line}, in {function.__name__}" in note


@pulse.kernel
def coupling_line_in_an_arm_then_again(a, b):
    m = readout(get_readout_line(a), square(64, 0.1))
    if m:
        drive(get_coupling_line(a, b), square(16, 0.1))
    drive(get_coupling_line(a, b), square(16, 0.1))


@pulse.kernel
def coupling_line_fetched_before_the_if(a, b):
    m = readout(get_readout_line(a), square(64, 0.1))
    c = get_coupling_line(a, b)
    if m:
        drive(c, square(16, 0.1))
    drive(c, square(16, 0.1))


@pulse.kernel
def coupling_line_in_a_loop_in_an_arm(a, b):
    m = readout(get_readout_line(a), square(64, 0.1))
    if m:
        for _ in range(2):
            drive(get_coupling_line(a, b), square(16, 0.1))
    drive(get_coupling_line(a, b), square(16, 0.1))


@pulse.kernel
def coupling_line_before_a_loop_in_an_arm(a, b):
    m = readout(get_readout_line(a), square(64, 0.1))
    c = get_coupling_line(a, b)
    if m:
        for _ in range(2):
            drive(c, square(16, 0.1))
    drive(c, square(16, 0.1))


@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize(
    ("kernel", "fetched_before"),
    [
        (coupling_line_in_an_arm_then_again, coupling_line_fetched_before_the_if),
        (coupling_line_in_a_loop_in_an_arm, coupling_line_before_a_loop_in_an_arm),
    ],
)
def test_a_coupling_line_first_fetched_in_an_arm_is_fetched_before_the_if(
    kernel, fetched_before, policy
):
    assert program(kernel, *CS.qudits, schedule=policy) == program(
        fetched_before, *CS.qudits, schedule=policy
    )
    traced = [pulse.compile(k, schedule=policy).lower(*CS.qudits) for k in (kernel, fetched_before)]
    assert traced[0].metrics.op_count == traced[1].metrics.op_count


# A definition that fetches the coupling line of its two qudits and drives
# it at baseband (tests/_coupling_definition_cases.py).
CZ = Definition("cz", 2, [False, False], [(0, 1)], [(("c", 0), "bb", 0, 16, 0)], 1)
COUPLED = system_of(
    control_system_of(
        {"coupling": [((0, 1), 0.0, None)], "ddel": [0.0, 0.0, 0.0], "two": False, "limit": None}
    ),
    {"cz": CZ.text()},
)


@pulse.kernel
def cz_in_an_arm_then_cz(a, b):
    m = readout(get_readout_line(a), square(64, 0.1))
    if m:
        call("cz", a, b, p0=0.1)
    call("cz", a, b, p0=0.1)


@pulse.kernel
def cz_in_an_arm_then_cz_fetched_before(a, b):
    m = readout(get_readout_line(a), square(64, 0.1))
    get_coupling_line(a, b)
    if m:
        call("cz", a, b, p0=0.1)
    call("cz", a, b, p0=0.1)


@pytest.mark.parametrize("policy", POLICIES)
def test_a_definition_that_takes_a_coupling_line_in_an_arm_takes_it_from_before_the_if(policy):
    a, b = COUPLED.qudits[0], COUPLED.qudits[1]
    assert program(cz_in_an_arm_then_cz, a, b, schedule=policy) == program(
        cz_in_an_arm_then_cz_fetched_before, a, b, schedule=policy
    )
    counts = [
        pulse.compile(k, schedule=policy).lower(a, b).metrics.op_count
        for k in (cz_in_an_arm_then_cz, cz_in_an_arm_then_cz_fetched_before)
    ]
    assert counts[0] == counts[1]
    assert events(pulse.compile(cz_in_an_arm_then_cz, schedule=policy).lower(a, b))


def test_a_line_of_a_qudit_made_in_the_arm_fetched_again_after_the_if_is_refused():
    """A qudit made inside the if has no line before it: its line is not
    fetched before the if, and fetched again after the if it is refused. A
    kernel's qudits (its arguments, handles it reads, a named line's) are
    values made before any if, so the trace is stood in for here."""
    first_fetch = importlib.import_module("cudaq_pulse.kernel._arm_lines").first_fetch
    # The outermost if tests the value 5: a qudit made after it is made in the if.
    arm = {"cached": 0, "if": (SimpleNamespace(vid=5),), "mark": [2]}
    # The if's record: its header, then the value it tests.
    builder = SimpleNamespace(_regions=[arm], _arm_lines={}, _cur=9, _buf=[31 | 1 << 8, 5])
    emitter = SimpleNamespace(b=builder, _lines=SimpleNamespace(log=[]))
    made = SimpleNamespace(vid=7)
    emitter._lines.log.append(("get_drive_line", made))
    first_fetch(emitter, (7, "get_drive_line"), "get_drive_line")
    # Kept with the if it was fetched in; nothing is moved before it.
    kept = (((arm["mark"], False),), 0, emitter._lines.log[0], (9,), None)
    assert builder._arm_lines == {(7, "get_drive_line"): kept}
    builder._regions = []
    emitter._lines.log.append(("get_drive_line", made))
    with pytest.raises(CompilationError, match=REFUSED) as refused:
        first_fetch(emitter, (7, "get_drive_line"), "get_drive_line")
    assert refused.value.code == "unsupported_construct"


@pulse.kernel
def resets(qs):
    for q in qs:
        if readout(get_readout_line(q), square(64, 0.05)):
            drive(get_drive_line(q), square(16, 0.1))


@pulse.kernel
def resets_fetched_before(qs):
    for q in qs:
        m = readout(get_readout_line(q), square(64, 0.05))
        d = get_drive_line(q)
        if m:
            drive(d, square(16, 0.1))


def _module(low):
    return re.sub(r"^module @\w+", "module", low.mlir(), count=1)


def _as_written(monkeypatch, kernel, *args, **options):
    """The kernel lowered, every builder of its trace giving its records as
    the trace wrote them: no fetch is moved, as on main."""
    arm_lines = importlib.import_module("cudaq_pulse.kernel._arm_lines")
    packed = importlib.import_module("cudaq_pulse.kernel.packed_ir_builder")

    def moved(*args):
        raise AssertionError("a fetch was moved before an if")

    builders = []
    get_buffer = packed.PackedIRBuilder.get_buffer

    def given(self):
        builders.append(self)
        return get_buffer(self)

    with monkeypatch.context() as patched:
        patched.setattr(arm_lines, "_materialized", moved)
        patched.setattr(packed.PackedIRBuilder, "get_buffer", given)
        low = pulse.compile(kernel, **options).lower(*args)
    assert builders
    for builder in builders:
        assert not {"_splices", "get_buffer"} & set(vars(builder))
    return low


@pytest.mark.parametrize("schedule", ["asap", "alap"])
def test_active_resets_whose_lines_are_first_fetched_in_their_arms(schedule, monkeypatch):
    """Each drive line is used in its arm only: the module is the one the
    trace wrote, byte for byte main's, with the fetch in the arm."""
    low = _as_written(monkeypatch, resets, Q[0:4], schedule=schedule)
    assert events(low) == [
        event for q in range(4) for event in (("readout", q, 0, 64), ("drive", q, 64, 16))
    ]
    assert max(start + length for _, _, start, length in events(low)) == 80
    before = pulse.compile(resets_fetched_before, schedule=schedule).lower(Q[0:4])
    assert events(low) == events(before)
    assert low.metrics.op_count == before.metrics.op_count


@pulse.kernel
def a_line_first_fetched_in_both_arms(a, b):
    if readout(get_readout_line(a), square(64, 0.05)):
        drive(get_drive_line(b), square(16, 0.1))
    else:
        drive(get_drive_line(b), square(24, 0.1))


@pulse.kernel
def a_line_fetched_before_both_arms(a, b):
    m = readout(get_readout_line(a), square(64, 0.05))
    d = get_drive_line(b)
    if m:
        drive(d, square(16, 0.1))
    else:
        drive(d, square(24, 0.1))


def test_a_line_first_fetched_in_both_arms_and_used_there_keeps_both_fetches(monkeypatch):
    """Each arm's fetch is its own, as on main: nothing is moved."""
    low = _as_written(monkeypatch, a_line_first_fetched_in_both_arms, Q[0], Q[1])
    assert events(low) == [("readout", 0, 0, 64), ("drive", 1, 72, 16), ("drive", 1, 64, 24)]


@pulse.kernel
def a_line_first_fetched_in_an_arm_then_again(a, b):
    m = readout(get_readout_line(a), square(64, 0.05))
    if m:
        drive(get_drive_line(b), square(16, 0.1))
    drive(get_drive_line(b), square(24, 0.1))


@pulse.kernel
def a_line_fetched_before_an_arm_then_again(a, b):
    m = readout(get_readout_line(a), square(64, 0.05))
    d = get_drive_line(b)
    if m:
        drive(d, square(16, 0.1))
    drive(d, square(24, 0.1))


@pulse.kernel
def a_line_first_fetched_in_both_arms_then_again(a, b):
    m = readout(get_readout_line(a), square(64, 0.05))
    if m:
        drive(get_drive_line(b), square(16, 0.1))
    else:
        drive(get_drive_line(b), square(8, 0.1))
    drive(get_drive_line(b), square(24, 0.1))


@pulse.kernel
def a_line_fetched_before_both_arms_then_again(a, b):
    m = readout(get_readout_line(a), square(64, 0.05))
    d = get_drive_line(b)
    if m:
        drive(d, square(16, 0.1))
    else:
        drive(d, square(8, 0.1))
    drive(d, square(24, 0.1))


@pulse.kernel
def a_line_first_fetched_in_a_nested_arm_then_again(a, b):
    m = readout(get_readout_line(a), square(64, 0.05))
    if m:
        n = readout(get_readout_line(a), square(64, 0.05))
        if n:
            drive(get_drive_line(b), square(16, 0.1))
    drive(get_drive_line(b), square(24, 0.1))


@pulse.kernel
def a_line_fetched_before_a_nested_arm_then_again(a, b):
    m = readout(get_readout_line(a), square(64, 0.05))
    get_drive_line(b)
    if m:
        n = readout(get_readout_line(a), square(64, 0.05))
        if n:
            drive(get_drive_line(b), square(16, 0.1))
    drive(get_drive_line(b), square(24, 0.1))


AGAIN = [
    (a_line_first_fetched_in_an_arm_then_again, a_line_fetched_before_an_arm_then_again),
    (
        a_line_first_fetched_in_both_arms_then_again,
        a_line_fetched_before_both_arms_then_again,
    ),
    (
        a_line_first_fetched_in_a_nested_arm_then_again,
        a_line_fetched_before_a_nested_arm_then_again,
    ),
]


@pytest.mark.parametrize("schedule", ["asap", "alap"])
@pytest.mark.parametrize(("kernel", "fetched_before"), AGAIN, ids=[k.__name__ for k, _ in AGAIN])
def test_a_line_fetched_in_arms_and_again_after_the_if_is_fetched_before_it(
    kernel, fetched_before, schedule
):
    """In one arm, in both, or in an inner if of which only the outer one
    is followed by the second fetch: the module is the one of the kernel
    that fetches the line before the outer if, with one fetch of it."""
    low = pulse.compile(kernel, schedule=schedule).lower(Q[0], Q[1])
    before = pulse.compile(fetched_before, schedule=schedule).lower(Q[0], Q[1])
    assert _module(low) == _module(before)
    assert low.metrics.op_count == before.metrics.op_count
    assert events(low) == events(before)


# A line fetched again in an arm, after an if whose arm fetched it first,
# and again after the outer if: each fetch again is moved and moved once
# more, and the program is the kernel's that fetches the line before every
# if.
def _ifs_one_after_another(fetched_before):
    @pulse.kernel
    def a_line_fetched_in_arms_of_ifs_one_after_another(a, b):
        m = readout(get_readout_line(a), square(64, 0.05))
        n = readout(get_readout_line(a), square(64, 0.05))
        if fetched_before:
            get_drive_line(b)
        if m:
            if n:
                drive(get_drive_line(b), square(16, 0.1))
            else:
                drive(get_drive_line(b), square(8, 0.1))
        if not m:
            drive(get_drive_line(b), square(4, 0.1))
        else:
            drive(get_drive_line(b), square(12, 0.1))
        drive(get_drive_line(b), square(24, 0.1))

    return a_line_fetched_in_arms_of_ifs_one_after_another


def _again_after_an_inner_if(fetched_before):
    @pulse.kernel
    def a_line_fetched_again_in_an_arm_after_an_inner_if(a, b):
        m = readout(get_readout_line(a), square(64, 0.05))
        n = readout(get_readout_line(a), square(64, 0.05))
        if fetched_before:
            get_drive_line(b)
        if m:
            drive(get_drive_line(b), square(16, 0.1))
        else:
            if n:
                drive(get_drive_line(b), square(16, 0.1))
            if not n:
                drive(get_drive_line(b), square(8, 0.1))
            else:
                drive(get_drive_line(b), square(4, 0.1))
        drive(get_drive_line(b), square(24, 0.1))

    return a_line_fetched_again_in_an_arm_after_an_inner_if


def _arms_of_an_unrolled_loop(fetched_before):
    @pulse.kernel
    def a_line_fetched_in_arms_of_an_unrolled_loop(a, b):
        m = readout(get_readout_line(a), square(64, 0.05))
        n = readout(get_readout_line(a), square(64, 0.05))
        if fetched_before:
            get_drive_line(b)
        if m:
            drive(get_drive_line(b), square(8, 0.1))
        else:
            for _ in range(2):
                if not n:
                    drive(get_drive_line(b), square(16, 0.1))
                    wait(get_readout_line(a), 8)
        drive(get_drive_line(b), square(16, 0.1))

    return a_line_fetched_in_arms_of_an_unrolled_loop


@pytest.mark.parametrize("schedule", ["asap", "alap"])
@pytest.mark.parametrize(
    "kernel", [_ifs_one_after_another, _again_after_an_inner_if, _arms_of_an_unrolled_loop]
)
def test_a_line_fetched_again_in_arms_of_later_ifs_is_fetched_before_the_first(kernel, schedule):
    low, before = (
        pulse.compile(kernel(fetched_before), schedule=schedule).lower(Q[0], Q[1])
        for fetched_before in (False, True)
    )
    assert _module(low) == _module(before)
    assert low.metrics.op_count == before.metrics.op_count


@pulse.kernel
def a_line_first_fetched_in_an_arm_in_a_kept_loop(a, b):
    for _ in range(3):
        m = readout(get_readout_line(a), square(64, 0.05))
        if m:
            drive(get_drive_line(b), square(16, 0.1))
        drive(get_drive_line(b), square(24, 0.1))


@pulse.kernel
def a_line_fetched_before_a_kept_loop(a, b):
    d = get_drive_line(b)
    for _ in range(3):
        m = readout(get_readout_line(a), square(64, 0.05))
        if m:
            drive(d, square(16, 0.1))
        drive(d, square(24, 0.1))


def test_a_line_fetched_in_an_arm_and_again_in_a_kept_loop_is_fetched_before_the_loop(
    monkeypatch,
):
    """The loop is kept and fetches its body's lines once, before it, as on
    main: nothing is moved, and the schedule is the one of the kernel that
    fetches the line before the loop."""
    low = _as_written(monkeypatch, a_line_first_fetched_in_an_arm_in_a_kept_loop, Q[0], Q[1])
    before = pulse.compile(a_line_fetched_before_a_kept_loop).lower(Q[0], Q[1])
    assert events(low) == events(before)
    assert low.metrics.op_count == before.metrics.op_count


def _loops_holding_bits(fetched_before):
    # Each qudit's loop rebinds a bit held by a second name too (the truth
    # of a condition on a classical call's answer), so the tracer traces
    # the body once as it is and undoes it (kernel/_loop_bits.py); the
    # drive line is first fetched in the arm and again after the if.
    if fetched_before:

        @pulse.kernel
        def kernel(qs):
            for q in qs:
                nx = not (five.submit().result() == 5)
                x = not nx
                y = x
                for _ in range(3):
                    nx = not (five.submit().result() == 5)
                    x = not nx
                    get_drive_line(q)
                    if y:
                        drive(get_drive_line(q), square(40, 0.12))
                    drive(get_drive_line(q), square(8, 0.12))

    else:

        @pulse.kernel
        def kernel(qs):
            for q in qs:
                nx = not (five.submit().result() == 5)
                x = not nx
                y = x
                for _ in range(3):
                    nx = not (five.submit().result() == 5)
                    x = not nx
                    if y:
                        drive(get_drive_line(q), square(40, 0.12))
                    drive(get_drive_line(q), square(8, 0.12))

    return kernel


def test_loops_that_hold_bits_and_move_fetches_keep_the_rollback_short(monkeypatch):
    """Every loop puts its rollback over the builder's and back, and every
    fetch moved before an if needs one that drops it: the one already under
    the builder's serves, so the chain of rollbacks does not grow with the
    loops. Each loop is kept, and the program is the kernel's that fetches
    the line before the if."""
    packed = importlib.import_module("cudaq_pulse.kernel.packed_ir_builder")
    rollback = packed.PackedIRBuilder.rollback
    depths: list[int] = []

    def measured(self, checkpoint):
        frame, depth = sys._getframe(), 0
        while frame is not None:
            frame, depth = frame.f_back, depth + 1
        depths.append(depth)
        return rollback(self, checkpoint)

    monkeypatch.setattr(packed.PackedIRBuilder, "rollback", measured)
    deepest = []
    for n in (4, 300):
        qs = ladder_target(n).qudits
        depths.clear()
        pulse.compile(_loops_holding_bits(False)).lower(qs[0:n])
        deepest.append(max(depths))
    assert deepest[0] == deepest[1]
    qs = ladder_target(4).qudits[0:4]
    moved, before = (pulse.compile(_loops_holding_bits(b)).lower(qs) for b in (False, True))
    assert _module(moved) == _module(before)


@pulse.kernel
def uncoupled_in_an_arm(a, b):
    m = readout(get_readout_line(a), square(64, 0.1))
    if m:
        drive(get_coupling_line(a, b), square(16, 0.1))


def test_a_fetch_refused_after_it_was_kept_moves_nothing_later():
    """The coupling line of two qudits that are not coupled, first fetched
    in an arm, is refused after the arm's fetch was kept. The error is
    caught; what it left moves none of a later trace's fetches, each of
    which is taken as its channel is added."""
    arm_lines = importlib.import_module("cudaq_pulse.kernel._arm_lines")
    with pytest.raises(CompilationError, match="are not coupled"):
        pulse.compile(uncoupled_in_an_arm).lower(Q[0], Q[5])
    left = {id(moving[0]) for moving in arm_lines._MOVING.values()}
    low = pulse.compile(a_line_first_fetched_in_an_arm_then_again).lower(Q[0], Q[1])
    assert {id(moving[0]) for moving in arm_lines._MOVING.values()} <= left
    before = pulse.compile(a_line_fetched_before_an_arm_then_again).lower(Q[0], Q[1])
    assert _module(low) == _module(before)


@pulse.kernel
def a_coupling_line_first_fetched_in_an_arm_in_a_kept_loop(a, b):
    for _ in range(3):
        m = readout(get_readout_line(a), square(64, 0.1))
        if m:
            drive(get_coupling_line(a, b), square(16, 0.1))
    drive(get_coupling_line(a, b), square(8, 0.1))


@pulse.kernel
def a_coupling_line_fetched_before_a_kept_loop(a, b):
    get_coupling_line(a, b)
    for _ in range(3):
        m = readout(get_readout_line(a), square(64, 0.1))
        if m:
            drive(get_coupling_line(a, b), square(16, 0.1))
    drive(get_coupling_line(a, b), square(8, 0.1))


@pulse.kernel
def a_coupling_line_first_fetched_in_a_kept_loop_in_an_arm(a, b):
    m = readout(get_readout_line(a), square(64, 0.1))
    if m:
        for _ in range(3):
            n = readout(get_readout_line(a), square(64, 0.1))
            if n:
                drive(get_coupling_line(a, b), square(40, 0.12))
    drive(get_coupling_line(a, b), square(8, 0.12))


@pulse.kernel
def a_coupling_line_fetched_before_a_kept_loop_in_an_arm(a, b):
    m = readout(get_readout_line(a), square(64, 0.1))
    get_coupling_line(a, b)
    if m:
        for _ in range(3):
            n = readout(get_readout_line(a), square(64, 0.1))
            if n:
                drive(get_coupling_line(a, b), square(40, 0.12))
    drive(get_coupling_line(a, b), square(8, 0.12))


@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize(
    ("kernel", "fetched_before"),
    [
        (
            a_coupling_line_first_fetched_in_an_arm_in_a_kept_loop,
            a_coupling_line_fetched_before_a_kept_loop,
        ),
        (
            a_coupling_line_first_fetched_in_a_kept_loop_in_an_arm,
            a_coupling_line_fetched_before_a_kept_loop_in_an_arm,
        ),
    ],
)
def test_a_coupling_line_first_fetched_in_an_arm_in_a_kept_loop_and_again_after_it(
    kernel, fetched_before, policy
):
    """The loop's body traced as it is and undone takes the coupling line's
    fetch back, and the fetch after the loop is not refused; the schedule
    is the one of the kernel that fetches the line before."""
    low, before = (
        pulse.compile(k, schedule=policy).lower(*CS.qudits) for k in (kernel, fetched_before)
    )
    assert events(low) == events(before)


@pulse.kernel
def a_line_fetched_again_in_arms_of_ifs_inside_an_if(a, b):
    m1 = readout(get_readout_line(a), square(64, 0.1))
    if m1:
        m2 = readout(get_readout_line(a), square(64, 0.1))
        if m2:
            m3 = readout(get_readout_line(a), square(64, 0.1))
            if m3:
                drive(get_drive_line(b), square(16, 0.1))
        m4 = readout(get_readout_line(a), square(64, 0.1))
        if m4:
            m5 = readout(get_readout_line(a), square(64, 0.1))
            if m5:
                drive(get_drive_line(b), square(16, 0.1))
            drive(get_drive_line(b), square(24, 0.1))
    drive(get_drive_line(b), square(8, 0.1))


@pulse.kernel
def a_line_fetched_before_ifs_inside_an_if(a, b):
    m1 = readout(get_readout_line(a), square(64, 0.1))
    get_drive_line(b)
    if m1:
        m2 = readout(get_readout_line(a), square(64, 0.1))
        if m2:
            m3 = readout(get_readout_line(a), square(64, 0.1))
            if m3:
                drive(get_drive_line(b), square(16, 0.1))
        m4 = readout(get_readout_line(a), square(64, 0.1))
        if m4:
            m5 = readout(get_readout_line(a), square(64, 0.1))
            if m5:
                drive(get_drive_line(b), square(16, 0.1))
            drive(get_drive_line(b), square(24, 0.1))
    drive(get_drive_line(b), square(8, 0.1))


@pytest.mark.parametrize("policy", POLICIES)
def test_fetches_again_inside_an_if_keep_what_the_outer_fetch_again_needs(policy):
    """The fetch in the second inner if's arm takes the first inner if's
    results while the outer if is open: the fetches inside the outer if
    stay kept, so that the fetch after it takes the outer if's results."""
    low, before = (
        pulse.compile(k, schedule=policy).lower(Q[0], Q[1])
        for k in (
            a_line_fetched_again_in_arms_of_ifs_inside_an_if,
            a_line_fetched_before_ifs_inside_an_if,
        )
    )
    assert events(low) == events(before)
    assert low.metrics.op_count == before.metrics.op_count


def _fetched_in_an_arm_then_again(a, b):
    m = readout(get_readout_line(a), square(64, 0.05))
    if m:
        drive(get_drive_line(b), square(16, 0.1))
    drive(get_drive_line(b), square(24, 0.1))


def test_kernels_whose_fetches_move_compile_in_several_threads_at_once():
    """What a fetch being written leaves for its channel is kept per tracer:
    threads tracing at once, some fetches refused, each get their own."""
    reference = _module(pulse.compile(a_line_fetched_before_an_arm_then_again).lower(Q[0], Q[1]))
    errors: list[BaseException] = []
    modules: list[str] = []
    lock = threading.Lock()

    def work(i):
        for j in range(24):
            try:
                if (i + j) % 3 == 0:
                    with pytest.raises(CompilationError):
                        pulse.compile(uncoupled_in_an_arm).lower(Q[0], Q[5])
                else:
                    # A kernel of its own each time, which no cache serves.
                    kernel = pulse.kernel(_fetched_in_an_arm_then_again)
                    text = _module(pulse.compile(kernel).lower(Q[0], Q[1]))
                    with lock:
                        modules.append(text)
            except BaseException as error:  # noqa: BLE001
                with lock:
                    errors.append(error)

    interval = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)
    try:
        threads = [threading.Thread(target=work, args=(i,)) for i in range(8)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
    finally:
        sys.setswitchinterval(interval)
    assert errors == []
    assert modules and set(modules) == {reference}


# A coupling line first fetched in an arm in a kept loop (each shape, and
# the same kernel with the line fetched before the loop).
@pulse.kernel
def coupling_again_after_the_loop(a, b, n):
    for _ in range(n):
        m = readout(get_readout_line(a), square(64, 0.1))
        if m:
            drive(get_coupling_line(a, b), square(16, 0.1))
    drive(get_coupling_line(a, b), square(8, 0.1))


@pulse.kernel
def coupling_again_after_the_loop_before(a, b, n):
    get_coupling_line(a, b)
    for _ in range(n):
        m = readout(get_readout_line(a), square(64, 0.1))
        if m:
            drive(get_coupling_line(a, b), square(16, 0.1))
    drive(get_coupling_line(a, b), square(8, 0.1))


@pulse.kernel
def coupling_again_in_the_body(a, b, n):
    for _ in range(n):
        m = readout(get_readout_line(a), square(64, 0.1))
        if m:
            drive(get_coupling_line(a, b), square(16, 0.1))
        drive(get_coupling_line(a, b), square(8, 0.1))


@pulse.kernel
def coupling_again_in_the_body_before(a, b, n):
    get_coupling_line(a, b)
    for _ in range(n):
        m = readout(get_readout_line(a), square(64, 0.1))
        if m:
            drive(get_coupling_line(a, b), square(16, 0.1))
        drive(get_coupling_line(a, b), square(8, 0.1))


@pulse.kernel
def coupling_and_drive_in_the_arm(a, b, n):
    for _ in range(n):
        m = readout(get_readout_line(a), square(64, 0.1))
        if m:
            drive(get_coupling_line(a, b), square(16, 0.1))
            drive(get_drive_line(b), square(16, 0.1))
        drive(get_drive_line(b), square(8, 0.1))
    drive(get_coupling_line(a, b), square(8, 0.1))


@pulse.kernel
def coupling_and_drive_in_the_arm_before(a, b, n):
    get_coupling_line(a, b)
    for _ in range(n):
        m = readout(get_readout_line(a), square(64, 0.1))
        if m:
            drive(get_coupling_line(a, b), square(16, 0.1))
            drive(get_drive_line(b), square(16, 0.1))
        drive(get_drive_line(b), square(8, 0.1))
    drive(get_coupling_line(a, b), square(8, 0.1))


@pulse.kernel
def coupling_in_the_arm_only(a, b, n):
    for _ in range(n):
        m = readout(get_readout_line(a), square(64, 0.1))
        if m:
            drive(get_coupling_line(a, b), square(16, 0.1))


@pulse.kernel
def coupling_in_the_arm_only_before(a, b, n):
    get_coupling_line(a, b)
    for _ in range(n):
        m = readout(get_readout_line(a), square(64, 0.1))
        if m:
            drive(get_coupling_line(a, b), square(16, 0.1))


@pulse.kernel
def coupling_in_a_nested_arm(a, b, n):
    for _ in range(n):
        m = readout(get_readout_line(a), square(64, 0.1))
        if m:
            k = readout(get_readout_line(a), square(64, 0.1))
            if k:
                drive(get_coupling_line(a, b), square(16, 0.1))
            drive(get_coupling_line(a, b), square(8, 0.1))
    drive(get_coupling_line(a, b), square(8, 0.1))


@pulse.kernel
def coupling_in_a_nested_arm_before(a, b, n):
    get_coupling_line(a, b)
    for _ in range(n):
        m = readout(get_readout_line(a), square(64, 0.1))
        if m:
            k = readout(get_readout_line(a), square(64, 0.1))
            if k:
                drive(get_coupling_line(a, b), square(16, 0.1))
            drive(get_coupling_line(a, b), square(8, 0.1))
    drive(get_coupling_line(a, b), square(8, 0.1))


@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize(
    ("kernel", "fetched_before"),
    [
        (coupling_again_after_the_loop, coupling_again_after_the_loop_before),
        (coupling_again_in_the_body, coupling_again_in_the_body_before),
        (coupling_and_drive_in_the_arm, coupling_and_drive_in_the_arm_before),
        (coupling_in_the_arm_only, coupling_in_the_arm_only_before),
        (coupling_in_a_nested_arm, coupling_in_a_nested_arm_before),
    ],
)
def test_a_kept_loop_around_a_coupling_line_first_fetched_in_an_arm_stays_kept(
    kernel, fetched_before, policy
):
    """The loop is kept and fetches the line once, before it, as it does a
    drive line: its ops do not grow with its rounds, and its schedule is
    the one of the kernel that fetches the line before the loop."""
    a, b = CS.qudits
    lows = [pulse.compile(kernel, schedule=policy).lower(a, b, n) for n in (3, 40)]
    assert lows[0].metrics.op_count == lows[1].metrics.op_count
    for n, low in zip((3, 40), lows, strict=True):
        assert events(low) == events(pulse.compile(fetched_before, schedule=policy).lower(a, b, n))


@pulse.kernel
def a_line_fetched_in_a_nested_if_then_in_the_other_arm(a, b):
    m0 = readout(get_readout_line(a), square(64, 0.1))
    if m0:
        m1 = readout(get_readout_line(a), square(64, 0.1))
        if m1:
            drive(get_drive_line(b), square(8, 0.1))
    else:
        drive(get_drive_line(b), square(16, 0.1))
    drive(get_drive_line(b), square(24, 0.1))


@pulse.kernel
def a_line_fetched_before_a_nested_if_and_the_other_arm(a, b):
    m0 = readout(get_readout_line(a), square(64, 0.1))
    get_drive_line(b)
    if m0:
        m1 = readout(get_readout_line(a), square(64, 0.1))
        if m1:
            drive(get_drive_line(b), square(8, 0.1))
    else:
        drive(get_drive_line(b), square(16, 0.1))
    drive(get_drive_line(b), square(24, 0.1))


@pulse.kernel
def a_line_fetched_in_an_arm_then_in_a_loop(a, b, n):
    m0 = readout(get_readout_line(a), square(64, 0.1))
    if m0:
        drive(get_drive_line(b), square(16, 0.1))
    for _ in range(n):
        m = readout(get_readout_line(a), square(64, 0.1))
        if m:
            drive(get_drive_line(b), square(8, 0.1))
        drive(get_drive_line(b), square(8, 0.1))


@pulse.kernel
def a_line_fetched_before_an_arm_and_a_loop(a, b, n):
    m0 = readout(get_readout_line(a), square(64, 0.1))
    get_drive_line(b)
    if m0:
        drive(get_drive_line(b), square(16, 0.1))
    for _ in range(n):
        m = readout(get_readout_line(a), square(64, 0.1))
        if m:
            drive(get_drive_line(b), square(8, 0.1))
        drive(get_drive_line(b), square(8, 0.1))


@pytest.mark.parametrize("policy", POLICIES)
def test_a_line_fetched_in_an_if_in_one_arm_then_in_the_other_arm(policy):
    """The fetch in the other arm of the outer if takes the values of the
    first, as a fetch in the other arm of the same if does; fetched again
    after the outer if, the line is fetched before it."""
    low, before = (
        pulse.compile(k, schedule=policy).lower(Q[0], Q[1])
        for k in (
            a_line_fetched_in_a_nested_if_then_in_the_other_arm,
            a_line_fetched_before_a_nested_if_and_the_other_arm,
        )
    )
    assert events(low) == events(before)
    assert low.metrics.op_count == before.metrics.op_count


@pytest.mark.parametrize("policy", POLICIES)
def test_a_line_fetched_in_an_arm_then_in_a_loop_after_the_if(policy):
    """The loop's body, traced to be undone, fetches the line as its own;
    the loop is kept and fetches it before it, which takes the if's
    results: its ops do not grow with its rounds."""
    lows = [
        pulse.compile(a_line_fetched_in_an_arm_then_in_a_loop, schedule=policy).lower(Q[0], Q[1], n)
        for n in (3, 40)
    ]
    assert lows[0].metrics.op_count == lows[1].metrics.op_count
    before = pulse.compile(a_line_fetched_before_an_arm_and_a_loop, schedule=policy)
    for n, low in zip((3, 40), lows, strict=True):
        assert events(low) == events(before.lower(Q[0], Q[1], n))
        assert low.metrics.op_count == before.lower(Q[0], Q[1], n).metrics.op_count


def _many_lines_in_one_if(count):
    # The drive lines of *count* qudits first fetched in one if's arm, then
    # each fetched again after it.
    @pulse.kernel
    def kernel(a, qs):
        m = readout(get_readout_line(a), square(64, 0.1))
        if m:
            for q in qs:
                drive(get_drive_line(q), square(16, 0.1))
        for q in qs:
            drive(get_drive_line(q), square(8, 0.1))

    return kernel


def test_lines_fetched_again_after_one_if_are_moved_in_time_linear_in_their_count(monkeypatch):
    """The if is scanned once, and each line's yields are added to its end
    record, not written again with every line's: the records read grow as
    the lines do."""
    arm_lines = importlib.import_module("cudaq_pulse.kernel._arm_lines")
    length = arm_lines._length
    read = [0]

    def counted(buf, at):
        read[0] += 1
        return length(buf, at)

    monkeypatch.setattr(arm_lines, "_length", counted)
    reads = []
    for count in (40, 160):
        qs = ladder_target(count + 1).qudits
        read[0] = 0
        pulse.compile(_many_lines_in_one_if(count)).lower(qs[0], qs[1 : count + 1])
        reads.append(read[0])
    # Four times the lines: four times the reads, not sixteen.
    assert reads[1] < 6 * reads[0]


@pulse.kernel
def a_tone_changed_in_an_arm_then_a_wait(a, b):
    m = readout(get_readout_line(a), square(64, 0.1))
    if m:
        shift_phase(get_drive_line(b).tone, 0.5)
    wait(get_drive_line(b), 8)


@pulse.kernel
def a_tone_changed_in_an_arm_then_a_wait_fetched_before(a, b):
    m = readout(get_readout_line(a), square(64, 0.1))
    get_drive_line(b)
    if m:
        shift_phase(get_drive_line(b).tone, 0.5)
    wait(get_drive_line(b), 8)


@pulse.kernel
def tones_changed_in_nested_and_else_arms_then_a_sync(a, b):
    m = readout(get_readout_line(a), square(64, 0.1))
    if m:
        n = readout(get_readout_line(a), square(64, 0.1))
        if n:
            shift_phase(get_drive_line(b).tone, 0.5)
    else:
        shift_frequency(get_drive_line(b).tone, 1e6)
    sync(get_drive_line(b), get_drive_line(a))
    drive(get_drive_line(b), square(8, 0.1))


@pulse.kernel
def tones_changed_in_nested_and_else_arms_then_a_sync_fetched_before(a, b):
    m = readout(get_readout_line(a), square(64, 0.1))
    get_drive_line(b)
    if m:
        n = readout(get_readout_line(a), square(64, 0.1))
        if n:
            shift_phase(get_drive_line(b).tone, 0.5)
    else:
        shift_frequency(get_drive_line(b).tone, 1e6)
    sync(get_drive_line(b), get_drive_line(a))
    drive(get_drive_line(b), square(8, 0.1))


@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize(
    ("kernel", "fetched_before"),
    [
        (a_tone_changed_in_an_arm_then_a_wait, a_tone_changed_in_an_arm_then_a_wait_fetched_before),
        (
            tones_changed_in_nested_and_else_arms_then_a_sync,
            tones_changed_in_nested_and_else_arms_then_a_sync_fetched_before,
        ),
    ],
)
def test_an_arm_that_changes_only_a_tone_yields_only_the_tone(kernel, fetched_before, policy):
    """The line goes through the if as it was: the if yields the tone the
    arm changed, and what uses the line alone after the if does not wait
    for the if's answer."""
    low, before = (
        pulse.compile(k, schedule=policy).lower(Q[0], Q[1]) for k in (kernel, fetched_before)
    )
    assert _module(low) == _module(before)
    assert events(low) == events(before)


@pulse.kernel
def a_coupling_line_in_one_arm_and_a_loop_in_the_other(a, b, n):
    m = readout(get_readout_line(a), square(64, 0.1))
    if m:
        drive(get_coupling_line(a, b), square(16, 0.1))
    else:
        for _ in range(n):
            drive(get_coupling_line(a, b), square(8, 0.1))
            drive(get_drive_line(b), square(8, 0.1))


@pulse.kernel
def a_coupling_line_in_one_arm_and_a_loop_in_the_other_fetched_before(a, b, n):
    m = readout(get_readout_line(a), square(64, 0.1))
    get_coupling_line(a, b)
    if m:
        drive(get_coupling_line(a, b), square(16, 0.1))
    else:
        for _ in range(n):
            drive(get_coupling_line(a, b), square(8, 0.1))
            drive(get_drive_line(b), square(8, 0.1))


@pulse.kernel
def a_coupling_line_in_one_arm_and_a_loop_in_the_other_then_again(a, b, n):
    m0 = readout(get_readout_line(a), square(64, 0.1))
    if m0:
        drive(get_coupling_line(a, b), square(8, 0.1))
    else:
        for _ in range(n):
            drive(get_coupling_line(a, b), square(8, 0.1))
    drive(get_coupling_line(a, b), square(16, 0.1))


@pulse.kernel
def a_coupling_line_before_one_arm_and_a_loop_in_the_other_then_again(a, b, n):
    m0 = readout(get_readout_line(a), square(64, 0.1))
    get_coupling_line(a, b)
    if m0:
        drive(get_coupling_line(a, b), square(8, 0.1))
    else:
        for _ in range(n):
            drive(get_coupling_line(a, b), square(8, 0.1))
    drive(get_coupling_line(a, b), square(16, 0.1))


@pytest.mark.parametrize(
    ("kernel", "fetched_before"),
    [
        (
            a_coupling_line_in_one_arm_and_a_loop_in_the_other,
            a_coupling_line_in_one_arm_and_a_loop_in_the_other_fetched_before,
        ),
        (
            a_coupling_line_in_one_arm_and_a_loop_in_the_other_then_again,
            a_coupling_line_before_one_arm_and_a_loop_in_the_other_then_again,
        ),
    ],
)
def test_a_coupling_line_fetched_in_one_arm_keeps_a_loop_in_the_other_arm_kept(
    kernel, fetched_before
):
    """The loop in the other arm fetches the line before it, as for a drive
    line: its ops do not grow with its rounds, and its schedule is the one
    of the kernel that fetches the line before the if."""
    a, b = CS.qudits
    lows = [pulse.compile(kernel).lower(a, b, n) for n in (3, 10_000)]
    assert lows[0].metrics.op_count == lows[1].metrics.op_count
    assert events(lows[0]) == events(pulse.compile(fetched_before).lower(a, b, 3))
