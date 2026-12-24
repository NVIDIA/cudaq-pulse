# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Inside an arm of an if on a measurement result the result is known: a
test of it there is the jump Python takes, so an if on several results, an
if/elif chain on them and a condition kept in a value test a result once on
each path of outcomes, and an arm no outcome reaches is not traced."""

from __future__ import annotations

import itertools
import json
import math
import re
import subprocess
import sys

import cudaq_pulse as pulse
import numpy as np
import pytest
from cudaq_pulse._programs import _schedule_args
from cudaq_pulse.kernel import _conditions, _kept, _settled
from cudaq_pulse.kernel._bytecode_normalize import (
    CALL,
    JUMP_IF_FALSE,
    LOAD_CONST,
    LOAD_FAST,
    LOAD_GLOBAL,
    POP_TOP,
    RETURN,
    decode,
)
from cudaq_pulse.kernel._emitter import PulseIREmitter, _Lines
from cudaq_pulse.kernel._settled import _leaves_value
from cudaq_pulse.kernel.ir_builder import CompilationError, IRValue
from cudaq_pulse.quantum_systems import PhysicalQudit

PI_AMP = math.pi / 20  # square(40, PI_AMP) is a pi pulse

_DEVICE = pulse.quantum_system(
    name="three",
    qudits={i: PhysicalQudit(i, 5e9 + 1e8 * i, 0.0, 0.0, anharmonicity_hz=-2e8) for i in range(3)},
)


def _source(n: int, body: str, helper: str = "") -> tuple[str, str]:
    """A kernel that reads qudit 0 out *n* times (m0, m1, ...) and runs
    *body*, and the same body as a plain function of the n outcomes."""
    names = [f"m{i}" for i in range(n)]
    kernel = (
        helper + "def k(q):\n"
        "    d = get_drive_line(q)\n"
        "    r = get_readout_line(q)\n"
        + "".join(f"    {name} = readout(r, square(200, 0.05))\n" for name in names)
        + "    sync(d, r)\n"
        + body
    )
    plain = helper + "def plain(outcomes):\n    " + ", ".join(names) + ", = outcomes\n" + body
    return kernel, plain


def _lower(n: int, body: str, helper: str = "", **options: object) -> pulse.ScheduledKernel:
    scope: dict[str, object] = dict(options.pop("scope", {}))  # type: ignore[call-overload]
    exec(compile(_source(n, body, helper)[0], "<settled tests>", "exec"), scope)  # noqa: S102
    kernel = pulse.kernel(scope["k"])
    return pulse.compile(kernel, quantum_system=_DEVICE, **options).lower(_DEVICE.qudits[0])


def _ifs(low: pulse.ScheduledKernel) -> int:
    return low.mlir().count("scf.if")


def _drives(low: pulse.ScheduledKernel) -> list[dict]:
    return [e for e in low.export_to_controller()["events"] if e["kind"] == "drive"]


def _driven(low: pulse.ScheduledKernel, n: int) -> dict[tuple[bool, ...], list[float]]:
    """The amplitudes of the drives that run, for each combination of the
    n outcomes, from the export's conditions."""
    events = low.export_to_controller()["events"]
    readouts = [e["index"] for e in events if e["kind"] == "readout"]
    assert len(readouts) == n
    position = {index: i for i, index in enumerate(readouts)}
    drives = [e for e in events if e["kind"] == "drive"]
    for event in drives:
        assert all(c["test"] == "is_set" and len(c["readouts"]) == 1 for c in event["conditions"])
    return {
        outcome: sorted(
            round(e["amplitude"]["re"], 6)
            for e in drives
            for _ in range(e["duration_cycles"] // 40)
            if all(outcome[position[c["readouts"][0]]] == c["arm"] for c in e["conditions"])
        )
        for outcome in itertools.product((False, True), repeat=n)
    }


def _python(
    n: int, body: str, helper: str = "", scope: dict[str, object] | None = None
) -> dict[tuple[bool, ...], list[float]]:
    """What *body* drives for each combination of outcomes, run as Python."""
    driven: list[float] = []
    names = {
        "drive": lambda line, waveform: driven.append(waveform),
        "square": lambda duration, amplitude: round(amplitude, 6),
        "d": None,
        **(scope or {}),
    }
    exec(compile(_source(n, body, helper)[1], "<plain>", "exec"), names)  # noqa: S102
    truth = {}
    for outcome in itertools.product((False, True), repeat=n):
        driven.clear()
        names["plain"](outcome)  # type: ignore[operator]
        truth[outcome] = sorted(driven)
    return truth


def _exactly_one(names: list[str]) -> str:
    if len(names) == 1:
        return names[0]
    head, rest = names[0], names[1:]
    none = " and ".join(f"(not {name})" for name in rest)
    return f"(({head} and ({none})) or ((not {head}) and {_exactly_one(rest)}))"


def _drive(k: int, pad: str = "        ") -> str:
    return f"{pad}drive(d, square(40, {0.1 + 0.01 * k:.2f}))\n"


# ── Ifs and chains on results ────────────────────────────────────────


@pytest.mark.parametrize("n", [pytest.param(3, marks=pytest.mark.level0), 4, 6, 9])
def test_exactly_one_of_n_results_drives_once_for_each_result(n):
    names = [f"m{i}" for i in range(n)]
    body = f"    if {_exactly_one(names)}:\n" + _drive(1)
    low = _lower(n, body)
    # The ifs of the same test written as nested ifs on one result at a time.
    assert _ifs(low) == n * (n + 1) // 2
    drives = _drives(low)
    assert len(drives) == n
    assert all(sum(c["arm"] for c in e["conditions"]) == 1 for e in drives)
    assert _driven(low, n) == _python(n, body)


def _chain(n: int, arms: int = 8, last: str = "") -> str:
    """An arm for each of the first *arms* outcomes of the first three of
    *n* results; *last* in place of the last arm's test."""
    body = ""
    for arm in range(arms):
        tests = [f"m{i}" if (arm >> i) & 1 else f"(not m{i})" for i in range(3)]
        if n == 4:
            tests.append("m3" if arm & 1 else "(not m3)")
        head = f"{'elif' if arm else 'if'} {' and '.join(tests)}:"
        body += f"    {last if last and arm == arms - 1 else head}\n" + _drive(arm)
    return body


@pytest.mark.parametrize(("n", "ifs"), [pytest.param(3, 7, marks=pytest.mark.level0), (4, 15)])
def test_an_elif_chain_tests_each_result_once_on_the_way_to_an_arm(n, ifs):
    body = _chain(n)
    low = _lower(n, body)
    assert _ifs(low) == ifs
    drives = _drives(low)
    assert len(drives) == 8
    for event in drives:
        tested = [c["readouts"][0] for c in event["conditions"]]
        assert len(tested) == len(set(tested)) == n
    assert _driven(low, n) == _python(n, body)


def test_a_chain_with_an_else_arm_has_the_ifs_of_the_chain_without():
    body = _chain(3, last="else:")
    low = _lower(3, body)
    assert _ifs(low) == 7 and len(_drives(low)) == 8
    assert _driven(low, 3) == _python(3, body)


def test_separate_ifs_on_the_same_results_settle_nothing_for_each_other():
    # Each if is outside the arms of the others: 3 tests each, as written.
    body = "".join(
        f"    if {' and '.join(f'm{i}' if (k >> i) & 1 else f'(not m{i})' for i in range(3))}:\n"
        + _drive(k)
        for k in range(8)
    )
    low = _lower(3, body)
    assert _ifs(low) == 24
    assert _driven(low, 3) == _python(3, body)


def _equal(a: str, b: str) -> str:
    return f"(({a} and {b}) or ((not {a}) and (not {b})))"


def _differ(a: str, b: str) -> str:
    return f"(({a} and (not {b})) or ((not {a}) and {b}))"


# m3 != (((m1 == m0) or (m1 != m3)) and ((m3 and m1) or (m3 == m1))), with
# == and != of results written with and, or and not.
_REPEATED = _differ(
    "m3",
    f"(({_equal('m1', 'm0')} or {_differ('m1', 'm3')}) and ((m3 and m1) or {_equal('m3', 'm1')}))",
)


def test_a_condition_that_repeats_its_results_tests_each_once():
    body = f"    if {_REPEATED}:\n" + _drive(1)
    low = _lower(4, body)
    # Three results decide it: at most one if for each combination of two.
    assert _ifs(low) <= 7
    assert len(_drives(low)) <= 8
    assert _driven(low, 4) == _python(4, body)


_BODIES = [
    (2, f"    if {_differ('m0', 'm1')}:\n" + _drive(1) + "    else:\n" + _drive(2)),
    (3, "    if (m0 and m1) or m2:\n" + _drive(1) + "    else:\n" + _drive(2) + _drive(3, "    ")),
    (3, "    if (m0 or m1) and (m1 or m2) and (m2 or m0):\n" + _drive(1)),
    (
        3,
        f"    if not {_equal('m0', _differ('m1', 'm2'))}:\n"
        + _drive(1)
        + "    else:\n"
        + _drive(2),
    ),
    # A test of the if's own results in its arms, which more than one path reaches.
    (
        2,
        "    if m0 or m1:\n"
        + _drive(1)
        + "        if m0:\n"
        + _drive(2, "            ")
        + "        else:\n"
        + _drive(3, "            ")
        + "    else:\n"
        + _drive(4)
        + "        if m1:\n"
        + _drive(5, "            "),
    ),
    # A chain whose arms test what the arms before them tested, with an else.
    (
        3,
        "    if m0 and m1:\n"
        + _drive(1)
        + "    elif m0 or m2:\n"
        + _drive(2)
        + "    elif m1 and not m2:\n"
        + _drive(3)
        + "    else:\n"
        + _drive(4)
        + _drive(5, "    "),
    ),
    # A condition kept in a value, tested with results it was made from.
    (3, "    x = m0 and not m1\n    if (x and m2) or ((not x) and m0):\n" + _drive(1)),
    (
        3,
        "    x = m0 or m1\n    if m2 or m0:\n"
        + _drive(1)
        + "        if x:\n"
        + _drive(2, "            "),
    ),
    # Results read from a list.
    (
        3,
        "    ms = [m0, m1, m2]\n    if (ms[0] and ms[1]) or ((not ms[0]) and ms[2]):\n"
        + _drive(1)
        + "    elif ms[1] or not ms[2]:\n"
        + _drive(2),
    ),
    # In a loop that is written out.
    (
        3,
        "    for i in range(2):\n        if (m0 and m1) or ((not m0) and m2):\n"
        "            drive(d, square(40, 0.1 + 0.01 * i))\n",
    ),
    (
        4,
        f"    if {_exactly_one(['m0', 'm1', 'm2', 'm3'])}:\n"
        + _drive(1)
        + "    else:\n"
        + _drive(2),
    ),
    # `not` of a result, and `not` of that.
    (
        2,
        "    if not m0:\n        if not (not m0):\n"
        + _drive(1, "            ")
        + "        elif m1:\n"
        + _drive(2, "            ")
        + "    elif not m0:\n"
        + _drive(3)
        + "    else:\n"
        + _drive(4),
    ),
    # `not` of a result kept in a name, tested where the result is settled.
    (
        2,
        "    x = not m0\n    if m0:\n        if x:\n"
        + _drive(1, "            ")
        + "        else:\n"
        + _drive(2, "            ")
        + "    else:\n        if x:\n"
        + _drive(3, "            ")
        + "        elif m1:\n"
        + _drive(4, "            "),
    ),
    # A conditional expression as the condition.
    (
        3,
        "    if (m1 if m0 else m2):\n"
        + _drive(1)
        + "    elif (m0 if m1 else (not m0)):\n"
        + _drive(2),
    ),
    # `and` / `or` used for their value inside an arm that settles an operand.
    (
        3,
        "    if m0:\n        x = m0 and m1\n    else:\n        x = m0 or m2\n    if x:\n"
        + _drive(1),
    ),
    # An early return: the rest of the kernel is the arm that did not return.
    (
        2,
        "    if m0 and m1:\n"
        + _drive(1)
        + "        return\n    if m0 and not m1:\n"
        + _drive(2)
        + "        return\n    if m0:\n"
        + _drive(3)
        + "    if m1:\n"
        + _drive(4),
    ),
]


@pytest.mark.parametrize(("n", "body"), _BODIES)
def test_the_drives_are_those_python_runs_for_every_combination_of_outcomes(n, body):
    assert _driven(_lower(n, body), n) == _python(n, body)


def test_a_test_inside_the_arm_that_settled_it_is_no_if():
    body = (
        "    if m0:\n        if m0:\n"
        + _drive(1, "            ")
        + "        else:\n"
        + _drive(2, "            ")
        + "    else:\n        if not m0:\n"
        + _drive(3, "            ")
    )
    low = _lower(1, body)
    assert _ifs(low) == 1
    assert sorted(round(e["amplitude"]["re"], 2) for e in _drives(low)) == [0.11, 0.13]
    assert _driven(low, 1) == _python(1, body)


def test_a_test_after_one_that_stayed_an_if_is_settled_as_before_it():
    # Inside the arm of m0, `m0 and m1` is used for its value and stays an
    # if on m0; the test of m0 after it is still the arm's.
    body = "    if m0:\n        x = m0 and m1\n        if m0:\n" + _drive(1, "            ")
    without = "    if m0:\n        x = m0 and m1\n" + _drive(1)
    assert _ifs(_lower(2, body)) == _ifs(_lower(2, without))
    assert _driven(_lower(2, body), 2) == _python(2, body)


def test_a_conditional_expression_whose_value_a_jump_tests_at_once_is_settled():
    body = "    if m0:\n        if (m1 if m0 else m2):\n" + _drive(1, "            ")
    low = _lower(3, body)
    # m0, and m1 in its arm: the expression's test of m0 is no if.
    assert _ifs(low) == 2
    assert _driven(low, 3) == _python(3, body)


def test_without_places_in_the_source_an_arm_that_ends_the_function_is_taken_for_a_value():
    def k(m0, x):
        if m0:
            x[0] = 4 if m0 else 0

    prog = decode(k.__code__)
    jumps = [i for i, (op, _) in enumerate(prog.instrs) if op is JUMP_IF_FALSE]

    class NoPlaces:
        instrs = prog.instrs
        positions = [None] * len(prog.instrs)

    assert [_leaves_value(prog, i) for i in jumps] == [False, True]
    # Not told apart from a copy of the statement's rest: both stay ifs.
    assert [_leaves_value(NoPlaces, i) for i in jumps] == [True, True]


def test_what_comes_before_a_copy_of_a_statement_s_rest_is_the_arm():
    # As a Python version that copies `return 1` into the arm of the if
    # before it would compile `if m: f()` and `return 1`, and the same with
    # a value in place of the call.
    place = (5, 5, 4, 12)

    def program(arm: list[tuple[object, object]]) -> object:
        class Program:
            instrs = [
                (LOAD_FAST, "m"),
                (JUMP_IF_FALSE, 4 + len(arm)),
                *arm,
                (LOAD_CONST, 1),
                (RETURN, None),
                (LOAD_CONST, 1),
                (RETURN, None),
            ]
            positions = [
                (2, 2, 7, 8),
                (2, 2, 7, 8),
                *[(3, 3, 8, 11)] * len(arm),
                place,
                place,
                place,
                place,
            ]

        return Program

    statement = [(LOAD_GLOBAL, "f"), (CALL, 0), (POP_TOP, None)]
    assert _leaves_value(program(statement), 1) is False
    assert _leaves_value(program([(LOAD_CONST, 4)]), 1) is True


def test_an_early_return_settles_the_rest_of_the_kernel():
    n, body = _BODIES[-1]
    low = _lower(n, body)
    # m0, and m1 in each of its arms; the kernel has five tests.
    assert _ifs(low) == 3
    assert _driven(low, n) == _python(n, body)


@pytest.mark.parametrize(
    ("condition", "ifs", "drives"),
    [("m0", 1, 1), ("m0 and m1 and m2", 3, 1), ("m0 or m1 or m2", 3, 3), ("not m0 and m1", 2, 1)],
)
def test_a_single_test_a_conjunction_and_a_disjunction_keep_their_ifs(condition, ifs, drives):
    low = _lower(3, f"    if {condition}:\n" + _drive(1))
    assert _ifs(low) == ifs and len(_drives(low)) == drives


def test_a_helper_s_condition_tests_each_result_once():
    helper = (
        "def either(d, a, b, c, amplitude):\n"
        "    if (a and b) or ((not a) and c):\n"
        "        drive(d, square(40, amplitude))\n"
        "    elif a or (b and not c):\n"
        "        drive(d, square(40, amplitude + 0.05))\n"
    )
    body = "    either(d, m0, m1, m2, 0.1)\n    either(d, m2, m0, m1, 0.2)\n"
    low = _lower(3, body, helper)
    assert _driven(low, 3) == _python(3, body, helper)
    # In each call: a; b where a is set; c where it is not, and b where c is not either.
    assert _ifs(low) == 2 * 4


def test_an_arm_settles_the_tests_of_a_helper_called_in_it():
    helper = (
        "def chain(d, x, y):\n"
        "    if x and y:\n        drive(d, square(40, 0.31))\n"
        "    elif x and not y:\n        drive(d, square(40, 0.32))\n"
        "    elif not x and y:\n        drive(d, square(40, 0.33))\n"
        "    else:\n        drive(d, square(40, 0.34))\n"
    )
    body = "    if m0:\n        chain(d, m0, m1)\n    else:\n        chain(d, m1, m0)\n"
    low = _lower(2, body, helper)
    # m0, and m1 in each of its arms.
    assert _ifs(low) == 3 and len(_drives(low)) == 4
    assert _driven(low, 2) == _python(2, body, helper)


def test_simulation_drives_where_python_s_condition_holds():
    source = (
        "def k(a, b, c):\n"
        "    f, rf = get_drive_line(c), get_readout_line(c)\n"
        "    s0 = readout(get_readout_line(a), square(100, 0.05))\n"
        "    s1 = readout(get_readout_line(b), square(100, 0.05))\n"
        "    if (s0 and not s1) or ((not s0) and s1):\n"
        "        drive(f, square(40, PI_AMP))\n"
        "    elif s0 and s1:\n"
        "        drive(f, square(40, PI_AMP))\n"
        "        drive(f, square(40, PI_AMP))\n"
        "    sync(f, rf)\n"
        "    readout(rf, square(100, 0.05))\n"
    )
    scope: dict[str, object] = {"PI_AMP": PI_AMP}
    exec(compile(source, "<settled tests>", "exec"), scope)  # noqa: S102
    kernel = pulse.kernel(scope["k"])
    low = pulse.compile(kernel, quantum_system=_DEVICE).lower(*_DEVICE.qudits[:3])
    assert _ifs(low) == 3
    plus = np.array([1, 1]) / np.sqrt(2)
    state = np.kron(np.array([1, 0]), np.kron(plus, plus))  # a, b in |+>, the flag in |0>
    result = pulse.simulate(low, initial_state=state, levels=2)
    readouts = [e for e in low.schedule if e.kind == "readout"]
    order = [e.qudit for _, _, e in sorted((e.start_cycles, i, e) for i, e in enumerate(readouts))]
    seen = set()
    for branch in result.branches:
        s0, s1, flag = (dict(zip(order, branch.levels, strict=True))[q] for q in (0, 1, 2))
        assert flag == int(s0 != s1), (s0, s1)
        seen.add((s0, s1))
    assert seen == set(itertools.product((0, 1), repeat=2))


def test_an_arm_that_cannot_run_does_not_lengthen_the_schedule():
    # The third arm tests a where the first two have tested a and b: it
    # cannot run, and its 4000 cycles do not hold the last drive back.
    source = (
        "def k(q):\n"
        "    d = get_drive_line(q)\n"
        "    r = get_readout_line(q)\n"
        "    a = readout(r, square(200, 0.05))\n"
        "    b = readout(r, square(200, 0.05))\n"
        "    sync(d, r)\n"
        "    if a and b:\n"
        "        drive(d, square(40, 0.11))\n"
        "    elif a and not b:\n"
        "        drive(d, square(40, 0.12))\n"
        "    elif a:\n"
        "        drive(d, square(4000, 0.13))\n"
        "    drive(d, square(40, 0.2))\n"
    )
    low = _compile(source)
    drives = _drives(low)
    assert [round(e["amplitude"]["re"], 2) for e in drives] == [0.11, 0.12, 0.2]
    assert (drives[-1]["start_cycles"], drives[-1]["end_cycles"]) == (440, 480)


def test_an_arm_that_cannot_run_is_not_traced():
    # Its host code does not run and what it would be refused for is no error.
    count = itertools.count()
    body = (
        "    if m0:\n        next(COUNT)\n        if not m0:\n            next(COUNT)\n"
        "            drive(d, square(40, m0 + 1))\n"
        + _drive(1)
        + "    else:\n        next(COUNT)\n"
    )
    low = _lower(1, body, scope={"COUNT": count})
    assert next(count) == 2
    assert _ifs(low) == 1 and len(_drives(low)) == 1


# ── Host code runs once ──────────────────────────────────────────────


@pytest.mark.parametrize(
    "tail",
    [
        "    if m1:\n        amp = 0.6\n    else:\n        amp = 0.7\n"
        "    drive(d, square(40, amp))\n",
        "    x = m1 and m2\n    if x:\n        drive(d, square(40, 0.6))\n",
        "",
    ],
    ids=["then-a-chosen-number", "then-a-kept-condition", "alone"],
)
def test_host_code_around_a_compound_condition_runs_once(tail):
    amplitudes = iter([0.11, 0.12, 0.13, 0.14])
    body = (
        "    a = next(IT)\n    drive(d, square(40, a))\n"
        "    if (m0 and m1) or ((not m0) and m2):\n        drive(d, square(40, 0.5))\n"
        + tail
        + "    a = next(IT)\n    drive(d, square(40, a))\n"
    )
    low = _lower(3, body, scope={"IT": amplitudes})
    plain = [round(e["amplitude"]["re"], 2) for e in _drives(low) if not e["conditions"]]
    assert plain == [0.11, 0.12]
    assert next(amplitudes) == 0.13


# ── Conditions kept in a value ───────────────────────────────────────

_KEPT = [
    # A condition kept in another value, tested where an if on a kept
    # condition forces its results, is no if.
    (
        3,
        "    c = m0 and m1\n    x = m0 or m2\n    if c:\n        if x:\n"
        + _drive(1, "            ")
        + "        else:\n"
        + _drive(2, "            "),
        2,
    ),
    # The if on a kept condition settles, in its arms, the results its truth forces.
    (
        2,
        "    c = m0 and m1\n    if c:\n        if m0:\n"
        + _drive(1, "            ")
        + "        else:\n"
        + _drive(2, "            ")
        + "    else:\n        if m0:\n"
        + _drive(3, "            "),
        4,
    ),
    (
        2,
        "    c = m0 or m1\n    if c:\n"
        + _drive(1)
        + "    else:\n        if m0 or m1:\n"
        + _drive(2, "            ")
        + "        else:\n"
        + _drive(3, "            "),
        2,
    ),
    # The same kept condition tested again inside its own arms.
    (
        3,
        "    c = (m0 and m1) or m2\n    if c:\n        if c:\n"
        + _drive(1, "            ")
        + "        else:\n"
        + _drive(2, "            ")
        + "    elif c:\n"
        + _drive(3)
        + "    else:\n"
        + _drive(4),
        None,
    ),
    # A kept condition tested inside the arms of an if on one of its results.
    (
        3,
        "    c = m1 and m2\n    if m1:\n        if c:\n"
        + _drive(1, "            ")
        + "        else:\n"
        + _drive(2, "            ")
        + "    else:\n        if c:\n"
        + _drive(3, "            ")
        + "        else:\n"
        + _drive(4, "            "),
        2,
    ),
    # A chain on kept conditions.
    (
        3,
        "    c0 = m0 and m1 and m2\n    c1 = m0 and m1 and not m2\n    c2 = m0 and not m1\n"
        "    if c0:\n"
        + _drive(1)
        + "    elif c1:\n"
        + _drive(2)
        + "    elif c2:\n"
        + _drive(3)
        + "    else:\n"
        + _drive(4),
        None,
    ),
]


@pytest.mark.parametrize(("n", "body", "ifs"), _KEPT)
def test_an_if_on_a_kept_condition_settles_what_its_truth_forces(n, body, ifs):
    low = _lower(n, body)
    if ifs is not None:
        assert _ifs(low) == ifs
    assert _driven(low, n) == _python(n, body)


# Each crashed the compiler, never returned or raised a bare RuntimeError:
# a condition kept inside an arm of an if was tested after the if as an i1
# that existed only in that arm.
_KEPT_IN_AN_ARM = {
    "or-of-ands": "    c = (m1 and m0) or ((not m0) and (not m1)) or m1\n    if c:\n" + _drive(1),
    "carried-round-a-written-out-loop": (
        "    x = not m1\n    for i in range(3):\n"
        "        x = (x and m0) or ((not x) and m2)\n    if x:\n" + _drive(1)
    ),
    "smallest": "    c = m0 or ((m1 and m0) or m1)\n    if c:\n" + _drive(1),
    "three-results": (
        "    c = (m0 and m1 and m2) or ((not m0) and (m1 or m2))"
        " or (m0 and (not m1) and (not m2))\n"
        "    x = c and (m0 or (c and m1))\n    if x:\n" + _drive(1)
    ),
    "left-in-an-arm": (
        "    if m0:\n        c = (m1 and m2) or m1\n        x = c or m2\n"
        "    else:\n        x = m2\n    if x:\n" + _drive(1)
    ),
}

_IN_A_PROCESS = """
import sys, json
sys.path.insert(0, {root!r})
from tests.kernel.test_settled_tests import _KEPT_IN_AN_ARM, _driven, _lower, _python
body = _KEPT_IN_AN_ARM[{name!r}]
print(json.dumps(_driven(_lower(3, body), 3) == _python(3, body)))
"""


@pytest.mark.parametrize(
    "name",
    [pytest.param(n, marks=pytest.mark.level0) if n == "smallest" else n for n in _KEPT_IN_AN_ARM],
)
def test_a_condition_kept_inside_an_arm_compiles_to_python_s_truth(name, pytestconfig):
    # In a process of its own: the fault was a crash of the process.
    script = _IN_A_PROCESS.format(root=str(pytestconfig.rootpath), name=name)
    done = subprocess.run(  # noqa: S603
        [sys.executable, "-c", script], capture_output=True, text=True, timeout=300, check=False
    )
    assert (done.returncode, done.stdout.strip()) == (0, "true"), done.stderr[-2000:]


@pytest.mark.parametrize(
    "keep",
    [
        "    x = m0 and readout(r, square(200, 0.05))\n    sync(d, r)\n",
        "    if m0:\n        x = readout(r, square(200, 0.05))\n        sync(d, r)\n"
        "    else:\n        x = False\n",
        "    if m0:\n        z = readout(r, square(200, 0.05))\n        sync(d, r)\n"
        "        x = z and m0\n    else:\n        x = m0\n",
    ],
    ids=["and", "name", "kept-condition"],
)
def test_a_condition_on_a_result_made_inside_an_arm_is_refused_where_it_is_tested(
    keep, monkeypatch
):
    # As in a process whose first kernel this is: no builder was noted for
    # an if on a condition kept in a value.
    monkeypatch.delattr(_conditions._held, "builder", raising=False)
    # The result exists only in the arm. Kept and not tested, the condition
    # is a value the kernel does not use.
    _lower(1, keep + _drive(1, "    "))
    for test in (
        "    if x:\n",
        "    y = not x\n    if y:\n",
        "    if m0:\n        pass\n    elif x:\n",
    ):
        with pytest.raises(CompilationError, match="made inside an arm of that if"):
            _lower(1, keep + test + _drive(1))


def test_a_condition_made_from_one_made_inside_an_arm_is_refused_too():
    keep = (
        "    if m0:\n        x = readout(r, square(200, 0.05))\n        sync(d, r)\n"
        "    else:\n        x = False\n"
        "    if m0:\n        y = x\n    else:\n        y = m0\n"
    )
    _lower(1, keep + _drive(1, "    "))
    with pytest.raises(CompilationError, match="made inside an arm of that if"):
        _lower(1, keep + "    if y:\n" + _drive(1))


def test_a_number_chosen_by_a_result_made_inside_an_arm_is_refused_where_it_is_used():
    keep = (
        "    if m0:\n        z = readout(r, square(200, 0.05))\n        sync(d, r)\n"
        "        amp = 0.2 if z else 0.3\n    else:\n        amp = 0.4\n"
    )
    # Kept and not used, it is a value the kernel does not need.
    _lower(1, keep + _drive(1, "    "))
    for use in ("    drive(d, square(40, amp))\n", "    if amp > 0.25:\n" + _drive(1)):
        with pytest.raises(CompilationError, match="made inside an arm of that if"):
            _lower(1, keep + use)
    # So is one made from it, also through another if.
    again = keep + "    if m0:\n        b = amp\n    else:\n        b = 0.5\n"
    _lower(1, again + _drive(1, "    "))
    with pytest.raises(CompilationError, match="made inside an arm of that if"):
        _lower(1, again + "    drive(d, square(40, b * 2))\n")


_MADE_IN_AN_ARM_OF_A_KEPT_CONDITION = {
    "then arm": "    c = m0 and m1\n    if c:\n{made}    else:\n        y = {other}\n",
    "else arm": "    c = m0 and m1\n    if c:\n        y = {other}\n    else:\n{made}",
    "or": "    c = m0 or m1\n    if c:\n{made}    else:\n        y = {other}\n",
}
_READ_AGAIN = "        sync(d, r)\n        x = readout(r, square(200, 0.05))\n        sync(d, r)\n"


# The cases beside the cover each catch a fault it misses.
@pytest.mark.each_value(keep=["condition-else arm"])
@pytest.mark.parametrize("arm", _MADE_IN_AN_ARM_OF_A_KEPT_CONDITION)
@pytest.mark.parametrize(
    ("made", "other", "use"),
    [
        ("        y = 0.11 if x else 0.12\n", "0.13", "    drive(d, square(40, y))\n"),
        ("        y = 1 if x else 2\n", "3", "    if y == 1:\n" + _drive(1)),
        ("        y = x and m1\n", "m1", "    if y:\n" + _drive(1)),
    ],
    ids=["number in an op", "number in a test", "condition"],
)
def test_what_an_arm_of_an_if_on_a_kept_condition_makes_is_refused_where_it_is_used(
    arm, made, other, use
):
    keep = _MADE_IN_AN_ARM_OF_A_KEPT_CONDITION[arm].format(made=_READ_AGAIN + made, other=other)
    # Kept and not used, it is a value the kernel does not need.
    _lower(2, keep + _drive(1, "    "))
    with pytest.raises(CompilationError, match="made inside an arm of that if"):
        _lower(2, keep + use)


def test_a_value_made_in_a_conditional_expression_on_a_kept_condition_is_refused_in_an_op():
    body = (
        "    c = m0 and m1\n"
        "    made = (0.11 if readout(r, square(200, 0.05)) else 0.12) if c else 0.13\n"
        "    drive(d, square(40, made))\n"
    )
    with pytest.raises(CompilationError, match="made inside an arm of that if"):
        _lower(2, body)


# ── Numbers that results chose ───────────────────────────────────────

_NUMBERS = [
    # A test of a number inside the arm of an if on one of its results.
    (
        2,
        "    lo = 1 if m0 else 0\n    hi = 2 if m1 else 0\n    if m0:\n        if lo + hi == 3:\n"
        + _drive(1, "            ")
        + "        elif lo + hi == 1:\n"
        + _drive(2, "            ")
        + "        else:\n"
        + _drive(3, "            ")
        + "    elif lo + hi == 2:\n"
        + _drive(4),
        3,
    ),
    # A test of results inside the arms of an if on a number they chose.
    (
        2,
        "    lo = 1 if m0 else 0\n    hi = 2 if m1 else 0\n"
        "    if lo + hi == 3:\n        if m0 and m1:\n"
        + _drive(1, "            ")
        + "        else:\n"
        + _drive(2, "            ")
        + "    elif m0:\n"
        + _drive(3)
        + "    elif m1:\n"
        + _drive(4),
        3,
    ),
    # A conditional expression used for its value stays the choice it is.
    (
        1,
        "    if m0:\n        amp = 0.6 if m0 else 0.7\n"
        "    else:\n        amp = 0.8 if m0 else 0.9\n"
        "    drive(d, square(40, amp))\n",
        None,
    ),
    (
        3,
        "    if m0:\n        x = m1 if m0 else m2\n    else:\n        x = m1 if m0 else m2\n"
        "    if x:\n" + _drive(1),
        None,
    ),
]


@pytest.mark.parametrize(("n", "body", "ifs"), _NUMBERS)
def test_tests_of_numbers_and_of_results_settle_each_other(n, body, ifs):
    low = _lower(n, body)
    if ifs is not None:
        assert _ifs(low) == ifs
    assert _driven(low, n) == _python(n, body)


def test_an_if_on_a_kept_condition_settles_the_tests_of_numbers_in_its_arms():
    body = (
        "    lo = 1 if m0 else 0\n    hi = 2 if m1 else 0\n    c = m0 and m1\n"
        "    if c:\n        if lo + hi == 3:\n"
        + _drive(1, "            ")
        + "        else:\n"
        + _drive(2, "            ")
    )
    low = _lower(2, body)
    # Both results are set where c holds: the else arm is not traced.
    assert [round(e["amplitude"]["re"], 2) for e in _drives(low)] == [0.11]
    assert _driven(low, 2) == _python(2, body)


def test_a_kept_condition_one_result_is_left_of_is_an_if_on_that_result(monkeypatch):
    def no_select(*args):
        raise AssertionError("tested as an i1")

    monkeypatch.setattr(_kept, "tree_bit", no_select)
    body = (
        "    if m1:\n        c = m1 and m2\n        if c:\n"
        + _drive(1, "            ")
        + "        else:\n"
        + _drive(2, "            ")
    )
    # c is kept inside the arm, where m1 is set: its test is of m2 alone.
    low = _lower(3, body)
    assert _driven(low, 3) == _python(3, body)


def test_a_chosen_value_after_a_compound_condition_keeps_the_condition_s_ifs():
    choose = "    if m0:\n        amplitude = 0.2\n    else:\n        amplitude = 0.3\n"
    test = f"    if {_exactly_one(['m0', 'm1', 'm2'])}:\n        drive(d, square(40, 0.1))\n"
    use = "    drive(d, square(40, amplitude))\n"
    for body in (choose + test + use, test + choose + use):
        low = _lower(3, body)
        # The 6 ifs of the test, and those of the amplitude.
        assert 6 < _ifs(low) <= 8
        assert _driven(low, 3) == _python(3, body)


# ── Loops ────────────────────────────────────────────────────────────

_HEAD = (
    "def k(q):\n"
    "    d = get_drive_line(q)\n"
    "    r = get_readout_line(q)\n"
    "    m0 = readout(r, square(200, 0.0501))\n"
    "    m1 = readout(r, square(200, 0.0502))\n"
    "    m2 = readout(r, square(200, 0.0503))\n"
    "    sync(d, r)\n"
)


def _again(name: str, pad: str) -> str:
    """Read qudit 0 out again into *name*."""
    return f"{pad}sync(d, r)\n{pad}{name} = readout(r, square(200, 0.0509))\n{pad}sync(d, r)\n"


_P3, _P4, _P5 = " " * 12, " " * 16, " " * 20
_TEST = "if (m1 and m2) or {name}:\n"
# Each tests, in a loop of an arm of an if on a result, a name that holds
# that result as the loop begins and that the loop's body rebinds: the if
# settles the first round's test only.
_REBOUND_IN_A_LOOP = {
    "then arm": _HEAD
    + "    m = m0\n    if m:\n        for i in range(3):\n"
    + _P3
    + _TEST.format(name="m")
    + _drive(1, _P4)
    + _again("m", _P3),
    "else arm": _HEAD
    + "    m = m0\n    if m1:\n        pass\n    elif not m:\n        for i in range(3):\n"
    + _P3
    + _TEST.format(name="m")
    + _drive(1, _P4)
    + _again("m", _P3),
    "elif in the body": _HEAD
    + "    if m0:\n        for i in range(3):\n"
    + _P3
    + "if m1 and m2:\n"
    + _drive(1, _P4)
    + _P3
    + "elif m0:\n"
    + _drive(2, _P4)
    + _again("m0", _P3),
    "in a helper": "def either(d, m, a, b):\n    if (a and b) or m:\n"
    "        drive(d, square(40, 0.11))\n"
    + _HEAD
    + "    if m0:\n        for i in range(3):\n"
    + _P3
    + "either(d, m0, m1, m2)\n"
    + _again("m0", _P3),
    "two loops": _HEAD
    + "    if m0:\n        for i in range(2):\n            for j in range(2):\n"
    + _P4
    + _TEST.format(name="m0")
    + _drive(1, _P5)
    + _again("m0", _P3),
    "rebound in the inner loop": _HEAD
    + "    if m0:\n        for i in range(2):\n            for j in range(2):\n"
    + _P4
    + _TEST.format(name="m0")
    + _drive(1, _P5)
    + _again("m0", _P4),
    "an or around the loop": _HEAD
    + "    if m0 or m1:\n        for i in range(3):\n"
    + _P3
    + "if m0:\n"
    + _drive(1, _P4)
    + _again("m0", _P3),
    "a kept condition around the loop": _HEAD
    + "    c = m0 and m1\n    if c:\n        for i in range(3):\n"
    + _P3
    + "if m0:\n"
    + _drive(1, _P4)
    + _again("m0", _P3),
}


def _compile(source: str, **options: object) -> pulse.ScheduledKernel:
    scope: dict[str, object] = {}
    exec(compile(source, "<settled tests>", "exec"), scope)  # noqa: S102
    kernel = pulse.kernel(scope["k"])
    return pulse.compile(kernel, quantum_system=_DEVICE, **options).lower(_DEVICE.qudits[0])


class _MoreOutcomesError(Exception):
    pass


def _python_table(source: str) -> dict[str, list[float]]:
    """What *source*, a kernel, drives as plain Python, for every sequence of
    readouts and outcomes it can run: ``{repr([(amplitude, outcome), ...]):
    sorted drive amplitudes}``."""
    read: list[tuple[float, int]] = []
    driven: list[float] = []
    outcomes: list[int] = []

    def readout(line: object, amplitude: float) -> bool:
        if len(read) == len(outcomes):
            raise _MoreOutcomesError
        read.append((amplitude, outcomes[len(read)]))
        return bool(read[-1][1])

    scope = {
        "readout": readout,
        "drive": lambda line, amplitude: driven.append(amplitude),
        "square": lambda duration, amplitude: round(amplitude, 6),
        "sync": lambda *lines: None,
        "get_drive_line": lambda q: None,
        "get_readout_line": lambda q: None,
    }
    exec(compile(source, "<plain>", "exec"), scope)  # noqa: S102
    table = {}
    pending: list[tuple[int, ...]] = [()]
    while pending:
        outcomes[:] = pending.pop()
        read.clear()
        driven.clear()
        try:
            scope["k"](None)  # type: ignore[operator]
        except _MoreOutcomesError:
            pending += [(*outcomes, 0), (*outcomes, 1)]
            continue
        table[repr(read)] = sorted(driven)
    return table


def _export_table(low: pulse.ScheduledKernel) -> dict[str, list[float]]:
    """The same table from the export of *low*, a program without loops: an
    event runs where every condition is its arm, and a readout that runs
    has either outcome."""
    events = [e for e in low.export_to_controller()["events"] if e["kind"] in ("readout", "drive")]
    table: dict[str, list[float]] = {}

    def run(at: int, outcome: dict[int, bool], read: list, driven: list) -> None:
        for position in range(at, len(events)):
            event = events[position]
            if not all(outcome.get(c["readouts"][0]) is c["arm"] for c in event["conditions"]):
                continue
            amplitude = round(event["amplitude"]["re"], 6)
            if event["kind"] == "readout":
                for value in (0, 1):
                    run(
                        position + 1,
                        {**outcome, event["index"]: bool(value)},
                        [*read, (amplitude, value)],
                        list(driven),
                    )
                return
            # Drives of one amplitude one after the other are one event.
            driven.extend([amplitude] * (event["duration_cycles"] // 40))
        assert table.setdefault(repr(read), sorted(driven)) == sorted(driven)

    run(0, {}, [], [])
    return table


def _module_table(low: pulse.ScheduledKernel) -> dict[str, list[float]]:
    """The same table from the program *low* is simulated as, with its loops
    kept as loops or written out: the program is walked along every
    sequence of outcomes, from each readout it reaches to the next.

    Not for a loop kept as a loop whose body hands a result it carries from
    one name to another (``m0, m1 = m1, m0``): the walk binds such a result
    to the wrong round. No kernel here does."""
    module = low._concrete().simulation_module(*_schedule_args(low.options, low.clocks))
    amplitudes = _drive_amplitudes(module.print())
    table = {}
    pending: list[list[list[int]]] = [[]]
    while pending:
        path = pending.pop()
        found = module.next_measurement(path)
        if found is not None:
            index, rounds = found[0], found[1]
            pending += [[*path, [index, *rounds, 0]], [*path, [index, *rounds, 1]]]
            continue
        read_with = {
            (index, tuple(rounds)): round(amplitude, 6)
            for index, rounds, _, amplitude, *_ in module.readout_drives(path)
        }
        read = [(read_with[(step[0], tuple(step[1:-1]))], step[-1]) for step in path]
        driven: list[float] = []
        for drive in module.drive_frames(path)[0]:
            amplitude, count = amplitudes[drive[0]]
            driven += [amplitude] * count
        table[repr(read)] = sorted(driven)
    return table


def _drive_amplitudes(text: str) -> list[tuple[float, int]]:
    """For each drive of the module *text*, in order: its square's
    amplitude, and how many drives of 40 cycles it is."""
    lines = text.split("\n")

    def made(name: str, before: int) -> tuple[int, str]:
        pattern = re.compile(r"^\s*" + re.escape(name) + r"(:\d+)? = (.*)$")
        for at in range(before - 1, -1, -1):
            match = pattern.match(lines[at])
            if match:
                return at, match.group(2)
        raise AssertionError(name)

    found = []
    for at, line in enumerate(lines):
        drive = re.search(r"= pulse\.drive (%[\w#]+), (%[\w#]+)", line)
        if drive:
            square_at, square = made(drive.group(2), at)
            waveform = re.match(r"pulse\.square (%[\w#]+), (%[\w#]+)", square)
            assert waveform, square
            constant = re.match(
                r"arith\.constant (\S+) : f64", made(waveform.group(2), square_at)[1]
            )
            assert constant, line
            duration = re.search(r"duration_cycles = (\d+)", line)
            count = max(1, int(duration.group(1)) // 40) if duration else 1
            found.append((round(float(constant.group(1)), 6), count))
    return found


@pytest.mark.parametrize("name", _REBOUND_IN_A_LOOP)
def test_a_name_the_loop_s_body_rebinds_is_tested_in_every_round(name):
    source = _REBOUND_IN_A_LOOP[name]
    kept = _compile(source)
    assert _module_table(kept) == _python_table(source)
    written_out = _compile(source, unroll_threshold=10**6)
    assert _export_table(written_out) == _python_table(source)


_IN_ARM = "    if m0:\n        for i in range(3):\n"
# A test, in a loop kept as one body, of what an arm around the loop
# tests. Where the body does not bind the name the arm settles the test in
# every round, as with the loop written out; where it binds it anywhere,
# on every path or on some, the name stands for each round's value and the
# test stays an if. The ifs each keeps are checked in
# test/Python/settled_tests.py.
_ACROSS = {
    "not rebound": _HEAD + _IN_ARM + _P3 + "if m0:\n" + _drive(1, _P4) + _again("m1", _P3),
    "the else arm": (
        _HEAD
        + "    if m0:\n        pass\n    else:\n        for i in range(3):\n"
        + _P3
        + "if m0:\n"
        + _drive(1, _P4)
        + _P3
        + "else:\n"
        + _drive(2, _P4)
        + _again("m1", _P3)
    ),
    "nested loops": (
        _HEAD
        + "    if m0:\n        for i in range(2):\n            for j in range(2):\n"
        + _P4
        + "if m0:\n"
        + _drive(1, _P5)
        + _again("m1", _P4)
    ),
    "a number": (
        _HEAD
        + "    lo = 1 if m0 else 0\n    hi = 2 if m1 else 0\n"
        + _IN_ARM
        + _P3
        + "if lo + hi == 3:\n"
        + _drive(1, _P4)
        + _again("m2", _P3)
    ),
    "a tuple holds it": (
        _HEAD
        + "    tt = ((m0, 1), m1)\n"
        + _IN_ARM
        + _P3
        + "if not m0:\n"
        + _drive(1, _P4)
        + _P3
        + "if tt[1]:\n"
        + _drive(2, _P4)
        + _again("m1", _P3)
    ),
    "a list holds it": (
        _HEAD
        + "    tt = ([m0], m1)\n"
        + _IN_ARM
        + _P3
        + "if m0:\n"
        + _drive(1, _P4)
        + _again("m1", _P3)
    ),
    "rebound": _HEAD + _IN_ARM + _P3 + "if m0:\n" + _drive(1, _P4) + _again("m0", _P3),
    "rebound on some paths": (
        _HEAD
        + _IN_ARM
        + _P3
        + "if m0:\n"
        + _drive(1, _P4)
        + _P3
        + "if m1:\n"
        + _again("m0", _P4)
        + _again("m2", _P3)
    ),
}


@pytest.mark.parametrize("name", _ACROSS)
def test_an_arm_settles_a_test_in_a_kept_loop_whose_body_does_not_bind_it(name):
    source = _ACROSS[name]
    expected = _python_table(source)
    kept = _compile(source)
    assert _module_table(kept) == expected
    assert _module_table(_compile(source, unroll_threshold=10**6)) == expected
    if name == "a tuple holds it":
        # A tuple cannot change: the arm settles the test of m0 in the
        # body, which keeps the if on m0 around it and the if on tt[1].
        assert _ifs(kept) == 2
    elif name == "a list holds it":
        # Another holder of the list may change it: the test stays an if.
        assert _ifs(kept) == 2


def test_a_while_loop_in_an_arm_is_refused_as_before():
    source = (
        _HEAD
        + "    if m0:\n        i = 0\n        while i < 3:\n"
        + _P3
        + "if m0:\n"
        + _drive(1, _P4)
        + _P3
        + "i += 1\n"
    )
    with pytest.raises(CompilationError, match="while loops are not supported"):
        _compile(source)


def test_a_test_in_a_kept_loop_s_body_settles_the_tests_inside_its_arms():
    source = (
        _HEAD
        + "    for i in range(3):\n        if m0:\n            if m0 and m1:\n"
        + _drive(1, _P4)
        + "            else:\n"
        + _drive(2, _P4)
        + _again("m0", "        ")
    )
    kept = _compile(source)
    assert _module_table(kept) == _python_table(source)
    written_out = _compile(source, unroll_threshold=10**6)
    assert _ifs(written_out) == 6
    assert _export_table(written_out) == _python_table(source)


_LOOP = "    for i in range(2):\n"
_ROUND = (
    "        sync(d, r)\n        {name} = readout(r, square(200, 0.0509))\n        sync(d, r)\n"
)
# What a kernel drives where a loop's body rebinds a result that something
# made before the loop holds or was made from, and whether the loop is
# then kept as a loop. Before the loop the value is the result as it was;
# in a body traced once the result stands for every round's value.
# `c = (m2 or m1) and m0` in two statements: `and` tests the value of
# `m2 or m1` on every Python, which makes the i1 of the condition here.
_KEPT_BEFORE = "    b = m2 or m1\n    c = b and m0\n"

_BEFORE_A_LOOP = {
    # A condition kept in a name, tested in every round.
    # (`_KEPT_BEFORE`: its i1 is made before the loop.)
    "a kept condition": (
        _KEPT_BEFORE
        + _LOOP
        + _ROUND.format(name="m1")
        + "        if c:\n"
        + _drive(1, _P3)
        + "        else:\n"
        + _drive(2, _P3),
        True,
    ),
    # The body reads m1 before it rebinds it: each round has its own, and
    # the condition keeps the one from before the loop.
    "a kept condition, its result read in the body": (
        _KEPT_BEFORE
        + _LOOP
        + "        if c:\n"
        + _drive(1, _P3)
        + "        else:\n"
        + _drive(2, _P3)
        + "        if m1:\n"
        + _drive(3, _P3)
        + _ROUND.format(name="m1"),
        True,
    ),
    # The i1 of the condition was made before the loop, where `and` tested
    # `m2 or m1`: it is that value in every round, also after a test that
    # was settled.
    "a kept condition, after a test that was settled": (
        _KEPT_BEFORE + "    if m2:\n"
        "        if m2:\n"
        + _drive(3, _P3)
        + _LOOP
        + _ROUND.format(name="m1")
        + "        if c:\n"
        + _drive(1, _P3)
        + "        else:\n"
        + _drive(2, _P3),
        True,
    ),
    # Written as one expression: the loop is kept, as above, on CPython
    # 3.12 to 3.15. The program is Python's either way.
    "a kept condition in one expression": (
        "    c = (m2 or m1) and m0\n"
        + _LOOP
        + _ROUND.format(name="m1")
        + "        if c:\n"
        + _drive(1, _P3)
        + "        else:\n"
        + _drive(2, _P3),
        True,
    ),
    "a kept condition in one expression, its result read in the body": (
        "    c = (m2 or m1) and m0\n"
        + _LOOP
        + "        if c:\n"
        + _drive(1, _P3)
        + "        else:\n"
        + _drive(2, _P3)
        + "        if m1:\n"
        + _drive(3, _P3)
        + _ROUND.format(name="m1"),
        True,
    ),
    # The condition holds the result the body rebinds, and the body tests
    # it on its results: the name enters the loop on a value of its own
    # (kernel/_loop_entries.py), and the condition tests the result from
    # before the loop, on every Python.
    "a kept condition of the result the body rebinds": (
        "    c = m1 and m0\n"
        + _LOOP
        + _ROUND.format(name="m1")
        + "        if c:\n"
        + _drive(1, _P3)
        + "        else:\n"
        + _drive(2, _P3),
        True,
    ),
    # No i1 of it exists yet: its first test is in the body, on its results.
    "a kept condition never tested before, after a test that was settled": (
        "    c = m2 or m1\n"
        "    if m0:\n"
        "        if m0:\n"
        + _drive(3, _P3)
        + _LOOP
        + _ROUND.format(name="m1")
        + "        if c:\n"
        + _drive(1, _P3)
        + "        else:\n"
        + _drive(2, _P3),
        False,
    ),
    "a kept condition of results the body leaves": (
        "    c = (m2 or m1) and m0\n"
        + _LOOP
        + "        if c:\n"
        + _drive(1, _P3)
        + "        else:\n"
        + _drive(2, _P3),
        True,
    ),
    "a number": (
        "    n = (1 if m0 else 0) + (2 if m1 else 0)\n"
        "    for i in range(3):\n"
        "        if n == 3:\n"
        "            if m0:\n"
        + _drive(1, _P4)
        + "            else:\n"
        + _drive(2, _P4)
        + "        else:\n"
        + _drive(3, _P3)
        + _ROUND.format(name="m0"),
        True,
    ),
    "a number, in an arm of its result": (
        "    n = (1 if m0 else 0) + (2 if m1 else 0)\n"
        "    if m0:\n"
        "        for i in range(3):\n"
        "            if n >= 1:\n"
        + _drive(1, _P4)
        + "            else:\n"
        + _drive(2, _P4)
        + _ROUND.format(name="m0").replace("        ", _P3),
        True,
    ),
    "a number of one result": (
        "    n = 1 if m0 else 0\n"
        + _LOOP
        + "        if n == 1:\n"
        + _drive(1, _P3)
        + "        else:\n"
        + _drive(2, _P3)
        + _ROUND.format(name="m0"),
        True,
    ),
    # No test of a result is settled, but one of a condition is: its else
    # arm, which would have rebound m2, cannot run.
    "another name, after a condition that was settled": (
        "    a = m2\n    c = m0 and m1\n"
        "    if m0 and m1:\n"
        "        if c:\n"
        + _drive(1, _P3)
        + "        else:\n            m2 = m0\n"
        + _LOOP
        + "        if a:\n"
        + _drive(2, _P3)
        + "        else:\n"
        + _drive(3, _P3)
        + _ROUND.format(name="m2"),
        False,
    ),
    # The number holds the result; the test that is settled comes first.
    "a number, after a test that was settled": (
        "    n = 1 if m0 else 0\n"
        "    if m1:\n"
        "        if m1:\n"
        + _drive(1, _P3)
        + _LOOP
        + "        if n == 1:\n"
        + _drive(2, _P3)
        + "        else:\n"
        + _drive(3, _P3)
        + _ROUND.format(name="m0"),
        False,
    ),
    # The test is in an inner loop; the loop around it rebinds the result.
    "a number, tested in a loop inside the loop that rebinds its result": (
        "    n = (1 if m0 else 0) + (2 if m1 else 0)\n" + _LOOP + "        for j in range(2):\n"
        "            if n == 3:\n"
        + _drive(1, _P4)
        + "            else:\n"
        + _drive(2, _P4)
        + _ROUND.format(name="m0"),
        True,
    ),
    # The inner loop is written out; the loop around it, whose names enter
    # it apart, stays a loop.
    "another name made in a loop around the loop that rebinds the result": (
        _LOOP + "        a = m1\n"
        "        for j in range(2):\n"
        "            if a:\n"
        "                if a:\n"
        + _drive(1, _P5)
        + "            else:\n"
        + _drive(2, _P4)
        + _ROUND.format(name="m1").replace("        ", _P3),
        True,
    ),
    # After an arm that no outcome reaches, which would have rebound m0.
    "a list, after an arm that cannot run": (
        "    b = [m0, m1]\n"
        "    if b[0]:\n"
        "        if b[0]:\n" + _drive(1, _P3) + "        elif not b[0]:\n"
        "            m0 = m1\n"
        "        for i in range(2):\n"
        "            if b[0]:\n"
        + _drive(2, _P4)
        + "            else:\n"
        + _drive(3, _P4)
        + _ROUND.format(name="m0").replace("        ", _P3),
        False,
    ),
    # The arm settles the test of the other name of the result.
    "another name, tested in an arm of the result": (
        "    x = m1\n" + _LOOP + "        if m1:\n"
        "            if x:\n"
        + _drive(1, _P4)
        + "            else:\n"
        + _drive(2, _P4)
        + "        elif x:\n"
        + _drive(3, _P3)
        + _ROUND.format(name="m1"),
        True,
    ),
}


@pytest.mark.parametrize("name", _BEFORE_A_LOOP)
def test_what_was_made_before_a_loop_is_what_it_was_in_every_round(name):
    body, kept_as_a_loop = _BEFORE_A_LOOP[name]
    source = _HEAD + body
    truth = _python_table(source)
    low = _compile(source, unroll_threshold=0)
    # The export is of a program without loops; the walk of the program
    # itself does not follow an if on a condition kept in a value.
    assert (_module_table(low) if kept_as_a_loop else _export_table(low)) == truth
    if not kept_as_a_loop:
        assert _module_table(low) == truth
    written_out = _compile(source, unroll_threshold=10**6)
    assert _export_table(written_out) == truth


def test_two_names_of_a_result_that_a_loop_s_body_rebinds_are_two_values():
    # The arm that would have rebound m1 cannot run, so a and m1 enter the
    # loop as one result, and the body rebinds each: the loop is written out.
    source = (
        _HEAD
        + "    a = m1\n    if m2:\n        if m2:\n"
        + _drive(1, _P3)
        + "        else:\n            m1 = m0\n"
        + _LOOP
        + "        if m0:\n"
        + _drive(2, _P3)
        + "        else:\n            m1 = m0\n            a = m2\n"
    )
    low = _compile(source, unroll_threshold=0)
    assert _module_table(low) == _python_table(source) == _export_table(low)
    # With a test of each after the loop it compiles as well.
    _compile(source + "    if a:\n" + _drive(3) + "    if m1:\n" + _drive(4), unroll_threshold=0)


# An arm that no outcome reaches ends the kernel; what follows binds a
# list, a tuple or a condition of results.
@pytest.mark.parametrize(
    "bound",
    [
        "    b = [m0, m1]\n    if b[1]:\n",
        "    b = (m0, m1)\n    if b[1]:\n",
        "    c = m1 and m2\n    if c:\n",
        "    c = (m1 and m0) if (not m2) else ((not ((1 if m0 else 0) == 1)) and (not m2))\n"
        "    if m1:\n",
    ],
    ids=["list", "tuple", "condition", "conditional expression"],
)
def test_a_return_in_an_arm_that_cannot_run_is_no_return(bound):
    source = (
        _HEAD
        + "    if m0:\n"
        + _drive(1)
        + "    elif m0:\n"
        + _drive(2)
        + "        return\n"
        + bound
        + _drive(3)
    )
    low = _compile(source)
    assert _module_table(low) == _python_table(source) == _export_table(low)


# An arm that no outcome reaches goes on to the loop's next round. The arms
# of the if then meet at the loop's header, so the statements after the if
# are traced in each arm, and each arm binds its own value to their names.
_AFTER_A_CONTINUE = {
    "tuple": "        t = (m1, m2)\n        if t[0]:\n",
    "list": "        t = [m1, m2]\n        if t[0]:\n",
    "dict": "        t = {'a': m1}\n        if t['a']:\n",
    "result": "        t = m1\n        if t:\n",
    "condition": "        t = m1 and m2\n        if t:\n",
    "nested tuple": "        t = (m1, (m2, 0.5), 'x')\n        if t[1][0]:\n",
}


def _continue_in_an_arm_that_cannot_run(bound: str, after: str = "") -> str:
    return (
        _HEAD
        + "    for i in range(2):\n        if m0:\n"
        + _drive(1, "            ")
        + "        elif m0:\n"
        + _drive(2, "            ")
        + "            continue\n"
        + bound
        + _drive(3, "            ")
        + after
        + _drive(4, "    ")
    )


@pytest.mark.parametrize("name", _AFTER_A_CONTINUE)
def test_a_continue_in_an_arm_that_cannot_run_is_no_continue(name):
    source = _continue_in_an_arm_that_cannot_run(_AFTER_A_CONTINUE[name])
    truth = _python_table(source)
    kept = _compile(source, unroll_threshold=0)
    assert _module_table(kept) == truth
    written_out = _compile(source, unroll_threshold=10**6)
    assert _module_table(written_out) == truth == _export_table(written_out)


def test_a_tuple_both_arms_make_of_the_same_items_is_one_value_after_the_if():
    # Read after the loop, and so after the if whose arms each made it.
    source = _continue_in_an_arm_that_cannot_run(
        _AFTER_A_CONTINUE["tuple"], "    if t[1]:\n" + _drive(5)
    )
    low = _compile(source, unroll_threshold=10**6)
    assert _module_table(low) == _python_table(source) == _export_table(low)


@pytest.mark.parametrize("name", ["list", "dict"])
def test_a_list_both_arms_make_is_refused_where_it_is_read_after_the_if(name):
    # Two lists that code may change apart: the name has no value after
    # the if, and the kernel compiles until it reads the name there.
    source = _continue_in_an_arm_that_cannot_run(
        _AFTER_A_CONTINUE[name], "    if len(t) == 2:\n" + _drive(5)
    )
    with pytest.raises(CompilationError, match="'t' would depend on a measurement result"):
        _compile(source, unroll_threshold=10**6)


@pytest.mark.parametrize("made", ["[m1]", "(m1, m2)"])
def test_values_two_arms_make_are_refused_where_read_where_no_arm_was_left_untraced(made):
    # As where an arm was left untraced: nothing says that one statement
    # made both, and the name has no value after the if; a read of it is
    # refused.
    source = (
        _HEAD
        + f"    if m0:\n        t = {made}\n    else:\n        t = {made}\n"
        + _drive(1, "    ")
        + "    if m1:\n"
        + _drive(2)
    )
    _compile(source)
    with pytest.raises(CompilationError, match="'t' would depend on a measurement result"):
        _compile(source + "    u = t\n")


def test_tuples_of_the_same_items_are_one_value_and_nothing_else_is():
    result = IRValue(3, "measurement")
    one = _settled._one
    assert one((result, 1, "a", (2.5, result)), (result, 1, "a", (2.5, result)))
    held = [result]
    assert one((held, 1), (held, 1))
    # Two lists, also inside tuples; other items; another class or length;
    # a bool for a number; two objects.
    assert not one([result, 1], [result, 1]) and not one(([result],), ([result],))
    assert not one((result, 1), (IRValue(4, "measurement"), 1))
    assert not one((result,), [result]) and not one((result,), (result, result))
    assert not one((1,), (True,)) and not one(object(), object())
    # Zeros of two signs are two numbers, also as parts of a complex number.
    negative, again = float("-0.0"), float("-0.0")
    assert one((result, negative), (result, again))
    assert not one((result, 0.0), (result, negative))
    assert not one((complex(1.0, 0.0),), (complex(1.0, negative),))


def test_a_generator_made_before_the_if_keeps_the_refusal_at_the_if():
    # A generator expression is run when it is made, with the values its
    # names have then. Where one made before the if is still to be read,
    # a name both arms bind is refused at the if, as in any trace.
    box = "class Box:\n    def __init__(self, amp):\n        self.amp = amp\n"
    dead = "    if m0:\n        if m0:\n" + _drive(2, "            ")
    arms = "    if m1:\n        o = Box(0.14)\n    else:\n        o = Box(0.15)\n"
    read = "    for v in g:\n        drive(d, square(40, v))\n"
    made = "    o = Box(0.11)\n    g = (o.amp + 0.0 * j for j in range(1))\n"
    with pytest.raises(CompilationError, match="'o' would depend on a measurement result"):
        _compile(box + _HEAD + made + dead + arms + read)
    # Without the generator the name is left without a value, and the
    # kernel compiles until it reads the name.
    _compile(box + _HEAD + "    o = Box(0.11)\n" + dead + arms + _drive(1, "    "))
    # A list rebound after a continue in an arm that cannot run.
    source = (
        _HEAD
        + "    ls = [0.11]\n    g = (ls[0] + 0.0 * j for j in range(1))\n"
        + "    for i in range(1):\n        if m0:\n"
        + _drive(2, "            ")
        + "        elif m0:\n            continue\n        ls = [0.14]\n"
        + read
    )
    with pytest.raises(CompilationError, match="'ls' would depend on a measurement result"):
        _compile(source, unroll_threshold=10**6)


def test_a_condition_made_in_a_kept_loop_and_tested_after_it_is_refused_with_its_reason():
    source = (
        _HEAD
        + "    for i in range(3):\n"
        + _again("m2", "        ")
        + "        c = not m2\n    if c:\n"
        + _drive(1)
    )
    with pytest.raises(CompilationError, match="cannot carry out of the loop yet"):
        _compile(source)
    low = _compile(source, unroll_threshold=10**6)
    assert _module_table(low) == _python_table(source) == _export_table(low)


# The statements after an if with an arm that no outcome reaches make, in
# each arm that is traced, a value of any kind and use it there.
_KINDS = """
import dataclasses, fractions, functools
import numpy as np
class Box:
    def __init__(self, amp):
        self.amp = amp
@dataclasses.dataclass
class P:
    amp: float
@dataclasses.dataclass(frozen=True)
class FP:
    amp: float
def mk(v):
    return v
"""
_MADE_AFTER = {
    "instance": ("o = Box(0.13)", "drive(d, square(40, o.amp))"),
    "instance, unused": ("o = Box(0.13)", "drive(d, square(40, 0.13))"),
    "dataclass": ("p = P(0.13)", "drive(d, square(40, p.amp))"),
    "frozen dataclass": ("p = FP(0.13)", "drive(d, square(40, p.amp))"),
    "array": ("a = np.array([0.13, 0.14])", "drive(d, square(40, float(a[0])))"),
    "arange": ("a = np.arange(3)", "drive(d, square(40, 0.13 + 0.01 * int(a[1])))"),
    "NumPy scalar": ("a = np.float64(0.13)", "drive(d, square(40, float(a)))"),
    "range": ("rg = range(2)", "for j in rg:\n    drive(d, square(40, 0.13))"),
    "partial": ("g = functools.partial(mk, 0.13)", "drive(d, square(40, g()))"),
    "iterator": ("it = iter((0.13, 0.14))", "drive(d, square(40, next(it)))"),
    "generator": (
        "g = (v for v in (m1, m2))",
        "for v in g:\n    if v:\n        drive(d, square(40, 0.13))",
    ),
    "slice": ("sl = slice(0, 1)", "drive(d, square(40, (0.13, 0.14)[sl][0]))"),
    "fraction": ("fr = fractions.Fraction(13, 100)", "drive(d, square(40, float(fr)))"),
    "set": ("st = {1, 2}", "if 1 in st:\n    drive(d, square(40, 0.13))"),
    "list of numbers": ("ls = [0.13, 0.14]", "drive(d, square(40, ls[0]))"),
    "list of results": ("ls = [m1, m2]", "if ls[0]:\n    drive(d, square(40, 0.13))"),
    "dict": ("dd = {1: 0.13}", "drive(d, square(40, dd[1]))"),
    "tuple with a list": ("t = ([m1], 0.13)", "if t[0][0]:\n    drive(d, square(40, t[1]))"),
    "waveform": ("w = square(40, 0.13)", "drive(d, w)"),
    "readout": (
        "x = readout(r, square(200, 0.0509))\nsync(d, r)",
        "if x:\n    drive(d, square(40, 0.13))",
    ),
    "kept condition": ("c = m1 and m2", "if c:\n    drive(d, square(40, 0.13))"),
    "chosen number": (
        "n = (1 if m1 else 0) + (2 if m2 else 0)",
        "if n == 3:\n    drive(d, square(40, 0.13))",
    ),
    "chosen amplitude": ("w = 0.13 if m1 else 0.14", "drive(d, square(40, w))"),
    "string": ("s = str(1) + str(2)", "if s == str(12):\n    drive(d, square(40, 0.13))"),
    "None": ("x = None", "if x is None:\n    drive(d, square(40, 0.13))"),
}
_ARM_NO_OUTCOME_REACHES = {
    "continue in an elif": (
        "for i in range(2):\n    if m0:\n        drive(d, square(40, 0.11))\n"
        "    elif m0:\n        drive(d, square(40, 0.12))\n        continue\n"
    ),
    "continue in an else": (
        "for i in range(2):\n    if m0:\n        drive(d, square(40, 0.11))\n"
        "    elif not m0:\n        drive(d, square(40, 0.115))\n"
        "    else:\n        drive(d, square(40, 0.12))\n        continue\n"
    ),
    "continue in an if inside": (
        "for i in range(2):\n    if m0:\n        drive(d, square(40, 0.11))\n"
        "        if not m0:\n            continue\n"
    ),
    "return": (
        "if m0:\n    drive(d, square(40, 0.11))\n"
        "elif m0:\n    drive(d, square(40, 0.12))\n    return\n"
    ),
}


def _indented(text: str, pad: str) -> str:
    return "".join(pad + line + "\n" for line in text.split("\n"))


# The cases beside the cover each catch a fault it misses.
@pytest.mark.each_value(keep=["chosen number-return", "set-return", "dict-return"])
@pytest.mark.parametrize("form", _ARM_NO_OUTCOME_REACHES)
@pytest.mark.parametrize("kind", _MADE_AFTER)
def test_a_value_of_any_kind_made_after_an_if_with_an_arm_that_cannot_run(kind, form):
    made, used = _MADE_AFTER[kind]
    pad = "" if form == "return" else "    "
    body = _ARM_NO_OUTCOME_REACHES[form] + _indented(made, pad) + _indented(used, pad)
    source = _KINDS + _HEAD + _indented(body.rstrip("\n"), "    ")
    truth = _python_table(source)
    for threshold in (0, 10**6):
        low = _compile(source, unroll_threshold=threshold)
        assert _module_table(low) == truth, threshold


def test_a_number_an_earlier_if_chose_is_kept_across_a_test_inside_an_arm():
    # `n or 0.25` keeps n across its test of m0, whose arm leaves the
    # number m1 chose: that number is used here, in the arm of m2.
    source = (
        _HEAD
        + "    n = (0.11 if m1 else 0.12) if m0 else 0.0\n"
        + "    if m2:\n        drive(d, square(40, n or 0.25))\n"
    )
    low = _compile(source)
    assert _module_table(low) == _python_table(source) == _export_table(low)


_TESTED_WITH_ITSELF = """
import sys, json
sys.path.insert(0, {root!r})
from tests.kernel.test_settled_tests import _driven, _ifs, _lower, _python
helper = "def same(x):\\n    return x\\n"
body = (
    "    c = m0 and m1 or (not same(m2) and (not not same(m1))"
    " or (not not same(m2) and (not same(m1))))\\n"
    "    if c and c or (not c and (not c)):\\n        drive(d, square(40, 0.11))\\n"
    "    elif c:\\n        drive(d, square(40, 0.12))\\n"
)
low = _lower(3, body, helper)
print(json.dumps([_ifs(low), _driven(low, 3) == _python(3, body, helper)]))
"""


def test_a_kept_condition_tested_with_itself_is_reduced_in_its_own_arms(pytestconfig):
    # Each test of c inside an arm of an earlier test of it is the jump
    # Python takes there: the kernel has the ifs of one test of c, however
    # the compiler of the Python that runs it laid out the condition (8 on
    # CPython 3.12 and 3.13, 14 on 3.14 and 3.15). Tested again in every
    # arm, they are 696 on 3.12 and 64,624 on 3.14, where lowering takes
    # minutes; before, the process crashed.
    script = _TESTED_WITH_ITSELF.format(root=str(pytestconfig.rootpath))
    done = subprocess.run(  # noqa: S603
        [sys.executable, "-c", script], capture_output=True, text=True, timeout=120, check=False
    )
    assert done.returncode == 0, done.stderr[-2000:]
    ifs, right = json.loads(done.stdout)
    assert right and ifs <= 16


@pytest.mark.parametrize(
    "inner",
    [
        # The same condition again, and its opposite kept in another name.
        "        if c:\n"
        + _drive(1, "            ")
        + "        else:\n"
        + _drive(2, "            "),
        "        if nc:\n"
        + _drive(1, "            ")
        + "        else:\n"
        + _drive(2, "            "),
    ],
)
def test_a_kept_condition_tested_in_an_arm_of_an_if_on_it_is_no_if(inner):
    kept = "    c = m0 and m1 or m2\n    nc = not c\n"
    once = _lower(3, kept + "    if c:\n" + _drive(3))
    body = kept + "    if c:\n" + inner + "    else:\n" + inner
    low = _lower(3, body)
    assert _ifs(low) == _ifs(once)
    assert _driven(low, 3) == _python(3, body)


def test_a_loop_kept_as_a_loop_tests_as_one_written_out():
    body = (
        "    for i in range(3):\n        if (m0 and m1) or ((not m0) and m2):\n"
        + _drive(1, "            ")
        + "        else:\n"
        + _drive(2, "            ")
    )
    kept = _lower(3, body, unroll_threshold=0)
    written_out = _lower(3, body, unroll_threshold=10**6)
    # m0, and in each of its arms one more result.
    assert _ifs(kept) == 3 and _ifs(written_out) == 9


def test_simulation_of_a_kept_loop_is_that_of_the_loop_written_out():
    # Qudit a decides m; the body reads b into m, so only round 1 drives
    # where a was set and b is not.
    source = (
        "def k(a, b, c):\n"
        "    f, rf = get_drive_line(c), get_readout_line(c)\n"
        "    ra, rb = get_readout_line(a), get_readout_line(b)\n"
        "    z0 = readout(rf, square(100, 0.05))\n"
        "    z1 = readout(rf, square(100, 0.05))\n"
        "    m = readout(ra, square(100, 0.05))\n"
        "    sync(f, rf, ra, rb)\n"
        "    if m:\n"
        "        for i in range(2):\n"
        "            if (z0 and z1) or m:\n"
        "                drive(f, square(40, PI_AMP))\n"
        "            sync(f, rf, ra, rb)\n"
        "            m = readout(rb, square(100, 0.05))\n"
        "            sync(f, rf, ra, rb)\n"
        "    sync(f, rf)\n"
        "    readout(rf, square(100, 0.05))\n"
    )
    plus = np.array([1, 1]) / np.sqrt(2)
    zero = np.array([1, 0])
    state = np.kron(plus, np.kron(zero, zero))  # a in |+>, b and the flag in |0>
    branches = []
    for options in ({}, {"unroll_threshold": 10**6}):
        scope: dict[str, object] = {"PI_AMP": PI_AMP}
        exec(compile(source, "<settled tests>", "exec"), scope)  # noqa: S102
        kernel = pulse.kernel(scope["k"])
        low = pulse.compile(kernel, quantum_system=_DEVICE, **options).lower(*_DEVICE.qudits[:3])
        result = pulse.simulate(low, initial_state=state, levels=2)
        branches.append(sorted((b.levels, round(b.probability, 9)) for b in result.branches))
    assert branches[0] == branches[1]
    # Where a was set the flag is driven once and ends set.
    assert [levels[-1] for levels, _ in branches[0]] == [0, 1]


# ── Tests of answers beside tests of results ─────────────────────────


@pulse.classical(max_latency_ns=0)
def _five() -> int:
    return 5


_ANSWER_HEAD = (
    "def k(q):\n"
    "    d = get_drive_line(q)\n"
    "    r = get_readout_line(q)\n"
    "    m0 = readout(r, square(200, 0.0501))\n"
    "    m1 = readout(r, square(200, 0.0502))\n"
    "    sync(d, r)\n"
    "    n = five.submit().result()\n"
)
# A body that tests the answer n of a classical call and the results, and
# the ifs it compiles to where a test of a result is settled.
_WITH_AN_ANSWER = {
    "the answer again in an arm of a result": (
        "    if n == 5:\n        if m0:\n            if n == 5:\n"
        + _drive(1, _P4)
        + "            else:\n"
        + _drive(2, _P4),
        None,
    ),
    "a result again beside the answer": (
        "    if m0:\n        if n == 5 and m0:\n"
        + _drive(1, _P3)
        + "        else:\n"
        + _drive(2, _P3),
        2,
    ),
    "or of the answer and a result": (
        "    if n == 5 or m0:\n        if m0:\n"
        + _drive(1, _P3)
        + "        elif n == 5:\n"
        + _drive(2, _P3)
        + "        else:\n"
        + _drive(3, _P3),
        None,
    ),
    "a chain": (
        "    if m0 and n == 5:\n"
        + _drive(1)
        + "    elif m0 and not n == 5:\n"
        + _drive(2)
        + "    elif m0:\n"
        + _drive(3)
        + "    elif n == 5:\n"
        + _drive(4),
        4,
    ),
    "a number of a result under the answer": (
        "    t = 1 if m0 else 0\n    if n == 5:\n        if t == 1:\n            if m0:\n"
        + _drive(1, _P4)
        + "            else:\n"
        + _drive(2, _P4)
        + "        else:\n"
        + _drive(3, _P3),
        2,
    ),
    "the answer's condition kept beside a result": (
        "    c = n == 5\n    x = c and m0\n    if m0:\n        if x:\n"
        + _drive(1, _P3)
        + "        else:\n"
        + _drive(2, _P3),
        None,
    ),
    "the answer's condition in its own arm": (
        "    c = n == 5\n    if c:\n        if m0:\n            if c and m0:\n"
        + _drive(1, _P4)
        + "            else:\n"
        + _drive(2, _P4),
        None,
    ),
}


def _plays(low: pulse.ScheduledKernel, outcomes: tuple[int, ...], answer: int) -> list[float]:
    """What the program *low* drives for *outcomes* of its readouts, in
    order, where each classical call answers *answer*: the program is
    walked from each readout or call to the next, a call's answer bound
    when it is due."""
    arguments = _schedule_args(low.options, low.clocks)
    module = low._concrete().simulation_module(*arguments)
    path: list[list[int]] = []
    left = iter(outcomes)
    while True:
        found = module.next_measurement(path)
        call = module.next_call(path)
        if call is not None and (found is None or call[1] < found[4] - 1e-9):
            module = module.bind_call(call[0], [float(answer)], *arguments)
        elif found is None:
            break
        else:
            path.append([found[0], *found[1], next(left)])
    amplitudes = _drive_amplitudes(module.print())
    return sorted(
        amplitude
        for index, *_ in module.drive_frames(path)[0]
        for amplitude in [amplitudes[index][0]] * amplitudes[index][1]
    )


@pytest.mark.parametrize("name", _WITH_AN_ANSWER)
def test_tests_of_an_answer_and_of_results_drive_what_python_runs(name):
    body, ifs = _WITH_AN_ANSWER[name]
    scope: dict[str, object] = {"five": _five}
    exec(compile(_ANSWER_HEAD + body, "<settled tests>", "exec"), scope)  # noqa: S102
    low = pulse.compile(pulse.kernel(scope["k"]), quantum_system=_DEVICE).lower(_DEVICE.qudits[0])
    if ifs is not None:
        assert _ifs(low) == ifs
    driven: list[float] = []
    plain = {
        "drive": lambda line, amplitude: driven.append(amplitude),
        "square": lambda duration, amplitude: round(amplitude, 6),
    }
    exec(compile("def run(d, m0, m1, n):\n" + body + "    return\n", "<plain>", "exec"), plain)  # noqa: S102
    for answer in (5, 6):
        for outcomes in itertools.product((0, 1), repeat=2):
            driven.clear()
            plain["run"](None, bool(outcomes[0]), bool(outcomes[1]), answer)  # type: ignore[operator]
            assert _plays(low, outcomes, answer) == sorted(driven), (answer, outcomes)


# ── A settled test in a kernel that has made no readout ──────────────
#
# The names entering a loop are checked where the loop is handed to
# kernel/_loop_entries.py, which the tracer does after a readout. A test
# of an answer's condition held in a name is settled without one.

_NO_READOUT_HEAD = "def k(q):\n    d = get_drive_line(q)\n    n = five.submit().result()\n"
_NO_READOUT_SETTLED = "    if x:\n        if x:\n" + _drive(1, _P3)
_NO_READOUT_LOOP = "    for i in range(3):\n{again}        if y:\n" + _drive(2, _P3)
# `not` of `not` of a comparison of an answer, held in a name, is the i1
# itself. (In two statements: CPython 3.13 and later compile `not not c`
# to the truth of c, which makes no i1.)
_I1 = "    nx = not (n == 5)\n    x = not nx\n    y = x\n"
_I1_AGAIN = "        nx = not (five.submit().result() == 6)\n        x = not nx\n"
# The kernel, and the loops it keeps as loops (None: not looked at).
_NO_READOUT = {
    # The loop would carry the i1 for x, and y would follow x from the
    # second round on.
    "an i1": (_I1 + _NO_READOUT_SETTLED + _NO_READOUT_LOOP.format(again=_I1_AGAIN), 0),
    "not of an i1": (
        "    x = not (n == 5)\n    y = x\n"
        + _NO_READOUT_SETTLED
        + _NO_READOUT_LOOP.format(again="        x = not (five.submit().result() == 6)\n"),
        0,
    ),
    # The test is settled in the body of the loop, which began unchecked:
    # the loops being traced are checked then. A test settled after the
    # loop finds none of them left.
    "an i1, the test settled in the body": (
        _I1
        + "    for i in range(3):\n"
        + "".join("    " + line + "\n" for line in _NO_READOUT_SETTLED.splitlines())
        + _I1_AGAIN
        + "        if y:\n"
        + _drive(2, _P3)
        + "    if y:\n        if y:\n"
        + _drive(3, _P3),
        0,
    ),
    # A loop after the one that was written out, with a settled test in
    # its body and nothing held twice, is kept.
    "an i1, and a loop after the loop that is written out": (
        _I1
        + "    for i in range(3):\n"
        + "".join("    " + line + "\n" for line in _NO_READOUT_SETTLED.splitlines())
        + _I1_AGAIN
        + "        if y:\n"
        + _drive(2, _P3)
        + "    for i in range(3):\n        if y:\n            if y:\n"
        + _drive(3, "                "),
        1,
    ),
    # The loop that is written out is inside a loop with nothing held
    # twice, which stays a loop once the one inside has ended.
    "an i1, the loop that is written out inside a loop that is kept": (
        "    for j in range(2):\n"
        "        nx = not (five.submit().result() == 5)\n"
        "        x = not nx\n"
        "        y = x\n"
        "        for i in range(2):\n"
        + "".join("        " + line + "\n" for line in _NO_READOUT_SETTLED.splitlines())
        + "    "
        + _I1_AGAIN.replace("\n        x", "\n            x")
        + "            if y:\n"
        + _drive(2, "                "),
        1,
    ),
    # The loop that fails is around the one whose body settles the test.
    "an i1, the test settled in a loop inside": (
        _I1
        + "    for j in range(2):\n        for i in range(2):\n"
        + "".join("        " + line + "\n" for line in _NO_READOUT_SETTLED.splitlines())
        + _I1_AGAIN
        + "        if y:\n"
        + _drive(2, _P3),
        None,
    ),
    # A number the i1 chose holds it: its test in the body is on the i1.
    "a number an i1 chose": (
        "    nx = not (n == 5)\n    x = not nx\n    k = 1 if x else 0\n"
        "    for i in range(3):\n" + _I1_AGAIN + "        if k == 1:\n" + _drive(2, _P3),
        0,
    ),
    # The loop around is traced again round by round, from before the test
    # that was settled: the loop inside its first round is checked too.
    "an i1, in a loop that is traced again": (
        _I1
        + "    t = 0\n    for j in range(2):\n        t = t + 1\n"
        + "".join("    " + line + "\n" for line in _NO_READOUT_SETTLED.splitlines())
        + "".join(
            "    " + line + "\n" for line in _NO_READOUT_LOOP.format(again=_I1_AGAIN).splitlines()
        ),
        None,
    ),
    # The same with `not` of the i1 in the names, where nothing but the
    # settled test has the loops looked at: once the loop around has been
    # undone, with the builder back at its count of no readouts, the loop
    # inside its first round is still checked, and written out. In the
    # second round x and y hold two bits, and the loop inside stays one.
    "not of an i1, in a loop that is traced again": (
        "    x = not (n == 5)\n    y = x\n"
        "    t = 0\n    for j in range(2):\n        t = t + 1\n"
        + "".join("    " + line + "\n" for line in _NO_READOUT_SETTLED.splitlines())
        + "".join(
            "    " + line + "\n"
            for line in _NO_READOUT_LOOP.format(
                again="        x = not (five.submit().result() == 6)\n"
            ).splitlines()
        ),
        1,
    ),
}


class _Answers:
    """`five` for a kernel run as plain Python: each call's answer in turn."""

    def __init__(self, answers):
        self.left = iter(answers)

    def submit(self):
        return self

    def result(self):
        return next(self.left)


def _plays_answers(low: pulse.ScheduledKernel, answers: list[int]) -> list[float]:
    """What the program *low*, which reads nothing out, drives where its
    classical calls answer *answers*, in the order they are due."""
    arguments = _schedule_args(low.options, low.clocks)
    module = low._concrete().simulation_module(*arguments)
    left = iter(answers)
    while (call := module.next_call([])) is not None:
        module = module.bind_call(call[0], [float(next(left))], *arguments)
    amplitudes = _drive_amplitudes(module.print())
    return sorted(
        amplitude
        for index, *_ in module.drive_frames([])[0]
        for amplitude in [amplitudes[index][0]] * amplitudes[index][1]
    )


@pytest.mark.parametrize("name", _NO_READOUT)
def test_a_loop_after_a_settled_test_is_checked_in_a_kernel_without_a_readout(name):
    body, _ = _NO_READOUT[name]
    scope: dict[str, object] = {"five": _five}
    exec(compile(_NO_READOUT_HEAD + body, "<settled tests>", "exec"), scope)  # noqa: S102
    kernel = pulse.kernel(scope["k"])
    low = pulse.compile(kernel, quantum_system=_DEVICE, unroll_threshold=0).lower(_DEVICE.qudits[0])
    driven: list[float] = []
    plain: dict[str, object] = {
        "drive": lambda line, amplitude: driven.append(amplitude),
        "square": lambda duration, amplitude: round(amplitude, 6),
        "get_drive_line": lambda q: None,
    }
    for first, later in itertools.product((5, 6), (6, 7)):
        answers = [first] + [later] * 6
        driven.clear()
        plain["five"] = _Answers(answers)
        exec(compile(_NO_READOUT_HEAD + body, "<plain>", "exec"), plain)  # noqa: S102
        plain["k"](None)  # type: ignore[operator]
        assert _plays_answers(low, answers) == sorted(driven), (first, later)


def test_an_answer_made_inside_an_arm_is_refused_where_it_is_used():
    head = _ANSWER_HEAD.replace("    n = five.submit().result()\n", "")
    keep = "    if m0:\n        n = five.submit().result()\n    else:\n        n = 6\n"

    def compiled(source: str) -> None:
        scope: dict[str, object] = {"five": _five}
        exec(compile(source, "<settled tests>", "exec"), scope)  # noqa: S102
        pulse.compile(pulse.kernel(scope["k"]), quantum_system=_DEVICE).lower(_DEVICE.qudits[0])

    # Kept and not used, it is a value the kernel does not need.
    compiled(head + keep + _drive(1, "    "))
    with pytest.raises(CompilationError, match="made inside an arm of that if"):
        compiled(head + keep + "    if n == 5:\n" + _drive(1))


# ── The tracer's own bookkeeping ─────────────────────────────────────


def test_the_truth_kept_for_an_i1_is_that_i1_s_alone():
    # A loop body that is traced again gives its ids to other values: what
    # is kept for the i1 of a condition is not another value's of that id.
    class Builder:
        pass

    builder = Builder()
    bit = IRValue(7, "i1")
    builder._condition_trees = {7: ("truth", {}, bit)}
    assert _kept._tree_of(builder, bit)[0] == "truth"
    assert _kept._tree_of(builder, IRValue(7, "i1")) is None
    assert _kept._tree_of(builder, IRValue(8, "i1")) is None


# What a value that results chose is given before a process's first is made
# (its hash, text and format, its operators, attributes and items, ``**``
# with its bound): each used first in a process of its own.
_FIRST_IN_A_PROCESS = {
    "hash": ("    if 2 in {n}:\n", "known only when the program runs"),
    "dict key": ("    t = {n: 0.11}\n    if 2 in t:\n", "known only when the program runs"),
    "str()": ("    if str(n) == str(2):\n", None),
    "format": ("    if f'{n}' == str(2):\n", "known only when the program runs"),
    "format with a spec": ("    if f'{n:>3}' == '  2':\n", "known only when the program runs"),
    "percent": ("    if ('%s' % n) == str(2):\n", "known only when the program runs"),
    "format()": ("    if format(n) == str(2):\n", None),
    "repr": ("    if type(n) is int:\n", r"cannot trace type\(\) of the value"),
    "invert": ("    if ~n == -3:\n", None),
    "power": ("    if n ** 5000000 > 0:\n", "bits"),
    "and": ("    if n & 2:\n", None),
    "shift": ("    if n << 1 == 4:\n", None),
    "attribute": ("    if n.real == 2:\n", None),
    "item": ("    if n[0]:\n", "'int' object is not subscriptable"),
    "call": ("    if n():\n", "cannot call the value .* it is a value, not a function"),
}
_FIRST = """
import sys, json, re
sys.path.insert(0, {root!r})
from tests.kernel.test_settled_tests import _FIRST_IN_A_PROCESS, _driven, _lower, _python
from cudaq_pulse.kernel.ir_builder import CompilationError
test, refused = _FIRST_IN_A_PROCESS[{name!r}]
body = "    n = 2 if m0 else 1\\n" + test + "        drive(d, square(40, 0.11))\\n"
try:
    low = _lower(2, body)
except CompilationError as error:
    print(json.dumps(bool(refused) and bool(re.search(refused, str(error)))))
else:
    print(json.dumps(refused is None and _driven(low, 2) == _python(2, body)))
"""


@pytest.mark.parametrize("name", _FIRST_IN_A_PROCESS)
def test_what_a_chosen_value_is_given_holds_at_its_first_use_in_a_process(name, pytestconfig):
    script = _FIRST.format(root=str(pytestconfig.rootpath), name=name)
    done = subprocess.run(  # noqa: S603
        [sys.executable, "-c", script], capture_output=True, text=True, timeout=120, check=False
    )
    assert (done.returncode, done.stdout.strip()) == (0, "true"), done.stderr[-2000:]


# A kernel compiles to the same program, and runs its host code as often,
# whether it is a process's first or not: three compiles in a process of
# its own, the first being the process's first use of the operator.
_HOST = """
import operator
COUNT = [0]
class Tab:
    def __getitem__(self, i):
        COUNT[0] += 1
        return 0.11 + 0.01 * (i & 1)
class Acc:
    def __add__(self, other):
        COUNT[0] += 1
        return 0.11 + 0.01 * (other & 1)
    __radd__ = __add__
TAB = Tab()
ACC = Acc()
"""
_FIRST_AND_LATER = {
    "an item of a host object": "    drive(d, square(40, TAB[n]))\n",
    "a host __add__": "    drive(d, square(40, ACC + n))\n",
    "a host __radd__": "    drive(d, square(40, n + ACC))\n",
    "operator.and_": "    if operator.and_(n, 2):\n        drive(d, square(40, 0.11))\n",
    "getattr": "    x = 0.11 if m1 else 0.12\n    drive(d, square(40, getattr(x, 'real')))\n",
    "a method": "    if n.bit_length() == 2:\n        drive(d, square(40, 0.11))\n",
    "in a comprehension": (
        "    vals = [n & 2 for j in range(1)]\n    if vals[0]:\n"
        "        drive(d, square(40, 0.11))\n"
    ),
}
_THRICE = """
import sys, json
sys.path.insert(0, {root!r})
from tests.kernel import test_settled_tests as t
body = "    n = 2 if m0 else 1\\n" + t._FIRST_AND_LATER[{name!r}]
shared = {{}}
exec(t._HOST, shared)
seen = []
for _ in range(3):
    shared["COUNT"][0] = 0
    low = t._lower(2, body, scope=shared)
    seen.append([shared["COUNT"][0], repr(sorted(t._driven(low, 2).items()))])
truth = repr(sorted(t._python(2, body, "", shared).items()))
print(json.dumps(seen[0] == seen[1] == seen[2] and seen[0][1] == truth))
"""
_THREADS = """
import sys, json, threading
sys.path.insert(0, {root!r})
from tests.kernel import test_settled_tests as t
body = "    n = 2 if m0 else 1\\n" + {test!r} + "        drive(d, square(40, 0.11))\\n"
truth = t._python(2, body)
start = threading.Barrier(8)
seen = []
def compiled():
    start.wait()
    try:
        seen.append(t._driven(t._lower(2, body), 2) == truth)
    except Exception as error:
        seen.append(repr(error)[:200])
threads = [threading.Thread(target=compiled) for _ in range(8)]
for thread in threads:
    thread.start()
for thread in threads:
    thread.join()
print(json.dumps(seen == [True] * 8) if seen == [True] * 8 else json.dumps(seen))
"""


@pytest.mark.parametrize("name", _FIRST_AND_LATER)
def test_a_process_s_first_compile_is_as_its_later_ones(name, pytestconfig):
    script = _THRICE.format(root=str(pytestconfig.rootpath), name=name)
    done = subprocess.run(  # noqa: S603
        [sys.executable, "-c", script], capture_output=True, text=True, timeout=120, check=False
    )
    assert (done.returncode, done.stdout.strip()) == (0, "true"), done.stderr[-2000:]


@pytest.mark.parametrize(
    "test", ["    if n & 2:\n", "    if n << 1 == 4:\n", "    if n.bit_length() == 2:\n"]
)
def test_eight_threads_compile_a_process_s_first_use_alike(test, pytestconfig):
    script = _THREADS.format(root=str(pytestconfig.rootpath), test=test)
    done = subprocess.run(  # noqa: S603
        [sys.executable, "-c", script], capture_output=True, text=True, timeout=120, check=False
    )
    assert (done.returncode, done.stdout.strip()) == (0, "true"), (
        done.stdout[-600:] + done.stderr[-1500:]
    )


_GIVEN_ONCE = """
import sys, json
sys.path.insert(0, {root!r})
from tests.kernel import test_settled_tests as t
from cudaq_pulse.kernel import _conditions
from cudaq_pulse.kernel._emitter import _Choice
t._lower(2, "    n = 2 if m0 else 1\\n    if n & 2:\\n        drive(d, square(40, 0.11))\\n")
given = dict(_Choice.__dict__)
_conditions.stand_ins()
print(json.dumps(all(_Choice.__dict__[name] is given[name] for name in _conditions._STAND_INS)))
"""


def test_the_stand_ins_do_not_take_the_place_of_what_a_choice_was_given(pytestconfig):
    # As a second thread would ask for them while the first made its choice.
    script = _GIVEN_ONCE.format(root=str(pytestconfig.rootpath))
    done = subprocess.run(  # noqa: S603
        [sys.executable, "-c", script], capture_output=True, text=True, timeout=120, check=False
    )
    assert (done.returncode, done.stdout.strip()) == (0, "true"), done.stderr[-2000:]


def test_nothing_is_kept_for_a_trace_until_its_first_if():
    # The lines of a trace have no journal until its first if; from then
    # on it is None outside every arm and a dict inside one. They hold
    # what they hold in slots, and have no dict.
    assert {"journal", "entering"} <= set(_Lines.__slots__)
    assert not hasattr(_Lines(), "journal") and not hasattr(_Lines(), "__dict__")
    seen = []
    real = PulseIREmitter._trace_arm

    def spy(self, *args):
        seen.append(self._lines.journal.__class__)
        return real(self, *args)

    PulseIREmitter._trace_arm = spy  # type: ignore[method-assign]
    try:
        _lower(2, "    if m0:\n        if m1:\n" + _drive(1, "            "))
    finally:
        PulseIREmitter._trace_arm = real  # type: ignore[method-assign]
    assert len(seen) >= 2 and set(seen) == {dict}
