# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# RUN: %python %s | FileCheck --strict-whitespace %s

# Kernels whose tests of measurement results are settled inside arms and
# loops; the ifs and loops they keep. Replaces, from
# tests/kernel/test_settled_tests.py, the IR checks of:
#   test_a_test_whose_value_is_used_stays_an_if_in_a_last_statement
#   test_a_helper_s_returned_conditional_expression_stays_an_if_and_its_statement_is_settled
#   test_a_name_the_loop_s_body_rebinds_is_tested_in_every_round
#   test_an_arm_settles_a_test_in_a_kept_loop_whose_body_does_not_bind_it
#   test_a_test_in_a_kept_loop_s_body_settles_the_tests_inside_its_arms
#   test_what_was_made_before_a_loop_is_what_it_was_in_every_round
#   test_two_names_of_a_result_that_a_loop_s_body_rebinds_are_two_values
#   test_a_continue_in_an_arm_that_cannot_run_is_no_continue
#   test_a_loop_kept_as_a_loop_tests_as_one_written_out
#   test_simulation_of_a_kept_loop_is_that_of_the_loop_written_out
#   test_a_loop_after_a_settled_test_is_checked_in_a_kernel_without_a_readout
#   test_the_python_object_builder_traces_the_same_ifs
#   test_the_python_object_builder_knows_each_arm_s_truth_in_loops_too
# A list of op kinds is printed one kind a line.

import math
import re
import sys
from pathlib import Path

import cudaq_pulse as pulse
from cudaq_pulse.kernel.bytecode_bridge import compile_kernel_bytecode
from cudaq_pulse.quantum_systems import PhysicalQudit

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tests._handles import Q  # noqa: E402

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


def _drive(k: int, pad: str = "        ") -> str:
    return f"{pad}drive(d, square(40, {0.1 + 0.01 * k:.2f}))\n"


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


@pulse.classical(max_latency_ns=0)
def _five() -> int:
    return 5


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


def slug(name):
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def case(name, text):
    print(f"// CASE: {name}")
    print(text)


def traced_kinds(source):
    scope = {}
    exec(compile(source, "<settled tests>", "exec"), scope)  # noqa: S102
    return "\n".join(op.kind for op in compile_kernel_bytecode(scope["k"])(Q[0]).ops)


# test_a_test_whose_value_is_used_stays_an_if_in_a_last_statement
USED = [
    ("conditional_expression", "        x = 0.6 if m0 else 0.7\n"),
    ("in_an_operation", "        x = (4 if m0 else 0) | 1\n"),
    ("and", "        x = m0 and m1\n"),
    ("in_a_call", "        drive(d, square(40, 0.6 if m0 else 0.7))\n"),
    ("in_a_loop", "        for i in range(3):\n            x = (4 if m0 else 0) | i\n"),
]
for name, last in USED:
    case(f"used_{name}", traced_kinds(_source(2, "    if m0:\n" + last)[0]))
    case(f"used_{name}_and_a_drive", traced_kinds(_source(2, "    if m0:\n" + last + _drive(1))[0]))
case(
    "used_a_statement_there",
    traced_kinds(_source(2, "    if m0:\n        if m0:\n" + _drive(1, _P3))[0]),
)

# test_a_helper_s_returned_conditional_expression_stays_an_if_and_its_statement_is_settled
PICK = "def pick(m):\n    return 0.6 if m else 0.7\n"
FLAG = (
    "def flag(d, m):\n    if m:\n        drive(d, square(40, 0.1))\n        return 1\n"
    "    return 1\n"
)
BOTH = "def both(d, m):\n    if m:\n        drive(d, square(40, 0.1))\n    return 1\n"
case("helper_pick", traced_kinds(_source(2, "    if m0:\n        x = pick(m0)\n", PICK)[0]))
case("helper_flag", traced_kinds(_source(2, "    if m0:\n        flag(d, m0)\n", FLAG)[0]))
case("helper_both", traced_kinds(_source(2, "    if m0:\n        both(d, m0)\n", BOTH)[0]))

# test_a_name_the_loop_s_body_rebinds_is_tested_in_every_round
for name, source in _REBOUND_IN_A_LOOP.items():
    case(f"rebound_{slug(name)}", _compile(source).mlir())
    case(f"rebound_{slug(name)}_written_out", _compile(source, unroll_threshold=10**6).mlir())

# test_an_arm_settles_a_test_in_a_kept_loop_whose_body_does_not_bind_it
# (not rebound: the arm settles the test in the body)
text = _compile(
    _HEAD
    + "    if m0:\n        for i in range(3):\n"
    + _P3
    + "if m0:\n"
    + _drive(1, _P4)
    + _again("m1", _P3)
).mlir()
case("one_body", text)
case("one_body_ifs", text)

# test_an_arm_settles_a_test_in_a_kept_loop_whose_body_does_not_bind_it
# (a number: the arm settles m0, the test is of m1 alone)
text = _compile(
    _HEAD
    + "    lo = 1 if m0 else 0\n    hi = 2 if m1 else 0\n"
    + "    if m0:\n        for i in range(3):\n"
    + _P3
    + "if lo + hi == 3:\n"
    + _drive(1, _P4)
    + _again("m2", _P3)
).mlir()
case("a_number", text)

# test_an_arm_settles_a_test_in_a_kept_loop_whose_body_does_not_bind_it
# (an else arm, loops of loops, and a body that binds the name on every
# path or on some: kept, then written out)
_IN_ARM = "    if m0:\n        for i in range(3):\n"
_ACROSS = {
    "else_arm": _HEAD
    + "    if m0:\n        pass\n    else:\n        for i in range(3):\n"
    + _P3
    + "if m0:\n"
    + _drive(1, _P4)
    + _P3
    + "else:\n"
    + _drive(2, _P4)
    + _again("m1", _P3),
    "nested": _HEAD
    + "    if m0:\n        for i in range(2):\n            for j in range(2):\n"
    + _P4
    + "if m0:\n"
    + _drive(1, _P5)
    + _again("m1", _P4),
    "rebound": _HEAD + _IN_ARM + _P3 + "if m0:\n" + _drive(1, _P4) + _again("m0", _P3),
    "rebound_on_some_paths": _HEAD
    + _IN_ARM
    + _P3
    + "if m0:\n"
    + _drive(1, _P4)
    + _P3
    + "if m1:\n"
    + _again("m0", _P4)
    + _again("m2", _P3),
}
for name, source in _ACROSS.items():
    case(f"across_{name}", _compile(source).mlir())
    case(f"across_{name}_written_out", _compile(source, unroll_threshold=10**6).mlir())

# test_a_test_in_a_kept_loop_s_body_settles_the_tests_inside_its_arms
text = _compile(
    _HEAD
    + "    for i in range(3):\n        if m0:\n            if m0 and m1:\n"
    + _drive(1, _P4)
    + "            else:\n"
    + _drive(2, _P4)
    + _again("m0", "        ")
).mlir()
case("inside_its_arms", text)
case("inside_its_arms_ifs", text)

# test_what_was_made_before_a_loop_is_what_it_was_in_every_round
for name, (body, _) in _BEFORE_A_LOOP.items():
    case(f"before_{slug(name)}", _compile(_HEAD + body, unroll_threshold=0).mlir())
    case(f"before_{slug(name)}_written_out", _compile(_HEAD + body, unroll_threshold=10**6).mlir())

# test_two_names_of_a_result_that_a_loop_s_body_rebinds_are_two_values
text = _compile(
    _HEAD
    + "    a = m1\n    if m2:\n        if m2:\n"
    + _drive(1, _P3)
    + "        else:\n            m1 = m0\n"
    + _LOOP
    + "        if m0:\n"
    + _drive(2, _P3)
    + "        else:\n            m1 = m0\n            a = m2\n",
    unroll_threshold=0,
).mlir()
case("two_names", text)

# test_a_continue_in_an_arm_that_cannot_run_is_no_continue
for name, bound in _AFTER_A_CONTINUE.items():
    case(
        f"continue_{slug(name)}",
        _compile(_continue_in_an_arm_that_cannot_run(bound), unroll_threshold=0).mlir(),
    )

# test_a_loop_kept_as_a_loop_tests_as_one_written_out
body = (
    "    for i in range(3):\n        if (m0 and m1) or ((not m0) and m2):\n"
    + _drive(1, "            ")
    + "        else:\n"
    + _drive(2, "            ")
)
case("as_one_written_out_kept", _lower(3, body, unroll_threshold=0).mlir())
case("as_one_written_out", _lower(3, body, unroll_threshold=10**6).mlir())

# test_simulation_of_a_kept_loop_is_that_of_the_loop_written_out
SIMULATED = (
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
for name, options in (("kept", {}), ("written_out", {"unroll_threshold": 10**6})):
    scope = {"PI_AMP": PI_AMP}
    exec(compile(SIMULATED, "<settled tests>", "exec"), scope)  # noqa: S102
    kernel = pulse.kernel(scope["k"])
    low = pulse.compile(kernel, quantum_system=_DEVICE, **options).lower(*_DEVICE.qudits[:3])
    case(f"simulated_{name}", low.mlir())

# test_a_loop_after_a_settled_test_is_checked_in_a_kernel_without_a_readout
for name, (body, _) in _NO_READOUT.items():
    scope = {"five": _five}
    exec(compile(_NO_READOUT_HEAD + body, "<settled tests>", "exec"), scope)  # noqa: S102
    kernel = pulse.kernel(scope["k"])
    low = pulse.compile(kernel, quantum_system=_DEVICE, unroll_threshold=0).lower(_DEVICE.qudits[0])
    case(f"no_readout_{slug(name)}", low.mlir())


# test_the_python_object_builder_traces_the_same_ifs
def k(q):
    d = get_drive_line(q)
    r = get_readout_line(q)
    m0 = readout(r, square(200, 0.05))
    m1 = readout(r, square(200, 0.05))
    m2 = readout(r, square(200, 0.05))
    sync(d, r)
    if (m0 and m1) or ((not m0) and m2):
        drive(d, square(40, 0.1))
    elif m0:
        drive(d, square(40, 0.2))
    if m1:
        amp = 0.2
    else:
        amp = 0.3
    drive(d, square(40, amp))


kinds = "\n".join(op.kind for op in compile_kernel_bytecode(k)(Q[0]).ops)
case("same_ifs", kinds)
case("same_ifs_drives", kinds)


# test_the_python_object_builder_knows_each_arm_s_truth_in_loops_too
# (the first loop rebinds m0 and tests it; the second does not, and
# the else arm settles its test)
def k(q):
    d = get_drive_line(q)
    r = get_readout_line(q)
    m0 = readout(r, square(200, 0.05))
    sync(d, r)
    if m0:
        if m0:
            drive(d, square(40, 0.1))
            drive(d, square(40, 0.1))
        else:
            drive(d, square(40, 0.2))
        for _ in range(200):
            if m0:
                drive(d, square(40, 0.3))
            sync(d, r)
            m0 = readout(r, square(200, 0.05))
            sync(d, r)
    else:
        if m0:
            drive(d, square(40, 0.4))
        else:
            drive(d, square(40, 0.5))
            drive(d, square(40, 0.5))
            drive(d, square(40, 0.5))
        for _ in range(200):
            if m0:
                drive(d, square(40, 0.6))


kinds = "\n".join(op.kind for op in compile_kernel_bytecode(k)(Q[0]).ops)
case("each_arm_loops", kinds)
case("each_arm_ifs", kinds)
case("each_arm_drives", kinds)

# CHECK-LABEL: // CASE: used_conditional_expression{{$}}
# CHECK-COUNT-2: {{^}}scf.if{{$}}
# CHECK-NOT: {{^}}scf.if{{$}}

# CHECK-LABEL: // CASE: used_conditional_expression_and_a_drive{{$}}
# CHECK-COUNT-2: {{^}}scf.if{{$}}
# CHECK-NOT: {{^}}scf.if{{$}}

# CHECK-LABEL: // CASE: used_in_an_operation{{$}}
# CHECK-COUNT-2: {{^}}scf.if{{$}}
# CHECK-NOT: {{^}}scf.if{{$}}

# CHECK-LABEL: // CASE: used_in_an_operation_and_a_drive{{$}}
# CHECK-COUNT-2: {{^}}scf.if{{$}}
# CHECK-NOT: {{^}}scf.if{{$}}

# CHECK-LABEL: // CASE: used_and{{$}}
# CHECK-COUNT-2: {{^}}scf.if{{$}}
# CHECK-NOT: {{^}}scf.if{{$}}

# CHECK-LABEL: // CASE: used_and_and_a_drive{{$}}
# CHECK-COUNT-2: {{^}}scf.if{{$}}
# CHECK-NOT: {{^}}scf.if{{$}}

# CHECK-LABEL: // CASE: used_in_a_call{{$}}
# CHECK-COUNT-3: {{^}}scf.if{{$}}
# CHECK-NOT: {{^}}scf.if{{$}}

# CHECK-LABEL: // CASE: used_in_a_call_and_a_drive{{$}}
# CHECK-COUNT-3: {{^}}scf.if{{$}}
# CHECK-NOT: {{^}}scf.if{{$}}

# CHECK-LABEL: // CASE: used_in_a_loop{{$}}
# CHECK-COUNT-4: {{^}}scf.if{{$}}
# CHECK-NOT: {{^}}scf.if{{$}}

# CHECK-LABEL: // CASE: used_in_a_loop_and_a_drive{{$}}
# CHECK-COUNT-4: {{^}}scf.if{{$}}
# CHECK-NOT: {{^}}scf.if{{$}}

# CHECK-LABEL: // CASE: used_a_statement_there{{$}}
# CHECK: {{^}}scf.if{{$}}
# CHECK-NOT: {{^}}scf.if{{$}}

# CHECK-LABEL: // CASE: helper_pick{{$}}
# CHECK-COUNT-2: {{^}}scf.if{{$}}
# CHECK-NOT: {{^}}scf.if{{$}}

# CHECK-LABEL: // CASE: helper_flag{{$}}
# CHECK: {{^}}scf.if{{$}}
# CHECK-NOT: {{^}}scf.if{{$}}

# CHECK-LABEL: // CASE: helper_both{{$}}
# CHECK: {{^}}scf.if{{$}}
# CHECK-NOT: {{^}}scf.if{{$}}

# CHECK-LABEL: // CASE: rebound_then_arm{{$}}
# CHECK: scf.for
# CHECK: scf.if

# CHECK-LABEL: // CASE: rebound_then_arm_written_out{{$}}
# CHECK-NOT: scf.for

# CHECK-LABEL: // CASE: rebound_else_arm{{$}}
# CHECK: scf.for
# CHECK: scf.if

# CHECK-LABEL: // CASE: rebound_else_arm_written_out{{$}}
# CHECK-NOT: scf.for

# CHECK-LABEL: // CASE: rebound_elif_in_the_body{{$}}
# CHECK: scf.for
# CHECK: scf.if

# CHECK-LABEL: // CASE: rebound_elif_in_the_body_written_out{{$}}
# CHECK-NOT: scf.for

# CHECK-LABEL: // CASE: rebound_in_a_helper{{$}}
# CHECK: scf.for
# CHECK: scf.if

# CHECK-LABEL: // CASE: rebound_in_a_helper_written_out{{$}}
# CHECK-NOT: scf.for

# CHECK-LABEL: // CASE: rebound_two_loops{{$}}
# CHECK: scf.for
# CHECK: scf.if

# CHECK-LABEL: // CASE: rebound_two_loops_written_out{{$}}
# CHECK-NOT: scf.for

# CHECK-LABEL: // CASE: rebound_rebound_in_the_inner_loop{{$}}
# CHECK: scf.for
# CHECK: scf.if

# CHECK-LABEL: // CASE: rebound_rebound_in_the_inner_loop_written_out{{$}}
# CHECK-NOT: scf.for

# CHECK-LABEL: // CASE: rebound_an_or_around_the_loop{{$}}
# CHECK: scf.for
# CHECK: scf.if

# CHECK-LABEL: // CASE: rebound_an_or_around_the_loop_written_out{{$}}
# CHECK-NOT: scf.for

# CHECK-LABEL: // CASE: rebound_a_kept_condition_around_the_loop{{$}}
# CHECK: scf.for
# CHECK: scf.if

# CHECK-LABEL: // CASE: rebound_a_kept_condition_around_the_loop_written_out{{$}}
# CHECK-NOT: scf.for

# CHECK-LABEL: // CASE: one_body{{$}}
# CHECK: scf.for

# CHECK-LABEL: // CASE: one_body_ifs{{$}}
# CHECK-COUNT-1: scf.if
# CHECK-NOT: scf.if

# CHECK-LABEL: // CASE: a_number{{$}}
# CHECK: scf.for
# CHECK-COUNT-1: scf.if
# CHECK-NOT: scf.if

# CHECK-LABEL: // CASE: across_else_arm{{$}}
# CHECK-COUNT-1: scf.if
# CHECK-NOT: scf.if
# CHECK: scf.for
# CHECK-NOT: scf.if

# CHECK-LABEL: // CASE: across_else_arm_written_out{{$}}
# CHECK-COUNT-1: scf.if
# CHECK-NOT: scf.if

# CHECK-LABEL: // CASE: across_nested{{$}}
# CHECK-COUNT-1: scf.if
# CHECK-NOT: scf.if
# CHECK: scf.for
# CHECK-NOT: scf.if

# CHECK-LABEL: // CASE: across_nested_written_out{{$}}
# CHECK-COUNT-1: scf.if
# CHECK-NOT: scf.if

# CHECK-LABEL: // CASE: across_rebound{{$}}
# CHECK: scf.if
# CHECK: scf.for
# CHECK-COUNT-1: scf.if
# CHECK-NOT: scf.if

# CHECK-LABEL: // CASE: across_rebound_written_out{{$}}
# CHECK-COUNT-3: scf.if
# CHECK-NOT: scf.if

# CHECK-LABEL: // CASE: across_rebound_on_some_paths{{$}}
# CHECK: scf.if
# CHECK: scf.for
# CHECK-COUNT-2: scf.if
# CHECK-NOT: scf.if

# CHECK-LABEL: // CASE: across_rebound_on_some_paths_written_out{{$}}
# CHECK-COUNT-6: scf.if
# CHECK-NOT: scf.if

# CHECK-LABEL: // CASE: inside_its_arms{{$}}
# CHECK: scf.for

# CHECK-LABEL: // CASE: inside_its_arms_ifs{{$}}
# CHECK-COUNT-2: scf.if
# CHECK-NOT: scf.if

# CHECK-LABEL: // CASE: before_a_kept_condition{{$}}
# CHECK: scf.for

# CHECK-LABEL: // CASE: before_a_kept_condition_written_out{{$}}
# CHECK-NOT: scf.for

# CHECK-LABEL: // CASE: before_a_kept_condition_its_result_read_in_the_body{{$}}
# CHECK: scf.for

# CHECK-LABEL: // CASE: before_a_kept_condition_its_result_read_in_the_body_written_out{{$}}
# CHECK-NOT: scf.for

# CHECK-LABEL: // CASE: before_a_kept_condition_after_a_test_that_was_settled{{$}}
# CHECK: scf.for

# CHECK-LABEL: // CASE: before_a_kept_condition_after_a_test_that_was_settled_written_out{{$}}
# CHECK-NOT: scf.for

# CHECK-LABEL: // CASE: before_a_kept_condition_in_one_expression{{$}}
# CHECK: scf.for

# CHECK-LABEL: // CASE: before_a_kept_condition_in_one_expression_written_out{{$}}
# CHECK-NOT: scf.for

# CHECK-LABEL: // CASE: before_a_kept_condition_in_one_expression_its_result_read_in_the_body{{$}}
# CHECK: scf.for

# CHECK-LABEL: // CASE: before_a_kept_condition_in_one_expression_its_result_read_in_the_body_written_out{{$}}
# CHECK-NOT: scf.for

# CHECK-LABEL: // CASE: before_a_kept_condition_of_the_result_the_body_rebinds{{$}}
# CHECK: scf.for

# CHECK-LABEL: // CASE: before_a_kept_condition_of_the_result_the_body_rebinds_written_out{{$}}
# CHECK-NOT: scf.for

# CHECK-LABEL: // CASE: before_a_kept_condition_never_tested_before_after_a_test_that_was_settled{{$}}
# CHECK-NOT: scf.for

# CHECK-LABEL: // CASE: before_a_kept_condition_never_tested_before_after_a_test_that_was_settled_written_out{{$}}
# CHECK-NOT: scf.for

# CHECK-LABEL: // CASE: before_a_kept_condition_of_results_the_body_leaves{{$}}
# CHECK: scf.for

# CHECK-LABEL: // CASE: before_a_kept_condition_of_results_the_body_leaves_written_out{{$}}
# CHECK-NOT: scf.for

# CHECK-LABEL: // CASE: before_a_number{{$}}
# CHECK: scf.for

# CHECK-LABEL: // CASE: before_a_number_written_out{{$}}
# CHECK-NOT: scf.for

# CHECK-LABEL: // CASE: before_a_number_in_an_arm_of_its_result{{$}}
# CHECK: scf.for

# CHECK-LABEL: // CASE: before_a_number_in_an_arm_of_its_result_written_out{{$}}
# CHECK-NOT: scf.for

# CHECK-LABEL: // CASE: before_a_number_of_one_result{{$}}
# CHECK: scf.for

# CHECK-LABEL: // CASE: before_a_number_of_one_result_written_out{{$}}
# CHECK-NOT: scf.for

# CHECK-LABEL: // CASE: before_another_name_after_a_condition_that_was_settled{{$}}
# CHECK-NOT: scf.for

# CHECK-LABEL: // CASE: before_another_name_after_a_condition_that_was_settled_written_out{{$}}
# CHECK-NOT: scf.for

# CHECK-LABEL: // CASE: before_a_number_after_a_test_that_was_settled{{$}}
# CHECK-NOT: scf.for

# CHECK-LABEL: // CASE: before_a_number_after_a_test_that_was_settled_written_out{{$}}
# CHECK-NOT: scf.for

# CHECK-LABEL: // CASE: before_a_number_tested_in_a_loop_inside_the_loop_that_rebinds_its_result{{$}}
# CHECK: scf.for

# CHECK-LABEL: // CASE: before_a_number_tested_in_a_loop_inside_the_loop_that_rebinds_its_result_written_out{{$}}
# CHECK-NOT: scf.for

# CHECK-LABEL: // CASE: before_another_name_made_in_a_loop_around_the_loop_that_rebinds_the_result{{$}}
# CHECK: scf.for

# CHECK-LABEL: // CASE: before_another_name_made_in_a_loop_around_the_loop_that_rebinds_the_result_written_out{{$}}
# CHECK-NOT: scf.for

# CHECK-LABEL: // CASE: before_a_list_after_an_arm_that_cannot_run{{$}}
# CHECK-NOT: scf.for

# CHECK-LABEL: // CASE: before_a_list_after_an_arm_that_cannot_run_written_out{{$}}
# CHECK-NOT: scf.for

# CHECK-LABEL: // CASE: before_another_name_tested_in_an_arm_of_the_result{{$}}
# CHECK: scf.for

# CHECK-LABEL: // CASE: before_another_name_tested_in_an_arm_of_the_result_written_out{{$}}
# CHECK-NOT: scf.for

# CHECK-LABEL: // CASE: two_names{{$}}
# CHECK-NOT: scf.for

# CHECK-LABEL: // CASE: continue_tuple{{$}}
# CHECK: scf.for

# CHECK-LABEL: // CASE: continue_list{{$}}
# CHECK: scf.for

# CHECK-LABEL: // CASE: continue_dict{{$}}
# CHECK: scf.for

# CHECK-LABEL: // CASE: continue_result{{$}}
# CHECK: scf.for

# CHECK-LABEL: // CASE: continue_condition{{$}}
# CHECK: scf.for

# CHECK-LABEL: // CASE: continue_nested_tuple{{$}}
# CHECK: scf.for

# CHECK-LABEL: // CASE: as_one_written_out_kept{{$}}
# CHECK: scf.for

# CHECK-LABEL: // CASE: as_one_written_out{{$}}
# CHECK-NOT: scf.for

# CHECK-LABEL: // CASE: simulated_kept{{$}}
# CHECK: scf.for

# CHECK-LABEL: // CASE: simulated_written_out{{$}}
# CHECK-NOT: scf.for

# CHECK-LABEL: // CASE: no_readout_an_i1{{$}}
# CHECK-NOT: scf.for{{ }}

# CHECK-LABEL: // CASE: no_readout_not_of_an_i1{{$}}
# CHECK-NOT: scf.for{{ }}

# CHECK-LABEL: // CASE: no_readout_an_i1_the_test_settled_in_the_body{{$}}
# CHECK-NOT: scf.for{{ }}

# CHECK-LABEL: // CASE: no_readout_an_i1_and_a_loop_after_the_loop_that_is_written_out{{$}}
# CHECK: scf.for{{ }}
# CHECK-NOT: scf.for{{ }}

# CHECK-LABEL: // CASE: no_readout_an_i1_the_loop_that_is_written_out_inside_a_loop_that_is_kept{{$}}
# CHECK: scf.for{{ }}
# CHECK-NOT: scf.for{{ }}

# CHECK-LABEL: // CASE: no_readout_an_i1_the_test_settled_in_a_loop_inside{{$}}

# CHECK-LABEL: // CASE: no_readout_a_number_an_i1_chose{{$}}
# CHECK-NOT: scf.for{{ }}

# CHECK-LABEL: // CASE: no_readout_an_i1_in_a_loop_that_is_traced_again{{$}}

# CHECK-LABEL: // CASE: no_readout_not_of_an_i1_in_a_loop_that_is_traced_again{{$}}
# CHECK: scf.for{{ }}
# CHECK-NOT: scf.for{{ }}

# CHECK-LABEL: // CASE: same_ifs{{$}}
# CHECK-COUNT-5: {{^}}scf.if{{$}}
# CHECK-NOT: {{^}}scf.if{{$}}

# CHECK-LABEL: // CASE: same_ifs_drives{{$}}
# CHECK-COUNT-5: {{^}}pulse.drive{{$}}
# CHECK-NOT: {{^}}pulse.drive{{$}}

# CHECK-LABEL: // CASE: each_arm_loops{{$}}
# CHECK-COUNT-3: {{^}}scf.for{{$}}
# CHECK-NOT: {{^}}scf.for{{$}}

# CHECK-LABEL: // CASE: each_arm_ifs{{$}}
# CHECK-COUNT-2: {{^}}scf.if{{$}}
# CHECK-NOT: {{^}}scf.if{{$}}

# CHECK-LABEL: // CASE: each_arm_drives{{$}}
# CHECK-COUNT-6: {{^}}pulse.drive{{$}}
# CHECK-NOT: {{^}}pulse.drive{{$}}
