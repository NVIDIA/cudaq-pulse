# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Measurement-conditioned feedback: retained as an if region end to end."""

from __future__ import annotations

import collections
import itertools
import random
import threading

import cudaq_pulse as pulse
import numpy as np
import pytest
from cudaq_pulse.kernel.ir_builder import CompilationError, Parameter

from tests._handles import Q
from tests._ir import python_ir
from tests._work import python_work
from tests.kernel.ir_corpus import active_reset, feedback_in_loop, negated_feedback


def _compile(kernel, qudit_count=1, **kwargs):
    return pulse.compile(kernel, **kwargs).lower(*[Q[i] for i in range(qudit_count)])


def _makespan(compiled):
    return max(e.start_cycles + e.duration_cycles for e in compiled.schedule)


def test_active_reset_retains_the_conditional():
    ir = python_ir(active_reset, Q[0])
    # The ops in order are checked in test/Python/measurement_feedback_ifs.py.
    cond = next(op for op in ir.ops if op.kind == "scf.if").operands[0]
    assert cond.vtype == "measurement"
    end = next(op for op in ir.ops if op.kind == "scf.if_end")
    assert end.attrs == {"result_names": ["d0", "d0.tone"]}
    # The wait after the if continues the line the if produced.
    assert ir.ops[-1].operands[0] is end.results[0]


def test_compiled_feedback_verifies():
    for kernel, n in ((active_reset, 1), (negated_feedback, 2), (feedback_in_loop, 1)):
        compiled = _compile(kernel, n)
        compiled._module.run_passes(["pulse-verify"])


@pytest.mark.parametrize("schedule", ["asap", "alap"])
def test_schedule_allows_for_the_longer_arm(schedule):
    # readout (300) then the conditional X (40) and a wait (10)
    assert _makespan(_compile(active_reset, schedule=schedule)) == 300 + 40 + 10
    # else arm (wait 40 on d0) vs then arm (shift + 40 on d1); both start
    # after the readout, then a 20 drive on d0.
    assert _makespan(_compile(negated_feedback, 2, schedule=schedule)) == 300 + 40 + 20


def test_conditional_waits_for_the_measurement():
    events = _compile(active_reset, schedule="asap").schedule
    readout = next(e for e in events if e.kind == "readout")
    drive = next(e for e in events if e.kind == "drive")
    assert drive.start_cycles >= readout.start_cycles + readout.duration_cycles


def test_feedback_inside_a_retained_loop():
    compiled = _compile(feedback_in_loop, schedule="asap")
    # Each readout may start while the previous iteration's conditional
    # drive is still playing on the drive line.
    assert _makespan(compiled) == 5 * 300 + 40


def test_python_state_cannot_depend_on_a_measurement():

    @pulse.kernel
    def k(q0):
        d0 = get_drive_line(q0)
        r0 = get_readout_line(q0)
        bit = readout(r0, square(300, 0.05))
        n = [1]
        if bit:
            n = [2]
        wait(d0, 10 * n[0])

    # Numbers are chosen (test_measurement_choice.py); other Python values are not.
    with pytest.raises(CompilationError, match="'n' would depend on a measurement result"):
        k(Q[0])


def test_one_armed_return_is_rejected():

    @pulse.kernel(unroll_threshold=0)
    def k(q0):
        d0 = get_drive_line(q0)
        r0 = get_readout_line(q0)
        bit = readout(r0, square(300, 0.05))
        for _ in range(2):
            if bit:
                return
            wait(d0, 10)

    # Nothing follows the loop, so this return is a break: the loop is left
    # when the program runs, which is refused until a program says how.
    with pytest.raises(CompilationError, match="this loop is left when the program runs"):
        k(Q[0])


# ── Arms that end the function with one return statement ─────────────


def _measured(body, scope=None, head=""):
    scope = {} if scope is None else scope
    source = (
        f"{head}def k(q):\n    d = get_drive_line(q)\n    r = get_readout_line(q)\n"
        "    m = readout(r, square(300, 0.05))\n    m2 = readout(r, square(300, 0.05))\n"
        f"{body.strip(chr(10))}\n"
    )
    exec(compile(source, "<k>", "exec"), scope)
    return pulse.kernel(scope["k"])


def _returned(kernel):
    """What a call of *kernel* returns, as the compile recorded it: each
    readout by its ordinal, containers by their type, anything else as it is."""
    from cudaq_pulse.kernel._kernel import _Measured, _Sequence

    def plain(spec):
        if isinstance(spec, _Measured):
            return ("readout", spec.readout)
        if isinstance(spec, _Sequence):
            return (spec.kind.__name__, *map(plain, spec.items))
        return spec

    return plain(kernel._dispatch.lookup(kernel._bind(Q[0])).returns)


_ARMS = "    if m:\n        drive(d, square(8, 0.1))\n    else:\n        drive(d, square(8, 0.2))\n"
# The same program with the return kept out of the arms: Python copies a
# return into the arms of an if/else only when little follows the if.
_PAD = "    z = 1\n    z = 2\n    z = 3\n    z = 4\n"


@pytest.mark.parametrize(
    ("returned", "spec"),
    [
        ("m", ("readout", 0)),
        ("m2", ("readout", 1)),
        ("7", 7),
        # These three pass before this change as well (Python does not copy
        # them into the arms): they guard that they still do.
        ("m, m2, 1", ("tuple", ("readout", 0), ("readout", 1), 1)),
        ("[m2, m]", ("list", ("readout", 1), ("readout", 0))),
        ("(m, (m2, 'a'))", ("tuple", ("readout", 0), ("tuple", ("readout", 1), "a"))),
    ],
)
def test_a_return_after_a_measured_if_else_is_the_statement_after_the_if(returned, spec):
    """Python compiles `return m` after an if/else into each arm, so both
    arms end the function. Arms that end with one return statement of names
    and constants meet at it: the if is traced as any if with a join, the
    program is the one of the kernel padded to keep the return out of the
    arms, and a call returns what that one returns."""
    kernel = _measured(_ARMS + f"    return {returned}\n")
    padded = _measured(_ARMS + _PAD + f"    return {returned}\n")
    assert _compile(kernel).mlir() == _compile(padded).mlir()
    assert _returned(kernel) == _returned(padded) == spec


@pytest.mark.parametrize(
    ("body", "twin"),
    [
        # The same return written in an arm and after the if.
        (
            "    if m:\n        drive(d, square(8, 0.1))\n        return m, m2\n"
            "    drive(d, square(8, 0.2))\n    return m, m2\n",
            _ARMS + _PAD + "    return m, m2\n",
        ),
        # In each arm.
        (
            "    if m:\n        drive(d, square(8, 0.1))\n        return m\n"
            "    else:\n        drive(d, square(8, 0.2))\n        return m\n",
            _ARMS + _PAD + "    return m\n",
        ),
        # Inner arms that return, inside an arm of an if whose other arm returns.
        (
            "    if m:\n        if m2:\n            drive(d, square(8, 0.1))\n"
            "            return m\n"
            "        else:\n            drive(d, square(8, 0.3))\n            return m\n"
            "    else:\n        drive(d, square(8, 0.2))\n    return m\n",
            "    if m:\n        if m2:\n            drive(d, square(8, 0.1))\n"
            "        else:\n            drive(d, square(8, 0.3))\n"
            "    else:\n        drive(d, square(8, 0.2))\n" + _PAD + "    return m\n",
        ),
        # A number the arms set differently, used before a second if.
        (
            "    if m:\n        a = 0.1\n    else:\n        a = 0.2\n"
            "    drive(d, square(8, a))\n    if m2:\n        wait(d, 8)\n    else:\n"
            "        wait(d, 16)\n    return m\n",
            "    if m:\n        a = 0.1\n    else:\n        a = 0.2\n"
            "    drive(d, square(8, a))\n    if m2:\n        wait(d, 8)\n    else:\n"
            "        wait(d, 16)\n" + _PAD + "    return m\n",
        ),
        # An inner arm returns early with the statement the kernel ends with:
        # both ifs meet at that last statement, and what follows the outer if
        # is traced in each arm that reaches it.
        (
            "    if m:\n        if m2:\n            drive(d, square(8, 0.1))\n"
            "            return m\n        drive(d, square(8, 0.3))\n"
            "    drive(d, square(8, 0.2))\n    return m\n",
            "    if m:\n        if m2:\n            drive(d, square(8, 0.1))\n"
            "        else:\n            drive(d, square(8, 0.3))\n"
            "            drive(d, square(8, 0.2))\n"
            "    else:\n        drive(d, square(8, 0.2))\n" + _PAD + "    return m\n",
        ),
    ],
)
def test_arms_that_end_with_one_return_statement_trace_as_the_padded_kernel(body, twin):
    kernel, padded = _measured(body), _measured(twin)
    assert _compile(kernel).mlir() == _compile(padded).mlir()
    assert _returned(kernel) == _returned(padded)


def test_a_helpers_arms_that_return_give_the_helpers_value_not_the_kernels():
    head = (
        "def pick(d, m, a):\n    if m:\n        drive(d, square(8, 0.1))\n    else:\n"
        "        drive(d, square(8, 0.2))\n    return a\n"
    )
    kernel = _measured("    x = pick(d, m, 24)\n    wait(d, x)\n    return m2\n", head=head)
    twin = _measured(_ARMS + "    wait(d, 24)\n    return m2\n")
    assert _compile(kernel).mlir() == _compile(twin).mlir()
    assert _returned(kernel) == ("readout", 1)
    # A helper that returns in an arm of the kernel's if returns to that arm.
    head = "def length(d, n):\n    wait(d, n)\n    return n + 8\n"
    kernel = _measured(
        "    if m:\n        wait(d, length(d, 8))\n    else:\n        wait(d, length(d, 16))\n"
        "    return m\n",
        head=head,
    )
    twin = _measured(
        "    if m:\n        wait(d, 8)\n        wait(d, 16)\n    else:\n        wait(d, 16)\n"
        "        wait(d, 24)\n" + _PAD + "    return m\n"
    )
    assert _compile(kernel).mlir() == _compile(twin).mlir()


def test_a_kernel_whose_arms_return_is_traced_once():
    """What the kernel's own Python does while it traces happens once, in the
    arms too, as for the padded kernel."""
    arms = (
        "    if m:\n        drive(d, square(8, next(AMPS)))\n"
        "    else:\n        drive(d, square(8, next(AMPS)))\n"
    )
    programs = []
    for pad in ("", _PAD):
        scope: dict = {"AMPS": iter([0.11, 0.22, 0.33, 0.44]), "LOG": []}
        kernel = _measured("    LOG.append(1)\n" + arms + pad + "    return m\n", scope)
        programs.append(_compile(kernel).mlir())
        assert scope["LOG"] == [1]
        assert next(scope["AMPS"]) == 0.33
    assert programs[0] == programs[1]


_ENDS_THE_FUNCTION = "the arms of a measurement-conditioned if end the function, and "
_NONE = ("one path returns a value where another returns none", "return a value on every path")
_NOT_CHOSEN = "the value the function returns would depend on a measurement result"
_INSIDE = "k() returns a measurement made inside a loop or branch"
_TWO = (
    "k() returns the measurement the measurement-conditioned if at line 6 chose: one arm "
    "returns one measurement and the other another; "
)


def _arms(first, second):
    return (
        f"    if m:\n        drive(d, square(8, 0.1))\n        {first}\n"
        f"    else:\n        drive(d, square(8, 0.2))\n        {second}\n"
    )


@pytest.mark.parametrize(
    ("arms", "reason", "fix"),
    [
        (("return m", "return"), *_NONE),
        (("return", "return m"), *_NONE),
        (("return m", "pass"), *_NONE),
        (("return m, 0.0", "return m, -0.0"), _NOT_CHOSEN, ""),
        (("return m, 1", "return m, 1, 1"), _NOT_CHOSEN, ""),
        (("return [m]", "return (m,)"), _NOT_CHOSEN, ""),
        (("return m == 1", "return m == 1"), _NOT_CHOSEN, ""),
        (("return (m if m2 else 0)", "return (m if m2 else 0)"), _NOT_CHOSEN, ""),
        (("return m", "return m2"), _TWO, ""),
        (
            ("return readout(r, square(300, 0.05))", "return readout(r, square(300, 0.05))"),
            _INSIDE,
            "",
        ),
    ],
)
def test_arms_that_cannot_return_one_value_are_refused_with_the_reason(arms, reason, fix):
    with pytest.raises(CompilationError) as e:
        _compile(_measured(_arms(*arms)))
    assert reason in str(e.value)
    assert e.value.code == "runtime_value"
    assert "'return'" not in str(e.value)
    if fix:
        assert str(e.value).startswith(_ENDS_THE_FUNCTION)
        assert str(e.value).endswith(
            "which arm runs is known only when the program runs, so the function must "
            f"return one value whichever arm runs; {e.value.fix}"
        )
        assert e.value.fix.startswith(fix)


@pytest.mark.parametrize(
    ("body", "twin"),
    [
        # Each arm returns a number of its own: the if chooses it.
        (
            "    if m:\n        return 0\n    return 1\n",
            "    v = 1\n    if m:\n        v = 0\n" + _PAD + "    return v\n",
        ),
        (_arms("return 0", "return 1"), _arms("v = 0", "v = 1") + _PAD + "    return v\n"),
        (_arms("return 1", "return 1.0"), _arms("v = 1", "v = 1.0") + _PAD + "    return v\n"),
        (_arms("return True", "return 1"), _arms("v = True", "v = 1") + _PAD + "    return v\n"),
        # Each arm returns the same value, by two statements.
        (
            _arms("return (w := m)", "return (w := m)"),
            _arms("v = (w := m)", "v = (w := m)") + _PAD + "    return v\n",
        ),
        (
            _arms("return [m][0]", "return [m][0]"),
            _arms("v = [m][0]", "v = [m][0]") + _PAD + "    return v\n",
        ),
        (
            _arms("return not m", "return not m"),
            _arms("v = not m", "v = not m") + _PAD + "    return v\n",
        ),
        # Ops after the if run in the arm that does not return.
        (
            "    if m:\n        drive(d, square(8, 0.1))\n        return 0\n"
            "    drive(d, square(16, 0.2))\n    return 1\n",
            "    if m:\n        drive(d, square(8, 0.1))\n        v = 0\n"
            "    else:\n        drive(d, square(16, 0.2))\n        v = 1\n"
            + _PAD
            + "    return v\n",
        ),
        # Nested ifs, and an if after one arm of another.
        (
            "    if m:\n        if m2:\n            return 0\n        return 1\n    return 2\n",
            "    if m:\n        if m2:\n            v = 0\n        else:\n            v = 1\n"
            "    else:\n        v = 2\n" + _PAD + "    return v\n",
        ),
        (
            "    if m:\n        return 0\n    if m2:\n        return 1\n    return 2\n",
            "    if m:\n        v = 0\n    elif m2:\n        v = 1\n    else:\n        v = 2\n"
            + _PAD
            + "    return v\n",
        ),
        # An inner if whose arms return what the outer else does not.
        (
            "    if m:\n        if m2:\n            return 0\n        else:\n            return 0\n"
            "    else:\n        return 2\n",
            "    if m:\n        if m2:\n            v = 0\n        else:\n            v = 0\n"
            "    else:\n        v = 2\n" + _PAD + "    return v\n",
        ),
        # A loop in the arm that returns after it.
        (
            "    if m:\n        return 0\n    else:\n        for i in range(2):\n"
            "            drive(d, square(8, 0.1))\n        return 2\n",
            "    if m:\n        v = 0\n    else:\n        for i in range(2):\n"
            "            drive(d, square(8, 0.1))\n        v = 2\n" + _PAD + "    return v\n",
        ),
        # A conditional expression, whose return Python writes into both arms.
        ("    return 0 if m else 1\n", "    v = 0 if m else 1\n" + _PAD + "    return v\n"),
        # A helper's arms: the helper returns the number its if chose.
        (
            "    drive(d, square(8, pick(m)))\n    return m2\n",
            "    a = 0.2\n    if m:\n        a = 0.1\n    drive(d, square(8, a))\n    return m2\n",
        ),
    ],
)
def test_arms_that_return_values_of_their_own_trace_as_the_kernel_that_returns_once(body, twin):
    head = "def pick(m):\n    if m:\n        return 0.1\n    return 0.2\n"
    kernel, padded = _measured(body, head=head), _measured(twin, head=head)
    assert _compile(kernel).mlir() == _compile(padded).mlir()
    assert _returned(kernel) == _returned(padded)


def test_a_number_each_arm_returns_is_the_number_the_measurement_chose():
    kernel = _measured("    if m:\n        return 0\n    return 1\n")
    assert _returned(kernel) == ("chosen", ("readout", 0), 0, 1)
    nested = _measured(
        "    if m:\n        if m2:\n            return 0\n        return 1\n    return 2\n"
    )
    assert _returned(nested) == ("chosen", ("readout", 0), ("chosen", ("readout", 1), 0, 1), 2)
    assert kernel(Q[0]) in (0, 1) and nested(Q[0]) in (0, 1, 2)


def _signed(spec):
    """*spec* with each number by its class and each float by its bits:
    0.0 apart from -0.0, NaN as NaN."""
    if type(spec) is tuple:
        return tuple(map(_signed, spec))
    if type(spec) is float:
        return ("float", "nan" if spec != spec else spec.hex())
    if type(spec) is complex:
        return ("complex", _signed(spec.real), _signed(spec.imag))
    return (type(spec).__name__, spec)


_R0, _R1 = ("readout", 0), ("readout", 1)


@pytest.mark.parametrize(
    ("body", "spec"),
    [
        # Each arm returns a zero of its own sign, or sets a name to it.
        (_arms("return 0.0", "return -0.0"), ("chosen", _R0, 0.0, -0.0)),
        (_arms("return -0.0", "return 0.0"), ("chosen", _R0, -0.0, 0.0)),
        (_arms("v = 0.0", "v = -0.0") + "    return v\n", ("chosen", _R0, 0.0, -0.0)),
        ("    v = 0.0\n    if m:\n        v = -0.0\n    return v\n", ("chosen", _R0, -0.0, 0.0)),
        ("    return 0.0 if m else -0.0\n", ("chosen", _R0, 0.0, -0.0)),
        # Nested arms.
        (
            "    if m:\n        if m2:\n            return 0.0\n        return -0.0\n"
            "    return 0.0\n",
            ("chosen", _R0, ("chosen", _R1, 0.0, -0.0), 0.0),
        ),
        (
            "    if m:\n        if m2:\n            v = -0.0\n        else:\n            v = 0.0\n"
            "    else:\n        v = -0.0\n    return v\n",
            ("chosen", _R0, ("chosen", _R1, -0.0, 0.0), -0.0),
        ),
        # Arithmetic on a number the measurement chose, one arm's an int.
        ("    x = 1.0 if m else -1.0\n    return x * 0.0\n", ("chosen", _R0, 0.0, -0.0)),
        ("    x = 0 if m else -0.0\n    return x * 1.0\n", ("chosen", _R0, 0.0, -0.0)),
        # As before: an int and a float, NaN, one number in both arms.
        (_arms("return 0", "return -0.0"), ("chosen", _R0, 0, -0.0)),
        (_arms("return 1", "return 1.0"), ("chosen", _R0, 1, 1.0)),
        (_arms("return float('nan')", "return 0.0"), ("chosen", _R0, float("nan"), 0.0)),
        (_arms("return -0.0", "return -0.0"), -0.0),
        (_arms("return 0.5", "return 0.5"), 0.5),
    ],
)
def test_zeros_of_two_signs_in_the_arms_are_two_values(body, spec):
    # 0.0 == -0.0, but 1 / x and math.copysign tell them apart.
    assert _signed(_returned(_measured(body))) == _signed(spec)


def test_complex_numbers_whose_parts_are_zeros_of_two_signs_are_refused_as_two():
    # An if does not choose between complex numbers; these two are two.
    with pytest.raises(CompilationError) as e:
        _compile(_measured(_arms("return complex(1.0, 0.0)", "return complex(1.0, -0.0)")))
    assert "leave complex (1+0j) and complex (1-0j) on it" in str(e.value)
    assert e.value.code == "runtime_value"
    # One complex number in both arms is still one value.
    one = _measured(_arms("return complex(1.0, -0.0)", "return complex(1.0, -0.0)"))
    assert _signed(_returned(one)) == _signed(complex(1.0, -0.0))
    # Zeros of two signs in the real part are two as well.
    with pytest.raises(CompilationError) as e:
        _compile(_measured(_arms("return complex(0.0, 0.0)", "return complex(-0.0, 0.0)")))
    assert "leave complex 0j and complex (-0+0j) on it" in str(e.value)


@pytest.mark.parametrize(
    ("body", "spec"),
    [
        # An elif chain.
        (
            "    if m:\n        v = 0.0\n    elif m2:\n        v = -0.0\n    else:\n"
            "        v = 0.0\n    return v\n",
            ("chosen", _R0, 0.0, ("chosen", _R1, -0.0, 0.0)),
        ),
        # Negation and min of a zero the measurement chose.
        ("    x = 0.0 if m else -0.0\n    return -x\n", ("chosen", _R0, -0.0, 0.0)),
        ("    x = 0.0 if m else -0.0\n    return min(x, 0.0)\n", ("chosen", _R0, 0.0, -0.0)),
        # abs gives one zero whatever the measurement chose.
        ("    x = 0.0 if m else -0.0\n    return abs(x)\n", 0.0),
    ],
)
def test_zeros_of_two_signs_through_elif_and_arithmetic(body, spec):
    assert _signed(_returned(_measured(body))) == _signed(spec)


def test_numpy_float64_zeros_of_two_signs_in_the_arms_are_two_values():
    import numpy as np

    for body in (
        _arms("return np.float64(0.0)", "return np.float64(-0.0)"),
        _arms("v = np.float64(0.0)", "v = np.float64(-0.0)") + "    return v\n",
    ):
        chosen, readout, then, other = _returned(_measured(body, head="import numpy as np\n"))
        assert (chosen, readout) == ("chosen", _R0)
        assert type(then) is np.float64 and type(other) is np.float64
        assert (then.hex(), other.hex()) == ((0.0).hex(), (-0.0).hex())


# A kernel whose op reads a zero the measurement chose, with 0.0 and -0.0
# in the arms (*zero* is "-0.0") or 0.0 in both (*zero* is "0.0").
_OP_READS_A_CHOSEN_ZERO = {
    "drive": "    drive(d, square(16, 0.2))\n    m = readout(r, square(300, 0.05))\n"
    "    if m:\n        v = 0.0\n    else:\n        v = {zero}\n"
    "    drive(d, square(8, v))\n    drive(d, square(8, 0.1))\n",
    "arithmetic, an amplitude and a phase": "    m = readout(r, square(300, 0.05))\n"
    "    x = 1.0 if m else {one}\n    drive(d, gaussian(16, 0.1 + x * 0.0, 4.0))\n"
    "    shift_phase(d.tone, x * 0.0)\n",
    "in a loop, and after it": "    v = 1.0\n    for i in range(4):\n"
    "        m = readout(r, square(64, 0.05))\n        if m:\n            v = 0.0\n"
    "        else:\n            v = {zero}\n        drive(d, square(8, v))\n"
    "    drive(d, square(8, v))\n",
    "after a loop that follows the if": "    m = readout(r, square(300, 0.05))\n"
    "    if m:\n        v = 0.0\n    else:\n        v = {zero}\n    for i in range(3):\n"
    "        drive(d, square(8, v))\n        v = 0.0 * v\n    drive(d, square(8, v))\n",
}


def _op_kernel(body, zero):
    source = "def k(q):\n    d = get_drive_line(q)\n    r = get_readout_line(q)\n" + body.format(
        zero=zero, one="1.0" if zero == "0.0" else "-1.0"
    )
    scope = dict(vars(pulse.ops))
    exec(compile(source, "<k>", "exec"), scope)
    return pulse.kernel(scope["k"])


@pytest.mark.parametrize("name", sorted(_OP_READS_A_CHOSEN_ZERO))
def test_an_op_reads_zeros_of_two_signs_as_one_zero(name):
    # The pulse is the same with either zero: no branch, no select, the
    # program and its schedule as where the arms leave one zero.
    body = _OP_READS_A_CHOSEN_ZERO[name]
    signed = _compile(_op_kernel(body, "-0.0"))
    one = _compile(_op_kernel(body, "0.0"))
    assert signed.mlir() == one.mlir()
    assert signed.schedule == one.schedule
    assert signed.export_to_controller(sample_rate_ghz=2.0) == one.export_to_controller(
        sample_rate_ghz=2.0
    )
    assert signed.export_to_controller(version=2) == one.export_to_controller(version=2)


def test_an_op_reads_one_zero_while_the_call_returns_the_chosen_sign():
    body = _OP_READS_A_CHOSEN_ZERO["drive"].format(zero="-0.0") + "    return v\n"
    scope = dict(vars(pulse.ops))
    exec(
        compile(
            "def k(q):\n    d = get_drive_line(q)\n    r = get_readout_line(q)\n" + body,
            "<k>",
            "exec",
        ),
        scope,
    )
    kernel = pulse.kernel(scope["k"])
    assert _signed(_returned(kernel)) == _signed(("chosen", _R0, 0.0, -0.0))


def test_two_measurements_the_arms_return_are_refused_for_what_they_are():
    for body in ("    if m:\n        return m\n    return m2\n", _arms("return m", "return m2")):
        with pytest.raises(CompilationError) as e:
            _compile(_measured(body))
        assert str(e.value).startswith(_TWO)
        assert "inside a loop or branch" not in str(e.value)
        assert e.value.code == "runtime_value"
        assert e.value.fix == "return the measurements and choose after the call: `return m, m2`"
    # What the fix says compiles, and returns both outcomes.
    assert _returned(_measured("    return m, m2\n")) == ("tuple", ("readout", 0), ("readout", 1))


_PICK = "def pick(m):\n    if m:\n        return 1\n    return 2\n"
_PICK2 = (
    "def pick2(m, n):\n    if m:\n        if n:\n            return 1\n        return 3\n"
    "    return 2\n"
)


@pytest.mark.parametrize(
    ("body", "said", "line", "unroll"),
    [
        # A range() bound.
        ("    for i in range(pick(m)):\n        drive(d, square(8, 0.1))\n", "pick()", 2, None),
        # What a for loop iterates over.
        ("    for i in pick(m):\n        pass\n", "pick()", 2, None),
        # A drive line.
        ("    drive(pick(m), square(8, 0.1))\n", "pick()", 2, None),
        ("    drive(pick2(m, m2), square(8, 0.1))\n", "pick2()", 6, None),
        # An index.
        ("    xs = [0.1, 0.2, 0.3]\n    drive(d, square(8, xs[pick(m)]))\n", "pick()", 2, None),
        # Used after the kept loop that chose it.
        (
            "    x = 0\n    for i in range(4):\n        mi = readout(r, square(300, 0.05))\n"
            "        sync(d, r)\n        x = pick(mi)\n    drive(d, square(8, 0.1 * x))\n",
            "pick()",
            2,
            0,
        ),
    ],
)
def test_a_refusal_names_what_a_helper_returns_by_its_call(body, said, line, unroll):
    kernel = _measured(body, head=_PICK + _PICK2)
    options = {} if unroll is None else {"unroll_threshold": unroll}
    with pytest.raises(CompilationError) as e:
        _compile(kernel, **options)
    assert f"the measurement-conditioned if at line {line} chose for what {said} returns" in str(
        e.value
    )
    assert "'return'" not in str(e.value) and "'return'" not in e.value.fix


def _first_round(q):
    d = get_drive_line(q)
    r = get_readout_line(q)
    for i in range(3):
        m = readout(r, square(300, 0.05))
        drive(d, square(8, 0.1))
        if m:
            return i
    return 9


def test_a_return_in_a_loop_is_refused_with_a_rewrite_that_returns_the_first_round():
    import inspect
    import re

    with pytest.raises(CompilationError) as e:
        _compile(pulse.kernel(_first_round))
    fix = e.value.fix
    assert fix == (
        "keep the value of the first round whose test holds in a name, and return it after "
        "the loop: `found = False` and `value = 9` before the loop; `if m and not found:` with "
        "`value = i` and `found = True` in place of `return i`; `return value` after the loop. "
        "The rounds after that one still run"
    )
    # The kernel the fix gives, word for word from it.
    first, start, test, set_value, set_found, _, end = re.findall(r"`([^`]+)`", fix)
    source = (
        inspect.getsource(_first_round)
        .replace("    for i", f"    {first}\n    {start}\n    for i")
        .replace(
            "        if m:\n            return i\n",
            f"        {test}\n            {set_value}\n            {set_found}\n",
        )
        .replace("    return 9\n", f"    {end}\n")
    )
    scope: dict[str, object] = {}
    exec(compile(source, "<rewrite>", "exec"), scope)
    rewrite = pulse.kernel(scope["_first_round"])
    _compile(rewrite)

    def outcome(spec, levels):
        if type(spec) is tuple and spec[0] == "chosen":
            return outcome(spec[2] if levels[spec[1][1]] else spec[3], levels)
        return spec

    # For each outcome of the three readouts, it returns the first round
    # whose readout reads 1, else 9: what the refused kernel means.
    for levels in itertools.product((0, 1), repeat=3):
        want = next((i for i, level in enumerate(levels) if level), 9)
        assert outcome(_returned(rewrite), levels) == want


@pytest.mark.parametrize(
    ("body", "reason"),
    [
        # In a loop in each arm.
        (
            "    for i in range(2):\n        if m:\n            drive(d, square(8, 0.1))\n"
            "            return m\n        else:\n            drive(d, square(8, 0.2))\n"
            "            return m\n",
            "the return at line 9 is inside a for loop",
        ),
        # In a loop in one arm, and the same statement after the loop.
        (
            "    if m:\n        for i in range(2):\n            drive(d, square(8, 0.1))\n"
            "            return m\n    else:\n        drive(d, square(8, 0.2))\n    return m\n",
            "the return at line 9 is inside a for loop",
        ),
        # A constant returned in a loop, and again after it: Python drops the
        # loop's iterator before it loads the constant.
        (
            "    for i in range(3):\n        if m2:\n            drive(d, square(8, 0.1))\n"
            "            return 7\n    return 7\n",
            "the return at line 9 is inside a for loop",
        ),
        # The same in each arm, inside two loops.
        (
            "    for i in range(2):\n        for j in range(2):\n            if m2:\n"
            "                return -0.0\n            else:\n                return -0.0\n",
            "the return at line 9 is inside a for loop",
        ),
        # One arm leaves a loop for the kernel's last return, the other goes
        # round again, to a return earlier in the loop.
        (
            "    for i in range(2):\n        if i:\n            return m\n"
            "        if m2:\n            break\n        else:\n"
            "            drive(d, square(8, 0.1))\n    return m\n",
            "the return at line 8 is inside a for loop",
        ),
    ],
)
def test_returns_in_loops_and_inner_ifs_are_found(body, reason):
    with pytest.raises(CompilationError) as e:
        _compile(_measured(body))
    assert str(e.value).startswith(_ENDS_THE_FUNCTION + reason)


@pytest.mark.parametrize(
    "body",
    [
        # Python copies the return after a loop onto the path of a `break`,
        # after the loop's clean-up. An early return of the same statement,
        # then a loop left by a break on a number.
        "    if m2:\n        drive(d, square(8, 0.1))\n        return m\n"
        "    for i in range(3):\n        drive(d, square(8, 0.2))\n        if i == 1:\n"
        "            break\n    return m\n",
        # Both arms leave the loop with break.
        "    for i in range(3):\n        if m2:\n            drive(d, square(8, 0.1))\n"
        "            break\n        else:\n            drive(d, square(8, 0.2))\n"
        "            break\n    return m\n",
        # A result read in the loop decides the break.
        "    for i in range(3):\n        mi = readout(r, square(300, 0.05))\n        if mi:\n"
        "            drive(d, square(8, 0.1))\n            break\n"
        "        drive(d, square(8, 0.2))\n    return m\n",
        # A value set in the arm that leaves the loop, returned after it.
        "    v = 9\n    for i in range(3):\n        if m2:\n            v = i\n"
        "            break\n    return v\n",
        # A constant after the loop.
        "    for i in range(3):\n        if m2:\n            drive(d, square(8, 0.1))\n"
        "            break\n        else:\n            drive(d, square(8, 0.2))\n"
        "            break\n    return 7\n",
    ],
)
def test_a_return_reached_by_a_break_is_refused_for_that(body):
    import re

    with pytest.raises(CompilationError) as e:
        _compile(_measured(body))
    assert re.match(
        r"an arm of the measurement-conditioned if at line \d+ reaches the return at line "
        r"\d+, after a for loop, by a `break`; a return of a value reached so from such an if "
        r"is not supported",
        str(e.value),
    )
    assert e.value.fix.startswith("return the value from a return the arms reach without a")
    assert e.value.code == "runtime_value"


def test_arms_that_end_a_kernel_without_a_value_trace_as_before():
    for arms in (("return", "return"), ("return None", "return None"), ("pass", "pass")):
        kernel = _measured(
            f"    if m:\n        drive(d, square(8, 0.1))\n        {arms[0]}\n"
            f"    else:\n        drive(d, square(8, 0.2))\n        {arms[1]}\n"
        )
        assert _compile(kernel).mlir() == _compile(_measured(_ARMS)).mlir()
        assert kernel(Q[0]) is None


def _branches(fn):
    from cudaq_pulse.kernel import _bytecode_normalize as bc

    decoded = bc.decode(fn.__code__)
    return decoded, [i for i, (op, _) in enumerate(decoded.instrs) if op == bc.JUMP_IF_FALSE]


def test_the_arms_of_an_if_meet_where_their_last_return_statement_starts():
    from cudaq_pulse.kernel import _bytecode_normalize as bc
    from cudaq_pulse.kernel import _return_join

    def after(flag, a, b):
        x = a
        if flag:
            x = b
        else:
            b = a
        return b, x

    def differ(flag, a, b):
        if flag:
            return a, 1
        return a, True

    decoded, (branch,) = _branches(after)
    returns = [i for i, (op, _) in enumerate(decoded.instrs) if op == bc.RETURN]
    join = bc.join_point(decoded, branch)
    # LOAD b, LOAD x, BUILD_TUPLE, RETURN: the statement, not the assignment
    # before it, of the last copy. The join says by its type what it is.
    assert join == returns[1] - 3 and type(join) is _return_join.ReturnJoin
    assert decoded.instrs[join] == (bc.LOAD_FAST, "b")
    assert _return_join._statement(decoded.instrs, decoded.positions, returns[0]) == 4
    # It is the cached answer, and lasts as long as that does: what is
    # kept with the function to find it can go.
    assert bc.join_point(decoded, branch) is join
    bc._POSTDOMS.pop(id(decoded))
    assert bc.join_point(decoded, branch) is join

    decoded, (branch,) = _branches(differ)
    assert bc.join_point(decoded, branch) == len(decoded.instrs)
    assert type(bc.join_point(decoded, branch)) is int


def test_a_function_that_returns_no_value_is_looked_at_once():
    from cudaq_pulse.kernel import _bytecode_normalize as bc

    def nothing(flag, a):
        if flag:
            a(1)
        elif a:
            a(2)
        else:
            a(3)

    def nothing_after_a_value(flag, a):
        if a is None:
            return a
        if flag:
            a(1)
        else:
            a(2)

    decoded, branches = _branches(nothing)
    for branch in branches:
        assert type(bc.join_point(decoded, branch)) is int
        assert bc.join_point(decoded, branch) == len(decoded.instrs)
    assert bc._POSTDOMS[id(decoded)][2] is None
    # An if whose arms return nothing, in a function that returns a value
    # elsewhere, keeps the exit as its join.
    decoded, branches = _branches(nothing_after_a_value)
    assert bc.join_point(decoded, branches[-1]) == len(decoded.instrs)
    assert type(bc.join_point(decoded, branches[-1])) is int


def test_the_join_outlives_what_was_kept_to_find_it():
    """What is kept per function to answer for its ifs can be dropped: a
    kernel compiled before still compiles after, in one thread or several."""
    import threading

    from cudaq_pulse.kernel import _bytecode_normalize as bc

    first = _measured(_ARMS + "    return m\n")
    want = _compile(first).mlir()
    for i in range(6):
        _compile(_measured(_ARMS + f"    return m{'2' * (i % 2)}\n"))
        bc._POSTDOMS.clear()
    assert _compile(pulse.kernel(first.__wrapped__)).mlir() == want

    results: list = []

    def work():
        for _ in range(5):
            kernel = _measured(_ARMS + "    return m\n")
            results.append(_compile(kernel).mlir())
            bc._POSTDOMS.clear()

    threads = [threading.Thread(target=work) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert results == [want] * 10


def test_an_if_is_answered_when_nothing_is_kept_for_its_function(monkeypatch):
    """Another thread may empty the table between a function's post-dominators
    being kept and an if asking what the function returns."""
    from cudaq_pulse.kernel import _bytecode_normalize as bc

    class Forgetful(dict):
        def __setitem__(self, key, value):
            pass

    monkeypatch.setattr(bc, "_POSTDOMS", Forgetful())
    kernel = _measured(_ARMS + "    return m2\n")
    program = _compile(kernel).mlir()
    monkeypatch.undo()
    assert program == _compile(_measured(_ARMS + _PAD + "    return m2\n")).mlir()


def test_the_module_for_returning_arms_is_loaded_when_first_needed():
    import subprocess
    import sys

    code = (
        "import sys, cudaq_pulse as pulse\n"
        "name = 'cudaq_pulse.kernel._return_join'\n"
        "assert name not in sys.modules\n"
        "q = pulse.quantum_system('transmon_surface17').qudits[0]\n"
        "def k(q):\n"
        "    d = get_drive_line(q); r = get_readout_line(q)\n"
        "    m = readout(r, square(300, 0.05))\n"
        "    if m:\n        drive(d, square(8, 0.1))\n"
        "    wait(d, 8)\n    wait(d, 8)\n    wait(d, 8)\n    return m\n"
        "pulse.compile(pulse.kernel(k)).lower(q)\n"
        "assert name not in sys.modules, 'loaded for an if with a join'\n"
        "def t(q):\n"
        "    d = get_drive_line(q); r = get_readout_line(q)\n"
        "    m = readout(r, square(300, 0.05))\n"
        "    if m:\n        drive(d, square(8, 0.1))\n"
        "    else:\n        drive(d, square(8, 0.2))\n    return m\n"
        "pulse.compile(pulse.kernel(t)).lower(q)\n"
        "assert name in sys.modules\n"
    )
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr[-600:]


def test_break_out_of_an_arm_is_rejected():

    @pulse.kernel
    def k(q0):
        d0 = get_drive_line(q0)
        r0 = get_readout_line(q0)
        for i in range(3):
            bit = readout(r0, square(300, 0.05))
            if bit:
                break
            wait(d0, 10 + i)

    # The loop would be left when the program runs, which is refused until
    # a program says how (and this one reads its variable).
    with pytest.raises(CompilationError, match="this loop is left when the program runs"):
        k(Q[0])


@pytest.mark.parametrize("condition", ["amp == 0.5", "amp != 0.5", "amp < 1", "0 <= amp"])
def test_symbolic_comparison_raises(condition):
    source = (
        f"def k(q0, amp):\n    d0 = get_drive_line(q0)\n    if {condition}:\n        wait(d0, 10)\n"
    )
    namespace: dict = {}
    exec(compile(source, "<symbolic>", "exec"), namespace)
    kernel = pulse.kernel(namespace["k"])
    with pytest.raises(CompilationError, match="cannot decide"):
        kernel(Q[0], Parameter("amp", 0, "f64"))


def test_comparing_a_measurement_raises():

    @pulse.kernel
    def k(q0):
        r0 = get_readout_line(q0)
        bit = readout(r0, square(10, 0.2))
        if bit == 0:
            wait(r0, 10)

    with pytest.raises(CompilationError, match=r"branch on it directly with `if result:`"):
        k(Q[0])


def test_only_measurements_can_be_conditions():

    @pulse.kernel
    def k(q0):
        d0 = get_drive_line(q0)
        if d0:
            wait(d0, 10)

    with pytest.raises(CompilationError, match="only measurement results"):
        k(Q[0])


_HELD_HEAD = """\
def k(q0, q1):
    d0 = get_drive_line(q0)
    d1 = get_drive_line(q1)
    t0 = d0.tone
    r = get_readout_line(q0)
"""
_HELD_READ = "    m = readout(r, square(100, 0.05))\n    sync(d0, d1, r)\n"
_ARM = "square(20, 0.1)"
_AFTER = "square(8, 0.1)"

# (lines before the readout, the rest of the body, the body with plain names)
_HELD = {
    "unused list": (
        "    lines = [d0, d1]\n",
        f"    if m:\n        drive(d0, {_ARM})\n        drive(d1, {_ARM})\n",
        None,
    ),
    "else arm": (
        "    lines = [d0, d1]\n",
        f"    if m:\n        pass\n    else:\n        drive(lines[0], {_ARM})\n"
        f"    drive(lines[0], {_AFTER})\n",
        f"    if m:\n        pass\n    else:\n        drive(d0, {_ARM})\n    drive(d0, {_AFTER})\n",
    ),
    "both arms": (
        "    lines = [d0, d1]\n",
        f"    if m:\n        drive(d0, {_ARM})\n    else:\n        drive(lines[1], {_ARM})\n"
        f"    drive(lines[0], {_AFTER})\n    drive(d1, {_AFTER})\n",
        f"    if m:\n        drive(d0, {_ARM})\n    else:\n        drive(d1, {_ARM})\n"
        f"    drive(d0, {_AFTER})\n    drive(d1, {_AFTER})\n",
    ),
    "one line twice": (
        "    lines = [d0, d0]\n",
        f"    if m:\n        drive(lines[0], {_ARM})\n    drive(lines[1], {_AFTER})\n",
        f"    if m:\n        drive(d0, {_ARM})\n    drive(d0, {_AFTER})\n",
    ),
    "two lists and an alias": (
        "    e = d0\n    xs = [e]\n    ys = [d1, d0]\n",
        f"    if m:\n        drive(e, {_ARM})\n    else:\n        drive(ys[1], {_ARM})\n"
        f"    drive(xs[0], {_AFTER})\n    drive(ys[0], {_AFTER})\n",
        f"    if m:\n        drive(d0, {_ARM})\n    else:\n        drive(d0, {_ARM})\n"
        f"    drive(d0, {_AFTER})\n    drive(d1, {_AFTER})\n",
    ),
    "only the list": (
        "    lines = [d0, d1]\n",
        f"    del d0\n    if m:\n        drive(lines[0], {_ARM})\n    drive(lines[0], {_AFTER})\n",
        f"    if m:\n        drive(d0, {_ARM})\n    drive(d0, {_AFTER})\n",
    ),
    "tuple": (
        "    lines = (d0, d1)\n",
        f"    if m:\n        drive(lines[0], {_ARM})\n    drive(lines[0], {_AFTER})\n",
        f"    if m:\n        drive(d0, {_ARM})\n    drive(d0, {_AFTER})\n",
    ),
    "dict": (
        "    lines = {'a': d0, 'b': d1}\n",
        f"    if m:\n        drive(lines['a'], {_ARM})\n    else:\n        drive(d1, {_ARM})\n"
        f"    drive(lines['a'], {_AFTER})\n",
        f"    if m:\n        drive(d0, {_ARM})\n    else:\n        drive(d1, {_ARM})\n"
        f"    drive(d0, {_AFTER})\n",
    ),
    "nested containers": (
        "    lines = {'a': [d0, (d1,)], 'b': [[d0]]}\n",
        f"    if m:\n        drive(lines['b'][0][0], {_ARM})\n"
        f"    else:\n        drive(lines['a'][1][0], {_ARM})\n"
        f"    drive(lines['a'][0], {_AFTER})\n    drive(lines['a'][1][0], {_AFTER})\n",
        f"    if m:\n        drive(d0, {_ARM})\n    else:\n        drive(d1, {_ARM})\n"
        f"    drive(d0, {_AFTER})\n    drive(d1, {_AFTER})\n",
    ),
    "tones": (
        "    tones = [t0]\n    lines = [d0]\n",
        f"    if m:\n        drive(lines[0], {_ARM}, tone=tones[0])\n"
        f"    drive(d0, {_AFTER}, tone=tones[0])\n",
        f"    if m:\n        drive(d0, {_ARM}, tone=t0)\n    drive(d0, {_AFTER}, tone=t0)\n",
    ),
    "nested ifs": (
        "    lines = [d0, d1]\n",
        "    m2 = readout(r, square(100, 0.05))\n"
        f"    if m:\n        drive(lines[0], {_ARM})\n"
        f"        if m2:\n            drive(lines[1], {_ARM})\n"
        f"    drive(lines[1], {_AFTER})\n",
        "    m2 = readout(r, square(100, 0.05))\n"
        f"    if m:\n        drive(d0, {_ARM})\n        if m2:\n            drive(d1, {_ARM})\n"
        f"    drive(d1, {_AFTER})\n",
    ),
}


def _get_n() -> int:
    return 5


def _held_kernel(before, rest, tag, condition="m"):
    if condition != "m":
        rest = "    n = get_n.submit().result()\n" + rest.replace(
            "    if m:", f"    if {condition}:"
        )
    source = _HELD_HEAD + before + _HELD_READ + rest
    scope = vars(pulse) | {"__name__": tag, "get_n": pulse.classical(_get_n, max_latency_ns=0)}
    namespace: dict = {}
    exec(compile(source, f"<{tag}>", "exec"), scope, namespace)
    return pulse.kernel(namespace["k"])


def _yields_once(kernel):
    for op in python_ir(kernel, Q[0], Q[1]).ops:
        if op.kind in ("scf.yield", "scf.if_end", "scf.for_end"):
            vids = [v.vid for v in (op.operands or op.results)]
            assert len(vids) == len(set(vids)), op


@pytest.mark.each_value
@pytest.mark.parametrize("condition", ["m", "n > 3"])
@pytest.mark.parametrize("case", list(_HELD))
def test_lines_held_in_containers_cross_a_runtime_branch(case, condition):
    before, rest, plain = _HELD[case]
    held = _held_kernel(before, rest, case, condition)
    if condition == "m":  # the Python IR builder makes no classical calls
        _yields_once(held)
    compiled = _compile(held, 2, schedule="asap")
    compiled._module.run_passes(["pulse-verify"])
    reference = _compile(_held_kernel("", plain or rest, case, condition), 2, schedule="asap")
    assert compiled.schedule == reference.schedule


@pytest.mark.parametrize("unroll_threshold", [64, 0])
def test_lines_held_in_a_list_cross_a_branch_in_a_loop(unroll_threshold):
    loop = (
        "    for _ in range(3):\n"
        "        m = readout(r, square(100, 0.05))\n"
        "        sync(d0, d1, r)\n"
        "        if m:\n"
        "            drive({0}, square(20, 0.1))\n"
        "        else:\n"
        "            drive({1}, square(30, 0.1))\n"
        "    drive({0}, square(8, 0.1))\n"
    )
    held = _held_kernel("    lines = [d0, d1]\n", loop.format("lines[0]", "lines[1]"), "loop")
    plain = _held_kernel("", loop.format("d0", "d1"), "loop")
    _yields_once(held)
    compiled = _compile(held, 2, schedule="asap", unroll_threshold=unroll_threshold)
    compiled._module.run_passes(["pulse-verify"])
    reference = _compile(plain, 2, schedule="asap", unroll_threshold=unroll_threshold)
    assert compiled.schedule == reference.schedule


_ROUNDS = (0, 1)


def test_nested_feedback_ending_an_unrolled_loop_body():
    @pulse.kernel
    def k(q):
        d = get_drive_line(q)
        r = get_readout_line(q)
        m = readout(r, square(10, 0.05))
        for _ in _ROUNDS:
            if m:
                if m:
                    drive(d, square(10, 0.1))

    events = k.lower(Q[0]).schedule
    assert [e.kind for e in events] == ["readout", "drive", "drive"]


class _Outcomes(list):
    pass


class _Record(dict):
    pass


# What a kernel keeps its outcomes in, and how it adds one.
_KEPT = {
    "list": (list, "append"),
    "list subclass": (_Outcomes, "append"),
    "dict subclass": (_Record, "setdefault"),
    "set": (set, "add"),
    "deque": (collections.deque, "append"),
}


def _rounds(n, kept="list"):
    make, add = _KEPT[kept]

    @pulse.kernel(unroll_threshold=10**9)
    def rounds(q):
        d = get_drive_line(q)  # noqa: F821
        r = get_readout_line(q)  # noqa: F821
        outcomes = make()
        for k in range(n):
            m = readout(r, square(40, 0.05))  # noqa: F821
            sync(d, r)  # noqa: F821
            if m:
                drive(d, square(16, 0.1))  # noqa: F821
            getattr(outcomes, add)(k)

    return rounds


@pytest.mark.slow
@pytest.mark.parametrize("kept", list(_KEPT))
def test_branches_beside_a_growing_container_of_outcomes_trace_in_linear_work(kept):
    # An arm that leaves a container as it was costs nothing for its length.
    work = {
        n: python_work(lambda n=n: pulse.compile(_rounds(n, kept)).lower(Q[0])) for n in (50, 200)
    }
    assert all(work[200][count] <= 4 * work[50][count] for count in work[50]), work


def test_the_work_counted_is_the_calling_threads():
    # The test above compares two counts that are four times apart to
    # within a few percent. A test runner that reads, in a thread of its
    # own, the tests it is sent while one of them is counted must not add
    # to it.
    def some_work():
        for k in range(20_000):
            abs(k)

    alone = python_work(some_work)
    stop = threading.Event()

    def other_work():
        while not stop.is_set():
            len(str(1))

    other = threading.Thread(target=other_work, daemon=True)
    other.start()
    try:
        beside = [python_work(some_work) for _ in range(5)]
    finally:
        stop.set()
        other.join()
    assert beside == [alone] * 5


def _reset_each(n):
    @pulse.kernel
    def reset_each(qudits):
        lines = [get_drive_line(q) for q in qudits]
        probes = [get_readout_line(q) for q in qudits]
        bits = []
        for k in range(n):
            sync(lines[k], probes[k])
            bits.append(readout(probes[k], square(40, 0.05)))
        for k in range(n):
            if bits[k]:
                drive(lines[k], square(16, 0.1))

    return reset_each


@pytest.mark.slow
def test_a_branch_on_each_of_many_qudits_traces_in_linear_work():
    # Each arm drives one of the lines a list holds: a branch saves, restores
    # and merges what its arms change, not every line and tone, nor the list.
    work = {
        n: python_work(lambda n=n: pulse.compile(_reset_each(n)).lower(Q[0:n])) for n in (32, 256)
    }
    assert all(work[256][count] <= 8 * work[32][count] for count in work[32]), work


# Loops the trace tries to roll: each iteration moves a name to the other
# line, and an arm reads it before it is rebound, so rolling stops inside the
# if and the loop is unrolled. An if around the loop goes on tracing its arm
# after that attempt.
@pulse.kernel
def _swap_in_loop(q0, q1):
    a = get_drive_line(q0)
    b = get_drive_line(q1)
    p = get_readout_line(q0)
    m = readout(p, square(40, 0.05))
    for _ in range(40):
        if m:
            drive(a, square(16, 0.1))
        a, b = b, a


@pulse.kernel
def _swap_in_loop_in_if(q0, q1):
    a = get_drive_line(q0)
    b = get_drive_line(q1)
    p = get_readout_line(q0)
    r = get_readout_line(q1)
    m0 = readout(p, square(40, 0.05))
    m1 = readout(r, square(40, 0.05))
    if m0:
        drive(a, square(8, 0.2))
        for _ in range(40):
            if m1:
                drive(a, square(16, 0.1))
            a, b = b, a
        drive(b, square(8, 0.3))
    else:
        drive(b, square(8, 0.4))
    drive(a, square(8, 0.5))
    drive(b, square(8, 0.6))


@pulse.kernel
def _swap_list_in_loop_in_if(q0, q1, q2):
    lines = [get_drive_line(q0), get_drive_line(q1), get_drive_line(q2)]
    p = get_readout_line(q0)
    m0 = readout(p, square(40, 0.05))
    m1 = readout(p, square(40, 0.05))
    x = lines[0]
    y = lines[1]
    if m0:
        for _ in range(40):
            if m1:
                drive(x, square(16, 0.1))
            x, y = y, x
        drive(lines[2], square(8, 0.3))
    drive(x, square(8, 0.5))
    drive(lines[2], square(8, 0.7))


def test_a_loop_that_stops_rolling_inside_an_arm_traces_as_unrolled():
    for kernel, n in ((_swap_in_loop, 2), (_swap_in_loop_in_if, 2), (_swap_list_in_loop_in_if, 3)):
        compiled = _compile(kernel, n, schedule="asap")
        compiled._module.run_passes(["pulse-verify"])
        unrolled = _compile(kernel, n, schedule="asap", unroll_threshold=10**9)
        assert compiled.schedule == unrolled.schedule, kernel


def test_a_call_in_an_arm_that_advances_an_iterator_unrolls_the_loop_around_it():
    @pulse.kernel
    def sweep(q):
        d = get_drive_line(q)
        r = get_readout_line(q)
        amps = iter([0.25, 0.5, 0.75])
        for _ in range(3):
            m = readout(r, square(40, 0.05))
            sync(d, r)
            if m:
                drive(d, square(16, next(amps)))

    compiled = _compile(sweep, schedule="asap", unroll_threshold=0)
    unrolled = _compile(sweep, schedule="asap", unroll_threshold=10**9)
    assert compiled.schedule == unrolled.schedule


def test_a_line_handed_out_again_and_driven_in_an_arm_is_carried_out_of_the_if():
    # get_drive_line(q0) in the arm returns the line d0 holds, which is shared
    # from then on: its drive there still makes the line a result of the if.
    @pulse.kernel
    def again(q0, q1):
        d0 = get_drive_line(q0)
        r = get_readout_line(q1)
        m = readout(r, square(40, 0.05))
        if m:
            line = get_drive_line(q0)
            drive(line, square(16, 0.1))
        else:
            drive(d0, square(24, 0.1))
        drive(d0, square(8, 0.2))

    @pulse.kernel
    def named(q0, q1):
        d0 = get_drive_line(q0)
        r = get_readout_line(q1)
        m = readout(r, square(40, 0.05))
        if m:
            drive(d0, square(16, 0.1))
        else:
            drive(d0, square(24, 0.1))
        drive(d0, square(8, 0.2))

    _yields_once(again)
    end = next(op for op in python_ir(again, Q[0], Q[1]).ops if op.kind == "scf.if_end")
    assert end.attrs == {"result_names": ["d0", "d0.tone"]}
    compiled = _compile(again, 2, schedule="asap")
    compiled._module.run_passes(["pulse-verify"])
    assert compiled.schedule == _compile(named, 2, schedule="asap").schedule


def test_a_line_first_acquired_in_an_arm_is_not_carried_out_of_the_if():
    # q1's line is acquired in the arm that plays on it: the if carries d0
    # only, and the schedule is the one of acquiring the line before the if.
    @pulse.kernel
    def in_arm(q0, q1):
        d0 = get_drive_line(q0)
        r = get_readout_line(q0)
        m = readout(r, square(40, 0.05))
        if m:
            d1 = get_drive_line(q1)
            drive(d1, square(16, 0.1))
            sync(d1, d0)
            drive(d0, square(8, 0.3))
        drive(d0, square(8, 0.2))

    @pulse.kernel
    def before(q0, q1):
        d0 = get_drive_line(q0)
        r = get_readout_line(q0)
        d1 = get_drive_line(q1)
        m = readout(r, square(40, 0.05))
        if m:
            drive(d1, square(16, 0.1))
            sync(d1, d0)
            drive(d0, square(8, 0.3))
        drive(d0, square(8, 0.2))

    end = next(op for op in python_ir(in_arm, Q[0], Q[1]).ops if op.kind == "scf.if_end")
    assert end.attrs == {"result_names": ["d0", "d0.tone"]}
    compiled = _compile(in_arm, 2, schedule="asap")
    compiled._module.run_passes(["pulse-verify"])
    assert compiled.schedule == _compile(before, 2, schedule="asap").schedule


def _traced_lines(monkeypatch, kernel, qudit_count):
    """The channels of each trace compiling *kernel* makes (``_Lines``)."""
    from cudaq_pulse.kernel import _emitter

    made = []

    class Recorded(_emitter._Lines):
        __slots__ = ()

        def __init__(self):
            super().__init__()
            made.append(self)

    monkeypatch.setattr(_emitter, "_Lines", Recorded)
    _compile(kernel, qudit_count)
    return made


def test_a_trace_without_a_measurement_conditioned_if_notes_no_channel(monkeypatch):
    # The branch journal is only for an if's arms: a trace without one gives
    # no channel a place and never makes its channels ones that note.
    @pulse.kernel
    def plain(q0, q1):
        lines = [get_drive_line(q0), get_drive_line(q1)]
        r = get_readout_line(q0)
        bits = [readout(r, square(40, 0.05))]
        for _ in range(3):
            sync(lines[0], lines[1], r)
            drive(lines[0], square(16, 0.1))
            shift_phase(lines[1].tone, 0.2)
        wait(lines[1], 8 * len(bits))

    (lines,) = _traced_lines(monkeypatch, plain, 2)
    assert type(lines).__name__ == "Recorded"
    assert not hasattr(lines, "journal")
    assert not any(hasattr(held, "seq") for held in lines.held.values())

    # With an if, each channel has its place, and no journal is open after it.
    (lines,) = _traced_lines(monkeypatch, _swap_in_loop_in_if, 2)
    assert type(lines).__name__ == "JournalLines"
    assert lines.journal is None
    assert [held.seq for held in lines.held.values()] == list(range(len(lines.held)))


# A container of each kind, and a change of it that keeps its length or
# adds to it in place.
_CHANGED = {
    "deque": ("collections.deque([1, 2])", "values.rotate(1)"),
    "bytearray": ("bytearray(b'ab')", "values.append(3)"),
    "ordered dict": ("collections.OrderedDict(a=1, b=2)", "values.move_to_end('a')"),
    "dict, |= on a key it has": ("{'a': 1}", "values |= {'a': 2}"),
    "set, |=": ("{1}", "values |= {2}"),
    "list in a dict, +=": ("{'a': []}", "values['a'] += [2]"),
    "list subclass": ("_Outcomes([1])", "values.append(2)"),
}


@pytest.mark.parametrize("case", list(_CHANGED))
def test_an_arm_that_changes_a_container_of_any_kind_is_rejected(case):
    made, change = _CHANGED[case]
    source = (
        "def k(q):\n"
        "    d = get_drive_line(q)\n"
        "    r = get_readout_line(q)\n"
        f"    values = {made}\n"
        "    if readout(r, square(40, 0.05)):\n"
        f"        {change}\n"
        "        drive(d, square(16, 0.1))\n"
    )
    namespace: dict = {}
    scope = vars(pulse) | {"collections": collections, "_Outcomes": _Outcomes}
    exec(compile(source, f"<{case}>", "exec"), scope, namespace)
    with pytest.raises(CompilationError, match="may only change list entries that hold lines"):
        pulse.compile(pulse.kernel(namespace["k"])).lower(Q[0])


def _scales(amps, by=6.0):
    amps *= by


class _Held:
    def __init__(self, amps):
        self.amps = amps


# What changes a NumPy array in place. ``amps`` and ``held`` hold it.
_WRITES = {
    "item": "amps[0] = 0.6",
    "item, +=": "amps[0] += 0.5",
    "slice": "amps[:] = 0.6",
    "+= on its name": "amps += 0.5",
    "+= on a view of it": "part = amps[:1]; part += 0.5",
    "a view of it": "amps[:1][0] = 0.6",
    "flat": "amps.flat[0] = 0.6",
    "method": "amps.fill(0.6)",
    "out=": "np.add(amps, 0.5, out=amps)",
    "out by position": "np.add(amps, 0.5, amps)",
    "ufunc.at": "np.add.at(amps, [0], 0.5)",
    "copyto": "np.copyto(amps, 0.6)",
    "function": "_scales(amps)",
    "kernel helper": "_scales_and_drives(d, amps)",
    "in an object": "held.amps[0] = 0.6",
    "in an object, by a function": "_scales(held.amps)",
    "in a dict": "table['x'][0] = 0.6",
    "in a dict, +=": "table['x'] += 0.5",
    "of the module": "_AMPS[0] = 0.6",
}


_SCALES_AND_DRIVES = """\
def _scales_and_drives(line, amps):
    amps *= 6.0
    drive(line, square(16, float(amps[0])))

"""


def _array_kernel(body, **options):
    scope = vars(pulse) | {"np": np, "_scales": _scales, "_AMPS": np.array([0.1, 0.2])}
    source = _SCALES_AND_DRIVES + "def k(q, amps, held, table):\n" + body
    exec(compile(source, "<array>", "exec"), scope)
    return pulse.kernel(**options)(scope["k"]), scope["_AMPS"]


def _array_arguments():
    return np.array([0.1, 0.2]), _Held(np.array([0.1, 0.2])), {"x": np.array([0.1, 0.2])}


_MEASURED_WRITE = """\
    d = get_drive_line(q)
    m = readout(get_readout_line(q), square(40, 0.05))
    if m:
        {then}
    else:
        {other}
    drive(d, square(16, float(amps[0])))
"""


@pytest.mark.parametrize("arm", ["then", "other"])
@pytest.mark.parametrize("write", list(_WRITES))
def test_an_arm_that_changes_a_numpy_array_made_before_it_is_rejected(write, arm):
    # The code after the if would read the change for every outcome.
    arms = {"then": "drive(d, square(16, 0.3))", "other": "drive(d, square(16, 0.4))"}
    arms[arm] = _WRITES[write]
    kernel, module = _array_kernel(_MEASURED_WRITE.format(**arms))
    amps, held, table = _array_arguments()
    with pytest.raises(CompilationError, match="cannot change a NumPy array made before it"):
        pulse.compile(kernel).lower(Q[0], amps, held, table)
    # The caller's arrays hold what they did.
    for array in (amps, held.amps, table["x"], module):
        assert array.tolist() == [0.1, 0.2]


@pytest.mark.parametrize(
    ("own", "amplitude"),
    [
        ("own = amps * 6; own[1] = 0.5", "amps[0] * 6"),
        ("own = np.zeros(2); own += 0.6", "0.6"),
        ("own = amps.copy(); _scales(own)", "amps[0] * 6.0"),
        ("own = np.empty(2); np.multiply(amps, 6, own)", "amps[0] * 6"),
    ],
)
def test_an_arm_may_change_an_array_of_its_own(own, amplitude):
    drives = "drive(d, square(16, float({})))".format
    arms = (f"{own}; {drives('own[0]')}", drives(amplitude))
    kernels = (_array_kernel(_MEASURED_WRITE.format(then=arm, other="pass"))[0] for arm in arms)
    own_array, number = (pulse.compile(k).lower(Q[0], *_array_arguments()).mlir() for k in kernels)
    assert own_array == number


@pytest.mark.parametrize("write", ["np.add(amps, 0.1, amps)", "np.add.at(amps, [0], 0.1)"])
def test_a_loop_that_writes_an_array_in_a_call_is_unrolled(write):
    def body(loop):
        return (
            "    d = get_drive_line(q)\n"
            f"    {loop}\n"
            "        drive(d, square(16, float(amps[0])))\n"
            "        wait(d, 8)\n"
            f"        {write}\n"
        )

    kept, _ = _array_kernel(body("for _ in range(4):"), unroll_threshold=0)
    each, _ = _array_kernel(body("for _ in (0, 1, 2, 3):"))
    programs = [pulse.compile(k).lower(Q[0], *_array_arguments()).mlir() for k in (kept, each)]
    assert programs[0] == programs[1]


@pytest.mark.parametrize("made", ["collections.deque()", "bytearray()"])
def test_a_loop_that_adds_to_a_deque_or_bytearray_traces_each_iteration(made):
    source = (
        "def k(q):\n"
        "    d = get_drive_line(q)\n"
        "    r = get_readout_line(q)\n"
        f"    values = {made}\n"
        "    for _ in range(4):\n"
        "        readout(r, square(40, 0.05))\n"
        "        values.append(1)\n"
        "    drive(d, square(8 * len(values), 0.1))\n"
    )
    namespace: dict = {}
    exec(compile(source, "<adds>", "exec"), vars(pulse) | {"collections": collections}, namespace)
    events = pulse.compile(pulse.kernel(namespace["k"])).lower(Q[0]).schedule
    assert [e.duration_cycles for e in events if e.kind == "drive"] == [32]


def _beside_a_list(condition, listed, change=""):
    source = (
        "def k(q):\n"
        "    d = get_drive_line(q)\n"
        "    r = get_readout_line(q)\n"
        "    n = get_n.submit().result()\n"
        "    outcomes = [0.5]\n"
        "    for _ in range(3):\n"
        "        m = readout(r, square(40, 0.05))\n"
        "        m2 = readout(r, square(40, 0.05))\n"
        "        sync(d, r)\n"
        f"        if {condition}:\n"
        f"            drive(d, square(16, 0.1)){change}\n"
        "        drive(d, square(8, 0.2 if n > 3 else 0.1))\n"
        + ("        outcomes.append(m)\n" if listed else "")
    )
    scope = vars(pulse) | {"get_n": pulse.classical(_get_n, max_latency_ns=0)}
    namespace: dict = {}
    exec(compile(source, "<beside>", "exec"), scope, namespace)
    return pulse.kernel(unroll_threshold=10**9)(namespace["k"])


_CONDITIONS = [
    "m and not m2",
    "(n > 3) & (n < 9)",
    "(n > 3) | (n < 1)",
    "n in (1, 5)",
    "(n > 3) is True",
    "any([n > 3, n < 1])",
    "all([n > 1, n < 9])",
]


@pytest.mark.parametrize("condition", _CONDITIONS)
def test_runtime_conditions_beside_a_growing_list_trace_as_without_it(condition):
    # The list is copied only if an arm changes it: these arms do not.
    listed = pulse.compile(_beside_a_list(condition, True)).lower(Q[0]).schedule
    assert listed == pulse.compile(_beside_a_list(condition, False)).lower(Q[0]).schedule


@pytest.mark.parametrize("condition", ["m and m2", "(n > 3) & (n < 9)", "any([n > 3, n < 1])"])
def test_an_arm_on_a_combined_condition_that_changes_a_list_entry_is_rejected(condition):
    kernel = _beside_a_list(condition, True, change="; outcomes[0] = 0.25")
    with pytest.raises(CompilationError, match="may only change list entries that hold lines"):
        pulse.compile(kernel).lower(Q[0])


def test_an_arm_that_changes_a_list_entry_is_rejected():
    @pulse.kernel
    def changes(q):
        d = get_drive_line(q)  # noqa: F821
        r = get_readout_line(q)  # noqa: F821
        values = [1.0, 2.0]
        if readout(r, square(40, 0.05)):  # noqa: F821
            values[0] = 3.0
            drive(d, square(16, 0.1))  # noqa: F821

    with pytest.raises(CompilationError, match="may only change list entries that hold lines"):
        pulse.compile(changes).lower(Q[0])


# A place of a nested list or a dict, and what the arm binds it to.
_NESTED = {
    "list in a list": ("[[d, e], [d, e]]", "held[0][0]"),
    "dict": ("{0: d, 1: e}", "held[0]"),
    "list in a dict": ("{'a': [d, e]}", "held['a'][0]"),
}


def _binds_nested(case, bound, before):
    made, place = _NESTED[case]
    source = (
        "def k(q0, q1):\n"
        "    d, e = get_drive_line(q0), get_drive_line(q1)\n"
        "    r = get_readout_line(q0)\n"
        f"    held = {made}\n"
        f"    {before}\n"
        "    if readout(r, square(40, 0.05)):\n"
        "        drive(d, square(16, 0.1))\n"
        f"        {place} = {bound}\n"
        f"    drive({place}, square(24, 0.3))\n"
    )
    namespace: dict = {}
    exec(compile(source, "<nested>", "exec"), dict(vars(pulse.ops)), namespace)
    return pulse.kernel(namespace["k"])


@pytest.mark.parametrize("before", ["pass", "drive(d, square(8, 0.2))"])
@pytest.mark.parametrize("case", list(_NESTED))
def test_an_arm_may_bind_a_nested_place_to_the_line_it_holds(case, before):
    # The drive gives the line another value, which is no other line.
    bound, left = (_binds_nested(case, line, before) for line in ("d", _NESTED[case][1]))
    assert _events(bound, Q[0], Q[1]) == _events(left, Q[0], Q[1])


@pytest.mark.parametrize("bound", ["e", "d.tone", "None"])
@pytest.mark.parametrize("case", list(_NESTED))
def test_an_arm_that_binds_a_nested_place_to_another_line_is_rejected(case, bound):
    with pytest.raises(CompilationError, match="may only change list entries that hold lines"):
        pulse.compile(_binds_nested(case, bound, "pass")).lower(Q[0], Q[1])


def test_an_arm_whose_plain_python_call_reorders_a_list_is_rejected():
    rng = random.Random(0)

    @pulse.kernel
    def shuffles(q):
        d = get_drive_line(q)  # noqa: F821
        r = get_readout_line(q)  # noqa: F821
        values = [1.0, 2.0, 3.0, 4.0]
        if readout(r, square(40, 0.05)):  # noqa: F821
            rng.shuffle(values)
            drive(d, square(16, 0.1))  # noqa: F821

    with pytest.raises(CompilationError, match="may only change list entries that hold lines"):
        pulse.compile(shuffles).lower(Q[0])


def _events(kernel, *qudits):
    return [
        (e.kind, e.line, e.start_cycles, e.duration_cycles)
        for e in pulse.compile(kernel).lower(*qudits).schedule
    ]


@pulse.classical(max_latency_ns=400)
def _corrections(bits: pulse.Bits) -> pulse.Bits:
    return [bits[0], bits[0]]


def test_corrections_from_an_answer_drive_lines_held_in_a_list():
    @pulse.kernel
    def listed(q0, q1, q2):
        data = [get_drive_line(q0), get_drive_line(q1)]  # noqa: F821
        probe = get_readout_line(q2)  # noqa: F821
        for _ in range(2):
            fix = _corrections.submit([readout(probe, square(80, 0.05))]).result()  # noqa: F821
            for k in range(2):
                if fix[k]:
                    drive(data[k], square(16, 0.3))  # noqa: F821

    @pulse.kernel
    def named(q0, q1, q2):
        d0 = get_drive_line(q0)  # noqa: F821
        d1 = get_drive_line(q1)  # noqa: F821
        probe = get_readout_line(q2)  # noqa: F821
        for _ in range(2):
            fix = _corrections.submit([readout(probe, square(80, 0.05))]).result()  # noqa: F821
            if fix[0]:
                drive(d0, square(16, 0.3))  # noqa: F821
            if fix[1]:
                drive(d1, square(16, 0.3))  # noqa: F821

    assert _events(listed, Q[0], Q[1], Q[2]) == _events(named, Q[0], Q[1], Q[2])


class _ReadCounted(list):
    """A list of lines that counts how often its items are read."""

    reads = 0

    def __getitem__(self, i):
        _ReadCounted.reads += 1
        return list.__getitem__(self, i)


def _read_counted(body: str, tag: str):
    scope = vars(pulse) | {"ReadCounted": _ReadCounted}
    exec(compile("def k(qudits):\n" + body, f"<{tag}>", "exec"), scope)
    return pulse.kernel(scope["k"])


# Kernels holding their drive lines in a list subclass, the qudits each takes, and how often one
# compile reads the list's items: main's counts, which tracing an if must not change.
_SUBCLASS_READS = {
    "across an if": (
        2,
        7,
        """\
    lines = ReadCounted([get_drive_line(q) for q in qudits])
    probes = [get_readout_line(q) for q in qudits]
    bits = []
    bits.append(readout(probes[0], square(40, 0.05)))
    if bits[0]:
        drive(lines[0], square(8, 0.1))
    else:
        drive(lines[1], square(16, 0.1))
    drive(lines[0], square(8, 0.2))
""",
    ),
    "entries swapped in the then arm": (
        2,
        5,
        """\
    lines = ReadCounted([get_drive_line(q) for q in qudits])
    probes = [get_readout_line(q) for q in qudits]
    bits = []
    bits.append(readout(probes[0], square(40, 0.05)))
    if bits[0]:
        lines[0], lines[1] = lines[1], lines[0]
    wait(probes[1], 8)
""",
    ),
    "nine lines, an empty if": (
        3,
        10,
        """\
    lines = ReadCounted([get_drive_line(q) for q in qudits] * 3)
    probes = [get_readout_line(q) for q in qudits]
    bits = []
    bits.append(readout(probes[0], square(40, 0.05)))
    if bits[0]:
        pass
    wait(probes[1], 8)
""",
    ),
    "swapped in a rolled loop": (
        2,
        6,
        """\
    lines = ReadCounted([get_drive_line(q) for q in qudits])
    probes = [get_readout_line(q) for q in qudits]
    for _ in range(3):
        lines[0], lines[1] = lines[1], lines[0]
        wait(probes[0], 8)
        wait(probes[1], 8)
    wait(probes[1], 8)
""",
    ),
}


@pytest.mark.parametrize("case", list(_SUBCLASS_READS))
def test_a_list_subclass_of_lines_is_read_as_often_as_before(case):
    qudits, reads, body = _SUBCLASS_READS[case]
    kernel = _read_counted(body, case)
    _ReadCounted.reads = 0
    pulse.compile(kernel).lower(Q[0:qudits])
    assert _ReadCounted.reads == reads


# Kernels whose lists of lines alias, are copied or held elsewhere, or change
# between and inside measurement-conditioned ifs, each if the last statement
# of its loop: its else arm only jumps back to the loop, and the if takes it
# as changing nothing instead of tracing it. That must leave what tracing it
# does.
_EMPTY_ELSE = {
    "copied, aliased and held in a dict": """\
    lines = [get_drive_line(q) for q in qudits]
    probes = [get_readout_line(q) for q in qudits]
    copy = list(lines)
    alias = lines
    keyed = {"a": lines}
    bits = [readout(probes[k], square(40, 0.05)) for k in range(4)]
    for k in range(4):
        drive(alias[k], square(8, 0.2))
        if bits[k]:
            drive(copy[k], square(8, 0.1))
            drive(keyed["a"][-1], square(16, 0.1))
            lines[0], lines[3] = lines[3], lines[0]
    drive(lines[0], square(8, 0.3))
""",
    "a copy read between ifs": """\
    lines = [get_drive_line(q) for q in qudits]
    probes = [get_readout_line(q) for q in qudits]
    copy = list(lines)
    bits = [readout(probes[k], square(40, 0.05)) for k in range(4)]
    x = lines[1]
    for k in range(4):
        wait(copy[1], 8)
        if bits[k]:
            drive(lines[k], square(8, 0.1))
    drive(x, square(8, 0.2))
    drive(lines[1], square(8, 0.3))
""",
    "every line synced through a list of all": """\
    lines = [get_drive_line(q) for q in qudits] * 3
    probes = [get_readout_line(q) for q in qudits]
    sync(*lines, *probes)
    bits = [readout(probes[k], square(40, 0.05)) for k in range(4)]
    for k in range(4):
        if bits[k]:
            drive(lines[k + 12], square(8, 0.1))
""",
    "changed between ifs": """\
    lines = [get_drive_line(q) for q in qudits]
    probes = [get_readout_line(q) for q in qudits]
    bits = [readout(probes[k], square(40, 0.05)) for k in range(4)]
    for k in range(4):
        lines[0], lines[2] = lines[2], lines[0]
        lines[1:2] = [lines[3]]
        lines += [lines[0]]
        del lines[-1]
        if bits[k]:
            drive(lines[k], square(8, 0.1))
    drive(lines[1], square(8, 0.2))
""",
    "changed in an arm": """\
    lines = [get_drive_line(q) for q in qudits]
    probes = [get_readout_line(q) for q in qudits]
    bits = [readout(probes[k], square(40, 0.05)) for k in range(4)]
    for k in range(4):
        if bits[k]:
            lines.append(lines[k])
    drive(lines[0], square(8, 0.2))
""",
}


def _traced(body: str, tag: str) -> str:
    scope = dict(vars(pulse))
    exec(compile("def k(qudits):\n" + body, f"<{tag}>", "exec"), scope)
    try:
        return pulse.compile(pulse.kernel(scope["k"])).lower(Q[0:12]).mlir()
    except (CompilationError, RuntimeError) as e:
        return f"error: {type(e).__name__}: {e}"


@pytest.mark.parametrize("case", list(_EMPTY_ELSE))
def test_an_else_arm_that_only_jumps_back_is_taken_as_traced(case, monkeypatch):
    from cudaq_pulse.kernel import _emitter

    body = _EMPTY_ELSE[case]
    arms = []
    trace_arm = _emitter.PulseIREmitter._trace_arm

    def counted(self, view, branch, join, start, snapshot):
        arms.append(start)
        return trace_arm(self, view, branch, join, start, snapshot)

    monkeypatch.setattr(_emitter.PulseIREmitter, "_trace_arm", counted)
    taken = _traced(body, case)
    skipped = len(arms)
    arms.clear()
    # No arm is a jump: every else arm is traced.
    monkeypatch.setattr(_emitter, "JUMP", -1)
    assert _traced(body, case) == taken
    assert taken.startswith("error") or len(arms) > skipped


# An old value of a line: `t` names line 0 as it was before the drive, which
# was through `a`. Each kernel binds a list place or a name to it in an arm
# of a measurement-conditioned if, where it is the line's current value, as
# get_drive_line(q0) is: every name and place holds line 0 on both paths, and
# the kernel is the one written with get_drive_line(q0) in its place.
_BEFORE_OLD_LINE = """\
    lines = [get_drive_line(q0), get_drive_line(q1)]
    a = lines[0]
    t = a
    drive({first}, square(16, 0.1))
    m = readout(get_readout_line(q0), square(40, 0.05))
"""
_OLD_LINE = {
    "a place, driven after": (
        "a",
        "    if m:\n        lines[0] = {old}\n    drive(lines[0], square(16, 0.1))\n",
    ),
    "a place, waited on after": (
        "a",
        "    if m:\n        lines[0] = {old}\n    wait(lines[0], 16)\n",
    ),
    "a place, the other name driven after": (
        "a",
        "    if m:\n        lines[0] = {old}\n    drive(a, square(16, 0.1))\n",
    ),
    "a place, the old name driven first": (
        "t",
        "    if m:\n        lines[0] = {old}\n    drive(lines[0], square(16, 0.1))\n",
    ),
    "a place, the old name driven first, waited on after": (
        "t",
        "    if m:\n        lines[0] = {old}\n    wait(lines[0], 16)\n",
    ),
    "a place, the old name driven first and the other after": (
        "t",
        "    if m:\n        lines[0] = {old}\n    drive(a, square(16, 0.1))\n",
    ),
    "a place and the old name swapped": (
        "t",
        "    if m:\n        t, lines[0] = lines[0], {old}\n"
        "    drive(lines[0], square(16, 0.1))\n    drive(t, square(16, 0.1))\n",
    ),
    "a place, driven in the arm": (
        "a",
        "    if m:\n        lines[0] = {old}\n        drive(lines[0], square(16, 0.1))\n"
        "    drive(lines[0], square(16, 0.1))\n    drive(a, square(16, 0.1))\n",
    ),
    "a place, the line driven in the arm through another name": (
        "a",
        "    if m:\n        lines[0] = {old}\n        drive(a, square(16, 0.1))\n"
        "    drive(lines[0], square(16, 0.1))\n",
    ),
    "a place, in the else arm": (
        "a",
        "    if m:\n        drive(lines[1], square(16, 0.1))\n    else:\n        lines[0] = {old}\n"
        "    drive(lines[0], square(16, 0.1))\n",
    ),
    "a name, in each arm": (
        "a",
        "    if m:\n        u = {old}\n    else:\n        u = a\n    drive(u, square(16, 0.1))\n",
    ),
}


def _paths(source: str, **options):
    """The schedule of kernel ``k(q0, q1, q2)`` of *source*, and the drives
    it plays when its measurements are set and when they are not."""
    scope = dict(vars(pulse))
    exec(compile(source, "<k>", "exec"), scope)
    lowered = pulse.compile(pulse.kernel(scope["k"]), **options).lower(Q[0], Q[1], Q[2])
    events = [(e.kind, e.qudit, e.start_cycles, e.duration_cycles) for e in lowered.schedule]
    return events, [lowered._concrete().drive_frames([], outcome)[0] for outcome in (1, 0)]


@pytest.mark.parametrize("case", list(_OLD_LINE))
def test_an_old_value_of_a_line_bound_in_an_arm_is_its_current_value(case):
    first, body = _OLD_LINE[case]
    head = "def k(q0, q1, q2):\n" + _BEFORE_OLD_LINE.format(first=first)
    for options in ({}, {"passes": ()}):
        old = _paths(head + body.format(old="t"), **options)
        assert old == _paths(head + body.format(old="get_drive_line(q0)"), **options)


# Two names bound in an arm to one line, which they then hold on both paths:
# the if makes one result for them, as for one name.
_ONE_LINE_TWO_NAMES = {
    "bound in the then arm": (
        "    if m:\n        drive(a, square(16, 0.1))\n        t = a\n"
        "    drive(t, square(16, 0.1))\n",
        "    if m:\n        drive(a, square(16, 0.1))\n    drive(a, square(16, 0.1))\n",
    ),
    "bound in both arms": (
        "    if m:\n        drive(a, square(16, 0.1))\n        t = a\n    else:\n        t = a\n"
        "    drive(t, square(16, 0.1))\n    drive(a, square(16, 0.1))\n",
        "    if m:\n        drive(a, square(16, 0.1))\n"
        "    drive(a, square(16, 0.1))\n    drive(a, square(16, 0.1))\n",
    ),
}


@pytest.mark.parametrize("case", list(_ONE_LINE_TWO_NAMES))
def test_two_names_an_arm_binds_to_one_line_take_one_result(case):
    two, one = _ONE_LINE_TWO_NAMES[case]
    head = (
        "def k(q0, q1, q2):\n    a = get_drive_line(q0)\n    t = a\n"
        "    m = readout(get_readout_line(q0), square(40, 0.05))\n"
    )
    for options in ({}, {"passes": ()}):
        assert _paths(head + two, **options) == _paths(head + one, **options)


# A helper that binds its parameter to another value leaves the names its
# caller passed as they were, as in Python: a line or tone follows only what
# the helper does to it.
_HELPERS = """\
def rebind(x, y):
    x = y
    drive(x, square(16, 0.1))

def rebind_only(x, y):
    x = y

def another_waveform(w):
    w = square(8, 0.2)

def rebind_in_an_arm(x, y, m):
    if m:
        x = y
        drive(x, square(16, 0.1))

"""
_REBOUND_PARAMETER = {
    "rebound and driven": (
        "    rebind(a, b)\n    wait(a, 8)\n",
        "    drive(b, square(16, 0.1))\n    wait(a, 8)\n",
    ),
    "rebound only": (
        "    rebind_only(a, b)\n    wait(a, 8)\n    wait(b, 8)\n",
        "    wait(a, 8)\n    wait(b, 8)\n",
    ),
    "a waveform": (
        "    w = square(16, 0.1)\n    another_waveform(w)\n    drive(a, w)\n",
        "    w = square(16, 0.1)\n    drive(a, w)\n",
    ),
}


@pytest.mark.parametrize("case", list(_REBOUND_PARAMETER))
def test_a_helper_binding_its_parameter_leaves_the_callers_names(case):
    called, written = _REBOUND_PARAMETER[case]
    head = _HELPERS + "def k(q0, q1, q2):\n    a = get_drive_line(q0)\n    b = get_drive_line(q1)\n"
    assert _paths(head + called) == _paths(head + written)


def test_a_helper_binding_its_parameter_in_an_arm_leaves_the_callers_line():
    # The helper's name holds another line on each path after its if, so the
    # if may not be verified; the caller's wait is on its own line either way.
    head = _HELPERS + (
        "def k(q0, q1, q2):\n    a = get_drive_line(q0)\n    b = get_drive_line(q1)\n"
        "    m = readout(get_readout_line(q0), square(40, 0.05))\n"
    )
    called = _paths(head + "    rebind_in_an_arm(a, b, m)\n    wait(a, 8)\n", passes=())
    written = "    if m:\n        drive(b, square(16, 0.1))\n    wait(a, 8)\n"
    assert called == _paths(head + written, passes=())
