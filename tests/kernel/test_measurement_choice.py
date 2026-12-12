# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Numbers and waveforms chosen by a measurement-conditioned if.

A name the arms of an if on a measurement leave different numbers on holds,
after the if, the value of the arm that ran: one select on the measurement.
Where the target takes that parameter at run time every use reads the
select; elsewhere an op given it runs in each arm of an if on the same
measurement. Each chosen form must compile, schedule and simulate exactly
like the form with the op written in the arms, with either lowering.
"""

from __future__ import annotations

import inspect
import math
import re

import cudaq_pulse as pulse
import cudaq_pulse.compiler
import cudaq_pulse.ops
import numpy as np
import pytest
from cudaq_pulse.kernel.ir_builder import CompilationError
from cudaq_pulse.quantum_systems._registry import current_quantum_system

from tests._handles import Q
from tests._ir import python_ir
from tests.runtime._lowering import EVOLVE_PASSES, _handles
from tests.runtime.test_simulate import _HALF_PI, _PI, _run, _target, conditional_flip


def _lower(kernel, n=1, **kwargs):
    return pulse.compile(kernel, **kwargs).lower(*[Q[i] for i in range(n)])


def _events(kernel, n=1, **kwargs):
    return [
        (e.kind, e.line, e.start_cycles, e.duration_cycles)
        for e in _lower(kernel, n, **kwargs).schedule
    ]


def _line_of(kernel, text):
    """The source line of *kernel* that contains *text*."""
    lines, first = inspect.getsourcelines(kernel.__wrapped__)
    return first + next(i for i, line in enumerate(lines) if text in line)


def _kinds(kernel, *args):
    return [op.kind for op in python_ir(kernel, *args).ops]


# ── Chosen in both arms ──────────────────────────────────────────────


@pulse.kernel
def chosen(q):
    d = get_drive_line(q)
    r = get_readout_line(q)
    m = readout(r, square(100, 0.05))
    if m:
        amp = 0.3
    else:
        amp = 0.1
    drive(d, square(40, amp))
    wait(d, 10)


@pulse.kernel
def in_arms(q):
    d = get_drive_line(q)
    r = get_readout_line(q)
    m = readout(r, square(100, 0.05))
    if m:
        drive(d, square(40, 0.3))
    else:
        drive(d, square(40, 0.1))
    wait(d, 10)


@pytest.mark.parametrize("schedule", ["asap", "alap"])
def test_a_number_chosen_in_both_arms_schedules_like_the_op_in_the_arms(schedule):
    events = _events(chosen, schedule=schedule)
    assert events == _events(in_arms, schedule=schedule)
    # The drive waits for the measurement that chose its amplitude.
    assert [e[2] for e in events if e[0] == "drive"] == [100, 100]


def test_the_op_given_a_choice_is_emitted_in_each_arm():
    kinds = _kinds(chosen, Q[0])
    # The if that chose amp has empty arms; the drive is in the next one.
    start = kinds.index("scf.if")
    assert kinds[start : start + 5] == [
        "scf.if",
        "scf.yield",
        "scf.else",
        "scf.yield",
        "scf.if_end",
    ]
    # One waveform for each amplitude, then the drive in each arm.
    assert kinds[start + 5 :] == [
        "pulse.square",
        "pulse.square",
        "scf.if",
        "pulse.drive",
        "scf.yield",
        "scf.else",
        "pulse.drive",
        "scf.yield",
        "scf.if_end",
        "pulse.wait",
    ]
    assert _amplitudes(chosen) == [0.3, 0.1]
    compiled = _lower(chosen)
    compiled._module.run_passes(["pulse-verify"])
    for export in (compiled.export_to_controller, compiled.export_to_emulator):
        assert export()["events"]


def test_a_prior_value_and_one_arm_choose_too():
    @pulse.kernel
    def prior(q):
        d = get_drive_line(q)
        r = get_readout_line(q)
        m = readout(r, square(100, 0.05))
        amp = 0.1
        if m:
            amp = 0.3
        drive(d, square(40, amp))
        wait(d, 10)

    assert _events(prior) == _events(in_arms)


def test_a_wait_chosen_by_a_count():
    @pulse.kernel
    def k(q0):
        d0 = get_drive_line(q0)
        r0 = get_readout_line(q0)
        bit = readout(r0, square(300, 0.05))
        n = 1
        if bit:
            n = 2
        wait(d0, 10 * n)
        drive(d0, square(40, 0.1))

    ir = python_ir(k, Q[0])
    waits = [op.attrs["duration"] for op in ir.ops if op.kind == "pulse.wait"]
    assert waits == [20, 10]
    # The drive after the if starts when the longer arm ends.
    assert _events(k)[-1] == ("drive", 0, 300 + 20, 40)


# ── elif chains and nested ifs ───────────────────────────────────────


@pulse.kernel
def elif_chain(q0, q1):
    d = get_drive_line(q0)
    r0 = get_readout_line(q0)
    r1 = get_readout_line(q1)
    a = readout(r0, square(100, 0.05))
    b = readout(r1, square(60, 0.05))
    if a:
        amp = 0.3
    elif b:
        amp = 0.2
    else:
        amp = 0.1
    drive(d, square(40, amp))


@pulse.kernel
def elif_in_arms(q0, q1):
    d = get_drive_line(q0)
    r0 = get_readout_line(q0)
    r1 = get_readout_line(q1)
    a = readout(r0, square(100, 0.05))
    b = readout(r1, square(60, 0.05))
    if a:
        drive(d, square(40, 0.3))
    elif b:
        drive(d, square(40, 0.2))
    else:
        drive(d, square(40, 0.1))


@pulse.kernel
def nested(q0, q1):
    d = get_drive_line(q0)
    r0 = get_readout_line(q0)
    r1 = get_readout_line(q1)
    a = readout(r0, square(100, 0.05))
    b = readout(r1, square(60, 0.05))
    if a:
        if b:
            amp = 0.4
        else:
            amp = 0.3
    else:
        amp = 0.1
    drive(d, square(40, amp))


@pulse.kernel
def nested_in_arms(q0, q1):
    d = get_drive_line(q0)
    r0 = get_readout_line(q0)
    r1 = get_readout_line(q1)
    a = readout(r0, square(100, 0.05))
    b = readout(r1, square(60, 0.05))
    if a:
        if b:
            drive(d, square(40, 0.4))
        else:
            drive(d, square(40, 0.3))
    else:
        drive(d, square(40, 0.1))


@pytest.mark.parametrize(
    ("kernel", "reference"), [(elif_chain, elif_in_arms), (nested, nested_in_arms)]
)
def test_elif_chains_and_nested_ifs_choose_like_the_op_in_the_arms(kernel, reference):
    assert _events(kernel, 2) == _events(reference, 2)
    kinds = _kinds(kernel, Q[0], Q[1])
    # The two ifs that chose amp, then the drive's two.
    assert kinds.count("scf.if") == 2 + 2 and kinds.count("pulse.drive") == 3
    assert _amplitudes(kernel, 2) == _amplitudes(reference, 2)


def _amplitudes(kernel, n=1):
    """The amplitude of each drive's waveform, in program order."""
    ops = python_ir(kernel, *[Q[i] for i in range(n)]).ops
    wf = {op.results[0].vid: op.attrs.get("amplitude") for op in ops if op.results}
    return [wf[op.operands[1].vid] for op in ops if op.kind == "pulse.drive"]


def test_choices_on_two_measurements_combine():
    @pulse.kernel
    def k(q0, q1):
        d = get_drive_line(q0)
        r0 = get_readout_line(q0)
        r1 = get_readout_line(q1)
        a = readout(r0, square(100, 0.05))
        b = readout(r1, square(60, 0.05))
        scale = 1.0
        if a:
            scale = 2.0
        amp = 0.1
        if b:
            amp = 0.2
        drive(d, square(40, amp * scale))

    # b decides the outer if of the drive, a the inner ones.
    assert _amplitudes(k, 2) == pytest.approx([0.4, 0.2, 0.2, 0.1])
    assert _kinds(k, Q[0], Q[1]).count("scf.if") == 2 + 3


# ── Using a choice ───────────────────────────────────────────────────


def test_arithmetic_casts_and_pure_calls_apply_to_each_value():
    def halve(x):
        return x / 2

    @pulse.kernel
    def k(q):
        d = get_drive_line(q)
        r = get_readout_line(q)
        m = readout(r, square(100, 0.05))
        if m:
            x = 0.6
        else:
            x = 0.2
        drive(d, square(40, -halve(x)))
        drive(d, square(40, min(x, 0.5)))
        drive(d, square(40, math.sin(x)))
        wait(d, int(x * 100))

    assert _amplitudes(k) == pytest.approx([-0.3, -0.1, 0.5, 0.2, math.sin(0.6), math.sin(0.2)])
    ops = python_ir(k, Q[0]).ops
    assert [op.attrs["duration"] for op in ops if op.kind == "pulse.wait"] == [60, 20]


def test_a_choice_as_a_condition_branches_on_its_measurement():
    @pulse.kernel
    def k(q):
        d = get_drive_line(q)
        r = get_readout_line(q)
        m = readout(r, square(100, 0.05))
        if m:
            amp = 0.3
        else:
            amp = 0.0
        if amp > 0.2:
            drive(d, square(40, 0.1))
        if not amp:
            wait(d, 30)
        if amp < 1.0:  # true in both arms: an if known while tracing
            wait(d, 5)

    ir = python_ir(k, Q[0])
    ifs = [op for op in ir.ops if op.kind == "scf.if"]
    assert len(ifs) == 3 and all(op.operands[0].vtype == "measurement" for op in ifs)
    kinds = [op.kind for op in ir.ops]
    arms = []
    for start in [i for i, kind in enumerate(kinds) if kind == "scf.if"]:
        middle = kinds.index("scf.else", start)
        end = kinds.index("scf.if_end", middle)
        arms.append((kinds[start + 1 : middle - 1], kinds[middle + 1 : end - 1]))
    # amp > 0.2 holds where m does, and `not amp` where m does not.
    assert arms == [([], []), (["pulse.square", "pulse.drive"], []), ([], ["pulse.wait"])]
    assert kinds[-1] == "pulse.wait"


# ── Values kept on the stack across the if that tests them ───────────
#
# `and`, `or` and a chained comparison keep a value on Python's stack across
# the if that tests it. Each case below is a kernel body after two readouts
# (results s0 and s1) that drives or waits on the line f; what it does is
# checked for every outcome of the two results against the same body run as
# plain Python: in the events of the controller export, and by simulating it
# beside a kernel written from Python's values with plain ifs on the results.


@pulse.classical(max_latency_ns=0)
def _pick(bits: pulse.Bits) -> int:
    return 5 if bits[0] else 0


@pulse.classical(max_latency_ns=0)
def _pick_float(bits: pulse.Bits) -> float:
    return 0.5 if bits[0] else 0.0


@pulse.classical(max_latency_ns=0)
def _pick_bit(bits: pulse.Bits) -> bool:
    return bool(bits[0])


_KEPT_HEAD = (
    "def k(q, p, t):\n"
    "    f, rf = get_drive_line(t), get_readout_line(t)\n"
    "    s0 = readout(get_readout_line(q), square(100, 0.05))\n"
    "    s1 = readout(get_readout_line(p), square(100, 0.05))\n"
)
_KEPT_TAIL = "    sync(f, rf)\n    readout(rf, square(100, 0.05))\n"


def _kept_kernel(body, **options):
    scope = {"pick": _pick, "pickf": _pick_float, "pickb": _pick_bit}
    exec(compile(_KEPT_HEAD + body + _KEPT_TAIL, "<kept>", "exec"), scope)  # noqa: S102
    return pulse.compile(pulse.kernel(scope["k"]), **options).lower(Q[0], Q[1], Q[2])


class _Answer:
    def __init__(self, value):
        self.value = value

    def result(self):
        return self.value


class _Call:
    def __init__(self, function):
        self.function = function

    def submit(self, bits):
        return _Answer(self.function(bits))


def _python_ops(body, s0, s1):
    """What *body* does on f, run as plain Python where the results are
    *s0* and *s1*: ("drive", cycles, amplitude) and ("wait", cycles)."""
    ops = []
    scope = {
        "s0": s0,
        "s1": s1,
        "f": "f",
        "square": lambda duration, amplitude: (duration, amplitude),
        "drive": lambda line, wave: ops.append(("drive", int(wave[0]), round(float(wave[1]), 6))),
        "wait": lambda line, cycles: ops.append(("wait", int(cycles))),
        "pick": _Call(lambda bits: 5 if bits[0] else 0),
        "pickf": _Call(lambda bits: 0.5 if bits[0] else 0.0),
        "pickb": _Call(lambda bits: bool(bits[0])),
    }
    exec(compile("if True:\n" + body, "<python>", "exec"), scope)  # noqa: S102
    return ops


def _exported_ops(low, s0, s1):
    """The drives of f in the controller export of *low* whose conditions
    hold where the results are *s0* and *s1*, as ``_python_ops`` gives them;
    None if a condition is not a test of one of the two results."""
    events = low.export_to_controller()["events"]
    readouts = [e["index"] for e in events if e["kind"] == "readout"]
    results = {readouts[0]: s0, readouts[1]: s1}
    ops = []
    for event in events:
        if event["kind"] != "drive" or event["qudit"] != 2:
            continue
        for condition in event["conditions"]:
            tested = condition["readouts"]
            if condition["test"] != "is_set" or len(tested) != 1 or tested[0] not in results:
                return None
        if all(results[c["readouts"][0]] == c["arm"] for c in event["conditions"]):
            ops.append(("drive", event["duration_cycles"], round(event["amplitude"]["re"], 6)))
    return ops


def _simulated(low):
    plus = np.array([1, 1]) / np.sqrt(2)
    state = np.kron(np.array([1, 0]), np.kron(plus, plus))  # q and p in |+>, the flag in |0>
    result = pulse.simulate(low, initial_state=state, levels=2)
    readouts = [e for e in low.schedule if e.kind == "readout"]
    order = [e.qudit for _, _, e in sorted((e.start_cycles, k, e) for k, e in enumerate(readouts))]
    seen = {}
    for branch in result.branches:
        levels = dict(zip(order, branch.levels, strict=True))
        key = tuple(levels[q] for q in (0, 1, 2))
        seen[key] = seen.get(key, 0.0) + branch.probability
    return seen


def _close_to(probabilities):
    """*probabilities* of the outcomes of the three readouts, to what the
    two kernels' schedules may differ by: an amplitude or a test that is
    not Python's moves them by a hundred times as much."""
    return pytest.approx(probabilities, abs=2e-3)


def _written_out(body):
    """The kernel body that does, in each arm of plain ifs on the two
    results, what *body* does there as plain Python."""

    def arm(s0, s1):
        ops = _python_ops(body, s0, s1)
        lines = [
            f"drive(f, square({op[1]}, {op[2]!r}))" if op[0] == "drive" else f"wait(f, {op[1]})"
            for op in ops
        ]
        return "".join(f"            {line}\n" for line in lines or ["wait(f, 0)"])

    return (
        "    if s0:\n        if s1:\n"
        + arm(True, True)
        + "        else:\n"
        + arm(True, False)
        + "    else:\n        if s1:\n"
        + arm(False, True)
        + "        else:\n"
        + arm(False, False)
    )


_PI_PULSE = "drive(f, square(40, 0.15707963))\n"
_A = "    a = 0.5 if s0 else 0\n"
_B = "    b = 0.75 if s0 else 0.125\n"
_LO = "    lo = 1 if s0 else 0\n"
_N = "    n = pick.submit([s0]).result()\n"
_V = "    v = pickf.submit([s0]).result()\n"


def _amplitude(expression, before=""):
    return f"{before}    drive(f, square(40, {expression}))\n"


def _test(expression, before=""):
    return f"{before}    if {expression}:\n        {_PI_PULSE}"


# Wrong before: the arm that kept the value held True or False in its place.
_KEPT_WRONG = {
    # A number a result chose, kept by `or` and by a chained comparison.
    "or": _amplitude("a or 0.25", _A),
    "or-of-the-else-value": _amplitude("x", "    a = 0 if s0 else 0.5\n    x = a or 0.25\n"),
    "or-then-compared": _test("(lo * 4 or 7) == 4", _LO),
    "chained-then-the-number": _test("(lo if 0 < lo <= 1 else 7) == 1", _LO),
    "chained-kept-in-a-name": _test("x == 1", _LO + "    x = lo if 0 < lo <= 1 else 7\n"),
    "chained-in-a-name-then-more": _amplitude(
        "x + y", _A + "    x = a if 0 < a < 1 else 0.25\n    y = 0.125 if s1 else 0\n"
    ),
    "chained-amplitude-at-the-tail": _amplitude("a if 0 < a < 1 else 0.25", _A),
    # One an arm of an earlier if left in the name, and one kept inside an if.
    "or-of-a-number-chosen-in-an-arm": (
        "    if s0:\n        a = 0.5 if s1 else 0.375\n    else:\n        a = 0\n"
        + _amplitude("a or 0.25")
    ),
    "or-of-a-choice-of-a-choice": _amplitude(
        "a or 0.25", "    a = (0.5 if s1 else 0.375) if s0 else 0\n"
    ),
    "or-inside-an-if": (
        _A + "    if s1:\n        x = a or 0.25\n    else:\n        x = 0.125\n" + _amplitude("x")
    ),
    # A number `or` a result, compared: Python has the number where it is true.
    "number-or-result-compared-with-true": _test("(a or s1) == True", _A),
    "number-or-result-or-not-result-compared": _test(
        "y == True", _A + "    x = a or s1\n    y = x or not s0\n"
    ),
    "integer-or-result-greater": _test("(l or not s1) > 1", "    l = 2 if s1 else 0\n"),
    "or-of-two-numbers-inside-an-arm": _amplitude(
        "0.125 * (3 if hi == 5 else (hi if lo or hi else lo))", _LO + "    hi = 2 if s1 else 0\n"
    ),
    "kept-duration": "    d = (40 if s0 else 0) or 80\n    drive(f, square(d, 0.1))\n",
    "kept-wait": "    w = (8 if s0 else 0) or 24\n    wait(f, w)\n    " + _PI_PULSE,
    # A plain number a chained comparison keeps, the same object as an arm's value.
    "plain-kept-is-the-else-value": _amplitude("0.75 if b < 0.5 < 1 else 0.5", _B),
    "plain-kept-is-the-then-value": _amplitude("0.5 if b < 0.5 < 1 else 0.25", _B),
    "plain-kept-by-not-equal": _amplitude("0.5 if lo != 1 != 0.25 else 1", _LO),
    "plain-kept-in-a-name": _amplitude("0.75 if b < m < 1 else m", _B + "    m = 0.5\n"),
    "plain-kept-then-compared": _test("(7 if lo != 1 != 5 else 1) == 1", _LO),
}

# Wrong before, and its export tests an answer: checked by simulation.
_KEPT_ANSWER_WRONG = {
    "answer-or-then-compared": _test("(n or 7) == 5", _N),
    "answer-or-in-a-name": _test("x == 5", _N + "    x = n or 7\n"),
    "answer-or-amplitude": _amplitude("v or 0.25", _V),
}

# An answer, where the old value happened to be right: by simulation too.
_KEPT_ANSWER_RIGHT = {
    "answer-or-compared-with-the-default": _test("(n or 7) == 7", _N),
    "answer-and-compared": _test("(n and 7) == 7", _N),
    "answer-or-greater": _test("x > 6", _N + "    x = n or 7\n"),
    "condition-on-an-answer-or-result": _test("x", _N + "    c = n == 5\n    x = c or s1\n"),
    "condition-on-an-answer-or-number": _amplitude(
        "x * 0.5", _N + "    c = n == 5\n    x = c or 0.25\n"
    ),
    # An answer that is a bool is its own truth, as a condition on answers is.
    "answer-bit-or-number": _amplitude(
        "x * 0.5", "    b = pickb.submit([s0]).result()\n    x = b or 0.25\n"
    ),
    "answer-bit-and-number": _amplitude(
        "x + 0.1", "    b = pickb.submit([s0]).result()\n    x = b and 0.25\n"
    ),
}

# Right before and still: the kept value is a result, `not` of one or a
# condition, or what the other arm leaves is one, so the value is a truth.
_KEPT_RIGHT = {
    "and": _amplitude("x + 0.1", _A + "    x = a and 0.25\n"),
    "and-then-compared": _test("(lo and 7) == 0", _LO),
    "result-or-false": _test("x", "    x = s0 or False\n"),
    "not-result-and-true": _test("x", "    c = not s0\n    x = c and True\n"),
    "condition-and-not-condition": _test("x", "    x = (s0 or s1) and not (s0 and s1)\n"),
    "condition-or-not-result": _test("y", "    x = s0 and s1\n    y = x or not s0\n"),
    "condition-or-number": _amplitude("x * 0.5", "    c = s0 and s1\n    x = c or 0.25\n"),
    "condition-and-number": _amplitude("x + 0.1", "    c = s0 or s1\n    x = c and 0.25\n"),
    # A number `and` or `or` a result or a condition: a truth.
    "number-or-result": _test("x", _A + "    x = a or s1\n"),
    "number-and-result": _test("x", _A + "    x = a and s1\n"),
    "integer-or-result": _test("lo or s1", _LO),
    "integer-and-result": _test("lo and s1", _LO),
    "integer-or-not-result": _test("lo or not s1", _LO),
    "integer-or-and-of-results": _test("lo or (s1 and s0)", _LO),
    "integer-or-condition": _test("lo or c", _LO + "    c = s0 and s1\n"),
    "integer-and-condition": _test("lo and c", _LO + "    c = s0 or s1\n"),
    "integer-or-its-own-result": _test("lo or s0", _LO),
    "one-or-result-compared-with-true": _test("x == True", _LO + "    x = lo or s1\n"),
    "not-of-number-or-result": _test("not (a or s1)", _A),
    "bool-of-number-or-result": _test("bool(a or s1)", _A),
    "number-or-result-chooses": _amplitude("0.3 if w else 0.1", _A + "    w = a or s1\n"),
    "number-or-result-is-not-false": _test("x != False", _A + "    x = a or s1\n"),
    "number-or-result-then-or": _test("y", _A + "    x = a or s1\n    y = x and not s0\n"),
    "inverted-kept-integer": _test("~(lo or 7) == -2", _LO),
    "shifted-kept-integer": _test("(lo or 7) << 2 == 4", _LO),
    "integer-or-not-result-in-a-chain": _test("3 != (l or not s1) < 3", "    l = 2 if s1 else 0\n"),
    "two-numbers-in-a-chain": _test(
        "(hi and hi) != (lo or lo + 1) == 7", _LO + "    hi = 2 if s1 else 0\n"
    ),
}


def _cases(table, first=None):
    return [
        pytest.param(body, marks=pytest.mark.level0, id=name)
        if name == first
        else pytest.param(body, id=name)
        for name, body in table.items()
    ]


@pytest.mark.parametrize(
    "body", _cases(_KEPT_WRONG, "or") + _cases(_KEPT_RIGHT, "number-or-result")
)
def test_a_value_kept_on_the_stack_across_its_if_is_python_s(body):
    low = _kept_kernel(body)
    for s0 in (True, False):
        for s1 in (True, False):
            assert _exported_ops(low, s0, s1) == [
                op for op in _python_ops(body, s0, s1) if op[0] == "drive"
            ], (s0, s1)
    assert _simulated(low) == _close_to(_simulated(_kept_kernel(_written_out(body))))


@pytest.mark.parametrize("body", _cases(_KEPT_ANSWER_WRONG) + _cases(_KEPT_ANSWER_RIGHT))
def test_an_answer_kept_on_the_stack_across_its_if_is_python_s(body):
    assert _simulated(_kept_kernel(body)) == _close_to(_simulated(_kept_kernel(_written_out(body))))


def test_a_kept_number_is_right_in_a_rolled_loop_too():
    body = (
        "    for _ in range(3):\n"
        "        m = readout(get_readout_line(q), square(100, 0.05))\n"
        "        a = 0.5 if m else 0\n"
        "        drive(f, square(40, a or 0.25))\n"
    )
    rolled, written_out = (_kept_kernel(body, unroll_threshold=n) for n in (0, 100))
    assert "scf.for" in rolled.mlir() and "scf.for" not in written_out.mlir()
    for low in (rolled, written_out):
        drives = [e for e in low.export_to_controller()["events"] if e["kind"] == "drive"]
        assert sorted(
            {(c["arm"], round(e["amplitude"]["re"], 6)) for e in drives for c in e["conditions"]}
        ) == [(False, 0.25), (True, 0.5)]


def test_an_if_on_a_number_that_two_results_chose_tests_both():
    body = _LO + "    hi = 2 if s1 else 0\n" + _test("lo + hi == 3")
    low = _kept_kernel(body)
    for s0 in (True, False):
        for s1 in (True, False):
            assert len(_exported_ops(low, s0, s1)) == (s0 and s1), (s0, s1)
    assert _simulated(low) == _close_to(_simulated(_kept_kernel(_written_out(body))))


def test_python_s_type_error_on_a_kept_number_is_a_compilation_error():
    """`a or s1` is 0.5 where a is, and Python has no `&` for it."""
    body = _A + "    x = a or s1\n    c = s0 and s1\n    if x & c:\n        " + _PI_PULSE
    with pytest.raises(CompilationError, match="cannot trace 0.5 & True.*takes ints and bools"):
        _kept_kernel(body)


@pytest.mark.parametrize(
    ("body", "message"),
    [
        (
            "    a = 0.5 if s0 else 0\n    x = ~(a or 0.25)\n",
            "cannot trace ~0.5, a value of a number",
        ),
        ("    lo = 1 if s0 else 0\n    x = (lo or 7) << -lo\n", "a shift count is not negative"),
        ("    lo = 1 if s0 else 0\n    x = 1 / (lo and 0)\n", "division by zero in a number that"),
        # Python's own wording, which differs from one version to the next.
        pytest.param(
            "    lo = 1 if s0 else 0\n    x = 8 % lo\n",
            None,
            id="8 % lo, modulo by zero",
        ),
        ("    lo = 1 if s0 else 0\n    x = 10.0 ** (lo * 400)\n", "in a number that measurement"),
        ("    lo = 1 if s0 else 0\n    x = 0 ** (lo - 1)\n", "in a number that measurement"),
    ],
)
def test_python_s_errors_on_a_chosen_number_are_compilation_errors(body, message):
    if message is None:
        with pytest.raises(ZeroDivisionError) as python_s:
            8 % 0  # noqa: B018
        message = re.escape(f"{python_s.value} in a number that")
    with pytest.raises(CompilationError, match=message) as info:
        _kept_kernel(body)
    assert "_Choice" not in str(info.value)
    assert 'File "<kept>", line 6, in k' in "\n".join(info.value.__notes__)


def test_waveforms_made_from_a_choice_are_chosen_too():
    @pulse.kernel
    def k(q):
        d = get_drive_line(q)
        r = get_readout_line(q)
        m = readout(r, square(100, 0.05))
        if m:
            n = 40
        else:
            n = 60
        wf = wf_add(square(n, 0.1), square(n, 0.2))
        drive(d, wf_scale(wf, 0.5))
        wait(d, 10)

    @pulse.kernel
    def reference(q):
        d = get_drive_line(q)
        r = get_readout_line(q)
        m = readout(r, square(100, 0.05))
        if m:
            drive(d, wf_scale(wf_add(square(40, 0.1), square(40, 0.2)), 0.5))
        else:
            drive(d, wf_scale(wf_add(square(60, 0.1), square(60, 0.2)), 0.5))
        wait(d, 10)

    assert _events(k) == _events(reference)
    assert [e[3] for e in _events(k) if e[0] == "drive"] == [40, 60]


def test_times_chosen_in_the_arms_are_cycles_of_the_program_clock():
    # On the 2 GHz program clock, 20 ns and 30 ns are 40 and 60 cycles.
    @pulse.kernel
    def in_ns(q):
        d = get_drive_line(q)
        r = get_readout_line(q)
        m = readout(r, square(100, 0.05))
        if m:
            t, s = 20 * pulse.ns, 5 * pulse.ns
        else:
            t, s = 30 * pulse.ns, 10 * pulse.ns
        wait(d, t)
        drive(d, wf_add(gaussian(t, 0.1, s), square(t, 0.2)))

    @pulse.kernel
    def in_cycles(q):
        d = get_drive_line(q)
        r = get_readout_line(q)
        m = readout(r, square(100, 0.05))
        if m:
            t, s = 40, 10.0
        else:
            t, s = 60, 20.0
        wait(d, t)
        drive(d, wf_add(gaussian(t, 0.1, s), square(t, 0.2)))

    def program(kernel):
        return _lower(kernel).mlir().replace(f"@{kernel.__name__}", "@kernel", 1)

    assert _events(in_ns) == _events(in_cycles)
    assert [e[3] for e in _events(in_ns) if e[0] == "wait"] == [40, 60]
    # The same program, sigmas included.
    assert program(in_ns) == program(in_cycles)


def test_a_choice_in_a_helper():
    def pulse_with(d, amp):
        drive(d, square(40, amp))

    @pulse.kernel
    def k(q):
        d = get_drive_line(q)
        r = get_readout_line(q)
        m = readout(r, square(100, 0.05))
        if m:
            amp = 0.3
        else:
            amp = 0.1
        pulse_with(d, amp)
        wait(d, 10)

    assert _events(k) == _events(in_arms)


# ── Rolled loops ─────────────────────────────────────────────────────


@pulse.kernel
def chosen_in_loop(q):
    d = get_drive_line(q)
    r = get_readout_line(q)
    for _ in range(4):
        m = readout(r, square(100, 0.05))
        if m:
            amp = 0.3
        else:
            amp = 0.1
        drive(d, square(40, amp))


@pulse.kernel
def in_arms_in_loop(q):
    d = get_drive_line(q)
    r = get_readout_line(q)
    for _ in range(4):
        m = readout(r, square(100, 0.05))
        if m:
            drive(d, square(40, 0.3))
        else:
            drive(d, square(40, 0.1))


def test_a_choice_made_in_a_rolled_body_stays_rolled():
    compiled = _lower(chosen_in_loop, unroll_threshold=0)
    assert compiled.mlir().count("scf.for") == 1
    reference = _lower(in_arms_in_loop, unroll_threshold=0)
    assert [(e.kind, e.start_cycles) for e in compiled.schedule] == [
        (e.kind, e.start_cycles) for e in reference.schedule
    ]


def test_a_choice_carried_by_a_loop_unrolls_it():
    @pulse.kernel
    def k(q):
        d = get_drive_line(q)
        r = get_readout_line(q)
        amp = 0.0
        for _ in range(3):
            m = readout(r, square(100, 0.05))
            if m:
                amp = 0.3
            drive(d, square(40, amp))

    compiled = _lower(k, unroll_threshold=0)
    assert "scf.for" not in compiled.mlir()
    # Each drive takes one of the values the earlier ifs may have chosen.
    drives = [op for op in python_ir(k, Q[0]).ops if op.kind == "pulse.drive"]
    assert len(drives) == 2 + 3 + 4


def test_a_choice_with_too_many_values_is_rejected():
    @pulse.kernel
    def k(q):
        d = get_drive_line(q)
        r = get_readout_line(q)
        amp = 0.0
        for i in range(70):
            if readout(r, square(10, 0.05)):
                amp = 0.001 * i
            drive(d, square(10, amp))

    with pytest.raises(CompilationError, match="would have more than 64 values"):
        _lower(k, unroll_threshold=1000)


def test_a_choice_made_in_a_rolled_body_is_rejected_after_it():
    @pulse.kernel
    def k(q):
        d = get_drive_line(q)
        r = get_readout_line(q)
        for _ in range(4):
            m = readout(r, square(100, 0.05))
            if m:
                amp = 0.3
            else:
                amp = 0.1
            drive(d, square(40, amp))
        drive(d, square(40, amp))

    with pytest.raises(CompilationError, match="outside the loop or branch"):
        _lower(k, unroll_threshold=0)
    # Unrolled, the last iteration's choice is defined after the loop.
    assert len(_lower(k, unroll_threshold=100).schedule) == 4 + 4 * 2 + 2


# ── Simulation ───────────────────────────────────────────────────────


def test_a_chosen_reset_simulates_like_the_op_in_the_arms():
    @pulse.kernel
    def chosen_flip(q0, q1):
        d0 = get_drive_line(q0)
        d1 = get_drive_line(q1)
        r0 = get_readout_line(q0)
        drive(d0, square(40, _HALF_PI))
        sync(d0, r0)
        bit = readout(r0, square(200, 0.05))
        amp = 0.0
        if bit:
            amp = _PI
        drive(d1, square(40, amp))

    expected = _run(conditional_flip, 2, shots_count=200, seed=3).density_matrix
    actual = _run(chosen_flip, 2, shots_count=200, seed=3).density_matrix
    np.testing.assert_allclose(actual, expected, atol=1e-12)

    @pulse.kernel
    def reset(q0):
        d0 = get_drive_line(q0)
        r0 = get_readout_line(q0)
        drive(d0, square(40, _HALF_PI))
        sync(d0, r0)
        if readout(r0, square(200, 0.05)):
            amp = _PI
        else:
            amp = 0.0
        drive(d0, square(40, amp))

    rho = _run(reset, shots_count=200, seed=2).density_matrix
    np.testing.assert_allclose(rho, [[1, 0], [0, 0]], atol=1e-6)


@pulse.classical(max_latency_ns=200)
def _doubled(x: float) -> float:
    return 2.0 * x


@pulse.classical(max_latency_ns=2000)
def _slow_doubled(x: float) -> float:
    return 2.0 * x


@pulse.kernel
def sent_to_a_call(q):
    d = get_drive_line(q)
    r = get_readout_line(q)
    drive(d, square(40, _PI))
    sync(d, r)
    m = readout(r, square(100, 0.05))
    x = _HALF_PI if m else 0.5 * _HALF_PI
    sync(d, r)
    a = _doubled.submit(x).result()
    drive(d, square(40, a))


@pulse.kernel
def call_in_arms(q):
    d = get_drive_line(q)
    r = get_readout_line(q)
    drive(d, square(40, _PI))
    sync(d, r)
    m = readout(r, square(100, 0.05))
    sync(d, r)
    if m:
        drive(d, square(40, _doubled.submit(_HALF_PI).result()))
    else:
        drive(d, square(40, _doubled.submit(0.5 * _HALF_PI).result()))


@pulse.kernel
def sent_with_a_timeout(q):
    d = get_drive_line(q)
    r = get_readout_line(q)
    m = readout(r, square(100, 0.05))
    x = 0.04 if m else 0.02
    sync(d, r)
    a = _slow_doubled.submit(x).result(timeout=100 * pulse.ns)[1]
    drive(d, square(40, a))


@pulse.kernel
def timeout_in_arms(q):
    d = get_drive_line(q)
    r = get_readout_line(q)
    m = readout(r, square(100, 0.05))
    sync(d, r)
    if m:
        drive(d, square(40, _slow_doubled.submit(0.04).result(timeout=100 * pulse.ns)[1]))
    else:
        drive(d, square(40, _slow_doubled.submit(0.02).result(timeout=100 * pulse.ns)[1]))


@pytest.mark.parametrize(
    ("kernel", "reference"),
    [(sent_to_a_call, call_in_arms), (sent_with_a_timeout, timeout_in_arms)],
)
def test_a_number_chosen_for_a_call_runs_like_the_call_in_the_arms(kernel, reference):
    def report(k):
        return [
            (c.submit_cycles, c.due_cycles, c.taken_cycles) for c in _lower(k).classical_report()
        ]

    assert report(kernel) == report(reference)
    assert None not in [taken for _, _, taken in report(kernel)]
    assert _events(kernel) == _events(reference)
    rho = _run(kernel, shots_count=200, seed=1).density_matrix
    np.testing.assert_allclose(
        rho, _run(reference, shots_count=200, seed=1).density_matrix, atol=1e-12
    )


def test_the_answer_to_a_chosen_number_drives():
    # The pi pulse's readout chose the amplitude the call doubles into a
    # second pi pulse, back to |0>.
    rho = _run(sent_to_a_call, shots_count=200, seed=1).density_matrix
    np.testing.assert_allclose(rho, [[1, 0], [0, 0]], atol=1e-6)


# ── Rejected ─────────────────────────────────────────────────────────


def test_a_name_assigned_in_one_arm_only_is_rejected_with_its_line():
    @pulse.kernel
    def k(q):
        d = get_drive_line(q)
        r = get_readout_line(q)
        m = readout(r, square(100, 0.05))
        if m:
            amp = 0.3
        drive(d, square(40, amp))

    line = _line_of(k, "if m:")
    with pytest.raises(
        CompilationError,
        match=rf"'amp' is assigned in only one arm of the measurement-conditioned if at "
        rf"line {line} and has no value before it",
    ):
        _lower(k)


def test_a_name_assigned_in_one_arm_of_an_elif_is_rejected():
    @pulse.kernel
    def k(q0, q1):
        d = get_drive_line(q0)
        r0 = get_readout_line(q0)
        r1 = get_readout_line(q1)
        a = readout(r0, square(100, 0.05))
        b = readout(r1, square(60, 0.05))
        if a:
            amp = 0.3
        elif b:
            amp = 0.2
        drive(d, square(40, amp))

    with pytest.raises(CompilationError, match="'amp' is assigned in only one arm"):
        _lower(k, 2)


@pytest.mark.parametrize(
    ("then", "other", "what"),
    [
        ("d", "r", "a drive line"),
        ("0.3", "square(40, 0.3)", "a waveform"),
        ("0.3", "'x'", "str 'x'"),
    ],
)
def test_values_an_if_cannot_choose_are_rejected(then, other, what):
    source = (
        "def k(q):\n"
        "    d = get_drive_line(q)\n"
        "    r = get_readout_line(q)\n"
        "    m = readout(r, square(100, 0.05))\n"
        "    if m:\n"
        f"        x = {then}\n"
        "    else:\n"
        f"        x = {other}\n"
        "    wait(d, 10)\n"
    )
    namespace: dict = {}
    exec(compile(source, "<choice>", "exec"), namespace)
    with pytest.raises(CompilationError, match="'x' would depend on a measurement result") as e:
        _lower(pulse.kernel(namespace["k"]))
    assert what in str(e.value) and "line 5" in str(e.value)


@pytest.mark.parametrize(
    ("use", "message"),
    [
        ("for _ in range(n): wait(d, 10)", "a range.. bound is the value the measurement"),
        ("[0, 1, 2][n]", "cannot be used for an index"),
    ],
)
def test_python_cannot_use_a_choice_while_tracing(use, message):
    source = (
        "def k(q):\n"
        "    d = get_drive_line(q)\n"
        "    r = get_readout_line(q)\n"
        "    m = readout(r, square(100, 0.05))\n"
        "    if m:\n"
        "        n = 2\n"
        "    else:\n"
        "        n = 1\n"
        f"    {use}\n"
    )
    namespace: dict = {}
    exec(compile(source, "<choice>", "exec"), namespace)
    with pytest.raises(CompilationError, match=message):
        _lower(pulse.kernel(namespace["k"]))


# ── Lowering: one run-time value, or the op in each arm ─────────────


_KINDS = ("amplitude", "phase", "frequency")
_UNFUSED = tuple(p for p in EVOLVE_PASSES if p != "fuse_pulses")


@pytest.fixture
def at_runtime(monkeypatch):
    """Lower with a target that takes the kinds given at run time."""

    def use(*kinds):
        monkeypatch.setattr(
            pulse.compiler, "_can_select_at_runtime", lambda target, kind: kind in kinds
        )

    return use


def _fresh(kernel, n=1, **options):
    kernel.cache_clear()
    dev = _target(n)
    lowered = pulse.compile(kernel, **options).lower(*_handles(dev, [Q[i] for i in range(n)]))
    kernel.cache_clear()
    return lowered


def _both(kernel, at_runtime, n=1, **kwargs):
    """``kernel`` lowered with each op in the arms, then with run-time values."""
    arms = _fresh(kernel, n, **kwargs)
    at_runtime(*_KINDS)
    return arms, _fresh(kernel, n, **kwargs)


@pulse.kernel
def chosen_phase(q0):
    d0 = get_drive_line(q0)
    r0 = get_readout_line(q0)
    drive(d0, square(40, _HALF_PI))
    sync(d0, r0)
    bit = readout(r0, square(200, 0.05))
    if bit:
        ph = math.pi
    else:
        ph = 0.0
    shift_phase(d0.tone, ph)
    drive(d0, square(40, _HALF_PI))


@pulse.kernel
def chosen_frequency(q0):
    d0 = get_drive_line(q0)
    r0 = get_readout_line(q0)
    drive(d0, square(40, _HALF_PI))
    sync(d0, r0)
    bit = readout(r0, square(200, 0.05))
    if bit:
        df = 2.0e6
    else:
        df = -1.0e6
    shift_frequency(d0.tone, df)
    drive(d0, square(400, _HALF_PI))


@pulse.kernel
def chosen_amplitudes(q0):
    d0 = get_drive_line(q0)
    r0 = get_readout_line(q0)
    drive(d0, square(40, _HALF_PI))
    sync(d0, r0)
    bit = readout(r0, square(200, 0.05))
    if bit:
        amp = _HALF_PI
    else:
        amp = 0.5 * _HALF_PI
    drive(d0, square(40, amp))
    wait(d0, 8)
    drive(d0, square(24, amp))
    drive(d0, square(16, amp))


@pulse.kernel
def chosen_on_two(q0, q1):
    d1 = get_drive_line(q1)
    r0 = get_readout_line(q0)
    r1 = get_readout_line(q1)
    drive(d1, square(40, _HALF_PI))
    sync(d1, r1)
    a = readout(r0, square(100, 0.05))
    b = readout(r1, square(60, 0.05))
    if a:
        amp = _PI
    elif b:
        amp = _HALF_PI
    else:
        amp = 0.0
    drive(d1, square(40, amp))


def test_without_a_target_that_takes_values_at_run_time_each_op_runs_in_the_arms():
    for target in (current_quantum_system(), _target()):
        assert not any(pulse.compiler._can_select_at_runtime(target, kind) for kind in _KINDS)
    lowered = _fresh(chosen_amplitudes)
    assert not lowered.runtime_selects
    assert "arith.select" not in lowered.mlir()
    assert lowered.mlir().count("scf.if") == 3


def test_a_value_taken_at_run_time_is_selected_once_and_read_by_every_use(at_runtime):
    arms, kept = _both(chosen_amplitudes, at_runtime, passes=_UNFUSED)
    assert kept.runtime_selects
    text = kept.mlir()
    assert text.count("arith.select") == 1
    assert "scf.if" not in text
    # One drive per use rather than one per use and arm.
    assert [e.kind for e in kept.schedule].count("drive") == 4
    assert [e.kind for e in arms.schedule].count("drive") == 7


@pytest.mark.parametrize("uses", [1, 5, 20])
def test_run_time_values_do_not_grow_with_the_uses(at_runtime, uses):
    namespace = {}
    body = "\n".join(f"    drive(d, square({40 + 8 * i}, amp))" for i in range(uses))
    exec(
        "def k(q):\n"
        "    d = get_drive_line(q)\n"
        "    r = get_readout_line(q)\n"
        "    if readout(r, square(100, 0.05)):\n"
        "        amp = 0.3\n"
        "    else:\n"
        "        amp = 0.1\n" + body + "\n",
        vars(pulse.ops),
        namespace,
    )
    kernel = pulse.kernel(namespace["k"])
    arms, kept = _both(kernel, at_runtime, passes=_UNFUSED)
    assert arms.mlir().count("scf.if") == uses
    assert kept.mlir().count("scf.if") == 0
    assert len(kept.export_to_controller()["events"]) == uses + 1
    assert len(arms.export_to_controller()["events"]) == 2 * uses + 1


@pytest.mark.parametrize("schedule", ["asap", "alap"])
@pytest.mark.parametrize(
    ("kernel", "n"),
    [(chosen_amplitudes, 1), (chosen_phase, 1), (chosen_frequency, 1), (chosen_on_two, 2)],
)
def test_run_time_values_schedule_and_simulate_like_the_op_in_the_arms(
    monkeypatch, at_runtime, kernel, n, schedule
):
    # Fusion can merge uses of one run-time value that the arms keep apart,
    # so timing is compared without it.
    for passes in (_UNFUSED, EVOLVE_PASSES):
        monkeypatch.undo()
        arms, kept = _both(kernel, at_runtime, n, passes=passes, schedule=schedule)
        assert kept.runtime_selects and not arms.runtime_selects
        if "fuse_pulses" not in passes:
            # Each use plays when it does in either arm.
            assert _timing(kept) == _timing(arms)
        expected = pulse.simulate(arms, shots_count=200, seed=4, levels=2).density_matrix
        actual = pulse.simulate(kept, shots_count=200, seed=4, levels=2).density_matrix
        np.testing.assert_allclose(actual, expected, atol=1e-12)


def _timing(lowered):
    return sorted({(e.kind, e.line, e.start_cycles, e.duration_cycles) for e in lowered.schedule})


def test_values_that_move_ops_in_time_always_run_in_the_arms(at_runtime):
    @pulse.kernel
    def chosen_duration(q):
        d = get_drive_line(q)
        r = get_readout_line(q)
        n = 40
        if readout(r, square(100, 0.05)):
            n = 80
        drive(d, square(n, 0.1))
        wait(d, n)

    arms, kept = _both(chosen_duration, at_runtime)
    assert not kept.runtime_selects
    assert kept.mlir() == arms.mlir()
    assert "arith.select" not in kept.mlir()


def test_each_kind_is_lowered_as_the_target_takes_it(at_runtime):
    @pulse.kernel
    def both_kinds(q0):
        d0 = get_drive_line(q0)
        r0 = get_readout_line(q0)
        if readout(r0, square(200, 0.05)):
            amp, ph = _PI, math.pi
        else:
            amp, ph = 0.0, 0.0
        shift_phase(d0.tone, ph)
        drive(d0, square(40, amp))

    at_runtime("amplitude")
    text = _fresh(both_kinds).mlir()
    # The amplitude is selected once; the phase shift runs in the arms.
    assert text.count("arith.select") == 1
    assert text.count("scf.if") == 1
    assert "pulse.shift_phase" in text.split("scf.if")[1]
