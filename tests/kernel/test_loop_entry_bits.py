# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A kept loop whose body rebinds a name of a bit that no readout made, and
that is held elsewhere too as the loop begins, is the program Python runs.

The bit is the truth of a condition on the answer of a classical call, kept
as a value: ``nx = not (n == 5)`` and ``x = not nx``. A second holder (a
second name, ``not`` of it, a list, a tuple, a dict) keeps the bit it had
before the loop, as the second holder of a measurement result does
(``tests/kernel/test_loop_entries.py``).

Each kernel is compiled with its loops kept (``unroll_threshold=0``), with
the default options and with its loops written out, and each program must
drive what the same source drives run as plain Python, for every
combination of answers.

Most kernels here compiled to a program that tested the round's bit where
Python tests the bit from before the loop, and fail without the fix. The
guards, which pass without it: "one holder", "an unused second holder",
"both names rebound to one value", "the list's slot is rebound", "rebound
to a number", "a loop of no rounds", "a number it chose", "a test settled
before the loop", "a loop in an arm, left by a test the arm settles",
"a test the round settles, then a value an if cannot choose", the tests
of a name that leaves the loop on the bit it entered on, and the tests of
what a kernel without such a bit runs.

The other holder may be one that holds no reference to the name's value:
the truth of a bool answer has the answer's id, and so has every other bit
or negation made from that answer.
"""

from __future__ import annotations

import itertools
import os
import subprocess
import sys
from pathlib import Path

import cudaq_pulse as pulse
import pytest
from cudaq_pulse import controller
from cudaq_pulse.kernel import _kernel, _loop_entries

from tests.kernel.test_settled_tests import _DEVICE, _five, _plays_answers


@pulse.classical(max_latency_ns=0)
def _flag() -> bool:
    return True


_HEAD = "def k(q):\n    d = get_drive_line(q)\n"
_ANSWER = "five.submit().result()"
# The bit, bound to x: the truth of a condition on a new answer.
_BIT = f"nx = not ({_ANSWER} == 5)\nx = not nx"
_FLAG = "nx = not flag.submit().result()\nx = not nx"
# The truth of a bool answer, bound to x, with the answer kept in f and no
# other reference to x's value left.
_OF_ANSWER = "f = flag.submit().result()\na = not f\nx = not a\na = 0"
_READOUT = "r = get_readout_line(q)\nm = readout(r, square(200, 0.05))\nsync(d, r)"


def _at(text: str, depth: int = 1) -> str:
    return "".join("    " * depth + line + "\n" for line in text.splitlines())


def _if(test: str, amplitude: float) -> str:
    return f"if {test}:\n    drive(d, square(40, {amplitude}))"


# The loop of three rounds that binds x to a new bit and then tests *test*.
def _rounds(test: str, bit: str = _BIT) -> str:
    return _at("for i in range(3):") + _at(bit + "\n" + _if(test, 0.12), 2)


# name -> (the kernel's body, its loops at unroll_threshold=0).
_CASES: dict[str, tuple[str, int]] = {
    "a second name": (_at(_BIT + "\ny = x") + _rounds("y"), 1),
    "a second name, tested before the rebinding": (
        _at(_BIT + "\ny = x") + _at("for i in range(3):") + _at(_if("y", 0.12) + "\n" + _BIT, 2),
        1,
    ),
    "a second name, both tested": (
        _at(_BIT + "\ny = x")
        + _at("for i in range(3):")
        + _at(_if("x", 0.13) + "\n" + _BIT + "\n" + _if("y", 0.12), 2)
        + _at(_if("x", 0.14)),
        1,
    ),
    "not of it": (_at(_BIT + "\ny = not x") + _rounds("not y"), 1),
    "and of it": (_at(_BIT + "\ny = x and x") + _rounds("y"), 1),
    "or of it": (_at(_BIT + "\ny = x or x") + _rounds("y"), 1),
    "a list": (_at(_BIT + "\ny = [x]") + _rounds("y[0]"), 1),
    "a list of two": (_at(_BIT + "\na = [x, x]") + _rounds("a[1]") + _at(_if("a[0]", 0.13)), 1),
    "a tuple": (_at(_BIT + "\ny = (x, 1)") + _rounds("y[0]"), 1),
    "a dict": (_at(_BIT + "\na = {'k': x}") + _rounds("a['k']"), 1),
    "three names": (_at(_BIT + "\ny = x\nw = x") + _rounds("y") + _at(_if("w", 0.13)), 1),
    "an answer that is a bit": (_at(_FLAG + "\ny = x") + _rounds("y", _FLAG), 1),
    "after a readout": (
        _at("r = get_readout_line(q)\nm = readout(r, square(200, 0.05))\nsync(d, r)")
        + _at(_BIT + "\ny = x")
        + _rounds("y"),
        1,
    ),
    "before a readout": (
        _at(_BIT + "\ny = x")
        + _at("r = get_readout_line(q)\nm = readout(r, square(200, 0.05))\nsync(d, r)")
        + _rounds("y"),
        1,
    ),
    "the second name rebound, the first tested": (
        _at(_BIT + "\ny = x")
        + _at("for i in range(3):")
        + _at(f"ny = not ({_ANSWER} == 5)\ny = not ny\n" + _if("x", 0.12), 2)
        + _at(_if("y", 0.13)),
        1,
    ),
    "both names rebound to one value": (
        _at(_BIT + "\ny = x")
        + _at("for i in range(3):")
        + _at(_if("y", 0.12) + "\n" + _BIT + "\ny = x", 2)
        + _at(_if("y", 0.13)),
        1,
    ),
    # Refused before ("one loop value carried to two different values").
    "both names rebound to two values": (
        _at(_BIT + "\ny = x")
        + _at("for i in range(3):")
        + _at(
            _if("y", 0.12)
            + "\n"
            + _if("x", 0.15)
            + "\n"
            + _BIT
            + f"\nny = not ({_ANSWER} == 5)\ny = not ny",
            2,
        )
        + _at(_if("y", 0.13) + "\n" + _if("x", 0.14)),
        1,
    ),
    "two bits exchanged, a third name on one": (
        _at(_BIT + f"\nny = not ({_ANSWER} == 5)\ny = not ny\nz = x")
        + _at("for i in range(3):")
        + _at("x, y = y, x\n" + _if("z", 0.12) + "\n" + _if("x", 0.15), 2)
        + _at(_if("y", 0.13)),
        1,
    ),
    "tested in a loop inside": (
        _at(_BIT + "\ny = x")
        + _at("for j in range(2):")
        + _at(_BIT + "\nfor i in range(2):", 2)
        + _at(_if("y", 0.12), 3),
        2,
    ),
    "rebound in a loop inside": (
        _at(_BIT + "\ny = x")
        + _at("for j in range(2):")
        + _at(_if("y", 0.16) + "\nfor i in range(2):", 2)
        + _at(_BIT + "\n" + _if("y", 0.12), 3),
        2,
    ),
    "held twice in the body of a loop around": (
        _at(_BIT)
        + _at("for j in range(2):")
        + _at("y = x\nfor i in range(2):", 2)
        + _at(_BIT + "\n" + _if("y", 0.12), 3),
        1,
    ),
    "made in the body of a loop around": (
        _at("for j in range(2):")
        + _at(_BIT + "\ny = x\nfor i in range(2):", 2)
        + _at(_BIT + "\n" + _if("y", 0.12), 3),
        2,
    ),
    "two loops, the second name bound again between": (
        _at(_BIT + "\ny = x")
        + _at("for i in range(2):")
        + _at(_BIT + "\n" + _if("y", 0.12), 2)
        + _at("y = x\nfor i in range(2):")
        + _at(_BIT + "\n" + _if("y", 0.13), 2),
        2,
    ),
    "inside an arm of an if on it": (
        _at(_BIT + "\ny = x\nif y:")
        + _at("for i in range(3):", 2)
        + _at(_BIT + "\n" + _if("y", 0.12), 3),
        1,
    ),
    "inside an arm of an if on another bit": (
        _at(_BIT + f"\ny = x\nnz = not ({_ANSWER} == 5)\nz = not nz\nif z:")
        + _at("for i in range(3):", 2)
        + _at(_BIT + "\n" + _if("y", 0.12), 3),
        1,
    ),
    # The other holder has the bit's id and no reference to x's value.
    "the answer itself": (_at(_OF_ANSWER) + _rounds("f", _FLAG), 1),
    "a second bit made from the answer": (
        _at(_OF_ANSWER + "\na = not f\ny = not a\na = 0") + _rounds("y", _FLAG),
        1,
    ),
    "the negation of the answer": (_at(_OF_ANSWER + "\nnf = not f") + _rounds("nf", _FLAG), 1),
    "the answer itself, after a readout": (
        _at(_READOUT + "\n" + _OF_ANSWER) + _rounds("f", _FLAG),
        1,
    ),
    # Each bit is kept, not only the first: the answer's bit is the second.
    "the answer itself, after another bit": (
        _at("nw = not flag.submit().result()\nw = not nw\n" + _OF_ANSWER)
        + _rounds("f", _FLAG)
        + _at(_if("w", 0.13)),
        1,
    ),
    "the answer itself, tested before the rebinding": (
        _at(_OF_ANSWER) + _at("for i in range(3):") + _at(_if("f", 0.12) + "\n" + _FLAG, 2),
        1,
    ),
    # Guards.
    # Compiled before, and written out: inside the arm of `if x:` the first
    # round's `if x:` is the jump Python takes, once the trace has found
    # that two names of the bit enter the loop.
    "a loop in an arm, left by a test the arm settles": (
        _at(_BIT + "\ny = x\nif x:")
        + _at("for i in range(3):", 2)
        + _at(
            "if y:\n    y = x\n    drive(d, square(40, 0.11))\n"
            "if x:\n    break\n"
            f"if y:\n    t = not ({_ANSWER} == 5)\n    x = not t\n"
            "x, y = y, x",
            3,
        ),
        0,
    ),
    "a test the round settles, then a value an if cannot choose": (
        _at(_BIT + "\ny = x\nif y:")
        + _at("for i in range(3):", 2)
        + _at(
            "if y:\n    break\n"
            "x = y\n"
            "if x:\n    drive(d, square(40, 0.11))\n"
            f"t = not (x if y else {_ANSWER} == 5)\n"
            "y = not t",
            3,
        )
        + _at(_if("y", 0.13)),
        0,
    ),
    "one holder": (_at(_BIT) + _at("for i in range(3):") + _at(_if("x", 0.12) + "\n" + _BIT, 2), 1),
    "an unused second holder": (
        _at(_BIT + "\ny = x") + _at("for i in range(3):") + _at(_if("x", 0.12) + "\n" + _BIT, 2),
        1,
    ),
    "the list's slot is rebound": (
        _at(_BIT + "\na = [x]\ny = x")
        + _at("for i in range(3):")
        + _at(_BIT + "\na[0] = x\n" + _if("y", 0.12), 2)
        + _at(_if("a[0]", 0.13)),
        0,
    ),
    "rebound to a number": (
        _at(_BIT + "\ny = x") + _at("for i in range(3):") + _at("x = 1\n" + _if("y", 0.12), 2),
        1,
    ),
    # A loop of no rounds is no loop, also where every loop is kept.
    "a loop of no rounds": (
        _at(_BIT + "\ny = x")
        + _at("for i in range(0):")
        + _at(_BIT + "\n" + _if("y", 0.12), 2)
        + _at(_if("y", 0.13)),
        0,
    ),
    # Written out, as before: the test of the number is one of the bit, and
    # the names entering the loop are checked from it on.
    "a number it chose": (_at(_BIT + "\ny = 1 if x else 0") + _rounds("y == 1"), 0),
    "a test settled before the loop": (
        _at(_BIT + "\ny = x\nif x:\n    if x:\n        drive(d, square(40, 0.11))") + _rounds("y"),
        0,
    ),
}
_HELPERS = {
    "a helper tests it": (
        "def test(d, y, a):\n    if y:\n        drive(d, square(40, a))\n",
        _at(_BIT + "\ny = x")
        + _at("for i in range(3):")
        + _at(_BIT + "\ntest(d, y, 0.12)\ntest(d, x, 0.13)", 2),
        1,
    ),
    "a helper makes it": (
        f"def bit():\n    nx = not ({_ANSWER} == 5)\n    return not nx\n",
        _at("x = bit()\ny = x")
        + _at("for i in range(3):")
        + _at("x = bit()\n" + _if("y", 0.12), 2),
        1,
    ),
    "a helper makes the round's bit, the answer is the other holder": (
        "def bit():\n    n = not flag.submit().result()\n    return not n\n",
        _at(_OF_ANSWER) + _at("for i in range(3):") + _at("x = bit()\n" + _if("f", 0.12), 2),
        1,
    ),
    "a helper's loop, given it twice": (
        "def rounds(d, x, y):\n" + _rounds("y"),
        _at(_BIT + "\nrounds(d, x, x)"),
        1,
    ),
}
_SOURCES = {name: (_HEAD + body, loops) for name, (body, loops) in _CASES.items()}
_SOURCES.update(
    (name, (helper + _HEAD + body, loops)) for name, (helper, body, loops) in _HELPERS.items()
)


def _compiled(source: str, **options: object) -> pulse.ScheduledKernel:
    scope: dict[str, object] = {"five": _five, "flag": _flag}
    exec(compile(source, "<loop entry bits>", "exec"), scope)  # noqa: S102
    kernel = pulse.kernel(scope["k"])
    return pulse.compile(kernel, quantum_system=_DEVICE, **options).lower(_DEVICE.qudits[0])


class _Calls:
    """`five` and `flag` for a kernel run as plain Python: each call's
    answer in turn, and how many were taken."""

    def __init__(self, answers: list[int]) -> None:
        self.left = iter(answers)
        self.taken = 0

    def submit(self) -> _Calls:
        return self

    def result(self) -> int:
        self.taken += 1
        return next(self.left)


def _python(source: str, answers: list[int]) -> tuple[list[float], int]:
    """What *source* drives run as plain Python where its classical calls
    answer *answers*, and how many answers it took."""
    driven: list[float] = []
    calls = _Calls(answers)
    plain: dict[str, object] = {
        "drive": lambda line, amplitude: driven.append(amplitude),
        "square": lambda duration, amplitude: round(amplitude, 6),
        "get_drive_line": lambda q: None,
        "get_readout_line": lambda q: None,
        "readout": lambda line, waveform: False,
        "sync": lambda *lines: None,
        "five": calls,
        "flag": calls,
    }
    exec(compile(source, "<plain>", "exec"), plain)  # noqa: S102
    plain["k"](None)  # type: ignore[operator]
    return sorted(driven), calls.taken


def _combinations(source: str) -> list[list[int]]:
    """Every combination of answers that hold and do not hold the kernel's
    conditions, as long as the most answers Python takes."""
    values = (1, 0) if "flag." in source else (5, 6)
    most = max(_python(source, [value] * 40)[1] for value in values)
    return [list(combination) for combination in itertools.product(values, repeat=most)]


@pytest.mark.parametrize("name", list(_SOURCES))
def test_a_kept_loop_drives_what_python_drives_for_every_combination_of_answers(name):
    source, loops = _SOURCES[name]
    combinations = _combinations(source)
    assert len(combinations) > 1
    for options in ({"unroll_threshold": 0}, {}, {"unroll_threshold": 10**6}):
        low = _compiled(source, **options)
        kept = low.mlir().count("scf.for ")
        if options == {"unroll_threshold": 0}:
            assert kept == loops
        elif options:
            assert kept == 0
        for answers in combinations:
            padded = answers + answers[:1] * 8
            assert _plays_answers(low, padded) == _python(source, padded)[0], (options, answers)


def test_a_second_name_nothing_reads_changes_no_program():
    one, _ = _SOURCES["one holder"]
    two, _ = _SOURCES["an unused second holder"]
    assert _compiled(two, passes=()).mlir() == _compiled(one, passes=()).mlir()
    assert _compiled(two).mlir() == _compiled(one).mlir()


@pytest.mark.parametrize("name", ["a second name", "both names rebound to two values", "a list"])
def test_nothing_stands_for_a_bit_in_the_program(name):
    # Without the passes, one of which removes an op nothing uses.
    text = _compiled(_SOURCES[name][0], passes=(), unroll_threshold=0).mlir()
    assert "ub.poison" not in text and "unrealized_conversion_cast" not in text


# A body that binds a name to the bit it holds already, or exchanges two
# names of one bit: (the kernel, the statement that does it, what the same
# kernel has in its place).
_SAME_BIT = {
    "bound again to the bit": (
        _at(_BIT + "\ny = x")
        + _at("for i in range(3):")
        + _at(_if(f"{_ANSWER} == 5", 0.11) + "\n" + _if("y", 0.12) + "\ny = x", 2),
        "        y = x\n",
        "",
    ),
    "two names of it exchanged": (
        _at(_BIT + "\nw = x")
        + _at("for i in range(3):")
        + _at(_if("w", 0.11) + "\nw, x = x, w", 2)
        + _at(_if("x", 0.12)),
        "        w, x = x, w\n",
        "",
    ),
    "two names of it exchanged, and nothing else": (
        _at(_BIT + "\nw = x")
        + _at("for i in range(3):")
        + _at("w, x = x, w", 2)
        + _at(_if("w", 0.12)),
        "        w, x = x, w\n",
        "        pass\n",
    ),
    "bound to the bit in an arm": (
        _at(_BIT + "\ny = x")
        + _at("for i in range(3):")
        + _at("if y:\n    x = y\n" + _if("y", 0.12), 2)
        + _at(_if("x", 0.13)),
        "        if y:\n            x = y\n",
        "        if y:\n            pass\n",
    ),
    "bound to the bit made again from its answer": (
        _at(_OF_ANSWER)
        + _at("for i in range(3):")
        + _at(_if("x", 0.12) + "\na = not f\nx = not a", 2),
        "        a = not f\n        x = not a\n",
        "",
    ),
}


@pytest.mark.parametrize("name", list(_SAME_BIT))
def test_a_name_that_leaves_the_loop_on_the_bit_it_entered_on_is_not_carried(name):
    body, again, instead = _SAME_BIT[name]
    source = _HEAD + body
    assert again in source
    # The same kernel without the statement, which changes nothing.
    without = source.replace(again, instead)
    for options in ({"unroll_threshold": 0}, {}):
        low = _compiled(source, **options)
        assert low.mlir() == _compiled(without, **options).mlir()
        # A loop that carried the bit could not be exported.
        flat = low.export_to_controller(version=1)
        assert controller.unroll(low.export_to_controller(version=2)) == flat
        for answers in _combinations(source):
            padded = answers + answers[:1] * 8
            assert _plays_answers(low, padded) == _python(source, padded)[0], (options, answers)
    without_passes = _compiled(source, passes=(), unroll_threshold=0).mlir()
    assert without_passes == _compiled(without, passes=(), unroll_threshold=0).mlir()
    assert "unrealized_conversion_cast" not in without_passes


# A value made in one round of a loop that stays a loop, read after the
# loop, is refused (the program the tracer builds reads a value where it is
# not defined). The schedule writes out a loop that holds a classical call
# before the program is verified, and what it had written out it erased
# with the value still read: the process ended there.
_READ_AFTER = {
    "a bit of the round's answer, in two loops": (
        "def mk():\n    c = not (five.submit().result() == 5)\n    return not c\n"
        + _HEAD
        + _at("x1 = mk()\nx3 = mk()\ny5 = x3 and x3\nx6 = mk()")
        + _at("for i in range(3):")
        + _at(
            f"x3 = not not ({_ANSWER} == 5)\n"
            f"t10 = not (not ({_ANSWER} == 6))\n"
            "x6 = not t10\n" + _if("y5", 0.12) + "\nx1 = mk()\n" + _if("x6", 0.13),
            2,
        )
        + _at("for i in range(3):")
        + _at("tick()\nfor j0 in range(2):", 2)
        + _at(_if("x1", 0.14) + "\n" + _if("x6", 0.15), 3)
        + _at(f"t12 = not ({_ANSWER} < 6)\nx3 = not t12", 2)
    ),
    "the negation of a result of the round": (
        _HEAD
        + _at("r = get_readout_line(q)")
        + _at(f"x1 = {_ANSWER} == 5\ny2 = [x1]")
        + _at("x3 = readout(r, square(200, 0.05))\nsync(d, r)")
        + _at("x4 = not readout(r, square(200, 0.05))\nsync(d, r)\ny5 = x4")
        + _at("for i in range(4):")
        + _at(_if("x1", 0.11) + "\n" + _if("y5", 0.12) + "\nx3 = x1\nfor j0 in range(2):", 2)
        + _at(
            "x3 = readout(r, square(200, 0.05))\nsync(d, r)\n"
            "y5 = readout(r, square(200, 0.05))\nsync(d, r)\n"
            "y5 = x4\n"
            "x3 = not readout(r, square(200, 0.05))\nsync(d, r)\n" + _if("x3", 0.13),
            3,
        )
        + _at("y6 = [x4]")
        + _at(_if("x1", 0.14) + "\n" + _if("x3", 0.15) + "\n" + _if("y6[0]", 0.16))
    ),
}


# The suite has the program verified before it is scheduled
# (CUDAQ_PULSE_VERIFY, tests/conftest.py); a process that does not is run.
_READ_AFTER_SCRIPT = """
import cudaq_pulse as pulse
from cudaq_pulse.quantum_systems import PhysicalQudit

device = pulse.quantum_system(
    name="three",
    qudits={i: PhysicalQudit(i, 5e9 + 1e8 * i, 0.0, 0.0, anharmonicity_hz=-2e8) for i in range(3)},
)

@pulse.classical(max_latency_ns=0)
def five() -> int:
    return 5

def tick():
    return 0

SOURCE
try:
    compiled = pulse.compile(pulse.kernel(k), quantum_system=device, unroll_threshold=0)
    compiled.lower(device.qudits[0])
except pulse.CompilationError as refused:
    print(refused)
"""


@pytest.mark.parametrize("name", list(_READ_AFTER))
def test_a_value_of_one_round_read_after_its_loop_is_refused_by_the_schedule_too(name, tmp_path):
    script = tmp_path / "read_after.py"
    script.write_text(_READ_AFTER_SCRIPT.replace("SOURCE", _READ_AFTER[name]))
    env = dict(os.environ, PYTHONPATH=str(Path(pulse.__file__).parent.parent))
    env["CUDAQ_PULSE_VERIFY"] = "0"
    result = subprocess.run(
        [sys.executable, str(script)], env=env, capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stderr[-2000:]
    assert "after a for loop that is compiled as one loop" in result.stdout


def test_the_readouts_after_a_bit_in_a_kernel_that_had_read_nothing_out_have_plain_ordinals(
    monkeypatch,
):
    # The count of readouts that is true at 0, which has the loops looked
    # at, is not kept as the ordinal of the first readout.
    source = (
        _HEAD
        + _at(_BIT + "\nr = get_readout_line(q)")
        + _at("m0 = readout(r, square(200, 0.05))\nsync(d, r)")
        + _at("m1 = readout(r, square(200, 0.05))\nreturn m0, m1")
    )
    spec = _kernel._return_spec
    seen = []

    def spying(value, readouts, name):
        seen.append(dict(readouts))
        return spec(value, readouts, name)

    monkeypatch.setattr(_kernel, "_return_spec", spying)
    _compiled(source)
    monkeypatch.undo()
    assert seen
    for ordinals in seen:
        assert sorted(ordinals.values()) == [0, 1]
        assert {type(ordinal) for ordinal in ordinals.values()} == {int}
        assert not min(ordinals.values())


# How often a compile hands a loop to kernel/_loop_entries.py.
def _looked_at(source: str, monkeypatch) -> int:
    roll = _loop_entries.roll
    seen = []

    def counting(emitter, loop, prog, for_idx, exit_idx):
        seen.append(for_idx)
        return roll(emitter, loop, prog, for_idx, exit_idx)

    monkeypatch.setattr(_loop_entries, "roll", counting)
    _compiled(source, unroll_threshold=0)
    monkeypatch.undo()
    return len(seen)


_LOOP = _at("for i in range(3):") + _at("drive(d, square(40, 0.12))", 2)


@pytest.mark.parametrize(
    ("body", "count"),
    [
        # No bit is a value: a loop is traced as it always was.
        (_LOOP, 0),
        (_at(f"n = {_ANSWER}") + _at(_if("n == 5", 0.11)) + _LOOP, 0),
        (_at(f"n = {_ANSWER}\nc = n == 5") + _at(_if("c", 0.11)) + _LOOP, 0),
        (_at(f"n = {_ANSWER}\nnx = not (n == 5)") + _at(_if("nx", 0.11)) + _LOOP, 0),
        (
            _at(f"n = {_ANSWER}")
            + _at("for i in range(3):")
            + _at(f"n = {_ANSWER}\n" + _if("not (n == 5)", 0.12), 2),
            0,
        ),
        # From the bit on, each loop is looked at once before its body is
        # traced; the loop before it was not.
        (_LOOP + _at(_BIT) + _LOOP + _LOOP, 2),
        (_CASES["a second name"][0], 1),
        (_CASES["one holder"][0], 1),
    ],
)
def test_loops_are_looked_at_from_the_first_bit_that_is_a_value(body, count, monkeypatch):
    assert _looked_at(_HEAD + body, monkeypatch) == count
