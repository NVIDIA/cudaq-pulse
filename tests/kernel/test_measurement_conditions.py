# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Conditions on measurement results kept in a value: `x = s0 and not s1`,
then `if x:`, compile to the ifs the condition written in the if gives."""

from __future__ import annotations

import itertools
import math
import re

import cudaq_pulse as pulse
import numpy as np
import pytest
from cudaq_pulse.classical import emulation
from cudaq_pulse.kernel.ir_builder import CompilationError
from cudaq_pulse.quantum_systems import PhysicalQudit

PI_AMP = math.pi / 20  # square(40, PI_AMP) is a pi pulse

_DEVICE = pulse.quantum_system(
    name="three",
    qudits={i: PhysicalQudit(i, 5e9 + 1e8 * i, 0.0, 0.0, anharmonicity_hz=-2e8) for i in range(3)},
)


@pulse.classical(max_latency_ns=0)
def get_n() -> int:
    return 5


def _kernel(body: str) -> pulse.Kernel:
    """Readouts s0 and s1 of qudits a and b, *body* (which may drive the
    flag f), then a readout of the flag."""
    source = (
        "def k(a, b, c):\n"
        "    f, rf = get_drive_line(c), get_readout_line(c)\n"
        "    s0 = readout(get_readout_line(a), square(100, 0.05))\n"
        "    s1 = readout(get_readout_line(b), square(100, 0.05))\n"
        f"{body}"
        "    sync(f, rf)\n"
        "    readout(rf, square(100, 0.05))\n"
    )
    scope = {"PI_AMP": PI_AMP, "get_n": get_n, "math": math}
    exec(compile(source, "<conditions>", "exec"), scope)  # noqa: S102 - one kernel per case
    return pulse.kernel(scope["k"])


def _lower(body: str) -> pulse.ScheduledKernel:
    return pulse.compile(_kernel(body), quantum_system=_DEVICE).lower(*_DEVICE.qudits[:3])


_FLAG = "        drive(f, square(40, PI_AMP))\n"

# A condition kept in x, the same condition in the if, and what Python
# makes of it on the two outcomes.
_FORMS = [
    ("s0 and not s1", lambda a, b: a and not b),
    ("s0 or s1", lambda a, b: a or b),
    ("not s0 or s1", lambda a, b: not a or b),
    ("not (s0 and s1)", lambda a, b: not (a and b)),
    ("s1 if s0 else not s1", lambda a, b: b if a else not b),
    ("s1 and s0", lambda a, b: b and a),
]


def _mlir(low: pulse.ScheduledKernel) -> str:
    text = low.mlir()
    return re.sub(r"loc\([^)]*\)", "", text[text.index("func.func") :])


@pytest.mark.parametrize(("condition", "_"), _FORMS)
def test_a_kept_condition_compiles_as_the_condition_in_the_if(condition, _):
    kept = _lower(f"    x = {condition}\n    if x:\n{_FLAG}")
    inline = _lower(f"    if {condition}:\n{_FLAG}")
    assert _mlir(kept) == _mlir(inline)
    assert kept.export_to_controller() == inline.export_to_controller()
    runs = [
        emulation.emulate(low, shots_count=8, seed=4, service_time="none") for low in (kept, inline)
    ]
    assert runs[0].outcomes == runs[1].outcomes and runs[0].ends_ns == runs[1].ends_ns


@pytest.mark.parametrize("combine", [any, all])
def test_a_condition_can_combine_many_measurements(combine):
    @pulse.kernel
    def k(a, b):
        bits = [readout(get_readout_line(a), square(40, 0.05)) for _ in range(100)]
        if combine(bits):
            readout(get_readout_line(b), square(40, 0.05))

    low = k.lower(*_DEVICE.qudits[:2])
    for changed in (None, 0, 63, 99):
        bits = [int(combine is all)] * 100
        if changed is not None:
            bits[changed] = 1 - bits[changed]
        outcomes = iter([*bits, 0])
        run = emulation.emulate(low, shots_count=1, outcomes=lambda *_, it=outcomes: next(it))
        assert len(run.outcomes[0]) == len(bits) + combine(bits)


@pytest.mark.parametrize("combine", [any, all])
def test_a_condition_can_combine_many_measurements_and_a_kept_condition(combine):
    # The last item is a condition of three values: 62 results and it
    # would make 65 values, so the results are kept as one bit first.
    @pulse.kernel
    def k(a, b):
        bits = [readout(get_readout_line(a), square(40, 0.05)) for _ in range(64)]
        if combine([*bits[:62], bits[62] and bits[63]]):
            readout(get_readout_line(b), square(40, 0.05))

    low = k.lower(*_DEVICE.qudits[:2])
    for changed in (None, 0, 61, 62, 63):
        bits = [int(combine is all)] * 64
        if changed is not None:
            bits[changed] = 1 - bits[changed]
        items = [*bits[:62], bits[62] and bits[63]]
        outcomes = iter([*bits, 0])
        run = emulation.emulate(low, shots_count=1, outcomes=lambda *_, it=outcomes: next(it))
        assert len(run.outcomes[0]) == len(bits) + combine(items)


# Numbers the results choose: a bit worth 1 and a bit worth 2.
_REGISTER = "    lo = 1 if s0 else 0\n    hi = 2 if s1 else 0\n"

# A test of such numbers and the condition on the results it is; the ifs it
# compiles to test only the results its truth depends on.
_NUMERIC = [
    pytest.param("lo + hi == 2", "not s0 and s1", marks=pytest.mark.level0),
    ("lo + hi", "s0 or s1"),
    ("lo + hi != 3", "not (s0 and s1)"),
    ("lo * hi", "s0 and s1"),
    ("lo - hi < 0", "s1"),
    ("lo + hi >= 2", "s1"),
    ("(lo + hi) % 2 == 0", "not s0"),
    ("lo + hi < 4", "True"),
    ("lo + hi < 0", "False"),
    # Bitwise operations, shifts and membership.
    pytest.param("(lo + hi) & 2", "s1", marks=pytest.mark.level0),
    ("lo | hi", "s0 or s1"),
    ("(lo == 1) & (hi == 2)", "s0 and s1"),
    ("~(lo + hi) == -3", "not s0 and s1"),
    ("(lo + hi) >> 1", "s1"),
    ("1 << (lo + hi) == 4", "not s0 and s1"),
    pytest.param("lo + hi in (2, 5)", "not s0 and s1", marks=pytest.mark.level0),
    ("lo + hi not in range(3)", "s0 and s1"),
    ("lo + hi in {0, 1, 2, 3}", "True"),
    ("lo + hi in ()", "False"),
]


# The bound on an integer is on the length of the result itself: one of
# exactly 2 ** 22 bits is computed, whatever the lengths of the operands.
_NUMERIC += [
    ("2 ** (hi * 2097152 - 1) > 1", "s1"),
    ("1 << (hi * 2097151 + 1) > 2", "s1"),
    # Between what the operands' lengths allow and what they refuse.
    ("3 ** (hi * 1300000) > 1", "s1"),
    ("7 ** (hi * 2000) > 1", "s1"),
    ("(7 if s0 else 3) ** (hi * 1984 + 1) > 7", "s1"),
    ("2 ** (hi * 2000) > 1", "s1"),
    # The truths of two comparisons, chosen by a result, stay bools among
    # numbers.
    ("((lo == 1) if s1 else (hi == 0)) + 1 == 2", "not s1 or s0"),
]


@pytest.mark.parametrize(("test", "condition"), _NUMERIC)
def test_a_test_of_numbers_results_chose_compiles_as_the_condition_on_the_results(test, condition):
    numeric = _lower(f"{_REGISTER}    if {test}:\n{_FLAG}")
    direct = _lower(f"    if {condition}:\n{_FLAG}")
    # Where no result decides it (True, False), neither program has an if:
    # the readouts are numbered, and nothing else differs.
    if condition not in ("True", "False"):
        assert _mlir(numeric) == _mlir(direct)
    for version in (1, 2):
        assert numeric.export_to_controller(version=version) == direct.export_to_controller(
            version=version
        )


_KEPT = [
    *[(f"    x = {c}\n    if x:\n{_FLAG}", fn) for c, fn in _FORMS],
    # Tests of numbers the results chose.
    (_REGISTER + "    if lo + hi == 2:\n" + _FLAG, lambda a, b: not a and b),
    (_REGISTER + "    if lo + hi:\n" + _FLAG, lambda a, b: a or b),
    (_REGISTER + "    if not 0 < lo + hi < 3:\n" + _FLAG, lambda a, b: a == b),
    (_REGISTER + "    if abs(lo - hi) == 1 or lo * hi == 2:\n" + _FLAG, lambda a, b: a),
    (_REGISTER + "    x = lo + hi == 1\n    if not x:\n" + _FLAG, lambda a, b: not a or b),
    (
        "    x = (0.5 if s0 else 0.25) + (0.5 if s1 else 0.125)\n    if x > 0.7:\n" + _FLAG,
        lambda a, b: b,
    ),
    (
        "    if s0:\n        x = -1\n    else:\n        x = 1\n"
        "    if x * (-2 if s1 else 2) < 0:\n" + _FLAG,
        lambda a, b: a != b,
    ),
    # The number picks one of three arms; the flag goes up in the second.
    (
        _REGISTER + "    n = lo + hi\n    if n == 0:\n        wait(f, 8)\n"
        "    elif n == 2:\n" + _FLAG + "    else:\n        wait(f, 16)\n",
        lambda a, b: not a and b,
    ),
    # Tested twice: the flag goes up and back down where the test holds.
    (
        _REGISTER + "    n = lo + hi\n    if n == 1:\n" + _FLAG + "    if n == 1:\n" + _FLAG,
        lambda a, b: False,
    ),
    # With a number an answer's condition chose (n = 5).
    (
        "    n = get_n.submit().result()\n    x = 1 if n > 3 else 0\n"
        "    if x + (2 if s1 else 0) == 3:\n" + _FLAG,
        lambda a, b: b,
    ),
    (
        "    n = get_n.submit().result()\n    x = 1 if n > 3 else 0\n"
        "    if (2 if s1 else 0) + x == 3:\n        wait(f, 8)\n    else:\n" + _FLAG,
        lambda a, b: not b,
    ),
    (
        "    n = get_n.submit().result()\n    x = 1 if n > 9 else 0\n"
        "    if x + (2 if s1 else 0) + (4 if s0 else 0) != 6:\n" + _FLAG,
        lambda a, b: not (a and b),
    ),
    ("    x = s0 and s1\n    if not x:\n" + _FLAG, lambda a, b: not (a and b)),
    ("    x = any([s0, s1])\n    if x:\n" + _FLAG, lambda a, b: a or b),
    ("    x = all([not s0, s1])\n    if x:\n" + _FLAG, lambda a, b: not a and b),
    ("    x = (not s0) ^ (not s1)\n    if x:\n" + _FLAG, lambda a, b: a != b),
    ("    x = (not s0) & (not s1)\n    if x:\n" + _FLAG, lambda a, b: not a and not b),
    (
        "    x = s0 and s1\n    y = x == (not s1)\n    if y:\n" + _FLAG,
        lambda a, b: (a and b) == (not b),
    ),
    (
        "    if s0:\n        x = s1\n    else:\n        x = not s1\n    if x:\n" + _FLAG,
        lambda a, b: b if a else not b,
    ),
    # Used twice: the flag goes up and back down where the condition holds.
    ("    x = s0 or s1\n    if x:\n" + _FLAG + "    if x:\n" + _FLAG, lambda a, b: False),
    # With a condition on an answer (n = 5).
    (
        "    n = get_n.submit().result()\n    x = s0 and (n > 3)\n    if x:\n" + _FLAG,
        lambda a, b: a,
    ),
    (
        "    n = get_n.submit().result()\n    x = (n < 3) or not s1\n    if x:\n" + _FLAG,
        lambda a, b: not b,
    ),
]


# Tests of the register that Python evaluates on ints and bools: bitwise
# operations, shifts and membership, alone and with arithmetic.
_PYTHON_S = [
    "(lo + hi) & 1",
    "(lo + hi) & 1 == 1",
    "lo ^ hi == 3",
    "(lo + hi) ^ 3",
    "~lo & hi",
    "3 & (lo + hi) == 3",
    "2 | lo == 3",
    "1 ^ lo",
    "(lo + hi) & True",
    "(lo == 1) | (hi == 2)",
    "(lo == 1) ^ (hi == 2)",
    "not (lo & 1)",
    "-(lo + hi) & 3 == 1",
    "hi >> 1",
    "lo << 1 == hi",
    "(lo + hi) << lo == 6",
    "8 >> (lo + hi) == 1",
    "(lo + hi) >> hi",
    "((lo + hi) >> 1) & 1",
    "(lo == 1) << 1 == 2",
    "lo + hi in (1, 2)",
    "lo + hi not in (0, 3)",
    "lo + hi in [1, 2]",
    "lo + hi in {1, 2}",
    "lo + hi in frozenset((0, 3))",
    "lo + hi in range(0, 4, 2)",
    "lo + hi in (2.0,)",
    "lo in (True,)",
    "lo + hi in {1: 'a', 2: 'b'}",
    "1 in (lo, hi)",
    "lo in (hi, 1)",
    "hi / 2 + lo in (0.5, 2.0)",
    "(lo + hi in (1, 2)) == (hi == 2)",
    "lo + hi in (1, 2) and lo + hi in (2, 3)",
    # `and`, `or` and a chained comparison keep the number on the stack.
    "((lo + hi) or 7) == 3",
    "((lo + hi) and 5) == 5",
    "((lo + hi) if 0 < lo + hi <= 3 else 7) == 3",
    "(lo + hi or hi) >= 2",
    # Text, identity and methods of the values.
    "str(lo + hi) == '2'",
    "repr(lo + hi) in ('1', '3')",
    "(lo + hi == 3) is True",
    "(lo + hi).bit_length() == 2",
    "isinstance(hi / 2 + lo, float) and hi > 0",
    "divmod(lo + hi, 2)[1] == 1",
    "int.__add__(lo + hi, 1) == 3",
    "pow(2, lo + hi) == 8",
]


def _python_s(test):
    def expected(a, b):
        values = {"lo": 1 if a else 0, "hi": 2 if b else 0}
        return eval(test, values)  # noqa: S307 - the tests listed above

    return expected


_KEPT += [(f"{_REGISTER}    if {test}:\n{_FLAG}", _python_s(test)) for test in _PYTHON_S]
_KEPT += [
    # With a condition kept in a value.
    (_REGISTER + "    x = s0 and s1\n    if (lo + hi) & x:\n" + _FLAG, lambda a, b: a and b),
    (_REGISTER + "    x = s0 and s1\n    if x << hi == 4:\n" + _FLAG, lambda a, b: a and b),
    ("    x = s0 and s1\n    if x in (True,):\n" + _FLAG, lambda a, b: a and b),
    # `not` of a result compared with a condition.
    ("    x = (not s0) == (not s1)\n    if x:\n" + _FLAG, lambda a, b: a == b),
    ("    x = (not s1) != (s0 or s1)\n    if x:\n" + _FLAG, lambda a, b: (not b) != (a or b)),
    # Kept in a name, and as the alternatives of a match.
    (_REGISTER + "    x = lo + hi in (1, 2)\n    if not x:\n" + _FLAG, lambda a, b: a == b),
    (_REGISTER + "    match lo + hi:\n        case 1 | 2:\n    " + _FLAG, lambda a, b: a != b),
    (_REGISTER + "    match lo + hi == 3:\n        case True:\n    " + _FLAG, lambda a, b: a and b),
    # A default: the number where it is not zero.
    (_REGISTER + "    n = (lo + hi) or 4\n    if n >= 3:\n" + _FLAG, lambda a, b: a == b),
    # Two values chosen under one test are the same choice of the results.
    (
        _REGISTER + "    v = 1 if lo + hi == 3 else 0\n    w = 1 if lo + hi == 3 else 0\n"
        "    if 1 / (1 + v - w) == 1:\n" + _FLAG,
        lambda a, b: True,
    ),
    # A value chosen under a test of two results, tested again.
    (
        _REGISTER + "    if lo + hi == 2:\n        v = 5\n    else:\n        v = lo\n"
        "    if v > 0:\n" + _FLAG,
        lambda a, b: a or b,
    ),
    # An if on the number inside an if on a result, each arm leaving a value.
    (
        _REGISTER + "    if s1:\n        if lo + hi == 3:\n            v = 1\n        else:\n"
        "            v = 2\n    else:\n        v = 3\n    if v == 1 or v == 3:\n" + _FLAG,
        lambda a, b: a or not b,
    ),
]


@pytest.mark.parametrize(("body", "expected"), _KEPT)
def test_simulation_drives_where_python_s_condition_holds(body, expected):
    plus = np.array([1, 1]) / np.sqrt(2)
    state = np.kron(np.array([1, 0]), np.kron(plus, plus))  # a, b in |+>, the flag in |0>
    low = _lower(body)
    result = pulse.simulate(low, initial_state=state, levels=2)
    # A branch's levels are in the order the readouts are scheduled.
    readouts = [e for e in low.schedule if e.kind == "readout"]
    order = [e.qudit for _, _, e in sorted((e.start_cycles, k, e) for k, e in enumerate(readouts))]
    seen = set()
    for branch in result.branches:
        s0, s1, flag = (dict(zip(order, branch.levels, strict=True))[q] for q in (0, 1, 2))
        assert flag == int(bool(expected(bool(s0), bool(s1)))), (s0, s1)
        seen.add((s0, s1))
    assert seen == set(itertools.product((0, 1), repeat=2))


_KEPT_AT = r"a condition on measurement results kept at line 5"
_REJECTED = [
    (
        "    x = s0 and not s1\n    drive(f, square(20, 0.1 * x))\n",
        rf"cannot trace `\*` of {_KEPT_AT}: a condition on measurement results is known only "
        r"when the program runs, and only an if tests it",
    ),
    ("    x = s0 or s1\n    y = x + 1\n", rf"cannot trace `\+` of {_KEPT_AT}"),
    ("    x = s0 or s1\n    drive(f, square(20, x))\n", rf"cannot trace square\(\) of {_KEPT_AT}"),
    ("    x = s0 or s1\n    wait(f, x)\n", rf"cannot trace wait\(\) of {_KEPT_AT}"),
    ("    x = s0 or s1\n    y = int(x)\n", rf"cannot trace int\(\) or float\(\) of {_KEPT_AT}"),
    (
        "    x = s0 or s1\n    if x == s1:\n" + _FLAG,
        r"cannot trace \(measurement == (True|False)\): a measurement result is known only",
    ),
    ("    if s0 & s1:\n" + _FLAG, r"cannot trace \(measurement & measurement\)"),
    ("    x = s1 if s0 else 0.5\n", r"an if chooses only between two numbers"),
]


_TOO_LARGE = r"the result would be an integer of more than 4,194,304 bits"

_NUMBERS_REJECTED = [
    # More than 64 values: one per combination of seven results.
    (
        "".join(
            f"    m{i} = readout(get_readout_line(a), square(100, 0.05))\n"
            f"    b{i} = {1 << i} if m{i} else 0\n"
            for i in range(7)
        )
        + "    if b0 + b1 + b2 + b3 + b4 + b5 + b6 == 1:\n"
        + _FLAG,
        r"would have more than 64 values, one for each combination of measurement outcomes",
    ),
    # With the answer of a classical call.
    (
        _REGISTER + "    n = get_n.submit().result()\n    if lo + hi == n:\n" + _FLAG,
        r"would test both a measurement result and .* an answer known only when the program runs",
    ),
    # A result itself is not a number.
    ("    if s0 + s1 == 1:\n" + _FLAG, r"cannot trace \(measurement \+ measurement\)"),
    # A bitwise operation takes the number with a number, not with a result
    # itself or with an answer.
    (_REGISTER + "    if (lo + hi) & s1:\n" + _FLAG, r"cannot trace \(measurement & 3\)"),
    (
        _REGISTER + "    n = get_n.submit().result()\n    if (lo + hi) & n:\n" + _FLAG,
        r"bitwise operations on numbers known only when",
    ),
    # What Python refuses for one outcome is refused: a float, a negative
    # shift count.
    (
        "    v = 0.5 if s0 else 1\n    if v & 1:\n" + _FLAG,
        r"cannot trace 0\.5 & 1, a value of a number that measurement results chose: "
        r"`&` takes ints and bools",
    ),
    ("    v = 0.5 if s0 else 1.5\n    if ~v:\n" + _FLAG, r"cannot trace ~0\.5, .*`~` takes ints"),
    (_REGISTER + "    if 2.0 >> lo:\n" + _FLAG, r"cannot trace 2\.0 >> 1, .*`>>` takes ints"),
    (
        _REGISTER + "    if 1 << (lo - 1):\n" + _FLAG,
        r"cannot trace 1 << -1, a value of a number that measurement results chose: "
        r"a shift count is not negative",
    ),
    # `~` of a bool, which Python is removing: `not` is its negation.
    (_REGISTER + "    if ~(lo == 1):\n" + _FLAG, r"cannot trace ~True, .*write `not`"),
    # A condition kept in a value is not a number to invert or to shift.
    ("    x = s0 and s1\n    if ~x:\n" + _FLAG, rf"cannot trace `~` of {_KEPT_AT}"),
    ("    x = s0 and s1\n    if x >> 1:\n" + _FLAG, rf"cannot trace `>>` of {_KEPT_AT}"),
    (
        _REGISTER + "    n = get_n.submit().result()\n    if lo + hi in (1, n):\n" + _FLAG,
        r"would test both a measurement result and .* an answer known only when the program runs",
    ),
    ("    if s0 in (True,):\n" + _FLAG, r"cannot trace \(measurement == True\)"),
    # No text of its own: an f-string would show none of its values.
    (_REGISTER + "    if f'{lo + hi}' == '2':\n" + _FLAG, r"has no text while the kernel traces"),
    (_REGISTER + "    if f'{lo + hi:02b}' == '10':\n" + _FLAG, r"has no text while the kernel"),
    (_REGISTER + "    if '{}'.format(lo) == '1':\n" + _FLAG, r"has no text while the kernel"),
    # No hash: a set or a dict would look it up by identity.
    (_REGISTER + "    if 1 in {lo, hi}:\n" + _FLAG, r"has no hash: a set or a dict can neither"),
    (_REGISTER + "    if 3 in set((lo, lo + hi)):\n" + _FLAG, r"has no hash"),
    (_REGISTER + "    if {3: 1}.get(lo + hi):\n" + _FLAG, r"has no hash"),
    (_REGISTER + "    if {lo + hi: 1}.get(3):\n" + _FLAG, r"has no hash"),
    (_REGISTER + "    if len({lo, hi}) == 2:\n" + _FLAG, r"has no hash"),
    (_REGISTER + "    if {0: 5, 1: 6, 2: 7, 3: 8}[lo + hi] == 7:\n" + _FLAG, r"has no hash"),
    # type() would be the tracer's class.
    (_REGISTER + "    if type(lo + hi) is int:\n" + _FLAG, r"cannot trace type\(\) of the value"),
    (_REGISTER + "    if type(lo) == int:\n" + _FLAG, r"cannot trace type\(\) of the value"),
    # With a result itself.
    (_REGISTER + "    if s0 & lo:\n" + _FLAG, r"cannot trace \(measurement & the value the"),
    (_REGISTER + "    if s0 == lo:\n" + _FLAG, r"cannot trace \(measurement == the value the"),
    # A method no value has, and a function out of its domain.
    (_REGISTER + "    if (lo + hi).nope() == 2:\n" + _FLAG, r"has no attribute 'nope'"),
    (_REGISTER + "    if math.log(lo + hi) > 0:\n" + _FLAG, r"failed to evaluate log"),
    # An integer too large to compute: of more than 2 ** 22 bits, one more
    # than the largest that is computed (below).
    (_REGISTER + "    if 7 ** (hi * 5000000) > 0:\n" + _FLAG, _TOO_LARGE),
    (_REGISTER + "    if pow(7, hi * 5000000) > 0:\n" + _FLAG, _TOO_LARGE),
    (_REGISTER + "    if 2 ** (hi * 2097152) > 0:\n" + _FLAG, _TOO_LARGE),
    (_REGISTER + "    if 3 ** (hi * 1400000) > 0:\n" + _FLAG, _TOO_LARGE),
    (_REGISTER + "    if 1 << (hi * 2097152) > 0:\n" + _FLAG, _TOO_LARGE),
    (_REGISTER + "    if 3 << (hi * 2097151 + 1) > 0:\n" + _FLAG, _TOO_LARGE),
]


@pytest.mark.parametrize(("body", "message"), _NUMBERS_REJECTED)
def test_a_test_of_numbers_results_chose_is_refused_where_it_was(body, message):
    with pytest.raises(CompilationError, match=message) as info:
        _lower(body)
    text = str(info.value)
    if "AnswerValue" not in text:  # an answer is named as the tracer holds it
        assert "%v" not in text and "_Choice" not in text


def _python_says(operation):
    """What Python says when *operation* fails, as a pattern. Python words
    its own errors differently from one version and one platform to the
    next, so a test that expects such a text takes it from the Python that
    runs it."""
    with pytest.raises(Exception) as e:  # noqa: PT011
        operation()
    return re.escape(str(e.value.args[-1]))


_DIVIDED_BY_ZERO = [
    pytest.param(
        "    if 1 / (lo + hi) < 0.6:\n" + _FLAG,
        "division by zero",
        "the result of readout 0 is not set and the result of readout 1 is not set",
        marks=pytest.mark.level0,
    ),
    (
        "    if hi // lo == 2:\n" + _FLAG,
        _python_says(lambda: 2 // 0),
        "the result of readout 0 is not set and the result of readout 1 is set",
    ),
    (
        "    if hi % lo:\n" + _FLAG,
        _python_says(lambda: 2 % 0),
        "the result of readout 0 is not set and the result of readout 1 is set",
    ),
    ("    if 0 ** -lo == 0:\n" + _FLAG, "negative power", "the result of readout 0 is set"),
    (
        "    drive(f, square(40, 0.01 / (lo + hi)))\n",
        _python_says(lambda: 0.01 / 0),
        "the result of readout 0 is not set and the result of readout 1 is not set",
    ),
    # Also where the test of the divisor comes first: the number is computed
    # for every outcome.
    (
        "    if hi and 1 / hi < 0.6:\n" + _FLAG,
        "division by zero",
        "the result of readout 1 is not set",
    ),
    # An overflow, and a value int() cannot take, likewise.
    (
        "    if (1e200 * (lo + 1)) ** 2 > 0:\n" + _FLAG,
        _python_says(lambda: 1e200**2),
        "the result of readout 0 is",
    ),
    (
        "    if int(1e400 * hi) > 0:\n" + _FLAG,
        "cannot convert float infinity",
        "the result of readout 1 is set",
    ),
    (
        "    if int(lo * math.nan) > 0:\n" + _FLAG,
        "cannot convert float NaN",
        "the result of readout 0 is",
    ),
]


@pytest.mark.parametrize(("body", "what", "where"), _DIVIDED_BY_ZERO)
def test_a_division_by_zero_for_an_outcome_names_the_outcome(body, what, where):
    with pytest.raises(CompilationError, match=what) as info:
        _lower(_REGISTER + body)
    text = str(info.value)
    assert f"in a number that measurement results chose where {where}" in text
    assert info.value.code == "python_error"
    assert "%v" not in text and "_Choice" not in text
    # The note names the line of the kernel that divides: the seventh.
    assert 'File "<conditions>", line 7, in k' in "\n".join(info.value.__notes__)


def _register(bits: int, first: int = 0) -> str:
    """Readouts m<first> onwards of qudit a, and their weighted sum."""
    made = "".join(
        f"    m{i} = readout(get_readout_line(a), square(100, 0.05))\n"
        f"    b{i} = {1 << (i - first)} if m{i} else 0\n"
        for i in range(first, first + bits)
    )
    return (
        made + f"    r{first} = " + " + ".join(f"b{i}" for i in range(first, first + bits)) + "\n"
    )


def test_an_operation_is_evaluated_for_at_most_4096_combinations():
    """One operation on two numbers of 64 values each is 4,096 evaluations,
    here with one result for all of them. A third number makes it more."""
    two = _register(6) + _register(6, 6)
    _lower(two + "    if min(r0, r6, -1) == -1:\n" + _FLAG)
    third = "    m12 = readout(get_readout_line(a), square(100, 0.05))\n    t = 1 if m12 else 0\n"
    with pytest.raises(CompilationError, match="more than 4096 combinations") as info:
        _lower(two + third + "    if min(r0, r6, t, -1) == -1:\n" + _FLAG)
    assert info.value.code == "limit_exceeded"
    assert "%v" not in str(info.value) and "_Choice" not in str(info.value)


def test_a_number_from_before_a_loop_is_tested_in_the_loop_with_one_made_there():
    """The outer number's if is around the loop, so each round tests its own
    result and the one from before the loop, as the loop written out does."""
    body = (
        "    lo = 1 if s0 else 0\n"
        "    for _ in range(3):\n"
        "        hi = 2 if readout(get_readout_line(b), square(100, 0.05)) else 0\n"
        "        if hi + lo == 3:\n    " + _FLAG
    )
    rolled, written_out = (
        pulse.compile(_kernel(body), quantum_system=_DEVICE, unroll_threshold=threshold).lower(
            *_DEVICE.qudits[:3]
        )
        for threshold in (0, 10**6)
    )
    # The events differ only in the round each says it is in.
    events = [
        [
            {k: v for k, v in e.items() if k != "iteration"}
            for e in low.export_to_controller()["events"]
        ]
        for low in (rolled, written_out)
    ]
    assert events[0] == events[1]
    drives = [e for e in events[0] if e["kind"] == "drive"]
    assert len(drives) == 3 and all(len(e["conditions"]) == 2 for e in drives)


_IN_ANOTHER_LOOP = (
    "    for _ in range(3):\n"
    "        lo = 1 if readout(get_readout_line(a), square(100, 0.05)) else 0\n"
    "    for _ in range(3):\n"
    "        hi = 2 if readout(get_readout_line(b), square(100, 0.05)) else 0\n"
)


@pytest.mark.parametrize(
    "use",
    [
        "        if hi + lo == 3:\n    " + _FLAG,
        "        if lo + hi == 3:\n    " + _FLAG,
        "        drive(f, square(40, 0.01 * (hi + lo)))\n",
        # Held in a tuple or a list, or left by an arm of a conditional expression.
        "        if 1 in (hi, lo):\n    " + _FLAG,
        "        if 1 in [hi, hi, lo]:\n    " + _FLAG,
        "        if (lo if hi else 0) == 1:\n    " + _FLAG,
        "        drive(f, square(40, 0.01 * max(hi, 1, lo)))\n",
        # After both loops.
        "    if 1 in (hi, lo):\n" + _FLAG,
    ],
)
def test_numbers_chosen_in_two_loops_do_not_combine(use):
    """Each number exists in the iterations of its own loop: a test or an
    amplitude made from both has no one place."""
    kernel = _kernel(_IN_ANOTHER_LOOP + use)
    with pytest.raises(CompilationError, match="is used outside the loop or branch that if is in"):
        pulse.compile(kernel, quantum_system=_DEVICE, unroll_threshold=0).lower(*_DEVICE.qudits[:3])


@pytest.mark.parametrize(("body", "message"), _REJECTED)
def test_a_condition_on_measurement_results_is_only_tested(body, message):
    with pytest.raises(CompilationError, match=message) as info:
        _lower(body)
    text = str(info.value)
    assert "%v" not in text and "_Choice" not in text and "_Not" not in text
