# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""What the kernel returned, for all shots of a simulation
(``result.returned``), beside what a call of the kernel returns for one.

Each kernel is checked against its own source run as plain Python, once per
shot, with the levels the shot recorded as the readouts' results.
"""

from __future__ import annotations

import copy
import dataclasses
import math
import pickle
from typing import NamedTuple

import cudaq_pulse as pulse
import numpy as np
import pytest
from cudaq_pulse.classical import Link
from cudaq_pulse.ops import drive, get_drive_line, get_readout_line, readout, square, sync

QS = pulse.quantum_system("transmon_surface17")
Q0, Q1 = QS.qudits[0], QS.qudits[1]
CS = pulse.ControlSystem(links={"controller": Link(fixed_ns=4, feedback_ns=8, slots=4)})
SHOTS = 300

# Three measurements at the top level of the kernel, each after a quarter turn.
_HEAD = """
def k(qudit):
    d, r = get_drive_line(qudit), get_readout_line(qudit)
    drive(d, square(16, 0.2))
    sync(d, r)
    a = readout(r, square(64, 0.05))
    sync(d, r)
    drive(d, square(16, 0.2))
    sync(d, r)
    b = readout(r, square(64, 0.05))
    sync(d, r)
    drive(d, square(16, 0.2))
    sync(d, r)
    c = readout(r, square(64, 0.05))
"""

RETURNS = {
    "a measurement": "return a",
    "a tuple": "return a, b",
    "a tuple in other order": "return c, a",
    "a list": "return [a, b, c]",
    "an empty list": "return []",
    "a dict": 'return {"first": a, "second": b}',
    "a dict of containers": 'return {"pair": (a, b), "all": [a, b, c], 3: c}',
    "a tuple of a list": "return a, [b, c]",
    "a list of tuples": "return [(a, b), (b, c)]",
    "a number": "return 7",
    "numbers and measurements": "return a, 7, 2.5, True",
    "values that are not numbers": 'return a, "x", None',
    "a list of numbers": "return [1, 2, 3]",
    "a number the results chose": "n = (1 if a else 0) + (1 if b else 0)\n    return n",
    "a number three results chose": (
        "n = (1 if a else 0) + (2 if b else 0) + (4 if c else 0)\n    return n, a, b, c"
    ),
    "a choice in a choice": "n = 2 if a else (3 if b else 5)\n    return {'n': n}",
    "a float the results chose": "x = 0.5 if a else 1.5\n    return [x, b]",
    "a number chosen where a result is not set": "n = 5 if not a else 6\n    return n, a",
    "not of a result": "return not a, b",
    "the parity of two results": "return a ^ b, c",
    "whether two results differ, in a list": "return [a != b, b != c, a]",
    "whether two results agree": "return {'same': a == b, 'differ': not (b == c)}",
    "arithmetic on chosen numbers": "n = 2 * (1 if a else 0) - (3 if b else 1)\n    return n",
    "a number chosen in the arms of an if": (
        "if a:\n        n = 1\n    else:\n        n = 4\n    return n, a"
    ),
    "a number set before an if and in its arm": "n = 1\n    if a:\n        n = 0\n    return n",
    "a number each arm of an if returns": "if a:\n        return 0\n    return 1",
    "numbers the arms of nested ifs return": (
        "if a:\n        if b:\n            return 0\n        return 1\n    if c:\n"
        "        return 2\n    return 3"
    ),
    "a number a returned conditional expression chose": "return 4 if a else 5",
    "a float each arm of an if returns": "if a:\n        return 0.5\n    return 2.5",
}


def _kernel(body):
    scope = dict(vars(pulse.ops)) | {"pulse": pulse, "square": square}
    exec(_HEAD + "    " + body + "\n", scope)
    return scope["k"]


def _as_python(body, row):
    """What ``k`` returns run as plain Python, its three readouts giving
    the levels of *row*."""
    levels = iter(row)

    class Line:
        pass

    scope = {
        "get_drive_line": lambda q: Line(),
        "get_readout_line": lambda q: Line(),
        "drive": lambda *a: None,
        "sync": lambda *a: None,
        "square": lambda *a: None,
        "readout": lambda *a: next(levels),
    }
    exec(_HEAD + "    " + body + "\n", scope)
    return scope["k"](None)


def _one_shot(value, shot):
    """Shot *shot* of *value*, a ``returned``: what one call would give."""
    if isinstance(value, np.ndarray):
        entry = value[shot]
        return entry.tolist()
    if isinstance(value, (tuple, list)):
        return type(value)(_one_shot(item, shot) for item in value)
    if isinstance(value, dict):
        return {key: _one_shot(item, shot) for key, item in value.items()}
    return value


def _plain(value):
    """*value* with tuples as lists: a list of numbers comes back as one
    array, whose rows read as lists."""
    if isinstance(value, (tuple, list)):
        return [_plain(item) for item in value]
    if isinstance(value, dict):
        return {key: _plain(item) for key, item in value.items()}
    return value


def _shape(value):
    """The containers of *value*, with ``...`` for each array and value."""
    if isinstance(value, np.ndarray):
        return ...
    if isinstance(value, (tuple, list)):
        return type(value)(_shape(item) for item in value)
    if isinstance(value, dict):
        return {key: _shape(item) for key, item in value.items()}
    return ...


@pytest.mark.parametrize(
    "name", [pytest.param(n, marks=pytest.mark.level0) if "dict" in n else n for n in RETURNS]
)
def test_every_shot_returns_what_python_returns(name):
    body = RETURNS[name]
    kernel = pulse.kernel(_kernel(body))
    program = pulse.compile(kernel, control_system=CS).lower(Q0)
    result = pulse.simulate(program, levels=2, shots_count=SHOTS, seed=7)
    records = result.records.tolist()
    assert len({tuple(row) for row in records}) == 8
    returned = result.returned
    for shot, row in enumerate(records):
        expected = _as_python(body, row)
        got = _one_shot(returned, shot)
        assert _plain(got) == _plain(expected), (shot, row)
    # Tuples and dicts are the kernel's; a list of numbers is one array.
    expected = _as_python(body, records[0])
    if isinstance(expected, list) and all(isinstance(v, (int, float)) for v in expected):
        assert isinstance(returned, np.ndarray) and returned.shape == (SHOTS, len(expected))
    else:
        assert type(returned) is type(expected) or isinstance(returned, np.ndarray)
        if isinstance(expected, dict):
            assert list(returned) == list(expected)
    # A call returns the same shape for its one shot, with Python numbers.
    called = kernel(Q0)
    assert _shape(_plain(called)) == _shape(_plain(_as_python(body, records[0])))
    again = pulse.compile(kernel, control_system=CS)(Q0)
    assert type(again) is type(called)


@pytest.mark.level0
def test_a_returned_measurement_is_its_column_of_the_records():
    kernel = pulse.kernel(_kernel("return a, c"))
    program = pulse.compile(kernel, control_system=CS).lower(Q0)
    result = pulse.simulate(program, levels=2, shots_count=SHOTS, seed=7)
    a, c = result.returned
    assert a.dtype == c.dtype == result.records.dtype and a.shape == c.shape == (SHOTS,)
    np.testing.assert_array_equal(a, result.records[:, 0])
    np.testing.assert_array_equal(c, result.records[:, 2])
    # The arrays are the caller's own.
    a[:] = 9
    assert result.records.max() <= 1
    np.testing.assert_array_equal(result.returned[0], result.records[:, 0])


def test_a_returned_number_is_an_array_of_it():
    kernel = pulse.kernel(_kernel("return 7, 2.5, True, 2 ** 70"))
    program = pulse.compile(kernel, control_system=CS).lower(Q0)
    seven, half, true, large = pulse.simulate(program, levels=2, shots_count=5, seed=7).returned
    assert seven.tolist() == [7] * 5 and seven.dtype == np.int64
    assert half.tolist() == [2.5] * 5 and half.dtype == np.float64
    assert true.tolist() == [True] * 5 and true.dtype == np.bool_
    assert large.tolist() == [2**70] * 5


def test_a_returned_numpy_number_is_an_array_of_it():
    @pulse.kernel
    def k(qudit):
        m = readout(get_readout_line(qudit), square(64, 0.05))
        x = np.linspace(0, 1, 3)
        return np.cos(0.0), np.int64(3), np.exp(0j), x[1] > 0, [m, x[1]]

    program = pulse.compile(k, control_system=CS).lower(Q0)
    result = pulse.simulate(program, levels=2, shots_count=5, seed=7)
    one, three, phase, larger, row = result.returned
    assert one.tolist() == [1.0] * 5 and one.dtype == np.float64
    assert three.tolist() == [3] * 5 and three.dtype == np.int64
    assert phase.tolist() == [1 + 0j] * 5 and phase.dtype == np.complex128
    assert larger.tolist() == [True] * 5 and larger.dtype == np.bool_
    assert row.tolist() == [[a, 0.5] for a in result.records[:, 0]]


@pytest.mark.level0
def test_a_dict_of_measurements_is_returned_as_levels():
    # A call used to hand back the trace's values under the keys.
    kernel = pulse.kernel(_kernel('return {"first": a, "second": b}'))
    for _ in range(4):
        called = kernel(Q0)
        assert list(called) == ["first", "second"]
        assert all(type(v) is int and v in (0, 1, 2) for v in called.values())
    program = pulse.compile(kernel, control_system=CS).lower(Q0)
    returned = pulse.simulate(program, levels=2, shots_count=SHOTS, seed=7).returned
    assert list(returned) == ["first", "second"]
    assert returned["first"].shape == returned["second"].shape == (SHOTS,)


class _Levels(NamedTuple):
    first: int
    second: int


@dataclasses.dataclass
class _Shot:
    level: int


def test_a_namedtuple_of_measurements_is_returned_as_levels():
    def k(qudit):
        r = get_readout_line(qudit)
        return _Levels(readout(r, square(64, 0.05)), readout(r, square(64, 0.05)))

    kernel = pulse.kernel(k)
    called = kernel(Q0)
    assert type(called) is _Levels and all(type(v) is int for v in called)
    program = pulse.compile(kernel, control_system=CS).lower(Q0)
    result = pulse.simulate(program, levels=2, shots_count=SHOTS, seed=7)
    returned = result.returned
    assert type(returned) is _Levels
    np.testing.assert_array_equal(returned.first, result.records[:, 0])
    np.testing.assert_array_equal(returned.second, result.records[:, 1])
    _same(returned, pickle.loads(pickle.dumps(result)).returned)


@pytest.mark.level0
def test_a_number_the_results_chose_is_returned():
    # It used to be refused as a value computed from a float parameter.
    body = RETURNS["a number three results chose"]
    kernel = pulse.kernel(_kernel(body))
    seen = set()
    for _ in range(12):
        n, a, b, c = kernel(Q0)
        assert type(n) is int and n == (a != 0) + 2 * (b != 0) + 4 * (c != 0)
        seen.add(n)
    assert len(seen) > 1
    program = pulse.compile(kernel, control_system=CS).lower(Q0)
    n, a, b, c = pulse.simulate(program, levels=2, shots_count=SHOTS, seed=7).returned
    np.testing.assert_array_equal(n, a + 2 * b + 4 * c)
    assert sorted(set(n.tolist())) == list(range(8))


@pytest.mark.level0
def test_the_number_each_arm_returns_is_returned_as_when_set_in_the_arms():
    # `if a: return 0` then `return 1` returns, for either result, what
    # setting the number in the arms and returning it once returns.
    returned = {}
    for name in ("a number each arm of an if returns", "a number set before an if and in its arm"):
        program = pulse.compile(pulse.kernel(_kernel(RETURNS[name])), control_system=CS).lower(Q0)
        result = pulse.simulate(program, levels=2, shots_count=SHOTS, seed=7)
        a = result.records[:, 0]
        assert 0 < a.sum() < SHOTS
        np.testing.assert_array_equal(result.returned, np.where(a != 0, 0, 1))
        returned[name] = (program.mlir(), result.returned.tolist())
    assert len(set(map(repr, returned.values()))) == 1


# Zeros of the two signs, which == does not tell apart and 1 / x does.
_SIGNED = {
    "names": "if a:\n        v = 0.0\n    else:\n        v = -0.0\n    return v",
    "returns of nested arms": (
        "if a:\n        if b:\n            return 0.0\n        return -0.0\n    return 0.0"
    ),
    "an if on a number two results chose": (
        "n = (1 if a else 0) + (1 if b else 0)\n    if n:\n        v = -0.0\n"
        "    else:\n        v = 0.0\n    return v"
    ),
    "an if on two results inside an arm": (
        "if c:\n        if a and b:\n            v = 0.0\n        else:\n            v = -0.0\n"
        "    else:\n        v = 1.0\n    return v"
    ),
    "an elif chain": (
        "if a:\n        v = 0.0\n    elif b:\n        v = -0.0\n    else:\n        v = 0.0\n"
        "    return v"
    ),
    "-x": "x = 0.0 if a else -0.0\n    return -x",
    "min": "x = 0.0 if a else -0.0\n    return min(x, 0.0)",
    "a loop after the if, an op reading the name": (
        "v = 0.0\n    if a:\n        v = -0.0\n    for i in range(3):\n"
        "        drive(d, square(16, v))\n        v = -v\n    return v"
    ),
    "the if in a loop, an op reading the name": (
        "v = 1.0\n    for i in range(3):\n        if a:\n            v = -0.0\n"
        "        else:\n            v = 0.0\n        drive(d, square(16, v))\n    return v"
    ),
}


def test_zeros_of_two_signs_are_returned_shot_by_shot():
    for name, body in _SIGNED.items():
        program = pulse.compile(pulse.kernel(_kernel(body)), control_system=CS).lower(Q0)
        result = pulse.simulate(program, levels=2, shots_count=SHOTS, seed=7)
        signs = [math.copysign(1.0, _as_python(body, row)) for row in result.records.tolist()]
        assert len(set(signs)) == 2, name
        np.testing.assert_array_equal(np.copysign(1.0, result.returned), signs, err_msg=name)


def test_a_choice_is_on_any_level_but_zero():
    # With three levels a result of 2 chooses as a result of 1 does, as `if result:` does.
    body = RETURNS["a number three results chose"]
    program = pulse.compile(pulse.kernel(_kernel(body)), control_system=CS).lower(Q0)
    result = pulse.simulate(program, levels=3, shots_count=SHOTS, seed=7)
    assert result.records.max() == 2
    n, a, b, c = result.returned
    np.testing.assert_array_equal(n, (a != 0) + 2 * (b != 0) + 4 * (c != 0))
    for shot, row in enumerate(result.records.tolist()):
        assert _plain(_one_shot((n, a, b, c), shot)) == _plain(_as_python(body, row))


def test_two_results_are_compared_as_an_if_compares_them():
    # With three levels, results of 1 and 2 agree: `if result:` tests both alike.
    kernel = pulse.kernel(_kernel("return a != b, a == b, a, b"))
    program = pulse.compile(kernel, control_system=CS).lower(Q0)
    differ, agree, a, b = pulse.simulate(program, levels=3, shots_count=SHOTS, seed=7).returned
    assert (a * b == 2).any()
    np.testing.assert_array_equal(differ, (a != 0) != (b != 0))
    np.testing.assert_array_equal(agree, ~differ)


@pytest.mark.level0
def test_a_measurement_after_the_end_of_the_window_is_refused_by_name():
    # The shots did not read it: neither it nor a number it chooses has a value.
    body = "x = 1 if a else 0\n    y = 5 if not a else 7\n    return a, x, y"
    program = pulse.compile(pulse.kernel(_kernel(body)), control_system=CS).lower(Q0)
    full = pulse.simulate(program, levels=2, shots_count=SHOTS, seed=7)
    a, x, y = full.returned
    np.testing.assert_array_equal(x, (a != 0).astype(x.dtype))
    np.testing.assert_array_equal(y, np.where(a != 0, 7, 5))
    assert 0 < a.sum() < SHOTS
    short = pulse.simulate(program, levels=2, shots_count=6, seed=7, t_end=5.0)
    assert short.records.shape == (6, 0)
    with pytest.raises(pulse.ExecutionError, match=r"measurement 0 of the kernel.*lengthen t_end"):
        _ = short.returned
    # A window that holds the first readout and not the last.
    end = full.measurements[0].end_ns + 1.0
    assert full.measurements[2].start_ns > end
    for returns, held in (
        ("return a", True),
        ("n = 1 if c else 0\n    return n", False),
        ("return a, c", False),
    ):
        kernel = pulse.kernel(_kernel(returns))
        windowed = pulse.compile(kernel, control_system=CS).lower(Q0)
        result = pulse.simulate(windowed, levels=2, shots_count=6, seed=7, t_end=end)
        assert result.records.shape == (6, 1)
        if held:
            np.testing.assert_array_equal(result.returned, result.records[:, 0])
        else:
            with pytest.raises(pulse.ExecutionError, match="measurement 2 of the kernel"):
                _ = result.returned


def test_a_number_handed_to_a_classical_function_is_also_returned():
    @pulse.classical(max_latency_ns=200, link="controller")
    def tally(n: int) -> bool:
        return n > 1

    def counted(qudit):
        d, r = get_drive_line(qudit), get_readout_line(qudit)
        drive(d, square(16, 0.2))
        sync(d, r)
        a = readout(r, square(64, 0.05))
        sync(d, r)
        drive(d, square(16, 0.2))
        sync(d, r)
        b = readout(r, square(64, 0.05))
        n = (1 if a else 0) + (1 if b else 0)
        tally.submit(n)
        return n

    program = pulse.compile(pulse.kernel(counted), control_system=CS).lower(Q0)
    result = pulse.simulate(program, levels=2, shots_count=SHOTS, seed=7)
    np.testing.assert_array_equal(result.returned, result.records[:, 0] + result.records[:, 1])
    # The function was given the same number on every branch.
    for branch in result.branches:
        assert [call.inputs for call in branch.calls] == [(sum(branch.levels),)]


def test_a_classical_function_given_a_chosen_zero_gets_its_sign():
    @pulse.classical(max_latency_ns=200, link="controller")
    def signed(x: float) -> bool:
        return math.copysign(1.0, x) > 0

    def zeros(qudit):
        d, r = get_drive_line(qudit), get_readout_line(qudit)
        drive(d, square(16, 0.2))
        sync(d, r)
        a = readout(r, square(64, 0.05))
        x = 0.0 if a else -0.0
        drive(d, square(16, x))
        signed.submit(x)
        return x

    program = pulse.compile(pulse.kernel(zeros), control_system=CS).lower(Q0)
    result = pulse.simulate(program, levels=2, shots_count=SHOTS, seed=7)
    for branch in result.branches:
        (call,) = branch.calls
        sign = 1.0 if branch.levels[0] else -1.0
        assert [math.copysign(1.0, v) for v in call.inputs] == [sign]


@pytest.mark.level0
def test_nothing_is_returned_without_a_return_or_without_shots():
    kernel = pulse.kernel(_kernel("pass"))
    program = pulse.compile(kernel, control_system=CS).lower(Q0)
    assert type(program.qudits) is tuple
    result = pulse.simulate(program, levels=2, shots_count=10, seed=1)
    assert type(result.qudits) is tuple and result.returned is None
    assert kernel(Q0) is None
    measured = pulse.compile(pulse.kernel(_kernel("return a")), control_system=CS).lower(Q0)
    exact = pulse.simulate(measured, levels=2)
    assert exact.records is None and exact.returned is None
    # Nothing but the result's own fields is kept by reading it.
    result = pulse.simulate(measured, levels=2, shots_count=10, seed=1)
    before = set(vars(result))
    assert result.returned.shape == (10,) and set(vars(result)) == before


def test_zeros_of_two_signs_chosen_in_a_kept_loop_are_refused_by_name_when_returned():
    # The host cannot read which zero a measurement inside the loop chose,
    # as for any two numbers; an op reading it in the loop plays one zero.
    body = (
        "v = 1.0\n    for i in range(4):\n        m = readout(r, square(64, 0.05))\n"
        "        if m:\n            v = 0.0\n        else:\n            v = -0.0\n"
        "        drive(d, square(16, v))\n    return v"
    )
    with pytest.raises(
        pulse.CompilationError,
        match="returns a value chosen by a measurement made inside a loop or branch",
    ):
        pulse.kernel(_kernel(body))(Q0)


def test_what_stays_refused_is_refused_by_name():
    inside = (
        "if a:\n        again = readout(r, square(64, 0.05))\n"
        "    else:\n        again = readout(r, square(64, 0.05))\n    return again"
    )
    with pytest.raises(pulse.CompilationError, match="returns a measurement made inside a loop"):
        pulse.kernel(_kernel(inside))(Q0)

    def scaled(qudit, amplitude: float):
        drive(get_drive_line(qudit), square(16, amplitude))
        return 2 * amplitude

    def compared(qudit, amplitude: float):
        drive(get_drive_line(qudit), square(16, amplitude))
        return amplitude > 0.05

    for kernel in (scaled, compared):
        with pytest.raises(pulse.CompilationError, match="computed from a float parameter"):
            pulse.kernel(kernel)(Q0, 0.1)

    with pytest.raises(pulse.CompilationError, match=r"cannot trace \(measurement == 1\)"):
        pulse.kernel(_kernel("return a == 1"))(Q0)

    def in_a_dataclass(qudit):
        return _Shot(readout(get_readout_line(qudit), square(64, 0.05)))

    with pytest.raises(pulse.CompilationError, match="returns a _Shot that holds measurements"):
        pulse.kernel(in_a_dataclass)(Q0)

    chosen_inside = (
        "n = 0\n    if a:\n        again = readout(r, square(64, 0.05))\n"
        "        n = 1 if again else 2\n    return n"
    )
    with pytest.raises(pulse.CompilationError) as refused:
        pulse.kernel(_kernel(chosen_inside))(Q0)
    assert "float parameter" not in str(refused.value)


@pytest.mark.parametrize("compared", [False, True])
def test_the_answer_of_a_classical_call_is_refused_where_it_is_read(compared):
    @pulse.classical(max_latency_ns=200, link="controller")
    def flag(syndrome: pulse.Bits) -> bool:
        return bool(syndrome[0])

    def answered(qudit):
        r = get_readout_line(qudit)
        m = readout(r, square(64, 0.05))
        answer = flag.submit([m]).result()
        return answer == 1 if compared else answer

    compiled = pulse.compile(pulse.kernel(answered), control_system=CS)
    program = compiled.lower(Q0)
    result = pulse.simulate(program, levels=2, shots_count=10, seed=1)
    with pytest.raises(pulse.CompilationError, match="returns the answer of a classical call"):
        _ = result.returned
    with pytest.raises(pulse.CompilationError, match="returns the answer of a classical call"):
        compiled(Q0)


def _same(one, other):
    if isinstance(one, np.ndarray):
        np.testing.assert_array_equal(one, other)
    elif isinstance(one, dict):
        assert list(one) == list(other)
        for key in one:
            _same(one[key], other[key])
    elif isinstance(one, (tuple, list)):
        assert type(one) is type(other) and len(one) == len(other)
        for a, b in zip(one, other, strict=True):
            _same(a, b)
    else:
        assert one == other


@pytest.mark.level0
def test_a_result_or_program_pickled_or_copied_returns_the_same():
    body = 'n = 1 if a else 0\n    return {"n": n, "levels": [a, b, c], "pair": (a, "x")}'
    program = pulse.compile(pulse.kernel(_kernel(body)), control_system=CS).lower(Q0)
    result = pulse.simulate(program, levels=2, shots_count=SHOTS, seed=7)
    returned = result.returned
    assert returned["levels"].shape == (SHOTS, 3) and returned["pair"][1] == "x"
    for other in (
        pickle.loads(pickle.dumps(result)),
        copy.copy(result),
        copy.deepcopy(result),
        pulse.simulate(pickle.loads(pickle.dumps(program)), levels=2, shots_count=SHOTS, seed=7),
        pulse.simulate(copy.deepcopy(program), levels=2, shots_count=SHOTS, seed=7),
    ):
        _same(returned, other.returned)
        assert other.qudits == result.qudits == (0,)
    # Postselected, the shots that are kept.
    kept = result.postselect(lambda branch: branch.levels[0] == 1)
    rows = result.records[:, 0] == 1
    assert 0 < rows.sum() < SHOTS
    _same(kept.returned, {"n": returned["n"][rows], "levels": returned["levels"][rows],
                          "pair": (returned["pair"][0][rows], "x")})  # fmt: skip
    assert kept.returned["n"].min() == 1


def test_a_value_that_cannot_be_pickled_leaves_the_program_as_it_was():
    held = {"lock": lambda: 1}

    def k(qudit):
        drive(get_drive_line(qudit), square(16, 0.2))
        return held["lock"]

    kernel = pulse.kernel(k)
    assert kernel(Q0) is not None
    program = pulse.compile(kernel, control_system=CS).lower(Q0)
    again = pickle.loads(pickle.dumps(program))
    assert again.qudits == program.qudits == (0,)


def test_every_view_of_the_program_returns():
    def k(qudit, amplitude: float):
        d, r = get_drive_line(qudit), get_readout_line(qudit)
        drive(d, square(16, amplitude))
        sync(d, r)
        a = readout(r, square(64, 0.05))
        sync(d, r)
        drive(d, square(16, amplitude))
        sync(d, r)
        b = readout(r, square(64, 0.05))
        return a, [a, b]

    kernel = pulse.kernel(k)
    compiled = pulse.compile(kernel, control_system=CS)
    small, large = compiled.lower(Q0, 0.02), compiled.lower(Q0, 0.2)
    for program in (small, large, small.generic.bind([0.1])):
        result = pulse.simulate(program, levels=2, shots_count=50, seed=3)
        first, both = result.returned
        np.testing.assert_array_equal(first, result.records[:, 0])
        np.testing.assert_array_equal(both, result.records)
    # The kernel itself, simulated with its arguments.
    result = pulse.simulate(kernel, Q0, 0.2, levels=2, shots_count=50, seed=3)
    np.testing.assert_array_equal(result.returned[1], result.records)
    assert result.returned[1].any()


def test_a_kernel_of_any_placement_returns():
    @pulse.kernel
    def anywhere(qudit: pulse.Qudit):
        d, r = get_drive_line(qudit), get_readout_line(qudit)
        drive(d, square(16, 0.2))
        sync(d, r)
        a = readout(r, square(64, 0.05))
        return {"level": a}

    compiled = pulse.compile(anywhere, control_system=CS)
    for qudit in (Q0, Q1, Q0):
        result = pulse.simulate(compiled.lower(qudit), levels=2, shots_count=40, seed=3)
        assert result.qudits == (qudit.index,)
        np.testing.assert_array_equal(result.returned["level"], result.records[:, 0])
        assert anywhere(qudit)["level"] in (0, 1, 2)


def test_a_kernel_with_a_loop_that_is_left_returns_its_measurements():
    @pulse.kernel(loop_exit="run_out")
    def until_zero(qudit, tries: int):
        d, r = get_drive_line(qudit), get_readout_line(qudit)
        first = readout(r, square(64, 0.05))
        for _ in range(tries):
            drive(d, square(16, 0.2))
            sync(d, r)
            m = readout(r, square(64, 0.05))
            sync(d, r)
            if not m:
                break
        last = readout(r, square(64, 0.05))
        return first, last

    program = pulse.compile(until_zero, control_system=CS).lower(Q0, 3)
    result = pulse.simulate(program, levels=2, shots_count=100, seed=3)
    first, last = result.returned
    np.testing.assert_array_equal(first, result.records[:, 0])
    np.testing.assert_array_equal(last, result.records[:, -1])
    again = pulse.simulate(pickle.loads(pickle.dumps(program)), levels=2, shots_count=100, seed=3)
    np.testing.assert_array_equal(again.returned[1], last)


@pytest.mark.level0
def test_a_program_with_a_loop_that_is_left_holds_no_more_than_its_return():
    def until_zero(qudit, tries: int):
        d, r = get_drive_line(qudit), get_readout_line(qudit)
        first = readout(r, square(64, 0.05))
        for _ in range(tries):
            drive(d, square(16, 0.2))
            sync(d, r)
            m = readout(r, square(64, 0.05))
            sync(d, r)
            if not m:
                break
        return first

    def silent(qudit, tries: int):
        until_zero(qudit, tries)

    for kernel, returns in ((silent, False), (until_zero, True)):
        compiled = pulse.compile(pulse.kernel(kernel, loop_exit="run_out"), control_system=CS)
        program = compiled.lower(Q0, 3)
        result = pulse.simulate(program, levels=2, shots_count=20, seed=3)
        for qudits in (program.qudits, result.qudits):
            if returns:
                assert vars(qudits).keys() == {"returns"}
            else:
                assert type(qudits) is tuple
        # The result's pickle holds no module.
        assert b"run_out" not in pickle.dumps(result)


def test_what_is_returned_stays_with_the_program():
    kernel = pulse.kernel(_kernel('n = 1 if a else 0\n    return {"n": n, "levels": [a, b]}, c'))
    compiled = pulse.compile(kernel, control_system=CS)
    kept = pulse.simulate(compiled.lower(Q0), levels=2, shots_count=50, seed=7)
    held, last = kept.returned
    np.testing.assert_array_equal(held["levels"], kept.records[:, :2])
    np.testing.assert_array_equal(held["n"], kept.records[:, 0])
    np.testing.assert_array_equal(last, kept.records[:, 2])
    # The compiled kernel dropped at once, in one line.
    dropped = pulse.simulate(
        pulse.compile(kernel, control_system=CS).lower(Q0), levels=2, shots_count=50, seed=7
    )
    _same(dropped.returned, kept.returned)
    # A result and a program read from a pickle.
    _same(pickle.loads(pickle.dumps(kept)).returned, kept.returned)
    again = pickle.loads(pickle.dumps(compiled.lower(Q0)))
    _same(pulse.simulate(again, levels=2, shots_count=50, seed=7).returned, kept.returned)
    # After the kernel's specializations are cleared.
    kernel.cache_clear()
    del compiled
    _same(kept.returned, dropped.returned)
    assert kept.returned[0]["levels"].shape == (50, 2)


_FRESH = """
import pickle, sys
import cudaq_pulse as pulse
import numpy as np
from cudaq_pulse.classical import Link
from cudaq_pulse.ops import drive, get_drive_line, get_readout_line, readout, square, sync

Q0 = pulse.quantum_system("transmon_surface17").qudits[0]
CS = pulse.ControlSystem(links={"controller": Link(fixed_ns=4, feedback_ns=8, slots=4)})


@pulse.kernel
def k(qudit):
    d, r = get_drive_line(qudit), get_readout_line(qudit)
    drive(d, square(16, 0.2))
    sync(d, r)
    a = readout(r, square(64, 0.05))
    sync(d, r)
    drive(d, square(16, 0.2))
    sync(d, r)
    b = readout(r, square(64, 0.05))
    n = (1 if a else 0) + (1 if b else 0)
    return {"levels": [a, b], "n": n}, 7


def simulated(program):
    return pulse.simulate(program, levels=2, shots_count=40, seed=7)


def check(result):
    held, seven = result.returned
    assert np.array_equal(held["levels"], result.records), "levels"
    assert np.array_equal(held["n"], result.records.sum(axis=1)), "n"
    assert seven.tolist() == [7] * len(result.records), "number"
"""

_FIRST = (
    _FRESH
    + """
compiled = pulse.compile(k, control_system=CS)
kept = simulated(compiled.lower(Q0))
check(kept)
check(simulated(pulse.compile(k, control_system=CS).lower(Q0)))
check(pickle.loads(pickle.dumps(kept)))
check(simulated(pickle.loads(pickle.dumps(compiled.lower(Q0)))))
k.cache_clear()
del compiled
check(kept)
with open(sys.argv[1], "wb") as file:
    pickle.dump((kept, pulse.compile(k, control_system=CS).lower(Q0)), file)
print("four lines read what the kernel returned")
"""
)

_SECOND = """
import pickle, sys
import cudaq_pulse as pulse
import numpy as np

with open(sys.argv[1], "rb") as file:
    result, program = pickle.load(file)
for read in (result, pulse.simulate(program, levels=2, shots_count=40, seed=7)):
    held, seven = read.returned
    assert np.array_equal(held["levels"], read.records) and seven.tolist() == [7] * 40
    assert np.array_equal(held["n"], read.records.sum(axis=1))
print("a result and a program read in another process return")
"""


@pytest.mark.level0
def test_in_a_fresh_process_and_read_from_a_pickle_in_another(tmp_path):
    import subprocess
    import sys

    file = str(tmp_path / "kept.pickle")
    for script, said in ((_FIRST, "four lines read"), (_SECOND, "in another process return")):
        run = subprocess.run(
            [sys.executable, "-c", script, file], capture_output=True, text=True, timeout=600
        )
        assert run.returncode == 0 and said in run.stdout, run.stderr[-2000:]


def _pair(qudit):
    d, r = get_drive_line(qudit), get_readout_line(qudit)
    drive(d, square(16, 0.2))
    sync(d, r)
    a = readout(r, square(64, 0.05))
    sync(d, r)
    drive(d, square(16, 0.2))
    sync(d, r)
    b = readout(r, square(64, 0.05))
    return {"first": a, "both": [a, b]}


def test_a_program_scheduled_again_for_other_line_delays_returns():
    from tests._handles import with_line_delays

    kernel = pulse.kernel(_pair)
    controllers = [pulse.Controller(drive_lines=[0], readout_lines=[0], max_fine_delay_ns=1.0)]

    def lowered(delays):
        system = pulse.ControlSystem(controllers=with_line_delays(controllers, delays))
        return pulse.compile(kernel, control_system=system).lower(Q0)

    first, again = lowered({("drive", 0): 2.0}), lowered({("drive", 0): 6.0})
    # The second is the first's trace, scheduled again.
    assert again.rescheduled_for_line_delays and not first.rescheduled_for_line_delays
    for program in (first, again, pickle.loads(pickle.dumps(again))):
        result = pulse.simulate(program, levels=2, shots_count=60, seed=5)
        np.testing.assert_array_equal(result.returned["first"], result.records[:, 0])
        np.testing.assert_array_equal(result.returned["both"], result.records)
        assert result.returned["both"].any()


def test_a_program_of_a_quantum_system_at_a_drift_age_returns():
    from cudaq_pulse.quantum_systems.drift import Drift, ParameterDrift

    qs = pulse.quantum_system("transmon_surface17")
    drifting = Drift({q: ParameterDrift() for q in qs.physical_qudits})(qs, 1 * pulse.s)
    qudit = drifting.qudits[0]
    kernel = pulse.kernel(_pair)
    compiled = pulse.compile(kernel, control_system=CS)
    for program in (compiled.lower(qudit), kernel.lower(qudit)):
        result = pulse.simulate(program, levels=2, shots_count=60, seed=5)
        np.testing.assert_array_equal(result.returned["first"], result.records[:, 0])
        np.testing.assert_array_equal(result.returned["both"], result.records)
        again = pickle.loads(pickle.dumps(result))
        np.testing.assert_array_equal(again.returned["both"], result.records)
    called = kernel(qudit)
    assert list(called) == ["first", "both"] and called["first"] == called["both"][0]
