# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The walk that counts, for a simulation's records, how many rounds each
shot started of a loop that is left while the program runs and whether it
left the loop (``runtime._returned.counted``; not part of the result, nor
held by it or by the program).

Each kernel is checked against its own source run as plain Python, once per
distinct record: the readouts give the levels the shot recorded, and the
rounds of every loop are counted as Python runs them.
"""

from __future__ import annotations

import ast
import copy
import dataclasses
import pickle
import re
import sys

import cudaq_pulse as pulse
import numpy as np
import pytest
from cudaq_pulse.classical import Link
from cudaq_pulse.ops import (
    drive,
    get_drive_line,
    get_readout_line,
    readout,
    shift_phase,
    square,
    sync,
)
from cudaq_pulse.runtime._returned import counted

QS = pulse.quantum_system("transmon_surface17")
Q0, Q1 = QS.qudits[0], QS.qudits[1]
CS = pulse.ControlSystem(links={"controller": Link(fixed_ns=4, feedback_ns=8, slots=4)})


def _rounds(result, program):
    found = counted(result, program)
    return None if found is None else found[0]


def _left(result, program):
    found = counted(result, program)
    return None if found is None else found[1]


_HEAD = """
def lines(qudit):
    d, r = get_drive_line(qudit), get_readout_line(qudit)
    return d, r, d.get_calibration(pulse.gates.X90), d.get_calibration(pulse.gates.X), \\
        r.get_calibration(pulse.gates.READOUT)
"""

_PAIR = """
def k(a, b, rounds):
    da, ra, half_a, flip_a, ro_a = lines(a)
    db, rb, half_b, flip_b, ro_b = lines(b)
    for _ in range(rounds):
        drive(da, half_a); drive(db, half_b); sync(da, ra, db, rb)
        m0 = readout(ra, ro_a)
        m1 = readout(rb, ro_b)
        if {condition}:
            break
"""

# Each: the source of a kernel ``k`` (and what it calls), and its arguments
# after the qudits.
SOURCES = {
    "repeat until success": (
        """
def k(qudit, tries):
    d, r, half, flip, ro = lines(qudit)
    for _ in range(tries):
        drive(d, half); sync(d, r)
        m = readout(r, ro); sync(d, r)
        if not m:
            break
""",
        1,
        (5,),
    ),
    "two readouts, a conditional reset, an early exit": (
        """
def k(a, b, rounds):
    da, ra, half_a, flip_a, ro_a = lines(a)
    db, rb, half_b, flip_b, ro_b = lines(b)
    for _ in range(rounds):
        drive(da, half_a); drive(db, half_b); sync(da, ra, db, rb)
        s0 = readout(ra, ro_a)
        s1 = readout(rb, ro_b); sync(da, ra, db, rb)
        if s0:
            drive(da, flip_a)
        sync(da, ra, db, rb)
        if not s1:
            break
""",
        2,
        (3,),
    ),
    "both measurements must be set": (_PAIR.format(condition="m0 and m1"), 2, (4,)),
    "either measurement is set": (_PAIR.format(condition="m0 or m1"), 2, (4,)),
    "nested, the inner loop is left": (
        """
def k(qudit, rounds, tries):
    d, r, half, flip, ro = lines(qudit)
    for _ in range(rounds):
        drive(d, half); sync(d, r)
        for _ in range(tries):
            m = readout(r, ro); sync(d, r)
            if not m:
                break
            drive(d, flip); sync(d, r)
""",
        1,
        (3, 3),
    ),
    "a readout under an if in the round": (
        """
def k(qudit, tries):
    d, r, half, flip, ro = lines(qudit)
    for _ in range(tries):
        drive(d, half); sync(d, r)
        s = readout(r, ro); sync(d, r)
        if s:
            drive(d, half); sync(d, r)
            again = readout(r, ro); sync(d, r)
        if not s:
            break
""",
        1,
        (3,),
    ),
    "two loops side by side": (
        """
def reset(qudit, tries):
    d, r, half, flip, ro = lines(qudit)
    drive(d, half); sync(d, r)
    for _ in range(tries):
        m = readout(r, ro); sync(d, r)
        if not m:
            break
        drive(d, half); sync(d, r)

def k(a, b, tries):
    reset(a, tries)
    reset(b, tries)
""",
        2,
        (3,),
    ),
    "a loop in a kernel called twice": (
        """
def reset(qudit, tries):
    d, r, half, flip, ro = lines(qudit)
    for _ in range(tries):
        drive(d, half); sync(d, r)
        m = readout(r, ro); sync(d, r)
        if not m:
            break

def k(qudit, tries):
    reset(qudit, tries)
    d, r, half, flip, ro = lines(qudit)
    drive(d, half); sync(d, r)
    reset(qudit, tries)
""",
        1,
        (3,),
    ),
    "three loops deep, the two inner ones left": (
        """
def k(qudit, rounds, tries):
    d, r, half, flip, ro = lines(qudit)
    for _ in range(rounds):
        for _ in range(tries):
            drive(d, half); sync(d, r)
            for _ in range(tries):
                m = readout(r, ro); sync(d, r)
                if not m:
                    break
                drive(d, half); sync(d, r)
            n = readout(r, ro); sync(d, r)
            if n:
                break
""",
        1,
        (2, 3),
    ),
    "left as a round begins, on the round before": (
        """
def k(qudit, tries):
    d, r, half, flip, ro = lines(qudit)
    drive(d, half); sync(d, r)
    m = readout(r, ro); sync(d, r)
    for _ in range(tries):
        if not m:
            break
        drive(d, half); sync(d, r)
        m = readout(r, ro); sync(d, r)
""",
        1,
        (3,),
    ),
    "a left loop around a left loop": (
        """
def k(qudit, rounds, tries):
    d, r, half, flip, ro = lines(qudit)
    for _ in range(rounds):
        drive(d, half); sync(d, r)
        for _ in range(tries):
            m = readout(r, ro); sync(d, r)
            if not m:
                break
            drive(d, half); sync(d, r)
        drive(d, half); sync(d, r)
        done = readout(r, ro); sync(d, r)
        if done:
            break
""",
        1,
        (2, 2),
    ),
}

_AT_LEVEL_0 = {"repeat until success", "two loops side by side", "nested, the inner loop is left"}


def _sites(source):
    """The readouts and the loops with a ``break`` of their own that
    ``k`` of *source* reaches, each as the lines of the calls down to it,
    in program order: the kernel's numbers of them."""
    tree = ast.parse(source)
    functions = {f.name: f for f in tree.body if isinstance(f, ast.FunctionDef)}
    readouts, loops = [], []

    def own_break(node):
        stack = list(node.body)
        while stack:
            item = stack.pop()
            if isinstance(item, ast.Break):
                return True
            if not isinstance(item, ast.For):
                stack.extend(ast.iter_child_nodes(item))
        return False

    def walk(node, chain):
        for item in ast.iter_child_nodes(node):
            if isinstance(item, ast.For) and own_break(item):
                loops.append((*chain, item.lineno))
            if isinstance(item, ast.Call) and isinstance(item.func, ast.Name):
                if item.func.id == "readout":
                    readouts.append((*chain, item.lineno))
                elif item.func.id in functions and item.func.id != "lines":
                    walk(functions[item.func.id], (*chain, item.lineno))
            walk(item, chain)

    walk(functions["k"], ())
    return sorted(readouts), sorted(loops)


class _Line:
    def get_calibration(self, gate):
        return gate


def _as_python(source, arguments, level_of):
    """Run ``k`` of *source* as Python, each readout returning
    ``level_of(readout number, iteration)``. Returns the readouts it took,
    as (number, iteration), and per (number of a loop with a break,
    iteration around it) the rounds it started and whether it was left."""
    readouts, loops = _sites(source)
    code = compile(source, "<kernel>", "exec")
    indices: list[int] = []
    taken: list[tuple[int, tuple[int, ...]]] = []
    counted: dict[tuple[int, tuple[int, ...]], tuple[int, bool]] = {}

    def chain():
        frame, lines = sys._getframe(2), []
        while frame is not None and frame.f_code.co_filename == "<kernel>":
            if frame.f_code.co_name != "<module>":
                lines.append(frame.f_lineno)
            frame = frame.f_back
        return tuple(reversed(lines))

    def rounds(count):
        where = chain()
        around = tuple(indices)
        depth = len(indices)

        def run():
            started, exhausted = 0, False
            try:
                for index in range(count):
                    indices[depth:] = [index]
                    started += 1
                    yield index
                exhausted = True
            finally:
                del indices[depth:]
                if where in loops:
                    counted[(loops.index(where), around)] = (started, not exhausted)

        return run()

    def readout(line, pulse_):
        key = (readouts.index(chain()), tuple(indices))
        taken.append(key)
        return level_of(*key)

    scope = {
        "get_drive_line": lambda q: _Line(),
        "get_readout_line": lambda q: _Line(),
        "drive": lambda *a: None,
        "sync": lambda *a: None,
        "readout": readout,
        "pulse": pulse,
        "range": rounds,
    }
    exec(code, scope)
    scope["k"](*arguments)
    return taken, counted


def _program(source, qudits, values):
    scope = dict(vars(pulse.ops)) | {"pulse": pulse}
    exec(_HEAD + source, scope)
    kernel = pulse.kernel(scope["k"], loop_exit="run_out")
    return pulse.compile(kernel, control_system=CS).lower(*[Q0, Q1][:qudits], *values)


def _loops(program):
    """(budget, the rounds of the loops around it) of each loop of *program*
    that is left when it runs, in program order."""
    return [(budget, tuple(around)) for budget, around in program._module.left_loops()]


def _expected(source, qudits, values, result, program):
    """``records``, ``rounds`` and ``left`` of *result* as the source run as
    Python gives them, for every shot."""
    records = np.asarray(result.records)
    column = {(m.readout, m.iteration): c for c, m in enumerate(result.measurements)}
    rows = -np.ones_like(records)
    rounds = {n: np.zeros_like(a) for n, a in _rounds(result, program).items()}
    left = {n: np.zeros_like(a) for n, a in _left(result, program).items()}
    for row in {tuple(r) for r in records.tolist()}:
        shots = np.nonzero((records == row).all(axis=1))[0]

        def level_of(number, iteration, row=row):
            level = row[column[(number, iteration)]]
            assert level >= 0, (number, iteration, row)
            return level

        taken, counted = _as_python(_HEAD + source, [None] * qudits + list(values), level_of)
        for key in taken:
            rows[shots, column[key]] = row[column[key]]
        for (number, around), (started, was_left) in counted.items():
            rounds[number][(shots, *around)] = started
            left[number][(shots, *around)] = was_left
    return rows, rounds, left


@pytest.mark.parametrize(
    "name",
    [pytest.param(n, marks=pytest.mark.level0) if n in _AT_LEVEL_0 else n for n in SOURCES],
)
def test_every_shot_reads_what_python_counts(name):
    source, qudits, values = SOURCES[name]
    program = _program(source, qudits, values)
    result = pulse.simulate(program, levels=2, shots_count=400, seed=11)
    _, loops = _sites(_HEAD + source)
    assert list(_rounds(result, program)) == list(_left(result, program)) == list(range(len(loops)))
    assert len(_loops(program)) == len(loops)
    rows, rounds, left = _expected(source, qudits, values, result, program)
    records = result.records
    assert len({tuple(r) for r in records.tolist()}) > 2
    np.testing.assert_array_equal(records, rows)
    for number, (budget, around) in enumerate(_loops(program)):
        assert _rounds(result, program)[number].shape == (400, *around)
        assert (
            _rounds(result, program)[number].dtype == np.int64
            and _left(result, program)[number].dtype == np.bool_
        )
        np.testing.assert_array_equal(_rounds(result, program)[number], rounds[number])
        np.testing.assert_array_equal(_left(result, program)[number], left[number])
        assert _rounds(result, program)[number].max() <= budget
    # The lines of NumPy the guide gives for where a level is held.
    assert (records != -1).dtype == np.bool_ and (records != -1).shape == records.shape
    masked = np.ma.masked_equal(records, -1)
    assert isinstance(masked, np.ma.MaskedArray) and masked.dtype == np.int64
    np.testing.assert_array_equal(masked.filled(-1), records)
    for shot in range(0, 400, 37):
        row = records[shot]
        assert row[row != -1].tolist() == [level for level in rows[shot].tolist() if level != -1]


def test_the_rounds_of_a_loop_with_a_readout_in_every_round_are_its_recorded_rounds():
    source, qudits, values = SOURCES["repeat until success"]
    program = _program(source, qudits, values)
    result = pulse.simulate(program, levels=2, shots_count=500, seed=3)
    rounds, left = _rounds(result, program)[0], _left(result, program)[0]
    budget = values[0]
    np.testing.assert_array_equal((result.records != -1), np.arange(budget) < rounds[:, None])
    np.testing.assert_array_equal((result.records != -1).sum(axis=1), rounds)
    # Left on a 0; a shot that ran out of budget read 1 in its last round.
    last = result.records[np.arange(500), rounds - 1]
    np.testing.assert_array_equal(left, last == 0)
    assert rounds.min() == 1 and rounds.max() == budget and not left.all() and left.any()
    # The mean over the shots that took a round's readout, not over the fill.
    assert (
        np.ma.masked_equal(result.records, -1).mean(axis=0).min()
        >= 0
        > result.records.mean(axis=0).min()
    )


@pytest.mark.parametrize("cut", ("start", "end"))
def test_a_window_that_ends_in_a_round_counts_the_rounds_it_shows(cut):
    """A simulation whose window ends inside a left loop: a round counts as
    started only where the readout that decides it is in the window."""
    source, qudits, values = SOURCES["repeat until success"]
    program = _program(source, qudits, values)
    budget = values[0]
    full = pulse.simulate(program, levels=2, shots_count=50, seed=3)
    edges = sorted({getattr(m, f"{cut}_ns") for m in full.measurements})
    for t_end in [max(0.5, e + d) for e in edges for d in (-1.0, 0.0, 1.0)]:
        result = pulse.simulate(program, levels=2, shots_count=200, seed=11, t_end=t_end)
        rounds, left = counted(result, program)
        for row, started, gone in zip(
            np.asarray(result.records).tolist(), rounds[0], left[0], strict=True
        ):
            row += [-1] * (budget - len(row))
            n = 1 + next((i for i, level in enumerate(row[: budget - 1]) if level != 1), budget - 1)
            assert (started, gone) == (n, row[n - 1] == 0), (t_end, row)


@pytest.mark.level0
def test_two_loops_side_by_side_are_counted_apart():
    source, qudits, values = SOURCES["two loops side by side"]
    program = _program(source, qudits, values)
    result = pulse.simulate(program, levels=2, shots_count=400, seed=5)
    records = result.records
    of = [[c for c, m in enumerate(result.measurements) if m.readout == n] for n in (0, 1)]
    assert all(len(columns) == values[0] for columns in of)
    for number in (0, 1):
        np.testing.assert_array_equal(
            _rounds(result, program)[number], (records[:, of[number]] != -1).sum(axis=1)
        )
    assert (_rounds(result, program)[0] != _rounds(result, program)[1]).any()


_TWICE = """
def reset(qudit, tries):
    d, r, half, flip, ro = lines(qudit)
    drive(d, half); sync(d, r)
    for _ in range(tries):
        m = readout(r, ro); sync(d, r)
        if not m:
            break
        drive(d, half); sync(d, r)

def k(a, b, tries):
    reset(a, tries)
    d, r, half, flip, ro = lines(b)
    for _ in range(2):
        drive(d, half)
    reset(b, tries + 1)
"""


@pytest.mark.level0
def test_a_loop_in_a_kernel_called_twice_is_two_loops_in_program_order():
    program = _program(_TWICE, 2, (2,))
    assert _loops(program) == [(2, ()), (3, ())]
    result = pulse.simulate(program, levels=2, shots_count=300, seed=2)
    assert list(_rounds(result, program)) == [0, 1] == list(_left(result, program))
    assert _rounds(result, program)[1].max() == 3 and _rounds(result, program)[0].max() == 2


def test_the_rounds_around_a_loop_are_listed_outermost_first():
    # Unequal rounds, so that the order of the loops around a loop shows.
    source, qudits, values = SOURCES["three loops deep, the two inner ones left"]
    assert values == (2, 3)
    program = _program(source, qudits, values)
    assert _loops(program) == [(3, (2,)), (3, (2, 3))]
    result = pulse.simulate(program, levels=2, shots_count=50, seed=4)
    assert _rounds(result, program)[1].shape == _left(result, program)[1].shape == (50, 2, 3)
    assert type(program.qudits) is tuple and type(result.qudits) is tuple


def test_loops_are_numbered_as_the_program_comes_to_them():
    source = """
def k(qudit, rounds, tries):
    d, r, half, flip, ro = lines(qudit)
    for _ in range(rounds):
        drive(d, half); sync(d, r)
        for _ in range(tries):
            m = readout(r, ro); sync(d, r)
            if not m:
                break
            drive(d, half); sync(d, r)
        done = readout(r, ro); sync(d, r)
        if done:
            break
    for _ in range(rounds):
        for _ in range(2):
            drive(d, half)
        sync(d, r)
        last = readout(r, ro); sync(d, r)
        if not last:
            break
"""
    program = _program(source, 1, (2, 3))
    assert _loops(program) == [(2, ()), (3, (2,)), (2, ())]
    result = pulse.simulate(program, levels=2, shots_count=60, seed=2)
    assert list(_rounds(result, program)) == [0, 1, 2]
    assert _rounds(result, program)[1].shape == (60, 2) and _rounds(result, program)[0].shape == (
        60,
    )


def test_a_result_reads_only_its_own_names():
    source, qudits, values = SOURCES["repeat until success"]
    program = _program(source, qudits, values)
    result = pulse.simulate(program, levels=2, shots_count=20, seed=3)
    for name in ("round", "rounds", "left", "recorded", "masked", "shot", "__setstate__"):
        with pytest.raises(AttributeError, match=name):
            getattr(result, name)
    assert isinstance(vars(pulse.SimulationResult)["returned"], property)
    with pytest.raises(AttributeError):
        result.returned = None
    assert "__getattr__" not in vars(pulse.SimulationResult)


def _written_out(pre, go_on, post, budget):
    """*budget* rounds of ``pre; if not go_on: break; post`` as nested ifs."""
    lines = ["def k(qudit):", "    d, r, half, flip, ro = lines(qudit)"]
    for depth in range(budget):
        pad = "    " * (depth + 1)
        lines += [pad + line for line in pre]
        if depth + 1 < budget or post:
            lines.append(f"{pad}if {go_on}:")
            lines += [pad + "    " + line for line in post] or [pad + "    pass"]
    return "\n".join(lines) + "\n"


def _kept(pre, condition, post):
    lines = ["def k(qudit, tries):", "    d, r, half, flip, ro = lines(qudit)"]
    lines.append("    for _ in range(tries):")
    lines += ["        " + line for line in pre]
    lines += [f"        if {condition}:", "            break"]
    lines += ["        " + line for line in post]
    return "\n".join(lines) + "\n"


ROUNDS = {
    "read, leave on 0, flip": (
        ["m = readout(r, ro); sync(d, r)"],
        "not m",
        ["drive(d, flip); sync(d, r)"],
        "m",
    ),
    "drive, read, leave on 0": (
        ["drive(d, half); sync(d, r)", "m = readout(r, ro); sync(d, r)"],
        "not m",
        [],
        "m",
    ),
    "two readouts, leave on the second": (
        [
            "drive(d, half); sync(d, r)",
            "a = readout(r, ro); sync(d, r)",
            "drive(d, half); sync(d, r)",
            "b = readout(r, ro); sync(d, r)",
        ],
        "b",
        ["drive(d, half); sync(d, r)"],
        "not b",
    ),
}


# Level 0 runs the first 3; the others each catch a fault the cover misses.
@pytest.mark.each_value(
    keep=[
        "read, leave on 0, flip-2",
        "drive, read, leave on 0-2",
        "two readouts, leave on the second-2",
        "drive, read, leave on 0-1",
    ]
)
@pytest.mark.parametrize("budget", [1, pytest.param(2, marks=pytest.mark.level0), 3, 4])
@pytest.mark.parametrize("name", list(ROUNDS))
def test_a_kept_loop_counts_the_depth_its_rounds_written_out_reach(name, budget):
    pre, condition, post, go_on = ROUNDS[name]
    kept = _program(_kept(pre, condition, post), 1, (budget,))
    flat = _program(_written_out(pre, go_on, post, budget), 1, ())
    one = pulse.simulate(kept, levels=2, shots_count=300, seed=4)
    other = pulse.simulate(flat, levels=2, shots_count=300, seed=4)
    # The same records: the kept loop's readout k of round i is the
    # written-out program's readout i * (readouts of a round) + k.
    a_round = sum("readout(" in line for line in pre)
    order = [m.readout + a_round * m.iteration[0] for m in one.measurements]
    assert sorted(order) == [m.readout for m in other.measurements] == list(range(len(order)))
    theirs = np.asarray(other.records)[:, order]
    assert sorted(map(tuple, one.records.tolist())) == sorted(map(tuple, theirs.tolist()))
    kept_branches = {b.levels: b.probability for b in one.branches}
    flat_branches = {tuple(b.levels[i] for i in order): b.probability for b in other.branches}
    assert kept_branches.keys() == flat_branches.keys()
    for levels, probability in kept_branches.items():
        assert probability == pytest.approx(flat_branches[levels], abs=1e-9)
    assert _rounds(other, flat) == {} and _left(other, flat) == {}
    # The depth a shot reached: the rounds whose first readout it took.
    depth = (one.records.reshape(300, budget, a_round)[:, :, 0] != -1).sum(axis=1)
    np.testing.assert_array_equal(_rounds(one, kept)[0], depth)
    assert _rounds(one, kept)[0].min() >= 1 and _rounds(one, kept)[0].max() <= budget
    # Left: the shot's last round met the condition.
    last = one.records.reshape(300, budget, a_round)[np.arange(300), depth - 1, a_round - 1]
    np.testing.assert_array_equal(_left(one, kept)[0], last == (1 if condition == "b" else 0))


# A loop that is left, whose round leaves on what an earlier branch gave
# (``m`` read again in the arm of an ``if m:``), and a readout after the loop
# that the kernel returns.
_READ_AGAIN_KEPT = """
def k(qudit, tries):
    d, r, half, flip, ro = lines(qudit)
    for _ in range(tries):
        drive(d, half); sync(d, r)
        m = readout(r, ro); sync(d, r)
        if m:
            drive(d, half); sync(d, r)
            m = readout(r, ro); sync(d, r)
        if not m:
            break
    drive(d, half); sync(d, r)
    last = readout(r, ro)
    return last
"""

# The same three rounds, written out by hand.
_READ_AGAIN_WRITTEN_OUT = """
def k(qudit):
    d, r, half, flip, ro = lines(qudit)
    drive(d, half); sync(d, r)
    m = readout(r, ro); sync(d, r)
    if m:
        drive(d, half); sync(d, r)
        m = readout(r, ro); sync(d, r)
    if m:
        drive(d, half); sync(d, r)
        m = readout(r, ro); sync(d, r)
        if m:
            drive(d, half); sync(d, r)
            m = readout(r, ro); sync(d, r)
        if m:
            drive(d, half); sync(d, r)
            m = readout(r, ro); sync(d, r)
            if m:
                drive(d, half); sync(d, r)
                m = readout(r, ro); sync(d, r)
    drive(d, half); sync(d, r)
    last = readout(r, ro)
    return last
"""


def test_a_loop_left_on_what_an_earlier_branch_gave_counts_its_rounds_written_out():
    kept = _program(_READ_AGAIN_KEPT, 1, (3,))
    flat = _program(_READ_AGAIN_WRITTEN_OUT, 1, ())
    one = pulse.simulate(kept, levels=2, shots_count=400, seed=5)
    other = pulse.simulate(flat, levels=2, shots_count=400, seed=5)
    # The kept loop's readout k of round i is the written-out program's
    # readout 2 i + k; the readout after the loop is its seventh.
    order = [6 if m.readout == 2 else 2 * m.iteration[0] + m.readout for m in one.measurements]
    assert sorted(order) == [m.readout for m in other.measurements] == list(range(7))
    flat_records = np.asarray(other.records)
    kept_branches = {b.levels: b.probability for b in one.branches}
    flat_branches = {tuple(b.levels[i] for i in order): b.probability for b in other.branches}
    assert kept_branches.keys() == flat_branches.keys() and len(kept_branches) > 4
    for levels, probability in kept_branches.items():
        assert probability == pytest.approx(flat_branches[levels], abs=1e-9)
    # The rounds, by hand from the written-out records: round i reads a
    # (readout 2 i), then b (2 i + 1) where a is 1; it goes on where what it
    # read last is 1. A round is started where its first readout was taken.
    first, again = flat_records[:, [0, 2, 4]], flat_records[:, [1, 3, 5]]
    started = (first != -1).sum(axis=1)
    gave = np.where(first == 1, again, first)[np.arange(400), started - 1]
    assert set(started.tolist()) == {1, 2, 3}
    rows = sorted(
        zip(
            _rounds(one, kept)[0].tolist(),
            _left(one, kept)[0].tolist(),
            one.returned.tolist(),
            map(tuple, np.asarray(one.records)[:, np.argsort(order)].tolist()),
            strict=True,
        )
    )
    by_hand = sorted(
        zip(
            started.tolist(),
            (gave == 0).tolist(),
            other.returned.tolist(),
            map(tuple, flat_records[:, sorted(order)].tolist()),
            strict=True,
        )
    )
    assert rows == by_hand
    np.testing.assert_array_equal(other.returned, flat_records[:, 6])


def _same(one, other, program, again=None):
    again = program if again is None else again
    assert list(_rounds(one, program)) == list(_rounds(other, again))
    assert list(_left(one, program)) == list(_left(other, again))
    for key in _rounds(one, program):
        np.testing.assert_array_equal(_rounds(one, program)[key], _rounds(other, again)[key])
        np.testing.assert_array_equal(_left(one, program)[key], _left(other, again)[key])
    np.testing.assert_array_equal(one.records, other.records)


@pytest.mark.level0
def test_a_result_pickled_or_copied_reads_the_same():
    program = _program(_TWICE, 2, (2,))
    result = pulse.simulate(program, levels=2, shots_count=200, seed=8)
    unread = pickle.loads(pickle.dumps(result))
    assert not vars(result).keys() - {f.name for f in dataclasses.fields(result)}
    rounds = _rounds(result, program)
    assert list(rounds) == [0, 1]
    assert not vars(result).keys() - {f.name for f in dataclasses.fields(result)}
    for other in (
        unread,
        pickle.loads(pickle.dumps(result)),
        copy.copy(result),
        copy.deepcopy(result),
    ):
        _same(result, other, program)
        assert other.qudits == result.qudits == (0, 1)
    # A result whose records are replaced is counted again.
    result.records = result.records[:10]
    assert _rounds(result, program)[0].shape == (10,)
    np.testing.assert_array_equal(_rounds(result, program)[0], rounds[0][:10])


def test_postselect_keeps_the_rounds_of_the_kept_shots():
    source, qudits, values = SOURCES["repeat until success"]
    program = _program(source, qudits, values)
    result = pulse.simulate(program, levels=2, shots_count=400, seed=6)
    kept = result.postselect(lambda branch: branch.levels[0] == 1)
    rows = np.asarray(result.records)[:, 0] == 1
    assert 0 < len(kept.records) == rows.sum() < 400
    np.testing.assert_array_equal(_rounds(kept, program)[0], _rounds(result, program)[0][rows])
    np.testing.assert_array_equal(_left(kept, program)[0], _left(result, program)[0][rows])
    np.testing.assert_array_equal((kept.records != -1), (result.records != -1)[rows])
    assert _rounds(kept, program)[0].min() == 2


@pytest.mark.level0
def test_a_program_without_such_a_loop_has_no_rounds():
    @pulse.kernel
    def plain(qudit):
        d, r = get_drive_line(qudit), get_readout_line(qudit)
        for _ in range(3):
            drive(d, square(16, 0.1))
        sync(d, r)
        m = readout(r, square(64, 0.05))
        sync(d, r)
        if m:
            again = readout(r, square(64, 0.05))  # noqa: F841

    program = pulse.compile(plain, control_system=CS).lower(Q0)
    assert _loops(program) == [] and type(program.qudits) is tuple
    result = pulse.simulate(program, levels=2, shots_count=100, seed=1)
    assert type(result.qudits) is tuple and result.returned is None
    assert _rounds(result, program) == {} and _left(result, program) == {}
    assert not (result.records != -1).all() and (result.records != -1)[:, 0].all()
    # Without shots there are no records, and nothing to count.
    exact = pulse.simulate(program, levels=2)
    assert exact.records is None
    assert (
        _rounds(exact, program) is None and _left(exact, program) is None and exact.returned is None
    )
    # A kernel that says loop_exit= and leaves no loop is such a program.
    said = pulse.compile(pulse.kernel(plain.__wrapped__, loop_exit="run_out"), control_system=CS)
    lowered = said.lower(Q0)
    assert _loops(lowered) == [] and type(lowered.qudits) is tuple
    assert _rounds(pulse.simulate(lowered, levels=2, shots_count=10, seed=1), lowered) == {}


def test_without_shots_a_program_with_such_a_loop_reads_none():
    source, qudits, values = SOURCES["repeat until success"]
    program = _program(source, qudits, values)
    exact = pulse.simulate(program, levels=2)
    assert (
        exact.records is None and _rounds(exact, program) is None and _left(exact, program) is None
    )


def test_a_program_read_from_a_pickle_counts_its_loops():
    program = _program(_TWICE, 2, (2,))
    again = pickle.loads(pickle.dumps(program))
    assert _loops(again) == _loops(program) and again.qudits == program.qudits == (0, 1)
    one = pulse.simulate(program, levels=2, shots_count=100, seed=8)
    other = pulse.simulate(again, levels=2, shots_count=100, seed=8)
    _same(one, other, program, again)


def test_every_view_of_the_program_counts_its_loops():
    source = """
def k(qudit, amplitude: float, tries):
    d, r, half, flip, ro = lines(qudit)
    for _ in range(tries):
        drive(d, square(16, amplitude)); sync(d, r)
        m = readout(r, ro); sync(d, r)
        if not m:
            break
"""
    scope = dict(vars(pulse.ops)) | {"pulse": pulse}
    exec(_HEAD + source, scope)
    kernel = pulse.kernel(scope["k"], loop_exit="run_out")
    compiled = pulse.compile(kernel, control_system=CS)
    small, large = compiled.lower(Q0, 0.02, 3), compiled.lower(Q0, 0.3, 3)
    assert _loops(small) == _loops(large) == _loops(small.generic) == [(3, ())]
    for program in (small, large, small.generic.bind([0.1])):
        result = pulse.simulate(program, levels=2, shots_count=200, seed=3)
        np.testing.assert_array_equal(
            _rounds(result, program)[0], (result.records != -1).sum(axis=1)
        )
    # The kernel itself, simulated with its arguments.
    result = pulse.simulate(kernel, Q0, 0.3, 3, levels=2, shots_count=50, seed=3)
    assert _rounds(result, large)[0].shape == (50,)


def _with_second_bit(text, after):
    """*text* with its loop carrying one more i1, unchanged from round to
    round, placed after the loop's bit (the last value it carries) or before
    it."""
    lines = text.splitlines()
    (at,) = [i for i, line in enumerate(lines) if " = scf.for " in line]
    found = re.fullmatch(
        r"( *)(%\w+):(\d+) = (scf\.for .*) iter_args\((.*)\) -> \((.*)\) \{", lines[at]
    )
    assert found, lines[at]
    pad, name, count, head, carried, types = found.groups()
    carried, types = carried.split(", "), types.split(", ")
    assert types[-1] == "i1" and carried[-1].endswith("= %false")
    place = len(carried) if after else len(carried) - 1
    carried.insert(place, "%second = %true")
    types.insert(place, "i1")
    lines[at] = (
        f"{pad}{name}:{int(count) + 1} = {head} iter_args({', '.join(carried)})"
        f" -> ({', '.join(types)}) {{"
    )
    # The loop's own yield: the last line of its body.
    end = next(i for i in range(at + 1, len(lines)) if lines[i].startswith(pad + "}"))
    found = re.fullmatch(r"( *scf\.yield )(.*) : (.*)", lines[end - 1])
    assert found, lines[end - 1]
    yielded, yielded_types = found.group(2).split(", "), found.group(3).split(", ")
    yielded.insert(place, "%second")
    yielded_types.insert(place, "i1")
    lines[end - 1] = f"{found.group(1)}{', '.join(yielded)} : {', '.join(yielded_types)}"
    assert f"{name}#" not in text  # nothing reads the loop's results
    return "\n".join(lines) + "\n"


def test_a_second_carried_bit_beside_the_loops_bit_is_not_counted():
    # A program another compiler wrote may carry more than one i1 through a
    # loop that is left: only the one its round's guard tests is its bit.
    from tests.test_load import _as_written_elsewhere

    source, qudits, values = SOURCES["repeat until success"]
    program = _program(source, qudits, values)
    text, index, _ = _as_written_elsewhere(program)
    one = pulse.simulate(program, levels=2, shots_count=300, seed=11)
    _, rounds, left = _expected(source, qudits, values, one, program)
    assert rounds[0].min() == 1 and rounds[0].max() == values[0] and 0 < left[0].sum() < 300
    for after in (True, False):
        loaded = pulse.load(
            _with_second_bit(text, after),
            entry="main",
            qudits=[QS.qudits[i] for i in index],
            control_system=CS,
        )
        assert _loops(loaded) == [(values[0], ())]
        other = pulse.simulate(loaded, levels=2, shots_count=300, seed=11)
        _same(one, other, program, loaded)
        np.testing.assert_array_equal(_rounds(other, loaded)[0], rounds[0])
        np.testing.assert_array_equal(_left(other, loaded)[0], left[0])


def test_a_tone_change_not_affine_in_the_float_arguments_is_passed_over():
    # Counting needs no tone state: a phase change of a tone by a product of
    # float arguments, which the walk cannot evaluate, moves no readout.
    @pulse.kernel(loop_exit="run_out")
    def turned(qudit, a: float, b: float, tries: int):
        d = get_drive_line(qudit)
        r = get_readout_line(qudit)
        for _ in range(tries):
            shift_phase(d.tone, a * b * 10.0)
            drive(d, square(16, 0.2))
            sync(d, r)
            m = readout(r, square(64, 0.05))
            sync(d, r)
            if not m:
                break

    program = pulse.compile(turned, control_system=CS).lower(Q0, 0.3, 0.7, 3)
    bound = program.generic.bind([0.3, 0.7])
    for view, simulated in ((program, program), (bound, bound), (program.generic, bound)):
        assert _loops(view) == [(3, ())]
        result = pulse.simulate(simulated, levels=2, shots_count=200, seed=4)
        rounds = _rounds(result, view)[0]
        np.testing.assert_array_equal(rounds, (result.records != -1).sum(axis=1))
        assert rounds.min() == 1 and rounds.max() == 3
        last = result.records[np.arange(200), rounds - 1]
        np.testing.assert_array_equal(_left(result, view)[0], last == 0)


def test_a_kernel_of_any_placement_counts_its_loops():
    @pulse.kernel(loop_exit="run_out")
    def anywhere(qudit: pulse.Qudit, tries: int):
        d = get_drive_line(qudit)
        r = get_readout_line(qudit)
        for _ in range(tries):
            drive(d, square(16, 0.2))
            sync(d, r)
            m = readout(r, square(64, 0.05))
            sync(d, r)
            if not m:
                break

    compiled = pulse.compile(anywhere, control_system=CS)
    for qudit in (Q0, Q1, Q0):
        program = compiled.lower(qudit, 3)
        assert _loops(program) == [(3, ())]
        result = pulse.simulate(program, levels=2, shots_count=100, seed=3)
        assert result.qudits == (qudit.index,)
        np.testing.assert_array_equal(
            _rounds(result, program)[0], (result.records != -1).sum(axis=1)
        )


def test_the_rounds_of_a_program_with_classical_calls_are_refused_by_name():
    @pulse.classical(max_latency_ns=200, link="controller")
    def note(syndrome: pulse.Bits) -> bool:
        return bool(syndrome[0])

    @pulse.kernel(loop_exit="run_out")
    def noted(qudit, tries: int):
        d = get_drive_line(qudit)
        r = get_readout_line(qudit)
        for _ in range(tries):
            drive(d, square(16, 0.2))
            sync(d, r)
            m = readout(r, square(64, 0.05))
            sync(d, r)
            if not m:
                break
        after = readout(r, square(64, 0.05))
        note.submit([after])

    program = pulse.compile(noted, control_system=CS).lower(Q0, 2)
    assert _loops(program) == [(2, ())]
    result = pulse.simulate(program, levels=2, shots_count=20, seed=3)
    assert (result.records != -1).shape == result.records.shape
    with pytest.raises(pulse.UnsupportedError, match="calls classical functions"):
        _ = _rounds(result, program)
    with pytest.raises(pulse.UnsupportedError, match="calls classical functions"):
        _ = _left(result, program)


def test_a_walk_that_stops_is_an_execution_error():
    source, qudits, values = SOURCES["repeat until success"]
    program = _program(source, qudits, values)
    result = pulse.simulate(program, levels=2, shots_count=20, seed=3)

    class Stopped:
        def left_loops(self):
            return [(values[0], [])]

        def left_rounds(self, path):
            raise RuntimeError("the walk stopped at an operation")

    class Walked:
        _module = Stopped()

    with pytest.raises(pulse.ExecutionError, match="cannot be counted.*the walk stopped"):
        _ = _rounds(result, Walked())


def test_reading_the_rounds_does_not_change_what_a_simulation_returns():
    source, qudits, values = SOURCES["two readouts, a conditional reset, an early exit"]
    program = _program(source, qudits, values)
    one = pulse.simulate(program, levels=2, shots_count=100, seed=12)
    assert _rounds(one, program)[0].shape == (100,)
    other = pulse.simulate(program, levels=2, shots_count=100, seed=12)
    np.testing.assert_array_equal(one.records, other.records)
    np.testing.assert_array_equal(one.density_matrix, other.density_matrix)
    assert one.measurements == other.measurements and one.branches == other.branches
