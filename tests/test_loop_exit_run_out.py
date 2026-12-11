# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``loop_exit="run_out"``: a loop that is left while the program runs, on a
control system that cannot leave a counted loop early, runs its whole
budget. Once it is left, the rounds that remain do nothing and take the
time they would have taken: the program always lasts as long.
"""

from __future__ import annotations

import dataclasses
import pickle

import cudaq_pulse as pulse
import numpy as np
import pytest
from cudaq_pulse.classical import Link
from cudaq_pulse.kernel.bytecode_bridge import _trace_kernel_with_builder
from cudaq_pulse.kernel.ir_builder import CompilationError, PythonIRBuilder
from cudaq_pulse.ops import (
    drive,
    get_drive_line,
    get_readout_line,
    readout,
    square,
    sync,
    wait,
)

QS = pulse.quantum_system("transmon_surface17")
Q0 = QS.qudits[0]
CS = pulse.ControlSystem(links={"controller": Link(fixed_ns=4, feedback_ns=8, slots=4)})


@pulse.classical(max_latency_ns=200, link="controller")
def stop(syndrome: pulse.Bits) -> bool:
    return bool(syndrome[0])


@pulse.classical(max_latency_ns=200, link="controller")
def released() -> bool:
    return False


@pulse.kernel(loop_exit="run_out")
def prepare_until_heralded(qudit, tries: int):
    d = get_drive_line(qudit)
    r = get_readout_line(qudit)
    half = d.get_calibration(pulse.gates.X90)
    ro = r.get_calibration(pulse.gates.READOUT)
    for _ in range(tries):
        drive(d, half)
        sync(d, r)
        herald = readout(r, ro)
        sync(d, r)
        if not herald:
            break


@pulse.kernel(loop_exit="run_out")
def reset_until_zero(qudit, tries: int):
    d = get_drive_line(qudit)
    r = get_readout_line(qudit)
    flip = d.get_calibration(pulse.gates.X)
    ro = r.get_calibration(pulse.gates.READOUT)
    for _ in range(tries):
        m = readout(r, ro)
        sync(d, r)
        if not m:
            break
        drive(d, flip)
        sync(d, r)


@pulse.kernel(loop_exit="run_out")
def rounds_until_released(qudit, budget: int):
    d = get_drive_line(qudit)
    r = get_readout_line(qudit)
    flip = d.get_calibration(pulse.gates.X)
    ro = r.get_calibration(pulse.gates.READOUT)
    for _ in range(budget):
        drive(d, flip)
        sync(d, r)
        readout(r, ro)
        sync(d, r)
        if released.submit().result():
            break
    drive(d, flip)


@pulse.kernel(loop_exit="run_out")
def rounds_until_decoder_stops(qudit, budget: int):
    d = get_drive_line(qudit)
    r = get_readout_line(qudit)
    flip = d.get_calibration(pulse.gates.X)
    ro = r.get_calibration(pulse.gates.READOUT)
    for _ in range(budget):
        drive(d, flip)
        sync(d, r)
        s = readout(r, ro)
        sync(d, r)
        if stop.submit([s]).result():
            break


FOUR = [
    prepare_until_heralded,
    reset_until_zero,
    rounds_until_released,
    rounds_until_decoder_stops,
]


def lowered(kernel, budget):
    return pulse.compile(kernel, control_system=CS).lower(Q0, budget)


def length(program) -> int:
    return max(e.start_cycles + e.duration_cycles for e in program.schedule)


# Level 0 holds each kernel once, at a budget short enough to be written
# out without the choice.
@pytest.mark.parametrize("kernel", FOUR, ids=lambda k: k.__name__)
@pytest.mark.parametrize("budget", [1, pytest.param(2, marks=pytest.mark.level0), 16])
def test_the_four_kernels_compile_to_one_loop_that_runs_its_budget(kernel, budget):
    """At any budget: a compilation with ``loop_exit=`` keeps every loop
    one loop."""
    text = lowered(kernel, budget).mlir()
    assert text.count("scf.for") == 1
    assert "pulse.leave_if" not in text
    assert "pulse.run_out" in text


@pytest.mark.level0
@pytest.mark.parametrize("kernel", FOUR, ids=lambda k: k.__name__)
def test_the_program_lasts_its_whole_budget(kernel):
    """One schedule, whatever the program measures: a round more is one
    period more."""
    lengths = {budget: length(lowered(kernel, budget)) for budget in (1, 2, 4, 8, 16)}
    period = lengths[2] - lengths[1]
    assert period > 0
    assert [lengths[n] - lengths[1] for n in (4, 8, 16)] == [3 * period, 7 * period, 15 * period]


@pulse.kernel(loop_exit="run_out")
def flip_then_reset(qudit, tries: int):
    d = get_drive_line(qudit)
    r = get_readout_line(qudit)
    flip = d.get_calibration(pulse.gates.X)
    ro = r.get_calibration(pulse.gates.READOUT)
    drive(d, flip)
    sync(d, r)
    for _ in range(tries):
        m = readout(r, ro)
        sync(d, r)
        if not m:
            break
        drive(d, flip)
        sync(d, r)


@pytest.mark.level0
def test_a_round_that_did_not_run_reads_nothing():
    program = pulse.compile(flip_then_reset, control_system=CS).lower(Q0, 4)
    result = pulse.simulate(program, levels=2, shots_count=200, seed=7)
    records = np.asarray(result.records)
    assert records.shape == (200, 4)
    # A readout the loop was left before has no outcome: -1, as for a
    # readout in an arm of an if the path did not take.
    for row in records.tolist():
        ran = [level for level in row if level != -1]
        assert row == ran + [-1] * (4 - len(ran))
        assert ran and ran[-1] == 0 or len(ran) == 4
        assert all(level == 1 for level in ran[:-1])
    # The qubit starts flipped: nearly every shot reads 1, flips, reads 0.
    assert np.mean([row[:2] == [1, 0] for row in records.tolist()]) > 0.9


@pulse.kernel(loop_exit="run_out")
def reset_in_rounds(qudit, rounds: int, tries: int):
    """A conditional reset inside the rounds: the reset loop is the last
    statement of its round."""
    d = get_drive_line(qudit)
    r = get_readout_line(qudit)
    flip = d.get_calibration(pulse.gates.X)
    ro = r.get_calibration(pulse.gates.READOUT)
    for _ in range(rounds):
        drive(d, flip)
        sync(d, r)
        for _ in range(tries):
            m = readout(r, ro)
            sync(d, r)
            if not m:
                break
            drive(d, flip)
            sync(d, r)


def _in_rounds(rounds: int, tries: int):
    return pulse.compile(reset_in_rounds, control_system=CS).lower(Q0, rounds, tries)


@pytest.mark.level0
def test_a_reset_inside_rounds_compiles_to_two_loops_of_fixed_length():
    text = _in_rounds(3, 4).mlir()
    assert text.count("scf.for") == 2 and "pulse.leave_if" not in text
    assert text.count("pulse.run_out") == 1
    # One round more is one round's length more; one try more is one try's
    # length more in every round.
    base = length(_in_rounds(3, 4))
    a_round = length(_in_rounds(4, 4)) - base
    a_try = (length(_in_rounds(3, 5)) - base) // 3
    assert a_round > 0 and a_try > 0
    assert length(_in_rounds(6, 4)) - base == 3 * a_round
    assert length(_in_rounds(3, 8)) - base == 3 * 4 * a_try
    assert length(_in_rounds(100, 16)) == 100 * (a_round + 12 * a_try)


@pytest.mark.level0
def test_a_reset_inside_rounds_reads_until_zero_in_every_round():
    rounds, tries = 3, 4
    program = _in_rounds(rounds, tries)
    result = pulse.simulate(program, levels=2, shots_count=400, seed=5)
    records = np.asarray(result.records).reshape(400, rounds, tries)
    usual = 0
    for shot in records.tolist():
        for row in shot:
            # Each reset reads until its first 0 and nothing after.
            ran = [level for level in row if level != -1]
            assert row == ran + [-1] * (tries - len(ran))
            assert ran and (ran[-1] == 0 or len(ran) == tries)
            assert all(level == 1 for level in ran[:-1])
        # Every round flips the qubit, reads 1, flips it back and reads 0.
        usual += all(row[:2] == [1, 0] for row in shot)
    assert usual > 0.75 * 400, usual


# ── A result carried into the next round, or held elsewhere too ──────

_CARRIED_HEAD = (
    "def k(qudit, tries: int):\n"
    "    d = get_drive_line(qudit)\n"
    "    r = get_readout_line(qudit)\n"
    "    flip = d.get_calibration(pulse.gates.X)\n"
    "    ro = r.get_calibration(pulse.gates.READOUT)\n"
    "    drive(d, flip)\n"
    "    sync(d, r)\n"
    "    m = readout(r, ro)\n"
    "    sync(d, r)\n"
)
_CARRIED_LOOP = (
    "    for _ in range(tries):\n"
    "        if not m:\n"
    "            break\n"
    "        drive(d, flip)\n"
    "        sync(d, r)\n"
    "        m = readout(r, ro)\n"
    "        sync(d, r)\n"
)
_CARRIED_TAIL = "        drive(d, flip)\n        sync(d, r)\n    readout(r, ro)\n"
# By name: the kernel's source. Each flips the qubit, reads it, and flips
# and reads again until it reads 0.
CARRIED = {
    "the flag is the last round's result": _CARRIED_HEAD + _CARRIED_LOOP,
    "the first result is held under another name too": (
        _CARRIED_HEAD + "    first = m\n" + _CARRIED_LOOP + "    if first:\n" + _CARRIED_TAIL
    ),
    "the first result is held in a list too": (
        _CARRIED_HEAD + "    kept = [m]\n" + _CARRIED_LOOP + "    if kept[0]:\n" + _CARRIED_TAIL
    ),
    "the last result is read after the loop": (
        _CARRIED_HEAD + _CARRIED_LOOP + "    if m:\n" + _CARRIED_TAIL
    ),
    # A condition on results kept in a name.
    "a condition kept in the round": (
        _CARRIED_HEAD + "    for _ in range(tries):\n"
        "        stop = not m\n"
        "        if stop:\n"
        "            break\n"
        "        drive(d, flip)\n"
        "        sync(d, r)\n"
        "        m = readout(r, ro)\n"
        "        sync(d, r)\n"
    ),
    "a condition kept before the loop, its result bound again": (
        _CARRIED_HEAD + "    c = not m\n"
        "    for _ in range(tries):\n"
        "        if c:\n"
        "            break\n"
        "        drive(d, flip)\n"
        "        sync(d, r)\n"
        "        m = readout(r, ro)\n"
        "        sync(d, r)\n"
    ),
    "a condition of two results, and": (
        _CARRIED_HEAD + "    for _ in range(tries):\n"
        "        m0 = readout(r, ro)\n"
        "        sync(d, r)\n"
        "        drive(d, flip)\n"
        "        sync(d, r)\n"
        "        m1 = readout(r, ro)\n"
        "        sync(d, r)\n"
        "        c = m1 and m0\n"
        "        if c:\n"
        "            break\n"
        "        drive(d, flip)\n"
        "        sync(d, r)\n"
    ),
    "a condition of two results, or": (
        _CARRIED_HEAD + "    for _ in range(tries):\n"
        "        m0 = readout(r, ro)\n"
        "        sync(d, r)\n"
        "        m1 = readout(r, ro)\n"
        "        sync(d, r)\n"
        "        c = m1 or m0\n"
        "        if not c:\n"
        "            break\n"
        "        drive(d, flip)\n"
        "        sync(d, r)\n"
    ),
}


def _as_python(source: str, tries: int) -> list[int]:
    """The levels an ideal qubit reads, running *source* as Python: one per
    readout of the program, in the program's order, -1 for a readout that
    does not run (the rest of the round the loop is left in, and the rounds
    after it)."""
    state = [0]
    levels: list[int] = []
    starts: list[int] = []
    ends: list[int] = []

    class Line:
        def get_calibration(self, gate):
            return gate

    def drive(line, pulse_):
        state[0] ^= 1

    def readout(line, pulse_):
        levels.append(state[0])
        return state[0]

    def rounds(count):
        # Where each round's readouts begin, and where the loop's end.
        try:
            for index in range(count):
                starts.append(len(levels))
                yield index
        finally:
            ends.append(len(levels))

    scope = {
        "get_drive_line": lambda q: Line(),
        "get_readout_line": lambda q: Line(),
        "drive": drive,
        "readout": readout,
        "sync": lambda *lines: None,
        "pulse": pulse,
        "range": rounds,
    }
    exec(source, scope)
    scope["k"](None, tries)
    (end,) = ends
    # The readouts of one round: those written in the loop's body.
    a_round = sum("readout(" in line for line in source.splitlines() if line.startswith(" " * 8))
    row = levels[: starts[0]]
    for index in range(tries):
        ran = (
            levels[starts[index] : (starts[index + 1 :] + [end])[0]] if index < len(starts) else []
        )
        row += ran + [-1] * (a_round - len(ran))
    return row + levels[end:]


_AT_LEVEL_0 = {"the first result is held under another name too", "a condition of two results, and"}


@pytest.mark.parametrize(
    "name",
    [pytest.param(n, marks=pytest.mark.level0) if n in _AT_LEVEL_0 else n for n in CARRIED],
)
def test_a_left_loop_that_carries_a_result_reads_what_python_reads(name):
    source, tries = CARRIED[name], 4
    scope = dict(vars(pulse.ops)) | {"pulse": pulse}
    exec(source, scope)
    kernel = pulse.kernel(scope["k"], loop_exit="run_out")
    program = pulse.compile(kernel, control_system=CS).lower(Q0, tries)
    assert program.mlir().count("scf.for") == 1 and "pulse.run_out" in program.mlir()
    result = pulse.simulate(program, levels=2, shots_count=300, seed=9)
    rows = [tuple(row) for row in np.asarray(result.records).tolist()]
    expected = tuple(_as_python(source, tries))
    assert rows.count(expected) > 0.8 * len(rows), (expected, max(set(rows), key=rows.count))


@pulse.kernel
def left_without_a_choice(qudit, tries: int):
    d = get_drive_line(qudit)
    r = get_readout_line(qudit)
    for _ in range(tries):
        m = readout(r, square(64, 0.05))
        sync(d, r)
        if not m:
            break
        drive(d, square(16, 0.1))
        sync(d, r)


def test_refused_unless_the_compilation_says_what_to_do():
    with pytest.raises(CompilationError) as refused:
        pulse.compile(left_without_a_choice).lower(Q0, 16)
    message = str(refused.value)
    assert "this loop is left when the program runs (line " in message
    assert 'cannot leave a counted loop early (it does not support "loop_exit")' in message
    assert "loop_exit=..., on pulse.compile or on the @pulse.kernel that is compiled" in message
    assert '"run_out" runs the rounds that remain as waits' in message
    assert '"host"' in message
    assert refused.value.code == "control_system"
    # The kernel called is refused alike.
    with pytest.raises(CompilationError, match="cannot leave a counted loop early"):
        left_without_a_choice.lower(Q0, 16)


@pytest.mark.level0
def test_the_compilation_says_what_to_do():
    """``pulse.compile(..., loop_exit=)`` on a kernel that says nothing: the
    program of the kernel that says it itself."""
    said = pulse.compile(left_without_a_choice, control_system=CS, loop_exit="run_out")
    program = said.lower(Q0, 16)
    own = pulse.kernel(left_without_a_choice.__wrapped__, loop_exit="run_out")
    assert program.mlir() == pulse.compile(own, control_system=CS).lower(Q0, 16).mlir()
    assert "pulse.run_out" in program.mlir()
    # The kernel is as it was: compiled without the choice, it is refused.
    with pytest.raises(CompilationError, match="cannot leave a counted loop early"):
        pulse.compile(left_without_a_choice, control_system=CS).lower(Q0, 16)


def test_a_kernel_of_any_placement_has_its_choice():
    """A kernel with a ``Qudit`` parameter is compiled once for every
    placement, by another dispatcher: the choice is the kernel's there too."""

    @pulse.kernel(loop_exit="run_out")
    def anywhere(qudit: pulse.Qudit, tries: int):
        d = get_drive_line(qudit)
        r = get_readout_line(qudit)
        for _ in range(tries):
            m = readout(r, square(64, 0.05))
            sync(d, r)
            if not m:
                break
            drive(d, square(16, 0.1))
            sync(d, r)

    assert "pulse.run_out" in anywhere.lower(Q0, 8).mlir()
    assert "pulse.run_out" in pulse.compile(anywhere, control_system=CS).lower(Q0, 8).mlir()


def test_the_kernel_is_traced_once():
    """What the kernel's Python does before the loop is done once."""
    seen = []

    @pulse.kernel
    def counted(qudit, tries: int):
        seen.append(tries)
        d = get_drive_line(qudit)
        r = get_readout_line(qudit)
        for _ in range(tries):
            m = readout(r, square(64, 0.05))
            sync(d, r)
            if not m:
                break
            drive(d, square(16, 0.1))
            sync(d, r)

    pulse.compile(counted, control_system=CS, loop_exit="run_out").lower(Q0, 16)
    assert seen == [16]


@pulse.kernel
def echo(qudit, window):
    line = get_drive_line(qudit)
    lead = (window - 40) // 2
    wait(line, lead)
    drive(line, square(40, 0.1))
    wait(line, window - 40 - lead)


@pytest.mark.parametrize("on", ["compile", "kernel"])
def test_idle_replacement_keeps_the_choice_and_issues_no_unit_warnings(on, recwarn):
    """The compilations an idle replacement makes copy the options of the
    compiled kernel: the choice is among them, and nothing asks for unit
    warnings."""
    if on == "compile":
        compiled = pulse.compile(left_without_a_choice, control_system=CS, loop_exit="run_out")
    else:
        compiled = pulse.compile(reset_until_zero, control_system=CS)
    rule = pulse.IdleReplacement(echo, threshold=100 * pulse.ns)
    idled = compiled.replace_idle(rule)
    program = idled.lower(Q0, 16)
    assert "pulse.run_out" in program.mlir() and program.idle_windows is not None
    assert not [w for w in recwarn.list if issubclass(w.category, pulse.UnitWarning)]
    again = pickle.loads(pickle.dumps(idled))
    assert "pulse.run_out" in again.lower(Q0, 16).mlir()
    # Without the choice, as without idle replacement: refused.
    with pytest.raises(CompilationError, match="cannot leave a counted loop early"):
        pulse.compile(left_without_a_choice, control_system=CS).replace_idle(rule).lower(Q0, 16)


def test_the_choice_is_first_among_the_passes_of_the_options():
    plain = pulse.compile(left_without_a_choice)._dispatch.options
    said = pulse.compile(left_without_a_choice, loop_exit="run_out")._dispatch.options
    assert type(said) is type(plain) and said != plain
    assert repr(said.passes[0]) == "loop_exit='run_out'" and said.passes[1:] == plain.passes
    assert said.unroll_threshold == 0
    back = dataclasses.replace(said, passes=plain.passes, unroll_threshold=plain.unroll_threshold)
    assert back == plain
    assert pickle.loads(pickle.dumps(said)) == said
    warned = pulse.compile(left_without_a_choice, unit_warnings=True, loop_exit="run_out")
    assert warned._dispatch.options.unit_warnings and not said.unit_warnings


@pulse.kernel
def one_call_a_round(qudit, tries: int):
    r = get_readout_line(qudit)
    pulse_ = square(64, 0.05)
    for _ in range(tries):
        m = readout(r, pulse_)
        if not m:
            break


@pytest.mark.parametrize("budget", [1, 2, 8, 9])
def test_a_short_loop_is_kept_and_left_too(budget):
    """Without the choice the compilation is refused as any such loop; with
    it every loop is kept, so the loop is one loop at any budget."""
    with pytest.raises(CompilationError, match="cannot leave a counted loop early"):
        pulse.compile(one_call_a_round).lower(Q0, budget)
    program = pulse.compile(one_call_a_round, loop_exit="run_out").lower(Q0, budget)
    assert "pulse.run_out" in program.mlir() and program.mlir().count("scf.for") == 1
    result = pulse.simulate(program, levels=2, shots_count=50, seed=3)
    for row in np.asarray(result.records).tolist():
        ran = [level for level in row if level != -1]
        assert row == ran + [-1] * (budget - len(ran))


def test_another_unroll_threshold_with_the_choice_is_refused():
    message = (
        "loop_exit= keeps every loop of the compilation one loop, which is "
        "unroll_threshold=0; got unroll_threshold=5"
    )
    with pytest.raises(pulse.InvalidValueError, match=message):
        pulse.compile(one_call_a_round, loop_exit="run_out", unroll_threshold=5)
    with pytest.raises(pulse.InvalidValueError, match=message):
        pulse.kernel(one_call_a_round.__wrapped__, loop_exit="run_out", unroll_threshold=5)
    five = pulse.kernel(one_call_a_round.__wrapped__, unroll_threshold=5)
    with pytest.raises(pulse.InvalidValueError, match=message):
        pulse.compile(five, loop_exit="run_out")
    # 0 says the same thing.
    said = pulse.compile(one_call_a_round, loop_exit="run_out", unroll_threshold=0)
    assert said._dispatch.options.unroll_threshold == 0
    assert (
        "pulse.run_out"
        in pulse.compile(five, loop_exit="run_out", unroll_threshold=0).lower(Q0, 2).mlir()
    )


@pulse.kernel
def short_loops(qudit, other):
    """Loops short enough to be written out: drives, and a readout with a
    conditional pulse."""
    d = get_drive_line(qudit)
    r = get_readout_line(qudit)
    e = get_drive_line(other)
    short, long, flip, ro = square(16, 0.1), square(24, 0.2), square(16, 0.3), square(64, 0.05)
    for _ in range(3):
        drive(d, short)
        drive(e, long)
    sync(d, e, r)
    for _ in range(2):
        m = readout(r, ro)
        sync(d, r)
        if m:
            drive(d, flip)
        sync(d, r)


def test_short_loops_kept_as_loops_are_the_same_program():
    """The same length and the same simulation as when they are written
    out. The listings differ in form: a kept loop is listed once with its
    count, and pulses of rounds written out one after the other are fused."""
    q1 = QS.qudits[1]
    out = pulse.compile(short_loops, control_system=CS).lower(Q0, q1)
    kept = pulse.compile(short_loops, control_system=CS, loop_exit="run_out").lower(Q0, q1)
    assert out.mlir().count("scf.for") == 0 and kept.mlir().count("scf.for") == 2

    assert kept.duration == out.duration
    assert kept.segments() == out.segments()
    there = pulse.simulate(kept, levels=2, shots_count=200, seed=11)
    here = pulse.simulate(out, levels=2, shots_count=200, seed=11)
    assert np.asarray(there.records).tolist() == np.asarray(here.records).tolist()
    assert np.allclose(there.density_matrix, here.density_matrix)


def _warned_in_the_round(leave: str, **said) -> int:
    scope = dict(vars(pulse.ops)) | {"ns": pulse.ns}
    exec(
        "def k(qudit, tries: int):\n"
        "    d = get_drive_line(qudit)\n"
        "    r = get_readout_line(qudit)\n"
        "    for _ in range(tries):\n"
        "        wait(d, 40)\n"
        "        m = readout(r, square(64 * ns, 0.05))\n"
        "        sync(d, r)\n"
        "        if not m:\n"
        f"            {leave}\n"
        "        drive(d, square(16 * ns, 0.1))\n"
        "        sync(d, r)\n",
        scope,
    )
    with pytest.warns(pulse.UnitWarning) as issued:
        pulse.compile(pulse.kernel(scope["k"]), unit_warnings=True, **said).lower(Q0, 16)
    return sum(1 for w in issued if issubclass(w.category, pulse.UnitWarning) and w.lineno == 5)


def test_a_unit_warning_in_the_round_before_the_if_is_issued_once_more():
    """The tracer's own attempt at the round as one loop comes to the if and
    is undone; the round is then traced as a loop that is left. What warns
    in the round before the if warns in both, as it does each time the
    tracer traces a round again."""
    rolled = _warned_in_the_round("continue")
    left = _warned_in_the_round("break", loop_exit="run_out")
    assert rolled >= 1 and left == rolled + 1, (rolled, left)


def test_compile_with_the_choice_compiles_a_twin_of_the_kernel():
    """The kernel itself is as it was; its twin is the same function,
    made once, and pickles."""
    said = pulse.compile(left_without_a_choice, loop_exit="run_out")
    twin = said.kernel
    assert twin is not left_without_a_choice and isinstance(twin, type(left_without_a_choice))
    assert twin.__wrapped__ is left_without_a_choice.__wrapped__
    assert pulse.compile(left_without_a_choice, loop_exit="run_out").kernel is twin
    assert pulse.compile(reset_until_zero, loop_exit="run_out").kernel is reset_until_zero
    assert pickle.loads(pickle.dumps(twin)) is twin
    assert "pulse.run_out" in twin.lower(Q0, 16).mlir()


def test_the_choice_is_the_compilation_s_not_a_called_kernel_s():
    """A kernel called from another is compiled with its caller: the
    caller's choice counts, the called kernel's own does not, and the
    refusal says so."""

    @pulse.kernel
    def says_nothing(qudit, tries: int):
        reset_until_zero(qudit, tries)

    @pulse.kernel(loop_exit="run_out")
    def says_it(qudit, tries: int):
        left_without_a_choice(qudit, tries)

    with pytest.raises(CompilationError) as refused:
        pulse.compile(says_nothing, control_system=CS).lower(Q0, 16)
    assert "a kernel called from another is compiled with its caller" in str(refused.value)
    assert "pulse.run_out" in pulse.compile(says_it, control_system=CS).lower(Q0, 16).mlir()
    with_it = pulse.compile(says_nothing, control_system=CS, loop_exit="run_out")
    assert "pulse.run_out" in with_it.lower(Q0, 16).mlir()


def test_cache_clear_of_the_kernel_clears_its_twins():
    @pulse.kernel
    def said_later(qudit, tries: int):
        d = get_drive_line(qudit)
        r = get_readout_line(qudit)
        for _ in range(tries):
            m = readout(r, square(64, 0.05))
            sync(d, r)
            if not m:
                break
            drive(d, square(16, 0.1))
            sync(d, r)

    twin = pulse.compile(said_later, loop_exit="run_out").kernel
    twin.lower(Q0, 16)
    assert twin.cache_info()[0] == 1 and twin._traced is said_later._traced
    said_later.cache_clear()
    assert twin.cache_info()[0] == 0
    twin.lower(Q0, 16)
    assert twin.cache_info()[0] == 1
    twin.cache_clear()
    assert twin.cache_info()[0] == 0


def test_the_kernel_called_has_its_choice():
    assert "pulse.run_out" in reset_until_zero.lower(Q0, 8).mlir()


def test_the_compilation_s_choice_is_taken_before_the_kernel_s():
    host = pulse.kernel(left_without_a_choice.__wrapped__, loop_exit="host")
    assert "pulse.run_out" in pulse.compile(host, loop_exit="run_out").lower(Q0, 16).mlir()
    with pytest.raises(CompilationError, match='loop_exit="host" is not available yet'):
        pulse.compile(reset_until_zero, loop_exit="host").lower(Q0, 16)


def test_a_program_without_such_a_loop_is_the_same_with_the_choice():
    @pulse.kernel
    def plain(qudit, tries: int):
        d = get_drive_line(qudit)
        for _ in range(tries):
            drive(d, square(16, 0.1))

    with_it = pulse.compile(plain, loop_exit="run_out").lower(Q0, 16)
    assert with_it.mlir() == pulse.compile(plain).lower(Q0, 16).mlir()


def test_unit_warnings_are_issued_with_the_choice():
    @pulse.kernel
    def bare(qudit, tries: int):
        d = get_drive_line(qudit)
        r = get_readout_line(qudit)
        wait(d, 40)
        for _ in range(tries):
            m = readout(r, square(64 * pulse.ns, 0.05))
            sync(d, r)
            if not m:
                break

    with pytest.warns(pulse.UnitWarning):
        program = pulse.compile(bare, unit_warnings=True, loop_exit="run_out").lower(Q0, 16)
    assert "pulse.run_out" in program.mlir()


def test_a_compiled_kernel_pickles_with_its_choice():
    compiled = pulse.compile(left_without_a_choice, control_system=CS, loop_exit="run_out")
    again = pickle.loads(pickle.dumps(compiled))
    assert again.lower(Q0, 16).mlir() == compiled.lower(Q0, 16).mlir()
    assert pickle.loads(pickle.dumps(reset_until_zero)) is reset_until_zero


def test_host_is_not_available_yet():
    host = pulse.kernel(left_without_a_choice.__wrapped__, loop_exit="host")
    with pytest.raises(CompilationError, match='loop_exit="host" is not available yet'):
        pulse.compile(host).lower(Q0, 16)


def test_a_value_that_is_neither_is_refused_where_it_is_given():
    with pytest.raises(pulse.InvalidValueError, match="loop_exit must be one of 'run_out', 'host'"):
        pulse.kernel(left_without_a_choice.__wrapped__, loop_exit="wait")
    with pytest.raises(pulse.InvalidValueError, match="loop_exit must be one of 'run_out', 'host'"):
        pulse.compile(left_without_a_choice, loop_exit="wait")


def test_the_in_memory_program_keeps_the_op_and_says_it_runs_out():
    builder = PythonIRBuilder(name="left_without_a_choice")
    builder.loop_exit = "run_out"
    _trace_kernel_with_builder(left_without_a_choice.__wrapped__, builder, (Q0, 16))
    (leave,) = [op for op in builder.ops if op.kind == "pulse.leave_if"]
    assert leave.attrs == {"negated": True, "run_out": True}


def test_a_loop_exit_that_is_not_a_str_is_a_type_error():
    with pytest.raises(pulse.InvalidTypeError, match="loop_exit must be one of 'run_out', 'host'"):
        pulse.kernel(left_without_a_choice.__wrapped__, loop_exit=3)
    with pytest.raises(pulse.InvalidTypeError, match="loop_exit must be one of 'run_out', 'host'"):
        pulse.compile(left_without_a_choice, loop_exit=3)
