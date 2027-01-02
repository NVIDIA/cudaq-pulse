# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``for`` loops over Python iterables unroll exactly like ``range(len())``."""

import itertools
import re
import time
import types

import cudaq_pulse as pulse
import pytest
from cudaq_pulse import Controller, ControlSystem
from cudaq_pulse.controller import ControllerLimitError
from cudaq_pulse.kernel import _emitter
from cudaq_pulse.kernel.ir_builder import CompilationError

from tests._handles import Q
from tests._ir import python_ir

AMPS = [0.1, 0.2, 0.3]
DURS = (16, 32, 48)


def _text(kernel, qudit_count=1):
    args = [Q[0:qudit_count]] if qudit_count > 1 else [Q[0]]
    compiled = kernel.lower(*args)
    return re.sub(r"module @\w+", "module", compiled.mlir())


def _same(a, b, qudit_count=1):
    ta, tb = _text(a, qudit_count), _text(b, qudit_count)
    assert ta == tb
    args = [Q[0:qudit_count]] if qudit_count > 1 else [Q[0]]
    assert python_ir(a, *args).op_count() == python_ir(b, *args).op_count()


def test_list_and_tuple():
    @pulse.kernel
    def over_list(q):
        d = get_drive_line(q)
        for a in AMPS:
            drive(d, square(16, a))
        for n in DURS:
            wait(d, n)

    @pulse.kernel
    def by_index(q):
        d = get_drive_line(q)
        for i in range(len(AMPS)):
            drive(d, square(16, AMPS[i]))
        for i in range(len(DURS)):
            wait(d, DURS[i])

    _same(over_list, by_index)


def test_enumerate_zip_reversed_and_dict_items():
    phases = {"a": 0.5, "b": -0.25}

    @pulse.kernel
    def builtins(q):
        d = get_drive_line(q)
        for i, a in enumerate(AMPS):
            drive(d, square(DURS[i], a))
        for a, n in zip(AMPS, DURS, strict=True):
            drive(d, square(n, a))
        for a in reversed(AMPS):
            drive(d, square(16, a))
        for _, phase in phases.items():
            shift_phase(d.tone, phase)

    @pulse.kernel
    def by_index(q):
        d = get_drive_line(q)
        for i in range(3):
            drive(d, square(DURS[i], AMPS[i]))
        for i in range(3):
            drive(d, square(DURS[i], AMPS[i]))
        for i in range(2, -1, -1):
            drive(d, square(16, AMPS[i]))
        shift_phase(d.tone, 0.5)
        shift_phase(d.tone, -0.25)

    _same(builtins, by_index)


def test_lines_and_tones_from_lists_stay_threaded():
    @pulse.kernel(unroll_threshold=0)
    def zipped(qudits):
        lines = []
        tones = []
        for q in qudits:
            d = get_drive_line(q)
            t = d.tone
            lines.append(d)
            tones.append(t)
        for _ in range(2):
            for d, t in zip(lines, tones, strict=True):
                drive(d, square(16, 0.1), tone=t)
        for d in lines:
            wait(d, 8)

    @pulse.kernel(unroll_threshold=0)
    def by_index(qudits):
        lines = []
        tones = []
        for i in range(len(qudits)):
            d = get_drive_line(qudits[i])
            lines.append(d)
            tones.append(d.tone)
        for _ in range(2):
            for i in range(len(lines)):
                drive(lines[i], square(16, 0.1), tone=tones[i])
        for i in range(len(lines)):
            wait(lines[i], 8)

    _same(zipped, by_index, qudit_count=3)


def test_iterating_a_qudit_vector():
    qudits = Q[0:3]
    assert list(qudits) == [qudits[i] for i in range(3)]

    @pulse.kernel
    def each(qs):
        for q in qs:
            d = get_drive_line(q)
            drive(d, square(16, 0.1))

    @pulse.kernel
    def by_index(qs):
        for i in range(len(qs)):
            d = get_drive_line(qs[i])
            drive(d, square(16, 0.1))

    _same(each, by_index, qudit_count=3)


def test_break_continue_and_else():
    @pulse.kernel
    def control(q):
        d = get_drive_line(q)
        for n in [8, 16, 0, 32, 64]:
            if n == 0:
                continue
            if n > 40:
                break
            wait(d, n)
        else:
            wait(d, 1000)
        for n in (4,):
            wait(d, n)
        else:
            wait(d, 2)

    @pulse.kernel
    def flat(q):
        d = get_drive_line(q)
        wait(d, 8)
        wait(d, 16)
        wait(d, 32)
        wait(d, 4)
        wait(d, 2)

    _same(control, flat)


def test_nested_inside_a_retained_range_loop():
    @pulse.kernel
    def nested(q):
        d = get_drive_line(q)
        for _ in range(64):
            for a in AMPS:
                drive(d, square(16, a))

    @pulse.kernel
    def by_index(q):
        d = get_drive_line(q)
        for _ in range(64):
            for i in range(len(AMPS)):
                drive(d, square(16, AMPS[i]))

    _same(nested, by_index)


def test_an_inner_loop_reusing_an_earlier_loops_variable_stays_rolled():
    @pulse.kernel
    def reused(q):
        d = get_drive_line(q)
        for i in range(3):
            drive(d, square(DURS[i], 0.1))
        for _ in range(64):
            for i in range(2):
                drive(d, square(DURS[i], 0.2))

    @pulse.kernel
    def distinct(q):
        d = get_drive_line(q)
        for i in range(3):
            drive(d, square(DURS[i], 0.1))
        for _ in range(64):
            for k in range(2):
                drive(d, square(DURS[k], 0.2))

    _same(reused, distinct)


def test_an_inner_loop_rebinding_a_qudits_name_to_lines_stays_rolled():
    @pulse.kernel
    def reused(qs):
        drives = [get_drive_line(q) for q in qs]
        for q in qs:
            drive(get_drive_line(q), square(16, 0.1))
        for _ in range(64):
            for q in drives:
                drive(q, square(16, 0.2))

    @pulse.kernel
    def distinct(qs):
        drives = [get_drive_line(q) for q in qs]
        for q in qs:
            drive(get_drive_line(q), square(16, 0.1))
        for _ in range(64):
            for d in drives:
                drive(d, square(16, 0.2))

    _same(reused, distinct, qudit_count=2)


def test_range_loops_are_still_retained():
    @pulse.kernel
    def rolled(q):
        d = get_drive_line(q)
        for _ in range(512):
            drive(d, square(16, 0.1))

    assert python_ir(rolled, Q[0]).op_count() == 5


def test_mutating_the_iterated_list_follows_python():
    @pulse.kernel
    def grows(q):
        d = get_drive_line(q)
        waits = [4, 8]
        for n in waits:
            if n < 8:
                waits.append(n * 4)
            wait(d, n)

    @pulse.kernel
    def flat(q):
        d = get_drive_line(q)
        wait(d, 4)
        wait(d, 8)
        wait(d, 16)

    _same(grows, flat)


def test_an_endless_iterator_stops_at_the_unroll_limit(monkeypatch):
    monkeypatch.setattr(_emitter, "MAX_UNROLLED_ITERATIONS", 50)

    @pulse.kernel
    def endless(q):
        d = get_drive_line(q)
        for n in itertools.count(1):
            wait(d, n)

    with pytest.raises(CompilationError, match="did not finish after 50 iterations"):
        endless(Q[0])


@pytest.mark.parametrize("bounds", [(2**64,), (-(2**64), 0), (0, 2**65, 2)])
@pytest.mark.parametrize("unroll", [None, 0])
def test_a_range_too_long_for_a_loop_names_the_limit_and_the_line(bounds, unroll):
    @pulse.kernel
    def too_long(q):
        d = get_drive_line(q)
        for _ in range(*bounds):
            wait(d, 4)

    compiled = pulse.compile(too_long, **({} if unroll is None else {"unroll_threshold": unroll}))
    with pytest.raises(CompilationError, match=r"runs more than 2\*\*63 - 1 times") as info:
        compiled.lower(Q[0])
    assert "for _ in range(*bounds)" in "\n".join(info.value.__notes__)


def test_the_longest_range_a_loop_can_run_counts_without_wrapping():
    @pulse.kernel
    def longest(q):
        d = get_drive_line(q)
        for _ in range(2**63 - 1):
            wait(d, 4)

    with pytest.raises(CompilationError, match=r"the program lasts more than 2\*\*60 cycles"):
        longest.lower(Q[0])


def _holding(n):
    return ControlSystem(controllers=[Controller(max_instructions=n)])


def _instructions_past(n, rolled):
    """The words of a program of *n* instructions refused by ``_holding``."""
    once = ", a rolled loop's body counted once" if rolled else ""
    return f"{n} instructions{once}; the controller holds at most {n - 1}"


@pytest.mark.parametrize("carries_state", [False, True])
def test_a_program_of_exactly_max_instructions_compiles_and_one_more_does_not(carries_state):
    # A controller holds the events its export lists: here ten waits, the
    # loop unrolled (it reads its variable, or changes Python state).
    @pulse.kernel
    def ten(q):
        d = get_drive_line(q)
        for n in range(10):
            wait(d, 4 * (n + 1))

    @pulse.kernel
    def ten_counted(q):
        # The loop is traced rolled first and rolled back: it changes count.
        d = get_drive_line(q)
        count = 0
        for _ in range(10):
            count += 1
            wait(d, 4)

    kernel = ten_counted if carries_state else ten
    lowered = pulse.compile(kernel, control_system=_holding(10), unroll_threshold=0).lower(Q[0])
    assert len(lowered.export_to_controller()["events"]) == 10
    with pytest.raises(ControllerLimitError) as info:
        pulse.compile(kernel, control_system=_holding(9), unroll_threshold=0).lower(Q[0])
    assert _instructions_past(10, True) in str(info.value)


def test_a_rolled_loop_holds_its_body_once_against_the_instruction_memory():
    @pulse.kernel
    def rolled(q):
        d = get_drive_line(q)
        for _ in range(1000):
            drive(d, square(8, 0.1))
            wait(d, 4)

    events = rolled.lower(Q[0]).export_to_controller()["events"]
    assert len(events) == 2000
    assert sum(1 for e in events if not any(e["iteration"])) == 2
    assert pulse.compile(rolled, control_system=_holding(2)).lower(Q[0]) is not None
    with pytest.raises(ControllerLimitError) as info:
        pulse.compile(rolled, control_system=_holding(1)).lower(Q[0])
    assert "2 instructions, a rolled loop's body counted once; the controller holds at most 1" in (
        str(info.value)
    )
    # A controller that does not run loops holds every round.
    unrolled = ControlSystem(
        controllers=[
            Controller(
                max_instructions=1999,
                supports=[c for c in pulse.Capability if c is not pulse.Capability.LOOP],
            )
        ]
    )
    with pytest.raises(ControllerLimitError) as info:
        pulse.compile(rolled, control_system=unrolled).lower(Q[0])
    assert "2000 instructions; the controller holds at most 1999" in str(info.value)


def test_a_program_past_the_instruction_memory_outside_any_loop_says_so():
    @pulse.kernel
    def straight(q):
        d = get_drive_line(q)
        wait(d, 4)
        drive(d, square(8, 0.1))
        wait(d, 12)

    assert pulse.compile(straight, control_system=_holding(3)).lower(Q[0]) is not None
    with pytest.raises(ControllerLimitError) as info:
        pulse.compile(straight, control_system=_holding(2)).lower(Q[0])
    assert info.value.code == "controller_limit"
    assert _instructions_past(3, True) in str(info.value)


def test_without_an_instruction_memory_unrolling_has_no_size_limit():
    @pulse.kernel
    def long(q):
        d = get_drive_line(q)
        for n in range(20_000):
            wait(d, 4 + 4 * (n % 2))

    assert long.lower(Q[0]).metrics.op_count == 20_001
    machine = ControlSystem(controllers=[Controller()])
    assert pulse.compile(long, control_system=machine).lower(Q[0]).metrics.op_count == 20_001


# ── The most operations a trace holds (compile's max_traced_operations) ─────


def _growing_waits(d, k):
    for n in range(k):
        wait(d, 4 * (n + 1))


def test_an_unrolled_range_past_the_trace_limit_names_the_loop_and_its_size():
    @pulse.kernel
    def reads_index(q):
        d = get_drive_line(q)
        for n in range(10**15):
            wait(d, 4 + 4 * (n % 2))

    with pytest.raises(CompilationError) as info:
        pulse.compile(reads_index, max_traced_operations=4096).lower(Q[0])
    assert info.value.code == "limit_exceeded"
    assert str(info.value).startswith(
        "the loop over range(0, 1000000000000000) traces more than 4,096 operations "
        "(about 1,000,000,000,000,001 in all: 1,000,000,000,000,000 iterations of about 1); "
        "keep it "
        "rolled (a range() loop stays rolled, held once, only when its body does not read the "
        "loop variable or change Python state), or raise compile(max_traced_operations=...)"
    )
    assert "for n in range(10**15):" in "\n".join(info.value.__notes__)


def test_a_loop_over_an_iterable_past_the_trace_limit_names_the_loop():
    @pulse.kernel
    def over_list(q):
        d = get_drive_line(q)
        for n in [4, 8] * 10**4:
            wait(d, n)
            wait(d, n)

    with pytest.raises(CompilationError) as info:
        pulse.compile(over_list, max_traced_operations=4096).lower(Q[0])
    assert str(info.value).startswith(
        "the loop over a Python iterable traces more than 4,096 operations (about 40,0"
    )
    assert "20,000 iterations of about 2); a loop over a Python iterable is always" in str(
        info.value
    )
    assert "for n in [4, 8] * 10**4:" in "\n".join(info.value.__notes__)


def test_the_trace_limit_names_the_inner_loop_when_a_measured_if_ends_the_outer_body():
    @pulse.kernel
    def nested(a, b):
        d = get_drive_line(a)
        m = readout(get_readout_line(b), square(40, 0.05))
        for _ in [8] * 10:
            if m:
                for w in [8] * 10_000:
                    drive(d, square(w, 0.1))

    with pytest.raises(CompilationError) as info:
        pulse.compile(nested, max_traced_operations=4096).lower(Q[0], Q[1])
    assert "10,000 iterations of about 2" in str(info.value)
    assert "for w in [8] * 10_000:" in "\n".join(info.value.__notes__)


def test_the_trace_limit_error_names_the_unrolled_loop_in_a_helper_and_its_caller():
    @pulse.kernel
    def calls(q):
        d = get_drive_line(q)
        for _ in range(3):
            _growing_waits(d, 10**9)

    with pytest.raises(CompilationError, match=r"range\(0, 1000000000\) traces more") as info:
        pulse.compile(calls, max_traced_operations=100).lower(Q[0])
    note = "\n".join(info.value.__notes__)
    assert note.index("_growing_waits(d, 10**9)") < note.index("for n in range(k):")


def test_a_long_range_past_the_default_limit_is_refused_once_its_first_rounds_are_traced():
    # Its first rounds trace one operation each: 10**15 of them pass the
    # 100,000,000 the trace holds, which it says before tracing them.
    @pulse.kernel
    def reads_index(q):
        d = get_drive_line(q)
        for n in range(10**15):
            wait(d, 4 + 4 * (n % 2))

    started = time.perf_counter()
    with pytest.raises(CompilationError) as info:
        reads_index.lower(Q[0])
    assert time.perf_counter() - started < 1.0
    assert str(info.value).startswith(
        "the loop over range(0, 1000000000000000) traces more than 100,000,000 operations "
        "(about 1,000,000,000,000,001 in all: 1,000,000,000,000,000 iterations of about 1); "
        "keep it "
        "rolled"
    )
    assert "for n in range(10**15):" in "\n".join(info.value.__notes__)


def test_a_long_range_within_the_limit_is_traced_in_full():
    # Two hundred thousand rounds of two operations, written out.
    @pulse.kernel
    def reads_index(q):
        d = get_drive_line(q)
        for n in range(200_000):
            wait(d, 4 + 4 * (n % 2))
            wait(d, 4)

    lowered = pulse.compile(reads_index, max_traced_operations=400_001).lower(Q[0])
    assert lowered.metrics.op_count == 400_001
    with pytest.raises(CompilationError, match=r"range\(0, 200000\) traces more than 400,000"):
        pulse.compile(reads_index, max_traced_operations=400_000).lower(Q[0])


def test_a_long_range_whose_first_rounds_differ_is_held_to_the_exact_stop():
    # The first round traces more than the others: no estimate is made, and
    # the program within the limit compiles.
    @pulse.kernel
    def first_longer(q):
        d = get_drive_line(q)
        for n in range(100_000):
            if n == 0:
                for w in [8] * 50:
                    wait(d, w)
            wait(d, 4 + 4 * (n % 2))

    lowered = pulse.compile(first_longer, max_traced_operations=100_051).lower(Q[0])
    assert lowered.metrics.op_count == 100_051


def test_a_long_range_left_at_a_break_is_traced_as_far_as_it_goes():
    # Its body can leave the loop: no projection, and ten rounds compile.
    @pulse.kernel
    def left(q):
        d = get_drive_line(q)
        for i in range(200_000_000):
            if i >= 10:
                break
            drive(d, square(16, 0.1))

    started = time.perf_counter()
    assert left.lower(Q[0]).metrics.op_count == 21
    assert time.perf_counter() - started < 5.0


def _returns_at_ten(d, n):
    for i in range(n):
        if i == 10:
            return
        drive(d, square(16, 0.1))


def test_a_long_range_in_a_helper_that_returns_early_is_traced_as_far_as_it_goes():
    @pulse.kernel
    def calls(q):
        d = get_drive_line(q)
        _returns_at_ten(d, 10**9)

    assert calls.lower(Q[0]).metrics.op_count == 21


def test_a_long_range_whose_first_rounds_are_heavier_is_held_to_the_exact_stop():
    # Four rounds of thirty waits, then one a round: the first rounds would
    # project 6,000,000 operations; the trace holds 200,117.
    @pulse.kernel
    def heavy_first(q):
        d = get_drive_line(q)
        for i in range(200_000):
            for w in [8] * (30 if i < 4 else 1):
                wait(d, w)

    lowered = pulse.compile(heavy_first, max_traced_operations=300_000).lower(Q[0])
    assert lowered.metrics.op_count == 200_117


def test_a_long_range_with_a_conditional_body_is_held_to_the_exact_stop():
    # Its first rounds trace one operation each, the rest none.
    @pulse.kernel
    def first_six(q):
        d = get_drive_line(q)
        for i in range(200_000):
            if i < 6:
                wait(d, 8)

    lowered = pulse.compile(first_six, max_traced_operations=100).lower(Q[0])
    assert lowered.metrics.op_count == 7


def _heavy(d):
    for w in [4] * 30:
        wait(d, w)


def _light(d):
    wait(d, 4)


_STEPS = (_heavy, _light)
_NAMED = types.SimpleNamespace(heavy=_heavy, light=_light)
_NAMES = ("heavy", "light")


def test_a_long_range_that_calls_a_helper_by_subscript_is_held_to_the_exact_stop():
    # The helper is named by no name of the body: the rounds that entered
    # it are not projected (four heavy rounds would project 9,000,001).
    @pulse.kernel
    def dispatch(q):
        d = get_drive_line(q)
        for i in range(300_000):
            _STEPS[i >= 4](d)

    @pulse.kernel
    def from_a_list(q):
        d = get_drive_line(q)
        steps = [_heavy, _light]
        for i in range(300_000):
            steps[min(i // 4, 1)](d)

    for kernel in (dispatch, from_a_list):
        lowered = pulse.compile(kernel, max_traced_operations=1_000_000).lower(Q[0])
        assert lowered.metrics.op_count == 300_117


def test_a_long_range_that_calls_a_helper_by_getattr_is_held_to_the_exact_stop():
    @pulse.kernel
    def by_name(q):
        d = get_drive_line(q)
        for i in range(300_000):
            getattr(_NAMED, _NAMES[i >= 4])(d)

    lowered = pulse.compile(by_name, max_traced_operations=1_000_000).lower(Q[0])
    assert lowered.metrics.op_count == 300_117


def test_a_long_range_that_makes_its_lines_in_its_first_rounds_is_held_to_the_exact_stop():
    # Rounds 0 to 5 each make a qudit's drive line (two operations), the
    # rest reuse one (one): four heavier rounds would project 140,000.
    @pulse.kernel
    def round_robin(q0, q1, q2, q3, q4, q5):
        qs = (q0, q1, q2, q3, q4, q5)
        for i in range(70_000):
            wait(get_drive_line(qs[i % 6]), 4)

    lowered = pulse.compile(round_robin, max_traced_operations=70_006).lower(*Q[:6])
    assert lowered.metrics.op_count == 70_006
    with pytest.raises(CompilationError, match=r"range\(0, 70000\) traces more than 70,005 "):
        pulse.compile(round_robin, max_traced_operations=70_005).lower(*Q[:6])


def test_a_long_range_that_makes_its_lines_in_its_first_rounds_gives_its_true_total():
    # 60,000,006 operations in all: refused at the limit with about that
    # total, not the 120,000,000 its first rounds would give.
    @pulse.kernel
    def round_robin(q0, q1, q2, q3, q4, q5):
        qs = (q0, q1, q2, q3, q4, q5)
        for i in range(60_000_000):
            wait(get_drive_line(qs[i % 6]), 4)

    with pytest.raises(CompilationError) as info:
        pulse.compile(round_robin, max_traced_operations=100_000).lower(*Q[:6])
    assert "traces more than 100,000 operations (about 60,000,00" in str(info.value)


def test_nested_long_ranges_give_the_projected_total_of_the_trace():
    @pulse.kernel
    def nested(q):
        d = get_drive_line(q)
        for _ in range(3):
            for n in range(70_000):
                wait(d, 4 + 4 * (n % 2))

    with pytest.raises(CompilationError) as info:
        pulse.compile(nested, max_traced_operations=100_000).lower(Q[0])
    # The second round of the outer loop projects 140,001 operations in all.
    assert "range(0, 70000) traces more than 100,000 operations (about 140,001 in all: " in (
        str(info.value)
    )


@pytest.mark.parametrize("carries_state", [False, True])
def test_a_trace_of_exactly_the_limit_compiles_and_one_more_does_not(carries_state):
    @pulse.kernel
    def eleven(q):
        d = get_drive_line(q)
        for n in range(10):
            wait(d, 4 * (n + 1))

    @pulse.kernel
    def eleven_counted(q):
        # The loop is traced rolled first and rolled back: it changes count.
        d = get_drive_line(q)
        count = 0
        for _ in range(10):
            count += 1
            wait(d, 4)

    kernel = eleven_counted if carries_state else eleven
    lowered = pulse.compile(kernel, max_traced_operations=11, unroll_threshold=0).lower(Q[0])
    assert lowered.metrics.op_count == 11
    with pytest.raises(CompilationError, match=r"traces more than 10 operations"):
        pulse.compile(kernel, max_traced_operations=10, unroll_threshold=0).lower(Q[0])


def test_the_trace_limit_is_100_million_and_a_rolled_loop_traces_its_body_once():
    @pulse.kernel
    def rolled(q):
        d = get_drive_line(q)
        for _ in range(10**8):
            drive(d, square(8, 0.1))
            wait(d, 4)

    from cudaq_pulse.compiler import CompileOptions

    assert CompileOptions().max_traced_operations == 100_000_000
    assert CompileOptions.make().max_traced_operations == 100_000_000
    # A hundred million rounds kept rolled: the body traced once.
    lowered = pulse.compile(rolled, max_traced_operations=8).lower(Q[0])
    assert lowered.metrics.op_count < 8


def test_refocus_trace_budget_counts_expanded_operations():
    @pulse.kernel
    def refocus(q, rounds):
        line = get_drive_line(q)
        waveform = square(40, 0.047)
        wait(line, 100)
        for _ in range(rounds):
            drive(line, waveform)
            wait(line, 200)

    expanded = pulse.compile(refocus, unroll_threshold=16, max_traced_operations=11)
    assert expanded.lower(Q[0], 4).metrics.op_count == 11
    with pytest.raises(CompilationError, match="traces more than 11 operations") as caught:
        expanded.lower(Q[0], 8)
    assert str(caught.value.code) == "limit_exceeded"

    recorded = pulse.compile(refocus, unroll_threshold=0, max_traced_operations=12)
    assert recorded.lower(Q[0], 8).metrics.op_count < 12


@pytest.mark.parametrize(
    ("wrong", "error"),
    [
        (0, pulse.InvalidValueError),
        (-1, pulse.InvalidValueError),
        (True, pulse.InvalidTypeError),
        (1.5, pulse.InvalidTypeError),
        ("8", pulse.InvalidTypeError),
    ],
)
def test_the_trace_limit_is_a_positive_int(wrong, error):
    with pytest.raises(error, match="max_traced_operations must be a positive"):
        pulse.compile(_waits_kernel(), max_traced_operations=wrong)


def _waits_kernel():
    @pulse.kernel
    def waits(q):
        wait(get_drive_line(q), 4)

    return waits


@pytest.mark.parametrize("wrong", [0, -1, True, 1.5, "8"])
def test_max_instructions_is_a_positive_int_or_none(wrong):
    with pytest.raises(pulse.InvalidValueError, match="max_instructions must be a positive int"):
        Controller(max_instructions=wrong)


def test_exports_list_max_instructions_only_when_it_is_set():
    assert "max_instructions" not in Controller().as_dict()
    assert Controller(max_instructions=64).as_dict()["max_instructions"] == 64


def test_iterating_a_pulse_value_is_an_error():
    @pulse.kernel
    def over_line(q):
        d = get_drive_line(q)
        for x in d:  # noqa: B007
            wait(d, 4)

    with pytest.raises(CompilationError, match="cannot iterate over a pulse drive_line value"):
        over_line(Q[0])


def test_range_errors_name_their_cause():
    @pulse.kernel
    def float_bound(q):
        d = get_drive_line(q)
        for _ in range(2.5):
            wait(d, 4)

    with pytest.raises(CompilationError, match=r"integers known at compile time; got \(float\)"):
        float_bound(Q[0])

    @pulse.kernel
    def symbolic_bound(q, n: float):
        d = get_drive_line(q)
        for _ in range(n):
            wait(d, 4)

    # A float loop bound is specialized on, and range() of a float fails as
    # it does in Python.
    with pytest.raises(CompilationError, match=r"integers known at compile time; got \(float\)"):
        symbolic_bound.lower(Q[0], 3.0)
    assert symbolic_bound.static_parameters == ("q", "n")


def test_while_loops_point_at_for_loops():
    @pulse.kernel
    def spin(q):
        d = get_drive_line(q)
        n = 0
        while n < 3:
            wait(d, 4)
            n += 1

    with pytest.raises(CompilationError, match="use a for loop"):
        spin(Q[0])
