# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A loop that states its period (``pulse.period_cycles`` on an ``scf.for``).

Each round of such a loop lies in ``[T + k * period, T + (k + 1) * period)``
on the lines its body uses: the schedule places the round inside that span,
the rest of it is idle, and every line the body uses leaves the loop at
``T + trips * period``. A round that needs more is refused, naming the loop;
a line the body does not use is not touched. The cases load a shot of gate
calls with ``pulse.load(schedule=)`` under each policy.
"""

from __future__ import annotations

import cudaq_pulse as pulse
import pytest

from tests._work import bytecodes, native_seconds_each

POLICIES = ("asap", "alap", "rcp", "alap_rcp")
T = "!pulse.drive_line, !pulse.tone"
TIMED = "pulse.schedule_state = #pulse.schedule_state<timed>"


def _gate(name: str, cycles: int, amplitude: float) -> str:
    return f"""
  func.func private @{name}(%d: !pulse.drive_line, %t: !pulse.tone) -> ({T})
      attributes {{pulse.length_cycles = {cycles} : i64, {TIMED}}} {{
    %n = arith.constant {cycles} : i64
    %amp = arith.constant {amplitude} : f64
    %zero = arith.constant 0.0 : f64
    %w = pulse.square %n, %amp, %zero : i64, f64, f64 -> !pulse.waveform
    %d1, %t1 = pulse.drive %d, %w, %t <{{duration_cycles = {cycles} : i64, start_cycles = 0 : i64}}>
        : !pulse.drive_line, !pulse.waveform, !pulse.tone -> {T}
    return %d1, %t1 : {T}
  }}"""


def shot(period: int | None, rounds: int = 3, beside: bool = False) -> str:
    """Rounds of x (40 cycles) on qudit a and y (16) on qudit b, then each once
    more; with *beside*, y on qudit c, which the loop does not use."""
    stated = "" if period is None else f" {{pulse.period_cycles = {period} : i64}}"
    third = ", %qc: !pulse.qudit" if beside else ""
    fetch = f"    %c, %ct = pulse.get_drive_line %qc : (!pulse.qudit) -> ({T})\n" if beside else ""
    alone = f"    %c9, %ct9 = pulse.call @y(%c, %ct) : ({T}) -> ({T})\n" if beside else ""
    return f"""
module {{
{_gate("x", 40, 0.25)}
{_gate("y", 16, 0.1)}
  func.func @shot(%qa: !pulse.qudit, %qb: !pulse.qudit{third}) {{
    %a, %at = pulse.get_drive_line %qa : (!pulse.qudit) -> ({T})
    %b, %bt = pulse.get_drive_line %qb : (!pulse.qudit) -> ({T})
{fetch}    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %cn = arith.constant {rounds} : index
    %o:4 = scf.for %i = %c0 to %cn step %c1
        iter_args(%a0 = %a, %at0 = %at, %b0 = %b, %bt0 = %bt) -> ({T}, {T}) {{
      %a1, %at1 = pulse.call @x(%a0, %at0) : ({T}) -> ({T})
      %b1, %bt1 = pulse.call @y(%b0, %bt0) : ({T}) -> ({T})
      scf.yield %a1, %at1, %b1, %bt1 : {T}, {T}
    }}{stated}
{alone}    %a9, %at9 = pulse.call @x(%o#0, %o#1) : ({T}) -> ({T})
    %b9, %bt9 = pulse.call @y(%o#2, %o#3) : ({T}) -> ({T})
    return
  }}
}}
"""


@pytest.fixture(scope="module")
def system():
    return pulse.quantum_system("transmon_surface17")


def starts(program, qudit: int) -> list[int]:
    """The starts of the drives on *qudit*'s drive line, in time order."""
    return sorted(
        e.start_cycles for e in program.schedule if e.kind == "drive" and e.qudit == qudit
    )


@pytest.mark.parametrize("policy", POLICIES)
def test_rounds_start_one_stated_period_apart(system, policy):
    # Without the period x repeats every 40 cycles and y every 16; stated,
    # both repeat every 72.
    program = pulse.load(shot(72), entry="shot", qudits=system.qudits[:2], schedule=policy)
    a, b = starts(program, 0), starts(program, 1)
    assert [a[1] - a[0], a[2] - a[1]] == [72, 72], (policy, a)
    assert [b[1] - b[0], b[2] - b[1]] == [72, 72], (policy, b)
    without = pulse.load(shot(None), entry="shot", qudits=system.qudits[:2], schedule=policy)
    assert starts(without, 1)[1] - starts(without, 1)[0] != 72


def test_every_line_the_body_uses_leaves_at_the_end_of_the_last_round(system):
    program = pulse.load(shot(72), entry="shot", qudits=system.qudits[:2], schedule="asap")
    assert starts(program, 0) == [0, 72, 144, 216]
    # y's last round ends at 160, but its line leaves with the loop's.
    assert starts(program, 1) == [0, 72, 144, 216]
    # As late as possible the rounds end where their boxes end: the idle time
    # is at the start of each round.
    program = pulse.load(shot(72), entry="shot", qudits=system.qudits[:2], schedule="alap")
    assert starts(program, 0) == [32, 104, 176, 216]
    assert starts(program, 1) == [56, 128, 200, 240]
    # As late as possible the rounds end where their boxes end: the idle time
    # is at the start of each round.
    program = pulse.load(shot(72), entry="shot", qudits=system.qudits[:2], schedule="alap")
    assert starts(program, 0) == [32, 104, 176, 216]
    assert starts(program, 1) == [56, 128, 200, 240]


@pytest.mark.parametrize("policy", POLICIES)
def test_a_round_longer_than_its_period_is_refused_naming_the_loop(system, policy):
    with pytest.raises(pulse.CompilationError) as refused:
        pulse.load(shot(16), entry="shot", qudits=system.qudits[:2], schedule=policy)
    message = str(refused.value)
    assert (
        "this loop states a period of 16 cycles, and one round of it needs 40 (24 more); "
        "raise pulse.period_cycles or shorten the round"
    ) in message
    # Named by its place in the module: the line of the scf.for.
    line = next(i for i, text in enumerate(shot(16).splitlines(), 1) if "scf.for" in text)
    assert f'loc("-":{line}:' in message, message


@pytest.mark.parametrize("policy", ("asap", "rcp"))
def test_a_line_the_loop_does_not_use_stays_free(system, policy):
    # y on qudit c starts at 0 beside the loop under asap; with one drive at
    # a time it takes the lane in an idle span of a round, before the loop
    # ends, which a line the loop held could not.
    program = pulse.load(
        shot(72, beside=True), entry="shot", qudits=system.qudits[:3], schedule=policy
    )
    (alone,) = starts(program, 2)
    a = starts(program, 0)
    assert alone < a[-1], (policy, alone, a)
    assert a[:3] == [a[0], a[0] + 72, a[0] + 144], a
    if policy == "asap":
        assert alone == 0 and a == [0, 72, 144, 216]


def test_a_loop_of_1e8_rounds_states_its_period_with_the_work_of_one_round(system):
    # The Python work is counted and the schedule, native, is timed: both
    # stay as they are from 100 rounds to 1e8, and the events are counted
    # from the loop, not walked.
    runs, work = {}, {}
    for rounds in (100, 10**8):
        text = shot(72, rounds=rounds)

        def run(text=text):
            return pulse.load(text, entry="shot", qudits=system.qudits[:2], schedule="asap")

        runs[rounds], work[rounds] = run, bytecodes(run)
        program = run()
        assert program.metrics.op_count == 2 * rounds + 2
        last = program.schedule[len(program.schedule) - 1]
        assert last.start_cycles == 72 * rounds, last
    assert work[10**8] == work[100], work
    timings = native_seconds_each(runs)
    assert timings[10**8] < 3 * timings[100] + 0.002, timings
