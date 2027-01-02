# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A loop that states its period (``pulse.period_cycles`` on an ``scf.for``).

Round k of such a loop starts ``period`` cycles after round k - 1, and each
op of its body repeats every period. A round may run on while the next
starts on other lines, as the rounds of a loop that states none do, and each
line leaves the loop once its last round is done with it. A round that needs
more is refused, naming the loop; a line the body does not use is not
touched. The cases load a shot of gate calls with ``pulse.load(schedule=)``
under each policy.
"""

from __future__ import annotations

import re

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
def test_a_round_longer_than_its_period_is_refused_naming_the_loop(system, policy):
    with pytest.raises(pulse.CompilationError):
        pulse.load(shot(16), entry="shot", qudits=system.qudits[:2], schedule=policy)


def timed_shot(change_period: int) -> str:
    """A timed shot whose loop states 400 cycles and drives qudit a for 16 each
    round, then shifts the tone's frequency at a period of *change_period*."""
    return f"""
module {{
  func.func @shot(%qa: !pulse.qudit, %qb: !pulse.qudit) attributes {{{TIMED}}} {{
    %a, %at = pulse.get_drive_line %qa : (!pulse.qudit) -> ({T})
    %n = arith.constant 16 : i64
    %amp = arith.constant 0.1 : f64
    %zero = arith.constant 0.0 : f64
    %hz = arith.constant 1.0e6 : f64
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c3 = arith.constant 3 : index
    %o:2 = scf.for %i = %c0 to %c3 step %c1 iter_args(%a0 = %a, %at0 = %at) -> ({T}) {{
      %w = pulse.square %n, %amp, %zero : i64, f64, f64 -> !pulse.waveform
      %a1, %at1 = pulse.drive %a0, %w, %at0
          <{{duration_cycles = 16 : i64, period_cycles = array<i64: 400>, start_cycles = 0 : i64}}>
          : !pulse.drive_line, !pulse.waveform, !pulse.tone -> {T}
      %at2 = pulse.shift_frequency %at1, %hz <{{duration_cycles = 0 : i64,
          period_cycles = array<i64: {change_period}>, start_cycles = 16 : i64}}>
          : !pulse.tone, f64 -> !pulse.tone
      scf.yield %a1, %at2 : {T}
    }} {{pulse.period_cycles = 400 : i64}}
    %w9 = pulse.square %n, %amp, %zero : i64, f64, f64 -> !pulse.waveform
    %a9, %at9 = pulse.drive %o#0, %w9, %o#1
        <{{duration_cycles = 16 : i64, start_cycles = 816 : i64}}>
        : !pulse.drive_line, !pulse.waveform, !pulse.tone -> {T}
    return
  }}
}}
"""


@pytest.mark.parametrize(
    ("change_period", "said"),
    [(0, "its operations repeat every 0"), (1000, "one round of it needs 1000 (600 more)")],
)
def test_a_timed_tone_change_off_the_stated_period_is_refused(system, change_period, said):
    # A program another compiler timed: its tone changes are read as its
    # pulses are, so a shift made at another period than the loop states is
    # refused rather than exported with other phases.
    with pytest.raises(pulse.PulseError, match=re.escape(said)):
        pulse.load(timed_shot(change_period), entry="shot", qudits=system.qudits[:2])


def test_a_timed_tone_change_at_the_stated_period_loads(system):
    program = pulse.load(timed_shot(400), entry="shot", qudits=system.qudits[:2])
    assert starts(program, 0) == [0, 400, 800, 816]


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
        # y's last call, after the last round's y at 72 * (rounds - 1).
        assert last.start_cycles == 72 * (rounds - 1) + 16, last
    assert work[10**8] == work[100], work
    timings = native_seconds_each(runs)
    assert timings[10**8] < 3 * timings[100] + 0.002, timings


def _carried_amplitude(period: int | None) -> str:
    """A drive whose amplitude each round makes from the one the round before
    handed on (an f64 the loop carries), read in the same round."""
    stated = "" if period is None else f" {{pulse.period_cycles = {period} : i64}}"
    return f"""
module {{
  func.func @shot(%q: !pulse.qudit) {{
    %d, %dt = pulse.get_drive_line %q : (!pulse.qudit) -> ({T})
    %n40 = arith.constant 40 : i64
    %a0 = arith.constant 0.5 : f64
    %k = arith.constant 0.9 : f64
    %zero = arith.constant 0.0 : f64
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c3 = arith.constant 3 : index
    %o:3 = scf.for %i = %c0 to %c3 step %c1
        iter_args(%d0 = %d, %dt0 = %dt, %amp = %a0) -> (!pulse.drive_line, !pulse.tone, f64) {{
      %amp2 = arith.mulf %amp, %k : f64
      %w = pulse.square %n40, %amp2, %zero : i64, f64, f64 -> !pulse.waveform
      %d1, %dt1 = pulse.drive %d0, %w, %dt0 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> {T}
      scf.yield %d1, %dt1, %amp2 : {T}, f64
    }}{stated}
    return
  }}
}}
"""


@pytest.mark.parametrize("policy", POLICIES)
def test_a_round_hands_the_next_a_value_it_makes_and_reads(system, policy):
    # A value of no timed kind is there once the op that makes it is: it
    # takes no time, as in the loop that states no period.
    qudits = system.qudits[:1]
    plain = pulse.load(_carried_amplitude(None), entry="shot", qudits=qudits, schedule=policy)
    assert starts(plain, 0) == [0, 40, 80]
    held = pulse.load(_carried_amplitude(72), entry="shot", qudits=qudits, schedule=policy)
    assert starts(held, 0) == [0, 72, 144]
