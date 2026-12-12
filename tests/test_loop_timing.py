# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``ScheduledKernel.timing.loops``: one ``LoopTiming`` per loop a program
keeps as a loop, read once per loop however often it runs.

A row has the loop's trips, what one round needs, and, for a loop that
states its period (``pulse.round_period``, ``pulse.period_cycles``), the
period, the idle time it leaves in each round and the kernel line that
states it.
"""

from __future__ import annotations

import cudaq_pulse as pulse
import pytest
from cudaq_pulse.compiler import LoopTiming
from cudaq_pulse.ops import drive, get_drive_line, square

from tests._work import bytecodes, native_seconds_each
from tests.test_stated_period import shot


@pytest.fixture(scope="module")
def system():
    return pulse.quantum_system("transmon_surface17")


@pulse.kernel(unroll_threshold=0)
def two_loops(a, b):
    da, db = get_drive_line(a), get_drive_line(b)
    for _ in range(3):
        pulse.round_period(72)
        drive(da, square(40, 0.25))
        drive(db, square(16, 0.1))
    for _ in range(5):
        drive(da, square(40, 0.25))
        drive(da, square(40, 0.25))


def _line_of(text: str) -> int:
    """The line of this file that holds *text*."""
    with open(__file__, encoding="utf-8") as source:
        return next(i for i, line in enumerate(source, 1) if text in line)


@pytest.mark.parametrize("policy", ["asap", "alap"])
def test_each_kept_loop_has_a_row(system, policy):
    program = pulse.compile(two_loops, quantum_system=system, schedule=policy).lower(
        system.qudits[0], system.qudits[1]
    )
    assert program.timing.loops == (
        LoopTiming(
            source_file=__file__,
            source_line=_line_of("pulse.round_period(72)"),
            trips=3,
            period_cycles=72,
            held_cycles=40,
        ),
        LoopTiming(
            source_file=None,
            source_line=0,
            trips=5,
            period_cycles=None,
            held_cycles=80,
        ),
    )


def test_the_report_lists_the_loops_that_state_their_period(system):
    program = pulse.compile(two_loops, quantum_system=system).lower(
        system.qudits[0], system.qudits[1]
    )
    line = _line_of("pulse.round_period(72)")
    assert str(program.timing).splitlines()[-2:] == [
        "loops that state their period:",
        f"  test_loop_timing.py:{line}  3 rounds of 72 cycles: one holds a line for at most 40",
    ]


def test_an_inner_loop_follows_the_loop_it_is_in(system):
    @pulse.kernel(unroll_threshold=0)
    def nested(a, b):
        da, db = get_drive_line(a), get_drive_line(b)
        for _ in range(4):
            for _ in range(3):
                pulse.round_period(48)
                drive(da, square(40, 0.25))
            drive(db, square(16, 0.1))

    outer, inner = (
        pulse.compile(nested, quantum_system=system, schedule="asap")
        .lower(system.qudits[0], system.qudits[1])
        .timing.loops
    )
    # Three rounds of 48 inside each outer round, the last ending at 136.
    assert (outer.trips, outer.period_cycles, outer.held_cycles) == (4, None, 136)
    assert (inner.trips, inner.period_cycles, inner.held_cycles) == (3, 48, 40)


def test_a_loaded_loop_has_no_kernel_line(system):
    program = pulse.load(shot(72), entry="shot", qudits=system.qudits[:2], schedule="asap")
    assert program.timing.loops == (
        LoopTiming(
            source_file=None,
            source_line=0,
            trips=3,
            period_cycles=72,
            held_cycles=40,
        ),
    )


def test_the_rows_of_a_loop_of_1e8_rounds_take_the_work_of_one_round(system):
    # The Python work is counted and the native read timed: both stay as
    # they are from 100 rounds to 1e8.
    runs, work = {}, {}
    for rounds in (100, 10**8):
        program = pulse.load(
            shot(72, rounds=rounds), entry="shot", qudits=system.qudits[:2], schedule="asap"
        )

        def read(program=program):
            return program.timing.loops

        assert read()[0].trips == rounds and read()[0].held_cycles == 40
        runs[rounds], work[rounds] = read, bytecodes(read)
    assert work[10**8] == work[100], work
    timings = native_seconds_each(runs, methods=("loop_timings",))
    assert timings[10**8] < 3 * timings[100] + 0.002, timings


def test_a_loop_of_no_rounds_holds_no_line(system):
    @pulse.kernel(unroll_threshold=0)
    def none(a):
        d = get_drive_line(a)
        for _ in range(0):
            pulse.round_period(72)
            drive(d, square(40, 0.25))
        drive(d, square(16, 0.1))

    program = pulse.compile(none, quantum_system=system, schedule="asap").lower(system.qudits[0])
    # A loop of no rounds is no loop, also where every loop is kept: nothing
    # of it is in the program, so no loop holds the line.
    assert not program.timing.loops
    assert "scf.for" not in program.mlir()


_HELD_SYSTEM = (
    "#pulse.control_system<clock_period_fs = 1000000, lines = ["
    "#pulse.line<drive, qudits = [0], controller = 0{delay}>, "
    "#pulse.line<readout, qudits = [0], controller = 0>], controllers = [#pulse.controller<>]>"
)

# A drive of 40 cycles from cycle 40 of a function 80 long: idle for its first 40.
_IDLE_HEAD = """
  func.func private @g(%l: !d, %t: !t) -> (!d, !t) attributes {pulse.length_cycles = 80 : i64,
      pulse.schedule_state = #pulse.schedule_state<timed>} {
    %n = arith.constant 40 : i64
    %amp = arith.constant 0.2 : f64
    %zero = arith.constant 0.0 : f64
    %w = pulse.square %n, %amp, %zero : i64, f64, f64 -> !w
    %l1, %t1 = pulse.drive %l, %w, %t <{duration_cycles = 40 : i64, start_cycles = 40 : i64}>
        : !d, !w, !t -> !d, !t
    return %l1, %t1 : !d, !t
  }"""

_CALL_ROUND = """
      %r:2 = pulse.call @g(%a0, %at0) : (!d, !t) -> (!d, !t)
      scf.yield %r#0, %r#1 : !d, !t"""

# A drive, then a phase change of its tone.
_DRIVE_ROUND = """
      %a1, %at1 = pulse.drive %a0, %w, %at0 : !d, !w, !t -> !d, !t
      %c = arith.constant 0.5 : f64
      %at2 = pulse.shift_phase %at1, %c : !t, f64 -> !t
      scf.yield %a1, %at2 : !d, !t"""


def _held_program(definitions: str, round_body: str, delay: int, period: int) -> str:
    system = _HELD_SYSTEM.format(delay=f", delay_cycles = {delay}" if delay else "")
    return f"""!d = !pulse.drive_line
!t = !pulse.tone
!w = !pulse.waveform
module attributes {{pulse.control_system = {system}}} {{{definitions}
  func.func @kernel() {{
    %q = pulse.qudit_alloc {{qudit = 0 : i64}} : !pulse.qudit
    %a, %at = pulse.get_drive_line %q : (!pulse.qudit) -> (!d, !t)
    %n = arith.constant 40 : i64
    %amp = arith.constant 0.2 : f64
    %zero = arith.constant 0.0 : f64
    %w = pulse.square %n, %amp, %zero : i64, f64, f64 -> !w
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c3 = arith.constant 3 : index
    %o:2 = scf.for %i = %c0 to %c3 step %c1
        iter_args(%a0 = %a, %at0 = %at) -> (!d, !t) {{{round_body}
    }} {{pulse.period_cycles = {period} : i64}}
    return
  }}
}}
"""


@pytest.mark.parametrize(
    ("definitions", "round_body", "delay", "period", "held"),
    [
        pytest.param("", _DRIVE_ROUND, 0, 200, 40, id="drive-and-change"),
        pytest.param("", _DRIVE_ROUND, 3, 200, 40, id="drive-and-change-delayed-line"),
        pytest.param(_IDLE_HEAD, _CALL_ROUND, 0, 200, 40, id="call-idle-head"),
        pytest.param(_IDLE_HEAD, _CALL_ROUND, 3, 200, 40, id="call-idle-head-delayed-line"),
        pytest.param(_IDLE_HEAD, _CALL_ROUND, 0, 40, 40, id="call-idle-head-period-of-its-drive"),
    ],
)
def test_held_cycles_count_only_the_cycles_a_round_holds_its_line(
    definitions, round_body, delay, period, held
):
    """A round holds its line from its first op on the line to its last:
    a line's delay moves both alike, and a call holds the line only where
    the function it runs drives on it, not over the idle cycles before.
    So a period of that many cycles is accepted, and pulse-verify keeps
    the schedule."""
    from cudaq_pulse._native import _cudaq_pulse_native as native

    module = native.MLIRPipeline().parse_to_module(
        _held_program(definitions, round_body, delay, period)
    )
    module.schedule("asap")
    module.run_passes(["pulse-verify"])
    assert [row[4] for row in module.loop_timings()] == [held]
