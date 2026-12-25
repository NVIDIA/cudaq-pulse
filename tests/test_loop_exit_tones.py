# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""What ``detail()`` says of the tones after a loop left at run time: the
values listed are those of the path that leaves the loop in its first round,
and the ``Leave`` gives what a backend needs for every other way out. Each
shape is checked against the program that runs those rounds written out, for
a leave in every round and for running the loop out.
"""

from __future__ import annotations

import math

import cudaq_pulse as pulse
import pytest
from cudaq_pulse.compiler import Leave, Pulse
from cudaq_pulse.ops import (
    drive,
    get_drive_line,
    get_readout_line,
    readout,
    set_phase,
    shift_frequency,
    shift_phase,
    sync,
)

QS = pulse.quantum_system("transmon_surface17")
Q0, Q1 = QS.qudits[0], QS.qudits[1]
ROUNDS = 4


@pulse.kernel
def kept(a, b, tries: int, before: float, after: float, other: float, retune: float, drives: int):
    d0 = get_drive_line(a)
    r0 = get_readout_line(a)
    d1 = get_drive_line(b)
    x0 = d0.get_calibration(pulse.gates.X)
    ro0 = r0.get_calibration(pulse.gates.READOUT)
    h1 = d1.get_calibration(pulse.gates.X90)
    drive(d1, h1)
    drive(d0, x0)
    sync(d0, r0, d1)
    for _ in range(tries):
        shift_phase(d0.tone, before)
        m = readout(r0, ro0)
        sync(d0, r0, d1)
        if not m:
            break
        shift_phase(d0.tone, after)
        shift_phase(d1.tone, other)
        shift_frequency(d0.tone, retune)
        drive(d0, x0)
        for _ in range(drives):
            drive(d1, h1)
        sync(d0, r0, d1)
    sync(d0, r0, d1)
    drive(d0, x0)
    drive(d1, h1)


@pulse.kernel
def written(
    a,
    b,
    rounds: int,
    left: int,
    before: float,
    after: float,
    other: float,
    retune: float,
    drives: int,
):
    d0 = get_drive_line(a)
    r0 = get_readout_line(a)
    d1 = get_drive_line(b)
    x0 = d0.get_calibration(pulse.gates.X)
    ro0 = r0.get_calibration(pulse.gates.READOUT)
    h1 = d1.get_calibration(pulse.gates.X90)
    drive(d1, h1)
    drive(d0, x0)
    sync(d0, r0, d1)
    for _ in range(rounds):
        shift_phase(d0.tone, before)
        readout(r0, ro0)
        sync(d0, r0, d1)
        shift_phase(d0.tone, after)
        shift_phase(d1.tone, other)
        shift_frequency(d0.tone, retune)
        drive(d0, x0)
        for _ in range(drives):
            drive(d1, h1)
        sync(d0, r0, d1)
    for _ in range(left):
        shift_phase(d0.tone, before)
        readout(r0, ro0)
        sync(d0, r0, d1)
    sync(d0, r0, d1)
    drive(d0, x0)
    drive(d1, h1)


@pulse.kernel
def kept_set(a, tries: int):
    d = get_drive_line(a)
    r = get_readout_line(a)
    x = d.get_calibration(pulse.gates.X)
    ro = r.get_calibration(pulse.gates.READOUT)
    drive(d, x)
    sync(d, r)
    for _ in range(tries):
        m = readout(r, ro)
        sync(d, r)
        if not m:
            break
        set_phase(d.tone, 1.0)
        drive(d, x)
        sync(d, r)
    drive(d, x)


@pulse.kernel
def written_set(a, rounds: int, left: int):
    d = get_drive_line(a)
    r = get_readout_line(a)
    x = d.get_calibration(pulse.gates.X)
    ro = r.get_calibration(pulse.gates.READOUT)
    drive(d, x)
    sync(d, r)
    for _ in range(rounds):
        readout(r, ro)
        sync(d, r)
        set_phase(d.tone, 1.0)
        drive(d, x)
        sync(d, r)
    for _ in range(left):
        readout(r, ro)
        sync(d, r)
    drive(d, x)


@pulse.kernel
def kept_two(a, tries: int):
    d = get_drive_line(a)
    r = get_readout_line(a)
    x = d.get_calibration(pulse.gates.X)
    ro = r.get_calibration(pulse.gates.READOUT)
    drive(d, x)
    sync(d, r)
    for _ in range(tries):
        m = readout(r, ro)
        sync(d, r)
        if not m:
            break
        shift_phase(d.tone, 0.3)
        drive(d, x)
        sync(d, r)
    drive(d, x)
    sync(d, r)
    for _ in range(tries):
        m = readout(r, ro)
        sync(d, r)
        if m:
            break
        shift_phase(d.tone, 0.7)
        drive(d, x)
        drive(d, x)
        sync(d, r)
    drive(d, x)


@pulse.kernel
def written_two(a, rounds: int, left: int, rounds2: int, left2: int):
    d = get_drive_line(a)
    r = get_readout_line(a)
    x = d.get_calibration(pulse.gates.X)
    ro = r.get_calibration(pulse.gates.READOUT)
    drive(d, x)
    sync(d, r)
    for _ in range(rounds):
        readout(r, ro)
        sync(d, r)
        shift_phase(d.tone, 0.3)
        drive(d, x)
        sync(d, r)
    for _ in range(left):
        readout(r, ro)
        sync(d, r)
    drive(d, x)
    sync(d, r)
    for _ in range(rounds2):
        readout(r, ro)
        sync(d, r)
        shift_phase(d.tone, 0.7)
        drive(d, x)
        drive(d, x)
        sync(d, r)
    for _ in range(left2):
        readout(r, ro)
        sync(d, r)
    drive(d, x)


def _wrapped(radians):
    return math.remainder(radians, 2 * math.pi)


def _after(program):
    """The drives after the loops, as a backend reads them from detail():
    (start, frequency, phase) of each, in program order, with the Leaves."""
    detail = program.detail()
    native = {line["line"]: line["native_frequency_hz"] for line in detail.lines}
    leaves = [event for event in detail.events if isinstance(event, Leave)]
    drives = [
        event
        for event in detail.events
        if isinstance(event, Pulse)
        and event.kind == "drive"
        and not event.iteration
        and event.index > leaves[0].index
    ]
    return drives, leaves, native, detail.clock_ghz


def _on_path(drive_event, leave, k, rounds, native, clock_ghz):
    """`drive_event` (listed for a leave in round 0) for a leave in round
    `k` (`rounds`: the loop run out), by the rule ``Leave`` states. No tone
    changes between the loop and the drives here, so a listed tone runs on
    at its frequency from the leave point."""
    start = drive_event.start_cycles + (
        leave.ran_out_cycles if k == rounds else k * leave.round_cycles
    )
    line = drive_event.line
    frequency, phase = drive_event.frequency_hz, drive_event.phase_rad
    if line in leave.phase_shifts:
        phase += k * leave.phase_shifts[line]
    elif line in leave.tones_by_round:
        frequency, phase = leave.tones_by_round[line][k]
        cycles = drive_event.start_cycles - leave.start_cycles
        phase += 2 * math.pi * (frequency - native[line]) * cycles / (clock_ghz * 1e9)
    return start, frequency, _wrapped(phase)


def _drives(program):
    return [
        (event.start_cycles, event.frequency_hz, _wrapped(event.phase_rad))
        for event in program.detail().events
        if isinstance(event, Pulse) and event.kind == "drive"
    ]


def _same(rule, truth):
    (s, f, p), (s2, f2, p2) = rule, truth
    return s == s2 and f == pytest.approx(f2, abs=1e-3) and abs(_wrapped(p - p2)) < 1e-9


SHAPES = {
    # A turn after the break, on the line the loop drives.
    "turn_after_the_break": (0.0, 0.3, 0.0, 0.0, 0),
    # A turn before the break: the round it is left in has turned it too.
    "turn_before_the_break": (0.2, 0.0, 0.0, 0.0, 0),
    # A turn of a line the loop never drives.
    "turn_of_a_line_not_driven": (0.0, 0.0, 0.5, 0.0, 0),
    "turn_of_another_line_driven": (0.0, 0.0, 0.5, 0.0, 1),
    # A retune after the break: the phase after the loop is not a turn per
    # round, so each way out is listed.
    "retune_after_the_break": (0.0, 0.0, 0.0, 1.0e6, 0),
}


@pytest.mark.parametrize("name", list(SHAPES))
def test_detail_gives_the_tones_after_a_loop_for_every_way_out(name):
    values = SHAPES[name]
    program = pulse.compile(kept, quantum_system=QS).lower(Q0, Q1, ROUNDS, *values)
    drives, leaves, native, clock_ghz = _after(program)
    assert len(leaves) == ROUNDS
    first = leaves[0]
    for leave in leaves:
        assert (leave.phase_shifts, leave.tones_by_round) == (
            first.phase_shifts,
            first.tones_by_round,
        )
    for k in range(ROUNDS + 1):
        rounds, left = (ROUNDS, 0) if k == ROUNDS else (k, 1)
        truth = _drives(
            pulse.compile(written, quantum_system=QS).lower(Q0, Q1, rounds, left, *values)
        )[-2:]
        rule = [_on_path(event, first, k, ROUNDS, native, clock_ghz) for event in drives]
        assert len(rule) == len(truth) == 2
        for one, other in zip(sorted(rule), sorted(truth), strict=True):
            assert _same(one, other), (k, one, other)


def test_a_retune_after_the_break_is_listed_for_each_way_out():
    program = pulse.compile(kept, quantum_system=QS).lower(
        Q0, Q1, ROUNDS, *SHAPES["retune_after_the_break"]
    )
    drives, leaves, native, clock_ghz = _after(program)
    (line,) = leaves[0].tones_by_round
    assert len(leaves[0].tones_by_round[line]) == ROUNDS + 1
    assert not leaves[0].phase_shifts
    (after,) = [event for event in drives if event.line == line]
    phases = [
        round(_on_path(after, leaves[0], k, ROUNDS, native, clock_ghz)[2], 3)
        for k in range(ROUNDS + 1)
    ]
    assert phases == [0.0, 2.136, 0.126, 0.251, 1.257]


def test_a_phase_set_in_the_rounds_is_listed_for_each_way_out():
    rounds = 3
    program = pulse.compile(kept_set, quantum_system=QS).lower(Q0, rounds)
    drives, leaves, native, clock_ghz = _after(program)
    (after,) = drives
    assert not leaves[0].phase_shifts
    for k in range(rounds + 1):
        rounds_run, left = (rounds, 0) if k == rounds else (k, 1)
        truth = _drives(pulse.compile(written_set, quantum_system=QS).lower(Q0, rounds_run, left))[
            -1
        ]
        rule = _on_path(after, leaves[0], k, rounds, native, clock_ghz)
        assert _same(rule, truth), (k, rule, truth)
        assert truth[2] == pytest.approx(0.0 if k == 0 else 1.0)


def test_two_loops_left_at_run_time_add_their_turns():
    rounds = 3
    program = pulse.compile(kept_two, quantum_system=QS).lower(Q0, rounds)
    drives, leaves, native, clock_ghz = _after(program)
    one = [
        leave for leave in leaves if leave.phase_shifts.get(drives[0].line) == pytest.approx(0.3)
    ]
    two = [
        leave for leave in leaves if leave.phase_shifts.get(drives[0].line) == pytest.approx(0.7)
    ]
    assert len(one) == len(two) == rounds
    middle, last = drives
    for k1 in range(rounds + 1):
        for k2 in range(rounds + 1):
            r1, l1 = (rounds, 0) if k1 == rounds else (k1, 1)
            r2, l2 = (rounds, 0) if k2 == rounds else (k2, 1)
            truth = _drives(pulse.compile(written_two, quantum_system=QS).lower(Q0, r1, l1, r2, l2))
            start, frequency, phase = _on_path(middle, one[0], k1, rounds, native, clock_ghz)
            assert _same((start, frequency, phase), truth[1 + r1]), (k1, k2)
            moved = start - middle.start_cycles
            start2, _, phase2 = _on_path(last, two[0], k2, rounds, native, clock_ghz)
            rule = (start2 + moved, frequency, _wrapped(phase2 + k1 * 0.3))
            assert _same(rule, truth[-1]), (k1, k2, rule, truth[-1])
