# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""What ``detail()`` says of the tones after a loop left at run time: the
values listed are those of the path that leaves the loop in its first round,
and each pulse whose tone differs on another way out gives it there. Each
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
    set_frequency,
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
    """The drives after the first loop, as a backend reads them from
    detail(), with the Leaves of each loop in program order."""
    detail = program.detail()
    leaves = [event for event in detail.events if isinstance(event, Leave)]
    groups: list[list[Leave]] = []
    for leave in leaves:
        if leave.iteration[-1] == 0:
            groups.append([])
        groups[-1].append(leave)
    drives = [
        event
        for event in detail.events
        if isinstance(event, Pulse)
        and event.kind == "drive"
        and not event.iteration
        and event.index > leaves[0].index
    ]
    return drives, groups


def _on_path(event, groups, ks):
    """`event` (listed for every loop left in round 0) where loop j of
    `groups` is left in round ``ks[j]`` (its rounds: run out), by the rules
    ``Leave`` and ``Pulse`` state."""
    left = {
        group[0].index: (k, len(group), group[0].round_cycles)
        for group, k in zip(groups, ks, strict=False)
        if group[0].index < event.index
    }
    ran = tuple(sorted(first for first, (k, n, _) in left.items() if k == n))
    start = event.start_cycles + max(
        [0]
        + [
            cycles + sum(left[j][0] * left[j][2] for j in counted)
            for (ran_out, counted), cycles in event.later_by_way_out.items()
            if ran_out == ran
        ]
    )
    frequency, phase = event.frequency_hz, event.phase_rad
    if event.tone_leaves:
        first = {group[0].index: k for group, k in zip(groups, ks, strict=False)}
        way = tuple(first[index] for index in event.tone_leaves)
        if event.tone_steps_rad:
            phase += sum(k * step for k, step in zip(way, event.tone_steps_rad, strict=True))
        else:
            frequency, phase = event.tone_paths[way]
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
    drives, groups = _after(program)
    assert [len(group) for group in groups] == [ROUNDS]
    for k in range(ROUNDS + 1):
        rounds, left = (ROUNDS, 0) if k == ROUNDS else (k, 1)
        truth = _drives(
            pulse.compile(written, quantum_system=QS).lower(Q0, Q1, rounds, left, *values)
        )[-2:]
        rule = [_on_path(event, groups, (k,)) for event in drives]
        assert len(rule) == len(truth) == 2
        for one, other in zip(sorted(rule), sorted(truth), strict=True):
            assert _same(one, other), (k, one, other)


def test_a_retune_after_the_break_is_listed_for_each_way_out():
    program = pulse.compile(kept, quantum_system=QS).lower(
        Q0, Q1, ROUNDS, *SHAPES["retune_after_the_break"]
    )
    drives, groups = _after(program)
    (after,) = [event for event in drives if event.tone_leaves]
    assert after.tone_leaves == (groups[0][0].index,)
    assert not after.tone_steps_rad
    assert sorted(after.tone_paths) == [(k,) for k in range(ROUNDS + 1)]
    phases = [round(_on_path(after, groups, (k,))[2], 3) for k in range(ROUNDS + 1)]
    assert phases == [0.0, 2.136, 0.126, 0.251, 1.257]


def test_a_phase_set_in_the_rounds_is_listed_for_each_way_out():
    rounds = 3
    program = pulse.compile(kept_set, quantum_system=QS).lower(Q0, rounds)
    drives, groups = _after(program)
    (after,) = drives
    assert not after.tone_steps_rad
    for k in range(rounds + 1):
        rounds_run, left = (rounds, 0) if k == rounds else (k, 1)
        truth = _drives(pulse.compile(written_set, quantum_system=QS).lower(Q0, rounds_run, left))[
            -1
        ]
        rule = _on_path(after, groups, (k,))
        assert _same(rule, truth), (k, rule, truth)
        assert truth[2] == pytest.approx(0.0 if k == 0 else 1.0)


def test_two_loops_left_at_run_time_add_their_turns():
    rounds = 3
    program = pulse.compile(kept_two, quantum_system=QS).lower(Q0, rounds)
    drives, groups = _after(program)
    # Two loops back to back: two groups of Leaves, not one.
    assert [len(group) for group in groups] == [rounds, rounds]
    middle, last = drives
    assert middle.tone_steps_rad == (pytest.approx(0.3),)
    assert last.tone_steps_rad == (pytest.approx(0.3), pytest.approx(0.7))
    for k1 in range(rounds + 1):
        for k2 in range(rounds + 1):
            r1, l1 = (rounds, 0) if k1 == rounds else (k1, 1)
            r2, l2 = (rounds, 0) if k2 == rounds else (k2, 1)
            truth = _drives(pulse.compile(written_two, quantum_system=QS).lower(Q0, r1, l1, r2, l2))
            assert _same(_on_path(middle, groups, (k1, k2)), truth[1 + r1]), (k1, k2)
            rule = _on_path(last, groups, (k1, k2))
            assert _same(rule, truth[-1]), (k1, k2, rule, truth[-1])


@pulse.kernel
def kept_then(a, tries: int, retune: float, then: int, target: float):
    d = get_drive_line(a)
    r = get_readout_line(a)
    x = d.get_calibration(pulse.gates.X)
    ro = r.get_calibration(pulse.gates.READOUT)
    second = d.tones[(1, 2)]
    drive(d, x)
    sync(d, r)
    for _ in range(tries):
        m = readout(r, ro)
        sync(d, r)
        if not m:
            break
        shift_frequency(d.tone, retune)
        shift_phase(second, 0.25)
        drive(d, x)
        sync(d, r)
    if then:
        set_frequency(d.tone, target)
    else:
        shift_frequency(d.tone, 2e6)
    drive(d, x)
    drive(d, x, tone=second)


# Written out in full: a rolled loop of retunes places the change after it
# where the rolled loop's tone is free, which is not where the rounds
# written out make it.
@pulse.kernel(unroll_threshold=100_000)
def written_then(a, rounds: int, left: int, retune: float, then: int, target: float):
    d = get_drive_line(a)
    r = get_readout_line(a)
    x = d.get_calibration(pulse.gates.X)
    ro = r.get_calibration(pulse.gates.READOUT)
    second = d.tones[(1, 2)]
    drive(d, x)
    sync(d, r)
    for _ in range(rounds):
        readout(r, ro)
        sync(d, r)
        shift_frequency(d.tone, retune)
        shift_phase(second, 0.25)
        drive(d, x)
        sync(d, r)
    for _ in range(left):
        readout(r, ro)
        sync(d, r)
    if then:
        set_frequency(d.tone, target)
    else:
        shift_frequency(d.tone, 2e6)
    drive(d, x)
    drive(d, x, tone=second)


@pytest.mark.parametrize("then", [0, 1], ids=["shift_after", "set_after"])
def test_a_change_after_the_loop_and_a_second_tone_are_in_each_pulse(then):
    rounds = 3
    plain = pulse.compile(kept_then, quantum_system=QS).lower(Q0, rounds, 1e6, 0, 0.0)
    native = {line["line"]: line["native_frequency_hz"] for line in plain.detail().lines}
    target = native[_after(plain)[0][0].line] + 2e6
    program = pulse.compile(kept_then, quantum_system=QS).lower(Q0, rounds, 1e6, then, target)
    drives, groups = _after(program)
    assert len(drives) == 2
    for k in range(rounds + 1):
        rounds_run, left = (rounds, 0) if k == rounds else (k, 1)
        truth = _drives(
            pulse.compile(written_then, quantum_system=QS).lower(
                Q0, rounds_run, left, 1e6, then, target
            )
        )[-2:]
        rule = [_on_path(event, groups, (k,)) for event in drives]
        for one, other in zip(rule, truth, strict=True):
            assert _same(one, other), (k, one, other)


# The most ways out a pulse's tone_paths lists (cudaq_pulse._detail).
_MOST_WAYS = 4096


@pytest.mark.parametrize("tries", [_MOST_WAYS - 1, _MOST_WAYS])
def test_a_long_loop_that_leaves_the_tone_alike_gives_no_ways_out(tries):
    program = pulse.compile(kept, quantum_system=QS).lower(Q0, Q1, tries, 0.0, 0.0, 0.0, 0.0, 0)
    drives, _ = _after(program)
    assert [event.tone_leaves for event in drives] == [(), ()]


@pytest.mark.parametrize("tries", [_MOST_WAYS - 1, _MOST_WAYS])
def test_a_long_loop_that_turns_the_tone_gives_its_step(tries):
    program = pulse.compile(kept, quantum_system=QS).lower(Q0, Q1, tries, 0.0, 0.3, 0.0, 0.0, 0)
    drives, groups = _after(program)
    on_q0 = drives[0]
    assert on_q0.tone_steps_rad == (pytest.approx(0.3),)
    assert not on_q0.tone_paths
    # Run out, and left in its last round, against the rounds as a loop
    # that is not left: the compiler turns the tone there, not detail().
    for k, (rounds, left) in ((tries, (tries, 0)), (tries - 1, (tries - 1, 1))):
        values = (0.0, 0.3, 0.0, 0.0, 0)
        truth = _drives(
            pulse.compile(written, quantum_system=QS).lower(Q0, Q1, rounds, left, *values)
        )[-2:]
        rule = [_on_path(event, groups, (k,)) for event in drives]
        for one, other in zip(sorted(rule), sorted(truth), strict=True):
            assert one[:2] == (other[0], pytest.approx(other[1], abs=1e-3)), (k, one, other)
            # The phases of thousands of rounds, each rounded, to 1e-6.
            assert abs(_wrapped(one[2] - other[2])) < 1e-6, (k, one, other)


def test_a_long_retune_lists_every_way_out_up_to_the_most():
    tries = _MOST_WAYS - 1
    program = pulse.compile(kept, quantum_system=QS).lower(Q0, Q1, tries, 0.0, 0.0, 0.0, 1e3, 0)
    on_q0 = _after(program)[0][0]
    assert len(on_q0.tone_paths) == _MOST_WAYS
    assert on_q0.tone_paths[(tries,)][0] == pytest.approx(on_q0.frequency_hz + 1e3 * tries)


def test_a_retune_with_more_ways_out_than_the_most_is_refused():
    program = pulse.compile(kept, quantum_system=QS).lower(
        Q0, Q1, _MOST_WAYS, 0.0, 0.0, 0.0, 1e3, 0
    )
    with pytest.raises(pulse.PulseError, match=r"differs on more than 4096 of them"):
        program.detail()


@pulse.kernel
def kept_then_set(a, tries: int, target: float):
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
        shift_frequency(d.tone, 1e3)
        drive(d, x)
        sync(d, r)
    set_frequency(d.tone, target)
    set_phase(d.tone, 0.25)
    drive(d, x)


def test_a_tone_set_anew_after_a_retune_with_more_ways_out_than_the_most_is_listed():
    # The retune differs on more ways out than the most, but the pulse
    # after it plays at a tone set anew, the same on every way out.
    plain = pulse.compile(kept_then_set, quantum_system=QS).lower(Q0, 3, 0.0)
    native = {line["line"]: line["native_frequency_hz"] for line in plain.detail().lines}
    target = native[_after(plain)[0][0].line] + 2e6
    program = pulse.compile(kept_then_set, quantum_system=QS).lower(Q0, _MOST_WAYS, target)
    (last,) = _after(program)[0]
    assert last.tone_leaves == ()
    assert last.frequency_hz == pytest.approx(target)
    assert last.phase_rad == pytest.approx(0.25)


def test_two_long_loops_that_turn_the_tone_give_their_steps():
    # (101 ways out of each) x (101): more than the most, but two steps.
    program = pulse.compile(kept_two, quantum_system=QS).lower(Q0, 100)
    middle, last = _after(program)[0]
    assert middle.tone_steps_rad == (pytest.approx(0.3),)
    assert last.tone_steps_rad == (pytest.approx(0.3), pytest.approx(0.7))


@pulse.kernel
def kept_then_reset(a, tries: int, target: float):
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
        shift_frequency(d.tone, 1e6)
        drive(d, x)
        sync(d, r)
    sync(d, r)
    m = readout(r, ro)
    sync(d, r)
    if m:
        set_phase(d.tone, 0.5)
    set_frequency(d.tone, target)
    set_phase(d.tone, 0.25)
    drive(d, x)


def test_a_tone_set_anew_after_arms_that_differ_no_longer_follows_the_loop():
    plain = pulse.compile(kept_then_reset, quantum_system=QS).lower(Q0, 3, 0.0)
    native = {line["line"]: line["native_frequency_hz"] for line in plain.detail().lines}
    target = native[_after(plain)[0][0].line] + 2e6
    last = _after(pulse.compile(kept_then_reset, quantum_system=QS).lower(Q0, 3, target))[0][-1]
    assert last.tone_leaves == ()
    assert last.frequency_hz == pytest.approx(target)
    assert last.phase_rad == pytest.approx(0.25)
