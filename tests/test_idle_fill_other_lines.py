# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Idle replacement: a fill that drives other qudits' drive lines, each
idle over the whole window."""

from __future__ import annotations

import re

import cudaq_pulse as pulse
import pytest

from tests._handles import Q

NEXT = {Q[0]: Q[1], Q[1]: Q[1], Q[2]: Q[1]}


@pulse.kernel
def hold(q, window):
    drive(get_drive_line(q), square(100, 0.05))
    drive(get_drive_line(NEXT[q]), square(200, 0.2))


@pulse.kernel
def middle(a, b, c):
    # a idles from its second drive to the sync after c's long one; b idles
    # from its first drive to its last.
    da = get_drive_line(a)
    db = get_drive_line(b)
    dc = get_drive_line(c)
    drive(da, square(40, 0.1))
    drive(db, square(40, 0.1))
    drive(dc, square(40, 0.1))
    sync(da, db, dc)
    drive(da, square(40, 0.1))
    drive(dc, square(400, 0.1))
    sync(da, db, dc)
    drive(da, square(40, 0.1))
    drive(db, square(40, 0.1))


def _held(kernel, *args, schedule="asap", fill=hold, **settings):
    rule = pulse.IdleReplacement(fill, **({"threshold": 100, "qudits": [Q[0]]} | settings))
    return pulse.compile(kernel, schedule=schedule).replace_idle(rule).lower(*args)


def _events(program):
    """The program's pulses, by line and time (where waits fall does not
    change what plays)."""
    return sorted((e.line, e.start, e.end) for e in program.schedule if e.kind != "wait")


def _windows(program):
    return [(w.qudit, w.start, w.end, w.filled, w.result) for w in program.idle_windows]


@pulse.kernel
def held_by_hand(da, db, lead: int):
    sync(da, db)
    wait(da, lead)
    wait(db, lead)
    drive(da, square(100, 0.05))
    drive(db, square(200, 0.2))
    wait(da, 360 - 100 - lead)
    wait(db, 360 - 200 - lead)
    sync(da, db)


@pulse.kernel
def middle_by_hand(a, b, c, lead: int, late: int):
    # As the schedule places a's second drive: before its window (asap) or
    # after it (alap).
    da = get_drive_line(a)
    db = get_drive_line(b)
    dc = get_drive_line(c)
    drive(da, square(40, 0.1))
    drive(db, square(40, 0.1))
    drive(dc, square(40, 0.1))
    sync(da, db, dc)
    if late:
        held_by_hand(da, db, lead)
    drive(da, square(40, 0.1))
    drive(dc, square(400, 0.1))
    if not late:
        held_by_hand(da, db, lead)
    sync(da, db, dc)
    drive(da, square(40, 0.1))
    drive(db, square(40, 0.1))


def _by_hand(schedule, lead):
    late = int(schedule.startswith("alap"))
    return pulse.compile(middle_by_hand, schedule=schedule).lower(*Q[0:3], lead, late)


@pytest.mark.level0
@pytest.mark.parametrize("schedule", ["asap", "alap"])
def test_a_fill_drives_an_idle_neighbours_line_from_the_windows_start_to_its_end(schedule):
    # The window of a is 360 cycles; the fill's longest line, b's, is 200:
    # centred, every line it plays on waits 80 first and meets a's again
    # at the window's end.
    program = _held(middle, Q[0], Q[1], Q[2], schedule=schedule)
    start = 80 if schedule == "asap" else 40
    assert _windows(program) == [(0, start, start + 360, True, "filled by hold()")]
    assert _events(program) == _events(_by_hand(schedule, 80))
    assert program.duration == pulse.compile(middle, schedule=schedule).lower(*Q[0:3]).duration


@pytest.mark.parametrize(("align", "lead"), [("start", 0), ("center", 80), ("end", 160)])
@pytest.mark.parametrize("schedule", ["asap", "alap", "rcp", "alap_rcp"])
def test_the_lines_a_fill_drives_are_aligned_as_its_longest(schedule, align, lead):
    program = _held(middle, Q[0], Q[1], Q[2], schedule=schedule, align=align)
    assert _events(program) == _events(_by_hand(schedule, lead))


def test_a_fill_makes_the_line_of_a_qudit_the_kernel_never_drives():
    @pulse.kernel
    def two(a, c):
        da = get_drive_line(a)
        dc = get_drive_line(c)
        drive(da, square(40, 0.1))
        drive(dc, square(400, 0.1))
        sync(da, dc)
        drive(da, square(40, 0.1))

    program = _held(two, Q[0], Q[2])
    assert _windows(program) == [(0, 40, 400, True, "filled by hold()")]
    # The kernel's lines are a's (0) and c's (1); b's is the one the fill made.
    on_b = [(e.kind, e.start, e.end) for e in program.schedule if e.line == 2]
    assert ("drive", 120, 320) in on_b
    assert sum(end - start for _, start, end in on_b) == 360


@pulse.kernel
def b_busy(a, b, c):
    da = get_drive_line(a)
    db = get_drive_line(b)
    dc = get_drive_line(c)
    drive(da, square(40, 0.1))
    drive(db, square(200, 0.1))
    drive(dc, square(400, 0.1))
    sync(da, db, dc)
    drive(da, square(40, 0.1))


@pytest.mark.level0
def test_a_window_whose_neighbours_line_is_busy_in_it_is_left_alone_and_says_why():
    program = _held(b_busy, Q[0], Q[1], Q[2])
    assert _windows(program) == [
        (
            0,
            40,
            400,
            False,
            "left alone: hold() drives qudit 1's drive line, and qudit 1 is busy from 40 to 200",
        )
    ]
    assert _events(program) == _events(pulse.compile(b_busy, schedule="asap").lower(*Q[0:3]))


@pulse.kernel
def b_read_out(a, b, c):
    da = get_drive_line(a)
    rb = get_readout_line(b)
    dc = get_drive_line(c)
    drive(da, square(40, 0.1))
    wait(rb, 100)
    readout(rb, square(100, 0.05))
    drive(dc, square(400, 0.1))
    sync(da, rb, dc)
    drive(da, square(40, 0.1))


def test_a_neighbour_read_out_in_the_window_is_busy():
    assert _windows(_held(b_read_out, Q[0], Q[1], Q[2])) == [
        (
            0,
            40,
            400,
            False,
            "left alone: hold() drives qudit 1's drive line, and qudit 1 is busy from 100 to 200",
        )
    ]


@pulse.kernel
def a_and_c_idle(a, b, c, d):
    da = get_drive_line(a)
    db = get_drive_line(b)
    dc = get_drive_line(c)
    dd = get_drive_line(d)
    drive(da, square(40, 0.1))
    drive(db, square(40, 0.1))
    drive(dc, square(40, 0.1))
    drive(dd, square(400, 0.1))
    sync(da, db, dc, dd)
    drive(da, square(40, 0.1))
    drive(db, square(40, 0.1))
    drive(dc, square(40, 0.1))


def test_two_windows_whose_fills_drive_one_line_are_both_left_alone():
    program = _held(a_and_c_idle, *Q[0:4], qudits=[Q[0], Q[2]])
    assert _windows(program) == [
        (
            0,
            40,
            400,
            False,
            "left alone: hold() drives qudit 1's drive line, which the fill of qudit 2's "
            "window from 40 to 400 drives too",
        ),
        (
            2,
            40,
            400,
            False,
            "left alone: hold() drives qudit 1's drive line, which the fill of qudit 0's "
            "window from 40 to 400 drives too",
        ),
    ]


@pulse.kernel
def one_after_the_other(a, b, c, d):
    # a's window runs from 40 to 400 and c's from 440 to 800 (each qudit's
    # other idle time is leading or trailing); b idles from 40 to 800.
    da = get_drive_line(a)
    db = get_drive_line(b)
    dc = get_drive_line(c)
    dd = get_drive_line(d)
    drive(da, square(40, 0.1))
    drive(db, square(40, 0.1))
    drive(dd, square(400, 0.1))
    sync(da, dc, dd)
    drive(dc, square(40, 0.1))
    drive(da, square(40, 0.1))
    drive(dd, square(400, 0.1))
    sync(da, db, dc, dd)
    drive(db, square(40, 0.1))
    drive(dc, square(40, 0.1))


def test_two_windows_whose_fills_drive_one_idle_stretch_of_a_line_are_both_left_alone():
    # Each fill alone is written (a's first window, c's second); together
    # both are left alone.
    for qudit, start in ((Q[0], 40), (Q[2], 440)):
        alone = _held(one_after_the_other, *Q[0:4], qudits=[qudit])
        assert [w.start for w in alone.idle_windows if w.filled] == [start]
    program = _held(one_after_the_other, *Q[0:4], qudits=[Q[0], Q[2]])
    clashing = [(w.qudit, w.start, w.end) for w in program.idle_windows if "too" in w.result]
    assert clashing == [(0, 40, 400), (2, 440, 800)]
    assert not any(w.filled for w in program.idle_windows)


@pulse.kernel
def b_detuned(a, b, c):
    da = get_drive_line(a)
    db = get_drive_line(b)
    dc = get_drive_line(c)
    set_frequency(db.tone, 5.15e9)
    drive(da, square(40, 0.1))
    drive(db, square(40, 0.1))
    drive(dc, square(400, 0.1))
    sync(da, db, dc)
    drive(da, square(40, 0.1))
    drive(db, square(40, 0.1))


def test_a_neighbour_whose_tone_the_kernel_detuned_is_left_alone():
    (window,) = _held(b_detuned, Q[0], Q[1], Q[2]).idle_windows
    assert (window.filled, window.result) == (
        False,
        "left alone: hold() drives qudit 1's drive line, and the kernel changed the frequency "
        "of qudit 1's tone",
    )


def test_a_window_whose_line_another_windows_fill_drives_is_not_filled_again():
    program = _held(middle, Q[0], Q[1], Q[2], qudits=[Q[0], Q[1]])
    assert _windows(program) == [
        (0, 80, 440, True, "filled by hold()"),
        (
            1,
            40,
            440,
            False,
            "left alone: the fill of qudit 0's window from 80 to 440 drives this qudit's drive "
            "line",
        ),
    ]


@pulse.kernel
def b_ordered_before(a, b, c):
    # b's drive is written before a's window and plays after it: a fill of
    # a's window that drives b would have to start after it.
    da = get_drive_line(a)
    db = get_drive_line(b)
    dc = get_drive_line(c)
    drive(da, square(40, 0.1))
    drive(dc, square(400, 0.1))
    sync(db, dc)
    drive(db, square(40, 0.1))
    sync(da, dc)
    drive(da, square(40, 0.1))


def test_a_fill_that_would_move_an_operation_leaves_its_window_alone():
    (window,) = _held(b_ordered_before, Q[0], Q[1], Q[2]).idle_windows
    assert (window.start, window.end, window.filled) == (40, 400, False)
    assert window.result.startswith(
        "left alone: hold() drives another qudit's drive line, and with it filled "
    )


@pulse.kernel
def rounds(a, b, c, n: int):
    da = get_drive_line(a)
    db = get_drive_line(b)
    dc = get_drive_line(c)
    for _ in range(n):
        drive(da, square(40, 0.1))
        drive(db, square(40, 0.1))
        drive(dc, square(400, 0.1))
        sync(da, db, dc)


def test_a_window_in_a_kept_loop_is_filled_in_every_round_and_the_loop_stays_kept():
    program = _held(rounds, Q[0], Q[1], Q[2], 1000)
    assert [(w.start, w.end, w.rounds, w.filled) for w in program.idle_windows] == [
        (40, 400, 1000, True)
    ]
    assert re.search(r"scf\.for", program.mlir())
    starts = [e.start for e in program.schedule if e.kind == "drive" and e.line == 1]
    assert starts[:4] == [0, 120, 400, 520]


# -- What a fill still may not do ---------------------------------------------


@pulse.kernel
def reads_a_neighbour(q, window):
    drive(get_drive_line(q), square(100, 0.05))
    readout(get_readout_line(NEXT[q]), square(100, 0.05))


@pulse.kernel
def shifts_a_neighbours_tone(q, window):
    line = get_drive_line(NEXT[q])
    shift_phase(line.tone, 0.5)
    drive(line, square(100, 0.05))


@pulse.kernel
def plays_its_tone_on_a_neighbour(q, window):
    own = get_drive_line(q)
    drive(own, square(100, 0.05))
    drive(get_drive_line(NEXT[q]), square(100, 0.05), tone=own.tone)


@pulse.kernel
def too_long_for_a_neighbour(q, window):
    drive(get_drive_line(q), square(100, 0.05))
    drive(get_drive_line(NEXT[q]), square(window + 8, 0.2))


@pytest.mark.parametrize(
    ("fill", "error", "message"),
    [
        (
            # The kernel holds no readout line of the neighbour: an anchored
            # fill plays only on lines the kernel holds.
            reads_a_neighbour,
            pulse.CompilationError,
            r"fill reads_a_neighbour\(\) fetches a readout line the kernel does not hold",
        ),
        (
            plays_its_tone_on_a_neighbour,
            pulse.CompilationError,
            r"plays a tone that is not its drive line's own",
        ),
        (
            shifts_a_neighbours_tone,
            pulse.CompilationError,
            r"leaves the phase of qudit 1's tone shifted by 0.5 rad",
        ),
        (
            too_long_for_a_neighbour,
            pulse.CompilationError,
            r"takes 368 cycles on qudit 1's drive line, 8 more than its window of 360 cycles",
        ),
    ],
)
def test_what_a_fill_may_not_do_on_a_neighbours_line_is_refused(fill, error, message):
    with pytest.raises(error, match=message):
        _held(middle, Q[0], Q[1], Q[2], fill=fill)


@pulse.kernel
def turns_and_back(q, window):
    line = get_drive_line(NEXT[q])
    shift_phase(line.tone, 0.5)
    drive(line, square(100, 0.05))
    shift_phase(line.tone, -0.5)
    drive(get_drive_line(q), square(100, 0.05))


def test_a_neighbours_tone_shifted_and_back_is_a_fill():
    (window,) = _held(middle, Q[0], Q[1], Q[2], fill=turns_and_back).idle_windows
    assert window.filled


def _coupled():
    """Three tunable qudits, the last two joined by a coupling line."""
    from cudaq_pulse.quantum_systems import Coupling, PhysicalQudit
    from cudaq_pulse.quantum_systems.tuning import ExchangeControl, FluxTuning

    tuning = FluxTuning(ec_hz=1.65e8, ej_max_hz=2.6e10, asymmetry=0.47, idle_flux=0.0)
    exchange = ExchangeControl(
        unit="flux_quantum", amplitudes=(-0.4, 0.0, 0.4), exchange_hz=(9.0e6, 4.0e6, 9.0e6)
    )
    return pulse.quantum_system(
        name="coupled-neighbour",
        qudits={
            i: PhysicalQudit(
                i, 5.0e9 + 1.0e8 * i, 50.0, 30.0, anharmonicity_hz=-3.0e8, tuning=tuning
            )
            for i in range(3)
        },
        couplings=[Coupling((1, 2), 4.0e6, control=exchange)],
    )


@pytest.mark.parametrize("drives_neighbour", [False, True])
def test_a_neighbour_a_coupling_line_reaches_during_the_window_is_busy(drives_neighbour):
    qs = _coupled()
    a, b, c = qs.qudits[0], qs.qudits[1], qs.qudits[2]

    @pulse.kernel
    def fill(q, window):
        drive(get_drive_line(q), square(40, 0.05))
        drive(get_drive_line(b), square(40, 0.1))

    @pulse.kernel
    def coupled(x, y, z, on_y: int):
        dx, cy = get_drive_line(x), get_coupling_line(y)
        drive(dx, square(40, 0.1))
        if on_y:
            drive(get_drive_line(y), square(40, 0.1))
        wait(cy, 100)
        drive(cy, square(200, 0.1))
        sync(dx, cy)
        drive(dx, square(40, 0.1))

    rule = pulse.IdleReplacement(fill, threshold=100 * pulse.ns, qudits=[a])
    program = (
        pulse.compile(coupled, schedule="asap")
        .replace_idle(rule)
        .lower(a, b, c, int(drives_neighbour))
    )
    (window,) = program.idle_windows
    assert (window.start, window.end, window.filled) == (40, 300, False)
    assert window.result == (
        "left alone: fill() drives qudit 1's drive line, and qudit 1 is busy from 100 to 300"
    )


SMALL = {Q[0]: Q[1]}


@pulse.kernel
def small(q, window):
    drive(get_drive_line(q), square(40, 0.05))
    drive(get_drive_line(SMALL[q]), square(40, 0.2))


@pulse.kernel
def read_in_a_loop(a, b, n: int):
    # b has no drive line: its readout in a kept loop runs on past a's
    # window's start in its later rounds only.
    da, rb = get_drive_line(a), get_readout_line(b)
    drive(da, square(240, 0.1))
    for _ in range(n):
        readout(rb, square(100, 0.05))
    sync(da, rb)
    drive(da, square(40, 0.1))


@pytest.mark.parametrize("schedule", ["asap", "rcp"])
@pytest.mark.parametrize("n", [10, 1000])
def test_a_neighbour_read_out_in_later_rounds_of_a_loop_is_busy(schedule, n):
    rule = pulse.IdleReplacement(small, threshold=100, qudits=[Q[0]])
    program = (
        pulse.compile(read_in_a_loop, schedule=schedule).replace_idle(rule).lower(Q[0], Q[1], n)
    )
    (window,) = program.idle_windows
    assert (window.start, window.end, window.filled) == (240, 100 * n, False)
    assert window.result == (
        f"left alone: small() drives qudit 1's drive line, and qudit 1 is busy from 240 "
        f"to {100 * n}"
    )


@pytest.mark.parametrize("schedule", ["asap", "rcp"])
@pytest.mark.parametrize("n", [10, 1000])
def test_a_neighbour_a_coupling_line_reaches_in_later_rounds_of_a_loop_is_busy(schedule, n):
    qs = _coupled()
    a, b, c = qs.qudits[0], qs.qudits[1], qs.qudits[2]

    @pulse.kernel
    def fill(q, window):
        drive(get_drive_line(q), square(40, 0.05))
        drive(get_drive_line(b), square(40, 0.1))

    @pulse.kernel
    def pulsed_in_a_loop(x, y, z, rounds: int):
        dx, cy = get_drive_line(x), get_coupling_line(y)
        drive(dx, square(240, 0.1))
        for _ in range(rounds):
            drive(cy, square(100, 0.1))
        sync(dx, cy)
        drive(dx, square(40, 0.1))

    rule = pulse.IdleReplacement(fill, threshold=100 * pulse.ns, qudits=[a])
    program = (
        pulse.compile(pulsed_in_a_loop, schedule=schedule).replace_idle(rule).lower(a, b, c, n)
    )
    (window,) = program.idle_windows
    assert (window.start, window.end, window.filled) == (240, 100 * n, False)
    assert window.result == (
        f"left alone: fill() drives qudit 1's drive line, and qudit 1 is busy from 240 to {100 * n}"
    )


@pulse.kernel
def b_phase(a, b, c):
    # b idles from 8 to 400 but for a sync at 200, where its tone turns.
    da, db, dc = get_drive_line(a), get_drive_line(b), get_drive_line(c)
    drive(da, square(40, 0.1))
    drive(db, square(8, 0.1))
    drive(dc, square(200, 0.1))
    sync(dc, db)
    shift_phase(db.tone, 0.3)
    drive(dc, square(200, 0.1))
    sync(da, dc, db)
    drive(da, square(40, 0.1))
    drive(db, square(40, 0.1))


@pytest.mark.parametrize("schedule", ["asap", "rcp"])
def test_a_neighbour_whose_line_a_sync_meets_in_the_window_is_left_alone(schedule):
    rule = pulse.IdleReplacement(small, threshold=100, qudits=[Q[0]])
    (window,) = (
        pulse.compile(b_phase, schedule=schedule)
        .replace_idle(rule)
        .lower(Q[0], Q[1], Q[2])
        .idle_windows
    )
    assert (window.start, window.end, window.filled) == (40, 400, False)
    assert window.result == (
        "left alone: small() drives qudit 1's drive line, and a sync of qudit 1's drive line "
        "meets at 200"
    )


@pulse.kernel
def read_after_rounds(a, b, c, n: int):
    # a's window is in a kept loop; b, with no drive line, is read out once,
    # at 1000, which meets the window of a later round only.
    da, dc, rb = get_drive_line(a), get_drive_line(c), get_readout_line(b)
    wait(rb, 1000)
    readout(rb, square(100, 0.05))
    for _ in range(n):
        drive(da, square(40, 0.1))
        drive(dc, square(400, 0.1))
        sync(da, dc)


def test_a_neighbour_read_out_during_a_later_round_of_the_window_is_busy():
    rule = pulse.IdleReplacement(small, threshold=100, qudits=[Q[0]])
    program = (
        pulse.compile(read_after_rounds, schedule="asap")
        .replace_idle(rule)
        .lower(Q[0], Q[1], Q[2], 10)
    )
    (window,) = program.idle_windows
    assert (window.start, window.end, window.filled) == (40, 400, False)
    assert window.result == (
        "left alone: small() drives qudit 1's drive line, and qudit 1 is busy from 1000 to 1100"
    )


@pulse.kernel
def held_and_busy_after_rounds(a, b, c, d, n: int, at: int, how: int):
    # As read_after_rounds, with b's drive line held: b idles from 8 to the
    # end, and its readout (how 0), a pulse at its tone from d's line (1) or
    # a pulse on its own line (2), at `at`, meets the window of a later round
    # only.
    da, db, dc = get_drive_line(a), get_drive_line(b), get_drive_line(c)
    drive(db, square(8, 0.1))
    for _ in range(n):
        drive(da, square(40, 0.1))
        drive(dc, square(400, 0.1))
        sync(da, dc)
    if how == 2:
        dd = get_drive_line(d)
        wait(dd, at)
        sync(db, dd)
        drive(db, square(100, 0.05))
        sync(db, da)
    elif how == 1:
        dd = get_drive_line(d)
        wait(dd, at)
        drive(dd, square(100, 0.05), tone=db.tone)
        sync(db, dd, da)
    else:
        rb = get_readout_line(b)
        wait(rb, at)
        readout(rb, square(100, 0.05))
        sync(db, rb, da)
    drive(db, square(8, 0.1))


@pytest.mark.parametrize("schedule", ["asap", "rcp"])
@pytest.mark.parametrize("n", [4, 1000])
@pytest.mark.parametrize("align", ["center", "start", "end"])
@pytest.mark.parametrize("at", [1250, 1380, 1500])
@pytest.mark.parametrize("how", [0, 1, 2])
def test_a_neighbour_with_a_drive_line_busy_during_a_later_round_is_busy(
    schedule, n, align, at, how
):
    rule = pulse.IdleReplacement(small, threshold=100, qudits=[Q[0]], align=align)
    program = (
        pulse.compile(held_and_busy_after_rounds, schedule=schedule)
        .replace_idle(rule)
        .lower(Q[0], Q[1], Q[2], Q[3], n, at, how)
    )
    (window,) = program.idle_windows
    assert (window.start, window.end, window.filled) == (40, 400, False)
    busy = re.fullmatch(
        r"left alone: small\(\) drives qudit 1's drive line, and qudit 1 is busy from "
        r"(\d+) to (\d+)",
        window.result,
    )
    assert busy is not None, window.result
    start, end = int(busy[1]), int(busy[2])
    # Where the scheduler places it: as written under asap; rcp may place a
    # pulse that waits on nothing later, still in a round of the window.
    assert end - start == 100 and (start == at or schedule == "rcp")
