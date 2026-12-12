# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Idle replacement with an anchored fill: a fill of one qudit's window
that also plays on lines other qudits have in the kernel (drives, reads
out, waits), up to a syndrome-extraction round on seventeen qudits."""

from __future__ import annotations

import cudaq_pulse as pulse
import pytest
from cudaq_pulse import ControlSystem
from cudaq_pulse.classical import Link

from tests._handles import Q

_MACHINE = ControlSystem(links={"decoder": Link(fixed_ns=100, feedback_ns=50)})
_POLICIES = ["asap", "alap", "rcp", "alap_rcp"]


@pulse.classical(max_latency_ns=0, link="decoder")
def enqueue(bits: pulse.Bits) -> None: ...


@pulse.classical(max_latency_ns=5000, link="decoder")
def decode(bits: pulse.Bits) -> pulse.Length[pulse.Bits, 1]:
    return pulse.Bits([bits[0]])


def _events(program):
    return sorted((e.kind, e.qudit, e.start, e.end) for e in program.schedule)


def _pulses(program):
    return [e for e in _events(program) if e[0] != "wait"]


def _added(kernel, *args, fill, schedule="asap", control=None, **settings):
    compiled = pulse.compile(kernel, schedule=schedule, control_system=control)
    plain = compiled.lower(*args)
    rule = pulse.IdleReplacement(fill, **({"threshold": 400, "qudits": [Q[0]]} | settings))
    filled = compiled.replace_idle(rule).lower(*args)
    was, now = _events(plain), _events(filled)
    # Every operation of the kernel keeps its time, and the program its length.
    assert [event for event in now if event in was] == was
    assert filled.duration == plain.duration
    return filled, [event for event in now if event not in was]


# -- Two qudits -------------------------------------------------------------------


@pulse.kernel
def pair_idles(d, a, b):
    """d and a idle from 40 to 3040 while b drives; a's readout line is held."""
    ld = get_drive_line(d)
    la = get_drive_line(a)
    lb = get_drive_line(b)
    ra = get_readout_line(a)
    drive(ld, square(40, 0.1))
    drive(la, square(40, 0.1))
    drive(lb, square(40, 0.1))
    sync(ld, la, ra, lb)
    drive(lb, square(3000, 0.01))
    sync(ld, la, ra, lb)
    drive(ld, square(40, 0.1))
    drive(la, square(40, 0.1))
    sync(ld, ra)
    return readout(ra, square(200, 0.05))


PARTNER = {Q[0]: Q[1]}


@pulse.kernel
def pair_round(qudit, window):
    """Turn both, a slot, turn both, read the partner out and flip it back
    if it was excited: written at qudit's window."""
    ld = get_drive_line(qudit)
    la = get_drive_line(PARTNER[qudit])
    ra = get_readout_line(PARTNER[qudit])
    sync(ld, la, ra)
    drive(ld, square(40, 0.1))
    drive(la, square(40, 0.1))
    sync(ld, la)
    wait(ld, 196)
    wait(la, 196)
    drive(ld, square(40, 0.1))
    drive(la, square(40, 0.1))
    sync(ld, la, ra)
    outcome = readout(ra, square(200, 0.05))
    sync(ld, la, ra)
    if outcome:
        drive(la, square(40, 0.2))
    sync(ld, la, ra)


@pytest.mark.parametrize("schedule", _POLICIES)
def test_an_anchored_fill_drives_and_reads_out_on_its_partners_lines(schedule):
    program, added = _added(
        pair_idles, Q[0], Q[1], Q[2], fill=pair_round, schedule=schedule, align="start"
    )
    (window,) = program.idle_windows
    if schedule == "alap_rcp":
        # As on the branch with group=: the policy's drive lanes would move
        # another operation.
        assert not window.filled and "drive lanes" in window.result
        return
    # A plain one-qudit row: the anchor's window.
    assert (window.qudit, window.start, window.end, window.filled) == (0, 40, 3040, True)
    assert window.result == "filled by pair_round()"
    assert [e for e in added if e[0] != "wait"] == [
        ("drive", 0, 40, 80),
        ("drive", 0, 276, 316),
        ("drive", 1, 40, 80),
        ("drive", 1, 276, 316),
        ("drive", 1, 516, 556),
        ("readout", 1, 316, 516),
    ]


def test_a_fills_readout_is_a_readout_of_the_program_in_end_order():
    program, _ = _added(pair_idles, Q[0], Q[1], Q[2], fill=pair_round, align="start")
    readouts = sorted((e.end, e.start, e.qudit) for e in program.schedule if e.kind == "readout")
    # The fill's readout ends first; the kernel's own is one column later.
    assert readouts == [(516, 316, 1), (3280, 3080, 1)]


@pulse.kernel
def partner_busy(d, a, b):
    """d idles from 40 to 3040; a drives from 1000 to 1040 in that time."""
    ld = get_drive_line(d)
    la = get_drive_line(a)
    lb = get_drive_line(b)
    ra = get_readout_line(a)
    drive(ld, square(40, 0.1))
    drive(lb, square(40, 0.1))
    sync(ld, lb, ra)
    drive(lb, square(3000, 0.01))
    wait(la, 960)
    drive(la, square(40, 0.1))
    sync(ld, la, ra, lb)
    drive(ld, square(40, 0.1))


@pytest.mark.parametrize("schedule", ["asap", "alap"])
def test_a_partner_line_that_is_busy_in_the_window_leaves_it_alone(schedule):
    compiled = pulse.compile(partner_busy, schedule=schedule)
    rule = pulse.IdleReplacement(pair_round, threshold=400, qudits=[Q[0]], align="start")
    program = compiled.replace_idle(rule).lower(Q[0], Q[1], Q[2])
    (window,) = program.idle_windows
    assert not window.filled
    assert window.result.startswith("left alone: ")
    plain = compiled.lower(Q[0], Q[1], Q[2])
    assert _events(program) == _events(plain)


@pulse.kernel
def reads_before_a_sync(qudit, window):
    # (A fill that only drives a partner's line is main's other-lines fill,
    # synced with the qudit's own line for it; one that reads out syncs.)
    ld = get_drive_line(qudit)
    ra = get_readout_line(PARTNER[qudit])
    drive(ld, square(40, 0.1))
    readout(ra, square(200, 0.05))


@pulse.kernel
def ends_out_of_step(qudit, window):
    ld = get_drive_line(qudit)
    la = get_drive_line(PARTNER[qudit])
    ra = get_readout_line(PARTNER[qudit])
    sync(ld, la, ra)
    readout(ra, square(200, 0.05))


@pulse.kernel
def shifts_a_partners_tone(qudit, window):
    ld = get_drive_line(qudit)
    la = get_drive_line(PARTNER[qudit])
    sync(ld, la)
    shift_phase(la.tone, 0.5)
    drive(la, square(40, 0.1))
    sync(ld, la)


@pytest.mark.parametrize(
    ("fill", "message"),
    [
        (
            reads_before_a_sync,
            r"plays on a line of qudit 1 before a sync of its own drive line with that line",
        ),
        (
            ends_out_of_step,
            r"ends with a line of another qudit out of step with its own drive line",
        ),
        (shifts_a_partners_tone, r"leaves its tone's phase shifted by 0.5 rad"),
    ],
)
def test_what_an_anchored_fill_may_not_do_is_refused(fill, message):
    compiled = pulse.compile(pair_idles)
    rule = pulse.IdleReplacement(fill, threshold=400, qudits=[Q[0]], align="start")
    with pytest.raises(pulse.CompilationError, match=message):
        compiled.replace_idle(rule).lower(Q[0], Q[1], Q[2])


# -- A syndrome-extraction round on seventeen qudits ------------------------------

DATA = list(range(9))
AUXILIARIES = list(range(9, 17))
PATCH = DATA + AUXILIARIES
PATCH_QUDITS = Q[0:17]
# Per layer: the (auxiliary, data) pairs that meet, one per auxiliary.
LAYERS = (
    ((9, 1), (10, 3), (11, 7), (14, 6), (15, 4), (16, 8)),
    ((9, 2), (10, 4), (11, 8), (14, 3), (15, 1), (16, 5)),
    ((10, 0), (11, 4), (12, 6), (13, 3), (14, 7), (15, 5)),
    ((10, 1), (11, 5), (12, 7), (13, 0), (14, 4), (15, 2)),
)
ROUND = 1824  # cycles of extraction(), which the first test checks


@pulse.kernel
def lines_of(qudits):
    drives = {}
    readouts = {}
    for i in PATCH:
        drives[i] = get_drive_line(qudits[i])
        readouts[i] = get_readout_line(qudits[i])
    return drives, readouts


@pulse.kernel
def barrier(drives, readouts):
    sync([drives[i] for i in PATCH], [readouts[i] for i in PATCH])


@pulse.kernel
def extraction(drives, readouts):
    """Reset the auxiliaries, four layers of two-qudit slots, read the
    auxiliaries out; returns the eight outcomes."""
    for i in AUXILIARIES:
        sync(drives[i], readouts[i])
        outcome = readout(readouts[i], square(400, 0.05))
        sync(drives[i], readouts[i])
        if outcome:
            drive(drives[i], square(80, 0.2))
    barrier(drives, readouts)
    for i in AUXILIARIES:
        drive(drives[i], square(80, 0.1))
    for layer in LAYERS:
        barrier(drives, readouts)
        for auxiliary, data in layer:
            sync(drives[auxiliary], drives[data])
            wait(drives[auxiliary], 196)
            wait(drives[data], 196)
    barrier(drives, readouts)
    for i in AUXILIARIES:
        drive(drives[i], square(80, 0.1))
    barrier(drives, readouts)
    syndrome = [readout(readouts[i], square(400, 0.05)) for i in AUXILIARIES]
    barrier(drives, readouts)
    return syndrome


@pulse.kernel
def rounds_fill(qudit, window):
    """As many whole extraction rounds as the anchor's window holds, on
    the patch (PATCH_QUDITS), each round's eight outcomes sent on."""
    drives, readouts = lines_of(PATCH_QUDITS)
    barrier(drives, readouts)
    for _ in range(window // ROUND):
        enqueue.submit(extraction(drives, readouts))


@pulse.kernel
def held_by_a_neighbour(qudits, hold: int, by_hand: int):
    """An extraction, the patch idle while a neighbour plays, an extraction."""
    drives, readouts = lines_of(qudits)
    neighbour = get_drive_line(qudits[17])
    barrier(drives, readouts)
    enqueue.submit(extraction(drives, readouts))
    sync(drives[0], neighbour)
    for _ in range(by_hand):
        enqueue.submit(extraction(drives, readouts))
    drive(neighbour, square(hold, 0.01))
    sync([drives[i] for i in PATCH], [readouts[i] for i in PATCH], neighbour)
    enqueue.submit(extraction(drives, readouts))


def test_an_extraction_round_lasts_what_the_fill_takes_it_to():
    @pulse.kernel
    def one(qudits):
        drives, readouts = lines_of(qudits)
        barrier(drives, readouts)
        extraction(drives, readouts)

    program = pulse.compile(one, schedule="asap", control_system=_MACHINE).lower(Q[0:17])
    assert max(e.end for e in program.schedule) == ROUND


@pytest.mark.parametrize("schedule", ["asap", "alap"])
def test_extraction_rounds_fill_a_patch_that_a_neighbour_holds_up(schedule):
    hold = 2 * ROUND + 1000
    compiled = pulse.compile(held_by_a_neighbour, schedule=schedule, control_system=_MACHINE)
    plain = compiled.lower(Q[0:18], hold, 0)
    rule = pulse.IdleReplacement(rounds_fill, threshold=ROUND, qudits=[Q[0]], align="start")
    program = compiled.replace_idle(rule).lower(Q[0:18], hold, 0)
    (window,) = program.idle_windows
    assert window.qudit == 0 and window.filled and window.end - window.start == hold
    assert window.result == "filled by rounds_fill()"
    was, now = _events(plain), _events(program)
    assert [event for event in now if event in was] == was
    assert program.duration == plain.duration
    # Two rounds: 32 readouts and two requests more.
    assert sum(e.kind == "readout" for e in program.schedule) == 32 + sum(
        e.kind == "readout" for e in plain.schedule
    )
    assert len(program.classical_report()) == len(plain.classical_report()) + 2
    # The program with the two rounds written by hand plays the same.
    by_hand = compiled.lower(Q[0:18], hold, 2)
    assert _pulses(program) == _pulses(by_hand)


@pulse.kernel
def held_by_an_answer(qudits, by_hand: int):
    """An extraction, the patch idle while a decoder answer is pending, a
    correction on one data qudit, an extraction."""
    drives, readouts = lines_of(qudits)
    barrier(drives, readouts)
    fix = decode.submit(extraction(drives, readouts)).result()
    barrier(drives, readouts)
    for _ in range(by_hand):
        enqueue.submit(extraction(drives, readouts))
    if fix[0]:
        drive(drives[0], square(80, 0.2))
    barrier(drives, readouts)
    enqueue.submit(extraction(drives, readouts))


@pytest.mark.parametrize("schedule", ["asap", "alap"])
def test_extraction_rounds_fill_a_patch_that_waits_for_a_decoders_answer(schedule):
    # A fill that reads out writes its loops out: its five rounds are under
    # the compilation's unroll_threshold here (a rolled loop of such a fill
    # is refused, below).
    compiled = pulse.compile(
        held_by_an_answer, schedule=schedule, control_system=_MACHINE, unroll_threshold=64
    )
    plain = compiled.lower(Q[0:17], 0)
    rule = pulse.IdleReplacement(rounds_fill, threshold=ROUND, qudits=[Q[0]], align="start")
    program = compiled.replace_idle(rule).lower(Q[0:17], 0)
    (window,) = program.idle_windows
    # The fill is written on the corrected qudit's line, before the branch
    # on the answer: its window is the one that ends where the branch begins.
    assert (window.qudit, window.filled) == (0, True)
    count = (window.end - window.start) // ROUND
    assert count >= 4
    was, now = _events(plain), _events(program)
    assert [event for event in now if event in was] == was
    assert program.duration == plain.duration
    report = program.classical_report()
    assert [c.function for c in report].count("enqueue") == count + 1
    (answer,) = [c for c in report if c.function == "decode"]
    (before,) = [c for c in plain.classical_report() if c.function == "decode"]
    assert (answer.submit_cycles, answer.due_cycles, answer.taken_cycles) == (
        before.submit_cycles,
        before.due_cycles,
        before.taken_cycles,
    )
    by_hand = pulse.compile(
        held_by_an_answer, schedule=schedule, control_system=_MACHINE, unroll_threshold=64
    ).lower(Q[0:17], count)
    assert _pulses(program) == _pulses(by_hand)


def test_a_rolled_loop_of_an_anchored_fill_is_refused():
    compiled = pulse.compile(held_by_an_answer, control_system=_MACHINE)
    rule = pulse.IdleReplacement(rounds_fill, threshold=ROUND, qudits=[Q[0]], align="start")
    # The window ends where the branch on the answer begins, where only a
    # fill that reads out may be written: this one is, and is refused there.
    with pytest.raises(pulse.CompilationError, match="has a loop of its own"):
        compiled.replace_idle(rule).lower(Q[0:17], 0)
