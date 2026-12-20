# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Idle replacement with fills that do more than drive: a wait given as a
time, a readout of the fill's own qudit, a sync of its two lines, a branch
on what it read, and requests to classical functions; what is checked of
each, and what stays refused."""

from __future__ import annotations

import os
import sys
import weakref

import cudaq_pulse as pulse
import pytest
from cudaq_pulse import ControlSystem, _idle, _idle_fills, _idle_reads, _idle_windows
from cudaq_pulse.classical import Link

from tests._handles import Q


@pytest.fixture(autouse=True)
def _nothing_seen_before():
    """Each test starts with no fill seen to read out in an earlier one
    (``_idle_reads._READ_OUT``): what it counts does not depend on the order."""
    _idle_reads._READ_OUT.clear()
    yield
    _idle_reads._READ_OUT.clear()


_MACHINE = ControlSystem(links={"host": Link(fixed_ns=100), "narrow": Link(fixed_ns=100, slots=1)})
_POLICIES = ["asap", "alap", "rcp", "alap_rcp"]
_ALIGNS = ["start", "center", "end"]


@pulse.classical(max_latency_ns=0, link="host")
def note(value: int) -> None: ...


@pulse.classical(max_latency_ns=0, link="host")
def enqueue(bits: pulse.Bits) -> None: ...


@pulse.classical(max_latency_ns=0, link="narrow")
def crowd(bits: pulse.Bits) -> None: ...


@pulse.classical(max_latency_ns=50, link="host")
def decide(bits: pulse.Bits) -> pulse.Length[pulse.Bits, 1]:
    return pulse.Bits([bits[0]])


@pulse.kernel
def host(a, b):
    """a idles from 40 to 2040 while b plays; a's readout line is held."""
    da = get_drive_line(a)
    db = get_drive_line(b)
    ra = get_readout_line(a)
    drive(da, square(40, 0.1))
    drive(db, square(40, 0.1))
    sync(da, db, ra)
    drive(db, square(2000, 0.01))
    sync(da, db, ra)  # ends the window
    drive(da, square(40, 0.1))
    sync(da, ra)
    return readout(ra, square(200, 0.05))


@pulse.kernel
def host_without_readout_line(a, b):
    da = get_drive_line(a)
    db = get_drive_line(b)
    drive(da, square(40, 0.1))
    drive(db, square(40, 0.1))
    sync(da, db)
    drive(db, square(2000, 0.01))
    sync(da, db)
    drive(da, square(40, 0.1))


@pulse.kernel
def host_ends_at_a_drive(a, b):
    """As host, but the window ends at a's own drive: nothing syncs its
    readout line there."""
    da = get_drive_line(a)
    db = get_drive_line(b)
    ra = get_readout_line(a)
    drive(da, square(40, 0.1))
    drive(db, square(40, 0.1))
    sync(da, db)
    drive(db, square(2000, 0.01))
    sync(da, db)
    drive(da, square(40, 0.1))
    sync(da, ra)
    return readout(ra, square(200, 0.05))


@pulse.kernel
def rounds(a, b, n: int):
    """The same idle in every round of a loop."""
    da = get_drive_line(a)
    db = get_drive_line(b)
    ra = get_readout_line(a)
    for _ in range(n):
        drive(da, square(40, 0.1))
        drive(db, square(40, 0.1))
        sync(da, db, ra)
        drive(db, square(2000, 0.01))
        sync(da, db, ra)


@pulse.kernel
def timed_wait(qudit, window):
    line = get_drive_line(qudit)
    drive(line, square(40, 0.1))
    wait(line, 98 * pulse.ns)
    drive(line, square(40, 0.1))


@pulse.kernel
def timed_drive(qudit, window):
    line = get_drive_line(qudit)
    drive(line, square(40, 0.1))
    wait(line, 196)
    drive(line, square(40, 0.1))


@pulse.kernel
def measure(qudit, window):
    line = get_drive_line(qudit)
    readout_line = get_readout_line(qudit)
    drive(line, square(40, 0.1))
    sync(line, readout_line)
    readout(readout_line, square(200, 0.05))
    sync(line, readout_line)


@pulse.kernel
def reset(qudit, window):
    line = get_drive_line(qudit)
    readout_line = get_readout_line(qudit)
    sync(line, readout_line)
    outcome = readout(readout_line, square(200, 0.05))
    sync(line, readout_line)
    if outcome:
        drive(line, square(40, 0.2))


@pulse.kernel
def measure_and_send(qudit, window):
    line = get_drive_line(qudit)
    readout_line = get_readout_line(qudit)
    drive(line, square(40, 0.1))
    sync(line, readout_line)
    enqueue.submit([readout(readout_line, square(200, 0.05))])
    sync(line, readout_line)


@pulse.kernel
def readout_last(qudit, window):
    line = get_drive_line(qudit)
    readout_line = get_readout_line(qudit)
    drive(line, square(40, 0.1))
    sync(line, readout_line)
    readout(readout_line, square(200, 0.05))


def _program(kernel, *args, fill, schedule="asap", control=None, **settings):
    rule = pulse.IdleReplacement(fill, **({"threshold": 100} | settings))
    compiled = pulse.compile(kernel, schedule=schedule, control_system=control)
    return compiled.replace_idle(rule).lower(*args)


def _plain(kernel, *args, schedule="asap", control=None):
    return pulse.compile(kernel, schedule=schedule, control_system=control).lower(*args)


def _events(program):
    return sorted((e.kind, e.qudit, e.start, e.end) for e in program.schedule)


def _added(kernel, *args, fill, schedule="asap", control=None, **settings):
    """What the fill adds to the program, which keeps its own operations
    where they were and its length."""
    filled = _program(kernel, *args, fill=fill, schedule=schedule, control=control, **settings)
    plain = _plain(kernel, *args, schedule=schedule, control=control)
    was, now = _events(plain), _events(filled)
    assert [event for event in now if event in was] == was
    assert filled.duration == plain.duration
    return filled, [event for event in now if event not in was]


def _window(program, qudit=0):
    (window,) = [w for w in program.idle_windows if w.qudit == qudit and w.filled]
    return window


# -- A wait given as a time ---------------------------------------------------


def test_a_wait_given_as_a_time_counts_as_its_cycles():
    program, added = _added(host, Q[0], Q[1], fill=timed_wait, align="start")
    assert _window(program).result == "filled by timed_wait()"
    assert [e for e in added if e[0] != "wait" or e[3] - e[2] == 196] == [
        ("drive", 0, 40, 80),
        ("drive", 0, 276, 316),
        ("wait", 0, 80, 276),
    ]


def test_a_wait_of_a_time_that_is_not_whole_cycles_is_refused_as_in_any_kernel():
    @pulse.kernel
    def odd(qudit, window):
        line = get_drive_line(qudit)
        drive(line, square(40, 0.1))
        wait(line, 0.3 * pulse.ns)

    with pytest.raises(pulse.CompilationError) as raised:
        _program(host, Q[0], Q[1], fill=odd)
    assert str(raised.value).startswith(
        "wait(): duration 0.3 ns is 0.6 cycles of the 2 GHz program clock, and durations are "
        "whole cycles"
    )


# -- A readout, a sync and a branch on the fill's own qudit --------------------


@pytest.mark.each_value
@pytest.mark.parametrize("schedule", _POLICIES)
@pytest.mark.parametrize("align", _ALIGNS)
def test_a_fill_that_reads_its_qudit_out_is_written_into_its_window(schedule, align):
    program, added = _added(host, Q[0], Q[1], fill=measure, schedule=schedule, align=align)
    window = _window(program)
    assert window.result == "filled by measure()"
    drives = [e for e in added if e[0] == "drive"]
    readouts = [e for e in added if e[0] == "readout"]
    assert len(drives) == 1 and len(readouts) == 1
    # The fill is 40 + 200 cycles long: the readout follows its drive.
    assert readouts[0][2] == drives[0][3]
    spare = window.cycles - 240
    lead = {"start": 0, "center": spare // 2, "end": spare}[align]
    assert drives[0][2] == window.start + lead
    assert readouts[0][3] <= window.end


@pytest.mark.parametrize("schedule", ["asap", "alap"])
def test_an_active_reset_is_a_fill(schedule):
    program, added = _added(host, Q[0], Q[1], fill=reset, schedule=schedule, align="start")
    window = _window(program)
    assert [(kind, end - start) for kind, _, start, end in added if kind != "wait"] == [
        ("drive", 40),
        ("readout", 200),
    ]
    readout_ = next(e for e in added if e[0] == "readout")
    flip = next(e for e in added if e[0] == "drive")
    assert readout_[2] == window.start and flip[2] == readout_[3]


def test_a_fill_that_reads_out_is_compiled_once_more_and_one_that_drives_is_not(monkeypatch):
    import cudaq_pulse._idle_windows as windows

    traces = []
    import cudaq_pulse._idle_fills as fills

    for record in (windows.Sites, fills.FillSites):

        def counted(self, builder, tracer, attach=record.attach, name=record.__name__):
            traces.append(name)
            return attach(self, builder, tracer)

        monkeypatch.setattr(record, "attach", counted)
    # A fill that only drives: the program, and the program with its fills,
    # traced as such a fill always was.
    compiled = pulse.compile(host).replace_idle(
        pulse.IdleReplacement(timed_drive, threshold=100, align="start")
    )
    compiled.lower(Q[0], Q[1])
    assert traces == ["Sites", "Sites"]
    # A fill that reads out says so when its first other op is traced: that
    # trace is left, and the program is compiled the other way: without
    # the rule, to read the lengths, and with the fills.
    del traces[:]
    compiled = pulse.compile(host).replace_idle(
        pulse.IdleReplacement(measure, threshold=100, align="start")
    )
    compiled.lower(Q[0], Q[1])
    # Then the fill alone where it read out, to know when to ask again.
    assert traces == ["Sites", "Sites", "FillSites", "FillSites", "FillSites", "Sites"]
    # The compiled kernel knows from then on that its fill reads out: the
    # other way at once (which gives specialize's program for a program
    # where the fill reads nothing).
    del traces[:]
    compiled.lower(Q[1], Q[0])
    assert traces == ["FillSites", "FillSites", "FillSites"]


def test_a_fill_that_reads_out_fills_every_round_of_a_rolled_loop():
    program, _ = _added(rounds, Q[0], Q[1], 50, fill=measure, align="start")
    window = _window(program)
    assert window.rounds == 50
    assert sum(e.kind == "readout" for e in program.schedule) == 50


@pulse.kernel
def long(qudit, window):
    line = get_drive_line(qudit)
    readout_line = get_readout_line(qudit)
    drive(line, square(40, 0.1))
    sync(line, readout_line)
    readout(readout_line, square(2000, 0.05))
    sync(line, readout_line)


@pytest.mark.parametrize("schedule", _POLICIES)
def test_a_fill_longer_than_its_window_on_its_two_lines_leaves_the_window_alone(schedule):
    # Its length is the schedule's, which no threshold foresees: under
    # every policy the window is left alone, and the program is the plain one.
    program = _program(host, Q[0], Q[1], fill=long, schedule=schedule, qudits=[Q[0]])
    (window,) = program.idle_windows
    assert window.result == "left alone: long() takes 2040 cycles here, 40 more than the window"
    assert _events(program) == _events(_plain(host, Q[0], Q[1], schedule=schedule))


def test_a_fill_must_sync_its_two_lines_around_what_it_does_on_the_readout_line():
    # Its readout is then one stretch with its pulses, whatever the policy
    # and in every round of a loop.
    with pytest.raises(pulse.CompilationError) as raised:
        _program(host_ends_at_a_drive, Q[0], Q[1], fill=readout_last, schedule="alap")
    assert str(raised.value).startswith(
        "idle replacement: fill readout_last() ends on its readout line with its two lines out "
        "of step (end with sync(line, readout_line)); in this version"
    )

    @pulse.kernel
    def unsynced(qudit, window):
        line = get_drive_line(qudit)
        readout_line = get_readout_line(qudit)
        drive(line, square(40, 0.1))
        readout(readout_line, square(200, 0.05))
        sync(line, readout_line)

    with pytest.raises(pulse.CompilationError) as raised:
        _program(host, Q[0], Q[1], fill=unsynced)
    assert str(raised.value).startswith(
        "idle replacement: fill unsynced() uses its readout line before a sync of its two "
        "lines (start with sync(line, readout_line)); in this version"
    )
    assert raised.value.code == pulse.ErrorCode.UNSUPPORTED_CONSTRUCT


def test_a_readout_line_the_kernel_does_not_hold_is_refused():
    with pytest.raises(pulse.CompilationError) as raised:
        _program(host_without_readout_line, Q[0], Q[1], fill=measure)
    assert str(raised.value).startswith(
        "idle replacement: fill measure() fetches a readout line the kernel does not hold "
        "(fetch the qudit's readout line in the kernel, before the window); in this version "
        "a fill plays on its own qudit's drive line and readout line and nothing else"
    )
    assert raised.value.code == pulse.ErrorCode.UNSUPPORTED_CONSTRUCT


# -- Requests to classical functions -------------------------------------------


@pytest.mark.parametrize("schedule", ["asap", "alap"])
@pytest.mark.parametrize("align", _ALIGNS)
def test_a_request_that_carries_the_fills_readout_is_sent_in_the_window(schedule, align):
    program, added = _added(
        host, Q[0], Q[1], fill=measure_and_send, schedule=schedule, control=_MACHINE, align=align
    )
    window = _window(program)
    readout_ = next(e for e in added if e[0] == "readout")
    (call,) = program.classical_report()
    assert call.function == "enqueue" and call.taken_cycles is None
    assert call.submit_cycles == readout_[3]
    assert window.start <= call.submit_cycles <= window.end


def test_a_request_sent_before_the_window_is_refused():
    @pulse.kernel
    def early(qudit, window):
        drive(get_drive_line(qudit), square(40, 0.1))
        note.submit(7)

    with pytest.raises(pulse.CompilationError) as raised:
        _program(host, Q[0], Q[1], fill=early, control=_MACHINE)
    assert str(raised.value) == (
        "idle replacement: fill early() sends its request to note() at cycle 0, outside the "
        "window it fills: a request is sent as soon as its arguments are ready; send a "
        "readout of the fill with it"
    )
    assert raised.value.code == pulse.ErrorCode.TIMING


def test_a_request_that_delays_a_call_of_the_kernel_is_refused():
    @pulse.kernel
    def calling(a, b):
        da = get_drive_line(a)
        db = get_drive_line(b)
        ra = get_readout_line(a)
        rb = get_readout_line(b)
        drive(da, square(40, 0.1))
        drive(db, square(40, 0.1))
        sync(da, db, ra, rb)
        drive(db, square(2000, 0.01))
        sync(da, db, ra, rb)  # ends the window
        crowd.submit([readout(rb, square(100, 0.05))])
        drive(da, square(40, 0.1))

    @pulse.kernel
    def in_the_way(qudit, window):
        line = get_drive_line(qudit)
        readout_line = get_readout_line(qudit)
        drive(line, square(40, 0.1))
        sync(line, readout_line)
        crowd.submit([readout(readout_line, square(200, 0.05))])
        sync(line, readout_line)

    with pytest.raises(pulse.CompilationError) as raised:
        _program(calling, Q[0], Q[1], fill=in_the_way, control=_MACHINE, align="end")
    assert str(raised.value) == (
        "idle replacement: with the idle windows of calling() filled, the call of crowd__1() "
        "submitted at cycle 2140 and due at 2340 is submitted, due or taken at another time: "
        "a request that fill in_the_way() sends holds the link it travels on; send the fill's "
        "requests on a link of their own, or one with a free slot"
    )
    assert raised.value.code == pulse.ErrorCode.TIMING


def test_taking_an_answer_in_a_fill_is_refused():
    @pulse.kernel
    def asks(qudit, window):
        line = get_drive_line(qudit)
        readout_line = get_readout_line(qudit)
        sync(line, readout_line)
        outcome = readout(readout_line, square(200, 0.05))
        sync(line, readout_line)
        if decide.submit([outcome]).result()[0]:
            drive(line, square(40, 0.2))

    with pytest.raises(pulse.CompilationError) as raised:
        _program(host, Q[0], Q[1], fill=asks, control=_MACHINE)
    assert str(raised.value).startswith(
        "idle replacement: fill asks() takes the answer of a classical function; in this "
        "version a fill plays on its own qudit's drive line and readout line and nothing else"
    )


def test_a_request_from_a_window_in_a_loop_leaves_the_window_alone():
    plain = _plain(rounds, Q[0], Q[1], 50, control=_MACHINE)
    program = _program(rounds, Q[0], Q[1], 50, fill=measure_and_send, control=_MACHINE)
    assert [(w.rounds, w.result) for w in program.idle_windows] == [
        (
            50,
            "left alone: measure_and_send() sends a request to a classical function, and the "
            "window runs more than once (in a loop), which idle replacement does not support yet",
        )
    ]
    assert _events(program) == _events(plain) and program.classical_report() == []


# -- What a fill that reads out may not do yet ----------------------------------


def _refused(fill, kernel=host, **settings):
    with pytest.raises(pulse.CompilationError) as raised:
        _program(kernel, Q[0], Q[1], fill=fill, **settings)
    assert raised.value.code == pulse.ErrorCode.UNSUPPORTED_CONSTRUCT
    tail = (
        "; in this version a fill plays on its own qudit's drive line and readout line and "
        "nothing else"
    )
    text = str(raised.value)
    assert text.startswith(f"idle replacement: fill {fill.__name__}() ") and text.endswith(tail)
    return text[len(f"idle replacement: fill {fill.__name__}() ") : -len(tail)]


def test_a_fill_that_only_reads_out_and_sends_the_bit_fills_its_window():
    @pulse.kernel
    def probe(qudit, window):
        line = get_drive_line(qudit)
        readout_line = get_readout_line(qudit)
        sync(line, readout_line)
        enqueue.submit([readout(readout_line, square(200, 0.05))])
        sync(line, readout_line)

    program, added = _added(host, Q[0], Q[1], fill=probe, control=_MACHINE, align="start")
    assert _window(program).result == "filled by probe()"
    assert [e for e in added if e[0] != "wait"] == [
        ("readout", 0, 40, 240),
        ("submit", -1, 240, 440),
    ]


def test_a_reset_fills_every_round_of_a_rolled_loop():
    program, _ = _added(rounds, Q[0], Q[1], 50, fill=reset, align="start")
    assert _window(program).rounds == 50


def test_a_branch_that_drives_in_its_else_arm_is_refused():
    @pulse.kernel
    def both(qudit, window):
        line = get_drive_line(qudit)
        readout_line = get_readout_line(qudit)
        sync(line, readout_line)
        outcome = readout(readout_line, square(200, 0.05))
        sync(line, readout_line)
        if outcome:
            drive(line, square(40, 0.2))
        else:
            wait(line, 40)

    assert _refused(both) == "plays in the else arm of a branch, which is not supported yet"


def test_a_phase_shift_in_a_branch_is_refused():
    @pulse.kernel
    def turned(qudit, window):
        line = get_drive_line(qudit)
        tone = line.tone
        readout_line = get_readout_line(qudit)
        sync(line, readout_line)
        outcome = readout(readout_line, square(200, 0.05))
        sync(line, readout_line)
        if outcome:
            tone = shift_phase(tone, 0.5)
        tone = shift_phase(tone, -0.5)
        drive(line, square(40, 0.2), tone=tone)

    assert _refused(turned) == "shifts its tone's phase in a branch"


def test_a_readout_at_another_tone_is_refused():
    @pulse.kernel
    def borrowed(qudit, window):
        line = get_drive_line(qudit)
        readout_line = get_readout_line(qudit)
        drive(line, square(40, 0.1))
        sync(line, readout_line)
        readout(readout_line, square(200, 0.05), tone=line.tone)
        sync(line, readout_line)

    assert _refused(borrowed) == "reads out at a tone that is not its readout line's own"


def test_a_fill_that_reads_out_in_a_loop_of_its_own_is_refused():
    @pulse.kernel
    def many(qudit, window):
        line = get_drive_line(qudit)
        readout_line = get_readout_line(qudit)
        drive(line, square(40, 0.1))
        sync(line, readout_line)
        for _ in range(20):
            readout(readout_line, square(40, 0.05))
        sync(line, readout_line)

    assert _refused(many) == (
        "reads out, syncs or branches and has a loop of its own, which is not supported yet "
        "(write the rounds out)"
    )


# -- Other shapes of program -----------------------------------------------------


@pulse.kernel
def two_windows(a, b):
    """a idles twice, for 2000 and for 1000 cycles."""
    da = get_drive_line(a)
    db = get_drive_line(b)
    ra = get_readout_line(a)
    drive(da, square(40, 0.1))
    drive(db, square(40, 0.1))
    sync(da, db, ra)
    drive(db, square(2000, 0.01))
    sync(da, db, ra)
    drive(da, square(40, 0.1))
    drive(db, square(40, 0.1))
    sync(da, db, ra)
    drive(db, square(1000, 0.01))
    sync(da, db, ra)
    drive(da, square(40, 0.1))


@pulse.kernel
def both_idle(a, b, c):
    """a and b idle together while c plays; both readout lines are held."""
    da = get_drive_line(a)
    db = get_drive_line(b)
    dc = get_drive_line(c)
    ra = get_readout_line(a)
    rb = get_readout_line(b)
    drive(da, square(40, 0.1))
    drive(db, square(40, 0.1))
    drive(dc, square(40, 0.1))
    sync(da, db, dc, ra, rb)
    drive(dc, square(2000, 0.01))
    sync(da, db, dc, ra, rb)
    drive(da, square(40, 0.1))
    drive(db, square(40, 0.1))


@pulse.kernel
def read_in_the_middle(a, b):
    """The kernel reads a out in the middle of a's idle: two windows in
    one stretch of idle."""
    da = get_drive_line(a)
    db = get_drive_line(b)
    ra = get_readout_line(a)
    drive(da, square(40, 0.1))
    drive(db, square(40, 0.1))
    sync(da, db, ra)
    drive(db, square(1000, 0.01))
    sync(db, ra)
    readout(ra, square(200, 0.05))
    sync(db, ra)
    drive(db, square(1000, 0.01))
    sync(da, db, ra)
    drive(da, square(40, 0.1))


@pulse.kernel
def one_at_a_time(a, b):
    """b drives where a's window starts."""
    da = get_drive_line(a)
    db = get_drive_line(b)
    ra = get_readout_line(a)
    drive(da, square(40, 0.1))
    sync(da, db, ra)
    drive(db, square(40, 0.1))
    wait(db, 1960)
    sync(da, db, ra)
    drive(da, square(40, 0.1))


@pytest.mark.parametrize("schedule", _POLICIES)
def test_two_windows_on_one_qudit_each_take_the_fill(schedule):
    program, added = _added(
        two_windows, Q[0], Q[1], fill=reset, schedule=schedule, align="center", qudits=[Q[0]]
    )
    assert [(w.start, w.end, w.result) for w in program.idle_windows] == [
        (40, 2040, "filled by reset()"),
        (2080, 3080, "filled by reset()"),
    ]
    # A reset is 240 cycles: centred in 2000 and in 1000.
    assert [e for e in added if e[0] != "wait"] == [
        ("drive", 0, 1120, 1160),
        ("drive", 0, 2660, 2700),
        ("readout", 0, 920, 1120),
        ("readout", 0, 2460, 2660),
    ]


@pytest.mark.parametrize("schedule", _POLICIES)
def test_windows_on_two_qudits_each_take_the_fill(schedule):
    program, added = _added(
        both_idle, Q[0], Q[1], Q[2], fill=measure, schedule=schedule, align="end"
    )
    assert [(w.qudit, w.start, w.end, w.filled) for w in program.idle_windows] == [
        (0, 40, 2040, True),
        (1, 40, 2040, True),
    ]
    assert [e for e in added if e[0] != "wait"] == [
        ("drive", 0, 1800, 1840),
        ("drive", 1, 1800, 1840),
        ("readout", 0, 1840, 2040),
        ("readout", 1, 1840, 2040),
    ]


@pytest.mark.parametrize("schedule", _POLICIES)
def test_a_reset_fills_every_round_of_a_rolled_loop_under_every_policy(schedule):
    program, _ = _added(rounds, Q[0], Q[1], 50, fill=reset, schedule=schedule, align="start")
    assert _window(program).rounds == 50
    reads = sorted(e.start for e in program.schedule if e.kind == "readout")
    assert len(reads) == 50 and reads[:3] == [40, 2080, 4120]


def test_a_window_that_shares_its_idle_with_another_is_left_alone_and_says_so():
    plain = _plain(read_in_the_middle, Q[0], Q[1])
    program = _program(read_in_the_middle, Q[0], Q[1], fill=measure, qudits=[Q[0]])
    reason = (
        "left alone: measure() reads out, syncs or branches, and the window shares its "
        "stretch of idle with another"
    )
    assert [(w.start, w.end, w.filled, w.result) for w in program.idle_windows] == [
        (40, 1040, False, reason),
        (1240, 2240, False, reason),
    ]
    assert _events(program) == _events(plain)
    # A fill that only drives fills both, as before.
    driven = _program(read_in_the_middle, Q[0], Q[1], fill=timed_wait, qudits=[Q[0]])
    assert [w.result for w in driven.idle_windows] == ["filled by timed_wait()"] * 2


def test_a_limit_met_only_where_the_fills_length_is_read_leaves_the_window_alone():
    from cudaq_pulse.controller import DriveLine, ReadoutLine

    from tests._handles import ladder_target

    box = pulse.Controller(
        drive_lines=[DriveLine(q) for q in range(2)],
        readout_lines=[ReadoutLine(q) for q in range(2)],
    )
    qpu = ladder_target(
        2, control_system=pulse.ControlSystem(controllers=[box], max_concurrent_drives=1)
    )
    q = qpu.qudits
    compiled = pulse.compile(one_at_a_time, schedule="asap")
    plain = compiled.lower(q[0], q[1])
    rule = pulse.IdleReplacement(measure, threshold=100, align="end")
    program = compiled.replace_idle(rule).lower(q[0], q[1])
    (window,) = program.idle_windows
    assert not window.filled and window.result == (
        "left alone: with measure() at the window's start, where its length is read, the "
        "program does not fit the control system"
    )
    assert _events(program) == _events(plain)


def test_a_fill_reads_out_a_qudit_whose_drive_line_is_shared():
    from cudaq_pulse.controller import DriveLine, ReadoutLine

    from tests._handles import ladder_target

    box = pulse.Controller(
        drive_lines=[DriveLine([0, 1]), DriveLine(2)],
        readout_lines=[ReadoutLine(q) for q in range(3)],
    )
    q = ladder_target(3, control_system=pulse.ControlSystem(controllers=[box])).qudits

    @pulse.kernel
    def on_a_shared_line(a, c):
        da = get_drive_line(a)
        dc = get_drive_line(c)
        ra = get_readout_line(a)
        drive(da, square(40, 0.1))
        drive(dc, square(40, 0.1))
        sync(da, dc, ra)
        drive(dc, square(2000, 0.01))
        sync(da, dc, ra)
        drive(da, square(40, 0.1))

    rule = pulse.IdleReplacement(measure, threshold=100, align="start", qudits=[q[0]])
    program = pulse.compile(on_a_shared_line, schedule="asap").replace_idle(rule).lower(q[0], q[2])
    assert _window(program).result == "filled by measure()"
    assert ("readout", 0, 80, 280) in _events(program)


# -- A fill's readouts are readouts of the program --------------------------------


def test_a_fills_readout_is_a_measurement_of_the_program_in_results_and_exports():
    plain = _plain(host, Q[0], Q[1])
    program = _program(host, Q[0], Q[1], fill=reset, align="start")
    # Results: one measurement more, listed where it ends in time, so the
    # kernel's own readout, which comes after the window, is the second.
    before = pulse.simulate(plain, shots_count=4, seed=1, levels=2)
    after = pulse.simulate(program, shots_count=4, seed=1, levels=2)
    assert [(m.readout, m.start_ns) for m in before.measurements] == [(0, 1040.0)]
    assert [(m.readout, m.start_ns) for m in after.measurements] == [(0, 20.0), (1, 1040.0)]
    assert before.records.shape == (4, 1) and after.records.shape == (4, 2)

    # Exports: the fill's readout is a readout event like the kernel's, in
    # both formats, where it plays.
    def readouts(exported):
        found = []

        def walk(node):
            if isinstance(node, dict):
                if node.get("kind") == "readout":
                    found.append(node["start_cycles"])
                for value in node.values():
                    walk(value)
            elif isinstance(node, list):
                for value in node:
                    walk(value)

        walk(exported)
        return found

    for version in (1, 2):
        assert readouts(plain.export_to_controller(version=version)) == [2080]
        assert readouts(program.export_to_controller(version=version)) == [40, 2080]


# -- What it costs ----------------------------------------------------------------


def test_only_a_fill_that_reads_out_is_compiled_a_third_time(monkeypatch):
    import cudaq_pulse._idle_windows as windows

    traces = []
    import cudaq_pulse._idle_fills as fills

    for record in (windows.Sites, fills.FillSites):

        def counted(self, builder, tracer, attach=record.attach, name=record.__name__):
            traces.append(name)
            return attach(self, builder, tracer)

        monkeypatch.setattr(record, "attach", counted)

    def compilations(fill, schedule, align):
        del traces[:]
        _idle_reads._READ_OUT.clear()
        _program(host, Q[0], Q[1], fill=fill, schedule=schedule, align=align)
        return traces[:]

    for schedule in _POLICIES:
        for align in _ALIGNS:
            assert compilations(timed_drive, schedule, align) == ["Sites", "Sites"]
            # The trace that the fill's first readout ends, then three
            # (then the fill alone where it did).
            assert compilations(measure, schedule, align) == (
                ["Sites"] * 2 + ["FillSites"] * 3 + ["Sites"]
            )
            # A wait given as a time is not what a fill always did either;
            # its length is not read from the schedule.
            assert compilations(timed_wait, schedule, align) == ["Sites"] * 2 + ["FillSites"] * 2
    # Once seen to read out, a fill's next program goes the other way at once.
    _program(host, Q[0], Q[1], fill=measure)
    del traces[:]
    _program(host, Q[1], Q[0], fill=measure)
    assert traces == ["FillSites"] * 3
    # A program whose idle windows are not replaced traces none of this.
    del traces[:]
    _plain(host, Q[0], Q[1])
    assert traces == []


@pulse.kernel
def read_then_idle(a, b):
    """a is read out, then idles while b plays."""
    da = get_drive_line(a)
    db = get_drive_line(b)
    ra = get_readout_line(a)
    drive(da, square(40, 0.1))
    drive(db, square(40, 0.1))
    sync(da, db, ra)
    readout(ra, square(200, 0.05))
    drive(db, square(2000, 0.01))
    sync(da, db, ra)
    drive(da, square(40, 0.1))


def test_a_window_the_kernels_own_readout_runs_after_is_left_alone_and_says_so():
    # Under alap the kernel's readout, written before a's idle, runs after
    # it: a readout of the fill, written after the kernel's, could not run
    # before it.
    plain = _plain(read_then_idle, Q[0], Q[1], schedule="alap")
    program = _program(read_then_idle, Q[0], Q[1], fill=reset, schedule="alap", qudits=[Q[0]])
    (window,) = program.idle_windows
    assert (window.start, window.end, window.filled) == (40, 1840, False)
    assert window.result == (
        "left alone: reset() uses the qudit's readout line, which is not free when the "
        "window begins (a sync of the kernel holds it, the qudit's own readout, or the time "
        "the controller takes to act on one)"
    )
    assert _events(program) == _events(plain)
    # A fill that only drives fills it, as before.
    driven = _program(read_then_idle, Q[0], Q[1], fill=timed_wait, schedule="alap", qudits=[Q[0]])
    assert [w.result for w in driven.idle_windows] == ["filled by timed_wait()"]


# -- A window that ends where a branch on the qudit begins ------------------------


@pulse.kernel
def read_idle_reset(a, b):
    """An auxiliary as an extraction round leaves it: read out, idle while
    b plays, then flipped back if it was excited."""
    da = get_drive_line(a)
    db = get_drive_line(b)
    ra = get_readout_line(a)
    drive(da, square(40, 0.1))
    drive(db, square(40, 0.1))
    sync(da, db, ra)
    outcome = readout(ra, square(200, 0.05))
    drive(db, square(2000, 0.01))
    sync(da, db, ra)
    if outcome:
        drive(da, square(40, 0.2))
    sync(da, db, ra)
    drive(da, square(40, 0.1))


@pulse.kernel
def read_idle_reset_rounds(a, b, n: int):
    da = get_drive_line(a)
    db = get_drive_line(b)
    ra = get_readout_line(a)
    for _ in range(n):
        drive(da, square(40, 0.1))
        drive(db, square(40, 0.1))
        sync(da, db, ra)
        outcome = readout(ra, square(200, 0.05))
        drive(db, square(2000, 0.01))
        sync(da, db, ra)
        if outcome:
            drive(da, square(40, 0.2))
        sync(da, db, ra)


def _decided(fill):
    return (
        f"left alone: {fill.__name__}() reads out, and the kernel has read the qudit out and "
        "acts on the outcome after this window"
    )


# The cases beside the cover each catch a fault it misses.
@pytest.mark.each_value(keep=["measure_and_send-asap"])
@pytest.mark.parametrize("schedule", _POLICIES)
@pytest.mark.parametrize("fill", [reset, measure, measure_and_send])
def test_a_fill_that_reads_the_qudit_out_is_not_written_before_a_branch_on_it(schedule, fill):
    # Between the kernel's readout and the flip the kernel decides on it,
    # a fill that reads the qudit out again (and flips it) is left out.
    plain = _plain(read_idle_reset, Q[0], Q[1], schedule=schedule, control=_MACHINE)
    program = _program(
        read_idle_reset, Q[0], Q[1], fill=fill, schedule=schedule, control=_MACHINE, qudits=[Q[0]]
    )
    assert _events(program) == _events(plain)
    assert not any(w.filled for w in program.idle_windows)
    if schedule in ("asap", "rcp"):
        # Placed as late as possible, the kernel's readout runs after the
        # idle, which is then left alone for the readout line.
        assert [w.result for w in program.idle_windows] == [_decided(fill)]


# The cases beside the cover each catch a fault it misses.
@pytest.mark.each_value(keep=["timed_drive-asap"])
@pytest.mark.parametrize("schedule", _POLICIES)
@pytest.mark.parametrize("fill", [timed_wait, timed_drive])
def test_a_fill_that_reads_nothing_out_is_not_written_before_a_branch_on_its_qudit(schedule, fill):
    # As it always was. timed_wait() is compiled the other way (its wait is
    # a time), timed_drive() never is: both leave the window alone.
    program = _program(read_idle_reset, Q[0], Q[1], fill=fill, schedule=schedule, qudits=[Q[0]])
    assert [w.result for w in program.idle_windows] == [
        "left alone: in or next to an arm of a branch"
    ]
    assert _events(program) == _events(_plain(read_idle_reset, Q[0], Q[1], schedule=schedule))


def test_a_reading_fill_is_not_written_before_a_branch_that_a_sync_in_a_loop_parts_it_from():
    # In a loop a sync ends the window; the flip decided on the kernel's
    # readout is still the next thing the kernel does on the qudit.
    plain = _plain(read_idle_reset_rounds, Q[0], Q[1], 50)
    program = _program(
        read_idle_reset_rounds, Q[0], Q[1], 50, fill=reset, align="start", qudits=[Q[0]]
    )
    assert [(w.rounds, w.result) for w in program.idle_windows] == [(50, _decided(reset))]
    assert _events(program) == _events(plain)


@pulse.kernel
def decided_flip(a, b):
    """b is read out and a decision asked for; b is flipped if the answer
    says so; later b idles while a plays."""
    da = get_drive_line(a)
    db = get_drive_line(b)
    rb = get_readout_line(b)
    sync(da, db, rb)
    x = readout(rb, square(200, 0.05))
    f = decide.submit([x]).result()
    sync(db, rb)
    if f[0]:
        drive(db, square(40, 0.2))
    drive(da, square(2500, 0.1))
    sync(da, db, rb)
    drive(db, square(40, 0.1))


def _rows(program):
    return [
        (c.compiled_name, c.submit_cycles, c.due_cycles, c.taken_cycles)
        for c in program.classical_report()
    ]


@pytest.mark.each_value
@pytest.mark.parametrize("schedule", _POLICIES)
@pytest.mark.parametrize("fill", [reset, measure, measure_and_send, timed_wait])
def test_no_fill_changes_when_the_kernels_answer_is_taken(schedule, fill):
    plain = _plain(decided_flip, Q[0], Q[1], schedule=schedule, control=_MACHINE)
    program = _program(
        decided_flip,
        Q[0],
        Q[1],
        fill=fill,
        schedule=schedule,
        control=_MACHINE,
        threshold=300,
        align="end",
        qudits=[Q[1]],
    )
    assert _rows(program)[: len(_rows(plain))] == _rows(plain)
    was, now = _events(plain), _events(program)
    assert [event for event in now if event in was] == was
    if fill is not timed_wait:
        # The window before the decided flip: not for a fill that reads out.
        assert program.idle_windows[0].result == _decided(fill)


@pulse.kernel
def answer_taken_late(a, b, c):
    """b's answer is taken where the branch on it begins, which the
    policies that place as late as possible put after b's idle."""
    da = get_drive_line(a)
    db = get_drive_line(b)
    dc = get_drive_line(c)
    ra = get_readout_line(a)
    rb = get_readout_line(b)
    rc = get_readout_line(c)
    sync(da, db, dc, ra, rb, rc)
    drive(db, square(40, 0.1))
    sync(db, rb)
    x1 = readout(rb, square(200, 0.05))
    enqueue.submit([x1])
    drive(dc, square(40, 0.1))
    drive(db, square(200, 0.1))
    sync(db, rb)
    x2 = readout(rb, square(200, 0.05))
    f2 = decide.submit([x2]).result()
    sync(db, rb)
    if f2[0]:
        drive(db, square(40, 0.2))
    wait(db, 300)
    drive(dc, square(2500, 0.1))
    sync(da, ra, rc, rb)
    drive(db, square(40, 0.1))
    sync(rb, rc, ra, db, dc, da)
    sync(da, db, dc, ra, rb, rc)
    drive(db, square(40, 0.1))


@pytest.mark.parametrize("schedule", _POLICIES)
def test_a_fill_that_only_drives_is_not_written_before_the_branch_on_the_kernels_answer(schedule):
    args = (Q[0], Q[1], Q[2])
    plain = _plain(answer_taken_late, *args, schedule=schedule, control=_MACHINE)
    program = _program(
        answer_taken_late,
        *args,
        fill=timed_drive,
        schedule=schedule,
        control=_MACHINE,
        threshold=300,
        align="end",
        qudits=[Q[1]],
    )
    # Written before the branch, the fill would let the last policy take
    # the answer 1420 cycles earlier: the window is left alone, as it was.
    assert _rows(program) == _rows(plain)
    results = [w.result for w in program.idle_windows]
    assert "left alone: in or next to an arm of a branch" in results
    was, now = _events(plain), _events(program)
    assert [event for event in now if event in was] == was


# -- Windows of one length, and a branch with two arms on the line ----------------


@pulse.kernel
def twice_alike(a, b):
    """a idles twice for 2000 cycles; between the two the kernel reads it out."""
    da = get_drive_line(a)
    db = get_drive_line(b)
    ra = get_readout_line(a)
    drive(da, square(40, 0.1))
    drive(db, square(40, 0.1))
    sync(da, db, ra)
    drive(db, square(2000, 0.01))
    sync(da, db, ra)
    drive(da, square(40, 0.1))
    sync(da, db, ra)
    readout(ra, square(200, 0.05))
    sync(da, db, ra)
    drive(db, square(2000, 0.01))
    sync(da, db, ra)
    drive(da, square(40, 0.1))


@pytest.mark.parametrize("schedule", ["asap", "rcp"])
def test_two_windows_of_one_length_are_each_filled_in_their_own_window(schedule):
    program, added = _added(
        twice_alike, Q[0], Q[1], fill=measure, schedule=schedule, align="start", qudits=[Q[0]]
    )
    assert [(w.start, w.end, w.result) for w in program.idle_windows] == [
        (40, 2040, "filled by measure()"),
        (2280, 4280, "filled by measure()"),
    ]
    assert [e for e in added if e[0] == "readout"] == [
        ("readout", 0, 80, 280),
        ("readout", 0, 2320, 2520),
    ]


@pulse.kernel
def two_arms(a, b):
    """a's idle ends at a branch both of whose arms play on a's line."""
    da = get_drive_line(a)
    db = get_drive_line(b)
    rb = get_readout_line(b)
    drive(da, square(40, 0.1))
    outcome = readout(rb, square(600, 0.05))
    if outcome:
        drive(da, square(40, 0.1))
    else:
        drive(da, square(100, 0.1))
    sync(da, db, rb)
    drive(da, square(40, 0.1))


@pytest.mark.parametrize("schedule", _POLICIES)
def test_a_window_that_ends_at_a_branch_with_both_arms_on_the_line_is_left_alone(schedule):
    plain = _plain(two_arms, Q[0], Q[1], schedule=schedule)
    program = _program(two_arms, Q[0], Q[1], fill=timed_wait, schedule=schedule, qudits=[Q[0]])
    assert _events(program) == _events(plain)
    assert not any(w.filled for w in program.idle_windows)
    if schedule in ("asap", "rcp"):
        assert [w.result for w in program.idle_windows] == [
            "left alone: in or next to an arm of a branch"
        ]


@pulse.kernel
def nested_arms(a, b):
    """a's idle ends at an op two branches deep; the outer branch's other
    arm plays on a's line too."""
    da = get_drive_line(a)
    db = get_drive_line(b)
    rb = get_readout_line(b)
    drive(da, square(40, 0.1))
    first = readout(rb, square(300, 0.05))
    second = readout(rb, square(300, 0.05))
    if first:
        if second:
            drive(da, square(40, 0.1))
    else:
        drive(da, square(100, 0.1))
    sync(da, db, rb)
    drive(da, square(40, 0.1))


@pytest.mark.parametrize("schedule", _POLICIES)
def test_a_window_that_ends_in_a_nested_branch_whose_outer_arm_is_on_the_line_is_left_alone(
    schedule,
):
    plain = _plain(nested_arms, Q[0], Q[1], schedule=schedule)
    program = _program(nested_arms, Q[0], Q[1], fill=timed_wait, schedule=schedule, qudits=[Q[0]])
    assert _events(program) == _events(plain)
    assert not any(w.filled for w in program.idle_windows)


# -- The readout line, the kernel's next sync, edges, nested loops ----------------


@pulse.kernel
def held_readout_line(a, b):
    """A sync of the kernel ties a's readout line to b's long pulse."""
    da = get_drive_line(a)
    db = get_drive_line(b)
    ra = get_readout_line(a)
    drive(da, square(40, 0.1))
    drive(db, square(40, 0.1))
    sync(da, db)
    drive(db, square(2000, 0.01))
    sync(db, ra)
    sync(da, db, ra)
    drive(da, square(40, 0.1))


@pytest.mark.parametrize("schedule", ["asap", "alap"])
def test_a_window_whose_readout_line_a_sync_of_the_kernel_holds_is_left_alone(schedule):
    plain = _plain(held_readout_line, Q[0], Q[1], schedule=schedule)
    program = _program(
        held_readout_line, Q[0], Q[1], fill=measure, schedule=schedule, qudits=[Q[0]]
    )
    (window,) = program.idle_windows
    assert (window.start, window.end, window.filled) == (40, 2040, False)
    assert window.result == (
        "left alone: measure() uses the qudit's readout line, which is not free when the "
        "window begins (a sync of the kernel holds it, the qudit's own readout, or the time "
        "the controller takes to act on one)"
    )
    assert _events(program) == _events(plain)
    driven = _program(
        held_readout_line, Q[0], Q[1], fill=timed_wait, schedule=schedule, qudits=[Q[0]]
    )
    assert [w.result for w in driven.idle_windows] == ["filled by timed_wait()"]


@pulse.kernel
def same_sync_after(a, b):
    """The kernel syncs a's two lines right where a's idle ends."""
    da = get_drive_line(a)
    db = get_drive_line(b)
    ra = get_readout_line(a)
    drive(da, square(40, 0.1))
    drive(db, square(40, 0.1))
    sync(da, db, ra)
    drive(db, square(2000, 0.01))
    sync(da, db)
    sync(da, ra)
    drive(da, square(40, 0.1))
    sync(da, ra)
    return readout(ra, square(200, 0.05))


@pulse.kernel
def to_the_cycle(qudit, window):
    """A fill as long as its window."""
    line = get_drive_line(qudit)
    readout_line = get_readout_line(qudit)
    sync(line, readout_line)
    readout(readout_line, square(200, 0.05))
    wait(line, window)
    sync(line, readout_line)


# The cases beside the cover each catch a fault it misses.
@pytest.mark.each_value(keep=["to_the_cycle-asap", "to_the_cycle-rcp"])
@pytest.mark.parametrize("schedule", _POLICIES)
@pytest.mark.parametrize("fill", [measure, to_the_cycle])
def test_a_fill_that_ends_in_a_sync_leaves_the_kernels_syncs_of_its_lines_ops(schedule, fill):
    # The fill ends at the window's end with a sync of the qudit's two
    # lines, and the kernel syncs them again soon after: each sync of the
    # kernel stays an op of its own, and nothing but the fill is added (the
    # count of syncs: test/Python/idle_fill_sync_counts.py).
    program, added = _added(
        same_sync_after, Q[0], Q[1], fill=fill, schedule=schedule, align="end", qudits=[Q[0]]
    )
    assert _window(program).result == f"filled by {fill.__name__}()"
    (fills_readout,) = [e for e in added if e[0] == "readout"]
    assert 40 <= fills_readout[2] and fills_readout[3] <= 2040
    # No wait of no length is left in the program.
    assert not [e for e in added if e[0] == "wait" and e[2] == e[3]]


@pulse.kernel
def edges(a, b):
    """a idles before its only operation and after it."""
    da = get_drive_line(a)
    db = get_drive_line(b)
    ra = get_readout_line(a)
    drive(db, square(1000, 0.01))
    sync(da, db, ra)
    drive(da, square(40, 0.1))
    sync(da, db, ra)
    drive(db, square(1000, 0.01))
    sync(da, db, ra)


@pytest.mark.parametrize("schedule", ["asap", "alap"])
def test_leading_and_trailing_windows_take_a_fill_that_reads_out_when_asked(schedule):
    program, added = _added(
        edges,
        Q[0],
        Q[1],
        fill=measure,
        schedule=schedule,
        align="start",
        qudits=[Q[0]],
        leading=True,
        trailing=True,
    )
    assert [(w.start, w.end, w.filled) for w in program.idle_windows] == [
        (0, 1000, True),
        (1040, 2040, True),
    ]
    assert [e for e in added if e[0] == "readout"] == [
        ("readout", 0, 40, 240),
        ("readout", 0, 1080, 1280),
    ]
    unasked = _program(edges, Q[0], Q[1], fill=measure, schedule=schedule, qudits=[Q[0]])
    assert not any(w.filled for w in unasked.idle_windows)


@pulse.kernel
def nested(a, b, n: int, m: int):
    da = get_drive_line(a)
    db = get_drive_line(b)
    ra = get_readout_line(a)
    for _ in range(n):
        for _ in range(m):
            drive(da, square(40, 0.1))
            drive(db, square(40, 0.1))
            sync(da, db, ra)
            drive(db, square(2000, 0.01))
            sync(da, db, ra)
        drive(da, square(40, 0.1))
        sync(da, db, ra)


@pytest.mark.parametrize("schedule", ["asap", "alap"])
def test_a_reset_fills_every_round_of_nested_rolled_loops(schedule):
    program, _ = _added(
        nested, Q[0], Q[1], 12, 12, fill=reset, schedule=schedule, align="start", qudits=[Q[0]]
    )
    (window,) = program.idle_windows
    assert (window.rounds, window.result) == (144, "filled by reset()")
    assert sum(e.kind == "readout" for e in program.schedule) == 144


# -- Control systems ---------------------------------------------------------------


def _box(n, **controller):
    from cudaq_pulse.controller import DriveLine, ReadoutLine

    return pulse.Controller(
        drive_lines=[DriveLine(q) for q in range(n)],
        readout_lines=[ReadoutLine(q) for q in range(n)],
        **controller,
    )


@pytest.mark.parametrize("schedule", ["asap", "alap", "rcp"])
def test_a_reset_is_a_fill_on_a_controller_that_takes_time_to_act_on_a_readout(schedule):
    from tests._handles import ladder_target

    qpu = ladder_target(
        2, control_system=pulse.ControlSystem(controllers=[_box(2, feedback_latency_cycles=60)])
    )
    q = qpu.qudits
    compiled = pulse.compile(host, schedule=schedule)
    plain = compiled.lower(q[0], q[1])
    rule = pulse.IdleReplacement(reset, threshold=100, align="start", qudits=[q[0]])
    program = compiled.replace_idle(rule).lower(q[0], q[1])
    assert _window(program).result == "filled by reset()"
    added = [e for e in _events(program) if e not in _events(plain) and e[0] != "wait"]
    # The flip follows the readout by the controller's 60 cycles.
    assert added == [("drive", 0, 300, 340), ("readout", 0, 40, 240)]
    assert program.duration == plain.duration


@pulse.kernel
def crowded(a, b, c):
    """a and b idle while c plays: with a fill's pulse on each there are
    three drives at once."""
    da = get_drive_line(a)
    db = get_drive_line(b)
    dc = get_drive_line(c)
    ra = get_readout_line(a)
    rb = get_readout_line(b)
    drive(da, square(40, 0.1))
    drive(db, square(40, 0.1))
    sync(da, db, dc, ra, rb)
    drive(dc, square(2000, 0.01))
    sync(da, db, dc, ra, rb)
    drive(da, square(40, 0.1))
    drive(db, square(40, 0.1))


@pytest.mark.parametrize("schedule", ["rcp", "alap_rcp"])
def test_under_lanes_a_fill_that_reads_out_is_kept_where_a_lane_is_free(schedule):
    from tests._handles import ladder_target

    qpu = ladder_target(
        3, control_system=pulse.ControlSystem(controllers=[_box(3)], max_concurrent_drives=2)
    )
    q = qpu.qudits
    compiled = pulse.compile(crowded, schedule=schedule)
    plain = compiled.lower(*q[:3])
    rule = pulse.IdleReplacement(measure, threshold=100, align="start", qudits=[q[0], q[1]])
    program = compiled.replace_idle(rule).lower(*q[:3])
    assert [w.result for w in program.idle_windows] == [
        "filled by measure()",
        "left alone: its fill would move another operation under this schedule policy's "
        "drive lanes",
    ]
    was, now = _events(plain), _events(program)
    assert [event for event in now if event in was] == was
    assert program.duration == plain.duration


def test_a_drive_limit_met_where_lengths_are_read_leaves_alone_the_window_that_meets_it():
    from tests._handles import ladder_target

    qpu = ladder_target(
        3, control_system=pulse.ControlSystem(controllers=[_box(3)], max_concurrent_drives=2)
    )
    q = qpu.qudits
    compiled = pulse.compile(crowded, schedule="asap")
    plain = compiled.lower(*q[:3])
    rule = pulse.IdleReplacement(measure, threshold=100, align="start", qudits=[q[0], q[1]])
    program = compiled.replace_idle(rule).lower(*q[:3])
    # Either fill fits beside the kernel's pulse, both do not: the windows
    # are tried one after another, and the first is kept.
    assert [w.result for w in program.idle_windows] == [
        "filled by measure()",
        "left alone: with measure() at the window's start, where its length is read, the "
        "program does not fit the control system",
    ]
    was, now = _events(plain), _events(program)
    assert [event for event in now if event in was] == was
    assert ("readout", 0, 80, 280) in now and program.duration == plain.duration


# -- Errors of the compilation that reads a fill's length --------------------------


@pulse.classical(max_latency_ns=800, reaction_deadline_ns=10, link="host")
def hurried(bits: pulse.Bits) -> None: ...


def test_a_deadline_the_fills_own_request_misses_leaves_the_window_alone():
    @pulse.kernel
    def asks_fast(qudit, window):
        line = get_drive_line(qudit)
        readout_line = get_readout_line(qudit)
        sync(line, readout_line)
        hurried.submit([readout(readout_line, square(200, 0.05))])
        sync(line, readout_line)

    plain = _plain(host, Q[0], Q[1], control=_MACHINE)
    program = _program(host, Q[0], Q[1], fill=asks_fast, control=_MACHINE, qudits=[Q[0]])
    (window,) = program.idle_windows
    assert not window.filled
    assert window.result.startswith(
        "left alone: with asks_fast() at the window's start, where its length is read, the "
        "program does not compile ('hurried' cannot react in time: its answer is due "
    )
    assert _events(program) == _events(plain)


def test_an_error_the_program_has_without_the_fill_is_the_one_it_has_with_it():
    @pulse.kernel
    def late_itself(a, b):
        da = get_drive_line(a)
        db = get_drive_line(b)
        ra = get_readout_line(a)
        rb = get_readout_line(b)
        drive(da, square(40, 0.1))
        drive(db, square(40, 0.1))
        sync(da, db, ra, rb)
        hurried.submit([readout(rb, square(200, 0.05))])
        drive(db, square(2000, 0.01))
        sync(da, db, ra, rb)
        drive(da, square(40, 0.1))

    with pytest.raises(RuntimeError) as without:
        _plain(late_itself, Q[0], Q[1], control=_MACHINE)
    with pytest.raises(RuntimeError) as with_it:
        _program(late_itself, Q[0], Q[1], fill=measure, control=_MACHINE, qudits=[Q[0]])
    # Main's TimingError names each missed timing in its problems.
    assert "'hurried' cannot react in time" in without.value.problems[0].message
    assert str(with_it.value) == str(without.value)


def test_each_fills_request_is_held_to_the_window_of_its_own_fill():
    program, added = _added(
        both_idle, Q[0], Q[1], Q[2], fill=measure_and_send, control=_MACHINE, align="start"
    )
    calls = sorted(c.submit_cycles for c in program.classical_report())
    reads = sorted(e[3] for e in added if e[0] == "readout")
    assert len(calls) == 2 and all(40 <= at <= 2040 for at in calls)
    assert reads == [280, 280]


@pulse.kernel
def flip_and_measure(qudit, window):
    line = get_drive_line(qudit)
    readout_line = get_readout_line(qudit)
    drive(line, square(40, 0.1))
    sync(line, readout_line)
    readout(readout_line, square(200, 0.05))
    sync(line, readout_line)


@pulse.kernel
def crowded_and_held(a, b, c, d):
    """As crowded, and d idles too with its readout line held by c's pulse."""
    da = get_drive_line(a)
    db = get_drive_line(b)
    dc = get_drive_line(c)
    dd = get_drive_line(d)
    ra = get_readout_line(a)
    rb = get_readout_line(b)
    rd = get_readout_line(d)
    drive(da, square(40, 0.1))
    drive(db, square(40, 0.1))
    drive(dd, square(40, 0.1))
    sync(da, db, dc, dd, ra, rb)
    drive(dc, square(2000, 0.01))
    sync(dc, rd)
    sync(da, db, dc, dd, ra, rb, rd)
    drive(da, square(40, 0.1))
    drive(db, square(40, 0.1))
    drive(dd, square(40, 0.1))


@pytest.mark.parametrize("schedule", ["rcp", "alap_rcp"])
@pytest.mark.parametrize("order", [[0, 1, 3], [3, 0, 1], [0, 3, 1]])
def test_under_lanes_each_window_gets_its_own_reason(schedule, order):
    from tests._handles import ladder_target

    qpu = ladder_target(
        4, control_system=pulse.ControlSystem(controllers=[_box(4)], max_concurrent_drives=2)
    )
    q = qpu.qudits
    compiled = pulse.compile(crowded_and_held, schedule=schedule)
    plain = compiled.lower(*q[:4])
    rule = pulse.IdleReplacement(
        flip_and_measure, threshold=100, align="start", qudits=[q[i] for i in order]
    )
    program = compiled.replace_idle(rule).lower(*q[:4])
    assert {w.qudit: w.result for w in program.idle_windows} == {
        0: "filled by flip_and_measure()",
        1: "left alone: its fill would move another operation under this schedule policy's "
        "drive lanes",
        3: "left alone: flip_and_measure() uses the qudit's readout line, which is not free "
        "when the window begins (a sync of the kernel holds it, the qudit's own readout, or "
        "the time the controller takes to act on one)",
    }
    was, now = _events(plain), _events(program)
    assert [event for event in now if event in was] == was


def test_what_one_tried_window_meets_does_not_mark_a_window_already_kept(monkeypatch):
    # Under lanes each window is tried with those kept before it. A trial
    # that finds windows to leave alone names every window of its plan it
    # looked at; only the one tried is new, the kept ones compiled without it.
    from cudaq_pulse import _idle_fills as _idle
    from cudaq_pulse._idle_fills import LeftAloneError

    from tests._handles import ladder_target

    real, calls = _idle._filled_fills, []

    def trying(*args):
        calls.append(sorted((w.qudit, w.start, w.end) for w in args[5] if w.filled))
        if len(calls[-1]) == 2 and len(calls) > 1:
            raise LeftAloneError(dict.fromkeys(calls[-1], "left alone: said by the trial"))
        return real(*args)

    monkeypatch.setattr(_idle, "_filled_fills", trying)
    qpu = ladder_target(
        3, control_system=pulse.ControlSystem(controllers=[_box(3)], max_concurrent_drives=2)
    )
    q = qpu.qudits
    rule = pulse.IdleReplacement(
        flip_and_measure, threshold=100, align="start", qudits=[q[0], q[1]]
    )
    program = pulse.compile(crowded, schedule="rcp").replace_idle(rule).lower(*q[:3])
    # The full plan (moves an operation), a alone (kept), a and b (the
    # trial's answer), and a alone again.
    assert calls == [
        [(0, 40, 2040), (1, 40, 2040)],
        [(0, 40, 2040)],
        [(0, 40, 2040), (1, 40, 2040)],
        [(0, 40, 2040)],
    ]
    assert [w.result for w in program.idle_windows] == [
        "filled by flip_and_measure()",
        "left alone: said by the trial",
    ]


# -- Requests under every alignment -------------------------------------------------


@pytest.mark.parametrize(("align", "sent"), [("start", [280, 2320]), ("center", [1160, 2700])])
def test_a_fills_request_is_counted_once_wherever_the_fill_sits(align, sent):
    # Under "center" the fill is traced once more to learn where it goes;
    # the request of that trace is undone with it.
    program, _ = _added(
        two_windows, Q[0], Q[1], fill=measure_and_send, control=_MACHINE, align=align, qudits=[Q[0]]
    )
    assert [w.result for w in program.idle_windows] == ["filled by measure_and_send()"] * 2
    assert sorted(c.submit_cycles for c in program.classical_report()) == sent


@pulse.kernel
def sends_at_once(qudit, window):
    drive(get_drive_line(qudit), square(40, 0.1))
    note.submit(7)


@pytest.mark.parametrize("align", _ALIGNS)
def test_a_request_outside_its_own_fills_window_is_refused_under_every_alignment(align):
    # Both requests are sent when the program starts: the first fill's
    # window holds its own, not the second's.
    with pytest.raises(pulse.CompilationError) as raised:
        _program(
            edges,
            Q[0],
            Q[1],
            fill=sends_at_once,
            control=_MACHINE,
            align=align,
            qudits=[Q[0]],
            leading=True,
            trailing=True,
        )
    assert "sends its request to note() at cycle" in str(raised.value)
    assert "outside the window it fills" in str(raised.value)


@pytest.mark.parametrize("schedule", _POLICIES)
def test_a_request_out_of_place_is_an_error_under_every_policy(schedule):
    with pytest.raises(pulse.CompilationError, match="outside the window it fills"):
        _program(
            host, Q[0], Q[1], fill=sends_at_once, schedule=schedule, control=_MACHINE, qudits=[Q[0]]
        )


# -- What the proof holds a fill's requests, and the kernel's, to --------------------


@pulse.kernel
def host_that_sends(a, b):
    """As host; the kernel reads a out twice after the window and sends
    each outcome on."""
    da = get_drive_line(a)
    db = get_drive_line(b)
    ra = get_readout_line(a)
    drive(da, square(40, 0.1))
    drive(db, square(40, 0.1))
    sync(da, db, ra)
    drive(db, square(2000, 0.01))
    sync(da, db, ra)
    drive(da, square(40, 0.1))
    sync(da, ra)
    enqueue.submit([readout(ra, square(200, 0.05))])
    enqueue.submit([readout(ra, square(300, 0.05))])


@pulse.kernel
def sends_second_then_first(qudit, window):
    line = get_drive_line(qudit)
    readout_line = get_readout_line(qudit)
    sync(line, readout_line)
    first = readout(readout_line, square(200, 0.05))
    second = readout(readout_line, square(300, 0.05))
    enqueue.submit([second, first])
    sync(line, readout_line)


@pulse.kernel
def sends_at_its_windows_end(qudit, window):
    """Drives to 200 cycles before its window's end, then reads out: the
    request is sent where the window ends."""
    line = get_drive_line(qudit)
    readout_line = get_readout_line(qudit)
    drive(line, square(window - 200, 0.01))
    sync(line, readout_line)
    enqueue.submit([readout(readout_line, square(200, 0.05))])
    sync(line, readout_line)


def _calls(program):
    events = program.export_to_controller(version=2)["events"]
    return [
        (
            event["function"],
            event["link"],
            [
                (events[operand["readout"]]["start_cycles"], events[operand["readout"]]["line"])
                for operand in event["operands"]
            ],
        )
        for event in events
        if event["kind"] == "call"
    ]


@pytest.mark.parametrize("schedule", ["asap", "alap"])
def test_a_request_sent_exactly_where_the_window_ends_is_in_its_window(schedule):
    program, _ = _added(
        host,
        Q[0],
        Q[1],
        fill=sends_at_its_windows_end,
        schedule=schedule,
        control=_MACHINE,
        align="start",
        qudits=[Q[0]],
    )
    window = _window(program)
    (call,) = program.classical_report()
    assert call.submit_cycles == window.end
    assert _calls(program) == [("enqueue__1", 0, [(window.end - 200, 2)])]


@pytest.mark.parametrize("schedule", ["asap", "alap"])
def test_a_fills_request_carries_the_readouts_it_was_sent_with_in_its_order(schedule):
    plain = _plain(host_that_sends, Q[0], Q[1], schedule=schedule, control=_MACHINE)
    program, _ = _added(
        host_that_sends,
        Q[0],
        Q[1],
        fill=sends_second_then_first,
        schedule=schedule,
        control=_MACHINE,
        align="start",
        qudits=[Q[0]],
    )
    window = _window(program)
    # The fill's second readout first; the kernel's two requests as they were.
    assert _calls(program) == [
        ("enqueue__2", 0, [(window.start + 200, 2), (window.start, 2)]),
        *_calls(plain),
    ]
    assert len(_calls(plain)) == 2


def _with_requests_changed(monkeypatch, change):
    """The proof reads the requests of the filled program (the one with
    three) as *change* makes them."""
    from cudaq_pulse import _idle_fills as _idle_windows

    real = _idle_windows._requests_of

    def changed(lowered):
        requests = real(lowered)
        return change(requests) if len(requests) == 3 else requests

    monkeypatch.setattr(_idle_windows, "_requests_of", changed)


def _fill_and_send():
    return _program(
        host_that_sends,
        Q[0],
        Q[1],
        fill=sends_second_then_first,
        control=_MACHINE,
        align="start",
        qudits=[Q[0]],
    )


_SENT = "is not in the filled program with the readouts the fill sends, in their order"
_BEFORE = "is not the request the program sent before"


@pytest.mark.parametrize(
    ("change", "said"),
    [
        # The fill's request: its two readouts the other way round, one of
        # them the kernel's, gone, on another link.
        (lambda r: [(*r[0][:6], r[0][6][::-1], r[0][7]), *r[1:]], _SENT),
        (lambda r: [(*r[0][:6], (r[0][6][0], r[1][6][0]), r[0][7]), *r[1:]], _SENT),
        (lambda r: r[1:], _SENT),
        (lambda r: [(r[0][0], 1, *r[0][2:]), *r[1:]], "travels on link 1, not on its function's"),
        # The kernel's requests: the other way round, one gone, one twice,
        # on another link, by another controller, with another readout.
        (lambda r: [r[0], r[2], r[1]], _BEFORE),
        (lambda r: r[:2], _BEFORE),
        (lambda r: [*r, r[2]], "that it did not send before and that no fill sends"),
        (lambda r: [*r[:2], (r[2][0], 1, *r[2][2:])], _BEFORE),
        (lambda r: [*r[:2], (*r[2][:2], 1, *r[2][3:])], _BEFORE),
        (lambda r: [*r[:2], (*r[2][:6], r[1][6], r[2][7])], _BEFORE),
        # The readouts a request lists, alone: the kernel's, the fill's.
        (lambda r: [*r[:2], (*r[2][:7], r[1][7])], _BEFORE),
        (lambda r: [(*r[0][:7], r[1][7]), *r[1:]], "lists other readouts than the ones it carries"),
    ],
)
def test_a_request_lost_reordered_or_sent_another_way_fails_the_proof(monkeypatch, change, said):
    assert all(w.filled for w in _fill_and_send().idle_windows)
    _with_requests_changed(monkeypatch, change)
    with pytest.raises(pulse.InternalError, match=said):
        _fill_and_send()


@pulse.kernel
def reads_alongside(a, b, c, lead: int):
    """As host, on a and c; b reads out from cycle *lead* and sends what
    it read: written after the window, it runs beside it."""
    da = get_drive_line(a)
    db = get_drive_line(b)
    dc = get_drive_line(c)
    ra = get_readout_line(a)
    rb = get_readout_line(b)
    drive(da, square(40, 0.1))
    sync(da, dc, ra)
    drive(dc, square(2000, 0.01))
    sync(da, dc, ra)
    drive(da, square(40, 0.1))
    wait(db, lead)
    sync(db, rb)
    enqueue.submit([readout(rb, square(200, 0.05))])


@pulse.kernel
def reads_and_sends(qudit, window):
    line = get_drive_line(qudit)
    readout_line = get_readout_line(qudit)
    sync(line, readout_line)
    enqueue.submit([readout(readout_line, square(200, 0.05))])
    sync(line, readout_line)


@pytest.mark.parametrize("schedule", ["asap", "rcp"])
@pytest.mark.parametrize("lead", [40, 60, 140])
def test_a_fills_request_that_takes_the_place_of_the_kernels_on_the_link_is_said_so(schedule, lead):
    # At 40 the kernel's readout ends with the fill's: the fill's request,
    # written first, is sent where the kernel's was, and the kernel's after
    # it. The report's rows then look as they did; what is sent does not.
    with pytest.raises(pulse.CompilationError) as raised:
        _program(
            reads_alongside,
            Q[0],
            Q[1],
            Q[2],
            lead,
            fill=reads_and_sends,
            schedule=schedule,
            control=_MACHINE,
            align="start",
            qudits=[Q[0]],
        )
    assert raised.value.code == pulse.ErrorCode.TIMING
    assert "is submitted, due or taken at another time: a request that fill " in str(raised.value)


def test_a_fills_request_that_leaves_the_kernels_alone_is_kept_beside_it():
    program, _ = _added(
        reads_alongside,
        Q[0],
        Q[1],
        Q[2],
        400,
        fill=reads_and_sends,
        control=_MACHINE,
        align="start",
        qudits=[Q[0]],
    )
    assert _window(program).result == "filled by reads_and_sends()"
    assert [(c.submit_cycles, c.due_cycles) for c in program.classical_report()] == [
        (240, 440),
        (600, 800),
    ]


@pulse.kernel
def notes_first(a, b):
    """Sends a number at once; a idles from the start and again later."""
    note.submit(3)
    da = get_drive_line(a)
    db = get_drive_line(b)
    ra = get_readout_line(a)
    drive(db, square(1000, 0.01))
    sync(da, db, ra)
    drive(da, square(40, 0.1))
    sync(da, db, ra)
    drive(db, square(1000, 0.01))
    sync(da, db, ra)


@pulse.kernel
def notes_seven(qudit, window):
    drive(get_drive_line(qudit), square(40, 0.1))
    note.submit(7)


def test_a_fills_request_of_a_number_is_not_taken_for_the_kernels_to_the_same_function():
    # Both go to note(); the kernel's is sent first and stays where it was,
    # the fill's follows it on the link, inside the leading window.
    program, _ = _added(
        notes_first, Q[0], Q[1], fill=notes_seven, control=_MACHINE, qudits=[Q[0]], leading=True
    )
    assert program.idle_windows[0].result == "filled by notes_seven()"
    events = program.export_to_controller(version=2)["events"]
    assert [(e["start_cycles"], e["operands"]) for e in events if e["kind"] == "call"] == [
        (0, [{"const": 3}]),
        (200, [{"const": 7}]),
    ]


@pulse.kernel
def sends_what_left_a_loop(a, b, n: int):
    """A loop of b whose last readout is sent after it, then as host."""
    da = get_drive_line(a)
    db = get_drive_line(b)
    ra = get_readout_line(a)
    rb = get_readout_line(b)
    for _ in range(n):
        drive(db, square(40, 0.1))
        sync(db, rb)
        bit = readout(rb, square(200, 0.05))
    enqueue.submit([bit])
    drive(da, square(40, 0.1))
    sync(da, db, ra, rb)
    drive(db, square(2000, 0.01))
    sync(da, db, ra, rb)
    drive(da, square(40, 0.1))


@pulse.kernel
def sends_two_that_left_loops(a, b, n: int):
    """Two loops of b, the last readout of each sent after it, then as host."""
    da = get_drive_line(a)
    db = get_drive_line(b)
    ra = get_readout_line(a)
    rb = get_readout_line(b)
    for _ in range(n):
        drive(db, square(40, 0.1))
        sync(db, rb)
        bit = readout(rb, square(200, 0.05))
    enqueue.submit([bit])
    for _ in range(n):
        drive(db, square(40, 0.1))
        sync(db, rb)
        other = readout(rb, square(200, 0.05))
    enqueue.submit([other])
    drive(da, square(40, 0.1))
    sync(da, db, ra, rb)
    drive(db, square(2000, 0.01))
    sync(da, db, ra, rb)
    drive(da, square(40, 0.1))


def _sends_beside(kernel, *args):
    return _added(
        kernel, *args, fill=reads_and_sends, control=_MACHINE, align="start", qudits=[Q[0]]
    )


def test_readouts_that_leave_loops_are_checked_while_there_is_one_and_refused_past_it():
    from cudaq_pulse import _idle_fills as _idle_windows

    # One: nothing it could be taken for. The proof names it as not named.
    program, _ = _sends_beside(sends_what_left_a_loop, Q[0], Q[1], 20)
    assert _window(program).result == "filled by reads_and_sends()"
    carried = [r[6] for r in _idle_windows._requests_of(program)]
    assert [_idle_windows._lost(c) for c in carried] == [1, 0]
    # Two: the proof cannot tell them apart, and says so.
    with pytest.raises(pulse.UnsupportedError, match="more than one such readout"):
        _sends_beside(sends_two_that_left_loops, Q[0], Q[1], 20)
    # With a fill that sends nothing, nothing is asked of the requests.
    program = _program(
        sends_two_that_left_loops, Q[0], Q[1], 20, fill=measure, control=_MACHINE, qudits=[Q[0]]
    )
    assert _window(program).result == "filled by measure()"


@pulse.classical(max_latency_ns=50, link="host")
def unknown(value: int) -> int:
    return value


@pulse.kernel
def forwards_an_answer(a, b):
    """Asks unknown() for a number and sends it on, then as host."""
    value = unknown.submit(3).result()
    note.submit(value)
    da = get_drive_line(a)
    db = get_drive_line(b)
    ra = get_readout_line(a)
    drive(da, square(40, 0.1))
    drive(db, square(40, 0.1))
    sync(da, db, ra)
    drive(db, square(2000, 0.01))
    sync(da, db, ra)
    drive(da, square(40, 0.1))


def test_what_a_function_is_called_is_not_what_the_proof_cannot_name():
    program, _ = _sends_beside(forwards_an_answer, Q[0], Q[1])
    assert _window(program).result == "filled by reads_and_sends()"
    assert [c.function for c in program.classical_report()] == ["unknown", "note", "enqueue"]


@pytest.mark.parametrize(
    "change",
    [
        # Sent after its window; sent in a loop.
        lambda r: [(*r[0][:3], 5000, *r[0][4:]), *r[1:]],
        lambda r: [(*r[0][:5], ((0, 2, 100),), *r[0][6:]), *r[1:]],
    ],
)
def test_a_fills_request_that_the_program_sends_outside_its_window_is_refused(monkeypatch, change):
    # The report's rows say where it is sent; so does what the controller
    # is given, which is asked too.
    _with_requests_changed(monkeypatch, change)
    with pytest.raises(pulse.CompilationError, match="outside the window it fills") as raised:
        _fill_and_send()
    assert raised.value.code == pulse.ErrorCode.TIMING


def test_a_number_a_fill_sends_is_the_number_the_program_sends(monkeypatch):
    def fill_and_note():
        return _program(
            notes_first, Q[0], Q[1], fill=notes_seven, control=_MACHINE, qudits=[Q[0]], leading=True
        )

    assert fill_and_note().idle_windows[0].filled
    real = _idle_fills._requests_of

    def another_number(lowered):
        return [
            (*r[:6], ((("const", 8),),), r[7]) if r[6] == ((("const", 7),),) else r
            for r in real(lowered)
        ]

    monkeypatch.setattr(_idle_fills, "_requests_of", another_number)
    with pytest.raises(pulse.InternalError, match=_SENT):
        fill_and_note()


def _with_report_changed(monkeypatch, change):
    """The proof reads the report of the filled program (the one with
    three calls) as *change* makes it."""
    from cudaq_pulse.compiler import ScheduledKernel

    real = ScheduledKernel.classical_report

    def changed(self):
        rows = real(self)
        return change(rows) if len(rows) == 3 else rows

    monkeypatch.setattr(ScheduledKernel, "classical_report", changed)


def test_a_request_of_a_fill_that_the_report_does_not_list_fails_the_proof(monkeypatch):
    _with_report_changed(monkeypatch, lambda rows: rows[1:])
    with pytest.raises(pulse.InternalError, match="sends 1 request from its window on qudit 0"):
        _fill_and_send()


@pytest.mark.parametrize("field", ["link", "controller", "dispatch_key", "iteration"])
def test_a_call_of_the_kernel_that_goes_another_way_fails_the_proof(monkeypatch, field):
    import dataclasses

    value = (7,) if field == "iteration" else 7
    _with_report_changed(
        monkeypatch, lambda rows: [*rows[:2], dataclasses.replace(rows[2], **{field: value})]
    )
    with pytest.raises(pulse.InternalError, match="goes another way than it did"):
        _fill_and_send()


def test_the_requests_of_a_program_are_named_by_what_they_carry():
    from cudaq_pulse import _idle_fills as _idle_windows

    @pulse.kernel
    def asks_each_round(a, n: int):
        da = get_drive_line(a)
        ra = get_readout_line(a)
        for _ in range(n):
            drive(da, square(40, 0.1))
            sync(da, ra)
            bit = readout(ra, square(200, 0.05))
            fix = decide.submit([bit]).result()
            if fix[0]:
                drive(da, square(40, 0.2))
            enqueue.submit([bit])
        enqueue.submit([readout(ra, square(200, 0.05))])

    program = pulse.compile(asks_each_round, control_system=_MACHINE).lower(Q[0], 20)
    requests = _idle_windows._requests_of(program)
    # The schedule keeps the loop's last round apart: 19 rounds rolled.
    loop = ((0, 19, 580),)
    in_round = ("readout", 1, 40, 200, loop)
    last_round = ("readout", 1, 11060, 200, ())
    after = ("readout", 1, 11460, 200, ())
    assert requests == [
        ("decide__1", 0, None, 240, 200, loop, (in_round,), (in_round,)),
        ("enqueue__1", 0, None, 440, 200, loop, (in_round,), (in_round,)),
        ("decide__1", 0, None, 11260, 200, (), (last_round,), (last_round,)),
        ("enqueue__1", 0, None, 11460, 200, (), (last_round,), (last_round,)),
        ("enqueue__1", 0, None, 11660, 200, (), (after,), (after,)),
    ]


# -- What the compilation that reads a fill's length may hide ------------------------


def test_only_a_compilation_error_of_the_length_reading_leaves_a_window_alone(monkeypatch):
    kernel_class = type(host)
    real, count = kernel_class._specialize, []

    def failing(self, *args, **kwargs):
        entry = real(self, *args, **kwargs)
        count.append(1)
        if len(count) == 3:
            # The third compilation that ends is the one that reads the
            # lengths (after the program without the rule, twice: the
            # first time for a fill that only drives, which this is not).
            raise fault
        return entry

    monkeypatch.setattr(kernel_class, "_specialize", failing)
    # Each program found to read out as the first one is.
    monkeypatch.setattr(_idle_reads, "_saw_reading", lambda *args: None)
    # A policy each: nothing is taken from an earlier compilation.
    for fault, schedule in (
        (pulse.UnsupportedError("not built yet"), "asap"),
        (RecursionError("too deep"), "alap"),
    ):
        count.clear()
        with pytest.raises(type(fault)):
            _program(host, Q[0], Q[1], fill=measure, schedule=schedule, qudits=[Q[0]])
    fault = pulse.CompilationError("does not fit", code="timing")
    count.clear()
    program = _program(host, Q[0], Q[1], fill=measure, schedule="rcp", qudits=[Q[0]])
    assert [w.result for w in program.idle_windows] == [
        "left alone: with measure() at the window's start, where its length is read, the "
        "program does not compile (does not fit)"
    ]


# -- One window's fill that does not compile leaves the other windows their fills ----


@pulse.kernel
def windows_in_a_row(a, b, n: int, short: int):
    """a idles n times while b plays, for 2000 cycles each time and for
    1000 the time numbered *short*; nothing of the kernel plays at once."""
    da = get_drive_line(a)
    db = get_drive_line(b)
    ra = get_readout_line(a)
    drive(da, square(40, 0.1))
    for i in range(n):
        sync(da, db, ra)
        drive(db, square(2000 - 1000 * (i == short), 0.01))
        sync(da, db, ra)
        drive(da, square(40, 0.1))


@pulse.kernel
def hurried_when_short(qudit, window):
    """Reads out; in a window under 1500 cycles it sends what it read to a
    function whose deadline cannot be met."""
    line = get_drive_line(qudit)
    readout_line = get_readout_line(qudit)
    sync(line, readout_line)
    bit = readout(readout_line, square(200, 0.05))
    if window < 1500:
        hurried.submit([bit])
    sync(line, readout_line)


@pulse.kernel
def drives_when_short(qudit, window):
    """Reads out; in a window under 1500 cycles it also drives."""
    line = get_drive_line(qudit)
    readout_line = get_readout_line(qudit)
    sync(line, readout_line)
    readout(readout_line, square(200, 0.05))
    sync(line, readout_line)
    if window < 1500:
        drive(line, square(40, 0.1))


_DEADLINE = (
    "left alone: with hurried_when_short() at the window's start, where its length is read, "
    "the program does not compile ('hurried' cannot react in time: its answer is due "
)


def _in_a_row(n, short, fill=hurried_when_short, schedule="asap", control=_MACHINE, target=Q):
    compiled = pulse.compile(
        windows_in_a_row, schedule=schedule, control_system=control, unroll_threshold=128
    )
    rule = pulse.IdleReplacement(fill, threshold=100, align="start", qudits=[target[0]])
    plain = compiled.lower(target[0], target[1], n, short)
    program = compiled.replace_idle(rule).lower(target[0], target[1], n, short)
    was, now = _events(plain), _events(program)
    assert [event for event in now if event in was] == was
    assert program.duration == plain.duration
    return program, [event for event in now if event not in was]


@pytest.mark.each_value
@pytest.mark.parametrize("schedule", _POLICIES)
@pytest.mark.parametrize("short", [0, 1])
def test_a_deadline_one_windows_fill_misses_leaves_the_other_window_its_fill(schedule, short):
    program, added = _in_a_row(2, short, schedule=schedule)
    windows = program.idle_windows
    assert [w.filled for w in windows] == [short == 1, short == 0]
    assert windows[1 - short].result == "filled by hurried_when_short()"
    assert windows[short].result.startswith(_DEADLINE)
    # The readout of the fill that is kept is in the program, at its window's start.
    kept = windows[1 - short]
    assert [e for e in added if e[0] == "readout"] == [("readout", 0, kept.start, kept.start + 200)]
    assert program.classical_report() == []


def test_a_limit_one_windows_fill_breaks_leaves_the_other_window_its_fill():
    from tests._handles import ladder_target

    qpu = ladder_target(
        2, control_system=pulse.ControlSystem(controllers=[_box(2)], max_concurrent_drives=1)
    )
    program, added = _in_a_row(2, 1, fill=drives_when_short, control=None, target=qpu.qudits)
    assert [w.result for w in program.idle_windows] == [
        "filled by drives_when_short()",
        "left alone: with drives_when_short() at the window's start, where its length is "
        "read, the program does not fit the control system",
    ]
    assert [e for e in added if e[0] == "readout"] == [("readout", 0, 40, 240)]


def _counted_reads(monkeypatch):
    from cudaq_pulse import _idle_fills as _idle

    real, reads = _idle._read_lengths, []

    def counted(*args):
        reads.append(1)
        return real(*args)

    monkeypatch.setattr(_idle, "_read_lengths", counted)
    return reads


@pytest.mark.parametrize("n", [63, 64, 65])
def test_up_to_64_windows_are_tried_one_by_one_and_the_rest_together(n, monkeypatch):
    # The first window's fill misses its deadline. Each of the first 64
    # windows costs one compilation, those past them one for all.
    reads = _counted_reads(monkeypatch)
    program, added = _in_a_row(n, 0)
    windows = program.idle_windows
    assert len(windows) == n
    assert windows[0].result.startswith(_DEADLINE)
    assert [w.result for w in windows[1:]] == ["filled by hurried_when_short()"] * (n - 1)
    assert sum(e[0] == "readout" for e in added) == n - 1
    # The compilation that fails, the windows one by one, the rest, the one kept.
    assert len(reads) == 1 + min(n, 64) + (n > 64) + 1


@pytest.mark.parametrize(("n", "short"), [(64, 63), (65, 64), (66, 64), (66, 65)])
def test_a_window_past_the_64_tried_alone_says_so_when_it_is_left_alone(n, short, monkeypatch):
    reads = _counted_reads(monkeypatch)
    program, added = _in_a_row(n, short)
    windows = program.idle_windows
    first = min(n - 1, 64)
    assert [w.result for w in windows[:first]] == ["filled by hurried_when_short()"] * first
    if n == 64:
        # The 64th is still tried on its own.
        assert windows[63].result.startswith(_DEADLINE)
        assert len(reads) == 1 + 64 + 1
        return
    # Those past the 64th were tried together: none of them is filled,
    # and each says that it was not tried on its own.
    for window in windows[64:]:
        assert not window.filled
        assert window.result.startswith(
            "left alone: not tried on its own (past the 64 windows that are); with the others "
            "like it, with hurried_when_short() at the window's start, where its length is "
            "read, the program does not compile ('hurried' cannot react in time"
        )
    assert sum(e[0] == "readout" for e in added) == 64
    assert len(reads) == 1 + 64 + 1 + 1


@pulse.kernel
def three_windows(a, b, c):
    """a idles from 40 to 2040; b from 40 to 1040 and from 1080 to 2040;
    c plays throughout, and b's pulse at 1040 beside it."""
    da = get_drive_line(a)
    db = get_drive_line(b)
    dc = get_drive_line(c)
    ra = get_readout_line(a)
    rb = get_readout_line(b)
    drive(da, square(40, 0.1))
    drive(db, square(40, 0.1))
    sync(da, db, dc, ra, rb)
    drive(dc, square(1000, 0.01))
    sync(db, dc)
    drive(db, square(40, 0.1))
    drive(dc, square(1000, 0.01))
    sync(da, db, dc, ra, rb)
    drive(da, square(40, 0.1))
    drive(db, square(40, 0.1))


@pulse.kernel
def long_pulse_or_reads(qudit, window):
    """In a window of 2000 cycles one pulse of 400; in a shorter one a
    readout, then a pulse."""
    line = get_drive_line(qudit)
    readout_line = get_readout_line(qudit)
    if window == 2000:
        drive(line, square(400, 0.1))
    else:
        sync(line, readout_line)
        readout(readout_line, square(200, 0.05))
        sync(line, readout_line)
        drive(line, square(40, 0.1))


def test_windows_are_tried_beside_the_fills_the_error_does_not_name():
    from tests._handles import ladder_target

    qpu = ladder_target(
        3, control_system=pulse.ControlSystem(controllers=[_box(3)], max_concurrent_drives=2)
    )
    q = qpu.qudits
    compiled = pulse.compile(three_windows, schedule="asap")
    plain = compiled.lower(*q[:3])
    rule = pulse.IdleReplacement(
        long_pulse_or_reads, threshold=100, align="start", qudits=[q[0], q[1]]
    )
    program = compiled.replace_idle(rule).lower(*q[:3])
    # The long pulse on qudit 0 only drives: the error of the compilation
    # that reads lengths does not name its window. Beside it and the
    # kernel's pulse, the fill of qudit 1's first window is a third drive
    # at once; alone it would not be. Its second window's fill fits.
    assert [(w.qudit, w.start, w.result) for w in program.idle_windows] == [
        (0, 40, "filled by long_pulse_or_reads()"),
        (
            1,
            40,
            "left alone: with long_pulse_or_reads() at the window's start, where its length "
            "is read, the program does not fit the control system",
        ),
        (1, 1080, "filled by long_pulse_or_reads()"),
    ]
    was, now = _events(plain), _events(program)
    assert [event for event in now if event in was] == was
    assert ("drive", 0, 40, 440) in now and ("readout", 1, 1080, 1280) in now


def _clashing(monkeypatch):
    # The proof's check that a written pulse is clear of its qudit asks
    # the _overlap of its own scope.
    monkeypatch.setitem(_idle_fills._clear_of_the_qudit.__globals__, "_overlap", lambda a, b: True)


def _running_twice(monkeypatch):
    real = _idle_windows.plan

    def twice(*args, **kwargs):
        planned, windows = real(*args, **kwargs)
        planned.runs = {tile: runs + 1 for tile, runs in planned.runs.items()}
        return planned, windows

    monkeypatch.setattr(_idle_windows, "plan", twice)


def _of_another_shape(monkeypatch):
    # The proof compares the kernel's operations in the two programs one by
    # one, and where the schedule lists loops of another shape, by where
    # each runs (_idle_windows._in_other_loops, which this module's proof
    # runs rebound): here the filled program's last operation is of
    # another kind, and it runs one time more.
    names = _idle_fills.prove.__globals__
    real, calls = names["_shape"], []

    def shape(item):
        calls.append(1)
        found = real(item)
        return (found[0], "other", *found[2:]) if len(calls) % 2 == 0 else found

    monkeypatch.setitem(names, "_shape", shape)
    loops = _idle_fills._in_other_loops.__globals__
    executions, seen = loops["_executions"], []

    def more(items):
        seen.append(1)
        ran, places = executions(items)
        if len(seen) % 2 == 0 and ran:
            ran = {**ran, next(iter(ran)): ran[next(iter(ran))] + 1}
        return ran, places

    monkeypatch.setitem(loops, "_executions", more)


@pytest.mark.parametrize("fault", [_clashing, _running_twice, _of_another_shape])
def test_each_way_the_proof_finds_a_fill_out_of_place_leaves_a_reading_fills_window_alone(
    monkeypatch, fault
):
    fault(monkeypatch)
    program = _program(host, Q[0], Q[1], fill=measure, qudits=[Q[0]])
    assert [w.result for w in program.idle_windows] == [
        "left alone: with its fill written in, the program does not keep its times (another "
        "operation would move, or the fill would leave its window)"
    ]
    # For a fill that does not read out it is the internal error it was.
    with pytest.raises(pulse.InternalError):
        _program(host, Q[0], Q[1], fill=timed_wait, qudits=[Q[0]])


def test_an_internal_error_of_the_proof_is_raised_and_a_fill_out_of_place_is_not(monkeypatch):
    from cudaq_pulse import _idle_fills as _idle_windows

    def broken(*args):
        raise fault

    monkeypatch.setattr(_idle_windows, "prove", broken)
    fault = pulse.InternalError("idle replacement: the proof itself failed")
    with pytest.raises(pulse.InternalError, match="the proof itself failed"):
        _program(host, Q[0], Q[1], fill=measure, qudits=[Q[0]])
    # What the proof raises for a fill that is not where the plan put it
    # leaves the window alone, as before.
    fault = _idle_windows._misplaced("idle replacement: a fill out of place")
    program = _program(host, Q[0], Q[1], fill=measure, qudits=[Q[0]])
    assert [w.result for w in program.idle_windows] == [
        "left alone: with its fill written in, the program does not keep its times (another "
        "operation would move, or the fill would leave its window)"
    ]
    # A fill that only drives has no such fallback: its error is raised.
    with pytest.raises(pulse.InternalError, match="a fill out of place"):
        _program(host, Q[0], Q[1], fill=timed_wait, qudits=[Q[0]])


# -- A readout line held from elsewhere ----------------------------------------------


@pulse.kernel
def held_from_the_round_before(a, b, n: int):
    """Each round ends with a wait on a's readout line that runs on into
    the next round's window."""
    da = get_drive_line(a)
    db = get_drive_line(b)
    ra = get_readout_line(a)
    for _ in range(n):
        drive(da, square(40, 0.1))
        drive(db, square(40, 0.1))
        sync(da, db)
        drive(db, square(2000, 0.01))
        sync(da, db)
        drive(da, square(40, 0.1))
        sync(da, ra)
        wait(ra, 1000)


# The cases beside the cover each catch a fault it misses.
@pytest.mark.each_value(keep=["reset-asap"])
@pytest.mark.parametrize("schedule", _POLICIES)
@pytest.mark.parametrize("fill", [measure, reset])
def test_a_readout_line_held_from_the_round_before_leaves_the_window_alone(schedule, fill):
    plain = _plain(held_from_the_round_before, Q[0], Q[1], 6, schedule=schedule)
    program = _program(
        held_from_the_round_before,
        Q[0],
        Q[1],
        6,
        fill=fill,
        schedule=schedule,
        align="start",
        qudits=[Q[0]],
    )
    window = program.idle_windows[0]
    assert (window.rounds, window.filled) == (6, False)
    name = fill.__name__
    assert window.result in (
        f"left alone: {name}() does not take the same time in every round of the loop here "
        "(a line it syncs is held from the round before)",
        "left alone: with its fill written in, the program does not keep its times (another "
        "operation would move, or the fill would leave its window)",
        "left alone: its fill would move another operation under this schedule policy's "
        "drive lanes",
    )
    assert _events(program) == _events(plain)


@pulse.kernel
def synced_early_after(a, b, c):
    """After a's window the program syncs a's readout line with c, which
    is free long before the window ends."""
    da = get_drive_line(a)
    db = get_drive_line(b)
    dc = get_drive_line(c)
    ra = get_readout_line(a)
    drive(da, square(40, 0.1))
    drive(db, square(40, 0.1))
    sync(da, db)
    drive(db, square(2000, 0.01))
    sync(da, db)
    drive(da, square(40, 0.1))
    drive(dc, square(100, 0.1))
    sync(dc, ra)
    drive(dc, square(100, 0.1))


@pytest.mark.parametrize("schedule", _POLICIES)
def test_a_sync_written_after_the_window_that_meets_before_it_ends(schedule):
    plain = _plain(synced_early_after, Q[0], Q[1], Q[2], schedule=schedule)
    program = _program(
        synced_early_after,
        Q[0],
        Q[1],
        Q[2],
        fill=measure,
        schedule=schedule,
        align="start",
        qudits=[Q[0]],
    )
    (window,) = program.idle_windows
    was, now = _events(plain), _events(program)
    assert [event for event in now if event in was] == was
    # Placed forward the fill would hold the sync, and c's second pulse
    # with it; placed backward the sync would hold the fill, whose length
    # would then be read too long.
    assert window.result == (
        "left alone: measure() uses the qudit's readout line, which a sync the program "
        "writes after the window takes before the window ends"
    )
    assert was == now


@pytest.mark.parametrize("schedule", ["asap", "rcp", "alap_rcp"])
@pytest.mark.parametrize("align", ["start", "end"])
def test_a_fill_that_reads_out_takes_the_controllers_time_after_its_readout(schedule, align):
    from tests._handles import ladder_target

    qpu = ladder_target(
        2, control_system=pulse.ControlSystem(controllers=[_box(2, feedback_latency_cycles=60)])
    )
    q = qpu.qudits
    compiled = pulse.compile(host, schedule=schedule)
    plain = compiled.lower(q[0], q[1])
    rule = pulse.IdleReplacement(measure, threshold=100, align=align, qudits=[q[0]])
    program = compiled.replace_idle(rule).lower(q[0], q[1])
    assert _window(program).result == "filled by measure()"
    was, now = _events(plain), _events(program)
    assert [event for event in now if event in was] == was
    assert program.duration == plain.duration


@pulse.kernel
def tone_from_another_line(a, b):
    """a idles while b plays, but for 100 cycles in which b's line plays
    a's tone: two windows in one stretch of a's line."""
    da = get_drive_line(a)
    db = get_drive_line(b)
    ra = get_readout_line(a)
    drive(da, square(40, 0.1))
    sync(da, db, ra)
    drive(db, square(1000, 0.01))
    drive(db, square(100, 0.1), tone=da.tone)
    drive(db, square(1900, 0.01))
    sync(da, db, ra)
    drive(da, square(40, 0.1))


@pytest.mark.parametrize("schedule", ["asap", "rcp"])
def test_of_two_windows_in_one_stretch_a_fill_that_reads_out_takes_the_first(schedule):
    # The fills' lengths are read with each at its window's start and not
    # completed to its window, so only the first of a stretch is where it
    # belongs there.
    program, added = _added(
        tone_from_another_line,
        Q[0],
        Q[1],
        fill=measure,
        schedule=schedule,
        align="start",
        qudits=[Q[0]],
    )
    assert [(w.start, w.end, w.result) for w in program.idle_windows] == [
        (40, 1040, "filled by measure()"),
        (
            1140,
            3040,
            "left alone: measure() reads out, syncs or branches, and the window shares its "
            "stretch of idle with another",
        ),
    ]
    driven = _program(
        tone_from_another_line, Q[0], Q[1], fill=timed_wait, schedule=schedule, qudits=[Q[0]]
    )
    assert [w.filled for w in driven.idle_windows] == [True, True]


@pulse.kernel
def rounds_after_the_window(a, b, n: int):
    """a idles while b plays, then is driven and read out in a loop whose
    round is shorter than the window."""
    da = get_drive_line(a)
    db = get_drive_line(b)
    ra = get_readout_line(a)
    drive(da, square(40, 0.1))
    drive(db, square(40, 0.1))
    sync(da, db, ra)
    drive(db, square(2000, 0.01))
    sync(da, db, ra)
    for _ in range(n):
        drive(da, square(40, 0.1))
        sync(da, ra)
        readout(ra, square(200, 0.05))
        sync(da, ra)


@pytest.mark.each_value
@pytest.mark.parametrize("schedule", _POLICIES)
@pytest.mark.parametrize("fill", [measure, reset])
def test_a_loop_after_the_window_does_not_leave_it_alone(schedule, fill):
    program, added = _added(
        rounds_after_the_window, Q[0], Q[1], 4, fill=fill, schedule=schedule, qudits=[Q[0]]
    )
    assert program.idle_windows[0].result == f"filled by {fill.__name__}()"
    assert [e for e in added if e[0] == "readout"]


def test_a_window_right_after_a_readout_is_left_alone_while_the_controller_acts_on_it():
    # Under drive lanes the readout line is released the controller's
    # feedback time after a readout: the window begins before that.
    from tests._handles import ladder_target

    qpu = ladder_target(
        2, control_system=pulse.ControlSystem(controllers=[_box(2, feedback_latency_cycles=60)])
    )
    q = qpu.qudits
    compiled = pulse.compile(read_then_idle, schedule="rcp")
    plain = compiled.lower(q[0], q[1])
    rule = pulse.IdleReplacement(reset, threshold=100, align="start", qudits=[q[0]])
    program = compiled.replace_idle(rule).lower(q[0], q[1])
    assert [w.result for w in program.idle_windows] == [
        "left alone: reset() uses the qudit's readout line, which is not free when the window "
        "begins (a sync of the kernel holds it, the qudit's own readout, or the time the "
        "controller takes to act on one, or a pulse of the fill waits for a drive lane)"
    ]
    assert _events(program) == _events(plain)


@pytest.mark.parametrize("schedule", ["alap", "alap_rcp"])
def test_of_two_windows_in_one_stretch_placed_backward_the_last_takes_the_fill(schedule):
    program, added = _added(
        tone_from_another_line,
        Q[0],
        Q[1],
        fill=measure,
        schedule=schedule,
        align="start",
        qudits=[Q[0]],
        leading=True,
    )
    results = [w.result for w in program.idle_windows]
    assert results[-1] == "filled by measure()"
    assert results[:-1] == [
        "left alone: measure() reads out, syncs or branches, and the window shares its "
        "stretch of idle with another"
    ]
    assert len([e for e in added if e[0] == "readout"]) == 1


def test_a_trial_that_unsettles_a_window_kept_before_it_is_left_alone(monkeypatch):
    from cudaq_pulse import _idle_fills as _idle
    from cudaq_pulse._idle_fills import LeftAloneError

    from tests._handles import ladder_target

    real, calls = _idle._filled_fills, []

    def trying(*args):
        calls.append(sorted((w.qudit, w.start, w.end) for w in args[5] if w.filled))
        if len(calls[-1]) == 2 and len(calls) > 1:
            # The trial of the second window names the first only.
            raise LeftAloneError({calls[-1][0]: "left alone: said of the kept one"})
        return real(*args)

    monkeypatch.setattr(_idle, "_filled_fills", trying)
    qpu = ladder_target(
        3, control_system=pulse.ControlSystem(controllers=[_box(3)], max_concurrent_drives=2)
    )
    q = qpu.qudits
    rule = pulse.IdleReplacement(
        flip_and_measure, threshold=100, align="start", qudits=[q[0], q[1]]
    )
    program = pulse.compile(crowded, schedule="rcp").replace_idle(rule).lower(*q[:3])
    assert [w.result for w in program.idle_windows] == [
        "filled by flip_and_measure()",
        "left alone: with it filled, a window filled before it does not take its fill",
    ]


# -- What the plan could not see: the fills that hold are kept ------------------------


@pulse.kernel
def held_by_the_last_round(a, b, c, n: int):
    """A loop before a's window syncs a's readout line with c's pulse in
    every round: the last round holds it into the window."""
    da = get_drive_line(a)
    dc = get_drive_line(c)
    ra = get_readout_line(a)
    drive(da, square(2000, 0.01))
    for _ in range(n):
        sync(ra, da, dc)
        drive(dc, square(1000, 0.01))
    sync(dc, ra)
    drive(da, square(300, 0.1))


@pulse.kernel
def two_leading(a, b, c):
    """a and b both idle before their first operations, and a sync ties
    a's readout line to b's drive line."""
    da = get_drive_line(a)
    db = get_drive_line(b)
    dc = get_drive_line(c)
    ra = get_readout_line(a)
    rb = get_readout_line(b)
    drive(dc, square(400, 0.01))
    sync(dc, da)
    drive(da, square(1000, 0.01))
    sync(db, ra)
    drive(db, square(400, 0.01))
    sync(da, ra, db, rb)
    readout(ra, square(200, 0.05))
    readout(rb, square(200, 0.05))


@pytest.mark.each_value
@pytest.mark.parametrize("schedule", _POLICIES)
@pytest.mark.parametrize("align", _ALIGNS)
def test_a_fill_the_schedule_holds_where_the_plan_could_not_see_it_is_never_an_error(
    schedule, align
):
    # Whatever holds a line of the fill, the kernel keeps its times and
    # each window is filled or says why not.
    for kernel, args, filled in (
        (held_by_the_last_round, (Q[0], Q[1], Q[2], 3), [Q[0]]),
        (two_leading, (Q[0], Q[1], Q[2]), [Q[0], Q[1]]),
    ):
        for fill in (measure, reset):
            try:
                program, _ = _added(
                    kernel,
                    *args,
                    fill=fill,
                    schedule=schedule,
                    align=align,
                    leading=True,
                    trailing=True,
                    qudits=filled,
                )
            except pulse.CompilationError as error:
                # The one error left: a length read while the line was held.
                assert error.code == pulse.ErrorCode.INVALID_DURATION, str(error)
                continue
            for window in program.idle_windows:
                assert window.filled or window.result.startswith(("left alone: ", "not filled"))


def test_two_leading_windows_one_of_whose_fills_holds_the_other_keep_what_holds():
    program, added = _added(
        two_leading,
        Q[0],
        Q[1],
        Q[2],
        fill=measure,
        schedule="alap",
        align="start",
        leading=True,
        qudits=[Q[0], Q[1]],
    )
    results = [w.result for w in program.idle_windows if w.qudit in (0, 1)]
    assert "filled by measure()" in results
    assert (
        "left alone: with its fill written in, the program does not keep its times (another "
        "operation would move, or the fill would leave its window)"
    ) in results


def test_a_readout_line_the_kernel_fetches_and_never_uses_is_said_so():
    @pulse.kernel
    def fetched_only(a, b):
        da = get_drive_line(a)
        db = get_drive_line(b)
        ra = get_readout_line(a)  # noqa: F841
        drive(da, square(40, 0.1))
        drive(db, square(40, 0.1))
        sync(da, db)
        drive(db, square(2000, 0.01))
        sync(da, db)
        drive(da, square(40, 0.1))

    # The window is left alone and says so; the program is not refused.
    program = _program(fetched_only, Q[0], Q[1], fill=measure, qudits=[Q[0]])
    (window,) = program.idle_windows
    assert window.result.startswith(
        "left alone: measure() uses a line that fetched_only() fetches and never uses"
    )

    @pulse.kernel
    def synced(a, b):
        da = get_drive_line(a)
        db = get_drive_line(b)
        ra = get_readout_line(a)
        drive(da, square(40, 0.1))
        drive(db, square(40, 0.1))
        sync(da, db, ra)
        drive(db, square(2000, 0.01))
        sync(da, db)
        drive(da, square(40, 0.1))

    program = _program(synced, Q[0], Q[1], fill=measure, qudits=[Q[0]])
    assert [w.result for w in program.idle_windows if w.filled] == ["filled by measure()"]


# -- What a fill brings leaves its window alone, whatever the policy --------------


@pytest.mark.each_value
@pytest.mark.parametrize("schedule", _POLICIES)
@pytest.mark.parametrize("align", _ALIGNS)
def test_a_fill_past_a_limit_of_the_control_system_leaves_its_window_alone(schedule, align):
    from tests._handles import ladder_target

    qpu = ladder_target(
        3, control_system=pulse.ControlSystem(controllers=[_box(3)], max_concurrent_drives=2)
    )
    q = qpu.qudits
    compiled = pulse.compile(crowded, schedule=schedule)
    plain = compiled.lower(*q[:3])
    rule = pulse.IdleReplacement(measure, threshold=100, align=align, qudits=[q[0], q[1]])
    # Either fill fits beside the kernel's pulse, both do not: no policy
    # and no alignment makes that an error of the program.
    program = compiled.replace_idle(rule).lower(*q[:3])
    first, second = program.idle_windows
    assert first.result == "filled by measure()" and not second.filled
    assert second.result.startswith("left alone: ")
    was, now = _events(plain), _events(program)
    assert [event for event in now if event in was] == was
    assert program.duration == plain.duration


def test_a_limit_met_where_the_fill_is_written_leaves_its_window_alone(monkeypatch):
    from cudaq_pulse.controller import ControllerLimitError

    # The compilation that writes each fill where it belongs meets a limit
    # (the one that reads lengths did not): the windows are tried one by
    # one, and here every one meets it.
    real, seen = _idle_fills._read_lengths, []

    def reads(*args):
        seen.append(1)
        return real(*args)

    def limited(self, values, target, options):
        if getattr(getattr(options, "_sites", None), "measured", None):
            raise ControllerLimitError(["controllers[0]: too many drives at once"])
        return specialize(self, values, target, options)

    monkeypatch.setattr(_idle_fills, "_read_lengths", reads)
    specialize = type(host)._specialize
    monkeypatch.setattr(type(host), "_specialize", limited)
    program = _program(host, Q[0], Q[1], fill=measure, qudits=[Q[0]])
    assert [w.result for w in program.idle_windows] == [
        "left alone: with measure() written in, the program does not fit the control system"
    ]
    assert seen


@pulse.kernel
def ends_soon(a, b):
    """As host, and the program ends 40 cycles after a's idle."""
    da = get_drive_line(a)
    db = get_drive_line(b)
    ra = get_readout_line(a)
    drive(da, square(40, 0.1))
    drive(db, square(40, 0.1))
    sync(da, db, ra)
    drive(db, square(2000, 0.01))
    sync(da, db, ra)
    drive(da, square(40, 0.1))


@pytest.mark.parametrize("schedule", ["asap", "rcp"])
def test_a_request_that_would_make_the_program_longer_leaves_its_window_alone(schedule):
    plain = _plain(ends_soon, Q[0], Q[1], schedule=schedule, control=_MACHINE)
    program = _program(
        ends_soon,
        Q[0],
        Q[1],
        fill=measure_and_send,
        schedule=schedule,
        control=_MACHINE,
        align="end",
        qudits=[Q[0]],
    )
    # The readout ends with the window, 40 cycles before the program does;
    # the request it is sent with holds its link for 200.
    assert [w.result for w in program.idle_windows] == [
        "left alone: with its fill written in, the program would last longer (a request that "
        "measure_and_send() sends holds its link past the program's end)"
    ]
    assert _events(program) == _events(plain) and program.duration == plain.duration


@pulse.kernel
def held_by_a_neighbours_pulse(a, b, c, n: int):
    """a's readout line is held by c's pulse into the next round's idle."""
    da = get_drive_line(a)
    db = get_drive_line(b)
    dc = get_drive_line(c)
    ra = get_readout_line(a)
    for _ in range(n):
        drive(da, square(40, 0.1))
        drive(db, square(40, 0.1))
        sync(da, db)
        drive(db, square(2000, 0.01))
        sync(da, db, dc)
        drive(dc, square(600, 0.1))
        sync(ra, dc)


@pytest.mark.parametrize("schedule", ["asap", "rcp"])
def test_a_fill_that_takes_longer_in_a_later_round_leaves_its_window_alone(schedule):
    args = (Q[0], Q[1], Q[2], 6)
    plain = _plain(held_by_a_neighbours_pulse, *args, schedule=schedule)
    program = _program(
        held_by_a_neighbours_pulse,
        *args,
        fill=measure,
        schedule=schedule,
        align="start",
        qudits=[Q[0]],
    )
    assert program.idle_windows[0].result == (
        "left alone: measure() does not take the same time in every round of the loop here "
        "(a line it syncs is held from the round before)"
    )
    assert _events(program) == _events(plain)


# -- The kernel's calls, asked of the rows directly --------------------------------


def _call(name, submit, due, taken=None, link=0, iteration=()):
    return (name, submit, due, taken, (link, None, 1, iteration))


def test_a_call_of_the_kernel_is_matched_by_its_route_before_its_times():
    kept = _idle_fills.kernel_calls_kept
    was = [_call("enqueue__1", 17040, 17240, iteration=(0, 0))]
    # A fill's request with the kernel request's old name and times, the
    # kernel's own 200 cycles later: moved by a request on its link.
    now = [_call("enqueue__1", 17040, 17240), _call("enqueue__1", 17240, 17440, iteration=(0, 0))]
    with pytest.raises(pulse.CompilationError, match="holds the link it travels on") as raised:
        kept(was, now, {0}, "sends", "host")
    assert raised.value.code == pulse.ErrorCode.TIMING and type(raised.value) is not (
        pulse.InternalError
    )
    # Moved, and no fill sends on its link: the fill that moves it is
    # left alone, with the reason.
    with pytest.raises(_idle_fills._LaneGapError) as moved:
        kept(was, now[1:], set(), "drives", "host")
    assert moved.value.moves and moved.value.reason.startswith(
        "left alone: with its fill written in, a classical call of the kernel"
    )
    # Its answer taken at another time, a fill sending on its link or not.
    asked = [_call("decide__1", 440, 740, 2160)]
    for links in (set(), {0}):
        with pytest.raises(_idle_fills._LaneGapError):
            kept(asked, [_call("decide__1", 440, 740, 740)], links, "sends", "host")
    # As it was: what is left over is what the fills send.
    here = _call("enqueue__1", 17040, 17240, iteration=(0, 0))
    assert kept(was, [now[0], here], {0}, "sends", "host") == [now[0]]


@pytest.mark.parametrize("link", [0, 1])
def test_a_call_of_the_kernel_both_moved_and_sent_another_way_is_an_internal_error(link):
    was = [_call("enqueue__1", 17040, 17240, iteration=(0, 0))]
    now = [_call("enqueue__1", 17240, 17440, link=link, iteration=(0, 1))]
    with pytest.raises(pulse.InternalError, match="goes another way than it did"):
        _idle_fills.kernel_calls_kept(was, now, {0}, "sends", "host")


# -- What a trace's record starts over with ----------------------------------------


def test_a_record_starts_over_with_each_trace():
    import types

    sites = _idle_fills.FillSites()
    builder = types.SimpleNamespace(
        emit=None,
        rollback=None,
        classical_submit=None,
        classical_wait=None,
        _get_numeric_vid=None,
        tracer=None,
    )
    sites.attach(builder, None)
    # What a trace notes; a kernel is traced again when a float parameter
    # turns out to set a length, with the same record.
    sites.lengths[0, 2000] = 240
    sites.spans.add((0, 2000))
    sites.calls = 3
    sites.requests[0] = 3
    sites.reads.append((7, 0, None, 11))
    sites.sends.append((9, 0, 0, (11,)))
    sites.readout_lines[None] = 0
    sites.members[0] = [0, 1]
    sites.numbers[5] = 7
    sites.nothing.add((0, 100))
    sites.attach(builder, None)
    assert (sites.lengths, sites.spans) == ({}, set())
    assert (sites.calls, sites.requests) == (0, {})
    assert (sites.reads, sites.sends, sites.readout_lines) == ([], [], {})
    assert (sites.members, sites.numbers, sites.nothing) == ({}, {}, set())


# -- A filled window is reported where its fill is ----------------------------------


@pulse.kernel
def first_round_apart(a, b, c):
    """c's last idle before the end begins 960 cycles earlier in its
    first execution than in the shortest, which the plan lists."""
    da = get_drive_line(a)
    db = get_drive_line(b)
    dc = get_drive_line(c)
    ra = get_readout_line(a)
    rb = get_readout_line(b)
    rc = get_readout_line(c)
    sync(da, db, dc, ra, rb, rc)
    for _ in range(3):
        sync(db, rb)
        x1 = readout(rb, square(200, 0.05))
        enqueue.submit([x1])
        sync(da, db, dc, ra, rb, rc)
        drive(db, square(40, 0.1))
        for _ in range(2):
            drive(da, square(1000, 0.1))
            sync(da, db, dc, ra, rb, rc)
            drive(db, square(1000, 0.1))
            drive(dc, square(40, 0.1))
            drive(dc, square(200, 0.1))
        wait(da, 40)
    drive(db, square(2500, 0.1))
    sync(ra, db, da, dc)
    drive(dc, square(40, 0.1))
    drive(dc, square(40, 0.1))
    drive(da, square(40, 0.1))
    drive(da, square(1000, 0.1))
    drive(db, square(40, 0.1))


@pytest.mark.parametrize("fill", [reset, measure_and_send])
def test_a_window_after_a_loops_unwritten_last_round_is_left_alone_by_a_reading_fill(fill):
    # On main the gap after the loop's last round, whose window between the
    # inner rounds has no statement to be written at, is planned as that
    # round's unwritten cycles (8840 to 9800) and the rest (9800 to 12100):
    # under asap, what is written into the rest would play earlier unless a
    # wait holds it (_idle_windows.Plan.hold), which the compilation of
    # fills that read out does not write yet. A reading fill leaves the
    # rest alone and says why; the window before the loop is filled.
    args = (Q[0], Q[1], Q[2])
    program = _program(
        first_round_apart,
        *args,
        fill=fill,
        control=_MACHINE,
        threshold=600,
        align="start",
        qudits=[Q[2]],
    )
    (window,) = [w for w in program.idle_windows if w.end == 12100]
    assert (window.start, window.rounds, window.filled) == (9800, 1, False)
    assert window.result == (
        f"left alone: {fill.__name__}() reads out, syncs or branches, and the window shares its "
        "stretch of idle with another"
    )
    (first,) = [w for w in program.idle_windows if w.start == 200]
    # The window before runs in every round of the loop: a fill that sends
    # a request is not written in a loop yet.
    assert first.filled is (fill is reset)


def test_a_fill_outside_its_windows_first_execution_leaves_the_window_alone(monkeypatch):
    # Only this check looks at where the fill's own pulses are.
    real = _idle_windows.plan

    def shorter(*args, **kwargs):
        planned, windows = real(*args, **kwargs)
        for tile in _idle_fills._all_tiles(planned):
            if planned.keeps_parts:
                tile.first = [(a, a + 100) for a, _ in tile.first]
        return planned, windows

    monkeypatch.setattr(_idle_windows, "plan", shorter)
    plain = _plain(host, Q[0], Q[1])
    for fill in (measure, timed_wait):
        program = _program(host, Q[0], Q[1], fill=fill, align="end", qudits=[Q[0]])
        assert not any(w.filled for w in program.idle_windows)
        assert _events(program) == _events(plain)


# -- Two fills that send on one link ------------------------------------------------


@pytest.mark.parametrize("schedule", ["asap", "rcp"])
def test_a_request_the_link_holds_until_after_its_window_leaves_the_window_alone(schedule):
    from tests._handles import ladder_target

    qpu = ladder_target(
        3,
        control_system=pulse.ControlSystem(
            controllers=[_box(3)], links={"host": Link(fixed_ns=100)}
        ),
    )
    q = qpu.qudits
    compiled = pulse.compile(crowded, schedule=schedule)
    plain = compiled.lower(*q[:3])
    rule = pulse.IdleReplacement(measure_and_send, threshold=100, align="end", qudits=[q[0], q[1]])
    # Both windows end together, where each fill's readout ends and its
    # request is ready; the link sends one, then the other 200 cycles on.
    program = compiled.replace_idle(rule).lower(*q[:3])
    assert [w.result for w in program.idle_windows][1] == (
        "left alone: a request that measure_and_send() sends from this window would be sent "
        "after it (its link is busy with another request until then)"
    )
    was, now = _events(plain), _events(program)
    assert [event for event in now if event in was] == was
    assert program.duration == plain.duration
    # Written at their windows' starts, both are sent inside them.
    rule = pulse.IdleReplacement(
        measure_and_send, threshold=100, align="start", qudits=[q[0], q[1]]
    )
    program = compiled.replace_idle(rule).lower(*q[:3])
    assert [w.result for w in program.idle_windows] == ["filled by measure_and_send()"] * 2


def test_a_window_whose_fill_is_too_long_when_tried_on_its_own_is_left_alone(monkeypatch):
    real, calls = _idle_fills._filled_fills, []

    def tried(*args):
        calls.append(1)
        if len(calls) == 1:
            # All the windows together do not keep the program's times.
            raise _idle_fills._LaneGapError(True)
        if len(calls) == 2:
            raise pulse.CompilationError(
                "idle replacement: fill measure() takes 2400 cycles, 400 more than its window "
                "of 2000 cycles on qudit 0",
                fix="shorten the fill",
                code="invalid_duration",
            )
        return real(*args)

    monkeypatch.setattr(_idle_fills, "_filled_fills", tried)
    program = _program(twice_alike, Q[0], Q[1], fill=measure, align="start", qudits=[Q[0]])
    assert [w.result for w in program.idle_windows] == [
        "left alone: tried on its own, fill measure() takes 2400 cycles, 400 more than its "
        "window of 2000 cycles on qudit 0",
        "filled by measure()",
    ]


def test_another_error_of_a_window_tried_on_its_own_is_the_programs(monkeypatch):
    calls = []

    def tried(*args):
        calls.append(1)
        if len(calls) == 1:
            raise _idle_fills._LaneGapError(True)
        raise pulse.CompilationError("idle replacement: not its length", code="timing")

    monkeypatch.setattr(_idle_fills, "_filled_fills", tried)
    with pytest.raises(pulse.CompilationError, match="not its length"):
        _program(twice_alike, Q[0], Q[1], fill=measure, align="start", qudits=[Q[0]])


def test_a_request_sent_before_its_window_is_an_error_beside_one_sent_after_it():
    import types

    planned = _idle_fills.Plan()
    planned.add("before", 2, 0, [("fill", 2000)], (), 1)
    (tile,) = _idle_fills._all_tiles(planned)
    tile.parts = tile.first = [(40, 2040)]
    sites = types.SimpleNamespace(requests={tile.number: 2})
    route = (0, None, 1, ())
    early = ("note__1", 0, 200, None, route)
    late = ("enqueue__1", 2300, 2500, None, route)

    def ask(left):
        _idle_fills.calls_in_place(None, None, planned, sites, [], "sends", "host", list(left))

    # Sent after the window only: the link was busy, the window is left alone.
    with pytest.raises(_idle_fills.LeftAloneError) as alone:
        ask([late, ("enqueue__1", 2500, 2700, None, route)])
    assert list(alone.value.windows) == [(0, 40, 2040)]
    # One of them sent before the window: the fill's own mistake, an error.
    with pytest.raises(pulse.CompilationError, match="outside the window it fills") as raised:
        ask([early, late])
    assert raised.value.code == pulse.ErrorCode.TIMING


# -- A reading fill between a readout of the kernel and what is decided on it -------


@pulse.classical(max_latency_ns=50, link="host")
def amount(bits: pulse.Bits) -> float:
    return 3.0 * float(bits[0])


def _given_the_answer(use, line="da"):
    """b plays while a idles after its readout; then the answer of a
    classical function sent a's outcome is used as *use* says."""
    scope = {"pulse": pulse, "amount": amount}
    source = (
        "@pulse.kernel\n"
        "def given(a, b):\n"
        "    da = get_drive_line(a)\n"
        "    db = get_drive_line(b)\n"
        "    ra = get_readout_line(a)\n"
        "    drive(da, square(40, 0.1))\n"
        "    drive(db, square(40, 0.1))\n"
        "    sync(da, db, ra)\n"
        "    x = readout(ra, square(200, 0.05))\n"
        "    f = amount.submit([x]).result()\n"
        "    drive(db, square(2000, 0.01))\n"
        "    sync(da, db, ra)\n"
        f"    {use.replace('LINE', line)}\n"
        f"    drive({line}, square(40, 0.1))\n"
        "    drive(da, square(40, 0.1))\n"
    )
    exec(source, scope)  # noqa: S102
    return scope["given"]


_USES = [
    "shift_phase(LINE.tone, f)",
    "set_phase(LINE.tone, f)",
    "drive(LINE, square(40, f))",
]


# The cases beside the cover each catch a fault it misses.
@pytest.mark.each_value(keep=["drive(LINE, square(40, f))-alap"])
@pytest.mark.parametrize("schedule", _POLICIES)
@pytest.mark.parametrize("use", _USES)
def test_a_reading_fill_is_not_written_before_an_operation_given_a_value_of_the_outcome(
    use, schedule
):
    # Not a condition: a phase or an amplitude made of the outcome.
    kernel = _given_the_answer(use)
    plain = _plain(kernel, Q[0], Q[1], schedule=schedule, control=_MACHINE)
    for align in _ALIGNS:
        program = _program(
            kernel,
            Q[0],
            Q[1],
            fill=reset,
            schedule=schedule,
            control=_MACHINE,
            threshold=300,
            align=align,
            qudits=[Q[0]],
        )
        assert [(w.start, w.end, w.result) for w in program.idle_windows] == [
            (240, 2040, _decided(reset))
        ]
        assert _events(program) == _events(plain)
    # A fill that reads nothing out is written there.
    program = _program(
        kernel, Q[0], Q[1], fill=timed_wait, schedule=schedule, control=_MACHINE, threshold=300
    )
    assert program.idle_windows[0].result == "filled by timed_wait()"
    # Used on the other qudit's line only, the value keeps no fill off a.
    other = _given_the_answer(use, "db")
    program = _program(
        other,
        Q[0],
        Q[1],
        fill=reset,
        schedule=schedule,
        control=_MACHINE,
        threshold=300,
        qudits=[Q[0]],
    )
    assert [w.result for w in program.idle_windows] == ["filled by reset()"]


@pulse.kernel
def read_each_round_and_flip_after(a, b, n: int):
    """a idles and is read out in every round; after the loop it is
    flipped on the last outcome."""
    da = get_drive_line(a)
    db = get_drive_line(b)
    ra = get_readout_line(a)
    for _ in range(n):
        drive(da, square(40, 0.1))
        drive(db, square(40, 0.1))
        sync(da, db, ra)
        drive(db, square(2000, 0.01))
        sync(da, db, ra)
        x = readout(ra, square(200, 0.05))
        sync(da, db, ra)
    if x:
        drive(da, square(40, 0.2))


@pulse.kernel
def read_each_round(a, b, n: int):
    da = get_drive_line(a)
    db = get_drive_line(b)
    ra = get_readout_line(a)
    for _ in range(n):
        drive(da, square(40, 0.1))
        drive(db, square(40, 0.1))
        sync(da, db, ra)
        drive(db, square(2000, 0.01))
        sync(da, db, ra)
        readout(ra, square(200, 0.05))
        sync(da, db, ra)
    drive(da, square(40, 0.1))


@pytest.mark.parametrize("schedule", ["asap", "rcp"])
def test_a_window_whose_later_rounds_follow_the_kernels_readout_is_asked_to_its_last_round(
    schedule,
):
    # The window's first execution ends where the first readout begins;
    # every later one lies between a readout and the flip after the loop.
    args = (Q[0], Q[1], 6)
    program = _program(
        read_each_round_and_flip_after,
        *args,
        fill=reset,
        schedule=schedule,
        control=_MACHINE,
        threshold=300,
        align="start",
        qudits=[Q[0]],
    )
    assert [(w.start, w.end, w.rounds, w.result) for w in program.idle_windows] == [
        (40, 2040, 6, _decided(reset))
    ]
    # With nothing decided on the readouts, the same window is filled.
    program = _program(
        read_each_round,
        *args,
        fill=reset,
        schedule=schedule,
        control=_MACHINE,
        threshold=300,
        align="start",
        qudits=[Q[0]],
    )
    assert [(w.start, w.end, w.rounds, w.result) for w in program.idle_windows] == [
        (40, 2040, 6, "filled by reset()")
    ]


@pulse.kernel
def echo_then_flip(a, b):
    """a read out; a idles while b plays; a pulse on a; a flipped on the outcome."""
    da = get_drive_line(a)
    db = get_drive_line(b)
    ra = get_readout_line(a)
    drive(da, square(40, 0.1))
    drive(db, square(40, 0.1))
    sync(da, db, ra)
    outcome = readout(ra, square(200, 0.05))
    drive(db, square(2000, 0.01))
    sync(da, db, ra)
    drive(da, square(40, 0.1))
    if outcome:
        drive(da, square(40, 0.2))
    sync(da, db, ra)
    drive(da, square(40, 0.1))


@pulse.kernel
def wait_then_flip(a, b):
    da = get_drive_line(a)
    db = get_drive_line(b)
    ra = get_readout_line(a)
    drive(da, square(40, 0.1))
    drive(db, square(40, 0.1))
    sync(da, db, ra)
    outcome = readout(ra, square(200, 0.05))
    drive(db, square(2000, 0.01))
    sync(da, db, ra)
    wait(da, 40)
    if outcome:
        drive(da, square(40, 0.2))
    sync(da, db, ra)
    drive(da, square(40, 0.1))


@pulse.kernel
def two_idles_then_flip(a, b):
    """a read out; a idles; a pulse; a idles again; then flipped on the outcome."""
    da = get_drive_line(a)
    db = get_drive_line(b)
    ra = get_readout_line(a)
    drive(da, square(40, 0.1))
    drive(db, square(40, 0.1))
    sync(da, db, ra)
    outcome = readout(ra, square(200, 0.05))
    drive(db, square(2000, 0.01))
    sync(da, db, ra)
    drive(da, square(40, 0.1))
    drive(db, square(2000, 0.01))
    sync(da, db, ra)
    if outcome:
        drive(da, square(40, 0.2))
    sync(da, db, ra)
    drive(da, square(40, 0.1))


@pulse.kernel
def flip_on_the_round_before(a, b, n: int):
    """The readout ends a round; the flip decided on it starts the next."""
    da = get_drive_line(a)
    db = get_drive_line(b)
    ra = get_readout_line(a)
    sync(da, db, ra)
    outcome = readout(ra, square(200, 0.05))
    for _ in range(n):
        sync(da, db, ra)
        if outcome:
            drive(da, square(40, 0.2))
        sync(da, db, ra)
        drive(da, square(40, 0.1))
        sync(da, db, ra)
        outcome = readout(ra, square(200, 0.05))
        drive(db, square(2000, 0.01))
        sync(da, db, ra)


@pytest.mark.pairwise
@pytest.mark.parametrize("schedule", _POLICIES)
@pytest.mark.parametrize("fill", [reset, measure])
@pytest.mark.parametrize(
    ("kernel", "more"),
    [
        (echo_then_flip, ()),
        (wait_then_flip, ()),
        (two_idles_then_flip, ()),
        (flip_on_the_round_before, (20,)),
    ],
)
def test_a_reading_fill_is_not_written_between_a_readout_and_what_is_decided_on_it(
    kernel, more, fill, schedule
):
    args = (Q[0], Q[1], *more)
    plain = _plain(kernel, *args, schedule=schedule, control=_MACHINE)
    for align in ("start", "end"):
        program = _program(
            kernel,
            *args,
            fill=fill,
            schedule=schedule,
            control=_MACHINE,
            threshold=300,
            align=align,
            qudits=[Q[0]],
        )
        assert not any(w.filled for w in program.idle_windows)
        assert _events(program) == _events(plain)
        if schedule in ("asap", "rcp"):
            # (Placed as late as possible, a window can lie before the
            # kernel's readout, and is left alone for the readout line.)
            assert {w.result for w in program.idle_windows} == {_decided(fill)}


@pulse.kernel
def decided_echo_then_flip(a, b):
    """b read out and a decision asked for; b idles; a pulse on b; the
    flip on the answer."""
    da = get_drive_line(a)
    db = get_drive_line(b)
    rb = get_readout_line(b)
    sync(da, db, rb)
    x = readout(rb, square(200, 0.05))
    f = decide.submit([x]).result()
    drive(da, square(2500, 0.1))
    sync(da, db, rb)
    drive(db, square(40, 0.1))
    if f[0]:
        drive(db, square(40, 0.2))
    sync(da, db, rb)
    drive(db, square(40, 0.1))


@pytest.mark.parametrize("schedule", _POLICIES)
def test_a_reading_fill_is_not_written_before_what_is_decided_through_a_classical_call(schedule):
    plain = _plain(decided_echo_then_flip, Q[0], Q[1], schedule=schedule, control=_MACHINE)
    program = _program(
        decided_echo_then_flip,
        Q[0],
        Q[1],
        fill=reset,
        schedule=schedule,
        control=_MACHINE,
        threshold=300,
        qudits=[Q[1]],
    )
    assert [w.result for w in program.idle_windows] == [_decided(reset)]
    assert _events(program) == _events(plain)
    # A fill that reads nothing out is written there.
    program = _program(
        decided_echo_then_flip,
        Q[0],
        Q[1],
        fill=timed_wait,
        schedule=schedule,
        control=_MACHINE,
        threshold=300,
        qudits=[Q[1]],
    )
    assert [w.result for w in program.idle_windows] == ["filled by timed_wait()"]


@pulse.kernel
def flip_on_another(a, b, c):
    """c read out; a, which the kernel never reads out, flipped on c's
    outcome after a idles."""
    da = get_drive_line(a)
    db = get_drive_line(b)
    dc = get_drive_line(c)
    ra = get_readout_line(a)
    rc = get_readout_line(c)
    drive(da, square(40, 0.1))
    drive(db, square(40, 0.1))
    sync(da, db, dc, ra, rc)
    outcome = readout(rc, square(200, 0.05))
    drive(db, square(2000, 0.01))
    sync(da, db, dc, ra, rc)
    if outcome:
        drive(da, square(40, 0.2))
    sync(da, db, dc, ra, rc)
    drive(da, square(40, 0.1))


@pulse.kernel
def branch_much_later(a, b, c):
    """a idles and its idle ends at a sync; much later, after c is read
    out, a is flipped on c's outcome."""
    da = get_drive_line(a)
    db = get_drive_line(b)
    dc = get_drive_line(c)
    ra = get_readout_line(a)
    rc = get_readout_line(c)
    drive(da, square(40, 0.1))
    drive(db, square(40, 0.1))
    sync(da, db, ra)
    drive(db, square(2000, 0.01))
    sync(da, db, ra)
    drive(dc, square(1000, 0.1))
    drive(db, square(40, 0.1))
    sync(dc, rc)
    outcome = readout(rc, square(200, 0.05))
    sync(dc, rc, db)
    drive(db, square(40, 0.1))
    if outcome:
        drive(da, square(40, 0.2))
    drive(da, square(40, 0.1))


@pytest.mark.pairwise
@pytest.mark.parametrize("schedule", ["asap", "alap", "alap_rcp"])
@pytest.mark.parametrize("fill", [measure, reset, timed_wait])
@pytest.mark.parametrize("kernel", [flip_on_another, branch_much_later])
def test_a_fill_on_a_qudit_the_kernel_never_reads_out_is_written_before_a_branch(
    kernel, fill, schedule
):
    # A fill that reads out; one that reads nothing out leaves the window
    # alone, as it always did.
    args = (Q[0], Q[1], Q[2])
    program, _ = _added(
        kernel, *args, fill=fill, schedule=schedule, control=_MACHINE, threshold=300, qudits=[Q[0]]
    )
    result = (
        "left alone: in or next to an arm of a branch"
        if fill is timed_wait
        else f"filled by {fill.__name__}()"
    )
    assert [(w.start, w.end, w.result) for w in program.idle_windows] == [(40, 2040, result)]


# -- A rule whose fill only drives gets what it always got --------------------------


@pulse.kernel
def drives_and_waits(qudit, window):
    line = get_drive_line(qudit)
    drive(line, square(40, 0.1))
    wait(line, 196)
    drive(line, square(40, 0.1))


@pulse.kernel
def short_idle_before_a_branch(a, b):
    """a idles for 2000 cycles, then for 150 before a flip on b's outcome."""
    da = get_drive_line(a)
    db = get_drive_line(b)
    rb = get_readout_line(b)
    drive(da, square(40, 0.1))
    drive(db, square(40, 0.1))
    sync(da, db)
    drive(db, square(2000, 0.01))
    sync(da, db)
    drive(da, square(40, 0.1))
    sync(da, db, rb)
    outcome = readout(rb, square(150, 0.05))
    if outcome:
        drive(da, square(40, 0.2))
    drive(da, square(40, 0.1))


@pytest.mark.parametrize("schedule", _POLICIES)
def test_a_fill_too_long_for_a_window_before_a_branch_leaves_that_window_alone(schedule):
    # As long as that window was left alone, the program compiled: it still does.
    program, added = _added(
        short_idle_before_a_branch, Q[0], Q[1], fill=drives_and_waits, schedule=schedule
    )
    assert [(w.cycles, w.result) for w in program.idle_windows if w.qudit == 0][:2] == [
        (2000, "filled by drives_and_waits()"),
        (150, "left alone: in or next to an arm of a branch"),
    ]
    assert sum(event[0] == "drive" for event in added) == 2


def _never_the_other_way(*args):
    raise AssertionError("a fill that only drives is not compiled by _idle_fills")


@pytest.mark.parametrize("schedule", _POLICIES)
def test_a_fill_that_only_drives_is_never_compiled_the_other_way(monkeypatch, schedule):
    # Next to a branch too: the program is what it always was, at no cost.
    monkeypatch.setattr(_idle_fills, "_specialize_fills", _never_the_other_way)
    plain = _plain(two_windows_and_a_branch, Q[0], Q[1], schedule=schedule)
    program = _program(
        two_windows_and_a_branch,
        Q[0],
        Q[1],
        fill=drives_and_waits,
        schedule=schedule,
        qudits=[Q[0]],
        leading=True,
    )
    assert [w.result for w in program.idle_windows][-1] == (
        "left alone: in or next to an arm of a branch"
    )
    assert sum(w.filled for w in program.idle_windows) == 2
    was, now = _events(plain), _events(program)
    assert [event for event in now if event in was] == was


@pulse.kernel
def limit_and_branch(a, b, c):
    """a and b idle while c plays; a's idle ends at a flip on c's outcome."""
    da = get_drive_line(a)
    db = get_drive_line(b)
    dc = get_drive_line(c)
    rc = get_readout_line(c)
    drive(da, square(40, 0.1))
    sync(da, db, dc, rc)
    drive(db, square(40, 0.1))
    sync(da, db, dc, rc)
    x = readout(rc, square(200, 0.05))
    sync(da, db, dc, rc)
    drive(dc, square(2000, 0.01))
    sync(da, db, dc, rc)
    if x:
        drive(da, square(40, 0.2))
    sync(da, db, dc, rc)
    drive(db, square(40, 0.1))


@pytest.mark.parametrize("schedule", ["asap", "alap"])
def test_an_error_of_the_program_compiled_as_before_is_the_programs(schedule):
    from cudaq_pulse.controller import ControllerLimitError

    from tests._handles import ladder_target

    qpu = ladder_target(
        3, control_system=pulse.ControlSystem(controllers=[_box(3)], max_concurrent_drives=1)
    )
    q = qpu.qudits
    compiled = pulse.compile(limit_and_branch, schedule=schedule)
    assert [w.qudit for w in compiled.replace_idle(_rule(None)).lower(*q[:3]).idle_windows] == [
        0,
        1,
    ]
    # One drive at once: b's fill beside c's pulse is one too many, as it
    # always was. That a's window ends at a branch does not change it.
    with pytest.raises(ControllerLimitError, match="filled by drives_and_waits"):
        compiled.replace_idle(_rule(drives_and_waits)).lower(*q[:3])


def _rule(fill):
    return pulse.IdleReplacement(fill, threshold=300)


@pulse.kernel
def two_windows_and_a_branch(a, b):
    """a idles for 2000 cycles, for 600, and for 2000 before a flip on b's outcome."""
    da = get_drive_line(a)
    db = get_drive_line(b)
    rb = get_readout_line(b)
    drive(da, square(40, 0.1))
    drive(db, square(40, 0.1))
    sync(da, db)
    drive(db, square(2000, 0.01))
    sync(da, db)
    drive(da, square(40, 0.1))
    drive(db, square(600, 0.01))
    sync(da, db)
    drive(da, square(40, 0.1))
    sync(da, db, rb)
    outcome = readout(rb, square(2000, 0.05))
    if outcome:
        drive(da, square(40, 0.2))
    drive(da, square(40, 0.1))


def test_a_fill_written_without_a_pulse_leaves_a_reading_fills_window_alone(monkeypatch):
    # The proof finds the written fill without a pulse of its own.
    real = _idle_fills._runs_as_reported

    def blind(final, runs, loops, name):
        return real([item for item in final if item.__class__ is tuple], runs, loops, name)

    monkeypatch.setitem(_idle_fills.prove.__globals__, "_runs_as_reported", blind)
    program = _program(host, Q[0], Q[1], fill=measure, qudits=[Q[0]])
    assert [w.result for w in program.idle_windows] == [
        "left alone: with its fill written in, the program does not keep its times (another "
        "operation would move, or the fill would leave its window)"
    ]
    with pytest.raises(pulse.InternalError, match="plays no pulse") as raised:
        _program(host, Q[0], Q[1], fill=timed_wait, qudits=[Q[0]])
    assert type(raised.value) is pulse.InternalError


def test_a_fill_that_syncs_its_line_with_itself_is_told_so_by_sync():
    @pulse.kernel
    def syncs_its_line(qudit, window):
        line = get_drive_line(qudit)
        drive(line, square(40, 0.1))
        sync(line, line)
        drive(line, square(40, 0.1))

    # A fill may sync its lines; this sync is the mistake it is anywhere.
    for schedule in _POLICIES:
        with pytest.raises(pulse.CompilationError) as raised:
            _program(host, Q[0], Q[1], fill=syncs_its_line, schedule=schedule, qudits=[Q[0]])
        assert "sync(): lines 1 and 2 are the same line" in str(raised.value)
        assert raised.value.code == pulse.ErrorCode.WRONG_ARGUMENT


def test_planning_again_and_again_is_an_internal_error_and_does_not_hang():
    assert _idle_fills._counted(0, 3, "host") == 1
    with pytest.raises(pulse.InternalError, match="were planned 3 times"):
        _idle_fills._counted(3, 3, "host")


# -- Crowded qudits, named lines, stagger, lengths the schedule gives ---------------


@pulse.kernel
def ef_then_branch(a, b):
    """a's own line and its "ef" line both reach a, which is crowded; b's
    idle ends where a branch on b's outcome begins."""
    own = get_drive_line(a)
    other = get_drive_line(a, line="ef")
    ra = get_readout_line(a)
    db = get_drive_line(b)
    rb = get_readout_line(b)
    sync(own, other, ra, db, rb)
    m = readout(rb, square(200, 0.05))
    sync(own, other, ra, db, rb)
    drive(other, square(1000, 0.05))
    sync(own, other, ra, db, rb)
    if m:
        drive(db, square(40, 0.2))
    drive(own, square(40, 0.2))


@pulse.kernel
def echo(qudit, window):
    line = get_drive_line(qudit)
    drive(line, square(40, 0.1))


def _crowded_system():
    from tests.test_named_lines import EF, _beam

    return _beam(0, 1, 2, EF)


@pytest.mark.parametrize("schedule", ["asap", "alap"])
@pytest.mark.parametrize("fill", [echo, reset])
def test_a_crowded_qudit_has_no_window_beside_one_that_ends_at_a_branch(schedule, fill):
    # Whichever way the program is compiled, a qudit two drive lines reach
    # idles on neither alone: no fill is written on it.
    qs = _crowded_system()
    q = qs.qudits
    compiled = pulse.compile(ef_then_branch, quantum_system=qs, schedule=schedule)
    plain = compiled.lower(q[0], q[1])
    program = compiled.replace_idle(pulse.IdleReplacement(fill, threshold=100, leading=True)).lower(
        q[0], q[1]
    )
    assert [w.qudit for w in program.idle_windows] == [1]
    assert not program.idle_windows[0].filled
    assert _events(program) == _events(plain)


def test_a_reading_fill_fills_a_window_on_a_system_that_names_a_line():
    # The kernel holds the qudit's readout line under a key of the named
    # line's own value; the fill fetches it by the qudit.
    qs = _crowded_system()
    q = qs.qudits
    rule = pulse.IdleReplacement(reset, threshold=100, qudits=[q[0]])
    program = pulse.compile(host, quantum_system=qs).replace_idle(rule).lower(q[0], q[1])
    assert [w.result for w in program.idle_windows] == ["filled by reset()"]
    assert sum(e.kind == "readout" for e in program.schedule) == 2


@pulse.kernel
def coloured_reset(qudit, window, colour):
    line = get_drive_line(qudit)
    readout_line = get_readout_line(qudit)
    sync(line, readout_line)
    outcome = readout(readout_line, square(200, 0.05))
    sync(line, readout_line)
    if outcome:
        drive(line, square(40 + 40 * colour, 0.2))


@pytest.mark.parametrize("schedule", ["asap", "alap"])
def test_a_staggered_rule_gives_a_reading_fill_its_colour(schedule):
    rule = pulse.IdleReplacement(coloured_reset, threshold=100, qudits=[Q[0]], stagger=True)
    program = pulse.compile(host, schedule=schedule).replace_idle(rule).lower(Q[0], Q[1])
    (window,) = program.idle_windows
    assert window.result == "filled by coloured_reset(), colour 0 of 1"
    readouts = [e for e in program.schedule if e.kind == "readout"]
    assert len(readouts) == 2
    # Colour 0: the flip is 40 cycles long.
    flips = [e for e in program.schedule if e.kind == "drive" and e.qudit == 0]
    assert any(e.end - e.start == 40 and window.start < e.start < window.end for e in flips)


@pulse.kernel
def tight(a, b):
    """a idles for 280 cycles; a reset there takes 200 cycles of readout,
    the controller's feedback time and a flip of 40."""
    da = get_drive_line(a)
    db = get_drive_line(b)
    ra = get_readout_line(a)
    drive(da, square(40, 0.1))
    drive(db, square(40, 0.1))
    sync(da, db, ra)
    drive(db, square(280, 0.01))
    sync(da, db, ra)
    drive(da, square(40, 0.1))
    sync(da, ra)
    return readout(ra, square(200, 0.05))


@pytest.mark.each_value
@pytest.mark.parametrize("schedule", _POLICIES)
@pytest.mark.parametrize(("latency", "filled"), [(40, True), (41, False), (60, False)])
def test_a_reset_the_controllers_feedback_time_makes_too_long_leaves_its_window_alone(
    schedule, latency, filled
):
    from tests._handles import ladder_target

    qpu = ladder_target(
        2,
        control_system=pulse.ControlSystem(controllers=[_box(2, feedback_latency_cycles=latency)]),
    )
    q = qpu.qudits
    compiled = pulse.compile(tight, schedule=schedule)
    program = compiled.replace_idle(
        pulse.IdleReplacement(reset, threshold=100, qudits=[q[0]])
    ).lower(q[0], q[1])
    (window,) = program.idle_windows
    assert window.filled is filled
    if not filled:
        assert _events(program) == _events(compiled.lower(q[0], q[1]))
        assert window.result == (
            f"left alone: reset() takes {240 + latency} cycles here, {latency - 40} more "
            "than the window"
        )


# -- A drive-only rule beside a reading one: what it always got ---------------------


@pulse.kernel
def both_idle_then_branch(a, b, c):
    """a and b idle while c is read out and plays; then b is flipped on c's
    outcome."""
    da = get_drive_line(a)
    db = get_drive_line(b)
    dc = get_drive_line(c)
    ra = get_readout_line(a)
    rc = get_readout_line(c)
    drive(da, square(40, 0.1))
    drive(db, square(40, 0.1))
    sync(da, db, dc, ra, rc)
    m = readout(rc, square(200, 0.05))
    drive(dc, square(2000, 0.01))
    sync(da, db, dc, ra, rc)
    if m:
        drive(db, square(40, 0.2))
    drive(da, square(40, 0.1))
    drive(db, square(40, 0.1))


@pytest.mark.parametrize("schedule", _POLICIES)
def test_a_drive_only_rule_compiled_beside_a_reading_one_leaves_its_branch_window_alone(
    schedule,
):
    args = (Q[0], Q[1], Q[2])
    compiled = pulse.compile(both_idle_then_branch, schedule=schedule)
    alone = compiled.replace_idle(
        pulse.IdleReplacement(timed_drive, threshold=100, qudits=[Q[1]])
    ).lower(*args)
    both = compiled.replace_idle(
        pulse.IdleReplacement(reset, threshold=100, qudits=[Q[0]]),
        pulse.IdleReplacement(timed_drive, threshold=100, qudits=[Q[1]]),
    ).lower(*args)
    rows = {w.qudit: w.result for w in both.idle_windows}
    assert rows[1] == "left alone: in or next to an arm of a branch"
    assert [w.result for w in alone.idle_windows] == [rows[1]]
    assert rows[0] == "filled by reset()"


def test_a_window_row_has_no_group():
    assert "group" not in vars(pulse.compiler.IdleWindow)


def test_the_plan_of_a_fill_that_only_drives_keeps_nothing_for_reading_fills(monkeypatch):
    # What a fill that reads out needs of each tile (Tile.parts, .first,
    # .gap) is not made for one that only drives.
    real = _idle_windows.plan
    made = []

    def kept(*args, **kwargs):
        planned, windows = real(*args, **kwargs)
        made.append(planned)
        return planned, windows

    monkeypatch.setattr(_idle_windows, "plan", kept)
    program = _program(host, Q[0], Q[1], fill=timed_drive, qudits=[Q[0]])
    assert [w.result for w in program.idle_windows] == ["filled by timed_drive()"]
    assert made and not any(planned.keeps_parts for planned in made)
    tiles = [tile for planned in made for tile in _idle_fills._all_tiles(planned)]
    assert tiles and not any(hasattr(tile, "parts") for tile in tiles)


def test_a_reading_fill_whose_comparison_is_not_made_leaves_its_window_alone(monkeypatch):
    # The proof could not compare the loops' executions one by one: the
    # window says so instead of the compilation failing.
    def uncompared(*args):
        raise _idle_windows._UncomparedError(
            "idle replacement: not compared", "left alone: not compared"
        )

    monkeypatch.setattr(_idle_fills, "prove", uncompared)
    program = _program(host, Q[0], Q[1], fill=measure, qudits=[Q[0]])
    assert [w.result for w in program.idle_windows] == ["left alone: not compared"]
    assert _events(program) == _events(_plain(host, Q[0], Q[1]))


# -- Which way a fill is compiled decides its cost, never its program --------------

LONG = 196


@pulse.kernel
def drives_and_waits_named(qudit, window):
    """drives_and_waits() with its wait a module constant."""
    line = get_drive_line(qudit)
    drive(line, square(40, 0.1))
    wait(line, LONG)
    drive(line, square(40, 0.1))


@pytest.mark.parametrize("schedule", _POLICIES)
def test_a_fill_that_only_drives_whatever_it_names_leaves_a_short_window_before_a_branch_alone(
    schedule,
):
    # Too long for the window before the branch, which is never tried: the
    # program compiles as with the literal, and is that program.
    literal = _program(
        short_idle_before_a_branch, Q[0], Q[1], fill=drives_and_waits, schedule=schedule
    )
    named = _program(
        short_idle_before_a_branch, Q[0], Q[1], fill=drives_and_waits_named, schedule=schedule
    )
    assert [(w.cycles, w.result) for w in named.idle_windows if w.qudit == 0][:2] == [
        (2000, "filled by drives_and_waits_named()"),
        (150, "left alone: in or next to an arm of a branch"),
    ]
    assert named.export_to_controller() == literal.export_to_controller()


def _through_a_closure():
    helper = measure

    @pulse.kernel
    def via_closure(qudit, window):
        helper(qudit, window)

    return via_closure


@pulse.kernel
def custom(qudit):
    """A helper kernel of this module named like a waveform: it reads out."""
    line = get_drive_line(qudit)
    readout_line = get_readout_line(qudit)
    drive(line, square(40, 0.1))
    sync(line, readout_line)
    readout(readout_line, square(200, 0.05))
    sync(line, readout_line)


@pulse.kernel
def shadowed(qudit, window):
    custom(qudit)


@pytest.mark.each_value
@pytest.mark.parametrize("schedule", _POLICIES)
@pytest.mark.parametrize("fill", [_through_a_closure(), shadowed])
def test_a_fill_that_reads_out_through_a_helper_is_written_before_a_branch(fill, schedule):
    # Whatever names its code uses: tracing it says that it reads out.
    program = _program(
        flip_on_another,
        Q[0],
        Q[1],
        Q[2],
        fill=fill,
        schedule=schedule,
        control=_MACHINE,
        threshold=300,
        qudits=[Q[0]],
    )
    assert [(w.start, w.end, w.result) for w in program.idle_windows] == [
        (40, 2040, f"filled by {fill.__name__}()")
    ]
    assert sum(e.kind == "readout" for e in program.schedule) == 2


@pulse.kernel
def maybe_a_branch(a, b, branch: int):
    da = get_drive_line(a)
    db = get_drive_line(b)
    ra = get_readout_line(a)
    rb = get_readout_line(b)
    drive(da, square(40, 0.1))
    drive(db, square(40, 0.1))
    sync(da, db, ra, rb)
    outcome = readout(rb, square(200, 0.05))
    drive(db, square(2000, 0.01))
    sync(da, db, ra, rb)
    if branch:
        if outcome:
            drive(da, square(40, 0.2))
    drive(da, square(40, 0.1))


def test_only_a_fill_seen_reading_out_keeps_the_other_way(monkeypatch):
    # A fill that only drives is not compiled the other way at all, whatever
    # the program before it was.
    calls = []
    real = _idle_fills._specialize_fills

    def counted(*args, **kwargs):
        calls.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(_idle_fills, "_specialize_fills", counted)
    compiled = pulse.compile(maybe_a_branch, schedule="rcp")
    plain = compiled.replace_idle(pulse.IdleReplacement(drives_and_waits_named, threshold=100))
    for branch in (1, 0, 1):
        program = plain.lower(Q[0], Q[1], branch)
        assert program.idle_windows[0].filled is (branch == 0)
    assert calls == []
    reading = compiled.replace_idle(pulse.IdleReplacement(measure, threshold=100, qudits=[Q[0]]))
    assert reading.lower(Q[0], Q[1], 0).idle_windows[0].filled
    assert len(calls) == 1
    assert plain.lower(Q[0], Q[1], 0).idle_windows[0].filled
    assert len(calls) == 1
    # A fill seen to read out keeps the other way for its later programs;
    # the drive-only rule's programs never take it.
    reading.lower(Q[1], Q[0], 0)
    assert len(calls) == 2


@pulse.kernel
def reads_when_long(qudit, window):
    """Reads out only in a window longer than 1000 cycles."""
    line = get_drive_line(qudit)
    if window > 1000:
        readout_line = get_readout_line(qudit)
        sync(line, readout_line)
        readout(readout_line, square(200, 0.05))
        sync(line, readout_line)
    else:
        drive(line, square(40, 0.1))


def test_a_fill_that_reads_out_only_in_long_windows_is_asked_at_each_length():
    # Its trace depends on the window's length: each length is asked.
    program = _program(
        flip_on_another,
        Q[0],
        Q[1],
        Q[2],
        fill=reads_when_long,
        control=_MACHINE,
        threshold=300,
        qudits=[Q[0]],
    )
    assert [w.result for w in program.idle_windows] == ["filled by reads_when_long()"]
    assert sum(e.kind == "readout" for e in program.schedule) == 2
    assert _idle_reads._reads_window(reads_when_long.__pulse_kernel_fn__)
    assert not _idle_reads._reads_window(drives_and_waits_named.__pulse_kernel_fn__)


# -- What the answer of the trace alone is kept by ----------------------------------


@pulse.kernel
def flip_after(a, b, c, n: int):
    """As flip_on_another, with a's window n cycles long."""
    da = get_drive_line(a)
    db = get_drive_line(b)
    dc = get_drive_line(c)
    ra = get_readout_line(a)
    rc = get_readout_line(c)
    drive(da, square(40, 0.1))
    drive(db, square(40, 0.1))
    sync(da, db, dc, ra, rc)
    outcome = readout(rc, square(200, 0.05))
    drive(db, square(n, 0.01))
    sync(da, db, dc, ra, rc)
    if outcome:
        drive(da, square(40, 0.2))
    sync(da, db, dc, ra, rc)
    drive(da, square(40, 0.1))


@pulse.kernel
def two_flips(a, b, c):
    """a and b idle while c is read out and driven, then both are flipped
    on c's outcome."""
    da = get_drive_line(a)
    db = get_drive_line(b)
    dc = get_drive_line(c)
    ra = get_readout_line(a)
    rb = get_readout_line(b)
    rc = get_readout_line(c)
    drive(da, square(40, 0.1))
    drive(db, square(40, 0.1))
    sync(da, db, dc, ra, rb, rc)
    outcome = readout(rc, square(200, 0.05))
    drive(dc, square(2000, 0.01))
    sync(da, db, dc, ra, rb, rc)
    if outcome:
        drive(da, square(40, 0.2))
        drive(db, square(40, 0.2))
    sync(da, db, dc, ra, rb, rc)
    drive(da, square(40, 0.1))
    drive(db, square(40, 0.1))


@pulse.kernel
def reset_body(qudit):
    line = get_drive_line(qudit)
    readout_line = get_readout_line(qudit)
    sync(line, readout_line)
    outcome = readout(readout_line, square(200, 0.05))
    sync(line, readout_line)
    if outcome:
        drive(line, square(40, 0.2))
    sync(line, readout_line)


@pulse.kernel
def echo_body(qudit):
    line = get_drive_line(qudit)
    drive(line, square(40, 0.1))
    wait(line, 100)
    drive(line, square(40, 0.1))


AUXILIARY = {Q[0]: False, Q[1]: True}


@pulse.kernel
def by_role(qudit, window):
    """Resets an auxiliary, echoes a data qudit."""
    if AUXILIARY[qudit]:
        reset_body(qudit)
    else:
        echo_body(qudit)


@pytest.mark.parametrize("schedule", ["asap", "alap"])
@pytest.mark.parametrize("auxiliary", [0, 1])
def test_the_answer_is_kept_per_qudit(monkeypatch, schedule, auxiliary):
    monkeypatch.setitem(AUXILIARY, Q[0], auxiliary == 0)
    monkeypatch.setitem(AUXILIARY, Q[1], auxiliary == 1)
    rule = pulse.IdleReplacement(by_role, threshold=300, qudits=[Q[0], Q[1]])
    compiled = pulse.compile(two_flips, schedule=schedule, control_system=_MACHINE)
    program = compiled.replace_idle(rule).lower(Q[0], Q[1], Q[2])
    assert {w.qudit: w.filled for w in program.idle_windows} == {
        auxiliary: True,
        1 - auxiliary: False,
    }
    assert sum(e.kind == "readout" for e in program.schedule) == 2


READ = False


@pulse.kernel
def by_global(qudit, window):
    """Resets when the module's READ is set, else echoes."""
    if READ:
        reset_body(qudit)
    else:
        echo_body(qudit)


class _Settings:
    read = False


def _by_closure(settings):
    @pulse.kernel
    def by_closure(qudit, window):
        if settings.read:
            reset_body(qudit)
        else:
            echo_body(qudit)

    return by_closure


def _flipped(fill):
    program = _program(
        flip_after,
        Q[0],
        Q[1],
        Q[2],
        2000,
        fill=fill,
        control=_MACHINE,
        threshold=300,
        qudits=[Q[0]],
    )
    return [w.result for w in program.idle_windows]


def test_the_answer_is_asked_again_when_what_the_fill_reads_changes(monkeypatch):
    # A global, and an attribute of an object its closure holds: as any
    # kernel's guard sees them, between two compilations.
    global READ
    monkeypatch.setattr(sys.modules[__name__], "READ", False)
    assert _flipped(by_global) == ["left alone: in or next to an arm of a branch"]
    READ = True
    assert _flipped(by_global) == ["filled by by_global()"]
    settings = _Settings()
    fill = _by_closure(settings)
    assert _flipped(fill) == ["left alone: in or next to an arm of a branch"]
    settings.read = True
    assert _flipped(fill) == ["filled by by_closure()"]


def long_resets_shapes():
    """Fills that reset in a window of 1000 cycles or more, reading the
    window's length in the shapes that Python 3.13 and later compile into a
    superinstruction with a store."""

    @pulse.kernel
    def in_a_comprehension(qudit, window):
        fits = [w for w in (1000,) if window >= w]
        if fits:
            reset_body(qudit)
        else:
            echo_body(qudit)

    @pulse.kernel
    def after_a_store(qudit, window):
        line = get_drive_line(qudit)
        lead = window - 1000
        if lead >= 0:
            reset_body(qudit)
        else:
            drive(line, square(40, 0.1))

    @pulse.kernel
    def in_a_loop(qudit, window):
        n = 0
        for _ in range(2):
            n = window
        if n >= 1000:
            reset_body(qudit)
        else:
            echo_body(qudit)

    return [in_a_comprehension, after_a_store, in_a_loop]


@pytest.mark.parametrize("fill", long_resets_shapes(), ids=lambda fill: fill.__name__)
def test_a_fill_that_reads_its_windows_length_is_asked_at_each_length(fill):
    assert _idle_reads._reads_window(fill.__pulse_kernel_fn__)
    short = _program(
        flip_after,
        Q[0],
        Q[1],
        Q[2],
        400,
        fill=fill,
        control=_MACHINE,
        threshold=300,
        qudits=[Q[0]],
    )
    assert not any(w.filled for w in short.idle_windows)
    assert _flipped(fill) == [f"filled by {fill.__name__}()"]


@pulse.kernel
def arm_then_idle(a, b):
    """a's idle starts in an arm of a branch on b's outcome and ends at a
    sync: no way of compiling writes it."""
    da = get_drive_line(a)
    db = get_drive_line(b)
    ra = get_readout_line(a)
    rb = get_readout_line(b)
    drive(da, square(40, 0.1))
    sync(da, db, ra, rb)
    m = readout(rb, square(200, 0.05))
    if m:
        drive(da, square(40, 0.1))
    drive(db, square(2000, 0.1))
    sync(da, db, ra, rb)
    drive(da, square(40, 0.1))


def test_a_gap_no_way_writes_is_not_traced_for(monkeypatch):
    calls = []
    real = _idle_reads.reads_at

    def counted(*args, **kwargs):
        calls.append(args[2])
        return real(*args, **kwargs)

    monkeypatch.setattr(_idle_reads, "reads_at", counted)
    program = _program(arm_then_idle, Q[0], Q[1], fill=measure, qudits=[Q[0]], threshold=300)
    assert [w.result for w in program.idle_windows] == [
        "left alone: in or next to an arm of a branch"
    ]
    assert calls == []


# -- Rows, guards and threads of the trace alone --------------------------------------


@pulse.kernel
def rounds_then_flips(a, b, c, d):
    da = get_drive_line(a)
    ra = get_readout_line(a)
    db = get_drive_line(b)
    rb = get_readout_line(b)
    dc = get_drive_line(c)
    rc = get_readout_line(c)
    dd = get_drive_line(d)
    rd = get_readout_line(d)
    for _ in range(2):
        sync(db, rb)
        m0 = readout(rb, square(200, 0.05))
        sync(dc, rc)
        wait(dd, 200)
        if m0:
            drive(da, square(40, 0.2))
    sync(da, db, dc, dd, ra, rb, rc, rd)
    sync(da, db, dc, dd)
    drive(db, square(120, 0.05))
    drive(db, square(120, 0.05))
    drive(dc, square(400, 0.05))
    drive(da, square(200, 0.05))
    wait(dd, 400)
    sync(db, rb)
    m1 = readout(rb, square(200, 0.05))
    for _ in range(3):
        sync(db, rb)
        readout(rb, square(200, 0.05))
        if m1:
            drive(db, square(40, 0.2))
        drive(dc, square(200, 0.05))
        drive(db, square(400, 0.05))


def _rounds_rows():
    rule = pulse.IdleReplacement(
        reset_body_fill, threshold=100, align="end", leading=True, trailing=True, qudits=[Q[0]]
    )
    compiled = pulse.compile(rounds_then_flips, schedule="alap", unroll_threshold=2)
    program = compiled.replace_idle(rule).lower(Q[0], Q[1], Q[2], Q[3])
    return [(w.qudit, w.start, w.end, w.result) for w in program.idle_windows]


@pulse.kernel
def reset_body_fill(qudit, window):
    reset_body(qudit)


def test_a_windows_reason_does_not_depend_on_what_was_compiled_before():
    fresh = _rounds_rows()
    # The fill seen to read out in another program, and its traces alone kept.
    _flipped(reset_body_fill)
    assert _rounds_rows() == fresh
    _idle_reads._READS.clear()
    _idle_reads._READ_OUT[reset_body_fill.__pulse_kernel_fn__] = _Holds()
    assert _rounds_rows() == fresh


class _Holds:
    """A guard that holds."""

    def check(self):
        return True


class _Config:
    def __init__(self):
        self._read = False

    def reads(self):
        return self._read


CONFIG = _Config()


@pulse.kernel
def by_method(qudit, window):
    """Resets when CONFIG.reads(), else echoes."""
    if CONFIG.reads():
        reset_body(qudit)
    else:
        echo_body(qudit)


@pulse.kernel
def by_environment(qudit, window):
    """Resets when an environment variable says so, else echoes."""
    if os.environ.get("CUDAQ_PULSE_TEST_FILL_READS") == "1":
        reset_body(qudit)
    else:
        echo_body(qudit)


def test_the_answer_is_asked_again_when_a_method_or_the_environment_says_otherwise(
    monkeypatch,
):
    # A method's result, and a host call whose result can change: as a
    # kernel's own guard sees them.
    monkeypatch.setattr(CONFIG, "_read", False)
    assert _flipped(by_method) == ["left alone: in or next to an arm of a branch"]
    CONFIG._read = True
    assert _flipped(by_method) == ["filled by by_method()"]
    monkeypatch.setenv("CUDAQ_PULSE_TEST_FILL_READS", "0")
    assert _flipped(by_environment) == ["left alone: in or next to an arm of a branch"]
    monkeypatch.setenv("CUDAQ_PULSE_TEST_FILL_READS", "1")
    assert _flipped(by_environment) == ["filled by by_environment()"]


def test_two_threads_that_find_a_fills_guard_failed_both_go_on():
    # Both drop the fill's entry; neither fails for the other having done so.
    import threading
    import time

    class Slow:
        def check(self):
            time.sleep(0.05)
            return False

    _idle_reads._READ_OUT[reset_body_fill.__pulse_kernel_fn__] = Slow()
    options = _idle._IdleOptions(
        idle_replacement=pulse.IdleReplacement(reset_body_fill, threshold=300)
    )
    errors, answers = [], []

    def ask():
        try:
            answers.append(_idle_reads._seen_reading(options))
        except Exception as error:  # noqa: BLE001
            errors.append(error)

    threads = [threading.Thread(target=ask) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert errors == []
    assert answers == [False, False]


def test_only_a_gap_that_ends_at_an_op_in_an_arm_is_looked_at(monkeypatch):
    looked = []
    real = _idle_reads._may_be_written

    def counted(gap):
        looked.append(gap)
        return real(gap)

    monkeypatch.setattr(_idle_reads, "_may_be_written", counted)
    program = _program(host, Q[0], Q[1], fill=reset_body_fill, qudits=[Q[0]])
    assert [w.result for w in program.idle_windows] == ["filled by reset_body_fill()"]
    assert looked == []
    _idle_reads._READ_OUT.clear()
    assert _flipped(reset_body_fill) == ["filled by reset_body_fill()"]
    assert looked


@pulse.kernel
def fetches_and_never_uses(a, b):
    """a's readout line is fetched and never used; a idles while b plays."""
    da = get_drive_line(a)
    db = get_drive_line(b)
    get_readout_line(a)
    drive(da, square(40, 0.1))
    drive(db, square(40, 0.1))
    sync(da, db)
    drive(db, square(2000, 0.01))
    sync(da, db)
    drive(da, square(40, 0.1))


@pytest.mark.parametrize("schedule", _POLICIES)
def test_a_reading_fill_on_a_line_the_kernel_never_uses_leaves_its_window_alone(schedule):
    plain = _plain(fetches_and_never_uses, Q[0], Q[1], schedule=schedule)
    program = _program(
        fetches_and_never_uses, Q[0], Q[1], fill=measure, schedule=schedule, qudits=[Q[0]]
    )
    assert [w.result for w in program.idle_windows] == [
        "left alone: measure() uses a line that fetches_and_never_uses() fetches and never "
        "uses, so the program without the fill does not have it (a sync of that line with "
        "the qudit's drive line in the kernel, before the window, is enough)"
    ]
    assert _events(program) == _events(plain)


def test_a_fill_seen_to_read_out_is_asked_again_once_what_it_read_changes(monkeypatch):
    # The flag turned off after a program that read out: the next program
    # is compiled as for a fill that only drives, not handed over.
    handed = []
    real = _idle_fills._handed_over

    def counted(*args, **kwargs):
        handed.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(_idle_fills, "_handed_over", counted)
    monkeypatch.setattr(CONFIG, "_read", True)
    assert _flipped(by_method) == ["filled by by_method()"]
    assert handed
    CONFIG._read = False
    handed.clear()
    assert _flipped(by_method) == ["left alone: in or next to an arm of a branch"]
    assert handed == []


def _held_by_what_it_reads(read):
    """A fill that reads a flag of its own config object, which holds the
    fill: what its trace read refers back to it."""
    import types

    box = types.SimpleNamespace(read=read)

    @pulse.kernel
    def by_box(qudit, window):
        if box.read:
            reset_body(qudit)
        else:
            echo_body(qudit)

    box.me = by_box
    return by_box


@pytest.mark.parametrize("read", [False, True])
def test_a_dropped_fill_is_freed_whatever_was_kept_of_its_trace(read):
    import gc

    alive = []
    for _ in range(5):
        fill = _held_by_what_it_reads(read)
        _flipped(fill)
        alive.append(weakref.ref(fill.__pulse_kernel_fn__))
        del fill
    gc.collect()
    assert [ref() for ref in alive] == [None] * 5
