# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The interval index of the idle proof and of the idle analysis, against
looking at every pair: the same first clash and the same message, the
same readouts laid over a gap, and work that grows with the pairs that can
meet, not with all of them."""

from __future__ import annotations

import copy
import random

import cudaq_pulse as pulse
import pytest
from cudaq_pulse import _idle_fills as iw
from cudaq_pulse import _idle_index, _idle_windows
from cudaq_pulse._idle_windows import Gap, _Event

from tests._handles import Q


def _patch(monkeypatch, name, value):
    """Set *name* where the proof reads it: this module's names, those of
    ``_idle_windows`` (whose checks the proof of fills runs) and of
    ``_idle_index``, and the scopes those checks are rebound in
    (``_idle_fills._rebound``)."""
    monkeypatch.setattr(iw, name, value, raising=False)
    monkeypatch.setattr(_idle_windows, name, value, raising=False)
    monkeypatch.setattr(_idle_index, name, value, raising=False)
    for scope in iw._SCOPES:
        monkeypatch.setitem(scope, name, value)


# Lines: qudit 0's drive line and readout line, qudit 1's drive line.
LINES = [("drive", 0), ("readout", 0), ("drive", 1)]
KINDS = ["plain", "touching", "rolled", "shared", "arms", "mixed"]


def _event(rng, kind, written, where):
    """One pulse (written into a window) or busy op (the qudit's readout,
    or its tone from qudit 1's line), plain or in loops."""
    length = rng.choice([0, 1, 20, 40, 100])
    if where == "touching":
        # On a grid, so that many pairs share an endpoint.
        start, length = 40 * rng.randrange(0, 30), 40 * rng.randrange(0, 3)
    else:
        start = rng.randrange(0, 1500)
    path, shifts = [], []
    looped = where in ("rolled", "shared") or (where == "mixed" and rng.random() < 0.5)
    if looped:
        for depth in range(rng.choice([1, 1, 2])):
            # A shared loop is one both lists draw from; its period may differ.
            loop = rng.choice([1, 2]) if where != "rolled" else rng.randrange(1, 40)
            # A loop has one trip count, whatever is in it.
            trips = (2, 3, 5, 50)[loop % 4]
            path.append((loop + 10 * depth, rng.choice([0, 1]), trips))
            shifts.append(rng.choice([0, -40, 40, 200, 201, 1000]))
    arms = ((rng.randrange(3), rng.randrange(2)),) if where in ("arms", "mixed") else ()
    if written:
        site, line, tone = -1 - rng.randrange(4), 0, 0
    elif rng.random() < 0.5:
        site, line, tone = rng.randrange(50), 1, 1
        return _Event(
            site, "readout", line, tone, start, start + length, tuple(shifts), tuple(path), arms
        )
    else:
        site, line, tone = rng.randrange(50), 2, 0
    return _Event(
        site, "drive", line, tone, start, start + length, tuple(shifts), tuple(path), arms
    )


def _every_pair(pulses, others):
    for other in others:
        for pulse_ in pulses:
            if iw._overlap(pulse_, other):
                return pulse_, other
    return None


@pytest.mark.parametrize("where", KINDS)
def test_the_index_finds_the_clash_that_every_pair_finds_first(where):
    rng = random.Random(KINDS.index(where))
    clashes = 0
    for _ in range(400):
        pulses = [_event(rng, "drive", True, where) for _ in range(rng.randrange(0, 9))]
        others = [_event(rng, "busy", False, where) for _ in range(rng.randrange(0, 9))]
        expected = _every_pair(pulses, others)
        found = _idle_index._first_clash(pulses, others)
        assert (found is None) == (expected is None)
        if expected is not None:
            clashes += 1
            assert found[0] is expected[0] and found[1] is expected[1]
        # A pulse the index leaves out can meet no execution of the op.
        spans = iw._Spans([_idle_index._reach(pulse_) for pulse_ in pulses])
        for other in others:
            near = set(spans.meeting(*_idle_index._reach(other)))
            for place, pulse_ in enumerate(pulses):
                assert place in near or not iw._overlap(pulse_, other)
    assert 20 < clashes < 400


@pytest.mark.parametrize("where", KINDS)
def test_the_proof_says_the_same_with_the_index_as_without(where, monkeypatch):
    rng = random.Random(100 + KINDS.index(where))
    said = set()
    for _ in range(300):
        final = [_event(rng, "drive", True, where) for _ in range(rng.randrange(1, 9))]
        final += [_event(rng, "busy", False, where) for _ in range(rng.randrange(1, 9))]
        rng.shuffle(final)
        answers = []
        for size in (10**9, 0):
            _patch(monkeypatch, "_INDEX_FROM", size)
            try:
                iw._clear_of_the_qudit(LINES, final, "kernel")
                answers.append(None)
            except pulse.InternalError as error:
                answers.append(str(error))
        assert answers[0] == answers[1]
        said.add(answers[0] if answers[0] is None else answers[0].split(" plays while ")[1][:24])
    # Both kinds of clash, and none.
    assert {None, "its own readout runs (fi", "its tone plays from anot"} <= said


def test_intervals_that_only_touch_do_not_clash_and_are_not_asked_about():
    # Half-open: a pulse that ends where the readout starts, and one that
    # starts where it ends.
    readout = _Event(7, "readout", 1, 1, 100, 300, (), (), ())
    before = _Event(-1, "drive", 0, 0, 60, 100, (), (), ())
    after = _Event(-1, "drive", 0, 0, 300, 340, (), (), ())
    inside = _Event(-1, "drive", 0, 0, 299, 300, (), (), ())
    spans = iw._Spans([_idle_index._reach(e) for e in (before, after, inside)])
    assert spans.meeting(*_idle_index._reach(readout)) == [2]
    assert _idle_index._first_clash([before, after], [readout]) is None
    assert _idle_index._first_clash([before, after, inside], [readout]) == (inside, readout)
    # In a loop: the pulse's rounds end where the readout's begin.
    rolled = _Event(-1, "drive", 0, 0, 0, 40, (50,), ((1, 0, 3),), ())
    late = _Event(7, "readout", 1, 1, 140, 200, (), (), ())
    assert _idle_index._reach(rolled) == (0, 140)
    assert _idle_index._first_clash([rolled], [late]) is None and not iw._overlap(rolled, late)
    early = _Event(7, "readout", 1, 1, 139, 200, (), (), ())
    assert _idle_index._first_clash([rolled], [early]) == (rolled, early)


def _gap(rng, where):
    start = rng.randrange(0, 1200)
    end = start + rng.choice([40, 200, 600])
    lo = None
    if where in ("shared", "mixed") and rng.random() < 0.7:
        # The gap is in a loop: every iteration of it is laid.
        lo = _Event(
            3,
            "drive",
            0,
            0,
            start - 40,
            start,
            (rng.choice([200, 201, 1000]),),
            ((rng.choice([1, 2]), rng.choice([0, 1]), 5),),
            (),
        )
    elif rng.random() < 0.5:
        lo = _Event(3, "drive", 0, 0, start - 40, start, (), (), ())
    return Gap(0, lo, None, start, end, [], False, False, False)


def _laid(gap):
    return (
        [(id(event), a, b, what) for event, a, b, what in gap.inner],
        list(gap.holes),
        set(gap.repeats),
        gap.uneven,
    )


@pytest.mark.parametrize("where", KINDS)
def test_the_readouts_the_index_gives_a_gap_lay_what_all_of_them_lay(where):
    rng = random.Random(200 + KINDS.index(where))
    laid = 0
    for _ in range(300):
        readouts = [_event(rng, "busy", False, where) for _ in range(rng.randrange(0, 10))]
        readouts = [
            _Event(e.site, "readout", 1, 1, e.start, e.end, e.shifts, e.path, e.arms)
            for e in readouts
        ]
        index = iw._ReadoutIndex(readouts)
        for _ in range(4):
            gap = _gap(rng, where)
            all_of_them, near = copy.copy(gap), copy.copy(gap)
            for each in (all_of_them, near):
                each.inner, each.holes, each.repeats = [], [], set()
            iw._lay(all_of_them, readouts)
            iw._lay(near, index.near(gap))
            assert _laid(near) == _laid(all_of_them)
            laid += bool(all_of_them.inner or all_of_them.holes)
    assert laid > 50


@pulse.kernel
def read_in_every_round(a, b, n: int):
    da = get_drive_line(a)
    ra = get_readout_line(a)
    db = get_drive_line(b)
    drive(da, square(40, 0.1))
    sync(da, ra, db)
    for _ in range(n):
        readout(ra, square(100, 0.05))
        wait(ra, 400)
        drive(db, square(500, 0.1))
    sync(da, ra, db)
    drive(da, square(40, 0.1))


@pulse.kernel
def two_pulses(qudit, window):
    """Two pulses; its first wait is given as a time, so the program is
    compiled the way that has the index (``_idle_fills``)."""
    line = get_drive_line(qudit)
    quarter = (window - 80) // 4
    wait(line, quarter / 2 * pulse.ns)
    drive(line, square(40, 0.2))
    wait(line, 2 * quarter)
    drive(line, square(40, 0.2))
    wait(line, window - 80 - 3 * quarter)


def _work(n, monkeypatch, size):
    """(windows filled, exact overlap checks, readouts laid over gaps) of
    one compilation with *n* windows, the index used from *size* pairs."""
    _patch(monkeypatch, "_INDEX_FROM", size)
    counts = {"checks": 0, "laid": 0}
    overlap, lay = iw._overlap, iw._lay

    def counted(a, b):
        counts["checks"] += 1
        return overlap(a, b)

    def laying(gap, readouts):
        counts["laid"] += len(readouts)
        return lay(gap, readouts)

    _patch(monkeypatch, "_overlap", counted)
    monkeypatch.setattr(iw, "_lay", laying)
    rule = pulse.IdleReplacement(two_pulses, threshold=100, qudits=[Q[0]])
    compiled = pulse.compile(read_in_every_round, schedule="asap", unroll_threshold=100000)
    plain = compiled.lower(Q[0], Q[1], n)
    program = compiled.replace_idle(rule).lower(Q[0], Q[1], n)
    _patch(monkeypatch, "_overlap", overlap)
    monkeypatch.setattr(iw, "_lay", lay)
    assert program.duration == plain.duration
    events = sorted((e.kind, e.qudit, e.start, e.end) for e in program.schedule)
    return sum(w.filled for w in program.idle_windows), counts["checks"], counts["laid"], events


def test_the_proofs_checks_grow_with_the_pairs_that_can_meet_not_with_all_pairs(monkeypatch):
    # One readout and one filled window per round, none of them meeting.
    every = {n: _work(n, monkeypatch, 10**9) for n in (8, 16, 32)}
    indexed = {n: _work(n, monkeypatch, 0) for n in (8, 16, 32)}
    # The readouts laid over gaps: three times the rounds, then the rounds.
    assert [every[n][2] for n in (8, 16, 32)] == [24, 48, 96]
    assert indexed[32][2] == 32
    for n in (8, 16, 32):
        assert every[n][0] == indexed[n][0] == n
        # Two pulses per window against every readout of the qudit.
        assert every[n][1] == 2 * n * n
        # No pulse can meet a readout: nothing is asked.
        assert indexed[n][1] == 0
        # Each of the qudit's gaps was given every readout; now those
        # that can run during it.
        assert indexed[n][2] < every[n][2] or n == 8
        # The same program.
        assert indexed[n][3] == every[n][3]


def test_a_small_program_looks_at_every_pair_as_before(monkeypatch):
    # Below the size the index is not built: the work is the old work.
    built = []
    spans = iw._Spans

    class Counted(spans):
        def __init__(self, intervals):
            built.append(len(intervals))
            super().__init__(intervals)

    _patch(monkeypatch, "_Spans", Counted)
    rule = pulse.IdleReplacement(two_pulses, threshold=100, qudits=[Q[0]])
    compiled = pulse.compile(read_in_every_round, schedule="asap", unroll_threshold=100000)
    compiled.replace_idle(rule).lower(Q[0], Q[1], 4)
    assert not built
    compiled.replace_idle(rule).lower(Q[0], Q[1], 16)
    assert built


# -- The work of the index, counted, against looking at every pair -----------------


def _plain(site, start, end):
    """A pulse written into a window (site < 0) or a readout of the qudit."""
    if site < 0:
        return _Event(site, "drive", 0, 0, start, end, (), (), ())
    return _Event(site, "readout", 1, 1, start, end, (), (), ())


def _rolled(site, start, end, loop, trips, period):
    kind, line = ("drive", 0) if site < 0 else ("readout", 1)
    return _Event(site, kind, line, line, start, end, (period,), ((loop, 0, trips),), ())


def _cases():
    """(name, pulses, busy ops): 256 of each.

    sparse: each pulse is alone in its own stretch, no readout near it.
    dense: every pulse runs during every readout.
    rolled: each pulse in a loop of its own, 50 rounds, whose rounds only
    the readout numbered like it runs during.
    leading: one long pulse first, then short ones; each readout runs
    during the long one only."""
    n = 256
    yield (
        "sparse",
        [_plain(-1, 1000 * i, 1000 * i + 40) for i in range(n)],
        [_plain(i, 1000 * i + 500, 1000 * i + 700) for i in range(n)],
    )
    yield (
        "dense",
        [_plain(-1, i, 100_000 + i) for i in range(n)],
        [_plain(i, 1000 + i, 2000 + i) for i in range(n)],
    )
    yield (
        "rolled",
        [_rolled(-1, 100_000 * i, 100_000 * i + 40, 1 + i, 50, 1000) for i in range(n)],
        [_plain(i, 100_000 * i + 3020, 100_000 * i + 3030) for i in range(n)],
    )
    yield (
        "leading",
        [_plain(-1, 0, 4 * n), *(_plain(-1, i, i + 1) for i in range(1, n + 1))],
        [_plain(i, 2 * n + i, 2 * n + i + 1) for i in range(n)],
    )


def _all_clashes(pulses, others):
    return [
        (place, at)
        for at, other in enumerate(others)
        for place, pulse_ in enumerate(pulses)
        if iw._overlap(pulse_, other)
    ]


# name: (pairs that clash, ends of intervals the index reads, exact tests it asks).
_WORK = {
    "sparse": (0, 0, 0),
    "dense": (256 * 256, 256 * 256, 256 * 256),
    "rolled": (256, 256, 256),
    # Every query scans every interval that starts before it, for one
    # candidate each: the reads are the product, the exact tests are not.
    "leading": (256, 256 * 257, 256),
}


@pytest.mark.parametrize("case", list(_cases()), ids=lambda case: case[0])
def test_the_index_gives_every_clash_and_its_work_is_counted(case):
    name, pulses, others = case
    with iw.Counting() as brute:
        expected = _all_clashes(pulses, others)
    assert (brute.queries, brute.ends, brute.exact) == (0, 0, len(pulses) * len(others))
    spans = iw._Spans([_idle_index._reach(pulse_) for pulse_ in pulses])
    with iw.Counting() as work:
        found = [
            (place, at)
            for at, other in enumerate(others)
            for place in spans.meeting(*_idle_index._reach(other))
            if iw._overlap(pulses[place], other)
        ]
    # The same pairs, in the order looking at every pair finds them.
    assert found == expected
    clashes, ends, exact = _WORK[name]
    assert len(expected) == clashes
    assert work.queries == len(others)
    assert (work.ends, work.candidates, work.exact) == (ends, exact, exact)
    assert work.exact <= brute.exact


@pytest.mark.parametrize("case", list(_cases()), ids=lambda case: case[0])
def test_the_proof_asks_what_the_index_gives_and_says_what_every_pair_says(case, monkeypatch):
    name, pulses, others = case
    answers = []
    asked = []
    for size in (10**9, 0):
        _patch(monkeypatch, "_INDEX_FROM", size)
        with iw.Counting() as work:
            try:
                iw._clear_of_the_qudit(LINES, [*pulses, *others], "kernel")
                answers.append(None)
            except pulse.InternalError as error:
                answers.append(str(error))
        asked.append((work.queries, work.exact))
    assert answers[0] == answers[1]
    assert (answers[0] is None) == (name == "sparse")
    every, indexed = asked
    assert every[0] == 0 and indexed[1] <= every[1]
    if name == "sparse":
        # No clash: every pair was asked about, or none.
        assert every == (0, 256 * 256) and indexed == (256, 0)
    else:
        # The first pair in order clashes, with the index and without.
        assert every == (0, 1) and indexed == (1, 1)


def test_counting_counts_only_while_entered_and_puts_everything_back():
    meeting, overlap, starts = iw._Spans.meeting, iw._overlap, _idle_windows._starts
    a, b = _plain(-1, 0, 40), _plain(3, 20, 60)
    with iw.Counting() as work:
        assert iw._overlap(a, b)
        with pytest.raises(ZeroDivisionError):
            with iw.Counting() as inner:
                iw._overlap(a, b)
                raise ZeroDivisionError
        assert iw._overlap(a, b)
    assert (work.exact, inner.exact) == (3, 1)
    assert (iw._Spans.meeting, iw._overlap, _idle_windows._starts) == (meeting, overlap, starts)
    assert iw._overlap(a, b) and work.exact == 3
    # One is not entered twice: the second would put back the first's own.
    with work, pytest.raises(pulse.InternalError, match="entered already"), work:
        pass
    assert (iw._Spans.meeting, iw._overlap, _idle_windows._starts) == (meeting, overlap, starts)
    with work:
        assert iw._overlap(a, b)
    assert work.exact == 4
    # Nor left before one entered after it.
    one, two = iw.Counting(), iw.Counting()
    one.__enter__()
    two.__enter__()
    with pytest.raises(pulse.InternalError, match="still entered"):
        one.__exit__(None, None, None)
    two.__exit__(None, None, None)
    one.__exit__(None, None, None)
    assert (iw._Spans.meeting, iw._overlap, _idle_windows._starts) == (meeting, overlap, starts)


def test_laying_readouts_over_a_gap_counts_one_test_per_readout():
    # A readout in two nested loops: the test asks itself about each loop.
    readout = _Event(7, "readout", 1, 1, 100, 300, (1000, 5000), ((1, 0, 4), (2, 0, 3)), ())
    gap = Gap(0, None, None, 0, 40_000, [], False, False, False)
    with iw.Counting() as work:
        iw._lay(gap, [readout, _plain(8, 50, 60)])
    assert work.exact == 2


def test_a_fill_that_only_drives_and_waits_is_compiled_by_the_one_path(monkeypatch):
    # Its program is not compiled by _idle_fills; its proof is the one
    # every fill gets (_idle_windows.prove), the index included.
    @pulse.kernel
    def plain_pulses(qudit, window):
        line = get_drive_line(qudit)
        quarter = (window - 80) // 4
        wait(line, quarter)
        drive(line, square(40, 0.2))
        wait(line, 2 * quarter)
        drive(line, square(40, 0.2))
        wait(line, window - 80 - 3 * quarter)

    def unused(*args):
        raise AssertionError("a fill that only drives is not compiled by _idle_fills")

    monkeypatch.setattr(iw, "_specialize_fills", unused)
    rule = pulse.IdleReplacement(plain_pulses, threshold=100, qudits=[Q[0]])
    compiled = pulse.compile(read_in_every_round, schedule="asap", unroll_threshold=100000)
    program = compiled.replace_idle(rule).lower(Q[0], Q[1], 32)
    assert sum(w.filled for w in program.idle_windows) == 32
