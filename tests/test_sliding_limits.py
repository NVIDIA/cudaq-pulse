# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""What follows a wait whose length is computed at run time starts later in
a run than the schedule places it, and lines the wait does not hold back
keep their times. The limits on what plays at once (``max_concurrent_drives``,
``max_concurrent_readouts``, a shared line's ``max_concurrent_tones``) count
pulses as they can slide, so two the schedule places apart are refused when
some run plays them together."""

from __future__ import annotations

import itertools
import random

import cudaq_pulse as pulse
import pytest
from cudaq_pulse import Controller, ControlSystem, _slides
from cudaq_pulse._errors import UnsupportedError
from cudaq_pulse.controller import ControllerLimitError, ReadoutLine
from cudaq_pulse.quantum_systems import PhysicalQudit

from tests._handles import Q

_SCHEDULES = ("asap", "alap", "rcp", "alap_rcp")


@pytest.fixture(autouse=True)
def _the_check_alone(monkeypatch):
    """These tests are of the check: asap and alap keep the schedule they
    place, which compile would otherwise place again as rcp and alap_rcp do
    past a declared limit (test_slides_placed_as_rcp_does below)."""
    from cudaq_pulse import compiler

    monkeypatch.setattr(compiler, "_PLACED_BY_LIMITS", {})


@pulse.classical(max_latency_ns=50)
def next_tau(x: float) -> float:
    return 2.0 * x


@pulse.classical(max_latency_ns=50, latency_mode="blocking")
def slow(x: float) -> float:
    return 0.1


def _system(limit=None, shared=False):
    qudits = {i: PhysicalQudit(i, 5.0e9 + 1.0e7 * i, 50.0, 30.0) for i in range(2)}
    readouts = [ReadoutLine([0, 1], max_concurrent_tones=1)] if shared else [0, 1]
    control = ControlSystem(
        controllers=[Controller(drive_lines=[0, 1], readout_lines=readouts)],
        **({"max_concurrent_drives": limit} if limit else {}),
    )
    return pulse.quantum_system(name="sliding", qudits=qudits, control_system=control)


def _kernel(body):
    source = (
        "def k(a, b, tau0: float):\n"
        "    da = get_drive_line(a)\n"
        "    db = get_drive_line(b)\n"
        "    ra = get_readout_line(a)\n"
        "    rb = get_readout_line(b)\n" + "".join(f"    {line}\n" for line in body)
    )
    scope = {"next_tau": next_tau, "slow": slow}
    exec(source, scope)  # noqa: S102
    return pulse.kernel(scope["k"])


def _compiled(body, schedule="asap", **system):
    qs = _system(**system)
    lowered = pulse.compile(_kernel(body), quantum_system=qs, schedule=schedule)
    return lowered.lower(qs.qudits[0], qs.qudits[1], 10.0)


_WAIT = "wait(da, next_tau.submit(tau0).result(), bounds=(16, 4000))"
# A drive after a wait of 16 to 4,000 cycles on one line, and one at cycle
# 600 on a line the wait does not hold back.
_TWO_DRIVES = [_WAIT, "drive(da, square(40, 0.1))", "wait(db, 600)", "drive(db, square(40, 0.1))"]


@pytest.mark.parametrize("schedule", ["asap", "alap"])
def test_a_drive_that_can_slide_onto_another_is_refused(schedule):
    with pytest.raises(ControllerLimitError) as refused:
        _compiled(_TWO_DRIVES, schedule, limit=1)
    message = str(refused.value)
    assert "2 drives can play at once from cycle 600" in message
    assert "the wait on d0 that ends at cycle 117 (up to 3984 cycles later)" in message
    assert "counted as independent" in message
    assert "at most 1 (max_concurrent_drives)" in message
    assert "sync the lines after the wait" in message


@pytest.mark.parametrize("schedule", ["rcp", "alap_rcp"])
def test_the_schedules_that_keep_to_the_limit_hold_both_lines_at_the_wait(schedule):
    lowered = _compiled(_TWO_DRIVES, schedule, limit=1)
    assert list(pulse.controller.check(lowered)) == []


@pytest.mark.parametrize("schedule", _SCHEDULES)
def test_two_drives_that_can_meet_fit_a_limit_of_two(schedule):
    assert list(pulse.controller.check(_compiled(_TWO_DRIVES, schedule, limit=2))) == []


# The cases beside the cover each catch a fault it misses.
@pytest.mark.each_value(keep=["bounds apart-alap"])
@pytest.mark.parametrize("schedule", _SCHEDULES)
@pytest.mark.parametrize(
    "body",
    [
        # The lines wait together, and play one after the other.
        [_WAIT, "sync(da, db)", "drive(da, square(40, 0.1))", "sync(da, db)", _TWO_DRIVES[3]],
        # The other line's drive is over before the wait can end.
        ["drive(db, square(40, 0.1))", _WAIT, "drive(da, square(40, 0.1))"],
        # One line.
        [_WAIT, "drive(da, square(40, 0.1))", _WAIT, "drive(da, square(40, 0.1))"],
        # A wait whose bounds keep the drives apart.
        [
            "wait(da, next_tau.submit(tau0).result(), bounds=(16, 300))",
            "drive(da, square(40, 0.1))",
            "wait(db, 600)",
            "drive(db, square(40, 0.1))",
        ],
    ],
    ids=["synced", "before the wait", "one line", "bounds apart"],
)
def test_pulses_that_cannot_meet_are_not_refused(body, schedule):
    assert list(pulse.controller.check(_compiled(body, schedule, limit=1))) == []


def test_a_wait_without_an_upper_bound_lets_what_follows_meet_anything_later():
    body = ["wait(da, next_tau.submit(tau0).result())", *_TWO_DRIVES[1:]]
    with pytest.raises(ControllerLimitError, match="any number of cycles later"):
        _compiled(body, limit=1)
    assert list(pulse.controller.check(_compiled(body, "rcp", limit=1))) == []


def test_waits_on_two_lines_slide_each_on_its_own():
    body = [
        _WAIT,
        "drive(da, square(40, 0.1))",
        "wait(da, next_tau.submit(tau0).result(), bounds=(16, 300))",
        "drive(da, square(40, 0.1))",
        "wait(db, next_tau.submit(tau0).result(), bounds=(16, 500))",
        "drive(db, square(40, 0.1))",
    ]
    with pytest.raises(ControllerLimitError) as refused:
        _compiled(body, limit=1)
    message = str(refused.value)
    assert "2 drives can play at once" in message
    assert message.count("the wait on d") == 3
    assert list(pulse.controller.check(_compiled(body, limit=2))) == []


@pytest.mark.parametrize("schedule", _SCHEDULES)
def test_tones_of_a_shared_line_that_can_meet_are_refused(schedule):
    body = [
        "wait(ra, next_tau.submit(tau0).result(), bounds=(16, 4000))",
        "readout(ra, square(200, 0.05))",
        "wait(rb, 600)",
        "readout(rb, square(200, 0.05))",
    ]
    with pytest.raises(ControllerLimitError) as refused:
        _compiled(body, schedule, shared=True)
    message = str(refused.value)
    assert "can play 2 tones at once from cycle 600" in message
    assert "the wait on r0 that ends at cycle 117 (up to 3984 cycles later)" in message
    assert "at most 1 (max_concurrent_tones)" in message
    synced = [body[0], "sync(ra, rb)", body[1], "sync(ra, rb)", body[3]]
    assert list(pulse.controller.check(_compiled(synced, schedule, shared=True))) == []


def test_a_blocking_wait_lets_what_follows_play_at_any_later_time():
    body = [
        "x = slow.submit(tau0).result()",
        "drive(da, square(40, x))",
        "wait(db, 600)",
        "drive(db, square(40, 0.1))",
    ]
    with pytest.raises(ControllerLimitError) as refused:
        _compiled(body, limit=1)
    message = str(refused.value)
    assert "2 drives can play at once from cycle 600" in message
    assert "the blocking wait on link" in message
    assert "any number of cycles later" in message
    assert list(pulse.controller.check(_compiled(body, limit=2))) == []


def test_the_arms_of_a_branch_after_a_wait_count_as_one():
    body = [
        "m = readout(ra, square(100, 0.05))",
        _WAIT,
        "if m:",
        "    drive(da, square(40, 0.1))",
        "else:",
        "    drive(da, square(60, 0.1))",
        "wait(db, 600)",
        "drive(db, square(40, 0.1))",
    ]
    with pytest.raises(ControllerLimitError, match="2 drives can play at once"):
        _compiled(body, limit=1)
    # Either arm and the other line's drive: two, not three.
    assert list(pulse.controller.check(_compiled(body, limit=2))) == []


def _rounds(trips, tail):
    return [
        f"for _ in range({trips}):",
        "    drive(da, square(40, 0.1))",
        f"    {_WAIT}",
        *tail,
    ]


@pytest.mark.parametrize("trips", [50, 2000])
def test_a_loop_with_a_wait_each_trip_slides_as_far_as_its_trips(trips):
    # Walked trip by trip (50), and kept rolled by the check's walk (2,000).
    other = ["wait(db, 9000)", "drive(db, square(40, 0.1))"]
    with pytest.raises(ControllerLimitError) as refused:
        _compiled(_rounds(trips, other), limit=1)
    message = str(refused.value)
    assert "2 drives can play at once from cycle 9000" in message
    assert f"{trips - 4} more such waits" in message
    assert list(pulse.controller.check(_compiled(_rounds(trips, other), limit=2))) == []
    # Alone on its line, or with the other line held at every wait.
    assert list(pulse.controller.check(_compiled(_rounds(trips, []), limit=1))) == []
    tied = [
        f"for _ in range({trips}):",
        "    drive(da, square(40, 0.1))",
        f"    {_WAIT}",
        "    sync(da, db)",
        "    drive(db, square(40, 0.1))",
        "    sync(da, db)",
    ]
    assert list(pulse.controller.check(_compiled(tied, limit=1))) == []


@pytest.mark.parametrize("trips", [100_000, 3_000_000])
def test_a_long_loop_is_counted_from_the_trips_the_walk_lists(trips):
    other = ["wait(db, 9000)", "drive(db, square(40, 0.1))"]
    with pytest.raises(ControllerLimitError) as refused:
        _compiled(_rounds(trips, other), limit=1)
    message = str(refused.value)
    assert "2 drives can play at once from cycle 9000" in message
    assert f"{trips - 4} more such waits" in message
    assert list(pulse.controller.check(_compiled(_rounds(trips, other), limit=2))) == []
    # Without a limit nothing is counted, and a loop alone on its line, or
    # one whose lines wait together, is counted as scheduled.
    _compiled(_rounds(trips, other))
    assert list(pulse.controller.check(_compiled(_rounds(trips, []), limit=1))) == []
    tied = [
        f"for _ in range({trips}):",
        "    drive(da, square(40, 0.1))",
        f"    {_WAIT}",
        "    sync(da, db)",
        "    drive(db, square(40, 0.1))",
        "    sync(da, db)",
    ]
    assert list(pulse.controller.check(_compiled(tied, limit=1))) == []


@pytest.mark.parametrize("trips", [50, 2000, 3_000_000])
def test_tones_of_a_shared_line_in_a_long_loop_are_counted_too(trips):
    body = [
        f"for _ in range({trips}):",
        "    readout(ra, square(200, 0.05))",
        "    wait(ra, next_tau.submit(tau0).result(), bounds=(16, 4000))",
        "wait(rb, 9000)",
        "readout(rb, square(200, 0.05))",
    ]
    with pytest.raises(ControllerLimitError) as refused:
        _compiled(body, shared=True)
    message = str(refused.value)
    assert "can play 2 tones at once from cycle 9000" in message
    assert f"{trips - 4} more such waits" in message
    alone = body[:3]
    assert list(pulse.controller.check(_compiled(alone, shared=True))) == []


def test_a_loop_whose_pulses_are_not_in_the_order_of_their_segments_is_not_counted_so():
    # Trip 2's pulse after its wait (segment 3) starts before the pulse
    # before the wait (segment 2) ends, as a line's delay can place it.
    early = [(20, 26, {"segment": 2}), (24, 28, {"segment": 3})]
    after = {0: None, 1: 0, 2: 1, 3: 2}
    ranges = {0: 0, 1: 5, 2: 5, 3: 5}
    loop = _slides.Loop(4, 1, 7, 10, early)
    with pytest.raises(_slides.OrderError, match="before one of an earlier segment"):
        _slides.rolled({2: early[:1], 3: early[1:]}, after, ranges, [loop])
    # In order, a trip's last pulse and the next trip's first are counted together.
    late = [(18, 22, {"segment": 2}), (26, 30, {"segment": 3})]
    made = _slides.rolled(
        {2: late[:1], 3: late[1:]}, after, ranges, [_slides.Loop(4, 1, 7, 10, late)]
    )
    assert max(count for _, count in made[3][max(made[3])]) == 2
    # A pulse after the wait that plays into the first pulse two trips on,
    # which is of a later segment.
    far = [(20, 21, {"segment": 2}), (35, 44, {"segment": 3})]
    with pytest.raises(_slides.OrderError, match="before one of an earlier segment"):
        _slides.rolled({2: far[:1], 3: far[1:]}, after, ranges, [_slides.Loop(4, 1, 7, 10, far)])


def _mixed(trips):
    # The other line's drive is in the loop but no wait holds it back: its
    # copies do not move with the trips' segments.
    return [
        f"for _ in range({trips}):",
        "    drive(da, square(40, 0.1))",
        f"    {_WAIT}",
        "    drive(db, square(40, 0.1))",
        "    wait(db, 200)",
    ]


def test_a_loop_whose_pulses_do_not_all_move_with_its_waits_is_counted_trip_by_trip():
    with pytest.raises(ControllerLimitError, match="2 drives can play at once"):
        _compiled(_mixed(2000), limit=1)
    with pytest.raises(UnsupportedError, match="would count 2999998 copies of rolled loops"):
        _compiled(_mixed(3_000_000), limit=1)


@pulse.classical(max_latency_ns=100)
def wait_length(bits: pulse.Bits) -> float:
    return 0.1 * bits[0]


@pulse.kernel
def _two_lines_wait_together(q, r, t):
    a = get_drive_line(q)
    b = get_drive_line(r)
    c = get_drive_line(t)
    drive(a, square(1, 0.1))
    m = readout(get_readout_line(q), square(21, 0.05))
    y = wait_length.submit([m]).result()
    for _ in range(100):
        drive(b, square(137, 0.1))
        drive(c, square(197, 0.1))
        wait(b, (y * 400.0 + 20.0) * pulse.ns, bounds=(8 * pulse.ns, 400 * pulse.ns))
        drive(b, square(151, 0.1))


@pulse.kernel
def _a_line_plays_five_in_a_row(q, r, t):
    a = get_drive_line(q)
    b = get_drive_line(r)
    c = get_drive_line(t)
    m = readout(get_readout_line(r), square(28, 0.05))
    y = wait_length.submit([m]).result()
    drive(b, square(2, 0.1))
    for _ in range(100):
        drive(a, square(46, 0.1))
        wait(a, (y * 400.0 + 20.0) * pulse.ns, bounds=(8 * pulse.ns, 400 * pulse.ns))
        for _ in range(5):
            drive(c, square(29, 0.1))
    drive(a, square(8, 0.1))


@pytest.mark.parametrize("schedule", ["rcp", "alap_rcp"])
@pytest.mark.parametrize(
    "kernel",
    [_two_lines_wait_together, _a_line_plays_five_in_a_row],
    ids=["two lines", "five in a row"],
)
def test_a_long_loop_on_two_lanes_is_counted_as_the_loop_written_out(kernel, schedule):
    # Two lines play in the loop, held together at each trip's wait, and a
    # third outside it: at most two drives at once in any run. The trips the
    # check does not walk end with a drive on one line, which a drive of the
    # loop's last trip on the other plays into; where one line plays five
    # drives in a row, one of them at a time.
    lanes = ControlSystem(controllers=[Controller()], max_concurrent_drives=2)
    rolled, written_out = (
        pulse.compile(
            kernel,
            schedule=schedule,
            unroll_threshold=threshold,
            passes=(),
            control_system=lanes,
        ).lower(Q[0], Q[1], Q[2])
        for threshold in (0, 10**6)
    )
    assert sorted(_events(rolled)) == sorted(_events(written_out))
    assert list(pulse.controller.check(rolled)) == []


@pulse.kernel
def _synced_after_each_wait(q, r, t):
    a = get_drive_line(q)
    b = get_drive_line(r)
    c = get_drive_line(t)
    drive(c, square(29, 0.1))
    drive(a, square(1, 0.1))
    m = readout(get_readout_line(r), square(21, 0.05))
    y = wait_length.submit([m]).result()
    for _ in range(100):
        drive(b, square(2, 0.1))
        drive(c, square(151, 0.1))
        wait(b, (y * 400.0 + 20.0) * pulse.ns, bounds=(8 * pulse.ns, 100 * pulse.ns))
        sync(c, b)
        drive(b, square(29, 0.1))
        drive(c, square(13, 0.1))
    drive(b, square(137, 0.1))
    drive(b, square(151, 0.1))


def test_a_long_loop_within_two_lanes_keeps_its_alap_schedule(monkeypatch):
    # alap places a program again as alap_rcp does when the check refuses
    # it. Two lines play in this loop, so the check passes it as it passes
    # the loop written out, and the alap schedule stays.
    schedule = "alap"
    from cudaq_pulse import compiler

    monkeypatch.setattr(compiler, "_PLACED_BY_LIMITS", _PLACED)
    lanes = ControlSystem(controllers=[Controller()], max_concurrent_drives=2)
    rolled, written_out = (
        pulse.compile(
            _synced_after_each_wait,
            schedule=schedule,
            unroll_threshold=threshold,
            passes=(),
            control_system=lanes,
        ).lower(Q[0], Q[1], Q[2])
        for threshold in (0, 10**6)
    )
    assert rolled.options.schedule == written_out.options.schedule == schedule
    assert sorted(_events(rolled)) == sorted(_events(written_out))


# ── The count ────────────────────────────────────────────────────────────────


def _value(steps, at):
    count = 0
    for cycle, value in steps:
        if cycle <= at:
            count = value
    return count


def _every_slide(pulses, after, ranges, span):
    """The most that play at once at each cycle over every slide."""
    best = [0] * span
    for slide in itertools.product(*(range(most + 1) for most in ranges)):
        shift = [0] * len(after)
        for k in range(1, len(after)):
            shift[k] = shift[after[k]] + slide[k]
        count = [0] * span
        for segment, played in pulses.items():
            for start, end, _ in played:
                for at in range(start + shift[segment], min(span, end + shift[segment])):
                    count[at] += 1
        best = [max(a, b) for a, b in zip(best, count, strict=True)]
    return best


@pytest.mark.parametrize("chains", [False, True])
def test_the_count_is_the_most_over_every_slide(chains):
    rng = random.Random(5)
    exact = 0
    for _ in range(400):
        n = rng.randint(2, 6)
        after = [None] + [
            k - 1 if chains and rng.random() < 0.8 else rng.randrange(k) for k in range(1, n)
        ]
        ranges = [0] + [rng.choice([0, 0, 1, 2, 3]) for _ in range(1, n)]
        pulses = {}
        for _ in range(rng.randint(1, 7)):
            start = rng.randint(0, 12)
            pulses.setdefault(rng.randrange(n), []).append((start, start + rng.randint(1, 4), {}))
        for played in pulses.values():
            played.sort(key=lambda pulse: pulse[:2])
        best = _every_slide(pulses, after, ranges, 50)
        tree = _slides.most_at_once(pulses, after, ranges, blocks=False)
        assert [_value(tree, at) for at in range(50)] == best
        # A run of segments counted as one block never counts fewer.
        blocks = [_value(_slides.most_at_once(pulses, after, ranges), at) for at in range(50)]
        assert all(a >= b for a, b in zip(blocks, best, strict=True))
        exact += blocks == best
    assert exact > 200


def test_a_slide_by_any_number_holds_the_most_reached_from_then_on():
    assert _slides.slid([(3, 1), (5, 2), (6, 0)], None) == [(3, 1), (5, 2)]
    assert _slides.slid([(3, 1), (5, 0)], 2) == [(3, 1), (7, 0)]
    assert _slides.added([[(0, 1), (3, 0)], [(1, 2), (2, 0)]]) == [(0, 1), (1, 3), (2, 1), (3, 0)]
    assert _slides.first_over([(0, 1), (5, 2), (9, 3), (10, 0)], 1) == (5, 2, 3)
    assert _slides.first_over([(0, 1), (5, 0)], 1) is None


def test_a_slide_by_any_number_never_counts_fewer_than_a_long_one():
    rng = random.Random(9)
    for _ in range(300):
        n = rng.randint(2, 5)
        after = [None] + [k - 1 if rng.random() < 0.6 else rng.randrange(k) for k in range(1, n)]
        ranges = [0] + [rng.choice([0, 2, None]) for _ in range(1, n)]
        pulses = {}
        for _ in range(rng.randint(1, 6)):
            start = rng.randint(0, 10)
            pulses.setdefault(rng.randrange(n), []).append((start, start + rng.randint(1, 4), {}))
        for played in pulses.values():
            played.sort(key=lambda pulse: pulse[:2])
        # Slides of up to 12 cycles reach every cycle before 12 that any can.
        capped = [12 if most is None else most for most in ranges]
        best = _every_slide(pulses, after, capped, 12)
        for blocks in (False, True):
            steps = _slides.most_at_once(pulses, after, ranges, blocks=blocks)
            assert all(_value(steps, at) >= best[at] for at in range(12))
        exact = _slides.most_at_once(pulses, after, ranges, blocks=False)
        assert [_value(exact, at) for at in range(12)] == best


def _looped(rng, most=9):
    """A program with a loop of waits, as segments and pulses: the loop's
    timeline (one or two waits a trip, each trip's pulses a period after
    the last's), and at random a wait before it, pulses on a line nothing
    holds back, a second timeline, and a wait and pulses after it. Returns
    (pulses, after, ranges), the segments the loop's waits open, the trips'
    pulse segments, (start, trips, period), and whether the loop's
    timeline is the only one with pulses and has none after a wait."""
    step, trips, period = rng.choice([1, 1, 2]), rng.randint(4, most), rng.randint(12, 20)
    slide = [rng.choice([0, 1, 2, 5, None]) for _ in range(step)]
    after, ranges, pulses = [None], [0], {}

    def segment(before, most):
        after.append(before)
        ranges.append(most)
        return len(after) - 1

    def pulse(at, start, length, trip=None):
        pulses.setdefault(at, []).append((start, start + length, {"segment": at, "trip": trip}))

    current, start, alone = 0, 0, True
    if rng.random() < 0.5:
        current, start = segment(0, rng.choice([0, 2, 4])), 6
    if rng.random() < 0.4:
        alone = False
        pulse(segment(0, rng.choice([1, 3, None])), rng.randint(0, 40), rng.randint(1, 6))
    width = period // step
    shape = [
        (p * width + rng.randint(0, 2), rng.randint(1, max(1, width - 4))) for p in range(step)
    ]
    # At random, a pulse after each wait too: it is in the segment the wait
    # opens, with the next pulse before a wait, and may play into it.
    tails = [rng.randint(1, 4) if rng.random() < 0.5 else 0 for _ in range(step)]
    opened, rows = [], []
    for trip in range(trips):
        row = []
        for (offset, length), tail in zip(shape, tails, strict=True):
            at = start + trip * period + offset
            pulse(current, at, length, trip)
            row.append(current)
            current = segment(current, slide[len(row) - 1])
            opened.append(current)
            if tail:
                pulse(current, at + length + 1, tail, trip)
        rows.append(row)
    end = start + trips * period
    if rng.random() < 0.6:
        pulse(current, end, 2)
        pulse(segment(current, rng.choice([0, 3])), end + 2, 4)
    if rng.random() < 0.7:
        alone = False
        for _ in range(rng.randint(1, 3)):
            pulse(0, rng.randint(0, end + 10), rng.randint(1, 5))
    for played in pulses.values():
        played.sort(key=lambda item: item[:2])
    # Alone, and with no pulse after a wait: then the loop's most at once
    # is counted exactly.
    return (pulses, after, ranges), opened, rows, (start, trips, period), alone and not any(tails)


@pytest.mark.parametrize("seed", [3, 4, 5, 6])
def test_a_loop_counted_from_three_trips_never_counts_fewer_than_trip_by_trip(seed):
    rng = random.Random(seed)
    exact_too = declined = 0
    for _ in range(300):
        (pulses, after, ranges), opened, rows, (start, trips, period), alone = _looped(rng)
        step = len(rows[0])
        every = _slides.most_at_once(pulses, after, ranges, blocks=False)

        # Three trips are walked: the segments the later trips open are not
        # listed, nor are the later trips' pulses.
        skipped = set(opened[3 * step :])
        walked = {
            at: [item for item in played if (item[2]["trip"] or 0) < 3]
            for at, played in pulses.items()
        }
        walked = {at: played for at, played in walked.items() if played}
        listed = {at: after[at] for at in range(len(after)) if at not in skipped}
        last = [item for played in pulses.values() for item in played if item[2]["trip"] == 2]
        loop = _slides.Loop(opened[3 * step], step, trips - 3, period, last)
        try:
            made = _slides.rolled(walked, listed, {at: ranges[at] for at in listed}, [loop])
        except _slides.OrderError:
            # Its pulses are not in the order of their segments: such a loop
            # is counted trip by trip.
            declined += 1
            continue
        rolled = _slides.most_at_once(made[0], made[1], made[2], counted=made[3])
        span = start + trips * period + 40
        ours = [_value(rolled, at) for at in range(span)]
        theirs = [_value(every, at) for at in range(span)]
        assert all(a >= b for a, b in zip(ours, theirs, strict=True))
        # One timeline of one pulse a wait: its most at once is as trip by trip.
        if alone:
            assert max(ours) == max(theirs)
        exact_too += ours == theirs
    assert exact_too > 20
    assert declined < 60


def test_a_block_of_trips_ends_with_the_pulses_its_last_trip_plays_last():
    # A trip plays a pulse, waits, and plays a second pulse into the next
    # trip's first: two at once. What follows the loop plays into the last
    # trip's second pulse, with no first pulse of a next trip: two, not three.
    period, trips = 20, 8
    after, ranges, pulses, opened = [None], [0], {0: []}, []
    current = 0
    for trip in range(trips):
        at = trip * period
        pulses[current].append((at, at + 14, {"segment": current, "trip": trip}))
        after.append(current)
        ranges.append(3)
        current = len(after) - 1
        opened.append(current)
        pulses[current] = [(at + 15, at + 23, {"segment": current, "trip": trip})]
    end = trips * period
    pulses[current].append((end + 1, end + 6, {"segment": current, "trip": None}))
    every = _slides.most_at_once(pulses, after, ranges, blocks=False)
    assert max(count for _, count in every) == 2

    walked = {
        at: [item for item in played if (item[2]["trip"] or 0) < 3] for at, played in pulses.items()
    }
    walked = {at: played for at, played in walked.items() if played}
    listed = {at: after[at] for at in range(len(after)) if at not in set(opened[3:])}
    last = [item for played in pulses.values() for item in played if item[2]["trip"] == 2]
    loop = _slides.Loop(opened[3], 1, trips - 3, period, last)
    made = _slides.rolled(walked, listed, {at: ranges[at] for at in listed}, [loop], ends=True)
    rolled = _slides.most_at_once(made[0], made[1], made[2], counted=made[3])
    span = end + 60
    ours = [_value(rolled, at) for at in range(span)]
    assert all(a >= b for a, b in zip(ours, (_value(every, at) for at in range(span)), strict=True))
    assert max(ours) == 2


def _counts(steps, span):
    """*steps* as its count at each cycle before *span*."""
    out, count, k = [], 0, 0
    for at in range(span):
        while k < len(steps) and steps[k][0] <= at:
            count = steps[k][1]
            k += 1
        out.append(count)
    return out


@pytest.mark.parametrize("seed", [1, 2, 3, 4])
def test_a_long_loop_counted_with_its_ends_never_counts_fewer_than_trip_by_trip(seed):
    # Up to 40 trips, 37 of them not walked: the block has a part between
    # its first and its last trips, which loops of nine trips do not.
    rng = random.Random(seed)
    exact_too = longer = 0
    for _ in range(150):
        (pulses, after, ranges), opened, rows, (start, trips, period), _ = _looped(rng, most=40)
        step = len(rows[0])
        every = _slides.most_at_once(pulses, after, ranges, blocks=False)
        skipped = set(opened[3 * step :])
        walked = {
            at: [item for item in played if (item[2]["trip"] or 0) < 3]
            for at, played in pulses.items()
        }
        walked = {at: played for at, played in walked.items() if played}
        listed = {at: after[at] for at in range(len(after)) if at not in skipped}
        last = [item for played in pulses.values() for item in played if item[2]["trip"] == 2]
        loop = _slides.Loop(opened[3 * step], step, trips - 3, period, last)
        counts = []
        try:
            for ends in (False, True):
                made = _slides.rolled(
                    walked, listed, {at: ranges[at] for at in listed}, [loop], ends=ends
                )
                counts.append(_slides.most_at_once(made[0], made[1], made[2], counted=made[3]))
        except _slides.OrderError:
            continue
        span = start + trips * period + 40
        flat, ours = (_counts(steps, span) for steps in counts)
        theirs = _counts(every, span)
        # Never fewer than trip by trip, and never more than without the ends.
        assert all(a >= b for a, b in zip(ours, theirs, strict=True))
        assert all(a <= b for a, b in zip(ours, flat, strict=True))
        longer += trips > 12
        exact_too += ours == theirs
    assert longer > 80
    assert exact_too > 30


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_a_block_is_what_its_trips_play_at_its_ends_and_their_most_between(seed):
    # The count of a block against every copy of its pulses: the same before
    # trip rows + 2 starts and once trip trips - rows - 1 is over, the most
    # that trips in a row play in between, and nowhere fewer.
    rng = random.Random(seed)
    middles = 0
    for _ in range(120):
        period = rng.randint(6, 16)
        held = []
        for _ in range(rng.randint(1, 4)):
            begin = rng.randint(0, 2 * period)
            pulse = (begin, begin + rng.randint(1, period), {})
            held.append((pulse, rng.choice([1, 1, 2])))
        lo, hi = min(p[0] for p, _ in held), max(p[1] for p, _ in held)
        rows = -(-(hi - lo) // period) + 1
        trips = rng.choice([rng.randint(2, rows + 4), rng.randint(2 * rows + 6, 2 * rows + 12)])
        in_a_row = sorted(
            (p[0] + row * period, p[1] + row * period, p[2]) for p, _ in held for row in range(rows)
        )
        highest = max(count for _, count in _slides.own(in_a_row))
        every = sorted(
            (p[0] + trip * period, p[1] + trip * period, p[2])
            for p, first in held
            for trip in range(first, trips + 1)
        )
        span = hi + (trips + 2) * period
        ours = _counts(_slides._block(held, trips, period, rows, highest, None), span)
        theirs = _counts(_slides.own(every), span)
        assert all(a >= b for a, b in zip(ours, theirs, strict=True))
        head_end, tail_start = lo + (rows + 2) * period, hi + (trips - rows - 1) * period
        if head_end >= tail_start:
            assert ours == theirs
            continue
        middles += 1
        assert ours[:head_end] == theirs[:head_end]
        assert ours[tail_start:] == theirs[tail_start:]
        assert set(ours[head_end:tail_start]) == {highest}
        assert max(theirs[head_end:tail_start]) == highest
    assert middles > 30


def test_the_segments_of_a_long_loop_are_counted_as_one_block():
    trips = 200_000
    after = [None, *range(trips)]
    ranges = [0] + [3984] * trips
    pulses = {k: [(117 * k + 61, 117 * k + 101, {})] for k in range(trips + 1)}
    steps = _slides.most_at_once(pulses, after, ranges)
    assert max(count for _, count in steps) == 1
    pulses[0] = [*pulses[0], (9000, 9040, {})]
    assert _slides.first_over(_slides.most_at_once(pulses, after, ranges), 1) == (9000, 2, 2)


# ── What compile gives for the programs the check refuses ────────────────────

_PLACED = {"asap": "rcp", "alap": "alap_rcp"}
_REFUSED = {
    "a drive that can slide onto another": _TWO_DRIVES,
    "a wait without an upper bound": ["wait(da, next_tau.submit(tau0).result())", *_TWO_DRIVES[1:]],
    "waits on two lines": [
        _WAIT,
        "drive(da, square(40, 0.1))",
        "wait(da, next_tau.submit(tau0).result(), bounds=(16, 300))",
        "drive(da, square(40, 0.1))",
        "wait(db, next_tau.submit(tau0).result(), bounds=(16, 500))",
        "drive(db, square(40, 0.1))",
    ],
    "a blocking wait": [
        "x = slow.submit(tau0).result()",
        "drive(da, square(40, x))",
        "wait(db, 600)",
        "drive(db, square(40, 0.1))",
    ],
    "the arms of a branch after a wait": [
        "m = readout(ra, square(100, 0.05))",
        _WAIT,
        "if m:",
        "    drive(da, square(40, 0.1))",
        "else:",
        "    drive(da, square(60, 0.1))",
        "wait(db, 600)",
        "drive(db, square(40, 0.1))",
    ],
    "a loop of 50 with a wait each trip": _rounds(
        50, ["wait(db, 9000)", "drive(db, square(40, 0.1))"]
    ),
    "a loop of 2000 with a wait each trip": _rounds(
        2000, ["wait(db, 9000)", "drive(db, square(40, 0.1))"]
    ),
}


def _events(lowered):
    return [(e.kind, e.line, e.start_cycles, e.duration_cycles) for e in lowered.schedule]


# The cases beside the cover each catch a fault it misses.
@pytest.mark.each_value(keep=["waits on two lines-alap"])
@pytest.mark.parametrize("schedule", ["asap", "alap"])
@pytest.mark.parametrize("name", list(_REFUSED))
def test_slides_placed_as_rcp_does(name, schedule, monkeypatch):
    # Past max_concurrent_drives for some run, asap and alap place the
    # program as rcp and alap_rcp place it, which the check passes.
    from cudaq_pulse import compiler

    monkeypatch.setattr(compiler, "_PLACED_BY_LIMITS", _PLACED)
    body = _REFUSED[name]
    lowered = _compiled(body, schedule, limit=1)
    assert lowered.options.schedule == _PLACED[schedule]
    assert _events(lowered) == _events(_compiled(body, _PLACED[schedule], limit=1))
    assert list(pulse.controller.check(lowered)) == []
