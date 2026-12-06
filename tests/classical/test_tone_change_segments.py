# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A change of a tone's phase or frequency is taken at the start of the next
drive or readout of its tone, wherever it is written: before or after an
answer waited for as long as it takes, or a wait whose length is an answer.
The pulse that takes it is in the segment the change belongs to, and gives
the same with the loop around it kept or written out. A change no later
pulse takes is no event of its own.
"""

from __future__ import annotations

import math
import random
import re
from typing import Any

import cudaq_pulse as pulse
import pytest
from cudaq_pulse import controller
from cudaq_pulse.classical import Link

from tests._handles import Q

ONE = pulse.ControlSystem(links={"fb": Link(fixed_ns=4, feedback_ns=8)})
FORMS = pytest.mark.parametrize("threshold", [0, 1000], ids=["kept", "written out"])


@pulse.classical(link="fb", max_latency_ns=200, latency_mode="blocking")
def waited(bits: pulse.Bits) -> bool:
    return bool(bits[0])


@pulse.classical(link="fb", max_latency_ns=200)
def decide(bits: pulse.Bits) -> bool:
    return bool(bits[0])


@pulse.classical(link="fb", max_latency_ns=200)
def gap(bits: pulse.Bits) -> float:
    return 40.0 if bits[0] else 80.0


def _lowered(body, threshold, *values):
    kernel = pulse.kernel(body, unroll_threshold=threshold)
    return pulse.compile(kernel, control_system=ONE).lower(Q[0], Q[1], *values)


def _changes(lowered) -> list[int]:
    """The cycle of each tone change of the module, in program order."""
    found = []
    for line in lowered.mlir().splitlines():
        if re.search(r"pulse\.(shift|set)_(phase|frequency) ", line):
            found.append(int(re.search(r"start_cycles = (\d+)", line)[1]))
    return found


def _listed(lowered) -> list[tuple[int, int]]:
    """(cycle, segment) of each tone change the flat export lists as an
    event of its own; the export that keeps loops rolled, written out, must
    equal the flat one."""
    flat = lowered.export_to_controller(version=1)
    assert controller.unroll(lowered.export_to_controller(version=2)) == flat
    return [
        (e["start_cycles"], e.get("segment", 0))
        for e in flat["events"]
        if e["kind"] == "frame_update"
    ]


def _starts(lowered) -> list[int]:
    return [segment.start_cycles for segment in lowered.segments()]


def _end(lowered) -> int:
    """The end of the shot: the last cycle of any event."""
    flat = lowered.export_to_controller(version=1)
    return max(e["end_cycles"] for e in flat["events"])


# ── After an answer waited for ──────────────────────────────────────────────


def change_after_the_answer(a, b):
    da = get_drive_line(a)
    db = get_drive_line(b)
    rb = get_readout_line(b)
    m = readout(rb, square(400, 0.05))
    f = waited.submit([m]).result()
    sync(db, rb)
    if f:
        drive(da, square(40, 0.2))
    shift_phase(db.tone, 0.5)


def change_after_the_answer_taken(a, b):
    da = get_drive_line(a)
    db = get_drive_line(b)
    rb = get_readout_line(b)
    m = readout(rb, square(400, 0.05))
    f = waited.submit([m]).result()
    sync(db, rb)
    if f:
        drive(da, square(40, 0.2))
    shift_phase(db.tone, 0.5)
    drive(db, square(40, 0.2))


@pytest.mark.level0
@FORMS
def test_a_change_after_an_answer_waited_for_is_taken_in_the_segment_after_it(threshold):
    lowered = _lowered(change_after_the_answer_taken, threshold)
    starts = _starts(lowered)
    # The answer opens a second segment; the tone's drive in it takes the
    # change there, and ends the shot.
    assert starts[1] > 400
    (taken,) = [e for e in _events(lowered, "drive") if e["line"] == 1]
    assert (taken["start_cycles"], taken["segment"]) == (starts[1], 1)
    assert taken["phase_rad"] == 0.5
    assert _end(lowered) == starts[1] + 40
    assert _listed(lowered) == []
    # With no pulse after it, the change is no event of its own.
    assert _listed(_lowered(change_after_the_answer, threshold)) == []


def frequency_after_the_answer(a, b):
    da = get_drive_line(a)
    db = get_drive_line(b)
    rb = get_readout_line(b)
    m = readout(rb, square(400, 0.05))
    f = waited.submit([m]).result()
    sync(db, rb)
    if f:
        drive(da, square(40, 0.2))
    shift_frequency(db.tone, 1e6)
    wait(db, 100)
    drive(db, square(40, 0.2))


@FORMS
def test_a_frequency_change_after_the_answer_is_taken_by_the_next_drive(threshold):
    lowered = _lowered(frequency_after_the_answer, threshold)
    start = _starts(lowered)[1]
    flat = lowered.export_to_controller(version=1)
    (driven,) = [e for e in flat["events"] if e["kind"] == "drive" and e["line"] == 1]
    # The drive is the tone's first: it starts at the new frequency with the
    # phase the tone starts with, however long the answer takes.
    assert driven["start_cycles"] == start + 100
    assert driven["frequency_hz"] == 5.101e9
    assert driven["phase_rad"] == 0.0
    assert _listed(lowered) == []


def change_before_the_answer(a, b):
    db = get_drive_line(b)
    rb = get_readout_line(b)
    shift_frequency(db.tone, 1e6)
    m = readout(rb, square(400, 0.05))
    waited.submit([m]).result()
    sync(db, rb)
    drive(db, square(40, 0.2))


@FORMS
def test_a_change_before_the_answer_is_taken_by_the_drive_after_it(threshold):
    lowered = _lowered(change_before_the_answer, threshold)
    start = _starts(lowered)[1]
    flat = lowered.export_to_controller(version=1)
    (driven,) = [e for e in flat["events"] if e["kind"] == "drive"]
    # The wait for the answer between the change and the drive does not
    # enter: the drive, the tone's first, starts at the new frequency.
    assert driven["start_cycles"] == start
    assert driven["frequency_hz"] == 5.101e9
    assert driven["phase_rad"] == 0.0
    assert _listed(lowered) == []


# ── In the rounds of a loop ─────────────────────────────────────────────────


def change_in_rounds_of_answers(a, b, rounds: int):
    da = get_drive_line(a)
    db = get_drive_line(b)
    ra = get_readout_line(a)
    rb = get_readout_line(b)
    for _ in range(rounds):
        sync(db, rb, ra)
        shift_phase(db.tone, 0.5)
        m = readout(rb, square(400, 0.05))
        f = waited.submit([m]).result()
        if f:
            drive(da, square(40, 0.2))
    sync(db, rb)
    drive(db, square(40, 0.2))


@FORMS
def test_the_changes_of_rounds_of_answers_are_taken_by_the_drive_after_them(threshold):
    lowered = _lowered(change_in_rounds_of_answers, threshold, 5)
    starts = _starts(lowered)
    assert len(starts) == 6
    # The tone has no pulse in the rounds: its drive after them, in the
    # last segment, takes all five shifts, under no condition.
    (taken,) = [e for e in _events(lowered, "drive") if e["line"] == 1]
    assert (taken["start_cycles"], taken["segment"]) == (starts[5], 5)
    assert not taken["conditions"]
    assert taken["phase_rad"] == pytest.approx(5 * 0.5)
    assert _listed(lowered) == []


def test_the_rounds_changes_are_taken_the_same_kept_and_written_out():
    kept = _lowered(change_in_rounds_of_answers, 0, 5)
    written_out = _lowered(change_in_rounds_of_answers, 1000, 5)
    # The loop kept or written out, the same drive takes the same state,
    # and neither lists a change as an event of its own.
    assert _pulses(kept) == _pulses(written_out)
    assert _listed(kept) == _listed(written_out) == []


# ── After a wait whose length is an answer ──────────────────────────────────


def change_after_an_answer_wait(a, b):
    da = get_drive_line(a)
    db = get_drive_line(b)
    rb = get_readout_line(b)
    m = readout(rb, square(400, 0.05))
    t = gap.submit([m]).result()
    wait(da, t * pulse.ns, bounds=(20 * pulse.ns, 100 * pulse.ns))
    shift_phase(da.tone, 0.5)
    shift_phase(db.tone, 0.5)
    sync(da, db)
    drive(da, square(40, 0.2))
    drive(db, square(40, 0.2))


@FORMS
def test_changes_after_a_wait_whose_length_is_an_answer_are_after_the_wait(threshold):
    lowered = _lowered(change_after_an_answer_wait, threshold)
    starts = _starts(lowered)
    assert starts[1] > 400
    # Both changes belong to the segment the wait's end opens, however long
    # the wait is: the drives there take them.
    taken = _events(lowered, "drive")
    assert sorted((e["line"], e["start_cycles"], e["segment"]) for e in taken) == [
        (0, starts[1], 1),
        (1, starts[1], 1),
    ]
    assert [e["phase_rad"] for e in taken] == [0.5, 0.5]
    assert _listed(lowered) == []


# ── Where nothing moves the timing, nothing changes ─────────────────────────


def change_after_an_answer_taken_by_its_budget(a, b):
    da = get_drive_line(a)
    db = get_drive_line(b)
    rb = get_readout_line(b)
    m = readout(rb, square(400, 0.05))
    f = decide.submit([m]).result()
    sync(db, rb)
    if f:
        drive(da, square(40, 0.2))
    shift_phase(db.tone, 0.5)


@FORMS
def test_a_change_after_an_answer_taken_by_its_budget_is_where_its_line_is_free(threshold):
    lowered = _lowered(change_after_an_answer_taken_by_its_budget, threshold)
    assert _starts(lowered) == [0]
    assert _changes(lowered) == [400]


# ── A change one arm of a later branch takes ────────────────────────────────


def _events(lowered, kind):
    flat = lowered.export_to_controller(version=1)
    assert controller.unroll(lowered.export_to_controller(version=2)) == flat
    return [e for e in flat["events"] if e["kind"] == kind]


def _updates(lowered) -> list[tuple[int, int, bool]]:
    """(cycle, segment, under a condition) of each tone update, sorted."""
    return sorted(
        (e["start_cycles"], e.get("segment", 0), bool(e.get("conditions")))
        for e in _events(lowered, "frame_update")
    )


def change_before_the_answer_taken_by_one_arm(a, b):
    db = get_drive_line(b)
    rb = get_readout_line(b)
    shift_frequency(db.tone, 1e6)
    m = readout(rb, square(400, 0.05))
    f = waited.submit([m]).result()
    sync(db, rb)
    if f:
        drive(db, square(40, 0.2))


@pytest.mark.level0
@FORMS
def test_a_change_one_arm_takes_is_taken_by_its_drive_and_by_no_event_of_its_own(threshold):
    lowered = _lowered(change_before_the_answer_taken_by_one_arm, threshold)
    start = _starts(lowered)[1]
    # The arm that drives takes it at its drive: the tone's first, at the
    # new frequency, with the phase the tone starts with.
    (driven,) = _events(lowered, "drive")
    assert driven["start_cycles"] == start and driven["conditions"]
    assert driven["frequency_hz"] == 5.101e9
    assert driven["phase_rad"] == 0.0
    assert driven["segment"] == 1
    # On the path whose arm does not drive, no pulse takes it: no event
    # lists it there either.
    assert _listed(lowered) == []


def change_before_the_answer_taken_by_both_arms(a, b):
    db = get_drive_line(b)
    rb = get_readout_line(b)
    shift_phase(db.tone, 0.5)
    m = readout(rb, square(400, 0.05))
    f = waited.submit([m]).result()
    sync(db, rb)
    if f:
        drive(db, square(40, 0.2))
    else:
        drive(db, square(20, 0.2))


@FORMS
def test_a_change_both_arms_take_is_no_update(threshold):
    lowered = _lowered(change_before_the_answer_taken_by_both_arms, threshold)
    assert _events(lowered, "frame_update") == []
    assert [e["phase_rad"] for e in _events(lowered, "drive")] == [0.5, 0.5]


def change_before_the_answer_taken_by_neither_arm(a, b):
    da = get_drive_line(a)
    db = get_drive_line(b)
    rb = get_readout_line(b)
    shift_phase(db.tone, 0.5)
    m = readout(rb, square(400, 0.05))
    f = waited.submit([m]).result()
    sync(da, db, rb)
    if f:
        drive(da, square(40, 0.2))


@FORMS
def test_a_change_no_arm_takes_is_no_event(threshold):
    lowered = _lowered(change_before_the_answer_taken_by_neither_arm, threshold)
    assert _listed(lowered) == []
    # The arm's drive is on another tone: the change does not reach it.
    (driven,) = _events(lowered, "drive")
    assert (driven["line"], driven["phase_rad"]) == (0, 0.0)


def change_carried_out_of_a_later_segment(a, b):
    db = get_drive_line(b)
    rb = get_readout_line(b)
    m = readout(rb, square(400, 0.05))
    waited.submit([m]).result()
    sync(db, rb)
    shift_phase(db.tone, 0.5)
    m = readout(rb, square(400, 0.05))
    g = waited.submit([m]).result()
    sync(db, rb)
    if g:
        drive(db, square(40, 0.2))


@FORMS
def test_a_change_one_arm_two_answers_later_takes_is_taken_by_its_drive(threshold):
    lowered = _lowered(change_carried_out_of_a_later_segment, threshold)
    starts = _starts(lowered)
    assert len(starts) == 3
    # The readout between the change and the arm is on another tone: the
    # arm's drive, two answers on, takes it.
    (driven,) = _events(lowered, "drive")
    assert (driven["start_cycles"], driven["segment"]) == (starts[2], 2)
    assert driven["phase_rad"] == 0.5 and driven["conditions"]
    assert _listed(lowered) == []


def change_and_branch_in_one_segment(a, b):
    db = get_drive_line(b)
    rb = get_readout_line(b)
    m = readout(rb, square(400, 0.05))
    f = waited.submit([m]).result()
    sync(db, rb)
    shift_phase(db.tone, 0.5)
    if f:
        drive(db, square(40, 0.2))


@FORMS
def test_a_change_just_before_the_branch_is_taken_by_the_arm_that_drives(threshold):
    lowered = _lowered(change_and_branch_in_one_segment, threshold)
    # Written outside the arms, after the answer: the arm's drive, in the
    # segment the answer opens, takes it; no event lists it on its own.
    (driven,) = _events(lowered, "drive")
    assert (driven["start_cycles"], driven["segment"]) == (_starts(lowered)[1], 1)
    assert driven["conditions"]
    assert driven["phase_rad"] == 0.5
    assert _listed(lowered) == []


def two_changes_around_the_answer(a, b):
    db = get_drive_line(b)
    rb = get_readout_line(b)
    shift_frequency(db.tone, 1e6)
    m = readout(rb, square(400, 0.05))
    f = waited.submit([m]).result()
    sync(db, rb)
    shift_phase(db.tone, 0.5)
    if f:
        drive(db, square(40, 0.2))


@FORMS
def test_changes_on_either_side_of_the_answer_are_both_taken_by_the_arm(threshold):
    lowered = _lowered(two_changes_around_the_answer, threshold)
    # Before the answer or after it, the arm's drive takes both, in the
    # segment the answer opens; no event lists either on its own.
    assert _updates(lowered) == []
    (driven,) = _events(lowered, "drive")
    assert driven["segment"] == 1 and driven["conditions"]
    assert driven["frequency_hz"] == 5.101e9 and driven["phase_rad"] == 0.5


def change_before_a_measured_branch(a, b):
    db = get_drive_line(b)
    rb = get_readout_line(b)
    shift_phase(db.tone, 0.5)
    m = readout(rb, square(400, 0.05))
    sync(db, rb)
    if m:
        drive(db, square(40, 0.2))


@FORMS
def test_a_change_before_a_branch_on_a_measurement_is_taken_by_the_arm(threshold):
    lowered = _lowered(change_before_a_measured_branch, threshold)
    assert _starts(lowered) == [0]
    (driven,) = _events(lowered, "drive")
    assert (driven["start_cycles"], driven["phase_rad"]) == (400, 0.5)
    assert driven["conditions"]
    assert _listed(lowered) == []


def test_neither_controller_lists_a_tone_change_as_an_event_of_its_own():
    from tests._handles import ladder_target

    system = pulse.ControlSystem(
        controllers=[
            pulse.Controller(drive_lines=[0, 1], readout_lines=[0, 1]),
            pulse.Controller(drive_lines=[2, 3], readout_lines=[2, 3]),
        ],
        links={"fb": Link(fixed_ns=10, per_controller=True)},
    )
    qpu = ladder_target(4, control_system=system)
    kernel = pulse.kernel(change_before_the_answer_taken_by_one_arm)
    lowered = pulse.compile(kernel, quantum_system=qpu).lower(qpu.qudits[0], qpu.qudits[2])
    taken = []
    for part in (0, 1):
        flat = lowered.export_to_controller(version=1, controller=part)
        starts = [segment["start_cycles"] for segment in flat["segments"]]
        assert [e for e in flat["events"] if e["kind"] == "frame_update"] == []
        lines = {entry["line"]: entry for entry in flat["lines"]}
        for event in flat["events"]:
            if event["kind"] == "drive":
                taken.append((event, lines[event["line"]]))
                assert event["start_cycles"] >= starts[event.get("segment", 0)]
    # The drive of the arm, after the answer, takes the shift written
    # before it.
    ((driven, line),) = taken
    assert driven["conditions"] and driven["segment"] == 1
    assert driven["frequency_hz"] == line["native_frequency_hz"] + 1e6


# ── A change a kept loop leaves to an arm after an answer ───────────────────


def change_in_rounds_taken_after_the_answer(a, b, rounds: int):
    db = get_drive_line(b)
    rb = get_readout_line(b)
    for _ in range(rounds):
        drive(db, square(40, 0.2))
        shift_phase(db.tone, 0.25)
    m = readout(rb, square(400, 0.05))
    f = waited.submit([m]).result()
    sync(db, rb)
    if f:
        drive(db, square(40, 0.2))


def change_in_rounds_of_answers_taken_after_them(a, b, rounds: int):
    db = get_drive_line(b)
    rb = get_readout_line(b)
    for _ in range(rounds):
        drive(db, square(40, 0.2))
        shift_phase(db.tone, 0.25)
        m = readout(rb, square(400, 0.05))
        waited.submit([m]).result()
        sync(db, rb)
    m = readout(rb, square(400, 0.05))
    f = waited.submit([m]).result()
    sync(db, rb)
    if f:
        drive(db, square(40, 0.2))


@pytest.mark.parametrize(
    "body", [change_in_rounds_taken_after_the_answer, change_in_rounds_of_answers_taken_after_them]
)
def test_a_kept_loop_leaves_its_change_to_the_arm_as_the_loop_written_out_does(body):
    kept, written_out = _lowered(body, 0, 3), _lowered(body, 1000, 3)
    # Each round's drive takes the change of the round before; the last
    # round's is left for the arm after the answer, whose drive, in the
    # last segment, has the three changes. No event lists a change.
    assert _pulses(kept) == _pulses(written_out)
    assert _updates(kept) == _updates(written_out) == []
    driven = _events(kept, "drive")[-1]
    assert driven["conditions"] and driven["segment"] == len(_starts(kept)) - 1
    assert [e["phase_rad"] for e in _events(kept, "drive")] == pytest.approx([0.0, 0.25, 0.5, 0.75])


# ── Generated kernels ───────────────────────────────────────────────────────


def _generated(seed: int) -> str:
    """The text of a kernel ``k(a, b)`` of tone changes, drives, syncs,
    answers waited for and waits whose length is an answer, in and out of
    loops, drawn from *seed*."""
    rng = random.Random(seed)
    count = [0]

    def unit(depth: int, indent: int) -> list[str]:
        pad = "    " * indent
        k = rng.random()
        line = rng.choice(["da", "db"])
        if k < 0.25:
            change = rng.choice(["shift_phase({}.tone, 0.5)", "shift_frequency({}.tone, 1e6)"])
            return [pad + change.format(line)]
        if k < 0.40:
            return [f"{pad}drive({line}, square({rng.choice([12, 40])}, 0.2))"]
        if k < 0.50:
            return [f"{pad}sync({rng.choice(['da, db', 'db, rb', 'da, db, rb'])})"]
        if k < 0.58:
            count[0] += 1
            return [
                f"{pad}m{count[0]} = readout(rb, square(400, 0.05))",
                f"{pad}t{count[0]} = gap.submit([m{count[0]}]).result()",
                f"{pad}wait({line}, t{count[0]} * pulse.ns, bounds=(40, 200))",
                f"{pad}sync(da, db, rb)",
            ]
        if k < 0.85 or depth:
            count[0] += 1
            out = [
                f"{pad}m{count[0]} = readout(rb, square({rng.choice([100, 400])}, 0.05))",
                f"{pad}f{count[0]} = waited.submit([m{count[0]}]).result()",
            ]
            if rng.random() < 0.7:
                out.append(f"{pad}sync({rng.choice(['db, rb', 'da, db, rb'])})")
            if rng.random() < 0.8:
                out += [f"{pad}if f{count[0]}:", f"{pad}    drive({line}, square(40, 0.2))"]
            return out
        body: list[str] = []
        for _ in range(rng.randint(1, 3)):
            body += unit(depth + 1, indent + 1)
        return [f"{pad}for _ in range({rng.randint(2, 4)}):", *body]

    lines = [
        "def k(a, b):",
        "    da = get_drive_line(a)",
        "    db = get_drive_line(b)",
        "    rb = get_readout_line(b)",
    ]
    for _ in range(rng.randint(3, 6)):
        lines += unit(0, 1)
    return "\n".join(lines) + "\n"


def _two_controllers():
    from tests._handles import ladder_target

    system = pulse.ControlSystem(
        controllers=[
            pulse.Controller(drive_lines=[0, 1], readout_lines=[0, 1]),
            pulse.Controller(drive_lines=[2, 3], readout_lines=[2, 3]),
        ],
        links={"fb": Link(fixed_ns=10, per_controller=True)},
    )
    return ladder_target(4, control_system=system)


def _pulses(lowered) -> dict[tuple[Any, ...], tuple[Any, ...]]:
    """The tone state each drive and readout of the flat export takes, by
    its start, line and conditions: its segment, frequency, phase (to nine
    places, modulo two pi) and run-time changes. Written out, back-to-back
    drives of one state may be one event: only pulses both forms list at a
    start are compared, and a condition names its readouts and answers by
    their start and line, not by their index among the events."""
    events = lowered.export_to_controller(version=1)["events"]

    def named(value):
        if isinstance(value, list):
            return [named(item) for item in value]
        if not isinstance(value, dict):
            return value
        return {
            key: [(events[i]["start_cycles"], events[i]["line"]) for i in item]
            if key in ("answers", "readouts")
            else named(item)
            for key, item in value.items()
        }

    return {
        (e["start_cycles"], e["line"], repr(named(e.get("conditions")))): (
            e.get("segment", 0),
            e.get("frequency_hz"),
            None
            if e.get("phase_rad") is None
            else round(math.remainder(e["phase_rad"], math.tau), 9),
            repr(named(e.get("frame_updates"))),
        )
        for e in events
        if e["kind"] in ("drive", "readout")
    }


def _differences(kept, written_out) -> list[tuple[Any, ...]]:
    """The pulses at one start the kept loop and the loop written out give
    different tone states."""
    a, b = _pulses(kept), _pulses(written_out)
    return [(key, a[key], b[key]) for key in sorted(a.keys() & b.keys()) if a[key] != b[key]]


def _wrong_updates(seed: int) -> tuple[int, list[tuple[Any, ...]]]:
    """How many pulses of the kernel of *seed* take a change (a phase or a
    frequency other than the line's), and what is wrong with its exports:
    a tone change listed as an event of its own (on one controller in both
    formats, and each part on two controllers; kept and written out), the
    rolled format, written out, giving a pulse another state than the flat
    one, or the kept loop giving one another state than the loop written
    out."""
    scope = {"pulse": pulse, "waited": waited, "gap": gap}
    exec(compile(_generated(seed), f"<generated {seed}>", "exec"), scope)  # noqa: S102
    two = _two_controllers()
    taken, wrong = 0, []

    def check(flat, where):
        listed = [e for e in flat["events"] if e["kind"] == "frame_update"]
        if listed:
            wrong.append((*where, "listed", len(listed)))

    def states(export):
        return [
            (
                e["start_cycles"],
                e["line"],
                e.get("frequency_hz"),
                round(e.get("phase_rad") or 0.0, 9),
                repr(e.get("frame_updates")),
            )
            for e in export["events"]
            if e["kind"] in ("drive", "readout")
        ]

    forms = {}
    for threshold in (0, 1000):
        kernel = pulse.kernel(scope["k"], unroll_threshold=threshold)
        try:
            lowered = pulse.compile(kernel, control_system=ONE).lower(Q[0], Q[1])
        except pulse.PulseError:
            continue
        forms[threshold] = lowered
        flat = lowered.export_to_controller(version=1)
        check(flat, ("one", threshold))
        rolled = controller.unroll(lowered.export_to_controller(version=2))
        check(rolled, ("rolled", threshold))
        if states(rolled) != states(flat):
            wrong.append(("rolled against flat", threshold))
        try:
            lowered = pulse.compile(kernel, quantum_system=two).lower(two.qudits[0], two.qudits[2])
        except pulse.PulseError:
            continue
        for part in (0, 1):
            try:
                check(lowered.export_to_controller(version=1, controller=part), (part, threshold))
            except pulse.PulseError:
                continue
    if len(forms) == 2:
        if differences := _differences(forms[0], forms[1000]):
            wrong.append(("kept against written out", differences[:2]))
        lines = {line["line"]: line["native_frequency_hz"] for line in _lines(forms[1000])}
        taken = sum(
            1
            for (_, line, _), (_, hertz, phase, _) in _pulses(forms[1000]).items()
            if phase or hertz != lines[line]
        )
    return taken, wrong


def _lines(lowered) -> list[dict[str, Any]]:
    return lowered.export_to_controller(version=1)["lines"]


def _carried_out(seed: int) -> str:
    """A kernel whose loop leaves a change of its last round to a drive in
    one arm of a branch on an answer waited for after it, drawn from *seed*:
    with or without an answer waited for in each round."""
    rng = random.Random(seed)
    change = rng.choice(["shift_phase(db.tone, 0.25)", "shift_frequency(db.tone, 1e6)"])
    body = ["drive(db, square(40, 0.2))", change]
    if rng.random() < 0.5:
        body.append("drive(da, square(12, 0.2))")
    inside = rng.random() < 0.5
    if inside:
        body += ["m = readout(rb, square(400, 0.05))", "waited.submit([m]).result()"]
        if rng.random() < 0.6:
            body.append("sync(db, rb)")
    lines = [
        "def k(a, b):",
        "    da = get_drive_line(a)",
        "    db = get_drive_line(b)",
        "    rb = get_readout_line(b)",
        f"    for _ in range({rng.randint(2, 4)}):",
        *(f"        {line}" for line in body),
    ]
    lines += [
        "    m = readout(rb, square(400, 0.05))",
        "    f = waited.submit([m]).result()",
        "    sync(db, rb)",
        "    if f:",
        "        drive(db, square(40, 0.2))",
    ]
    return "\n".join(lines) + "\n"


def test_generated_kept_loops_leave_a_carried_change_as_written_out():
    for seed in range(40):
        scope = {"pulse": pulse, "waited": waited}
        exec(compile(_carried_out(seed), f"<carried {seed}>", "exec"), scope)  # noqa: S102
        kept, written_out = _lowered(scope["k"], 0), _lowered(scope["k"], 1000)
        assert _updates(kept) == _updates(written_out) == [], seed
        assert not _differences(kept, written_out), (seed, _carried_out(seed))
        # The arm's drive after the answer takes the last round's change.
        driven = _events(kept, "drive")[-1]
        assert driven["conditions"] and driven["segment"] == len(_starts(kept)) - 1, seed
        assert driven["phase_rad"] or driven["frequency_hz"] != 5.1e9, seed


def test_no_generated_kernel_lists_a_tone_change_as_an_event():
    taken = 0
    for seed in range(60):
        found, wrong = _wrong_updates(seed)
        assert not wrong, (seed, wrong, _generated(seed))
        taken += found
    # The kernels' pulses do take changes: the check is not empty.
    assert taken > 40


@pytest.mark.level2
def test_no_generated_kernel_lists_a_tone_change_as_an_event_in_six_hundred():
    counts = [_wrong_updates(seed) for seed in range(60, 600)]
    assert not [(seed, wrong) for seed, (_, wrong) in enumerate(counts, start=60) if wrong]
    assert sum(found for found, _ in counts) > 400
