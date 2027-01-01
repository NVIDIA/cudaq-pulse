# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A tone change whose value is an answer, or which an outcome chooses, is
made once that value is in, and holds there the line that next plays its tone.

A change is made where the program reaches it on its tone's line. One whose
value a classical call answers, or that stands in an arm of a branch on an
outcome, cannot be made before the answer or the outcome is in: it is made
then, and what follows it on the line that next plays the tone follows it,
as written: its own line, another qudit's, or the one that plays a tone of
its own. So a wait
written after a retune by an answer is a settling time that starts once the
retune is made, and a kept loop places each round's change where the loop
written out places it, under every policy.
"""

from __future__ import annotations

import inspect
import json
import os
import subprocess
import sys
import warnings
from pathlib import Path

import cudaq_pulse as pulse
import pytest
from cudaq_pulse.classical import Link
from cudaq_pulse.ops import (
    drive,
    get_drive_line,
    get_readout_line,
    readout,
    set_frequency,
    set_phase,
    shift_frequency,
    shift_phase,
    square,
    sync,
    wait,
)

from tests._tools import under_sanitizers

POLICIES = ("asap", "alap", "rcp", "alap_rcp")
QS = pulse.quantum_system("transmon_surface17")
Q, OTHER = QS.qudit("X1"), QS.qudit("D1")
SETTLE = 200


@pulse.classical(max_latency_ns=100, link="estimator")
def detuning(outcome: pulse.Bits) -> float:
    return 1.0e5 if outcome[0] else -1.0e5


@pulse.classical(max_latency_ns=250, link="estimator")
def far_detuning(outcome: pulse.Bits) -> float:
    return 1.0e5 if outcome[0] else -1.0e5


@pulse.classical(max_latency_ns=250, link="estimator")
def decide(outcome: pulse.Bits) -> bool:
    return bool(outcome[0])


def retune_then_settle(q):
    d, r = get_drive_line(q), get_readout_line(q)
    drive(d, square(32, 0.1))
    outcome = readout(r, square(40, 0.05))
    shift_frequency(d.tone, detuning.submit([outcome]).result())
    wait(d, SETTLE)
    drive(d, square(32, 0.1))


@pulse.kernel
def one_round(q):
    retune_then_settle(q)


@pulse.kernel
def four_rounds(q):
    for _ in range(4):
        retune_then_settle(q)


@pulse.kernel(unroll_threshold=5)
def four_rounds_written_out(q):
    for _ in range(4):
        retune_then_settle(q)


def every_round(q, other):
    d, r, o = get_drive_line(q), get_readout_line(q), get_drive_line(other)
    outcome = readout(r, square(200, 0.05))
    shift = far_detuning.submit([outcome])
    go = decide.submit([outcome])
    wait(o, 10)
    shift_frequency(o.tone, shift.result())
    if go.result():
        drive(o, square(48, 0.1))
    sync(d, r)
    drive(d, square(40, 0.1))
    sync(d, r)


ROUNDS = 40


@pulse.kernel
def kept(q, other):
    for _ in range(ROUNDS):
        every_round(q, other)


@pulse.kernel(unroll_threshold=ROUNDS + 1)
def written_out(q, other):
    for _ in range(ROUNDS):
        every_round(q, other)


@pulse.kernel
def outcome_chosen(q):
    d, r = get_drive_line(q), get_readout_line(q)
    drive(d, square(32, 0.1))
    if readout(r, square(40, 0.05)):
        shift_frequency(d.tone, 1.0e5)
    wait(d, SETTLE)
    drive(d, square(32, 0.1))


def _lower(kernel, arguments, control_system, policy):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return pulse.compile(
            kernel, quantum_system=QS, control_system=control_system, schedule=policy
        ).lower(*arguments)


def _timeline(scheduled):
    """(kind, line, start, end) of each event, and (line, start) of each tone
    change, both in order of time."""
    events, changes = [], []
    for event in scheduled.export_to_controller()["events"]:
        events.append((event["kind"], event["line"], event["start_cycles"], event["end_cycles"]))
        updates = [event] if event["kind"] == "frame_update" else event.get("frame_updates") or []
        changes += [(event["line"], update["start_cycles"]) for update in updates]
    return sorted(events, key=lambda e: (e[2], e)), sorted(changes, key=lambda c: (c[1], c))


def _settle_rows(scheduled):
    """For each answer in turn: when it is in, when the drive line's retune is
    made, and the drive line's wait after it."""
    events, changes = _timeline(scheduled)
    answers = [start for kind, _, start, _ in events if kind == "answer"]
    waits = [(start, end) for kind, line, start, end in events if kind == "wait" and line == 0]
    retunes = [start for line, start in changes if line == 0]
    return list(zip(answers, retunes, waits, strict=True))


@pytest.mark.parametrize("policy", POLICIES)
def test_a_retune_by_an_answer_is_made_once_the_answer_is_in_and_the_settling_wait_follows(policy):
    """One round: the answer is in at 248 (the readout ends at 40, the request
    takes 8 cycles and is answered within 200). On main the retune was placed
    at 32, before the answer, and the wait at 32 too, so the drive after it
    played as the answer came in, with no settling time."""
    cs = pulse.ControlSystem(links={"estimator": Link(fixed_ns=4)})
    scheduled = _lower(one_round, (Q,), cs, policy)
    [(answer, retune, (start, end))] = _settle_rows(scheduled)
    assert answer == 248
    assert retune == answer
    assert (start, end) == (retune, retune + SETTLE)
    drives = [s for kind, line, s, _ in _timeline(scheduled)[0] if kind == "drive" and line == 0]
    assert drives[-1] == end


@pytest.mark.parametrize("policy", POLICIES)
def test_kept_rounds_that_retune_by_an_answer_are_the_rounds_written_out(policy):
    cs = pulse.ControlSystem(links={"estimator": Link(fixed_ns=4)})
    rolled = _lower(four_rounds, (Q,), cs, policy)
    flat = _lower(four_rounds_written_out, (Q,), cs, policy)
    assert _timeline(rolled) == _timeline(flat)
    rows = _settle_rows(rolled)
    assert len(rows) == 4
    for answer, retune, (start, end) in rows:
        assert retune >= answer
        assert (start, end) == (retune, retune + SETTLE)


@pytest.mark.parametrize("feedback", [0, 16])
@pytest.mark.parametrize("slots", [1, 4])
@pytest.mark.parametrize("policy", POLICIES)
def test_a_shift_by_an_answer_in_every_round_is_placed_alike_kept_and_written_out(
    policy, slots, feedback
):
    """On main, 39 of the 40 shifts of the kept loop (asap, one slot) were
    placed elsewhere than written out, and each, either way, before its
    answer was in."""
    cs = pulse.ControlSystem(
        controllers=[pulse.Controller(feedback_latency_cycles=feedback)],
        links={"estimator": Link(fixed_ns=4, bytes_per_ns=1, slots=slots)},
    )
    rolled = _lower(kept, (Q, OTHER), cs, policy)
    flat = _lower(written_out, (Q, OTHER), cs, policy)
    assert _timeline(rolled) == _timeline(flat)
    answers = sorted(
        event["start_cycles"]
        for event in flat.export_to_controller()["events"]
        if event["kind"] == "answer" and event["function"].startswith("far_detuning")
    )
    retunes = [start for _, start in _timeline(flat)[1]]
    assert len(retunes) == len(answers) == ROUNDS
    assert all(retune >= answer for retune, answer in zip(retunes, answers, strict=True))


def test_a_retune_an_outcome_chooses_holds_its_line_until_the_outcome_is_in():
    """The readout ends at 40 and its outcome is usable 100 cycles later: the
    retune in the arm is made at 140 and the settling wait runs from there
    (on main it ran from 32 and the drive played at 232)."""
    cs = pulse.ControlSystem(controllers=[pulse.Controller(feedback_latency_cycles=100)])
    events, changes = _timeline(_lower(outcome_chosen, (Q,), cs, "asap"))
    assert changes == [(0, 140)]
    assert ("wait", 0, 140, 340) in events
    assert [s for kind, line, s, _ in events if kind == "drive" and line == 0] == [0, 340]


@pulse.kernel
def own_tone_retuned(q):
    d, r = get_drive_line(q), get_readout_line(q)
    t = d.tones[(1, 2)]
    drive(d, square(32, 0.1), tone=t)
    outcome = readout(r, square(40, 0.05))
    shift_frequency(t, detuning.submit([outcome]).result())
    wait(d, SETTLE)
    drive(d, square(32, 0.1), tone=t)


@pulse.kernel
def own_tone_chosen(q):
    d, r = get_drive_line(q), get_readout_line(q)
    t = d.tones[(1, 2)]
    drive(d, square(32, 0.1), tone=t)
    if readout(r, square(40, 0.05)):
        shift_frequency(t, 1.0e5)
    wait(d, SETTLE)
    drive(d, square(32, 0.1), tone=t)


@pulse.kernel
def retuned_for_another_line(q, other):
    d, r, o = get_drive_line(q), get_readout_line(q), get_drive_line(other)
    drive(o, square(32, 0.1), tone=d.tone)
    outcome = readout(r, square(40, 0.05))
    shift_frequency(d.tone, detuning.submit([outcome]).result())
    wait(o, SETTLE)
    drive(o, square(32, 0.1), tone=d.tone)


def _settles_after(scheduled, value_in):
    """The one wait starts once every tone change is made, each no earlier
    than `value_in` of the events, and the drive after it starts as it ends."""
    events, changes = _timeline(scheduled)
    [(line, start, end)] = [(line, s, e) for kind, line, s, e in events if kind == "wait"]
    made = [at for _, at in changes]
    assert made and all(at >= value_in(events) for at in made), (made, events)
    assert start >= max(made), (start, made)
    assert any(k == "drive" and at == line and s == end for k, at, s, _ in events), events
    return start, made


def _answer_in(events):
    return max(s for kind, _, s, _ in events if kind == "answer")


@pytest.mark.parametrize("policy", POLICIES)
def test_a_tone_of_its_own_retuned_by_an_answer_holds_the_line_that_plays_it(policy):
    """t = d.tones[(1, 2)] is a tone of its own: the drive line that plays it
    next waits from the answer (on main the wait ran 32 to 232, and the drive
    played as the answer came in, at 348 with its link's latency here)."""
    cs = pulse.ControlSystem(links={"estimator": Link(fixed_ns=4)})
    start, made = _settles_after(_lower(own_tone_retuned, (Q,), cs, policy), _answer_in)
    assert made == [start]


@pytest.mark.parametrize("policy", POLICIES)
def test_a_tone_of_its_own_an_outcome_chooses_holds_the_line_that_plays_it(policy):
    cs = pulse.ControlSystem(controllers=[pulse.Controller(feedback_latency_cycles=100)])

    def outcome_in(events):
        return max(e for kind, _, _, e in events if kind == "readout") + 100

    _settles_after(_lower(own_tone_chosen, (Q,), cs, policy), outcome_in)


@pytest.mark.parametrize("policy", POLICIES)
def test_a_retune_for_another_line_holds_that_line_not_its_own(policy):
    """d's tone, retuned by an answer, plays next on the drive line of
    another qudit: that line's wait settles it, from the answer on."""
    cs = pulse.ControlSystem(links={"estimator": Link(fixed_ns=4)})
    scheduled = _lower(retuned_for_another_line, (Q, OTHER), cs, policy)
    start, made = _settles_after(scheduled, _answer_in)
    assert made == [start]


def played_elsewhere_round(q, other):
    d, r, o = get_drive_line(q), get_readout_line(q), get_drive_line(other)
    outcome = readout(r, square(40, 0.05))
    shift_frequency(d.tone, detuning.submit([outcome]).result())
    drive(o, square(400, 0.1), tone=d.tone)


@pulse.kernel(unroll_threshold=0)
def played_elsewhere_kept(q, other):
    d = get_drive_line(q)
    drive(d, square(32, 0.1))
    for _ in range(12):
        played_elsewhere_round(q, other)
    drive(d, square(32, 0.1))


@pulse.kernel(unroll_threshold=13)
def played_elsewhere_written_out(q, other):
    d = get_drive_line(q)
    drive(d, square(32, 0.1))
    for _ in range(12):
        played_elsewhere_round(q, other)
    drive(d, square(32, 0.1))


@pytest.mark.parametrize("policy", POLICIES)
def test_a_kept_loop_retuning_a_tone_another_line_plays_changes_it_between_its_pulses(policy):
    """Each round retunes d's tone by an answer and plays it on another
    qudit's line for 400 cycles. A change cannot be made while that line
    still plays the tone: the kept loop makes each at the next pulse, as the
    rounds written out do (an earlier version of this change made them at
    388, 428, ..., inside the pulses at 348 to 748, 748 to 1148, ...)."""
    cs = pulse.ControlSystem(
        controllers=[pulse.Controller(feedback_latency_cycles=100)],
        links={"estimator": Link(fixed_ns=4)},
    )
    rolled = _lower(played_elsewhere_kept, (Q, OTHER), cs, policy)
    flat = _lower(played_elsewhere_written_out, (Q, OTHER), cs, policy)
    assert _timeline(rolled) == _timeline(flat)
    events, changes = _timeline(rolled)
    long_pulses = [(s, e) for kind, _, s, e in events if kind == "drive" and e - s == 400]
    assert len(long_pulses) == 12
    assert not [c for c in changes if any(s < c[1] < e for s, e in long_pulses)], changes


def inner_round(q):
    d, r = get_drive_line(q), get_readout_line(q)
    if readout(r, square(40, 0.05)):
        shift_phase(d.tone, 0.25)


def outer_round_of_3(q):
    d = get_drive_line(q)
    drive(d, square(32, 0.1))
    for _ in range(3):
        inner_round(q)
    wait(d, 50)
    drive(d, square(32, 0.1))


def outer_round_of_12(q):
    d = get_drive_line(q)
    drive(d, square(32, 0.1))
    for _ in range(12):
        inner_round(q)
    wait(d, 50)
    drive(d, square(32, 0.1))


@pulse.kernel(unroll_threshold=0)
def nest_3x3_kept(q):
    for _ in range(3):
        outer_round_of_3(q)


@pulse.kernel(unroll_threshold=1000)
def nest_3x3_written_out(q):
    for _ in range(3):
        outer_round_of_3(q)


@pulse.kernel(unroll_threshold=0)
def nest_4x12_kept(q):
    for _ in range(4):
        outer_round_of_12(q)


@pulse.kernel(unroll_threshold=1000)
def nest_4x12_written_out(q):
    for _ in range(4):
        outer_round_of_12(q)


@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize(
    "kept, written_out",
    [(nest_3x3_kept, nest_3x3_written_out), (nest_4x12_kept, nest_4x12_written_out)],
    ids=["3x3", "4x12"],
)
def test_a_line_held_past_an_inner_loop_is_held_in_every_outer_round(policy, kept, written_out):
    """The inner loop does not carry the drive line; the outer one does. Each
    outer round's wait starts once its inner loop's last change is made (an
    earlier version of this change, skipping rounds, started the second
    round's wait of the 3x3 nest at 334, before that change at 340). The
    waits and the end are compared: written out, the export joins drives
    that meet into one event. Each phase shift is made once its outcome is
    usable and while no pulse plays on the line, in both; a phase shift plays
    alike wherever it is made before the pulse after it, so the kept nest,
    whose outcomes come in earlier than the line is free in some rounds and
    later in others, makes each round's shifts once the last is usable."""
    cs = pulse.ControlSystem(controllers=[pulse.Controller(feedback_latency_cycles=100)])

    def waits_and_end(kernel):
        events, changes = _timeline(_lower(kernel, (Q,), cs, policy))
        usable = sorted(e + 100 for kind, _, _, e in events if kind == "readout")
        line_ops = [
            (s, e) for kind, line, s, e in events if line == 0 and kind in ("drive", "wait")
        ]
        made = sorted(at for _, at in changes)
        assert len(made) == len(usable), (made, usable)
        for at, value in zip(made, usable, strict=True):
            assert at >= value, (at, value)
            assert not any(s < at < e for s, e in line_ops), (at, line_ops)
        waits = [(start, end) for kind, _, start, end in events if kind == "wait"]
        return waits, max(end for *_, end in events)

    assert waits_and_end(kept) == waits_and_end(written_out)


def retune_both_then_turn(q, other):
    """A retune of each of two tones by the answer, then a constant turn of
    each: the common pattern of a retune and a virtual Z after it."""
    d, r, o = get_drive_line(q), get_readout_line(q), get_drive_line(other)
    a = detuning.submit([readout(r, square(40, 0.05))]).result()
    shift_frequency(d.tone, a)
    shift_frequency(o.tone, a)
    shift_frequency(d.tone, 1.0e5)
    shift_frequency(o.tone, 2.0e5)
    wait(d, SETTLE)
    drive(d, square(32, 0.1))


@pulse.kernel
def retune_both_then_turn_once(q, other):
    retune_both_then_turn(q, other)


@pulse.kernel(unroll_threshold=0)
def retune_both_then_turn_kept(q, other):
    for _ in range(12):
        retune_both_then_turn(q, other)


@pulse.kernel(unroll_threshold=13)
def retune_both_then_turn_written_out(q, other):
    for _ in range(12):
        retune_both_then_turn(q, other)


@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize(
    "kernel",
    [retune_both_then_turn_once, retune_both_then_turn_kept, retune_both_then_turn_written_out],
    ids=["once", "kept", "written_out"],
)
def test_a_retune_followed_by_a_constant_turn_still_holds_its_line(policy, kernel):
    """The constant turn of d's tone holds nothing itself; the retune before
    it holds d, also where the other tone's changes come between them (an
    earlier version of this change started the wait at 0, before the answer
    at 248, and in the loop started round 2's wait before its answer)."""
    cs = pulse.ControlSystem(links={"estimator": Link(fixed_ns=4)})
    events, _ = _timeline(_lower(kernel, (Q, OTHER), cs, policy))
    answers = [start for kind, _, start, _ in events if kind == "answer"]
    waits = [start for kind, line, start, _ in events if kind == "wait" and line == 0]
    assert answers and len(answers) == len(waits), events
    assert all(wait_at >= answer for answer, wait_at in zip(answers, waits, strict=True)), (
        answers,
        waits,
    )


@pulse.kernel
def retuned_before_the_line_is_fetched(q, other):
    d, r = get_drive_line(q), get_readout_line(q)
    a = detuning.submit([readout(r, square(40, 0.05))]).result()
    shift_frequency(d.tone, a)
    o = get_drive_line(other)
    shift_frequency(d.tone, a)
    wait(o, SETTLE)
    drive(o, square(32, 0.1), tone=d.tone)


@pytest.mark.parametrize("policy", POLICIES)
def test_a_retune_before_the_playing_line_is_fetched_leaves_the_hold_to_the_next(policy):
    """The line that plays d's tone is fetched between two retunes by the
    answer: the second holds it, and its wait settles from the answer on (an
    earlier version of this change started it at 0 or 48, before the answer
    at 248)."""
    cs = pulse.ControlSystem(links={"estimator": Link(fixed_ns=4)})
    _settles_after(_lower(retuned_before_the_line_is_fetched, (Q, OTHER), cs, policy), _answer_in)


def retune_in_rounds_then_settle(q):
    """Four rounds retune d's tone by an answer; d is not carried by the
    loop, and settles after it."""
    d, r = get_drive_line(q), get_readout_line(q)
    drive(d, square(32, 0.1))
    for _ in range(4):
        shift_frequency(d.tone, detuning.submit([readout(r, square(40, 0.05))]).result())
    wait(d, 50)
    drive(d, square(32, 0.1))


@pulse.kernel(unroll_threshold=0)
def rounds_then_settle_kept(q):
    retune_in_rounds_then_settle(q)


@pulse.kernel(unroll_threshold=100)
def rounds_then_settle_written_out(q):
    retune_in_rounds_then_settle(q)


def _feedback_system():
    return pulse.ControlSystem(
        controllers=[pulse.Controller(feedback_latency_cycles=100)],
        links={"estimator": Link(fixed_ns=4)},
    )


def test_stated_period_retune_crosses_after_two_rounds():
    """Two answers precede the end of the drive. The other four come later."""

    def lower(length, stated):
        @pulse.kernel(unroll_threshold=0)
        def retune(q):
            d, r = get_drive_line(q), get_readout_line(q)
            drive(d, square(length, 0.1))
            for _ in range(6):
                if stated:
                    pulse.round_period(40)
                m = readout(r, square(40, 0.05))
                shift_frequency(d.tone, detuning.submit([m]).result())
            wait(d, 50)
            drive(d, square(32, 0.1))

        return _lower(retune, (Q,), _feedback_system(), "asap")

    # A shorter drive leaves the line free before any answer arrives.
    events, regular = _timeline(lower(320, True))
    answers = [at for kind, _, at, _ in events if kind == "answer"]
    assert answers == [348, 388, 428, 468, 508, 548]
    assert [at for line, at in regular if line == 0] == answers

    # Without a stated period the scheduler can split at the crossing.
    _, split = _timeline(lower(400, False))
    assert [at for line, at in split if line == 0] == [400, 400, 428, 468, 508, 548]
    with pytest.raises(pulse.CompilationError, match="period of 40 cycles.*shift_frequency") as exc:
        lower(400, True)
    assert "cannot repeat at that period" in str(exc.value)
    assert "first round" not in str(exc.value)


def _rounds_rows(policy):
    """Answers, waits, drives and tone changes of the kept and written-out
    rounds under `policy`."""
    rows = {}
    for name, kernel in (
        ("kept", rounds_then_settle_kept),
        ("written_out", rounds_then_settle_written_out),
    ):
        events, changes = _timeline(_lower(kernel, (Q,), _feedback_system(), policy))
        rows[name] = (
            [start for kind, _, start, _ in events if kind == "answer"],
            [(start, end) for kind, _, start, end in events if kind == "wait"],
            [start for kind, _, start, _ in events if kind == "drive"],
            [at for _, at in changes],
        )
    return rows


@pytest.mark.parametrize("policy", POLICIES)
def test_kept_rounds_retune_where_the_rounds_written_out_do_and_after_each_answer(policy):
    """Under alap all four answers are in at 468, and the rounds written out
    retune there; an earlier version of this change made the kept loop's
    retunes at 0, 40, 80 and 120, where the tone was free, before the
    answers (and under alap_rcp skipping rounds placed them otherwise than
    walking them)."""
    rows = _rounds_rows(policy)
    answers, waits, _, changes = rows["kept"]
    assert rows["kept"] == rows["written_out"]
    assert len(changes) == len(answers) == 4
    assert all(at >= answer for at, answer in zip(changes, answers, strict=True)), rows
    assert all(start >= max(answers) for start, _ in waits), rows


@pytest.mark.parametrize("policy", POLICIES)
def test_kept_rounds_retune_alike_skipped_and_walked(policy):
    # One walked child per policy: all four in one took up to 27 minutes
    # under the sanitizers, and CI can shard the policies.
    path = os.pathsep.join(p for p in sys.path if p)
    run = subprocess.run(
        [sys.executable, __file__, json.dumps([policy])],
        env=dict(os.environ, PYTHONPATH=path, CUDAQ_PULSE_TEST_WALK_LOOPS="1"),
        capture_output=True,
        text=True,
        check=True,
        timeout=1800 if under_sanitizers() else 600,
        cwd=Path(__file__).parent.parent,
    )
    walked = json.loads(run.stdout)
    skipped = {
        policy: (
            _rounds_rows(policy),
            _nest_rows(policy),
            _long_rows(policy),
            _phase_rows(policy),
            _several_rows(policy),
        )
    }
    assert json.loads(json.dumps(skipped)) == walked


def answer_nest_round(q):
    """d plays, then three inner rounds retune its tone by an answer each, d
    not carried by them; d settles and plays again."""
    d, r = get_drive_line(q), get_readout_line(q)
    drive(d, square(32, 0.1))
    for _ in range(3):
        shift_frequency(d.tone, detuning.submit([readout(r, square(40, 0.05))]).result())
    wait(d, 50)
    drive(d, square(32, 0.1))


@pulse.kernel(unroll_threshold=0)
def answer_nest_kept(q):
    for _ in range(3):
        answer_nest_round(q)


@pulse.kernel(unroll_threshold=1000)
def answer_nest_written_out(q):
    for _ in range(3):
        answer_nest_round(q)


def carried_nest_round(q, other):
    """Another qudit's line plays, then three inner rounds retune d's tone
    by an answer each; d, carried by the outer rounds alone, settles and
    plays after them."""
    d, r, o = get_drive_line(q), get_readout_line(q), get_drive_line(other)
    drive(o, square(32, 0.1))
    for _ in range(3):
        shift_frequency(d.tone, detuning.submit([readout(r, square(40, 0.05))]).result())
    wait(d, 50)
    drive(d, square(32, 0.1))


@pulse.kernel(unroll_threshold=0)
def carried_nest_kept(q, other):
    for _ in range(3):
        carried_nest_round(q, other)


@pulse.kernel(unroll_threshold=1000)
def carried_nest_written_out(q, other):
    for _ in range(3):
        carried_nest_round(q, other)


def _nest_rows(policy):
    """For the nests whose inner rounds retune d's tone by an outcome (3x3)
    or by an answer: the values' times (outcome usable or answer in), the
    waits, the line-0 drives and waits, the tone changes and the end, kept
    and written out, under `policy`."""
    rows = {}
    for nest, kept, written_out, arguments in (
        ("outcome", nest_3x3_kept, nest_3x3_written_out, (Q,)),
        ("answer", answer_nest_kept, answer_nest_written_out, (Q,)),
        ("carried", carried_nest_kept, carried_nest_written_out, (Q, OTHER)),
    ):
        for name, kernel in (("kept", kept), ("written_out", written_out)):
            events, changes = _timeline(_lower(kernel, arguments, _feedback_system(), policy))
            if nest == "outcome":
                values = sorted(e + 100 for kind, line, _, e in events if kind == "readout")
            else:
                values = sorted(s for kind, _, s, _ in events if kind == "answer")
            rows[f"{nest}/{name}"] = (
                values,
                [(s, e) for kind, _, s, e in events if kind == "wait"],
                [(s, e) for kind, line, s, e in events if line == 0 and kind in ("drive", "wait")],
                [at for line, at in changes if line == 0],
                max(e for *_, e in events),
            )
    return rows


@pytest.mark.parametrize("policy", POLICIES)
def test_a_kept_nest_whose_values_come_in_round_by_round_retunes_where_written(policy):
    """In each outer round the line is free at one time and the inner
    rounds' answers come in 40 cycles apart: earlier than the line is free
    in some rounds and later in others, which no start and period of a kept
    loop gives. A tone change there is written out, so each is made where
    its answer is in, or where the line is free if that is later, as the
    rounds written out make it, and before the next pulse on its line (an
    earlier version of this change made the kept nest's changes before the
    drive of their round, or else all at the drive after the loop). Each
    phase shift by an outcome is made once its outcome is usable and while
    no pulse plays on the line."""
    rows = _nest_rows(policy)
    for nest, written in (("outcome", False), ("answer", True), ("carried", True)):
        kept, written_out = rows[f"{nest}/kept"], rows[f"{nest}/written_out"]
        if not written:
            assert (kept[0], kept[1], kept[4]) == (written_out[0], written_out[1], written_out[4])
            values, _, line_ops, made, _ = kept
            for at, value in zip(sorted(made), values, strict=True):
                assert at >= value, (nest, at, value)
                assert not any(s < at < e for s, e in line_ops), (nest, at, line_ops)
            continue
        # The export joins drives that meet when written out: their ends
        # are compared through the changes and waits.
        assert (kept[0], kept[1], kept[3], kept[4]) == (
            written_out[0],
            written_out[1],
            written_out[3],
            written_out[4],
        ), (nest, kept, written_out)
        values, _, line_ops, made, _ = written_out
        assert len(made) == len(values) == 9, (nest, written_out)
        for at, value in zip(sorted(made), values, strict=True):
            assert at >= value, (nest, at, value)
            assert at == value or any(e == at for _, e in line_ops), (nest, at, value, line_ops)
            assert not any(s < at < e for s, e in line_ops), (nest, at, line_ops)


# Loops longer than the 1024 rounds an inner crossing loop is written out
# to. Each round the drive line plays 2000 cycles and then waits for another
# line's 5000-cycle drive, while the readout line reads and waits 5001 (or 4999)
# cycles: the answer, one cycle later (or earlier) each round, comes in
# before the drive line is free in some rounds and after it in others, and
# always before the drive line's next drive.
@pulse.classical(max_latency_ns=250)
def slipping_detuning(bits: pulse.Bits) -> float:
    return 1.0e5 * bits[0]


def slipping_round(q, other, read_cycles):
    d, r, o = get_drive_line(q), get_readout_line(q), get_drive_line(other)
    drive(d, square(2000, 0.01))
    m = readout(r, square(100, 0.05))
    wait(r, read_cycles - 100)
    shift_frequency(d.tone, slipping_detuning.submit([m]).result())
    drive(o, square(5000, 0.01))
    sync(d, o)


def slipping(rounds, around=1, unroll_threshold=0):
    """*around* loops of *rounds* slipping rounds whose answers come in one
    cycle later each round: in the first 1399 rounds before the line is
    free, after it from then on."""

    @pulse.kernel(unroll_threshold=unroll_threshold)
    def kernel(q, other):
        for _ in range(around):
            for _ in range(rounds):
                slipping_round(q, other, 5001)

    return kernel


def zigzag(rounds, around, unroll_threshold=0):
    """*around* loops of *rounds* rounds whose answers come in one cycle
    earlier each round, and each loop's 1101 cycles later than the last
    one's: they cross the line's free time at another round of each loop."""

    @pulse.kernel(unroll_threshold=unroll_threshold)
    def kernel(q, other):
        r = get_readout_line(q)
        wait(r, 1950)
        for _ in range(around):
            for _ in range(rounds):
                slipping_round(q, other, 4999)
            wait(r, 1101)

    return kernel


LONG = {
    # One loop of 4000: split where the answers cross (1399 rounds, then
    # 2601), each part kept.
    "split": (lambda u: slipping(4000, unroll_threshold=u), 1399),
    # 1100 rounds of a block of 2: the block written out, the loop of
    # blocks taken apart where the answers cross.
    "blocks": (lambda u: slipping(2, 1100, unroll_threshold=u), 1399),
    # 3 rounds of 1100 whose answers cross at another round of each: the 3
    # written out, each 1100 split where its answers cross.
    "zigzag": (lambda u: zigzag(1100, 3, unroll_threshold=u), 552),
}


def _long_rows(policy):
    """For each of LONG, kept and written out under `policy`: the answers,
    the waits, the retunes (all of the drive line's tone) and the end."""
    rows = {}
    for name, (kernel, _) in LONG.items():
        for form, threshold in (("kept", 0), ("written_out", 10**7)):
            scheduled = pulse.compile(kernel(threshold), quantum_system=QS, schedule=policy).lower(
                Q, OTHER
            )
            events, changes = _timeline(scheduled)
            rows[f"{name}/{form}"] = (
                [s for kind, _, s, _ in events if kind == "answer"],
                [(s, e) for kind, _, s, e in events if kind == "wait"],
                [at for _, at in changes],
                max(e for *_, e in events),
            )
    return rows


@pytest.mark.parametrize("policy", POLICIES)
def test_a_long_loop_whose_retunes_cross_keeps_blocks_that_retune_where_written(policy):
    """A crossing loop is not written out: it is split where the answers
    cross the line's free time, each part kept, a short loop inside written
    out where it crosses at another round of each outer round. Kept, each
    retune is made where the loop written out makes it (an earlier version
    of this change kept such a loop over 1024 rounds as it was, every
    retune at the round's last answer: cycle 19999600 for the first, where
    it is made at 2000)."""
    rows = _long_rows(policy)
    for name, (_, crossed) in LONG.items():
        kept, written_out = rows[f"{name}/kept"], rows[f"{name}/written_out"]
        assert kept == written_out, name
        answers, _, made, _ = written_out
        assert len(made) == len(answers)
        at_answer = [at == answer for at, answer in zip(made, answers, strict=True)]
        if policy in ("asap", "rcp"):
            # Where the answers first cross the line's free time.
            assert at_answer.index(not at_answer[0]) == crossed, name


def test_a_long_loop_whose_retunes_cross_in_two_long_loops_is_refused():
    """1100 loops of 1100 rounds whose answers cross the line's free time at
    another round of each: no block of at most 1024 rounds repeats with
    every retune at one start and period, so the kernel is refused rather
    than compiled with a retune made elsewhere than written, at the kernel
    line of the retune."""
    with pytest.raises(pulse.CompilationError) as refused:
        pulse.compile(zigzag(1100, 1100), quantum_system=QS, schedule="asap").lower(Q, OTHER)
    lines, first = inspect.getsourcelines(slipping_round)
    retune = first + next(i for i, text in enumerate(lines) if "shift_frequency(" in text)
    [problem] = refused.value.problems
    assert (problem.file, problem.line) == (__file__, retune)
    text = str(refused.value)
    assert f"{__file__}:{retune}: the shift_frequency of an answer of 'slipping_detuning' " in text
    assert "in a loop of 1100 rounds in a loop of 1100 rounds" in text
    assert "no block of at most 1024 rounds repeats" in text
    assert "shorten the loop or restructure it" in text


# A phase change made once its answer is in is made, as a frequency change
# is, no later than the next pulse on its line: a kept loop whose answers
# cross the line's free time between rounds is written out, split where they
# cross, or refused, as for a frequency change (an earlier version of this
# change kept such a loop of phase changes as it was, every change at the
# round's last answer: cycle 27001 for each of 6 rounds, past the drives at
# 5000, 10000, ... that the changes come before as written).
def slipping_phase_round(q, other):
    d, r, o = get_drive_line(q), get_readout_line(q), get_drive_line(other)
    drive(d, square(2000, 0.01))
    m = readout(r, square(100, 0.05))
    wait(r, 5001 - 100)
    shift_phase(d.tone, slipping_detuning.submit([m]).result())
    drive(o, square(5000, 0.01))
    sync(d, o)


slipping_phase_call = pulse.kernel(slipping_phase_round)


def slipping_phase(rounds, before, unroll_threshold=0, called=False):
    """*rounds* slipping rounds of phase changes, the readout line *before*
    cycles late: the answers cross the drive line's free time at round
    1399 - *before*."""

    @pulse.kernel(unroll_threshold=unroll_threshold)
    def kernel(q, other):
        wait(get_readout_line(q), before)
        for _ in range(rounds):
            if called:
                slipping_phase_call(q, other)
            else:
                slipping_phase_round(q, other)

    return kernel


PHASES = {
    # 6 rounds that cross at round 4: written out.
    "short": lambda u: slipping_phase(6, 1395, u),
    # The same, the round a kernel the loop calls.
    "called": lambda u: slipping_phase(6, 1395, u, called=True),
    # 1500 rounds that cross at round 1399: split there.
    "long": lambda u: slipping_phase(1500, 0, u),
}


def _phase_rows(policy):
    """For each of PHASES, kept and written out under `policy`: the
    answers, the drive line's drives and its phase changes."""
    rows = {}
    for name, kernel in PHASES.items():
        for form, threshold in (("kept", 0), ("written_out", 10**7)):
            events, changes = _timeline(_lower(kernel(threshold), (Q, OTHER), None, policy))
            [line] = {line for line, _ in changes}
            rows[f"{name}/{form}"] = (
                [s for kind, _, s, _ in events if kind == "answer"],
                [(s, e) for kind, at, s, e in events if kind == "drive" and at == line],
                [at for _, at in changes],
            )
    return rows


@pytest.mark.parametrize("policy", POLICIES)
def test_a_kept_loop_makes_each_phase_change_after_its_answer_and_before_the_next_drive(policy):
    """Kept, each round's phase change is made where the loop written out
    makes it: once its answer is in, and no later than the next drive on
    its line."""
    rows = _phase_rows(policy)
    for name in PHASES:
        kept, written_out = rows[f"{name}/kept"], rows[f"{name}/written_out"]
        assert kept == written_out, name
        answers, drives, made = kept
        assert len(made) == len(answers) == len(drives), name
        for i, (at, answer) in enumerate(zip(made, answers, strict=True)):
            assert at >= answer, (name, i, at, answer)
            if i + 1 < len(drives):
                assert at <= drives[i + 1][0], (name, i, at, drives[i + 1])


# Several retunes in one round, each on its own qudit's drive line, whose
# answers cross that line's free time at a round of their own: the loop is
# reshaped once for each, and no more than 1024 rounds are written out.
SEVERAL = ("D2", "D3", "D4", "D5", "D6", "D7", "D8", "D9", "Z1")


def several_round(qs, other):
    o = get_drive_line(other)
    for q in qs:
        d, r = get_drive_line(q), get_readout_line(q)
        drive(d, square(2000, 0.01))
        m = readout(r, square(100, 0.05))
        wait(r, 5001 - 100)
        shift_frequency(d.tone, slipping_detuning.submit([m]).result())
    drive(o, square(5000, 0.01))
    for q in qs:
        sync(get_drive_line(q), o)


def several(rounds, unroll_threshold=0):
    """*rounds* rounds of retunes on the lines of SEVERAL whose answers
    cross at rounds 1399, 1299, ..., 599."""

    @pulse.kernel(unroll_threshold=unroll_threshold)
    def kernel(other, *qs):
        for i, q in enumerate(qs):
            wait(get_readout_line(q), 100 * i)
        for _ in range(rounds):
            several_round(qs, other)

    return kernel


def _several_rows(policy, rounds=1500):
    """Kept and written out under `policy`: by line, the answers' times are
    not told apart, so the retunes' times on each line and the end."""
    qs = [QS.qudit(name) for name in SEVERAL]
    rows = {}
    for form, threshold in (("kept", 0), ("written_out", 10**7)):
        events, changes = _timeline(_lower(several(rounds, threshold), (OTHER, *qs), None, policy))
        by_line: dict[int, list[int]] = {}
        for line, at in changes:
            by_line.setdefault(line, []).append(at)
        rows[form] = (
            {str(line): made for line, made in sorted(by_line.items())},
            [s for kind, _, s, _ in events if kind == "answer"],
            max(e for *_, e in events),
        )
    return rows


@pytest.mark.parametrize("policy", POLICIES)
def test_retunes_that_cross_at_several_rounds_of_one_loop_retune_where_written(policy):
    """Nine retunes whose answers cross at nine rounds of one loop of 1500:
    kept, each is made where the loop written out makes it."""
    rows = _several_rows(policy)
    kept, written_out = rows["kept"], rows["written_out"]
    assert kept == written_out
    made, answers, _ = kept
    assert len(made) == len(SEVERAL)
    assert sum(len(at) for at in made.values()) == len(answers)


_LONG_CHILD = """
import json, sys
import cudaq_pulse as pulse
from tests.test_value_chosen_tone_changes import (
    OTHER, Q, QS, slipping, slipping_phase
)
out = {{}}
for name, kernel, args in (
    ("split", slipping({many}), (Q, OTHER)),
    ("blocks", slipping(2, {many} // 2), (Q, OTHER)),
    ("phase", slipping_phase({many}, 0), (Q, OTHER)),
):
    for policy in {policies!r}:
        lowered = pulse.compile(kernel, quantum_system=QS, schedule=policy).lower(*args)
        out[f"{{name}}/{{policy}}"] = str(lowered.duration.exact_ns)
print(json.dumps(out))
"""


def test_long_loops_whose_retunes_cross_lower_in_bounded_memory():
    """10**6 slipping rounds, as one loop, as 5 * 10**5 blocks of 2, and of
    phase changes, lower within the bounds the 10**6-round answer loops
    keep (150 MB)."""
    from tests import _child

    code = _child.limits(60, 150) + _LONG_CHILD.format(many=10**6, policies=POLICIES)
    root = Path(__file__).parent.parent
    run = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        cwd=root,
        env=dict(os.environ, PYTHONPATH=os.pathsep.join(p for p in sys.path if p)),
        timeout=240,
    )
    assert run.returncode == 0, run.stderr[-2000:]
    durations = json.loads(run.stdout.splitlines()[-1])
    assert len(durations) == 3 * len(POLICIES)


_SEVERAL_CHILD = """
import json, resource, sys
import cudaq_pulse as pulse
from tests.test_value_chosen_tone_changes import OTHER, QS, SEVERAL, several
qs = [QS.qudit(name) for name in SEVERAL]
out = {{}}
for policy in ("asap", "alap", "rcp"):
    lowered = pulse.compile(several({many}), quantum_system=QS, schedule=policy).lower(OTHER, *qs)
    out[policy] = str(lowered.duration.exact_ns)
peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
out["peak_mb"] = peak / 2**20 if sys.platform == "darwin" else peak / 2**10
print(json.dumps(out))
"""


def test_retunes_that_cross_at_several_rounds_lower_in_bounded_memory():
    """The nine retunes that cross at nine rounds take as much memory over
    10**6 rounds as over 10**4: each reshaping splits the loop, and no more
    than 1024 rounds are written out. Under alap_rcp the round's nine drives,
    played one at a time, are written out with or without an answer, as on
    main, so that policy is not asked here."""
    from tests import _child

    peaks = []
    for many in (10**4, 10**6):
        code = _child.limits(60, 400) + _SEVERAL_CHILD.format(many=many)
        run = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            cwd=Path(__file__).parent.parent,
            env=dict(os.environ, PYTHONPATH=os.pathsep.join(p for p in sys.path if p)),
            timeout=240,
        )
        assert run.returncode == 0, run.stderr[-2000:]
        peaks.append(json.loads(run.stdout.splitlines()[-1])["peak_mb"])
    assert peaks[1] < peaks[0] + 30, peaks


# A nest of loops whose inner rounds' answers cross the line's drives at
# another round of each outer round: the inner loop is written out, and an
# outer one written out around it would copy those rounds once per round of
# its own. At most 4096 rounds are written out in all; past that the kernel
# is refused (an earlier version of this change crashed on a nest of 1, 2
# and 560 rounds, and wrote out all 2240 rounds of one of 2, 2 and 560).
def nested_slipping(sizes, unroll_threshold=0):
    """Loops of *sizes* rounds, outermost first, around zigzag rounds."""

    @pulse.kernel(unroll_threshold=unroll_threshold)
    def kernel(q, other):
        r = get_readout_line(q)
        wait(r, 1950)
        if len(sizes) == 3:
            for _ in range(sizes[0]):
                for _ in range(sizes[1]):
                    for _ in range(sizes[2]):
                        slipping_round(q, other, 4999)
        else:
            for _ in range(sizes[0]):
                for _ in range(sizes[1]):
                    slipping_round(q, other, 4999)

    return kernel


def _nested_outcome(sizes, policy, unroll_threshold=0):
    """The retunes' times, or the refusal's text."""
    try:
        scheduled = _lower(nested_slipping(sizes, unroll_threshold), (Q, OTHER), None, policy)
    except pulse.CompilationError as refused:
        return str(refused)
    return [at for _, at in _timeline(scheduled)[1]]


@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize("sizes", [(1, 2, 560), (2, 2, 560), (2, 560), (5, 1000)])
def test_a_nest_whose_retunes_cross_writes_out_at_most_4096_rounds_or_is_refused(sizes, policy):
    """Kept, a nest either makes each retune where the nest written out
    makes it or is refused for writing out more than 4096 rounds."""
    kept = _nested_outcome(sizes, policy)
    if isinstance(kept, str):
        assert "no block of at most 1024 rounds repeats" in kept, kept
        return
    rounds = 1
    for size in sizes:
        rounds *= size
    assert len(kept) == rounds
    assert kept == _nested_outcome(sizes, policy, 10**7)


@pytest.mark.parametrize("policy", ["asap", "rcp"])
@pytest.mark.parametrize("sizes", [(2, 16, 32), (2, 3, 341), (2, 40, 40), (3, 20, 60)])
def test_a_small_nest_whose_retunes_cross_lowers_as_written(sizes, policy):
    """Nests of 1024 to 3600 rounds in all lower, each retune where the nest
    written out makes it (an earlier version of this change counted a round
    written out again at every level it was copied through and refused
    them)."""
    kept = _nested_outcome(sizes, policy)
    assert not isinstance(kept, str), kept
    assert kept == _nested_outcome(sizes, policy, 10**7)


# Three qudits, rounds in a nest of 4 and 6: a change to another qudit's
# tone e by an answer, then a third line g's change and drive, and syncs of
# each drive line with e and g. Where e is free in a round of the inner
# loop comes from the round of the outer loop before: kept, each change is
# made where the nest written out makes it (an earlier version of this
# change made those of the outer loop's later rounds at their answers,
# before or inside e's drive of the round before under rcp).
@pulse.classical(max_latency_ns=100)
def three_phase(bits: pulse.Bits) -> float:
    return 0.3 * bits[0]


@pulse.classical(max_latency_ns=250)
def three_frequency(bits: pulse.Bits) -> float:
    return 5.0e9 + 1.0e5 * bits[0]


THREE = ("X1", "D2", "D3")


def three_round(qs, other):
    e = get_drive_line(other)
    d0, r0 = get_drive_line(qs[0]), get_readout_line(qs[0])
    drive(d0, square(1700, 0.01))
    m0 = readout(r0, square(100, 0.05))
    wait(r0, 4903)
    set_phase(d0.tone, three_phase.submit([m0]).result())
    shift_phase(e.tone, three_phase.submit([m0]).result())
    d1, r1 = get_drive_line(qs[1]), get_readout_line(qs[1])
    drive(d1, square(1881, 0.01))
    m1 = readout(r1, square(100, 0.05))
    wait(r1, 4899)
    set_phase(d1.tone, three_phase.submit([m1]).result())
    shift_phase(d1.tone, three_phase.submit([m1]).result())
    wait(d1, 180)
    d2, r2 = get_drive_line(qs[2]), get_readout_line(qs[2])
    drive(d2, square(2305, 0.01))
    m2 = readout(r2, square(100, 0.05))
    wait(r2, 4901)
    set_frequency(d2.tone, three_frequency.submit([m2]).result())
    drive(e, square(5000, 0.01))
    g = get_drive_line(QS.qudit("Z1"))
    shift_phase(g.tone, 0.2)
    drive(g, square(5015, 0.01))
    sync(d0, e, g)
    sync(d1, e, g)
    sync(d2, e, g)


def three_nest(unroll_threshold=0):
    @pulse.kernel(unroll_threshold=unroll_threshold)
    def kernel(other, *qs):
        for q, before in zip(qs, (1082, 1287, 1705), strict=True):
            wait(get_readout_line(q), before)
        for _ in range(4):
            for _ in range(6):
                three_round(qs, other)
            wait(get_readout_line(qs[0]), 1121)
        for q in qs:
            drive(get_drive_line(q), square(32, 0.01))

    return kernel


@pytest.mark.parametrize("policy", POLICIES)
def test_a_nest_changing_another_qudits_tone_with_three_lines_synced_changes_where_written(
    policy,
):
    qs = [QS.qudit(name) for name in THREE]
    rows = []
    for threshold in (0, 10**7):
        events, changes = _timeline(_lower(three_nest(threshold), (OTHER, *qs), None, policy))
        drives = {}
        for kind, line, start, end in events:
            if kind == "drive":
                drives.setdefault(line, []).append((start, end))
        inside = [
            (line, at)
            for line, at in changes
            if any(start < at < end for start, end in drives.get(line, []))
        ]
        assert not inside, inside
        rows.append(changes)
    assert rows[0] == rows[1]


_NEST_CHILD = """
import json, resource, sys
import cudaq_pulse as pulse
from tests.test_value_chosen_tone_changes import OTHER, Q, QS, nested_slipping
out = {}
for policy in ("asap", "rcp"):
    try:
        pulse.compile(nested_slipping((2, 1000, 1000)), quantum_system=QS, schedule=policy).lower(
            Q, OTHER
        ).duration
        out[policy] = "compiled"
    except pulse.CompilationError as refused:
        out[policy] = "refused" if "1024 rounds" in str(refused) else str(refused)
print(json.dumps(out))
"""


def test_a_nest_of_a_million_crossing_rounds_lowers_or_is_refused_in_bounded_memory():
    """2 * 1000 * 1000 rounds whose answers cross at another round of each
    inner loop: compiled or refused, with no more than 4096 rounds written
    out, within the bounds the 10**6-round answer loops keep (150 MB; an
    earlier version of this change wrote out past 2.4 GB)."""
    from tests import _child

    run = subprocess.run(
        [sys.executable, "-c", _child.limits(60, 150) + _NEST_CHILD],
        capture_output=True,
        text=True,
        cwd=Path(__file__).parent.parent,
        env=dict(os.environ, PYTHONPATH=os.pathsep.join(p for p in sys.path if p)),
        timeout=240,
    )
    assert run.returncode == 0, run.stderr[-2000:]
    outcomes = json.loads(run.stdout.splitlines()[-1])
    assert set(outcomes.values()) <= {"compiled", "refused"}, outcomes


# Two rounds whose change, to the tone of another qudit's line, comes in a
# cycle before that line's drive of the round before ends in the second
# round: kept, it is made where the rounds written out make it, as that
# drive ends (an earlier version of this change made it a cycle earlier,
# inside the drive, in the one round left of the loop).
@pulse.classical(max_latency_ns=100)
def other_line_value(bits: pulse.Bits) -> float:
    return 0.3 * bits[0]


def other_line_round(q, other, op):
    o = get_drive_line(other)
    d, r = get_drive_line(q), get_readout_line(q)
    drive(d, square(1996, 0.01))
    m = readout(r, square(100, 0.05))
    wait(r, 4899)
    op(o.tone, other_line_value.submit([m]).result())
    drive(o, square(5000, 0.01))
    sync(d, o)


def other_line(op, unroll_threshold=0):
    @pulse.kernel(unroll_threshold=unroll_threshold)
    def kernel(q, other):
        wait(get_readout_line(q), 1395)
        for _ in range(2):
            other_line_round(q, other, op)
        drive(get_drive_line(q), square(32, 0.01))

    return kernel


@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize("op", [shift_phase, shift_frequency], ids=["phase", "frequency"])
def test_two_rounds_changing_another_lines_tone_make_each_change_where_written(op, policy):
    rows = []
    for threshold in (0, 10**7):
        events, changes = _timeline(_lower(other_line(op, threshold), (Q, OTHER), None, policy))
        [line] = {line for line, _ in changes}
        drives = [(s, e) for kind, at, s, e in events if kind == "drive" and at == line]
        made = [at for _, at in changes]
        assert not any(s < at < e for at in made for s, e in drives), (made, drives)
        rows.append(made)
    assert rows[0] == rows[1]


# A settling wait after a change by an answer, with nothing driving the tone
# after it: the wait starts once the change is made, kept or written out (an
# earlier version of this change ran it 32 to 232 with the change at 541).
def settle_at_the_end(rounds, unroll_threshold=0):
    @pulse.kernel(unroll_threshold=unroll_threshold)
    def kernel(q):
        d, r = get_drive_line(q), get_readout_line(q)
        for _ in range(rounds):
            drive(d, square(32, 0.1))
            m = readout(r, square(40, 0.05))
            shift_frequency(d.tone, slipping_detuning.submit([m]).result())
            wait(d, 200)

    return kernel


@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize("rounds", [1, 40])
def test_a_settling_wait_with_nothing_after_it_starts_at_the_change(rounds, policy):
    rows = []
    for threshold in (0, 10**7):
        events, changes = _timeline(
            _lower(settle_at_the_end(rounds, threshold), (Q,), None, policy)
        )
        waits = [(s, e) for kind, _, s, e in events if kind == "wait" and e - s == 200]
        made = [at for _, at in changes]
        assert len(waits) == len(made) == rounds
        assert all(s >= at for (s, _), at in zip(waits, made, strict=True)), (waits, made)
        rows.append((waits, made))
    assert rows[0] == rows[1]


@pulse.kernel
def retuned_then_line_fetched(q, other):
    d, r = get_drive_line(q), get_readout_line(q)
    shift_frequency(d.tone, detuning.submit([readout(r, square(40, 0.05))]).result())
    o = get_drive_line(other)
    wait(o, SETTLE)
    drive(o, square(32, 0.1), tone=d.tone)


@pulse.kernel
def retuned_then_line_fetched_in_an_arm(q, other):
    d, r = get_drive_line(q), get_readout_line(q)
    shift_frequency(d.tone, detuning.submit([readout(r, square(40, 0.05))]).result())
    if readout(r, square(40, 0.05)):
        o = get_drive_line(other)
        wait(o, SETTLE)
        drive(o, square(32, 0.1), tone=d.tone)


@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize(
    "kernel",
    [retuned_then_line_fetched, retuned_then_line_fetched_in_an_arm],
    ids=["after", "in_an_arm"],
)
def test_a_line_fetched_after_the_retune_is_held_from_its_fetch(policy, kernel):
    """The line that plays d's tone is fetched only after the retune, with
    no change after it: its wait settles from the answer on (an earlier
    version of this change started it at 0 or 148, before the answer at
    348)."""
    events, changes = _timeline(_lower(kernel, (Q, OTHER), _feedback_system(), policy))
    answer = _answer_in(events)
    [(start, end)] = [(s, e) for kind, _, s, e in events if kind == "wait"]
    assert start >= answer, events
    assert changes and all(answer <= at <= start for _, at in changes), (changes, events)


if __name__ == "__main__":
    policies = json.loads(sys.argv[1])
    print(
        json.dumps(
            {
                policy: (
                    _rounds_rows(policy),
                    _nest_rows(policy),
                    _long_rows(policy),
                    _phase_rows(policy),
                    _several_rows(policy),
                )
                for policy in policies
            }
        )
    )
