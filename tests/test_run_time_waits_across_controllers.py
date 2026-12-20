# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A wait whose end only a run tells (an answer taken when it comes, a wait
whose length is an answer) on one controller, and what another controller
plays after it: that controller starts once it can know the wait ended, by
the waiting controller's ``peer_latency_cycles`` and both start
uncertainties, and a controller that states no peer latency is refused."""

from __future__ import annotations

import json

import cudaq_pulse as pulse
import pytest
from cudaq_pulse.classical import Link

from tests._handles import ladder_target

# The tests marked level0 run on every pull request: the refusal, the
# distance under each schedule, and a test of most later fixes. The rest
# run at level 1.


@pulse.classical(max_latency_ns=200, link="decoder", latency_mode="blocking")
def when_it_comes(m: pulse.Length[pulse.Bits, 1]) -> pulse.Length[pulse.Bits, 1]:
    return [m[0]]


@pulse.classical(max_latency_ns=200, link="decoder", latency_mode="blocking")
def go(x: float) -> pulse.Length[pulse.Bits, 1]:
    return [1]


@pulse.classical(max_latency_ns=200, link="decoder")
def flagged(m: pulse.Length[pulse.Bits, 1]) -> pulse.Length[pulse.Bits, 1]:
    return [m[0]]


@pulse.classical(max_latency_ns=200, link="decoder")
def length(m: pulse.Length[pulse.Bits, 1]) -> float:
    return 0.1


def _device(per_controller: bool, slots: int = 1, system=None, **controller):
    """Two controllers on one reference clock, qudits 0 and 1 on the first
    and 2 and 3 on the second; *controller* is given to both, *system* to
    the control system."""
    made = pulse.ControlSystem(
        controllers=[
            pulse.Controller(drive_lines=[0, 1], readout_lines=[0, 1], **controller),
            pulse.Controller(drive_lines=[2, 3], readout_lines=[2, 3], **controller),
        ],
        links={"decoder": Link(fixed_ns=10, slots=slots, per_controller=per_controller)},
        reference_clock_ghz=0.25,
        **(system or {}),
    )
    return ladder_target(4, control_system=made)


# A latency of 5 cycles, and 3 of start uncertainty on each controller: 11.
_SLOW = {"peer_latency_cycles": 5, "clock_skew_cycles": 3, "alignment_tolerance_cycles": 3}
SCHEDULES = ["asap", "alap", "rcp", "alap_rcp"]


def _waiting(kind: str, unroll_threshold: int = 10**6, rounds: int = 1):
    """A run-time wait of *kind* on the first controller, a sync of its
    drive line with the second controller's, and a drive on each."""

    @pulse.kernel(unroll_threshold=unroll_threshold)
    def waiting(a, b):
        ra = get_readout_line(a)
        da = get_drive_line(a)
        db = get_drive_line(b)
        for _ in range(rounds):
            m = readout(ra, square(40, 0.1))
            if kind == "answer taken when it comes":
                if when_it_comes.submit([m]).result()[0]:
                    drive(da, square(8, 0.1))
            elif kind == "answer taken with a timeout":
                if flagged.submit([m]).result(timeout=400.0)[0]:
                    drive(da, square(8, 0.1))
            else:
                wait(da, 100.0 * length.submit([m]).result(), bounds=(0, 100))
                drive(da, square(8, 0.1))
            sync(da, db)
            drive(db, square(8, 0.1))

    return waiting


def _lower(kernel, qpu, schedule="asap", qudits=(0, 2)):
    return pulse.compile(kernel, quantum_system=qpu, schedule=schedule).lower(
        *(qpu.qudits[i] for i in qudits)
    )


def _least_distance(lowered, lines, waits=("answer", "wait")) -> int:
    """The least distance from a run-time wait's end to a pulse on *lines*
    that starts no earlier."""
    ends = [e.start_cycles + e.duration_cycles for e in lowered.schedule if e.kind in waits]
    starts = [e.start_cycles for e in lowered.schedule if e.kind == "drive" and e.line in lines]
    return min(start - end for start in starts for end in ends if start >= end)


def _starts(lowered, kind: str) -> list[int]:
    return [e.start_cycles for e in lowered.schedule if e.kind == kind]


RUN_TIME = ["answer taken when it comes", "wait whose length is an answer"]


@pytest.mark.parametrize("per_controller", [False, True])
@pytest.mark.parametrize("kind", RUN_TIME)
@pytest.mark.level0
def test_a_controller_that_states_no_peer_latency_is_refused(kind, per_controller):
    with pytest.raises(pulse.CompilationError) as refused:
        _lower(_waiting(kind), _device(per_controller))
    assert refused.value.code is pulse.ErrorCode.CONTROL_SYSTEM
    text = str(refused.value)
    assert text.startswith(
        "waiting(): controllers[1] plays after a wait on controllers[0] whose end only a run "
        "tells ("
    )
    if kind == "answer taken when it comes":
        assert "(the answer of 'when_it_comes' taken when it comes, placed at cycle 460)" in text
    else:
        assert "(a wait whose length is computed, placed to end at cycle 460)" in text
    assert text.endswith(
        "and controllers[0] states no peer_latency_cycles to controllers[1]; state it "
        "(Controller(peer_latency_cycles=...), 0 if controllers[1] learns the end at once), or "
        "keep its lines apart from the lines that wait: a sync, a value computed on them or a "
        "branch on the answer joins them here"
    )


@pytest.mark.parametrize("per_controller", [False, True])
@pytest.mark.parametrize("kind", RUN_TIME)
@pytest.mark.level0
def test_a_stated_peer_latency_of_none_adds_nothing(kind, per_controller):
    lowered = _lower(_waiting(kind), _device(per_controller, peer_latency_cycles=0))
    (first, second) = _starts(lowered, "drive")
    # The second controller's drive follows the first's with no gap.
    assert second == first + 8
    assert list(pulse.controller.check(lowered)) == []


# Level 0 holds each kind of wait under asap; the other schedules are at level 1.
@pytest.mark.parametrize(
    "schedule",
    [s if s == "asap" else pytest.param(s, marks=pytest.mark.level1) for s in SCHEDULES],
)
@pytest.mark.parametrize("per_controller", [False, True])
@pytest.mark.parametrize("kind", RUN_TIME)
@pytest.mark.level0
def test_the_other_controller_starts_once_it_can_know_the_wait_ended(
    kind, per_controller, schedule
):
    qpu = _device(
        per_controller, peer_latency_cycles=5, clock_skew_cycles=3, alignment_tolerance_cycles=3
    )
    lowered = _lower(_waiting(kind), qpu, schedule)
    (first, second) = _starts(lowered, "drive")
    ended = _starts(lowered, "answer" if kind == RUN_TIME[0] else "wait")[-1]
    # The peer latency and both controllers' start uncertainty after the
    # wait's end; the first controller's own drive waits for neither.
    assert second - ended >= 5 + 3 + 3
    if schedule == "asap":
        assert (first, second) == (ended, ended + 11)
    assert list(pulse.controller.check(lowered)) == []
    # The answer is due without a second controller's start uncertainty.
    (call,) = lowered.classical_report()
    assert call.due_cycles == 460


def test_a_peer_latency_within_the_slack_moves_nothing():
    qpu = _device(False, peer_latency_cycles=5)
    lowered = _lower(_waiting(RUN_TIME[0]), qpu)
    (first, second) = _starts(lowered, "drive")
    # The first controller's drive takes 8 cycles: the 5 fit before the sync.
    assert second == first + 8


@pytest.mark.parametrize(("peers", "stated"), [({2: 4}, True), ({1: 4}, False), ({}, False)])
def test_a_mapping_states_the_latency_to_the_controllers_it_names(peers, stated):
    # Three controllers: the first waits, the third plays after it.
    system = pulse.ControlSystem(
        controllers=[
            pulse.Controller(drive_lines=[0], readout_lines=[0], peer_latency_cycles=peers),
            pulse.Controller(drive_lines=[1], readout_lines=[1]),
            pulse.Controller(drive_lines=[2, 3], readout_lines=[2, 3]),
        ],
        links={"decoder": Link(fixed_ns=10, slots=1)},
        reference_clock_ghz=0.25,
    )
    qpu = ladder_target(4, control_system=system)
    waiter = system.controllers[0]
    if not peers:
        # A mapping that names no receiver states nothing, and shows nothing.
        assert waiter.peer_latency_cycles is None
        assert "peer_latency_cycles" not in waiter.as_dict()
        assert "peer_latency_cycles" not in qpu.as_dict()["control_system"]["controllers"][0]
    else:
        assert waiter.as_dict()["peer_latency_cycles"] == {str(k): v for k, v in peers.items()}
    if stated:
        lowered = _lower(_waiting(RUN_TIME[1]), qpu)
        (first, second) = _starts(lowered, "drive")
        assert second == first + 8
    else:
        # The error names the receiver the mapping leaves out.
        with pytest.raises(pulse.CompilationError) as refused:
            _lower(_waiting(RUN_TIME[1]), qpu)
        assert "controllers[0] states no peer_latency_cycles to controllers[2]" in str(
            refused.value
        )


def test_a_wait_that_no_other_controller_follows_needs_no_peer_latency():
    @pulse.kernel
    def alone(a, b):
        ra = get_readout_line(a)
        da = get_drive_line(a)
        db = get_drive_line(b)
        if when_it_comes.submit([readout(ra, square(40, 0.1))]).result()[0]:
            drive(da, square(8, 0.1))
        drive(db, square(8, 0.1))

    lowered = _lower(alone, _device(True))
    assert [c.controller for c in lowered.classical_report()] == [0]
    # The second controller's line does not wait: it plays from the start.
    assert _starts(lowered, "drive")[-1] == 0 or 0 in _starts(lowered, "drive")


@pytest.mark.parametrize("per_controller", [False, True])
def test_an_answer_taken_with_a_timeout_is_due_at_a_known_cycle(per_controller):
    # It is placed at the end of its timeout: nothing moves in a run, so no
    # controller has anything to learn and none needs a peer latency.
    lowered = _lower(_waiting("answer taken with a timeout"), _device(per_controller))
    (first, second) = _starts(lowered, "drive")
    assert second == first + 8
    assert [c.controller for c in lowered.classical_report()] == [0 if per_controller else None]


@pytest.mark.parametrize("kind", RUN_TIME)
def test_a_kept_loop_waits_as_the_loop_written_out_does(kind):
    qpu = _device(True, **_SLOW)
    kept = _lower(_waiting(kind, 0, rounds=3), qpu)
    written_out = _lower(_waiting(kind, 10**6, rounds=3), qpu)
    assert kept.schedule == written_out.schedule
    # In every round the second controller starts 11 cycles after the wait.
    assert _least_distance(kept, {2}) == 11
    assert [(c.controller, c.submit_cycles, c.due_cycles) for c in kept.classical_report()] == [
        (c.controller, c.submit_cycles, c.due_cycles) for c in written_out.classical_report()
    ]


@pytest.mark.parametrize("wait_before", [False, True])
@pytest.mark.parametrize("kind", RUN_TIME)
def test_what_follows_a_long_kept_loop_starts_after_its_last_wait_is_known(kind, wait_before):
    # The rounds past the first few are not placed one by one: the end of
    # the last round's wait moves with them.
    def looped(unroll_threshold: int):
        @pulse.kernel(unroll_threshold=unroll_threshold)
        def long(a, b):
            ra, da, db = get_readout_line(a), get_drive_line(a), get_drive_line(b)
            if wait_before:
                m = readout(ra, square(40, 0.1))
                wait(da, 100.0 * length.submit([m]).result(), bounds=(0, 100))
            for _ in range(40):
                m = readout(ra, square(40, 0.1))
                if kind == RUN_TIME[0]:
                    if when_it_comes.submit([m]).result()[0]:
                        drive(da, square(8, 0.1))
                else:
                    wait(da, 100.0 * length.submit([m]).result(), bounds=(0, 100))
            sync(da, db)
            drive(db, square(8, 0.1))

        return long

    qpu = _device(False, **_SLOW)
    kept, written_out = _lower(looped(0), qpu), _lower(looped(10**6), qpu)
    assert kept.schedule == written_out.schedule
    last = max(_starts(kept, "answer" if kind == RUN_TIME[0] else "wait"))
    # Line 2 is the second controller's drive line.
    (other,) = [e.start_cycles for e in kept.schedule if e.kind == "drive" and e.line == 2]
    assert other - last == 11


def test_a_stated_latency_is_listed_and_an_unstated_one_is_not():
    stated = pulse.Controller(drive_lines=[0], readout_lines=[0], peer_latency_cycles=0)
    unstated = pulse.Controller(drive_lines=[1], readout_lines=[1])
    assert unstated.peer_latency_cycles is None
    assert stated.as_dict()["peer_latency_cycles"] == 0
    assert "peer_latency_cycles" not in unstated.as_dict()


@pytest.mark.level0
def test_an_export_lists_a_latency_that_is_not_stated_as_the_0_an_outcome_counts():
    # The limits of an export list 0 for a controller that states none, as
    # for a stated 0: an outcome that crosses to the other controller
    # counts it as 0, and the exports of the two systems are the same,
    # byte for byte.
    @pulse.kernel
    def crossing(a, b):
        m = readout(get_readout_line(a), square(40, 0.1))
        if m:
            drive(get_drive_line(b), square(8, 0.1))

    exports = []
    for qpu in (_device(False), _device(False, peer_latency_cycles=0)):
        lowered = _lower(crossing, qpu)
        exports.append(
            [
                json.dumps(lowered.export_to_controller(rate, controller=index))
                for index in (0, 1)
                for rate in (None, 2 * qpu.clock_ghz)
            ]
        )
    assert exports[0] == exports[1]
    assert all('"peer_latency_cycles": 0' in text for text in exports[0])
    # One controller, in the structured format too.
    alone = pulse.ControlSystem(controllers=[pulse.Controller()])
    one = ladder_target(2, control_system=alone)

    @pulse.kernel
    def plain(a):
        drive(get_drive_line(a), square(8, 0.1))

    lowered = pulse.compile(plain, quantum_system=one).lower(one.qudits[0])
    assert lowered.export_to_controller()["limits"]["peer_latency_cycles"] == 0
    assert lowered.export_to_controller(version=2)["controller"]["peer_latency_cycles"] == 0


@pytest.mark.parametrize("kind", RUN_TIME)
def test_a_controller_read_back_from_its_data_states_no_more_than_it_did(kind):
    # The data of a controller that states no latency holds none, so the
    # controllers built again from it refuse the program the first ones do.
    built = _device(False)
    controllers = [pulse.Controller(**c.as_dict()) for c in built.control_system.controllers]
    assert [c.peer_latency_cycles for c in controllers] == [None, None]
    assert controllers == list(built.control_system.controllers)
    again = ladder_target(
        4,
        control_system=pulse.ControlSystem(
            controllers=controllers,
            links={"decoder": Link(fixed_ns=10, slots=1)},
            reference_clock_ghz=0.25,
        ),
    )
    assert again == built
    with pytest.raises(pulse.CompilationError, match="states no peer_latency_cycles to"):
        _lower(_waiting(kind), again)


def _synced_in_an_arm(form: str, unroll_threshold: int):
    @pulse.kernel(unroll_threshold=unroll_threshold)
    def armed(a, b):
        ra = get_readout_line(a)
        da = get_drive_line(a)
        db = get_drive_line(b)
        for _ in range(2):
            m = readout(ra, square(40, 0.1))
            if form == "a sync":
                if flagged.submit([m]).result()[0]:
                    drive(da, square(8, 0.1))
                    sync(da, db)
            else:
                if flagged.submit([m]).result()[0]:
                    drive(da, square(8, 0.1))
                    sync(da, db)
                    drive(db, square(8, 0.1))
            drive(db, square(8, 0.1))

    return armed


def test_a_sync_in_an_arm_holds_the_other_controller_s_line_whatever_the_answer():
    qpu = _device(True)
    kept = _lower(_synced_in_an_arm("a sync", 0), qpu)
    written_out = _lower(_synced_in_an_arm("a sync", 10**6), qpu)
    assert kept.schedule == written_out.schedule
    assert [c.controller for c in kept.classical_report()] == [0, 0]
    first, second = (written_out.export_to_controller(controller=i) for i in (0, 1))
    # The controller that runs the call lists the sync under the arm's
    # condition; the other one, whose line leaves the branch at one cycle
    # whichever arm is taken, lists it with none, and holds no answer.
    held = [e for e in first["events"] if e["kind"] == "sync"]
    assert all(e["conditions"] and e["conditions"][0]["test"] == "answer" for e in held)
    assert [e["conditions"] for e in second["events"]] == [[]] * len(second["events"])
    assert {e["kind"] for e in second["events"]} == {"sync", "drive"}
    assert [e["start_cycles"] for e in second["events"] if e["kind"] == "sync"] == [
        e["start_cycles"] for e in held
    ]


@pytest.mark.parametrize("per_controller", [True, False])
def test_a_sync_in_an_arm_has_no_condition_where_the_answer_does_not_reach(per_controller):
    # An answer taken when it comes, a sync with the other controller's line
    # in the arm, nothing of that controller after it. Over a link with an
    # instance per controller the answer reaches the controller that runs
    # the call only: the other controller's export lists the sync with no
    # condition (its line leaves the branch at one cycle whichever arm is
    # taken). Over a shared link both controllers get the answer, and both
    # exports list the sync under the arm's condition.
    @pulse.kernel
    def armed(a, b):
        ra, da, db = get_readout_line(a), get_drive_line(a), get_drive_line(b)
        drive(db, square(24, 0.1))
        m = readout(ra, square(40, 0.1))
        if when_it_comes.submit([m]).result()[0]:
            sync(da, db)

    lowered = _lower(armed, _device(per_controller))
    first, second = (
        [e for e in lowered.export_to_controller(controller=i)["events"] if e["kind"] == "sync"]
        for i in (0, 1)
    )
    assert len(first) == len(second) == 1
    assert first[0]["start_cycles"] == second[0]["start_cycles"]
    (condition,) = first[0]["conditions"]
    assert condition["test"] == "answer"
    if per_controller:
        assert second[0]["conditions"] == []
    else:
        (other,) = second[0]["conditions"]
        assert other["test"] == "answer"


def test_a_call_that_decides_no_pulse_runs_where_its_lines_waited():
    # Over a link with an instance per controller: a call taken when it
    # comes that sends no measurement, in a branch that only syncs. The
    # lines that waited for it go on on the first controller alone, so the
    # call runs on that controller's instance of the link.
    @pulse.kernel
    def waited(a, b):
        da, db = get_drive_line(a), get_drive_line(b)
        if go.submit(0.5).result()[0]:
            sync(da, db)
        drive(da, square(8, 0.1))

    lowered = _lower(waited, _device(True))
    assert [c.controller for c in lowered.classical_report()] == [0]
    assert [c["controller"] for c in lowered.export_to_controller(controller=0)["calls"]] == [0]


def test_a_call_that_decides_no_pulse_runs_on_no_one_controller_when_its_lines_waited_on_two():
    # As above, but both controllers drive after the branch: the lines that
    # waited for the call are on two controllers, so it runs on neither's
    # instance of the link.
    @pulse.kernel
    def waited(a, b):
        da, db = get_drive_line(a), get_drive_line(b)
        if go.submit(0.5).result()[0]:
            sync(da, db)
        drive(da, square(8, 0.1))
        drive(db, square(8, 0.1))

    lowered = _lower(waited, _device(True, **_SLOW))
    assert [c.controller for c in lowered.classical_report()] == [None]


@pytest.mark.parametrize(
    "answer", ["taken when it comes", "taken with a timeout", "due within its bound"]
)
def test_an_answer_that_decides_no_pulse_over_a_link_per_controller_counts_no_waiting_controller(
    answer,
):
    # Over a link with an instance per controller, on controllers with 3
    # cycles of start uncertainty each: the measurement is on the first
    # controller, the arm only syncs, and the second controller drives after
    # the branch. The answer reaches the first controller's instance alone,
    # where the call runs, so its budget counts no start uncertainty of the
    # second (420 cycles after the request; 620 for a timeout of 300 ns).
    @pulse.kernel
    def decided(a, b, b2):
        ra, da, db, db2 = (
            get_readout_line(a),
            get_drive_line(a),
            get_drive_line(b),
            get_drive_line(b2),
        )
        m = readout(ra, square(40, 0.1))
        if answer == "taken when it comes":
            if when_it_comes.submit([m]).result()[0]:
                sync(db, db2)
        elif answer == "taken with a timeout":
            if flagged.submit([m]).result(timeout=300.0)[0]:
                sync(da, db)
            drive(da, square(8, 0.1))
        else:
            if flagged.submit([m]).result()[0]:
                sync(da, db)
            drive(da, square(8, 0.1))
        drive(db, square(8, 0.1))

    lowered = _lower(decided, _device(True, **_SLOW), qudits=(0, 2, 3))
    (call,) = lowered.classical_report()
    assert call.controller == 0
    assert call.due_cycles - call.submit_cycles == (
        620 if answer == "taken with a timeout" else 420
    )


def test_an_arm_that_plays_on_the_other_controller_is_refused():
    qpu = _device(True, peer_latency_cycles=0)
    for threshold in (0, 10**6):
        with pytest.raises(pulse.CompilationError) as refused:
            _lower(_synced_in_an_arm("a sync and a pulse", threshold), qpu)
        assert (
            "which has one instance per controller, uses controllers[0] and controllers[1]"
            in str(refused.value)
        )


# ── What the wait holds back, and when ───────────────────────────────────────


@pytest.mark.each_value
@pytest.mark.parametrize("schedule", SCHEDULES)
@pytest.mark.parametrize("unroll_threshold", [0, 10**6])
def test_a_kept_loop_after_the_wait_does_not_pull_the_other_controller_s_pulse_earlier(
    unroll_threshold, schedule
):
    # Handing lanes out in reverse (alap_rcp) under a kept loop that fixes
    # the sync's cycle placed the pulse 2 cycles after the answer.
    @pulse.kernel(unroll_threshold=unroll_threshold)
    def looped(a, b, c):
        r0, r1 = get_readout_line(a), get_readout_line(b)
        d0, d1, d2 = get_drive_line(a), get_drive_line(b), get_drive_line(c)
        m = readout(r0, square(40, 0.1))
        if when_it_comes.submit([m]).result()[0]:
            drive(d2, square(8, 0.1))
        for _ in range(3):
            sync(d0, d2)
            readout(r1, square(40, 0.1))
            drive(d1, square(8, 0.1))
            sync(d0, d1)

    lowered = _lower(looped, _device(False, **_SLOW), schedule, (0, 1, 2))
    answer = _starts(lowered, "answer")[0]
    (other,) = [e.start_cycles for e in lowered.schedule if e.kind == "drive" and e.line == 4]
    assert other - answer >= 11


@pytest.mark.parametrize("schedule", ["rcp", "alap_rcp"])
def test_handing_lanes_out_in_reverse_starts_nothing_before_the_wait_ends(schedule):
    # Under rcp and alap_rcp every line of this kernel waits behind the
    # wait of each round. Handing lanes out in reverse (alap_rcp) started
    # the next round's readout on the second controller before that wait
    # ended; the schedule then stays the one that starts everything early.
    @pulse.kernel(unroll_threshold=10**6)
    def rounds(a, b, c):
        d = [get_drive_line(a), get_drive_line(b), get_drive_line(c)]
        r = [get_readout_line(a), get_readout_line(b), get_readout_line(c)]
        readout(r[0], square(8, 0.05))
        m = readout(r[1], square(40, 0.05))
        if flagged.submit([m]).result()[0]:
            drive(d[1], square(16, 0.1))
        else:
            drive(d[1], square(24, 0.2))
        for _ in range(5):
            readout(r[2], square(100, 0.05))
            m = readout(r[1], square(64, 0.05))
            if flagged.submit([m]).result()[0]:
                shift_phase(d[2].tone, 0.5)
            drive(d[2], square(16, 0.1))
            m = readout(r[0], square(12, 0.05))
            wait(d[0], length.submit([m]).result(), bounds=(0, 100))
            drive(d[0], square(16, 0.1))

    qpu = _device(True, peer_latency_cycles=0)
    lowered = _lower(rounds, qpu, schedule, (0, 2, 3))
    waits = _starts(lowered, "wait")
    # Line 5 is the readout line of c, on the second controller: its
    # readout of round k + 1 follows the wait of round k in the program.
    later = [e.start_cycles for e in lowered.schedule if e.kind == "readout" and e.line == 5][1:]
    assert len(later) == 4 and len(waits) == 5
    assert all(start >= ended for start, ended in zip(later, waits, strict=False))


@pytest.mark.parametrize("stated", [False, True])
def test_a_call_without_an_outcome_that_one_controller_alone_follows_holds_no_other(stated):
    # Over a shared link, a request that carries no readout outcome is on
    # no controller until one plays after its answer.
    @pulse.kernel
    def own(a, b):
        da = get_drive_line(a)
        drive(da, square(40, 0.1))
        if go.submit(0.5).result()[0]:
            drive(da, square(8, 0.1))
        drive(da, square(8, 0.1))

    lowered = _lower(own, _device(False, **(_SLOW if stated else {})))
    answer = _starts(lowered, "answer")[0]
    # Its own pulses follow the answer at once, whatever the latency.
    assert _starts(lowered, "drive") == [0, answer, answer + 8]


def _unowned(first: str):
    @pulse.kernel
    def both(a, b):
        da, db = get_drive_line(a), get_drive_line(b)
        drive(da, square(40, 0.1))
        if go.submit(0.5).result()[0]:
            shift_phase(da.tone, 0.5)
        sync(da, db)
        if first == "b":
            drive(db, square(8, 0.1))
            drive(da, square(8, 0.1))
        else:
            drive(da, square(8, 0.1))
            drive(db, square(8, 0.1))

    return both


@pytest.mark.parametrize("first", ["a", "b"])
def test_the_first_controller_to_play_after_such_a_call_took_its_answer(first):
    lowered = _lower(_unowned(first), _device(False, **_SLOW))
    answer = _starts(lowered, "answer")[0]
    # Lines 0 and 1: the drive lines of a and of b. The pulse before the
    # call is at cycle 0.
    starts = {e.line: e.start_cycles for e in lowered.schedule if e.kind == "drive"}
    early, late = (0, 1) if first == "a" else (1, 0)
    assert (starts[early], starts[late]) == (answer, answer + 11)
    with pytest.raises(pulse.CompilationError) as refused:
        _lower(_unowned(first), _device(False))
    waiter, learner = (0, 1) if first == "a" else (1, 0)
    assert f"controllers[{learner}] plays after a wait on controllers[{waiter}] whose end" in str(
        refused.value
    )


def test_over_a_link_with_an_instance_per_controller_the_call_s_controller_waits():
    # The answer decides a pulse of the first controller, so its instance
    # runs the call, although the second controller plays first after it.
    lowered = _lower(_unowned("b"), _device(True, **_SLOW))
    assert [c.controller for c in lowered.classical_report()] == [0]
    answer = _starts(lowered, "answer")[0]
    starts = {e.line: e.start_cycles for e in lowered.schedule if e.kind == "drive"}
    assert starts[1] == answer + 11


def test_a_sync_that_nothing_of_the_other_controller_follows_needs_no_peer_latency():
    @pulse.kernel
    def synced(a, b):
        ra, da, db = get_readout_line(a), get_drive_line(a), get_drive_line(b)
        drive(db, square(8, 0.1))
        m = readout(ra, square(40, 0.1))
        wait(da, 100.0 * length.submit([m]).result(), bounds=(0, 100))
        drive(da, square(8, 0.1))
        sync(da, db)
        wait(db, 16)

    lowered = _lower(synced, _device(False))
    assert _starts(lowered, "drive")[0] == 0


@pytest.mark.parametrize("schedule", SCHEDULES)
def test_the_lines_leave_a_sync_after_the_wait_together(schedule):
    @pulse.kernel
    def aligned(a, b):
        ra, da, db = get_readout_line(a), get_drive_line(a), get_drive_line(b)
        m = readout(ra, square(40, 0.1))
        wait(da, 100.0 * length.submit([m]).result(), bounds=(0, 100))
        sync(da, db)
        drive(da, square(8, 0.1))
        drive(db, square(8, 0.1))

    lowered = _lower(aligned, _device(False, **_SLOW), schedule)
    ended = _starts(lowered, "wait")[0]
    # The waiting controller's own pulse waits for the sync with the other.
    assert _starts(lowered, "drive") == [ended + 11, ended + 11]


def test_the_latest_wait_counts():
    @pulse.kernel
    def twice(a, b):
        ra, da, db = get_readout_line(a), get_drive_line(a), get_drive_line(b)
        for _ in range(2):
            m = readout(ra, square(40, 0.1))
            wait(da, 100.0 * length.submit([m]).result(), bounds=(0, 100))
        sync(da, db)
        drive(db, square(8, 0.1))

    lowered = _lower(twice, _device(False, **_SLOW))
    assert _starts(lowered, "drive") == [max(_starts(lowered, "wait")) + 11]


# ── What the error names ─────────────────────────────────────────────────────


def _apart(a, b):
    ra, rb = get_readout_line(a), get_readout_line(b)
    da, db = get_drive_line(a), get_drive_line(b)
    m = readout(ra, square(40, 0.1))
    wait(da, 100.0 * length.submit([m]).result(), bounds=(0, 100))
    drive(da, square(8, 0.1))
    n = readout(rb, square(40, 0.1))
    if flagged.submit([n]).result()[0]:
        drive(db, square(8, 0.1))


def test_calls_that_share_a_slot_of_a_link_hold_each_other_s_lines():
    apart = pulse.kernel(_apart)
    with pytest.raises(pulse.CompilationError) as refused:
        _lower(apart, _device(False))
    assert str(refused.value).endswith(
        "or give the link a slot for each line that calls over it: calls that share a slot "
        "are sent in turn, so their lines wait for each other"
    )
    # With a slot for each, the second controller's lines do not wait.
    lowered = _lower(apart, _device(False, slots=2))
    assert list(pulse.controller.check(lowered)) == []


@pytest.mark.parametrize("schedule", SCHEDULES)
def test_with_fewer_lanes_than_lines_every_line_waits(schedule):
    @pulse.kernel
    def unsynced(a, b):
        ra, da, db = get_readout_line(a), get_drive_line(a), get_drive_line(b)
        m = readout(ra, square(40, 0.1))
        wait(da, 100.0 * length.submit([m]).result(), bounds=(0, 100))
        drive(da, square(8, 0.1))
        drive(db, square(8, 0.1))

    qpu = _device(False, system={"max_concurrent_drives": 1})
    if schedule in ("asap", "alap"):
        assert 0 in _starts(_lower(unsynced, qpu, schedule), "drive")
        return
    with pytest.raises(pulse.CompilationError) as refused:
        _lower(unsynced, qpu, schedule)
    assert str(refused.value).endswith(
        "or schedule with asap or alap: rcp and alap_rcp have fewer lanes than this kernel "
        "has lines, so every line waits behind the wait"
    )


def test_an_answer_taken_when_it_comes_that_nothing_uses_holds_every_line():
    @pulse.kernel
    def unused(a, b):
        da, db = get_drive_line(a), get_drive_line(b)
        drive(da, square(40, 0.1))
        go.submit(0.5).result()
        drive(da, square(8, 0.1))
        drive(db, square(8, 0.1))

    with pytest.raises(pulse.CompilationError) as refused:
        _lower(unused, _device(False))
    assert str(refused.value).endswith(
        "or use the answer: an answer taken when it comes that nothing uses holds every line"
    )


@pytest.mark.parametrize("per_controller", [False, True])
@pytest.mark.level0
def test_controllers_that_block_on_calls_hold_every_line_behind_a_call(per_controller):
    # No sync, a slot for each line: the second controller's line waits
    # only because every line of such controllers waits for every call.
    @pulse.kernel
    def unsynced(a, b):
        ra, da, db = get_readout_line(a), get_drive_line(a), get_drive_line(b)
        m = readout(ra, square(40, 0.1))
        wait(da, 100.0 * length.submit([m]).result(), bounds=(0, 100))
        drive(da, square(8, 0.1))
        drive(db, square(8, 0.1))

    with pytest.raises(pulse.CompilationError) as refused:
        _lower(unsynced, _device(per_controller, slots=2, blocks_on_calls=True))
    assert str(refused.value).endswith(
        "or use controllers that do not block on calls: here every line waits for every call"
    )
    # The same kernel on controllers that do not block keeps the lines apart.
    assert 0 in _starts(_lower(unsynced, _device(per_controller, slots=2)), "drive")
    # With the latency stated, the waiting controller's own pulse follows
    # its wait at once and the other's 5 cycles later.
    stated = _device(per_controller, slots=2, blocks_on_calls=True, peer_latency_cycles=5)
    lowered = _lower(unsynced, stated)
    ended = _starts(lowered, "wait")[0]
    assert _starts(lowered, "drive") == [ended, ended + 5]


# ── System files ─────────────────────────────────────────────────────────────

# What a build of the version before this change wrote for the two
# controllers of _device(False), as it wrote it: a peer latency of 0 for
# controllers that stated none.
_WRITTEN_BEFORE = json.loads(
    '{"controllers": [{"clock_ghz": null, "cycles_per_timestep": 1, "instruction_cycles": 1, '
    '"min_idle_cycles": 0, "sample_rate_ghz": null, "waveform_memory_samples": null, '
    '"max_frequencies_per_line": null, "detectors": {}, "detector_recovery_cycles": 0, '
    '"feedback_latency_cycles": 0, "max_pulses": null, "max_fine_delay_ns": 0.0, '
    '"alignment_tolerance_cycles": 0, "supports_timeouts": true, "drive_lines": [0, 1], '
    '"readout_lines": [0, 1], "peer_latency_cycles": 0, "clock_skew_cycles": 0, '
    '"supports": null, "backend": null, "model": null, "version": null}, '
    '{"clock_ghz": null, "cycles_per_timestep": 1, "instruction_cycles": 1, '
    '"min_idle_cycles": 0, "sample_rate_ghz": null, "waveform_memory_samples": null, '
    '"max_frequencies_per_line": null, "detectors": {}, "detector_recovery_cycles": 0, '
    '"feedback_latency_cycles": 0, "max_pulses": null, "max_fine_delay_ns": 0.0, '
    '"alignment_tolerance_cycles": 0, "supports_timeouts": true, "drive_lines": [2, 3], '
    '"readout_lines": [2, 3], "peer_latency_cycles": 0, "clock_skew_cycles": 0, '
    '"supports": null, "backend": null, "model": null, "version": null}], '
    '"links": {"decoder": {"fixed_ns": 10, "bytes_per_ns": 0.0, "feedback_ns": 0.0, '
    '"slots": 1, "slot_bytes": 1024}}, "max_concurrent_drives": null, '
    '"max_concurrent_readouts": null, "line_switch_penalty_cycles": 0, '
    '"reference_clock_ghz": 0.25}'
)


def _file(written_by: str | None) -> dict:
    data = json.loads(json.dumps(_device(False).as_dict()))
    data["control_system"] = json.loads(json.dumps(_WRITTEN_BEFORE))
    if written_by is None:
        del data["written_by"]
    else:
        data["written_by"] = written_by
    return data


@pytest.mark.parametrize("written_by", ["cudaq-pulse 0.1.0", "cudaq-pulse 0.1.0.post3"])
def test_a_file_from_before_reads_its_zero_as_not_stated(written_by):
    qpu = pulse.QuantumSystem.from_dict(_file(written_by))
    assert [c.peer_latency_cycles for c in qpu.control_system.controllers] == [None, None]
    assert qpu == _device(False)
    with pytest.raises(pulse.CompilationError) as refused:
        _lower(_waiting(RUN_TIME[1]), qpu)
    # The error is that of the system built in code, and says where the 0 went.
    with pytest.raises(pulse.CompilationError) as built:
        _lower(_waiting(RUN_TIME[1]), _device(False))
    assert str(refused.value) == (
        str(built.value)
        + "; the system file was written before a peer latency could be left unstated, so "
        "its 0 for this controller is read as not stated: state it and save the system again"
    )
    # Stated and saved again, the file holds the 0 and the program compiles.
    stated = _device(False, peer_latency_cycles=0).as_dict()
    assert [c["peer_latency_cycles"] for c in stated["control_system"]["controllers"]] == [0, 0]
    again = pulse.QuantumSystem.from_dict(json.loads(json.dumps(stated)))
    assert _starts(_lower(_waiting(RUN_TIME[1]), again), "drive") == _starts(
        _lower(_waiting(RUN_TIME[1]), _device(False, peer_latency_cycles=0)), "drive"
    )


@pytest.mark.parametrize(
    "written_by",
    [
        # The release that first holds the key only when stated, a
        # development build before it, a build without a version, no writer.
        "cudaq-pulse 0.1.1",
        "cudaq-pulse 0.1.1.dev40+g1a2b3c4",
        "cudaq-pulse 0.0.0+unknown",
        None,
    ],
)
def test_any_other_file_is_taken_as_written(written_by):
    qpu = pulse.QuantumSystem.from_dict(_file(written_by))
    assert [c.peer_latency_cycles for c in qpu.control_system.controllers] == [0, 0]
    (first, second) = _starts(_lower(_waiting(RUN_TIME[1]), qpu), "drive")
    assert second == first + 8


@pytest.mark.parametrize("peers", [None, 0, 5, {1: 4}])
def test_a_file_written_now_holds_the_latency_only_when_stated(peers):
    system = pulse.ControlSystem(
        controllers=[
            pulse.Controller(drive_lines=[0, 1], readout_lines=[0, 1], peer_latency_cycles=peers),
            pulse.Controller(drive_lines=[2, 3], readout_lines=[2, 3]),
        ],
        links={"decoder": Link(fixed_ns=10, slots=1)},
        reference_clock_ghz=0.25,
    )
    qpu = ladder_target(4, control_system=system)
    data = json.loads(json.dumps(qpu.as_dict()))
    first, second = data["control_system"]["controllers"]
    assert "peer_latency_cycles" not in second
    if peers is None:
        assert "peer_latency_cycles" not in first
    else:
        assert first["peer_latency_cycles"] == ({"1": 4} if isinstance(peers, dict) else peers)
    back = pulse.QuantumSystem.from_dict(data)
    assert back == qpu and back.as_dict() == qpu.as_dict()
    assert back.control_system.controllers[0].peer_latency_cycles == peers


def _rebinding(same_name: bool, unroll_threshold: int):
    @pulse.kernel(unroll_threshold=unroll_threshold)
    def rebinding(a, b):
        ra, rb = get_readout_line(a), get_readout_line(b)
        da, db = get_drive_line(a), get_drive_line(b)
        m = readout(ra, square(40, 0.1))
        wait(da, 100.0 * length.submit([m]).result(), bounds=(0, 100))
        drive(da, square(8, 0.1))
        for _ in range(2):
            for _ in range(2):
                if same_name:
                    m = readout(rb, square(40, 0.1))
                    drive(db, square(8, length.submit([m]).result()))
                else:
                    n = readout(rb, square(40, 0.1))
                    drive(db, square(8, length.submit([n]).result()))

    return rebinding


def test_a_name_a_kept_loop_binds_again_joins_its_lines_to_the_wait_s():
    qpu = _device(True)
    with pytest.raises(pulse.CompilationError) as refused:
        _lower(_rebinding(True, 0), qpu)
    assert str(refused.value).endswith(
        "joins them here (the pulse is in a loop kept as a loop: a value the loop carries "
        "from before it, such as a name bound before the loop and bound again in it, joins "
        "the loop's lines to the lines that wait; written out, or under another name, it "
        "does not)"
    )
    # Written out, or under another name, the second controller does not wait.
    for kernel in (_rebinding(True, 10**6), _rebinding(False, 0)):
        assert list(pulse.controller.check(_lower(kernel, qpu))) == []


@pulse.kernel(schedule="asap")
def _pair(db, tb, dc, tc):
    drive(db, square(16, 0.1), tone=tb)
    drive(dc, square(8, 0.1), tone=tc)


@pytest.mark.parametrize("slow", [1, 2])
def test_a_kernel_placed_whole_starts_when_the_last_of_its_controllers_knows(slow):
    # Three controllers; the first waits, and tells the one given by *slow*
    # 9 cycles later. Only the second controller's line is synced with the
    # waiting line: the third follows the wait through the kernel alone.
    system = pulse.ControlSystem(
        controllers=[
            pulse.Controller(
                drive_lines=[0],
                readout_lines=[0],
                peer_latency_cycles={slow: 9, 3 - slow: 0},
            ),
            pulse.Controller(drive_lines=[1], readout_lines=[1]),
            pulse.Controller(drive_lines=[2, 3], readout_lines=[2, 3]),
        ],
        links={"decoder": Link(fixed_ns=10, slots=1)},
        reference_clock_ghz=0.25,
    )
    qpu = ladder_target(4, control_system=system)

    @pulse.kernel
    def placed(a, b, c):
        ra, da = get_readout_line(a), get_drive_line(a)
        db, dc = get_drive_line(b), get_drive_line(c)
        m = readout(ra, square(40, 0.1))
        wait(da, 100.0 * length.submit([m]).result(), bounds=(0, 100))
        sync(da, db)
        _pair(db, db.tone, dc, dc.tone)

    lowered = _lower(placed, qpu, qudits=(0, 1, 2))
    ended = _starts(lowered, "wait")[0]
    assert _starts(lowered, "drive") == [ended + 9, ended + 9]


def test_a_deadline_counts_what_the_answer_s_budget_counts():
    # Taken when it comes over a shared link, the answer is due without
    # the start uncertainty of the controller that only waits for it (6
    # cycles here, 3 ns): a deadline between the two holds.
    @pulse.classical(max_latency_ns=200, link="decoder", latency_mode="blocking", deadline_ns=211)
    def soon(m: pulse.Length[pulse.Bits, 1]) -> pulse.Length[pulse.Bits, 1]:
        return [m[0]]

    @pulse.kernel
    def timed(a, b):
        ra, da, db = get_readout_line(a), get_drive_line(a), get_drive_line(b)
        m = readout(ra, square(40, 0.1))
        if soon.submit([m]).result()[0]:
            drive(da, square(8, 0.1))
        sync(da, db)
        drive(db, square(8, 0.1))

    lowered = _lower(timed, _device(False, **_SLOW))
    (call,) = lowered.classical_report()
    assert call.due_cycles - call.submit_cycles == 420


@pytest.mark.parametrize("arm", ["syncs", "shifts a tone nothing drives", "drives on the other"])
def test_an_answer_that_decides_no_pulse_is_due_as_for_the_lines_that_waited(arm):
    # Taken when it comes over a shared link, on controllers with 3 cycles
    # of start uncertainty each. An arm that only syncs, or shifts a tone
    # nothing drives afterwards, decides no pulse: the lines that waited
    # go on on the controller that sent the measurement, and the answer is
    # due without a start uncertainty, as for an arm that drives there
    # (420 cycles after the request). An arm that drives on the other
    # controller counts both controllers' (6 cycles).
    @pulse.kernel
    def decided(a, a2, b):
        ra, da, da2, db = (
            get_readout_line(a),
            get_drive_line(a),
            get_drive_line(a2),
            get_drive_line(b),
        )
        m = readout(ra, square(40, 0.1))
        if when_it_comes.submit([m]).result()[0]:
            if arm == "syncs":
                sync(da, get_readout_line(b))
            elif arm == "shifts a tone nothing drives":
                shift_phase(da2.tone, 0.5)
                sync(da, da2)
            else:
                drive(db, square(8, 0.1))
        drive(da, square(8, 0.1))

    lowered = _lower(decided, _device(False, **_SLOW), qudits=(0, 1, 2))
    (call,) = lowered.classical_report()
    assert call.due_cycles - call.submit_cycles == (426 if arm == "drives on the other" else 420)
