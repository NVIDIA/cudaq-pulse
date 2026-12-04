# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Links with one instance per controller (``Link(per_controller=True)``),
and the programs of controllers a program does not use."""

from __future__ import annotations

import json
import tomllib

import cudaq_pulse as pulse
import pytest
from cudaq_pulse._errors import QuantumSystemDefinitionError
from cudaq_pulse.classical import Link

from tests._handles import ladder_target


def _decode(m: pulse.Length[pulse.Bits, 1]) -> float:
    if m[0]:
        return 0.1
    return 0.0


decode = pulse.classical(_decode, max_latency_ns=200, link="decoder")


@pulse.classical(max_latency_ns=40, link="decoder")
def unread(x: float) -> float:
    return x


@pulse.kernel
def two_rounds(a, b):
    ra = get_readout_line(a)
    da = get_drive_line(a)
    rb = get_readout_line(b)
    db = get_drive_line(b)
    ma = readout(ra, square(40, 0.1))
    mb = readout(rb, square(40, 0.1))
    drive(da, square(8, decode.submit([ma]).result()))
    drive(db, square(8, decode.submit([mb]).result()))


@pulse.kernel
def crossing(a, b):
    ra = get_readout_line(a)
    db = get_drive_line(b)
    m = readout(ra, square(40, 0.1))
    drive(db, square(8, decode.submit([m]).result()))


@pulse.kernel
def with_unread_call(a, b):
    two_rounds(a, b)
    unread.submit(0.1).result()


def _controllers(processors=False):
    def processor():
        return [pulse.Processor(links=["decoder"])] if processors else []

    return [
        pulse.Controller(drive_lines=[0, 1], readout_lines=[0, 1], processors=processor()),
        pulse.Controller(drive_lines=[2, 3], readout_lines=[2, 3], processors=processor()),
        pulse.Controller(),
    ]


def _device(per_controller, processors=False, slots=1, reference_clock_ghz=None):
    link = Link(fixed_ns=10, slots=slots, per_controller=per_controller)
    system = pulse.ControlSystem(
        controllers=_controllers(processors),
        links={"decoder": link},
        reference_clock_ghz=reference_clock_ghz,
    )
    return ladder_target(4, control_system=system)


def _lower(kernel, qpu, schedule="asap"):
    return pulse.compile(kernel, quantum_system=qpu, schedule=schedule).lower(
        qpu.qudits[0], qpu.qudits[2]
    )


# ── Declaring one ─────────────────────────────────────────────────────────────


def test_a_link_is_shared_unless_declared_per_controller():
    assert Link().per_controller is False
    assert "per_controller" not in Link().cost()
    assert Link(per_controller=True).cost()["per_controller"] is True
    with pytest.raises(pulse.InvalidTypeError, match="per_controller"):
        Link(per_controller="yes")  # type: ignore[arg-type]


def test_a_system_file_states_a_per_controller_link_in_json_and_toml():
    qpu = _device(True)
    data = json.loads(json.dumps(qpu.as_dict()))
    assert data["control_system"]["links"]["decoder"]["per_controller"] is True
    again = pulse.QuantumSystem.from_dict(data)
    assert again.control_system.links["decoder"].per_controller
    table = tomllib.loads(
        "[[control_system.controllers]]\ndrive_lines = [0, 1]\nreadout_lines = [0, 1]\n"
        "[[control_system.controllers]]\ndrive_lines = [2, 3]\nreadout_lines = [2, 3]\n"
        "[control_system.links.decoder]\nfixed_ns = 10\nslots = 1\n"
        "per_controller = true\n"
    )
    loaded = pulse.QuantumSystem.from_dict(ladder_target(4).as_dict() | table)
    assert loaded.control_system.links["decoder"] == Link(fixed_ns=10, slots=1, per_controller=True)
    shared = _device(False).as_dict()["control_system"]["links"]["decoder"]
    assert "per_controller" not in shared


# ── Slots, scheduling and exports ─────────────────────────────────────────────


@pytest.mark.parametrize("schedule", ["asap", "alap", "rcp"])
def test_each_controller_has_its_own_slots_of_a_per_controller_link(schedule):
    shared = _lower(two_rounds, _device(False), schedule).classical_report()
    # One slot for both controllers: the second call waits for the first.
    assert [c.controller for c in shared] == [None, None]
    assert shared[1].submit_cycles >= shared[0].due_cycles
    local = _lower(two_rounds, _device(True), schedule).classical_report()
    assert sorted(c.controller for c in local) == [0, 1]
    assert local[0].submit_cycles == local[1].submit_cycles
    assert local[0].due_cycles - local[0].submit_cycles == shared[0].due_cycles - (
        shared[0].submit_cycles
    )


@pytest.mark.level0
def test_each_controller_exports_the_calls_of_its_own_instance():
    lowered = _lower(two_rounds, _device(True))
    for index in (0, 1):
        program = lowered.export_to_controller(controller=index)
        assert [c["controller"] for c in program["calls"]] == [index]
        calls = [e for e in program["events"] if e["kind"] in ("submit", "answer")]
        assert [e["controller"] for e in calls] == [index, index]
        assert all(e["qudit"] == -1 for e in calls)
    report = lowered.controller_usage
    assert [(u.controller, u.peak_slots_used, u.calls_per_shot) for u in report.links] == [
        (0, 1, 1),
        (1, 1, 1),
    ]
    assert report.violations == () and "decoder@1" in str(report)


def test_a_shared_link_exports_without_an_instance():
    program = _lower(two_rounds, _device(False)).export_to_controller(controller=0)
    assert all("controller" not in c for c in program["calls"])
    assert all("controller" not in e for e in program["events"])
    shared = _lower(two_rounds, _device(False)).controller_usage
    assert [u.controller for u in shared.links] == [None]


@pytest.mark.level0
def test_a_call_over_a_per_controller_link_runs_on_one_controller():
    with pytest.raises(pulse.CompilationError) as caught:
        _lower(crossing, _device(True))
    assert str(caught.value) == (
        "crossing(): the call of '_decode' over link 'decoder', which has one instance per "
        "controller, uses controllers[0] and controllers[1]; a call over it runs on one "
        "controller: play its measurements and the pulses that use its answer on one "
        "controller, or make the link shared (drop per_controller)"
    )
    assert caught.value.code is pulse.ErrorCode.CONTROL_SYSTEM
    # Shared, the same call crosses the link between them.
    assert _lower(crossing, _device(False)).classical_report()[0].controller is None


@pulse.classical(max_latency_ns=200, link="decoder")
def decode_any(m: pulse.Bits) -> float:
    return 0.1 if m[0] else 0.0


@pulse.kernel
def crossing_with(a, b, amplitude: float):
    ra = get_readout_line(a)
    db = get_drive_line(b)
    m = readout(ra, square(40, amplitude))
    drive(db, square(8, decode_any.submit([m]).result()))


def test_a_call_across_controllers_names_the_function_as_written_whatever_the_values():
    # A function of any length of measurements, compiled for one, and a
    # kernel whose float argument is bound only when it is called.
    qpu = _device(True)
    compiled = pulse.compile(crossing_with, quantum_system=qpu)
    with pytest.raises(pulse.CompilationError) as caught:
        compiled.lower(qpu.qudits[0], qpu.qudits[2], 0.1)
    message = str(caught.value)
    assert message.startswith("crossing_with(): the call of 'decode_any' over link 'decoder'")
    assert "note:" not in message and "classical.submit" not in message
    assert caught.value.code is pulse.ErrorCode.CONTROL_SYSTEM


def test_a_call_whose_controller_is_not_known_keeps_the_link_shared():
    report = _lower(with_unread_call, _device(True)).classical_report()
    assert [c.controller for c in report] == [None, None, None]
    shared = _lower(with_unread_call, _device(False)).classical_report()
    assert [c.submit_cycles for c in report] == [c.submit_cycles for c in shared]
    # No call crosses between controllers, so none waits out their alignment.
    assert all(a.due_cycles <= b.due_cycles for a, b in zip(report, shared, strict=True))
    calls = _lower(with_unread_call, _device(True)).export_to_controller(controller=1)["calls"]
    assert [c["function"] for c in calls] == ["_decode", "_decode"]


@pulse.classical(max_latency_ns=200, link="decoder")
def flagged(m: pulse.Length[pulse.Bits, 1]) -> pulse.Length[pulse.Bits, 1]:
    return [m[0]]


def _rounds(form: str, unroll_threshold: int):
    """Two rounds of a readout and a call on each controller, the answer used
    as *form* says, in a loop kept (threshold 0) or written out."""

    @pulse.kernel(unroll_threshold=unroll_threshold)
    def rounds(a, b):
        ra = get_readout_line(a)
        da = get_drive_line(a)
        rb = get_readout_line(b)
        db = get_drive_line(b)
        if form == "before":
            ma = readout(ra, square(40, 0.1))
            mb = readout(rb, square(40, 0.1))
            if flagged.submit([ma]).result()[0]:
                drive(da, square(8, 0.1))
            if flagged.submit([mb]).result()[0]:
                drive(db, square(8, 0.1))
        for _ in range(2):
            if form == "before":
                drive(da, gaussian(8, 0.1, 2.0))
                drive(db, gaussian(8, 0.1, 2.0))
            else:
                if form.endswith("of a tone driven before"):
                    # The tone the answer shifts comes from the round before.
                    drive(da, square(8, 0.1))
                    drive(db, square(8, 0.1))
                ma = readout(ra, square(40, 0.1))
                mb = readout(rb, square(40, 0.1))
                if form == "branch":
                    if flagged.submit([ma]).result()[0]:
                        drive(da, square(8, 0.1))
                    if flagged.submit([mb]).result()[0]:
                        drive(db, square(8, 0.1))
                elif form == "phase":
                    shift_phase(da.tone, decode.submit([ma]).result())
                    drive(da, square(8, 0.1))
                    shift_phase(db.tone, decode.submit([mb]).result())
                    drive(db, square(8, 0.1))
                elif form == "phase of a tone driven before":
                    shift_phase(da.tone, decode.submit([ma]).result())
                    shift_phase(db.tone, decode.submit([mb]).result())
                elif form == "frequency of a tone driven before":
                    shift_frequency(da.tone, 1.0e6 * decode.submit([ma]).result())
                    shift_frequency(db.tone, 1.0e6 * decode.submit([mb]).result())
                elif form == "phase of the readout tone":
                    shift_phase(ra.tone, decode.submit([ma]).result())
                    shift_phase(rb.tone, decode.submit([mb]).result())
                else:
                    drive(da, square(8, decode.submit([ma]).result()))
                    drive(db, square(8, decode.submit([mb]).result()))

    return rounds


def _calls(lowered):
    return [(c.controller, c.submit_cycles, c.due_cycles) for c in lowered.classical_report()]


@pytest.mark.parametrize("schedule", ["asap", "alap", "rcp"])
@pytest.mark.parametrize(
    "form",
    [
        "branch",
        "phase",
        "phase of a tone driven before",
        "frequency of a tone driven before",
        "phase of the readout tone",
        "amplitude",
        "before",
    ],
)
def test_a_loop_keeps_each_controller_s_instance_however_the_answer_is_used(form, schedule):
    # A branch on an answer, or a frame change by one, leaves the loop's
    # round through the line it carries: the call still runs on the
    # controller of that line.
    kept = _lower(_rounds(form, 0), _device(True), schedule)
    written_out = _lower(_rounds(form, 10**6), _device(True), schedule)
    assert ("scf.for" in kept.mlir(), "scf.for" in written_out.mlir()) == (True, False)
    calls = _calls(kept)
    assert calls == _calls(written_out)
    assert kept.schedule == written_out.schedule
    assert [controller for controller, _, _ in calls] == (
        [0, 1] if form == "before" else [0, 1] * 2
    )
    # Each controller's own slot: the two calls of a round go out together.
    assert calls[0][1:] == calls[1][1:]
    shared = _calls(_lower(_rounds(form, 0), _device(False), schedule))
    assert [controller for controller, _, _ in shared] == [None] * len(calls)
    assert shared[1][1] >= shared[0][2]
    assert float(kept.duration) < float(_lower(_rounds(form, 0), _device(False), schedule).duration)


_REFUSED = (
    "{}(): the call of '{}' over link 'decoder', which has one instance per controller, uses "
    "controllers[0] and controllers[1]"
)


def _both_forms(make, qpu):
    """What the kernel *make* gives compiles to with its loops kept and
    written out: per form the calls and the schedule, or the error's text."""
    outcomes = []
    for threshold in (0, 10**6):
        try:
            lowered = _lower(make(threshold), qpu)
        except pulse.CompilationError as refused:
            outcomes.append(str(refused))
        else:
            # A loop of one round with a value carried into it may be written
            # out all the same.
            assert threshold == 0 or "scf.for" not in lowered.mlir()
            outcomes.append((_calls(lowered), lowered.schedule))
    return outcomes


@pulse.classical(max_latency_ns=200, link="decoder", latency_mode="blocking")
def flagged_when_it_comes(m: pulse.Length[pulse.Bits, 1]) -> pulse.Length[pulse.Bits, 1]:
    return [m[0]]


def _synced_rounds(form: str, unroll_threshold: int):
    """Two rounds in which lines that waited for an answer on one controller
    are synced with the other controller's lines, which are then driven."""

    @pulse.kernel(unroll_threshold=unroll_threshold)
    def synced(a, b):
        ra = get_readout_line(a)
        da = get_drive_line(a)
        rb = get_readout_line(b)
        db = get_drive_line(b)
        if form == "a branch before the rounds":
            if flagged.submit([readout(ra, square(40, 0.1))]).result()[0]:
                drive(da, square(8, 0.1))
        for _ in range(2):
            if form == "a branch per controller":
                ma = readout(ra, square(40, 0.1))
                mb = readout(rb, square(40, 0.1))
                if flagged.submit([ma]).result()[0]:
                    drive(da, square(8, 0.1))
                if flagged.submit([mb]).result()[0]:
                    drive(db, square(8, 0.1))
                sync(ra, da, rb, db)
                continue
            if form == "a branch on one controller":
                if flagged.submit([readout(ra, square(40, 0.1))]).result()[0]:
                    drive(da, square(8, 0.1))
            elif form == "an answer taken when it comes":
                if flagged_when_it_comes.submit([readout(ra, square(40, 0.1))]).result()[0]:
                    drive(da, square(8, 0.1))
            sync(da, db)
            drive(db, square(8, 0.1))

    return synced


@pytest.mark.parametrize(
    ("form", "controllers"),
    [
        ("a branch per controller", [0, 1, 0, 1]),
        ("a branch on one controller", [0, 0]),
        ("a branch before the rounds", [0]),
    ],
)
def test_a_sync_with_a_line_that_waited_for_an_answer_is_no_use_of_the_answer(form, controllers):
    # The answer is due at a cycle known when compiling, so the line that
    # waited for it starts at a known cycle: the other controller's lines
    # are synced with a time, and take nothing of the call.
    qpu = _device(True, reference_clock_ghz=0.25)
    kept, written_out = _both_forms(lambda threshold: _synced_rounds(form, threshold), qpu)
    assert "scf.for" in _lower(_synced_rounds(form, 0), qpu).mlir()
    assert kept == written_out
    calls, _ = kept
    assert [controller for controller, _, _ in calls] == controllers
    if form == "a branch per controller":
        # Each controller's own slot: the two calls of a round go out together.
        assert calls[0][1:] == calls[1][1:] and calls[2][1:] == calls[3][1:]


@pytest.mark.level0
def test_a_sync_after_an_answer_taken_when_it_comes_is_no_use_of_the_answer_either():
    # How long the line waits is known in a run only: the other controller
    # has to learn when the wait ended, not what the answer is (see
    # test_run_time_waits_across_controllers.py). The call runs on the
    # controller its answer decides a pulse on.
    system = pulse.ControlSystem(
        controllers=[
            pulse.Controller(drive_lines=[0, 1], readout_lines=[0, 1], peer_latency_cycles=0),
            pulse.Controller(drive_lines=[2, 3], readout_lines=[2, 3], peer_latency_cycles=0),
        ],
        links={"decoder": Link(fixed_ns=10, slots=1, per_controller=True)},
        reference_clock_ghz=0.25,
    )
    qpu = ladder_target(4, control_system=system)
    kept, written_out = _both_forms(
        lambda threshold: _synced_rounds("an answer taken when it comes", threshold), qpu
    )
    assert kept == written_out
    assert [controller for controller, _, _ in kept[0]] == [0, 0]


def _decided_across(form: str, unroll_threshold: int):
    """Two rounds in which one controller's answer decides a pulse of the
    other controller."""

    @pulse.kernel(unroll_threshold=unroll_threshold)
    def decided(a, b):
        ra = get_readout_line(a)
        db = get_drive_line(b)
        for _ in range(2):
            m = readout(ra, square(40, 0.1))
            if form == "branch":
                if flagged.submit([m]).result()[0]:
                    drive(db, square(8, 0.1))
            elif form == "amplitude":
                drive(db, square(8, decode.submit([m]).result()))
            elif form == "phase":
                shift_phase(db.tone, decode.submit([m]).result())
                drive(db, square(8, 0.1))
            else:
                shift_frequency(db.tone, 1.0e6 * decode.submit([m]).result())
                drive(db, square(8, 0.1))

    return decided


@pytest.mark.parametrize("form", ["branch", "amplitude", "phase", "frequency"])
def test_a_pulse_an_answer_decides_on_another_controller_is_refused_in_both_forms(form):
    qpu = _device(True, reference_clock_ghz=0.25)
    function = "flagged" if form == "branch" else "_decode"
    for outcome in _both_forms(lambda threshold: _decided_across(form, threshold), qpu):
        assert str(outcome).startswith(_REFUSED.format("decided", function))


def _decided_through_a_branch(form: str, unroll_threshold: int):
    """Two rounds in which a branch on one controller's answer hands on
    something that decides a pulse of the other controller."""

    @pulse.kernel(unroll_threshold=unroll_threshold)
    def handed_on(a, b):
        ra = get_readout_line(a)
        da = get_drive_line(a)
        db = get_drive_line(b)
        for _ in range(2):
            m = readout(ra, square(40, 0.1))
            if form == "its tone":
                if flagged.submit([m]).result()[0]:
                    shift_phase(db.tone, 0.5)
                drive(db, square(8, 0.1))
            elif form == "a tone its line plays at":
                if flagged.submit([m]).result()[0]:
                    shift_phase(da.tone, 0.5)
                drive(db, square(8, 0.1), tone=da.tone)
            elif form == "an outcome":
                if flagged.submit([m]).result()[0]:
                    m = readout(ra, square(40, 0.1))
                if m:
                    drive(db, square(8, 0.1))
            else:
                level = 0.1
                if flagged.submit([m]).result()[0]:
                    level = 0.2
                drive(db, square(8, level))

    return handed_on


@pytest.mark.parametrize(
    "form", ["its tone", "a tone its line plays at", "an outcome", "an amplitude"]
)
def test_what_a_branch_on_an_answer_hands_to_another_controller_is_refused(form):
    # A tone an arm shifts, an outcome an arm takes and a number an arm sets
    # carry the answer on.
    qpu = _device(True, reference_clock_ghz=0.25)
    for outcome in _both_forms(lambda threshold: _decided_through_a_branch(form, threshold), qpu):
        assert str(outcome).startswith(_REFUSED.format("handed_on", "flagged"))


def _late_crossing(trips: int, unroll_threshold: int):
    """Rounds in which an answer of one controller shifts a tone that the
    other controller's line plays at in the next round only."""

    @pulse.kernel(unroll_threshold=unroll_threshold)
    def late(a, b):
        ra = get_readout_line(a)
        da = get_drive_line(a)
        db = get_drive_line(b)
        for _ in range(trips):
            drive(db, square(8, 0.1), tone=da.tone)
            shift_phase(da.tone, decode.submit([readout(ra, square(40, 0.1))]).result())

    return late


@pytest.mark.level0
def test_a_kept_loop_is_refused_only_when_the_loop_written_out_is():
    # An answer goes round a loop once less than the loop runs: the tone it
    # shifts reaches the other controller's pulse only in a loop of two
    # rounds or more.
    qpu = _device(True, reference_clock_ghz=0.25)
    kept = _lower(_late_crossing(1, 0), qpu)
    assert "scf.for" in kept.mlir()
    assert _both_forms(lambda threshold: _late_crossing(1, threshold), qpu)[0] == (
        _calls(kept),
        kept.schedule,
    )
    for trips in (1, 2, 3):
        kept, written_out = _both_forms(
            lambda threshold, trips=trips: _late_crossing(trips, threshold), qpu
        )
        assert kept == written_out, trips
        if trips == 1:
            assert [controller for controller, _, _ in kept[0]] == [0]
        else:
            assert kept.startswith(_REFUSED.format("late", "_decode"))


def test_a_kept_loop_of_no_rounds_takes_an_answer_nowhere():
    def before(unroll_threshold: int):
        @pulse.kernel(unroll_threshold=unroll_threshold)
        def unused(a, b):
            ra = get_readout_line(a)
            da = get_drive_line(a)
            db = get_drive_line(b)
            flag = flagged.submit([readout(ra, square(40, 0.1))]).result()[0]
            if flag:
                drive(da, square(8, 0.1))
            for _ in range(0):
                # Would be the other controller's use of the answer.
                if flag:
                    drive(db, square(8, 0.1))

        return unused

    qpu = _device(True, reference_clock_ghz=0.25)
    kept, written_out = (_lower(before(threshold), qpu) for threshold in (0, 10**6))
    # Nothing of the loop is in either program.
    assert ("scf.for" in kept.mlir(), "scf.for" in written_out.mlir()) == (False, False)
    assert [controller for controller, _, _ in _calls(kept)] == [0]
    assert _calls(kept) == _calls(written_out)
    assert kept.schedule == written_out.schedule


def test_one_controller_schedules_a_per_controller_link_as_a_shared_one():
    single = [pulse.Controller(drive_lines=range(4), readout_lines=range(4))]
    reports = []
    for per in (False, True):
        link = Link(fixed_ns=10, slots=1, per_controller=per)
        system = pulse.ControlSystem(controllers=single, links={"decoder": link})
        qpu = ladder_target(4, control_system=system)
        reports.append(
            [(c.submit_cycles, c.due_cycles) for c in _lower(two_rounds, qpu).classical_report()]
        )
    assert reports[0] == reports[1]


@pulse.kernel
def decoded_on_each(*qudits):
    for q in qudits:
        m = readout(get_readout_line(q), square(40, 0.1))
        drive(get_drive_line(q), square(8, decode.submit([m]).result()))


def _reads_of_calls(count, per_controller, monkeypatch):
    """Exporting every controller of *count* again, once each has been
    exported: the reads of the program's segments and calls, and the parts,
    which must be the first exports'."""
    from cudaq_pulse.classical import wire

    link = Link(fixed_ns=10, slots=count, per_controller=per_controller)
    controllers = [pulse.Controller(drive_lines=[k], readout_lines=[k]) for k in range(count)]
    system = pulse.ControlSystem(controllers=controllers, links={"decoder": link})
    qpu = ladder_target(count, control_system=system)
    lowered = pulse.compile(decoded_on_each, quantum_system=qpu).lower(
        *(qpu.qudits[k] for k in range(count))
    )
    first = [lowered.export_to_controller(controller=k) for k in range(count)]
    reads = {"segments": 0, "reports": 0}
    segments, report = type(lowered)._segments, wire._report

    def counted_segments(self):
        reads["segments"] += 1
        return segments(self)

    def counted_report(program):
        reads["reports"] += 1
        return report(program)

    monkeypatch.setattr(type(lowered), "_segments", counted_segments)
    monkeypatch.setattr(wire, "_report", counted_report)
    parts = [lowered.export_to_controller(controller=k) for k in range(count)]
    monkeypatch.undo()
    assert parts == first
    return reads, parts


@pytest.mark.parametrize("per_controller", [False, True])
def test_exporting_every_controller_reads_the_program_s_calls_once(per_controller, monkeypatch):
    for count in (2, 8):
        reads, parts = _reads_of_calls(count, per_controller, monkeypatch)
        # The segments and calls of the whole program, read once for every
        # controller's part, not once per controller.
        assert reads == {"segments": 1, "reports": 1}
        assert all(len(part["calls"]) == (1 if per_controller else count) for part in parts)


def test_one_controller_s_emulator_export_builds_the_schedule_once(monkeypatch):
    qpu = _device(per_controller=True, processors=True)
    lowered = _lower(two_rounds, qpu)
    first = [lowered.export_to_emulator(controller=k) for k in range(3)]
    assert [bool(part["events"]) for part in first] == [True, True, False]
    schedule = type(lowered).schedule
    reads = []

    def counted(self):
        reads.append(1)
        return schedule.fget(self)

    monkeypatch.setattr(type(lowered), "schedule", property(counted))
    parts = [lowered.export_to_emulator(controller=k) for k in range(3)]
    monkeypatch.undo()
    assert parts == first
    # Each read builds the schedule anew: one for each export.
    assert len(reads) == 3


# ── Processors ────────────────────────────────────────────────────────────────


def test_each_controller_places_a_per_controller_link_on_its_own_processor():
    with pytest.raises(QuantumSystemDefinitionError, match="is also a link of controllers"):
        _device(False, processors=True)
    lowered = _lower(two_rounds, _device(True, processors=True))
    usage = lowered.controller_usage
    assert [row.controller for row in usage.controllers] == [0, 1]
    for row in usage.controllers:
        (processor,) = row.processors
        assert [(f.function, f.calls_per_shot) for f in processor.functions] == [("_decode", 1)]
    assert usage.within_limits and usage.off_board == ()


def test_two_processors_of_one_controller_cannot_both_hold_its_instance():
    two = pulse.Controller(
        drive_lines=[0, 1],
        processors=[pulse.Processor(links=["decoder"]), pulse.Processor(links=["decoder"])],
    )
    with pytest.raises(QuantumSystemDefinitionError, match="per controller"):
        pulse.ControlSystem(controllers=[two], links={"decoder": Link(per_controller=True)})


# ── Controllers a program does not use ────────────────────────────────────────


@pulse.classical(max_latency_ns=40, link="controller")
def gain(x: float) -> float:
    return x


@pulse.kernel
def driven(q):
    d = get_drive_line(q)
    drive(d, square(8, gain.submit(0.1).result()))


@pulse.kernel
def calls_only(q):
    gain.submit(0.1).result()


def _three():
    system = pulse.ControlSystem(controllers=_controllers(), links={"controller": Link()})
    return ladder_target(4, control_system=system)


def test_a_controller_the_program_does_not_use_exports_an_empty_program():
    qpu = _three()
    lowered = pulse.compile(driven, quantum_system=qpu).lower(qpu.qudits[0])
    used = lowered.export_to_controller(controller=0)
    for index in (1, 2):
        program = lowered.export_to_controller(controller=index)
        assert program.keys() == used.keys()
        assert program["lines"] == program["events"] == program["calls"] == []
        assert program["qudits"] == [] and program["schedule"] == used["schedule"]
        json.dumps(program)
        emulation = lowered.export_to_emulator(controller=index)
        assert emulation["calls"] == [] and emulation["events"] == []


def test_a_program_of_calls_only_is_exported_by_the_controller_making_them():
    qpu = _three()
    lowered = pulse.compile(calls_only, quantum_system=qpu).lower(qpu.qudits[0])
    program = lowered.export_to_controller()
    assert [c["function"] for c in program["calls"]] == ["gain"]
    assert [e["kind"] for e in program["events"]] == ["submit", "answer"]
    assert lowered.export_to_controller(controller=1)["calls"] == []


# ── Loops ─────────────────────────────────────────────────────────────────────


def _paired_rounds(unroll_threshold: int = 0):
    """Rounds of a readout, a call and a drive on each controller, the second
    controller's drive the longer, the lines of each controller synced
    apart."""

    @pulse.kernel(unroll_threshold=unroll_threshold)
    def rounds(a, b, n: int):
        ra = get_readout_line(a)
        da = get_drive_line(a)
        rb = get_readout_line(b)
        db = get_drive_line(b)
        for _ in range(n):
            ma = readout(ra, square(40, 0.1))
            mb = readout(rb, square(40, 0.1))
            drive(da, square(8, decode.submit([ma]).result()))
            drive(db, square(24, decode.submit([mb]).result()))
            sync(ra, da)
            sync(rb, db)

    return rounds


def _timed_ops(lowered):
    import re

    return len(re.findall(r"= (?:pulse\.(?:drive|readout)|classical\.submit) ", lowered.mlir()))


def _submissions(lowered):
    return [(c.controller, c.submit_cycles, c.due_cycles) for c in lowered.classical_report()]


@pytest.mark.parametrize("schedule", ["asap", "alap", "rcp", "alap_rcp"])
def test_a_loop_whose_controllers_repeat_with_periods_of_their_own_stays_rolled(schedule):
    # Each controller's instance of the link keeps its own order, so the two
    # controllers' rounds are as two lines: each repeats with its own period.
    qpu = _device(True)

    def lowered(kernel, n):
        return pulse.compile(kernel, quantum_system=qpu, schedule=schedule).lower(
            qpu.qudits[0], qpu.qudits[2], n
        )

    kept = lowered(_paired_rounds(), 40)
    assert "scf.for" in kept.mlir()
    # The round, and backward the last round apart.
    assert _timed_ops(kept) == (6 if schedule in ("asap", "rcp") else 12)
    written_out = lowered(_paired_rounds(10**6), 40)
    assert "scf.for" not in written_out.mlir() and _timed_ops(written_out) == 240
    assert kept.schedule == written_out.schedule
    assert _submissions(kept) == _submissions(written_out)
    periods = {
        (call.controller, later.submit_cycles - call.submit_cycles)
        for call, later in zip(kept.classical_report(), kept.classical_report()[2:], strict=False)
    }
    assert len(periods) == 2 and {controller for controller, _ in periods} == {0, 1}
    # The module does not grow with the rounds.
    assert _timed_ops(lowered(_paired_rounds(), 4000)) == _timed_ops(lowered(_paired_rounds(), 400))
