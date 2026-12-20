# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The schedule passes place a ``pulse.call`` and keep it: the schedule of a
program whose gates are calls is the schedule of the same program with each
gate written where it is applied.

Each generated program (``_calls_kept_programs``) is scheduled three ways
under each policy, and the drives, readouts, waits and frame updates of the
controller export are compared: its gates as calls; each gate's operations
in a schedule block (the gate scheduled on its own, then placed whole); each
gate's operations in place (scheduled with the program around them).

Against the blocks the schedules are the same for every program. Against
the operations in place they are the same where every gate's own timing is
forced (``Program.rigid``): a gate that is a call is scheduled once, so the
distances between its operations are fixed, and in place each operation
moves on its own.

Two programs are compared another way (``ROLLED_FRAME_CHANGE``).
"""

from __future__ import annotations

import dataclasses

import cudaq_pulse as pulse
import pytest
from cudaq_pulse._call_schedule import CallSchedule
from cudaq_pulse._loops import schedule_of
from cudaq_pulse._native import _cudaq_pulse_native as native
from cudaq_pulse.compiler import ScheduledEvent
from cudaq_pulse.ops import (
    drive,
    get_drive_line,
    get_readout_line,
    readout,
    shift_phase,
    square,
    sync,
    wait,
)

from tests._calls_kept_programs import Program, calls_in_rounds_of_rounds, generate

# Programs whose written-out forms are placed wrongly today, calls or not: a
# frame change that follows a loop kept rolled, on a tone whose line the loop
# does not drive, is placed where that tone's last pulse ended (time 0 when
# there was none) and not after the syncs that hold its line since. With the
# calls kept it is placed after them, as it is in the written-out program
# once its loops are written out by hand. So these are compared with that
# program, and must differ from the rolled written-out forms: when those are
# placed right, this list goes.
ROLLED_FRAME_CHANGE = {25, 53}

PROGRAMS = generate(150)
POLICIES = ("asap", "alap", "rcp", "alap_rcp")
# Lanes for the policies with resource limits: few enough that gates wait.
LIMITS = {"max_drives": 2, "max_readouts": 1}


@pytest.fixture(scope="module")
def system():
    return pulse.quantum_system("transmon_surface17")


def scheduled(text: str, policy: str) -> str:
    """The module *text* scheduled under *policy* and verified."""
    module = native.MLIRPipeline().parse_to_module(text)
    module.schedule(policy, **(LIMITS if "rcp" in policy else {}))
    module.run_passes(["pulse-verify"])
    return module.print()


def events(text: str, program: Program, system) -> list[tuple]:
    loaded = pulse.load(text, entry="kernel", qudits=system.qudits[: program.qudits])
    return sorted(
        (e["kind"], e["line"], e["start_cycles"], e["duration_cycles"], tuple(e["iteration"]))
        for e in loaded.export_to_controller()["events"]
        if e["kind"] in ("drive", "readout", "wait", "frame_update")
    )


def compare(program: Program, policy: str, system, index: int = -1) -> None:
    text = program.text("kept")
    kept = scheduled(text, policy)
    # The calls stay calls (a loop's first round may be scheduled apart, with
    # calls of its own): no operation of a gate is written where it is
    # applied.
    assert kept.count("pulse.call @") >= text.count("pulse.call @")
    for op in ("pulse.drive ", "pulse.readout ", "pulse.wait ", "pulse.schedule_block"):
        assert kept.count(op) == text.count(op)
    with_calls = events(kept, program, system)
    assert with_calls
    if index in ROLLED_FRAME_CHANGE:
        assert program.rigid
        rolled = events(scheduled(program.text("in_place"), policy), program, system)
        assert with_calls != rolled
        flat = Program(
            program.qudits,
            [(None, steps * (trips or 1)) for trips, steps in program.runs],
            program.measured,
        )
        written = events(scheduled(flat.text("in_place"), policy), flat, system)
        # A loop written out has no rounds to name.
        assert sorted(e[:4] for e in with_calls) == sorted(e[:4] for e in written)
        return
    # The policies with resource limits take no schedule block.
    if "rcp" not in policy:
        assert with_calls == events(scheduled(program.text("blocks"), policy), program, system)
    if program.rigid:
        assert with_calls == events(scheduled(program.text("in_place"), policy), program, system)


@pytest.mark.each_value
@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize("part", range(6))
def test_a_program_schedules_as_its_gates_written_out(policy, part, system):
    for index in range(part, len(PROGRAMS), 6):
        compare(PROGRAMS[index], policy, system, index)


def test_the_programs_cover_what_they_are_for():
    rolled = [p for p in PROGRAMS if any(trips for trips, _ in p.runs)]
    assert len(PROGRAMS) == 150
    assert 40 < sum(p.rigid for p in PROGRAMS) < 110
    assert len(rolled) > 50
    assert any(p.measured is not None for p in PROGRAMS)
    used = {key for p in PROGRAMS for _, steps in p.runs for key, _, _ in steps}
    assert used == {"x", "h", "y", "rz", "cx", "cx_tuned", "cz"}


def _nodes(nodes) -> int:
    return sum(_nodes(node[1]) if len(node) == 2 else 1 for node in nodes)


@pytest.mark.parametrize("policy", POLICIES)
def test_the_schedule_read_through_calls_is_the_written_out_schedule(policy, system):
    """The event tree of a module with calls holds each called function
    once, and its reader gives the events, in the order, that the program
    with every call written out gives. (The functions and the nodes of
    the tree against the module's text: test/Python/calls_kept_tree_counts.py.)"""
    for program in PROGRAMS[::5]:
        module = native.MLIRPipeline().parse_to_module(program.text("kept"))
        module.schedule(policy, **(LIMITS if "rcp" in policy else {}))
        _, _, qudits = tree = module.event_tree(10_000)
        text = module.print()
        kept = schedule_of(tree, ScheduledEvent)
        assert type(kept) is CallSchedule
        loaded = pulse.load(text, entry="kernel", qudits=system.qudits[: program.qudits])
        # The module as scheduled names no qudit of a system yet: its lines
        # are those of the entry's arguments.
        assert set(qudits) == {-1}
        written = [dataclasses.replace(event, qudit=-1) for event in loaded.schedule]
        assert len(kept) == len(written)
        assert list(kept) == written
        for index in (0, len(written) // 2, -1):
            assert kept[index] == written[index]
        assert kept[1:5] == written[1:5]
        assert kept.latest_end() == max(event.end for event in written)
        assert kept.latest_end(timed_only=True) == kept.latest_end()


# Rounds of a call of x and of rz, which tests/test_program_tree.py reads.
_D, _T = "!pulse.drive_line", "!pulse.tone"
_TIMED = "pulse.schedule_state = #pulse.schedule_state<timed>"
_DRIVES = f"{_D}, !pulse.waveform, {_T} -> {_D}, {_T}"
_SQUARE = "i64, f64, f64 -> !pulse.waveform"


def _square(name: str, cycles: int) -> str:
    return (
        f"    %n{name} = arith.constant {cycles} : i64\n"
        f"    %a{name} = arith.constant 0.25 : f64\n"
        f"    %z{name} = arith.constant 0.0 : f64\n"
        f"    %w{name} = pulse.square %n{name}, %a{name}, %z{name} : {_SQUARE}\n"
    )


def _at(start: int, cycles: int) -> str:
    return f"<{{duration_cycles = {cycles} : i64, start_cycles = {start} : i64}}>"


X40 = (
    f"  func.func private @x(%d: {_D}, %t: {_T}) -> ({_D}, {_T}) attributes"
    f" {{pulse.length_cycles = 40 : i64, {_TIMED}}} {{\n"
    + _square("", 40)
    + f"    %d1, %t1 = pulse.drive %d, %w, %t {_at(0, 40)} : {_DRIVES}\n"
    f"    return %d1, %t1 : {_D}, {_T}\n  }}\n"
)
# A function that only changes a tone: it lasts no time.
RZ = (
    f"  func.func private @rz(%d: {_D}, %t: {_T}) -> ({_D}, {_T}) attributes"
    f" {{pulse.length_cycles = 0 : i64, {_TIMED}}} {{\n"
    "    %p = arith.constant 0.5 : f64\n"
    f"    %t1 = pulse.shift_phase %t, %p {_at(0, 0)} : {_T}, f64 -> {_T}\n"
    f"    return %d, %t1 : {_D}, {_T}\n  }}\n"
)


def _rounds_of_x_and_rz(rounds: int) -> str:
    return (
        "module {\n" + X40 + RZ + "  func.func @kernel(%q: !pulse.qudit, %other: !pulse.qudit) {\n"
        f"    %a, %at = pulse.get_drive_line %q : (!pulse.qudit) -> ({_D}, {_T})\n"
        f"    %b, %bt = pulse.get_drive_line %other : (!pulse.qudit) -> ({_D}, {_T})\n"
        "    %c0 = arith.constant 0 : index\n    %c1 = arith.constant 1 : index\n"
        f"    %cn = arith.constant {rounds} : index\n"
        f"    %out:4 = scf.for %i = %c0 to %cn step %c1 iter_args(%l = %a, %lt = %at, %m = %b,"
        f" %mt = %bt) -> ({_D}, {_T}, {_D}, {_T}) {{\n"
        f"      %x:2 = pulse.call @x(%l, %lt) : ({_D}, {_T}) -> ({_D}, {_T})\n"
        f"      %z:2 = pulse.call @rz(%x#0, %x#1) : ({_D}, {_T}) -> ({_D}, {_T})\n"
        # A change on a tone whose line the loop leaves alone.
        f"      %y:2 = pulse.call @rz(%m, %mt) : ({_D}, {_T}) -> ({_D}, {_T})\n"
        f"      scf.yield %z#0, %z#1, %y#0, %y#1 : {_D}, {_T}, {_D}, {_T}\n"
        "    }\n    return\n  }\n}\n"
    )


def _most_at_once(module, kind: str) -> int:
    """The most operations of *kind* a scheduled module without calls has
    at one instant."""
    edges = []
    for name, _, _, start, cycles in module.events():
        if name == kind and cycles > 0:
            edges += [(start, 1), (start + cycles, -1)]
    most = now = 0
    for _, step in sorted(edges):
        now += step
        most = max(most, now)
    return most


@pytest.mark.parametrize("policy", ("rcp", "alap_rcp"))
@pytest.mark.parametrize("drives", (1, 2))
def test_kept_calls_keep_the_resource_limits(policy, drives):
    """No generated program has more drives or readouts at once than may
    run at once, with its gates as calls."""
    for program in PROGRAMS[::3]:
        module = native.MLIRPipeline().parse_to_module(program.text("kept"))
        module.schedule(policy, max_drives=drives, max_readouts=1)
        module.run_passes(["pulse-expand-calls"])
        assert _most_at_once(module, "drive") <= drives
        assert _most_at_once(module, "readout") <= 1


# Rounds of rounds with a call in each (calls_in_rounds_of_rounds): a line
# that goes through both loops untouched, so that both carry lines that do
# not move alike; an inner loop whose lines all move alike; three loops.
ROUNDS_OF_ROUNDS = {
    "a line idle through both": {},
    "inner lines move alike": {"idle_through_inner": False},
    "three loops": {"middle": 6},
    # The inner loop reads a value the round around it has before the loop,
    # so its first round is simulated apart from its last ones.
    "three loops, the inner reads from before it": {"middle": 6, "reads_before": True},
    "three loops, the inner reads from before it, lines alike": {
        "middle": 6,
        "reads_before": True,
        "idle_through_inner": False,
    },
}


@pytest.mark.pairwise
@pytest.mark.parametrize("drives", (2, 3))
@pytest.mark.parametrize("outer", (3, 4, 5, 1000))
@pytest.mark.parametrize("shape", ROUNDS_OF_ROUNDS)
def test_a_call_in_rounds_of_rounds_starts_no_earlier_than_time_zero(shape, outer, drives):
    """Placed from the end under resource limits, the calls of every round
    take the lanes the schedule placed from the start frees in time: the
    first round's call starts at time zero, not before it, the schedule
    ends where the one placed from the start does, and it keeps the
    limits. The pass simulates the last rounds of each loop only; a loop
    tells the loops around it where its operations start in the rounds it
    left out."""
    program = calls_in_rounds_of_rounds(outer, **ROUNDS_OF_ROUNDS[shape])
    module = native.MLIRPipeline().parse_to_module(program)
    module.schedule("alap_rcp", max_drives=drives, max_readouts=1)
    module.run_passes(["pulse-verify"])
    forward = native.MLIRPipeline().parse_to_module(program)
    forward.schedule("rcp", max_drives=drives, max_readouts=1)
    for scheduled in (module, forward):
        scheduled.run_passes(["pulse-expand-calls"])
    events = list(module.events())
    assert min(start for _, _, _, start, _ in events) == 0
    assert max(start + cycles for *_, start, cycles in events) == max(
        start + cycles for *_, start, cycles in forward.events()
    )
    assert _most_at_once(module, "drive") <= drives
    assert _most_at_once(module, "readout") <= 1


# A function whose first drive, on its first line, starts at 100 and whose
# second, on its other line, at 10: written in place, the pass meets the one
# at 100 first.
_LATE_FIRST = (
    f"  func.func private @late_first(%x: {_D}, %xt: {_T}, %y: {_D}, %yt: {_T})"
    f" -> ({_D}, {_T}, {_D}, {_T}) attributes {{pulse.length_cycles = 110 : i64, {_TIMED}}} {{\n"
    + _square("", 10)
    + f"    %x1, %xt1 = pulse.drive %x, %w, %xt {_at(100, 10)} : {_DRIVES}\n"
    f"    %y1, %yt1 = pulse.drive %y, %w, %yt {_at(10, 10)} : {_DRIVES}\n"
    f"    return %x1, %xt1, %y1, %yt1 : {_D}, {_T}, {_D}, {_T}\n  }}\n"
)


def _late_first_program(called: bool) -> str:
    """A drive of 5 cycles on line z, then late_first on lines x and y,
    called or written in place, then a drive of 10 cycles on z."""
    if called:
        body = (
            f"    %c:4 = pulse.call @late_first(%x, %xt, %y, %yt)"
            f" : ({_D}, {_T}, {_D}, {_T}) -> ({_D}, {_T}, {_D}, {_T})\n"
        )
    else:
        body = (
            "    %n100 = arith.constant 100 : i64\n"
            "    %d100 = pulse.duration_from_int %n100 : (i64) -> !pulse.duration\n"
            "    %n10 = arith.constant 10 : i64\n"
            "    %d10 = pulse.duration_from_int %n10 : (i64) -> !pulse.duration\n"
            f"    %xw = pulse.wait %x, %d100 : ({_D}, !pulse.duration) -> {_D}\n"
            f"    %x1, %xt1 = pulse.drive %xw, %w, %xt : {_DRIVES}\n"
            f"    %yw = pulse.wait %y, %d10 : ({_D}, !pulse.duration) -> {_D}\n"
            f"    %y1, %yt1 = pulse.drive %yw, %w, %yt : {_DRIVES}\n"
        )
    return (
        "module attributes {pulse.control_system = #pulse.control_system<"
        "clock_period_fs = 1000000, lines = ["
        + ", ".join(f"#pulse.line<drive, qudits = [{q}], controller = 0>" for q in range(3))
        + "]>} {\n"
        + (_LATE_FIRST if called else "")
        + "  func.func @kernel() {\n"
        + "".join(
            f"    %q{q} = pulse.qudit_alloc {{qudit = {q} : i64}} : !pulse.qudit\n"
            for q in range(3)
        )
        + f"    %lz, %lzt = pulse.get_drive_line %q0 : (!pulse.qudit) -> ({_D}, {_T})\n"
        f"    %x, %xt = pulse.get_drive_line %q1 : (!pulse.qudit) -> ({_D}, {_T})\n"
        f"    %y, %yt = pulse.get_drive_line %q2 : (!pulse.qudit) -> ({_D}, {_T})\n"
        + _square("5", 5)
        + _square("", 10)
        + f"    %z1, %zt1 = pulse.drive %lz, %w5, %lzt : {_DRIVES}\n"
        + body
        + f"    %z2, %zt2 = pulse.drive %z1, %w, %zt1 : {_DRIVES}\n"
        "    return\n  }\n}\n"
    )


def test_a_call_takes_its_lanes_in_the_order_of_its_body():
    """On two drive lanes, the drive on z leaves one lane free from 5 and
    the other from 0. Written in place, late_first's drive at 100 (first in
    its body) takes the lane freed last, the one free from 5, and its drive
    at 10 the other: both lanes are taken until 20 at least, so the second
    drive on z, ready at 5, starts at 20. The call takes its lanes as its
    body written in place does; taking them in the order of their starts,
    the drive at 10 would take the lane free from 5 and the one at 100 that
    lane again, leaving the other free for the drive on z at 5. (From the
    start only: placed from the end, the waits written in place before
    late_first's drives stretch, and the call's drives keep their
    distances.)"""
    events = {}
    for called in (True, False):
        module = native.MLIRPipeline().parse_to_module(_late_first_program(called))
        module.schedule("rcp", max_drives=2, max_readouts=1)
        module.run_passes(["pulse-verify", "pulse-expand-calls"])
        # The drives: written in place, the waits before late_first's
        # drives are events of their own.
        events[called] = sorted(e for e in module.events() if e[0] == "drive")
    assert events[True] == events[False]
    assert [e[3] for e in events[True] if e[2] == 0] == [0, 20]


def test_the_pass_fails_rather_than_write_a_start_before_time_zero(monkeypatch):
    """A random program (seed 228 of the scheduler fuzz) whose rounds placed
    from the end under alap_rcp would start an operation before time zero
    in a round the inner loop left out; the inner loop tells the outer one
    where its operations start there, and the pass keeps the schedule
    placed from the start. With the test hook the inner loop tells the
    outer one nothing: the start would be written at -956, and the pass
    fails."""
    from tests.test_skip_walk_agree import program

    text, cases = program(228)
    limits = dict(cases)["alap_rcp"]
    monkeypatch.setenv("CUDAQ_PULSE_TEST_FORGET_SKIPPED_STARTS", "1")
    module = native.MLIRPipeline().parse_to_module(text)
    with pytest.raises(
        RuntimeError,
        match="the schedule pass placed this operation before time zero: start -956; the "
        "schedule that starts every operation as late as possible does not fit here",
    ):
        module.schedule("alap_rcp", **limits)
    monkeypatch.delenv("CUDAQ_PULSE_TEST_FORGET_SKIPPED_STARTS")
    module = native.MLIRPipeline().parse_to_module(text)
    module.schedule("alap_rcp", **limits)
    module.run_passes(["pulse-verify"])


def _four_qudits(control_system):
    from cudaq_pulse.quantum_systems import PhysicalQudit

    qudits = {
        i: PhysicalQudit(i, 4.6e9 + 7.0e7 * i, 40.0, 20.0, anharmonicity_hz=-2.1e8)
        for i in range(4)
    }
    return pulse.quantum_system(
        name="four", qudits=qudits, clock_ghz=2.0, control_system=control_system
    )


def _controller(qudits, **options):
    return pulse.Controller(drive_lines=qudits, readout_lines=qudits, max_amplitude=1.0, **options)


@pulse.kernel
def loops_in_a_measured_arm(q0, q1, q2, q3):
    a, c, r = get_drive_line(q0), get_drive_line(q2), get_readout_line(q0)
    m = readout(r, square(16, 0.05))
    if m:
        for _ in range(3):
            for _ in range(4):
                drive(c, square(8, 0.1))
                drive(a, square(24, 0.2))


@pulse.kernel
def loops_in_an_arm_in_an_arm(q0, q1, q2, q3):
    a, d = get_drive_line(q0), get_drive_line(q3)
    r, s = get_readout_line(q0), get_readout_line(q2)
    m = readout(r, square(40, 0.05))
    if m:
        m2 = readout(s, square(24, 0.05))
        if m2:
            for _ in range(3):
                for _ in range(4):
                    readout(s, square(24, 0.05))
                sync(r, a)
    drive(d, square(24, 0.15))


def _two_controllers():
    return pulse.ControlSystem(
        controllers=[
            _controller([1, 3], feedback_latency_cycles=12),
            _controller([0, 2], peer_latency_cycles=24, clock_ghz=1.0),
        ],
        reference_clock_ghz=1.0,
    )


def _three_controllers():
    return pulse.ControlSystem(
        controllers=[
            _controller([0], feedback_latency_cycles=8, peer_latency_cycles={1: 20, 2: 60}),
            _controller(
                [1, 2], cycles_per_timestep=2, feedback_latency_cycles=0, peer_latency_cycles=36
            ),
            _controller([3], cycles_per_timestep=4, feedback_latency_cycles=24),
        ],
        reference_clock_ghz=2.0,
    )


@pytest.mark.each_value
@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize(
    "kernel, machine, late",
    [
        (loops_in_a_measured_arm, _two_controllers, ("drive", 1, 208, 8)),
        (loops_in_an_arm_in_an_arm, _three_controllers, ("drive", 1, 356, 24)),
    ],
    ids=["two controllers", "three controllers"],
)
def test_loops_in_a_measured_arm_on_several_controllers_are_scheduled_as_written_out(
    kernel, machine, late, policy
):
    """A loop in a kept loop in an arm that waits for a readout, on several
    controllers: kept, its operations start where the same rounds written
    out start. Under ``alap`` the operations of the controller that the
    answer reaches late start late, not at their earliest cycles."""
    system = _four_qudits(machine())
    events = []
    for threshold in (0, 10**6):
        lowered = pulse.compile(
            kernel, quantum_system=system, schedule=policy, passes=(), unroll_threshold=threshold
        ).lower(*system.qudits[:4])
        events.append(
            sorted((e.kind, e.line, e.start_cycles, e.duration_cycles) for e in lowered.schedule)
        )
    assert events[0] == events[1]
    if policy == "alap":
        assert late in events[0]


@pulse.kernel
def rounds_of_rounds_in_a_measured_arm(q0, q1, q2, q3):
    c, d, r = get_drive_line(q2), get_drive_line(q3), get_readout_line(q0)
    m = readout(r, square(16, 0.05))
    if m:
        for _ in range(3):
            for _ in range(3):
                drive(d, square(8, 0.15))
            wait(c, 4)


@pytest.mark.each_value
@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize(
    "machine",
    [
        lambda: None,
        lambda: pulse.ControlSystem(controllers=[_controller([0, 1, 2, 3])]),
        lambda: pulse.ControlSystem(
            controllers=[
                _controller([0, 1, 2, 3], feedback_latency_cycles=20, cycles_per_timestep=4)
            ],
            reference_clock_ghz=2.0,
        ),
    ],
    ids=["no controller", "one controller", "one controller with a feedback latency"],
)
def test_rounds_of_rounds_in_a_measured_arm_are_scheduled_as_written_out(machine, policy):
    """A loop of loops in an arm that waits for a readout, its outer round
    also on a line the inner loop leaves alone, on one controller or none:
    kept, it is scheduled as its rounds written out. Under ``alap`` the
    readout starts at 0 and the drives as late as the rounds allow; with a
    feedback latency every drive comes after the answer."""
    from cudaq_pulse.quantum_systems import PhysicalQudit

    qudits = {
        i: PhysicalQudit(i, 4.6e9 + 7.0e7 * i, 40.0, 20.0, anharmonicity_hz=-2.1e8)
        for i in range(4)
    }
    control_system = machine()
    options = {} if control_system is None else {"control_system": control_system}
    system = pulse.quantum_system(name="four", qudits=qudits, clock_ghz=2.0, **options)
    events = []
    for threshold in (0, 10**6):
        lowered = pulse.compile(
            rounds_of_rounds_in_a_measured_arm,
            quantum_system=system,
            schedule=policy,
            passes=(),
            unroll_threshold=threshold,
        ).lower(*system.qudits[:4])
        events.append(
            sorted((e.kind, e.line, e.start_cycles, e.duration_cycles) for e in lowered.schedule)
        )
    assert events[0] == events[1]
    readouts = [e for e in events[0] if e[0] == "readout"]
    assert len(readouts) == 1 and len(events[0]) == 1 + 9 + 3
    if policy in ("alap", "alap_rcp"):
        assert readouts[0][2] == 0


@pulse.kernel
def syncs_in_rounds_of_rounds_in_an_arm(q0, q1, q2, q3):
    a, b = get_drive_line(q0), get_drive_line(q1)
    c, d = get_drive_line(q2), get_drive_line(q3)
    r = get_readout_line(q0)
    drive(b, square(4, 0.15))
    m = readout(r, square(48, 0.05))
    if m:
        for _ in range(7):
            drive(d, square(4, 0.1))
            for _ in range(4):
                sync(c, r, a)
                sync(c, a)
                drive(a, square(8, 0.2))
            drive(b, square(12, 0.2))
            wait(a, 12)


@pulse.kernel
def a_loop_of_loops_whose_rounds_sync_a_line_after(q0, q1, q2, q3):
    b, c, d = get_drive_line(q1), get_drive_line(q2), get_drive_line(q3)
    r, s = get_readout_line(q0), get_readout_line(q2)
    drive(b, square(4, 0.15))
    drive(b, square(4, 0.1))
    m = readout(r, square(16, 0.05))
    if m:
        for _ in range(5):
            for _ in range(4):
                drive(d, square(8, 0.15))
            sync(s, c)
    drive(c, square(12, 0.1))


@pulse.kernel
def three_loops_deep_in_an_arm(q0, q1, q2, q3):
    b, d = get_drive_line(q1), get_drive_line(q3)
    r, s = get_readout_line(q0), get_readout_line(q2)
    m = readout(r, square(40, 0.05))
    if m:
        for _ in range(13):
            for _ in range(3):
                shift_phase(b.tone, 1.0)
                drive(d, square(12, 0.1))
                for _ in range(3):
                    readout(s, square(24, 0.05))
                    shift_phase(d.tone, 0.25)
                    drive(d, square(16, 0.2))


def _two_plain_controllers():
    return pulse.ControlSystem(controllers=[_controller([0, 1]), _controller([2, 3])])


@pytest.mark.parametrize(
    "kernel, machine",
    [
        (syncs_in_rounds_of_rounds_in_an_arm, _two_plain_controllers),
        (syncs_in_rounds_of_rounds_in_an_arm, _three_controllers),
        (a_loop_of_loops_whose_rounds_sync_a_line_after, _two_plain_controllers),
        (a_loop_of_loops_whose_rounds_sync_a_line_after, _three_controllers),
        (three_loops_deep_in_an_arm, _two_controllers),
        (three_loops_deep_in_an_arm, _three_controllers),
    ],
    ids=[
        "syncs in rounds of rounds, two controllers",
        "syncs in rounds of rounds, three controllers",
        "a sync after an inner loop, two controllers",
        "a sync after an inner loop, three controllers",
        "three loops deep, two controllers",
        "three loops deep, three controllers",
    ],
)
def test_rounds_an_inner_loop_leaves_out_start_each_controller_in_the_arm(kernel, machine):
    """Under ``alap`` on several controllers, a loop in a kept loop in a
    measured arm: the rounds the inner loop leaves out, their operations and
    their syncs, start each controller's part of the arm where the rounds
    written out start it, also two loops deep."""
    system = _four_qudits(machine())
    events = []
    for threshold in (0, 10**6):
        lowered = pulse.compile(
            kernel, quantum_system=system, schedule="alap", passes=(), unroll_threshold=threshold
        ).lower(*system.qudits[:4])
        events.append(
            sorted((e.kind, e.line, e.start_cycles, e.duration_cycles) for e in lowered.schedule)
        )
    assert events[0] == events[1]


@pulse.kernel
def loops_that_read_a_measurement_from_before_them(q0, q1, q2, q3):
    a, b = get_drive_line(q0), get_drive_line(q1)
    r, s = get_readout_line(q0), get_readout_line(q2)
    m0 = readout(r, square(16, 0.05))
    if m0:
        for _ in range(5):
            n = readout(s, square(16, 0.05))
            if n:
                wait(s, 4)
            for _ in range(5):
                for _ in range(4):
                    if n:
                        drive(a, square(4, 0.1))
            drive(b, square(12, 0.2))


def test_the_first_round_of_a_loop_simulated_apart_starts_its_controller_in_the_arm():
    """Under ``alap`` on two controllers, in a measured arm: the two inner
    loops read ``n``, measured before them, and so simulate their first round
    apart from the rest. The starts of that first round in the rounds they
    leave out keep their controller for the loop around, so each round's
    readout starts where the rounds written out start it."""
    system = _four_qudits(_two_controllers())
    events = []
    for threshold in (0, 10**6):
        lowered = pulse.compile(
            loops_that_read_a_measurement_from_before_them,
            quantum_system=system,
            schedule="alap",
            passes=(),
            unroll_threshold=threshold,
        ).lower(*system.qudits[:4])
        events.append(
            sorted((e.kind, e.line, e.start_cycles, e.duration_cycles) for e in lowered.schedule)
        )
    readouts = sorted(start for kind, _, start, _ in events[0] if kind == "readout")
    assert readouts[:5] == [0, 16, 96, 176, 256]
    assert events[0] == events[1]


def _loops_in_an_arm_after_a_wait(unroll_threshold: int):
    from tests.test_run_time_waits_across_controllers import when_it_comes

    @pulse.kernel(unroll_threshold=unroll_threshold)
    def loops_in_an_arm_after_a_wait(a, b):
        ra, da = get_readout_line(a), get_drive_line(a)
        rb, db = get_readout_line(b), get_drive_line(b)
        m = readout(ra, square(40, 0.1))
        if when_it_comes.submit([m]).result()[0]:
            drive(da, square(8, 0.1))
        n = readout(rb, square(40, 0.1))
        if n:
            for _ in range(3):
                for _ in range(4):
                    drive(db, square(8, 0.1))
                drive(da, square(8, 0.1))

    return loops_in_an_arm_after_a_wait


@pytest.mark.parametrize("policy", POLICIES)
def test_loops_in_an_arm_after_a_run_time_wait_on_another_controller_are_scheduled_as_written_out(
    policy,
):
    """An answer taken when it comes on the first of two controllers, then a
    loop of loops in an arm on the second controller's readout that drives on
    both: kept, its rounds start where the same rounds written out start, and
    the second controller's pulses start once it can know the wait ended
    (its peer latency and both start uncertainties: 11 cycles)."""
    from tests.test_run_time_waits_across_controllers import _SLOW, _device

    qpu = _device(False, **_SLOW)
    schedules = []
    for threshold in (0, 10**6):
        lowered = pulse.compile(
            _loops_in_an_arm_after_a_wait(threshold), quantum_system=qpu, schedule=policy, passes=()
        ).lower(qpu.qudits[0], qpu.qudits[2])
        schedules.append(lowered.schedule)
    assert schedules[0] == schedules[1]
    (answer,) = [e for e in schedules[0] if e.kind == "answer"]
    other = [e.start_cycles for e in schedules[0] if e.kind in ("drive", "readout") and e.line >= 2]
    assert len(other) == 1 + 12
    assert min(other) - (answer.start_cycles + answer.duration_cycles) >= 11
