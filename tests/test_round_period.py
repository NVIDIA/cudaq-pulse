# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``pulse.round_period(duration)``: a kernel states the period of the loop it
is written in.

The statement stands anywhere at the top level of a loop the kernel keeps as
a loop and becomes the loop's ``pulse.period_cycles``: each round starts one
period after the one before, under all four policies. Written in a branch,
twice, in a function the loop calls, outside a loop or in a loop written out
round by round, it is refused by name; a round longer than the period is
refused naming the kernel line that states it. In a kernel with its own
schedule, the kernels scheduled before it keep theirs.
"""

from __future__ import annotations

import cudaq_pulse as pulse
import pytest
from cudaq_pulse.controller import ControllerLimitError, DriveLine, ReadoutLine
from cudaq_pulse.ops import drive, get_drive_line, get_readout_line, readout, square, sync, wait

from tests._handles import Q
from tests._work import native_seconds_each

POLICIES = ("asap", "alap", "rcp", "alap_rcp")


@pytest.fixture(scope="module")
def system():
    return pulse.quantum_system("transmon_surface17")


@pulse.kernel(unroll_threshold=0)
def rounds(a, b):
    da, db = get_drive_line(a), get_drive_line(b)
    for _ in range(3):
        drive(da, square(40, 0.25))
        pulse.round_period(72)
        drive(db, square(16, 0.1))
    drive(da, square(40, 0.25))
    drive(db, square(16, 0.1))


def starts(program, qudit):
    return sorted(e.start_cycles for e in program.schedule if e.qudit == qudit)


@pytest.mark.parametrize("policy", POLICIES)
def test_a_kernel_states_the_period_of_its_loop(system, policy):
    program = pulse.compile(rounds, quantum_system=system, schedule=policy).lower(
        system.qudits[0], system.qudits[1]
    )
    # Rounds 72 cycles apart; each line leaves the loop once its last round
    # is done with it: a at 184, b at 160. As late as possible b's rounds end
    # with the program.
    late = policy in ("alap", "alap_rcp")
    assert starts(program, 0) == [0, 72, 144, 184]
    assert starts(program, 1) == ([48, 120, 192, 208] if late else [0, 72, 144, 160])


def test_the_period_is_a_number_of_cycles_or_a_time(system):
    @pulse.kernel(unroll_threshold=0)
    def in_ns(a):
        d = get_drive_line(a)
        for _ in range(3):
            pulse.round_period(36 * pulse.ns)
            drive(d, square(40, 0.25))

    program = pulse.compile(in_ns, quantum_system=system, schedule="asap").lower(system.qudits[0])
    # 36 ns of the 2 GHz program clock.
    assert starts(program, 0) == [0, 72, 144]


def _refusal(system, kernel, *qudits):
    with pytest.raises(pulse.CompilationError) as refused:
        pulse.compile(kernel, quantum_system=system).lower(*qudits)
    return refused.value


def test_in_a_branch_it_is_refused(system):
    @pulse.kernel(unroll_threshold=0)
    def in_branch(a):
        d, r = get_drive_line(a), get_readout_line(a)
        for _ in range(3):
            if readout(r, square(64, 0.1)):
                pulse.round_period(200)
            drive(d, square(40, 0.25))

    error = _refusal(system, in_branch, system.qudits[0])
    assert str(error).startswith(
        "pulse.round_period() states the period of the loop it is in and cannot depend on a "
        "condition; write it in the loop's body"
    )


def test_written_twice_it_is_refused_naming_both_lines(system):
    @pulse.kernel(unroll_threshold=0)
    def twice(a):
        d = get_drive_line(a)
        for _ in range(3):
            pulse.round_period(72)
            drive(d, square(40, 0.25))
            pulse.round_period(80)

    error = _refusal(system, twice, system.qudits[0])
    message = str(error)
    assert "pulse.round_period() is written twice in this loop (lines " in message
    first, second = (int(n) for n in message.split("(lines ")[1].split(")")[0].split(" and "))
    assert second - first == 2, message


def _helper(d):
    pulse.round_period(72)
    drive(d, square(40, 0.25))


def test_in_a_function_the_loop_calls_it_is_refused(system):
    @pulse.kernel(unroll_threshold=0)
    def in_helper(a):
        d = get_drive_line(a)
        for _ in range(3):
            _helper(d)

    error = _refusal(system, in_helper, system.qudits[0])
    assert str(error).startswith(
        "pulse.round_period() states the period of the loop it is written in; write it in "
        "the loop's body, not in _helper, which the loop calls"
    )


@pytest.mark.parametrize("where", ["outside", "written_out", "inner_written_out"])
def test_outside_a_loop_kept_as_a_loop_it_is_refused(system, where):
    @pulse.kernel
    def outside(a):
        pulse.round_period(72)
        drive(get_drive_line(a), square(40, 0.25))

    @pulse.kernel
    def written_out(a):
        # Two rounds of three calls: short enough to be written out.
        d = get_drive_line(a)
        for _ in range(2):
            pulse.round_period(72)
            drive(d, square(40, 0.25))

    @pulse.kernel(unroll_threshold=0)
    def inner_written_out(a):
        # The inner loop reads its variable, so its rounds are written out.
        d = get_drive_line(a)
        for _ in range(4):
            for k in range(2):
                pulse.round_period(48)
                drive(d, square(40 + 8 * k, 0.25))

    kernel = {"outside": outside, "written_out": written_out}.get(where, inner_written_out)
    error = _refusal(system, kernel, system.qudits[0])
    assert str(error).startswith(
        "pulse.round_period() states the period of the for loop it is written in, and it is "
        "not in a loop kept as a loop"
    ), str(error)


def test_a_period_known_only_at_the_call_or_not_positive_is_refused(system):
    @pulse.kernel(unroll_threshold=0)
    def from_value(a, period: float):
        d = get_drive_line(a)
        for _ in range(3):
            pulse.round_period(period)
            drive(d, square(40, 0.25))

    @pulse.kernel(unroll_threshold=0)
    def zero(a):
        d = get_drive_line(a)
        for _ in range(3):
            pulse.round_period(0)
            drive(d, square(40, 0.25))

    with pytest.raises(pulse.CompilationError, match="needs a period known while the kernel"):
        pulse.compile(from_value, quantum_system=system).lower(system.qudits[0], 72.0)
    error = _refusal(system, zero, system.qudits[0])
    assert "a loop's period is a positive number of cycles or a time, got 0" in str(error)


def test_a_round_longer_than_its_period_is_refused_naming_the_statement(system):
    @pulse.kernel(unroll_threshold=0)
    def too_short(a):
        d = get_drive_line(a)
        for _ in range(3):
            pulse.round_period(16)
            drive(d, square(40, 0.25))

    error = _refusal(system, too_short, system.qudits[0])
    assert str(error).startswith("kernel 'too_short' cannot keep the period a loop states")
    (problem,) = error.problems
    assert problem.message == (
        "this loop states a period of 16 cycles, and one round of it needs 40 (24 more)"
    )
    # The least period that holds, in ns of the program clock.
    assert problem.fix == (
        f"raise its pulse.round_period() to at least {40 / system.clock_ghz:g} ns, or shorten "
        "the round"
    )
    assert problem.source == "pulse.round_period(16)"
    assert problem.file == __file__


@pytest.mark.parametrize(
    ("clock_ghz", "least"),
    [(2.0, "35.5 ns"), (1.8, "71 cycles (39.4444 ns)"), (2.4, "71 cycles (29.5833 ns)")],
)
def test_the_least_period_a_refusal_names_is_one_the_loop_keeps(clock_ghz, least):
    a = pulse.quantum_system("transmon_surface17", clock_ghz=clock_ghz).qudits[0]

    def kernel(period):
        @pulse.kernel(unroll_threshold=0)
        def round_of_71(a):
            d = get_drive_line(a)
            for _ in range(3):
                pulse.round_period(period)
                drive(d, square(71, 0.25))

        return round_of_71

    with pytest.raises(pulse.CompilationError) as caught:
        kernel(16).lower(a)
    (problem,) = caught.value.problems
    assert problem.fix == (
        f"raise its pulse.round_period() to at least {least}, or shorten the round"
    )
    number, unit = least.split()[:2]
    kernel(int(number) if unit == "cycles" else float(number) * pulse.ns).lower(a)


@pulse.kernel(schedule="alap")
def _late(a, b):
    drive(get_drive_line(a), square(80, 0.25))
    drive(get_drive_line(b), square(16, 0.1))


@pulse.kernel(schedule="asap")
def _first(a, b):
    _late(a, b)


def _after_blocks(stated):
    @pulse.kernel(schedule="asap", unroll_threshold=0)
    def periodic(a):
        d = get_drive_line(a)
        for _ in range(3):
            drive(d, square(40, 0.25))
            if stated:
                pulse.round_period(72)

    @pulse.kernel(unroll_threshold=0)
    def top(a, b):
        _first(a, b)
        periodic(a)

    return top


@pytest.mark.parametrize("policy", ["asap", "alap"])
def test_in_a_kernel_with_its_own_schedule_it_leaves_the_kernels_before_it_alone(system, policy):
    def lowered(stated):
        kernel = _after_blocks(stated)
        compiled = pulse.compile(kernel, quantum_system=system, schedule=policy)
        return compiled.lower(system.qudits[0], system.qudits[1])

    stated, plain = lowered(True), lowered(False)
    # The kernel before keeps its own schedule, the one inside it as late as
    # possible: b's drive ends with a's, at 80.
    assert starts(stated, 1) == starts(plain, 1) == [64]
    assert starts(plain, 0) == [0, 80, 120, 160]
    assert starts(stated, 0) == [0, 80, 152, 224]


def test_outside_a_kernel_it_raises():
    with pytest.raises(pulse.CompilationError, match="in the body of a @cudaq_pulse.kernel"):
        pulse.round_period(72)


# ── Line delays, lanes, grids and controllers ──────────────────────────────


def _held(period):
    @pulse.kernel(unroll_threshold=0)
    def held(a, b):
        da, db = get_drive_line(a), get_drive_line(b)
        for _ in range(3):
            pulse.round_period(period)
            drive(da, square(40, 0.25))
            drive(db, square(40, 0.25))
        drive(da, square(16, 0.1))

    return held


@pytest.mark.parametrize("policy", POLICIES)
def test_a_line_delay_moves_every_round_alike_and_takes_no_time_from_one(policy):
    # Line a is 1.5 ns (3 cycles) late: each of its drives starts 3 cycles
    # later than scheduled, every round alike, and a round still holds each
    # line for 40 of its 40.
    box = pulse.Controller(
        drive_lines=[DriveLine(0, delay_ns=1.5), 1], readout_lines=[0, 1], max_amplitude=1.0
    )
    system = pulse.ControlSystem(controllers=[box])
    program = pulse.compile(_held(40), schedule=policy, control_system=system).lower(Q[0], Q[1])
    a, b = starts(program, 0), starts(program, 1)
    assert [a[1] - a[0], a[2] - a[1], b[1] - b[0], b[2] - b[1]] == [40] * 4, (a, b)
    assert a[0] == 3 and a[3] == 123, a
    (loop,) = program.timing.loops
    assert (loop.period_cycles, loop.held_cycles) == (40, 40)
    assert "one holds a line for at most 40" in str(program.timing)
    wide = pulse.compile(_held(200), schedule=policy, control_system=system).lower(Q[0], Q[1])
    (loop,) = wide.timing.loops
    assert (loop.period_cycles, loop.held_cycles) == (200, 40)


def _inner(rounds):
    @pulse.kernel(unroll_threshold=0)
    def inner(a, b):
        da, db = get_drive_line(a), get_drive_line(b)
        for _ in range(10):
            pulse.round_period(40 * rounds + 80)
            for _ in range(rounds):
                drive(da, square(40, 0.25))
            drive(da, square(40, 0.25))
        drive(db, square(30, 0.1))

    return inner


@pytest.mark.parametrize("policy", ("rcp", "alap_rcp"))
def test_under_resource_limits_a_round_of_many_inner_rounds_costs_what_a_few_do(policy):
    # One drive at a time: b's drive takes the lane where the rounds leave it
    # idle, however many inner rounds there are, and 1e8 inner rounds cost
    # what 100 do.
    system = pulse.ControlSystem(
        controllers=[
            pulse.Controller(drive_lines=range(4), readout_lines=range(4), max_amplitude=1.0)
        ],
        max_concurrent_drives=1,
    )
    runs = {}
    for rounds in (100, 5000, 10**8):

        def run(rounds=rounds):
            return pulse.compile(_inner(rounds), schedule=policy, control_system=system).lower(
                Q[0], Q[1]
            )

        runs[rounds] = run
        program = run()
        if rounds == 10**8:
            continue
        # a's rounds start one period apart, and no drive overlaps another.
        period = 40 * rounds + 80
        a = sorted(e.start_cycles for e in program.schedule if e.qudit == 0)
        firsts = a[:: rounds + 1][:10]
        assert all(y - x == period for x, y in zip(firsts, firsts[1:], strict=False)), firsts
        spans = sorted(
            (e.start_cycles, e.start_cycles + e.duration_cycles)
            for e in program.schedule
            if e.kind == "drive"
        )
        assert all(x[1] <= y[0] for x, y in zip(spans, spans[1:], strict=False)), (policy, rounds)
    timings = native_seconds_each({k: runs[k] for k in (100, 10**8)})
    assert timings[10**8] < 3 * timings[100] + 0.002, timings


def _two_controllers(**own):
    return pulse.ControlSystem(
        controllers=[
            pulse.Controller(
                drive_lines=[0, 1],
                readout_lines=[0, 1],
                cycles_per_timestep=4,
                clock_skew_cycles=2,
                max_amplitude=1.0,
                **own,
            ),
            pulse.Controller(
                drive_lines=[2, 3],
                readout_lines=[2, 3],
                cycles_per_timestep=8,
                clock_skew_cycles=3,
                max_amplitude=1.0,
                **own,
            ),
        ]
    )


def test_a_period_is_on_the_grid_of_the_lines_its_round_uses():
    # Lines of controllers[0] step by 4 cycles, those of controllers[1] by 8:
    # a loop on controllers[0]'s lines may state 404, one on a line of
    # controllers[1] may not.
    system = _two_controllers()
    program = pulse.compile(_held(404), schedule="asap", control_system=system).lower(Q[0], Q[1])
    assert starts(program, 0) == [0, 404, 808, 848]
    with pytest.raises(pulse.CompilationError) as refused:
        pulse.compile(_held(404), schedule="asap", control_system=system).lower(Q[0], Q[2])
    assert (
        "this loop states a period of 404 cycles, and that is not a whole number of steps of "
        "the grid of the lines its body uses (8 cycles); state a multiple of 8"
    ) in str(refused.value)


def _feedback(period):
    # The readout on controllers[0], the drive it decides on controllers[1].
    @pulse.kernel(unroll_threshold=0)
    def feedback(a, b):
        ra, db = get_readout_line(a), get_drive_line(b)
        for _ in range(3):
            pulse.round_period(period)
            if readout(ra, square(64, 0.1)):
                drive(db, square(40, 0.25))

    return feedback


@pytest.mark.parametrize("tolerance", [0, 3])
def test_each_controller_holds_its_rounds_to_the_period_on_its_own_clock(tolerance):
    # The round boundary is no sync: each controller starts its rounds one
    # period apart on its own clock, the two within their start
    # uncertainty, and feedback across them keeps its latency.
    system = _two_controllers(alignment_tolerance_cycles=tolerance)
    for kernel, period in ((_held(48), 48), (_feedback(400), 400)):
        program = pulse.compile(kernel, schedule="asap", control_system=system).lower(Q[0], Q[2])
        for qudit in (0, 2):
            got = sorted(e.start_cycles for e in program.schedule if e.qudit == qudit)[:3]
            assert [got[1] - got[0], got[2] - got[1]] == [period, period], (qudit, got)


@pulse.kernel(unroll_threshold=0)
def _synced_inside(a, b):
    da, db = get_drive_line(a), get_drive_line(b)
    for _ in range(3):
        pulse.round_period(400)
        drive(da, square(200, 0.25))
        sync(da, db)
        drive(db, square(40, 0.25))


def test_a_sync_in_a_round_keeps_its_own_alignment_check():
    with pytest.raises(ControllerLimitError) as caught:
        pulse.compile(_synced_inside, schedule="asap", control_system=_two_controllers()).lower(
            Q[0], Q[2]
        )
    assert caught.value.violations[0].startswith(
        "controllers[0]: the sync at 200 lines up the drive on line 0 with the pulses of "
        "controllers[1]"
    ), caught.value.violations
    pulse.compile(
        _synced_inside,
        schedule="asap",
        control_system=_two_controllers(alignment_tolerance_cycles=4),
    ).lower(Q[0], Q[2])


def _penalized(lanes, penalty):
    return pulse.ControlSystem(
        controllers=[
            pulse.Controller(drive_lines=range(4), readout_lines=range(4), max_amplitude=1.0)
        ],
        max_concurrent_drives=lanes,
        line_switch_penalty_cycles=penalty,
    )


def _inner_on_lines(period, two, inner):
    @pulse.kernel(unroll_threshold=0)
    def rounds(a, b):
        da, db = get_drive_line(a), get_drive_line(b)
        for _ in range(4):
            if period:
                pulse.round_period(period)
            for _ in range(inner):
                drive(da, square(20, 0.25))
                if two:
                    drive(db, square(20, 0.25))
                wait(da, 20)
            drive(da, square(40, 0.25))

    return rounds


@pytest.mark.pairwise
@pytest.mark.parametrize("inner", [100, 4097])
@pytest.mark.parametrize("policy", ["rcp", "alap_rcp"])
@pytest.mark.parametrize(
    ("two", "lanes", "penalty"), [(True, 2, 8), (True, 3, 8), (True, 2, 30), (False, 1, 8)]
)
def test_the_switch_penalty_between_rounds_costs_what_it_does_without_a_period(
    two, lanes, penalty, policy, inner
):
    # The rounds of the loop without a period come out some number of cycles
    # apart under the switch penalty and lanes; stating that period holds.
    system = _penalized(lanes, penalty)
    plain = pulse.compile(
        _inner_on_lines(0, two, inner), schedule=policy, control_system=system
    ).lower(Q[0], Q[1])
    a = sorted(e.start_cycles for e in plain.schedule if e.kind == "drive" and e.qudit == 0)
    period = a[2 * (inner + 1)] - a[inner + 1]
    held = pulse.compile(
        _inner_on_lines(period, two, inner), schedule=policy, control_system=system
    ).lower(Q[0], Q[1])
    a = sorted(e.start_cycles for e in held.schedule if e.kind == "drive" and e.qudit == 0)
    assert [a[k * (inner + 1)] - a[(k - 1) * (inner + 1)] for k in (1, 2, 3)] == [period] * 3


@pytest.mark.parametrize("policy", ("rcp", "alap_rcp"))
def test_a_switch_penalty_past_the_period_is_named(policy):
    # One lane: the 8 cycles it rests after a round's last pulse hold the
    # next round 8 cycles later, as in the loop without a period.
    system = _penalized(1, 8)
    with pytest.raises(pulse.CompilationError) as refused:
        pulse.compile(_inner_on_lines(160, False, 3), schedule=policy, control_system=system).lower(
            Q[0], Q[1]
        )
    (problem,) = refused.value.problems
    assert problem.message == (
        "this loop states a period of 160 cycles, and one round of it needs 168 (8 more)"
    ), problem
    assert problem.fix == "raise its pulse.round_period() to at least 84 ns, or shorten the round"
    program = pulse.compile(
        _inner_on_lines(168, False, 3), schedule=policy, control_system=system
    ).lower(Q[0], Q[1])
    a = sorted(e.start_cycles for e in program.schedule if e.qudit == 0 and e.kind == "drive")
    assert [a[4] - a[0], a[8] - a[4]] == [168, 168], a


def _three_lines(period):
    # a and b in the inner rounds, a and c once at the end of each round.
    @pulse.kernel(unroll_threshold=0)
    def rounds(a, b, c):
        da, db, dc = get_drive_line(a), get_drive_line(b), get_drive_line(c)
        for _ in range(4):
            if period:
                pulse.round_period(period)
            for _ in range(3):
                drive(da, square(20, 0.25))
                drive(db, square(20, 0.25))
                wait(da, 20)
            drive(da, square(40, 0.25))
            drive(dc, square(16, 0.25))

    return rounds


@pytest.mark.pairwise
@pytest.mark.parametrize("policy", ["rcp", "alap_rcp"])
@pytest.mark.parametrize("lanes", [1, 2, 3])
@pytest.mark.parametrize("controllers", [1, 2])
def test_a_round_takes_its_lanes_alike_from_either_end(controllers, lanes, policy):
    # The loop without a period repeats every 160 cycles on 2 or 3 lanes and
    # every 240 on one; stating that period holds under either policy, on
    # one controller or on two.
    lines = [[0, 1, 2, 3]] if controllers == 1 else [[0, 1], [2, 3]]
    system = pulse.ControlSystem(
        controllers=[
            pulse.Controller(drive_lines=own, readout_lines=own, max_amplitude=1.0) for own in lines
        ],
        max_concurrent_drives=lanes,
        line_switch_penalty_cycles=8,
        reference_clock_ghz=0.5,
    )
    plain = pulse.compile(_three_lines(0), schedule=policy, control_system=system).lower(
        Q[0], Q[1], Q[2]
    )
    a = sorted(e.start_cycles for e in plain.schedule if e.kind == "drive" and e.qudit == 0)
    period = a[8] - a[4]
    assert period == (240 if lanes == 1 else 160), a
    held = pulse.compile(_three_lines(period), schedule=policy, control_system=system).lower(
        Q[0], Q[1], Q[2]
    )
    a = sorted(e.start_cycles for e in held.schedule if e.kind == "drive" and e.qudit == 0)
    assert [a[4] - a[0], a[8] - a[4], a[12] - a[8]] == [period] * 3, a


def _closing_pair(period):
    # a's inner rounds, then b and c side by side with a's short close.
    @pulse.kernel(unroll_threshold=0)
    def rounds(a, b, c):
        da, db, dc = get_drive_line(a), get_drive_line(b), get_drive_line(c)
        for _ in range(4):
            if period:
                pulse.round_period(period)
            for _ in range(3):
                drive(da, square(20, 0.25))
                wait(da, 12)
            drive(db, square(24, 0.25))
            drive(dc, square(24, 0.25))
            drive(da, square(8, 0.25))

    return rounds


@pytest.mark.parametrize("penalty", [0, 8])
def test_a_round_on_two_lanes_runs_at_the_period_of_the_loop_without_limits(penalty):
    # On two lanes each pulse takes the lane freed last of those free when
    # it is ready, so a's pulses keep one lane and b's and c's share the
    # other: placed as late as each may go, a round runs at the period of
    # the loop without a limit on lanes (104 cycles; a's three rounds of 32
    # and its close of 8), switch penalty or not. The loop that states that
    # period keeps it and ends where the loop without one does.
    system = _penalized(2, penalty)
    unlimited = pulse.compile(_closing_pair(0), schedule="alap").lower(Q[0], Q[1], Q[2])
    plain = pulse.compile(_closing_pair(0), schedule="alap_rcp", control_system=system).lower(
        Q[0], Q[1], Q[2]
    )
    a = sorted(e.start_cycles for e in plain.schedule if e.kind == "drive" and e.qudit == 0)
    period = a[8] - a[4]
    assert period == 104
    assert plain.duration == unlimited.duration
    held = pulse.compile(_closing_pair(period), schedule="alap_rcp", control_system=system).lower(
        Q[0], Q[1], Q[2]
    )
    a = sorted(e.start_cycles for e in held.schedule if e.kind == "drive" and e.qudit == 0)
    assert [a[4] - a[0], a[8] - a[4], a[12] - a[8]] == [period] * 3, a
    assert held.duration == plain.duration


def _held_open(period, rounds):
    # c waits, meets a and waits again before a's drive: a drive before the
    # loop holds a, so the first round runs closer than the rest.
    @pulse.kernel(unroll_threshold=0)
    def k(a, c):
        da, dc = get_drive_line(a), get_drive_line(c)
        drive(da, square(24, 0.2))
        for _ in range(rounds):
            pulse.round_period(period)
            wait(dc, 20)
            sync(dc, da)
            wait(dc, 12)
            drive(da, square(40, 0.2))
            wait(da, 12)

    return k


@pytest.mark.each_value
@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize("rounds", [6, 1000])
def test_a_period_longer_than_the_loop_needs_holds_in_every_round(policy, rounds):
    # The loop without a period runs at 52; stated 104, every round is 104
    # from the next, and the program holds the one loop.
    program = pulse.compile(_held_open(104, rounds), schedule=policy).lower(Q[0], Q[1])
    a = sorted(
        e.start_cycles for e in program.schedule if e.kind == "drive" and e.duration_cycles == 40
    )
    assert len(a) == rounds and {y - x for x, y in zip(a, a[1:], strict=False)} == {104}, a[:4]
    (loop,) = program.timing.loops
    assert (loop.trips, loop.period_cycles) == (rounds, 104)


def _closed_by_a_sync(period, pre):
    @pulse.kernel(unroll_threshold=0)
    def k(a, c):
        da, dc = get_drive_line(a), get_drive_line(c)
        drive(da, square(pre, 0.2))
        for _ in range(4):
            if period:
                pulse.round_period(period)
            drive(dc, square(24, 0.2))
            drive(da, square(20, 0.2))
            sync(da, dc)
        drive(dc, square(8, 0.2))

    return k


@pytest.mark.each_value
@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize("pre", [8, 40])
def test_the_period_of_the_loop_without_one_is_taken_after_a_drive_before_it(policy, pre):
    # Without a period the rounds come out 24 apart (under asap and rcp after
    # a first round that starts sooner); stated 24, every op repeats every
    # 24 from the first round, and as late as possible the schedule is the
    # loop's without a period.
    plain = pulse.compile(_closed_by_a_sync(0, pre), schedule=policy).lower(Q[0], Q[1])
    held = pulse.compile(_closed_by_a_sync(24, pre), schedule=policy).lower(Q[0], Q[1])
    for qudit in (0, 1):
        starts = sorted(
            e.start_cycles
            for e in held.schedule
            if e.kind == "drive" and e.qudit == qudit and e.duration_cycles in (20, 24)
        )
        assert {y - x for x, y in zip(starts, starts[1:], strict=False)} == {24}, starts
    if policy in ("alap", "alap_rcp"):
        events = sorted((e.start_cycles, e.qudit, e.duration_cycles) for e in held.schedule)
        assert events == sorted(
            (e.start_cycles, e.qudit, e.duration_cycles) for e in plain.schedule
        )


@pytest.mark.parametrize("policy", POLICIES)
def test_a_refused_period_names_the_least_the_loop_takes(policy):
    with pytest.raises(pulse.CompilationError) as refused:
        pulse.compile(_closed_by_a_sync(20, 40), schedule=policy).lower(Q[0], Q[1])
    (problem,) = refused.value.problems
    assert problem.message == (
        "this loop states a period of 20 cycles, and one round of it needs 24 (4 more)"
    ), problem
    assert problem.fix == "raise its pulse.round_period() to at least 12 ns, or shorten the round"


def _readouts_between(period):
    @pulse.kernel(unroll_threshold=0)
    def k(a, b, c):
        da, db, dc, ra = (
            get_drive_line(a),
            get_drive_line(b),
            get_drive_line(c),
            get_readout_line(a),
        )
        readout(ra, square(64, 0.1))
        for _ in range(4):
            if period:
                pulse.round_period(period)
            for _ in range(3):
                wait(db, 20)
                drive(da, square(16, 0.2))
            if readout(ra, square(64, 0.1)):
                drive(db, square(20, 0.2))
            for _ in range(2):
                drive(da, square(16, 0.2))
                drive(da, square(16, 0.2))
                drive(db, square(16, 0.2))
            sync(da, db, dc)
        drive(db, square(8, 0.2))

    return k


def test_as_late_as_possible_under_limits_the_period_of_the_loop_gives_its_schedule():
    # Two lanes, a switch penalty and line delays: the loop without a period
    # repeats every 128 cycles from its first round, and stating 128 gives
    # that schedule, not one some cycles later.
    system = pulse.ControlSystem(
        controllers=[
            pulse.Controller(
                drive_lines=[DriveLine(0, delay_ns=2.0), 1, 2, 3],
                readout_lines=[ReadoutLine(0, delay_ns=4.0), 1, 2, 3],
                feedback_latency_cycles=12,
                max_amplitude=1.0,
            )
        ],
        max_concurrent_drives=2,
        line_switch_penalty_cycles=8,
    )

    def events(period):
        program = pulse.compile(
            _readouts_between(period), schedule="alap_rcp", control_system=system
        ).lower(Q[0], Q[1], Q[2])
        return sorted((e.start_cycles, e.qudit, e.kind) for e in program.schedule)

    assert events(128) == events(0)


def _waits_then_a_measured_drive(period):
    @pulse.kernel(unroll_threshold=0)
    def k(a, b, c):
        da, db, dc, ra = (
            get_drive_line(a),
            get_drive_line(b),
            get_drive_line(c),
            get_readout_line(a),
        )
        drive(dc, square(40, 0.2))
        drive(dc, square(40, 0.2))
        readout(ra, square(64, 0.1))
        for _ in range(6):
            pulse.round_period(period)
            sync(da, db, dc)
            for _ in range(2):
                wait(da, 12)
                wait(da, 20)
                drive(dc, square(20, 0.2))
            if readout(ra, square(64, 0.1)):
                drive(dc, square(24, 0.2))
        drive(db, square(8, 0.2))
        drive(dc, square(8, 0.2))

    return k


def test_over_lane_limits_a_refused_period_names_the_least_compile_takes():
    # Under alap on one lane the program is placed by alap_rcp: the period
    # named is the least the program compiles with that way.
    system = pulse.ControlSystem(
        controllers=[
            pulse.Controller(
                drive_lines=range(4),
                readout_lines=range(4),
                feedback_latency_cycles=8,
                max_amplitude=1.0,
            )
        ],
        max_concurrent_drives=1,
        max_concurrent_readouts=1,
        line_switch_penalty_cycles=4,
    )

    def compiled(period):
        return pulse.compile(
            _waits_then_a_measured_drive(period), schedule="alap", control_system=system
        ).lower(Q[0], Q[1], Q[2])

    with pytest.raises(pulse.CompilationError) as refused:
        compiled(32)
    (problem,) = refused.value.problems
    least = int(problem.message.split("needs ")[1].split(" ")[0])
    compiled(least)
    with pytest.raises(pulse.CompilationError):
        compiled(least - 1)


def test_a_period_searched_in_one_thread_holds_in_no_other():
    # One thread compiles a refused period, whose least is searched for by
    # building the program again at other periods; another compiles the same
    # kernel line with a period it keeps, and keeps its own.
    import threading

    refused, kept = _held_open(20, 6), _held_open(200, 6)
    found = []

    def search():
        for _ in range(6):
            with pytest.raises(pulse.CompilationError):
                pulse.compile(refused, schedule="asap").lower(Q[0], Q[1])

    def keep():
        for _ in range(30):
            program = pulse.compile(kept, schedule="asap").lower(Q[0], Q[1])
            a = sorted(
                e.start_cycles
                for e in program.schedule
                if e.kind == "drive" and e.duration_cycles == 40
            )
            found.append({y - x for x, y in zip(a, a[1:], strict=False)})

    threads = [threading.Thread(target=search), threading.Thread(target=keep)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert found and all(gaps == {200} for gaps in found), found


def _two_loops(first, second):
    @pulse.kernel(unroll_threshold=0)
    def k(a, b):
        da, db = get_drive_line(a), get_drive_line(b)
        for _ in range(3):
            pulse.round_period(first)
            drive(da, square(40, 0.25))
        for _ in range(3):
            pulse.round_period(second)
            drive(db, square(24, 0.25))

    return k


def test_each_loop_that_cannot_keep_its_period_is_named_with_its_least():
    with pytest.raises(pulse.CompilationError) as refused:
        pulse.compile(_two_loops(8, 8), schedule="asap").lower(Q[0], Q[1])
    assert [p.message for p in refused.value.problems] == [
        "this loop states a period of 8 cycles, and one round of it needs 40 (32 more)",
        "this loop states a period of 8 cycles, and one round of it needs 24 (16 more)",
    ]
    pulse.compile(_two_loops(40, 24), schedule="asap").lower(Q[0], Q[1])


def _one_line_two_loops(period):
    @pulse.kernel(unroll_threshold=0)
    def k(a, b):
        da, db = get_drive_line(a), get_drive_line(b)
        for d, cycles in ((da, 40), (db, 24)):
            for _ in range(3):
                pulse.round_period(period)
                drive(d, square(cycles, 0.25))

    return k


def test_loops_one_kernel_line_states_share_the_least_it_names():
    with pytest.raises(pulse.CompilationError) as refused:
        pulse.compile(_one_line_two_loops(8), schedule="asap").lower(Q[0], Q[1])
    (problem,) = refused.value.problems
    assert problem.message == (
        "this loop states a period of 8 cycles, and one round of it needs 40 (32 more), "
        "the least all 2 loops this kernel line states take"
    ), problem
    pulse.compile(_one_line_two_loops(40), schedule="asap").lower(Q[0], Q[1])


def _sub(period):
    @pulse.kernel(unroll_threshold=0)
    def sub(d):
        for _ in range(3):
            drive(d, square(20, 0.2))

    @pulse.kernel(unroll_threshold=0)
    def k(a, b, c):
        da, db, dc, ra = (
            get_drive_line(a),
            get_drive_line(b),
            get_drive_line(c),
            get_readout_line(a),
        )
        for _ in range(5):
            pulse.round_period(period)
            sub(da)
            if readout(ra, square(64, 0.1)):
                drive(dc, square(24, 0.2))
            drive(db, square(16, 0.2))
        drive(db, square(8, 0.2))

    return k


@pytest.mark.parametrize("policy", ["asap", "alap"])
def test_over_the_limits_a_refused_period_names_the_least_the_program_takes(policy):
    # Placed past the limits by asap or alap, the program is placed by rcp
    # or alap_rcp, which cannot keep the period: the error names the least
    # period the program compiles with.
    system = pulse.ControlSystem(
        controllers=[
            pulse.Controller(
                drive_lines=[DriveLine(0, delay_ns=2.0), 1, 2, 3],
                readout_lines=[ReadoutLine(0, delay_ns=4.0), 1, 2, 3],
                feedback_latency_cycles=12,
                max_amplitude=1.0,
            )
        ],
        max_concurrent_drives=2,
        line_switch_penalty_cycles=8,
    )

    def compiled(period):
        return pulse.compile(_sub(period), schedule=policy, control_system=system).lower(
            Q[0], Q[1], Q[2]
        )

    with pytest.raises(pulse.CompilationError) as refused:
        compiled(76)
    (problem,) = refused.value.problems
    least = int(problem.message.split("needs ")[1].split(" ")[0])
    compiled(least)
    with pytest.raises(pulse.CompilationError):
        compiled(least - 1)


def test_a_compile_that_fails_beside_a_search_keeps_its_error():
    # The search schedules copies of a program quietly; a compile that fails
    # in another thread meanwhile keeps every word of its error.
    import threading

    @pulse.kernel(max_duration_cycles=100)
    def too_long(a, b):
        d = get_drive_line(a)
        drive(d, square(80, 0.2))
        drive(d, square(80, 0.2))

    def message():
        with pytest.raises(pulse.CompilationError) as failed:
            pulse.compile(too_long, schedule="asap").lower(Q[0], Q[1])
        return str(failed.value)

    alone = message()
    stop = threading.Event()

    def search():
        while not stop.is_set():
            with pytest.raises(pulse.CompilationError):
                pulse.compile(_held_open(20, 6), schedule="asap").lower(Q[0], Q[1])

    searching = threading.Thread(target=search)
    searching.start()
    try:
        beside = [message() for _ in range(40)]
    finally:
        stop.set()
        searching.join()
    assert all(text == alone for text in beside), {t for t in beside if t != alone}


def test_over_the_limits_one_loop_is_counted_once():
    # Placed by the limits, the kernel is traced twice; its one loop is one.
    system = pulse.ControlSystem(
        controllers=[
            pulse.Controller(
                drive_lines=[DriveLine(0, delay_ns=2.0), 1, 2, 3],
                readout_lines=[ReadoutLine(0, delay_ns=4.0), 1, 2, 3],
                feedback_latency_cycles=12,
                max_amplitude=1.0,
            )
        ],
        max_concurrent_drives=2,
        line_switch_penalty_cycles=8,
    )
    with pytest.raises(pulse.CompilationError) as refused:
        pulse.compile(_sub(76), schedule="asap", control_system=system).lower(Q[0], Q[1], Q[2])
    (problem,) = refused.value.problems
    assert "loops this kernel line states" not in problem.message, problem
