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
from cudaq_pulse.ops import drive, get_drive_line, get_readout_line, readout, square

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
    late = policy in ("alap", "alap_rcp")
    # Rounds 72 cycles apart; both lines leave the loop at the end of its
    # last round, 216; as late as possible each round ends its 72 cycles.
    assert starts(program, 0) == ([32, 104, 176, 216] if late else [0, 72, 144, 216])
    assert starts(program, 1) == ([56, 128, 200, 240] if late else [0, 72, 144, 216])
    assert "} {pulse.period_cycles = 72 : i64}" in program.mlir()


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
    assert problem.fix == "raise its pulse.round_period() or shorten the round"
    assert problem.source == "pulse.round_period(16)"
    assert problem.file == __file__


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
    assert "} {pulse.period_cycles = 72 : i64}" in stated.mlir()


def test_outside_a_kernel_it_raises():
    with pytest.raises(pulse.CompilationError, match="in the body of a @cudaq_pulse.kernel"):
        pulse.round_period(72)
