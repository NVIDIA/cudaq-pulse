# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A request starts on a timestep of every controller, so each controller's
export starts it at the same instant.

A controller on a clock slower than the program's, or with several cycles a
timestep, issues a request only at one of its own timesteps. The schedule
puts every request on the least common multiple of the controllers'
timesteps, in program cycles: each export, in its own cycles, starts it at
that one instant, and its answer is due from there.
"""

from __future__ import annotations

from fractions import Fraction

import cudaq_pulse as pulse
import pytest
from cudaq_pulse.classical import Link

from tests._handles import ladder_target

POLICIES = ("asap", "alap", "rcp", "alap_rcp")


@pulse.classical(max_latency_ns=50, link="service")
def parity(outcomes: pulse.Bits) -> bool:
    return bool(sum(outcomes) % 2)


@pulse.kernel
def joint(a, b):
    da, ra, db, rb = get_drive_line(a), get_readout_line(a), get_drive_line(b), get_readout_line(b)
    drive(da, square(42, 0.1))
    sync(da, ra)
    ma = readout(ra, square(200, 0.05))
    mb = readout(rb, square(200, 0.05))
    flip = parity.submit([ma, mb]).result()
    sync(da, ra, db, rb)
    if ma:
        drive(db, square(40, 0.2))
    if flip:
        drive(da, square(40, 0.2))


def _clocks(slow_ghz: float, skew: int = 0, tolerance: int = 0) -> pulse.ControlSystem:
    """Qudit 0 on a 2 GHz controller, qudit 1 on one at *slow_ghz*, under a
    2 GHz program clock."""
    fast = pulse.Controller(
        drive_lines=[0],
        readout_lines=[0],
        clock_ghz=2.0,
        feedback_latency_cycles=16,
        peer_latency_cycles=30,
        clock_skew_cycles=skew,
        alignment_tolerance_cycles=tolerance,
    )
    slow = pulse.Controller(
        drive_lines=[1],
        readout_lines=[1],
        clock_ghz=slow_ghz,
        feedback_latency_cycles=4,
        peer_latency_cycles=7,
        clock_skew_cycles=skew,
        alignment_tolerance_cycles=tolerance,
    )
    return pulse.ControlSystem(
        controllers=[fast, slow],
        links={"service": Link(fixed_ns=3)},
        reference_clock_ghz=0.25,
    )


def _requests(lowered, system: pulse.ControlSystem) -> tuple[list[int], list[list[int]]]:
    """The schedule's request starts, and each controller's, in program
    cycles (each export counts its own cycles)."""
    program_ghz = Fraction(lowered.quantum_system.clock_ghz).limit_denominator()
    scheduled = [e.start_cycles for e in lowered.schedule if e.kind == "submit"]
    exported = []
    for index, controller in enumerate(system.controllers):
        own = Fraction(controller.clock_ghz or program_ghz).limit_denominator()
        events = lowered.export_to_controller(controller=index)["events"]
        exported.append(
            [e["start_cycles"] * program_ghz / own for e in events if e["kind"] == "submit"]
        )
    return scheduled, exported


@pytest.mark.parametrize(
    ("policy", "skew", "tolerance"),
    [
        pytest.param("asap", 0, 0, marks=pytest.mark.level0),
        *[(p, 0, 0) for p in POLICIES[1:]],
        *[(p, 1, 1) for p in POLICIES],
    ],
)
def test_a_request_of_two_clocks_starts_at_one_instant_on_each(policy, skew, tolerance):
    qs = ladder_target(2, clock_ghz=2.0)
    system = _clocks(0.5, skew, tolerance)
    lowered = pulse.compile(joint, control_system=system, quantum_system=qs, schedule=policy).lower(
        qs.qudits[0], qs.qudits[1]
    )
    scheduled, exported = _requests(lowered, system)
    # The readouts end at 242 and the fast controller's outcome is there 16
    # later; a timestep of the 0.5 GHz controller is 4 program cycles.
    assert scheduled == [260]
    assert exported == [[260], [260]]


@pytest.mark.parametrize("policy", POLICIES)
def test_a_request_on_one_clock_keeps_its_start(policy):
    qs = ladder_target(2, clock_ghz=2.0)
    system = _clocks(2.0)
    lowered = pulse.compile(joint, control_system=system, quantum_system=qs, schedule=policy).lower(
        qs.qudits[0], qs.qudits[1]
    )
    assert _requests(lowered, system) == ([258], [[258], [258]])


@pulse.classical(max_latency_ns=30)
def scale(x: float) -> float:
    return 2 * x


@pulse.kernel
def chained(a):
    d = get_drive_line(a)
    drive(d, square(40, 0.1))
    x = scale.submit(0.3).result()
    y = scale.submit(x).result()
    drive(d, square(40, y))


@pytest.mark.parametrize("policy", POLICIES)
def test_requests_on_one_slow_controller_start_on_its_timesteps(policy):
    # One controller at 0.5 GHz under a 2 GHz program clock: timesteps of 4.
    qs = ladder_target(1, clock_ghz=2.0)
    system = pulse.ControlSystem(
        controllers=[pulse.Controller(drive_lines=[0], readout_lines=[0], clock_ghz=0.5)]
    )
    lowered = pulse.compile(
        chained, control_system=system, quantum_system=qs, schedule=policy
    ).lower(qs.qudits[0])
    scheduled, (exported,) = _requests(lowered, system)
    assert len(scheduled) == 2
    assert all(start % 4 == 0 for start in scheduled), scheduled
    assert exported == scheduled


def rounds(q0, q1, q2):
    d0, r0 = get_drive_line(q0), get_readout_line(q0)
    d2, r1 = get_drive_line(q2), get_readout_line(q1)
    for _ in range(ROUNDS):
        drive(d0, square(14, 0.1))
        sync(d0, r0)
        m0 = readout(r0, square(20, 0.05))
        m1 = readout(r1, square(21, 0.05))
        x = parity_local.submit([m0, m1]).result()
        if x:
            drive(d2, square(12, 0.1))
        sync(d0, r0, d2, r1)


@pulse.classical(max_latency_ns=50)
def parity_local(bits: pulse.Bits) -> bool:
    return bool(sum(bits) % 2)


ROUNDS = 7


def _steps() -> pulse.ControlSystem:
    """Timesteps of 2 and of 3 program cycles: requests start on 6."""
    return pulse.ControlSystem(
        controllers=[
            pulse.Controller(
                drive_lines=[0], readout_lines=[0], cycles_per_timestep=2, feedback_latency_cycles=3
            ),
            pulse.Controller(
                drive_lines=[2], readout_lines=[1], cycles_per_timestep=3, feedback_latency_cycles=5
            ),
        ],
        reference_clock_ghz=0.25,
    )


@pytest.mark.parametrize("policy", POLICIES)
def test_requests_of_co_prime_timesteps_in_a_kept_loop_start_as_written_out(policy):
    qs = ladder_target(3, clock_ghz=1.0)
    system = _steps()
    found = []
    for threshold in (0, 10**6):
        kernel = pulse.kernel(rounds, unroll_threshold=threshold)
        lowered = pulse.compile(
            kernel, control_system=system, quantum_system=qs, schedule=policy
        ).lower(*qs.qudits[:3])
        scheduled, exported = _requests(lowered, system)
        assert len(scheduled) == ROUNDS
        assert all(start % 6 == 0 for start in scheduled), scheduled
        assert exported == [scheduled, scheduled]
        found.append(sorted((e.kind, e.qudit, e.start_cycles) for e in lowered.schedule))
    assert found[0] == found[1]


@pulse.classical(max_latency_ns=4)
def _flag(bits: pulse.Bits) -> bool:
    return bool(sum(bits) % 2)


def _stated(q0, q1):
    d0, r0 = get_drive_line(q0), get_readout_line(q0)
    d1 = get_drive_line(q1)
    drive(d1, square(30, 0.1))
    for _ in range(4):
        pulse.round_period(PERIOD)
        m = readout(r0, square(10, 0.05))
        if _flag.submit([m]).result():
            drive(d0, square(4, 0.1))


PERIOD = 40


def _two_and_three() -> pulse.ControlSystem:
    return pulse.ControlSystem(
        controllers=[
            pulse.Controller(
                drive_lines=[0], readout_lines=[0], cycles_per_timestep=2, feedback_latency_cycles=2
            ),
            pulse.Controller(
                drive_lines=[1], readout_lines=[1], cycles_per_timestep=3, feedback_latency_cycles=2
            ),
        ]
    )


@pytest.mark.parametrize("policy", ["asap", "alap"])
def test_a_stated_period_off_the_requests_grid_is_refused_naming_it(policy):
    # The round's lines are on timesteps of 2 cycles, its request on those
    # of both controllers: 6. A period of 40 is not whole steps of 6.
    qs = ladder_target(2, clock_ghz=1.0)
    with pytest.raises(pulse.CompilationError) as refused:
        pulse.compile(
            pulse.kernel(_stated),
            control_system=_two_and_three(),
            quantum_system=qs,
            schedule=policy,
        ).lower(*qs.qudits[:2])
    assert (
        "this loop states a period of 40 cycles, and that is not a whole number of steps of the "
        "grid of the lines and requests its body uses (6 cycles, a request starting on a "
        "timestep of every controller); state a multiple of 6"
    ) in str(refused.value)


def test_timesteps_without_a_small_common_multiple_are_refused():
    # Three prime timesteps near 2**31: they meet only every ~2**93 cycles,
    # past what a start rounded to them can hold.
    qs = ladder_target(3, clock_ghz=1.0)
    system = pulse.ControlSystem(
        controllers=[
            pulse.Controller(drive_lines=[q], readout_lines=[q], cycles_per_timestep=steps)
            for q, steps in enumerate((2147483647, 2147483629, 2147483587))
        ]
    )
    with pytest.raises(ValueError, match="meet only every") as refused:
        pulse.compile(chained, control_system=system, quantum_system=qs, schedule="asap").lower(
            qs.qudits[0]
        )
    assert "a request starts on a timestep of every controller" in str(refused.value)


def test_a_reaction_deadline_names_the_wait_for_the_shared_timestep():
    # The request is ready 16 cycles after the readouts end and starts 2
    # later, on the 0.5 GHz controller's timestep: its answer is due 124
    # cycles after the readouts end, and 61.5 ns allow 123.
    @pulse.classical(max_latency_ns=50, link="service", reaction_deadline_ns=61.5)
    def parity61(outcomes: pulse.Bits) -> bool:
        return bool(sum(outcomes) % 2)

    @pulse.kernel
    def reacting(a, b):
        da, ra, db, rb = (
            get_drive_line(a),
            get_readout_line(a),
            get_drive_line(b),
            get_readout_line(b),
        )
        drive(da, square(42, 0.1))
        sync(da, ra)
        ma = readout(ra, square(200, 0.05))
        mb = readout(rb, square(200, 0.05))
        flip = parity61.submit([ma, mb]).result()
        sync(da, ra, db, rb)
        if flip:
            drive(da, square(40, 0.2))

    qs = ladder_target(2, clock_ghz=2.0)
    with pytest.raises(pulse.CompilationError) as refused:
        pulse.compile(
            reacting, control_system=_clocks(0.5), quantum_system=qs, schedule="asap"
        ).lower(qs.qudits[0], qs.qudits[1])
    assert (
        "its answer is due 124 cycles after the readouts it carries end (16 of them the feedback "
        "latency before the request can leave, 2 of them waiting for the timestep all controllers "
        "share, where a request starts), but reaction_deadline_ns allows 123 (slack -1)"
    ) in str(refused.value)
