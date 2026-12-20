# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A phase or frequency change of a tone in an arm of a branch on a
measurement is made once the outcome is usable: the readout's end, then the
controller's feedback latency, where every schedule starts an operation in
that arm. A frequency changed sooner would run at its new frequency before
the controller knows the outcome. A measurement a ``pulse.call`` returns
counts as its readout's."""

from __future__ import annotations

import math
import re

import cudaq_pulse as pulse
import numpy as np
import pytest
from cudaq_pulse import Controller, ControlSystem
from cudaq_pulse.controller import CouplingLine, DriveLine, ReadoutLine
from cudaq_pulse.quantum_systems import Coupling, OscillatorModel, PhysicalQudit

from tests.test_calls_kept_records import _latency, a_correction_in_each_round, loaded, write

POLICIES = ["asap", "alap", "rcp", "alap_rcp"]
# Level 0 is near its cap: one case of the first test stands for the file.
POLICIES_LEVEL0 = [pytest.param("asap", marks=pytest.mark.level0), "alap", "rcp", "alap_rcp"]
LATENCY = 400
CLOCK_GHZ = 2.0
DETUNING_HZ = 1.0e6


def _qpu(latency):
    qudits = {
        i: PhysicalQudit(i, 4.5e9 + 1.0e5 * i, 37.7, 9.2, anharmonicity_hz=-215e6) for i in range(2)
    }
    extra = {"feedback_latency_cycles": latency} if latency else {}
    controller = Controller(
        clock_ghz=CLOCK_GHZ,
        drive_lines=[0, 1],
        readout_lines=[ReadoutLine([0, 1], max_concurrent_tones=2)],
        max_amplitude=1.0,
        **extra,
    )
    system = ControlSystem(
        controllers=[controller],
        reference_clock_ghz=CLOCK_GHZ,
        max_concurrent_drives=2,
        max_concurrent_readouts=2,
    )
    return pulse.quantum_system(
        name=f"tone_latency_{latency}", qudits=qudits, control_system=system, clock_ghz=CLOCK_GHZ
    )


def _lowered(kernel, latency, policy, **options):
    qpu = _qpu(latency)
    return pulse.compile(kernel, quantum_system=qpu, schedule=policy, **options).lower(
        qpu.qudits[0:2]
    )


def _changes(lowered):
    """(op, start, period) of each phase or frequency change, in order."""
    return [
        (op, int(start), [int(p) for p in period.split(", ")] if period else None)
        for op, period, start in re.findall(
            r"pulse\.((?:shift|set)_(?:phase|frequency)) [^<]*<\{duration_cycles = 0 : i64"
            r"(?:, period_cycles = array<i64: ([0-9, ]+)>)?, start_cycles = (\d+)",
            lowered.mlir(),
        )
    ]


def _starts(lowered, kind):
    return sorted(e.start_cycles for e in lowered.schedule if e.kind == kind)


@pulse.kernel
def retuned_in_the_arm(qs):
    d = get_drive_line(qs[0])
    r = get_readout_line(qs[0])
    if readout(r, square(400, 0.05)):
        shift_frequency(d.tone, 1.0e6)
    drive(d, square(40, 0.3))


@pytest.mark.parametrize("policy", POLICIES_LEVEL0)
def test_a_tone_change_in_an_arm_is_made_once_the_outcome_is_usable(policy):
    for latency in (0, LATENCY):
        lowered = _lowered(retuned_in_the_arm, latency, policy)
        assert _starts(lowered, "readout") == [0]
        assert _starts(lowered, "drive") == [400 + latency]
        assert _changes(lowered) == [("shift_frequency", 400 + latency, None)]
        # The drive starts where the tone was retuned: it plays the new
        # frequency with no phase gained at it before the outcome was known.
        drives, _ = lowered._concrete().drive_frames([], 1)
        [(_, _, start, frequency, phase)] = drives
        assert start == 400 + latency
        assert frequency == pytest.approx(4.5e9 + DETUNING_HZ)
        assert math.remainder(phase, 2 * math.pi) == pytest.approx(0.0, abs=1e-12)


@pulse.kernel
def retuned_in_a_nested_arm(qs):
    d = get_drive_line(qs[1])
    r0 = get_readout_line(qs[0])
    r1 = get_readout_line(qs[1])
    if readout(r0, square(400, 0.05)):
        if readout(r1, square(400, 0.05)):
            shift_frequency(d.tone, 1.0e6)
            drive(d, square(40, 0.3))


@pytest.mark.parametrize("policy", POLICIES)
def test_a_tone_change_in_a_nested_arm_waits_for_the_inner_outcome(policy):
    # The inner readout starts once the outer outcome is usable, 400 + 400,
    # and the change once the inner one is, 1200 + 400.
    lowered = _lowered(retuned_in_a_nested_arm, LATENCY, policy)
    assert _starts(lowered, "readout") == [0, 800]
    assert _starts(lowered, "drive") == [1600]
    assert _changes(lowered) == [("shift_frequency", 1600, None)]


@pulse.kernel
def retuned_in_each_round(qs):
    d = get_drive_line(qs[1])
    r = get_readout_line(qs[0])
    for _ in range(3):
        if readout(r, square(400, 0.05)):
            shift_frequency(d.tone, 1.0e6)


def _conditional_updates(lowered):
    """The readout windows, and the start of each update on a condition,
    from the flat export."""
    events = lowered.export_to_controller()["events"]
    readouts = [
        (e["start_cycles"], e["start_cycles"] + e["duration_cycles"])
        for e in events
        if e["kind"] == "readout"
    ]
    updates = sorted(
        e["start_cycles"] for e in events if e["kind"] == "frame_update" and e["conditions"]
    )
    return readouts, updates


@pytest.mark.parametrize("policy", POLICIES)
def test_a_kept_loop_makes_each_rounds_tone_change_once_its_outcome_is_usable(policy):
    rolled = _lowered(retuned_in_each_round, LATENCY, policy, unroll_threshold=0)
    [(op, start, [period])] = _changes(rolled)
    readouts, updates = _conditional_updates(rolled)
    assert len(readouts) == 3
    assert op == "shift_frequency"
    assert (start, period) == (readouts[0][1] + LATENCY, readouts[1][0] - readouts[0][0])
    assert updates == [end + LATENCY for _, end in readouts]
    written_out = _lowered(retuned_in_each_round, LATENCY, policy, unroll_threshold=10**6)
    assert _conditional_updates(written_out) == (readouts, updates)


def a_correction_after_a_readout_call(shot):
    """A readout of the second qudit, then a branch on its measurement: a
    change of the first qudit's tone and a gate on it."""
    m = shot.read(1)

    def arm(a):
        a.shift_phase(0, 0.25)
        a.x(0)

    shot.if_set(m, 0, arm)


# _latency's controller: 37 cycles of feedback latency.
CALL_LATENCY = 37


@pytest.mark.each_value
@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize(
    "build", [a_correction_after_a_readout_call, a_correction_in_each_round], ids=["once", "rounds"]
)
def test_a_tone_change_in_a_branch_on_a_measurement_a_call_returns_waits_for_the_latency(
    build, policy
):
    # A call that returns its readout's measurement is a readout: the change
    # in a branch on it is made once the outcome is usable, as with the
    # readout written in place, in each round of a kept loop as well.
    system = pulse.quantum_system("transmon_surface17")
    machine = _latency(system)
    kept, in_place = write(build, 2)
    placed = []
    for text in (kept, in_place):
        program = loaded(text, system, policy, 2, control_system=machine)
        ends = sorted(
            e.start_cycles + e.duration_cycles for e in program.schedule if e.kind == "readout"
        )
        [(op, start, period)] = _changes(program)
        assert op == "shift_phase"
        assert start == ends[0] + CALL_LATENCY
        assert period == ([ends[1] - ends[0]] if len(ends) > 1 else None)
        placed.append((start, period))
    assert placed[0] == placed[1]


@pulse.kernel
def retuned_where_the_outcome_is(qs):
    d0 = get_drive_line(qs[0])
    d1 = get_drive_line(qs[1])
    r = get_readout_line(qs[0])
    drive(d0, square(40, 0.5))
    drive(d1, square(40, 0.5))
    sync(d0, r)
    if readout(r, square(400, 0.05)):
        shift_frequency(d1.tone, 1.0e6)
    drive(d1, square(40, 0.5))


@pulse.kernel
def retuned_after_a_wait(qs):
    d0 = get_drive_line(qs[0])
    d1 = get_drive_line(qs[1])
    r = get_readout_line(qs[0])
    drive(d0, square(40, 0.5))
    drive(d1, square(40, 0.5))
    sync(d0, r)
    readout(r, square(400, 0.05))
    sync(d1, r)
    wait(d1, 400)
    shift_frequency(d1.tone, 1.0e6)
    drive(d1, square(40, 0.5))


def test_the_simulation_retunes_the_tone_only_once_the_outcome_is_usable():
    # Where the readout gives 1, the branch retunes q1's tone; the program
    # that retunes it unconditionally after a wait of the latency is the
    # same there, cycle for cycle and state for state.
    branched = _lowered(retuned_where_the_outcome_is, LATENCY, "asap")
    waited = _lowered(retuned_after_a_wait, LATENCY, "asap")
    assert _changes(branched) == _changes(waited) == [("shift_frequency", 840, None)]
    assert [(e.kind, e.start_cycles) for e in branched.schedule if e.kind != "wait"] == [
        (e.kind, e.start_cycles) for e in waited.schedule if e.kind != "wait"
    ]
    results = [
        pulse.simulate(lowered, levels=2, dt_ns=0.5, seed=7).postselect(lambda b: b.levels[0] == 1)
        for lowered in (branched, waited)
    ]
    assert results[0].acceptance == pytest.approx(results[1].acceptance, abs=1e-12)
    assert results[0].acceptance > 0.05
    np.testing.assert_allclose(
        results[0].density_matrix, results[1].density_matrix, rtol=0, atol=1e-12
    )


# A line with a timestep grid or a delay starts the arm's ops later than the
# outcome is usable: on its controller's grid, then later by its delay. The
# change is made there too, so the arm's drive gains no phase at the new
# frequency before it starts.


def _one_controller(name, latency, steps=1, delay_ns=0.0):
    controller = Controller(
        clock_ghz=CLOCK_GHZ,
        cycles_per_timestep=steps,
        drive_lines=[DriveLine(0), DriveLine(1, delay_ns=delay_ns)],
        readout_lines=[ReadoutLine(0), ReadoutLine(1)],
        max_amplitude=1.0,
        feedback_latency_cycles=latency,
    )
    system = ControlSystem(
        controllers=[controller],
        reference_clock_ghz=CLOCK_GHZ,
        max_concurrent_drives=2,
        max_concurrent_readouts=2,
    )
    return pulse.quantum_system(
        name=name, qudits=_qudits(), control_system=system, clock_ghz=CLOCK_GHZ
    )


def _two_controllers(name):
    # The reader's controller: 30 cycles of latency, 20 more to the other;
    # the other, which drives qudit 1, starts ops every 8 cycles.
    reader = Controller(
        clock_ghz=CLOCK_GHZ,
        drive_lines=[0],
        readout_lines=[0],
        feedback_latency_cycles=30,
        peer_latency_cycles={1: 20},
    )
    receiver = Controller(
        clock_ghz=CLOCK_GHZ,
        cycles_per_timestep=8,
        drive_lines=[1],
        readout_lines=[1],
        feedback_latency_cycles=10,
        peer_latency_cycles={0: 50},
    )
    system = ControlSystem(controllers=[reader, receiver], reference_clock_ghz=CLOCK_GHZ)
    return pulse.quantum_system(
        name=name, qudits=_qudits(), control_system=system, clock_ghz=CLOCK_GHZ
    )


def _qudits():
    return {
        i: PhysicalQudit(i, 4.5e9 + 1.0e5 * i, 37.7, 9.2, anharmonicity_hz=-215e6) for i in range(2)
    }


@pulse.kernel
def retuned_in_the_arm_of_another_line(qs):
    d0 = get_drive_line(qs[0])
    d1 = get_drive_line(qs[1])
    r = get_readout_line(qs[0])
    drive(d0, square(40, 0.5))
    drive(d1, square(40, 0.5))
    sync(d0, r)
    if readout(r, square(400, 0.05)):
        shift_frequency(d1.tone, 1.0e6)
        drive(d1, square(40, 0.5))


@pulse.kernel
def retuned_with_nothing_after(qs):
    d0 = get_drive_line(qs[0])
    d1 = get_drive_line(qs[1])
    r = get_readout_line(qs[0])
    drive(d0, square(40, 0.5))
    drive(d1, square(40, 0.5))
    sync(d0, r)
    if readout(r, square(400, 0.05)):
        shift_frequency(d1.tone, 1.0e6)


# (system, cycles from the readout's end until the outcome is usable on the
# line, the line's grid, its delay, the export's controller).
TIMED_LINES = {
    # 30 cycles of latency on an 8-cycle grid: 440 + 30 = 470 is at 472.
    "grid": (lambda: _one_controller("tone_latency_grid8", 30, steps=8), 30, 8, 0, None),
    # 400 cycles, then the drive line's 2 ns (4 cycles) of delay: 844.
    "delay": (
        lambda: _one_controller("tone_latency_delay4", LATENCY, delay_ns=2.0),
        LATENCY,
        1,
        4,
        None,
    ),
    # The reader's 30 and 20 more to the receiving controller, on its 8-cycle
    # grid: 440 + 50 = 490 is at 496.
    "two": (lambda: _two_controllers("tone_latency_two_grid8"), 50, 8, 0, 1),
}


def _timed(case, kernel, policy):
    """The lowered kernel, and where an op in its arm on qudit 1's drive
    line starts: the readout's end plus the wait, on the grid, plus the
    delay."""
    make, wait, grid, delay, controller = TIMED_LINES[case]
    qpu = make()
    lowered = pulse.compile(kernel, quantum_system=qpu, schedule=policy).lower(qpu.qudits[0:2])
    [end] = [e.start_cycles + e.duration_cycles for e in lowered.schedule if e.kind == "readout"]
    assert end in (440, 446)
    at = -(-(end + wait) // grid) * grid + delay
    return lowered, at, controller


@pytest.mark.each_value
@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize("case", list(TIMED_LINES))
def test_a_tone_change_in_an_arm_starts_where_the_arms_ops_on_its_line_do(case, policy):
    lowered, at, _ = _timed(case, retuned_in_the_arm_of_another_line, policy)
    assert _starts(lowered, "drive")[-1] == at
    assert _changes(lowered) == [("shift_frequency", at, None)]
    # The arm's drive plays the new frequency from its start, with no phase
    # gained at it before.
    drives, _ = lowered._concrete().drive_frames([], 1)
    [(_, _, start, frequency, phase)] = [d for d in drives if d[2] == at]
    assert frequency == pytest.approx(4.5e9 + 1.0e5 + DETUNING_HZ)
    assert math.remainder(phase, 2 * math.pi) == pytest.approx(0.0, abs=1e-12)


@pytest.mark.each_value
@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize("case", list(TIMED_LINES))
def test_a_tone_change_no_drive_follows_is_exported_where_the_arms_ops_would_start(case, policy):
    lowered, at, controller = _timed(case, retuned_with_nothing_after, policy)
    assert _changes(lowered) == [("shift_frequency", at, None)]
    exported = (
        lowered.export_to_controller()
        if controller is None
        else lowered.export_to_controller(controller=controller)
    )
    assert [
        e["start_cycles"]
        for e in exported["events"]
        if e["kind"] == "frame_update" and e["conditions"]
    ] == [at]


# A coupling line's pump tone follows the same rule: its line's own timestep
# or its controller's grid, then its delay.


def _two_photon(a, b):
    return a @ a @ b.conj().T


def _linear_pump(amplitude):
    return 2.0e6 * amplitude


def _pumped(name, delay_ns=0.0, steps=None, controller_steps=1):
    own = {"cycles_per_timestep": steps} if steps else {}
    controller = Controller(
        drive_lines=[0, 1],
        readout_lines=[0, 1],
        feedback_latency_cycles=30,
        cycles_per_timestep=controller_steps,
    ).with_coupling_lines([CouplingLine((0, 1), delay_ns=delay_ns, **own)])
    return pulse.quantum_system(
        name=name,
        qudits={
            0: PhysicalQudit(0, 5.0e9, 50.0, 30.0, anharmonicity_hz=None),
            1: PhysicalQudit(1, 8.0e9, 50.0, 30.0, anharmonicity_hz=None),
        },
        couplings=[Coupling((0, 1), 0.0, operator=_two_photon, control=_linear_pump)],
        model=OscillatorModel(levels={0: 4, 1: 3}),
        control_system=ControlSystem(controllers=[controller]),
    )


# Without a measurement too (test/Python/tone_change_after_feedback_latency.py
# checks the measured cases), a pump tone's change is made where its coupling
# line is free, as a drive tone's is: after a wait or a sync that keeps the
# line busy, where the next pump starts.


@pulse.kernel
def pump_retuned_after_a_wait(a, b):
    c = get_coupling_line(a, b)
    drive(c, square(16, 0.1), tone=c.tone)
    wait(c, 96)
    shift_frequency(c.tone, 1.0e5)
    drive(c, square(16, 0.1), tone=c.tone)


@pulse.kernel
def pump_retuned_after_a_sync(a, b):
    c = get_coupling_line(a, b)
    d = get_drive_line(a)
    drive(d, square(200, 0.1))
    drive(c, square(16, 0.1), tone=c.tone)
    sync(c, d)
    shift_frequency(c.tone, 1.0e5)
    drive(c, square(16, 0.1), tone=c.tone)


@pulse.kernel
def pump_retuned_after_a_readout_and_a_wait(a, b):
    c = get_coupling_line(a, b)
    r = get_readout_line(a)
    drive(c, square(16, 0.1), tone=c.tone)
    sync(c, r)
    readout(r, square(400, 0.05))
    sync(c, r)
    wait(c, 32)
    shift_frequency(c.tone, 3.0e7)
    drive(c, square(16, 0.5), tone=c.tone)


UNMEASURED_PUMPS = {
    "plain": lambda: _pumped("tone_latency_pump"),
    "delay": lambda: _pumped("tone_latency_pump_delay", delay_ns=3.0),
    "own_grid": lambda: _pumped("tone_latency_pump_grid", steps=8),
}


def _pumps(lowered):
    coupling = [row.index for row in lowered.lines if row.role == "coupling"]
    return sorted(
        e.start_cycles for e in lowered.schedule if e.kind == "drive" and e.line in coupling
    )


# A sync does not carry a delayed line's delay, for a drive tone as for a
# pump tone: on the delayed line the change after a sync stays at the sync,
# before the delayed pump. That case is left out here.
FREE_CASES = [
    (case, kernel)
    for case in UNMEASURED_PUMPS
    for kernel in (
        pump_retuned_after_a_wait,
        pump_retuned_after_a_sync,
        pump_retuned_after_a_readout_and_a_wait,
    )
    if not (case == "delay" and kernel is pump_retuned_after_a_sync)
]


@pytest.mark.pairwise
@pytest.mark.parametrize("unroll_threshold", [0, 10**6], ids=["kept", "written_out"])
@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize(
    ("case", "kernel"), FREE_CASES, ids=[f"{c}-{k.__name__}" for c, k in FREE_CASES]
)
def test_a_pump_tone_change_is_made_where_its_coupling_line_is_free(
    case, kernel, policy, unroll_threshold
):
    qpu = UNMEASURED_PUMPS[case]()
    lowered = pulse.compile(
        kernel, quantum_system=qpu, schedule=policy, unroll_threshold=unroll_threshold
    ).lower(qpu.qudits[0], qpu.qudits[1])
    first, second = _pumps(lowered)
    [(op, at, _)] = _changes(lowered)
    assert op == "shift_frequency"
    # The change is made where the line is free, where the second pump
    # starts: the pump gains no phase at the new frequency before it starts.
    assert at == second
    drives, _ = lowered._concrete().drive_frames([], 1)
    # The pumps, not qudit 0's drive at 5 GHz.
    pumped = [d for d in drives if abs(d[3] - 5.0e9) > 1.0]
    [(_, _, _, before, _)] = [d for d in pumped if d[2] == first]
    [(_, _, _, frequency, phase)] = [d for d in pumped if d[2] == second]
    assert frequency > before
    assert math.remainder(phase, 2 * math.pi) == pytest.approx(0.0, abs=1e-12)
