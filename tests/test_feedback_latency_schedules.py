# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Every schedule starts an operation that depends on a readout once the
readout has ended and the controller's feedback latency has passed: a
branch on it (the direct case), a pulse on a tone a branch on it changed
(A), a measured value out of an if (B), a request that sends it (C)."""

from __future__ import annotations

import os
import subprocess
import sys

import cudaq_pulse as pulse
import pytest
from cudaq_pulse import Controller, ControlSystem
from cudaq_pulse.controller import ReadoutLine
from cudaq_pulse.quantum_systems import PhysicalQudit

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

POLICIES = ["asap", "alap", None, "rcp", "alap_rcp"]


def _qudits():
    return {
        i: PhysicalQudit(i, 4.5e9 + 1.0e5 * i, 37.7, 9.2, anharmonicity_hz=-215e6) for i in range(2)
    }


def _qpu(latency, clock_ghz=2.0, steps=8):
    qudits = _qudits()
    extra = {"feedback_latency_cycles": latency} if latency else {}
    controller = Controller(
        clock_ghz=clock_ghz,
        cycles_per_timestep=steps,
        drive_lines=[0, 1],
        readout_lines=[ReadoutLine([0, 1], max_concurrent_tones=2)],
        max_amplitude=1.0,
        **extra,
    )
    system = ControlSystem(
        controllers=[controller],
        reference_clock_ghz=clock_ghz,
        max_concurrent_drives=2,
        max_concurrent_readouts=2,
    )
    return pulse.quantum_system(
        name=f"latency_{latency}_{clock_ghz}", qudits=qudits, control_system=system, clock_ghz=2.0
    )


def _lowered(kernel, qpu, policy):
    options = {"schedule": policy} if policy else {}
    return pulse.compile(kernel, quantum_system=qpu, **options).lower(qpu.qudits[0:2])


def _starts(lowered, kind):
    return sorted(e.start_cycles for e in lowered.schedule if e.kind == kind)


@pulse.kernel
def drive_in_if(qs):
    d = get_drive_line(qs[0])
    r = get_readout_line(qs[0])
    bit = readout(r, square(400, 0.05))
    if bit:
        drive(d, square(40, 0.3))


@pulse.kernel
def phase_in_if(qs):
    d = get_drive_line(qs[0])
    r = get_readout_line(qs[0])
    bit = readout(r, square(400, 0.05))
    if bit:
        shift_phase(d.tone, 3.14)
    drive(d, square(40, 0.3))


@pulse.kernel
def two_readouts(qs):
    r = get_readout_line(qs[0])
    readout(r, square(400, 0.05))
    readout(r, square(400, 0.05))


@pytest.mark.each_value
@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize("latency", [0, 400])
def test_a_pulse_on_a_tone_a_branch_changed_waits_for_the_latency(latency, policy):
    # A: the drive plays the phase the bit chose. Before, asap and alap
    # started it at 400, and nothing refused it.
    lowered = _lowered(phase_in_if, _qpu(latency), policy)
    assert _starts(lowered, "drive") == [400 + latency]


@pytest.mark.parametrize("policy", ["asap", "alap", None])
def test_a_kernel_compiled_for_no_control_system_waits_for_the_qudits_one(policy):
    # Lowered on qudits whose controller has 400 cycles of feedback latency.
    # Before, nothing waited and nothing checked.
    qpu = _qpu(400)
    options = {"schedule": policy} if policy else {}
    lowered = pulse.compile(drive_in_if, **options).lower(qpu.qudits[0:2])
    assert _starts(lowered, "drive") == [800]
    assert lowered.options.machine is qpu.control_system._machine


@pytest.mark.parametrize("order", [(0, 1, 2), (2, 1, 0), (1, 2, 0)])
@pytest.mark.parametrize("compiled", [True, False])
def test_one_kernel_lowered_on_several_control_systems_gets_each_one(compiled, order):
    # Quantum systems that differ only in their control system share a
    # fingerprint. Before, the cache keyed by it handed the second lowering
    # the first one's schedule and machine, whichever came first.
    plain = _qpu(400).replace(control_system=None)
    systems = [(plain, 400), (_qpu(0), 400), (_qpu(400), 800)]
    kernel = pulse.compile(drive_in_if) if compiled else drive_in_if
    for i in order:
        qpu, drive = systems[i]
        lowered = kernel.lower(qpu.qudits[0:2])
        assert _starts(lowered, "drive") == [drive]
        if qpu.control_system is None:
            assert lowered.options.machine.controller is None
            continue
        # Equal control systems share an entry (drive_in_if is lowered by
        # other tests too).
        assert lowered.options.machine == qpu.control_system._machine
        [controller] = qpu.control_system.controllers
        assert pulse.controller.check(lowered, controller) == []


@pytest.mark.parametrize("plain_first", [True, False])
def test_a_kernel_compiled_for_no_control_system_is_checked_against_the_qudits_one(plain_first):
    # The qudits' controller plays amplitudes up to 0.1: the drive of 0.3 is
    # refused there, and compiles without a control system, in either order.
    weak = Controller(clock_ghz=2.0, drive_lines=[0, 1], readout_lines=[0, 1], max_amplitude=0.1)
    qpu = pulse.quantum_system(
        name="weak", qudits=_qudits(), control_system=ControlSystem(controllers=[weak])
    )
    plain = qpu.replace(control_system=None)
    kernel = pulse.compile(drive_in_if)
    if plain_first:
        assert _starts(kernel.lower(plain.qudits[0:2]), "drive") == [400]
    with pytest.raises(pulse.controller.ControllerLimitError, match="amplitude"):
        kernel.lower(qpu.qudits[0:2])
    assert _starts(kernel.lower(plain.qudits[0:2]), "drive") == [400]


@pytest.mark.parametrize("policy", POLICIES)
def test_a_readout_line_s_fine_delay_is_waited_for_rounded_up(policy):
    # 0.3 ns at 2 GHz is 0.6 of a cycle the hardware adds below the grid:
    # the readout ends as played 1 cycle after its scheduled end. Before,
    # every schedule waited from the scheduled end.
    controller = Controller(
        drive_lines=[0, 1],
        readout_lines=[ReadoutLine(0, delay_ns=0.3), ReadoutLine(1)],
        max_fine_delay_ns=1.0,
        feedback_latency_cycles=400,
    )
    qpu = pulse.quantum_system(
        name="fine_delay", qudits=_qudits(), control_system=ControlSystem(controllers=[controller])
    )
    lowered = _lowered(drive_in_if, qpu, policy)
    assert _starts(lowered, "drive") == [801]


@pytest.mark.parametrize("caller", ["asap", "alap", None])
@pytest.mark.parametrize("callee", ["asap", "alap"])
def test_a_kernel_with_its_own_schedule_waits_for_the_latency(callee, caller):
    @pulse.kernel(schedule=callee)
    def phase_on_bit(q, m):
        d = get_drive_line(q)
        if m:
            shift_phase(d.tone, 3.14)
        drive(d, square(40, 0.3))

    @pulse.kernel
    def top(qs):
        m = readout(get_readout_line(qs[0]), square(400, 0.05))
        phase_on_bit(qs[1], m)

    lowered = _lowered(top, _qpu(400), caller)
    assert _starts(lowered, "drive") == [800]


@pulse.kernel(max_duration_cycles=500)
def budgeted(qs):
    d = get_drive_line(qs[0])
    r = get_readout_line(qs[0])
    m = readout(r, square(400, 0.05))
    if m:
        drive(d, square(40, 0.3))


@pytest.mark.parametrize("policy", POLICIES)
def test_a_budget_the_latency_breaks_names_it(policy):
    with pytest.raises(RuntimeError) as caught:
        _lowered(budgeted, _qpu(400), policy)
    assert (
        "kernel 'budgeted' takes 840 cycles, more than max_duration_cycles=500, waiting 400 "
        "cycles of feedback latency after the readouts its operations depend on; let its "
        "operations overlap, shorten them or raise max_duration_cycles"
    ) in str(caught.value)


def _reacting(reaction_ns):
    @pulse.classical(
        max_latency_ns=100, reaction_deadline_ns=reaction_ns, name=f"react{int(reaction_ns)}"
    )
    def respond(m: pulse.Bits) -> pulse.Bits:
        return [m[0]]

    @pulse.kernel
    def react(qs):
        d = get_drive_line(qs[0])
        r = get_readout_line(qs[0])
        m = readout(r, square(400, 0.05))
        if respond.submit([m]).result()[0]:
            drive(d, square(40, 0.3))

    return react


@pytest.mark.parametrize("policy", POLICIES)
def test_a_reaction_deadline_the_latency_breaks_names_it(policy):
    # The request cannot leave before 800: its answer is due 601 cycles
    # after the readout ends, and 300 ns allow 600.
    with pytest.raises(Exception) as caught:
        _lowered(_reacting(300), _qpu(400), policy)
    assert (
        "cannot react in time: its answer is due 601 cycles after the readouts it carries end "
        "(400 of them the feedback latency before the request can leave), but "
        "reaction_deadline_ns allows 600 (slack -1); lower max_latency_ns, use a faster link "
        "or raise reaction_deadline_ns"
    ) in str(caught.value)
    # 400 ns are met.
    [call] = _lowered(_reacting(400), _qpu(400), policy).classical_report()
    assert call.submit_cycles == 800


def _two():
    """qudit 0 on controllers[0], which hands an outcome to controllers[1],
    playing qudit 1, 1000 cycles after its own 100: 1100 after a readout."""
    a = Controller(
        clock_ghz=2.0,
        drive_lines=[0],
        readout_lines=[0],
        max_amplitude=1.0,
        feedback_latency_cycles=100,
        peer_latency_cycles=1000,
    )
    b = Controller(
        clock_ghz=2.0,
        drive_lines=[1],
        readout_lines=[1],
        max_amplitude=1.0,
        feedback_latency_cycles=100,
    )
    return pulse.quantum_system(
        name="two_controllers",
        qudits=_qudits(),
        control_system=ControlSystem(controllers=[a, b], reference_clock_ghz=2.0),
    )


def _blocks_on_two(callee):
    @pulse.kernel(schedule=callee)
    def branch_on(q, m):
        if m:
            drive(get_drive_line(q), square(40, 0.3))

    @pulse.kernel
    def bit_into_a_branch(qs):
        m = readout(get_readout_line(qs[0]), square(400, 0.05))
        branch_on(qs[1], m)

    @pulse.kernel(schedule=callee)
    def phase_on(q, m):
        d = get_drive_line(q)
        if m:
            shift_phase(d.tone, 3.14)
        drive(d, square(40, 0.3))

    @pulse.kernel
    def bit_into_a_phase(qs):
        m = readout(get_readout_line(qs[0]), square(400, 0.05))
        phase_on(qs[1], m)

    @pulse.kernel(schedule=callee)
    def readout_and_phase(q, q2):
        d = get_drive_line(q2)
        if readout(get_readout_line(q), square(400, 0.05)):
            shift_phase(d.tone, 3.14)

    @pulse.kernel
    def phase_out_of_a_block(qs):
        readout_and_phase(qs[0], qs[1])
        drive(get_drive_line(qs[1]), square(40, 0.3))

    @pulse.kernel(schedule=callee)
    def flip(q):
        drive(get_drive_line(q), square(40, 0.3))

    @pulse.kernel
    def block_in_an_arm(qs):
        if readout(get_readout_line(qs[0]), square(400, 0.05)):
            flip(qs[1])

    return [bit_into_a_branch, bit_into_a_phase, phase_out_of_a_block, block_in_an_arm]


@pytest.mark.pairwise
@pytest.mark.parametrize("caller", ["asap", "alap", None])
@pytest.mark.parametrize("callee", ["asap", "alap"])
@pytest.mark.parametrize("shape", [0, 1, 2, 3])
def test_a_block_on_two_controllers_waits_for_the_outcome_to_reach_the_other(shape, callee, caller):
    # The readout on controllers[0] ends at 400; its outcome is usable on
    # controllers[1] 1100 later, as the flat schedule waits. Before, the
    # block took only the reader's 100: the drive started at 500 (a phase
    # changed in the block) and compiled, or at 1000 and was refused.
    qpu = _two()
    kernel = _blocks_on_two(callee)[shape]
    options = {"schedule": caller} if caller else {}
    lowered = pulse.compile(kernel, quantum_system=qpu, **options).lower(qpu.qudits[0:2])
    flat = pulse.compile(kernel, quantum_system=qpu, flatten_schedules=True, **options).lower(
        qpu.qudits[0:2]
    )
    assert _starts(lowered, "drive") == _starts(flat, "drive") == [1500]
    assert pulse.controller.check(lowered) == []


@pytest.mark.level0
@pytest.mark.parametrize("callee", ["asap", "alap"])
def test_a_block_on_two_controllers_knows_both_and_holds_no_line(callee):
    # A block's readout on controllers[0] ends at 400. The phase a branch on
    # it changes is played on controllers[1], which the outcome reaches 1100
    # later: the drive after the block starts at 1500. Under the default
    # schedule the readout line is not held for the latency, so the next
    # readout on it starts at 400. A block that lost its controllers and held
    # its lines started both at 500.
    @pulse.kernel(schedule=callee)
    def read(r):
        readout(r, square(400, 0.05))

    @pulse.kernel
    def read_twice(qs):
        r = get_readout_line(qs[0])
        read(r)
        readout(r, square(400, 0.05))

    qpu = _two()
    for kernel, kind, start in (
        (_blocks_on_two(callee)[2], "drive", 1500),
        (read_twice, "readout", 400),
    ):
        lowered = pulse.compile(kernel, quantum_system=qpu).lower(qpu.qudits[0:2])
        flat = pulse.compile(kernel, quantum_system=qpu, flatten_schedules=True).lower(
            qpu.qudits[0:2]
        )
        assert _starts(lowered, kind)[-1] == _starts(flat, kind)[-1] == start
        assert pulse.controller.check(lowered) == []


def _carried_across(callee, depth):
    """A loop that branches, on qudit 1's tone, on the readout of qudit 0
    made `depth` trips before."""

    @pulse.kernel(schedule=callee, unroll_threshold=0)
    def two_deep(q, q2):
        d = get_drive_line(q2)
        r = get_readout_line(q)
        a = readout(r, square(40, 0.05))
        b = readout(r, square(40, 0.05))
        for _ in range(8):
            if a:
                shift_phase(d.tone, 3.14)
            a = b
            b = readout(r, square(400, 0.05))

    @pulse.kernel(schedule=callee, unroll_threshold=0)
    def three_deep(q, q2):
        d = get_drive_line(q2)
        r = get_readout_line(q)
        a = readout(r, square(40, 0.05))
        b = readout(r, square(40, 0.05))
        c = readout(r, square(40, 0.05))
        for _ in range(8):
            if a:
                shift_phase(d.tone, 3.14)
            a = b
            b = c
            c = readout(r, square(400, 0.05))

    block = two_deep if depth == 2 else three_deep

    @pulse.kernel
    def top(qs):
        block(qs[0], qs[1])
        drive(get_drive_line(qs[1]), square(40, 0.3))

    return top


@pytest.mark.parametrize("caller", ["asap", "alap"])
@pytest.mark.parametrize("callee", ["asap", "alap"])
@pytest.mark.parametrize(("depth", "eighth"), [(2, 2480), (3, 2120)])
def test_a_measurement_carried_in_a_block_waits_for_the_other_controller(
    depth, eighth, callee, caller
):
    # The drive after the block plays the phase the eighth readout chose,
    # which ends at `eighth`: 1100 later on controllers[1]. Before, the
    # block handed the tone out at the readout's end plus 100.
    qpu = _two()
    kernel = _carried_across(callee, depth)
    lowered = pulse.compile(kernel, quantum_system=qpu, schedule=caller).lower(qpu.qudits[0:2])
    flat = pulse.compile(kernel, quantum_system=qpu, schedule=caller, flatten_schedules=True).lower(
        qpu.qudits[0:2]
    )
    for each in (lowered, flat):
        ends = sorted(
            e.start_cycles + e.duration_cycles for e in each.schedule if e.kind == "readout"
        )
        assert ends[7] == eighth
        [drive] = _starts(each, "drive")
        assert drive >= eighth + 1100
        assert pulse.controller.check(each) == []
    if caller == "asap":
        assert _starts(lowered, "drive") == _starts(flat, "drive") == [eighth + 1100]


# alap and alap_rcp end a program at its last operation: a readout line's
# hold after the last readout (for the next operation on the line, of which
# there is none) and a sync's instant (it plays nothing) do not lengthen it.


@pulse.kernel
def measure_while_driving(qs):
    d1 = get_drive_line(qs[1])
    drive(d1, square(40, 0.2))
    readout(get_readout_line(qs[0]), square(400, 0.05))


@pytest.mark.parametrize("policy", ["asap", "rcp"])
def test_asap_and_rcp_keep_a_readout_s_hold_for_the_next_operation(policy):
    # The hold still makes the next operation on the readout line wait.
    lowered = _lowered(two_readouts, _qpu(400), policy)
    assert _starts(lowered, "readout") == ([0, 800] if policy == "rcp" else [0, 400])


@pulse.classical(max_latency_ns=400)
def check_bit(bits: pulse.Bits) -> pulse.Bits:
    return [bits[0]]


@pulse.kernel
def answer_then_sync(qs):
    m = readout(get_readout_line(qs[0]), square(400, 0.05))
    if check_bit.submit([m]).result()[0]:
        sync(get_drive_line(qs[1]), get_readout_line(qs[1]))
    drive(get_drive_line(qs[0]), square(40, 0.3))


# The program's length on main (before the last end) and now, by system and
# policy: the answer taken at its forward time ends the program, and the
# drive ends with it rather than at the sync's instant in the arm.
ANSWER_THEN_SYNC = {
    "one": {
        "asap": (1601, 1601),
        "alap": (1608, 1601),
        "rcp": (1601, 1601),
        "alap_rcp": (1608, 1601),
    },
    "two": {
        "asap": (1301, 1301),
        "alap": (1500, 1301),
        "rcp": (1301, 1301),
        "alap_rcp": (1500, 1301),
    },
}


@pytest.mark.each_value
@pytest.mark.parametrize("policy", ["asap", "alap", "rcp", "alap_rcp"])
@pytest.mark.parametrize("system", ["one", "two"])
def test_an_answer_ends_by_the_last_end_as_a_pulse_does(system, policy):
    # The answer an arm's sync waits for is taken by the last end: the sync
    # at the arm's latest time once pulled the answer past the last end.
    qpu = _qpu(400) if system == "one" else _two()
    lowered = _lowered(answer_then_sync, qpu, policy)
    before, now = ANSWER_THEN_SYNC[system][policy]
    cycles = round(float(lowered.duration) * 2)
    assert cycles == now <= before
    assert pulse.controller.check(lowered) == []
    [answer] = [e.start_cycles for e in lowered.schedule if e.kind == "answer"]
    assert answer == now


def _answer_then_sync_loop(threshold):
    @pulse.kernel(unroll_threshold=threshold)
    def answer_then_sync_loop(qs):
        r0, d0 = get_readout_line(qs[0]), get_drive_line(qs[0])
        d1, r1 = get_drive_line(qs[1]), get_readout_line(qs[1])
        for _ in range(30):
            m = readout(r0, square(400, 0.05))
            if check_bit.submit([m]).result()[0]:
                sync(d1, r1)
            drive(d0, square(40, 0.3))

    return answer_then_sync_loop


@pytest.mark.each_value
@pytest.mark.parametrize("threshold", [0, 10**6])
@pytest.mark.parametrize(
    ("system", "policy", "before", "now"),
    [
        ("one", "alap", 13208, 13201),
        ("one", "alap_rcp", 24808, 24801),
        ("two", "alap", 13100, 12901),
        ("two", "alap_rcp", 16000, 15801),
    ],
)
def test_an_answer_in_a_loop_ends_by_the_last_end(system, policy, before, now, threshold):
    # Rolled and unrolled, 30 trips: the last answer ends the program.
    qpu = _qpu(400) if system == "one" else _two()
    lowered = pulse.compile(
        _answer_then_sync_loop(threshold), quantum_system=qpu, schedule=policy
    ).lower(qpu.qudits[0:2])
    assert round(float(lowered.duration) * 2) == now <= before
    assert pulse.controller.check(lowered) == []


@pulse.classical(max_latency_ns=200)
def delay_of(bits: pulse.Bits) -> float:
    return 48.0 + 24.0 * bits[0]


def _nested_after_a_variable_wait(outer, inner):
    @pulse.kernel
    def nested(qs):
        d0 = get_drive_line(qs[0])
        r0 = get_readout_line(qs[0])
        d1 = get_drive_line(qs[1])
        r1 = get_readout_line(qs[1])
        m = readout(r0, square(96, 0.05))
        wait(d0, delay_of.submit([m]).result(), bounds=(48, 384))
        drive(d0, square(24, 0.1))
        sync(d1, r1)
        readout(r1, square(32, 0.05))
        for _ in range(outer):
            drive(d1, square(16, 0.3))
            for _ in range(inner):
                drive(d1, square(40, 0.2))

    return nested


def _events(lowered):
    return sorted((e.kind, e.line, e.start_cycles, e.duration_cycles) for e in lowered.schedule)


# The cases beside the pairs each catch a fault the pairs miss.
@pytest.mark.pairwise(keep=["40-30-one-alap"])
@pytest.mark.parametrize("policy", ["alap", "alap_rcp"])
@pytest.mark.parametrize("system", ["one", "two"])
@pytest.mark.parametrize(("outer", "inner"), [(20, 8), (40, 30), (12, 15)])
def test_alap_ends_nested_rolled_loops_where_unrolled_ones_end(outer, inner, system, policy):
    # The last end of an outer loop counts the iterations its inner loop
    # skips: rolled, the loops end and play as unrolled, every pulse after
    # the variable wait and the readout tied to them by the sync.
    qpu = _qpu(0) if system == "one" else _two()
    kernel = _nested_after_a_variable_wait(outer, inner)
    rolled, unrolled = (
        pulse.compile(
            kernel, quantum_system=qpu, schedule=policy, unroll_threshold=threshold, passes=()
        ).lower(qpu.qudits[0:2])
        for threshold in (0, 10**7)
    )
    assert _events(rolled) == _events(unrolled)
    assert rolled.duration == unrolled.duration


def _apart():
    """Two controllers, each with one qudit's lines, and no reference clock."""
    controllers = [
        Controller(
            clock_ghz=2.0,
            drive_lines=[i],
            readout_lines=[i],
            max_amplitude=1.0,
            feedback_latency_cycles=40,
        )
        for i in range(2)
    ]
    return pulse.quantum_system(
        name="apart", qudits=_qudits(), control_system=ControlSystem(controllers=controllers)
    )


def _rounds_in_an_arm(trips):
    @pulse.kernel
    def rounds(qs):
        d0 = get_drive_line(qs[0])
        d1 = get_drive_line(qs[1])
        if readout(get_readout_line(qs[0]), square(20, 0.01)):
            for _ in range(trips):
                drive(d0, square(40, 0.1))
                drive(d1, square(8, 0.2))

    return rounds


@pytest.mark.pairwise
@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize("system", ["apart", "two"])
@pytest.mark.parametrize("trips", [3, 50])
def test_a_rolled_loop_in_an_arm_on_two_controllers_plays_as_unrolled(trips, system, policy):
    # The loop moves the lines of the two controllers by different
    # distances, and the outcome reaches them at different times.
    qpu = _apart() if system == "apart" else _two()
    kernel = _rounds_in_an_arm(trips)
    rolled, unrolled = (
        pulse.compile(
            kernel, quantum_system=qpu, schedule=policy, unroll_threshold=threshold, passes=()
        ).lower(qpu.qudits[0:2])
        for threshold in (0, 10**7)
    )
    assert _events(rolled) == _events(unrolled)
    assert rolled.duration == unrolled.duration


def _nested_rounds_in_an_arm(trips, inner):
    @pulse.kernel
    def rounds(qs):
        d0 = get_drive_line(qs[0])
        d1 = get_drive_line(qs[1])
        if readout(get_readout_line(qs[0]), square(20, 0.01)):
            for _ in range(trips):
                drive(d1, square(40, 0.2))
                for _ in range(inner):
                    drive(d0, square(40, 0.1))
                drive(d1, square(40, 0.2))

    return rounds


@pytest.mark.parametrize(("trips", "inner"), [(120, 3), (50, 6)])
def test_a_rolled_loop_holding_a_loop_in_an_arm_on_two_controllers_fits_its_latency(trips, inner):
    # The inner loop skips iterations of its own, whose starts no group of
    # lines has: the arm starts for every controller where its earliest op
    # does, and the outcome reaches each controller before its first pulse.
    qpu = _two()
    lowered = pulse.compile(
        _nested_rounds_in_an_arm(trips, inner),
        quantum_system=qpu,
        schedule="alap",
        unroll_threshold=0,
        passes=(),
    ).lower(qpu.qudits[0:2])
    events = list(lowered.schedule)
    read = max(e.start_cycles + e.duration_cycles for e in events if e.kind == "readout")
    first = [
        min(e.start_cycles for e in events if e.kind == "drive" and e.line == line)
        for line in (0, 1)
    ]
    assert first[0] >= read + 100
    assert first[1] >= read + 1100


def _rounds_with_a_sync(kind, trips):
    @pulse.kernel
    def synced_with_another_controller(qs):
        d0 = get_drive_line(qs[0])
        d1 = get_drive_line(qs[1])
        d2 = get_drive_line(qs[2])
        if readout(get_readout_line(qs[0]), square(20, 0.01)):
            for _ in range(trips):
                drive(d0, square(40, 0.1))
                drive(d1, square(8, 0.2))
                sync(d0, d2)

    @pulse.kernel
    def the_second_line_synced(qs):
        d0 = get_drive_line(qs[0])
        d1 = get_drive_line(qs[1])
        d2 = get_drive_line(qs[2])
        if readout(get_readout_line(qs[0]), square(20, 0.01)):
            for _ in range(trips):
                drive(d1, square(40, 0.1))
                drive(d0, square(8, 0.2))
                sync(d1, d2)

    @pulse.kernel
    def synced_before_the_drives(qs):
        d0 = get_drive_line(qs[0])
        d1 = get_drive_line(qs[1])
        d2 = get_drive_line(qs[2])
        if readout(get_readout_line(qs[0]), square(20, 0.01)):
            for _ in range(trips):
                sync(d0, d2)
                drive(d0, square(40, 0.1))
                drive(d1, square(8, 0.2))

    @pulse.kernel
    def synced_on_the_readout_s_controller(qs):
        d0 = get_drive_line(qs[0])
        d1 = get_drive_line(qs[1])
        d2 = get_drive_line(qs[2])
        if readout(get_readout_line(qs[0]), square(20, 0.01)):
            for _ in range(trips):
                drive(d0, square(40, 0.1))
                sync(d0, d1)
                drive(d2, square(8, 0.2))

    return {
        "another": synced_with_another_controller,
        "second": the_second_line_synced,
        "before": synced_before_the_drives,
        "own": synced_on_the_readout_s_controller,
    }[kind]


@pytest.mark.pairwise
@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize("kind", ["another", "second", "before", "own"])
@pytest.mark.parametrize("trips", [3, 4, 50])
def test_a_rolled_loop_in_an_arm_with_a_sync_on_two_controllers_is_scheduled_as_unrolled(
    trips, kind, policy
):
    # The loop drives two lines that move by different distances and syncs
    # one of them with a line that has no op in it: of controllers[1]
    # ("another": the outcome reaches that controller, 400 + 300 cycles
    # after the readout, by the first sync, also where the backward pass
    # extrapolates the first iterations; "second": the synced line is the
    # second the loop carries; "before": each iteration starts with the
    # sync), or of the readout's own controller ("own": that sync waits for
    # no other controller's latency).
    qpu = _two_with_lanes()
    rolled, unrolled = (
        pulse.compile(
            _rounds_with_a_sync(kind, trips),
            quantum_system=qpu,
            schedule=policy,
            unroll_threshold=threshold,
            passes=(),
        ).lower(qpu.qudits[0:4])
        for threshold in (0, 10**7)
    )
    assert _events(rolled) == _events(unrolled)
    assert rolled.duration == unrolled.duration
    if policy == "alap" and kind == "another":
        read = max(
            e.start_cycles + e.duration_cycles for e in rolled.schedule if e.kind == "readout"
        )
        synced = min(
            e.start_cycles + e.duration_cycles
            for e in rolled.schedule
            if e.kind == "drive" and e.line == 0
        )
        assert synced >= read + 700


def _four_on(name, *controllers, reference_clock_ghz=None):
    """Four qudits; each controller drives and reads out the qudits it is
    given with, with its own keyword arguments."""
    qudits = {
        i: PhysicalQudit(i, 4.6e9 + 7.0e7 * i, 40.0, 20.0, anharmonicity_hz=-2.1e8)
        for i in range(4)
    }
    system = ControlSystem(
        controllers=[
            Controller(drive_lines=q, readout_lines=q, max_amplitude=1.0, **extra)
            for q, extra in controllers
        ],
        **({"reference_clock_ghz": reference_clock_ghz} if reference_clock_ghz else {}),
    )
    return pulse.quantum_system(name=name, qudits=qudits, clock_ghz=2.0, control_system=system)


@pulse.kernel
def a_sync_before_a_loop_with_readouts(qs):
    c = get_drive_line(qs[2])
    d = get_drive_line(qs[3])
    s = get_readout_line(qs[2])
    if readout(get_readout_line(qs[0]), square(40, 0.05)):
        if readout(s, square(24, 0.05)):
            for _ in range(3):
                sync(d, c)
                for _ in range(3):
                    drive(c, square(20, 0.1))
                    readout(s, square(16, 0.05))


@pulse.kernel
def a_sync_in_a_measured_if_in_a_loop(qs):
    b = get_drive_line(qs[1])
    d = get_drive_line(qs[3])
    s = get_readout_line(qs[2])
    if readout(get_readout_line(qs[0]), square(16, 0.05)):
        drive(b, square(8, 0.1))
    else:
        for _ in range(6):
            drive(b, square(12, 0.15))
            if readout(s, square(16, 0.05)):
                sync(b, s)
                drive(d, square(12, 0.2))


@pulse.kernel
def a_sync_on_a_line_out_of_a_sync(qs):
    a = get_drive_line(qs[0])
    b = get_drive_line(qs[1])
    c = get_drive_line(qs[2])
    d = get_drive_line(qs[3])
    if readout(get_readout_line(qs[0]), square(16, 0.05)):
        for _ in range(5):
            sync(a, b)
            sync(b, c)
            drive(a, square(8, 0.15))
            drive(d, square(4, 0.1))
    drive(a, square(4, 0.1))


@pulse.kernel
def a_sync_on_a_line_out_of_an_inner_loop(qs):
    a = get_drive_line(qs[0])
    c = get_drive_line(qs[2])
    d = get_drive_line(qs[3])
    s = get_readout_line(qs[2])
    if readout(get_readout_line(qs[0]), square(16, 0.05)):
        for _ in range(5):
            drive(a, square(12, 0.1))
            for _ in range(2):
                sync(c, s)
            sync(c, d)
            drive(c, square(6, 0.1))
        drive(c, square(60, 0.1))
    drive(a, square(4, 0.1))


@pulse.kernel
def a_sync_on_a_line_an_inner_loop_carries(qs):
    a = get_drive_line(qs[0])
    b = get_drive_line(qs[1])
    c = get_drive_line(qs[2])
    s = get_readout_line(qs[2])
    if readout(get_readout_line(qs[0]), square(16, 0.05)):
        for _ in range(5):
            drive(a, square(8, 0.1))
            for _ in range(2):
                sync(c, s)
            sync(c, b)
            drive(c, square(6, 0.1))
        drive(c, square(60, 0.1))
    drive(a, square(4, 0.1))


def _two_plain():
    return _four_on("two_plain", ([0, 1], {}), ([2, 3], {}))


def _two_lat():
    return _four_on(
        "two_lat",
        ([0, 1], {"feedback_latency_cycles": 10, "peer_latency_cycles": 50}),
        ([2, 3], {"feedback_latency_cycles": 30, "peer_latency_cycles": 8}),
        reference_clock_ghz=2.0,
    )


def _three():
    return _four_on(
        "three",
        ([0], {"feedback_latency_cycles": 8, "peer_latency_cycles": {1: 20, 2: 60}}),
        (
            [1, 2],
            {"cycles_per_timestep": 2, "feedback_latency_cycles": 0, "peer_latency_cycles": 36},
        ),
        ([3], {"cycles_per_timestep": 4, "feedback_latency_cycles": 24}),
        reference_clock_ghz=2.0,
    )


@pytest.mark.parametrize(
    ("kernel", "system"),
    [
        (a_sync_before_a_loop_with_readouts, _two_plain),
        (a_sync_in_a_measured_if_in_a_loop, _three),
        (a_sync_on_a_line_out_of_a_sync, _two_lat),
        (a_sync_on_a_line_out_of_an_inner_loop, _three),
        (a_sync_on_a_line_an_inner_loop_carries, _two_plain),
    ],
    ids=[
        "sync_before_a_loop",
        "sync_in_a_measured_if",
        "line_out_of_a_sync",
        "line_out_of_an_inner_loop",
        "line_an_inner_loop_carries",
    ],
)
def test_a_rolled_loop_in_an_arm_with_a_sync_is_scheduled_alap_as_unrolled(kernel, system):
    # A sync starts its controller in the arm but is no op of its lines'
    # group, and a controller starts in a group where the earliest of its
    # ops and syncs there does: were either not so, the first two would be
    # scheduled otherwise rolled than unrolled. A sync's group is the one
    # its first line comes from, also through another sync, out of an inner
    # loop, or as a line an inner loop carries (not the rolled loop's own).
    qpu = system()
    rolled, unrolled = (
        pulse.compile(
            kernel, quantum_system=qpu, schedule="alap", unroll_threshold=threshold, passes=()
        ).lower(qpu.qudits[0:4])
        for threshold in (0, 10**7)
    )
    assert _events(rolled) == _events(unrolled)
    assert rolled.duration == unrolled.duration


def _alap_rcp_beside_a_readout(shrink):
    """The drive and readout starts of measure_while_driving under alap_rcp with
    the test hook CUDAQ_PULSE_TEST_SHRINK_LAST_END set to `shrink`."""
    code = (
        "import cudaq_pulse as pulse\n"
        "from tests.test_feedback_latency_schedules import _qpu, measure_while_driving\n"
        "qpu = _qpu(400)\n"
        "low = pulse.compile(measure_while_driving, quantum_system=qpu, schedule='alap_rcp')"
        ".lower(qpu.qudits[0:2])\n"
        "starts = sorted((e.kind, e.start_cycles) for e in low.schedule)\n"
        "print(starts, round(float(low.duration) * 2))\n"
    )
    env = dict(os.environ, CUDAQ_PULSE_TEST_SHRINK_LAST_END=shrink)
    return subprocess.run(
        [sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True, cwd=ROOT
    ).stdout.strip()


def test_a_schedule_that_breaks_the_last_end_is_scheduled_without_it():
    # The test hook moves the last end 100 cycles early, before the
    # readout's forward end: the backward schedule cannot keep to it, so the
    # round is scheduled again without it, as before the last end (the drive
    # lined up with the hold's end, 760-800), never refused.
    assert _alap_rcp_beside_a_readout("100") == "[('drive', 760), ('readout', 0)] 800"


@pytest.mark.parametrize("shrink", ["0", "-100", "abc", "1e2", " 5", ""])
def test_the_last_end_test_hook_takes_only_a_non_negative_integer(shrink):
    # Anything else is ignored: the drive ends with the readout.
    assert _alap_rcp_beside_a_readout(shrink) == "[('drive', 360), ('readout', 0)] 400"


def _answer_in_two_loops(threshold):
    @pulse.kernel(unroll_threshold=threshold)
    def answer_in_two_loops(qs):
        d = [get_drive_line(qs[i]) for i in range(4)]
        r = [get_readout_line(qs[i]) for i in range(4)]
        for _ in range(2):
            m = readout(r[2], square(32, 0.05))
            if decide_eagerly.submit([m]).result()[0]:
                sync(r[0], r[3])
                sync(r[3], r[1])
                readout(r[2], square(96, 0.05))
            else:
                readout(r[0], square(96, 0.05))
                drive(d[2], square(16, 0.1))
        for _ in range(5):
            drive(d[0], square(40, 0.1))

    return answer_in_two_loops


@pulse.classical(max_latency_ns=1000)
def decide_eagerly(bits: pulse.Bits) -> pulse.Bits:
    return [bits[0]]


def _two_with_lanes():
    """qudits 0 and 1 on controllers[0] (400 cycles of feedback, 300 to its
    peer), 2 and 3 on controllers[1]; three drive and two readout lanes."""
    qudits = {
        i: PhysicalQudit(i, 4.5e9 + 1.0e5 * i, 37.7, 9.2, anharmonicity_hz=-215e6) for i in range(4)
    }
    a = Controller(
        clock_ghz=2.0,
        drive_lines=[0, 1],
        readout_lines=[0, 1],
        max_amplitude=1.0,
        feedback_latency_cycles=400,
        peer_latency_cycles=300,
    )
    b = Controller(
        clock_ghz=2.0,
        drive_lines=[2, 3],
        readout_lines=[2, 3],
        max_amplitude=1.0,
        feedback_latency_cycles=100,
    )
    system = ControlSystem(
        controllers=[a, b],
        reference_clock_ghz=2.0,
        max_concurrent_drives=3,
        max_concurrent_readouts=2,
    )
    return pulse.quantum_system(
        name="two_lanes", qudits=qudits, control_system=system, clock_ghz=2.0
    )


@pytest.mark.parametrize("threshold", [0, 10**6])
def test_a_round_rolled_or_unrolled_ends_at_its_last_operation_under_the_last_end(threshold):
    # The lanes handed out under the last end are those an op is ready for
    # (the lane freed last of those free when it is ready), so the eager
    # call's answer is due before they take it: rolled as unrolled, the
    # last end holds and the program ends at its last operation, 4558
    # cycles. (Before, rolled, the round was scheduled without the last
    # end, at 4958 cycles.)
    qpu = _two_with_lanes()
    lowered = pulse.compile(
        _answer_in_two_loops(threshold), quantum_system=qpu, schedule="alap_rcp"
    ).lower(qpu.qudits[0:4])
    assert round(float(lowered.duration) * 2) == 4558
    assert pulse.controller.check(lowered) == []


# What a branch on a readout yields waits for the outcome to reach the
# controllers that play with it, and no other: a line its own, a tone every
# one that plays a pulse on it, anything else every controller.


def _peers(feedline=False):
    """qudit 0 (and 2) on controllers[0], qudit 1 on controllers[1]; an
    outcome is usable on its reader 100 cycles after its readout ends and on
    the other controller 1100 after."""
    first = Controller(
        clock_ghz=2.0,
        drive_lines=[0, 2] if feedline else [0],
        readout_lines=[ReadoutLine([0, 2], max_concurrent_tones=1)] if feedline else [0],
        max_amplitude=1.0,
        feedback_latency_cycles=100,
        peer_latency_cycles=1000,
    )
    second = Controller(
        clock_ghz=2.0,
        drive_lines=[1],
        readout_lines=[1],
        max_amplitude=1.0,
        feedback_latency_cycles=100,
        peer_latency_cycles={0: 1000},
    )
    qudits = {
        i: PhysicalQudit(i, 4.5e9 + 1.0e5 * i, 37.7, 9.2, anharmonicity_hz=-215e6) for i in range(3)
    }
    return pulse.quantum_system(
        name=f"peers_{feedline}",
        qudits=qudits,
        control_system=ControlSystem(controllers=[first, second], reference_clock_ghz=2.0),
    )


def _options(policy):
    return {"schedule": policy} if policy else {}


def _system_check(lowered):
    """What compiling checks a program against: every controller of its
    control system (``controller.check`` checks one controller's limits)."""
    machine = lowered.options.machine
    return list(pulse.controller._compile_check(lowered, machine.controller, machine._system)[0])


def _events(lowered, kinds=("drive", "readout")):
    return sorted((e.start_cycles, e.kind, e.line) for e in lowered.schedule if e.kind in kinds)


@pytest.mark.pairwise
@pytest.mark.parametrize("caller", ["asap", "alap", None])
@pytest.mark.parametrize("callee", ["asap", "alap"])
@pytest.mark.parametrize("across", [False, True])
def test_a_program_with_a_block_still_waits_for_every_controller(across, callee, caller):
    # A kernel called with its own schedule= does not tell which controllers
    # use what it hands out, so a program with one keeps waiting for the
    # outcome to reach every controller (1500), as before; flattened, the
    # line and its tone wait for qudit 0's controller only (540), unless the
    # tone is played on controllers[1] too.
    @pulse.kernel(schedule=callee)
    def reset(d, r):
        if readout(r, square(400, 0.05)):
            drive(d, square(40, 0.5))

    @pulse.kernel
    def reset_then_drive(qs):
        d = get_drive_line(qs[0])
        reset(d, get_readout_line(qs[0]))
        if across:
            drive(get_drive_line(qs[1]), square(40, 0.3), tone=d.tone)
        else:
            drive(d, square(40, 0.3))

    qpu = _peers()
    options = _options(caller)
    lowered = pulse.compile(reset_then_drive, quantum_system=qpu, **options).lower(qpu.qudits[0:2])
    flat = pulse.compile(
        reset_then_drive, quantum_system=qpu, flatten_schedules=True, **options
    ).lower(qpu.qudits[0:2])
    assert _starts(lowered, "drive")[-1] == 1500
    assert _starts(flat, "drive")[-1] == (1500 if across else 540)
    assert _system_check(lowered) == _system_check(flat) == []
