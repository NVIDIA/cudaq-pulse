# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Calibrated line delays, declared with each line (``DriveLine(5,
delay_ns=4.0)``): whole grid steps move a line's operations, the rest is its
fine delay, and a change of delays alone schedules again."""

from __future__ import annotations

import copy
import inspect
import json
import pickle
import re
import types

import cudaq_pulse as pulse
import numpy as np
import pytest
from cudaq_pulse.controller import DriveLine, ReadoutLine

from tests._handles import Q, ladder_target


@pulse.kernel
def two_lines(q, r):
    d = get_drive_line(q)
    e = get_drive_line(r)
    drive(d, square(8, 0.1))
    drive(e, square(8, 0.1))
    sync(d, e)
    drive(d, square(8, 0.1))


@pulse.kernel
def feedback(q, r):
    ro = get_readout_line(q)
    d = get_drive_line(r)
    m = readout(ro, square(100, 0.05))
    sync(ro, d)
    if m:
        drive(d, square(20, 0.3))


@pulse.kernel
def rabi(q, amplitude: float):
    d = get_drive_line(q)
    r = get_readout_line(q)
    for _ in range(3):
        drive(d, gaussian(16, amplitude, 4.0))
        wait(d, 4)
    sync(d, r)
    readout(r, square(40, 0.05))


def _delayed(delays=None, links=None, **controller):
    """A system of one controller (of the fields *controller*) playing the
    lines of qudits 0 to 3, each delayed as *delays* gives, by (role, qudit)."""
    delays = delays or {}
    box = pulse.Controller(
        drive_lines=[DriveLine(q, delay_ns=delays.get(("drive", q), 0.0)) for q in range(4)],
        readout_lines=[ReadoutLine(q, delay_ns=delays.get(("readout", q), 0.0)) for q in range(4)],
        **controller,
    )
    return pulse.ControlSystem(controllers=[box], links=links or {})


def _starts(lowered, kind="drive"):
    return [(e.qudit, e.start) for e in lowered.schedule if e.kind == kind]


def _lines(lowered):
    return {(line["role"], line["qudit"]): line for line in lowered.export_to_controller()["lines"]}


def test_whole_cycles_of_a_delay_move_the_lines_operations():
    plain = pulse.compile(two_lines, schedule="asap").lower(Q[0], Q[1])
    machine = _delayed({("drive", 0): 1.5})
    delayed = pulse.compile(two_lines, schedule="asap", control_system=machine).lower(Q[0], Q[1])
    # 1.5 ns is 3 cycles of the 2 GHz clock; only qudit 0's line moves.
    assert _starts(plain) == [(0, 0), (1, 0), (0, 8)]
    assert _starts(delayed) == [(0, 3), (1, 0), (0, 11)]
    lines = _lines(delayed)
    assert lines[("drive", 0)]["fine_delay_ns"] == 0.0
    assert lines[("drive", 1)]["fine_delay_ns"] == 0.0


def test_without_delays_nothing_changes():
    lowered = pulse.compile(two_lines).lower(Q[0], Q[1])
    assert "line_delays" not in lowered.mlir()
    assert all("fine_delay_ns" not in line for line in lowered.export_to_controller()["lines"])
    # A delay of no whole cycle moves nothing and adds no attribute.
    machine = _delayed({("drive", 0): 0.25}, max_fine_delay_ns=0.5)
    lowered = pulse.compile(two_lines, control_system=machine).lower(Q[0], Q[1])
    assert "line_delays" not in lowered.mlir()
    assert _lines(lowered)[("drive", 0)]["fine_delay_ns"] == pytest.approx(0.25)


def test_the_rest_of_a_delay_is_the_lines_fine_delay():
    # A 1 GHz controller starts every 2 cycles of the 2 GHz program clock:
    # steps of 1 ns.
    machine = _delayed({("drive", 1): 2.3}, clock_ghz=1.0, max_fine_delay_ns=1.0)
    lowered = pulse.compile(two_lines, schedule="asap", control_system=machine).lower(Q[0], Q[1])
    assert _starts(lowered) == [(0, 0), (1, 4), (0, 8)]
    lines = _lines(lowered)
    assert lines[("drive", 1)]["fine_delay_ns"] == pytest.approx(0.3)
    assert lines[("drive", 0)]["fine_delay_ns"] == 0.0
    # The export counts the controller's own cycles.
    program = lowered.export_to_controller()
    starts = [e["start_cycles"] for e in program["events"] if e["kind"] == "drive"]
    assert starts == [0, 2, 4]
    json.dumps(program)


def test_a_rest_the_controller_cannot_add_fails_to_compile():
    machine = _delayed({("drive", 1): 2.3}, clock_ghz=1.0)
    with pytest.raises(pulse.CompilationError) as caught:
        pulse.compile(two_lines, control_system=machine).lower(Q[0], Q[1])
    message = str(caught.value)
    assert message.startswith("the drive line of qudit 1 is delayed 2.3 ns (its delay_ns)")
    assert (
        "0.3 ns (0.3 of its controller's cycles) from a whole number of its 1 ns timesteps"
        in message
    )
    assert "give it max_fine_delay_ns, raise its alignment_tolerance_cycles to 0.3" in message
    assert "calibrate the delay to 2 or 3 ns" in message
    # Within the tolerance, the delay rounds to the nearest step.
    machine = _delayed({("drive", 1): 2.7}, clock_ghz=1.0, alignment_tolerance_cycles=1)
    lowered = pulse.compile(two_lines, schedule="asap", control_system=machine).lower(Q[0], Q[1])
    assert _starts(lowered) == [(0, 0), (1, 6), (0, 8)]
    assert _lines(lowered)[("drive", 1)]["fine_delay_ns"] == 0.0
    # Past the fine delay a controller has.
    machine = _delayed({("drive", 1): 2.3}, clock_ghz=1.0, max_fine_delay_ns=0.25)
    with pytest.raises(pulse.CompilationError, match="adds at most 0.25 ns of fine delay"):
        pulse.compile(two_lines, control_system=machine).lower(Q[0], Q[1])


@pytest.mark.parametrize("clock_ghz", [2.0, 1.8, 2.4, 1.1])
@pytest.mark.parametrize("fine", [{}, {"max_fine_delay_ns": 0.25}])
def test_each_value_the_refusal_of_a_delay_names_is_taken(clock_ghz, fine):
    system = ladder_target(4, clock_ghz=clock_ghz)

    def lowered(delay, **limits):
        machine = _delayed({("drive", 1): delay}, cycles_per_timestep=4, **{**fine, **limits})
        return pulse.compile(two_lines, control_system=machine).lower(
            system.qudits[0], system.qudits[1]
        )

    with pytest.raises(pulse.CompilationError) as caught:
        lowered(13.1)
    field, value, low, high = re.search(
        r"raise its (\w+) to (\S+), or calibrate the delay to (\S+) or (\S+) ns", str(caught.value)
    ).groups()
    assert lowered(float(low)) and lowered(float(high)) and lowered(13.1, **{field: float(value)})


def test_a_fine_delay_comes_in_whole_steps_of_the_controllers_fine_delay_step():
    stepped = {"clock_ghz": 1.0, "max_fine_delay_ns": 1.0, "fine_delay_step_ns": 0.25}
    # 0.3 ns past a whole timestep: the nearest step is 0.25 ns.
    machine = _delayed({("drive", 1): 2.3}, **stepped)
    lowered = pulse.compile(two_lines, schedule="asap", control_system=machine).lower(Q[0], Q[1])
    assert _lines(lowered)[("drive", 1)]["fine_delay_ns"] == pytest.approx(0.25)
    assert _starts(lowered) == [(0, 0), (1, 4), (0, 8)]
    # 0.9 ns: the nearest step, 1 ns, is the controller's whole range.
    machine = _delayed({("drive", 1): 2.9}, **stepped)
    lowered = pulse.compile(two_lines, schedule="asap", control_system=machine).lower(Q[0], Q[1])
    assert _lines(lowered)[("drive", 1)]["fine_delay_ns"] == pytest.approx(1.0)
    # Without a step, the rest is the fine delay, as before.
    machine = _delayed({("drive", 1): 2.3}, clock_ghz=1.0, max_fine_delay_ns=1.0)
    lowered = pulse.compile(two_lines, schedule="asap", control_system=machine).lower(Q[0], Q[1])
    assert _lines(lowered)[("drive", 1)]["fine_delay_ns"] == pytest.approx(0.3)
    # The step is the Python view's alone: no export lists it.
    assert "fine_delay_step_ns" not in json.dumps(lowered.export_to_controller())
    assert pulse.Controller().fine_delay_step_ns == 0.0
    # A time is converted before it is compared with 0.
    timed = pulse.Controller(fine_delay_step_ns=0.3 * pulse.ns, max_fine_delay_ns=1.0)
    assert timed.fine_delay_step_ns == 0.3 and type(timed.fine_delay_step_ns) is float
    assert pulse.Controller(fine_delay_step_ns=0 * pulse.ns).fine_delay_step_ns == 0.0
    with pytest.raises(pulse.InvalidValueError, match="fine_delay_step_ns must be a finite"):
        pulse.Controller(fine_delay_step_ns=float("inf"))
    # The range in whole steps: 3.8 ns past a timestep, with 3.75 ns of range
    # in steps of 0.25, is 3.75 ns, 0.05 ns from the rest.
    machine = _delayed(
        {("drive", 1): 3.8}, clock_ghz=0.25, max_fine_delay_ns=3.75, fine_delay_step_ns=0.25
    )
    lowered = pulse.compile(two_lines, schedule="asap", control_system=machine).lower(Q[0], Q[1])
    assert _lines(lowered)[("drive", 1)]["fine_delay_ns"] == pytest.approx(3.75)
    # 3.8 ns with 3.9 ns of range in steps of 0.5: its whole steps reach 3.5 ns,
    # 0.3 ns from the rest, more than half a step.
    machine = _delayed(
        {("drive", 1): 3.8}, clock_ghz=0.25, max_fine_delay_ns=3.9, fine_delay_step_ns=0.5
    )
    with pytest.raises(
        pulse.CompilationError, match=r"up to 3\.5 ns in steps of 0\.5 ns; calibrate the delay"
    ):
        pulse.compile(two_lines, schedule="asap", control_system=machine).lower(Q[0], Q[1])
    # A step longer than the range, or with no range, is refused.
    for most in (1.0, 0.0):
        with pytest.raises(pulse.InvalidValueError, match="must be at most max_fine_delay_ns"):
            pulse.Controller(max_fine_delay_ns=most, fine_delay_step_ns=2.0)


@pytest.mark.parametrize(
    "make, error, match",
    [
        (lambda: DriveLine(0, delay_ns=-1.0), pulse.InvalidValueError, "cannot be negative"),
        (lambda: DriveLine(0, delay_ns=-1 * pulse.ns), pulse.InvalidValueError, "-1.0 ns"),
        (lambda: DriveLine(0, delay_ns=float("nan")), pulse.InvalidValueError, "a number of ns"),
        (lambda: DriveLine(0, delay_ns=True), pulse.InvalidTypeError, "a number of ns"),
        (lambda: DriveLine(0, delay_ns="4 ns"), pulse.InvalidTypeError, "a number of ns"),
        (lambda: ReadoutLine(-1), pulse.InvalidValueError, "negative carrier index"),
        (lambda: DriveLine("d0"), pulse.InvalidTypeError, "a qudit or a list of qudits"),
        (
            lambda: pulse.Controller(drive_lines=[ReadoutLine(0)]),
            pulse.InvalidTypeError,
            "holds DriveLines or carrier indices",
        ),
        (
            lambda: pulse.Controller(drive_lines=[0, DriveLine(0, delay_ns=1.0)]),
            pulse.InvalidValueError,
            "lists a carrier twice",
        ),
    ],
)
def test_line_delays_are_checked(make, error, match):
    with pytest.raises(error, match=match):
        make()


def test_a_line_is_its_qudit_and_its_delay():
    line = DriveLine(5, delay_ns=4 * pulse.ns)
    assert (line.qudit, line.delay_ns) == (5, 4.0) and line == DriveLine(5, 4.0)
    assert line != DriveLine(5) and line != ReadoutLine(5, 4.0) and DriveLine(5) != 5
    assert repr(line) == "DriveLine(5, delay_ns=4.0)" and repr(ReadoutLine(5)) == "ReadoutLine(5)"
    with pytest.raises(AttributeError):
        line.delay_ns = 1.0  # type: ignore[misc]
    box = pulse.Controller(drive_lines=[line, 6], readout_lines=[ReadoutLine(5, delay_ns=12.0)])
    assert box.drive_lines == (line, DriveLine(6))
    assert box.as_dict()["drive_lines"] == [{"qudit": 5, "delay_ns": 4.0}, 6]
    assert not hasattr(pulse.ControlSystem(controllers=[box]), "line_delays_ns")


def test_delays_are_part_of_the_system():
    a = _delayed({("drive", 0): 1.0, ("readout", 1): 2.0})
    b = _delayed({("readout", 1): 2.0, ("drive", 0): 1.0})
    assert a == b and hash(a) == hash(b)
    assert a != _delayed() and a != _delayed({("drive", 0): 1.5})


def test_moved_lines_are_checked_like_any_others():
    machine = _delayed(feedback_latency_cycles=20)
    assert pulse.compile(feedback, schedule="rcp", control_system=machine).lower(Q[0], Q[1])
    later = _delayed({("drive", 1): 5.0}, feedback_latency_cycles=20)
    assert pulse.compile(feedback, schedule="rcp", control_system=later).lower(Q[0], Q[1])
    # The readout ends 10 cycles later: every schedule waits for it.
    late_readout = _delayed({("readout", 0): 5.0}, feedback_latency_cycles=20)
    for schedule in ("rcp", "asap", "alap"):
        lowered = pulse.compile(feedback, schedule=schedule, control_system=late_readout).lower(
            Q[0], Q[1]
        )
        readout, drive = lowered.schedule
        assert (readout.end, drive.start) == (110, 130)
    # A schedule made without the latency is too close to the branch on it.
    early = pulse.compile(
        feedback, schedule="asap", control_system=_delayed({("readout", 0): 5.0})
    ).lower(Q[0], Q[1])
    [message] = pulse.controller.check(early, late_readout.controllers[0])
    assert "ending at 110; the controller needs 20" in message


# ── Scheduling again ─────────────────────────────────────────────────────────


def _fresh(kernel):
    """The same kernel, without the specializations *kernel* traced."""
    return pulse.kernel(schedule=kernel.schedule, unroll_threshold=kernel.unroll_threshold)(
        kernel.__pulse_kernel_fn__
    )


def _outputs(lowered):
    return (
        lowered.mlir(),
        json.dumps(lowered.export_to_controller(), sort_keys=True),
        json.dumps(lowered.export_to_emulator(), sort_keys=True),
    )


MIXED = {"clock_ghz": 1.0, "max_fine_delay_ns": 1.0}
# Traced with the first, then scheduled again with each of the others.
DELAYS = (
    {("drive", 0): 1.0},
    {("drive", 0): 2.5, ("readout", 0): 1.5, ("drive", 1): 4.0},
    {},
    {("readout", 0): 3.0},
)


@pytest.mark.pairwise
@pytest.mark.parametrize("controller", ({}, MIXED), ids=("program_clock", "mixed"))
@pytest.mark.parametrize("schedule", ("asap", "alap", "rcp", "alap_rcp"))
@pytest.mark.parametrize(
    "kernel, args",
    [(two_lines, (Q[0], Q[1])), (feedback, (Q[0], Q[1])), (rabi, (Q[0], 0.3))],
    ids=("two_lines", "feedback", "rabi"),
)
def test_new_delays_alone_schedule_again_to_the_same_bytes(kernel, args, schedule, controller):
    kernel = _fresh(kernel)
    for k, delays in enumerate(DELAYS):
        machine = _delayed(delays, **controller)
        again = pulse.compile(kernel, schedule=schedule, control_system=machine).lower(*args)
        assert again.rescheduled_for_line_delays == (k > 0)
        full = pulse.compile(_fresh(kernel), schedule=schedule, control_system=machine).lower(*args)
        assert not full.rescheduled_for_line_delays
        assert _outputs(again) == _outputs(full)


def test_a_program_without_delays_is_traced_as_before():
    kernel = _fresh(two_lines)
    pulse.compile(kernel).lower(Q[0], Q[1])
    assert not kernel._traced
    machine = _delayed({("drive", 0): 1.0})
    pulse.compile(kernel, control_system=machine).lower(Q[0], Q[1])
    # The same delays again trace again, as without them.
    again = pulse.compile(kernel, control_system=machine).lower(Q[0], Q[1])
    assert not again.rescheduled_for_line_delays


def test_a_module_scheduled_again_for_new_delays_and_its_calls_say_so():
    kernel = _fresh(rabi)
    first = pulse.compile(kernel, control_system=_delayed({("drive", 0): 1.0})).lower(Q[0], 0.3)
    again = pulse.compile(kernel, control_system=_delayed({("drive", 0): 2.5})).lower(Q[0], 0.3)
    assert not first.rescheduled_for_line_delays
    assert not first.generic.rescheduled_for_line_delays
    assert again.rescheduled_for_line_delays and again.generic.rescheduled_for_line_delays
    assert again.generic.bind([0.5]).rescheduled_for_line_delays
    # A call bound again, with no values, reads its module's mark too.
    assert not first.bind([]).rescheduled_for_line_delays
    assert again.bind([]).rescheduled_for_line_delays
    module = pulse.compile(_fresh(two_lines)).lower(Q[0], Q[1])
    assert not module.bind([]).bind([]).rescheduled_for_line_delays
    # The amplitude moves no op: no call is scheduled again for its values.
    assert not any(p.rescheduled for p in (first, again, again.generic.bind([0.5])))
    # A copy is the program itself, and a pickle keeps how it was made.
    for program in (first, again, again.generic):
        assert copy.copy(program) is program and copy.deepcopy(program) is program
        restored = pickle.loads(pickle.dumps(program))
        assert restored.rescheduled_for_line_delays == program.rescheduled_for_line_delays
        assert restored.rescheduled == program.rescheduled
    with pytest.raises(AttributeError):
        again.rescheduled_for_line_delays = False  # type: ignore[misc]
    assert again.rescheduled_for_line_delays


@pulse.kernel
def waited(q, tau: float):
    d = get_drive_line(q)
    r = get_readout_line(q)
    drive(d, square(8, 0.1))
    wait(d, tau)
    sync(d, r)
    readout(r, square(40, 0.05))


def test_a_module_checked_per_call_is_rescheduled_for_new_delays():
    # With a float wait, each call's values are checked against the
    # controller when they are bound. Each call is scheduled again with its
    # value, and the module is scheduled again only when compiled again for
    # new delays: a call of that module is both.
    kernel = _fresh(waited)
    first = pulse.compile(kernel, control_system=_delayed({("drive", 0): 1.0})).lower(Q[0], 30.0)
    again = pulse.compile(kernel, control_system=_delayed({("drive", 0): 2.5})).lower(Q[0], 30.0)
    assert first.rescheduled and not first.rescheduled_for_line_delays
    assert not first.generic.rescheduled and not first.generic.rescheduled_for_line_delays
    assert again.rescheduled and again.rescheduled_for_line_delays
    assert not again.generic.rescheduled and again.generic.rescheduled_for_line_delays


CALIBRATION = {"amplitude": 0.1}


@pulse.kernel
def calibrated(q):
    d = get_drive_line(q)
    drive(d, square(8, CALIBRATION["amplitude"]))


@pulse.kernel
def on_any_qudit(q: pulse.Qudit):
    d = get_drive_line(q)
    drive(d, square(8, 0.1))


def test_a_kernel_is_traced_again_when_its_trace_cannot_be_reused(monkeypatch):
    first, then, last = (_delayed({("drive", 0): ns}) for ns in (1.0, 2.5, 0.5))
    # A kernel with qudit parameters is traced for every compile.
    kernel = _fresh(on_any_qudit)
    pulse.compile(kernel, control_system=first).lower(Q[0])
    assert not pulse.compile(kernel, control_system=then).lower(Q[0]).rescheduled_for_line_delays
    # A change to what the kernel read traces it again, and that trace is
    # scheduled again for the next delays.
    kernel = _fresh(calibrated)
    pulse.compile(kernel, control_system=first).lower(Q[0])
    monkeypatch.setitem(CALIBRATION, "amplitude", 0.2)
    assert not pulse.compile(kernel, control_system=then).lower(Q[0]).rescheduled_for_line_delays
    assert pulse.compile(kernel, control_system=last).lower(Q[0]).rescheduled_for_line_delays


@pytest.mark.slow
def test_new_delays_schedule_the_matrix_again_to_the_same_bytes():
    from tests.classical import _schedule_matrix as matrix

    first = _delayed({("drive", 1): 1.0}, links=matrix.MACHINE.links)
    then = _delayed({("drive", 0): 2.5, ("readout", 1): 1.5}, links=matrix.MACHINE.links)
    checked = 0
    for case in matrix.all_cases()[::5]:
        if matrix.expected_error(case) is not None:
            continue
        kernel = matrix.program(case)
        matrix.compile_case(case, kernel=kernel, control_system=first).lower(
            Q[0], Q[1], matrix.LOOP, matrix.FLOAT_TAU
        )
        again = matrix.compile_case(case, kernel=kernel, control_system=then).lower(
            Q[0], Q[1], matrix.LOOP, matrix.FLOAT_TAU
        )
        full = matrix.compile_case(case, kernel=_fresh(kernel), control_system=then).lower(
            Q[0], Q[1], matrix.LOOP, matrix.FLOAT_TAU
        )
        if not again.rescheduled_for_line_delays:
            continue
        assert _outputs(again) == _outputs(full), case
        checked += 1
    assert checked > 20


def test_a_call_with_new_values_keeps_the_delays():
    machine = _delayed({("drive", 0): 1.0})
    compiled = pulse.compile(rabi, schedule="asap", control_system=machine)
    assert [s for _, s in _starts(compiled.lower(Q[0], 0.2))][0] == 2
    assert [s for _, s in _starts(compiled.lower(Q[0], 0.4))][0] == 2


# ── A kernel of any qudits, placed on delayed lines ──────────────────────────


@pulse.kernel
def one_readout(b):
    rb = get_readout_line(b)
    readout(rb, square(400 * pulse.ns, 0.05))


@pulse.kernel
def rounds(q, r):
    d = get_drive_line(q)
    e = get_drive_line(r)
    ro = get_readout_line(r)
    for _ in range(3):
        drive(d, square(20, 0.1))
        drive(e, square(30, 0.1))
        sync(d, e)
    sync(d, e, ro)
    readout(ro, square(100, 0.05))


@pulse.kernel
def waited_on_two(q, r, tau: float):
    d = get_drive_line(q)
    ro = get_readout_line(r)
    drive(d, square(8, 0.1))
    wait(d, tau)
    sync(d, ro)
    readout(ro, square(40, 0.05))


@pulse.kernel
def two_pulses(q, r, amplitude: float):
    d = get_drive_line(q)
    e = get_drive_line(r)
    drive(d, gaussian(32, amplitude, 8.0))
    sync(d, e)
    drive(e, gaussian(32, amplitude, 8.0))


@pulse.kernel
def rounded_drive(q, r):
    d = get_drive_line(q)
    e = get_drive_line(r)
    drive(d, square(pulse.round_duration(d, 13), 0.1))
    sync(d, e)
    drive(e, square(pulse.round_duration(e, 13) + pulse.round_duration(d, 5), 0.1))


def _ramp(t):
    return 0.01 * t


@pulse.kernel
def sampled_drive(q, r):
    d = get_drive_line(q)
    e = get_drive_line(r)
    drive(d, custom(16, _ramp))
    sync(d, e)
    drive(e, custom(8, _ramp))


def _for_any_qudits(kernel):
    """*kernel* with each qudit parameter annotated ``pulse.Qudit``: the same
    function, compiled once for any qudits and placed by each call."""
    fn = kernel.__pulse_kernel_fn__
    made = types.FunctionType(
        fn.__code__, fn.__globals__, fn.__name__, fn.__defaults__, fn.__closure__
    )
    made.__annotations__ = {
        name: fn.__annotations__.get(name, pulse.Qudit) for name in inspect.signature(fn).parameters
    }
    return pulse.kernel(schedule=kernel.schedule, unroll_threshold=kernel.unroll_threshold)(made)


def _two_delayed(delays, latencies=(0, 0), **controller):
    """Two controllers on one clock, playing the lines of qudits 0, 1 and 2,
    3, each with its feedback latency of *latencies*."""
    return pulse.ControlSystem(
        controllers=[
            pulse.Controller(
                drive_lines=[DriveLine(q, delay_ns=delays.get(("drive", q), 0.0)) for q in qudits],
                readout_lines=[
                    ReadoutLine(q, delay_ns=delays.get(("readout", q), 0.0)) for q in qudits
                ],
                feedback_latency_cycles=latency,
                **controller,
            )
            for qudits, latency in zip(((0, 1), (2, 3)), latencies, strict=True)
        ]
    )


# What names the placement in an export and not the program: the symbols a
# kernel of any qudits gives its slots, and the native frequencies it leaves
# to them.
_OF_THE_PLACEMENT = ("symbols", "program_id", "native_frequency_hz", "native_frequencies_hz")


def _program(exported):
    if isinstance(exported, dict):
        return {k: _program(v) for k, v in exported.items() if k not in _OF_THE_PLACEMENT}
    if isinstance(exported, list):
        return [_program(v) for v in exported]
    return exported


def _read(name, read):
    try:
        return read()
    except (pulse.CompilationError, pulse.UnsupportedError, ValueError) as error:
        return f"{name}: {type(error).__name__}: {error}"


def _placed_outputs(compiled, args):
    """What a call gives of its schedule: its events, segments, duration and
    exports (each controller's part too), or the error each raises."""
    try:
        lowered = compiled.lower(*args)
    except (pulse.CompilationError, ValueError) as error:
        return {"lower": f"{type(error).__name__}: {error}"}
    found = {
        "schedule": _read("schedule", lambda: list(lowered.schedule)),
        "segments": _read("segments", lowered.segments),
        "duration": _read("duration", lambda: float(lowered.duration)),
        "report": _read("report", lowered.classical_report),
        "exposure": _read("exposure", lambda: tuple(lowered.exposure)),
    }
    for version in (1, 2):
        for controller in (None, 0, 1):
            found[f"export /{version}, controller {controller}"] = _read(
                "export",
                lambda v=version, c=controller: _program(
                    lowered.export_to_controller(version=v, controller=c)
                ),
            )
    return found


def _two_clocks():
    """Qudits 0 and 1 on a 1 GHz controller, 2 and 3 on one at 0.5 GHz, under
    a 2 GHz program clock: their lines move in timesteps of 2 and 4 cycles."""
    return pulse.ControlSystem(
        controllers=[
            pulse.Controller(
                drive_lines=list(qudits),
                readout_lines=list(qudits),
                clock_ghz=ghz,
                alignment_tolerance_cycles=1,
            )
            for qudits, ghz in (((0, 1), 1.0), ((2, 3), 0.5))
        ]
    )


PLACED_ON = {
    "no control system": None,
    "no delays": _delayed(),
    "delays": _delayed({("readout", 1): 30.0, ("drive", 1): 6.0, ("drive", 2): 3.5}),
    "fine delays": _delayed({("readout", 1): 30.3, ("drive", 2): 4.2}, max_fine_delay_ns=1.0),
    "two controllers": _two_delayed({}, alignment_tolerance_cycles=1),
    "two controllers, delays": _two_delayed({("drive", 1): 6.0, ("readout", 3): 2.5}),
    "two latencies": _two_delayed({}, alignment_tolerance_cycles=4, latencies=(100, 300)),
    "two clocks": _two_clocks(),
}
PLACEMENTS = ((0, 1), (1, 0), (2, 3), (3, 1), (1, 2))


# The cases beside the cover each catch a fault it misses.
@pytest.mark.each_value(
    keep=[
        "waited_on_two-values5-two_clocks",
        "rounds-values3-two_controllers,_delays",
        "rounded_drive-values6-two_clocks",
        "sampled_drive-values7-no_control_system",
        "one_readout-values0-two_clocks",
        "sampled_drive-values7-two_controllers,_delays",
        "rounded_drive-values6-no_control_system",
    ]
)
@pytest.mark.parametrize("system", PLACED_ON, ids=lambda name: name.replace(" ", "_"))
@pytest.mark.parametrize(
    "kernel, values",
    [
        (one_readout, ()),
        (two_lines, ()),
        (feedback, ()),
        (rounds, ()),
        (two_pulses, (0.3,)),
        # On two clocks, whole timesteps of the first controller's lines only.
        (waited_on_two, (30.0,)),
        (rounded_drive, ()),
        (sampled_drive, ()),
    ],
    ids=lambda case: getattr(case, "name", None),
)
def test_a_kernel_of_any_qudits_is_scheduled_as_one_written_for_its_qudits(kernel, values, system):
    given, for_any = _fresh(kernel), _for_any_qudits(kernel)
    count = len(inspect.signature(kernel.__pulse_kernel_fn__).parameters) - len(values)
    options = {} if PLACED_ON[system] is None else {"control_system": PLACED_ON[system]}
    compared = 0
    for schedule in ("asap", "alap", "rcp", "alap_rcp"):
        written = pulse.compile(given, schedule=schedule, **options)
        placed = pulse.compile(for_any, schedule=schedule, **options)
        for qudits in PLACEMENTS:
            args = (*(Q[q] for q in qudits[:count]), *values)
            expected = _placed_outputs(written, args)
            assert _placed_outputs(placed, args) == expected, (schedule, qudits)
            # On one controller every placement compiles, and gives events.
            assert system.startswith("two ") or expected["schedule"]
            compared += "schedule" in expected
    assert compared >= 8


def test_a_kernel_of_any_qudits_is_delayed_as_the_line_it_is_placed_on():
    # 30 ns on qudit 1's readout line are 60 cycles of the 2 GHz clock.
    machine = _delayed({("readout", 1): 30.0})
    compiled = pulse.compile(_for_any_qudits(one_readout), control_system=machine)
    on_1, on_0 = compiled.lower(Q[1]), compiled.lower(Q[0])
    assert on_1.carriers == (1,) and on_1.arguments == ()
    assert [(e.kind, e.qudit, e.start) for e in on_1.schedule] == [("readout", 1, 60)]
    assert float(on_1.duration) == 430.0
    (event,) = on_1.export_to_controller()["events"]
    assert (event["start_cycles"], event["end_cycles"]) == (60, 860)
    assert [(e.kind, e.qudit, e.start) for e in on_0.schedule] == [("readout", 0, 0)]
    assert float(on_0.duration) == 400.0


def test_a_placed_call_with_values_is_simulated_on_its_delayed_lines():
    machine = _delayed({("drive", 1): 6.0, ("drive", 2): 3.5})
    written = pulse.compile(_fresh(two_pulses), schedule="asap", control_system=machine)
    placed = pulse.compile(_for_any_qudits(two_pulses), schedule="asap", control_system=machine)
    for qudits in ((0, 1), (1, 2)):
        args = (Q[qudits[0]], Q[qudits[1]], 0.2)
        expected = pulse.simulate(written.lower(*args))
        simulated = pulse.simulate(placed.lower(*args))
        assert list(simulated.times_ns) == list(expected.times_ns)
        assert np.array_equal(simulated.density_matrix, expected.density_matrix)
    # The delay is in the simulated schedule: the first pulse starts 12 cycles in.
    assert [e.start for e in placed.lower(Q[1], Q[2], 0.2).schedule][0] == 12


def test_a_call_is_scheduled_again_only_for_lines_the_control_system_lists():
    # On one controller the control system lists the delayed lines: a call
    # that takes none of them shares the schedule made before its qudits
    # were known, which is the written kernel's there.
    def starts(lowered):
        return [(e.kind, e.start) for e in lowered.schedule]

    for_any = _for_any_qudits(feedback)
    one = pulse.compile(for_any, control_system=_delayed({("drive", 1): 6.0}))
    written = pulse.compile(_fresh(feedback), control_system=_delayed({("drive", 1): 6.0}))
    assert starts(one.lower(Q[2], Q[3])) == starts(written.lower(Q[2], Q[3]))
    assert starts(one.lower(Q[2], Q[3])) == starts(one.lower(Q[3], Q[0]))
    assert starts(one.lower(Q[2], Q[1])) != starts(one.lower(Q[2], Q[3]))
    # Qudit 1's drive line is the delayed one: its readout line is not.
    assert starts(one.lower(Q[1], Q[3])) == starts(one.lower(Q[2], Q[3]))
    # On several controllers every line is listed, with its controller: the
    # branch waits for the feedback latency of the controller that reads.
    machine = _two_delayed({}, alignment_tolerance_cycles=4, latencies=(100, 300))
    two = pulse.compile(for_any, control_system=machine)
    assert [e.start for e in two.lower(Q[0], Q[1]).schedule][1] == 100 + 100
    assert [e.start for e in two.lower(Q[2], Q[3]).schedule][1] == 100 + 300


@pulse.kernel
def borrowed_tone(q, r):
    d = get_drive_line(q)
    e = get_drive_line(r)
    drive(e, square(40, 0.1), tone=d.tone)
    shift_phase(d.tone, 0.5)
    drive(d, square(40, 0.1))


@pulse.kernel(unroll_threshold=0)
def borrowed_tone_rounds(q, r):
    d = get_drive_line(q)
    e = get_drive_line(r)
    for _ in range(4):
        drive(e, square(40, 0.1), tone=d.tone)
        drive(d, square(40, 0.1))


@pulse.kernel(schedule="asap")
def borrowed_tone_block(q, r):
    d = get_drive_line(q)
    e = get_drive_line(r)
    drive(e, square(40, 0.1), tone=d.tone)


@pulse.kernel
def borrowed_tone_after_block(q, r):
    d = get_drive_line(q)
    borrowed_tone_block(q, r)
    drive(d, square(40, 0.1))


@pytest.mark.parametrize(
    ("kernel", "schedule"),
    [
        (kernel, schedule)
        for kernel in (borrowed_tone, borrowed_tone_rounds, borrowed_tone_after_block)
        for schedule in ("asap", "alap", "rcp", "alap_rcp")
        # rcp and alap_rcp refuse a kernel called with its own schedule=.
        if kernel is not borrowed_tone_after_block or schedule in ("asap", "alap")
    ],
)
def test_a_tone_driven_on_lines_of_other_delays_keeps_its_pulses_apart(kernel, schedule):
    # Qudit 1's drive line is 7 cycles late, so qudit 0's tone played there
    # ends 7 cycles later than placed. Every drive plays that tone.
    machine = _delayed({("drive", 1): 3.5})
    lowered = pulse.compile(kernel, schedule=schedule, control_system=machine).lower(Q[0], Q[1])
    drives = sorted((e.start_cycles, e.start_cycles + e.duration_cycles) for e in lowered.schedule)
    assert all(end <= start for (_, end), (start, _) in zip(drives, drives[1:], strict=False))
    if kernel is borrowed_tone and schedule == "asap":
        assert _starts(lowered) == [(1, 7), (0, 47)]
