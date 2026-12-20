# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``pulse.load`` holds a program to each controller's
``max_program_duration`` as ``pulse.compile`` holds a compiled one.

Each case compiles a kernel on a control system whose controller runs a
program exactly as long as the kernel's, and on one that runs a cycle less;
writes its module as another compiler would; and loads that as written and
with ``schedule=`` under every policy. A loaded program inside the limit is
the compiled one, and one past it is refused with compile's words: on one
controller and several, with the feedback latency a measured branch waits,
in a kept loop, on delayed lines, with calls placed by the schedule or
written in the module, and with calls of the calibration database.
"""

from __future__ import annotations

import cudaq_pulse as pulse
import pytest
from cudaq_pulse import CompilationError, Controller, ControlSystem
from cudaq_pulse.controller import DriveLine
from cudaq_pulse.ops import (
    drive,
    get_drive_line,
    get_readout_line,
    readout,
    square,
    sync,
    wait,
)

from tests._handles import Q
from tests.test_calibration_definitions import IN_PLACE, SHOT, VALUES, block, with_block
from tests.test_load import _chain
from tests.test_load_schedule import POLICIES, module_of, unscheduled, with_calls, with_drives

# Q's quantum system runs a 2 GHz clock: a cycle is half a ns.
CYCLE_NS = 0.5


@pulse.kernel
def in_two_parts(a, b, c):
    lines = [get_drive_line(q) for q in (a, b, c)]
    for line in lines:
        drive(line, square(600, 0.1))
    sync(*lines)
    drive(lines[0], square(404, 0.1))


@pulse.kernel
def drive_in_if(q):
    d = get_drive_line(q)
    r = get_readout_line(q)
    bit = readout(r, square(400, 0.05))
    if bit:
        drive(d, square(40, 0.3))


@pulse.kernel
def in_turn(a, b):
    d = get_drive_line(a)
    e = get_drive_line(b)
    for _ in range(50):
        drive(d, square(100, 0.1))
        sync(d, e)
        drive(e, square(100, 0.1))
        sync(d, e)


@pulse.kernel
def side_by_side(a, b):
    drive(get_drive_line(a), square(400, 0.1))
    drive(get_drive_line(b), square(400, 0.1))


@pulse.kernel
def gates(a, b):
    d = get_drive_line(a)
    e = get_drive_line(b)
    for _ in range(4):
        drive(d, square(16, 0.5))
        sync(d, e)
        drive(e, square(16, 0.5))
        sync(d, e)


@pulse.kernel
def gates_unrolled(a, b):
    d = get_drive_line(a)
    e = get_drive_line(b)
    for _ in (0, 1, 2, 3):
        drive(d, square(16, 0.5))
        sync(d, e)
        drive(e, square(16, 0.5))
        sync(d, e)


def _one(ns=None):
    return ControlSystem(controllers=[Controller(max_program_duration=ns)])


def _latency(ns=None):
    controller = Controller(feedback_latency_cycles=400, max_program_duration=ns)
    return ControlSystem(controllers=[controller])


def _delayed(ns=None, delay_ns=100.0):
    lines = [DriveLine(0, delay_ns=delay_ns), DriveLine(1)]
    return ControlSystem(controllers=[Controller(drive_lines=lines, max_program_duration=ns)])


def _undelayed():
    return _delayed(delay_ns=0.0)


# (kernel, its qudits, the control system with a longest program of ns,
# compile's options, the control system the module is written on: its
# schedule as written is before the lines' delays)
CASES = {
    "one_controller": (in_two_parts, 3, _one, {}, _one),
    "feedback_latency": (drive_in_if, 1, _latency, {}, _latency),
    "kept_loop": (in_turn, 2, _one, {"unroll_threshold": 0}, _one),
    "line_delays": (side_by_side, 2, _delayed, {}, _undelayed),
}


@pytest.fixture(scope="module")
def plain():
    return pulse.quantum_system("transmon_surface17")


@pytest.fixture(scope="module")
def calibrated(plain):
    return pulse.QuantumSystem.from_dict(with_block(plain, block()))


def outcome(make, controllers=1):
    """What is compared of a compile or a load: the schedule and each
    controller's export, or the error."""
    try:
        program = make()
    except CompilationError as error:
        return ("refused", error.code, str(error))
    if controllers == 1:
        exports = [program.export_to_controller()["events"]]
    else:
        exports = [program.export_to_controller(controller=k)["events"] for k in range(controllers)]
    return ("loaded", list(program.schedule), exports)


def as_written(lowered, name):
    """The module of *lowered* as another compiler writes it, its function
    named *name* as the kernel is, and the qudits it takes."""
    text, indices = module_of(lowered, None)
    assert text.count("func.func @main(") == 1
    return text.replace("func.func @main(", f"func.func @{name}(", 1), [Q[i] for i in indices]


def length_cycles(program) -> int:
    return round(program.duration / pulse.ns / CYCLE_NS)


@pytest.mark.each_value
@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize("case", CASES)
def test_a_loaded_program_is_held_to_the_longest_program_as_a_compiled_one(case, policy):
    kernel, count, machine, options, written = CASES[case]
    qudits = Q[:count]
    name = kernel.__name__
    free = pulse.compile(kernel, control_system=machine(), schedule=policy, **options)
    cycles = length_cycles(free.lower(*qudits))
    lowered = pulse.compile(kernel, control_system=written(), schedule=policy, **options)
    text, order = as_written(lowered.lower(*qudits), name)
    refusals = 0
    for limit in (cycles, cycles - 1):
        system = machine(limit * CYCLE_NS)
        compiled = outcome(
            lambda system=system: pulse.compile(
                kernel, control_system=system, schedule=policy, **options
            ).lower(*qudits)
        )
        timed = outcome(
            lambda system=system: pulse.load(text, entry=name, qudits=order, control_system=system)
        )
        scheduled = outcome(
            lambda system=system: pulse.load(
                unscheduled(text), entry=name, qudits=order, control_system=system, schedule=policy
            )
        )
        assert timed == scheduled == compiled
        if compiled[0] == "refused":
            refusals += 1
            assert compiled[1] == "limit_exceeded"
            assert compiled[2].startswith(f"kernel '{name}' lasts {cycles} cycles, more than ")
    # Exactly the length loads; a cycle less is refused.
    assert refusals == 1


def _three_lines(first, second, third):
    @pulse.kernel
    def three(a, b, c):
        wait(get_drive_line(a), first)
        wait(get_drive_line(b), second)
        wait(get_drive_line(c), third)

    return three


@pytest.mark.each_value
@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize(
    "waits", [(200, 300, 400), (201, 301, 401), (200, 301, 401), (200, 300, 401), (100, 301, 100)]
)
def test_each_controllers_longest_program_bounds_its_own_lines_on_load(waits, policy):
    # Three controllers, a line each, longest programs of 100, 150 and 200
    # ns (200, 300 and 400 cycles).
    controllers = [
        Controller(drive_lines=[k], readout_lines=[k], max_program_duration=limit)
        for k, limit in enumerate((100, 150, 200))
    ]
    machine = ControlSystem(controllers=controllers)
    unlimited = ControlSystem(
        controllers=[Controller(drive_lines=[k], readout_lines=[k]) for k in range(3)]
    )
    kernel = _three_lines(*waits)
    lowered = pulse.compile(kernel, control_system=unlimited, schedule=policy).lower(*Q[:3])
    text, order = as_written(lowered, "three")
    compiled = outcome(
        lambda: pulse.compile(kernel, control_system=machine, schedule=policy).lower(*Q[:3]), 3
    )
    timed = outcome(
        lambda: pulse.load(text, entry="three", qudits=order, control_system=machine), 3
    )
    scheduled = outcome(
        lambda: pulse.load(
            unscheduled(text), entry="three", qudits=order, control_system=machine, schedule=policy
        ),
        3,
    )
    assert timed == scheduled == compiled
    if policy in ("asap", "rcp"):
        # Each wait starts at 0: each controller's program lasts its wait.
        fits = waits[0] <= 200 and waits[1] <= 300 and waits[2] <= 400
        assert (compiled[0] == "loaded") == fits


@pytest.mark.pairwise
@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize("machine", (_one, _delayed), ids=("undelayed", "delayed"))
@pytest.mark.parametrize("unrolled", (True, False), ids=("unrolled", "kept_loop"))
def test_calls_the_schedule_places_are_held_to_the_longest_program_as_their_drives(
    unrolled, machine, policy
):
    """The drives of a kernel as calls of a function that holds the drive,
    placed by the schedule: the program is the one with the drives in place,
    exactly its length loads, and a cycle less is refused with its words. On
    a delayed line a call runs the copy of its function the delays move,
    and its operations count where the copy plays them."""
    kernel = gates_unrolled if unrolled else gates
    lowered = pulse.compile(kernel, control_system=_one(), schedule=policy)
    text, indices = module_of(lowered.lower(*Q[:2]), None)
    order = [Q[i] for i in indices]
    bare = unscheduled(text)
    forms = tuple(
        form.replace("func.func @main(", "func.func @gates(", 1)
        for form in (with_calls(bare), with_drives(bare))
    )
    in_place = pulse.load(
        forms[1], entry="gates", qudits=order, control_system=machine(), schedule=policy
    )
    cycles = length_cycles(in_place)
    for limit in (cycles, cycles - 1):
        loaded = [
            outcome(
                lambda form=form, limit=limit: pulse.load(
                    form,
                    entry="gates",
                    qudits=order,
                    control_system=machine(limit * CYCLE_NS),
                    schedule=policy,
                )
            )
            for form in forms
        ]
        assert loaded[0] == loaded[1]
        assert (loaded[0][0] == "refused") == (limit < cycles)
        if limit < cycles:
            assert loaded[0][1] == "limit_exceeded"
            assert loaded[0][2] == (
                f"kernel 'gates' lasts {cycles} cycles, more than controllers[0]'s "
                f"max_program_duration of {limit * CYCLE_NS:g} ns ({limit} cycles); let its "
                "operations overlap, shorten them or raise max_program_duration"
            )


def test_calls_written_in_the_module_are_held_to_the_longest_program(plain):
    # Calls placed as written, three levels of two, 64 cycles of drives on one
    # line: written out when the function loads.
    text = _chain(3, 2)
    ns = 64 / plain.clock_ghz
    loaded = pulse.load(text, entry="shot", qudits=plain.qudits[:1], control_system=_one(ns))
    assert max(e.start_cycles + e.duration_cycles for e in loaded.schedule) == 64
    shorter = 63 / plain.clock_ghz
    with pytest.raises(CompilationError) as caught:
        pulse.load(text, entry="shot", qudits=plain.qudits[:1], control_system=_one(shorter))
    assert caught.value.code == "limit_exceeded"
    assert str(caught.value) == (
        f"kernel 'shot' lasts 64 cycles, more than controllers[0]'s max_program_duration of "
        f"{shorter:g} ns (63 cycles); let its operations overlap, shorten them or raise "
        "max_program_duration"
    )


@pytest.mark.parametrize("policy", POLICIES)
def test_a_shot_of_definitions_is_held_to_the_longest_program_as_the_shot_in_place(
    calibrated, policy
):
    """The calibration database's gates in a kept loop and a measured if:
    the shot of calls loads exactly where the shot with the gates in place
    does, and is refused a cycle shorter with its words."""

    def load(text, ns=None):
        return outcome(
            lambda: pulse.load(
                text,
                entry="shot",
                qudits=calibrated.qudits[:2],
                values=VALUES,
                control_system=_one(ns),
                schedule=policy,
            )
        )

    free = pulse.load(
        IN_PLACE,
        entry="shot",
        qudits=calibrated.qudits[:2],
        values=VALUES,
        control_system=_one(),
        schedule=policy,
    )
    cycles = round(free.duration / pulse.ns * calibrated.clock_ghz)
    for limit in (cycles, cycles - 1):
        ns = limit / calibrated.clock_ghz
        called, in_place = load(SHOT, ns), load(IN_PLACE, ns)
        assert called == in_place
        assert (called[0] == "refused") == (limit < cycles)
        if limit < cycles:
            assert called[1] == "limit_exceeded"
            assert called[2].startswith(f"kernel 'shot' lasts {cycles} cycles, more than ")


@pytest.mark.each_value
@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize("shape", ["plain", "loop"])
def test_a_wait_an_answer_sets_counts_at_its_highest_length_on_load(shape, policy):
    """A wait of 4 to 900 cycles that a classical call's answer sets, once
    or in a kept loop: the loaded program lasts up to what the compiled one
    does, and is refused a cycle shorter with compile's words."""
    from tests.test_program_length import _answered, _answering

    kernel = _answered(shape)
    options = {"unroll_threshold": 0} if shape == "loop" else {}
    free = pulse.compile(kernel, control_system=_answering(), schedule=policy, **options)
    lowered = free.lower(Q[0], Q[1])
    text, indices = module_of(lowered, "controller")
    text = text.replace("func.func @main(", "func.func @answered(", 1)
    order = [Q[i] for i in indices]
    scheduled = max(e.start_cycles + e.duration_cycles for e in lowered.schedule)
    longest = scheduled + (3 if shape == "loop" else 1) * 896
    for cycles in (longest, longest - 1):
        machine = _answering(cycles)
        compiled = outcome(
            lambda machine=machine: pulse.compile(
                kernel, control_system=machine, schedule=policy, **options
            ).lower(Q[0], Q[1])
        )
        timed = outcome(
            lambda machine=machine: pulse.load(
                text, entry="answered", qudits=order, control_system=machine
            )
        )
        rescheduled = outcome(
            lambda machine=machine: pulse.load(
                unscheduled(text),
                entry="answered",
                qudits=order,
                control_system=machine,
                schedule=policy,
            )
        )
        assert (
            timed[0]
            == rescheduled[0]
            == compiled[0]
            == ("loaded" if cycles == longest else "refused")
        )
        if cycles < longest:
            assert timed == rescheduled == compiled
            assert f"kernel 'answered' lasts up to {longest} cycles" in compiled[2]


@pulse.kernel
def one_line(a):
    drive(get_drive_line(a), square(1004, 0.1))


def test_one_line_past_the_longest_program_is_refused_in_compiles_words():
    """One line past the limit: compile, load as written and load with
    ``schedule=`` refuse it with the schedule's words and the length it
    lasts."""
    machine = _one(500)
    text, order = as_written(pulse.compile(one_line).lower(Q[0]), "one_line")
    refusals = [
        outcome(lambda: pulse.compile(one_line, control_system=machine).lower(Q[0])),
        outcome(lambda: pulse.load(text, entry="one_line", qudits=order, control_system=machine)),
        outcome(
            lambda: pulse.load(
                unscheduled(text),
                entry="one_line",
                qudits=order,
                control_system=machine,
                schedule="asap",
            )
        ),
    ]
    assert refusals == [refusals[0]] * 3
    assert refusals[0] == (
        "refused",
        "limit_exceeded",
        "kernel 'one_line' lasts 1004 cycles, more than controllers[0]'s max_program_duration "
        "of 500 ns (1000 cycles); let its operations overlap, shorten them or raise "
        "max_program_duration",
    )


def _with_limit(machine: ControlSystem, ns: float) -> ControlSystem:
    """*machine* with a longest program of *ns* on each of its controllers."""
    import dataclasses

    controllers = [
        dataclasses.replace(controller, max_program_duration=ns)
        for controller in machine.controllers
    ]
    return ControlSystem(controllers=controllers, reference_clock_ghz=machine.reference_clock_ghz)


@pytest.mark.pairwise
@pytest.mark.parametrize("policy", ("asap", "alap_rcp"))
@pytest.mark.parametrize("machine", ("undelayed", "both_delayed", "two_controllers"))
@pytest.mark.parametrize("kernel", ("in_place", "measured_if", "kept_loop"))
def test_a_function_with_a_coupling_line_is_held_to_the_longest_program(kernel, machine, policy):
    """A pump on a coupling line counts on its controller's program as a
    drive does: exactly the program's length loads as compiled, as written
    and scheduled on load, and a cycle less is refused with compile's words."""
    from tests.test_load_coupling_lines import KERNELS, compiled_on, machines, unscheduled
    from tests.test_load_coupling_lines import as_written as coupled_as_written
    from tests.test_load_coupling_lines import quantum_system as pumped

    function = KERNELS[kernel]
    control, undelayed = machines(machine)
    clock = pumped(control).clock_ghz
    cycles = round(compiled_on(function, control, policy).duration / pulse.ns * clock)
    written, order = coupled_as_written(compiled_on(function, undelayed, policy))
    written = written.replace("func.func @main(", f"func.func @{kernel}(", 1)
    for limit in (cycles, cycles - 1):
        limited = _with_limit(control, limit / clock)

        def seen(make):
            try:
                program = make()
            except CompilationError as error:
                return ("refused", error.code, str(error))
            return ("loaded", list(program.schedule), program.fine_delays)

        compiled = seen(lambda limited=limited: compiled_on(function, limited, policy))
        timed = seen(
            lambda limited=limited: pulse.load(
                written, entry=kernel, qudits=order, control_system=limited
            )
        )
        rescheduled = seen(
            lambda limited=limited: pulse.load(
                unscheduled(written),
                entry=kernel,
                qudits=order,
                control_system=limited,
                schedule=policy,
            )
        )
        assert timed == rescheduled == compiled
        assert (compiled[0] == "refused") == (limit < cycles)
        if limit < cycles:
            assert compiled[2].startswith(f"kernel '{kernel}' lasts {cycles} cycles, more than ")
