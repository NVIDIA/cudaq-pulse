# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``pulse.load`` holds a program to each controller's ``max_instructions``
as ``pulse.compile`` holds a compiled one.

A controller holds the events its export lists: each drive, readout, wait,
change of a tone, sync, submission and answer it takes part in, a rolled
loop's body once on a controller that runs loops, every execution on one
that does not. Each case counts a program's instructions, then compiles
it, loads it as written and loads it with ``schedule=`` under every policy
on a controller that holds exactly that many (it loads) and one fewer (it
is refused): the three agree, in the program or in the refusal's words. On
one controller and several, with a measured branch, in a kept loop, on
delayed lines, with classical calls, with calls placed by the schedule or
written in the module, with calls of the calibration database, and with a
coupling line.
"""

from __future__ import annotations

import dataclasses
import re

import cudaq_pulse as pulse
import pytest
from cudaq_pulse import Capability, CompilationError, Controller, ControlSystem
from cudaq_pulse.controller import ControllerLimitError
from cudaq_pulse.ops import (
    drive,
    get_coupling_line,
    get_drive_line,
    set_phase,
    shift_frequency,
    shift_phase,
    square,
    sync,
    wait,
)

from tests._handles import Q
from tests.test_calibration_definitions import IN_PLACE, SHOT, VALUES, block, with_block
from tests.test_load import _chain
from tests.test_load_program_length import (
    CASES,
    as_written,
    gates,
    gates_unrolled,
    in_turn,
)
from tests.test_load_schedule import POLICIES, module_of, unscheduled, with_calls, with_drives

# Every capability but running loops: such a controller holds every round.
_NO_LOOPS = [c for c in Capability if c is not Capability.LOOP]


def holding(machine: ControlSystem, most: int, only: int | None = None) -> ControlSystem:
    """*machine* with each controller holding *most* instructions; with
    *only*, that controller alone."""
    controllers = [
        dataclasses.replace(c, max_instructions=most) if only in (None, k) else c
        for k, c in enumerate(machine.controllers)
    ]
    return dataclasses.replace(machine, controllers=controllers)


def outcome(make):
    """The program's schedule, or the refusal: its type, code and words."""
    try:
        program = make()
    except CompilationError as error:
        return (type(error).__name__, error.code, str(error))
    return ("loaded", list(program.schedule))


def counted(make, controller: int | None = None) -> int:
    """The instructions *make(1)* is refused for: of *controller*, else
    the only count the refusal names."""
    with pytest.raises(ControllerLimitError) as info:
        make(1)
    where = "" if controller is None else rf"controllers\[{controller}\]: "
    found = re.findall(where + r"(\d+) instructions", str(info.value))
    assert len(found) == 1, str(info.value)
    return int(found[0])


def held(program) -> int:
    """The events of *program*'s export, a rolled loop's body once."""
    return sum(1 for e in program.export_to_controller()["events"] if not any(e["iteration"]))


def agree(compiled, timed, scheduled, most, refused: bool) -> None:
    """The three outcomes at *most* are one: a program, or a refusal."""
    outcomes = [compiled(most), timed(most), scheduled(most)]
    assert outcomes[1] == outcomes[2] == outcomes[0]
    assert (outcomes[0][0] == "ControllerLimitError") == refused
    if refused:
        assert outcomes[0][1] == "controller_limit"
        assert f"{most + 1} instructions" in outcomes[0][2]


@pytest.mark.each_value
@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize("case", CASES)
def test_a_loaded_program_holds_the_instructions_of_the_compiled_one(case, policy):
    kernel, count, machine, options, written = CASES[case]
    qudits = Q[:count]
    name = kernel.__name__
    lowered = pulse.compile(kernel, control_system=written(), schedule=policy, **options)
    text, order = as_written(lowered.lower(*qudits), name)

    def compiled(most):
        return outcome(
            lambda: pulse.compile(
                kernel, control_system=holding(machine(), most), schedule=policy, **options
            ).lower(*qudits)
        )

    def timed(most):
        return outcome(
            lambda: pulse.load(
                text, entry=name, qudits=order, control_system=holding(machine(), most)
            )
        )

    def scheduled(most):
        return outcome(
            lambda: pulse.load(
                unscheduled(text),
                entry=name,
                qudits=order,
                control_system=holding(machine(), most),
                schedule=policy,
            )
        )

    most = counted(
        lambda n: pulse.compile(
            kernel, control_system=holding(machine(), n), schedule=policy, **options
        ).lower(*qudits)
    )
    free = pulse.compile(kernel, control_system=machine(), schedule=policy, **options)
    assert most == held(free.lower(*qudits))
    agree(compiled, timed, scheduled, most, False)
    agree(compiled, timed, scheduled, most - 1, True)


@pytest.mark.parametrize("policy", POLICIES)
def test_a_controller_that_does_not_run_loops_holds_every_round(policy):
    def machine(most=None):
        controller = Controller(supports=_NO_LOOPS, max_instructions=most)
        return ControlSystem(controllers=[controller])

    lowered = pulse.compile(in_turn, control_system=machine(), schedule=policy, unroll_threshold=0)
    program = lowered.lower(*Q[:2])
    text, order = as_written(program, "in_turn")
    every = len(program.export_to_controller()["events"])
    assert every > held(program)
    for most, refused in ((every, False), (every - 1, True)):
        results = [
            outcome(
                lambda most=most: pulse.compile(
                    in_turn, control_system=machine(most), schedule=policy, unroll_threshold=0
                ).lower(*Q[:2])
            ),
            outcome(
                lambda most=most: pulse.load(
                    text, entry="in_turn", qudits=order, control_system=machine(most)
                )
            ),
            outcome(
                lambda most=most: pulse.load(
                    unscheduled(text),
                    entry="in_turn",
                    qudits=order,
                    control_system=machine(most),
                    schedule=policy,
                )
            ),
        ]
        assert results[1] == results[2] == results[0]
        assert (results[0][0] == "ControllerLimitError") == refused
        if refused:
            assert (
                f"{every} instructions; the controller holds at most {every - 1}" in (results[0][2])
            )


def _three(first, second, third):
    @pulse.kernel
    def three(a, b, c):
        for _ in range(first):
            wait(get_drive_line(a), 8)
        for _ in range(second):
            wait(get_drive_line(b), 8)
        for _ in range(third):
            wait(get_drive_line(c), 8)

    return three


@pytest.mark.each_value
@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize("only", (0, 1, 2))
def test_each_controller_holds_the_events_of_its_own_export(only, policy):
    """Three controllers, a line each, playing 2, 3 and 4 waits: each counts
    the events of its own export, and the one held to one fewer is named."""
    unlimited = ControlSystem(
        controllers=[Controller(drive_lines=[k], readout_lines=[k]) for k in range(3)]
    )
    kernel = _three(2, 3, 4)
    program = pulse.compile(kernel, control_system=unlimited, schedule=policy).lower(*Q[:3])
    text, order = as_written(program, "three")
    own = [len(program.export_to_controller(controller=k)["events"]) for k in range(3)]
    assert own == [2, 3, 4]

    def machine(less):
        controllers = [
            dataclasses.replace(c, max_instructions=own[k] - (k == only and less))
            for k, c in enumerate(unlimited.controllers)
        ]
        return ControlSystem(controllers=controllers)

    for less in (False, True):
        results = [
            outcome(
                lambda less=less: pulse.compile(
                    kernel, control_system=machine(less), schedule=policy
                ).lower(*Q[:3])
            ),
            outcome(
                lambda less=less: pulse.load(
                    text, entry="three", qudits=order, control_system=machine(less)
                )
            ),
            outcome(
                lambda less=less: pulse.load(
                    unscheduled(text),
                    entry="three",
                    qudits=order,
                    control_system=machine(less),
                    schedule=policy,
                )
            ),
        ]
        assert results[1] == results[2] == results[0]
        assert (results[0][0] == "ControllerLimitError") == less
        if less:
            assert (
                f"controllers[{only}]: {own[only]} instructions, a rolled loop's body counted "
                f"once; the controller holds at most {own[only] - 1}"
            ) in results[0][2]


@pytest.mark.pairwise
@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize(
    ("machine", "written"),
    (CASES["one_controller"][2::2], CASES["line_delays"][2::2]),
    ids=("undelayed", "delayed"),
)
@pytest.mark.parametrize("unrolled", (True, False), ids=("unrolled", "kept_loop"))
def test_calls_the_schedule_places_hold_the_instructions_of_their_drives(
    unrolled, machine, written, policy
):
    """The drives of a kernel as calls of a function that holds the drive:
    each call counts the events of its function written out, as the drives
    in place do."""
    kernel = gates_unrolled if unrolled else gates
    lowered = pulse.compile(kernel, control_system=written(), schedule=policy)
    text, indices = module_of(lowered.lower(*Q[:2]), None)
    order = [Q[i] for i in indices]
    bare = unscheduled(text)
    forms = (with_calls(bare), with_drives(bare))

    def load(form, most):
        return outcome(
            lambda: pulse.load(
                form,
                entry="main",
                qudits=order,
                control_system=holding(machine(), most),
                schedule=policy,
            )
        )

    most = counted(
        lambda n: pulse.load(
            forms[1],
            entry="main",
            qudits=order,
            control_system=holding(machine(), n),
            schedule=policy,
        )
    )
    for limit, refused in ((most, False), (most - 1, True)):
        called, in_place = load(forms[0], limit), load(forms[1], limit)
        assert called == in_place
        assert (called[0] == "ControllerLimitError") == refused


def test_calls_written_in_the_module_hold_the_events_they_write():
    # Three levels of two calls: eight drives of the leaf, written out.
    plain = pulse.quantum_system("transmon_surface17")
    text = _chain(3, 2)

    def load(most):
        return pulse.load(
            text,
            entry="shot",
            qudits=plain.qudits[:1],
            control_system=ControlSystem(controllers=[Controller(max_instructions=most)]),
        )

    assert len(load(8).export_to_controller()["events"]) == 8
    with pytest.raises(ControllerLimitError) as info:
        load(7)
    assert "8 instructions, a rolled loop's body counted once; the controller holds at most 7" in (
        str(info.value)
    )


@pytest.mark.parametrize("policy", POLICIES)
def test_a_shot_of_definitions_holds_the_instructions_of_the_shot_in_place(policy):
    """The calibration database's gates in a kept loop and a measured if:
    each call counts its definition's events, written out."""
    plain = pulse.quantum_system("transmon_surface17")
    system = pulse.QuantumSystem.from_dict(with_block(plain, block()))

    def load(text, most):
        return outcome(
            lambda: pulse.load(
                text,
                entry="shot",
                qudits=system.qudits[:2],
                values=VALUES,
                control_system=ControlSystem(controllers=[Controller(max_instructions=most)]),
                schedule=policy,
            )
        )

    most = counted(
        lambda n: pulse.load(
            IN_PLACE,
            entry="shot",
            qudits=system.qudits[:2],
            values=VALUES,
            control_system=ControlSystem(controllers=[Controller(max_instructions=n)]),
            schedule=policy,
        )
    )
    for limit, refused in ((most, False), (most - 1, True)):
        called, in_place = load(SHOT, limit), load(IN_PLACE, limit)
        assert called == in_place
        assert (called[0] == "ControllerLimitError") == refused


@pytest.mark.each_value
@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize("shape", ["plain", "loop"])
def test_classical_calls_count_their_submissions_and_answers(shape, policy):
    from tests.test_program_length import _answered, _answering

    kernel = _answered(shape)
    options = {"unroll_threshold": 0} if shape == "loop" else {}
    lowered = pulse.compile(kernel, control_system=_answering(), schedule=policy, **options)
    program = lowered.lower(Q[0], Q[1])
    kinds = {e["kind"] for e in program.export_to_controller()["events"]}
    assert {"submit", "answer"} <= kinds
    text, indices = module_of(program, "controller")
    text = text.replace("func.func @main(", "func.func @answered(", 1)
    order = [Q[i] for i in indices]
    most = held(program)

    def machine(n):
        return holding(_answering(), n)

    for limit, refused in ((most, False), (most - 1, True)):
        results = [
            outcome(
                lambda limit=limit: pulse.compile(
                    kernel, control_system=machine(limit), schedule=policy, **options
                ).lower(Q[0], Q[1])
            ),
            outcome(
                lambda limit=limit: pulse.load(
                    text, entry="answered", qudits=order, control_system=machine(limit)
                )
            ),
            outcome(
                lambda limit=limit: pulse.load(
                    unscheduled(text),
                    entry="answered",
                    qudits=order,
                    control_system=machine(limit),
                    schedule=policy,
                )
            ),
        ]
        assert results[1] == results[2] == results[0]
        assert (results[0][0] == "ControllerLimitError") == refused


@pytest.mark.pairwise
@pytest.mark.parametrize("policy", ("asap", "alap_rcp"))
@pytest.mark.parametrize("machine", ("undelayed", "both_delayed", "two_controllers"))
@pytest.mark.parametrize("kernel", ("in_place", "measured_if", "kept_loop"))
def test_a_function_with_a_coupling_line_holds_the_instructions_compile_counts(
    kernel, machine, policy
):
    """A pulse on a coupling line is an instruction of its controller as a
    drive is: compile and load count it alike."""
    from tests.test_load_coupling_lines import KERNELS, compiled_on, machines
    from tests.test_load_coupling_lines import as_written as coupled_as_written

    function = KERNELS[kernel]
    control, undelayed = machines(machine)
    written, order = coupled_as_written(compiled_on(function, undelayed, policy))
    written = written.replace("func.func @main(", f"func.func @{kernel}(", 1)
    several = len(control.controllers) > 1
    # The controller that drives the coupling line.
    owner = 1 if several else None
    most = counted(lambda n: compiled_on(function, holding(control, n, owner), policy), owner)

    def seen(make):
        try:
            program = make()
        except CompilationError as error:
            return (type(error).__name__, error.code, str(error))
        return ("loaded", list(program.schedule), program.fine_delays)

    for limit, refused in ((most, False), (most - 1, True)):
        limited = holding(control, limit, owner)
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
        assert (compiled[0] == "ControllerLimitError") == refused


@pulse.kernel
def _tones_coupled(a, b):
    c = get_coupling_line(a, b)
    da = get_drive_line(a)
    drive(da, square(16, 0.5))
    drive(c, square(16, 0.4))
    sync(c, da)
    shift_phase(da.tone, 0.3)
    wait(da, 8)
    shift_frequency(da.tone, 1e5)
    wait(da, 8)
    set_phase(da.tone, 0.1)


@pulse.kernel
def _tones_plain(a, b):
    # _tones_coupled with a drive line where it has the coupling line.
    da = get_drive_line(a)
    db = get_drive_line(b)
    drive(da, square(16, 0.5))
    drive(db, square(16, 0.4))
    sync(db, da)
    shift_phase(da.tone, 0.3)
    wait(da, 8)
    shift_frequency(da.tone, 1e5)
    wait(da, 8)
    set_phase(da.tone, 0.1)


@pulse.kernel
def _kept_coupled(a, b):
    c = get_coupling_line(a, b)
    da = get_drive_line(a)
    for _ in range(1000):
        drive(da, square(16, 0.5))
        sync(c, da)
        shift_phase(da.tone, 0.3)
        drive(c, square(16, 0.4))
        sync(c, da)
        shift_frequency(da.tone, 1e3)
        wait(da, 8)


_NO_LOOP = [c for c in Capability if c is not Capability.LOOP]


def test_a_coupled_program_counts_its_tone_changes_as_its_plain_twin_does():
    """Three tone changes the export lists apart from the drives: eight
    instructions with the coupling line and with a drive line for it."""
    from tests.test_load_coupling_lines import compiled_on, control_system

    coupled = counted(lambda n: compiled_on(_tones_coupled, holding(control_system(), n), "alap"))
    plain_system = ControlSystem(controllers=[Controller(drive_lines=[0, 1], readout_lines=[0, 1])])
    plain = counted(
        lambda n: pulse.compile(_tones_plain, control_system=holding(plain_system, n)).lower(
            Q[0], Q[1]
        )
    )
    assert coupled == plain == 8


# The cases beside the cover each catch a fault it misses.
@pytest.mark.each_value(keep=["kept_loop-two_controllers", "measured_if-undelayed"])
@pytest.mark.parametrize("machine", ("undelayed", "two_controllers"))
@pytest.mark.parametrize("kernel", ("in_place", "measured_if", "kept_loop", "tones", "kept_1000"))
def test_a_coupled_program_counts_the_events_of_its_full_walk(kernel, machine):
    """On a controller that does not run loops, the count is that of every
    execution the walk that knows coupling lines lists, tone changes
    included."""
    from cudaq_pulse import _coupling_limits, controller

    from tests.test_load_coupling_lines import KERNELS, compiled_on, machines

    function = {**KERNELS, "tones": _tones_coupled, "kept_1000": _kept_coupled}[kernel]
    control, _ = machines(machine)
    owner = 1 if len(control.controllers) > 1 else None
    no_loop = dataclasses.replace(
        control,
        controllers=[dataclasses.replace(c, supports=_NO_LOOP) for c in control.controllers],
    )
    lowered = compiled_on(function, no_loop, "alap")
    # Every execution, as the check's view of the program walks it.
    view = _coupling_limits._plain_view(lowered, _coupling_limits._owners(lowered))
    lines, events, _ = view._concrete().controller_program(
        controller._PARAMETERS, controller._AMPLITUDES, False, False, None, exportable=False
    )
    parts = no_loop._parts(events, no_loop._owners(lines)[0])[0]
    full = sum(1 for part in parts if (owner or 0) in part)
    assert any(event["kind"] == "frame_update" for event in events) == (
        kernel in ("kept_loop", "tones", "kept_1000")
    )
    assert counted(lambda n: compiled_on(function, holding(no_loop, n, owner), "alap"), owner) == (
        full
    )
