# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``pulse.load`` on a control system with line delays.

With ``schedule=`` the entry is scheduled where a compiled program is, and
the passes apply each line's delay after scheduling, as for a compiled
kernel: a call on a delayed line runs the passes' copy moved by the delays,
and the loader then writes the calls out. Without it the schedule as
written is in scheduled time (``timed``): load applies the control system's
delays to it and places its tone changes again as compile does, and a
function whose delays are applied already (``placed``) is refused.
"""

from __future__ import annotations

import re
import types

import cudaq_pulse as pulse
import numpy as np
import pytest
from cudaq_pulse.controller import DriveLine, ReadoutLine
from cudaq_pulse.ops import (
    drive,
    get_drive_line,
    get_readout_line,
    readout,
    shift_frequency,
    square,
    sync,
)

from tests.test_load_schedule import GATE, POLICIES, T, module_of, unscheduled, with_calls


@pulse.kernel
def measured_round(a, c):
    da = get_drive_line(a)
    ro = get_readout_line(a)
    dc = get_drive_line(c)
    drive(da, square(16, 0.5))
    shift_frequency(da.tone, 2.0e6)
    drive(da, square(16, 0.5))
    drive(dc, square(16, 0.5))
    sync(da, ro, dc)
    m = readout(ro, square(100, 0.05))
    sync(da, ro, dc)
    if m:
        drive(dc, square(16, 0.5))
    drive(da, square(16, 0.5))


@pulse.kernel
def unread_round(a, c):
    da = get_drive_line(a)
    ro = get_readout_line(a)
    dc = get_drive_line(c)
    drive(da, square(16, 0.5))
    shift_frequency(da.tone, 2.0e6)
    drive(da, square(16, 0.5))
    drive(dc, square(16, 0.5))
    sync(da, ro, dc)
    readout(ro, square(100, 0.05))
    sync(da, ro, dc)
    drive(dc, square(16, 0.5))
    drive(da, square(16, 0.5))


def delayed(drive_ns: float, readout_ns: float, **controller) -> pulse.ControlSystem:
    """One controller for qudits 0 and 1, qudit 0's drive and readout lines
    delayed by *drive_ns* and *readout_ns*."""
    return pulse.ControlSystem(
        controllers=[
            pulse.Controller(
                drive_lines=[DriveLine(0, delay_ns=drive_ns), DriveLine(1)],
                readout_lines=[ReadoutLine(0, delay_ns=readout_ns), ReadoutLine(1)],
                **controller,
            )
        ]
    )


# Whole program cycles of the 2 GHz clock (3 and 5), and on a 1 GHz
# controller (a grid of 2 cycles) a drive delay with a fine rest of 0.3 ns:
# the delays, and the controller's other fields.
MACHINES = {
    "cycles": ((1.5, 2.5), {}),
    "fine": ((2.3, 3.0), {"clock_ghz": 1.0, "max_fine_delay_ns": 1.0}),
}


def machines(name: str) -> tuple[pulse.ControlSystem, pulse.ControlSystem]:
    """The control system *name* and the same one without delays."""
    delays, fields = MACHINES[name]
    return delayed(*delays, **fields), delayed(0.0, 0.0, **fields)


def compiled_on(kernel, machine, policy):
    system = pulse.quantum_system("transmon_surface17")
    return pulse.compile(
        kernel, quantum_system=system, control_system=machine, schedule=policy
    ).lower(system.qudits[0], system.qudits[1])


def as_written(lowered) -> tuple[str, list]:
    """The module of *lowered*, a function of its qudits, scheduled as it is
    (``timed``), and the qudits in argument order."""
    text = lowered.mlir().replace("schedule_state<placed>", "schedule_state<timed>")
    text, indices = module_of(types.SimpleNamespace(mlir=lambda: text), None)
    system = pulse.quantum_system("transmon_surface17")
    return text, [system.qudits[i] for i in indices]


def seen(program) -> list:
    """The schedule, the export's events and lines, and the fine delays."""
    exported = program.export_to_controller()
    return [list(program.schedule), exported["events"], exported["lines"], program.fine_delays]


def timed_calls(text: str) -> str:
    """*text*, scheduled, with each 16-cycle drive that carries no phase of
    its own a placed call of a function that holds it."""
    text, found = re.subn(
        r"= pulse\.drive (%[\w#]+), %[\w#]+, (%[\w#]+) (<\{[^}]*\}>) : "
        r"!pulse\.drive_line, !pulse\.waveform, !pulse\.tone -> !pulse\.drive_line, !pulse\.tone",
        rf"= pulse.call @gate16(\1, \2) \3 : ({T}) -> ({T})",
        text,
    )
    assert found >= 3
    return text.replace("  func.func @main(", GATE + "  func.func @main(", 1)


def placed_gate(text: str) -> str:
    """*text* with the function its calls run marked placed."""
    return text.replace(
        "pulse.length_cycles = 16 : i64, pulse.schedule_state = #pulse.schedule_state<timed>",
        "pulse.length_cycles = 16 : i64, pulse.schedule_state = #pulse.schedule_state<placed>",
    )


@pytest.mark.parametrize("machine", MACHINES)
@pytest.mark.parametrize("calls", (False, True), ids=("in_place", "as_calls"))
@pytest.mark.parametrize("policy", POLICIES)
def test_a_function_scheduled_on_load_is_the_compiled_program(policy, calls, machine):
    """Scheduled on load, a function on delayed lines is the kernel compiled
    there: each line's operations start its delay later, the rest of a delay
    is the line's fine delay, and a branch waits for its readout on the
    delayed line. With the drives as calls, each call on qudit 0's drive
    line runs the copy moved by its delay; load writes it out."""
    control, _ = machines(machine)
    compiled = compiled_on(measured_round, control, policy)
    assert "schedule_state<placed>" in compiled.mlir()
    text, qudits = as_written(compiled)
    bare = unscheduled(text)
    if calls:
        bare = with_calls(bare)
    loaded = pulse.load(bare, entry="main", qudits=qudits, control_system=control, schedule=policy)
    assert "pulse.call" not in loaded.mlir()
    assert "schedule_state<placed>" in loaded.mlir()
    assert seen(loaded) == seen(compiled)
    assert loaded.controller_usage == compiled.controller_usage
    assert list(pulse.controller.check(loaded)) == []
    rho = pulse.simulate(loaded, levels=2).density_matrix
    assert np.abs(rho - pulse.simulate(compiled, levels=2).density_matrix).max() <= 1e-12


@pytest.mark.parametrize("machine", MACHINES)
@pytest.mark.parametrize("calls", (False, True), ids=("in_place", "as_calls"))
@pytest.mark.parametrize("policy", POLICIES)
def test_a_scheduled_function_is_given_its_lines_delays(policy, calls, machine):
    """A function scheduled as written (``timed``), here the kernel compiled
    on the same controller without delays, loads on the delayed one as the
    kernel compiled there: its drives, readouts and waits on each line, and
    the changes of each tone, start that line's delay later, and its calls
    are written out first. The function is then placed."""
    control, undelayed = machines(machine)
    text, qudits = as_written(compiled_on(unread_round, undelayed, policy))
    assert "schedule_state<timed>" in text
    if calls:
        text = timed_calls(text)
    loaded = pulse.load(text, entry="main", qudits=qudits, control_system=control)
    compiled = compiled_on(unread_round, control, policy)
    assert "schedule_state<placed>" in loaded.mlir()
    assert seen(loaded) == seen(compiled)
    assert list(pulse.controller.check(loaded)) == []
    rho = pulse.simulate(loaded, levels=2).density_matrix
    assert np.abs(rho - pulse.simulate(compiled, levels=2).density_matrix).max() <= 1e-12


def test_a_change_of_a_tone_moves_with_the_line_it_was_fetched_with():
    """The frequency change of qudit 0's drive tone, placed between its two
    drives, keeps its place between them once the line is delayed."""
    control = delayed(1.5, 0.0)
    text, qudits = as_written(compiled_on(unread_round, delayed(0.0, 0.0), "asap"))
    found = re.search(r"pulse\.shift_frequency [^\n]*start_cycles = (\d+)", text)
    assert found
    loaded = pulse.load(text, entry="main", qudits=qudits, control_system=control)
    moved = re.search(r"pulse\.shift_frequency [^\n]*start_cycles = (\d+)", loaded.mlir())
    assert moved and int(moved.group(1)) == int(found.group(1)) + 3


@pulse.kernel
def tone_driven_elsewhere(a, c):
    da = get_drive_line(a)
    dc = get_drive_line(c)
    drive(dc, square(36, 0.25), tone=da.tone)
    shift_frequency(da.tone, 2.0e6)
    drive(da, square(20, 0.25))


@pytest.mark.parametrize("policy", POLICIES)
def test_a_change_after_a_pulse_on_a_less_delayed_line_is_made_where_compile_makes_it(policy):
    """Qudit 0's tone is driven on qudit 1's line, which has no delay, then
    its frequency is changed (a phase change would fold into the drive
    after it) and it is driven on qudit 0's line, 7 cycles late. Scheduled as
    written and loaded on the delayed control system, the change is made
    where compile makes it, once the tone's last pulse ends on qudit 1's
    line: not where that pulse ends moved by qudit 0's delay. Compile starts
    the drive on qudit 0's line once that pulse has ended, as played; the
    loaded program keeps the later start its writer placed."""
    control = delayed(3.5, 0.0)
    text, qudits = as_written(compiled_on(tone_driven_elsewhere, delayed(0.0, 0.0), policy))
    loaded = pulse.load(text, entry="main", qudits=qudits, control_system=control)
    compiled = compiled_on(tone_driven_elsewhere, control, policy)

    def changes(program) -> list[int]:
        found = re.findall(r"pulse\.shift_frequency [^\n]*start_cycles = (\d+)", program.mlir())
        return [int(start) for start in found]

    def starts(program) -> list[tuple[int, int]]:
        return [(e.qudit, e.start_cycles) for e in program.schedule]

    assert changes(compiled)
    assert changes(loaded) == changes(compiled)
    assert starts(compiled) == [(1, 0), (0, 36)]
    assert starts(loaded) == [(1, 0), (0, 43)]


def test_a_schedule_that_reads_a_delayed_readout_too_early_is_refused():
    """A branch on a readout scheduled without the readout line's delay
    starts before the delayed readout ends: the schedule as written is
    verified once the delays apply, and refused."""
    control = delayed(1.5, 2.5)
    text, qudits = as_written(compiled_on(measured_round, delayed(0.0, 0.0), "asap"))
    with pytest.raises(pulse.CompilationError, match="before its measurement completes"):
        pulse.load(text, entry="main", qudits=qudits, control_system=control)


def test_a_placed_function_is_refused():
    """A function whose lines' delays are applied already (``placed``), as a
    compiled program on delayed lines is, is refused without schedule=, and
    a placed function a call runs is refused with or without it."""
    control = delayed(1.5, 0.0)
    compiled = compiled_on(unread_round, control, "asap")
    text, qudits = as_written(compiled)
    placed = text.replace("schedule_state<timed>", "schedule_state<placed>")
    with pytest.raises(
        pulse.CompilationError,
        match=re.escape(
            "load: main is placed (pulse.schedule_state<placed>: its lines' delays are applied); "
            "load takes a function scheduled before its lines' delays (timed) and applies the "
            "control system's own"
        ),
    ):
        pulse.load(placed, entry="main", qudits=qudits, control_system=control)
    with pytest.raises(pulse.CompilationError, match="main calls gate16, which is placed"):
        pulse.load(
            placed_gate(timed_calls(text)), entry="main", qudits=qudits, control_system=control
        )
    with pytest.raises(pulse.CompilationError, match="main calls gate16, which is placed"):
        pulse.load(
            placed_gate(with_calls(unscheduled(text))),
            entry="main",
            qudits=qudits,
            control_system=control,
            schedule="asap",
        )


@pytest.mark.parametrize("policy", (None, "asap"))
def test_a_delay_past_the_controllers_fine_delay_is_refused_as_compile_refuses_it(policy):
    control = delayed(2.3, 0.0, clock_ghz=1.0, max_fine_delay_ns=0.2)
    with pytest.raises(pulse.CompilationError) as compiling:
        compiled_on(unread_round, control, "asap")
    undelayed = delayed(0.0, 0.0, clock_ghz=1.0, max_fine_delay_ns=0.2)
    text, qudits = as_written(compiled_on(unread_round, undelayed, "asap"))
    if policy is not None:
        text = unscheduled(text)
    with pytest.raises(pulse.CompilationError) as loading:
        pulse.load(text, entry="main", qudits=qudits, control_system=control, schedule=policy)
    assert "max_fine_delay_ns" in str(compiling.value)
    assert str(loading.value) == str(compiling.value)
