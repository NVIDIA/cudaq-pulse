# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``rebind`` of a value that sets a length: the program is scheduled again,
and is the program a fresh ``lower`` or ``load`` with that number gives.

Each case sweeps lengths under every schedule policy and compares the
rebound program with the fresh one: the same text, schedule, export, op
count and values. The programs: a compiled kernel whose float value sets a
wait, in a loop kept as a loop or not; loaded functions whose values set a
waveform's length, a wait's, a loop's trips and the length of a function a
call runs; a gate definition of the calibration database whose length is a
value; and a program placed by the limits of a control system.
"""

from __future__ import annotations

import pickle
import re

import cudaq_pulse as pulse
import pytest
from cudaq_pulse.ops import (
    drag,
    drive,
    gaussian,
    get_coupling_line,
    get_drive_line,
    get_readout_line,
    readout,
    square,
    sync,
    wait,
)

from tests.test_load_values import LENGTHS, _calls_echo, _looped

POLICIES = ("asap", "alap", "rcp", "alap_rcp")
T = "!pulse.drive_line, !pulse.tone"
TIMED = "pulse.schedule_state = #pulse.schedule_state<timed>"


@pytest.fixture(scope="module")
def system():
    return pulse.quantum_system("transmon_surface17")


def assert_same(rebound, fresh, exported: bool = True):
    """*rebound* is the program *fresh* is (a program that holds a coupling
    line has no export: its lines are compared)."""
    assert rebound.mlir() == fresh.mlir()
    assert list(rebound.schedule) == list(fresh.schedule)
    if exported:
        assert rebound.export_to_controller() == fresh.export_to_controller()
    else:
        assert list(rebound.lines) == list(fresh.lines)
    assert rebound.metrics.op_count == fresh.metrics.op_count
    assert rebound.arguments == fresh.arguments
    assert rebound.generic.parameters == fresh.generic.parameters
    assert rebound.options.schedule == fresh.options.schedule
    assert rebound.duration == fresh.duration


def starts(program) -> list[tuple[str, int, int]]:
    return [(e.kind, e.start_cycles, e.duration_cycles) for e in program.schedule]


@pulse.kernel
def _echo(q, tau: float, amplitude: float):
    d = get_drive_line(q)
    drive(d, drag(40, amplitude, 10, 0.0))
    wait(d, tau * pulse.ns)
    drive(d, drag(40, amplitude, 10, 0.0))


def _rounds(kept: bool):
    """Three rounds of a drive on qudit 0, a wait of *tau* and a readout of
    qudit 1 synced after it: kept as a loop (``range``) or written out."""
    trips = range(3) if kept else tuple(range(3))

    @pulse.kernel
    def rounds(a, b, tau: float, amplitude: float):
        for _ in trips:
            d = get_drive_line(a)
            drive(d, square(40, amplitude))
            wait(d, tau * pulse.ns)
            r = get_readout_line(b)
            sync(d, r)
            readout(r, square(100, 0.1))

    return rounds


@pytest.mark.parametrize("policy", POLICIES)
def test_a_compiled_wait_length_rebinds_as_a_fresh_lower(system, policy):
    q = system.qudits[0]
    compiled = pulse.compile(_echo, quantum_system=system, schedule=policy)
    call = compiled.lower(q, 20.0, 0.25)
    for tau in (0.0, 4.0, 20.0, 37.5, 300.0):
        rebound = call.rebind({"tau": tau})
        assert_same(rebound, compiled.lower(q, tau, 0.25))
        assert_same(rebound.rebind({"amplitude": 0.3}), compiled.lower(q, tau, 0.3))
    assert call.rebind({"tau": 20.0}) is call
    with pytest.raises(pulse.InvalidValueError, match="a wait cannot be negative"):
        call.rebind({"tau": -10.0})


@pytest.mark.each_value
@pytest.mark.parametrize("kept", (True, False), ids=("kept_loop", "written_out"))
@pytest.mark.parametrize("policy", POLICIES)
def test_rounds_follow_a_new_wait_length(system, policy, kept):
    """A loop that states no period follows the new length: the rebound
    program is the fresh lower, kept as a loop when it was."""
    a, b = system.qudits[0], system.qudits[1]
    compiled = pulse.compile(_rounds(kept), quantum_system=system, schedule=policy)
    # Kept as a loop when it was: test/Python/rebind_lengths_rounds.py.
    call = compiled.lower(a, b, 20.0, 0.25)
    for tau in (4.0, 60.0, 400.0):
        fresh = compiled.lower(a, b, tau, 0.25)
        assert_same(call.rebind({"tau": tau}), fresh)
    assert call.rebind({"tau": 400.0}).duration > call.duration


def _as_loaded(call) -> tuple[str, list[int]]:
    """The generic module of a compiled call as another compiler writes it:
    a function of its qudits and its values, not scheduled."""
    text = call.generic.mlir()
    allocated = re.findall(r"(%\w+) = pulse\.qudit_alloc \{qudit = (\d+) : i64\}", text)
    text = re.sub(r"^ *%\w+ = pulse\.qudit_alloc .*\n", "", text, flags=re.M)
    text = re.sub(r" \{frequency_hz = [^}]*\}", "", text)
    text = re.sub(
        r" <\{duration_cycles = \d+ : i64, (period_cycles = [^,]*, )?"
        r"start_cycles = \d+ : i64\}>",
        "",
        text,
    )
    text = re.sub(rf" attributes \{{{TIMED}\}}", "", text)
    extra = ", ".join(f"{name}: !pulse.qudit" for name, _ in allocated)
    text, found = re.subn(r"func\.func @main\(([^)]*)\)", rf"func.func @main(\1, {extra})", text)
    assert found == 1 and "start_cycles" not in text
    return text, [int(index) for _, index in allocated]


@pytest.mark.each_value
@pytest.mark.parametrize("kept", (True, False), ids=("kept_loop", "written_out"))
@pytest.mark.parametrize("policy", POLICIES)
def test_a_loaded_wait_length_rebinds_as_a_fresh_load(system, policy, kept):
    a, b = system.qudits[0], system.qudits[1]
    call = pulse.compile(_rounds(kept), quantum_system=system, schedule=policy).lower(
        a, b, 20.0, 0.25
    )
    text, indices = _as_loaded(call)
    qudits = [system.qudits[i] for i in indices]

    def loaded(tau: float, amplitude: float = 0.25) -> pulse.ScheduledKernel:
        return pulse.load(
            text,
            entry="main",
            qudits=qudits,
            schedule=policy,
            values={"tau": tau, "amplitude": amplitude},
        )

    program = loaded(20.0)
    assert program.generic.parameters == ("amplitude",)
    for tau in (4.0, 60.0, 400.0):
        rebound = program.rebind({"tau": tau})
        assert_same(rebound, loaded(tau))
        # The loaded program is the compiled one, with its new length too.
        assert starts(rebound) == starts(call.rebind({"tau": tau}))
        assert_same(rebound.rebind({"amplitude": 0.5}), loaded(tau, 0.5))
    assert_same(program.rebind({"tau": 60.0, "amplitude": 0.5}), loaded(60.0, 0.5))
    assert_same(program.rebind({"tau": 60.0}).rebind({"tau": 20.0}), program)


@pytest.mark.parametrize("policy", POLICIES)
def test_waveform_wait_and_trips_rebind_as_a_fresh_load(system, policy):
    """An i64 that sets a waveform's length, an f64 that sets a wait's, and
    an i64 that sets a loop's trips."""
    q = system.qudits[:1]

    def loaded(text: str, values: dict) -> pulse.ScheduledKernel:
        return pulse.load(text, entry="shot", qudits=q, schedule=policy, values=values)

    program = loaded(LENGTHS, {"width": 16, "amplitude": 0.1, "gap_ns": 8.0})
    for width in (1, 16, 40, 333):
        for gap in (0.0, 8.0, 22.0):
            assert_same(
                program.rebind({"width": width, "gap_ns": gap}),
                loaded(LENGTHS, {"width": width, "amplitude": 0.1, "gap_ns": gap}),
            )
    assert starts(program.rebind({"width": 40})) == [
        ("drive", 0, 40),
        ("wait", 40, 8),
        ("drive", 48, 40),
    ]
    looped = loaded(_looped(False), {"reps": 2, "amp": 0.1})
    for reps in (1, 3, 7):
        assert_same(
            looped.rebind({"reps": reps}), loaded(_looped(False), {"reps": reps, "amp": 0.1})
        )


@pytest.mark.parametrize("policy", POLICIES)
def test_a_called_function_is_timed_again_for_the_length_a_call_gives_it(system, policy):
    """A call that gives a function another length than the one it is timed
    at runs it with the operations after that length moved by the
    difference, for a fresh load and for a rebind alike."""
    q = system.qudits[:1]

    def loaded(gap: float) -> pulse.ScheduledKernel:
        return pulse.load(
            _calls_echo(False),
            entry="shot",
            qudits=q,
            schedule=policy,
            values={"gap": gap, "amp": 0.1},
        )

    program = loaded(8.0)
    for gap, rows in (
        (4.0, [("drive", 0, 16), ("wait", 16, 4), ("drive", 20, 16)]),
        (8.0, [("drive", 0, 16), ("wait", 16, 8), ("drive", 24, 16)]),
        (24.0, [("drive", 0, 16), ("wait", 16, 24), ("drive", 40, 16)]),
    ):
        assert starts(loaded(gap)) == rows
        assert_same(program.rebind({"gap": gap}), loaded(gap))


STEP = f"""module {{
  func.func @step(%n: i64, %amp: f64, %a: !pulse.qudit, %b: !pulse.qudit) attributes {{{TIMED}}} {{
    %zero = arith.constant 0.0 : f64
    %c16 = arith.constant 16 : i64
    %d, %t = pulse.get_drive_line %a : (!pulse.qudit) -> ({T})
    %e, %u = pulse.get_drive_line %b : (!pulse.qudit) -> ({T})
    %w = pulse.square %n, %amp, %zero : i64, f64, f64 -> !pulse.waveform
    %x = pulse.square %c16, %amp, %zero : i64, f64, f64 -> !pulse.waveform
    %d1, %t1 = pulse.drive %d, %w, %t <{{duration_cycles = 40 : i64, start_cycles = 0 : i64}}>
        : !pulse.drive_line, !pulse.waveform, !pulse.tone -> {T}
    %d2, %t2 = pulse.drive %d1, %x, %t1 <{{duration_cycles = 16 : i64, start_cycles = 40 : i64}}>
        : !pulse.drive_line, !pulse.waveform, !pulse.tone -> {T}
    %e1, %u1 = pulse.drive %e, %x, %u <{{duration_cycles = 16 : i64, start_cycles = 0 : i64}}>
        : !pulse.drive_line, !pulse.waveform, !pulse.tone -> {T}
    %s:2 = pulse.sync %d2, %e1 : !pulse.drive_line, !pulse.drive_line
        -> !pulse.drive_line, !pulse.drive_line
    %e2, %u2 = pulse.drive %s#1, %x, %u1 <{{duration_cycles = 16 : i64, start_cycles = 56 : i64}}>
        : !pulse.drive_line, !pulse.waveform, !pulse.tone -> {T}
    return
  }}
}}"""

SHOT = f"""module attributes {{pulse.param_names = ["q0.step_length", "q0.step_amplitude"]}} {{
  func.func @shot(%n: i64, %amp: f64, %a: !pulse.qudit, %b: !pulse.qudit) {{
    %d, %t = pulse.get_drive_line %a : (!pulse.qudit) -> ({T})
    %e, %u = pulse.get_drive_line %b : (!pulse.qudit) -> ({T})
    %d1, %t1, %e1, %u1 = pulse.call @step(%n, %amp, %d, %t, %e, %u)
        : (i64, f64, {T}, {T}) -> ({T}, {T})
    %d2, %t2, %e2, %u2 = pulse.call @step(%n, %amp, %d1, %t1, %e1, %u1)
        : (i64, f64, {T}, {T}) -> ({T}, {T})
    return
  }}
}}"""


@pytest.fixture(scope="module")
def calibrated(system):
    data = system.as_dict()
    data["format"] = "cudaq-pulse.system/2"
    data["calibrations"] = {"format": "cudaq-pulse.calibrations/1", "definitions": {"step": STEP}}
    return pulse.QuantumSystem.from_dict(data)


@pytest.mark.parametrize("policy", POLICIES)
def test_a_definition_whose_length_is_a_value_is_timed_for_each_number(calibrated, policy):
    """A gate definition stays timed at the number it is written with (40):
    for another number, what follows its pulse on its line, and the line
    synced with it after it, moves by the difference."""
    qudits = calibrated.qudits[:2]

    def loaded(n: int, amplitude: float = 0.2) -> pulse.ScheduledKernel:
        return pulse.load(
            SHOT,
            entry="shot",
            qudits=qudits,
            schedule=policy,
            values={"q0.step_length": n, "q0.step_amplitude": amplitude},
        )

    def written(n: int, at: int) -> list[tuple[str, int, int]]:
        return [
            ("drive", at, n),
            ("drive", at + n, 16),
            ("drive", at, 16),
            ("drive", at + n + 16, 16),
        ]

    for n in (8, 40, 64):
        program = loaded(n)
        one = n + 32
        assert sorted(starts(program)) == sorted(written(n, 0) + written(n, one)), n
    program = loaded(40)
    for n in (8, 64, 40, 1000):
        assert_same(program.rebind({"q0.step_length": n}), loaded(n))
    assert_same(program.rebind({"q0.step_length": 64, "q0.step_amplitude": 0.3}), loaded(64, 0.3))
    # An i64 takes an int, as load takes it.
    with pytest.raises(pulse.CompilationError, match="is an i64, and values= gives it a float"):
        program.rebind({"q0.step_length": 64.0})


def _two_calls(text_gate: str) -> str:
    return f"""module attributes {{pulse.param_names = ["width"]}} {{
{text_gate}
  func.func @main(%n: i64, %a: !pulse.qudit, %c: !pulse.qudit) {{
    %d, %t = pulse.get_drive_line %a : (!pulse.qudit) -> ({T})
    %e, %u = pulse.get_drive_line %c : (!pulse.qudit) -> ({T})
    %d1, %t1 = pulse.call @gate(%n, %d, %t) : (i64, {T}) -> ({T})
    %e1, %u1 = pulse.call @gate(%n, %e, %u) : (i64, {T}) -> ({T})
    return
  }}
}}"""


GATE = f"""  func.func private @gate(%n: i64, %d: !pulse.drive_line, %t: !pulse.tone) -> ({T})
      attributes {{pulse.length_cycles = 16 : i64, {TIMED}}} {{
    %amp = arith.constant 0.5 : f64
    %zero = arith.constant 0.0 : f64
    %w = pulse.square %n, %amp, %zero : i64, f64, f64 -> !pulse.waveform
    %d1, %t1 = pulse.drive %d, %w, %t <{{duration_cycles = 16 : i64, start_cycles = 0 : i64}}> :
          !pulse.drive_line, !pulse.waveform, !pulse.tone -> {T}
    return %d1, %t1 : {T}
  }}"""


@pytest.mark.parametrize("policy", POLICIES)
def test_a_program_placed_by_the_limits_rebinds_as_a_fresh_load(system, policy):
    """One drive at once: asap and alap fall back to the policies that keep
    to the limit, for every new length as for a fresh load."""
    machine = pulse.ControlSystem(
        controllers=[pulse.Controller(clock_ghz=2.0)], max_concurrent_drives=1
    )
    text = _two_calls(GATE)
    qudits = [system.qudits[0], system.qudits[2]]

    def loaded(n: int) -> pulse.ScheduledKernel:
        return pulse.load(
            text,
            entry="main",
            qudits=qudits,
            control_system=machine,
            schedule=policy,
            values={"width": n},
        )

    program = loaded(16)
    assert program.options.schedule == ("alap_rcp" if "alap" in policy else "rcp")
    for n in (4, 16, 48):
        rebound = program.rebind({"width": n})
        assert_same(rebound, loaded(n))
        assert sorted(e.start_cycles for e in rebound.schedule) == [0, n]
        assert rebound.controller_usage == loaded(n).controller_usage


def test_a_pickled_program_rebinds_a_length(system):
    def loaded(width: int) -> pulse.ScheduledKernel:
        return pulse.load(
            LENGTHS,
            entry="shot",
            qudits=system.qudits[:1],
            schedule="alap",
            values={"width": width, "amplitude": 0.1, "gap_ns": 8.0},
        )

    again = pickle.loads(pickle.dumps(loaded(16)))
    assert_same(again.rebind({"width": 40}), loaded(40))
    assert_same(pickle.loads(pickle.dumps(again.rebind({"width": 40}))), loaded(40))


def test_a_program_loaded_as_written_keeps_the_lengths_its_calls_state(system):
    """Without ``schedule=`` the writer placed every operation: a new length
    loads the program again, where each call keeps the start it states and
    runs its function timed for the new number. A call that states its
    length too is refused when the number gives it another, naming both;
    the number it has is taken."""
    program = pulse.load(
        _calls_echo(True), entry="shot", qudits=system.qudits[:1], values={"gap": 8.0, "amp": 0.1}
    )
    with pytest.raises(
        pulse.CompilationError,
        match="shot calls echo, which lasts 56 cycles with the numbers the call passes, "
        "and the call states duration_cycles = 40",
    ):
        program.rebind({"gap": 24.0})
    assert program.rebind({"gap": 8.0, "amp": 0.2}).arguments == (0.2,)


@pulse.kernel
def _flux_step(a, b):
    """A flux pulse of 60 cycles on the coupling line of qudit 0 between two
    pulses on its drive line."""
    d = get_drive_line(a)
    c = get_coupling_line(a)
    drive(d, gaussian(40, 0.1, 10.0))
    sync(d, c)
    drive(c, square(60, 0.31))
    sync(d, c)
    drive(d, gaussian(40, 0.1, 10.0))


def _flux_length_module(system) -> tuple[str, list]:
    """The flux step as another compiler writes it, not scheduled, its flux
    pulse's length the i64 value ``q0.flux_length``."""
    from tests.test_load_schedule import module_of, unscheduled

    call = pulse.compile(_flux_step, quantum_system=system).lower(*system.qudits)
    text, indices = module_of(call, None)
    text = unscheduled(text)
    [name] = re.findall(r"(%\w+) = arith\.constant 60 : i64\n", text)
    text = re.sub(rf"^ *{name} = arith\.constant 60 : i64\n", "", text, flags=re.M)
    text = re.sub(rf"{name}\b", "%flux", text)
    text = text.replace("func.func @main(", "func.func @main(%flux: i64, ", 1)
    text = text.replace(" attributes {", ' attributes {pulse.param_names = ["q0.flux_length"], ', 1)
    assert "%flux: i64" in text and "q0.flux_length" in text
    return text, [system.qudits[i] for i in indices]


@pytest.mark.parametrize("policy", POLICIES)
def test_a_flux_length_on_a_coupling_line_rebinds_as_a_fresh_load(policy):
    from cudaq_pulse import Controller
    from cudaq_pulse.controller import CouplingLine

    from tests.test_coupling_lines_control_system import _system

    box = Controller(drive_lines=[0, 1], readout_lines=[0, 1]).with_coupling_lines(
        [CouplingLine(0, amplitude_per_volt=0.52, max_volts=1.0)]
    )
    system = _system(box)
    text, qudits = _flux_length_module(system)

    def loaded(length: int) -> pulse.ScheduledKernel:
        return pulse.load(
            text,
            entry="main",
            qudits=qudits,
            schedule=policy,
            values={"q0.flux_length": length},
        )

    program = loaded(60)
    assert program.generic.parameters == ()
    for length in (20, 60, 64, 136):
        rebound = program.rebind({"q0.flux_length": length})
        assert_same(rebound, loaded(length), exported=False)
        flux = [e for e in rebound.schedule if e.duration_cycles == length]
        assert flux, length
        # The pulse on the drive line after the flux pulse moves with it.
        assert max(e.start_cycles for e in rebound.schedule) == 40 + length


@pytest.mark.parametrize("policy", POLICIES)
def test_a_definition_loads_at_its_written_number_under_limits(calibrated, policy):
    """One drive at once: the copies the passes schedule again under the
    limits read the definition's length at its written number (40) too."""
    machine = pulse.ControlSystem(
        controllers=[pulse.Controller(clock_ghz=2.0)], max_concurrent_drives=1
    )

    def loaded(n: int) -> pulse.ScheduledKernel:
        return pulse.load(
            SHOT,
            entry="shot",
            qudits=calibrated.qudits[:2],
            control_system=machine,
            schedule=policy,
            values={"q0.step_length": n, "q0.step_amplitude": 0.2},
        )

    program = loaded(40)
    assert program.options.schedule == ("alap_rcp" if "alap" in policy else "rcp")
    assert sorted(e.duration_cycles for e in program.schedule) == [16] * 6 + [40, 40]
    for n in (8, 64, 40):
        assert_same(program.rebind({"q0.step_length": n}), loaded(n))
    assert_same(loaded(64).rebind({"q0.step_length": 40}), program)


def test_a_function_named_as_a_copy_is_not_run_in_its_place(system, monkeypatch):
    """A module function that has the name a call's copy would take, and is
    another function, is refused by name rather than run for that call."""
    from cudaq_pulse._native import _cudaq_pulse_native as native

    qudits = [system.qudits[0], system.qudits[2]]
    text = _two_calls(GATE)
    built: list[str] = []
    real = native.PulseModuleBuilder

    class Spy:
        def __init__(self):
            self._real = real()

        def __getattr__(self, name):
            return getattr(self._real, name)

        def load_function(self, *args, **kwargs):
            module = self._real.load_function(*args, **kwargs)
            built.append(module.print())
            return module

    monkeypatch.setattr(native, "PulseModuleBuilder", Spy)
    pulse.load(text, entry="main", qudits=qudits, schedule="asap", values={"width": 64})
    monkeypatch.undo()
    [copy] = sorted(set(re.findall(r"@(gate\.[0-9a-f]{8})", built[-1])))
    # Another function under the copy's name: its pulse lasts 8 cycles.
    other = GATE.replace("@gate(", f"@{copy}(").replace(
        "%w = pulse.square %n,", "%c8 = arith.constant 8 : i64\n    %w = pulse.square %c8,"
    )
    other = other.replace(
        "duration_cycles = 16 : i64, start_cycles = 0",
        "duration_cycles = 8 : i64, start_cycles = 0",
    )
    other = other.replace("pulse.length_cycles = 16", "pulse.length_cycles = 8")
    both = _two_calls(GATE + "\n" + other).replace(
        "    return\n  }\n}",
        f"    %c40 = arith.constant 40 : i64\n"
        f"    %d2, %t2 = pulse.call @{copy}(%c40, %d1, %t1) : (i64, {T}) -> ({T})\n"
        "    return\n  }\n}",
    )
    pulse.load(both, entry="main", qudits=qudits, schedule="asap", values={"width": 16})
    with pytest.raises(pulse.CompilationError, match=f"the module holds another @{copy}"):
        pulse.load(both, entry="main", qudits=qudits, schedule="asap", values={"width": 64})


def test_a_program_loaded_from_a_buffer_pickles_and_rebinds(system):
    """The program keeps the module as bytes: a memoryview pickles, and a
    buffer the caller reuses after the load changes nothing."""
    buffer = bytearray(LENGTHS.encode())

    def loaded(module, width: int = 16) -> pulse.ScheduledKernel:
        return pulse.load(
            module,
            entry="shot",
            qudits=system.qudits[:1],
            schedule="asap",
            values={"width": width, "amplitude": 0.1, "gap_ns": 8.0},
        )

    from_view = pickle.loads(pickle.dumps(loaded(memoryview(buffer))))
    program = loaded(buffer)
    buffer[:] = b"garbage"
    again = pickle.loads(pickle.dumps(program))
    for rebound in (from_view, again, program):
        assert_same(rebound.rebind({"width": 40}), loaded(LENGTHS, 40))


def _counting_builders(monkeypatch) -> dict[str, int]:
    """Count the module reads of every builder made from now on: a read of
    its classical functions (``load_callables``) and a parse of the text
    (``read_module``), which a rebind keeps."""
    from cudaq_pulse._native import _cudaq_pulse_native as native

    counts = {"read": 0, "parsed": 0}
    real = native.PulseModuleBuilder

    class Counting:
        def __init__(self):
            self._real = real()

        def __getattr__(self, name):
            return getattr(self._real, name)

        def load_callables(self, *args):
            counts["read"] += 1
            return self._real.load_callables(*args)

        def read_module(self, *args):
            counts["parsed"] += 1
            return self._real.read_module(*args)

    monkeypatch.setattr(native, "PulseModuleBuilder", Counting)
    return counts


def test_chained_rebinds_read_the_module_once(system, monkeypatch):
    """``program = program.rebind(...)``: the first rebind reads the module
    and keeps a parse of it, and every later one, of the program or of the
    programs rebinds gave, loads a copy of that parse."""

    def loaded(width: int) -> pulse.ScheduledKernel:
        return pulse.load(
            LENGTHS,
            entry="shot",
            qudits=system.qudits[:1],
            schedule="asap",
            values={"width": width, "amplitude": 0.1, "gap_ns": 8.0},
        )

    # A rebind reads the module again once the pool retires the context of
    # its read (after 256 builders, which the tests run before this one in
    # the same process may bring it to): keep that context for the rebinds.
    monkeypatch.setenv("CUDAQ_PULSE_CONTEXT_MAX_MODULES", str(1 << 30))
    program = loaded(16)
    counts = _counting_builders(monkeypatch)
    for width in (24, 32, 40, 48):
        program = program.rebind({"width": width})
    assert counts == {"read": 1, "parsed": 1}
    monkeypatch.undo()
    assert_same(program, loaded(48))


def test_a_load_inside_a_rebind_reads_its_own_module(system, monkeypatch):
    """A load that runs while a rebind loads (here from the check every
    load makes after scheduling) loads its own module, not the rebind's."""
    import cudaq_pulse._load as load_module

    def other() -> pulse.ScheduledKernel:
        return pulse.load(
            _looped(False),
            entry="shot",
            qudits=system.qudits[:1],
            schedule="asap",
            values={"reps": 2, "amp": 0.1},
        )

    expected = list(other().schedule)
    program = pulse.load(
        LENGTHS,
        entry="shot",
        qudits=system.qudits[:1],
        schedule="asap",
        values={"width": 16, "amplitude": 0.1, "gap_ns": 8.0},
    )
    real = load_module._checked
    inner: list[list] = []

    def checked(lowered):
        if not inner:
            # Marked first: the inner load passes this check too.
            inner.append([])
            inner[0] = list(other().schedule)
        return real(lowered)

    monkeypatch.setattr(load_module, "_checked", checked)
    for width in (24, 32, 40):
        inner.clear()
        program = program.rebind({"width": width})
        assert inner == [expected], width
