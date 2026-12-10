# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``pulse.load(values=)``: a function whose values are its arguments, named
by the module, and ``rebind`` of the program it loads to.

A shot calls functions of lines that take numbers (an amplitude, a DRAG
coefficient, a phase, a detuning, a readout amplitude) and passes them its
own value arguments. Each case loads it with values and compares it with the
same shot whose values are written in as constants.
"""

from __future__ import annotations

import pickle
import re

import cudaq_pulse as pulse
import numpy as np
import pytest
from cudaq_pulse.ops import drag, drive, get_drive_line, shift_phase, wait

POLICIES = ("asap", "alap", "rcp", "alap_rcp")
T = "!pulse.drive_line, !pulse.tone"
R = "!pulse.readout_line, !pulse.tone"
TIMED = "pulse.schedule_state = #pulse.schedule_state<timed>"

# The shot's values: the names its module lists, in argument order, and the
# entry's arguments that carry them.
NAMES = ("q0.pi_amplitude", "q0.drag_beta", "q1.phase", "q1.detuning_hz", "q1.readout_amplitude")
ARGUMENTS = ("%pi0", "%beta0", "%phase1", "%detune1", "%ro1")
FIRST = {
    "q0.pi_amplitude": 0.25,
    "q0.drag_beta": 0.5,
    "q1.phase": 0.3,
    "q1.detuning_hz": 1.0e6,
    "q1.readout_amplitude": 0.05,
}
SECOND = {
    "q0.pi_amplitude": 0.31,
    "q0.drag_beta": -0.25,
    "q1.phase": 1.1,
    "q1.detuning_hz": -2.5e6,
    "q1.readout_amplitude": 0.08,
}

DEFINITIONS = f"""
  func.func private @x(%amp: f64, %beta: f64, %d: !pulse.drive_line, %t: !pulse.tone) -> ({T})
      attributes {{pulse.length_cycles = 40 : i64, {TIMED}}} {{
    %n = arith.constant 40 : i64
    %sigma = arith.constant 10.0 : f64
    %w = pulse.drag %n, %amp, %sigma, %beta : i64, f64, f64, f64 -> !pulse.waveform
    %d1, %t1 = pulse.drive %d, %w, %t <{{duration_cycles = 40 : i64, start_cycles = 0 : i64}}> :
          !pulse.drive_line, !pulse.waveform, !pulse.tone -> {T}
    return %d1, %t1 : {T}
  }}
  func.func private @turn(%phase: f64, %hz: f64, %d: !pulse.drive_line, %t: !pulse.tone) -> ({T})
      attributes {{pulse.length_cycles = 16 : i64, {TIMED}}} {{
    %t1 = pulse.shift_phase %t, %phase <{{duration_cycles = 0 : i64, start_cycles = 0 : i64}}> :
          !pulse.tone, f64 -> !pulse.tone
    %t2 = pulse.shift_frequency %t1, %hz <{{duration_cycles = 0 : i64, start_cycles = 0 : i64}}> :
          !pulse.tone, f64 -> !pulse.tone
    %n = arith.constant 16 : i64
    %amp = arith.constant 0.2 : f64
    %zero = arith.constant 0.0 : f64
    %w = pulse.square %n, %amp, %zero : i64, f64, f64 -> !pulse.waveform
    %d1, %t3 = pulse.drive %d, %w, %t2 <{{duration_cycles = 16 : i64, start_cycles = 0 : i64}}> :
          !pulse.drive_line, !pulse.waveform, !pulse.tone -> {T}
    return %d1, %t3 : {T}
  }}
  func.func private @read(%amp: f64, %r: !pulse.readout_line, %t: !pulse.tone) -> ({R})
      attributes {{pulse.length_cycles = 64 : i64, {TIMED}}} {{
    %n = arith.constant 64 : i64
    %zero = arith.constant 0.0 : f64
    %w = pulse.square %n, %amp, %zero : i64, f64, f64 -> !pulse.waveform
    %r1, %t1, %m = pulse.readout %r, %w, %t, iq
          <{{duration_cycles = 64 : i64, start_cycles = 0 : i64}}>
          : !pulse.readout_line, !pulse.waveform, !pulse.tone -> {R}, !pulse.measurement
    return %r1, %t1 : {R}
  }}
"""


def _at(start: int, cycles: int, period: int | None = None) -> str:
    periods = "" if period is None else f"period_cycles = array<i64: {period}>, "
    return f" <{{duration_cycles = {cycles} : i64, {periods}start_cycles = {start} : i64}}>"


def shot(
    placed: bool = True,
    constants: dict[str, float] | None = None,
    readout: bool = True,
    names: str | None = None,
) -> str:
    """The shot: three rounds of x on qudit 0, a turn of qudit 1's tone and its
    readout, then x once more. Its calls state their starts when *placed*.
    Its values are arguments listed in ``pulse.param_names`` (or *names*),
    or the constants *constants* written in."""

    def at(start: int, cycles: int, period: int | None = None) -> str:
        return _at(start, cycles, period) if placed else ""

    values = "" if constants else ", ".join(f"{a}: f64" for a in ARGUMENTS) + ", "
    written = (
        "".join(
            f"    {a} = arith.constant {constants[n]!r} : f64\n"
            for a, n in zip(ARGUMENTS, NAMES, strict=True)
        )
        if constants
        else ""
    )
    if names is None:
        names = "[" + ", ".join(f'"{n}"' for n in NAMES) + "]"
    listed = "" if constants else f"pulse.param_names = {names}"
    read = (
        f"      %r1, %rt1 = pulse.call @read(%ro1, %r0, %rt0){at(56, 64, 120)}\n"
        f"          : (f64, {R}) -> ({R})\n"
        if readout
        else ""
    )
    carried = "%r1, %rt1" if readout else "%r0, %rt0"
    timed = f" attributes {{{TIMED}}}" if placed else ""
    return f"""
module attributes {{{listed}}} {{
{DEFINITIONS}
  func.func @shot({values}%q0: !pulse.qudit, %q1: !pulse.qudit){timed} {{
{written}    %a, %at = pulse.get_drive_line %q0 : (!pulse.qudit) -> ({T})
    %b, %bt = pulse.get_drive_line %q1 : (!pulse.qudit) -> ({T})
    %r, %rt = pulse.get_readout_line %q1 : (!pulse.qudit) -> ({R})
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c3 = arith.constant 3 : index
    %o:6 = scf.for %i = %c0 to %c3 step %c1
        iter_args(%a0 = %a, %at0 = %at, %b0 = %b, %bt0 = %bt, %r0 = %r, %rt0 = %rt)
        -> ({T}, {T}, {R}) {{
      %a1, %at1 = pulse.call @x(%pi0, %beta0, %a0, %at0){at(0, 40, 120)}
          : (f64, f64, {T}) -> ({T})
      %b1, %bt1 = pulse.call @turn(%phase1, %detune1, %b0, %bt0){at(40, 16, 120)}
          : (f64, f64, {T}) -> ({T})
{read}      scf.yield %a1, %at1, %b1, %bt1, {carried} : {T}, {T}, {R}
    }}
    %a9, %at9 = pulse.call @x(%pi0, %beta0, %o#0, %o#1){at(360, 40)} : (f64, f64, {T}) -> ({T})
    return
  }}
}}
"""


@pytest.fixture(scope="module")
def system():
    return pulse.quantum_system("transmon_surface17")


def timing(program) -> list:
    """Each event of the export: its kind, qudit, start and length."""
    return [
        (e["kind"], e["qudit"], e["start_cycles"], e["duration_cycles"])
        for e in program.export_to_controller()["events"]
    ]


def load(system, text: str, **more):
    return pulse.load(text, entry="shot", qudits=system.qudits[:2], **more)


@pytest.mark.level0
def test_the_entry_takes_its_values_and_passes_them_to_its_calls(system):
    first = load(system, shot(), values=FIRST)
    second = load(system, shot(), values=SECOND)
    assert first.generic.parameters == NAMES
    assert first.arguments == tuple(FIRST.values())
    assert list(first.schedule) == list(second.schedule)
    assert timing(first) == timing(second)
    assert first.export_to_controller() != second.export_to_controller()
    # Each is the shot with its values written in.
    for program, values in ((first, FIRST), (second, SECOND)):
        written = load(system, shot(constants=values))
        assert program.export_to_controller() == written.export_to_controller()
        assert list(program.schedule) == list(written.schedule)
    drives = [e for e in first.export_to_controller()["events"] if e["kind"] == "drive"]
    assert drives[0]["waveform"]["params"]["amplitude"] == pytest.approx(0.25)


@pytest.mark.parametrize("policy", POLICIES)
def test_unplaced_calls_take_the_values_under_every_policy(system, policy):
    text = shot(placed=False)
    first = load(system, text, schedule=policy, values=FIRST)
    second = load(system, text, schedule=policy, values=SECOND)
    assert first.options.schedule == second.options.schedule
    assert list(first.schedule) == list(second.schedule)
    for program, values in ((first, FIRST), (second, SECOND)):
        written = load(system, shot(placed=False, constants=values), schedule=policy)
        assert program.export_to_controller() == written.export_to_controller()
    rebound = first.rebind(SECOND)
    assert list(rebound.schedule) == list(first.schedule)
    assert rebound.export_to_controller() == second.export_to_controller()


@pytest.mark.level0
@pytest.mark.parametrize("placed", [True, False], ids=["placed", "unplaced"])
def test_rebind_keeps_every_start_and_the_numbers_follow(system, placed):
    more = {} if placed else {"schedule": "asap"}
    program = load(system, shot(placed=placed), values=FIRST, **more)
    rebound = program.rebind({"q0.pi_amplitude": 0.31, "q1.phase": 1.1})
    assert program.arguments == tuple(FIRST.values())
    changed = dict(FIRST, **{"q0.pi_amplitude": 0.31, "q1.phase": 1.1})
    assert rebound.arguments == tuple(changed.values())
    assert rebound.generic is program.generic
    assert list(rebound.schedule) == list(program.schedule)
    assert timing(rebound) == timing(program)
    fresh = load(system, shot(placed=placed), values=changed, **more)
    assert rebound.export_to_controller() == fresh.export_to_controller()
    assert rebound.mlir() == fresh.mlir()
    assert rebound.rebind({}) is rebound


@pytest.mark.level0
def test_a_rebound_program_simulates_as_one_loaded_with_the_new_values(system):
    text = shot(readout=False)
    program = load(system, text, values=FIRST).rebind(SECOND)
    fresh = load(system, text, values=SECOND)
    written = load(system, shot(readout=False, constants=SECOND))
    rho = pulse.simulate(program, levels=2).density_matrix
    assert np.abs(rho - pulse.simulate(fresh, levels=2).density_matrix).max() <= 1e-12
    assert np.abs(rho - pulse.simulate(written, levels=2).density_matrix).max() <= 1e-12
    before = pulse.simulate(load(system, text, values=FIRST), levels=2).density_matrix
    assert np.abs(rho - before).max() > 1e-3


def test_a_loaded_program_with_values_pickles(system):
    program = load(system, shot(), values=FIRST)
    again = pickle.loads(pickle.dumps(program))
    assert again.arguments == program.arguments
    assert again.generic.parameters == NAMES
    assert again.export_to_controller() == program.export_to_controller()
    assert again.rebind(SECOND).export_to_controller() == (
        load(system, shot(), values=SECOND).export_to_controller()
    )
    generic = pickle.loads(pickle.dumps(program.generic))
    assert generic.bind(list(SECOND.values())).mlir() == program.rebind(SECOND).mlir()


LENGTHS = f"""
module attributes {{pulse.param_names = ["width", "amplitude", "gap_ns"]}} {{
  func.func @shot(%width: i64, %amplitude: f64, %gap: f64, %q: !pulse.qudit) {{
    %d, %t = pulse.get_drive_line %q : (!pulse.qudit) -> ({T})
    %zero = arith.constant 0.0 : f64
    %w = pulse.square %width, %amplitude, %zero : i64, f64, f64 -> !pulse.waveform
    %d1, %t1 = pulse.drive %d, %w, %t : !pulse.drive_line, !pulse.waveform, !pulse.tone -> {T}
    %cycles = arith.fptosi %gap : f64 to i64
    %length = pulse.duration_from_int %cycles : (i64) -> !pulse.duration
    %d2 = pulse.wait %d1, %length : (!pulse.drive_line, !pulse.duration) -> !pulse.drive_line
    %d3, %t3 = pulse.drive %d2, %w, %t1 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> {T}
    return
  }}
}}
"""


@pytest.mark.level0
def test_a_value_that_sets_a_length_is_put_in_when_the_function_loads(system):
    def loaded(width, gap):
        return pulse.load(
            LENGTHS,
            entry="shot",
            qudits=system.qudits[:1],
            schedule="asap",
            values={"width": width, "amplitude": 0.1, "gap_ns": gap},
        )

    program = loaded(16, 8.0)
    assert program.generic.parameters == ("amplitude",)
    assert [(e.start_cycles, e.duration_cycles) for e in program.schedule] == [
        (0, 16),
        (16, 8),
        (24, 16),
    ]
    assert [(e.start_cycles, e.duration_cycles) for e in loaded(32, 4.0).schedule] == [
        (0, 32),
        (32, 4),
        (36, 32),
    ]
    assert program.rebind({"amplitude": 0.2}).export_to_controller() == (
        pulse.load(
            LENGTHS,
            entry="shot",
            qudits=system.qudits[:1],
            schedule="asap",
            values={"width": 16, "amplitude": 0.2, "gap_ns": 8.0},
        ).export_to_controller()
    )
    # A new number for a value that sets a length schedules the program
    # again: it is the program a fresh load with that number gives.
    assert program.rebind({"width": 20}).export_to_controller() == (
        loaded(20, 8.0).export_to_controller()
    )
    assert program.rebind({"gap_ns": 20}).export_to_controller() == (
        loaded(16, 20).export_to_controller()
    )
    # Their numbers as loaded are taken: every value rebinds the generic.
    assert program.rebind({"width": 16, "gap_ns": 8.0}) is program
    again = program.generic.rebind({"width": 16, "amplitude": 0.1, "gap_ns": 8.0})
    assert again.arguments == program.arguments
    assert again.export_to_controller() == program.export_to_controller()
    assert program.rebind({"width": 16, "amplitude": 0.2}).arguments == (0.2,)


@pytest.mark.parametrize(
    "values, error, message",
    [
        (
            {k: v for k, v in FIRST.items() if k != "q1.phase"},
            pulse.CompilationError,
            r"shot takes the value 'q1\.phase' \(pulse\.param_names\), and values= gives none",
        ),
        (None, pulse.CompilationError, r"takes the values 'q0\.pi_amplitude', .* and 'q1\."),
        (
            dict(FIRST, extra=1.0),
            pulse.CompilationError,
            r"values= gives 'extra', which shot does not take; it takes 'q0\.pi_amplitude'",
        ),
        (
            dict(FIRST, **{"q1.phase": "0.3"}),
            pulse.InvalidTypeError,
            r"load\(values=\) for shot: the value of 'q1\.phase' must be a real number, got str",
        ),
        (
            dict(FIRST, **{"q1.phase": True}),
            pulse.InvalidTypeError,
            r"for shot: the value of 'q1\.phase' must be a real number, got bool",
        ),
        (
            dict(FIRST, **{"q1.phase": float("nan")}),
            pulse.InvalidValueError,
            r"for shot: the value of 'q1\.phase' is nan; a value is a finite number",
        ),
        (
            dict(FIRST, **{"q1.phase": float("inf")}),
            pulse.InvalidValueError,
            r"for shot: the value of 'q1\.phase' is inf; a value is a finite number",
        ),
        ([0.25, 0.5], pulse.InvalidTypeError, "for shot takes a mapping of each value's name"),
        ({1: 0.25}, pulse.InvalidTypeError, "for shot names each value by a str"),
    ],
    ids=["missing", "none", "extra", "str", "bool", "nan", "inf", "list", "key"],
)
def test_values_that_do_not_fit_the_entry_are_refused_by_name(system, values, error, message):
    with pytest.raises(error, match=message):
        load(system, shot(), values=values)


def test_an_integer_value_is_given_as_an_int(system):
    with pytest.raises(pulse.CompilationError, match="'width' of shot is an i64, and values= "):
        pulse.load(
            LENGTHS,
            entry="shot",
            qudits=system.qudits[:1],
            schedule="asap",
            values={"width": 16.0, "amplitude": 0.1, "gap_ns": 8.0},
        )
    with pytest.raises(
        pulse.InvalidValueError, match="for shot: the value of 'width' is .*, outside the 64-bit"
    ):
        pulse.load(
            LENGTHS,
            entry="shot",
            qudits=system.qudits[:1],
            schedule="asap",
            values={"width": 2**64, "amplitude": 0.1, "gap_ns": 8.0},
        )
    # An integer given for an f64 is its number.
    program = pulse.load(
        LENGTHS,
        entry="shot",
        qudits=system.qudits[:1],
        schedule="asap",
        values={"width": np.int64(16), "amplitude": 0, "gap_ns": 8},
    )
    assert program.arguments == (0.0,)


@pytest.mark.parametrize(
    "names, message",
    [
        (None, "takes 5 value arguments \\(f64 or i64\\), and the module names none"),
        ('["a", "b"]', "and the module's pulse.param_names names 2; it names each"),
        ('["a", "b", "c", "d", "a"]', "pulse.param_names names 'a' twice"),
        ('["a", "b", "c", "d", ""]', "pulse.param_names holds an empty name"),
        ("[1, 2, 3, 4, 5]", "pulse.param_names is not a list of strings"),
    ],
    ids=["unlisted", "count", "twice", "empty", "not-strings"],
)
def test_the_module_names_each_value_argument_once(system, names, message):
    text = shot(names=names or "[]")
    if names is None:
        text = text.replace("module attributes {pulse.param_names = []}", "module")
    with pytest.raises(pulse.CompilationError, match=message):
        load(system, text, values=FIRST)


def test_an_argument_that_is_no_value_and_no_qudit_is_refused(system):
    text = shot().replace("%q0: !pulse.qudit", "%flag: i1, %q0: !pulse.qudit")
    with pytest.raises(pulse.CompilationError, match="shot takes an argument of type 'i1'"):
        load(system, text, values=FIRST)


def test_rebind_refuses_what_is_not_a_value_of_the_program(system):
    program = load(system, shot(), values=FIRST)
    with pytest.raises(pulse.InvalidValueError, match="no value named 'q2.phase'; its values are"):
        program.rebind({"q2.phase": 0.1})
    with pytest.raises(pulse.InvalidTypeError, match="the value of 'q1.phase' must be a real"):
        program.rebind({"q1.phase": None})
    with pytest.raises(pulse.InvalidValueError, match="finite number"):
        program.rebind({"q1.phase": float("nan")})
    with pytest.raises(pulse.InvalidTypeError, match="takes a mapping"):
        program.rebind([0.1])
    with pytest.raises(pulse.InvalidTypeError, match="'q1.phase' is not given"):
        program.generic.rebind({k: v for k, v in FIRST.items() if k != "q1.phase"})
    first = program.generic.rebind(FIRST)
    assert first.export_to_controller() == program.export_to_controller()
    plain = pulse.load(shot(constants=FIRST), entry="shot", qudits=system.qudits[:2])
    with pytest.raises(pulse.InvalidValueError, match="it has no named values"):
        plain.rebind({"q1.phase": 0.1})


@pulse.kernel
def _pulse_with_values(q, amplitude: float, phase: float):
    d = get_drive_line(q)
    shift_phase(d.tone, phase)
    drive(d, drag(40, amplitude, 10, 0.25))


def _as_written(compiled) -> str:
    """The module of a compiled kernel with float parameters as a function
    of its qudit and its values, as another compiler would write it."""
    text = compiled.generic.mlir()
    [(name, _)] = re.findall(r"(%\w+) = pulse\.qudit_alloc \{qudit = (\d+) : i64\}", text)
    text = re.sub(r"^ *%\w+ = pulse\.qudit_alloc .*\n", "", text, flags=re.M)
    text = re.sub(r" \{frequency_hz = [^}]*\}", "", text)
    text, found = re.subn(
        r"func\.func @main\(([^)]*)\)", rf"func.func @main(\1, {name}: !pulse.qudit)", text
    )
    assert found == 1
    return text


@pytest.mark.parametrize("policy", POLICIES)
def test_a_compiled_kernels_module_loads_with_its_float_parameters_as_values(system, policy):
    q = system.qudits[0]
    compiled = pulse.compile(_pulse_with_values, quantum_system=system, schedule=policy)
    call = compiled.lower(q, 0.3, 0.1)
    loaded = pulse.load(
        _as_written(call), entry="main", qudits=[q], values={"amplitude": 0.3, "phase": 0.1}
    )
    assert loaded.generic.parameters == call.generic.parameters == ("amplitude", "phase")

    def exported(program) -> dict:
        # The policy a program was scheduled by: a loaded one's schedule is
        # its writer's.
        return {k: v for k, v in program.export_to_controller().items() if k != "schedule"}

    assert exported(loaded) == exported(call)
    # The same rebind on both.
    again = exported(compiled.lower(q, 0.45, 0.1))
    assert exported(loaded.rebind({"amplitude": 0.45})) == again
    assert exported(call.rebind({"amplitude": 0.45})) == again
    assert exported(call.rebind({"amplitude": 0.45})) != exported(call)


@pulse.kernel
def _echo(q, tau: float, amplitude: float):
    d = get_drive_line(q)
    drive(d, drag(40, amplitude, 10, 0.0))
    wait(d, tau * pulse.ns)
    drive(d, drag(40, amplitude, 10, 0.0))


def test_rebind_of_a_compiled_kernel_schedules_a_new_wait_length_again(system):
    q = system.qudits[0]
    compiled = pulse.compile(_echo, quantum_system=system)
    call = compiled.lower(q, 20.0, 0.25)
    assert call.rescheduled
    stronger = call.rebind({"amplitude": 0.3})
    assert list(stronger.schedule) == list(call.schedule)
    assert stronger.export_to_controller() == compiled.lower(q, 20.0, 0.3).export_to_controller()
    longer = call.rebind({"tau": 30.0})
    assert longer.export_to_controller() == compiled.lower(q, 30.0, 0.25).export_to_controller()
    assert call.rebind({"tau": 20.0}).arguments == call.arguments
    assert longer.duration > call.duration


# The types of a drive's operands, and a wait's.
DRIVEN = "!pulse.drive_line, !pulse.waveform, !pulse.tone"
WAITED = "(!pulse.drive_line, !pulse.duration) -> !pulse.drive_line"


def _looped(placed: bool, reps: int | None = None) -> str:
    """A shot that drives qudit 0 twice per round for *reps* rounds: an i64
    value argument, or the loop's bound written in for *reps*."""
    value = "%reps: i64, " if reps is None else ""
    bound = (
        """    %two = arith.constant 2 : i64
    %trips = arith.muli %reps, %two : i64
    %ub = arith.index_cast %trips : i64 to index"""
        if reps is None
        else f"    %ub = arith.constant {2 * reps} : index"
    )
    names = '"reps", "amp"' if reps is None else '"amp"'
    timed = f" attributes {{{TIMED}}}" if placed else ""
    at = _at(0, 16, 16) if placed else ""
    return f"""
module attributes {{pulse.param_names = [{names}]}} {{
  func.func @shot({value}%amp: f64, %q: !pulse.qudit){timed} {{
    %d, %t = pulse.get_drive_line %q : (!pulse.qudit) -> ({T})
    %n = arith.constant 16 : i64
    %zero = arith.constant 0.0 : f64
    %w = pulse.square %n, %amp, %zero : i64, f64, f64 -> !pulse.waveform
{bound}
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %o:2 = scf.for %i = %c0 to %ub step %c1 iter_args(%a = %d, %b = %t) -> ({T}) {{
      %d1, %t1 = pulse.drive %a, %w, %b{at} : {DRIVEN} -> {T}
      scf.yield %d1, %t1 : {T}
    }}
    return
  }}
}}
"""


@pytest.mark.parametrize("policy", ("placed", *POLICIES))
def test_a_loop_counts_a_value(system, policy):
    placed = policy == "placed"
    more = {} if placed else {"schedule": policy}

    def loaded(text: str, values: dict) -> pulse.ScheduledKernel:
        return pulse.load(text, entry="shot", qudits=system.qudits[:1], values=values, **more)

    program = loaded(_looped(placed), {"reps": 2, "amp": 0.1})
    assert program.generic.parameters == ("amp",)
    written = loaded(_looped(placed, reps=2), {"amp": 0.1})
    assert list(program.schedule) == list(written.schedule)
    assert program.export_to_controller() == written.export_to_controller()
    longer = loaded(_looped(placed), {"reps": 3, "amp": 0.1})
    assert longer.duration > program.duration
    if placed:
        with pytest.raises(pulse.InvalidValueError, match="'reps' sets a length"):
            program.rebind({"reps": 3})
    else:
        assert program.rebind({"reps": 3}).export_to_controller() == (longer.export_to_controller())
    assert program.rebind({"reps": 2, "amp": 0.2}).export_to_controller() == (
        loaded(_looped(placed), {"reps": 2, "amp": 0.2}).export_to_controller()
    )


_SQUARE = f"""
    %d, %t = pulse.get_drive_line %q : (!pulse.qudit) -> ({T})
    %n = arith.constant 16 : i64
    %zero = arith.constant 0.0 : f64
    %w = pulse.square %n, %amp, %zero : i64, f64, f64 -> !pulse.waveform
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index"""

_WAIT = """
      %cycles = arith.fptosi %gap2 : f64 to i64
      %length = pulse.duration_from_int %cycles : (i64) -> !pulse.duration"""

# Each way an f64 value reaches a length across a region: the bound of a
# loop, a number a loop carries, a number a branch gives, and a number read
# in a schedule block.
REGIONS = {
    "loop-bound": f"""{_SQUARE}
    %cycles = arith.fptosi %gap : f64 to i64
    %ub = arith.index_cast %cycles : i64 to index
    %o:2 = scf.for %i = %c0 to %ub step %c1 iter_args(%a = %d, %b = %t) -> ({T}) {{
      %d1, %t1 = pulse.drive %a, %w, %b : {DRIVEN} -> {T}
      scf.yield %d1, %t1 : {T}
    }}""",
    "loop-carried": f"""{_SQUARE}
    %o:3 = scf.for %i = %c0 to %c2 step %c1 iter_args(%a = %d, %b = %t, %gap2 = %gap)
        -> ({T}, f64) {{
      %d1, %t1 = pulse.drive %a, %w, %b : {DRIVEN} -> {T}{_WAIT}
      %d2 = pulse.wait %d1, %length : {WAITED}
      scf.yield %d2, %t1, %gap2 : {T}, f64
    }}""",
    "branch": f"""{_SQUARE}
    %d1, %t1 = pulse.drive %d, %w, %t : {DRIVEN} -> {T}
    %yes = arith.constant true
    %gap2 = scf.if %yes -> f64 {{
      scf.yield %gap : f64
    }} else {{
      scf.yield %zero : f64
    }}{_WAIT}
    %d2 = pulse.wait %d1, %length : {WAITED}
    %d3, %t3 = pulse.drive %d2, %w, %t1 : {DRIVEN} -> {T}""",
    "schedule-block": f"""{_SQUARE}
    %d1, %t1 = pulse.schedule_block asap (%d, %t) : ({T}) -> ({T}) {{
    ^bb0(%a: !pulse.drive_line, %b: !pulse.tone):
      %gap2 = arith.addf %gap, %zero : f64{_WAIT}
      %a1 = pulse.wait %a, %length : {WAITED}
      %a2, %b2 = pulse.drive %a1, %w, %b : {DRIVEN} -> {T}
      pulse.yield %a2, %b2 : {T}
    }}""",
}


@pytest.mark.parametrize("path", REGIONS)
def test_a_value_that_sets_a_length_across_a_region_is_put_in(system, path):
    text = f"""
module attributes {{pulse.param_names = ["gap", "amp"]}} {{
  func.func @shot(%gap: f64, %amp: f64, %q: !pulse.qudit) {{{REGIONS[path]}
    return
  }}
}}
"""

    def loaded(gap: float, amp: float = 0.1) -> pulse.ScheduledKernel:
        return pulse.load(
            text,
            entry="shot",
            qudits=system.qudits[:1],
            schedule="asap",
            values={"gap": gap, "amp": amp},
        )

    program = loaded(3.0)
    assert program.generic.parameters == ("amp",)
    longer = loaded(5.0)
    assert longer.duration > program.duration
    assert program.rebind({"gap": 5.0}).export_to_controller() == longer.export_to_controller()
    rebound = program.rebind({"gap": 3.0, "amp": 0.2})
    assert list(rebound.schedule) == list(program.schedule)
    assert rebound.export_to_controller() == loaded(3.0, 0.2).export_to_controller()


def test_a_placed_wait_takes_its_length_from_a_branch(system):
    text = f"""
module attributes {{pulse.param_names = ["gap", "amp"]}} {{
  func.func @shot(%gap: f64, %amp: f64, %q: !pulse.qudit) attributes {{{TIMED}}} {{
    %d, %t = pulse.get_drive_line %q : (!pulse.qudit) -> ({T})
    %n = arith.constant 16 : i64
    %zero = arith.constant 0.0 : f64
    %w = pulse.square %n, %amp, %zero : i64, f64, f64 -> !pulse.waveform
    %d1, %t1 = pulse.drive %d, %w, %t{_at(0, 16)} : {DRIVEN} -> {T}
    %yes = arith.constant true
    %gap2 = scf.if %yes -> f64 {{
      scf.yield %gap : f64
    }} else {{
      scf.yield %zero : f64
    }}{_WAIT}
    %d2 = pulse.wait %d1, %length{_at(16, 8)} : {WAITED}
    %d3, %t3 = pulse.drive %d2, %w, %t1{_at(24, 16)} : {DRIVEN} -> {T}
    return
  }}
}}
"""
    program = pulse.load(
        text, entry="shot", qudits=system.qudits[:1], values={"gap": 8.0, "amp": 0.1}
    )
    assert program.generic.parameters == ("amp",)
    assert [(e.start_cycles, e.duration_cycles) for e in program.schedule] == [
        (0, 16),
        (16, 8),
        (24, 16),
    ]
    with pytest.raises(pulse.InvalidValueError, match="'gap' sets a length"):
        program.rebind({"gap": 4.0})


def _calls_echo(placed: bool) -> str:
    """A shot that calls echo, a function with its own schedule that waits
    *gap* cycles between two drives; the shot is placed when *placed*."""

    def at(start: int, cycles: int) -> str:
        return _at(start, cycles) if placed else ""

    timed = f" attributes {{{TIMED}}}" if placed else ""
    return f"""
module attributes {{pulse.param_names = ["gap", "amp"]}} {{
  func.func private @echo(%g: f64, %a: f64, %d: !pulse.drive_line, %t: !pulse.tone) -> ({T})
      attributes {{pulse.length_cycles = 40 : i64, {TIMED}}} {{
    %zero = arith.constant 0.0 : f64
    %n = arith.constant 16 : i64
    %w = pulse.square %n, %a, %zero : i64, f64, f64 -> !pulse.waveform
    %d1, %t1 = pulse.drive %d, %w, %t{_at(0, 16)} : {DRIVEN} -> {T}
    %cycles = arith.fptosi %g : f64 to i64
    %length = pulse.duration_from_int %cycles : (i64) -> !pulse.duration
    %d2 = pulse.wait %d1, %length{_at(16, 8)} : {WAITED}
    %d3, %t3 = pulse.drive %d2, %w, %t1{_at(24, 16)} : {DRIVEN} -> {T}
    return %d3, %t3 : {T}
  }}
  func.func @shot(%gap: f64, %amp: f64, %q: !pulse.qudit){timed} {{
    %d, %t = pulse.get_drive_line %q : (!pulse.qudit) -> ({T})
    %d1, %t1 = pulse.call @echo(%gap, %amp, %d, %t){at(0, 40)} : (f64, f64, {T}) -> ({T})
    return
  }}
}}
"""


@pytest.mark.parametrize("placed", [True, False], ids=["placed", "unplaced"])
def test_a_value_sets_a_length_in_a_called_function(system, placed):
    more = {} if placed else {"schedule": "asap"}
    program = pulse.load(
        _calls_echo(placed),
        entry="shot",
        qudits=system.qudits[:1],
        values={"gap": 8.0, "amp": 0.1},
        **more,
    )
    assert program.generic.parameters == ("amp",)
    assert timing(program) == [("drive", 0, 0, 16), ("wait", 0, 16, 8), ("drive", 0, 24, 16)]
    # The marks the loader puts on the values while it folds them are gone.
    assert "pulse.value_of" not in program.generic.mlir()
    if placed:
        # Loaded again as written: the call states it lasts 40 cycles, and
        # echo lasts 56 with the new gap.
        with pytest.raises(
            pulse.CompilationError,
            match="shot calls echo, which lasts 56 cycles with the numbers the call passes, "
            "and the call states duration_cycles = 40",
        ):
            program.rebind({"gap": 24.0})
    else:
        # The function is timed again for the new length (tests/test_rebind_lengths.py).
        longer = program.rebind({"gap": 24.0})
        assert timing(longer) == [("drive", 0, 0, 16), ("wait", 0, 16, 24), ("drive", 0, 40, 16)]
    assert program.rebind({"amp": 0.2}).arguments == (0.2,)


# A wait whose length a value sets through what is known only when the
# program runs: a branch on a measurement, and a number a loop changes.
_MEASURED = f"""
    %r, %rt = pulse.get_readout_line %q : (!pulse.qudit) -> ({R})
    %r1, %rt1, %m = pulse.readout %r, %w, %rt, iq
        : !pulse.readout_line, !pulse.waveform, !pulse.tone -> {R}, !pulse.measurement
    %bit = pulse.is_set %m : !pulse.measurement -> i1
    %s:2 = pulse.sync %d, %r1 : !pulse.drive_line, !pulse.readout_line
        -> !pulse.drive_line, !pulse.readout_line
    %gap2 = scf.if %bit -> f64 {{
      scf.yield %gap : f64
    }} else {{
      %other = arith.constant 24.0 : f64
      scf.yield %other : f64
    }}{_WAIT}
    %d2 = pulse.wait %s#0, %length : {WAITED}"""

_SELECTED = _MEASURED.replace(
    """    %gap2 = scf.if %bit -> f64 {
      scf.yield %gap : f64
    } else {
      %other = arith.constant 24.0 : f64
      scf.yield %other : f64
    }""",
    """    %other = arith.constant 24.0 : f64
    %gap2 = arith.select %bit, %gap, %other : f64""",
)
assert _SELECTED != _MEASURED

_CHANGING = f"""
    %one = arith.constant 1.0 : f64
    %o:3 = scf.for %i = %c0 to %c2 step %c1 iter_args(%a = %d, %b = %t, %gap2 = %gap)
        -> ({T}, f64) {{
      %d1, %t1 = pulse.drive %a, %w, %b : {DRIVEN} -> {T}{_WAIT}
      %d2 = pulse.wait %d1, %length : {WAITED}
      %next = arith.addf %gap2, %one : f64
      scf.yield %d2, %t1, %next : {T}, f64
    }}"""


@pytest.mark.parametrize(
    "body, how",
    [
        (_MEASURED, "a branch taken at run time"),
        (_SELECTED, "a branch taken at run time"),
        (_CHANGING, "a changing loop value"),
    ],
    ids=["measured-branch", "measured-select", "changing-loop"],
)
def test_a_length_known_only_when_the_program_runs_is_refused_by_name(system, body, how):
    text = f"""
module attributes {{pulse.param_names = ["gap", "amp"]}} {{
  func.func @shot(%gap: f64, %amp: f64, %q: !pulse.qudit) {{{_SQUARE}{body}
    return
  }}
}}
"""
    with pytest.raises(
        pulse.CompilationError,
        match=rf"the value 'gap' of entry 'shot' sets the length of pulse\.wait at loc\(.*\) "
        rf"through {how}, which is known only when the program runs",
    ):
        pulse.load(
            text,
            entry="shot",
            qudits=system.qudits[:1],
            schedule="asap",
            values={"gap": 8.0, "amp": 0.1},
        )


def test_a_load_copies_its_program_without_catching_an_error(system):
    """``load`` copies the slots of the loaded program it gives the values
    to; those a program keeps for itself between calls (often unset) are not
    copied, so no AttributeError is raised and caught for them."""
    import sys

    caught: list[str] = []

    def local(frame, event, arg):
        if event == "exception":
            caught.append(arg[0].__name__)
        return local

    def tracer(frame, event, arg):
        return local if frame.f_code.co_name == "loaded" else None

    sys.settrace(tracer)
    try:
        load(system, shot(), values=FIRST)
    finally:
        sys.settrace(None)
    assert caught == []
