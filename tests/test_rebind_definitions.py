# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``ScheduledKernel.rebind_definitions``: a program loaded with ``schedule=``
with some of its gates running new definitions, its calls placed again.

The result is the program a fresh ``pulse.load`` gives with the new
definitions in the quantum system's ``"calibrations"`` block: the same
events, export and text, under every policy, and a swap back gives the
program again. A loop that states its period keeps it, padded or refused
naming the loop; every other loop's rounds take the time they now need.
The shot is rounds of ``x`` (40 cycles) on qudit 0 and ``y`` (16) on qudit
1, then each once more; ``synced`` ties the two lines at the start of each round."""

from __future__ import annotations

import itertools
import os
import pickle
import re
import subprocess
import sys
import threading
from collections.abc import Iterator
from pathlib import Path

import cudaq_pulse as pulse
import pytest
from cudaq_pulse import (
    CompilationError,
    InvalidTypeError,
    InvalidValueError,
    UnsupportedError,
    _load,
)
from cudaq_pulse._native import _cudaq_pulse_native as native
from cudaq_pulse.ops import drive, get_drive_line, square

from tests._work import bytecodes, native_seconds_each
from tests.test_load import _links
from tests.test_load import rounds as measured_rounds
from tests.test_load_schedule import module_of, unscheduled

POLICIES = ("asap", "alap", "rcp", "alap_rcp")
# The default of CUDAQ_PULSE_CONTEXT_MAX_MODULES (tests/test_context_budget.py).
DEFAULT_CONTEXT_MODULES = 256
TIMED = "attributes {pulse.schedule_state = #pulse.schedule_state<timed>}"
DT = "!pulse.drive_line, !pulse.tone"
SYNC = "!pulse.drive_line, !pulse.drive_line -> !pulse.drive_line, !pulse.drive_line"


def gate(name: str, cycles: int, shape: float = 0.0) -> str:
    """A definition: one drive of *cycles* on its qudit, at the amplitude it
    takes; *shape* is the square pulse's third number, which changes what
    the drive plays and not when."""
    return f"""module {{
  func.func @{name}(%amp: f64, %q: !pulse.qudit) {TIMED} {{
    %n = arith.constant {cycles} : i64
    %zero = arith.constant {shape!r} : f64
    %d, %t = pulse.get_drive_line %q : (!pulse.qudit) -> ({DT})
    %w = pulse.square %n, %amp, %zero : i64, f64, f64 -> !pulse.waveform
    %d1, %t1 = pulse.drive %d, %w, %t <{{duration_cycles = {cycles} : i64, start_cycles = 0 : i64}}>
        : !pulse.drive_line, !pulse.waveform, !pulse.tone -> {DT}
    return
  }}
}}"""


def shot(
    rounds: int = 3, synced: bool = False, period: int | None = None, values: bool = False
) -> str:
    """The shot, calling x and y by name; with *values*, their amplitude is
    the entry's value ``amplitude``."""
    sync = f"      %s:2 = pulse.sync %a0, %b0 : {SYNC}\n" if synced else ""
    a0, b0 = ("%s#0", "%s#1") if synced else ("%a0", "%b0")
    stated = "" if period is None else f" {{pulse.period_cycles = {period} : i64}}"
    named = ' attributes {pulse.param_names = ["amplitude"]}' if values else ""
    amp = "" if values else "    %amp = arith.constant 0.25 : f64\n"
    takes = "%amp: f64, " if values else ""
    return f"""module{named} {{
  func.func @shot({takes}%qa: !pulse.qudit, %qb: !pulse.qudit) {{
{amp}    %a, %at = pulse.get_drive_line %qa : (!pulse.qudit) -> ({DT})
    %b, %bt = pulse.get_drive_line %qb : (!pulse.qudit) -> ({DT})
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %cn = arith.constant {rounds} : index
    %o:4 = scf.for %i = %c0 to %cn step %c1
        iter_args(%a0 = %a, %at0 = %at, %b0 = %b, %bt0 = %bt) -> ({DT}, {DT}) {{
{sync}      %a1, %at1 = pulse.call @x(%amp, {a0}, %at0) : (f64, {DT}) -> ({DT})
      %b1, %bt1 = pulse.call @y(%amp, {b0}, %bt0) : (f64, {DT}) -> ({DT})
      scf.yield %a1, %at1, %b1, %bt1 : {DT}, {DT}
    }}{stated}
    %a9, %at9 = pulse.call @x(%amp, %o#0, %o#1) : (f64, {DT}) -> ({DT})
    %b9, %bt9 = pulse.call @y(%amp, %o#2, %o#3) : (f64, {DT}) -> ({DT})
    return
  }}
}}"""


# A function of the module that x's calls may run: the drive of 40 cycles.
OWN_X = f"""  func.func private @x(%amp: f64, %d: !pulse.drive_line, %t: !pulse.tone) -> ({DT})
      attributes {{pulse.length_cycles = 40 : i64,
                  pulse.schedule_state = #pulse.schedule_state<timed>}} {{
    %n = arith.constant 40 : i64
    %zero = arith.constant 0.0 : f64
    %w = pulse.square %n, %amp, %zero : i64, f64, f64 -> !pulse.waveform
    %d1, %t1 = pulse.drive %d, %w, %t <{{duration_cycles = 40 : i64, start_cycles = 0 : i64}}>
        : !pulse.drive_line, !pulse.waveform, !pulse.tone -> {DT}
    return %d1, %t1 : {DT}
  }}
"""


@pytest.fixture(scope="module")
def plain():
    return pulse.quantum_system("transmon_surface17")


def with_block(plain, definitions: dict[str, str]):
    """*plain* read from a system file that holds *definitions*, of the format
    such a file states."""
    block = {"format": "cudaq-pulse.calibrations/1", "definitions": definitions}
    data = plain.as_dict() | {"format": "cudaq-pulse.system/2", "calibrations": block}
    return pulse.QuantumSystem.from_dict(data)


def with_definitions(plain, x: int = 40, y: int = 16):
    """The quantum system with x and y of *x* and *y* cycles in its block."""
    return with_block(plain, {"x": gate("x", x), "y": gate("y", y)})


@pytest.fixture(scope="module")
def system(plain):
    return with_definitions(plain)


def load(system, text: str, policy: str = "asap", **options):
    return pulse.load(text, entry="shot", qudits=system.qudits[:2], schedule=policy, **options)


def events(program) -> list[tuple]:
    return [(e.kind, e.line, e.start_cycles, e.duration_cycles) for e in program.schedule]


def assert_same(program, fresh) -> None:
    assert events(program) == events(fresh)
    assert program.export_to_controller() == fresh.export_to_controller()
    assert program.mlir() == fresh.mlir()
    assert program.fine_delays == fresh.fine_delays


def starts(program, line: int) -> list[int]:
    return [e.start_cycles for e in program.schedule if e.line == line]


def last_two(program) -> list:
    return [program.schedule[len(program.schedule) - k] for k in (1, 2)]


def x_starts(program) -> list[int]:
    return [e.start_cycles for e in program.schedule if e.line == 0]


# ── The result is a fresh load's ────────────────────────────────────────────


@pytest.mark.parametrize("policy", POLICIES)
def test_it_equals_a_fresh_load_with_the_new_definitions(plain, system, policy):
    program = load(system, shot(period=72), policy)
    before = events(program)
    swapped = program.rebind_definitions({"x": gate("x", 64)})
    assert_same(swapped, load(with_definitions(plain, x=64), shot(period=72), policy))
    # The rounds keep their 72 cycles, and x after the loop follows the last
    # round's x; the program it was called on is unchanged.
    assert x_starts(swapped) == [0, 72, 144, 208]
    assert events(program) == before
    assert swapped.options.schedule == program.options.schedule


@pytest.mark.parametrize("policy", POLICIES)
def test_a_swap_that_leaves_a_loops_period_as_it_was_equals_a_fresh_load(plain, system, policy):
    # y of 24 cycles still fits the 40 of x in each synced round. Under alap
    # the schedule peels a round of the loop, which once read as a second
    # period and refused the swap.
    program = load(system, shot(synced=True), policy)
    swapped = program.rebind_definitions({"y": gate("y", 24)})
    assert_same(swapped, load(with_definitions(plain, y=24), shot(synced=True), policy))
    assert x_starts(swapped) == x_starts(program)


@pytest.mark.parametrize("policy", POLICIES)
def test_a_swap_and_back_gives_the_program_again(system, policy):
    program = load(system, shot(period=72), policy)
    again = program.rebind_definitions({"x": gate("x", 64)}).rebind_definitions(
        {"x": gate("x", 40)}
    )
    assert_same(again, program)


@pytest.mark.parametrize("policy", POLICIES)
def test_no_definition_gives_the_program_itself(system, policy):
    program = load(system, shot(period=72), policy)
    assert program.rebind_definitions({}) is program


# ── Loop periods ────────────────────────────────────────────────────────────


@pytest.mark.pairwise
@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize("synced", [True, False], ids=["synced", "free"])
@pytest.mark.parametrize("cycles", [32, 64], ids=["shorter", "longer"])
def test_a_loop_that_states_no_period_takes_the_time_its_rounds_now_need(
    plain, system, policy, synced, cycles
):
    # A period the schedule derived is not held: the rounds of x tighten to
    # 32 (or widen to 64), and y after the loop, on the line whose gate did
    # not change, starts where a fresh load starts it.
    program = load(system, shot(synced=synced), policy)
    swapped = program.rebind_definitions({"x": gate("x", cycles)})
    fresh = load(with_definitions(plain, x=cycles), shot(synced=synced), policy)
    assert_same(swapped, fresh)
    assert starts(swapped, 1) == starts(fresh, 1)


@pytest.mark.parametrize("policy", POLICIES)
def test_a_swap_and_back_on_a_loop_that_states_no_period_gives_the_program_again(system, policy):
    program = load(system, shot(synced=True), policy)
    shorter = program.rebind_definitions({"x": gate("x", 32)})
    assert starts(shorter, 1) != starts(program, 1)
    assert_same(shorter.rebind_definitions({"x": gate("x", 40)}), program)


def two_controllers(clock_ghz: float | None):
    """Qudit 0 on one controller and qudit 1 on another, on the program
    clock or on *clock_ghz*."""
    from cudaq_pulse.controller import DriveLine, ReadoutLine

    other = {} if clock_ghz is None else {"clock_ghz": clock_ghz}
    return pulse.ControlSystem(
        controllers=[
            pulse.Controller(
                drive_lines=[DriveLine(0)],
                readout_lines=[ReadoutLine(0)],
                alignment_tolerance_cycles=2,
            ),
            pulse.Controller(
                drive_lines=[DriveLine(1)],
                readout_lines=[ReadoutLine(1)],
                alignment_tolerance_cycles=2,
                **other,
            ),
        ]
    )


@pytest.mark.pairwise
@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize("clock_ghz", [None, 1.0], ids=["one_clock", "1ghz"])
@pytest.mark.parametrize("swap", [("y", 24), ("x", 32)], ids=["y24", "x32"])
def test_on_two_controllers_a_swap_equals_a_fresh_load(plain, system, policy, clock_ghz, swap):
    machine = two_controllers(clock_ghz)
    name, cycles = swap
    program = load(system, shot(synced=True), policy, control_system=machine)
    swapped = program.rebind_definitions({name: gate(name, cycles)})
    fresh = load(
        with_definitions(plain, **{name: cycles}), shot(synced=True), policy, control_system=machine
    )
    assert events(swapped) == events(fresh)
    assert swapped.mlir() == fresh.mlir()
    assert swapped.fine_delays == fresh.fine_delays
    for controller in (0, 1):
        assert swapped.export_to_controller(controller=controller) == fresh.export_to_controller(
            controller=controller
        )
    back = swapped.rebind_definitions({name: gate(name, 40 if name == "x" else 16)})
    assert events(back) == events(program)
    assert back.mlir() == program.mlir()


def two_loops(first: int | None = None, place: str | None = None) -> str:
    """Rounds of x on qudit 0, then the synced rounds of x and y of the
    shot, the first loop stating the period *first*; with *place*, both
    loops carry that one source location, as two loops written by one
    helper."""
    stated = "" if first is None else f" {{pulse.period_cycles = {first} : i64}}"
    at = "" if place is None else f" loc({place})"
    return f"""module {{
  func.func @shot(%qa: !pulse.qudit, %qb: !pulse.qudit) {{
    %amp = arith.constant 0.25 : f64
    %a, %at = pulse.get_drive_line %qa : (!pulse.qudit) -> ({DT})
    %b, %bt = pulse.get_drive_line %qb : (!pulse.qudit) -> ({DT})
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %cn = arith.constant 3 : index
    %o:2 = scf.for %i = %c0 to %cn step %c1 iter_args(%a0 = %a, %at0 = %at) -> ({DT}) {{
      %a1, %at1 = pulse.call @x(%amp, %a0, %at0) : (f64, {DT}) -> ({DT})
      scf.yield %a1, %at1 : {DT}
    }}{stated}{at}
    %p:4 = scf.for %i = %c0 to %cn step %c1
        iter_args(%a0 = %o#0, %at0 = %o#1, %b0 = %b, %bt0 = %bt) -> ({DT}, {DT}) {{
      %s:2 = pulse.sync %a0, %b0 : {SYNC}
      %a1, %at1 = pulse.call @x(%amp, %s#0, %at0) : (f64, {DT}) -> ({DT})
      %b1, %bt1 = pulse.call @y(%amp, %s#1, %bt0) : (f64, {DT}) -> ({DT})
      scf.yield %a1, %at1, %b1, %bt1 : {DT}, {DT}
    }}{at}
    return
  }}
}}"""


@pytest.mark.parametrize("policy", POLICIES)
def test_a_loop_that_states_its_period_keeps_it_and_the_next_loop_does_not(plain, system, policy):
    # x of 32 is padded to the 48 the first loop states; the second loop,
    # which states none, tightens to 32 as a fresh load places it.
    program = load(system, two_loops(first=48), policy)
    swapped = program.rebind_definitions({"x": gate("x", 32)})
    assert_same(swapped, load(with_definitions(plain, x=32), two_loops(first=48), policy))
    assert x_starts(swapped)[1] - x_starts(swapped)[0] == 48
    assert_same(swapped.rebind_definitions({"x": gate("x", 40)}), program)
    with pytest.raises(CompilationError) as raised:
        program.rebind_definitions({"x": gate("x", 56)})
    assert str(raised.value) == (
        'rebind_definitions(): the loop at loc("-":9:12) states a period of 48 cycles, and '
        "one round of it needs 56 with the new 'x' (8 more); raise its period or shorten "
        "the round"
    )


@pytest.mark.each_value
@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize("first", [None, 48], ids=["derived", "stated"])
def test_two_loops_at_one_source_place_are_two_loops(plain, system, policy, first):
    # Two loops written by one helper carry one location. They were once
    # read as one loop, its derived period held on both.
    text = two_loops(first=first, place='"k.py":5:4')
    program = load(system, text, policy)
    swapped = program.rebind_definitions({"x": gate("x", 32)})
    assert_same(swapped, load(with_definitions(plain, x=32), text, policy))
    assert_same(swapped.rebind_definitions({"x": gate("x", 40)}), program)


G16 = f"""module {{
  func.func @g16(%q: !pulse.qudit) {TIMED} {{
    %n = arith.constant 16 : i64
    %a = arith.constant 0.5 : f64
    %zero = arith.constant 0.0 : f64
    %d, %t = pulse.get_drive_line %q : (!pulse.qudit) -> ({DT})
    %w = pulse.square %n, %a, %zero : i64, f64, f64 -> !pulse.waveform
    %d1, %t1 = pulse.drive %d, %w, %t <{{duration_cycles = 16 : i64, start_cycles = 0 : i64}}>
        : !pulse.drive_line, !pulse.waveform, !pulse.tone -> {DT}
    return
  }}
}}"""


def _drives_as_g16_calls(text: str) -> tuple[str, int]:
    """*text*, scheduled as written and unscheduled, with every drive a call
    of g16, and how many drives it had."""
    text = text.replace("schedule_state<placed>", "schedule_state<timed>")
    return re.subn(
        rf"= pulse\.drive (%[\w#]+), %[\w#]+, (%[\w#]+) : "
        rf"!pulse\.drive_line, !pulse\.waveform, !pulse\.tone -> {re.escape(DT)}",
        rf"= pulse.call @g16(\1, \2) : ({DT}) -> ({DT})",
        unscheduled(text),
    )


@pytest.mark.parametrize("policy", POLICIES)
def test_a_kept_loop_with_a_readout_a_host_call_and_a_measured_if_takes_a_longer_gate(
    plain, policy
):
    # The shape of a round of error correction: rounds of a drive, a
    # readout, a host call and a measured if, its lines repeating at periods
    # of their own (16 and 100). Every drive is a call of g16; a g16 of 24
    # cycles was once refused for want of a stated period.
    machine = _links()
    lowered = pulse.compile(
        measured_rounds, quantum_system=plain, control_system=machine, schedule=policy
    ).lower(plain.qudits[0], plain.qudits[2])
    text, order = module_of(lowered, "host")
    text, calls = _drives_as_g16_calls(text)
    assert calls
    g24 = G16.replace("16 : i64", "24 : i64")

    def load_with(g16: str):
        system = with_block(plain, {"g16": g16})
        return pulse.load(
            text,
            entry="main",
            qudits=[system.qudits[i] for i in order],
            control_system=machine,
            schedule=policy,
        )

    program = load_with(G16)
    # A g16 of the same timing at another amplitude, twice (the second keeps
    # every call where the first placed it).
    for amplitude in ("0.25", "0.125"):
        louder = G16.replace("arith.constant 0.5 : f64", f"arith.constant {amplitude} : f64")
        assert_same(program.rebind_definitions({"g16": louder}), load_with(louder))
    swapped = program.rebind_definitions({"g16": g24})
    assert_same(swapped, load_with(g24))
    assert [str(c) for c in swapped.classical_report()] == [
        str(c) for c in load_with(g24).classical_report()
    ]
    assert_same(swapped.rebind_definitions({"g16": G16}), program)


@pytest.mark.parametrize("policy", POLICIES)
def test_a_round_longer_than_the_period_a_loop_states_is_refused_naming_the_loop(system, policy):
    program = load(system, shot(period=72), policy)
    with pytest.raises(CompilationError) as raised:
        program.rebind_definitions({"x": gate("x", 88)})
    assert str(raised.value) == (
        'rebind_definitions(): the loop at loc("-":9:12) states a period of 72 cycles, and '
        "one round of it needs 88 with the new 'x' (16 more); raise its period or shorten "
        "the round"
    )


# ── What the program keeps ──────────────────────────────────────────────────


@pytest.mark.parametrize("policy", POLICIES)
def test_a_loaded_program_keeps_its_values(plain, system, policy):
    program = load(system, shot(period=72, values=True), policy, values={"amplitude": 0.25})
    stronger = program.rebind({"amplitude": 0.3})
    swapped = stronger.rebind_definitions({"x": gate("x", 64)})
    fresh = load(
        with_definitions(plain, x=64),
        shot(period=72, values=True),
        policy,
        values={"amplitude": 0.3},
    )
    assert swapped.arguments == fresh.arguments == (0.3,)
    assert_same(swapped, fresh)
    assert swapped.rebind({"amplitude": 0.25}).arguments == (0.25,)


@pytest.mark.parametrize("policy", POLICIES)
def test_a_pickled_program_swaps_a_definition(plain, system, policy):
    program = pickle.loads(pickle.dumps(load(system, shot(period=72), policy)))
    swapped = pickle.loads(pickle.dumps(program.rebind_definitions({"x": gate("x", 64)})))
    assert_same(swapped, load(with_definitions(plain, x=64), shot(period=72), policy))
    assert_same(swapped.rebind_definitions({"x": gate("x", 40)}), program)


@pytest.mark.parametrize("policy", POLICIES)
def test_a_function_the_module_holds_is_not_swapped(plain, policy):
    # load runs a module function of a definition's name only where it is
    # the function the definition makes; a new definition of x would not be
    # the module's x, so the swap is refused before anything is loaded.
    text = shot(period=72).replace("module {\n", "module {\n" + OWN_X, 1)
    only_y = with_block(plain, {"y": gate("y", 16)})
    program = load(only_y, text, policy)
    with pytest.raises(CompilationError) as raised:
        program.rebind_definitions({"x": gate("x", 64)})
    assert str(raised.value) == (
        "rebind_definitions(): the module holds its own @x, which its calls run; a new "
        "definition of 'x' would be another function of that name: rename the module's "
        "function, or leave it out of the module to run the definition, and load the "
        "program again"
    )
    # y, a definition of the system, is swapped.
    swapped = program.rebind_definitions({"y": gate("y", 24)})
    assert [e.duration_cycles for e in swapped.schedule if e.line == 1] == [24] * 4


# ── A swap of the same timing ───────────────────────────────────────────────


class _Schedules(list):
    """The count of a test's schedules (``[n]``), and how many MLIR contexts
    had been retired when the test began: for compiles (``contexts``) and
    for the modules loads read (``load_contexts``). A pool's first context
    retires none, so a test that makes it still counts a swap exactly."""

    def __init__(self, counts: list[int]) -> None:
        super().__init__(counts)
        self.contexts = native.shared_context_stats()[3]
        self.load_contexts = native.shared_load_context_stats()[3]


@pytest.fixture
def schedules(monkeypatch) -> Iterator[list[int]]:
    """How many times load schedules a program: each time it places a
    function's calls it makes the builder's ``_NoTrace``, which a swap that
    keeps every call where it was does not."""
    made = _Schedules([0])

    class Counted(_load._NoTrace):
        def __init__(self) -> None:
            made[0] += 1

    monkeypatch.setattr(_load, "_NoTrace", Counted)
    yield made


def record(program):
    """What *program* keeps of its load: the record of a rebind of a length
    for a program given values, else the record rebind_definitions keeps."""
    generic = program.generic
    kept = getattr(generic, "_reload", None)
    return kept if kept is not None else generic._loaded_from


def swapped_by(
    schedules: list[int], program, definitions: dict[str, str], placed: int = 0, first: int = 1
):
    """``program.rebind_definitions(definitions)``, which schedules *placed*
    times; a swap that changes no definition gives the program itself and
    schedules nothing.

    Under a context budget below the default
    (``CUDAQ_PULSE_CONTEXT_MAX_MODULES``), or once a context has been retired
    since the test began, the swap may find its read of the module, or the
    placement it writes the module out of, in a retired context: it then
    reads the module again or places the program as its first swap did
    (*first* times), and gives what a fresh load gives all the same."""
    before = schedules[0]
    swapped = program.rebind_definitions(definitions)
    count = schedules[0] - before
    # A budget below the default retires contexts often enough that a read or
    # a placement made before this test may be in a retired one. Loads read
    # their modules into contexts of their own pool: once it retires one, a
    # swap of any program of the test reads its module again and drops the
    # placements the programs made from it share.
    retired = (
        native.shared_context_budget()[0] < DEFAULT_CONTEXT_MODULES
        or native.shared_context_stats()[3] > getattr(schedules, "contexts", -1)
        or native.shared_load_context_stats()[3] > getattr(schedules, "load_contexts", -1)
    )
    if swapped is program:
        assert count == 0
    elif retired:
        assert count in (placed, first), (count, placed, first)
    else:
        assert count == placed
    return swapped


def shaped(plain, x: float = 0.0, y: float = 0.0, x_cycles: int = 40):
    """The quantum system with x (of *x_cycles*) and y of the shapes *x*
    and *y*."""
    return with_block(plain, {"x": gate("x", x_cycles, x), "y": gate("y", 16, y)})


def longest_program(duration: int):
    """A controller of both qudits' lines whose programs last at most
    *duration* ns: the module lists it (pulse.program_limits)."""
    return pulse.ControlSystem(
        controllers=[
            pulse.Controller(
                drive_lines=[0, 1], readout_lines=[0, 1], max_program_duration=duration
            )
        ]
    )


@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize("text", ["free", "synced", "period", "two_loops"])
@pytest.mark.parametrize("limited", [False, True], ids=["unlimited", "longest_program"])
def test_a_swap_of_the_same_timing_equals_a_fresh_load_and_schedules_nothing(
    plain, system, policy, text, limited, schedules
):
    module = {
        "free": shot(),
        "synced": shot(synced=True),
        "period": shot(period=72),
        "two_loops": two_loops(first=48),
    }[text]
    options = {"control_system": longest_program(5_000)} if limited else {}
    program = load(system, module, policy, **options)
    # The first swap of a program reads its module and schedules it once.
    # The fresh loads first: a load may retire the context the program's
    # read is in, which the next swap then reads again and schedules.
    shapes = (0.2, 0.3, 0.0)
    fresh = {shape: load(shaped(plain, x=shape), module, policy, **options) for shape in shapes}
    both = load(shaped(plain, x=0.4, y=0.5), module, policy, **options)
    first_fresh = load(shaped(plain, x=0.1), module, policy, **options)
    first = swapped_by(schedules, program, {"x": gate("x", 40, 0.1)}, placed=1)
    swapped = {}
    for shape in shapes:
        swapped[shape] = swapped_by(schedules, program, {"x": gate("x", 40, shape)})
        # A swap of a swap, and a swap of both gates.
        again = swapped_by(
            schedules, swapped[shape], {"x": gate("x", 40, 0.4), "y": gate("y", 16, 0.5)}
        )
        assert_same(again, both)
    assert_same(first, first_fresh)
    for shape in shapes:
        assert_same(swapped[shape], fresh[shape])
        assert (swapped[shape].mlir() != program.mlir()) == bool(shape)
    assert swapped[0.0] is program


@pytest.mark.parametrize("policy", POLICIES)
def test_a_swap_that_changes_a_length_after_one_that_does_not_equals_a_fresh_load(
    plain, system, policy, schedules
):
    program = load(system, shot(period=72), policy)
    swapped_by(schedules, program, {"x": gate("x", 40, 0.1)}, placed=1)
    same = swapped_by(schedules, program, {"x": gate("x", 40, 0.2)})
    longer = swapped_by(schedules, same, {"x": gate("x", 64, 0.2)}, placed=1)
    assert_same(longer, load(shaped(plain, x=0.2, x_cycles=64), shot(period=72), policy))
    # The longer program's swaps of the same timing keep its calls.
    swapped_by(schedules, longer, {"x": gate("x", 64, 0.3)})
    shaped_again = swapped_by(schedules, longer, {"x": gate("x", 64, 0.4)})
    assert_same(shaped_again, load(shaped(plain, x=0.4, x_cycles=64), shot(period=72), policy))


@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize("clock_ghz", [None, 1.0], ids=["one_clock", "1ghz"])
def test_on_two_controllers_a_swap_of_the_same_timing_equals_a_fresh_load(
    plain, system, policy, clock_ghz, schedules
):
    machine = two_controllers(clock_ghz)
    program = load(system, shot(synced=True), policy, control_system=machine)
    swapped_by(schedules, program, {"y": gate("y", 16, 0.1)}, placed=1)
    swapped = swapped_by(schedules, program, {"y": gate("y", 16, 0.2)})
    fresh = load(shaped(plain, y=0.2), shot(synced=True), policy, control_system=machine)
    assert events(swapped) == events(fresh)
    assert swapped.mlir() == fresh.mlir()
    for controller in (0, 1):
        assert swapped.export_to_controller(controller=controller) == fresh.export_to_controller(
            controller=controller
        )


@pytest.mark.parametrize("policy", POLICIES)
def test_a_swap_of_the_same_timing_keeps_the_values_and_their_rebinds(plain, system, policy):
    program = load(system, shot(period=72, values=True), policy, values={"amplitude": 0.25})
    program.rebind_definitions({"x": gate("x", 40, 0.1)})
    swapped = program.rebind({"amplitude": 0.3}).rebind_definitions({"x": gate("x", 40, 0.2)})
    fresh = load(
        shaped(plain, x=0.2), shot(period=72, values=True), policy, values={"amplitude": 0.3}
    )
    assert swapped.arguments == fresh.arguments == (0.3,)
    assert_same(swapped, fresh)
    assert_same(swapped.rebind({"amplitude": 0.25}), fresh.rebind({"amplitude": 0.25}))


WAIT = f"""module {{
  func.func @w(%cycles: i64, %q: !pulse.qudit) {TIMED} {{
    %len = pulse.duration_from_int %cycles : (i64) -> !pulse.duration
    %d, %t = pulse.get_drive_line %q : (!pulse.qudit) -> ({DT})
    %d1 = pulse.wait %d, %len <{{duration_cycles = 16 : i64, start_cycles = 0 : i64}}>
        : (!pulse.drive_line, !pulse.duration) -> !pulse.drive_line
    return
  }}
}}"""


def waited() -> str:
    """A wait of the length ``cycles`` (a value), then x, on qudit 0."""
    return f"""module attributes {{pulse.param_names = ["cycles", "amplitude"]}} {{
  func.func @shot(%n: i64, %amp: f64, %qa: !pulse.qudit) {{
    %a, %at = pulse.get_drive_line %qa : (!pulse.qudit) -> ({DT})
    %a1, %at1 = pulse.call @w(%n, %a, %at) : (i64, {DT}) -> ({DT})
    %a2, %at2 = pulse.call @x(%amp, %a1, %at1) : (f64, {DT}) -> ({DT})
    return
  }}
}}"""


@pytest.mark.parametrize("policy", POLICIES)
def test_a_swap_beside_a_call_of_a_length_value_and_a_rebind_of_that_length(plain, policy):
    # A call that passes a value that sets a length runs a copy of its
    # function; a swap of another gate keeps it, and a rebind of the length
    # after a swap keeps the new definition.
    def system_of(shape: float):
        return with_block(plain, {"w": WAIT, "x": gate("x", 40, shape)})

    def load_with(system, cycles: int):
        return pulse.load(
            waited(),
            entry="shot",
            qudits=system.qudits[:1],
            schedule=policy,
            values={"cycles": cycles, "amplitude": 0.25},
        )

    program = load_with(system_of(0.0), 24)
    program.rebind_definitions({"x": gate("x", 40, 0.1)})
    swapped = program.rebind_definitions({"x": gate("x", 40, 0.2)})
    assert_same(swapped, load_with(system_of(0.2), 24))
    assert starts(swapped, 0)[-1] == 24
    longer = swapped.rebind({"cycles": 32})
    assert_same(longer, load_with(system_of(0.2), 32))
    assert_same(longer.rebind_definitions({"x": gate("x", 40, 0.3)}), load_with(system_of(0.3), 32))
    # A sweep of the length keeps the schedules of the latest few lengths.
    for cycles in range(40, 120, 8):
        swapped = swapped.rebind({"cycles": cycles})
    assert len(record(swapped).state.kept) == _load._KEPT
    assert_same(swapped, load_with(system_of(0.2), 112))


@pytest.mark.parametrize("policy", ["asap", "alap"])
def test_a_program_placed_by_the_limits_policy_swaps_without_scheduling(
    plain, system, policy, schedules
):
    # asap or alap places past one drive at a time, and load places the
    # program by rcp or alap_rcp: a swap of the same timing keeps that
    # schedule, and the program says the policy a fresh load says.
    machine = pulse.ControlSystem(max_concurrent_drives=1)
    program = load(system, shot(), policy, control_system=machine)
    assert program.options.schedule == ("alap_rcp" if policy == "alap" else "rcp")
    fresh = {
        shape: load(shaped(plain, x=shape), shot(), policy, control_system=machine)
        for shape in (0.1, 0.2, 0.3)
    }
    # The first swap reads the module and schedules by both policies.
    swapped_by(schedules, program, {"x": gate("x", 40, 0.1)}, placed=2)
    for shape in (0.2, 0.3):
        swapped = swapped_by(schedules, program, {"x": gate("x", 40, shape)}, first=2)
        assert_same(swapped, fresh[shape])
        assert swapped.options.schedule == fresh[shape].options.schedule
        # Its rebinds and swaps load as the program was loaded: by the
        # policy it was given, which a longer x may keep to.
        assert record(swapped).args[6] == policy
    longer = swapped.rebind_definitions({"x": gate("x", 64, 0.3)})
    assert_same(
        longer, load(shaped(plain, x=0.3, x_cycles=64), shot(), policy, control_system=machine)
    )


def test_programs_of_one_swap_rebind_and_swap_from_many_threads(plain):
    # Every program a swap gives, and every program their rebinds give,
    # shares what the swap keeps: many threads rebinding lengths and
    # swapping at once keep the latest few, and raise nothing.
    system = with_block(plain, {"w": WAIT, "x": gate("x", 40)})
    program = pulse.load(
        waited(),
        entry="shot",
        qudits=system.qudits[:1],
        schedule="asap",
        values={"cycles": 24, "amplitude": 0.25},
    )
    program.rebind_definitions({"x": gate("x", 40, 0.1)})
    failures: list[BaseException] = []

    def work(k: int) -> None:
        for i in range(30):
            cycles = 16 + 8 * ((7 * k + i) % 12)
            try:
                program.rebind({"cycles": cycles}).rebind_definitions(
                    {"x": gate("x", 40, 0.01 * (i % 5))}
                )
            except BaseException as error:  # noqa: BLE001
                failures.append(error)

    interval = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)
    try:
        threads = [threading.Thread(target=work, args=(k,)) for k in range(16)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
    finally:
        sys.setswitchinterval(interval)
    assert failures == []
    assert len(record(program).state.kept) <= _load._KEPT


# ── A flux CZ: a definition that holds coupling lines ───────────────────────


def _cz(shape: float = 0.0, cycles: int = 24) -> str:
    """The flux CZ of the coupling-line definitions' tests, *cycles* long,
    its coupler pulse scaled by 1 + *shape* and qudit a's phase correction
    moved by *shape*: what it plays changes, not when."""
    from tests.test_load_coupling_definitions import cz_text

    text = cz_text(str(cycles)).replace("duration_cycles = 24", f"duration_cycles = {cycles}")
    if not shape:
        return text
    return (
        text.replace(
            "    %z = arith.constant 0.0 : f64\n",
            "    %z = arith.constant 0.0 : f64\n"
            f"    %by = arith.constant {1 + shape!r} : f64\n"
            "    %scaled = arith.mulf %coupler, %by : f64\n"
            f"    %off = arith.constant {shape!r} : f64\n",
        )
        .replace("%coupler, %z :", "%scaled, %z :")
        .replace(
            "    %na = arith.negf %rz_a : f64\n",
            "    %nr = arith.negf %rz_a : f64\n    %na = arith.addf %nr, %off : f64\n",
        )
    )


@pytest.mark.each_value
@pytest.mark.parametrize("machine", ["undelayed", "coupler_delayed", "all_delayed", "own_timestep"])
@pytest.mark.parametrize("policy", ["asap", "rcp"])
def test_a_reshaped_flux_cz_equals_a_fresh_load(machine, policy, schedules):
    # The CZ's coupler pulse and a phase correction change, then its length.
    # Without delays a swap of the same timing schedules nothing; where a
    # line the CZ plays on has a delay, the call runs the passes' copy of the
    # CZ moved by the delays, and each swap schedules again.
    from tests import test_load_coupling_definitions as flux

    control = flux.control_system(**flux.MACHINES[machine])

    def load_with(cz: str):
        system = flux.quantum_system(control, {"x": flux.X, "cz": cz})
        return pulse.load(
            flux.calling(),
            entry="main",
            qudits=list(system.qudits),
            control_system=control,
            schedule=policy,
            values=flux.VALUES,
        )

    def same(program, fresh) -> None:
        # A program that holds a coupling line has no export.
        assert flux.seen(program) == flux.seen(fresh)
        assert events(program) == events(fresh)
        assert program.mlir() == fresh.mlir()
        assert program.fine_delays == fresh.fine_delays

    fresh = {shape: load_with(_cz(shape)) for shape in (0.5, 0.75)}
    longer = load_with(_cz(0.5, 32))
    program = load_with(_cz())
    delayed = machine != "undelayed"
    swapped_by(schedules, program, {"cz": _cz(0.25)}, placed=1)
    for shape in (0.5, 0.75):
        swapped = swapped_by(schedules, program, {"cz": _cz(shape)}, placed=int(delayed))
        same(swapped, fresh[shape])
        assert swapped.mlir() != program.mlir()
    same(swapped.rebind_definitions({"cz": _cz(0.5, 32)}), longer)
    same(swapped.rebind_definitions({"cz": _cz()}), program)


def test_a_flux_cz_as_written_is_refused():
    from tests import test_load_coupling_definitions as flux

    program = flux.loaded(flux.control_system(), None, flux.calling(starts=True))
    with pytest.raises(CompilationError, match="were placed by the module"):
        program.rebind_definitions({"cz": _cz(0.25)})


# ── Refusals ────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("policy", POLICIES)
def test_what_it_refuses(system, policy):
    program = load(system, shot(period=72), policy)
    with pytest.raises(InvalidTypeError, match=r"name to its Pulse MLIR text, got list"):
        program.rebind_definitions([("x", gate("x", 64))])  # type: ignore[arg-type]
    with pytest.raises(InvalidTypeError, match=r"got int 1: str"):
        program.rebind_definitions({1: gate("x", 64)})  # type: ignore[dict-item]
    with pytest.raises(InvalidValueError) as raised:
        program.rebind_definitions({"z": gate("z", 64)})
    assert str(raised.value) == (
        "rebind_definitions(): the program calls no definition named 'z'; it calls 'x' and 'y'"
    )
    with pytest.raises(CompilationError, match=r"^rebind_definitions\(\): the new definition"):
        program.rebind_definitions({"x": "module {"})
    takes_two = gate("x", 64).replace("(%amp: f64, ", "(%amp: f64, %beta: f64, ")
    with pytest.raises(CompilationError):
        program.rebind_definitions({"x": takes_two})


def test_a_program_whose_module_came_scheduled_is_refused(system):
    placed = f"""module {{
{OWN_X}  func.func @shot(%q: !pulse.qudit) {TIMED} {{
    %amp = arith.constant 0.25 : f64
    %a, %at = pulse.get_drive_line %q : (!pulse.qudit) -> ({DT})
    %a1, %at1 = pulse.call @x(%amp, %a, %at)
        <{{duration_cycles = 40 : i64, start_cycles = 0 : i64}}> : (f64, {DT}) -> ({DT})
    return
  }}
}}"""
    program = pulse.load(placed, entry="shot", qudits=system.qudits[:1])
    with pytest.raises(CompilationError) as raised:
        program.rebind_definitions({"x": gate("x", 64)})
    assert str(raised.value) == (
        "rebind_definitions(): the calls of shot were placed by the module (pulse.load "
        "without schedule=); Pulse places calls again only in a program it placed: load the "
        "function with schedule="
    )
    # With values too.
    valued = (
        placed.replace("module {", 'module attributes {pulse.param_names = ["amplitude"]} {', 1)
        .replace("@shot(%q: !pulse.qudit)", "@shot(%amp: f64, %q: !pulse.qudit)")
        .replace("    %amp = arith.constant 0.25 : f64\n", "")
    )
    program = pulse.load(valued, entry="shot", qudits=system.qudits[:1], values={"amplitude": 0.25})
    with pytest.raises(CompilationError, match="the calls of shot were placed by the module"):
        program.rebind_definitions({"x": gate("x", 64)})


@pytest.mark.parametrize("policy", POLICIES)
def test_a_program_that_holds_no_call_says_so(system, policy):
    drives = f"""module {{
  func.func @shot(%q: !pulse.qudit) {{
    %amp = arith.constant 0.25 : f64
    %n = arith.constant 16 : i64
    %z = arith.constant 0.0 : f64
    %a, %at = pulse.get_drive_line %q : (!pulse.qudit) -> ({DT})
    %w = pulse.square %n, %amp, %z : i64, f64, f64 -> !pulse.waveform
    %a1, %at1 = pulse.drive %a, %w, %at : !pulse.drive_line, !pulse.waveform, !pulse.tone -> {DT}
    return
  }}
}}"""
    said = "rebind_definitions(): the program calls no definition named 'x': it holds no call"
    scheduled = pulse.load(drives, entry="shot", qudits=system.qudits[:1], schedule=policy)
    with pytest.raises(InvalidValueError) as raised:
        scheduled.rebind_definitions({"x": gate("x", 64)})
    assert str(raised.value) == said
    assert scheduled.rebind_definitions({}) is scheduled
    # As written, with no value and with one: not "placed by the module".
    as_written = drives.replace(
        "%a1, %at1 = pulse.drive %a, %w, %at :",
        "%a1, %at1 = pulse.drive %a, %w, %at <{duration_cycles = 16 : i64, start_cycles = 0 : "
        "i64}> :",
    ).replace("@shot(%q: !pulse.qudit) {", f"@shot(%q: !pulse.qudit) {TIMED} {{")
    valued = (
        as_written.replace("module {", 'module attributes {pulse.param_names = ["amplitude"]} {', 1)
        .replace("@shot(%q: !pulse.qudit)", "@shot(%amp: f64, %q: !pulse.qudit)")
        .replace("    %amp = arith.constant 0.25 : f64\n", "")
    )
    for program in (
        pulse.load(as_written, entry="shot", qudits=system.qudits[:1]),
        pulse.load(valued, entry="shot", qudits=system.qudits[:1], values={"amplitude": 0.25}),
    ):
        with pytest.raises(InvalidValueError) as raised:
            program.rebind_definitions({"x": gate("x", 64)})
        assert str(raised.value) == said
        # Nothing to swap: the program itself.
        assert program.rebind_definitions({}) is program


@pytest.mark.parametrize("policy", POLICIES)
def test_a_compiled_kernel_is_refused(plain, policy):
    @pulse.kernel
    def one(q):
        drive(get_drive_line(q), square(40, 0.25))

    program = pulse.compile(one, quantum_system=plain, schedule=policy).lower(plain.qudits[0])
    with pytest.raises(UnsupportedError, match=r"a compiled kernel writes the kernels it calls"):
        program.rebind_definitions({"x": gate("x", 64)})


# ── Scale ───────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("policy", POLICIES)
def test_a_loop_of_1e8_rounds_swaps_a_definition_with_the_work_of_one_round(
    system, policy, monkeypatch
):
    # The work of one swap, at the default context budget: under a small one
    # nearly every swap reads its module again, which this does not measure.
    monkeypatch.delenv("CUDAQ_PULSE_CONTEXT_MAX_MODULES", raising=False)
    # The Python work is counted and the native work timed: both stay as they
    # are from 100 rounds to 1e8, for swaps that change x's length (the
    # schedule) and swaps that do not (the calls written out where they
    # were); the events are counted from the loop, and x after the loop
    # follows the last round.
    runs, work, sames, same_work = {}, {}, {}, {}
    for rounds in (100, 10**8):
        program = load(system, shot(rounds=rounds, period=72), policy)

        lengths = itertools.cycle([gate("x", 64), gate("x", 56)])
        shapes = itertools.cycle([gate("x", 40, 0.1), gate("x", 40, 0.2)])

        def run(program=program, lengths=lengths):
            return program.rebind_definitions({"x": next(lengths)})

        def same(program=program, shapes=shapes):
            return program.rebind_definitions({"x": next(shapes)})

        # Each counted after a first swap, which reads the module, and the
        # least of three: a swap after a load retired the context of the
        # program's read reads it again.
        run()
        runs[rounds], work[rounds] = run, min(bytecodes(run) for _ in range(3))
        same()
        sames[rounds], same_work[rounds] = same, min(bytecodes(same) for _ in range(3))
        swapped = program.rebind_definitions({"x": gate("x", 64)})
        assert swapped.metrics.op_count == 2 * rounds + 2
        # x after the loop, one of the last two events, follows the last
        # round's x, which starts a stated period after the round before.
        (after,) = [e for e in last_two(swapped) if e.line == 0]
        assert after.start_cycles == 72 * (rounds - 1) + 64, after
        assert [e for e in last_two(program) if e.line == 0][0].start_cycles == (
            72 * (rounds - 1) + 40
        )
        assert same().metrics.op_count == 2 * rounds + 2
    # The same work, to the few instructions by which the state the process
    # left (a context retired, a cache filled) moves a swap.
    assert abs(work[10**8] - work[100]) <= 16, work
    assert abs(same_work[10**8] - same_work[100]) <= 16, same_work
    timings = native_seconds_each(runs)
    assert timings[10**8] < 3 * timings[100] + 0.002, timings
    timings = native_seconds_each(sames, methods=("schedule", "swap_placed"))
    assert timings[10**8] < 3 * timings[100] + 0.002, timings


def test_the_swaps_hold_where_a_context_keeps_few_modules():
    """The swaps of the same timing, here at a context of 3 modules: most of
    their reads are retired, so the swaps read their modules again."""
    root = Path(__file__).resolve().parents[1]
    chosen = (
        "test_a_swap_of_the_same_timing_equals_a_fresh_load_and_schedules_nothing and asap"
        " or test_a_program_placed_by_the_limits_policy_swaps_without_scheduling"
    )
    run = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            __file__,
            "-q",
            "-p",
            "no:cacheprovider",
            "--level",
            "2",
            "-k",
            chosen,
        ],
        cwd=root,
        # Not CI's PYTEST_ADDOPTS: its -n would start a worker per CPU for
        # these few tests.
        env={
            **{k: v for k, v in os.environ.items() if k != "PYTEST_ADDOPTS"},
            "CUDAQ_PULSE_CONTEXT_MAX_MODULES": "3",
        },
        capture_output=True,
        text=True,
    )
    assert run.returncode == 0, run.stdout[-4000:] + run.stderr[-2000:]
    assert re.search(r"\b10 passed\b", run.stdout), run.stdout[-2000:]


@pytest.mark.parametrize("form", ["custom", "generic"])
def test_a_definition_with_a_sync_of_one_line_loads_as_the_one_without(plain, system, form):
    # A system file's definitions are read as pulse.load reads a program: a
    # sync of one line, in either form, is erased as it is read.
    one = {
        "custom": "%ds = pulse.sync %d : !pulse.drive_line -> !pulse.drive_line",
        "generic": '%ds = "pulse.sync"(%d) : (!pulse.drive_line) -> !pulse.drive_line',
    }[form]
    synced = (
        gate("x", 40)
        .replace("    %w = pulse.square", f"    {one}\n    %w = pulse.square", 1)
        .replace("pulse.drive %d, %w", "pulse.drive %ds, %w", 1)
    )
    with_sync = with_block(plain, {"x": synced, "y": gate("y", 16)})
    for policy in POLICIES:
        assert_same(load(with_sync, shot(), policy), load(system, shot(), policy))
