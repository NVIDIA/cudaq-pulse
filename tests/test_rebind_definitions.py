# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``ScheduledKernel.rebind_definitions``: a program loaded with ``schedule=``
with some of its gates running new definitions, its calls placed again.

The result is the program a fresh ``pulse.load`` gives with the new
definitions in the quantum system's ``"calibrations"`` block: the same
events, export and text, under every policy. A loop that states its period
keeps it; a loop whose operations all repeated at one period keeps that one,
padded or refused naming the loop; a loop whose operations repeated at
periods of their own is refused where the swap would change them. The shot
is rounds of ``x`` (40 cycles) on qudit 0 and ``y`` (16) on qudit 1, then
each once more; ``synced`` ties the two lines at the start of each round."""

from __future__ import annotations

import pickle

import cudaq_pulse as pulse
import pytest
from cudaq_pulse import CompilationError, InvalidTypeError, InvalidValueError, UnsupportedError
from cudaq_pulse.ops import drive, get_drive_line, square

from tests._work import bytecodes, native_seconds_each

POLICIES = ("asap", "alap", "rcp", "alap_rcp")
TIMED = "attributes {pulse.schedule_state = #pulse.schedule_state<timed>}"
DT = "!pulse.drive_line, !pulse.tone"
SYNC = "!pulse.drive_line, !pulse.drive_line -> !pulse.drive_line, !pulse.drive_line"


def gate(name: str, cycles: int) -> str:
    """A definition: one drive of *cycles* on its qudit, at the amplitude it takes."""
    return f"""module {{
  func.func @{name}(%amp: f64, %q: !pulse.qudit) {TIMED} {{
    %n = arith.constant {cycles} : i64
    %zero = arith.constant 0.0 : f64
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


def x_starts(program) -> list[int]:
    return [e.start_cycles for e in program.schedule if e.line == 0]


# ── The result is a fresh load's ────────────────────────────────────────────


@pytest.mark.parametrize("policy", POLICIES)
def test_it_equals_a_fresh_load_with_the_new_definitions(plain, system, policy):
    program = load(system, shot(period=72), policy)
    before = events(program)
    swapped = program.rebind_definitions({"x": gate("x", 64)})
    assert_same(swapped, load(with_definitions(plain, x=64), shot(period=72), policy))
    # The rounds keep their 72 cycles; the program it was called on is unchanged.
    assert x_starts(swapped) == ([0, 72, 144, 216] if "alap" not in policy else [8, 80, 152, 216])
    assert events(program) == before
    assert swapped.options.schedule == program.options.schedule


@pytest.mark.parametrize("policy", ["asap", "rcp"])
def test_a_swap_that_leaves_a_loops_period_as_it_was_equals_a_fresh_load(plain, system, policy):
    # y of 24 cycles still fits the 40 of x in each synced round.
    program = load(system, shot(synced=True), policy)
    swapped = program.rebind_definitions({"y": gate("y", 24)})
    assert_same(swapped, load(with_definitions(plain, y=24), shot(synced=True), policy))
    assert x_starts(swapped) == x_starts(program) == [0, 40, 80, 120]


def test_a_swap_and_back_gives_the_program_again(system):
    program = load(system, shot(period=72), "alap")
    again = program.rebind_definitions({"x": gate("x", 64)}).rebind_definitions(
        {"x": gate("x", 40)}
    )
    assert_same(again, program)


def test_no_definition_gives_the_program_itself(system):
    program = load(system, shot(period=72))
    assert program.rebind_definitions({}) is program


# ── Loop periods ────────────────────────────────────────────────────────────


def test_a_loop_keeps_the_one_period_it_had_padded(plain, system):
    # x of 32 cycles would repeat every 32; the loop keeps its 40, as if it
    # stated it, and the lines leave it at 120 as before.
    program = load(system, shot(synced=True))
    swapped = program.rebind_definitions({"x": gate("x", 32)})
    assert x_starts(swapped) == x_starts(program) == [0, 40, 80, 120]
    assert "} {pulse.period_cycles = 40 : i64}" in swapped.mlir()
    assert_same(swapped, load(with_definitions(plain, x=32), shot(synced=True, period=40)))


def test_a_round_longer_than_the_period_a_loop_keeps_is_refused_naming_the_loop(system):
    program = load(system, shot(synced=True))
    with pytest.raises(CompilationError) as raised:
        program.rebind_definitions({"x": gate("x", 64)})
    assert str(raised.value) == (
        'rebind_definitions(): the loop at loc("-":9:12) keeps the period of 40 cycles it '
        "had, and one round of it needs 64 with the new 'x' (24 more); state a longer period "
        "on it (pulse.period_cycles) or load the program again"
    )


def test_a_period_kept_by_one_swap_is_kept_by_the_next(system):
    # x of 32 holds the loop to its 40; y of 24 still fits it, y of 48 does
    # not, and the refusal says the loop keeps the period, not that it states
    # one.
    padded = load(system, shot(synced=True)).rebind_definitions({"x": gate("x", 32)})
    assert x_starts(padded.rebind_definitions({"y": gate("y", 24)})) == [0, 40, 80, 120]
    with pytest.raises(CompilationError) as raised:
        padded.rebind_definitions({"y": gate("y", 48)})
    assert str(raised.value) == (
        'rebind_definitions(): the loop at loc("-":9:12) keeps the period of 40 cycles it '
        "had, and one round of it needs 48 with the new 'y' (8 more); state a longer period "
        "on it (pulse.period_cycles) or load the program again"
    )


@pytest.mark.parametrize("policy", POLICIES)
def test_a_loop_whose_operations_repeat_at_periods_of_their_own_is_refused(system, policy):
    program = load(system, shot(), policy)
    with pytest.raises(CompilationError) as raised:
        program.rebind_definitions({"x": gate("x", 64)})
    assert str(raised.value) == (
        'rebind_definitions(): the loop at loc("-":9:12) has operations 16 and 40 cycles '
        "apart from round to round, and with the new 'x' they would be 16 and 64; it has no "
        "one period to keep: state its period (pulse.period_cycles), or load the program again"
    )


def test_such_a_loop_takes_a_swap_that_leaves_its_periods_as_they_were(plain, system):
    program = load(system, shot())
    swapped = program.rebind_definitions({"x": gate("x", 40).replace("0.0 : f64", "0.5 : f64")})
    assert events(swapped) == events(program)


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


def test_a_loaded_program_keeps_its_values(plain, system):
    program = load(system, shot(period=72, values=True), values={"amplitude": 0.25})
    stronger = program.rebind({"amplitude": 0.3})
    swapped = stronger.rebind_definitions({"x": gate("x", 64)})
    fresh = load(
        with_definitions(plain, x=64), shot(period=72, values=True), values={"amplitude": 0.3}
    )
    assert swapped.arguments == fresh.arguments == (0.3,)
    assert_same(swapped, fresh)
    assert swapped.rebind({"amplitude": 0.25}).arguments == (0.25,)


def test_a_pickled_program_swaps_a_definition(plain, system):
    program = pickle.loads(pickle.dumps(load(system, shot(period=72), "rcp")))
    swapped = pickle.loads(pickle.dumps(program.rebind_definitions({"x": gate("x", 64)})))
    assert_same(swapped, load(with_definitions(plain, x=64), shot(period=72), "rcp"))
    assert_same(swapped.rebind_definitions({"x": gate("x", 40)}), program)


def test_a_function_the_module_holds_is_not_swapped(plain):
    # load runs a module function of a definition's name only where it is
    # the function the definition makes; a new definition of x would not be
    # the module's x, so the swap is refused before anything is loaded.
    text = shot(period=72).replace("module {\n", "module {\n" + OWN_X, 1)
    only_y = with_block(plain, {"y": gate("y", 16)})
    program = load(only_y, text)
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


# ── Refusals ────────────────────────────────────────────────────────────────


def test_what_it_refuses(system):
    program = load(system, shot(period=72))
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
    with pytest.raises(CompilationError) as raised:
        program.rebind_definitions({"x": takes_two})
    assert str(raised.value).startswith(
        "rebind_definitions(): shot calls @x with (f64, !pulse.drive_line, !pulse.tone) and "
        "takes (!pulse.drive_line, !pulse.tone) from it; its definition runs as @x."
    )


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


def test_a_compiled_kernel_is_refused(plain):
    @pulse.kernel
    def one(q):
        drive(get_drive_line(q), square(40, 0.25))

    program = pulse.compile(one, quantum_system=plain).lower(plain.qudits[0])
    with pytest.raises(UnsupportedError, match=r"a compiled kernel writes the kernels it calls"):
        program.rebind_definitions({"x": gate("x", 64)})


# ── Scale ───────────────────────────────────────────────────────────────────


def test_a_loop_of_1e8_rounds_swaps_a_definition_with_the_work_of_one_round(system):
    # The Python work is counted and the schedule, native, is timed: both
    # stay as they are from 100 rounds to 1e8, the events are counted from
    # the loop, and what follows the loop keeps its start.
    runs, work = {}, {}
    for rounds in (100, 10**8):
        program = load(system, shot(rounds=rounds, period=72))

        def run(program=program):
            return program.rebind_definitions({"x": gate("x", 64)})

        runs[rounds], work[rounds] = run, bytecodes(run)
        swapped = run()
        assert swapped.metrics.op_count == 2 * rounds + 2
        after = swapped.schedule[len(swapped.schedule) - 1]
        assert after.start_cycles == 72 * rounds, after
        assert after.start_cycles == program.schedule[len(program.schedule) - 1].start_cycles
    assert work[10**8] == work[100], work
    timings = native_seconds_each(runs)
    assert timings[10**8] < 3 * timings[100] + 0.002, timings
