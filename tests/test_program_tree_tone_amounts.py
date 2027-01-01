# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The amount of each tone change in the walk's tree.

A change of a tone's phase or frequency (``shift_phase``, ``set_phase``,
``shift_frequency``, ``set_frequency``) is a node of nine elements: the
eight of any timed node, then what it shifts the tone by or sets it to, in
rad or Hz, with the call's values bound; None where that is known only when
the program runs. With it a backend integrates a tone's frequency over any
interval from the tree alone: the last test rebuilds the export's phases so
on random programs.
"""

from __future__ import annotations

import importlib.util
import math
import random
from pathlib import Path
from typing import Any

import cudaq_pulse as pulse
import pytest
from cudaq_pulse import backends
from cudaq_pulse._native import _cudaq_pulse_native as native
from cudaq_pulse.backends._walk_native import read
from cudaq_pulse.ops import (
    drive,
    get_drive_line,
    get_readout_line,
    readout,
    set_frequency,
    set_phase,
    shift_frequency,
    shift_phase,
    square,
    sync,
    wait,
)

from tests._handles import Q
from tests.test_program_tree import _DRIVE, _T, _TIMED, _lowered, kept, values_of_an_answer

_CHANGES = ("shift_phase", "set_phase", "shift_frequency", "set_frequency")


class _Backend:
    name = "walk"


def _tree(scheduled: Any) -> Any:
    return backends._program_tree(_Backend(), scheduled)


def _changes(nodes: list[Any]) -> list[tuple[str, Any]]:
    """``(kind, amount)`` of every tone change of *nodes*, loops and arms
    included, in order."""
    out: list[tuple[str, Any]] = []
    for node in nodes:
        if node[0] == "for":
            out += _changes(node[2])
        elif node[0] == "if":
            out += _changes(node[1]) + _changes(node[2])
        elif node[0] in _CHANGES:
            assert len(node) == 9
            out.append((node[0], node[8]))
    return out


@pulse.kernel
def literal_bound_and_rebound(q, detuning: float, phase: float):
    d = get_drive_line(q)
    shift_frequency(d.tone, 1e6)
    hz = detuning
    hz = hz * 2
    shift_frequency(d.tone, hz)
    set_phase(d.tone, phase)
    drive(d, square(40, 0.1))
    shift_phase(d.tone, 0.25)
    wait(d, 16)
    set_frequency(d.tone, 5.01e9)
    drive(d, square(40, 0.1))


def test_literal_bound_and_rebound_amounts():
    """A literal is its number; a value the call binds is that value, also
    after the kernel rebinds its name to a number computed from it."""
    scheduled = literal_bound_and_rebound.lower(Q[0], 3e6, 0.7)
    assert _changes(_tree(scheduled)[1]) == [
        ("shift_frequency", 1e6),
        ("shift_frequency", 6e6),
        ("set_phase", 0.7),
        ("shift_phase", 0.25),
        ("set_frequency", 5.01e9),
    ]
    # Each call binds its own values.
    other = literal_bound_and_rebound.lower(Q[0], -1e6, 0.1)
    assert [amount for _, amount in _changes(_tree(other)[1])] == [1e6, -2e6, 0.1, 0.25, 5.01e9]


def test_a_read_without_the_values_leaves_bound_amounts_unknown():
    """``read(module).tree()`` of the module the schedule keeps, which takes
    the values as arguments, knows the literals only; given the values, it
    knows the rest."""
    scheduled = literal_bound_and_rebound.lower(Q[0], 3e6, 0.7)
    program = read(scheduled._module)
    assert [amount for _, amount in _changes(program.tree()[1])] == [1e6, None, None, 0.25, 5.01e9]
    assert [amount for _, amount in _changes(program.tree([3e6, 0.7])[1])] == [
        1e6,
        6e6,
        0.7,
        0.25,
        5.01e9,
    ]


@pulse.kernel
def shifts_in_rounds(q, rounds: int, step: float):
    d = get_drive_line(q)
    for _ in range(rounds):
        drive(d, square(40, 0.1))
        shift_frequency(d.tone, step)
        wait(d, 24)
        shift_frequency(d.tone, -step / 2)
        wait(d, 24)
    drive(d, square(40, 0.1))


def test_shifts_in_a_rolled_loop():
    """In a loop kept rolled, an amount computed from the call's values is
    the same number in every round, and known."""
    compiled = pulse.compile(shifts_in_rounds, unroll_threshold=0)
    _, nodes, _ = _tree(compiled.lower(Q[0], 4, 2e6))
    (loop,) = [node for node in nodes if node[0] == "for"]
    assert loop[1] == 4
    assert _changes(loop[2]) == [("shift_frequency", 2e6), ("shift_frequency", -1e6)]


@pulse.kernel
def carried_and_counted(q, step: float):
    d = get_drive_line(q)
    hz = 1e5
    for k in range(3):
        drive(d, square(40, 0.1))
        hz = hz + step
        shift_frequency(d.tone, hz)
        wait(d, 24)
        shift_phase(d.tone, k * 0.5)
        wait(d, 24)
    drive(d, square(40, 0.1))


def test_a_loop_whose_amounts_change_by_round_is_written_out_with_each_number():
    """A loop whose amount is carried from round to round, or counts its
    rounds, is written out: each round's change has its own number."""
    compiled = pulse.compile(carried_and_counted, unroll_threshold=0)
    _, nodes, _ = _tree(compiled.lower(Q[0], 2e6))
    assert not [node for node in nodes if node[0] == "for"]
    frequencies = [amount for kind, amount in _changes(nodes) if kind == "shift_frequency"]
    assert frequencies == pytest.approx([2.1e6, 4.1e6, 6.1e6])


def test_an_amount_carried_through_a_rolled_loop_is_none():
    """In a loop kept rolled that carries the amount from one round to the
    next, it differs by round: None. A number of the loop's own is known."""
    text = f"""
module {{
  func.func @shot(%q: !pulse.qudit) {{
    %d, %t = pulse.get_drive_line %q : (!pulse.qudit) -> ({_T})
    %n = arith.constant 40 : i64
    %amp = arith.constant 0.25 : f64
    %zero = arith.constant 0.0 : f64
    %w = pulse.square %n, %amp, %zero : i64, f64, f64 -> !pulse.waveform
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c3 = arith.constant 3 : index
    %first = arith.constant 1.0e5 : f64
    %out:3 = scf.for %i = %c0 to %c3 step %c1 iter_args(%l = %d, %lt = %t, %hz = %first)
        -> (!pulse.drive_line, !pulse.tone, f64) {{
      %l1, %lt1 = pulse.drive %l, %w, %lt : {_DRIVE} -> {_T}
      %lt2 = pulse.shift_frequency %lt1, %hz : !pulse.tone, f64 -> !pulse.tone
      %step = arith.constant 2.0e5 : f64
      %lt3 = pulse.shift_frequency %lt2, %step : !pulse.tone, f64 -> !pulse.tone
      %next = arith.addf %hz, %step : f64
      scf.yield %l1, %lt3, %next : !pulse.drive_line, !pulse.tone, f64
    }}
    return
  }}
}}
"""
    module = native.MLIRPipeline().parse_to_module(text)
    module.schedule("asap")
    _, nodes, _ = read(module).tree()
    (loop,) = [node for node in nodes if node[0] == "for"]
    assert _changes(loop[2]) == [("shift_frequency", None), ("shift_frequency", 2e5)]


def _detune_calls() -> str:
    """A module whose function ``detune`` shifts its tone by a number it
    computes and by its argument ``hz``, called twice."""
    return f"""
module {{
  func.func private @detune(%d: !pulse.drive_line, %t: !pulse.tone, %hz: f64) -> ({_T})
      attributes {{pulse.length_cycles = 40 : i64, {_TIMED}}} {{
    %n = arith.constant 40 : i64
    %amp = arith.constant 0.25 : f64
    %zero = arith.constant 0.0 : f64
    %two = arith.constant 2.0e6 : f64
    %half = arith.constant 0.5 : f64
    %fixed = arith.mulf %two, %half : f64
    %w = pulse.square %n, %amp, %zero : i64, f64, f64 -> !pulse.waveform
    %t0 = pulse.shift_frequency %t, %fixed <{{duration_cycles = 0 : i64, start_cycles = 0 : i64}}> :
          !pulse.tone, f64 -> !pulse.tone
    %t1 = pulse.shift_frequency %t0, %hz <{{duration_cycles = 0 : i64, start_cycles = 0 : i64}}> :
          !pulse.tone, f64 -> !pulse.tone
    %d1, %t2 = pulse.drive %d, %w, %t1 <{{duration_cycles = 40 : i64, start_cycles = 0 : i64}}> :
          {_DRIVE} -> {_T}
    return %d1, %t2 : {_T}
  }}
  func.func @shot(%q: !pulse.qudit) {{
    %a, %at = pulse.get_drive_line %q : (!pulse.qudit) -> ({_T})
    %f = arith.constant 3.0e5 : f64
    %a1, %at1 = pulse.call @detune(%a, %at, %f) : ({_T}, f64) -> ({_T})
    %g = arith.constant -3.0e5 : f64
    %a2, %at2 = pulse.call @detune(%a1, %at1, %g) : ({_T}, f64) -> ({_T})
    %back = arith.constant -2.0e6 : f64
    %at3 = pulse.shift_frequency %at2, %back : !pulse.tone, f64 -> !pulse.tone
    %a3, %at4 = pulse.drive %a2, %w0, %at3 : {_DRIVE} -> {_T}
    return
  }}
}}
""".replace(
        "    %a3, %at4 = pulse.drive %a2, %w0, %at3",
        "    %n0 = arith.constant 40 : i64\n"
        "    %amp0 = arith.constant 0.25 : f64\n"
        "    %zero0 = arith.constant 0.0 : f64\n"
        "    %w0 = pulse.square %n0, %amp0, %zero0 : i64, f64, f64 -> !pulse.waveform\n"
        "    %a3, %at4 = pulse.drive %a2, %w0, %at3",
    )


def test_a_called_function_knows_its_own_numbers_and_not_its_arguments():
    """In a kept call's definition, an amount the function computes is its
    number; one that is the function's argument is None, since each call
    may pass another. The caller's own changes have theirs."""
    lines, nodes, definitions = read(kept(_detune_calls())).tree()
    assert [node[0] for node in nodes if node[0] == "call"] == ["call", "call"]
    assert _changes(nodes) == [("shift_frequency", -2e6)]
    assert _changes(definitions["detune"]) == [
        ("shift_frequency", 1e6),
        ("shift_frequency", None),
    ]


@pulse.kernel
def detuned_arms(q, detuning: float):
    d = get_drive_line(q)
    ro = get_readout_line(q)
    drive(d, square(40, 0.1))
    sync(d, ro)
    outcome = readout(ro, square(200, 0.05))
    sync(d, ro)
    if outcome:
        shift_frequency(d.tone, detuning)
        drive(d, square(40, 0.1))
        shift_frequency(d.tone, -detuning)
    else:
        shift_phase(d.tone, 0.5)
        wait(d, 40)
        set_frequency(d.tone, 5.002e9)
    drive(d, square(40, 0.1))


def test_the_arms_of_a_measured_if_have_their_amounts():
    """The changes in the arms of a branch on a readout have their amounts:
    which arm runs is known only at run time, what each arm does is not."""
    _, nodes, _ = _tree(detuned_arms.lower(Q[0], 1.5e6))
    (branch,) = [node for node in nodes if node[0] == "if"]
    assert _changes(branch[1]) == [("shift_frequency", 1.5e6), ("shift_frequency", -1.5e6)]
    assert _changes(branch[2]) == [("shift_phase", 0.5), ("set_frequency", 5.002e9)]


def test_an_amount_computed_from_an_answer_is_none():
    """A change by a value an answer gives is known only when the program
    runs: its amount is None."""
    program = _lowered(values_of_an_answer)
    assert _changes(_tree(program)[1]) == [("shift_frequency", None), ("shift_phase", None)]


def test_the_tree_still_agrees_with_site_tree_but_for_the_amounts():
    """The first eight elements of a tone change are what they were: the
    module's ``site_tree()`` has them."""
    module = pulse.compile(shifts_in_rounds, unroll_threshold=0).lower(Q[0], 2, 2e6)._module
    _, sites = module.site_tree()

    def strip(nodes: list[Any]) -> list[Any]:
        out: list[Any] = []
        for node in nodes:
            if node[0] == "for":
                out.append(("for", node[1], strip(node[2])))
            elif node[0] == "if":
                out.append(("if", strip(node[1]), strip(node[2])))
            else:
                out.append(node[:8] if node[0] in _CHANGES else node)
        return out

    assert strip(read(module).tree()[1]) == sites


# ── Integration: the export's phases from the tree's frequencies ────────────


def _random_kernel(seed: int, folder: Path, after_a_drive: bool = True) -> Any:
    """A kernel of random drives, waits, syncs, frequency changes (literal
    or the bound ``df``) and loops on two qudits, written to a file of its
    own so that it is traced as any kernel is. With *after_a_drive*, each
    change is written right after a drive on its line; else where it falls,
    after a wait or a sync too."""
    rng = random.Random(seed)
    body: list[str] = []

    def statements(depth: int, indent: str) -> None:
        for _ in range(rng.randint(2, 6)):
            pick = rng.random()
            line = rng.choice(("d0", "d1"))
            if pick < 0.3:
                body.append(f"{indent}drive({line}, square({rng.choice((16, 24, 40, 64))}, 0.1))")
            elif pick < 0.45:
                body.append(f"{indent}wait({line}, {rng.choice((8, 16, 32, 56))})")
            elif pick < 0.55:
                body.append(f"{indent}sync(d0, d1)")
            elif pick < 0.8:
                if after_a_drive:
                    body.append(f"{indent}drive({line}, square(16, 0.1))")
                if pick < 0.7:
                    hz = rng.choice(("df", "-df", "df / 4", f"{rng.uniform(-5e6, 5e6):.1f}"))
                    body.append(f"{indent}shift_frequency({line}.tone, {hz})")
                else:
                    base = 5.0e9 if line == "d0" else 5.1e9
                    hz = f"{base + rng.uniform(-4e6, 4e6):.1f}"
                    body.append(f"{indent}set_frequency({line}.tone, {hz})")
            elif depth < 2:
                body.append(f"{indent}for _ in range({rng.randint(1, 4)}):")
                statements(depth + 1, indent + "    ")
            else:
                body.append(f"{indent}drive({line}, square(24, 0.1))")

    statements(0, "    ")
    body.append("    drive(d0, square(16, 0.1))")
    body.append("    drive(d1, square(16, 0.1))")
    source = "\n".join(
        [
            "import cudaq_pulse as pulse",
            "from cudaq_pulse.ops import drive, get_drive_line, set_frequency, "
            "shift_frequency, square, sync, wait",
            "",
            "",
            "@pulse.kernel",
            "def program(a, b, df: float):",
            "    d0 = get_drive_line(a)",
            "    d1 = get_drive_line(b)",
            *body,
            "",
        ]
    )
    path = folder / f"random_tone_program_{seed}_{int(after_a_drive)}.py"
    path.write_text(source)
    spec = importlib.util.spec_from_file_location(path.stem, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.program


def _phases_from_the_tree(
    tree: Any, natives: dict[int, float], clock_hz: float
) -> dict[Any, float]:
    """The phase each drive of *tree* starts with, by ``(line, start)``,
    from its tone's frequency changes alone: ``2*pi`` times the integral of
    the tone's detuning from its native frequency, up to the drive's start."""
    _, nodes, _ = tree
    # Per tone: the detuning in effect, the cycle from which it holds, and
    # the phase gained before that cycle (in turns).
    state = {tone: [0.0, 0, 0.0] for tone in natives}
    phases: dict[Any, float] = {}

    def advance(tone: int, cycle: int) -> float:
        detuning, since, turns = state[tone]
        return turns + detuning * (cycle - since) / clock_hz

    def walk(body: list[Any], rounds: tuple[int, ...]) -> None:
        for node in body:
            kind = node[0]
            if kind == "for":
                for k in range(node[1]):
                    walk(node[2], (*rounds, k))
                continue
            if kind not in ("drive", *_CHANGES):
                continue
            start = node[4] + sum(k * shift for k, shift in zip(rounds, node[6], strict=True))
            tone = node[3]
            if kind == "drive":
                phases[(node[2], start)] = advance(tone, start)
                continue
            assert node[8] is not None, node
            turns = advance(tone, start)
            detuning = state[tone][0]
            if kind == "shift_frequency":
                detuning += node[8]
            else:
                assert kind == "set_frequency"
                detuning = node[8] - natives[tone]
            state[tone] = [detuning, start, turns]

    walk(nodes, ())
    return {key: 2 * math.pi * turns for key, turns in phases.items()}


def _same_angle(a: float, b: float) -> bool:
    return abs(math.remainder(a - b, 2 * math.pi)) < 1e-6


def _check_phases(kernel: Any, *values: float) -> None:
    """Each drive's phase in the controller export of *kernel* (on Q[0] and
    Q[1], with *values*) is the phase rebuilt from the tree's frequency
    amounts, loops kept rolled and written out."""
    for threshold in (0, None):
        options = {} if threshold is None else {"unroll_threshold": threshold}
        scheduled = pulse.compile(kernel, **options).lower(Q[0], Q[1], *values)
        exported = scheduled.export_to_controller()
        tree = _tree(scheduled)
        lines = tree[0]
        natives = {
            k: entry["native_frequency_hz"]
            for k, entry in enumerate(exported["lines"])
            if (entry["role"], entry["qudit"]) == lines[k]
        }
        assert len(natives) == len(lines)
        clock_hz = exported["clock_ghz"] * 1e9
        from_tree = _phases_from_the_tree(tree, natives, clock_hz)
        # Every drive the export lists is one of the tree's; the export
        # joins drives that follow one another on a line into one.
        drives = [e for e in exported["events"] if e["kind"] == "drive"]
        assert drives
        for event in drives:
            want = event["phase_rad"]
            got = from_tree[(event["line"], event["start_cycles"])]
            assert _same_angle(got, want), (threshold, event, got)


@pytest.mark.parametrize("seed", range(24))
def test_the_tree_frequencies_give_the_exports_phases(seed, tmp_path):
    """On random programs whose changes each follow a drive on their line,
    ``2*pi * detuning * duration`` summed from the tree's frequency amounts
    gives the phase the controller export lists for each drive, loops kept
    rolled or written out."""
    _check_phases(_random_kernel(seed, tmp_path), random.Random(1000 + seed).uniform(-3e6, 3e6))


# A change written after a wait or a sync on its tone's line takes effect
# once its line gets there, as the export and the simulator apply it; the
# scheduler times it from its tone alone, so its start_cycles can be earlier.
# The fix in the scheduler (a change starts no earlier than its line is
# ready) makes these pass: then take the mark off.
_AFTER_A_WAIT_OR_SYNC = pytest.mark.xfail(
    strict=True,
    reason="a tone change after a wait or a sync starts before its line is ready (scheduler)",
)


@pulse.kernel
def shifted_after_waits(a, b, df: float):
    # Random program 23, written out: the shifts of d1's tone follow waits.
    d0 = get_drive_line(a)
    d1 = get_drive_line(b)
    for _ in range(1):
        wait(d1, 32)
        drive(d0, square(40, 0.1))
        wait(d0, 56)
        for _ in range(1):
            wait(d1, 32)
            set_frequency(d0.tone, 5002264818.8)
            shift_frequency(d0.tone, df / 4)
            shift_frequency(d1.tone, df / 4)
            shift_frequency(d1.tone, 729855.9)
        drive(d1, square(64, 0.1))
        shift_frequency(d0.tone, -df)
    sync(d0, d1)
    drive(d0, square(16, 0.1))
    drive(d1, square(16, 0.1))


@pulse.kernel
def set_after_a_wait_in_rounds(a, b, df: float):
    # Rolled, set_frequency of d0's tone starts before the drive before it.
    d0 = get_drive_line(a)
    d1 = get_drive_line(b)
    wait(d0, 32)
    drive(d0, square(24, 0.1))
    for _ in range(2):
        wait(d1, 32)
        set_frequency(d0.tone, 5.1e9 + 3852375.2)
        shift_frequency(d1.tone, -df)
    drive(d0, square(16, 0.1))
    drive(d1, square(16, 0.1))


@pulse.kernel
def shifted_after_a_sync_in_rounds(a, b, df: float):
    d0 = get_drive_line(a)
    d1 = get_drive_line(b)
    drive(d0, square(16, 0.1))
    for _ in range(2):
        drive(d1, square(24, 0.1))
        sync(d0, d1)
        shift_frequency(d0.tone, df / 4)
        wait(d1, 8)
    drive(d0, square(16, 0.1))


# A change in a kept loop that plays nothing on its tone keeps the place the
# loop written out gives it: these agree.
@pytest.mark.parametrize(
    "kernel",
    (
        shifted_after_waits,
        set_after_a_wait_in_rounds,
        shifted_after_a_sync_in_rounds,
    ),
    ids=lambda kernel: kernel.__name__,
)
def test_a_change_after_a_wait_or_a_sync_gives_the_exports_phases(kernel):
    _check_phases(kernel, 2.0e6)


@pytest.mark.parametrize(
    "seed",
    (
        0,
        # A change after a sync of a line the kept loop's rounds only sync
        # (#1254): placed where the line is, so the mark is off.
        6,
        pytest.param(11, marks=_AFTER_A_WAIT_OR_SYNC),
        23,
    ),
)
def test_random_changes_after_waits_and_syncs_give_the_exports_phases(seed, tmp_path):
    """The random programs above, each change where it falls: these seeds
    write one after a wait or a sync on its line."""
    kernel = _random_kernel(seed, tmp_path, after_a_drive=False)
    _check_phases(kernel, random.Random(1000 + seed).uniform(-3e6, 3e6))


def test_a_module_written_by_hand_has_its_amounts():
    """The amount is read from the IR, whoever wrote it: a module parsed
    from text has the numbers it states."""
    text = f"""
module {{
  func.func @shot(%q: !pulse.qudit) {{
    %d, %t = pulse.get_drive_line %q : (!pulse.qudit) -> ({_T})
    %hz = arith.constant 2.5e6 : f64
    %t1 = pulse.shift_frequency %t, %hz : !pulse.tone, f64 -> !pulse.tone
    %rad = arith.constant -0.75 : f64
    %t2 = pulse.set_phase %t1, %rad : !pulse.tone, f64 -> !pulse.tone
    %n = arith.constant 40 : i64
    %amp = arith.constant 0.25 : f64
    %zero = arith.constant 0.0 : f64
    %w = pulse.square %n, %amp, %zero : i64, f64, f64 -> !pulse.waveform
    %d1, %t3 = pulse.drive %d, %w, %t2 : {_DRIVE} -> {_T}
    return
  }}
}}
"""
    module = native.MLIRPipeline().parse_to_module(text)
    module.schedule("asap")
    assert _changes(read(module).tree()[1]) == [("shift_frequency", 2.5e6), ("set_phase", -0.75)]


def _main_with(body: str, arguments: str) -> Any:
    """A module whose main takes *arguments*, computes ``%hz`` in *body*
    and shifts a drive tone by it, scheduled."""
    text = f"""
module {{
  func.func @main({arguments}) {{
    %q = pulse.qudit_alloc {{qudit = 0 : i64}} : !pulse.qudit
    %d, %t = pulse.get_drive_line %q : (!pulse.qudit) -> ({_T})
{body}
    %t9 = pulse.shift_frequency %t, %hz : !pulse.tone, f64 -> !pulse.tone
    %n = arith.constant 40 : i64
    %amp = arith.constant 0.25 : f64
    %zero = arith.constant 0.0 : f64
    %w = pulse.square %n, %amp, %zero : i64, f64, f64 -> !pulse.waveform
    %d1, %t10 = pulse.drive %d, %w, %t9 : {_DRIVE} -> {_T}
    return
  }}
}}
"""
    module = native.MLIRPipeline().parse_to_module(text)
    module.schedule("asap")
    return module


# Amounts the walk computes through folds that give an operand, through
# compares and selects (i1) and through narrower integers: each the number
# the module with the values put in applies.
_FOLDED = {
    "p - r, r = 0": ("    %hz = arith.subf %arg0, %arg1 : f64", [2.5e6, 0.0], 2.5e6),
    "p * r, r = 1": ("    %hz = arith.mulf %arg0, %arg1 : f64", [2.5e6, 1.0], 2.5e6),
    "a select on a constant condition": (
        "    %b = arith.constant true\n"
        "    %two = arith.constant 2.0e6 : f64\n"
        "    %hz = arith.select %b, %arg0, %two : f64",
        [3.0e6, 0.0],
        3.0e6,
    ),
    "a clamp: cmpf and select": (
        "    %lim = arith.constant 1.0e6 : f64\n"
        "    %big = arith.cmpf ogt, %arg0, %lim : f64\n"
        "    %hz = arith.select %big, %lim, %arg0 : f64",
        [3.0e6, 0.0],
        1.0e6,
    ),
    "through an i32": (
        "    %x = arith.fptosi %arg0 : f64 to i32\n    %hz = arith.sitofp %x : i32 to f64",
        [3.0e6, 0.0],
        3.0e6,
    ),
    "an i64 above 2**53": (
        "    %x = arith.fptosi %arg0 : f64 to i64\n"
        "    %c1 = arith.constant 1 : i64\n"
        "    %y = arith.addi %x, %c1 : i64\n"
        "    %z = arith.subi %y, %x : i64\n"
        "    %hz = arith.sitofp %z : i64 to f64",
        [9007199254740992.0, 0.0],
        1.0,
    ),
}


@pytest.mark.parametrize("case", _FOLDED)
def test_an_amount_folded_to_an_operand_or_through_other_types_is_known(case):
    body, values, expected = _FOLDED[case]
    module = _main_with(body, "%arg0: f64, %arg1: f64")
    assert _changes(read(module).tree(values)[1]) == [("shift_frequency", expected)]
    # The module with the values put in, folded, applies the same number.
    specialized = module.specialize(values, [], "asap")
    assert _changes(read(specialized).tree()[1]) == [("shift_frequency", expected)]


@pulse.kernel
def offset_from_a_base(q, p: float, r: float):
    d = get_drive_line(q)
    shift_frequency(d.tone, p * 3 - r)
    drive(d, square(40, 0.1))


def test_a_zero_offset_bound_by_the_call_is_known():
    """``p * 3 - r`` with ``r`` bound to 0 (a fold that gives its operand)
    and ``p`` to 0 is 0, not None."""
    for values, expected in (((0.0, 0.0), 0.0), ((1e6, 0.0), 3e6), ((1e6, 5e5), 2.5e6)):
        scheduled = offset_from_a_base.lower(Q[0], *values)
        assert _changes(_tree(scheduled)[1]) == [("shift_frequency", expected)]


def test_values_of_another_count_than_mains_arguments_are_refused():
    """``tree(values)`` binds one value to each argument of main that is
    neither a qudit nor an integer: too few or too many raise; none binds
    nothing."""
    module = _main_with(
        "    %hz = arith.addf %arg0, %arg1 : f64", "%arg0: f64, %k: i64, %arg1: f64"
    )
    program = read(module)
    assert _changes(program.tree([1e6, 5e5])[1]) == [("shift_frequency", 1.5e6)]
    assert _changes(program.tree()[1]) == [("shift_frequency", None)]
    for values in ([1e6], [1e6, 5e5, 7.0]):
        with pytest.raises(ValueError, match="neither a qudit nor an integer: 2, not"):
            program.tree(values)
    # A module with no main has nothing to bind values to.
    with pytest.raises(ValueError, match="no main function"):
        read(kept(_detune_calls())).tree([1.0])
