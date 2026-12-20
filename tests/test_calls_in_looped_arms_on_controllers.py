# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Calls in nested loops in an arm of a branch, on two controllers: a
loaded function reads out qudit 3, and in one arm of its outcome loops over
@mix (a drive on qudit 0's line, then one on qudit 1's a few cycles into
it, optionally after a change of qudit 1's tone at the call's start) and
@rz (a change of qudit 2's tone alone), carrying qudit 2's lines through
the loops; then reads out qudit 2.

The outcome reaches the controller of the reader at once and the other
controller 2 cycles later. Every drive and every change of a tone in the
arm starts once the outcome reaches its own controller, as written in place
it would: a call whose first drive is on the reader's controller may start
there before the outcome reaches the other one, but not change a tone of
the other one then. Under alap the readout of qudit 2, the last operation
on its lines, ends where the program ends, and no layout makes the program
longer than with no control system by more than the outcome's way to the
other controller.
"""

from __future__ import annotations

import random

import cudaq_pulse as pulse
import pytest
from cudaq_pulse.quantum_systems import PhysicalQudit

D, T, R, M = "!pulse.drive_line", "!pulse.tone", "!pulse.readout_line", "!pulse.measurement"
TIMED = "pulse.schedule_state = #pulse.schedule_state<timed>"
LINES = f"{D}, {T}, {D}, {T}, {D}, {T}"
# The readout of qudit 3 ends at 64; its outcome is usable on its own
# controller then, and on the other 2 cycles later.
OUTCOME = 64
LATER = 2


def _at(start: int, cycles: int) -> str:
    return f"<{{duration_cycles = {cycles} : i64, start_cycles = {start} : i64}}>"


def functions(first: int, offset: int, second: int, shifted: bool = False) -> str:
    # With *shifted*, @mix changes qudit 1's tone at its start, before its
    # drive on qudit 1's line plays it.
    change = (
        "    %p = arith.constant 0.25 : f64\n"
        f"    %bs = pulse.shift_phase %bt, %p {_at(0, 0)} : {T}, f64 -> {T}\n"
    )
    mix = (
        f"  func.func private @mix(%a: {D}, %at: {T}, %b: {D}, %bt: {T})"
        f" -> ({D}, {T}, {D}, {T}) attributes"
        f" {{pulse.length_cycles = {max(first, offset + second)} : i64, {TIMED}}} {{\n"
        f"    %n1 = arith.constant {first} : i64\n    %n2 = arith.constant {second} : i64\n"
        "    %amp = arith.constant 0.1 : f64\n    %z = arith.constant 0.0 : f64\n"
        "    %w1 = pulse.square %n1, %amp, %z : i64, f64, f64 -> !pulse.waveform\n"
        "    %w2 = pulse.square %n2, %amp, %z : i64, f64, f64 -> !pulse.waveform\n"
        + (change if shifted else "")
        + f"    %a1, %at1 = pulse.drive %a, %w1, %at {_at(0, first)}"
        f" : {D}, !pulse.waveform, {T} -> {D}, {T}\n"
        f"    %b1, %bt1 = pulse.drive %b, %w2, {'%bs' if shifted else '%bt'} {_at(offset, second)}"
        f" : {D}, !pulse.waveform, {T} -> {D}, {T}\n"
        f"    return %a1, %at1, %b1, %bt1 : {D}, {T}, {D}, {T}\n  }}\n"
    )
    rz = (
        f"  func.func private @rz(%d: {D}, %t: {T}) -> ({D}, {T})"
        f" attributes {{pulse.length_cycles = 0 : i64, {TIMED}}} {{\n"
        "    %p = arith.constant -3.0855 : f64\n"
        f"    %t1 = pulse.shift_phase %t, %p {_at(0, 0)} : {T}, f64 -> {T}\n"
        f"    return %d, %t1 : {D}, {T}\n  }}\n"
    )
    mz = (
        f"  func.func private @mz(%d: {D}, %t: {T}, %r: {R}, %rt: {T})"
        f" -> ({D}, {T}, {R}, {T}, {M}) attributes {{pulse.length_cycles = 64 : i64, {TIMED}}} {{\n"
        "    %n = arith.constant 64 : i64\n    %amp = arith.constant 0.05 : f64\n"
        "    %z = arith.constant 0.0 : f64\n"
        f"    %s:2 = pulse.sync %d, %r : {D}, {R} -> {D}, {R}\n"
        "    %w = pulse.square %n, %amp, %z : i64, f64, f64 -> !pulse.waveform\n"
        f"    %r1, %rt1, %m = pulse.readout %s#1, %w, %rt, iq {_at(0, 64)}"
        f" : {R}, !pulse.waveform, {T} -> {R}, {T}, {M}\n"
        f"    %e:2 = pulse.sync %s#0, %r1 : {D}, {R} -> {D}, {R}\n"
        f"    return %e#0, %t, %e#1, %rt1, %m : {D}, {T}, {R}, {T}, {M}\n  }}\n"
    )
    return mix + rz + mz


def shot(
    trips: tuple[int, ...],
    first: int = 20,
    offset: int = 20,
    second: int = 28,
    rz: bool = True,
    arm: str = "else",
    shifted: bool = False,
    inside: bool = False,
    outer: bool = False,
) -> str:
    """mz on qudit 3; in the *arm* of its outcome, loops of *trips* rounds
    around @mix on qudits 0 and 1 and (with *rz*) @rz on qudit 2, qudit 2's
    lines carried through them; then mz on qudit 2. With *inside*, the
    loops are around the branch instead, which each round takes; with
    *outer*, all of it is in the same arm of a branch on the same outcome
    too."""
    body = [
        f"    %a0, %at0 = pulse.get_drive_line %qa : (!pulse.qudit) -> ({D}, {T})",
        f"    %b0, %bt0 = pulse.get_drive_line %qb : (!pulse.qudit) -> ({D}, {T})",
        f"    %c0, %ct0 = pulse.get_drive_line %qc : (!pulse.qudit) -> ({D}, {T})",
        f"    %cr, %crt = pulse.get_readout_line %qc : (!pulse.qudit) -> ({R}, {T})",
        f"    %rd, %rdt = pulse.get_drive_line %qr : (!pulse.qudit) -> ({D}, {T})",
        f"    %rr, %rrt = pulse.get_readout_line %qr : (!pulse.qudit) -> ({R}, {T})",
        "    %i0 = arith.constant 0 : index",
        "    %i1 = arith.constant 1 : index",
        f"    %x1, %x2, %x3, %x4, %m = pulse.call @mz(%rd, %rdt, %rr, %rrt)"
        f" : ({D}, {T}, {R}, {T}) -> ({D}, {T}, {R}, {T}, {M})",
        f"    %bit = pulse.is_set %m : {M} -> i1",
    ]
    given = ["%a0", "%at0", "%b0", "%bt0", "%c0", "%ct0"]

    def branch(name: str, names: list[str], work: list[str], out: list[str]) -> list[str]:
        # In the *arm* of the outcome, *work*, which gives *out*.
        idle = [f"      scf.yield {', '.join(names)} : {LINES}"]
        work = [*work, f"      scf.yield {', '.join(out)} : {LINES}"]
        then, other = (idle, work) if arm == "else" else (work, idle)
        return [
            f"    {name}:6 = scf.if %bit -> ({LINES}) {{",
            *then,
            "    } else {",
            *other,
            "    }",
        ]

    def calls(names: list[str]) -> tuple[list[str], list[str]]:
        # @mix and @rz on the lines *names*, and the lines they give.
        work = [
            f"      %g:4 = pulse.call @mix({', '.join(names[:4])})"
            f" : ({D}, {T}, {D}, {T}) -> ({D}, {T}, {D}, {T})"
        ]
        out = ["%g#0", "%g#1", "%g#2", "%g#3", names[4], names[5]]
        if rz:
            work.append(
                f"      %h:2 = pulse.call @rz({names[4]}, {names[5]}) : ({D}, {T}) -> ({D}, {T})"
            )
            out[4:] = ["%h#0", "%h#1"]
        return work, out

    work = [f"      %n{depth} = arith.constant {n} : index" for depth, n in enumerate(trips)]
    names = given
    for depth in range(len(trips)):
        carried = [f"%l{depth}_{k}" for k in range(6)]
        pairs = ", ".join(f"{a} = {v}" for a, v in zip(carried, names, strict=True))
        work.append(
            f"      %f{depth}:6 = scf.for %k{depth} = %i0 to %n{depth} step %i1"
            f" iter_args({pairs}) -> ({LINES}) {{"
        )
        names = carried
    inner, out = calls(names)
    if inside:
        work += branch("%e", names, inner, out)
        out = [f"%e#{k}" for k in range(6)]
    else:
        work += inner
    for depth in reversed(range(len(trips))):
        work.append(f"      scf.yield {', '.join(out)} : {LINES}\n      }}")
        out = [f"%f{depth}#{k}" for k in range(6)]
    if inside and not outer:
        body += work
        last = out
    else:
        body += branch("%o", given, work, out)
        last = [f"%o#{k}" for k in range(6)]
    body.append(
        f"    %y1, %y2, %y3, %y4, %m2 = pulse.call @mz({last[4]}, {last[5]}, %cr, %crt)"
        f" : ({D}, {T}, {R}, {T}) -> ({D}, {T}, {R}, {T}, {M})"
    )
    return (
        "module {\n"
        + functions(first, offset, second, shifted)
        + "  func.func @shot(%qa: !pulse.qudit, %qb: !pulse.qudit, %qc: !pulse.qudit,"
        " %qr: !pulse.qudit) {\n" + "\n".join(body) + "\n    return\n  }\n}\n"
    )


def load(text: str, layout, policy: str):
    qudits = {
        i: PhysicalQudit(i, 4.6e9 + 7.0e7 * i, 40.0, 20.0, anharmonicity_hz=-2.1e8)
        for i in range(4)
    }
    system = pulse.quantum_system(name="four", qudits=qudits, clock_ghz=2.0)
    more = {}
    if layout is not None:
        more["control_system"] = pulse.ControlSystem(
            controllers=[pulse.Controller(drive_lines=g, readout_lines=g) for g in layout]
        )
    return pulse.load(text, entry="shot", qudits=system.qudits[:4], schedule=policy, **more)


def readout_of_2(program) -> tuple[int, int]:
    """Where the readout of qudit 2 starts, and where the program ends."""
    events = list(program.schedule)
    (read,) = [e for e in events if e.kind == "readout" and e.qudit == 2]
    return read.start_cycles, max(e.start_cycles + e.duration_cycles for e in events)


def in_arm(program, layout) -> list[tuple[str, int, int, int]]:
    """Each drive and each change of a tone of the scheduled program (all of
    them are in the arm), round by round, from the export of the controller
    of the qudit's lines: (kind, qudit, controller, start). A change is read
    where the export times it, on the pulse that plays the tone next or on
    an update of its own."""
    groups = layout or [[0, 1, 2, 3]]
    drives, changes = [], {}
    for c, group in enumerate(groups):
        export = program.export_to_controller(**({"controller": c} if layout else {}))
        for e in export["events"]:
            if e["qudit"] not in group:
                continue
            if e["kind"] == "drive":
                assert e["start_cycles"] is not None, e
                drives.append(("drive", e["qudit"], c, e["start_cycles"]))
            for change in e.get("frame_updates", ()):
                assert change["start_cycles"] is not None, e
                changes[change["id"]] = ("change", e["qudit"], c, change["start_cycles"])
    return drives + list(changes.values())


def arrival(layout, controller: int) -> int:
    """When the outcome of qudit 3's readout reaches `controller`."""
    if layout is None or 3 in layout[controller]:
        return OUTCOME
    return OUTCOME + LATER


def check(text: str, layout, policy: str, rounds: int, rz: bool, shifted: bool) -> None:
    program = load(text, layout, policy)
    events = in_arm(program, layout)
    # Every drive and change of a tone waits for the outcome on its controller.
    early = [e for e in events if e[3] < arrival(layout, e[2])]
    assert not early, early
    # Each round changes qudit 2's tone once with @rz and qudit 1's with a
    # shifted @mix, and drives qudits 0 and 1 once each.
    kinds = [(kind, q) for kind, q, _, _ in events]
    assert kinds.count(("change", 2)) == rounds * rz
    assert kinds.count(("change", 1)) == rounds * shifted
    assert kinds.count(("drive", 0)) == kinds.count(("drive", 1)) == rounds
    # No layout costs more than the outcome's way to the other controller.
    end = readout_of_2(program)[1]
    assert end <= readout_of_2(load(text, None, policy))[1] + LATER
    if policy == "alap":
        # The readout of qudit 2, last on its lines, ends with the program.
        start, end = readout_of_2(program)
        assert start + 64 == end


# The reader and @mix's first qudit on one controller; @mix's second qudit
# and qudit 2 on the other (the layout the case was found on).
FOUND = [[0, 3], [1, 2]]
POLICIES = ("asap", "alap", "alap_rcp")
# Loops whose rounds the passes extrapolate: up to 16 rounds, and nested.
TRIPS = [(2, 4), (8,), (16,), (2, 8), (4, 1, 2)]


@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize("shifted", [False, True], ids=["mix", "shifted mix"])
@pytest.mark.parametrize("trips", TRIPS, ids=str)
def test_calls_in_looped_arms_wait_for_the_outcome_on_the_layout_found(trips, shifted, policy):
    rounds = 1
    for n in trips:
        rounds *= n
    check(shot(trips, shifted=shifted), FOUND, policy, rounds, True, shifted)


@pytest.mark.parametrize("policy", POLICIES)
def test_a_call_that_changes_a_tone_before_it_plays_it_waits_outside_loops_too(policy):
    """@mix changes qudit 1's tone at its start, 20 cycles before its drive
    on qudit 1's line: on the controller of qudit 1, after the outcome."""
    check(shot((), shifted=True, rz=False), FOUND, policy, 1, False, True)


@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize("shifted", [False, True], ids=["mix", "shifted mix"])
@pytest.mark.parametrize("trips", [(2, 4), (4, 2), (2, 8), (16,)], ids=str)
def test_calls_in_arms_in_loops_wait_for_the_outcome_in_an_arm_or_not(trips, shifted, policy):
    """The loops around the branch, which each round takes: the calls are
    in an arm wherever the loops extrapolate them from, and the same nest in
    an arm of a branch on the same outcome too is scheduled the same."""
    rounds = 1
    for n in trips:
        rounds *= n
    schedules = []
    for outer in (False, True):
        text = shot(trips, shifted=shifted, inside=True, outer=outer)
        check(text, FOUND, policy, rounds, True, shifted)
        schedules.append(sorted(in_arm(load(text, FOUND, policy), FOUND)))
    assert schedules[0] == schedules[1]


def _cases(count: int, seed: int):
    rng = random.Random(seed)
    for _ in range(count):
        trips = tuple(rng.choice([1, 2, 3, 4, 8, 16]) for _ in range(rng.choice([1, 2, 2, 3])))
        side = [rng.randrange(2) for _ in range(4)]
        layout = [g for g in ([q for q in range(4) if side[q] == c] for c in (0, 1)) if g]
        yield (
            trips,
            rng.choice([8, 20, 32]),
            rng.choice([0, 4, 20, 40]),
            rng.choice([8, 28]),
            rng.random() < 0.7,
            rng.choice(["else", "then"]),
            rng.random() < 0.4,
            layout,
            rng.choice(POLICIES),
        )


@pytest.mark.parametrize("case", list(_cases(100, 2026_12_11)), ids=str)
def test_calls_in_looped_arms_wait_for_the_outcome(case):
    trips, first, offset, second, rz, arm, shifted, layout, policy = case
    rounds = 1
    for n in trips:
        rounds *= n
    text = shot(trips, first, offset, second, rz, arm, shifted)
    check(text, layout, policy, rounds, rz, shifted)
