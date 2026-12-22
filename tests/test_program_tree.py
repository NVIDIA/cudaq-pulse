# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``read(module).tree()`` of the walk's native module ``_walk_native``:
the scheduled program of a ``PulseModule`` as one tree.

``read(module)`` copies the module once into a ``Program``; ``tree()`` and
every later reading of the program read that copy, so a change to the
module after ``read()`` is not in it.

The native module has two readings of a scheduled program. ``site_tree()``
has the operations with their numbers, the syncs, the tone changes, the
loops and the branches, and no submission, no call and only the blocking
answers. ``event_tree()`` has the drives, readouts, waits, submissions,
answers and calls with the loops, and no branch, sync or tone change.
``tree()`` holds both in one tree, ``(lines, nodes, definitions)``:

- it is ``site_tree()`` on what ``site_tree()`` has: an answer says how it
  waits, as the controller export names it, and ``site_tree()``'s answers
  are those that block;
- read flat (its branches' arms in order, its syncs and tone changes left
  out), it is ``event_tree(-1)``;
- a function a call runs is held once, in ``definitions``.

Nothing reads it yet: ``site_tree()`` and ``event_tree()`` are unchanged.
The read is an extension module of its own in the backends package, which
a program loads when it first imports it: neither ``import cudaq_pulse``
nor ``import cudaq_pulse.backends`` does.
"""

from __future__ import annotations

import dataclasses
import json
import os
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any

import cudaq_pulse as pulse
import pytest
from cudaq_pulse._loops import schedule_of
from cudaq_pulse._native import _cudaq_pulse_native as native
from cudaq_pulse.backends._walk_native import Program, read
from cudaq_pulse.classical import Link
from cudaq_pulse.compiler import ScheduledEvent
from cudaq_pulse.quantum_systems import PhysicalQudit

from tests._handles import Q
from tests._sources import whole_tree
from tests.test_calls_kept import LIMITS, POLICIES, PROGRAMS, _rounds_of_x_and_rz

ns = pulse.ns

# ── What the tree is compared with ──────────────────────────────────────────


def as_sites(nodes: list[Any]) -> list[Any]:
    """*nodes* as ``site_tree()`` lists them: without the submissions and
    the acquisition windows, and with an answer only where its mode is ``"blocking"``, as
    ``("answer",)``. Read from the tree alone."""
    out: list[Any] = []
    for node in nodes:
        kind = node[0]
        # An acquisition window sits on no line: the tree alone lists it.
        if kind == "submit" or kind == "acquire":
            continue
        if kind == "answer":
            if node[5] != "blocking":
                continue
            node = ("answer",)
        elif kind == "for":
            node = ("for", node[1], as_sites(node[2]))
        elif kind == "if":
            node = ("if", as_sites(node[1]), as_sites(node[2]))
        elif kind in _CHANGES:
            # site_tree() has no amount.
            node = node[:8]
        elif kind == "move":
            # site_tree() lists a move's qudits and sites as lists.
            node = (*node[:8], *map(list, node[8:]))
        out.append(node)
    return out


def read_flat(nodes: list[Any], lines: list[Any], definition: bool = False) -> list[Any]:
    """*nodes* as ``event_tree(-1)`` lists them: the drives, readouts, waits,
    submissions, answers and calls, a loop as ``(trips, nodes)``, and the
    operations of a branch's two arms where the branch is."""
    out: list[Any] = []
    for node in nodes:
        kind = node[0]
        if kind in ("drive", "readout", "probe", "wait"):
            _, _, line, _, start, duration, shifts, _ = node
            qudit = None if definition else lines[line][1] if line >= 0 else -1
            if line >= 0:
                # event_tree numbers the lines of qudits only: a move line
                # before this one is not counted.
                line -= sum(1 for entry in lines[:line] if entry[0] == "move")
            out.append((kind, line, qudit, start, duration, shifts))
        elif kind == "submit":
            _, _, link, start, duration, shifts = node
            out.append(("submit", link, -1, start, duration, shifts))
        elif kind == "answer":
            _, _, link, start, shifts, _ = node
            out.append(("answer", link, -1, start, 0, shifts))
        elif kind == "call":
            out.append(node)
        elif kind == "for":
            out.append((node[1], read_flat(node[2], lines, definition)))
        elif kind == "if":
            out += read_flat(node[1], lines, definition) + read_flat(node[2], lines, definition)
        else:
            # A move is no event of a line (event_tree has none).
            assert kind in (
                "sync",
                "shift_phase",
                "set_phase",
                "shift_frequency",
                "set_frequency",
                "move",
                "acquire",
            )
    return out


def as_event_tree(tree: tuple[Any, ...]) -> tuple[Any, ...]:
    """What ``event_tree(-1)`` gives for the module of *tree*."""
    lines, nodes, definitions = tree
    if not definitions:
        return (read_flat(nodes, lines),)
    return (
        read_flat(nodes, lines),
        {name: read_flat(body, lines, definition=True) for name, body in definitions.items()},
        [qudit for _, qudit in lines],
    )


def count(nodes: list[Any], kinds: tuple[str, ...] = ()) -> int:
    """How many nodes *nodes* hold, loops and branches with what is in
    them; with *kinds*, how many of those kinds."""
    total = 0
    for node in nodes:
        total += not kinds or node[0] in kinds
        if node[0] == "for":
            total += count(node[2], kinds)
        elif node[0] == "if":
            total += count(node[1], kinds) + count(node[2], kinds)
    return total


def agree(module: Any) -> tuple[Any, ...]:
    """The tree of *module*, a module without calls, after comparing it
    with the module's two other trees."""
    tree = read(module).tree()
    lines, nodes, definitions = tree
    site_lines, sites = module.site_tree()
    # A move line is ("move", (), index) here and ("move", index) there.
    assert [line[::2] if line[0] == "move" else line for line in lines] == site_lines
    assert as_sites(nodes) == sites
    assert definitions == {}
    assert as_event_tree(tree) == module.event_tree(-1)
    return tree


# ── The programs ────────────────────────────────────────────────────────────

_QUDIT = PhysicalQudit(
    index=0, frequency_hz=5.0e9, t1_us=50.0, t2_star_us=30.0, anharmonicity_hz=-2.0e8
)
_BOX = pulse.Controller(
    clock_ghz=1.0,
    cycles_per_timestep=4,
    sample_rate_ghz=1.0,
    min_pulse_cycles=16,
    waveform_memory_samples=16384,
    max_frequencies_per_line=4,
    max_amplitude=1.0,
    feedback_latency_cycles=200,
)
_LINKS = {"controller": Link(fixed_ns=4, feedback_ns=8)}
_TWO_LINKS = {**_LINKS, "host": Link(fixed_ns=4, feedback_ns=8)}


def _system(control_system: pulse.ControlSystem) -> Any:
    return pulse.quantum_system(
        name="program-tree", qudits={0: _QUDIT}, clock_ghz=1.0, control_system=control_system
    )


_ONE = _system(pulse.ControlSystem(controllers=[_BOX]))
_LINKED = _system(pulse.ControlSystem(controllers=[_BOX], links=_LINKS))
_TWO = _system(
    pulse.ControlSystem(
        controllers=[
            pulse.Controller(clock_ghz=1.0, cycles_per_timestep=4, drive_lines=[0]),
            pulse.Controller(
                clock_ghz=1.0,
                cycles_per_timestep=4,
                readout_lines=[0],
                feedback_latency_cycles=100,
                peer_latency_cycles=200,
            ),
        ],
        reference_clock_ghz=0.01,
    )
)
_TIMES = {"flip_duration": 40 * ns, "flip_sigma": 10 * ns, "readout_duration": 200 * ns}


@pulse.kernel
def drive_and_measure(qudit):
    drive_line = get_drive_line(qudit)
    readout_line = get_readout_line(qudit)
    drive(drive_line, gaussian(duration=40 * pulse.ns, amplitude=0.5, sigma=10 * pulse.ns))
    sync(drive_line, readout_line)
    readout(readout_line, square(200 * pulse.ns, 0.05))


@pulse.kernel
def rounds(qudit, count: int, flip_duration, flip_sigma, readout_duration, step: float):
    drive_line = get_drive_line(qudit)
    readout_line = get_readout_line(qudit)
    flip = gaussian(flip_duration, 0.5, flip_sigma)
    for _ in range(count):
        drive(drive_line, flip)
        shift_phase(drive_line.tone, step)
        sync(drive_line, readout_line)
        readout(readout_line, square(readout_duration, 0.05))
        sync(drive_line, readout_line)


@pulse.kernel
def active_reset(qudit, flip_duration, flip_sigma, flip_amplitude: float, readout_duration):
    drive_line = get_drive_line(qudit)
    readout_line = get_readout_line(qudit)
    flip = gaussian(flip_duration, flip_amplitude, flip_sigma)
    drive(drive_line, flip)
    sync(drive_line, readout_line)
    outcome = readout(readout_line, square(readout_duration, 0.05))
    sync(drive_line, readout_line)
    if outcome:
        drive(drive_line, flip)


@pulse.kernel
def reset_rounds(qudit, count: int, flip_duration, flip_sigma, readout_duration):
    drive_line = get_drive_line(qudit)
    readout_line = get_readout_line(qudit)
    flip = gaussian(flip_duration, 0.5, flip_sigma)
    for _ in range(count):
        outcome = readout(readout_line, square(readout_duration, 0.05))
        sync(drive_line, readout_line)
        if outcome:
            drive(drive_line, flip)
        sync(drive_line, readout_line)


@pulse.classical(link="controller", max_latency_ns=100)
def pick_wait(outcome: pulse.Bits) -> float:
    return 400.0 if outcome[0] else 80.0


@pulse.kernel
def measure_then_wait(qudit, flip_duration, flip_sigma, readout_duration):
    drive_line = get_drive_line(qudit)
    readout_line = get_readout_line(qudit)
    outcome = readout(readout_line, square(readout_duration, 0.05))
    request = pick_wait.submit([outcome])
    wait_ns = request.result()
    sync(drive_line, readout_line)
    wait(drive_line, wait_ns * pulse.ns, bounds=(80 * pulse.ns, 400 * pulse.ns))
    drive(drive_line, gaussian(flip_duration, 0.5, flip_sigma))


_T = "!pulse.drive_line, !pulse.tone"
_TIMED = "pulse.schedule_state = #pulse.schedule_state<timed>"
_DRIVE = "!pulse.drive_line, !pulse.waveform, !pulse.tone"


def three_calls(rounds: int) -> str:
    """A module of three calls, one of them in a loop of *rounds*: ``x``
    drives its line; ``late`` drives its second line, then changes its
    first line's tone and drives the first line."""
    return f"""
module {{
  func.func private @x(%d: !pulse.drive_line, %t: !pulse.tone) -> ({_T})
      attributes {{pulse.length_cycles = 40 : i64, {_TIMED}}} {{
    %n = arith.constant 40 : i64
    %amp = arith.constant 0.25 : f64
    %zero = arith.constant 0.0 : f64
    %w = pulse.square %n, %amp, %zero : i64, f64, f64 -> !pulse.waveform
    %d1, %t1 = pulse.drive %d, %w, %t <{{duration_cycles = 40 : i64, start_cycles = 0 : i64}}> :
          {_DRIVE} -> {_T}
    return %d1, %t1 : {_T}
  }}
  func.func private @late(%c: !pulse.drive_line, %ct: !pulse.tone, %t: !pulse.drive_line,
      %tt: !pulse.tone) -> ({_T}, {_T}) attributes {{pulse.length_cycles = 64 : i64, {_TIMED}}} {{
    %n40 = arith.constant 40 : i64
    %n24 = arith.constant 24 : i64
    %amp = arith.constant 0.2 : f64
    %zero = arith.constant 0.0 : f64
    %w40 = pulse.square %n40, %amp, %zero : i64, f64, f64 -> !pulse.waveform
    %w24 = pulse.square %n24, %amp, %zero : i64, f64, f64 -> !pulse.waveform
    %t1, %tt1 = pulse.drive %t, %w40, %tt <{{duration_cycles = 40 : i64, start_cycles = 0 : i64}}> :
          {_DRIVE} -> {_T}
    %s:2 = pulse.sync %c, %t1 : !pulse.drive_line, !pulse.drive_line
          -> !pulse.drive_line, !pulse.drive_line
    %phase = arith.constant 0.5 : f64
    %ct0 = pulse.shift_phase %ct, %phase <{{duration_cycles = 0 : i64, start_cycles = 40 : i64}}> :
          !pulse.tone, f64 -> !pulse.tone
    %c1, %ct1 = pulse.drive %s#0, %w24, %ct0
          <{{duration_cycles = 24 : i64, start_cycles = 40 : i64}}> : {_DRIVE} -> {_T}
    %quarter = arith.constant 0.25 : f64
    %ct2 = pulse.shift_phase %ct1, %quarter
          <{{duration_cycles = 0 : i64, start_cycles = 64 : i64}}> : !pulse.tone, f64 -> !pulse.tone
    return %c1, %ct2, %s#1, %tt1 : {_T}, {_T}
  }}
  func.func @shot(%qa: !pulse.qudit, %qb: !pulse.qudit) {{
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %cn = arith.constant {rounds} : index
    %a, %at = pulse.get_drive_line %qa : (!pulse.qudit) -> ({_T})
    %b, %bt = pulse.get_drive_line %qb : (!pulse.qudit) -> ({_T})
    %a1, %at1 = pulse.call @x(%a, %at) : ({_T}) -> ({_T})
    %out:4 = scf.for %i = %c0 to %cn step %c1
        iter_args(%l = %a1, %lt = %at1, %m = %b, %mt = %bt) -> ({_T}, {_T}) {{
      %r:4 = pulse.call @late(%l, %lt, %m, %mt) : ({_T}, {_T}) -> ({_T}, {_T})
      scf.yield %r#0, %r#1, %r#2, %r#3 : {_T}, {_T}
    }}
    %b9, %bt9 = pulse.call @x(%out#2, %out#3) : ({_T}) -> ({_T})
    return
  }}
}}
"""


def kept(text: str, policy: str = "asap") -> Any:
    """The module *text* scheduled under *policy* with its calls kept."""
    module = native.MLIRPipeline().parse_to_module(text)
    module.schedule(policy, **(LIMITS if "rcp" in policy else {}))
    return module


def _rolled(rounds_: int) -> Any:
    return rounds.lower(_ONE.qudits[0], count=rounds_, step=0.25, **_TIMES)._module


def _two_controllers() -> Any:
    compiled = pulse.compile(active_reset, quantum_system=_TWO)
    return compiled.lower(_TWO.qudits[0], flip_amplitude=0.5, **_TIMES)._module


SIX = {
    "flat": lambda: drive_and_measure.lower(_ONE.qudits[0])._module,
    "rolled": lambda: _rolled(3),
    "feedback": lambda: active_reset.lower(_ONE.qudits[0], flip_amplitude=0.5, **_TIMES)._module,
    "feedback_rounds": lambda: reset_rounds.lower(_ONE.qudits[0], count=3, **_TIMES)._module,
    "runtime_wait": lambda: measure_then_wait.lower(_LINKED.qudits[0], **_TIMES)._module,
    "two_controllers": _two_controllers,
    "kept": lambda: kept(three_calls(3)),
}

# The tree of each: (lines, nodes, definitions).
_LINES = [("drive", 0), ("readout", 0)]
EXPECTED: dict[str, tuple[Any, ...]] = {
    "flat": (
        _LINES,
        [
            ("drive", None, 0, 0, 0, 40, [], False),
            ("sync", None, [0, 1]),
            ("readout", None, 1, 1, 40, 200, [], False),
        ],
        {},
    ),
    "rolled": (
        _LINES,
        [
            (
                "for",
                3,
                [
                    ("drive", None, 0, 0, 0, 40, [240], False),
                    # The step is the call's value, which a read without the
                    # call's values does not know.
                    ("shift_phase", None, -1, 0, 40, 0, [240], False, None),
                    ("sync", None, [0, 1]),
                    ("readout", None, 1, 1, 40, 200, [240], False),
                    ("sync", None, [0, 1]),
                ],
            )
        ],
        {},
    ),
    "feedback": (
        _LINES,
        [
            ("drive", None, 0, 0, 0, 40, [], False),
            ("sync", None, [0, 1]),
            ("readout", None, 1, 1, 40, 200, [], False),
            ("sync", None, [0, 1]),
            ("if", [("drive", None, 0, 0, 440, 40, [], False)], []),
        ],
        {},
    ),
    "feedback_rounds": (
        _LINES,
        [
            (
                "for",
                3,
                [
                    ("readout", None, 1, 1, 0, 200, [440], False),
                    ("sync", None, [0, 1]),
                    ("if", [("drive", None, 0, 0, 400, 40, [440], False)], []),
                    ("sync", None, [0, 1]),
                ],
            )
        ],
        {},
    ),
    "runtime_wait": (
        _LINES,
        [
            ("readout", None, 1, 1, 0, 200, [], False),
            ("submit", None, 0, 400, 4, []),
            ("answer", None, 0, 512, [], "bounded"),
            ("sync", None, [0, 1]),
            ("wait", None, 0, -1, 512, 80, [], True),
            ("drive", None, 0, 0, 592, 40, [], False),
        ],
        {},
    ),
    "two_controllers": (
        _LINES,
        [
            ("drive", None, 0, 0, 0, 40, [], False),
            ("sync", None, [0, 1]),
            ("readout", None, 1, 1, 40, 200, [], False),
            ("sync", None, [0, 1]),
            ("if", [("drive", None, 0, 0, 540, 40, [], False)], []),
        ],
        {},
    ),
    # The module as scheduled names no qudit of a system: its lines are
    # those of the entry's arguments.
    "kept": (
        [("drive", -1), ("drive", -1)],
        [
            ("call", "x", 0, [], (0,)),
            ("for", 3, [("call", "late", 0, [40], (0, 1))]),
            ("call", "x", 120, [], (1,)),
        ],
        {
            "x": [("drive", None, 0, 0, 0, 40, [], False)],
            "late": [
                ("drive", None, 1, 1, 0, 40, [], False),
                ("sync", None, [0, 1]),
                ("shift_phase", None, -1, 0, 40, 0, [], False, 0.5),
                ("drive", None, 0, 0, 40, 24, [], False),
                ("shift_phase", None, -1, 0, 64, 0, [], False, 0.25),
            ],
        },
    ),
}


@pytest.mark.parametrize("name", SIX)
def test_the_tree_of_six_programs(name):
    assert read(SIX[name]()).tree() == EXPECTED[name]


@pytest.mark.parametrize("name", [name for name in SIX if name != "kept"])
def test_six_programs_agree_with_the_two_other_trees(name):
    agree(SIX[name]())


# ── More shapes, against the two other trees ────────────────────────────────


@pulse.classical(link="controller", max_latency_ns=400, latency_mode="blocking")
def decode(bits: pulse.Bits) -> pulse.Bits:
    return [bits[0]]


@pulse.classical(link="controller", max_latency_ns=200)
def note(bits: pulse.Bits) -> pulse.Bits:
    return [bits[0]]


@pulse.classical(link="controller", max_latency_ns=200)
def settings(bits: pulse.Bits) -> tuple[float, float, float]:
    return 0.1 * bits[0], 1.0e5 * bits[0], 40.0 + bits[0]


@pulse.kernel
def loops_in_loops(a, b):
    d = get_drive_line(a)
    r = get_readout_line(a)
    e = get_drive_line(b)
    set_frequency(e.tone, 5.102e9)
    for _ in range(3):
        set_phase(d.tone, 0.2)
        for _ in range(5):
            drive(d, gaussian(16, 0.1, 4.0))
            shift_phase(d.tone, 0.3)
            shift_frequency(e.tone, 1.0e6)
            drive(e, square(8, 0.1))
        sync(d, r, e)
        m = readout(r, square(40, 0.05))
        sync(d, r, e)
        if m:
            drive(e, drag(16, 0.2, 4.0, 0.1))
        else:
            drive(d, square(8, 0.1))
            wait(e, 12)


@pulse.kernel
def blocking_rounds(a, b):
    d = get_drive_line(a)
    ro = get_readout_line(a)
    for _ in range(4):
        m = readout(ro, square(100, 0.05))
        decode.submit([m]).result()
        drive(d, square(20, 0.3))


@pulse.kernel
def a_submission_nothing_waits_for(a, b):
    d = get_drive_line(a)
    e = get_drive_line(b)
    ro = get_readout_line(a)
    for _ in range(4):
        m = readout(ro, square(70, 0.05))
        note.submit([m])
        decode.submit([m]).result()
        drive(e, square(12, 0.2))
        drive(d, square(20, 0.3))


@pulse.kernel
def an_arm_on_an_answer(a, b):
    d = get_drive_line(a)
    ro = get_readout_line(a)
    for _ in range(4):
        m = readout(ro, square(80, 0.05))
        if decode.submit([m]).result()[0]:
            drive(d, square(20, 0.3))


@pulse.kernel
def values_of_an_answer(a, b):
    d = get_drive_line(a)
    ro = get_readout_line(a)
    m = readout(ro, square(100, 0.05))
    amp, detuning, delay = settings.submit([m]).result()
    shift_frequency(d.tone, detuning)
    drive(d, square(20, amp * 0.5))
    wait(d, delay, bounds=(8, 400))
    shift_phase(d.tone, amp)
    drive(d, square(20, 0.2))


@pulse.kernel
def an_answer_with_a_timeout(a, b):
    d = get_drive_line(a)
    ro = get_readout_line(a)
    m = readout(ro, square(100, 0.05))
    ok, fix = note.submit([m]).result(timeout=300 * pulse.ns)
    sync(d, ro)
    if ok:
        drive(d, square(20, 0.3))


@pulse.classical(link="host", max_latency_ns=200)
def log(bits: pulse.Bits) -> pulse.Bits:
    return [bits[0]]


@pulse.kernel
def two_links(a, b):
    d = get_drive_line(a)
    ro = get_readout_line(a)
    m = readout(ro, square(100, 0.05))
    log.submit([m])
    ok, fix = note.submit([m]).result(timeout=300 * pulse.ns)
    sync(d, ro)
    if ok:
        drive(d, square(20, 0.3))


def test_a_submission_and_an_answer_name_their_link():
    control = pulse.ControlSystem(links=_TWO_LINKS)
    program = pulse.compile(two_links, control_system=control).lower(Q[0], Q[1])
    _, nodes, _ = agree(program._module)
    exported = program.export_to_controller()["events"]
    for kind, count_ in (("submit", 2), ("answer", 1)):
        links = [node[2] for node in nodes if node[0] == kind]
        assert links == [e["line"] for e in exported if e["kind"] == kind]
        assert len(links) == count_
    assert sorted(node[2] for node in nodes if node[0] == "submit") == [0, 1]


@pulse.classical(link="controller", max_latency_ns=200, latency_mode="timeout", timeout_ns=300)
def guess(bits: pulse.Bits) -> pulse.Bits:
    return [bits[0]]


@pulse.kernel
def three_modes(a, b):
    d = get_drive_line(a)
    ro = get_readout_line(a)
    for _ in range(3):
        m = readout(ro, square(80, 0.05))
        decode.submit([m]).result()
        flip = note.submit([m]).result()
        ok, late = note.submit([m]).result(timeout=300 * pulse.ns)
        guess.submit([m]).result()
        if flip[0]:
            drive(d, square(20, 0.3))
        if ok:
            drive(d, square(20, 0.2))


_CHANGES = ("shift_phase", "set_phase", "shift_frequency", "set_frequency")
# Each kernel with the kinds of node its tree has to hold, and the modes
# its answers take: a function's latency mode, or "timeout" for a wait
# with a timeout of its own.
SHAPES = {
    loops_in_loops: (("for", "if", "sync", "wait", *_CHANGES), set()),
    blocking_rounds: (("for", "submit", "answer"), {"blocking"}),
    a_submission_nothing_waits_for: (("for", "submit", "answer"), {"blocking"}),
    an_arm_on_an_answer: (("for", "if", "submit", "answer"), {"blocking"}),
    values_of_an_answer: (
        ("submit", "answer", "wait", "shift_phase", "shift_frequency"),
        {"bounded"},
    ),
    an_answer_with_a_timeout: (("if", "sync", "submit", "answer"), {"timeout"}),
    three_modes: (("for", "if", "submit", "answer"), {"blocking", "bounded", "timeout"}),
}


def _lowered(kernel, schedule: str = "asap") -> Any:
    control = pulse.ControlSystem(links=_LINKS)
    compiled = pulse.compile(kernel, control_system=control, schedule=schedule, unroll_threshold=0)
    return compiled.lower(Q[0], Q[1])


def answers(nodes: list[Any], rounds: tuple[int, ...] = ()) -> list[tuple[int, int, str]]:
    """``(link, start, mode)`` of every answer of *nodes* in every round of
    the loops around it (*rounds*: the round of each, outermost first), with
    both arms of each branch: the answers the controller export lists."""
    out: list[tuple[int, int, str]] = []
    for node in nodes:
        if node[0] == "answer":
            _, _, link, start, shifts, mode = node
            moved = sum(k * shift for k, shift in zip(rounds, shifts, strict=True))
            out.append((link, start + moved, mode))
        elif node[0] == "for":
            for round_ in range(node[1]):
                out += answers(node[2], (*rounds, round_))
        elif node[0] == "if":
            out += answers(node[1], rounds) + answers(node[2], rounds)
    return out


@pytest.mark.parametrize("kernel", SHAPES, ids=lambda kernel: kernel.__name__)
@pytest.mark.parametrize("schedule", ("asap", "alap"))
def test_more_shapes_agree_with_the_two_other_trees(kernel, schedule):
    module = _lowered(kernel, schedule)._module
    _, nodes, _ = agree(module)
    kinds, modes = SHAPES[kernel]
    assert all(count(nodes, (kind,)) for kind in kinds)
    assert {mode for _, _, mode in answers(nodes)} == modes
    assert count(nodes, ("submit",)) >= count(nodes, ("answer",))


@pytest.mark.parametrize("kernel", SHAPES, ids=lambda kernel: kernel.__name__)
@pytest.mark.parametrize("schedule", ("asap", "alap"))
def test_every_answer_takes_the_mode_the_export_gives_it(kernel, schedule):
    """The tree alone gives each answer's mode: every answer of every
    round, with its link, start and mode, is an answer of the controller
    export with the same ``line``, ``start_cycles`` and ``wait``."""
    program = _lowered(kernel, schedule)
    _, nodes, _ = read(program._module).tree()
    exported = [
        (e["line"], e["start_cycles"], e["wait"])
        for e in program.export_to_controller()["events"]
        if e["kind"] == "answer"
    ]
    assert sorted(answers(nodes)) == sorted(exported)


@pytest.mark.parametrize("kernel", (values_of_an_answer, an_answer_with_a_timeout))
def test_an_answer_that_does_not_block_is_a_node_with_its_link_and_start(kernel):
    """Every answer is a node, blocking or not, with its link, start and
    mode as the export has them; ``site_tree()`` has a node only for a
    blocking one."""
    program = _lowered(kernel)
    module = program._module
    _, nodes, _ = read(module).tree()
    exported = program.export_to_controller()["events"]
    for kind in ("submit", "answer"):
        listed = [(e["line"], e["start_cycles"]) for e in exported if e["kind"] == kind]
        assert len(listed) == 1
        assert listed == [(node[2], node[3]) for node in nodes if node[0] == kind]
    modes = [e["wait"] for e in exported if e["kind"] == "answer"]
    assert modes != ["blocking"]
    assert modes == [node[5] for node in nodes if node[0] == "answer"]
    assert ("answer",) not in module.site_tree()[1]


def _with_the_timed_wait_blocking(text: str) -> str:
    """*text* with its one wait that has a timeout of its own and does not
    block marked ``classical.blocking`` too."""
    (timed,) = [
        line
        for line in text.splitlines()
        if "classical.wait" in line and "timeout_ns" in line and "classical.blocking" not in line
    ]
    assert "{classical.device" in timed
    edited = timed.replace("{classical.device", "{classical.blocking, classical.device", 1)
    return text.replace(timed, edited, 1)


def test_a_wait_that_blocks_and_has_a_timeout_of_its_own_is_read_as_blocking():
    """A wait for an answer written by hand with both ``classical.blocking``
    and a ``timeout_ns`` of its own: the verifier takes it, and the export
    reads it as blocking. So does the tree, and ``site_tree()`` lists it with
    the answers that block."""
    from collections import Counter

    program = _lowered(three_modes)
    module = native.MLIRPipeline().parse_to_module(_with_the_timed_wait_blocking(program.mlir()))
    module.run_passes(["pulse-verify"])
    _, nodes, _ = read(module).tree()
    # The export of the same program with the edited module.
    edited_program = program._with_values(())
    edited_program._module = module
    exported = [
        (e["line"], e["start_cycles"], e["wait"])
        for e in edited_program.export_to_controller()["events"]
        if e["kind"] == "answer"
    ]
    assert sorted(answers(nodes)) == sorted(exported)
    # The edited wait blocks in each of the loop's three rounds.
    before = Counter(mode for *_, mode in answers(read(program._module).tree()[1]))
    after = Counter(mode for *_, mode in answers(nodes))
    assert after["blocking"] == before["blocking"] + 3
    assert after["timeout"] == before["timeout"] - 3
    assert as_sites(nodes) == module.site_tree()[1]


@pulse.kernel
def echo(qudit, window):
    line = get_drive_line(qudit)
    lead = (window - 40) // 2
    wait(line, lead)
    drive(line, square(40, 0.1))
    wait(line, window - 40 - lead)


@pulse.kernel
def uneven_rounds(a, b):
    da = get_drive_line(a)
    db = get_drive_line(b)
    for _ in range(4):
        drive(da, square(40, 0.1))
        drive(db, square(400, 0.1))
        sync(da, db)
        drive(da, square(40, 0.1))


def _numbers(nodes: list[Any]) -> list[int]:
    """The numbers of the numbered operations of *nodes*."""
    found: list[int] = []
    for node in nodes:
        if node[0] == "for":
            found += _numbers(node[2])
        elif node[0] == "if":
            found += _numbers(node[1]) + _numbers(node[2])
        elif node[1] is not None:
            found.append(node[1])
    return found


@pytest.mark.parametrize("fill", (None, echo), ids=("no fill", "a fill"))
def test_numbered_operations_have_their_numbers(monkeypatch, fill):
    """Idle replacement numbers the operations it traces: the tree has
    each number where ``site_tree()`` has it."""
    import cudaq_pulse._idle_windows as idle_windows

    read = idle_windows.read
    numbers: list[list[int]] = []

    def reading(module):
        _, nodes, _ = agree(module)
        numbers.append(_numbers(nodes))
        return read(module)

    monkeypatch.setattr(idle_windows, "read", reading)
    rule = pulse.IdleReplacement(fill, threshold=100)
    program = pulse.compile(uneven_rounds).replace_idle(rule).lower(Q[0], Q[1])
    assert program.idle_windows
    assert any(len(set(found)) >= 4 for found in numbers)


def test_a_written_operation_has_a_negative_number_and_a_loop_of_no_rounds_none():
    """A site record with a column is an operation written into an idle
    window, numbered below zero; a loop whose bounds give no round has 0
    trips. Both as ``site_tree()`` reads them."""
    drives = f"{_DRIVE} -> {_T}"
    text = f"""
module {{
  func.func @kernel(%q: !pulse.qudit) {{
    %d, %t = pulse.get_drive_line %q : (!pulse.qudit) -> ({_T})
    %n = arith.constant 40 : i64
    %amp = arith.constant 0.25 : f64
    %zero = arith.constant 0.0 : f64
    %w = pulse.square %n, %amp, %zero : i64, f64, f64 -> !pulse.waveform
    %d1, %t1 = pulse.drive %d, %w, %t <{{duration_cycles = 40 : i64, start_cycles = 0 : i64}}> :
          {drives} loc("pulse.site":7:0)
    %d2, %t2 = pulse.drive %d1, %w, %t1 <{{duration_cycles = 40 : i64, start_cycles = 40 : i64}}> :
          {drives} loc("pulse.site":5:1)
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c3 = arith.constant 3 : index
    %out:2 = scf.for %i = %c3 to %c0 step %c1 iter_args(%l = %d2, %lt = %t2) -> ({_T}) {{
      %l1, %lt1 = pulse.drive %l, %w, %lt
            <{{duration_cycles = 40 : i64, start_cycles = 80 : i64}}> : {drives}
      scf.yield %l1, %lt1 : {_T}
    }}
    return
  }}
}}
"""
    _, nodes, _ = agree(native.MLIRPipeline().parse_to_module(text))
    assert [node[:2] for node in nodes] == [("drive", 7), ("drive", -6), ("for", 0)]
    assert [node[:2] for node in nodes[2][2]] == [("drive", None)]


def test_a_loop_whose_rounds_are_known_only_at_run_time_has_none_rounds():
    """A loop up to a function argument runs a number of rounds known only
    when the program runs: its node says None, never 0. ``site_tree()`` and
    ``event_tree()`` read such a loop as one of 0 rounds."""
    text = f"""
module {{
  func.func @kernel(%q: !pulse.qudit, %n: index) {{
    %d, %t = pulse.get_drive_line %q : (!pulse.qudit) -> ({_T})
    %len = arith.constant 40 : i64
    %amp = arith.constant 0.25 : f64
    %zero = arith.constant 0.0 : f64
    %w = pulse.square %len, %amp, %zero : i64, f64, f64 -> !pulse.waveform
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %out:2 = scf.for %i = %c0 to %n step %c1 iter_args(%l = %d, %lt = %t) -> ({_T}) {{
      %l1, %lt1 = pulse.drive %l, %w, %lt <{{duration_cycles = 40 : i64, start_cycles = 0 : i64}}> :
            {_DRIVE} -> {_T}
      scf.yield %l1, %lt1 : {_T}
    }}
    return
  }}
}}
"""
    module = native.MLIRPipeline().parse_to_module(text)
    lines, nodes, definitions = read(module).tree()
    body = [("drive", None, 0, 0, 0, 40, [0], False)]
    assert (lines, nodes, definitions) == ([("drive", -1)], [("for", None, body)], {})
    # The two other readings, unchanged: 0 rounds.
    assert module.site_tree() == (lines, [("for", 0, body)])
    assert module.event_tree(-1) == ([(0, [("drive", 0, -1, 0, 40, [0])])],)


# ── The scheduled kernels of other test files ───────────────────────────────

_ROOT = Path(__file__).resolve().parent.parent
_EXAMPLES = _ROOT / "examples"
_OTHER_FILES = (
    "tests/test_controller_structured.py",
    "tests/test_controller_rolled_loops.py",
    "tests/test_frames.py",
)
#: The tests of those files in two parts, each a case of its own, so that
#: CI's shards run them side by side. Each part is pytest's arguments and
#: what it finds at least: programs with a tree of their own in a whole tree
#: (252 and 199 when written; 182 for the first once the examples swept
#: their waits and durations as float values, one program for every value),
#: programs made by the tests that run no example script (43 and 199, in a
#: whole tree and in a wheel's copy of the tests alike), and node kinds;
#: together at least 300 programs and every kind of node a tree has. A
#: wheel's copy holds only the examples
#: test-sources lists, so it is held to the second count alone. The structured export of the
#: flux CZ example is left out: its programs all hold a coupling line, which
#: the Recorder passes over, and it took 500 to 860 s of the 600 to 960.
_FLUX_CZ = (
    "tests/test_controller_structured.py::"
    "test_unrolling_each_program_an_example_lowers_gives_its_flat_export"
    "[transmon/transmon_surface17_flux_cz.py]"
)
_PARTS = {
    "structured": (
        (_OTHER_FILES[0], f"--deselect={_FLUX_CZ}"),
        175,
        40,
        {"for", "if", "sync", "submit", "answer", "wait", "shift_phase"},
    ),
    # Under rcp and alap_rcp each op takes the lane freed last of those free
    # when it is ready, so more of these kernels schedule alike under two
    # policies and fewer distinct programs are seen: 179 where there were
    # 190.
    "rolled_loops_and_frames": (
        _OTHER_FILES[1:],
        175,
        175,
        {"for", "if", "sync", "wait", "shift_phase"},
    ),
}


class Recorder:
    """A pytest plugin that compares the three trees of every scheduled
    kernel made while the tests of other files run, and writes what it
    found to the file *out* when the run ends."""

    def __init__(self, out: str) -> None:
        from cudaq_pulse import compiler

        self.out = out
        self.modules = 0
        self.coupled = 0
        self.trees: set[str] = set()
        # The trees made by tests that run no example script: a wheel's copy
        # of the tests holds those tests whole, but only the examples
        # test-sources lists.
        self.not_examples: set[str] = set()
        self.example = False
        self.kinds: dict[str, int] = {}
        self.differ: list[str] = []
        made = compiler.ScheduledKernel.__init__

        def recording(kernel, *args, **kwargs):
            made(kernel, *args, **kwargs)
            # A program that holds a coupling line is read by the coupled
            # walk, which names such a line by the lowest of its qudits;
            # agree() compares the trees of programs without one.
            if any(line.role == "coupling" for line in kernel.lines):
                self.coupled += 1
                return
            self.check(kernel._module)

        compiler.ScheduledKernel.__init__ = recording

    def check(self, module: Any) -> None:
        # A pulse on a coupling line is a node of its qudits in the site
        # tree, which tests/test_coupling_* compare: not here.
        if any(line[0] == "coupling" for line in read(module).tree()[0]):
            return
        self.modules += 1
        try:
            lines, nodes, _ = agree(module)
        except Exception as error:  # every difference is reported, whatever it is
            self.differ.append(f"{type(error).__name__}: {str(error)[:2000]}")
            return
        text = repr((lines, nodes))
        if not self.example:
            self.not_examples.add(text)
        if text in self.trees:
            return
        self.trees.add(text)

        def note_kinds(nodes: list[Any]) -> None:
            for node in nodes:
                self.kinds[node[0]] = self.kinds.get(node[0], 0) + 1
                if node[0] == "for":
                    note_kinds(node[2])
                elif node[0] == "if":
                    note_kinds(node[1])
                    note_kinds(node[2])

        note_kinds(nodes)

    def pytest_runtest_setup(self, item) -> None:
        params = getattr(item, "callspec", None)
        self.example = params is not None and any(
            isinstance(value, Path) and _EXAMPLES in value.parents
            for value in params.params.values()
        )

    def pytest_sessionfinish(self, session, exitstatus) -> None:
        found = {
            "modules": self.modules,
            "programs": len(self.trees),
            "not_examples": len(self.not_examples),
            "kinds": self.kinds,
            "differ": self.differ[:20],
            "differing": len(self.differ),
        }
        Path(self.out).write_text(json.dumps(found))


@pytest.mark.level2
@pytest.mark.parametrize("part", _PARTS)
def test_the_trees_agree_on_the_scheduled_kernels_of_other_test_files(tmp_path, part):
    """Every kernel the tests of the structured export, of the rolled loops
    and of the tone rules schedule, at level 2: its tree is ``site_tree()``
    on what that has and, read flat, ``event_tree(-1)``. The files run in
    parts (_PARTS)."""
    files, least, least_not_examples, kinds = _PARTS[part]
    out = tmp_path / "found.json"
    code = (
        "import sys, pytest; from tests import test_program_tree as t; "
        "pytest.main(sys.argv[2:], plugins=[t.Recorder(sys.argv[1])])"
    )
    # Every combination of the tests cut to all pairs (tests/_pairwise.py):
    # their programs are the corpus here.
    options = ["-q", "-p", "no:cacheprovider", "--level", "2", "-m", "not gpu", "--full-products"]
    subprocess.run(
        [sys.executable, "-c", code, str(out), *files, *options],
        cwd=_ROOT,
        # The options are the ones written here: the CI run's PYTEST_ADDOPTS would
        # start worker processes (-n), which load no Recorder.
        env={
            **{k: v for k, v in os.environ.items() if k != "PYTEST_ADDOPTS"},
            "PYTHONDONTWRITEBYTECODE": "1",
        },
        capture_output=True,
        timeout=3000,
        check=False,
    )
    found = json.loads(out.read_text())
    assert found["differing"] == 0, found["differ"]
    # A wheel's copy of the tests lacks most examples, whose tests make most
    # programs of the structured part.
    shown = json.dumps(found, sort_keys=True)
    assert found["not_examples"] >= least_not_examples, shown
    assert found["programs"] >= least or not whole_tree(), shown
    assert kinds <= set(found["kinds"]), shown


# ── Calls ───────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("policy", POLICIES)
def test_a_module_with_calls_read_flat_is_its_event_tree(policy):
    """For the generated programs with their gates as calls: the calls, the
    loops and each called function's drives, readouts and waits are those
    of ``event_tree()``, and each line has its qudit. (A node per
    operation of the module's text: test/Python/program_tree_calls_counts.py.)"""
    for program in PROGRAMS:
        module = kept(program.text("kept"), policy)
        tree = read(module).tree()
        assert as_event_tree(tree) == module.event_tree(-1)


@pytest.mark.parametrize("policy", POLICIES)
def test_the_tree_read_through_its_calls_is_the_written_out_schedule(policy):
    """The events of a call are its definition's, each later by the call's
    start and on the call's lines: read so, the tree gives the events, in
    the order, of the program with every call written out."""
    system = pulse.quantum_system("transmon_surface17")
    for program in PROGRAMS[::5]:
        module = kept(program.text("kept"), policy)
        through = schedule_of(as_event_tree(read(module).tree()), ScheduledEvent)
        loaded = pulse.load(module.print(), entry="kernel", qudits=system.qudits[: program.qudits])
        written = [dataclasses.replace(event, qudit=-1) for event in loaded.schedule]
        assert list(through) == written


def _written_out(tree: tuple[Any, ...]) -> list[Any]:
    """The nodes of *tree* with each call replaced by its definition's
    nodes, on the call's lines and later by the call's start; a tone that
    is the function's k-th tone argument is taken as the tone of the
    call's k-th line (so for calls that pass each line with its own tone).
    Starts only: the shifts of a call's operations are the call's."""
    _, nodes, definitions = tree

    def placed(body: list[Any], start: int, shifts: list[Any], lines: tuple[int, ...]) -> list[Any]:
        out: list[Any] = []
        for node in body:
            if node[0] == "sync":
                out.append(("sync", node[1], [lines[k] for k in node[2]]))
                continue
            kind, op, line, tone, at, duration, _, variable, *amount = node
            line = lines[line] if line >= 0 else -1
            tone = lines[tone] if tone >= 0 else -1
            out.append((kind, op, line, tone, start + at, duration, shifts, variable, *amount))
        return out

    def walk(body: list[Any]) -> list[Any]:
        out: list[Any] = []
        for node in body:
            if node[0] == "call":
                _, callee, start, shifts, lines = node
                out += placed(definitions[callee], start, shifts, lines)
            elif node[0] == "for":
                out.append(("for", node[1], walk(node[2])))
            else:
                out.append(node)
        return out

    return walk(nodes)


@pytest.mark.parametrize("policy", POLICIES)
def test_the_tree_with_its_calls_written_out_is_the_tree_of_sites_of_the_written_out_module(policy):
    """What a definition's nodes say of lines, tones, syncs and tone
    changes, against the pass that writes calls out: the nodes of each call
    put where the call is are ``site_tree()``'s nodes of the module with
    its calls written out."""
    compared = 0
    for program in PROGRAMS:
        module = kept(program.text("kept"), policy)
        tree = read(module).tree()
        module.run_passes(["pulse-expand-calls"])
        lines, sites = module.site_tree()
        assert tree[0] == lines
        assert as_sites(_written_out(tree)) == sites
        compared += count(sites)
    assert compared > 1000


@pytest.mark.parametrize("policy", ("rcp", "alap_rcp"))
def test_a_copy_under_the_limits_is_a_definition_and_its_source_no_program(policy):
    """A readout gate of two qudits under one readout at once: its call
    runs the copy @measure.limit4.1. The tree's root holds the shot's own
    call and drives, never @measure's syncs and readouts, though no call
    names @measure any more; the copy is a definition, and so is @measure,
    as ``event_tree()`` lists them. Read through its calls, the tree gives
    the loaded program's schedule."""
    from tests.test_calls_kept_copies import measure_shot, scheduled

    text = scheduled(measure_shot(), policy, max_drives=4, max_readouts=1)
    module = native.MLIRPipeline().parse_to_module(text)
    tree = read(module).tree()
    lines, nodes, definitions = tree
    assert [node[0] for node in nodes] == ["call", "drive", "drive"]
    assert nodes[0][1] == "measure.limit4.1"
    assert set(definitions) == {"measure", "measure.limit4.1"}
    assert count(definitions["measure.limit4.1"], ("readout",)) == 2
    assert as_event_tree(tree) == module.event_tree(-1)
    system = pulse.quantum_system("transmon_surface17")
    through = schedule_of(as_event_tree(tree), ScheduledEvent)
    loaded = pulse.load(text, entry="shot", qudits=system.qudits[:2])
    assert list(through) == [dataclasses.replace(event, qudit=-1) for event in loaded.schedule]


def test_a_definition_names_lines_and_tones_by_their_place_among_its_arguments():
    lines, nodes, definitions = read(kept(_rounds_of_x_and_rz(7))).tree()
    assert lines == [("drive", -1), ("drive", -1)]
    # rz only changes a tone: its calls are written in place, each change
    # naming the tone of the line its call passed.
    assert definitions == {"x": [("drive", None, 0, 0, 0, 40, [], False)]}
    assert [node[0] for node in nodes] == ["shift_phase", "for"]
    body = nodes[1][2]
    assert [node[0] for node in body] == ["call", "shift_phase", "shift_phase"]
    assert (body[0][1], body[0][4]) == ("x", (0,))
    assert [node[3] for node in body[1:]] == [0, 1]
    # A tone is the place of its argument among the function's tones,
    # whichever line's tone a call passes: here the second line's.
    lines_tone = "!pulse.drive_line, !pulse.drive_line, !pulse.tone"
    own = (
        "module {\n"
        "  func.func private @both(%d: !pulse.drive_line, %e: !pulse.drive_line, %u: !pulse.tone)"
        f" -> ({lines_tone}) attributes {{pulse.length_cycles = 0 : i64, {_TIMED}}} {{\n"
        "    %p = arith.constant 0.5 : f64\n"
        "    %u1 = pulse.shift_phase %u, %p <{duration_cycles = 0 : i64, start_cycles = 0 : i64}>"
        " : !pulse.tone, f64 -> !pulse.tone\n"
        "    %s:2 = pulse.sync %e, %d : !pulse.drive_line, !pulse.drive_line"
        " -> !pulse.drive_line, !pulse.drive_line\n"
        f"    return %s#1, %s#0, %u1 : {lines_tone}\n  }}\n"
        "  func.func @kernel(%q: !pulse.qudit, %other: !pulse.qudit) {\n"
        f"    %a, %at = pulse.get_drive_line %q : (!pulse.qudit) -> ({_T})\n"
        f"    %b, %bt = pulse.get_drive_line %other : (!pulse.qudit) -> ({_T})\n"
        f"    %r:3 = pulse.call @both(%a, %b, %bt) : ({lines_tone}) -> ({lines_tone})\n"
        "    return\n  }\n}\n"
    )
    _, nodes, definitions = read(kept(own)).tree()
    assert nodes == [("call", "both", 0, [], (0, 1))]
    assert definitions == {
        "both": [("shift_phase", None, -1, 0, 0, 0, [], False, 0.5), ("sync", None, [1, 0])]
    }


def test_a_modules_definitions_are_held_once():
    lines, nodes, definitions = read(SIX["kept"]()).tree()
    assert list(definitions) == ["x", "late"]
    assert count(nodes, ("call",)) == 3
    # No operation of a definition is at the top level.
    assert count(nodes) == 4 and [node[0] for node in nodes] == ["call", "for", "call"]


# ── Size ────────────────────────────────────────────────────────────────────


def _with_trips(nodes: list[Any], trips: int) -> list[Any]:
    return [("for", trips, node[2]) if node[0] == "for" else node for node in nodes]


def test_the_tree_does_not_grow_with_the_rounds():
    few = read(_rolled(3)).tree()
    many = read(_rolled(100_000)).tree()
    assert count(few[1]) == count(many[1]) == 6
    assert _with_trips(few[1], 100_000) == many[1] and few[0] == many[0]
    few = read(kept(three_calls(3))).tree()
    many = read(kept(three_calls(100_000))).tree()
    assert count(few[1]) == count(many[1]) == 4
    assert few[2] == many[2] and few[0] == many[0]
    assert [node[0] for node in many[1]] == ["call", "for", "call"] and many[1][1][1] == 100_000


# ── Loaded on first use ─────────────────────────────────────────────────────

_WALK = "cudaq_pulse.backends._walk_native"


def _loaded_after(code: str) -> list[str]:
    """The modules of cudaq_pulse a fresh interpreter has after *code*."""
    report = "; import json, sys; print(json.dumps(sorted(sys.modules)))"
    run = subprocess.run(
        [sys.executable, "-c", code + report],
        capture_output=True,
        text=True,
        timeout=600,
        check=True,
    )
    names = json.loads(run.stdout.splitlines()[-1])
    return [name for name in names if name.startswith("cudaq_pulse")]


def test_importing_the_package_does_not_load_the_walk():
    loaded = _loaded_after("import cudaq_pulse, cudaq_pulse.runtime")
    assert "cudaq_pulse._native._cudaq_pulse_native" in loaded
    assert _WALK not in loaded


def test_importing_the_backends_package_does_not_load_the_walk():
    """The walk's module sits in ``cudaq_pulse/backends/``; importing that
    package and using its names loads no native code of its own."""
    loaded = _loaded_after(
        "import cudaq_pulse.backends as b; from cudaq_pulse.backends import get; "
        "b.available(); b.register('walk_probe', object); b.unregister('walk_probe')"
    )
    assert "cudaq_pulse.backends" in loaded
    assert _WALK not in loaded


def test_the_walk_is_loaded_by_importing_it():
    assert _WALK in _loaded_after(f"import {_WALK}")


def test_the_walk_reads_a_pulse_module_only():
    with pytest.raises(TypeError, match="reads a PulseModule"):
        read(object())
    with pytest.raises(TypeError):
        Program()


# ── Read once ───────────────────────────────────────────────────────────────


def test_a_program_is_read_once_and_kept():
    """Every reading of a program reads the copy ``read()`` made: it gives
    the same tree again, also once the module is gone."""
    module = kept(three_calls(3))
    want = module.event_tree(-1)
    program = read(module)
    first = program.tree()
    del module
    assert program.tree() == first and program.tree() is not first
    assert as_event_tree(first) == want


def _with_a_site_on_the_drive(text: str) -> str:
    """*text* with the site 7 on the first drive."""
    end = text.index("\n", text.index("pulse.drive %d, %w, %t") + 80)
    return text[:end] + ' loc("pulse.site":7:0)' + text[end:]


def test_a_program_is_the_module_as_it_was_when_read():
    """A change to the module after ``read()`` is not in the program: it is
    a copy. Reading the module again gives the change."""
    module = kept(_with_a_site_on_the_drive(three_calls(3)))
    program = read(module)
    before = program.tree()
    assert before[2]["x"][0][1] == 7
    module.strip_sites()
    after = read(module).tree()
    assert after[2]["x"][0][1] is None
    assert after == read(kept(three_calls(3))).tree()
    assert program.tree() == before


def test_a_thread_keeps_every_program_it_reads():
    """A thread reads into a context of its own and starts a new one after
    256 programs; the programs read into the one before stay whole."""
    module = kept(three_calls(3))
    want = read(module).tree()
    programs = [read(module) for _ in range(300)]
    assert all(program.tree() == want for program in programs)


def test_programs_are_read_on_any_thread():
    """Threads read programs while others read the programs they made:
    each program gives its own tree, on any thread, also after the thread
    that read it has ended. Without the GIL (free-threaded CPython) the
    readings run at the same time."""
    texts = [three_calls(rounds_) for rounds_ in (1, 2, 3, 4)]
    modules = [kept(text) for text in texts]
    want = [read(module).tree() for module in modules]
    made: list[tuple[int, Program]] = []
    lock = threading.Lock()
    failed: list[BaseException] = []
    start = threading.Barrier(8)

    def work(k: int) -> None:
        try:
            start.wait()
            for step in range(40):
                index = (k + step) % 4
                program = read(kept(texts[index]) if step % 2 else modules[index])
                with lock:
                    made.append((index, program))
                    other, theirs = made[(7 * k + step) % len(made)]
                assert theirs.tree() == want[other]
                assert program.tree() == want[index]
        except BaseException as error:  # noqa: BLE001 - reported below
            failed.append(error)

    threads = [threading.Thread(target=work, args=(k,)) for k in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert not failed, failed
    assert len(made) == 8 * 40
    assert all(program.tree() == want[index] for index, program in made)
    made.clear()


def test_a_program_that_takes_an_expectation_is_refused_by_name():
    """The simulation dialect of an expectation is in no context the walk
    reads into: such a program, which only pulse.simulate takes, is refused
    as the lowerings to the simulators' dialects refuse it."""
    from tests.test_expectation import OSCILLATOR, _photons

    lowered = pulse.compile(_photons()).lower(OSCILLATOR.qudits[0])
    with pytest.raises(RuntimeError, match="takes an expectation .*not built yet"):
        read(lowered._module)
