# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Generated programs that leave loops at run time, against their rounds
written out.

Each seed makes a program of one or two loops (a set of them of three) left at a ``break`` on a
readout (back to back, or one in a loop written out), with turns, retunes
and phase and frequency sets of the lines' tones and of a second tone, before
and after the break, before, between and after the loops, on lines the loops
drive and lines they do not, for one or two controllers or a plain
``Controller()``, each scheduled asap and alap. The second of two loops may
hold other lines than the first; what follows the loops may be synced with
them or not, or be nothing, or, in a set of them, start with an if on what
was read before the loops or in them. On two controllers the loops may hold lines of
both, each controller with exit cycles of its own.
What follows a loop that may be left starts no earlier than where the
program knows whether it was, and what comes before it ends by the first
point it may be left at: the rounds written out hold a sync of every line
there, and end in one where the loop is left or runs out.
For every way out of the loops (each loop left in each of its rounds, or run
out), the program with those rounds written out is the truth: every pulse it
plays must be in ``detail()``, at the start and with the tone the records say
for that way out (``Leave`` and ``Pulse``). The longest of them must be
``timing.latest_end_cycles``, ``max_program_duration`` must refuse the
program just below it and not at it, and a program whose ways out the
controllers accept must not be refused. Programs with a coupling line are
checked for their latest end and limits.

Known, and outside the seeds run here:

- Under alap, a drive that nothing follows, on a controller that is not told
  of the other's loop, ends with the last round of that loop, whichever way
  it is left (seed 871), where the rounds written out end it with the shorter
  program. The guide states it.
- The phase of a tone that a kept loop changes in its rounds can differ from
  that of the rounds written out, in a loop without a break too: seeds 266,
  325, 386, 630, 718, 865 and 873, and 468 and 756 with a third loop. That is
  the placement of tone changes in kept loops, not how one is left, and is
  tested with it.
"""

from __future__ import annotations

import itertools
import math
import random
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

import cudaq_pulse as pulse
import pytest
from cudaq_pulse.classical import Link
from cudaq_pulse.compiler import Leave, Pulse, ToneChange

QS = pulse.quantum_system("transmon_surface17")
TRUTH = 100_000
# Writes the outer loop of a nested shape out and keeps the inner one.
NESTED = 40
SEEDS = range(240)
CHUNKS = 12

_HEADER = """
import cudaq_pulse as pulse
from cudaq_pulse.ops import (
    drive, get_drive_line, get_readout_line, readout, set_frequency, set_phase,
    shift_frequency, shift_phase, square, sync, wait,
)
"""
_SETUP = """\
    d0 = get_drive_line(a)
    r0 = get_readout_line(a)
    d1 = get_drive_line(b)
    r1 = get_readout_line(b)
    x0 = d0.get_calibration(pulse.gates.X)
    ro0 = r0.get_calibration(pulse.gates.READOUT)
    ro1 = r1.get_calibration(pulse.gates.READOUT)
    h1 = d1.get_calibration(pulse.gates.X90)
    t12 = d0.tones[(1, 2)]
    s1 = square(40, 0.1)
"""
# The length of s1, the only pulse of that length.
_SHORT = 40
# q1's drive line, fetched after the loops instead (Shape.late).
_LATE = """\
    d1 = get_drive_line(b)
    h1 = d1.get_calibration(pulse.gates.X90)
"""
_TONES = {"d0": "d0.tone", "d1": "d1.tone", "t12": "t12", "r0": "r0.tone"}
_PULSES = {
    "d0": "drive(d0, x0)",
    "d1": "drive(d1, h1)",
    "t12": "drive(d0, x0, tone=t12)",
    "r0": "readout(r0, ro0)",
}
# Every line of the programs: what a loop that may be left ends in, on the
# controllers that play its lines (on two, the first qudit's).
_EVERY_LINE = "d0, r0, d1, r1"


def _natives() -> dict[str, float]:
    """The frequency each tone starts at, as the export gives it."""
    scope: dict[str, Any] = {}
    exec(  # noqa: S102 - this module's own source
        _HEADER
        + "def k(a, b):\n"
        + _SETUP
        + "    drive(d0, x0)\n    drive(d0, x0, tone=t12)\n    drive(d1, h1)\n"
        + "    readout(r0, ro0)\n",
        scope,
    )
    program = pulse.compile(pulse.kernel(scope["k"]), quantum_system=QS)
    events = [e for e in program.lower(QS.qudits[0], QS.qudits[1]).detail().events]
    found = [e.frequency_hz for e in events if isinstance(e, Pulse)]
    return dict(zip(("d0", "t12", "d1", "r0"), found, strict=True))


@dataclass
class Shape:
    """A generated program: its parts, and for each pulse it plays in
    program order, the loop and round it is in and whether it comes after
    the round's break (None for a pulse outside the loops)."""

    seed: int
    system: str
    rounds: list[int]
    nested: bool
    test: list[str]
    pre: list[str]
    before: list[list[str]]
    after: list[list[str]]
    post: list[str]
    final: list[str]
    loop_lines: str
    limit: bool = False
    # Ops between the two loops.
    between: list[str] = field(default_factory=list)
    # Whether a sync of the first loop's lines follows the loops.
    synced: bool = True
    # The second loop on q1's lines alone, apart from the first's (on two
    # controllers, the second controller's).
    apart: bool = False
    # How many drives of q1 before the loops, on a line the loops do not
    # use, busy past the first one's first leave point.
    busy: int = 0
    # Each controller's loop_exit_cycles.
    exits: tuple[int, int] = (0, 0)
    # q1's drive line first fetched after the loops.
    late: bool = False
    # On two controllers, the loops on q0's drive line and q1's readout
    # line: one loop on both controllers, each with its own exit cycles.
    split: bool = False
    # On two controllers, q1's drive line, which no loop holds, busy past the
    # loops and synced with q0's after them.
    slack: bool = False
    # A readout of q0 before the loops, its outcome `f`.
    early: bool = False
    # Ifs between the sync after the loops and what follows it: the test,
    # and the ops of each arm.
    branches: list[tuple[str, list[str], list[str]]] = field(default_factory=list)
    sources: dict[Any, str] = field(default_factory=dict)
    # The second controller plays after a sync with the first one's loops:
    # only the first can list what follows them.
    meets: bool = False


def _change(r: random.Random, tones: Sequence[str], natives: dict[str, float]) -> str:
    tone = r.choice(tones)
    kind = r.choice(("shift_phase", "shift_phase", "shift_frequency", "set_phase", "set_frequency"))
    if kind == "shift_phase":
        value = r.choice((0.3, -0.7, 1.1))
    elif kind == "shift_frequency":
        value = r.choice((1.0e6, -2.5e6, 3.0e6))
    elif kind == "set_phase":
        value = r.choice((0.4, 1.0))
    else:
        value = natives[tone] + r.choice((2.0e6, -1.0e6))
    return f"{kind}({_TONES[tone]}, {value!r})"


def shape(seed: int, natives: dict[str, float]) -> Shape:
    r = random.Random(seed)
    system = r.choice(("default", "one", "two", "plain"))
    nested = system != "two" and r.random() < 0.12
    loops = 1 if nested else r.choice((1, 1, 2))
    rounds = [20] * 2 if nested else [r.choice((0, 1, 2, 3)) for _ in range(loops)]
    # On two controllers a loop holds only the first qudit's lines, so that
    # leaving it needs no outcome forwarded to the other controller.
    inner = ("d0", "t12", "r0") if system == "two" else ("d0", "t12", "r0", "d1")
    everywhere = ("d0", "t12", "r0", "d1")

    def changes(pool: Sequence[str], most: int) -> list[str]:
        return [_change(r, pool, natives) for _ in range(r.randrange(most + 1))]

    def pulses(pool: Sequence[str], most: int) -> list[str]:
        return [_PULSES[p] for p in r.sample(list(pool), r.randrange(most + 1))]

    count = 1 if nested else loops
    after = []
    for _ in range(count):
        body = changes(inner, 2) + pulses([p for p in inner if p != "r0"], 2)
        r.shuffle(body)
        after.append(body)
    out = Shape(
        seed=seed,
        system=system,
        rounds=rounds,
        nested=nested,
        test=[r.choice(("not m", "m")) for _ in range(count)],
        pre=changes(everywhere, 2),
        before=[changes(inner, 1) for _ in range(count)],
        after=after,
        post=changes(everywhere, 2),
        final=pulses(everywhere, 3) or [_PULSES["d0"]],
        loop_lines="d0, r0" if system == "two" else "d0, r0, d1",
        limit=system == "one" and r.random() < 0.5,
    )
    # Drawn last, so that the shapes above stay those of earlier seeds.
    if loops == 2 and r.random() < 0.5:
        out.between = changes(everywhere, 1) + pulses(everywhere, 2)
        r.shuffle(out.between)
    out.synced = r.random() < 0.7
    if r.random() < 0.15:
        out.post, out.final = [], []
    if loops == 2 and r.random() < 0.3:
        out.apart = True
        out.before[1] = changes(("d1",), 1)
        out.after[1] = changes(("d1",), 2) + pulses(("d1",), 1)
        r.shuffle(out.after[1])
    if system in ("one", "plain") and not nested and not out.apart and r.random() < 0.25:
        # The loops leave q1's drive line alone, and it is busy before them.
        own = ("d0", "t12", "r0")
        out.busy = r.choice((8, 9, 12))
        out.loop_lines = "d0, r0"
        out.before = [changes(own, 1) for _ in range(count)]
        out.after = [changes(own, 2) + pulses(("d0", "t12"), 2) for _ in range(count)]
        for body in out.after:
            r.shuffle(body)
    if system in ("one", "plain") and r.random() < 0.25:
        exit = r.choice((8, 40))
        out.exits = (exit, exit)
    # Drawn after the above, so that the shapes above stay those of earlier
    # seeds: a second controller's own exit cycles; the shorter drive of q1
    # after the break, its rounds then of lines that end apart; q1's drive
    # line fetched after the loops where nothing before them uses it.
    if system == "two" and r.random() < 0.3:
        out.exits = (0, r.choice((8, 40)))
    if r.random() < 0.25:
        out.after = [
            [op.replace("drive(d1, h1)", "drive(d1, s1)") for op in body] for body in out.after
        ]
    if not out.apart and not out.busy and not nested and r.random() < 0.3:
        # Nothing before the loops' end uses q1's drive line.
        def keep(ops: list[str]) -> list[str]:
            return [op for op in ops if "d1" not in op]

        out.loop_lines = "d0, r0"
        out.pre, out.between = keep(out.pre), keep(out.between)
        out.before = [keep(ops) for ops in out.before]
        out.after = [keep(ops) for ops in out.after]
        out.late = True
    if system == "two" and not out.apart and not out.late and r.random() < 0.5:
        out.split = True
        out.loop_lines = "d0, r1"
        out.exits = (0, 40)
    # Drawn last: on two controllers, two loops on the first one's lines, the
    # other's drive line, which no loop holds, busy past where both are left
    # in their first rounds, and after them a sync of q0's drive line with it.
    # Where both loops run out, that sync takes up the slack once, not once
    # for each loop.
    if system == "two" and loops == 2 and not out.apart and not out.late and r.random() < 0.5:
        own = ("d0", "t12", "r0")
        out.split, out.exits, out.loop_lines = False, (0, 0), "d0, r0"
        out.slack = True
        out.busy = r.choice((18, 20, 24, 28))
        out.rounds = [r.choice((1, 2, 3)) for _ in range(2)]
        out.after = [changes(own, 2) + pulses(("d0", "t12"), 2) for _ in range(2)]
        for body in out.after:
            r.shuffle(body)
        out.pre = [op for op in out.pre if "d1" not in op]
        out.between = [op for op in out.between if "d1" not in op]
        out.post = [op for op in out.post if "d1" not in op]
        out.final = ["sync(d0, d1)", _PULSES["d0"], *(op for op in out.final if "d1" not in op)]
    return out


def branch_shape(seed: int, natives: dict[str, float]) -> Shape:
    """Shape `seed` with one or two ifs after its loops: on an outcome read
    before them, on the last one the loops read, the one a loop is left on,
    or on both."""
    out = shape(seed, natives)
    r = random.Random(1_000_000 + seed)
    out.early = True
    own, last = ["d0", "t12"], ["d0", "t12"]
    if out.system != "two" or out.split:
        own = last = ["d0", "t12", "d1"]
    elif out.apart and any(out.rounds[1:]):
        # The second loop's outcome is its own controller's.
        last = ["d1"]
    tests = [("f", own), ("not f", own)]
    if any(out.rounds):
        tests += [("m", last), ("not m", last)]
        if last == own:
            tests.append(("f and m", own))

    def arm(pool: list[str]) -> list[str]:
        ops = [_change(r, pool, natives) for _ in range(r.randrange(2))]
        ops += [_PULSES[r.choice(pool)] for _ in range(r.randrange(3))]
        r.shuffle(ops)
        return ops

    for _ in range(r.choice((1, 1, 2))):
        test, pool = r.choice(tests)
        # A pulse at least: an if of nothing is no if.
        out.branches.append((test, [*arm(pool), _PULSES[r.choice(pool)]], arm(pool)))
    return out


def three_loops(seed: int, natives: dict[str, float]) -> Shape | None:
    """Shape `seed` with a third loop, its round after the break the first
    loop's; None where the shape has not two loops on the same lines."""
    s = shape(seed, natives)
    if len(s.rounds) != 2 or s.apart or s.nested:
        return None
    return replace(
        s,
        rounds=[min(2, n) or 1 for n in s.rounds] + [1 + seed % 2],
        test=[*s.test, "m"],
        before=[*s.before, []],
        after=[*s.after, list(s.after[0])],
        limit=False,
    )


def slack_shape(seed: int, natives: dict[str, float]) -> Shape:
    """Loops on the first of two controllers and a line of the second, busy
    before them for less than their first rounds or past their last, that a
    sync meets after them, between them or both: what follows waits for the
    later of the two on each way out, and takes up what one is later by."""
    r = random.Random(2_000_000 + seed)
    own = ("d0", "t12", "r0")

    def ops(most: int) -> list[str]:
        out = [_change(r, own, natives) for _ in range(r.randrange(2))]
        out += [_PULSES[r.choice(own)] for _ in range(r.randrange(most + 1))]
        r.shuffle(out)
        return out

    count = r.choice((1, 1, 2))
    exit = r.choice((0, 0, 8, 40))
    out = Shape(
        seed=seed,
        system="two",
        nested=False,
        rounds=[r.choice((1, 2, 3)) for _ in range(count)],
        test=[r.choice(("not m", "m")) for _ in range(count)],
        pre=[],
        before=[ops(0) for _ in range(count)],
        after=[
            [op for op in ops(2) if not op.startswith("readout")] or [_PULSES["d0"]]
            for _ in range(count)
        ],
        post=ops(1),
        final=ops(1),
        loop_lines="d0, r0",
        synced=r.random() < 0.7,
        exits=(exit, r.choice((0, 40))),
        slack=True,
        busy=r.randrange(4, 90),
    )
    meet = ["sync(d0, d1)", *([_PULSES["d1"]] * r.randrange(3)), *ops(2)]
    if count == 2 and r.random() < 0.5:
        # The second loop is entered on lines that meet, as its rounds end.
        out.between = [*ops(1), *meet, "sync(d0, r0)"]
        if r.random() < 0.5:
            meet = ["sync(d0, d1)", *ops(1)]
    out.final += [*meet, "sync(d0, r0)", _PULSES["d0"]]
    out.meets = True
    return out


def _lines(ops: Sequence[str], indent: int) -> str:
    pad = " " * indent
    return "".join(f"{pad}{op}\n" for op in ops) or f"{pad}pass\n"


def _line(op: str) -> str:
    """The line a drive or readout of the generator plays on."""
    return op[op.index("(") + 1 : op.index("(") + 3]


def _controller_of(s: Shape, line: str) -> int:
    return 1 if s.system == "two" and line in ("d1", "r1") else 0


def _held(s: Shape, j: int) -> str:
    """Every line loop j holds: every line of the controllers of its own
    that the program uses."""
    if s.system == "two" and not s.split:
        return "d1, r1" if s.apart and j == 1 else "d0, r0"
    setup = set((_SETUP + _LATE).splitlines())
    body = "\n".join(text for text in kept_source(s).splitlines() if text not in setup)
    used = [x for x in _EVERY_LINE.split(", ") if re.search(rf"\b{x}\b", body)]
    return ", ".join(used)


def _views(s: Shape) -> list[tuple[int | None, set[int]]]:
    """The detail() calls a program is checked by, each with the loops it
    lists: on two controllers each controller's own."""
    every = set(range(len(s.rounds)))
    if s.system != "two":
        return [(None, every)]
    if s.meets:
        return [(0, every)]
    if s.split:
        return [(0, every), (1, every)]
    if s.apart:
        return [(0, {0}), (1, {1})]
    return [(0, every), (1, set())]


def _final_sync(s: Shape) -> str:
    """The sync after the loops, and the ifs after it."""
    out = f"    sync({s.loop_lines})\n" if s.synced else ""
    for test, then, other in s.branches:
        out += f"    if {test}:\n" + _lines(then, 8)
        if other:
            out += "    else:\n" + _lines(other, 8)
    return out


def _loop_lines(s: Shape, j: int) -> str:
    return "d1, r1" if s.apart and j == 1 else s.loop_lines


def _between(s: Shape) -> str:
    """What comes between two loops. A second loop apart from the first
    starts its lines together, as the first's do: a rolled loop entered on
    lines that are not (with a tone change in its rounds) is not this
    test's."""
    out = _lines(s.between, 4) if s.between else ""
    return out + ("    sync(d1, r1)\n" if s.apart else "")


def _read(s: Shape, j: int) -> str:
    return "readout(r1, ro1)" if s.split or (s.apart and j == 1) else "readout(r0, ro0)"


def kept_source(s: Shape) -> str:
    setup = _SETUP
    if s.late:
        for text in _LATE.splitlines(keepends=True):
            setup = setup.replace(text, "")
    out = "def k(a, b):\n" + setup + _lines(s.pre, 4) + _busy(s)
    out += f"    drive(d0, x0)\n    sync({s.loop_lines})\n"
    loops = []
    for j in range(len(s.after)):
        lines = _loop_lines(s, j)
        loops.append(
            f"    for _ in range({s.rounds[j]}):\n"
            + _lines(s.before[j], 8)
            + f"        m = {_read(s, j)}\n"
            + f"        sync({lines})\n"
            + f"        if {s.test[j]}:\n            break\n"
            + _lines(s.after[j], 8)
            + f"        sync({lines})\n"
        )
    if s.nested:
        body = loops[0].replace("\n    ", "\n        ")
        out += "    for _ in range(2):\n    " + body
    else:
        out += loops[0] + _between(s) + "".join(loops[1:])
    if s.late:
        out += _LATE
    return out + _final_sync(s) + _lines(s.post, 4) + _lines(s.final, 4)


def written_source(s: Shape, path: Sequence[int]) -> str:
    """The program `s` that leaves loop j in round path[j] (its rounds:
    runs it out), its rounds written out."""
    out = "def k(a, b):\n" + _SETUP + _lines(s.pre, 4) + _busy(s)
    out += f"    drive(d0, x0)\n    sync({s.loop_lines})\n"
    for j, k in enumerate(path):
        n = s.rounds[j]
        body = s.after[0 if s.nested else j]
        before = s.before[0 if s.nested else j]
        lines, read = _loop_lines(s, j), _read(s, j)
        # The rules, as the docs state them. The loop holds every line of
        # its controllers that the program uses, fetched before it or after:
        # where one it does not use is used before it, it starts once all
        # are free; they meet at each leave point,
        # and what follows it on any of them waits for where it is left, the
        # controller's exit cycles after a leave. Run out, what follows
        # still starts no earlier than the first leave point and the exit
        # cycles: a spare line (one of these the rounds do not sync, nor
        # the rest of a round use) counts them from there. Each line takes
        # the exit cycles of its own controller.
        held = _held(s, j)
        first = f"    sync({held})\n"
        exits = {line: s.exits[_controller_of(s, line)] for line in held.split(", ")}
        owners = sorted({_controller_of(s, line) for line in exits})
        spares: dict[str, int] = {}
        for c in owners if n and k == n else ():
            if not s.exits[c]:
                continue
            spare = _spare(s, j, c)
            # Without one, the rule asks nothing: what follows the first
            # leave point in the rounds is longer than the exit cycles (a
            # round after it holds a readout, the rest of the round a pulse).
            if spare is None and n < 2 and not _pulses(body):
                raise _NotWrittenError
            # Nor may the wait there reach past the round's end, where the
            # lines of the other controller would meet it.
            if len(owners) > 1 and n < 2 and not _pulses(body):
                raise _NotWrittenError
            if spare is not None:
                spares[spare] = s.exits[c]
        if n and _used_before(s, j):
            out += first
        for i in range(k):
            out += _lines(before, 4)
            out += f"    m = {read}\n    sync({lines})\n" + first
            if i == 0:
                out += "".join(f"    wait({line}, {e})\n" for line, e in spares.items())
            out += _lines(body, 4) + f"    sync({lines})\n"
        if k < n:
            out += _lines(before, 4)
            out += f"    m = {read}\n    sync({lines})\n"
        if n:
            # The lines meet where the loop is left or runs out; then the
            # lines of each controller meet again its exit cycles later (run
            # out: as its spare line's exit cycles hold them back).
            out += first
            if k < n:
                out += "".join(f"    wait({line}, {e})\n" for line, e in exits.items() if e)
            if k < n or spares:
                for c in owners:
                    own = [line for line in exits if _controller_of(s, line) == c]
                    out += f"    sync({', '.join(own)})\n"
        if j == 0:
            out += _between(s)
    return out + _final_sync(s) + _lines(s.post, 4) + _lines(s.final, 4)


class _NotWrittenError(Exception):
    """No line of the program can count the exit cycles of a way out."""


def _used_before(s: Shape, j: int) -> bool:
    """Whether the kernel uses, before loop j, a line the loop holds and
    does not use."""
    setup = set((_SETUP + _LATE).splitlines())
    text = "\n".join(line for line in kept_source(s).splitlines() if line not in setup)
    at = -1
    # A nested shape's loop is written once, inside the outer one.
    for _ in range(min(j, len(s.after) - 1) + 1):
        at = text.index("\n    for _ in range(", at + 1)
    unused = set(_held(s, j).split(", ")) - set(_loop_lines(s, j).split(", "))
    return any(re.search(rf"\b{line}\b", text[:at]) for line in unused)


def _spare(s: Shape, j: int, controller: int) -> str | None:
    """A line to count the exit cycles of `controller` on from loop j's
    first leave point: one the loop holds on that controller that the
    program plays on (a line that plays nothing is not scheduled), that the
    rest of a round leaves alone (no op on it or its tones), and that its
    rounds do not sync unless it has one round; None where no line is
    such."""
    setup = set((_SETUP + _LATE).splitlines())
    text = "\n".join(line for line in kept_source(s).splitlines() if line not in setup)
    played = {_line(op) for op in re.findall(r"(?:drive|readout)\([a-z0-9]+", text + "(")}
    rest = " ".join(s.after[0 if s.nested else j]).replace("t12", "d0")
    synced = _loop_lines(s, j).split(", ")
    held = _held(s, j).split(", ")
    for line in ("r1", "r0", "d1", "d0"):
        if line not in held or _controller_of(s, line) != controller:
            continue
        if line not in played or re.search(rf"\b{line}\b", rest):
            continue
        # Nor may one that another controller's line meets at the round's end.
        if line in synced and (s.rounds[j] != 1 or s.split):
            continue
        return line
    return None


def _pulses(ops: Sequence[str]) -> list[str]:
    """The drives and readouts of `ops`: each at least as long as the most
    exit cycles drawn."""
    assert _SHORT >= 40
    return [op for op in ops if op.startswith(("drive(", "readout("))]


def _busy(s: Shape) -> str:
    early = "    f = readout(r0, ro0)\n    sync(d0, r0)\n" if s.early else ""
    return "    drive(d1, h1)\n" * s.busy + early


def _system(s: Shape, **limits: Any) -> Any:
    # A loop on both controllers, or a sync after one, syncs lines of each:
    # they lock to one
    # reference clock, so that its syncs line them up to the cycle.
    return _controllers(s.system, s.exits, reference=s.split or s.meets, **limits)


def _controllers(
    system: str, exits: tuple[int, int] = (0, 0), reference: bool = False, **limits: Any
) -> Any:
    if system == "default":
        return QS
    own = [dict(limits, loop_exit_cycles=e) if e else limits for e in exits]
    if system == "one":
        controllers = [pulse.Controller(drive_lines=[0, 1], readout_lines=[0, 1], **own[0])]
    elif system == "two":
        controllers = [
            pulse.Controller(drive_lines=[0], readout_lines=[0], **own[0]),
            pulse.Controller(drive_lines=[1], readout_lines=[1], **own[1]),
        ]
    else:
        controllers = [pulse.Controller(**own[0])]
    return pulse.QuantumSystem.from_dict(
        {
            "name": "transmon_surface17",
            "control_system": pulse.ControlSystem(
                controllers=controllers, reference_clock_ghz=0.01 if reference else None
            ),
        }
    )


def _lower(source: str, system: Any, threshold: int | None = None, schedule: str = "asap") -> Any:
    scope: dict[str, Any] = {}
    exec(_HEADER + source, scope)  # noqa: S102 - the generator's own source
    options = {} if threshold is None else {"unroll_threshold": threshold}
    kernel = pulse.kernel(scope["k"], **options)
    compiled = pulse.compile(kernel, quantum_system=system, schedule=schedule)
    return compiled.lower(system.qudits[0], system.qudits[1])


def _detail(lowered: Any, controller: int | None) -> Any:
    return lowered.detail() if controller is None else lowered.detail(controller=controller)


def _labels(s: Shape, view: tuple[int | None, set[int]]) -> list[tuple[int | None, int, bool, int]]:
    """Each pulse detail() lists for `view` (a controller, or None for
    all, and the loops it lists), in program order: (loop, round, after the
    break, the loops it lists that come before it), every round of a kept
    loop."""
    controller, visible = view

    def kinds(ops: Sequence[str]) -> list[str]:
        return [
            op
            for op in ops
            if op.startswith(("drive(", "readout("))
            and (controller is None or _controller_of(s, _line(op)) == controller)
        ]

    def seen(j: int) -> int:
        return sum(1 for loop in visible if loop < j)

    out: list[tuple[int | None, int, bool, int]] = []
    out += [(None, 0, False, 0) for _ in kinds(s.pre + ["drive(d1, h1)"] * s.busy)]
    out += [(None, 0, False, 0) for _ in kinds(["readout(r0, ro0)"] * s.early)]
    out += [(None, 0, False, 0) for _ in kinds(["drive(d0, x0)"])]
    for j, n in enumerate(s.rounds):
        body = s.after[0 if s.nested else j]
        before = s.before[0 if s.nested else j]
        for k in range(n):
            out += [(j, k, False, seen(j)) for _ in kinds([*before, _read(s, j)])]
            out += [(j, k, True, seen(j)) for _ in kinds(body)]
        if j == 0:
            out += [(None, 0, False, seen(1)) for _ in kinds(s.between)]
    # Python runs the else of `f and m` where either is not: two arms.
    arms = [
        op
        for test, then, other in s.branches
        for op in (*then, *other, *(other if " and " in test else []))
    ]
    out += [(None, 0, False, seen(len(s.rounds))) for _ in kinds([*arms, *s.post, *s.final])]
    return out


def _wrapped(radians: float) -> float:
    return math.remainder(radians, 2 * math.pi)


def _same(a: tuple[Any, ...], b: tuple[Any, ...], arms: bool = False) -> bool:
    """Two pulses alike: start and line, frequency to a mHz, phase to 1e-7.
    With `arms`, the records of `a` may leave to run time (None) what `b`
    gives: arms that leave a tone apart on one way out of a loop can leave it
    alike on another."""
    if arms:
        a = tuple(y if x is None else x for x, y in zip(a, b, strict=True))
    if a[:2] != b[:2] or (a[2] is None) != (b[2] is None) or (a[3] is None) != (b[3] is None):
        return False
    if a[2] is not None and abs(a[2] - b[2]) > 1e-3:
        return False
    return a[3] is None or abs(_wrapped(a[3] - b[3])) < 1e-7


def _in_order(entry: tuple[Any, ...]) -> tuple[Any, ...]:
    """By start and line alone: pulses of one start on one line are in the
    arms of an if, which both programs list in the kernel's order."""
    return entry[:2]


Reader = Callable[[Any, list[list[Leave]], Pulse, int, dict[int, int]], tuple[Any, Any]]


def read_tone(
    detail: Any, groups: list[list[Leave]], event: Pulse, before: int, path: dict[int, int]
):
    """The (frequency, phase) `event` plays at on the way out `path` (loop
    to leave round), by the records: listed for every loop left in its first
    round; ``Pulse.tone_steps_rad`` or ``Pulse.tone_paths`` for the loops in
    ``Pulse.tone_leaves``."""
    if not event.tone_leaves:
        return event.frequency_hz, event.phase_rad
    first = {group[0].index: j for j, group in enumerate(groups) if group}
    ks = tuple(path[first[index]] for index in event.tone_leaves)
    if event.tone_steps_rad:
        steps = sum(k * step for k, step in zip(ks, event.tone_steps_rad, strict=True))
        return event.frequency_hz, event.phase_rad + steps
    return event.tone_paths[ks]


def later(event: Pulse, left: Mapping[int, tuple[int, int, int]]) -> int:
    """How many cycles later than listed `event` starts, by its
    ``ran_out_cycles``: `left` holds each loop before it, by its first
    ``Leave``, as the round it is left in, its number of rounds (then it runs
    out) and its ``round_cycles``."""
    ran = tuple(sorted(first for first, (k, n, _) in left.items() if k == n))
    moved = [0]
    for (ran_out, counted), cycles in event.ran_out_cycles.items():
        if ran_out == ran:
            moved.append(cycles + sum(left[j][0] * left[j][2] for j in counted))
    return max(moved)


def _ways(s: Shape) -> list[tuple[int, ...]]:
    every = list(itertools.product(*(range(n + 1) for n in s.rounds)))
    if len(every) <= 16:
        return every
    picks = [tuple(min(k, n) for n in s.rounds) for k in (0, 1, 2)]
    picks += [tuple(s.rounds)]
    # The longest way leaves each loop in its last round or runs it out.
    picks += itertools.product(*((max(n - 1, 0), n) for n in s.rounds))
    # Each loop run out alone, left in its last round where the others are
    # left in their first, and left first where the others run out.
    for j, n in enumerate(s.rounds):
        for alone, rest in ((n, 0), (max(n - 1, 0), min(1, n)), (0, None)):
            picks.append(
                tuple(
                    alone if i == j else (most if rest is None else min(rest, most))
                    for i, most in enumerate(s.rounds)
                )
            )
    return sorted(set(picks))


def check(
    seed: int, natives: dict[str, float], reader: Reader = read_tone, schedule: str = "asap"
) -> list[str]:
    """What program `seed` gets wrong, as lines of text (empty: nothing),
    both sides scheduled by `schedule`."""
    return check_shape(shape(seed, natives), reader, schedule)


def check_shape(s: Shape, reader: Reader = read_tone, schedule: str = "asap") -> list[str]:
    """What program `s` gets wrong (check)."""
    system = _system(s)
    views = _views(s)
    # Under alap, a round whose lines end apart after the break (q1's
    # shorter drive) keeps the last round's shorter ops where asap puts
    # them, not as late as the round's end allows: a known gap. The rest,
    # the leave points and what follows the loops, is compared.
    policy = schedule
    if s.branches and any(s.rounds):
        # With an if after a loop left at run time, alap places as asap does.
        schedule = "asap"
    elif schedule == "alap" and s.slack and _placed_as_asap(s, system, views):
        # Where something after the loops ends by the earlier of two things
        # that one way out moves apart (a line of another controller that
        # the later loop does not move), the kernel is scheduled as early as
        # possible instead, as the scheduling guide states: compared, in
        # full, with each way out written out and scheduled so.
        schedule = "asap"
    unequal = schedule == "alap" and any("s1" in op for body in s.after for op in body)
    # Loops on two controllers that share no sync: a controller is not told
    # how the other's loop is left, so what it plays is the program left
    # where it lists (another controller's loops left in their first round,
    # as the program is placed).
    truths: dict[int | None, dict[tuple[int, ...], Any]] = {c: {} for c, _ in views}
    for path in _ways(s):
        for controller, visible in views:
            way = tuple(k if j in visible else 0 for j, k in enumerate(path))
            if way in truths[controller]:
                continue
            try:
                truths[controller][way] = lowered = _lower(
                    written_source(s, way), system, TRUTH, schedule
                )
                _detail(lowered, controller)
            except _NotWrittenError:
                continue
            except pulse.PulseError:
                return []  # a way out the controllers refuse: nothing to compare
    try:
        kept = _lower(kept_source(s), system, NESTED if s.nested else None, policy)
        details = [_detail(kept, controller) for controller, _ in views]
    except pulse.PulseError as refused:
        # Under alap, rounds whose lines end apart after the break may not
        # be placed alike: refused as documented, naming that.
        if (
            unequal
            and isinstance(refused, pulse.CompilationError)
            and "must be placed alike" in str(refused)
        ):
            return []
        return [f"refused: {type(refused).__name__}: {' '.join(str(refused).split())[:200]}"]
    problems: list[str] = []
    for view, detail in zip(views, details, strict=True):
        # Under alap, a controller that shares no sync with the other's
        # loops is placed as late as the program's end, which the other's
        # way out sets: compared from where it starts.
        relative = schedule == "alap" and _apart_from_the_loops(s, view[0])
        problems += _check_view(
            s, view, detail, truths[view[0]], reader, relative, unequal, schedule
        )
        if problems:
            return problems
    longest = max(
        truth.timing.latest_end_cycles for each in truths.values() for truth in each.values()
    )
    ended = kept.timing.latest_end_cycles
    if ended != longest:
        problems.append(f"latest end {ended}, written out {longest}")
    if s.limit or (s.system != "default" and (s.branches or len(s.rounds) > 2 or s.slack)):
        clock = QS.clock_ghz
        for cycles, fits in ((longest, True), (longest - 1, False)):
            limited = _system(s, max_program_duration=cycles / clock)
            try:
                _lower(kept_source(s), limited, NESTED if s.nested else None, policy)
                if not fits:
                    problems.append(f"max_program_duration of {cycles} cycles is not refused")
            except pulse.CompilationError:
                if fits:
                    problems.append(f"max_program_duration of {cycles} cycles is refused")
    return problems


def _placed_as_asap(s: Shape, system: Any, views: list[tuple[int | None, set[int]]]) -> bool:
    """Whether the kept program of `s` under alap is placed as under asap,
    pulse for pulse, on every view."""
    threshold = NESTED if s.nested else None
    placed = []
    try:
        for policy in ("alap", "asap"):
            lowered = _lower(kept_source(s), system, threshold, policy)
            placed.append(
                [
                    [
                        (e.start_cycles, e.qudit, e.kind)
                        for e in _detail(lowered, controller).events
                        if isinstance(e, Pulse)
                    ]
                    for controller, _ in views
                ]
            )
    except pulse.PulseError:
        return False
    return placed[0] == placed[1]


def _check_view(
    s: Shape,
    view: tuple[int | None, set[int]],
    detail: Any,
    truths: dict[tuple[int, ...], Any],
    reader: Reader,
    relative: bool = False,
    unequal: bool = False,
    schedule: str = "asap",
) -> list[str]:
    """What detail() for `view` gets wrong against `truths` (`relative`:
    each way out's starts from its first; `unequal`: but q1's shorter drive
    in the rounds)."""
    controller, visible = view
    where = "" if controller is None else f"controller {controller}: "
    leaves = [e for e in detail.events if isinstance(e, Leave)]
    counts = [n if j in visible else 0 for j, n in enumerate(s.rounds)]
    if len(leaves) != sum(counts):
        return [f"{where}{len(leaves)} leave records for loops of {s.rounds} rounds"]
    groups, at = [], 0
    for n in counts:
        groups.append(leaves[at : at + n])
        at += n
    listed = [e for e in detail.events if isinstance(e, Pulse)]
    labels = _labels(s, view)
    if len(listed) != len(labels):
        return [f"{where}{len(listed)} pulses listed, {len(labels)} played"]
    problems = []
    for j, group in enumerate(groups):
        for leave in group[1:]:
            if (leave.round_cycles, leave.ran_out_cycles) != (
                group[0].round_cycles,
                group[0].ran_out_cycles,
            ):
                problems.append(f"{where}loop {j}: its leave records differ")
    shown = [j for j in range(len(s.rounds)) if j in visible]
    # Each value a record leaves to run time, and whether it is so written out
    # on some way out.
    left: dict[tuple[int, int], bool] = {}
    for path, truth in truths.items():
        want = sorted(
            (
                (e.start_cycles, (e.qudit, e.kind), e.frequency_hz, e.phase_rad)
                for e in _detail(truth, controller).events
                if isinstance(e, Pulse) and not (unequal and e.duration_cycles == _SHORT)
            ),
            key=_in_order,
        )
        got = []
        for event, (loop, k, after, before) in zip(listed, labels, strict=True):
            if loop is not None and (k > path[loop] or (k == path[loop] and after)):
                continue
            if unequal and event.duration_cycles == _SHORT:
                continue
            start = event.start_cycles + later(
                event,
                {
                    groups[j][0].index: (path[j], s.rounds[j], groups[j][0].round_cycles)
                    for j in shown[:before]
                    if groups[j]
                },
            )
            frequency, phase = reader(detail, groups, event, before, dict(enumerate(path)))
            got.append((start, (event.qudit, event.kind), frequency, phase, event.index))
        got.sort(key=_in_order)
        if s.slack and schedule == "alap":
            # The loops and what comes before them keep their places, where
            # the rounds written out move up to what follows them: compared
            # from the loops on, by start alone (a phase counts the cycles
            # since before them).
            rest = sum(1 for loop, *_, before in labels if loop is None and before == len(shown))
            got, want = (
                [(*e[:3], None, *e[4:]) for e in each[len(each) - rest :]] for each in (got, want)
            )
        if relative and got and want:
            got = [(a[0] - got[0][0], *a[1:]) for a in got]
            want = [(b[0] - want[0][0], *b[1:]) for b in want]
        if len(got) != len(want):
            problems.append(f"{where}way out {path}: {len(got)} pulses, written out {len(want)}")
            continue
        for (*a, index), b in zip(got, want, strict=True):
            for at in (2, 3) if s.branches else ():
                if a[at] is None:
                    left[index, at] = left.get((index, at), False) or b[at] is None
            if not _same(tuple(a), b, bool(s.branches)):
                problems.append(f"{where}way out {path}: {tuple(a)} where written out {b}")
                break
    if not problems:
        for (index, at), known in left.items():
            if not known:
                value = "frequency" if at == 2 else "phase"
                problems.append(f"{where}the {value} of pulse {index} is left out for no way out")
    return problems


def _apart_from_the_loops(s: Shape, controller: int | None) -> bool:
    """Whether `controller` shares no sync with the other's loops: on two
    controllers, the second where the loops hold the first's lines alone,
    and each where each holds a loop of its own."""
    return s.system == "two" and not s.split and (s.apart or controller == 1)


def _report(found: dict[int, list[str]]) -> str:
    return "\n".join(f"seed {seed}: {lines[0]}" for seed, lines in found.items())


@pytest.fixture(scope="module")
def natives() -> dict[str, float]:
    return _natives()


@pytest.mark.parametrize("schedule", ["asap", "alap"])
@pytest.mark.parametrize("chunk", range(CHUNKS))
def test_generated_programs_leave_loops_as_written_out(chunk, schedule, natives):
    found = {}
    for seed in SEEDS[chunk::CHUNKS]:
        problems = check(seed, natives, schedule=schedule)
        if problems:
            found[seed] = problems
    assert not found, _report(found)


@pytest.mark.parametrize("schedule", ["asap", "alap"])
@pytest.mark.parametrize("chunk", range(CHUNKS))
def test_ifs_after_loops_are_placed_as_written_out(chunk, schedule, natives):
    """What an if after a loop tests, read before the loop or in it, and what
    its arms play are there as late as the way out makes them."""
    found = {}
    for seed in range(chunk, 120 if schedule == "asap" else 36, CHUNKS):
        problems = check_shape(branch_shape(seed, natives), schedule=schedule)
        if problems:
            found[seed] = problems
    assert not found, _report(found)


@pytest.mark.parametrize("schedule", ["asap", "alap"])
@pytest.mark.parametrize("chunk", range(4))
def test_three_loops_in_a_row_are_placed_as_written_out(chunk, schedule, natives):
    found, compared = {}, 0
    for seed in range(chunk, 200, 4):
        s = three_loops(seed, natives)
        if s is None:
            continue
        compared += 1
        problems = check_shape(s, schedule=schedule)
        if problems:
            found[seed] = problems
    assert compared and not found, _report(found)


@pytest.mark.parametrize("schedule", ["asap", "alap"])
@pytest.mark.parametrize("chunk", range(CHUNKS))
def test_what_waits_for_a_busy_line_after_a_loop_is_placed_as_written_out(chunk, schedule, natives):
    found = {}
    for seed in range(chunk, 120, CHUNKS):
        problems = check_shape(slack_shape(seed, natives), schedule=schedule)
        if problems:
            found[seed] = problems
    assert not found, _report(found)


def _on_two_controllers(**ops: Any) -> Shape:
    """Loops on both controllers, the second told 40 cycles later."""
    each = dict(rounds=[2], test=["m"], before=[[]], after=[["drive(d0, x0)"]], final=[])
    each.update(ops)
    return Shape(
        seed=-1,
        system="two",
        nested=False,
        pre=[],
        post=[],
        loop_lines="d0, r1",
        synced=False,
        exits=(0, 40),
        split=True,
        **each,
    )


_ON_BOTH = {
    # One change taken by a drive and by a readout that starts later: under
    # alap it moves as the drive does.
    "a change two pulses take": dict(
        final=["shift_phase(t12, 0.3)", _PULSES["t12"], "readout(r1, ro1, tone=t12)"]
    ),
    # The tone turns at its earlier frequency until the change, which moves
    # by other cycles than the loop's lines do.
    "a frequency change after the loop": dict(
        final=[
            "shift_frequency(t12, 1000000.0)",
            "readout(r1, ro1, tone=t12)",
            _PULSES["t12"],
            _PULSES["d0"],
        ]
    ),
    # Drives between the loops that nothing takes anything from.
    "drives between two loops": dict(
        rounds=[2, 2],
        test=["m", "m"],
        before=[[], []],
        after=[[_PULSES["d0"]], [_PULSES["d0"]]],
        between=[_PULSES["d0"], _PULSES["d1"], _PULSES["d1"]],
        final=[_PULSES["d0"]],
    ),
}


@pytest.mark.parametrize("schedule", ["asap", "alap"])
@pytest.mark.parametrize("name", _ON_BOTH)
def test_what_follows_a_loop_on_two_controllers_is_as_written_out(name, schedule):
    assert not check_shape(_on_two_controllers(**_ON_BOTH[name]), schedule=schedule)


def test_two_loops_take_up_the_slack_after_them_once(natives):
    """Where both loops run out, a line no loop holds holds what meets it
    back once, not once for each loop: its cycles are not the loops' added
    up, in at least one of the shapes drawn with such a line."""
    apart = 0
    for seed in SEEDS:
        s = shape(seed, natives)
        if not s.slack:
            continue
        assert not check_shape(s)
        for event in _detail(_lower(kept_source(s), _system(s)), 0).events:
            by = event.ran_out_cycles if isinstance(event, Pulse) else {}
            out = {ran: cycles for (ran, counted), cycles in by.items() if not counted}
            for ran, cycles in out.items():
                apart += len(ran) == 2 and cycles != sum(out.get((one,), 0) for one in ran)
    assert apart


@pytest.mark.parametrize("flipped", [0, 1])
@pytest.mark.parametrize("exit", [0, 40])
def test_a_branch_after_a_loop_that_ran_out_ends_as_written_out(exit, flipped):
    """The outcome a branch after the loop tests is read until every arm of
    it has ended, the arm that does not run too: as many cycles later as the
    loop ran on for."""
    system = _controllers("one", (exit, exit))
    head = "def k(a, b):\n" + _SETUP + "    drive(d0, x0)\n    sync(d0, r0)\n"
    kept = (
        "    for _ in range(2):\n        m = readout(r0, ro0)\n        sync(d0, r0)\n"
        "        if m:\n            break\n        drive(d0, x0)\n        sync(d0, r0)\n"
    )
    round_ = "    readout(r0, ro0)\n    sync(d0, r0)\n    drive(d0, x0)\n    sync(d0, r0)\n"
    tail = (
        "    f = readout(r0, ro0)\n    sync(d0, r0)\n"
        "    if f:\n        drive(d0, x0)\n        drive(d0, x0)\n"
        "    sync(d0, r0)\n    drive(d0, x0)\n"
    )
    loop = _lower(head + kept + tail, system)._module
    written = _lower(head + round_ * 2 + tail, system, TRUTH)._module
    # Entries of a path: the readout's number, its iteration, its outcome.
    ran = loop.outcome_reads([[0, 0, 0], [0, 1, 0], [1, flipped]])
    want = written.outcome_reads([[0, 0], [1, 0], [2, flipped]])
    assert [end for *_, end in ran[0]] == [end for *_, end in want[0]]
    assert len(ran[0]) == 1 and ran[1:] == want[1:]


_LEFT_LOOP = (
    "    for _ in range(3):\n        m = readout(r0, ro0)\n        sync(d0, r0)\n"
    "        if m:\n            break\n        drive(d0, x0)\n        sync(d0, r0)\n"
)
_READ = "    m = readout(r0, ro0)\n    sync(d0, r0)\n"
_ROUND = _READ + "    drive(d0, x0)\n    sync(d0, r0)\n"


def _program(body: str, system: Any, written: bool = False, schedule: str = "asap") -> Any:
    source = "def k(a, b):\n" + _SETUP + body
    return _lower(source, system, TRUTH if written else None, schedule)


def _after(lowered: Any, last: int, controller: int | None = None) -> list[Pulse]:
    """The last `last` pulses of a program."""
    events = _detail(lowered, controller).events
    return [e for e in events if isinstance(e, Pulse)][-last:]


@pytest.mark.parametrize("name", ["default", "one", "plain"])
@pytest.mark.parametrize("test", ["f", "not f", "m", "not m"])
def test_the_arms_of_an_if_after_a_loop_move_as_written_out(name, test):
    """The arms take their lines from outside the if: where the loop runs
    out they start as much later, whatever the condition was read from."""
    system = _controllers(name)
    head = "    f = readout(r0, ro0)\n    sync(d0, r0)\n"
    tail = (
        f"    if {test}:\n        drive(d0, x0)\n        drive(d0, x0)\n"
        "    sync(d0, r0)\n    drive(d0, x0)\n"
    )
    kept = _program(head + _LEFT_LOOP + tail, system)
    leaves = [e for e in kept.detail().events if isinstance(e, Leave)]
    first, a_round = leaves[0].index, leaves[0].round_cycles
    listed = _after(kept, 3)
    ways = [_program(head + _ROUND * k + _READ + tail, system, True) for k in range(3)]
    for k, way in enumerate(ways):
        moved = [e.start_cycles + later(e, {first: (k, 3, a_round)}) for e in listed]
        assert moved == [e.start_cycles for e in _after(way, 3)]
    ran_out = _program(head + _ROUND * 3 + tail, system, True)
    starts = [e.start_cycles + later(e, {first: (3, 3, a_round)}) for e in listed]
    assert starts == [e.start_cycles for e in _after(ran_out, 3)]
    assert starts[:2] == [2640, 2720]
    # What the condition is computed from: the first round's readout, or the
    # one before the loop.
    readouts = [e.index for e in kept.detail().events if isinstance(e, Pulse)][:2]
    assert listed[0].conditions[0]["readouts"] == [readouts["m" in test]]
    ends = [way.timing.latest_end_cycles for way in (*ways, ran_out)]
    assert kept.timing.latest_end_cycles == max(ends)


@pytest.mark.parametrize("exit", [0, 40])
@pytest.mark.parametrize("flipped", [0, 1])
def test_an_outcome_from_before_a_loop_is_read_until_its_branch_ends(flipped, exit):
    system = _controllers("one", (exit, exit))
    head = "    f = readout(r0, ro0)\n    sync(d0, r0)\n"
    tail = (
        "    if f:\n        drive(d0, x0)\n        drive(d0, x0)\n"
        "    sync(d0, r0)\n    drive(d0, x0)\n"
    )
    kept = _program(head + _LEFT_LOOP + tail, system)._module
    # Entries of a path: the readout's number, its iteration, its outcome.
    # Left in round 2 or run out.
    waits = f"    wait(d0, {exit})\n    wait(r0, {exit})\n" if exit else ""
    for last, rounds in ((1, _ROUND * 2 + _READ + waits), (0, _ROUND * 3)):
        written = _program(head + rounds + tail, system, True)._module
        got = kept.outcome_reads([[0, flipped], [1, 0, 0], [1, 1, 0], [1, 2, last]])
        want = written.outcome_reads([[0, flipped], [1, 0], [2, 0], [3, last]])
        assert [end for *_, end in got[0]] == [end for *_, end in want[0]]


def _refuses_below(source: str, name: str, exits: tuple[int, int], cycles: int, **how: Any):
    """`source` fits a program limit of `cycles` and not one a cycle less."""
    for most, fits in ((cycles, True), (cycles - 1, False)):
        system = _controllers(name, exits, reference=True, max_program_duration=most / QS.clock_ghz)
        if fits:
            _program(source, system, **how)
        else:
            with pytest.raises(pulse.CompilationError, match="max_program_duration"):
                _program(source, system, **how)


def test_the_longest_program_counts_a_pulse_that_waits_through_a_condition():
    """Left in its last round, the loop ends 40 cycles after the leave; a
    pulse of the other controller starts as much later, through the outcome
    it waits for."""
    head = "    drive(d0, x0)\n    sync(d0, r0)\n"
    tail = "    f = readout(r0, ro0)\n    if f:\n        drive(d1, h1)\n"
    kept = head + _LEFT_LOOP.replace("        drive(d0, x0)\n        sync(d0, r0)\n", "") + tail
    last = head + _READ * 3 + "    wait(d0, 40)\n    wait(r0, 40)\n" + tail
    system = _controllers("two", (40, 40), reference=True)
    longest = _program(last, system, True).timing.latest_end_cycles
    assert _program(kept, system).timing.latest_end_cycles == longest == 2600
    _refuses_below(kept, "two", (40, 40), longest)
    _refuses_below(last, "two", (40, 40), longest, written=True)


def test_the_longest_program_counts_slack_no_more_than_once():
    """A line no loop holds, busy past every way out of the loop, takes them
    all up: the program is no longer for them."""
    head = "    drive(d1, h1)\n" * 60 + "    drive(d0, x0)\n    sync(d0, r0)\n"
    tail = "    sync(d0, d1)\n    drive(d0, x0)\n"
    system = _controllers("two", reference=True)
    longest = _program(head + _ROUND * 3 + tail, system, True).timing.latest_end_cycles
    assert _program(head + _LEFT_LOOP + tail, system).timing.latest_end_cycles == longest == 4880
    _refuses_below(head + _LEFT_LOOP + tail, "two", (0, 0), longest)


def test_a_shot_ends_where_the_rounds_it_ran_written_out_do():
    """A line of another controller, busy until cycle 3200, holds back what
    follows the loop however it is left: a readout after it is measured in
    each shot, and no shot is longer than the program says."""
    head = "    drive(d0, x0)\n    sync(d0, r0)\n" + "    drive(d1, h1)\n" * 40
    loop = _LEFT_LOOP.replace("if m", "if not m")
    tail = "    sync(d0, d1)\n    drive(d0, x0)\n    sync(d0, r0)\n    g = readout(r0, ro0)\n"
    system = _controllers("two", reference=True)
    kept = _program(head + loop + tail, system)
    ways = [_program(head + _ROUND * k + _READ + tail, system, True) for k in range(3)]
    ways.append(_program(head + _ROUND * 3 + tail, system, True))
    assert [way.timing.latest_end_cycles for way in ways] == [3880] * 4
    assert kept.timing.latest_end_cycles == 3880
    _refuses_below(head + loop + tail, "two", (0, 0), 3880)
    leaves = [e for e in kept.detail(controller=0).events if isinstance(e, Leave)]
    first, a_round = leaves[0].index, leaves[0].round_cycles
    drives = _after(kept, 2, 0)
    for k, way in enumerate(ways):
        starts = [e.start_cycles + later(e, {first: (k, 3, a_round)}) for e in drives]
        assert starts == [e.start_cycles for e in _after(way, 2, 0)] == [3200, 3280]
    records = pulse.simulate(kept, levels=2, shots_count=20, seed=1).records
    # The loop's readouts, -1 from where the shot left it, then the last one.
    seen = {tuple(row[:3]).index(0) if 0 in row[:3] else 3 for row in records.tolist()}
    assert len(seen) > 1
    assert all(row[-1] >= 0 for row in records.tolist())


def test_the_start_of_what_waits_for_a_loop_and_a_busy_line_is_the_later():
    head = "    drive(d1, h1)\n" * 25 + "    drive(d0, x0)\n    sync(d0, r0)\n"
    tail = "    sync(d0, d1)\n    drive(d0, x0)\n"
    system = _controllers("two", reference=True)
    kept = _program(head + _LEFT_LOOP + tail, system)
    (leave, *_) = [e for e in kept.detail(controller=0).events if isinstance(e, Leave)]
    (drive_,) = _after(kept, 1, 0)
    # The first round is left at cycle 680, the other line is busy until 2000.
    assert (leave.start_cycles, drive_.start_cycles) == (680, 2000)
    loop = (leave.index,)
    assert drive_.ran_out_cycles == {((), loop): 680 - 2000, (loop, ()): 2120 - 2000}


@pytest.mark.parametrize(
    ("tail", "kind"),
    [
        ("    sync(d0, d1)\n    shift_phase(d1.tone, 0.3)\n", "shift_phase"),
        ("    sync(d0, d1)\n    drive(d1, h1)\n", "drive pulse"),
        ("    if f:\n        drive(d1, h1)\n", "drive pulse"),
        ("    if m:\n        drive(d1, h1)\n", "drive pulse"),
        ("    sync(d0, d1)\n    wait(d1, 40)\n    sync(d1, r1)\n", "wait"),
    ],
)
def test_a_pulse_that_waits_for_a_loop_its_controller_is_not_told_of_is_refused(tail, kind):
    head = "    drive(d0, x0)\n    drive(d1, h1)\n    sync(d0, r0)\n"
    if " f:" in tail:
        tail = "    f = readout(r0, ro0)\n" + tail
    program = _program(head + _LEFT_LOOP + tail, _controllers("two", reference=True))
    # The loop's own controller is told, and lists no change of the other's
    # that waits for the loop.
    told = program.detail(controller=0).events
    assert [e for e in told if isinstance(e, Leave)]
    assert not [e for e in told if isinstance(e, ToneChange)]
    with pytest.raises(
        pulse.PulseError,
        match=rf"cannot give the start of the {kind} on line \d+, placed at cycle \d+: it waits "
        r"for loop 0 of the loops left at run time .*holds no line of controller 1",
    ):
        program.detail(controller=1)


@pytest.mark.parametrize("op", ["drive(d1, h1)", "shift_phase(d1.tone, 0.3)"])
def test_the_report_does_not_say_a_line_that_waits_for_a_loop_keeps_its_time(op):
    head = "    drive(d0, x0)\n    drive(d1, h1)\n    sync(d0, r0)\n"
    system = _controllers("two", reference=True)
    waits = _program(head + _LEFT_LOOP + f"    sync(d0, d1)\n    {op}\n    drive(d1, h1)\n", system)
    apart = _program(head + _LEFT_LOOP + f"    {op}\n    drive(d1, h1)\n", system)
    assert waits.timing.breaks[0].free_lines == ()
    assert "keeping their scheduled time" not in str(waits.timing)
    assert "not held, keeping their scheduled time: q1.drive\n" in str(apart.timing)


def test_what_a_controller_plays_apart_from_anothers_loop_is_listed():
    head = "    drive(d0, x0)\n    drive(d1, h1)\n    sync(d0, r0)\n"
    program = _program(
        head + _LEFT_LOOP + "    drive(d1, h1)\n", _controllers("two", reference=True)
    )
    assert [e.start_cycles for e in _after(program, 2, 1)] == [0, 80]


def test_a_third_loop_starts_as_soon_as_the_first_two_are_left(natives):
    """Loops that only pass a line on do not hold what plays on it back."""
    s = three_loops(191, natives)
    assert s is not None
    assert not check_shape(s)


def _coupled_system() -> Any:
    from cudaq_pulse.quantum_systems import Coupling, PhysicalQudit
    from cudaq_pulse.quantum_systems.tuning import ExchangeControl, FluxTuning

    tuning = FluxTuning(ec_hz=1.65e8, ej_max_hz=2.6e10, asymmetry=0.47, idle_flux=0.0)
    exchange = ExchangeControl(
        unit="flux_quantum", amplitudes=(-0.4, 0.0, 0.4), exchange_hz=(9.0e6, 4.0e6, 9.0e6)
    )
    qudits = {
        i: PhysicalQudit(i, 5.0e9 + 1.0e8 * i, 50.0, 30.0, anharmonicity_hz=-3.0e8, tuning=tuning)
        for i in range(2)
    }
    return pulse.quantum_system(
        name="tuned", qudits=qudits, couplings=[Coupling((0, 1), 4.0e6, control=exchange)]
    )


_COUPLED = """
import cudaq_pulse as pulse
from cudaq_pulse.ops import (
    drive, get_coupling_line, get_drive_line, get_readout_line, readout, shift_frequency,
    shift_phase, square, sync,
)

def k(a, b):
    d = get_drive_line(a)
    r = get_readout_line(a)
    c = get_coupling_line(a, b)
    ct = c.tone
    drive(d, square(40, 0.1))
    sync(d, r, c)
{loop}    sync(d, r, c)
    drive(c, square(40, 0.1))
{tail}"""


def _coupled(rounds: int, path: int | None, body: str) -> str:
    round_ = "    readout(r, square(400, 0.1))\n    sync(d, r, c)\n"
    if path is None:
        loop = (
            f"    for _ in range({rounds}):\n        m = readout(r, square(400, 0.1))\n"
            "        sync(d, r, c)\n        if not m:\n            break\n"
            + "".join(f"        {op}\n" for op in body.split(";"))
            + "        sync(d, r, c)\n"
        )
    else:
        whole = round_ + "".join(f"    {op}\n" for op in body.split(";")) + "    sync(d, r, c)\n"
        loop = whole * path + (round_ if path < rounds else "")
    return loop


@pytest.mark.parametrize("seed", range(12))
def test_generated_programs_with_a_coupling_line_end_as_written_out(seed):
    r = random.Random(seed)
    system = _coupled_system()
    rounds = r.choice((1, 2, 3))
    body = ";".join(
        r.sample(
            [
                f"shift_phase(ct, {r.choice((0.3, -0.5))})",
                f"shift_frequency(ct, {r.choice((1.0e6, -2.0e6))})",
                "drive(c, square(40, 0.1))",
                "drive(d, square(40, 0.1))",
            ],
            r.randrange(1, 4),
        )
    )
    # Without a drive after it on q0's drive line, the coupling line ends
    # the program.
    tail = r.choice(("", "    drive(d, square(40, 0.1))\n", "    drive(d, square(200, 0.1))\n"))

    def lowered(path: int | None, **options: Any) -> Any:
        scope: dict[str, Any] = {}
        source = _COUPLED.format(loop=_coupled(rounds, path, body), tail=tail)
        exec(source, scope)  # noqa: S102 - the generator's own source
        kernel = pulse.kernel(scope["k"], unroll_threshold=TRUTH) if path is not None else None
        kernel = kernel or pulse.kernel(scope["k"])
        compiled = pulse.compile(kernel, quantum_system=system, schedule="asap", **options)
        return compiled.lower(system.qudits[0], system.qudits[1])

    longest = max(lowered(k).timing.latest_end_cycles for k in range(rounds + 1))
    assert lowered(None).timing.latest_end_cycles == longest
    assert lowered(None, loop_exit="run_out").timing.latest_end_cycles == longest


def test_a_tone_changed_between_loops_of_one_round_compiles():
    """Loops of one round have no later round to count: the change is made
    where its tone is free, before the second loop, on every way out."""
    one = _LEFT_LOOP.replace("range(3)", "range(1)")
    body = "    t12 = d0.tones[(1, 2)]\n    drive(d0, x0)\n    sync(d0, r0)\n" + one
    tail = "    shift_phase(t12, 0.3)\n    drive(d0, x0, tone=t12)\n"
    kept = _program(body + "    set_phase(t12, 0.4)\n" + one + tail, _controllers("plain"))
    (last,) = _after(kept, 1)
    assert last.phase_rad == pytest.approx(0.7)


@pytest.mark.parametrize("schedule", ["asap", "alap"])
def test_a_loop_of_one_round_stays_a_loop_however_it_is_scheduled(schedule):
    """What follows these loops falls back to the forward schedule under
    alap; the one-round loop keeps its leave point all the same."""
    body = (
        "    for _ in range(1):\n        m = readout(r0, ro0)\n        if not m:\n"
        "            break\n    readout(r0, ro0)\n    drive(d1, h1)\n"
        "    for _ in range(2):\n        m = readout(r0, ro0)\n        if m:\n"
        "            break\n    drive(d0, x0)\n    shift_phase(d0.tones[(1, 2)], -0.7)\n"
    )
    kept = _program(body, _controllers("two", (40, 0), reference=True), schedule=schedule)
    assert [point.cause for point in kept.timing.breaks] == ["loop_exit"] * 2
    assert len([e for e in kept.detail(controller=0).events if isinstance(e, Leave)]) == 3


@pytest.mark.parametrize("schedule", ["asap", "alap"])
@pytest.mark.parametrize("exit", [0, 40])
@pytest.mark.parametrize("latency", [100, 400, 1000, 3000])
def test_what_waits_for_an_answer_after_a_loop_starts_as_written_out(latency, exit, schedule):
    """An answer asked for before the loop holds back what follows it by
    more or less than the rounds the loop ran, or by none of them."""

    @pulse.classical(max_latency_ns=latency, link="controller")
    def slow(bits: pulse.Bits) -> bool:
        return bool(bits[0])

    stated = {"loop_exit_cycles": exit} if exit else {}
    system = pulse.QuantumSystem.from_dict(
        {
            "name": "transmon_surface17",
            "control_system": pulse.ControlSystem(
                links={"controller": Link(fixed_ns=4, feedback_ns=8, slots=4)},
                controllers=[pulse.Controller(drive_lines=[0, 1], readout_lines=[0, 1], **stated)],
            ),
        }
    )

    def lowered(body: str, written: bool) -> Any:
        scope: dict[str, Any] = {"slow": slow}
        exec(_HEADER + "def k(a, b):\n" + _SETUP + body, scope)  # noqa: S102
        options = {"unroll_threshold": TRUTH} if written else {}
        kernel = pulse.kernel(scope["k"], **options)
        compiled = pulse.compile(kernel, quantum_system=system, schedule=schedule)
        return compiled.lower(system.qudits[0], system.qudits[1])

    # The loop holds every line of its controller.
    held = "    sync(d0, r0, d1, r1)\n"
    head = "    f = readout(r1, ro1)\n    answer = slow.submit([f])\n    drive(d0, x0)\n" + held
    tail = held + (
        "    if answer.result():\n        drive(d1, h1)\n" + held + "    drive(d0, x0)\n"
        "    sync(d0, r0)\n    readout(r0, ro0)\n"
    )
    leaving = "".join(f"    wait({line}, {exit})\n" for line in ("d0", "r0", "d1", "r1") if exit)
    kept = lowered(head + _LEFT_LOOP + tail, False)
    ways = [lowered(head + _ROUND * k + _READ + leaving + tail, True) for k in range(3)]
    ways.append(lowered(head + _ROUND * 3 + tail, True))
    loop = next(e for e in kept.detail().events if isinstance(e, Leave))
    for k, way in enumerate(ways):
        left = {loop.index: (k, 3, loop.round_cycles)}
        starts = [e.start_cycles + later(e, left) for e in _after(kept, 3)]
        assert starts == [e.start_cycles for e in _after(way, 3)], k
    longest = max(way.timing.latest_end_cycles for way in ways)
    assert kept.timing.latest_end_cycles == longest
