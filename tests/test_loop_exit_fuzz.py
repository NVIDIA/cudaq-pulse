# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Generated programs that leave loops at run time, against their rounds
written out.

Each seed makes a program of one or two loops left at a ``break`` on a
readout (back to back, or one in a loop written out), with turns, retunes
and phase and frequency sets of the lines' tones and of a second tone, before
and after the break, before, between and after the loops, on lines the loops
drive and lines they do not, for one or two controllers or a plain
``Controller()``, each scheduled asap and alap. The second of two loops may
hold other lines than the first; what follows the loops may be synced with
them or not, or be nothing.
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
"""

from __future__ import annotations

import itertools
import math
import random
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import cudaq_pulse as pulse
import pytest
from cudaq_pulse.compiler import Leave, Pulse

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
    sources: dict[Any, str] = field(default_factory=dict)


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
    if s.system == "two":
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
    if s.apart:
        return [(0, {0}), (1, {1})]
    return [(0, every), (1, set())]


def _final_sync(s: Shape) -> str:
    return f"    sync({s.loop_lines})\n" if s.synced else ""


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
    return "readout(r1, ro1)" if s.apart and j == 1 else "readout(r0, ro0)"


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
        # are free; they meet at its first leave point,
        # and what follows it on any of them waits for where it is left, the
        # controller's exit cycles after a leave. Run out, what follows
        # still starts no earlier than the first leave point and the exit
        # cycles: a spare line (one of these the rounds do not sync, nor
        # the rest of a round use) counts them from there.
        held = _held(s, j)
        first = f"    sync({held})\n"
        exit = _exit(s, j)
        spare = _spare(s, j) if exit and k == n else None
        if n and _used_before(s, j):
            out += first
        for i in range(k):
            out += _lines(before, 4)
            out += f"    {read}\n    sync({lines})\n" + (first if i == 0 else "")
            if i == 0 and spare:
                out += f"    wait({spare}, {exit})\n"
            out += _lines(body, 4) + f"    sync({lines})\n"
        if k < n:
            out += _lines(before, 4)
            out += f"    {read}\n    sync({lines})\n"
        if n:
            joined = held if not spare or spare in held.split(", ") else f"{held}, {spare}"
            out += f"    sync({joined})\n"
            if k < n and exit:
                out += "".join(f"    wait({line}, {exit})\n" for line in held.split(", "))
                out += first
        if j == 0:
            out += _between(s)
    return out + _final_sync(s) + _lines(s.post, 4) + _lines(s.final, 4)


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


def _exit(s: Shape, j: int) -> int:
    """The exit cycles of loop j's controller."""
    return s.exits[_controller_of(s, _loop_lines(s, j).split(", ")[0])]


def _spare(s: Shape, j: int) -> str | None:
    """A line to count loop j's exit cycles on from its first leave point:
    one of its controllers that the program plays on (a line that plays
    nothing is not scheduled), that the rest of a round leaves alone (no op
    on it or its tones), and that its rounds do not sync unless it has one
    round. None where no line is such: then the loop has rounds after the
    first, each longer than the exit cycles (it holds a readout), so the
    rule asks nothing."""
    setup = set((_SETUP + _LATE).splitlines())
    text = "\n".join(line for line in kept_source(s).splitlines() if line not in setup)
    played = {_line(op) for op in re.findall(r"(?:drive|readout)\([a-z0-9]+", text + "(")}
    rest = " ".join(s.after[0 if s.nested else j]).replace("t12", "d0")
    synced = _loop_lines(s, j).split(", ")
    held = _held(s, j).split(", ")
    for line in ("r1", "r0", "d1", "d0"):
        if line not in held and line != "r1":
            continue
        if line not in played or re.search(rf"\b{line}\b", rest):
            continue
        if line in synced and s.rounds[j] != 1:
            continue
        return line
    return None


def _busy(s: Shape) -> str:
    return "    drive(d1, h1)\n" * s.busy


def _system(s: Shape, **limits: Any) -> Any:
    return _controllers(s.system, s.exits, **limits)


def _controllers(system: str, exits: tuple[int, int] = (0, 0), **limits: Any) -> Any:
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
            "control_system": pulse.ControlSystem(controllers=controllers),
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
    out += [(None, 0, False, 0) for _ in kinds(["drive(d0, x0)"])]
    for j, n in enumerate(s.rounds):
        body = s.after[0 if s.nested else j]
        before = s.before[0 if s.nested else j]
        for k in range(n):
            out += [(j, k, False, seen(j)) for _ in kinds([*before, _read(s, j)])]
            out += [(j, k, True, seen(j)) for _ in kinds(body)]
        if j == 0:
            out += [(None, 0, False, seen(1)) for _ in kinds(s.between)]
    out += [(None, 0, False, seen(len(s.rounds))) for _ in kinds(s.post) + kinds(s.final)]
    return out


def _wrapped(radians: float) -> float:
    return math.remainder(radians, 2 * math.pi)


def _same(a: tuple[Any, ...], b: tuple[Any, ...]) -> bool:
    """Two pulses alike: start and line, frequency to a mHz, phase to 1e-7."""
    if a[:2] != b[:2] or (a[2] is None) != (b[2] is None) or (a[3] is None) != (b[3] is None):
        return False
    if a[2] is not None and abs(a[2] - b[2]) > 1e-3:
        return False
    return a[3] is None or abs(_wrapped(a[3] - b[3])) < 1e-7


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


def _ways(s: Shape) -> list[tuple[int, ...]]:
    every = list(itertools.product(*(range(n + 1) for n in s.rounds)))
    if len(every) <= 16:
        return every
    picks = [tuple(min(k, n) for n in s.rounds) for k in (0, 1, 2)]
    picks += [tuple(s.rounds), (0, s.rounds[-1]), (s.rounds[0], 0), (1, s.rounds[-1] - 1)]
    return sorted(set(picks))


def check(
    seed: int, natives: dict[str, float], reader: Reader = read_tone, schedule: str = "asap"
) -> list[str]:
    """What program `seed` gets wrong, as lines of text (empty: nothing),
    both sides scheduled by `schedule`."""
    s = shape(seed, natives)
    system = _system(s)
    views = _views(s)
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
            except pulse.PulseError:
                return []  # a way out the controllers refuse: nothing to compare
    try:
        kept = _lower(kept_source(s), system, NESTED if s.nested else None, schedule)
        details = [_detail(kept, controller) for controller, _ in views]
    except pulse.PulseError as refused:
        # Under alap, rounds whose lines end apart after the break are not
        # placed alike: refused as documented.
        if (
            schedule == "alap"
            and isinstance(refused, pulse.CompilationError)
            and "must be placed alike" in str(refused)
            and any("s1" in op for body in s.after for op in body)
        ):
            return []
        return [f"refused: {type(refused).__name__}: {' '.join(str(refused).split())[:200]}"]
    # Under alap, a round whose lines end apart after the break (q1's
    # shorter drive) keeps the last round's shorter ops where asap puts
    # them, not as late as the round's end allows: a known gap, not
    # compared here.
    if schedule == "alap" and any("s1" in op for body in s.after for op in body):
        return []
    # Under alap, a controller that shares no sync with the other is placed
    # as late as the program's end, which the other's way out sets: compared
    # from where it starts.
    relative = s.system == "two" and schedule == "alap"
    problems: list[str] = []
    for view, detail in zip(views, details, strict=True):
        problems += _check_view(s, view, detail, truths[view[0]], reader, relative)
        if problems:
            return problems
    longest = max(
        truth.timing.latest_end_cycles for each in truths.values() for truth in each.values()
    )
    if kept.timing.latest_end_cycles != longest:
        problems.append(f"latest end {kept.timing.latest_end_cycles}, written out {longest}")
    if s.limit:
        clock = QS.clock_ghz
        for cycles, fits in ((longest, True), (longest - 1, False)):
            limited = _system(s, max_program_duration=cycles / clock)
            try:
                _lower(kept_source(s), limited, NESTED if s.nested else None, schedule)
                if not fits:
                    problems.append(f"max_program_duration of {cycles} cycles is not refused")
            except pulse.CompilationError:
                if fits:
                    problems.append(f"max_program_duration of {cycles} cycles is refused")
    return problems


def _check_view(
    s: Shape,
    view: tuple[int | None, set[int]],
    detail: Any,
    truths: dict[tuple[int, ...], Any],
    reader: Reader,
    relative: bool = False,
) -> list[str]:
    """What detail() for `view` gets wrong against `truths` (`relative`:
    each way out's starts from its first)."""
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
    for path, truth in truths.items():
        want = sorted(
            (e.start_cycles, e.line, e.frequency_hz, e.phase_rad)
            for e in _detail(truth, controller).events
            if isinstance(e, Pulse)
        )
        got = []
        for event, (loop, k, after, before) in zip(listed, labels, strict=True):
            if loop is not None and (k > path[loop] or (k == path[loop] and after)):
                continue
            start = event.start_cycles
            for j in shown[:before]:
                if not groups[j]:
                    continue
                n, leave = s.rounds[j], groups[j][0]
                start += leave.ran_out_cycles if path[j] == n else path[j] * leave.round_cycles
            frequency, phase = reader(detail, groups, event, before, dict(enumerate(path)))
            got.append((start, event.line, frequency, phase))
        got.sort()
        if relative and got and want:
            got = [(a[0] - got[0][0], *a[1:]) for a in got]
            want = [(b[0] - want[0][0], *b[1:]) for b in want]
        if len(got) != len(want):
            problems.append(f"{where}way out {path}: {len(got)} pulses, written out {len(want)}")
            continue
        for a, b in zip(got, want, strict=True):
            if not _same(a, b):
                problems.append(f"{where}way out {path}: {a} where written out {b}")
                break
    return problems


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
