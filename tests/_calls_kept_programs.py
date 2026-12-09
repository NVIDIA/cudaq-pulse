# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Generated programs of gates, as Pulse MLIR, for ``test_calls_kept``.

A gate is a short sequence of drives, waits, syncs and frame changes on the
lines of one or two qudits. ``Program.text(form)`` writes one program three
ways: ``"kept"`` applies each gate as a ``pulse.call`` of a function that is
scheduled on its own (``definitions``); ``"blocks"`` writes each gate's
operations where it is applied, inside a ``pulse.schedule_block``;
``"in_place"`` writes them there with nothing around them. A virtual Z is one
frame change and is written where it is applied in every form.

``generate(count, seed)`` draws the programs: 2 to 4 qudits, straight-line
runs of gates and loops of 2 to 40 rounds, one- and two-qudit gates that
share lines, another definition of the two-qudit gate for some pairs, and
sometimes a readout at the end.

``Program.text(form, machine)`` writes the program for a control system of
several controllers (``Machine``, drawn by ``machines``): the module states
the control system and the kernel allocates its qudits, so each line is on
its controller's grid.
"""

from __future__ import annotations

import math
import random
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

D = "!pulse.drive_line"
R = "!pulse.readout_line"
T = "!pulse.tone"
W = "!pulse.waveform"

Line = tuple[str, str]  # the names of a line and of its tone


class Emitter:
    """Operations as text, with names of its own."""

    def __init__(self, indent: str, timed: bool = False) -> None:
        self.lines: list[str] = []
        self.indent = indent
        self.timed = timed
        self._names = 0

    def name(self) -> str:
        self._names += 1
        return f"%v{self._names}"

    def op(self, text: str) -> None:
        self.lines.append(self.indent + text)

    def _at(self, start: int, cycles: int) -> str:
        if not self.timed:
            return ""
        return f" <{{duration_cycles = {cycles} : i64, start_cycles = {start} : i64}}>"

    def number(self, value: float) -> str:
        made = self.name()
        self.op(f"{made} = arith.constant {value!r} : f64")
        return made

    def _count(self, value: int) -> str:
        made = self.name()
        self.op(f"{made} = arith.constant {value} : i64")
        return made

    def _square(self, cycles: int, amplitude: str) -> str:
        count, zero, made = self._count(cycles), self.number(0.0), self.name()
        self.op(f"{made} = pulse.square {count}, {amplitude}, {zero} : i64, f64, f64 -> {W}")
        return made

    def drive(self, on: Line, cycles: int, amplitude: str, start: int) -> Line:
        shape, line, tone = self._square(cycles, amplitude), self.name(), self.name()
        self.op(
            f"{line}, {tone} = pulse.drive {on[0]}, {shape}, {on[1]}{self._at(start, cycles)}"
            f" : {D}, {W}, {T} -> {D}, {T}"
        )
        return line, tone

    def readout(self, on: Line, cycles: int, amplitude: str, start: int) -> Line:
        shape, line, tone = self._square(cycles, amplitude), self.name(), self.name()
        outcome = self.name()
        self.op(
            f"{line}, {tone}, {outcome} = pulse.readout {on[0]}, {shape}, {on[1]}, iq"
            f"{self._at(start, cycles)} : {R}, {W}, {T} -> {R}, {T}, !pulse.measurement"
        )
        return line, tone

    def wait(self, on: Line, cycles: int, start: int) -> Line:
        count, length, line = self._count(cycles), self.name(), self.name()
        self.op(f"{length} = pulse.duration_from_int {count} : (i64) -> !pulse.duration")
        self.op(
            f"{line} = pulse.wait {on[0]}, {length}{self._at(start, cycles)}"
            f" : ({D}, !pulse.duration) -> {D}"
        )
        return line, on[1]

    def sync(self, one: Line, other: Line) -> tuple[Line, Line]:
        made = self.name()
        self.op(f"{made}:2 = pulse.sync {one[0]}, {other[0]} : {D}, {D} -> {D}, {D}")
        return (f"{made}#0", one[1]), (f"{made}#1", other[1])

    def shift_phase(self, on: Line, phase: float, start: int = 0) -> Line:
        value, tone = self.number(phase), self.name()
        self.op(
            f"{tone} = pulse.shift_phase {on[1]}, {value}{self._at(start, 0)} : {T}, f64 -> {T}"
        )
        return on[0], tone


# What a gate does: the emitter, its amplitude's name, the lines of its
# qudits; the lines it leaves. The starts are a gate's own schedule, which
# only a function scheduled on its own states.
Body = Callable[[Emitter, str, Sequence[Line]], list[Line]]


def _x(e: Emitter, amplitude: str, lines: Sequence[Line]) -> list[Line]:
    return [e.drive(lines[0], 40, amplitude, 0)]


def _h(e: Emitter, amplitude: str, lines: Sequence[Line]) -> list[Line]:
    line = e.shift_phase(lines[0], math.pi / 2, 0)
    line = e.drive(line, 40, amplitude, 0)
    return [e.shift_phase(line, math.pi / 2, 40)]


def _twice(e: Emitter, amplitude: str, lines: Sequence[Line]) -> list[Line]:
    line = e.drive(lines[0], 24, amplitude, 0)
    line = e.wait(line, 16, 24)
    return [e.drive(line, 24, amplitude, 40)]


def _cx(cycles: int) -> Body:
    def body(e: Emitter, amplitude: str, lines: Sequence[Line]) -> list[Line]:
        control, target = e.sync(lines[0], lines[1])
        target = e.drive(target, cycles, amplitude, 0)
        control, target = e.sync(control, target)
        return [control, target]

    return body


def _late(e: Emitter, amplitude: str, lines: Sequence[Line]) -> list[Line]:
    # Not rigid: the target is driven first and the control only after it;
    # nothing ties the start of the control's line to the target's.
    target = e.drive(lines[1], 40, amplitude, 0)
    control, target = e.sync(lines[0], target)
    control = e.drive(control, 24, amplitude, 40)
    return [control, target]


def _mz(e: Emitter, amplitude: str, lines: Sequence[Line]) -> list[Line]:
    return [e.readout(lines[0], 200, amplitude, 0)]


@dataclass(frozen=True)
class Gate:
    name: str
    body: Body
    amplitude: float
    qudits: int = 1
    readout: bool = False

    @property
    def types(self) -> str:
        return ", ".join([f"{R if self.readout else D}, {T}"] * self.qudits)

    def function(self) -> str:
        """The gate as a function a call runs, not scheduled yet."""
        e = Emitter("    ", timed=True)
        lines = [(f"%l{i}", f"%t{i}") for i in range(self.qudits)]
        kind = R if self.readout else D
        arguments = ", ".join(f"{line}: {kind}, {tone}: {T}" for line, tone in lines)
        left = self.body(e, "%amplitude", lines)
        returned = ", ".join(name for line in left for name in line)
        return "\n".join(
            [
                f"  func.func private @{self.name}(%amplitude: f64, {arguments}) -> ({self.types})"
                f" attributes {{pulse.length_cycles = {self.length} : i64, pulse.schedule_state ="
                " #pulse.schedule_state<timed>} {",
                *e.lines,
                f"    return {returned} : {self.types}",
                "  }",
            ]
        )

    @property
    def length(self) -> int:
        e = Emitter("", timed=True)
        self.body(e, "%amplitude", [(f"%l{i}", f"%t{i}") for i in range(self.qudits)])
        ends = [
            int(start) + int(cycles)
            for cycles, start in re.findall(
                r"duration_cycles = (\d+) : i64, start_cycles = (\d+)", "\n".join(e.lines)
            )
        ]
        return max(ends)


GATES = {
    "x": Gate("x", _x, 0.25),
    "h": Gate("h", _h, 0.125),
    "y": Gate("twice", _twice, 0.2),
    "cx": Gate("cx", _cx(96), 0.2, qudits=2),
    "cx_tuned": Gate("cx_tuned", _cx(120), 0.21, qudits=2),
    "cz": Gate("late", _late, 0.15, qudits=2),
    "mz": Gate("mz", _mz, 0.1, readout=True),
}
# The pairs whose two-qudit gate has a definition of its own.
TUNED = {(1, 0), (2, 1)}
ANGLES = (0.1, 0.2, 0.3)

# One step of a program: a gate's key and its qudits, or ("rz", (qudit,),
# angle index).
Step = tuple[str, tuple[int, ...], int]


@dataclass(frozen=True)
class Machine:
    """A control system of several controllers: the cycles between the
    instants each can start an operation (``grids``), and the controller
    of each qudit's drive and readout line (``owners``; None for a qudit
    whose lines no controller lists, which are on every grid), and how
    many cycles each controller's starts may be off by (``uncertainty``;
    none by default), and the delay of each listed qudit's lines
    (``delays``, by qudit; none by default)."""

    grids: tuple[int, ...]
    owners: tuple[int | None, ...]
    uncertainty: tuple[int, ...] = ()
    delays: tuple[int, ...] = ()

    def grid(self, qudit: int) -> int:
        """The grid of the lines of *qudit*."""
        owner = self.owners[qudit]
        return math.lcm(*self.grids) if owner is None else self.grids[owner]

    def delay(self, qudit: int) -> int:
        """How much later than scheduled the lines of *qudit* play."""
        if not self.delays or self.owners[qudit] is None:
            return 0
        return self.delays[qudit]

    def attribute(self) -> str:
        lines = ", ".join(
            f"#pulse.line<{kind}, qudits = [{qudit}]"
            + (f", delay_cycles = {self.delay(qudit)}" if self.delay(qudit) else "")
            + f", controller = {owner}>"
            for qudit, owner in enumerate(self.owners)
            if owner is not None
            for kind in ("drive", "readout")
        )
        uncertainty = self.uncertainty or (0,) * len(self.grids)
        controllers = ", ".join(
            "#pulse.controller<"
            + ", ".join(
                ([f"grid_cycles = {grid}"] if grid > 1 else [])
                + ([f"start_uncertainty_cycles = {off}"] if off else [])
            )
            + ">"
            for grid, off in zip(self.grids, uncertainty, strict=True)
        )
        return (
            "pulse.control_system = #pulse.control_system<clock_period_fs = 1000000,"
            f" lines = [{lines}], controllers = [{controllers}]>"
        )


@dataclass
class Program:
    qudits: int
    # Runs of steps; a run with a number of rounds is a loop.
    runs: list[tuple[int | None, list[Step]]] = field(default_factory=list)
    measured: int | None = None

    @property
    def rigid(self) -> bool:
        """Whether every gate's own timing is forced: no gate whose lines
        could move apart when its operations are scheduled where it is
        applied."""
        return all(key != "cz" for _, steps in self.runs for key, _, _ in steps)

    @property
    def used(self) -> list[int]:
        qudits = {q for _, steps in self.runs for _, on, _ in steps for q in on}
        return sorted(qudits)

    def definitions(self) -> str:
        keys = {key for _, steps in self.runs for key, _, _ in steps if key != "rz"}
        if self.measured is not None:
            keys.add("mz")
        return "\n".join(GATES[key].function() for key in sorted(keys))

    def text(self, form: str, machine: Machine | None = None) -> str:
        """The program's module: its gates as calls (``"kept"``), written
        where they are applied in schedule blocks (``"blocks"``) or with
        nothing around them (``"in_place"``). With a *machine* the module
        states its control system and the kernel allocates its qudits."""
        e = Emitter("    ")
        state: dict[int, Line] = {}
        if machine is not None:
            for q in range(self.qudits):
                e.op(f"%q{q} = pulse.qudit_alloc {{qudit = {q} : i64}} : !pulse.qudit")
        for q in self.used:
            line, tone = e.name(), e.name()
            e.op(f"{line}, {tone} = pulse.get_drive_line %q{q} : (!pulse.qudit) -> ({D}, {T})")
            state[q] = (line, tone)
        for trips, steps in self.runs:
            if trips is None:
                self._steps(e, form, steps, state)
                continue
            carried = sorted(state)
            zero, one, count, out = e.name(), e.name(), e.name(), e.name()
            e.op(f"{zero} = arith.constant 0 : index")
            e.op(f"{one} = arith.constant 1 : index")
            e.op(f"{count} = arith.constant {trips} : index")
            inner = {q: (e.name(), e.name()) for q in carried}
            types = ", ".join([f"{D}, {T}"] * len(carried))
            arguments = ", ".join(f"{inner[q][k]} = {state[q][k]}" for q in carried for k in (0, 1))
            e.op(
                f"{out}:{2 * len(carried)} = scf.for {e.name()} = {zero} to {count} step {one}"
                f" iter_args({arguments}) -> ({types}) {{"
            )
            e.indent += "  "
            self._steps(e, form, steps, inner)
            e.op("scf.yield " + ", ".join(n for q in carried for n in inner[q]) + f" : {types}")
            e.indent = e.indent[:-2]
            e.op("}")
            for place, q in enumerate(carried):
                state[q] = (f"{out}#{2 * place}", f"{out}#{2 * place + 1}")
        if self.measured is not None:
            line, tone = e.name(), e.name()
            e.op(
                f"{line}, {tone} = pulse.get_readout_line %q{self.measured}"
                f" : (!pulse.qudit) -> ({R}, {T})"
            )
            self._apply(e, form, GATES["mz"], [(line, tone)])
        parameters = ", ".join(f"%q{q}: !pulse.qudit" for q in range(self.qudits))
        if machine is not None:
            parameters = ""
        return "\n".join(
            [
                "module {"
                if machine is None
                else f"module attributes {{{machine.attribute()}}} {{",
                *([self.definitions()] if form == "kept" else []),
                f"  func.func @kernel({parameters}) {{",
                *e.lines,
                "    return",
                "  }",
                "}",
                "",
            ]
        )

    def _steps(self, e: Emitter, form: str, steps: list[Step], state: dict[int, Line]) -> None:
        for key, on, angle in steps:
            if key == "rz":
                state[on[0]] = e.shift_phase(state[on[0]], ANGLES[angle])
                continue
            left = self._apply(e, form, GATES[key], [state[q] for q in on])
            for q, line in zip(on, left, strict=True):
                state[q] = line

    @staticmethod
    def _apply(e: Emitter, form: str, gate: Gate, lines: list[Line]) -> list[Line]:
        amplitude = e.number(gate.amplitude)
        names = ", ".join(name for line in lines for name in line)
        if form == "in_place":
            return gate.body(e, amplitude, lines)
        made = e.name()
        results = [(f"{made}#{2 * k}", f"{made}#{2 * k + 1}") for k in range(len(lines))]
        if form == "kept":
            e.op(
                f"{made}:{2 * len(lines)} = pulse.call @{gate.name}({amplitude}, {names})"
                f" : (f64, {gate.types}) -> ({gate.types})"
            )
            return results
        kind = R if gate.readout else D
        inner = [(e.name(), e.name()) for _ in lines]
        e.op(
            f"{made}:{2 * len(lines)} = pulse.schedule_block asap ({names})"
            f" : ({gate.types}) -> ({gate.types}) {{"
        )
        e.op("^bb0(" + ", ".join(f"{line}: {kind}, {tone}: {T}" for line, tone in inner) + "):")
        e.indent += "  "
        left = gate.body(e, amplitude, inner)
        e.op("pulse.yield " + ", ".join(n for line in left for n in line) + f" : {gate.types}")
        e.indent = e.indent[:-2]
        e.op("}")
        return results


def _program(rng: random.Random, qudits: int) -> Program:
    program = Program(qudits)

    def steps(count: int) -> list[Step]:
        out: list[Step] = []
        for _ in range(count):
            kind = rng.choice(["h", "x", "y", "rz", "cx", "cx", "cz"])
            a, b = rng.sample(range(qudits), 2)
            if kind in ("h", "x", "y"):
                out.append((kind, (a,), 0))
            elif kind == "rz":
                out.append((kind, (a,), rng.randrange(3)))
            elif kind == "cx" and (a, b) in TUNED:
                out.append(("cx_tuned", (a, b), 0))
            else:
                out.append((kind, (a, b), 0))
        return out

    for _ in range(rng.randrange(1, 4)):
        if rng.random() < 0.4:
            trips = rng.choice([2, 3, 5, 40])
            program.runs.append((trips, steps(rng.randrange(1, 4))))
        else:
            program.runs.append((None, steps(rng.randrange(1, 6))))
    if rng.random() < 0.5:
        program.measured = rng.randrange(qudits)
    return program


def generate(count: int, seed: int = 1) -> list[Program]:
    rng = random.Random(seed)
    return [_program(rng, rng.choice([2, 3, 4])) for _ in range(count)]


def machines(count: int, seed: int = 2) -> list[Machine]:
    """A machine of two or three controllers for each of *count* programs
    of up to four qudits: grids that differ, every controller with a qudit
    where there are qudits enough, and now and then a qudit no controller
    lists."""
    rng = random.Random(seed)
    made = []
    for _ in range(count):
        controllers = rng.choice([2, 2, 3])
        grids = tuple(rng.sample([1, 2, 3, 4, 5, 8], controllers))
        owners: list[int | None] = [q % controllers for q in range(4)]
        rng.shuffle(owners)
        if rng.random() < 0.15:
            owners[rng.randrange(4)] = None
        made.append(Machine(grids, tuple(owners)))
    return made


_TIMED = "pulse.schedule_state = #pulse.schedule_state<timed>"
_DRIVE = f"{D}, {W}, {T} -> {D}, {T}"


def _pulse(name: str, cycles: int, amplitude: str, indent: str = "    ") -> str:
    """A square waveform %w{name} of *cycles*; *amplitude* is a number or a
    value's name."""
    lines = [f"%n{name} = arith.constant {cycles} : i64", f"%z{name} = arith.constant 0.0 : f64"]
    if not amplitude.startswith("%"):
        lines.append(f"%a{name} = arith.constant {amplitude} : f64")
        amplitude = f"%a{name}"
    lines.append(f"%w{name} = pulse.square %n{name}, {amplitude}, %z{name} : i64, f64, f64 -> {W}")
    return "".join(f"{indent}{line}\n" for line in lines)


def _timed(start: int, cycles: int) -> str:
    return f"<{{duration_cycles = {cycles} : i64, start_cycles = {start} : i64}}>"


def calls_in_rounds_of_rounds(
    outer: int,
    inner: int = 5,
    idle_through_inner: bool = True,
    middle: int = 0,
    reads_before: bool = False,
) -> str:
    """Rounds of rounds with a call in each, not scheduled.

    ``@three`` lasts 64 cycles on three lines: a 64-cycle drive on its first
    line beside two 16-cycle drives on its second (two drives at once), and
    a wait on its third. Each inner round calls it and then drives its
    second line for 24 cycles. A fourth line goes through both loops
    untouched, so the lines the outer loop carries do not all move alike.
    Calls on all four lines follow the loops, which decide how the lanes
    stand when the last round is placed from the end. Without
    *idle_through_inner* the inner loop carries only the three lines it
    uses, which all move alike. With *middle* a loop of that many rounds
    stands between the two, carrying all four lines. With *reads_before*
    the round around the inner loop first reads the fourth qudit out, on a
    readout line both outer loops carry, and each inner round reads that
    measurement: a value from before the inner loop.
    """
    three = f"{D}, {T}, {D}, {T}, {D}, {T}"
    four = f"{three}, {D}, {T}"
    one = f"{D}, {T}"
    idle = (", %i3 = %o3, %it3 = %ot3", ", %i3, %it3", four, 8, "%s#6, %s#7")
    if not idle_through_inner:
        idle = ("", "", three, 6, "%o3, %ot3")
    # What the outer loops carry: the four drive lines and, with a readout in
    # the round, the readout line (%o4), which the round hands on (%x4).
    carried, count, read, more = four, 8, "", ""
    if reads_before:
        carried, count, more = f"{four}, {R}, {T}", 10, ", %x4, %xt4"
        read = (
            _pulse("r", 40, "0.05", "      ")
            + f"      %x4, %xt4, %meas = pulse.readout %o4, %wr, %ot4, iq : {R}, {W}, {T}"
            f" -> {R}, {T}, !pulse.measurement\n"
        )
    rounds = (
        read + f"      %s:{idle[3]} = scf.for %j = %c0 to %inner step %c1 iter_args(%i0 = %o0,"
        f" %it0 = %ot0, %i1 = %o1, %it1 = %ot1, %i2 = %o2, %it2 = %ot2{idle[0]})"
        f" -> ({idle[2]}) {{\n"
        f"        %g:6 = pulse.call @three(%i1, %it1, %i2, %it2, %i0, %it0) : ({three})"
        f" -> ({three})\n"
        + ("        %bit = pulse.is_set %meas : !pulse.measurement -> i1\n" if reads_before else "")
        + _pulse("k", 24, "0.35", "        ")
        + f"        %k, %kt = pulse.drive %g#2, %wk, %g#3 : {_DRIVE}\n"
        f"        scf.yield %g#4, %g#5, %g#0, %g#1, %k, %kt{idle[1]} : {idle[2]}\n"
        "      }\n"
        f"      scf.yield %s#0, %s#1, %s#2, %s#3, %s#4, %s#5, {idle[4]}{more} : {carried}\n"
    )
    if middle:
        # The rounds above as the body of a loop between: its values are %m.
        rounds = re.sub(r"%o(t?)(\d)\b", r"%m\1\2", rounds).replace("\n      ", "\n        ")
        rounds = (
            f"      %middle = arith.constant {middle} : index\n"
            f"      %m:{count} = scf.for %h = %c0 to %middle step %c1 iter_args(%m0 = %o0,"
            " %mt0 = %ot0, %m1 = %o1, %mt1 = %ot1, %m2 = %o2, %mt2 = %ot2, %m3 = %o3, %mt3 = %ot3"
            + (", %m4 = %o4, %mt4 = %ot4" if reads_before else "")
            + f") -> ({carried}) {{\n  "
            + rounds
            + "      }\n"
            "      scf.yield %m#0, %m#1, %m#2, %m#3, %m#4, %m#5, %m#6, %m#7"
            + (", %m#8, %m#9" if reads_before else "")
            + f" : {carried}\n"
        )
    return (
        "module {\n"
        f"  func.func private @three(%a: {D}, %at: {T}, %b: {D}, %bt: {T}, %c: {D}, %ct: {T})"
        f" -> ({three}) attributes {{pulse.length_cycles = 64 : i64, {_TIMED}}} {{\n"
        + _pulse("s", 16, "0.1")
        + f"    %b1, %bt1 = pulse.drive %b, %ws, %bt {_timed(0, 16)} : {_DRIVE}\n"
        f"    %b2, %bt2 = pulse.drive %b1, %ws, %bt1 {_timed(16, 16)} : {_DRIVE}\n"
        "    %n = arith.constant 32 : i64\n"
        "    %d = pulse.duration_from_int %n : (i64) -> !pulse.duration\n"
        f"    %c1 = pulse.wait %c, %d {_timed(0, 32)} : ({D}, !pulse.duration) -> {D}\n"
        + _pulse("l", 64, "0.1")
        + f"    %a1, %at1 = pulse.drive %a, %wl, %at {_timed(0, 64)} : {_DRIVE}\n"
        f"    return %a1, %at1, %b2, %bt2, %c1, %ct : {three}\n  }}\n"
        f"  func.func private @one(%amp: f64, %d: {D}, %t: {T}) -> ({one})"
        f" attributes {{pulse.length_cycles = 40 : i64, {_TIMED}}} {{\n"
        + _pulse("", 40, "%amp")
        + f"    %d1, %t1 = pulse.drive %d, %w, %t {_timed(0, 40)} : {_DRIVE}\n"
        f"    return %d1, %t1 : {one}\n  }}\n"
        "  func.func @kernel(%q0: !pulse.qudit, %q1: !pulse.qudit, %q2: !pulse.qudit,"
        " %q3: !pulse.qudit) {\n"
        + "".join(
            f"    %l{i}, %t{i} = pulse.get_drive_line %q{i} : (!pulse.qudit) -> ({one})\n"
            for i in range(4)
        )
        + (
            f"    %l4, %t4 = pulse.get_readout_line %q3 : (!pulse.qudit) -> ({R}, {T})\n"
            if reads_before
            else ""
        )
        + "    %c0 = arith.constant 0 : index\n    %c1 = arith.constant 1 : index\n"
        f"    %outer = arith.constant {outer} : index\n"
        f"    %inner = arith.constant {inner} : index\n"
        "    %amp = arith.constant 0.2 : f64\n"
        f"    %r:{count} = scf.for %i = %c0 to %outer step %c1 iter_args(%o0 = %l0, %ot0 = %t0,"
        " %o1 = %l1, %ot1 = %t1, %o2 = %l2, %ot2 = %t2, %o3 = %l3, %ot3 = %t3"
        + (", %o4 = %l4, %ot4 = %t4" if reads_before else "")
        + f") -> ({carried}) {{\n"
        + rounds
        + "    }\n"
        f"    %u:2 = pulse.call @one(%amp, %r#4, %r#5) : (f64, {one}) -> ({one})\n"
        f"    %v:6 = pulse.call @three(%r#6, %r#7, %r#2, %r#3, %r#0, %r#1) : ({three})"
        f" -> ({three})\n"
        f"    %w:2 = pulse.call @one(%amp, %v#0, %v#1) : (f64, {one}) -> ({one})\n"
        f"    %x:6 = pulse.call @three(%v#4, %v#5, %u#0, %u#1, %w#0, %w#1) : ({three})"
        f" -> ({three})\n"
        f"    %y:2 = pulse.call @one(%amp, %x#4, %x#5) : (f64, {one}) -> ({one})\n"
        "    return\n  }\n}\n"
    )
