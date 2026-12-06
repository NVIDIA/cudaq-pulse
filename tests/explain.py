# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A reference model of the tones' frequencies and phases, apart from the
compiler's walks: it reads a lowered program's printed MLIR, follows each
tone through its ops, and gives every drive and readout the frequency and
phase that a rule for tone changes gives it.

It reads a program with no loop or call left in it (a program written out,
as ``unroll_threshold=10**7`` lowers one), whose values are constants; it
may hold measured branches. For any other it gives ``None``. Two rules:

``"placed"``
    A change takes effect at the cycle the schedule gives it
    (``start_cycles``), and a tone turns at its frequency from there.
    Frequencies are summed in double, a shift at a time.
``"pulse"``
    A change takes effect at the start of the next drive or readout of its
    tone: the state there is the state at the tone's previous pulse, run
    forward between the two starts at that pulse's frequency, then every
    change written between them, in program order. A frequency is a whole
    number of 2^-64 Hz, each set or shift rounded once to it.

A tone's phase is counted against the frequency it starts at (its line's,
or the one ``pulse.tone`` gives it). After a branch, a tone whose arms
leave it in different states has no known phase (``None``), and no known
frequency if the arms leave it at different frequencies. Rows are
``(start_cycles, line, frequency_hz, phase_rad)``, sorted, as ``rows``
reads them from the export.
"""

from __future__ import annotations

import copy
import math
import re
from fractions import Fraction
from typing import Any

Row = tuple[int, int, float | None, float | None]
_RULES = ("placed", "pulse")
_CHANGES = (
    "pulse.shift_phase",
    "pulse.set_phase",
    "pulse.shift_frequency",
    "pulse.set_frequency",
)
_WAVEFORMS = ("pulse.square", "pulse.gaussian", "pulse.duration_from_int", "pulse.is_set")
_OP = re.compile(
    r"^\s*(?:(?P<results>%[\w#:, %]+?)\s*=\s*)?(?P<op>[a-z_]+\.[a-z_]+)\b(?P<rest>.*)$"
)
_OPERAND = re.compile(r"%\w+(?:#\d+)?")


def rows(lowered: Any) -> list[Row]:
    """The drive and readout rows of `lowered`'s /1 export."""
    events = lowered.export_to_controller(version=1)["events"]
    return _sorted(
        (e["start_cycles"], e["line"], e["frequency_hz"], e.get("phase_rad"))
        for e in events
        if e["kind"] in ("drive", "readout")
    )


def _sorted(found: Any) -> list[Row]:
    return sorted(found, key=lambda r: (r[0], r[1], r[2] or 0.0, r[3] or 0.0))


def same(a: list[Row], b: list[Row], tolerance: float = 1e-9) -> bool:
    """Whether two row lists agree: cycles, lines and frequencies exactly,
    phases within `tolerance` modulo 2 pi."""
    if len(a) != len(b):
        return False
    for x, y in zip(a, b, strict=True):
        if x[:3] != y[:3] or (x[3] is None) != (y[3] is None):
            return False
        if x[3] is not None and y[3] is not None:
            if abs(math.remainder(x[3] - y[3], 2 * math.pi)) > tolerance:
                return False
    return True


def _fixed(hertz: float) -> int:
    """`hertz` in whole 2^-64 Hz, rounded once, halves up."""
    return math.floor(Fraction(hertz) * 2**64 + Fraction(1, 2))


def _results(text: str) -> list[str]:
    """The SSA names a result list defines: ``%7:2`` is ``%7#0, %7#1``."""
    names: list[str] = []
    for part in text.split(","):
        part = part.strip()
        if ":" in part:
            base, count = part.split(":")
            names += [f"{base}#{i}" for i in range(int(count))]
        elif part:
            names.append(part)
    return names


class _Tone:
    """A tone's state: `hertz` (the double sum, rule "placed") or `units`
    (the exact sum, rule "pulse") is None when unknown, and so is the
    phase when `known` is False."""

    def __init__(self, hertz: float, phase: float) -> None:
        self.start = _fixed(hertz)
        self.hertz: float | None = hertz
        self.units: int | None = _fixed(hertz)
        self.turns = Fraction(0)  # frequency times time
        self.values = phase  # radians given to it
        self.known = True
        self.at = 0  # the cycle the state is at
        self.reach = 0  # the end of its latest drive, or a later change
        self.pending: list[tuple[str, float]] = []


class _Op:
    def __init__(self, op: str, results: list[str], rest: str) -> None:
        self.op, self.results, self.rest = op, results, rest
        head = rest.split("<{")[0].split(" {")[0].split(" : ")[0]
        self.operands = _OPERAND.findall(head)
        self.arms: list[list[_Op]] = []


def _parse(text: str) -> list[_Op] | None:
    """The ops of ``@main``, with each ``scf.if``'s arms nested in it."""
    stack: list[list[_Op]] = []
    for raw in text.splitlines():
        stripped = raw.strip()
        if not stack:
            if stripped.startswith("func.func @main"):
                stack.append([])
            continue
        if stripped == "} else {":
            stack[-1].append(_Op("arm", [], ""))  # marks the else arm
            continue
        if stripped == "}" or stripped.startswith("} {"):  # an scf.if may end in attributes
            if len(stack) == 1:
                return stack[0]
            arm = stack.pop()
            ops = stack[-1][-1]
            ops.arms.append(arm)
            continue
        if stripped.startswith("^"):
            return None
        m = _OP.match(raw)
        if m is None:
            continue
        op = _Op(m.group("op"), _results(m.group("results") or ""), m.group("rest"))
        if op.op == "arm":
            continue
        if stripped.endswith("{") and op.op == "scf.if":
            stack[-1].append(op)
            stack.append([])
            continue
        stack[-1].append(op)
    return None


def _split_else(ops: _Op) -> None:
    """An scf.if parsed as one arm holding an else marker: two arms."""
    if len(ops.arms) == 1:
        arm = ops.arms[0]
        for i, op in enumerate(arm):
            if op.op == "arm":
                ops.arms = [arm[:i], arm[i + 1 :]]
                return
        ops.arms = [arm, []]


def explain(lowered: Any, rule: str) -> list[Row] | None:
    """The drive and readout rows `rule` gives `lowered`, or ``None`` when
    the program is not one this model reads."""
    lines = lowered.export_to_controller(version=1)["lines"]
    return explain_text(lowered.mlir(), lines, rule)


def explain_text(text: str, lines: list[dict[str, Any]], rule: str) -> list[Row] | None:
    """`explain` from printed MLIR and the export's line table."""
    if rule not in _RULES:
        raise ValueError(f"no rule {rule!r}")
    period = re.search(r"clock_period_fs = (\d+)", text)
    ops = _parse(text)
    if period is None or ops is None:
        return None
    try:
        walk = _Walk(rule, Fraction(int(period.group(1)), 10**15), lines)
        walk.ops(ops, {})
    except _NotReadError:
        return None
    return _sorted(walk.out)


class _NotReadError(Exception):
    pass


class _Walk:
    def __init__(self, rule: str, seconds: Fraction, lines: list[dict[str, Any]]) -> None:
        self.rule, self.seconds = rule, seconds
        self.index = {(line["role"], line["qudit"]): line["line"] for line in lines}
        self.constants: dict[str, float] = {}
        self.qudits: dict[str, int] = {}
        self.out: list[Row] = []

    def frequency(self, tone: _Tone) -> int | None:
        if self.rule == "placed":
            return None if tone.hertz is None else _fixed(tone.hertz)
        return tone.units

    def advance(self, tone: _Tone, to: int) -> None:
        units = self.frequency(tone)
        if units is None:
            tone.known = tone.known and to == tone.at
        elif tone.known:
            tone.turns += Fraction(units - tone.start, 2**64) * (to - tone.at) * self.seconds
        tone.at = to

    def change(self, tone: _Tone, op: str, value: float) -> None:
        if op == "unknown":
            tone.hertz = tone.units = None
            tone.known = False
        elif op == "pulse.shift_phase":
            tone.values += value
        elif op == "pulse.set_phase":
            tone.values, tone.turns, tone.known = value, Fraction(0), True
        elif op == "pulse.shift_frequency":
            tone.hertz = None if tone.hertz is None else tone.hertz + value
            tone.units = None if tone.units is None else tone.units + _fixed(value)
        else:
            tone.hertz, tone.units = value, _fixed(value)

    def value(self, name: str) -> float:
        if name not in self.constants:
            raise _NotReadError
        return self.constants[name]

    def ops(self, ops: list[_Op], env: dict[str, Any]) -> list[Any]:
        """Walk `ops` over `env` (names to tones and line numbers); the
        values an scf.yield gives, if one ends them."""
        for op in ops:
            yielded = self.op(op, env)
            if yielded is not None:
                return yielded
        return []

    def op(self, op: _Op, env: dict[str, Any]) -> list[Any] | None:
        name, rest, operands, results = op.op, op.rest, op.operands, op.results
        start = re.search(r"start_cycles = (-?\d+)", rest)
        if name == "arith.constant":
            value = re.match(r"\s*([-+0-9.eEinfa]+)", rest)
            if value and ": f64" in rest:
                self.constants[results[0]] = float(value.group(1))
        elif name == "pulse.qudit_alloc":
            found = re.search(r"qudit = (\d+)", rest)
            assert found is not None
            self.qudits[results[0]] = int(found.group(1))
        elif name in ("pulse.get_drive_line", "pulse.get_readout_line"):
            role = "drive" if name == "pulse.get_drive_line" else "readout"
            key = (role, self.qudits[operands[0]])
            hertz = re.search(r"frequency_hz = ([^ ]+) ", rest)
            if key not in self.index or hertz is None:
                raise _NotReadError
            env[results[0]] = self.index[key]
            env[results[1]] = _Tone(float(hertz.group(1)), 0.0)
        elif name == "pulse.tone":
            env[results[0]] = _Tone(self.value(operands[0]), self.value(operands[1]))
        elif name in ("pulse.wait", "pulse.sync"):
            for operand, result in zip(operands, results, strict=False):
                env[result] = env[operand]
        elif name in _CHANGES:
            tone = env.get(operands[0])
            if not isinstance(tone, _Tone) or start is None:
                raise _NotReadError
            if self.rule == "placed":
                self.advance(tone, int(start.group(1)))
                tone.reach = max(tone.reach, int(start.group(1)))
                self.change(tone, name, self.value(operands[1]))
            else:
                tone.pending.append((name, self.value(operands[1])))
            env[results[0]] = tone
        elif name in ("pulse.drive", "pulse.readout"):
            self.pulse(op, env, start)
        elif name == "scf.if":
            self.branch(op, env)
        elif name == "scf.yield":
            return [env.get(operand) for operand in operands]
        elif name not in _WAVEFORMS:
            raise _NotReadError
        return None

    def pulse(self, op: _Op, env: dict[str, Any], start: Any) -> None:
        line, tone = env.get(op.operands[0]), env.get(op.operands[2])
        if not isinstance(line, int) or not isinstance(tone, _Tone) or start is None:
            raise _NotReadError
        at = int(start.group(1))
        self.advance(tone, at)
        if op.op == "pulse.drive":
            duration = re.search(r"duration_cycles = (\d+)", op.rest)
            tone.reach = at + int(duration.group(1)) if duration else at
        if self.rule == "pulse":
            for pending in tone.pending:
                self.change(tone, *pending)
            tone.pending = []
        offset = re.search(r"frame_phase_offset = ([^ :}]+)", op.rest)
        if offset is not None:
            tone.values += float(offset.group(1))
        if self.rule == "placed":
            hertz = tone.hertz
        else:
            hertz = None if tone.units is None else float(Fraction(tone.units, 2**64))
        phase = None
        if tone.known and hertz is not None:
            turns = tone.turns - math.floor(tone.turns)
            phase = math.remainder(float(turns) * 2 * math.pi + tone.values, 2 * math.pi)
        self.out.append((at, line, hertz, phase))
        env[op.results[0]] = line
        env[op.results[1]] = tone
        for result in op.results[2:]:
            env[result] = None

    def branch(self, op: _Op, env: dict[str, Any]) -> None:
        _split_else(op)
        arms = []
        for arm in op.arms:
            inner = copy.deepcopy(env)  # tones shared by names stay shared
            arms.append(self.ops(arm, inner) if arm else [])
        then, other = arms
        if not other and op.results:
            raise _NotReadError
        for i, result in enumerate(op.results):
            a, b = then[i], other[i]
            if isinstance(a, _Tone) and isinstance(b, _Tone):
                env[result] = self.merge(a, b)
            else:
                env[result] = a

    def merge(self, a: _Tone, b: _Tone) -> _Tone:
        """The state after a branch whose arms leave `a` and `b`."""
        same_frequency = self.frequency(a) == self.frequency(b) is not None
        if self.frequency(a) == a.start == self.frequency(b) or (
            self.rule == "pulse" and same_frequency
        ):
            # Not detuned, the phase does not turn; under rule "pulse" a
            # detuned one turns alike on both paths from their last pulses.
            at = max(a.at, b.at)
            self.advance(a, at)
            self.advance(b, at)
            a.reach = b.reach = max(a.reach, b.reach)
        if self.rule == "pulse":
            # The time a pulse ends does not enter: a change takes effect
            # at the next pulse's start.
            a.reach = b.reach
            # A phase shift waiting for the next pulse gives that pulse the
            # phase it would if made now: before a phase set, the phase
            # turns alike before and after it.
            for tone in (a, b):
                while tone.pending and tone.pending[0][0] == "pulse.shift_phase":
                    tone.values += tone.pending.pop(0)[1]
                kept = []
                for change in tone.pending:
                    if change[0] == "pulse.shift_phase" and not any(
                        c[0] in ("pulse.set_phase", "unknown") for c in kept
                    ):
                        tone.values += change[1]
                    else:
                        kept.append(change)
                tone.pending = kept
            if a.pending != b.pending:
                # The next pulse takes what the path that runs left.
                a.pending = [("unknown", math.nan)]
        turns = (a.turns - b.turns) * 2 * math.pi + (a.values - b.values)
        if (
            a.hertz != b.hertz
            or a.units != b.units
            or not (a.known and b.known)
            or a.at != b.at
            or a.reach != b.reach
            or abs(math.remainder(float(turns), 2 * math.pi)) > 1e-12
        ):
            a.hertz = a.units = None
            a.known = False
        return a
