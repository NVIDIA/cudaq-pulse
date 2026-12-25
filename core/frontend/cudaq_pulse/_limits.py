# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The limits a refused schedule is past, as data: the entries of
``ControllerLimitError.exceeded``, which ``summary()`` shows too. They are
read from the texts of its violations, once, when they are first asked
for: the checks that find a violation only word it, and a program a
control system refuses pays nothing for entries no one reads. Loaded by the
first such read, so a program that asks for none never loads it."""

from __future__ import annotations

import re
from collections.abc import Callable, Iterator, Sequence
from typing import Any

from ._errors import _hide

# pytest leaves this module's lines out of a PulseError's traceback.
__tracebackhide__ = _hide

# The keys of an entry of ``exceeded``, in their order.
FIELDS = ("where", "limit", "line", "count", "value", "bound", "unit", "cycle")

# A record: (where, limit, value, bound, unit, line, cycle), and for a text
# that names its line but not the line's number, that name. ``where`` is
# the control system, a controller, a link, a processor or a classical
# function; ``limit`` the name of the limit (a field of ``Controller``,
# ``ControlSystem``, ``Link`` or ``Processor`` where it is one); ``value``
# what the program needs of it against ``bound``, what it allows, in
# ``unit``; ``line`` and ``cycle`` the control line and the time it is found
# at (``None`` where its text names none). ``value`` and ``bound`` are
# ``None`` for a limit that is not a number.
Record = tuple[Any, ...]

_CONTROLLER = "controllers[0]"
_SYSTEM = "control system"
# As a form's ``where``: the controller the text names, else none.
_NAMED_ONLY = ""
# The record of a text no form reads: an entry of its own, so that the
# counts add up to the number of violations.
_UNREAD: Record = (None, None, None, None, None, None, None)


def _number(text: str) -> int | float:
    """*text*, a number as a violation shows it."""
    try:
        return int(text)
    except ValueError:
        return float(text)


def _owner(label: str) -> str | None:
    """The controller a shared line's *label* names, ``controllers[i]``
    with its model where it has one, from the line's place at its end;
    else ``None``."""
    found = re.search(r"\((controllers\[\d+\](?: \(.*\))?)\.\w+\[\d+\]\)$", label, re.DOTALL)
    return found.group(1) if found else None


def _clock_owner(on: str) -> str | None:
    """The controller a clock's violation is on: ``controllers[i]``, with
    its model where it has one, as its text names it; else ``None`` (the one
    controller)."""
    return on if re.fullmatch(r"controllers\[\d+\](?: \(.*\))?", on, re.DOTALL) else None


def _off_grid(m: re.Match[str]) -> Record:
    # The text names its line (``d3``) and no controller: an entry per line.
    grid, problems, name = int(m["grid"]), m["problems"], m["name"]
    length = re.match(
        r"(\d+) cycles isn't a whole number of timesteps \(the .+? at cycle (\d+);", problems
    )
    if m["coupled"] is not None:
        # A coupling line's own timestep (``CouplingLine.cycles_per_timestep``),
        # by its number among the program's lines.
        start = None if length is not None else re.match(r"the .+? starts at cycle (\d+)", problems)
        return (
            None,
            "cycles_per_timestep",
            None if length is None else int(length[1]),
            grid,
            "cycles",
            int(name),
            int(length[2]) if length is not None else (None if start is None else int(start[1])),
        )
    if length is not None:
        return (
            _NAMED_ONLY,
            "clock_ghz",
            int(length[1]),
            grid,
            "cycles",
            None,
            int(length[2]),
            name,
        )
    start = re.match(r"the .+? starts at cycle (\d+), which", problems)
    begun = None if start is None else int(start[1])
    return (_NAMED_ONLY, "clock_ghz", begun, grid, "cycles", None, begun, name)


def _needs(m: re.Match[str]) -> Record:
    what = m["what"]
    line = re.search(r" on line (\d+) \(qudit ", what)
    cycle = re.search(r" at cycle (\d+)$", what)
    return (
        None,
        "supports",
        None,
        None,
        "",
        None if line is None else int(line[1]),
        None if cycle is None else int(cycle[1]),
    )


def _per_line(m: re.Match[str], limit: str, unit: str) -> Record:
    """A limit of one line: a control line ``line <n>``, or a shared line's
    label, which names its controller."""
    on = m["on"]
    number = re.fullmatch(r"line (\d+)(?: \(coupling of [^)]*\))?", on)
    if number is not None:
        return (None, limit, int(m["value"]), int(m["bound"]), unit, int(number[1]), None)
    return (_owner(on), limit, int(m["value"]), int(m["bound"]), unit, None, None)


def _at_once(m: re.Match[str]) -> Record:
    most, first = m["most"], int(m["first"])
    value = int(m["count"]) if most is None else max(int(most), int(m["count"]))
    return (_SYSTEM, m["name"], value, int(m["limit"]), f"{m['kind']}s", None, first)


# Each form of text a check words a violation in, and its record; the
# first that matches. ``None`` as ``where``: the controller the text is of.
class _Form:
    """A form of text a check words a violation in: its pattern, compiled
    the first time a text holds one of its *markers*, which each text of
    the form holds."""

    __slots__ = ("markers", "source", "pattern")

    def __init__(self, markers: tuple[str, ...], source: str) -> None:
        self.markers, self.source = markers, source
        self.pattern: re.Pattern[str] | None = None

    def match(self, text: str) -> re.Match[str] | None:
        for marker in self.markers:
            if marker in text:
                break
        else:
            return None
        if self.pattern is None:
            # A model a text names can hold a newline.
            self.pattern = re.compile(self.source, re.DOTALL)
        return self.pattern.match(text)


_FORMS: list[tuple[_Form, Callable[[re.Match[str]], Record]]] = [
    (
        _Form(
            (" cycles after the ",),
            r"line (\d+)(?: \(coupling of [^)]*\))?: .+? at (\d+) starts (-?\d+) cycles after "
            r"the .+? at -?\d+"
            r"(?: with the waits of run-time length at their lowest lengths, and (\d+)\b.+?)?; "
            r"the controller needs exactly \d+ or at least (\d+)",
        ),
        # Across a wait of run-time length: the first distance that breaks it.
        lambda m: (
            None,
            "min_idle_cycles",
            int(m[4] or m[3]),
            int(m[5]),
            "cycles",
            int(m[1]),
            int(m[2]),
        ),
    ),
    (
        _Form(
            (" tone frequencies; ",),
            r"(?P<on>.+?): (?P<value>\d+) tone frequencies; the controller holds (?P<bound>\d+) "
            r"per line",
        ),
        lambda m: _per_line(m, "max_frequencies_per_line", "tones"),
    ),
    (
        _Form(
            (" lasts ",),
            r"line (\d+) \(.+? of qudits? .+?\): the .+? at (\d+) lasts (\d+) cycles; the "
            r"(?:controller|line) plays none (?:shorter|longer) than (\d+) \(.+?\.(\w+)\)",
        ),
        lambda m: (None, m[5], int(m[3]), int(m[4]), "cycles", int(m[1]), int(m[2])),
    ),
    (
        _Form(
            (": its waveforms take ",),
            r"(?P<on>.+?): its waveforms take (?P<value>\d+) samples; the (?:controller|line)'s "
            r"waveform memory holds (?P<bound>\d+)",
        ),
        lambda m: _per_line(m, "waveform_memory_samples", "samples"),
    ),
    (
        _Form(
            ("shared waveform memory",),
            r"its waveforms take (\d+) samples; the controller's shared waveform memory holds "
            r"(\d+)",
        ),
        lambda m: (None, "waveform_memory_samples", int(m[1]), int(m[2]), "samples", None, None),
    ),
    (
        # When it starts, against when the detector is free.
        _Form(
            (" starts before the detector is free at ",),
            r"detector .+?: the (?:readout|acquisition windows?) of qudit .+? at (-?\d+) starts "
            r"before the detector is free at (-?\d+) \(",
        ),
        lambda m: (
            None,
            "detector_recovery_cycles",
            int(m[1]),
            int(m[2]),
            "cycles",
            None,
            int(m[1]),
        ),
    ),
    (
        _Form(
            (" depends on the readout ending at ", " depends on the window ending at "),
            r"line (\d+)(?: \(coupling of [^)]*\))?: the .+? at (\d+) depends on the "
            r"(?:readout|window) ending at "
            r"(-?\d+); the "
            r"controller needs (\d+) cycles of feedback latency",
        ),
        lambda m: (
            None,
            "feedback_latency_cycles",
            int(m[2]) - int(m[3]),
            int(m[4]),
            "cycles",
            int(m[1]),
            int(m[2]),
        ),
    ),
    (
        _Form(
            (" has a timeout; ",),
            r"the wait for .+? at (\d+) has a timeout; the controller cannot stop waiting",
        ),
        lambda m: (None, "supports_timeouts", None, None, "", None, int(m[1])),
    ),
    (
        _Form(
            (" updates its tone ",),
            r"update bus \d+ \(.*?\): the .+? on line (\d+) at (\d+) updates its tone (-?\d+) "
            r"cycles after the .+? on line \d+ at \d+; the bus carries one update per (\d+) "
            r"cycles \(Controller\.update_buses\)",
        ),
        lambda m: (None, "update_buses", int(m[3]), int(m[4]), "cycles", int(m[1]), int(m[2])),
    ),
    (
        _Form(
            (" plays while the call to ",),
            r"line (\d+): the .+? at (\d+) plays while the call to .+? sent at \d+ is out, until "
            r"its answer is due at (\d+); the controller blocks on calls",
        ),
        lambda m: (None, "blocks_on_calls", int(m[2]), int(m[3]), "cycles", int(m[1]), int(m[2])),
    ),
    (
        _Form(
            (" peaks at amplitude ",),
            r"line (\d+) \(.+? of qudit .+?\): the .+? at (\d+) peaks at amplitude (\S+); the "
            r"controller plays at most (\S+) \(Controller\.max_amplitude\)",
        ),
        lambda m: (
            None,
            "max_amplitude",
            float(m[3]),
            float(m[4]),
            "amplitude",
            int(m[1]),
            int(m[2]),
        ),
    ),
    (
        _Form(
            (".max_slew_per_ns)",),
            r"line (\d+) \(.+? of qudit .+?\): the .+? at (\d+) (?:changes by (\S+) per ns .+?|"
            r"has an envelope .+?); the line drives at most (\S+) per ns \(\w+\.max_slew_per_ns\)",
        ),
        lambda m: (
            None,
            "max_slew_per_ns",
            None if m[3] is None else float(m[3]),
            float(m[4]),
            "per ns",
            int(m[1]),
            int(m[2]),
        ),
    ),
    (
        # A coupling line's output, in volts: its amplitude over the line's
        # amplitude_per_volt.
        _Form(
            (".max_volts; ",),
            r"line (\d+) \(coupling of [^)]*\): the drive at (-?\d+) reaches (\S+) V; the line "
            r"plays at most (\S+) V \(.+?\.max_volts; ",
        ),
        lambda m: (None, "max_volts", float(m[3]), float(m[4]), "V", int(m[1]), int(m[2])),
    ),
    (
        _Form(
            (".max_volts_per_ns)",),
            r"line (\d+) \(coupling of [^)]*\): the drive at (-?\d+) changes by (\S+) V per ns "
            r".*?; the line plays at most (\S+) V per ns \(.+?\.max_volts_per_ns\)",
        ),
        lambda m: (
            None,
            "max_volts_per_ns",
            float(m[3]),
            float(m[4]),
            "V per ns",
            int(m[1]),
            int(m[2]),
        ),
    ),
    (
        _Form(
            (".max_frequency_offset_hz)",),
            r"line (\d+) \(.+? of qudit .+?\): the .+? at (\d+) plays (?:its tone at \S+ Hz, "
            r"(\S+) Hz from .+?|a tone whose .+?); the line plays at most (\S+) Hz from it "
            r"\(\w+\.max_frequency_offset_hz\)",
        ),
        lambda m: (
            None,
            "max_frequency_offset_hz",
            None if m[3] is None else float(m[3]),
            float(m[4]),
            "Hz",
            int(m[1]),
            int(m[2]),
        ),
    ),
    (
        _Form(
            (" drives and readouts",),
            r"(\d+) drives and readouts(?:, a rolled loop's body counted once)?; the controller "
            r"(?:holds|plays) at most (\d+)",
        ),
        lambda m: (None, "max_pulses", int(m[1]), int(m[2]), "pulses", None, None),
    ),
    (
        _Form(
            (" instructions",),
            r"(\d+) instructions(?:, a rolled loop's body counted once)?; the controller "
            r"holds at most (\d+)",
        ),
        lambda m: (None, "max_instructions", int(m[1]), int(m[2]), "instructions", None, None),
    ),
    (
        _Form(
            (" plays samples made for ",),
            r"line (\d+): the .+? at (\d+) plays samples made for (\S+) GHz, and the "
            r"controller's lines play (\S+) GHz",
        ),
        lambda m: (
            None,
            "sample_rate_ghz",
            _number(m[3]),
            _number(m[4]),
            "GHz",
            int(m[1]),
            int(m[2]),
        ),
    ),
    (
        # Several controllers: an outcome from another one.
        _Form(
            (", whose outcome reaches it ",),
            r"the .+? on line (\d+) at (\d+) .+? the readout of .+? ending at (-?\d+), whose "
            r"outcome reaches it \S+ cycles later, at (-?\d+) \(",
        ),
        lambda m: (
            None,
            "feedback_latency_cycles",
            int(m[2]) - int(m[3]),
            int(m[4]) - int(m[3]),
            "cycles",
            int(m[1]),
            int(m[2]),
        ),
    ),
    (
        _Form(
            (" alignment_tolerance_cycles of ",),
            r"the sync at (\d+) lines up .+, but they land within (\S+) of its cycles of where "
            r"they are meant to .+, more than its alignment_tolerance_cycles of (\S+);",
        ),
        lambda m: (
            None,
            "alignment_tolerance_cycles",
            _number(m[2]),
            _number(m[3]),
            "cycles",
            None,
            int(m[1]),
        ),
    ),
    (
        _Form(
            (
                "on no controller",
                "not on the one Controller",
            ),
            r"line (\d+) \(the (\w+) line of qudit .+?\) is (?:not on the one Controller|on no "
            r"controller)",
        ),
        lambda m: (_SYSTEM, f"{m[2]}_lines", None, None, "", int(m[1]), None),
    ),
    (_Form((" needs '",), r"(?P<what>the .+?) needs '[^']*', which "), _needs),
    (
        _Form(
            ("which has one instance per controller",),
            r"the .+? of .+? over link (?P<link>'.*?'|\".*?\"), which has one instance per "
            r"controller, is on (?P<on>.+); a call over it runs on one controller's instance",
        ),
        lambda m: (
            f"link {m['link']}",
            "per_controller",
            len(re.findall(r"(?:^|, )controllers\[\d+\]", m["on"])),
            1,
            "controllers",
            None,
            None,
        ),
    ),
    (
        _Form(
            ("which the link does not reach",),
            r"the .+? of .+? over link (?P<link>'.*?'|\".*?\") .+?, which the link does not reach",
        ),
        lambda m: (f"link {m['link']}", "controllers", None, None, "", None, None),
    ),
    (
        _Form(
            ("of run-time qudit",),
            r"line (\d+) is the drive line of run-time qudit \d+, bound to qudit",
        ),
        lambda m: (_SYSTEM, "broadcast", None, None, "", int(m[1]), None),
    ),
    (
        _Form(
            (", computed at run time, of ",),
            r"line \S+, on (?P<on>.+?) at \S+ GHz: the .+? that is event \d+ has a .+?, computed "
            r"at run time, of (?P<first>-?[\d.e+-]+)(?:, [^ ]+)* cycles for some outcomes, which "
            r"isn't a whole number of the line's timesteps of (?P<grid>\d+) cycles",
        ),
        lambda m: (
            _clock_owner(m["on"]),
            "clock_ghz",
            _number(m["first"]),
            int(m["grid"]),
            "cycles",
            None,
            None,
        ),
    ),
    (
        _Form(
            (" waveform whose operand ",),
            r"line \S+, on (?P<on>.+?) at \S+ GHz: the .+? that is event \d+ plays a .+? waveform "
            r"whose operand .+? is computed at run time",
        ),
        lambda m: (_clock_owner(m["on"]), "clock_ghz", None, None, "", None, None),
    ),
    (
        _Form(
            (" moves in timesteps of ",),
            r"line (?P<name>\S+)(?P<coupled> \(coupling of [^)]*\))? moves in timesteps of "
            r"(?P<grid>\d+) cycles; (?P<problems>.+)",
        ),
        _off_grid,
    ),
    (
        _Form(
            ("; the control system plays at most ",),
            r"(?P<count>\d+) (?P<kind>\w+)s (?:play|can play) at once (?:from|at) cycle "
            r"(?P<first>-?\d+)(?:, and up to (?P<most>\d+))?.*?; the control system plays at "
            r"most (?P<limit>\d+) \((?P<name>\w+)\)",
        ),
        _at_once,
    ),
    (
        _Form(
            (" tones at once from cycle ",),
            r"(?P<on>.+) (?:plays|can play) (?P<count>\d+) tones at once from cycle "
            r"(?P<first>-?\d+)(?:, and up to (?P<most>\d+))?.*?; it plays at most (?P<limit>\d+) "
            r"\(max_concurrent_tones\)",
        ),
        lambda m: (
            _owner(m["on"]),
            "max_concurrent_tones",
            max(int(m["count"]), int(m["most"] or 0)),
            int(m["limit"]),
            "tones",
            None,
            int(m["first"]),
        ),
    ),
    (
        _Form((" does not support",), r"(?P<name>.+?) uses .+? \(.*\), which .+ does not support"),
        lambda m: (m["name"], "unsupported", None, None, "", None, None),
    ),
    (
        _Form(
            (" is not fixed-cost, which ",),
            r"(?P<name>.+?) is not fixed-cost, which .+ runs only: ",
        ),
        lambda m: (m["name"], "fixed_cost_only", None, None, "", None, None),
    ),
]

_LABEL = re.compile(r"controllers\[\d+\]")


def record(text: str) -> Record | None:
    """The record of the violation *text* says, ``None`` for a text no
    check words. A controller's own violation in a control system of
    several starts with its label, ``controllers[i]: `` or, where it has a
    model, ``controllers[i] (model): ``; a model can hold any text, ``): ``
    too, so the label is read up to each ``): `` in turn, the longest first,
    until a form reads the rest."""
    label = _LABEL.match(text)
    if label is not None:
        end = label.end()
        if text.startswith(": ", end):
            found = _read(text[end + 2 :], text[:end])
            if found is not None:
                return found
        elif text.startswith(" (", end):
            cut = len(text)
            while True:
                cut = text.rfind("): ", end, cut + 2)
                if cut < 0:
                    break
                found = _read(text[cut + 3 :], text[: cut + 1])
                if found is not None:
                    return found
    return _read(text, None)


def _read(text: str, label: str | None) -> Record | None:
    """The record of *text*, a violation without its *label*, by the first
    form that reads it; ``None`` if none does."""
    for form, made in _FORMS:
        found = form.match(text)
        if found is not None:
            made_record = made(found)
            where = made_record[0]
            if where is None:
                where = label or _CONTROLLER
            elif where == _NAMED_ONLY:
                where = label
            return (where, *made_record[1:])
    return None


def _usage_records(usage: Any) -> dict[str, Record]:
    """By text, the records of the violations of a usage report: those of
    a limit by how much (``usage.exceeded``, in the order of its texts)."""
    by_text: dict[str, Record] = {}
    exceeded = list(usage.exceeded)
    k = 0
    for text in usage.violations:
        if k < len(exceeded):
            e = exceeded[k]
            over = e.value - e.most
            amount = f"{over:.0f}" if isinstance(e.value, float) else str(over)
            if text.endswith(f": {amount} {e.unit} over"):
                by_text[text] = (e.where, e.limit, e.value, e.most, e.unit, None, None)
                k += 1
    return by_text


def corners(violations: Any) -> Iterator[tuple[int, list[str]]]:
    """For each violation of *violations* (``_loops.Violations``): how many
    it stands for, and its text built for the first and the last copy of
    each loop it lies in. Its times are linear in the copies' numbers, so
    the earliest and the furthest are among these, whatever the rounds."""
    from ._loops import _Copies, _moved, _render

    def walk(parts: Sequence[Any], shifts: list[Any], count: int) -> Iterator[Any]:
        for part in parts:
            if type(part) is _Copies:
                if not part.size:
                    continue
                ends = sorted({part.first, part.count - 1})
                moved = [_moved(s, part.offset, j, part.period) for s in shifts for j in ends]
                yield from walk(part.parts, moved, count * (part.count - part.first))
                continue
            yield count, [_render(part, s) for s in shifts]

    return walk(violations._parts, [0], 1)


def exceeded(violations: Sequence[str], usage: Any = None) -> tuple[dict[str, Any], ...]:
    """The entries of *violations*, one per limit, place and line: how many
    violations it has (``count``), the first ``cycle`` among them and the
    ``value`` furthest past its ``bound``; in the order of their first
    violation. A rolled loop's violations are counted from its body,
    whatever its rounds. Texts no form reads are one entry, with ``None``
    for each field but ``count``, so the counts add up to the number of
    violations. *usage*: the usage report the violations of processors come
    from."""
    # By limit, place and line: [count, value, bound, cycle, unit].
    groups: dict[tuple[Any, ...], list[Any]] = {}
    known = {} if usage is None else _usage_records(usage)

    def add(count: int, texts: Sequence[str]) -> None:
        records = [known.get(t) or record(t) for t in texts]
        first = records[0]
        if first is None:
            first = _UNREAD
        # By where, limit and line; and by the line's name where the text
        # names no controller and no line number.
        key = (first[0], first[1], first[5], *first[7:])
        group = groups.get(key)
        if group is None:
            group = groups[key] = [0, first[2], first[3], first[6], first[4]]
        group[0] += count
        for other in records:
            if other is not None:
                _merge(group, other)

    if isinstance(violations, (list, tuple)):
        for text in violations:
            add(1, (text,))
    else:
        for count, texts in corners(violations):
            add(count, texts)
    return tuple(
        {
            "where": where,
            "limit": limit,
            "line": line,
            "count": count,
            "value": value,
            "bound": bound,
            "unit": unit,
            "cycle": cycle,
        }
        for (where, limit, line, *_), (count, value, bound, cycle, unit) in groups.items()
    )


def _merge(group: list[Any], record: Record) -> None:
    """*group* with *record* among its violations: its first cycle and its
    value furthest past its bound."""
    cycle = record[6]
    if cycle is not None and (group[3] is None or cycle < group[3]):
        group[3] = cycle
    value, bound = record[2], record[3]
    if (
        value is not None
        and bound is not None
        and (group[1] is None or group[2] is None or abs(value - bound) > abs(group[1] - group[2]))
    ):
        group[1], group[2] = value, bound
