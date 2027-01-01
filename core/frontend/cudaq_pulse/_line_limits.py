# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Limits of a drive line's analog output: how fast its envelope may change
(``max_slew_per_ns``) and how far a tone it plays may be from the line's
frequency (``max_frequency_offset_hz``).

A line states them, ``DriveLine(0, max_slew_per_ns=0.2)``, or its controller
for every drive line that states none, ``Controller(max_slew_per_ns=0.05)``.
They are limits of the instrument: a program that compiles for its control
system is checked against them, and no export carries them (a backend reads
them from the control system it is given). A line that states one is of a
class of its own, made here; only a process that states one loads this
module, and only a control system that states one is checked against them.
``math.inf`` states no limit: on a line under a controller's limit, the line
has none. Each line has limits of its own: two named lines of one qudit
are two outputs, and a line that states its transition is measured from
that transition's tone.

How a slew is measured, for every kind of waveform alike: the envelope is
sampled at the rate its line plays samples at (``Controller.sample_rate_ghz``,
else one sample per cycle of the controller's clock), the samples the
controller plays, and the slew is the largest change between two samples
that follow each other, divided by the time between them. That includes the
steps at its ends: from what the line plays just before it, idle (0) or the
last sample of a drive that ends where it starts, and into what it plays
just after. A square pulse of amplitude A, sampled at R GHz, so changes by
A x R per ns at each edge. Where two drives that touch play one tone at one
phase, the step between them is the difference of their samples; where the
phase changes, it is the difference of the later drive's first sample,
turned by that change, and the earlier one's last (a phase turned by a
whole number of turns is no change); where the tone's frequency changes, or
a phase is known only at run time, it is taken as the sum of their
magnitudes, the most it can be. A line that several qudits share plays the sum of their
tones: where drives of two or more of them step at one instant, the step of
the output is taken as the sum of the sizes of their steps, exact when their
tones are in phase and the most it can be when not. An envelope whose values
are computed at run time cannot be sampled when the program is compiled: on
a line with a slew limit it is refused. A kept loop is read from five of
its rounds, whatever its count: the first, the second, which stands for
every round but the first and the last, and the last, with the rounds
beside them.
"""

from __future__ import annotations

import gc
import math
from collections.abc import Mapping, Sequence
from fractions import Fraction
from typing import TYPE_CHECKING, Any

from ._errors import InvalidTypeError, InvalidValueError, _hide

# pytest leaves this module's lines out of a PulseError's traceback.
__tracebackhide__ = _hide

if TYPE_CHECKING:
    from ._system import Controller, _Line
    from .compiler import ScheduledKernel

# A change this much past a limit is past it; less is rounding.
_ROUNDING = 1e-9

# 2 pi * 2**189, rounded down (Turns.h): radians of a phase counted in
# turns, in integers.
_TWO_PI = 0xC90FDAA22168C234C4C6628B80DC1CD129024E088A67CC74
_TWO_PI_BITS = 189


class _Phases:
    """The phases a check walk counts (``controller_events(phases=)``): by
    event, the phase of the carrier each drive plays at its start and where
    it ends (its tone's phase plus the turns of the frequency that phase is
    counted from since the start of the shot), in radians (NaN where
    unknown); and, for the drives of the loops the walk summarizes (and of
    the copy before each), those phases exactly, in whole parts of a turn
    (``whole``). The walk counts a phase as time / (b * 2**64) + value /
    2**128 turns (Turns.h): over b * 2**128 both are whole."""

    __slots__ = ("whole", "starts", "ends", "exact")

    def __init__(self, phases: list[Any]) -> None:
        b: int = phases[0]
        self.whole = whole = b << 128
        self.starts = memoryview(phases[1]).cast("d")
        self.ends = memoryview(phases[2]).cast("d")

        def turns(time_high: int, time_low: int, value_high: int, value_low: int) -> int:
            time = time_high << 64 | time_low
            value = value_high << 64 | value_low
            return ((time << 64) + value * b) % whole

        self.exact: dict[int, tuple[int, int]] = {
            index: (turns(*e[:4]), turns(*e[4:])) for index, e in phases[3].items()
        }


def _radians(turns: int, whole: int) -> float:
    """*turns* of a turn of *whole* in radians, in [-pi, pi], rounded once."""
    turns %= whole
    if 2 * turns > whole:
        turns -= whole
    return (turns * _TWO_PI) / (whole << _TWO_PI_BITS)


# By line class, the class of its lines that state a limit.
_CLASSES: dict[type, type] = {}


def _checked(value: Any, name: str, owner: str, *, zero: bool) -> float | None:
    """*value*, a limit *name* of *owner*, checked: a number above 0 (at
    least 0 where *zero*), ``math.inf`` for no limit (on a line, in place of
    its controller's), or ``None``."""
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise InvalidTypeError(f"{owner}.{name} is a number or None, got {value!r}")
    number = float(value)
    if math.isnan(number) or number < 0 or (number == 0 and not zero):
        bound = "at least 0" if zero else "above 0"
        raise InvalidValueError(
            f"{owner}.{name} must be a number {bound} (math.inf: no limit), got {value!r}"
        )
    return number


def stated(controller: Controller) -> None:
    """*controller*'s own limits, checked (``Controller.__post_init__``): it
    states one, so a control system made of it is checked against them
    (``Controller._analog``)."""
    from ._system import _LIMITED, Controller

    for name, zero in (("max_slew_per_ns", False), ("max_frequency_offset_hz", True)):
        object.__setattr__(
            controller, name, _checked(getattr(controller, name), name, "Controller", zero=zero)
        )
    _LIMITED.add(Controller)
    object.__setattr__(controller, "_analog", True)


class _Limited(tuple[Any, ...]):
    """What a line that states a limit of its output adds to its class: the
    limits, ``(max_slew_per_ns, max_frequency_offset_hz)``, kept beside its
    items, and in its equality, hash, repr, pickle and system file data."""

    __slots__ = ()
    _base: type
    _limits: tuple[float | None, float | None]

    @property
    def max_slew_per_ns(self) -> float | None:
        return self._limits[0]

    @property
    def max_frequency_offset_hz(self) -> float | None:
        return self._limits[1]

    def _plain(self) -> Any:
        """The line without its limits (with its name, transition, Rabi
        scale and calibrations, where it has them: ``_named_lines``)."""
        plain: Any = tuple.__new__(self._base, tuple(self))
        extras = getattr(self, "_extras", None)
        if extras is not None:
            plain._extras = extras
        return plain

    def __eq__(self, other: object) -> bool:
        if other.__class__ is not self.__class__:
            return NotImplemented
        assert isinstance(other, _Limited)
        return (
            tuple.__eq__(self, other)
            and self._limits == other._limits
            and getattr(self, "_extras", None) == getattr(other, "_extras", None)
        )

    def __ne__(self, other: object) -> bool:
        equal = self.__eq__(other)
        return equal if equal is NotImplemented else not equal

    def __hash__(self) -> int:
        extras = getattr(self, "_extras", None)
        if extras is None:
            return hash((tuple.__hash__(self), self._limits))
        return hash((tuple.__hash__(self), self._limits, extras))

    def __repr__(self) -> str:
        text = repr(self._plain())
        return (
            text[:-1]
            + "".join(
                f", {name}={value!r}"
                for name, value in zip(_NAMES, self._limits, strict=True)
                if value is not None
            )
            + ")"
        )

    def __reduce__(self) -> tuple[Any, ...]:
        return (_restored, (self._plain(), *self._limits))

    def _undelayed(self) -> Any:
        return limited(self._plain()._undelayed(), *self._limits)

    def _file_data(self) -> dict[str, Any]:
        """The line as a system file holds it, with its limits."""
        data = self._plain()._data()
        if not isinstance(data, dict):
            data = {"qudit": data}
        for name, value in zip(_NAMES, self._limits, strict=True):
            if value is not None:
                data[name] = _written(value)
        return data


_NAMES = ("max_slew_per_ns", "max_frequency_offset_hz")


def _written(value: float) -> float | str:
    """*value* as a system file holds it: JSON has no infinity, so
    ``math.inf`` is the string ``"inf"``, which the system-file reader reads
    back (``_system._infinite_limits``)."""
    return "inf" if value == math.inf else value


def _restored(plain: Any, slew: float | None, offset: float | None) -> Any:
    return limited(plain, slew, offset)


def limited(line: _Line, slew: Any, offset: Any) -> Any:
    """*line* stating the limits *slew* and *offset* (``None``: its
    controller's), checked."""
    base = getattr(line, "_base", type(line))
    # A broadcast line is of a class of its own, written as a DriveLine.
    owner = "DriveLine" if line._role == "drive" else "ReadoutLine"
    if line._role != "drive":
        given = "max_slew_per_ns" if slew is not None else "max_frequency_offset_hz"
        raise InvalidValueError(
            f"{owner} states no {given}: a limit of a line's analog output is stated on a "
            "drive line (DriveLine) or its controller"
        )
    limits = (
        _checked(slew, "max_slew_per_ns", owner, zero=False),
        _checked(offset, "max_frequency_offset_hz", owner, zero=True),
    )
    plain: Any = tuple.__new__(base, tuple(line))
    # A line with a name, transition, Rabi scale or calibrations: its base
    # is of the class _named_lines made, and it keeps them.
    extras = getattr(line, "_extras", None)
    if extras is not None:
        plain._extras = extras
    if limits == (None, None):
        return plain
    cls = _CLASSES.get(base)
    if cls is None:
        cls = type(
            base.__name__,
            (_Limited, base),
            {"__module__": base.__module__, "__qualname__": base.__qualname__, "_base": base},
        )
        _CLASSES[base] = cls
        if extras is not None:
            from ._named_lines import _BASES

            _BASES[cls] = _BASES[base]
        from ._system import _LIMITED

        _LIMITED.add(cls)
    made: Any = tuple.__new__(cls, tuple(plain))
    made._limits = limits
    if extras is not None:
        made._extras = extras
    return made


def file_data(controller: Controller, data: dict[str, Any]) -> None:
    """*data*, ``controller.as_dict()`` without these limits, with them: the
    controller's own and those its drive lines state."""
    for name in _NAMES:
        value = getattr(controller, name)
        if value is not None:
            data[name] = _written(value)
    lines: Sequence[Any] = controller.drive_lines
    if any(isinstance(line, _Limited) for line in lines):
        data["drive_lines"] = [
            line._file_data() if isinstance(line, _Limited) else line._data() for line in lines
        ]


# ── The check ────────────────────────────────────────────────────────────────

# A kept loop of more rounds than this is read from five of them: the first,
# the second (which stands for every round but the first and the last), the
# third and the one before the last (only as what the rounds beside them
# touch), and the last; fewer are read round by round.
_READ_ROUNDS = 5
# At one instant of a shared output, at most this many choices of one step
# per qudit are compared (arms of branches); past it the steps are summed.
_CHOICES = 4096
# Set False to read every round of every loop (what the summarized reading
# is compared with).
_SUMMARIZE = True


class _Stated:
    """The limits a drive line plays under: each with the class that states
    it, ``DriveLine`` or ``Controller``, and the controller's label in a
    control system of several."""

    __slots__ = (
        "slew",
        "slew_by",
        "offset",
        "offset_by",
        "rate_ghz",
        "label",
        "frequency_hz",
        "transition",
        "name",
    )

    def __init__(self, line: Any, controller: Controller, rate_ghz: float, label: str) -> None:
        own_slew = None if line is None else line.max_slew_per_ns
        own_offset = None if line is None else line.max_frequency_offset_hz
        self.frequency_hz = None if line is None else line.frequency_hz
        self.transition = None if line is None else line.transition
        self.name = None if line is None else line.name
        slew = controller.max_slew_per_ns if own_slew is None else own_slew
        offset = controller.max_frequency_offset_hz if own_offset is None else own_offset
        # math.inf: the line states that it has no limit.
        self.slew = None if slew == math.inf else slew
        self.slew_by = "Controller" if own_slew is None else "DriveLine"
        self.offset = None if offset == math.inf else offset
        self.offset_by = "Controller" if own_offset is None else "DriveLine"
        self.rate_ghz = rate_ghz
        self.label = label


def _stated(
    controllers: Sequence[Controller], program_ghz: float
) -> tuple[dict[tuple[int, int], _Stated], _Stated | None]:
    """By (carrier index, place) of each qudit a drive line reaches, the
    place being the line's among the drive lines that reach the qudit, in
    the order the controllers list them (``_named_lines._Spec.numbers``),
    the limits the line plays under, where it has one (one object for all
    the qudits of one line); and for a controller that plays every line
    (one that lists none), its limits for all of them."""
    from ._system import _label

    by_line: dict[tuple[int, int], _Stated] = {}
    places: dict[int, int] = {}
    every: _Stated | None = None
    several = len(controllers) > 1
    for index, controller in enumerate(controllers):
        rate = controller.sample_rate_ghz or controller.clock_ghz or program_ghz
        label = f"{_label(index, controller)}: " if several else ""
        if not controller.drive_lines and not controller.readout_lines:
            if (
                controller.max_slew_per_ns is not None
                or controller.max_frequency_offset_hz is not None
            ):
                every = _Stated(None, controller, rate, label)
                if every.slew is None and every.offset is None:
                    every = None
            continue
        lines: Sequence[Any] = controller.drive_lines
        for line in lines:
            limits = _Stated(line, controller, rate, label)
            stated = limits.slew is not None or limits.offset is not None
            for qudit in line.qudits:
                place = places.get(qudit, 0)
                places[qudit] = place + 1
                if stated:
                    by_line[qudit, place] = limits
    return by_line, every


def _of_lines(
    lowered: ScheduledKernel,
    lines: Sequence[Any],
    by_line: Mapping[tuple[int, int], _Stated],
    every: _Stated | None,
) -> dict[int, _Stated]:
    """By walk line of *lowered*, a drive line's limits, where it has
    any: a qudit reaches two drive lines only where they are named,
    and the module gives each acquisition its line's place there."""
    from ._system import _Line

    places = lowered._concrete().line_places() if _Line._named else None
    found: dict[int, _Stated] = {}
    for number, line in enumerate(lines):
        if line["role"] != "drive":
            continue
        place = places[number] if places is not None and number < len(places) else 0
        limits = by_line.get((line["qudit"], place), every)
        if limits is not None:
            found[number] = limits
    return found


class _Played:
    """A drive of the walk as it plays in one round of the kept loops around
    it: its event, its start and end, and the rounds (``ctx``: per loop,
    outermost first, (loop, round, role, rounds, period), the role one of
    ``all``, ``first``, ``mid``, ``aux``, ``last``)."""

    __slots__ = (
        "event",
        "start",
        "end",
        "ctx",
        "phase",
        "ending",
        "texts",
        "offsets",
    )

    def __init__(
        self,
        event: Mapping[str, Any],
        shift: int,
        ctx: tuple[Any, ...],
        phase: float,
        ending: float,
    ) -> None:
        self.event = event
        self.start: int = event["start_cycles"] + shift
        self.end: int = event["end_cycles"] + shift
        self.ctx = ctx
        # The phase of the carrier it plays at its start and where it ends,
        # in radians, each rounded once from the walk's exact count (NaN
        # where the walk counts none: a phase known only at run time).
        self.phase = phase
        self.ending = ending
        # Its violations of the slew limit and of the offset limit, each a
        # tuple of text and times (ints), in order.
        self.texts: list[tuple[str | int, ...]] = []
        self.offsets: list[tuple[str | int, ...]] = []


def _every_drive(events: Sequence[Mapping[str, Any]], phases: _Phases) -> list[_Played]:
    """The drives of *events*, a walk of every round, with the phases the
    walk counted (*phases*)."""
    starts, ends = phases.starts, phases.ends
    return [
        _Played(e, 0, (), starts[n], ends[n]) for n, e in enumerate(events) if e["kind"] == "drive"
    ]


def _rounds(copies: int) -> list[tuple[int, str]]:
    if copies <= _READ_ROUNDS:
        return [(j, "all") for j in range(copies)]
    return [(0, "first"), (1, "mid"), (2, "aux"), (copies - 2, "aux"), (copies - 1, "last")]


def _touching(events: Sequence[Mapping[str, Any]]) -> set[int]:
    """The drives of *events* that overlap or end where another drive of
    their line starts (or start where one ends)."""
    by_line: dict[Any, list[tuple[int, int, int]]] = {}
    for n, e in enumerate(events):
        if e["kind"] == "drive" and e["end_cycles"] is not None:
            by_line.setdefault(e["line"], []).append((e["start_cycles"], e["end_cycles"], n))
    found: set[int] = set()
    for spans in by_line.values():
        spans.sort()
        reach, holder = None, -1
        for start, end, n in spans:
            # Sorted by start: a drive touches an earlier one exactly when
            # it starts at or before the furthest end so far.
            if reach is not None and start <= reach:
                found.add(n)
                found.add(holder)
            if reach is None or end > reach:
                reach, holder = end, n
    return found


def _with_next_rounds(nodes: list[Any], touching: set[int]) -> set[int]:
    """*touching* (``_touching``) with each drive of a loop's summarized
    round whose copy in the round before touches a drive: the walk lists no
    round after the summarized one, so a round's last drive that touches
    only the next round's first is found touching only in that copy."""
    for node in nodes:
        if type(node) is int:
            continue
        size = node.end - node.begin
        touching.update(i + size for i in range(node.begin - size, node.begin) if i in touching)
        _with_next_rounds(node.body, touching)
    return touching


def _materialized(
    nodes: list[Any],
    events: Sequence[Mapping[str, Any]],
    shift: int,
    ctx: tuple[Any, ...],
    out: list[_Played],
    phases: _Phases,
    loops: tuple[tuple[int, int], ...] = (),
    steps: dict[tuple[int, int, Any], int] | None = None,
    touching: set[int] | None = None,
) -> bool:
    """The drives of *nodes* (``_loops._tree``), each loop read from the
    rounds ``_rounds`` names, in program order, onto *out*; *phases*: the
    walk's phases (``_Phases``); *loops*: (the events of one round,
    the round) of each loop around them. A drive's phase turns by as much
    each round as from the round the walk lists before the loop's first
    copy to that copy, counted in the walk's exact turns: a later round's
    phase is exact at any count, and unknown where the walk has no exact
    phase for it. ``False`` where that does not hold: a tone whose
    frequency changes from round to round, a phase known in one round and
    not the other, or one the walk knows with no exact turns of it.

    ``False`` too where two drives of one line at one frequency that touch
    a drive (``_touching``) turn by different amounts each round, in a loop
    of more rounds than ``_READ_ROUNDS`` (*steps*: by loop, line and
    frequency, the turn of each round): the turn between them then differs
    from round to round, and so may the step where they touch, which the
    second round does not stand for. A drive that touches none steps only
    from and into idle, where its phase does not matter, and a loop of
    fewer rounds is read round by round."""
    exact, whole = phases.exact, phases.whole
    if steps is None:
        steps = {}
    if touching is None:
        touching = _with_next_rounds(nodes, _touching(events))
    for node in nodes:
        if type(node) is int:
            event = events[node]
            if event["kind"] != "drive" or event["end_cycles"] is None:
                continue
            phase, ending = phases.starts[node], phases.ends[node]
            now = exact.get(node)
            turns = None if now is None else [now[0], now[1]]
            for level, (size, j) in enumerate(loops):
                before = events[node - size]
                if before["frequency_hz"] != event["frequency_hz"]:
                    return False
                if (before["phase_rad"] is None) != (event["phase_rad"] is None):
                    return False
                was = exact.get(node - size)
                if now is None or was is None:
                    if not math.isnan(phases.starts[node]):
                        return False
                elif node in touching and ctx[level][3] > _READ_ROUNDS:
                    # Only the start's turns (now[0]) are compared: a drive
                    # ends at its start's turn plus its own, the same in
                    # every round, so the end's step follows the start's.
                    key = (ctx[level][0], event["line"], event["frequency_hz"])
                    if (
                        steps.setdefault(key, (now[0] - was[0]) % whole)
                        != (now[0] - was[0]) % whole
                    ):
                        return False
                if j:
                    if turns is None or now is None or was is None:
                        turns = None
                        phase = ending = math.nan
                    else:
                        turns[0] += j * (now[0] - was[0])
                        turns[1] += j * (now[1] - was[1])
                        phase = _radians(turns[0], whole)
                        ending = _radians(turns[1], whole)
            out.append(_Played(event, shift, ctx, phase, ending))
            continue
        size = node.end - node.begin
        if node.begin < size:
            # A guard: the walk lists a round before the one it summarizes
            # from, so a loop's events always have one before them.
            return False
        for j, role in _rounds(node.copies):
            inner = (*ctx, (id(node), j, role, node.copies, node.period))
            if not _materialized(
                node.body,
                events,
                shift + j * node.period,
                inner,
                out,
                phases,
                (*loops, (size, j)),
                steps,
                touching,
            ):
                return False
    return True


def _summable(
    nodes: list[Any], events: Sequence[Mapping[str, Any]], span: tuple[int, int] | None
) -> bool:
    """Whether every round of each loop of *nodes* plays as its first: no
    loop whose lines move by periods of their own, and no condition in a
    loop on a readout or answer of that loop (a branch in it, which each
    round runs apart). *span*: the events of the outermost loop."""
    for node in nodes:
        if type(node) is int:
            if span is None:
                continue
            for condition in events[node]["conditions"]:
                refs = [*condition.get("readouts", ()), *condition.get("answers", ())]
                if not refs or any(span[0] <= r < span[1] for r in refs):
                    return False
            continue
        if node.lines is not None or node.period < 0:
            return False
        if not _summable(node.body, events, span or (node.begin, node.end)):
            return False
    return True


def _window(
    node: Any, events: Sequence[Mapping[str, Any]], lines: set[int]
) -> tuple[int, int] | None:
    """The cycles *node* (``_loops._tree``) plays drives of *lines* in, all
    its rounds: (first, last); None if it plays none."""
    if type(node) is int:
        event = events[node]
        if event["kind"] != "drive" or event["end_cycles"] is None:
            return None
        if event["line"] not in lines:
            return None
        return event["start_cycles"], event["end_cycles"]
    found = [w for w in (_window(n, events, lines) for n in node.body) if w is not None]
    if not found:
        return None
    return min(w[0] for w in found), max(w[1] for w in found) + (node.copies - 1) * node.period


def _alone_in_time(nodes: list[Any], events: Sequence[Mapping[str, Any]], lines: set[int]) -> bool:
    """Whether each loop of *nodes* plays the drives of *lines* (one output)
    alone while it runs: no drive of them outside it overlaps its rounds, so
    the steps of the output in a round are those of that round alone."""
    items: list[tuple[int, int, bool]] = []
    for node in nodes:
        found = _window(node, events, lines)
        if found is not None:
            items.append((found[0], found[1], type(node) is not int))
    items.sort()
    reach = None
    for k, (lo, hi, loop) in enumerate(items):
        if loop and (
            (reach is not None and reach > lo) or (k + 1 < len(items) and items[k + 1][0] < hi)
        ):
            return False
        reach = hi if reach is None else max(reach, hi)
    return all(_alone_in_time(node.body, events, lines) for node in nodes if type(node) is not int)


def violations(lowered: ScheduledKernel, controller: Controller | None) -> tuple[Any, bool]:
    """The drives of *lowered* past the limits of their lines' analog
    output, of *controller* or else of the controllers it compiled for, and
    whether that is exact: ``False`` when a value some limit needs is a
    float parameter, to be checked with each call's values. A kept loop is
    read from five of its rounds (``_rounds``), whatever its count: past a
    list, the violations are a sequence that builds each when read.

    The cyclic collector waits while it runs, as while the walk builds its
    events: what it builds is garbage only when it returns, and a
    collection meanwhile would only walk it. The collector is one switch for
    the process: a check that ends turns it back on, also while a check in
    another thread is still running."""
    collecting = gc.isenabled()
    try:
        gc.disable()
        return _violations(lowered, controller)
    finally:
        if collecting:
            gc.enable()


def _violations(lowered: ScheduledKernel, controller: Controller | None) -> tuple[Any, bool]:
    """``violations``, the cyclic collector aside."""
    machine = lowered.options.machine
    if controller is not None:
        controllers: Sequence[Controller] = (controller,)
    elif machine._system is not None:
        controllers = machine._system.controllers
    elif machine.controller is not None:
        controllers = (machine.controller,)
    else:
        return [], True
    program_ghz = lowered.quantum_system.clock_ghz
    by_line, every = _stated(controllers, program_ghz)
    if not by_line and every is None:
        return [], True
    if lowered._role is not None and lowered._unbound():
        # Which line a runtime qudit plays on is known per call.
        return [], False
    from .controller import _check_walk, _walk

    values = not lowered.parameters
    played: list[_Played] = []
    if _SUMMARIZE:
        repeats: list[Any] = []
        phases: list[Any] = []
        lines, events, *_ = _walk(
            lowered, values, None, True, summary=(repeats, None), phases=phases
        )
        if repeats:
            from ._loops import _tree

            tree, _ = _tree(events, repeats)
            if not (
                _summable(tree, events, None)
                and _apart_outputs(tree, events, _of_lines(lowered, lines, by_line, every), every)
                and _materialized(tree, events, 0, (), played, _Phases(phases))
            ):
                phases = []
                lines, events = _check_walk(lowered, phases)
                played = []
        if not played:
            played = _every_drive(events, _Phases(phases))
    else:
        phases = []
        lines, events = _check_walk(lowered, phases)
        played = _every_drive(events, _Phases(phases))
    on_line: dict[int, list[_Played]] = {}
    for p in played:
        if p.event["end_cycles"] is not None:
            on_line.setdefault(p.event["line"], []).append(p)
    exact = True
    samples: dict[Any, Any] = {}
    # The frequencies of the lines' own tones, read once (``_own_tone``).
    tones: list[Any] = []
    of_line = _of_lines(lowered, lines, by_line, every)
    # By output (a line's limits; a line of its own per qudit under a
    # controller that plays every line): the walk lines that play on it.
    outputs: dict[Any, list[int]] = {}
    for number, mine in sorted(on_line.items()):
        line = lines[number]
        limits = of_line.get(number)
        if limits is None:
            continue
        named = _said(limits, number, line["qudit"])
        if limits.slew is not None:
            outputs.setdefault(number if limits is every else id(limits), []).append(number)
            spc = Fraction(repr(limits.rate_ghz)) / Fraction(repr(program_ghz))
            known = _slews(named, mine, limits, spc, samples, values, None)
            exact = exact and known
        if limits.offset is not None:
            reference = _reference(lowered, limits, line["qudit"], number, tones)
            known = _offsets(named, mine, limits, reference, values)
            exact = exact and known
    for numbers in outputs.values():
        if len(numbers) > 1:
            _together(lowered, numbers, on_line, lines, of_line, samples)
    found: list[Any] = []
    replicated = False
    for _, mine in sorted(on_line.items()):
        for name in ("texts", "offsets"):
            kept = [p for p in mine if getattr(p, name) and not any(c[2] == "aux" for c in p.ctx)]
            if not kept:
                continue
            if any(p.ctx for p in kept):
                replicated = True
            found.extend(_assembled([(p.ctx, getattr(p, name)) for p in kept], 0))
    if not replicated:
        return ["".join(map(str, text)) for text in found], exact
    from ._loops import LAZY_AFTER, Violations, _Text

    parts = [_Text(*text) if type(text) is tuple else text for text in found]
    lazy = Violations(parts)
    if len(lazy) <= LAZY_AFTER:
        return list(lazy), exact
    return lazy, exact


def _assembled(items: list[tuple[tuple[Any, ...], list[Any]]], depth: int) -> list[Any]:
    """The violations of *items* (rounds, texts), in program order: those of
    a loop's second round stand for every round but its first and last."""
    from ._loops import _Copies, _Text

    parts: list[Any] = []
    k = 0
    while k < len(items):
        ctx, texts = items[k]
        if len(ctx) <= depth:
            parts.extend(texts)
            k += 1
            continue
        key = ctx[depth][:2]
        end = k
        while end < len(items) and len(items[end][0]) > depth and items[end][0][depth][:2] == key:
            end += 1
        inner = _assembled(items[k:end], depth + 1)
        _, _, role, copies, period = ctx[depth]
        if role == "mid" and inner:
            body = [_Text(*text) if type(text) is tuple else text for text in inner]
            parts.append(_Copies(body, 0, copies - 2, period))
        else:
            parts.extend(inner)
        k = end
    return parts


def _apart_outputs(
    tree: list[Any],
    events: Sequence[Mapping[str, Any]],
    of_line: Mapping[int, _Stated],
    every: _Stated | None,
) -> bool:
    """Whether each output that several walk lines play on (a shared line)
    plays the drives of a kept loop alone while it runs (``_alone_in_time``)."""
    shared: dict[int, set[int]] = {}
    for number, limits in of_line.items():
        if limits is not every and limits.slew is not None:
            shared.setdefault(id(limits), set()).add(number)
    return all(_alone_in_time(tree, events, group) for group in shared.values() if len(group) > 1)


def _said(limits: _Stated, number: int, qudit: int) -> str:
    """Walk line *number*, a drive line of *qudit*, as a refusal names it:
    by its name where it has one."""
    if limits.name is not None:
        return f"{limits.label}drive line {limits.name!r} of qudit {qudit} (line {number})"
    return f"{limits.label}line {number} (drive of qudit {qudit})"


def _own_tone(
    lowered: ScheduledKernel, limits: _Stated, number: int, tones: list[Any]
) -> float | None:
    """The frequency of walk line *number*'s own tone where its line states
    a transition (as the export's ``native_frequency_hz`` of such a line),
    else ``None``. *tones* holds the module's ``line_frequencies()`` once
    read: one walk of the module per check, not one per line."""
    if limits.transition is None:
        return None
    if not tones:
        tones.append(lowered._concrete().line_frequencies())
    found = tones[0]
    hz = found[number] if number < len(found) else None
    return None if hz is None else float(hz)


def _reference(
    lowered: ScheduledKernel, limits: _Stated, qudit: int, number: int, tones: list[Any]
) -> float:
    """The frequency of walk line *number*, a drive line of *qudit*: the
    one a broadcast line states, else that of the line's own tone where it
    states a transition, else the frequency its qudit's 0-1 drive tone
    starts every shot at (as an export's ``native_frequency_hz``)."""
    if limits.frequency_hz is not None:
        return float(limits.frequency_hz)
    own = _own_tone(lowered, limits, number, tones)
    if own is not None:
        return own
    _, drive, _ = lowered.quantum_system._frequency_tables(qudit + 1)
    return float(drive[qudit])


def _sampled(
    tree: Any, duration: int, spc: Fraction, samples: dict[Any, Any], every: bool = False
) -> Any:
    """Of the envelope *tree* over *duration* cycles at *spc* samples per
    cycle: its largest change between two samples, its first sample and
    its last (with *every*, the changes between each two as well); ``None``
    when it is not built from numbers alone."""
    key = (repr(tree), duration, spc, every)
    if key in samples:
        return samples[key]
    from .controller import sample_waveform

    found: Any = None
    if tree is not None:
        try:
            z = sample_waveform(tree, duration, float(spc))
        except (ValueError, TypeError, KeyError):
            z = None
        if z is not None and len(z):
            import numpy as np

            changes = np.abs(np.diff(z))
            inside = float(changes.max()) if len(z) > 1 else 0.0
            found = (inside, complex(z[0]), complex(z[-1]))
            if every:
                found = (*found, changes.tolist())
    samples[key] = found
    return found


def _over(value: float, most: float) -> bool:
    return value > most * (1.0 + _ROUNDING)


def _exclusive(a: Mapping[str, Any], b: Mapping[str, Any]) -> bool:
    from .controller import _exclusive

    return _exclusive(a, b)


def _arms(event: Mapping[str, Any]) -> set[tuple[Any, Any]]:
    return {(c["branch"], c["arm"]) for c in event["conditions"]}


def _always_with(other: Mapping[str, Any], event: Mapping[str, Any]) -> bool:
    """Whether *other* plays whenever *event* does: in no arm of a branch
    that *event* is not in."""
    return _arms(other) <= _arms(event)


def _slews(
    named: str,
    played: list[_Played],
    limits: _Stated,
    spc: Fraction,
    samples: dict[Any, Any],
    values: bool,
    steps: list[tuple[int, float, tuple[Any, ...], _Played, str]] | None,
) -> bool:
    """The drives of *played*, one walk line's, whose envelope changes
    faster than the line's slew limit, noted on each; ``False`` when some
    envelope waits for a float parameter. With *steps*, every step of the
    line's envelope there too: (instant in samples x the denominator of
    *spc*, size, the drives it is between, the drive it is noted on, where
    in it)."""
    most = limits.slew
    assert most is not None
    per_sample = limits.rate_ghz
    bound = f"the line drives at most {most:g} per ns ({limits.slew_by}.max_slew_per_ns)"
    ends: dict[int, list[_Played]] = {}
    starts: dict[int, list[_Played]] = {}
    for p in played:
        ends.setdefault(p.end, []).append(p)
        starts.setdefault(p.start, []).append(p)
    exact = True
    every = steps is not None
    of: dict[int, Any] = {}
    for p in played:
        event = p.event
        of[id(p)] = _sampled(
            event.get("waveform"),
            event["end_cycles"] - event["start_cycles"],
            spc,
            samples,
            every,
        )
    num, den = spc.numerator, spc.denominator

    def say(p: _Played, step: float, *where: str | int) -> None:
        p.texts.append(
            (
                f"{named}: the drive at ",
                p.start,
                f" changes by {step * per_sample:.6g} per ns ",
                *where,
                f"; {bound}",
            )
        )

    for p in played:
        mine = of[id(p)]
        if mine is None:
            if not values:
                exact = False
                continue
            p.texts.append(
                (
                    f"{named}: the drive at ",
                    p.start,
                    " has an envelope that is not known before it runs, so how fast it changes "
                    f"cannot be checked; {bound}: give it values known when the kernel is "
                    "lowered, or give the line max_slew_per_ns=math.inf (no limit)",
                )
            )
            continue
        inside, first, last = mine[:3]
        if _over(inside * per_sample, most):
            say(p, inside, "within its envelope")
        at = p.start * num
        before = [b for b in ends.get(p.start, ()) if not _exclusive(b.event, p.event)]
        for previous in before:
            theirs = of[id(previous)]
            if theirs is None:
                continue
            step = _join(previous, theirs[2], p, first)
            if _over(step * per_sample, most):
                say(p, step, "from the drive at ", previous.start, " it follows")
            if steps is not None:
                steps.append((at, step, (previous.event, p.event), p, "at its start"))
        idle_before = not any(_always_with(b.event, p.event) for b in before)
        if idle_before:
            if _over(abs(first) * per_sample, most):
                say(p, abs(first), "from idle at its start")
            if steps is not None:
                steps.append((at, abs(first), (p.event,), p, "at its start"))
        after = [s for s in starts.get(p.end, ()) if not _exclusive(s.event, p.event)]
        if not any(_always_with(s.event, p.event) for s in after):
            if _over(abs(last) * per_sample, most):
                say(p, abs(last), "into idle at its end")
            if steps is not None:
                steps.append((p.end * num, abs(last), (p.event,), p, "at its end"))
        if steps is not None:
            for k, change in enumerate(mine[3], 1):
                steps.append((at + k * den, change, (p.event,), p, f"at its sample {k}"))
    return exact


def _together(
    lowered: ScheduledKernel,
    numbers: list[int],
    on_line: Mapping[int, list[_Played]],
    lines: Sequence[Any],
    of_line: Mapping[int, _Stated],
    samples: dict[Any, Any],
) -> None:
    """The steps of one output that several walk lines play on (the qudits
    of a shared line), each the sum of its tones: at each instant at which
    drives of two or more of them step, the most the output can step, the
    sum of the sizes of their steps (exact when their tones are in phase,
    the most it can be when not), each step at most one per walk line and
    none of two in other arms of one branch. Past the limit, noted on the
    drive of the lowest walk line among them, where it is larger than each
    step of them that is past the limit alone (noted as well, by
    ``_slews``)."""
    program_ghz = lowered.quantum_system.clock_ghz
    at: dict[int, dict[int, list[Any]]] = {}
    for number in numbers:
        line = lines[number]
        limits = of_line[number]
        assert limits.slew is not None
        spc = Fraction(repr(limits.rate_ghz)) / Fraction(repr(program_ghz))
        mine: list[Any] = []
        # The violations of each drive alone were noted by the first pass.
        noted = {id(p): len(p.texts) for p in on_line[number]}
        _slews("", on_line[number], limits, spc, samples, True, mine)
        for p in on_line[number]:
            del p.texts[noted[id(p)] :]
        for instant, size, between, p, where in mine:
            alone = _over(size * limits.rate_ghz, limits.slew)
            at.setdefault(instant, {}).setdefault(number, []).append(
                (size, between, p, where, alone)
            )
    for instant in sorted(at):
        by_line = at[instant]
        if len(by_line) < 2:
            continue
        best = _most(by_line)
        if best is None:
            continue
        total, chosen = best
        number = min(chosen)
        size, _, p, where, _ = chosen[number]
        line = lines[number]
        limits = of_line[number]
        assert limits.slew is not None
        if not _over(total * limits.rate_ghz, limits.slew):
            continue
        largest_alone = max((s[0] for s in chosen.values() if s[4]), default=0.0)
        if not _over(total, largest_alone):
            continue
        others = sorted(lines[n]["qudit"] for n in chosen if n != number)
        named = _said(limits, number, line["qudit"])
        bound = f"the line drives at most {limits.slew:g} per ns ({limits.slew_by}.max_slew_per_ns)"
        p.texts.append(
            (
                f"{named}: the drive at ",
                p.start,
                f" changes by {total * limits.rate_ghz:.6g} per ns {where} together with the "
                f"drives of qudit {', '.join(map(str, others))} on its output, the sum of its "
                f"tones; {bound}",
            )
        )


def _most(by_line: Mapping[int, list[Any]]) -> tuple[float, dict[int, Any]] | None:
    """The largest sum of one step per walk line of *by_line* over two or
    more lines, no two of them in other arms of one branch: (sum, the step
    chosen of each line); past ``_CHOICES`` choices, the sum of each line's
    largest."""
    numbers = sorted(by_line)
    count = 1
    for n in numbers:
        count *= len(by_line[n]) + 1
    if count > _CHOICES:
        chosen = {n: max(by_line[n], key=lambda s: s[0]) for n in numbers}
        return sum(s[0] for s in chosen.values()), chosen
    best: list[tuple[float, dict[int, Any]] | None] = [None]
    _pick(numbers, by_line, 0, {}, 0.0, best)
    return best[0]


def _apart(a: Any, b: Any) -> bool:
    return any(_exclusive(x, y) for x in a[1] for y in b[1])


def _pick(
    numbers: list[int],
    by_line: Mapping[int, list[Any]],
    k: int,
    chosen: dict[int, Any],
    total: float,
    best: list[tuple[float, dict[int, Any]] | None],
) -> None:
    """``_most``'s choice from walk line ``numbers[k]`` on, with *chosen*
    so far (their sum *total*), the best into ``best[0]``. A function of the
    module, not a closure that calls itself: such a closure is a cycle
    that only the cyclic collector frees, one per call of ``_most``."""
    if k == len(numbers):
        found = best[0]
        if len(chosen) > 1 and (found is None or total > found[0]):
            best[0] = (total, dict(chosen))
        return
    n = numbers[k]
    _pick(numbers, by_line, k + 1, chosen, total, best)
    for step in by_line[n]:
        if all(not _apart(step, other) for other in chosen.values()):
            chosen[n] = step
            _pick(numbers, by_line, k + 1, chosen, total + step[0], best)
            del chosen[n]


def _join(previous: _Played, last: complex, p: _Played, first: complex) -> float:
    """The step from *previous*'s last sample to *p*'s first, which starts
    where it ends: at one frequency, the change the line plays, which plays
    a sample times e^(-i phase), *first* turned back by the change of the
    carrier's phase from where *previous* ends (counted exactly by the walk,
    rounded once; two tones at one frequency compare as their carriers do).
    Else, on another frequency or at a phase known only at run time, the
    most it can be."""
    frequency = p.event["frequency_hz"]
    turn = p.phase - previous.ending
    if frequency is not None and previous.event["frequency_hz"] == frequency and turn == turn:
        if turn == 0.0:
            return abs(first - last)
        return abs(first * complex(math.cos(turn), -math.sin(turn)) - last)
    return abs(first) + abs(last)


def _offsets(
    named: str,
    played: list[_Played],
    limits: _Stated,
    reference: float | None,
    values: bool,
) -> bool:
    """The drives of *played*, one walk line's, whose tone is farther from
    the line's frequency *reference* than its limit, noted on each;
    ``False`` when some frequency waits for a float parameter."""
    most = limits.offset
    assert most is not None
    bound = (
        f"the line plays at most {most:g} Hz from it ({limits.offset_by}.max_frequency_offset_hz)"
    )
    exact = True
    for p in played:
        frequency = p.event["frequency_hz"]
        if frequency is None or reference is None:
            if not values:
                exact = False
                continue
            p.offsets.append(
                (
                    f"{named}: the drive at ",
                    p.start,
                    " plays a tone whose frequency is not known before it runs; "
                    f"{bound}: give it a frequency known when the kernel is lowered, or give "
                    "the line max_frequency_offset_hz=math.inf (no limit)",
                )
            )
            continue
        off = abs(frequency - reference)
        if off > most * (1.0 + _ROUNDING) and off - most > 1e-6:
            p.offsets.append(
                (
                    f"{named}: the drive at ",
                    p.start,
                    f" plays its tone at {frequency:.10g} Hz, {off:.6g} Hz from the line's "
                    f"{reference:.10g} Hz; {bound}",
                )
            )
    return exact
