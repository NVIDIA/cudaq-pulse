# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""How long one shot of a program takes on the device
(``ScheduledKernel.shot_duration``), and what a controller states of it
(``Shot``, a controller's ``shot``).

A shot is the program, to the latest it can end; then the longer of the
reset the caller asks for and what is left of each readout resonator's
emptying; then the controller's own time between shots, its overhead and the
transfer of each readout's result; all of it rounded up to a whole number of
the controller's shot period, where it has one. Loaded when a controller
states a ``Shot``, or a program is asked for its shot."""

from __future__ import annotations

import math
import operator
import sys
from collections.abc import Mapping
from dataclasses import dataclass, fields
from fractions import Fraction
from typing import TYPE_CHECKING, Any, NamedTuple

from ._errors import InvalidTypeError, InvalidValueError, _hide
from ._units import Time, as_nanoseconds

# pytest leaves this module's lines out of a PulseError's traceback.
__tracebackhide__ = _hide

if TYPE_CHECKING:
    from ._system import Controller
    from ._timing import TimingBreak
    from .compiler import ScheduledKernel

__all__ = ["Shot"]


@dataclass(frozen=True, kw_only=True)
class Shot:
    """What one shot costs a controller beside its program
    (``Controller(shot=Shot(...))``), each a time or a number of ns, held
    in ns: ``Shot(overhead=2 * pulse.us, result_transfer=50 * pulse.ns,
    period=1 * pulse.us)``.

    ``overhead`` is the time the controller takes itself between the end of
    one shot and the start of the next (to arm again and take the next
    trigger); ``result_transfer`` the time it takes to hand on the result of
    each readout a shot makes; ``period``, when set, a fixed clock its shots
    start on, so a shot lasts a whole number of periods (``None``: a shot
    starts when the last one is done). ``ScheduledKernel.shot_duration``
    adds them up. ``as_dict()`` and a system file hold the times stated; no
    export lists them.

    How the controller runs a shot as several programs, one after another,
    which compiling uses to split a program too long for a line's
    instructions (``Controller.max_line_instructions``) into programs that
    each fit; each fact left ``None`` is not known, and a split that needs
    it is refused, naming it. ``programs_per_shot``: the most programs one
    shot runs (at least 2 for a split). ``program_gap``: the time from the
    end of one program to the start of the next, a time or a number of ns.
    ``tones_across_programs``: ``"continue"`` where each line's oscillator
    runs on through the gap, so a tone played before and after a cut keeps
    its frequency and its phase (the next program starts each such tone in
    the state the whole program leaves it in, its phase moved on by the
    gaps it ran on through since the tone's last ``set_phase``);
    ``"restart"`` where each line's oscillator restarts at phase 0 where
    each program starts, so the split moves every drive a program plays on
    by the turns the frequency of the line whose tone it plays makes from
    the start of the shot to the start of that program (a split needs the
    quantum system's absolute frequencies for that); a readout is not
    moved, as its acquisition restarts with it. ``None``: not
    known, so no cut may have a tone played on both sides.
    ``outcomes_across_programs``:
    whether an outcome measured in one program can be read in the next; a
    cut never separates a readout from a branch on it in this version
    either way. ``cut_at``: where a program may be cut, ``"round"`` (the
    default: inside a loop only where a round starts, so every value the
    loop carries from round to round is complete through the gap; elsewhere
    wherever every line is idle) or ``"idle"`` (wherever every line is idle,
    inside a round too)."""

    overhead: float | Time = 0.0
    result_transfer: float | Time = 0.0
    period: float | Time | None = None
    programs_per_shot: int | None = None
    program_gap: float | Time | None = None
    tones_across_programs: str | None = None
    outcomes_across_programs: bool = False
    cut_at: str = "round"

    def __post_init__(self) -> None:
        for name in ("overhead", "result_transfer", "period"):
            given = getattr(self, name)
            if given is None and name == "period":
                continue
            value = as_nanoseconds(given)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise InvalidTypeError(
                    f"Shot.{name} must be a time or a number of ns, got {given!r}"
                )
            value = float(value)
            period = name == "period"
            if not math.isfinite(value) or value < 0 or (period and value == 0):
                raise InvalidValueError(
                    f"Shot.{name} must be a finite time, "
                    + ("more than 0, or None" if period else "0 or more")
                    + f"; got {given!r}"
                )
            object.__setattr__(self, name, value)
        count = self.programs_per_shot
        if count is not None and (
            isinstance(count, bool) or not isinstance(count, int) or count < 1
        ):
            raise InvalidValueError(
                f"Shot.programs_per_shot must be an int of at least 1, or None; got {count!r}"
            )
        gap = self.program_gap
        if gap is not None:
            value = as_nanoseconds(gap)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise InvalidTypeError(
                    f"Shot.program_gap must be a time or a number of ns, or None; got {gap!r}"
                )
            if not math.isfinite(value) or value < 0:
                raise InvalidValueError(
                    f"Shot.program_gap must be a finite time, 0 or more, or None; got {gap!r}"
                )
            object.__setattr__(self, "program_gap", float(value))
        if self.tones_across_programs not in (None, "continue", "restart"):
            raise InvalidValueError(
                "Shot.tones_across_programs is 'continue', 'restart' or None (not known); got "
                f"{self.tones_across_programs!r}"
            )
        if self.cut_at not in ("round", "idle"):
            raise InvalidValueError(f"Shot.cut_at is 'round' or 'idle'; got {self.cut_at!r}")
        if not isinstance(self.outcomes_across_programs, bool):
            raise InvalidTypeError(
                "Shot.outcomes_across_programs is True or False; got "
                f"{self.outcomes_across_programs!r}"
            )
        from . import _timing

        _timing._SHOTS_STATED = True

    def as_dict(self) -> dict[str, Any]:
        """What it states: times in ns, an overhead or transfer of 0, a
        period of ``None`` and facts not known left out."""
        data: dict[str, Any] = {}
        if self.overhead:
            data["overhead"] = float(self.overhead)
        if self.result_transfer:
            data["result_transfer"] = float(self.result_transfer)
        if self.period is not None:
            data["period"] = float(self.period)
        if self.programs_per_shot is not None:
            data["programs_per_shot"] = self.programs_per_shot
        if self.program_gap is not None:
            data["program_gap"] = float(self.program_gap)
        if self.tones_across_programs is not None:
            data["tones_across_programs"] = self.tones_across_programs
        if self.outcomes_across_programs:
            data["outcomes_across_programs"] = True
        if self.cut_at != "round":
            data["cut_at"] = self.cut_at
        return data


def shot_of(given: Any) -> Shot | None:
    """``Controller.shot`` as a ``Shot``: one given, or a mapping of its
    fields, as a system file or a description holds it; ``None`` for one
    that states nothing, which costs a shot nothing."""
    if isinstance(given, Mapping):
        known = [f.name for f in fields(Shot)]
        unknown = [k for k in given if k not in known]
        if unknown:
            raise InvalidValueError(
                f"Controller.shot has no field {unknown[0]!r}; its fields are {', '.join(known)}"
            )
        given = Shot(**given)
    if isinstance(given, Shot):
        return given if given.as_dict() else None
    raise InvalidTypeError(
        f"Controller.shot is a cudaq_pulse.controller.Shot, or None; got {type(given).__name__}"
    )


class _Shot(NamedTuple):
    """The parts of one shot, each an exact number of ns."""

    program: Fraction
    reset: Fraction
    # What is left of a resonator's emptying past the end of the program.
    depletion: Fraction
    overhead: Fraction
    transfer: Fraction
    readouts: int
    period: Fraction | None
    total: Fraction


def _controllers(program: ScheduledKernel) -> list[Controller]:
    """The controllers that run *program*'s shots (as ``_program_limits``
    reads them)."""
    machine = program.options.machine
    system = machine._system
    if machine.controller is not None or system is None:
        return [machine.controller] if machine.controller is not None else []
    return list(system.controllers)


def states_shots(program: ScheduledKernel) -> bool:
    """Whether a controller of *program* states a shot time."""
    return any(c.shot is not None for c in _controllers(program))


# A wait as the scheduled events list it: its line, the start of its first
# round, its length as scheduled, and the trips and shifts of its loops.
_Wait = tuple[int, int, int, tuple[int, ...], tuple[Any, ...]]


def _readouts(
    program: ScheduledKernel,
) -> tuple[dict[int, int], list[tuple[int, int, int, int]], list[_Wait]]:
    """Per qudit, the readouts one shot of *program* makes (a loop's rounds
    each counted, both arms of a measured ``if`` counted: the most a shot
    can make); each readout op as (qudit, line, the start and the end of its
    last round as scheduled); and every wait (``_Wait``), from the scheduled
    events, loops read once."""
    from .compiler import _LISTED_EVENTS

    module = program._concrete() if program.rescheduled or program.carriers else program._module
    with program._lock:
        events = module.event_tree(_LISTED_EVENTS)
    counts: dict[int, int] = {}
    ops: list[tuple[int, int, int, int]] = []
    waits: list[_Wait] = []
    if type(events) is list:
        for kind, line, qudit, start, length in events:
            if start is None or length is None:
                continue
            if kind == "readout" or kind == "probe":
                # A probe fills the resonator as a readout does; its
                # acquisitions are counted apart (_windows).
                if kind == "readout":
                    counts[qudit] = counts.get(qudit, 0) + 1
                ops.append((qudit, line, start, start + length))
            elif kind == "wait":
                waits.append((line, start, length, (), ()))
        return counts, ops, waits
    work: list[tuple[Any, tuple[int, ...]]] = [(events[0], ())]
    while work:
        nodes, trips = work.pop()
        for node in nodes:
            if len(node) == 2:
                if node[0]:
                    work.append((node[1], (*trips, node[0])))
                continue
            kind, line, qudit, start, length, shifts = node
            if start is None or length is None:
                continue
            if kind == "wait":
                waits.append((line, start, length, trips, tuple(shifts)))
                continue
            if kind != "readout" and kind != "probe":
                continue
            if kind == "readout":
                counts[qudit] = counts.get(qudit, 0) + math.prod(trips)
            late = sum(
                (t - 1) * s for t, s in zip(trips, shifts, strict=True) if s is not None and s > 0
            )
            ops.append((qudit, line, start + late, start + late + length))
    return counts, ops, waits


def _windows(program: ScheduledKernel) -> tuple[int, dict[int, int]]:
    """Where the acquisitions (``pulse.acquire``) of *program* are done, and
    how many each qudit makes in a shot: the latest window's end, then the
    stop dead time of the controllers that take them
    (``Controller.acquisition_stop_dead_cycles``, the longest of them); and
    per qudit a loop's rounds each counted, both arms of a measured ``if``
    counted. Each window is read once, however many rounds its loops run;
    0 and none for a program that acquires nothing."""
    if not program._module.holds_probes():
        return 0, {}
    # With its values put in: a window's offset and weights may be values.
    module = program._concrete()
    with program._lock:
        windows = module.acquisition_windows()
    dead = max((c.acquisition_stop_dead_cycles for c in _controllers(program)), default=0)
    # A qudit's return delay opens its windows that much later at the input
    # (_acquire_offsets), in program cycles.
    opened: dict[int, int] = {}
    # A process that has not loaded _system has no line that states one.
    system = sys.modules.get("cudaq_pulse._system")
    if system is not None and system._RETURNING:
        from ._acquire_offsets import return_cycles

        opened = return_cycles(program, program.quantum_system.clock_ghz) or {}
    latest = 0
    counts: dict[int, int] = {}
    for qudit, end, trips, shifts in windows:
        late = sum(
            (t - 1) * s for t, s in zip(trips, shifts, strict=True) if s is not None and s > 0
        )
        latest = max(latest, end + late + dead + opened.get(qudit, 0))
        counts[qudit] = counts.get(qudit, 0) + math.prod(trips)
    return latest, counts


# Loops of more rounds than this, around a loop, are not walked round by
# round: every round of what they hold is counted.
_WALKED = 100_000


def _rounds_before(start: int, trips: tuple[int, ...], shifts: tuple[Any, ...], time: int) -> int:
    """How many rounds of an op that starts at *start*, in loops of *trips*
    that move it by *shifts* a round, start before *time* (all of them,
    where loops around loops are too long to walk)."""
    if start >= time:
        return 0
    if not trips:
        return 1
    step = shifts[0] or 0
    if len(trips) == 1:
        if step <= 0:
            return trips[0]
        return min(trips[0], -(-(time - start) // step))
    if math.prod(trips[:-1]) > _WALKED:
        return math.prod(trips)
    return sum(
        _rounds_before(start + i * step, trips[1:], shifts[1:], time) for i in range(trips[0])
    )


def _held_back(point: TimingBreak, line: int, start: int, waits: list[_Wait]) -> int:
    """The cycles *point*, a ``TimingBreak`` of a wait, can add before a
    readout on *line* whose last round starts at *start*: its highest shift
    for each of its rounds that comes before. Its rounds are the waits on
    its line from its first one on of its lowest length; where none is
    found, every round counts if its first comes before."""
    if line not in point.held_lines or point.first_cycles > start:
        return 0
    most = point.shift_cycles[1] or 0
    if point.bounds_cycles is None or point.wait_line is None:
        return most * point.trips
    lowest = point.bounds_cycles[0]
    rounds = sum(
        _rounds_before(first, trips, shifts, start)
        for wait_line, first, length, trips, shifts in waits
        if wait_line == point.wait_line and length == lowest and first >= point.first_cycles
    )
    return most * (min(rounds, point.trips) if rounds else point.trips)


def _relaxation(program: ScheduledKernel, residual: Any) -> Fraction:
    """The wait after which every qudit *program* uses has relaxed from its
    excited levels to within *residual* of its thermal population: the
    longest of ``T1 ln((1 - p) / residual)``, from the worst case of a qudit
    left wholly excited."""
    if isinstance(residual, bool) or not isinstance(residual, (int, float)):
        raise InvalidTypeError(
            "shot_duration(reset='relax') waits until each qudit's excited population is "
            "within residual= of its thermal one: give residual, a fraction between 0 and 1"
            + ("" if residual is None else f"; got {residual!r}")
        )
    if not 0.0 < residual < 1.0:
        raise InvalidValueError(
            f"shot_duration(residual=) is a fraction between 0 and 1, got {residual!r}"
        )
    system = program.quantum_system
    longest = 0.0
    for index in program.qudits:
        qudit = system.physical_qudits[index]
        t1 = qudit.t1_us
        if not isinstance(t1, (int, float)):
            # Stated per transition: the slowest decay sets the wait.
            t1 = max(t1.values(), default=0.0)
        if not t1 or not t1 > 0:
            name = qudit.label or f"qudit {index}"
            raise InvalidValueError(
                f"shot_duration(reset='relax') waits for each qudit to relax at its T1, and "
                f"{name} states none (t1_us is {qudit.t1_us!r}); give the qudit its T1, or "
                "give reset= the wait as a time"
            )
        p = float(qudit.thermal_population)
        if 1.0 - p > residual:
            longest = max(longest, float(t1) * 1e3 * math.log((1.0 - p) / residual))
    return Fraction(longest)


def _common_period(periods: list[float], clock_ghz: float, per_cycle: Fraction) -> Fraction:
    """The period on which the shots of every controller can start: the one
    period they state, or the least common multiple of theirs, which must be
    a whole number of cycles of the program clock. Each period and the clock
    are read as the decimals they are written as (0.75 ns, 2.4 GHz)."""
    if len(set(periods)) == 1:
        return Fraction(periods[0])
    clock = Fraction(clock_ghz).limit_denominator(10**6)
    numerator, denominator = 1, 0
    for period in periods:
        cycles = Fraction(period).limit_denominator(10**6) * clock
        numerator = math.lcm(numerator, cycles.numerator)
        denominator = math.gcd(denominator, cycles.denominator)
    if denominator != 1:
        stated = " and ".join(f"{p:g} ns" for p in sorted(set(periods)))
        raise InvalidValueError(
            f"the controllers' shot periods {stated} meet nowhere on the program clock "
            f"({clock_ghz:g} GHz): their least common multiple is "
            f"{float(Fraction(numerator, denominator)):g} of its cycles "
            f"({float(per_cycle):g} ns), not a whole number; give the controllers periods "
            "that meet on a cycle, or one period for all of them"
        )
    return numerator * per_cycle


def shot(program: ScheduledKernel, reset: Any = 0.0, residual: Any = None) -> _Shot:
    """The parts of one shot of *program* after a reset *reset*: a time, a
    number of ns or ``"relax"`` (with *residual*)."""
    if isinstance(reset, str):
        if reset != "relax":
            raise InvalidValueError(
                f"shot_duration(reset=) is a time, a number of ns or 'relax', got {reset!r}"
            )
        wait = _relaxation(program, residual)
    else:
        if residual is not None:
            raise InvalidValueError(
                "shot_duration(residual=) goes with reset='relax', which works the wait out "
                f"from it; reset is {reset!r}"
            )
        ns = as_nanoseconds(reset)
        if not isinstance(ns, bool) and not isinstance(ns, (int, float)):
            try:
                ns = operator.index(ns)
            except TypeError:
                pass
        if isinstance(ns, bool) or not isinstance(ns, (int, float)):
            raise InvalidTypeError(
                f"shot_duration(reset=) is a time, a number of ns or 'relax', got {reset!r}"
            )
        if not (math.isfinite(ns) and ns >= 0):
            raise InvalidValueError(
                f"shot_duration(reset=) must be a finite time, 0 or more; got {reset!r}"
            )
        wait = Fraction(reset._n, reset._d) if reset.__class__ is Time else Fraction(ns)
    timing = program.timing
    latest = timing.latest_end_cycles
    if latest is None:
        point = next(p for p in timing.breaks if p.shift_cycles[1] is None)
        where = (
            f"line {point.source_line} of {point.source_file}"
            if point.source_file is not None
            else "a point with no kernel line"
        )
        raise InvalidValueError(
            f"the program has no latest end, so no longest shot: at {where} it waits for "
            f"{'an answer of ' + point.function if point.function else 'an answer'} with no "
            "highest length; give the wait bounds=(lowest, highest)"
        )
    windows_end, windows = _windows(program)
    latest = max(latest, windows_end)
    numerator, denominator = program.quantum_system.clock_ghz.as_integer_ratio()
    per_cycle = Fraction(denominator, numerator)
    length = latest * per_cycle
    counts, ops, waits = _readouts(program)
    # Each acquisition window gives a result, as a readout does.
    for qudit, made in windows.items():
        counts[qudit] = counts.get(qudit, 0) + made
    system = program.quantum_system
    # A resonator empties after its readout's latest end: the end of its last
    # round as scheduled, later by the most each round of a point that holds
    # its line back before it can add.
    depletion = Fraction(0)
    for qudit, line, start, end in ops:
        physical = system.physical_qudits.get(qudit) if qudit >= 0 else None
        readout = None if physical is None else physical.readout
        if readout is None:
            continue
        # Every point has a highest shift here: the latest end is not None.
        later = sum(_held_back(point, line, start, waits) for point in timing.breaks)
        left = (end + later) * per_cycle + Fraction(readout._depletion_ns()) - length
        depletion = max(depletion, left)
    controllers = _controllers(program)
    machine = program.options.machine
    owners = {} if machine._system is None else machine._system._line_owners
    # The controllers run their shots together: the slowest to be done sets
    # the next shot's start.
    overhead = transfer = Fraction(0)
    for index, controller in enumerate(controllers):
        if len(controllers) == 1:
            read = sum(counts.values())
        else:
            read = sum(n for q, n in counts.items() if owners.get(("readout", q)) == index)
        stated = controller.shot
        if stated is None:
            continue
        own = Fraction(stated.overhead)
        moved = Fraction(stated.result_transfer) * read
        if own + moved > overhead + transfer:
            overhead, transfer = own, moved
    periods = [
        float(c.shot.period)
        for c in controllers
        if c.shot is not None and c.shot.period is not None
    ]
    clock = program.quantum_system.clock_ghz
    period = _common_period(periods, clock, per_cycle) if periods else None
    # A program split into several runs them one after another, the
    # controller's gap between each and the next (ScheduledKernel.programs).
    pieces = len(program.programs)
    if pieces > 1:
        gaps = max(
            (Fraction(c.shot.program_gap) for c in controllers if c.shot and c.shot.program_gap),
            default=Fraction(0),
        )
        length += (pieces - 1) * gaps
    total = length + max(wait, depletion) + overhead + transfer
    if period is not None:
        total = math.ceil(total / period) * period
    return _Shot(
        program=length,
        reset=wait,
        depletion=max(depletion - wait, Fraction(0)),
        overhead=overhead,
        transfer=transfer,
        readouts=sum(counts.values()),
        period=period,
        total=total,
    )


def _ns(value: Fraction) -> str:
    return f"{float(value):g} ns"


def lines(program: ScheduledKernel) -> list[str]:
    """What ``print(program.timing)`` shows of one shot without a reset,
    where a controller states a shot time: each part, and the whole."""
    try:
        parts = shot(program)
    except InvalidValueError as refused:
        return [f"one shot: none ({refused})"]
    out = [
        f"one shot, without a reset (shot_duration(reset=...) adds one): {_ns(parts.total)}",
        f"  program, to its latest end: {_ns(parts.program)}",
    ]
    if parts.depletion:
        out.append(f"  resonators emptying after the last readouts: {_ns(parts.depletion)}")
    out.append(f"  controller overhead: {_ns(parts.overhead)}")
    readouts = "1 readout" if parts.readouts == 1 else f"{parts.readouts} readouts"
    out.append(f"  result transfer, {readouts}: {_ns(parts.transfer)}")
    if parts.period is not None:
        out.append(f"  on a shot period of {_ns(parts.period)}: {_ns(parts.total)}")
    return out
