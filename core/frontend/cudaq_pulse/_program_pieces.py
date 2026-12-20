# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A program too long for the instructions its controller's lines hold, as
programs the controller runs one after another in one shot
(``ScheduledKernel.programs``).

Compiling splits a program when a line holds fewer instructions than the
program gives it (``Controller.max_line_instructions``, a line's
``max_instructions``) and the controller states how it runs a shot as
several programs (``Shot.programs_per_shot``, ``Shot.program_gap`` and,
where a tone plays on both sides of a cut, ``Shot.tones_across_programs``).
Without one of those facts the program is refused, and the refusal names
the fact.

Where a program may be cut: at a cycle where no drive, readout or wait runs
on any line, and no readout lies before it with an operation conditioned on
it after it; with ``Shot.cut_at == "round"`` (the default), inside a loop
only where a round of its outermost loop starts, so each value the loop
carries from round to round is complete through the gap. Each cut is the
latest such cycle at which the program from the cut before it still fits
every line (cut greedily: the fewest programs where a later cut never makes a
program hold more); where the program from a cut
fits to no later place, the cuts before it move to earlier places, for a
bounded number of windows. A cut through a loop whose lines repeat at
different periods writes out the rounds that lie across it, 256 at most,
so a place further into such a loop is no place to cut.
Each program is the window of the whole schedule between two cuts, moved to
start at cycle 0, as ``pulse-program-window`` cuts it: a loop the cut falls
in is split by its rounds, and each tone it plays starts in the state the
whole program leaves it in at the cut, set by a ``set_frequency`` and a
``set_phase`` at its start, which count as instructions of their lines. On
oscillators that run on (``Shot.tones_across_programs == "continue"``) a
tone detuned from its line's frequency gains the phase of each gap since
its last ``set_phase``, at its detuning in that gap. On oscillators that
restart at phase 0 with each program (``"restart"``), every drive a
program plays is 2 pi f H further on: f the frequency of the line whose
tone it plays, H the time from the shot's start to the program's start
(its start in the whole program plus the gaps before it). A readout is not
moved: its probe and its acquisition restart together. A cut never lies
between two operations of one tone that the schedule starts out of program
order (a set_phase before the shift it follows, a drive before the changes
of its tone that come before it): the window there is refused. Nor after a
pulse in a measured branch followed by a change of its tone's frequency (or
a set_phase of a tone that may be detuned) that starts before the pulse
ends: the tone's phase there depends on the outcomes.
"""

from __future__ import annotations

import bisect
import math
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

from ._errors import CompilationError, _hide

# pytest leaves this module's lines out of a PulseError's traceback.
__tracebackhide__ = _hide

if TYPE_CHECKING:
    from ._system import Controller, ControlSystem
    from .compiler import ScheduledKernel

# The end of the last window: past every program.
_END = 1 << 62
# The most windows the cut search builds going back from a place it cannot
# go on from (`_greedy`).
_MOST_BACK = 64
_NOT_SPLIT = "the program is not split into programs that fit: "
_TONE_FACT = (
    "whether a line's tone keeps its phase from one program to the next "
    "(Shot.tones_across_programs is not stated)"
)


def _events(lowered: ScheduledKernel) -> list[dict[str, Any]]:
    """The program's events, every execution (format ``/1``)."""
    events: list[dict[str, Any]] = lowered.export_to_controller()["events"]
    return events


def legal_cuts(events: Sequence[Any], tones_continue: bool) -> tuple[list[int], bool]:
    """The cycles the program of *events* may be cut at, in order, and
    whether some cut was given up because a tone plays on both sides of it
    (*tones_continue*: the controller's tones run on through a cut, so such
    a cut is kept)."""
    busy: list[tuple[int, int]] = []
    ends: set[int] = set()
    lines: dict[Any, list[int]] = {}
    for event in events:
        kind = event["kind"]
        start, end = event["start_cycles"], event["end_cycles"]
        if start is None or end is None:
            continue
        if kind in ("drive", "readout", "wait"):
            if end > start:
                busy.append((start, end))
            ends.add(end)
            if kind != "wait":
                span = lines.setdefault(event["line"], [start, start])
                span[0] = min(span[0], start)
                span[1] = max(span[1], start)
        for condition in event.get("conditions") or ():
            for ref in condition.get("readouts", ()):
                # A zero-length operation conditioned on it at a cut lies after
                # the cut: hold the cut back until it is before.
                busy.append((events[ref]["start_cycles"], max(end, event["start_cycles"] + 1)))
    last = max((end for _, end in busy), default=0)
    busy.sort()
    found: list[int] = []
    gave_up = False
    k = 0
    reach = -1
    for cut in sorted(e for e in ends if 0 < e < last):
        while k < len(busy) and busy[k][0] < cut:
            reach = max(reach, busy[k][1])
            k += 1
        if reach > cut:
            continue
        if not tones_continue and any(a < cut <= b for a, b in lines.values()):
            gave_up = True
            continue
        found.append(cut)
    return found, gave_up


def at_round_starts(lowered: ScheduledKernel, places: Sequence[int]) -> list[int]:
    """Of *places*, those outside every loop and those where a round of the
    outermost loop around them starts (``Shot.cut_at == "round"``)."""
    from .controller import _rolled_walk

    loops = [
        (
            item["start_cycles"],
            item["start_cycles"] + item["duration_cycles"],
            item["period_cycles"],
        )
        for item in _rolled_walk(lowered)[1]
        if item["kind"] == "loop" and item.get("start_cycles") is not None
    ]
    return [
        place
        for place in places
        if all(
            not start < place < end or (period and (place - start) % period == 0)
            for start, end, period in loops
        )
    ]


def window(
    lowered: ScheduledKernel,
    start: int,
    end: int,
    gap_phases: Mapping[int, float] | None = None,
    restart_ns: float | None = None,
) -> ScheduledKernel:
    """The program of *lowered* from cycle *start* to *end*, as a program of
    its own (``PulseModule.program_window``): each tone in *gap_phases* (by
    its number) moved on by that phase; with *restart_ns*, on oscillators
    that restart at phase 0 that long into the shot."""
    from .compiler import _lowered

    module = lowered._concrete()
    try:
        with lowered._lock:
            made = module.program_window(
                start, end, dict(gap_phases or {}), math.nan if restart_ns is None else restart_ns
            )
    except ValueError as error:
        where = "its end" if end >= _END else f"cycle {end}"
        raise CompilationError(
            f"the program cannot be cut at cycle {start} and {where}: {error}",
            code="controller_limit",
        ) from None
    # On the whole program's clocks: a controller's timestep holds for each
    # program, which starts on it (every cut is on it).
    return _lowered(
        made,
        lowered.clocks,
        None,
        quantum_system=lowered.quantum_system,
        metrics=lowered.metrics,
        parameters=(),
        qudits=lowered.qudits,
        options=lowered.options,
        scheduled=True,
    )


def _not_split(lowered: ScheduledKernel, system: ControlSystem | None) -> str | None:
    """Why *lowered* is not split, or ``None``."""
    if system is not None and len(system.controllers) > 1 and not system._one_box:
        return "it plays on several controllers"
    if lowered.classical:
        return "it calls classical functions"
    if lowered.waits:
        return "a wait's length is a float value"
    if lowered.fine_delays is not None:
        return "its lines have delays"
    if lowered.clocks is not None and any(c.ratio != 1 for c in lowered.clocks.controllers):
        return "its controller has a clock of its own"
    if lowered._role is not None:
        return "it takes runtime qudits"
    return None


def _shot_facts(controller: Controller) -> tuple[list[str], Any]:
    """The facts a split needs that *controller*'s ``shot`` leaves out."""
    shot = controller.shot
    missing = []
    if shot is None or shot.programs_per_shot is None:
        missing.append("how many programs one shot runs (Shot.programs_per_shot)")
    if shot is None or shot.program_gap is None:
        missing.append("the time between programs (Shot.program_gap)")
    return missing, shot


def split(
    lowered: ScheduledKernel,
    limits: Controller | None,
    system: ControlSystem | None,
    violations: Sequence[str],
) -> tuple[tuple[ScheduledKernel, ...] | None, list[Any]]:
    """*lowered*, whose check found *violations*, as programs that each
    fit, when the only violations are of the instructions a line holds and
    the controller states what a split needs: the programs and the cycle of
    the whole program each starts at. Else ``None`` and the violations, the
    last naming what a split lacks."""
    from ._line_programs import instruction_violations, least_programs, stating

    found = list(violations)
    controllers = stating(limits, system)
    if not controllers:
        return None, found
    lines = instruction_violations(lowered, controllers, system)
    if not lines or any(text not in lines for text in found):
        return None, found
    why = _not_split(lowered, system)
    if why is not None:
        return None, [*found, _NOT_SPLIT + why]
    controller = controllers[0][1]
    missing, shot = _shot_facts(controller)
    state = None if shot is None else shot.tones_across_programs
    if missing:
        if state is None:
            missing.append(_TONE_FACT + ", where a tone plays on both sides of a cut")
        return None, [
            *found,
            _NOT_SPLIT + "the controller does not state " + "; nor ".join(missing),
        ]
    assert shot is not None and shot.programs_per_shot is not None
    if shot.programs_per_shot < 2:
        return None, [
            *found,
            _NOT_SPLIT + "its controller runs one program a shot (Shot.programs_per_shot is 1)",
        ]
    if state == "restart" and lowered.quantum_system.frequency_frame != "absolute":
        return None, [
            *found,
            _NOT_SPLIT + "its controller restarts each program's oscillators at phase 0 "
            "(Shot.tones_across_programs is 'restart'), and the quantum system does not "
            "state its absolute frequencies, so the phase each program starts at is not known",
        ]
    least = least_programs(lowered, controllers, system)
    if least > shot.programs_per_shot:
        return None, [
            *found,
            _NOT_SPLIT + f"it needs at least {least} programs, and one shot runs "
            f"{shot.programs_per_shot} (Shot.programs_per_shot)",
        ]
    places, gave_up = legal_cuts(_events(lowered), state is not None)
    if shot.cut_at == "round":
        places = at_round_starts(lowered, places)
    if lowered.clocks is not None:
        # Each program starts on every controller's timestep.
        grid = lowered.clocks.lcm
        places = [place for place in places if place % grid == 0]
    if not places:
        reason = (
            "the controller does not state "
            + _TONE_FACT
            + ", and a tone plays on both sides of every place the program could be cut"
            if gave_up
            else "there is no cycle at which every line is idle and no branch is open"
            + (
                ", inside a loop where a round starts (Shot.cut_at is 'round')"
                if shot.cut_at == "round"
                else ""
            )
        )
        return None, [*found, _NOT_SPLIT + reason]
    pieces, why = _greedy(lowered, controllers, system, shot, places)
    if pieces is None:
        return None, [*found, _NOT_SPLIT + why]
    from .compiler import _check_controller

    return tuple(_check_controller(piece) for piece, _ in pieces), [start for _, start in pieces]


class _Cutter:
    """The programs of one schedule cut at given places, each a gap after
    the one before: the tone states at each cut, kept for the next."""

    def __init__(self, lowered: ScheduledKernel, gap_ns: float, restart: bool) -> None:
        self.lowered = lowered
        self.gap = gap_ns
        self.restart = restart
        self.module = lowered._concrete()
        self.tones: dict[int, dict[int, tuple[float, int]]] = {}

    def tones_at(self, cut: int) -> dict[int, tuple[float, int]]:
        found = self.tones.get(cut)
        if found is None:
            try:
                with self.lowered._lock:
                    found = self.tones[cut] = self.module.window_tones(cut)
            except ValueError as error:
                raise CompilationError(
                    f"the program cannot be cut at cycle {cut}: {error}", code="controller_limit"
                ) from None
        return found

    def piece(self, starts: Sequence[int], end: int) -> ScheduledKernel:
        """The program from the last of *starts* to *end*, each earlier
        start a gap before it: each tone moved on by its detuning in every
        gap since its last ``set_phase``; with oscillators that restart,
        on the oscillators of its own start."""
        start = starts[-1]
        phases: dict[int, float] = {}
        if start:
            last = self.tones_at(start)
            for cut in starts[1:]:
                for tone, (detuning, _) in self.tones_at(cut).items():
                    if last.get(tone, (0.0, -1))[1] < cut:
                        turned = 2 * math.pi * detuning * self.gap * 1e-9
                        phases[tone] = phases.get(tone, 0.0) + turned
        restart_ns = None
        if self.restart:
            clock = self.lowered.quantum_system.clock_ghz
            restart_ns = start / clock + (len(starts) - 1) * self.gap
        return window(self.lowered, start, end, phases, restart_ns)


def programs_at(
    lowered: ScheduledKernel, cuts: Sequence[int], gap_ns: float, restart: bool = False
) -> tuple[ScheduledKernel, ...]:
    """*lowered* cut at *cuts* (in order) into programs run one after
    another, *gap_ns* apart; with *restart*, on oscillators that restart at
    phase 0 where each program starts."""
    cutter = _Cutter(lowered, gap_ns, restart)
    starts = [0, *cuts]
    ends = [*cuts, _END]
    return tuple(cutter.piece(starts[: k + 1], ends[k]) for k in range(len(starts)))


def _greedy(
    lowered: ScheduledKernel,
    controllers: Sequence[tuple[int, Controller]],
    system: ControlSystem | None,
    shot: Any,
    places: list[int],
) -> tuple[list[tuple[ScheduledKernel, int]] | None, str]:
    """The programs of *lowered* cut at the latest of *places* each time at
    which the program from the cut before still fits, with where each
    starts; or ``None`` and why it cannot be cut so. A place the window pass
    refuses is one where the program does not fit. Where the program from a
    cut fits to no later place, the cuts before it move to earlier places,
    for at most ``_MOST_BACK`` more windows."""
    from ._line_programs import instruction_violations

    cutter = _Cutter(lowered, float(shot.program_gap), shot.tones_across_programs == "restart")
    piece = cutter.piece
    built = [0]

    def fits(starts: list[int], end: int) -> tuple[ScheduledKernel | None, str]:
        built[0] += 1
        try:
            made = piece(starts, end)
        except (CompilationError, ValueError) as error:
            return None, str(error)
        return (None, "") if instruction_violations(made, controllers, system) else (made, "")

    def latest(starts: list[int], refused: str) -> tuple[tuple[int, ScheduledKernel] | None, str]:
        """The latest place after the start at which the program from it
        fits (its index), and why the last place tried does not."""
        low, high = bisect.bisect_right(places, starts[-1]), len(places) - 1
        best = None
        while low <= high:
            middle = (low + high) // 2
            made, why = fits(starts, places[middle])
            refused = why or refused
            if made is None:
                high = middle - 1
            else:
                best = (middle, made)
                low = middle + 1
        return best, refused

    # Where the program from a cut fits up to no later place, the search goes
    # back: the cut before it moves to the next earlier place at which its
    # program fits, and so on, building at most _MOST_BACK more windows. A
    # place from which no split was found, with as many programs before it
    # or fewer, is not tried again (`dead`).
    dead: dict[int, int] = {}
    back_from: int | None = None
    first_why = ""

    def spent() -> bool:
        return back_from is not None and built[0] - back_from >= _MOST_BACK

    def earlier(starts: list[int], index: int) -> tuple[int, ScheduledKernel] | None:
        """The next place before *index* at which the program from the
        start fits, skipping places known to lead nowhere."""
        lowest = bisect.bisect_right(places, starts[-1])
        for at in range(index - 1, lowest - 1, -1):
            if spent():
                return None
            if dead.get(places[at], _END) <= len(starts):
                continue
            made, _ = fits(starts, places[at])
            if made is not None:
                return at, made
        return None

    def refusal() -> str:
        if back_from == built[0]:
            return first_why
        return first_why + (
            "; nor with an earlier place for a cut before it"
            + (
                f" (the search went back over {_MOST_BACK} more windows and stopped)"
                if spent()
                else ""
            )
        )

    chosen: list[tuple[int, ScheduledKernel]] = []
    while True:
        if spent():
            return None, refusal()
        starts = [0, *(places[index] for index, _ in chosen)]
        last, refused = fits(starts, _END)
        if last is not None:
            programs = [made for _, made in chosen]
            return [*zip(programs, starts[:-1], strict=True), (last, starts[-1])], ""
        found, refused = latest(starts, refused)
        why = ""
        if found is None:
            first_place = bisect.bisect_right(places, starts[-1])
            stop = places[first_place] if first_place < len(places) else None
            why = (
                (
                    "a program is cut only where a round starts (Shot.cut_at is 'round'); "
                    if shot.cut_at == "round"
                    else ""
                )
                + f"from cycle {starts[-1]} to "
                + ("its end" if stop is None else f"the next place it can be cut ({stop})")
                + " it holds more than a line holds"
                + (f" ({refused})" if refused else "")
            )
        elif len(chosen) + 1 >= shot.programs_per_shot:
            why = (
                f"it needs more than the {shot.programs_per_shot} programs one shot runs "
                "(Shot.programs_per_shot)"
            )
        else:
            while found is not None and dead.get(places[found[0]], _END) <= len(starts):
                found = earlier(starts, found[0])
            if found is not None:
                chosen.append(found)
                continue
        if back_from is None:
            back_from = built[0]
            first_why = why
        # No split from this start: move the cut before it earlier.
        while True:
            if not chosen or spent():
                return None, refusal()
            index, _ = chosen.pop()
            before = [0, *(places[at] for at, _ in chosen)]
            dead[places[index]] = min(dead.get(places[index], _END), len(before))
            found = earlier(before, index)
            if found is not None:
                chosen.append(found)
                break
