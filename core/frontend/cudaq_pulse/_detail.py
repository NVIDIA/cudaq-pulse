# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``ScheduledKernel.detail()``: a scheduled program as typed records, for a
controller backend.

The records come from the walk the controller export runs, so their tones
(frequency and phase as each pulse starts) are the export's. Unlike the
export, they carry what a program measures with ``pulse.probe`` and
``pulse.acquire``: each probe is a pulse record of kind ``"probe"``, and each
acquisition anchored to it an ``Acquisition`` with its window, weights and
discriminator. Records are per occurrence: a loop's iterations are listed
one by one, as in format ``/1`` of the export.
"""

from __future__ import annotations

import itertools
import math
import sys
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, NoReturn

from ._errors import _hide

# pytest leaves this module's lines out of a PulseError's traceback.
__tracebackhide__ = _hide

if TYPE_CHECKING:
    from .compiler import ScheduledKernel

__all__ = ["Acquisition", "Detail", "Leave", "Pulse", "ToneChange", "Wait"]


@dataclass(frozen=True)
class Pulse:
    """A drive, readout or probe as it plays: on ``line`` (of ``qudit``) from
    ``start_cycles`` for ``duration_cycles``, its envelope ``waveform`` (a
    waveform tree, as ``controller.sample_waveform`` takes) at its tone's
    ``frequency_hz`` and ``phase_rad`` as it starts (``None`` where the
    program knows them only when it runs). ``iteration`` is its iteration of
    each loop around it, and ``conditions`` the branches it is played in, as
    the export lists them; in a program that holds a probe, each condition
    also has ``measurements``, the kernel's numbers of the measurements it
    reads (an ``Acquisition``'s ``index``), as its ``readouts`` name only
    the probe of a window it tests. ``index`` is its place among the events of the
    walk the export runs, which a condition's ``readouts`` name.

    After loops the control system leaves at run time (see ``Leave``), the
    pulse is listed as it plays where each of them is left in its first
    round. Where its tone (the tone it plays at, a line's own or another)
    differs on another way out of them, ``tone_leaves`` names those loops,
    each by the ``index`` of its first ``Leave``, in program order; a way
    out is then the round ``k`` each of them is left in, ``k`` being the
    loop's number of rounds where it runs them all. Where only the phase
    differs, by the same step for each round of each loop, ``tone_steps_rad``
    holds the steps: on the way out ``(k1, k2, ...)`` the pulse plays at
    ``frequency_hz`` and ``phase_rad + k1 * step1 + k2 * step2 + ...``.
    Otherwise ``tone_paths`` maps every way out to the pulse's
    ``(frequency_hz, phase_rad)`` on it (``None`` where the program knows it
    only when it runs). Each value is the pulse's own: on a way out its
    start is later by each loop's ``Leave.round_cycles`` times ``k`` (or
    ``Leave.ran_out_cycles``), and its phase is the one it has there."""

    index: int
    kind: str
    line: int
    qudit: int
    start_cycles: int
    duration_cycles: int
    waveform: Mapping[str, Any] | None
    frequency_hz: float | None
    phase_rad: float | None
    iteration: tuple[int, ...]
    conditions: tuple[Mapping[str, Any], ...]
    tone_leaves: tuple[int, ...] = ()
    tone_steps_rad: tuple[float, ...] = ()
    tone_paths: Mapping[tuple[int, ...], tuple[float | None, float | None]] = field(
        default_factory=dict
    )


@dataclass(frozen=True)
class Wait:
    """A wait on ``line`` from ``start_cycles`` for ``duration_cycles``."""

    index: int
    line: int
    start_cycles: int
    duration_cycles: int
    iteration: tuple[int, ...]
    conditions: tuple[Mapping[str, Any], ...]


@dataclass(frozen=True)
class Leave:
    """The place in a round of a loop where the loop is left at run time
    (a ``break`` on a readout), at ``start_cycles`` in the round
    ``iteration``: when the condition holds there, the rest of that round
    and the rounds after it do not run, and what follows the loop starts
    the round's offset later than placed (placed for the loop left in its
    first round). ``lines`` are the lines the loop holds, which meet there
    as at a sync; ``readouts`` the ``index`` of each readout record its
    condition is computed from. ``runs_out`` is ``True`` for a loop compiled
    with ``loop_exit="run_out"``, which runs its whole budget instead: once
    it is left, the rest of the round and the rounds after it do nothing and
    take the time they would have taken, the events of the rest of the round
    are listed after the ``Leave`` as the round runs them, and what follows
    the loop keeps its place.

    A loop left by the control system (``runs_out`` ``False``) is listed
    round by round, and what follows it as the path that leaves it in its
    first round runs it: its starts, and the frequency and phase of each
    tone, are those of that path. Left in round ``k`` instead, each start
    after the loop is ``k * round_cycles`` later; run to the end of its
    budget without being left, ``ran_out_cycles`` later (at most the
    highest of ``TimingBreak.bounds_cycles`` less the lowest, which is the
    longest run: leaving in the last round, the controller's
    ``loop_exit_cycles`` after the leave, may end later than running out).
    It is never negative: what follows starts no earlier than the first
    round's leave point and the exit cycles, however the loop ends.
    Where a pulse after the
    loop plays at another frequency or phase on another way out, the pulse
    says so (``Pulse.tone_leaves``). Every ``Leave`` of the loop holds the
    same ``round_cycles`` and ``ran_out_cycles``.

    Such a loop holds every line of the controllers that play its lines,
    those it does not use too, fetched before it or after: they meet at each leave point (``lines``
    lists them), and what follows the loop on any of them starts no
    earlier than the leave, with or without a ``sync`` in the kernel. No
    start after the loop depends on a way out not yet known. Another
    controller is not told the outcome: its lines keep their times, and
    ``detail(controller=c)`` lists only the leave points of loops that
    hold that controller's lines. Where a line it holds and does not use is
    used before it, the loop starts once every line it holds is free, as
    after a sync of them all, so that a line busy past the first round's
    leave point holds it back; what comes before it there ends by its
    start, under ``schedule="alap"`` too."""

    index: int
    start_cycles: int
    lines: tuple[int, ...]
    readouts: tuple[int, ...]
    iteration: tuple[int, ...]
    runs_out: bool = False
    round_cycles: int = 0
    ran_out_cycles: int = 0


@dataclass(frozen=True)
class ToneChange:
    """A change of a tone that no pulse takes at once: ``change`` (one of
    ``shift_phase``, ``set_phase``, ``shift_frequency``, ``set_frequency``)
    by ``value`` at ``start_cycles``, on ``line`` (``None`` for a tone that
    plays on no line), leaving the tone at ``frequency_hz`` and
    ``phase_rad``."""

    index: int
    line: int | None
    start_cycles: int
    change: str
    value: Any
    frequency_hz: float | None
    phase_rad: float | None
    iteration: tuple[int, ...]
    conditions: tuple[Mapping[str, Any], ...]


@dataclass(frozen=True)
class Acquisition:
    """A window of the signal the readout line of ``probe`` receives: from
    ``window_start_cycles`` (``offset_cycles`` after the probe starts, and
    the return delay of its qudit, ``ReadoutLine.return_delay_ns``, after
    that) for
    ``window_cycles`` (each ``None`` where the program knows it only when it
    runs), integrated against ``weights`` (a waveform tree) at
    the probe's tone, and discriminated by ``levels``: one row ``(a, b, c)``
    per level, the level being the row with the largest ``a I + b Q + c``
    for the integral ``I + i Q``. ``index`` is the kernel's number of the
    measurement, as ``SimulationResult.measurements`` names it: its place
    among the kernel's readouts and acquisitions, in program order. With the
    probe's ``iteration`` it names one outcome. ``detector`` is the
    controller's detector that records it (``Controller.detectors`` of the
    probe's qudit; of the qudit a call binds in a program whose qudits are
    bound per call), ``None`` when the controller states none for it. The
    windows of one probe are one acquisition: they hold their detector from
    the first one's start to the last one's end, and
    ``Controller.detector_recovery_cycles`` follows the last. A probe's
    acquisitions are listed by ``index``."""

    probe: Pulse
    index: int
    offset_cycles: int | None
    window_start_cycles: int | None
    window_cycles: int | None
    weights: Mapping[str, Any]
    levels: tuple[tuple[float, float, float], ...]
    detector: int | None


@dataclass(frozen=True)
class Detail:
    """A scheduled program as records: its ``lines`` (as the export lists
    them, each with the ``native_frequency_hz`` its tone starts every shot
    at, also in a program whose qudits are bound per call), its clock, every
    pulse and wait in program order (``events``), and every acquisition
    (``acquisitions``)."""

    clock_ghz: float
    lines: tuple[Mapping[str, Any], ...]
    events: tuple[Pulse | Wait | ToneChange | Leave, ...]
    acquisitions: tuple[Acquisition, ...]


def detail(lowered: ScheduledKernel, controller: int | None = None) -> Detail:
    """``ScheduledKernel.detail``."""
    from .controller import _export, _native_frequencies

    program = _export(lowered, None, controller, 1)
    # A Detail reads one lowering, so each line has the frequency of its tone
    # even in a program whose qudits are bound per call: the export names it
    # as a symbol instead, and is not changed.
    _native_frequencies(program, lowered.quantum_system)
    events: list[Pulse | Wait | ToneChange | Leave] = []
    leaves = False
    # The records of the leave points and of the pulses after them, by
    # index: the tones there, and how each follows the loops before it.
    left: dict[int, Mapping[str, Any]] = {}
    acquisitions: list[Acquisition] = []
    detectors: Mapping[int, int] | None = None
    # Where a readout line states its qudits' return delays, a window opens
    # its qudit's later, in the export's cycles (_acquire_offsets).
    late = None
    # Only a process that made a controller has loaded _system, which holds
    # the classes of lines that state them; a plain program does not load it.
    system = sys.modules.get("cudaq_pulse._system")
    if system is not None and system._RETURNING:
        from ._acquire_offsets import return_cycles

        late = return_cycles(lowered, float(program["clock_ghz"]))
    for event in program["events"]:
        kind = event["kind"]
        conditions = tuple(event.get("conditions") or ())
        iteration = tuple(event.get("iteration") or ())
        if kind == "wait":
            events.append(
                Wait(
                    event["index"],
                    event["line"],
                    event["start_cycles"],
                    event["duration_cycles"],
                    iteration,
                    conditions,
                )
            )
            continue
        if kind == "frame_update":
            events.append(
                ToneChange(
                    event["index"],
                    event.get("line"),
                    event["start_cycles"],
                    event.get("op"),
                    event.get("value"),
                    event.get("frequency_hz"),
                    event.get("phase_rad"),
                    iteration,
                    conditions,
                )
            )
            continue
        if kind == "leave":
            leaves = True
            left[event["index"]] = event
            events.append(
                Leave(
                    event["index"],
                    event["start_cycles"],
                    tuple(event["lines"]),
                    tuple(event["readouts"]),
                    iteration,
                    event.get("runs_out", False),
                )
            )
            continue
        if kind not in ("drive", "readout", "probe"):
            continue
        pulse = Pulse(
            event["index"],
            kind,
            event["line"],
            event["qudit"],
            event["start_cycles"],
            event["duration_cycles"],
            event.get("waveform"),
            event.get("frequency_hz"),
            event.get("phase_rad"),
            iteration,
            conditions,
        )
        if "follows" in event:
            left[event["index"]] = event
        events.append(pulse)
        opened = 0 if late is None else late.get(pulse.qudit, 0)
        for found in event.get("acquisitions", ()):
            if detectors is None:
                detectors = _detectors(lowered, program)
            offset = found["offset_cycles"]
            acquisitions.append(
                Acquisition(
                    pulse,
                    found["index"],
                    offset,
                    None if offset is None else pulse.start_cycles + offset + opened,
                    found["window_cycles"],
                    found["weights"],
                    tuple(tuple(row) for row in found["levels"]),
                    detectors.get(pulse.qudit),
                )
            )
    if leaves:
        exits = [point for point in lowered.timing.breaks if point.cause == "loop_exit"]
        events = _left_in_first_round(events, exits, left, float(program["clock_ghz"]))
        if controller is not None:
            # A loop of another controller's lines does not move this one's:
            # its leave points are that controller's.
            own = {line["line"] for line in program["lines"]}
            events = [
                event
                for event in events
                if not isinstance(event, Leave) or own.intersection(event.lines)
            ]
    return Detail(
        float(program["clock_ghz"]), tuple(program["lines"]), tuple(events), tuple(acquisitions)
    )


def _left_in_first_round(
    events: list[Pulse | Wait | ToneChange | Leave],
    exits: list[Any],
    found: Mapping[int, Mapping[str, Any]],
    clock_ghz: float,
) -> list[Pulse | Wait | ToneChange | Leave]:
    """*events*, each ``Leave`` of a loop left by the control system with
    what one round adds and what running the loop out adds (from its
    ``TimingBreak`` in *exits*, in order), and each pulse after such loops
    with its tone on every way out of them. *found* holds the walk's records
    of the leave points and of those pulses, by index (``_Ways``)."""
    out = list(events)
    breaks = iter(exits)
    groups: dict[int, list[int]] = {}
    for at, event in enumerate(events):
        if isinstance(event, Leave) and not event.runs_out:
            number = found.get(event.index, {}).get("left")
            if number is not None:
                groups.setdefault(number, []).append(at)
    ways = _Ways(found, clock_ghz)
    for number in sorted(groups):
        places = groups[number]
        first = out[places[0]]
        assert isinstance(first, Leave)
        rounds = out[places[1]].start_cycles - first.start_cycles if len(places) > 1 else 0
        point = next(breaks, None)
        bounds = None if point is None else point.bounds_cycles
        # Where the loop runs out: the walk's record of its last round (the
        # break's bounds are the longest run, which may be leaving it in its
        # last round, the controller's exit cycles after the leave).
        ran_out = found.get(out[places[-1]].index, {}).get("ran_out_cycles")
        if ran_out is None:
            ran_out = 0 if bounds is None or bounds[1] is None else bounds[1] - bounds[0]
        for place in places:
            leave = out[place]
            assert isinstance(leave, Leave)
            out[place] = replace(leave, round_cycles=rounds, ran_out_cycles=ran_out)
        ways.loop(number, first.index, [out[place].index for place in places], first.lines)
    for at, event in enumerate(out):
        if isinstance(event, Pulse) and event.index in found:
            out[at] = ways.pulse(event, found[event.index]["follows"])
    return out


# A way out of the loops a tone depends on: the round each is left in.
_Way = tuple[int, ...]
# A tone's (frequency, phase) on each way out, keyed in the order of `loops`.
_Tone = tuple[float | None, float | None]

# The most ways out a pulse's ``tone_paths`` lists.
_MOST_WAYS = 4096
# The most ways out detail() writes down while it composes a tone through
# several loops, before it prunes them to those the tone depends on.
_MOST_BUILT = 1 << 20
_FOLLOWS_FREQUENCY, _FOLLOWS_PHASE, _FOLLOWS_MIXED = 1, 2, 4


@dataclass(frozen=True)
class _Stepped:
    """A tone at one frequency throughout, whose phase steps by ``steps[j]``
    for each round loop j is left later: on way ``w``, ``(frequency, phase +
    sum(w[j] * steps[j]))``. It stands for a table too long to write down."""

    frequency: float
    phase: float
    steps: tuple[float, ...]

    def at(self, way: _Way) -> _Tone:
        return self.frequency, _turned(
            self.phase + sum(k * step for k, step in zip(way, self.steps, strict=True))
        )


_Values = dict[_Way, _Tone] | _Stepped


class _Ways:
    """The tones of pulses after loops left at run time, on every way out.

    The walk lists the program as it runs where each loop is left in its
    first round. On every leave point it lists every tone there (on the
    last round's, also where the loop runs out), and on every pulse after
    such a loop the tone it plays at; each with how it follows the state the
    latest loop left before it left the tone in: whether its frequency and
    its phase still follow it, and for how many cycles the frequency it was
    left at has run into the phase since (a ``set_phase`` restarts that
    count, a ``set_frequency`` stops it). On a way out of that loop that
    left the tone at ``(f, phase)`` instead of ``(f0, phase0)``, the tone
    is then at a frequency ``f - f0`` higher where it follows, and its phase
    ``phase - phase0`` further on where it follows, plus ``f - f0`` times
    those cycles. Composed from loop to loop, this gives a tone on every way
    out of every loop before it.

    Only the loops a tone depends on count: a loop that leaves it alike on
    every way out adds no ways, and a tone whose phase steps by the same
    amount each round is kept as those steps (``_Stepped``), however many
    rounds the loops have. A pulse whose tone differs on more than
    ``_MOST_WAYS`` ways out, not in that form, is refused; the loops a
    later change of the tone makes it independent of are dropped first."""

    def __init__(self, found: Mapping[int, Mapping[str, Any]], clock_ghz: float) -> None:
        self.found = found
        self.cycle_s = 1e-9 / clock_ghz
        # Per loop number: the index of its first Leave, and its leave
        # records' tones for each way out (the last: run out), by tone.
        self.first: dict[int, int] = {}
        self.states: dict[int, list[dict[int, tuple[Any, ...]]]] = {}
        # Per loop number: the lines it holds (those its way out moves).
        self.lines: dict[int, tuple[int, ...]] = {}
        # Per (loop number, tone, line): its loops and its value on each way out.
        self.known: dict[tuple[int, int, int], tuple[tuple[int, ...], _Values] | None] = {}
        # Per (loop number, tone, state): a pulse's tone on each way out, so
        # that pulses alike after the loops pass through a table once.
        self.passed: dict[tuple[Any, ...], tuple[tuple[int, ...], _Values]] = {}

    def loop(self, number: int, first: int, leaves: list[int], lines: tuple[int, ...]) -> None:
        self.lines[number] = lines
        records = [self.found[index] for index in leaves]
        listed: list[Any] = [record.get("tones") for record in records]
        listed.append(records[-1].get("ran_out_tones"))
        if any(tones is None for tones in listed):
            return
        self.first[number] = first
        self.states[number] = [{tone[0]: tuple(tone[1:]) for tone in tones} for tones in listed]

    def before(self, number: int) -> int | None:
        """The latest loop up to *number* whose tones the walk listed: the
        one a tone after loop *number* follows."""
        listed = [n for n in self.states if n <= number]
        return max(listed) if listed else None

    def tone(self, number: int, tone: int, line: int) -> tuple[tuple[int, ...], _Values] | None:
        """The loops up to *number* whose way out changes *tone*, played on
        *line*, where loop *number* is left, and its (frequency, phase)
        there on each way out of them; None where the walk lists it on only
        some. A loop that does not hold *line* (another controller's) moves
        nothing on it: it leaves the tone alike on every way out."""
        key = (number, tone, line)
        if key in self.known:
            return self.known[key]
        nothing: tuple[tuple[int, ...], _Values] = ((), {(): (None, None)})
        states = self.states[number]
        if line not in self.lines.get(number, (line,)) and tone in states[0]:
            states = [states[0]] * len(states)
        present = [tone in state for state in states]
        result: tuple[tuple[int, ...], _Values] | None
        if not any(present):
            result = nothing
        elif not all(present):
            result = None
        else:
            earlier = self.before(number - 1)
            before = nothing if earlier is None else self.tone(earlier, tone, line)
            if before is None:
                result = None
            else:
                result = self._compose(before, number, [state[tone] for state in states])
        self.known[key] = result
        return result

    def pulse(self, event: Pulse, follows: tuple[int, int, int, int]) -> Pulse:
        tone, how, cycles, number = follows
        latest = self.before(number)
        if latest is None:
            return event
        found = self.tone(latest, tone, event.line)
        if found is None:
            return replace(event, frequency_hz=None, phase_rad=None)
        state = (event.frequency_hz, event.phase_rad, how, cycles)
        key = (latest, tone, event.line, *state)
        passed = self.passed.get(key)
        if passed is None:
            passed = self.passed[key] = self._through(found, state)
        loops, values = passed
        if not loops:
            return event
        leaves = tuple(self.first[n] for n in loops)
        if isinstance(values, _Stepped):
            return replace(event, tone_leaves=leaves, tone_steps_rad=values.steps)
        steps = _steps(loops, values, self._rounds(loops))
        if steps is not None:
            return replace(event, tone_leaves=leaves, tone_steps_rad=steps)
        if len(values) > _MOST_WAYS:
            self._too_many()
        return replace(event, tone_leaves=leaves, tone_paths=dict(values))

    def _rounds(self, loops: tuple[int, ...]) -> list[int]:
        return [len(self.states[n]) - 1 for n in loops]

    def _through(
        self, found: tuple[tuple[int, ...], _Values], state: tuple[Any, ...]
    ) -> tuple[tuple[int, ...], _Values]:
        """*state* (frequency, phase, follows, cycles), listed where the
        loops before it are left in their first rounds, on each way out of
        the loops of *found*: a tone after them on each of theirs."""
        loops, values = found
        frequency, phase, how, cycles = state
        if not how & (_FOLLOWS_FREQUENCY | _FOLLOWS_PHASE | _FOLLOWS_MIXED) and (
            phase is None or cycles == 0
        ):
            # Set anew since the loops: the same on every way out.
            return (), {(): (frequency, phase)}
        if isinstance(values, _Stepped):
            if not how & _FOLLOWS_MIXED:
                # The frequency is the same on every way out, so only the
                # phase it follows moves.
                if phase is None or not how & _FOLLOWS_PHASE:
                    return (), {(): (frequency, phase)}
                return loops, _Stepped(frequency, phase, values.steps)
            values = self._written(loops, values)
        base = values[tuple(0 for _ in loops)]
        table = {way: self._moved(state, value, base) for way, value in values.items()}
        return self._settled(loops, table)

    def _compose(
        self, before: tuple[tuple[int, ...], _Values], number: int, column: list[tuple[Any, ...]]
    ) -> tuple[tuple[int, ...], _Values]:
        """The tone on every way out of the loops of *before* and of loop
        *number*, which leaves it at ``column[k]`` where left in round k
        (the last: run out), as it is where the loops before it are left in
        their first rounds."""
        loops, values = before
        # Loop `number` leaves the tone alike on every way out.
        if all(state == column[0] for state in column):
            return self._through(before, column[0])
        # No state takes anything from the loops before.
        if not loops or all(self._apart(state, values) for state in column):
            alone: dict[_Way, _Tone] = {
                (k,): (state[0], state[1]) for k, state in enumerate(column)
            }
            return self._settled((number,), alone)
        if isinstance(values, _Stepped):
            stepped = self._stepped(loops, values, number, column)
            if stepped is not None:
                return stepped
            values = self._written(loops, values)
        if len(values) * len(column) > _MOST_BUILT:
            self._too_many()
        base = values[tuple(0 for _ in loops)]
        table: dict[_Way, _Tone] = {}
        for way, value in values.items():
            for k, state in enumerate(column):
                table[(*way, k)] = self._moved(state, value, base)
        return self._settled((*loops, number), table)

    def _apart(self, state: tuple[Any, ...], values: _Values) -> bool:
        """Whether *state* is the same on every way out of the loops of
        *values*: it follows neither their frequency nor their phase, and
        their frequency is the same throughout or has run into no phase."""
        frequency, phase, how, cycles = state
        if how & (_FOLLOWS_MIXED | _FOLLOWS_PHASE):
            return False
        if isinstance(values, _Stepped):
            return True
        known = [value[0] for value in values.values()]
        if any(f is None for f in known):
            return False
        alike = all(f == known[0] for f in known)
        return alike or (not how & _FOLLOWS_FREQUENCY and (phase is None or cycles == 0))

    def _stepped(
        self, loops: tuple[int, ...], values: _Stepped, number: int, column: list[tuple[Any, ...]]
    ) -> tuple[tuple[int, ...], _Values] | None:
        """``_compose`` where *values* steps and loop *number* leaves the
        tone at one frequency, its phase stepping by the same amount each
        round and following theirs alike; else None."""
        frequency, phase, how, _ = column[0]
        if frequency is None or phase is None or how & _FOLLOWS_MIXED or len(column) < 2:
            return None
        step = _turned(column[1][1] - phase) if column[1][1] is not None else None
        if step is None:
            return None
        for k, (f, p, h, _) in enumerate(column):
            if f != frequency or p is None or (h & _FOLLOWS_PHASE) != (how & _FOLLOWS_PHASE):
                return None
            if h & _FOLLOWS_MIXED or abs(_turned(p - phase - k * step)) > 1e-9:
                return None
        if how & _FOLLOWS_PHASE:
            return (*loops, number), _Stepped(frequency, phase, (*values.steps, step))
        return (number,), _Stepped(frequency, phase, (step,))

    def _written(self, loops: tuple[int, ...], values: _Stepped) -> dict[_Way, _Tone]:
        """*values* as a table of every way out, refused past the most
        detail() writes down."""
        rounds = self._rounds(loops)
        if math.prod(n + 1 for n in rounds) > _MOST_BUILT:
            self._too_many()
        return {way: values.at(way) for way in itertools.product(*(range(n + 1) for n in rounds))}

    def _settled(
        self, loops: tuple[int, ...], table: dict[_Way, _Tone]
    ) -> tuple[tuple[int, ...], _Values]:
        """*table* without the loops no value depends on; one longer than
        ``_MOST_WAYS`` kept as its steps where it has them. A longer one
        without is kept as it is: a pulse after it may not depend on it
        (``pulse`` refuses it only where one does)."""
        loops, table = _fewest(loops, table)
        if len(table) <= _MOST_WAYS:
            return loops, table
        steps = _steps(loops, table, self._rounds(loops))
        frequency, phase = table[tuple(0 for _ in loops)]
        if steps is None or frequency is None or phase is None:
            return loops, table
        return loops, _Stepped(frequency, phase, steps)

    def _moved(self, state: tuple[Any, ...], was: _Tone, base: _Tone) -> _Tone:
        """*state* (frequency, phase, follows, cycles), as listed for the
        way out where the loop before it left its tone at *base*, where
        that loop left it at *was* instead."""
        frequency, phase, how, cycles = state
        if was == base:
            return frequency, phase
        if how & _FOLLOWS_MIXED or was[0] is None or base[0] is None:
            return None, None
        df = was[0] - base[0]
        if how & _FOLLOWS_FREQUENCY and frequency is not None:
            frequency += df
        if phase is not None:
            if how & _FOLLOWS_PHASE:
                if was[1] is None or base[1] is None:
                    return frequency, None
                phase += was[1] - base[1]
            phase = _turned(phase + 2 * math.pi * df * cycles * self.cycle_s)
        return frequency, phase

    @staticmethod
    def _too_many() -> NoReturn:
        from ._errors import PulseError

        raise PulseError(
            f"detail() lists a pulse's tone on every way out of the loops left at run time "
            f"before it, and here its tone differs on more than {_MOST_WAYS} of them in a way "
            "that does not step by the same phase each round: leave fewer loops in a row, "
            "with fewer rounds, before a tone they change"
        )


def _fewest(
    loops: tuple[int, ...], table: dict[_Way, _Tone]
) -> tuple[tuple[int, ...], dict[_Way, _Tone]]:
    """*loops* and *table* without the loops no value depends on."""
    keep = []
    for place in range(len(loops)):
        rest: dict[_Way, _Tone] = {}
        alike = True
        for way, value in table.items():
            other = way[:place] + way[place + 1 :]
            if other in rest and not _same(rest[other], value):
                alike = False
                break
            rest.setdefault(other, value)
        if not alike:
            keep.append(place)
    if len(keep) == len(loops):
        return loops, table
    trimmed: dict[_Way, _Tone] = {}
    for way, value in table.items():
        trimmed.setdefault(tuple(way[place] for place in keep), value)
    return tuple(loops[place] for place in keep), trimmed


def _same(a: _Tone, b: _Tone) -> bool:
    if a[0] != b[0] and (a[0] is None or b[0] is None or abs(a[0] - b[0]) > 1e-6):
        return False
    if a[1] is None or b[1] is None:
        return a[1] is b[1]
    return abs(_turned(a[1] - b[1])) < 1e-9


def _steps(
    loops: tuple[int, ...], table: dict[_Way, _Tone], rounds: list[int]
) -> tuple[float, ...] | None:
    """Each loop's step of the phase per round, where *table* is the same
    frequency throughout and a phase that steps by them alone; else
    None."""
    zero = tuple(0 for _ in loops)
    frequency, phase = table[zero]
    if phase is None:
        return None
    steps = []
    for place, last in enumerate(rounds):
        if last < 1:
            return None
        one = tuple(1 if p == place else 0 for p in range(len(loops)))
        value = table.get(one)
        if value is None or value[1] is None:
            return None
        steps.append(_turned(value[1] - phase))
    for way, (f, p) in table.items():
        if f != frequency or p is None:
            return None
        if abs(_turned(p - phase - sum(k * s for k, s in zip(way, steps, strict=True)))) > 1e-9:
            return None
    return tuple(steps)


def _turned(radians: float) -> float:
    """*radians* in (-pi, pi]."""
    return -math.remainder(-radians, 2 * math.pi)


def _detectors(lowered: ScheduledKernel, program: Mapping[str, Any]) -> Mapping[int, int]:
    """The detectors of the controller whose program *program* is, by qudit
    (``Controller.detectors``). In a program whose qudits are bound per
    call, a record names the qudit this call binds, so its detector is that
    qudit's."""
    machine = lowered.options.machine
    if machine.controller is not None:
        return machine.controller.detectors
    system = machine._system
    if system is None:
        return {}
    index: int = program.get("controller", 0)
    found: Mapping[int, int] = system.controllers[index].detectors
    return found
