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

import math
import sys
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any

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
    walk the export runs, which a condition's ``readouts`` name."""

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
    budget without being left, ``ran_out_cycles`` later (the highest of
    ``TimingBreak.bounds_cycles`` less the lowest). A line's own tone that
    the rounds leave alike is the same on every path. One that each round
    only turns by the same phase, ``phase_shifts[line]`` radians, is that
    many times ``k`` further on at every event after the loop, up to a
    ``set_phase`` of it (``k`` = the loop's rounds where it runs out). Any
    other is in ``tones_by_round[line]``: its ``(frequency_hz, phase_rad)``
    where the loop is left in each round ``k`` (entry ``k``, at that
    round's ``Leave``) and, last, where it runs out (at the first round's
    ``Leave`` and ``ran_out_cycles`` on), from which a backend runs the tone
    through what follows; the events after the loop listed here are that
    run from entry 0. Its phase is counted against the line's native
    frequency, as a ``Pulse``'s is (``None`` where it is known only when the
    program runs). That list has the loop's rounds and one more entry per
    such line, and every ``Leave`` of the loop holds the same mappings."""

    index: int
    start_cycles: int
    lines: tuple[int, ...]
    readouts: tuple[int, ...]
    iteration: tuple[int, ...]
    runs_out: bool = False
    round_cycles: int = 0
    phase_shifts: Mapping[int, float] = field(default_factory=dict)
    tones_by_round: Mapping[int, tuple[tuple[float | None, float | None], ...]] = field(
        default_factory=dict
    )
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
    # The leave points' records, which list the tones there.
    leave_points: dict[int, Mapping[str, Any]] = {}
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
            if "tones" in event:
                leave_points[event["index"]] = event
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
        native = {line["line"]: line.get("native_frequency_hz") for line in program["lines"]}
        events = _left_in_first_round(events, exits, leave_points, native)
    return Detail(
        float(program["clock_ghz"]), tuple(program["lines"]), tuple(events), tuple(acquisitions)
    )


def _left_in_first_round(
    events: list[Pulse | Wait | ToneChange | Leave],
    exits: list[Any],
    found: Mapping[int, Mapping[str, Any]],
    native: Mapping[int, float],
) -> list[Pulse | Wait | ToneChange | Leave]:
    """*events*, each ``Leave`` of a loop left by the control system with
    what one round adds, what running the loop out adds (from its
    ``TimingBreak`` in *exits*, in order) and each line's tone for every way
    out of it. *found* holds the walk's records of the leave points, by
    index: each line's own tone there (``tones``), and on the last round's,
    where the loop runs out (``ran_out_tones``). *native* is each line's
    native frequency, which a tone nothing has changed yet is at. The walk
    lists what follows the loop for the loop left in its first round
    already."""
    out = list(events)
    breaks = iter(exits)
    depth = -1
    left: list[int] = []

    def close() -> None:
        rounds = out[left[1]].start_cycles - out[left[0]].start_cycles if len(left) > 1 else 0
        point = next(breaks, None)
        bounds = None if point is None else point.bounds_cycles
        ran_out = 0 if bounds is None or bounds[1] is None else bounds[1] - bounds[0]
        ways = [found.get(out[place].index, {}).get("tones") for place in left]
        ways.append(found.get(out[left[-1]].index, {}).get("ran_out_tones"))
        shifts, listed = _ways_out(ways, native)
        for place in left:
            leave = out[place]
            assert isinstance(leave, Leave)
            out[place] = replace(
                leave,
                round_cycles=rounds,
                phase_shifts=shifts,
                tones_by_round=listed,
                ran_out_cycles=ran_out,
            )

    for at, event in enumerate(events):
        if depth >= 0 and len(event.iteration) < depth:
            close()
            depth = -1
        if isinstance(event, Leave) and not event.runs_out and event.iteration:
            if event.iteration[-1] == 0 and depth < 0:
                depth, left = len(event.iteration), []
            if depth == len(event.iteration):
                left.append(at)
    if depth >= 0:
        close()
    return out


def _ways_out(
    ways: list[Any], native: Mapping[int, float]
) -> tuple[dict[int, float], dict[int, tuple[tuple[float | None, float | None], ...]]]:
    """From each line's tone where a loop is left in each round and where
    it runs out (*ways*, lists of ``(line, frequency, phase)``, ``None``
    where the walk gave none): the lines whose tone only turns its phase by
    the same amount each round (``Leave.phase_shifts``), and the tone of
    every other line that differs between the ways out
    (``Leave.tones_by_round``)."""
    if any(way is None for way in ways):
        return {}, {}
    states = [{line: (frequency, phase) for line, frequency, phase in way} for way in ways]
    shifts: dict[int, float] = {}
    listed: dict[int, tuple[tuple[float | None, float | None], ...]] = {}
    for line in sorted({line for state in states for line in state}):
        untouched = (native.get(line), 0.0)
        tones = tuple(state.get(line, untouched) for state in states)
        if all(tone == tones[0] for tone in tones):
            continue
        frequencies = {frequency for frequency, _ in tones}
        phases = [phase for _, phase in tones]
        if len(frequencies) == 1 and None not in frequencies:
            known = [phase for phase in phases if phase is not None]
            if len(known) == len(phases):
                step = _turned(known[1] - known[0])
                if all(
                    abs(_turned(phase - known[0] - k * step)) < 1e-9
                    for k, phase in enumerate(known)
                ):
                    if abs(step) > 1e-12:
                        shifts[line] = step
                    continue
        listed[line] = tones
    return shifts, listed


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
