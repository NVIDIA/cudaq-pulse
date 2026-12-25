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
    round by round, and what follows it, as the path that leaves it in its
    first round runs it: its starts, and the frequency and phase of each
    tone, are those of that path. Left in round ``k`` instead, each start
    after the loop is ``k * round_cycles`` later and the tone of each line
    ``line`` in ``phase_shifts`` is ``k * phase_shifts[line]`` radians
    further on (in ``frequency_shifts_hz``, ``k * frequency_shifts_hz[line]``
    Hz higher) at every event after the loop: what one round moves them by.
    Run to the end of its budget without being left, each start after it is
    ``ran_out_cycles`` later (the highest of ``TimingBreak.bounds_cycles``
    less the lowest) and its tones are as left in round ``k`` = its rounds.
    A line not named is not changed by a round. Every ``Leave`` of one loop
    carries the same values."""

    index: int
    start_cycles: int
    lines: tuple[int, ...]
    readouts: tuple[int, ...]
    iteration: tuple[int, ...]
    runs_out: bool = False
    round_cycles: int = 0
    phase_shifts: Mapping[int, float] = field(default_factory=dict)
    frequency_shifts_hz: Mapping[int, float] = field(default_factory=dict)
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
        events = _left_in_first_round(events, exits)
    return Detail(
        float(program["clock_ghz"]), tuple(program["lines"]), tuple(events), tuple(acquisitions)
    )


def _left_in_first_round(
    events: list[Pulse | Wait | ToneChange | Leave], exits: list[Any]
) -> list[Pulse | Wait | ToneChange | Leave]:
    """*events*, with what follows each loop left by the control system as
    the path that leaves it in its first round plays it (``Leave``), and each
    of its ``Leave`` events with what one round adds and what running it
    out adds (from its ``TimingBreak`` in *exits*, in order). The walk places what
    follows the loop there already, but its tones are those of every round
    run: each line's tone after the loop is set back to what it was where
    the first round is left."""
    # Each line's tone as the walk last gave it: [frequency, phase].
    tones: dict[int, list[float | None]] = {}
    # What each line's tone after the loops already passed is set back by.
    back: dict[int, list[float]] = {}
    out: list[Pulse | Wait | ToneChange | Leave] = []
    found = iter(exits)
    # The open loop: its depth, its Leave events and the tones at each.
    depth = -1
    left: list[int] = []
    at: list[dict[int, list[float | None]]] = []

    def close() -> None:
        # The loop's rounds are walked: its tones at the end of the last
        # one, set back to those where the first is left.
        first = at[0]
        for line, (frequency, phase) in tones.items():
            was = first.get(line, [None, 0.0])
            for k, (now, then) in enumerate(((frequency, was[0]), (phase, was[1]))):
                if now is not None and then is not None and now != then:
                    back.setdefault(line, [0.0, 0.0])[k] += then - now
        shifts: tuple[dict[int, float], dict[int, float]] = ({}, {})
        if len(at) > 1:
            for line, (frequency, phase) in at[1].items():
                was = first.get(line, [None, 0.0])
                for k, (now, then) in enumerate(((frequency, was[0]), (phase, was[1]))):
                    if now is not None and then is not None and now != then:
                        shifts[k][line] = now - then
        rounds = out[left[1]].start_cycles - out[left[0]].start_cycles if len(left) > 1 else 0
        point = next(found, None)
        bounds = None if point is None else point.bounds_cycles
        ran_out = 0 if bounds is None or bounds[1] is None else bounds[1] - bounds[0]
        for place in left:
            leave = out[place]
            assert isinstance(leave, Leave)
            out[place] = replace(
                leave,
                round_cycles=rounds,
                phase_shifts=shifts[1],
                frequency_shifts_hz=shifts[0],
                ran_out_cycles=ran_out,
            )

    for event in events:
        if depth >= 0 and len(event.iteration) < depth:
            close()
            depth = -1
        if isinstance(event, Leave):
            if not event.runs_out and event.iteration:
                if event.iteration[-1] == 0 and depth < 0:
                    depth, left, at = len(event.iteration), [], []
                if depth == len(event.iteration):
                    left.append(len(out))
                    at.append({line: list(tone) for line, tone in tones.items()})
            out.append(event)
            continue
        if isinstance(event, Wait) or event.line is None:
            out.append(event)
            continue
        # The walk's own tone, before it is set back.
        tone = tones.setdefault(event.line, [None, None])
        if event.frequency_hz is not None:
            tone[0] = event.frequency_hz
        if event.phase_rad is not None:
            tone[1] = event.phase_rad
        moved = back.get(event.line)
        if moved is not None:
            frequency, phase = event.frequency_hz, event.phase_rad
            event = replace(
                event,
                frequency_hz=None if frequency is None else frequency + moved[0],
                phase_rad=None if phase is None else phase + moved[1],
            )
        out.append(event)
    if depth >= 0:
        close()
    return out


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
