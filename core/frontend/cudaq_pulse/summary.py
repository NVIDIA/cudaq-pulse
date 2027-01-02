# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``summary(program)``: what one schedule takes of its lines, lanes,
detectors and links, as plain data, so that two schedules of a kernel
compare with ``==`` and a comprehension. ``summary(compiled, *args)``
also summarizes a schedule its control system refuses. Loaded on the first
summary: ``from cudaq_pulse.summary import summary``.

Times are whole clock cycles of the program (keys end in ``_cycles``), as in
``ScheduledEvent`` and ``ClassicalCall``; ``clock_ghz`` is in the summary
once, so ``cycles / clock_ghz`` is nanoseconds. Loops stay rolled: a loop is
one entry with its trips and its period, and figures over the whole program
multiply a round by its trips. A branch counts as its busier arm.

What another report of the program already holds is read from it: the
length from ``duration``, whether the timing can move from ``timing``, the
links' calls and slots as ``controller_usage`` counts them and their slack
from ``classical_report()``. The limits exceeded are the entries a
``ControllerLimitError`` has as ``exceeded``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any, overload

from ._errors import InvalidTypeError, UnsupportedError, _hide
from .compiler import ScheduledKernel
from .kernel._kernel import CompiledKernel

# pytest leaves this module's lines out of a PulseError's traceback.
__tracebackhide__ = _hide

if TYPE_CHECKING:
    from .controller import ControllerLimitError

__all__ = ["summary"]

_PLAYED = ("drive", "readout")
# What plays on a line and holds its tones and waveforms: a probe (pulse.probe)
# plays on its readout line as a readout does.
_SHAPED = ("drive", "readout", "probe")


@overload
def summary(program: ScheduledKernel, /) -> dict[str, Any]: ...
@overload
def summary[**P](
    program: CompiledKernel[P], /, *args: P.args, **kwargs: P.kwargs
) -> dict[str, Any]: ...
def summary(program: Any, /, *args: Any, **kwargs: Any) -> dict[str, Any]:
    """What the schedule of *program* takes of each resource, as plain data
    built when called: a ``dict`` with the program's length
    (``duration_cycles``; times are in clock cycles and ``clock_ghz`` is in
    it), its ``pulses``, whether its figures hold for every run
    (``exact``), the drives and the readouts at once by kind (``lanes``:
    the ``peak`` and the control system's ``most``), and by resource a tuple
    of small dicts: ``lines`` (by qudit and role, each with its ``line``
    number: pulses, busy and idle cycles, tones, waveform samples),
    ``detectors``, ``links`` (calls, slots held, least slack) and ``loops``
    (trips, the loop it is in (``parent``), where its first round starts
    (``start_cycles``), its period, and per line its period and busy cycles
    in a round and whether its last pulse ends the round
    (``line_ends_round``)). ``min_feedback_cycles`` is the fewest clock
    cycles from the end of a readout to the start of a drive or readout
    conditioned on that readout's outcome, over the whole program, or
    ``None`` when nothing is conditioned on a readout.
    ``exceeded`` has one dict per limit, place and line the schedule is past
    (``where``, ``limit``, ``line``, ``count``, ``value``, ``bound``,
    ``unit``, ``cycle``), as ``ControllerLimitError.exceeded``, each with
    how many violations it has (``count``), and ``violation_count`` the
    number of violations. A program split into programs the controller
    runs one after another (``ScheduledKernel.programs``) also has
    ``programs``, one dict per program: where it starts in this schedule
    (``start_cycles``) and how long it lasts (``duration_cycles``). Loops
    stay rolled. Two schedules of a kernel compare with ``==``.

    *program* is a scheduled kernel (``kernel.lower(...)``), or a compiled
    kernel with the arguments of a call: ``summary(compiled, *args)`` is
    ``summary(compiled.lower(*args))``, and where the control system refuses
    that schedule and ``lower`` raises ``ControllerLimitError``, it is the
    refused schedule's summary, with every limit it is past.

    Example::

        import cudaq_pulse as pulse
        from cudaq_pulse import systems
        from cudaq_pulse.summary import summary

        @pulse.kernel
        def excite(q):
            drive(get_drive_line(q), square(40 * pulse.ns, 0.3))

        device = systems.transmon_lattice(2)
        program = excite.lower(device.qudits[0])
        report = summary(program)
        print(report["duration_cycles"], report["pulses"])
    """
    if isinstance(program, ScheduledKernel):
        if args or kwargs:
            raise InvalidTypeError(
                "summary() of a scheduled kernel takes no arguments: its values are bound"
            )
        return _summary(program)
    if isinstance(program, CompiledKernel):
        return _compiled(program._dispatch.lower, args, kwargs)
    raise InvalidTypeError(
        "summary() takes a scheduled kernel, as kernel.lower(...) returns, or a compiled "
        f"kernel and the arguments of a call; got {type(program).__name__}"
    )


def _duration(lowered: ScheduledKernel) -> int:
    """The program's length in cycles, from its ``duration``."""
    try:
        length = lowered.duration
    except ValueError:
        raise UnsupportedError(
            "summary: the program is not scheduled without its arguments' values"
        ) from None
    return round(float(length) * lowered.quantum_system.clock_ghz)


def _rolled(lowered: ScheduledKernel) -> tuple[list[tuple[str, int]], list[list[int]], list[Any]]:
    """The lines as (role, qudit); by line [pulses, busy cycles] over the
    whole program, then the same of its readouts alone; and the loops in
    program order, each with what one round takes."""
    module = lowered._concrete() if lowered.rescheduled or lowered.carriers else lowered._module
    with lowered._lock:
        lines, tree = module.site_tree()
    loops: list[dict[str, Any]] = []

    def walk(nodes: Sequence[Any], around: tuple[int, ...]) -> dict[Any, list[int]]:
        # By line, and by (line, "readout"), [pulses, busy cycles] of one
        # pass over *nodes*.
        took: dict[Any, list[int]] = {}
        for node in nodes:
            kind = node[0]
            if kind == "for":
                index = len(loops)
                loop: dict[str, Any] = {
                    "trips": node[1],
                    "depth": len(around),
                    "parent": around[-1] if around else None,
                    "shifts": {},
                    "start": None,
                    "ends": {},
                }
                loops.append(loop)
                inner = walk(node[2], (*around, index))
                loop["round"] = inner
                for key, (count, busy) in inner.items():
                    mine = took.setdefault(key, [0, 0])
                    mine[0] += count * node[1]
                    mine[1] += busy * node[1]
            elif kind == "if":
                arms = [walk(node[1], around), walk(node[2], around)]
                for key in set(arms[0]) | set(arms[1]):
                    count, busy = max(
                        (arm.get(key, [0, 0]) for arm in arms), key=lambda found: found[1]
                    )
                    mine = took.setdefault(key, [0, 0])
                    mine[0] += count
                    mine[1] += busy
            elif kind == "wait" or kind in _SHAPED:
                _, _, line, _, start, duration, shifts, _ = node
                if start is None or duration is None or None in shifts or line < 0:
                    raise UnsupportedError(
                        "summary: the program is not scheduled without its arguments' values"
                    )
                if kind != "wait":
                    for key in (line, (line, "readout")) if kind == "readout" else (line,):
                        mine = took.setdefault(key, [0, 0])
                        mine[0] += 1
                        mine[1] += duration
                end = start + duration
                for depth, index in enumerate(around):
                    loop = loops[index]
                    loop["shifts"].setdefault(line, set()).add(shifts[depth])
                    # Its end in the first round of this loop, at the last
                    # trip of the loops inside it.
                    inside = sum(
                        (loops[k]["trips"] - 1) * max(shifts[d], 0)
                        for d, k in enumerate(around)
                        if d > depth
                    )
                    if loop["start"] is None or start < loop["start"]:
                        loop["start"] = start
                    loop["ends"][line] = max(loop["ends"].get(line, 0), end + inside)
        return took

    whole = walk(tree, ())
    none = (0, 0)
    spans = [
        [*whole.get(line, none), *whole.get((line, "readout"), none)] for line in range(len(lines))
    ]
    return [(str(role), int(qudit)) for role, qudit in lines], spans, loops


def _walked(lowered: ScheduledKernel) -> tuple[Any, Any, Any, Any, Any]:
    from .controller import _walk

    repeats: list[tuple[int, ...]] = []
    periods: list[tuple[int, int, int]] = []
    segments: list[Any] = []
    try:
        lines, events, _, _, _ = _walk(
            lowered, values=False, waveforms=False, summary=(repeats, periods), segments=segments
        )
    except UnsupportedError as refused:
        # The walk of a controller's program refuses a coupling line, in the
        # words of an export, which a summary is not.
        if not str(refused).startswith("this program holds a coupling line"):
            raise
        raise UnsupportedError(
            "summary(): this program holds a coupling line, whose pulses a summary does not "
            "count yet (it counts the drive and readout lines a controller plays); "
            "lowered.schedule and lowered.lines list them"
        ) from None
    return lines, events, repeats, periods, segments


def _peaks(
    lowered: ScheduledKernel, walked: tuple[Any, Any, Any, Any, Any]
) -> tuple[dict[str, int | None], bool]:
    """The most drives and the most readouts at once, counted as the lanes of
    the ``rcp`` schedules count them, and whether that is exact."""
    from . import _concurrency, _loops

    counted = _concurrency._COUNTED
    limits = {kind: 0 for kind in _PLAYED}
    machine = lowered.options.machine
    shifts: Mapping[tuple[str, int], int] = {}
    if machine._line_delays:
        from .compiler import _line_delays

        clocks = (lowered._generic or lowered).clocks
        shifts = _line_delays(machine, lowered.quantum_system, clocks)[0]
    lines, events, repeats, periods, _ = walked
    unknown: dict[str, int | None] = dict.fromkeys(_PLAYED)
    if lowered.classical and _concurrency._slides_apart(events, limits):
        return unknown, False
    timed = _concurrency._timed(events, lines, limits, shifts)
    if timed is None:
        return unknown, False
    out: dict[str, int | None] = {}
    exact = True
    try:
        if not repeats:
            for kind in _PLAYED:
                count = _concurrency._AtOnce(0, events, timed)
                count.sweep(
                    sorted(
                        (
                            (*timed[i], events[i], ())
                            for i in timed
                            if counted[events[i]["kind"]] == kind
                        ),
                        key=_concurrency._first,
                    )
                )
                out[kind] = count.most
        else:
            tree, chains = _loops._tree(events, repeats, periods)
            kinds = {i: counted[events[i]["kind"]] for i in timed}
            split = _loops._split(tree, kinds.get)
            for kind in _PLAYED:
                nodes = split.get(kind, [])
                count = _concurrency._AtOnce(0, events, timed)
                count.enclosing = _concurrency._enclosing(events, chains, nodes)
                count.group([(node, 0, ()) for node in nodes])
                out[kind] = count.most
                exact = exact and not count.first_sampled
    except UnsupportedError:
        return unknown, False
    return out, exact


def _controllers(lowered: ScheduledKernel, lines: Sequence[Mapping[str, Any]]) -> Any:
    """The control system's controllers and the one that plays each line."""
    machine = lowered.options.machine
    system = machine._system
    if system is not None and system.controllers:
        return list(system.controllers), system._owners(lines)[0]
    if machine.controller is not None:
        return [machine.controller], [0] * len(lines)
    return [], [None] * len(lines)


def _links(lowered: ScheduledKernel) -> tuple[dict[str, Any], ...]:
    """One entry per link, and per controller for a link with an instance on
    each: its calls and the most slots held at once against its slots, as
    ``controller_usage`` counts them, how long its requests take to send,
    and the least slack of an answer, from ``classical_report()``. The
    calls are read once per execution, as those reports read them."""
    if not lowered.classical or not lowered.scheduled:
        return ()
    from ._controller_cost import _Found, _link_usage

    calls = lowered.classical_report()
    sending: dict[tuple[Any, Any], int] = {}
    least: dict[tuple[Any, Any], int] = {}
    for call in calls:
        key = (call.link if call.link_name is None else call.link_name, call.controller)
        sending[key] = sending.get(key, 0) + call.submit_duration_cycles
        slack = call.slack_cycles
        if slack is not None and slack < least.get(key, slack + 1):
            least[key] = slack
    return tuple(
        {
            "link": row.link,
            "controller": row.controller,
            "calls": row.calls_per_shot,
            "busy_cycles": sending.get((row.link, row.controller), 0),
            "peak_slots": row.peak_slots_used,
            "slots": row.slots,
            "min_slack_cycles": least.get((row.link, row.controller)),
        }
        for row in _link_usage(lowered, calls, _Found())
    )


def _summary(lowered: ScheduledKernel, error: ControllerLimitError | None = None) -> dict[str, Any]:
    """The summary of *lowered*, by resource; *error* is the error its
    control system refused it with."""
    from .controller import _samples_per_own_cycle, shape_key

    machine = lowered.options.machine
    clock = lowered.quantum_system.clock_ghz
    duration = _duration(lowered)
    roles, spans, loops = _rolled(lowered)
    walked = _walked(lowered)
    lines, events, _, _, segments = walked
    controllers, owners = _controllers(lowered, lines)
    peaks, exact = _peaks(lowered, walked)
    # A module that still waits for its float values has the times of its
    # lowest wait lengths, and its tones and waveforms can depend on them.
    exact = exact and lowered.timing.exact and not lowered.parameters

    # What each line holds: its distinct tones and the samples of its
    # distinct waveforms, at its controller's sample rate (else one a cycle).
    tones: list[set[float]] = [set() for _ in lines]
    shapes: list[dict[Any, int]] = [{} for _ in lines]
    feedback: int | None = None
    for event in events:
        if event["kind"] not in _SHAPED or event["end_cycles"] is None:
            continue
        line = event["line"]
        if event.get("frequency_hz") is not None:
            tones[line].add(event["frequency_hz"])
        owner = owners[line]
        num, den = (1, 1) if owner is None else _samples_per_own_cycle(controllers[owner], clock)
        key = shape_key(event.get("waveform"))
        length = event["duration_cycles"]
        shapes[line][("event", event["index"]) if key is None else (key, length)] = -(
            -length * num // den
        )
        for condition in event.get("conditions", ()):
            for ref in condition["readouts"]:
                end = events[ref]["end_cycles"]
                if end is not None:
                    gap = event["start_cycles"] - end
                    feedback = gap if feedback is None else min(feedback, gap)

    # By qudit and role, so that two spellings of a kernel that get their
    # lines in another order list them alike; ``line`` is each one's number.
    order = sorted(range(len(roles)), key=lambda index: (roles[index][1], roles[index][0]))
    line_rows = tuple(
        {
            "line": index,
            "role": roles[index][0],
            "qudit": roles[index][1],
            "controller": owners[index],
            "pulses": spans[index][0],
            "busy_cycles": spans[index][1],
            "idle_cycles": duration - spans[index][1],
            "tones": len(tones[index]),
            "waveform_samples": sum(shapes[index].values()),
        }
        for index in order
    )

    detector_rows = []
    for index, controller in enumerate(controllers):
        held: dict[int, list[int]] = {}
        for line, (role, qudit) in enumerate(roles):
            if role == "readout" and owners[line] == index and qudit in controller.detectors:
                mine = held.setdefault(controller.detectors[qudit], [0, 0])
                # A probe holds no detector: its acquisition windows do.
                mine[0] += spans[line][2]
                mine[1] += spans[line][3]
        for detector, (count, busy) in sorted(held.items()):
            detector_rows.append(
                {
                    "detector": detector,
                    "controller": index,
                    "readouts": count,
                    "busy_cycles": busy,
                    "held_cycles": busy + count * controller.detector_recovery_cycles,
                }
            )

    # A loop the schedule wrote out but for one trip is no loop here.
    kept = [index for index, loop in enumerate(loops) if loop["trips"] > 1]
    place = {index: position for position, index in enumerate(kept)}
    loop_rows = []
    for loop in (loops[index] for index in kept):
        own = {shift for found in loop["shifts"].values() for shift in found}
        period = own.pop() if len(own) == 1 else None
        start = loop["start"]
        closes = None if period is None or start is None else start + period
        loop_rows.append(
            {
                "trips": loop["trips"],
                "parent": place.get(loop["parent"]),
                "start_cycles": start,
                "period_cycles": period,
                # One entry per line, in the order of ``lines``.
                "line_period_cycles": tuple(
                    max(loop["shifts"][line]) if line in loop["shifts"] else None for line in order
                ),
                "line_busy_cycles": tuple(loop["round"].get(line, (0, 0))[1] for line in order),
                "line_ends_round": tuple(
                    closes is not None and loop["ends"].get(line) == closes for line in order
                ),
            }
        )

    lanes = {
        kind: {"peak": peaks[kind], "most": getattr(machine, f"max_concurrent_{kind}s")}
        for kind in _PLAYED
    }
    # The limits the program is past: those it was refused for, else the
    # lanes, counted here.
    exceeded: tuple[dict[str, Any], ...] = ()
    if error is not None:
        exceeded, count = error.exceeded, len(error.violations)
    else:
        from .compiler import _over_concurrency

        violations = _over_concurrency(lowered)[0]
        count = len(violations)
        if violations:
            from ._limits import exceeded as entries

            exceeded = entries(violations)

    row: dict[str, Any] = {
        "duration_cycles": duration,
        "clock_ghz": clock,
        "exact": exact,
        "pulses": sum(row["pulses"] for row in line_rows),
        "min_feedback_cycles": feedback,
        "lanes": lanes,
        "lines": line_rows,
        "detectors": tuple(detector_rows),
        "links": _links(lowered),
        "loops": tuple(loop_rows),
        "exceeded": exceeded,
        "violation_count": count,
    }
    if len(lowered.programs) > 1:
        # The programs a split runs one after another: where each starts in
        # this one, and how long it lasts.
        row["programs"] = tuple(
            {"start_cycles": start, "duration_cycles": _duration(piece)}
            for piece, start in zip(lowered.programs, lowered.program_starts, strict=True)
        )
    return row


def _compiled(lower: Any, args: Any, kwargs: Any) -> dict[str, Any]:
    """The summary of ``lower(args, kwargs)``, or of the schedule its control
    system refuses, with the limits it exceeds."""
    from .controller import ControllerLimitError

    try:
        lowered = lower(args, kwargs)
    except ControllerLimitError as error:
        refused = _refused(error)
        if refused is None:
            raise
        try:
            return _summary(refused, error)
        except UnsupportedError:
            # No schedule to summarize: the error stands.
            raise error from None
    return _summary(lowered)


def _refused(error: BaseException) -> ScheduledKernel | None:
    """The schedule *error* refuses: the one the check that raised it was
    given (the error keeps no program, so it is read where it was raised)."""
    trace = error.__traceback__
    if trace is None:
        return None
    while trace.tb_next is not None:
        trace = trace.tb_next
    found = trace.tb_frame.f_locals
    for name in ("lowered", "view"):
        program = found.get(name)
        if isinstance(program, ScheduledKernel):
            return program
    return None
