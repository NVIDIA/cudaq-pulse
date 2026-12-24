# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Simulation of programs that call classical functions, or that read out
through a readout model.

The program evolves in intervals between events, in time order: the end of a
readout and the start of a call. At a readout each outcome continues on its
own path, as in ``simulate``; with a readout model the outcome a branch and a
call see is the *reported* one, drawn from the assignment matrix, while the
state is projected on the true one. At a call the handler runs on the
outcomes and numbers of the path, and its answer is bound to the program as
constants, which is then scheduled again: a path's timeline, variable waits
included, is static once its answers are known. Handlers are deterministic
functions of the path, so a call does not branch, except a timeout, which
branches on whether the answer came in time, with the probability of the
function's latency model. Branches that share a state share the array and
carry a weight instead of copying it.

A call that takes IQ points needs shots: each shot on the path from that
call on is its own trajectory, with IQ points drawn for it from the
``IQModel`` at the level each readout's window started at, inferred from
the true level at its end (the state stays shared until the answers
differ).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from .._errors import ExecutionError, InvalidValueError, NotFoundError, _hide
from ..classical import ClassicalFunction, _NotReadyError
from ._calls import (
    CallRecord,
    IQModel,
    ReadoutSignal,
    _answer_values,
    _call_inputs,
    latency_in_time_probability,
    takes_iq,
)

# pytest leaves this module's lines out of a PulseError's traceback.
__tracebackhide__ = _hide

# Branches whose weight falls below this fraction of the initial state's are
# not followed (as in simulate.py).
_NEGLIGIBLE = 1e-14


@dataclass
class _Leaf:
    """One branch of the call tree: its state, path (the reported level of
    each measurement), shots and calls, and the true level of each
    measurement (``truth``, by the path's keys), with the measured qudit's
    level populations at the readout's window's end, from which IQ points
    infer the level it started the window at
    (``IQModel.window_starts``)."""

    state: Any
    path: list[tuple[tuple[int, tuple[int, ...]], int]]
    count: int
    weight: float
    calls: list[CallRecord]
    end: float = 0.0
    truth: Mapping[tuple[int, tuple[int, ...]], tuple[int, Sequence[float]]] | None = None
    # The window of the program the path ended in: its module, the path's
    # entries in it and the number of readouts before it (``result.iq``).
    window: Any = None
    # Per call of ``calls``, the window of the program it ended: its module,
    # the path's entries in it and, for a call that took IQ points, each of
    # its shots' points by measurement (else None). Kept beside the calls,
    # not on them, so that a ``CallRecord`` is the same with or without
    # ``iq=True``.
    call_windows: list[Any] | None = None


class ReadoutModel:
    """Per-qudit assignment: what each true level is reported as, with its
    probability.

    A qudit's ``DispersiveReadout`` gives its ``confusion`` (row ``k``:
    true level ``k``, column ``r``: reported ``r``), a ``FluorescenceReadout``
    the two-level confusion of its ``error_0to1`` and ``error_1to0``, or
    *matrices*, by quantum system qudit index, give one in its place
    (``simulate(..., readout={q: matrix})``, checked there); without a
    readout, or a matrix, it is ideal, and another readout is
    ``UnsupportedError``. A level past the matrix's last row is reported as
    itself. Relaxation during the readout window is in the true level
    already, which the simulation takes at the window's end, so the
    matrices add none.
    """

    def __init__(
        self,
        target: Any,
        qudits: Sequence[int],
        dims: Sequence[int],
        matrices: Mapping[int, Any] | None = None,
    ) -> None:
        from cudaq_pulse.quantum_systems.base import DispersiveReadout, _two_state_confusion

        self.columns: dict[int, list[list[tuple[int, float]]]] = {}
        for position, qudit in enumerate(qudits):
            q = target.qudits[qudit]
            r = q.readout
            d = dims[position]
            given = None if matrices is None else matrices.get(qudit)
            if given is None:
                if r is None:
                    confusion = None
                elif isinstance(r, DispersiveReadout):
                    confusion = r.confusion
                elif (errors := r._assignment_errors()) is not None:
                    to0, to1 = errors
                    confusion = _two_state_confusion(to1, to0)
                else:
                    from .._errors import UnsupportedError

                    raise UnsupportedError(
                        f"no readout model for {type(r).__name__} (qudit {qudit}): reported "
                        "outcomes come from a DispersiveReadout's confusion or a "
                        "FluorescenceReadout's errors"
                    )
            else:
                confusion = given
            rows = [list(row) for row in confusion] if confusion is not None else []
            self.columns[position] = [
                [(r_, float(p)) for r_, p in enumerate(rows[k]) if p > 0]
                if k < len(rows)
                else [(k, 1.0)]
                for k in range(d)
            ]

    def reports(self, position: int, true_level: int) -> list[tuple[int, float]]:
        return self.columns[position][true_level]


def _schedule_end(module: Any, clock_ghz: float) -> float:
    """The end of a module's schedule, in ns."""
    ends = [s + d for _, _, _, s, d in module.events() if s is not None and d is not None]
    return max(ends, default=0) / clock_ghz


def _not_ready(function: ClassicalFunction[..., Any], call: Any) -> list[float]:
    """What a call answered NOT_READY binds: a late answer."""
    _, _, callee, _, answered, timeout = call
    if not answered:
        return []
    if timeout >= 0 or function.timeout_ns is not None:
        return [0.0] * (1 + sum(spec.answer_count for spec in function.results))
    raise ExecutionError(
        f"decoder call {callee!r} has nothing to decode (NOT_READY, status 4) and no"
        " timeout to fall back on; enqueue syndromes before it, or take it with"
        " .result(timeout=...) and branch on the flag"
    )


def simulate_tree(
    module: Any,
    engine: Any,
    dims: tuple[int, ...],
    state: Any,
    t_start: float,
    t_end: float | None,
    shots_count: int | None,
    rng: np.random.Generator,
    functions: Sequence[ClassicalFunction[..., Any]],
    handlers: Mapping[str, Callable[..., Any]],
    schedule_args: tuple[Any, ...],
    readout: ReadoutModel | None,
    latency_branching: bool,
    clock_ghz: float,
    modes: Mapping[int, int],
    iq_model: IQModel | None = None,
    sampled: bool = False,
    keep_iq: bool = False,
) -> tuple[list[_Leaf], dict[tuple[int, tuple[int, ...]], Any]]:
    """Walk every path; returns the leaves and the measurements seen.

    *modes* gives the state's mode of each quantum system qudit. With *sampled*,
    only the paths some shot takes are walked. With *keep_iq* (``simulate(...,
    iq=True)``) each call and leaf keeps the window of the program it ended
    in and a call its shots' IQ points, which ``result.iq`` reads; without it
    they keep none."""
    by_name = {f.name: f for f in functions}
    # The functions whose answers are checked also where nothing takes them.
    checked = {
        f.name for f in functions if any(not s.is_scalar or s.answer == "i64" for s in f.results)
    }
    seen: dict[tuple[int, tuple[int, ...]], Any] = {}
    leaves: list[_Leaf] = []
    # With keep_iq, each call's window by id(record), the record held with it.
    call_windows: dict[int, tuple[CallRecord, Any]] = {}

    def record_of(window: Any, *fields: Any) -> CallRecord:
        record = CallRecord(*fields)
        if keep_iq:
            call_windows[id(record)] = (record, window)
        return record

    placeholder_cache: dict[int, Any] = {}
    end_cache: dict[int, tuple[Any, float]] = {}
    norm = engine.weight(state)

    def schedule_end(current: Any) -> float:
        cached = end_cache.get(id(current))
        if cached is None or cached[0] is not current:
            cached = (current, _schedule_end(current, clock_ghz))
            end_cache[id(current)] = cached
        return cached[1]

    def interval_module(current: Any) -> Any:
        key = id(current)
        cached = placeholder_cache.get(key)
        if cached is None or cached[0] is not current:
            cached = (current, current.placeholders() if functions else current)
            placeholder_cache[key] = cached
        return cached[1]

    queued: list[tuple[Callable[..., None], tuple[Any, ...]]] = []

    def later(step: Callable[..., None], *arguments: Any) -> None:
        """Walk on with *step* once the walks queued before it end."""
        queued.append((step, arguments))

    def invoke(callee: str, inputs: tuple[Any, ...], calls: list[CallRecord]) -> Any:
        handler = handlers.get(callee)
        if handler is None:
            raise NotFoundError(
                f"classical function {callee!r} is external and has no handler; pass "
                f"simulate(..., handlers={{{callee!r}: my_{callee}}}), or declare {callee!r} "
                "with a Python body"
            )
        if getattr(handler, "takes_history", False):
            return handler(*inputs, history=calls)
        return handler(*inputs)

    def answer_call(
        current: Any,
        entries: list[list[int]],
        path: list[tuple[tuple[int, tuple[int, ...]], int]],
        truth: dict[tuple[int, tuple[int, ...]], tuple[int, Sequence[float]]],
        state: Any,
        t: float,
        count: int,
        weight: float,
        calls: list[CallRecord],
        call: Any,
        inputs: tuple[Any, ...],
        answer: Any,
        points: Any = None,
    ) -> None:
        index, start, callee, arguments, answered, timeout = call
        function = by_name[callee]
        name = function.base_name
        window = (current, entries, points) if keep_iq else None
        if not answered:
            if callee in checked:
                _answer_values(function, answer)
            calls_here = [
                *calls,
                record_of(window, name, callee, start, inputs, answer, True),
            ]
            later(
                run,
                current.bind_call(index, [], *schedule_args, entries),
                path,
                truth,
                state,
                t,
                count,
                weight,
                calls_here,
            )
            return
        values = _answer_values(function, answer)
        limit = timeout if timeout >= 0 else function.timeout_ns
        if limit is None:
            later(
                run,
                current.bind_call(index, values, *schedule_args, entries),
                path,
                truth,
                state,
                t,
                count,
                weight,
                [*calls, record_of(window, name, callee, start, inputs, answer, True)],
            )
            return
        p_ok = latency_in_time_probability(function, limit)
        if shots_count is None and not latency_branching:
            p_ok = 1.0 if function.nominal_latency_ns <= limit else 0.0
        outcomes_ok = [(True, p_ok), (False, 1.0 - p_ok)]
        counts = (
            rng.multinomial(count, [p_ok, 1.0 - p_ok]) if count else np.zeros(2, dtype=np.int64)
        )
        for (in_time, p), n in zip(outcomes_ok, counts, strict=False):
            if p <= 0 or (sampled and n == 0):
                continue
            bound = [1.0, *values] if in_time else [0.0] * (1 + len(values))
            later(
                run,
                current.bind_call(index, bound, *schedule_args, entries),
                path,
                truth,
                state,
                t,
                int(n),
                weight * p,
                [
                    *calls,
                    record_of(
                        window,
                        name,
                        callee,
                        start,
                        inputs,
                        answer if in_time else None,
                        in_time,
                    ),
                ],
            )
        return

    def in_window(
        current: Any, path: list[tuple[tuple[int, tuple[int, ...]], int]], readouts: int
    ) -> tuple[list[list[int]], Any]:
        """A window of the program (see bind_call) numbers its readouts and
        calls from *readouts* on, and is given only the outcomes of its own
        measurements, those the path took last: its entries, and its next
        measurement numbered as in the program."""
        entries = []
        for (index, iteration), k in reversed(path):
            if index < readouts:
                break
            entries.append([index - readouts, *iteration, k])
        entries.reverse()
        found = current.next_measurement(entries)
        if found is not None:
            found = (found[0] + readouts, *found[1:])
        return entries, found

    def interval(
        current: Any, path: list[tuple[tuple[int, tuple[int, ...]], int]]
    ) -> tuple[Any, ...]:
        """Where a path goes next: its entries, the end of its schedule, its
        next measurement and call, whether the call comes first, the end
        of the interval to it, and the index of its window's first readout."""
        readouts = current.window_bases()[0] if functions else 0
        if readouts:
            entries, found = in_window(current, path, readouts)
        else:
            entries = [[index, *iteration, k] for (index, iteration), k in path]
            found = current.next_measurement(entries)
        end_here = t_end if t_end is not None else schedule_end(current)
        call = current.next_call(entries) if functions else None
        measure_at = math.inf if found is None else found[4]
        call_at = math.inf if call is None else call[1]
        take_call = call is not None and call_at < measure_at - 1e-9 and call_at <= end_here
        boundary = min(end_here, call_at if take_call else measure_at)
        return entries, end_here, found, call, take_call, boundary, readouts

    def run(
        current: Any,
        path: list[tuple[tuple[int, tuple[int, ...]], int]],
        truth: dict[tuple[int, tuple[int, ...]], tuple[int, Sequence[float]]],
        state: Any,
        t: float,
        count: int,
        weight: float,
        calls: list[CallRecord],
        ahead: tuple[Any, ...] | None = None,
    ) -> None:
        """Walk *path* on from *t*; with *ahead* (its ``interval``), *state*
        is already evolved to the interval's end."""
        if ahead is None:
            entries, end_here, found, call, take_call, boundary, readouts = interval(current, path)
            if boundary > t:
                engine.module = interval_module(current)
                state = engine.evolve(state, entries, t, boundary)
                t = boundary
        else:
            entries, end_here, found, call, take_call, boundary, readouts = ahead
            t = max(t, boundary)
        if take_call:
            assert call is not None
            index, start, callee, arguments, answered, timeout = call
            function = by_name[callee]
            if readouts:
                # The call reads measurements of its window: the path's last
                # ones, as many as the window's entries.
                arguments = [
                    (kind, r + readouts if kind == 0 else r, it, v) for kind, r, it, v in arguments
                ]
                outcomes = dict(path[len(path) - len(entries) :])
            else:
                outcomes = dict(path)
            if function.uniform is not None:
                n = function.uniform
                draws = (
                    rng.multinomial(count, [1.0 / n] * n) if count else np.zeros(n, dtype=np.int64)
                )
                # Every value is followed (every value a shot draws, with sampled
                # paths), so the ensemble state stays exact.
                for value, drawn in enumerate(draws):
                    if sampled and drawn == 0:
                        continue
                    later(
                        answer_call,
                        current,
                        entries,
                        path,
                        truth,
                        state,
                        t,
                        int(drawn),
                        weight / n,
                        calls,
                        call,
                        (),
                        value,
                    )
                return
            if not takes_iq(function):
                inputs = _call_inputs(function, arguments, outcomes)
                try:
                    answer = invoke(callee, inputs, calls)
                except _NotReadyError:
                    # A decoder with nothing to decode: its NOT_READY is late.
                    record = record_of(
                        (current, entries, None),
                        function.base_name,
                        callee,
                        start,
                        inputs,
                        None,
                        False,
                    )
                    later(
                        run,
                        current.bind_call(
                            index, _not_ready(function, call), *schedule_args, entries
                        ),
                        path,
                        truth,
                        state,
                        t,
                        count,
                        weight,
                        [*calls, record],
                    )
                    return
                later(
                    answer_call,
                    current,
                    entries,
                    path,
                    truth,
                    state,
                    t,
                    count,
                    weight,
                    calls,
                    call,
                    inputs,
                    answer,
                )
                return
            if shots_count is None or iq_model is None:
                raise InvalidValueError(
                    f"{callee}: IQ points are drawn per shot; simulate with shots_count"
                )
            # Each readout's signal, made the first time a point of it is drawn.
            drives: dict[tuple[int, tuple[int, ...]], Any] = {
                (drive[0] + readouts, tuple(drive[1])): drive
                for drive in current.readout_drives(entries)
            }

            # The points the shot being drawn took, by measurement, each with
            # the levels it held and when it changed (``IQModel.drawn_path``).
            taken: dict[tuple[int, tuple[int, ...]], tuple[float, ...]] = {}
            # The probabilities of the level a measurement's window started
            # at, by measurement: one path's, so one per measurement.
            started: dict[tuple[int, tuple[int, ...]], Sequence[float]] = {}

            def point(key: tuple[int, tuple[int, ...]]) -> tuple[float, float]:
                _, _, qudit, begin, finish = seen[key]
                drive = drives.get(key)
                if drive is None:
                    drive = drives[key] = (math.nan, math.nan, math.nan, None)
                elif len(drive) > 4:  # as readout_drives gives it
                    drive = drives[key] = ReadoutSignal.of(drive)
                frequency, amplitude, line_start, signal = drive
                level, ends = truth[key]
                starts = started.get(key)
                if starts is None:
                    starts = started[key] = iq_model.window_starts(qudit, ends, finish - begin)[
                        level
                    ]
                drawn = iq_model.sample(
                    rng,
                    qudit,
                    (level, starts),
                    frequency,
                    amplitude,
                    finish - begin,
                    line_start,
                    signal,
                )
                taken[key] = (*drawn, *iq_model.drawn_path)
                return drawn

            # Each shot draws its own points; a path that got no shots still
            # draws one, for the ensemble state. What follows depends only on
            # the answer, so shots with equal answers continue as one path
            # (its record holds the first such shot's inputs, and each of
            # its shots' points, which result.iq reads).
            n = max(count, 1)
            groups: dict[tuple[float, ...], list[Any]] = {}
            for _ in range(n):
                taken = {}
                inputs = _call_inputs(function, arguments, outcomes, point)
                answer = invoke(callee, inputs, calls)
                same = tuple(_answer_values(function, answer)) if answered else ()
                group = groups.setdefault(same, [inputs, answer, 0, []])
                group[2] += 1
                if keep_iq:
                    group[3].append(taken)
            for inputs, answer, k, points in groups.values():
                later(
                    answer_call,
                    current,
                    entries,
                    path,
                    truth,
                    state,
                    t,
                    k if count else 0,
                    weight * k / n,
                    calls,
                    call,
                    inputs,
                    answer,
                    points if count and keep_iq else None,
                )
            return
        if found is None or found[4] > end_here:
            leaves.append(
                _Leaf(
                    state,
                    path,
                    count,
                    weight,
                    calls,
                    max(t, end_here),
                    truth,
                    (current, entries, readouts) if keep_iq else None,
                    [call_windows[id(r)][1] for r in calls] if keep_iq else None,
                )
            )
            return
        index, iteration, qudit, start, end = found
        key = (index, tuple(iteration))
        # Reported with the number and iteration the kernel gave the readout.
        ((number, kernel_iteration),) = current.readout_keys([[index, *iteration]])
        seen[key] = (number, tuple(kernel_iteration), qudit, start, end)
        m = modes[qudit]
        projected = [engine.project(state, dims, m, k) for k in range(dims[m])]
        norms = [engine.weight(s) for s in projected]
        weights = np.array(norms) * weight
        branches: list[tuple[int, int, Any, float]] = []
        floor = _NEGLIGIBLE * (weights.sum() if sampled else norm)
        for k, (branch, w) in enumerate(zip(projected, weights, strict=False)):
            if w <= floor:
                continue
            if readout is None:
                branches.append((k, k, branch, 1.0))
            else:
                for r, p in readout.reports(m, k):
                    branches.append((r, k, branch, p))
        # Exact propagation leaves an empty level at a trace of +-1e-17.
        probabilities = np.maximum([norms[k] * p * weight for _, k, _, p in branches], 0.0)
        total = probabilities.sum()
        counts = (
            rng.multinomial(count, probabilities / total)
            if count and total > 0
            else np.zeros(len(branches), dtype=np.int64)
        )
        followed = []
        for (r, k, branch, p), n in zip(branches, counts, strict=False):
            if sampled:
                if n == 0:
                    continue
                # A path of many measurements is improbable as a whole;
                # each followed outcome is kept at unit weight instead.
                branch = branch / norms[k]
            followed.append(
                # The state was taken at the window's end, relaxation in it
                # included: IQ points infer the level the window started at
                # from the populations there.
                ([*path, (key, r)], {**truth, key: (k, norms)}, branch, int(n), weight * p)
            )
        t = max(end, t)
        if not engine.batches:
            for child_path, child_truth, branch, n, child_weight in followed:
                later(run, current, child_path, child_truth, branch, t, n, child_weight, calls)
            return
        # Siblings evolve their next intervals together (no call comes
        # between them and this measurement), then each walks on in turn.
        steps = [interval(current, child[0]) for child in followed]
        windows: dict[float, list[int]] = {}
        for i, (_, _, _, _, _, boundary, _) in enumerate(steps):
            if boundary > t:
                windows.setdefault(boundary, []).append(i)
        states = [child[2] for child in followed]
        if windows:
            engine.module = interval_module(current)
        for boundary, members in windows.items():
            evolved = engine.evolve_together(
                [states[i] for i in members], [steps[i][0] for i in members], t, boundary
            )
            for i, state in zip(members, evolved, strict=True):
                states[i] = state
        for (child_path, child_truth, _, n, child_weight), state, step in zip(
            followed, states, steps, strict=True
        ):
            later(run, current, child_path, child_truth, state, t, n, child_weight, calls, step)

    # The walks still to take are on a stack, the next one last: a path is
    # as deep as it has measurements and calls, past any recursion limit.
    pending: list[tuple[Callable[..., None], tuple[Any, ...]]] = [
        (run, (module, [], {}, state, t_start, shots_count or 0, 1.0, []))
    ]
    while pending:
        walk, arguments = pending.pop()
        walk(*arguments)
        pending.extend(reversed(queued))
        queued.clear()
    return leaves, seen
