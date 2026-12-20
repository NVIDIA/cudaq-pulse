# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The IQ points and traces of a simulation's measurements
(``SimulationResult.iq`` and ``SimulationResult.iq_trace``).

Loaded when a result is first asked for one. A simulation with shots keeps
only references for them: its paths' ends (each with the window of the
program it ended in) and the measurements' columns. When ``iq`` is read,
each path's readouts give their signals (``readout_drives``), and each
shot's point is drawn by the readout model (``IQModel``) as a call's is:
at the level the window started at, inferred from the true level at its
end and the populations there, from a generator of its own, seeded from
the simulation's seed, so that reading the points changes nothing else of
the result. A shot that fed a classical call IQ points has those points.

The result keeps them in an ``_IQSource`` (``simulate.py``) that holds,
beside them, the result's measurements and records, so that it reads them
without the result. It pickles as plain data (``resolved``): the shots of
each path, its levels and populations, its readouts' signals and its
shots' points.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .._errors import InvalidValueError, UnsupportedError
from ._calls import IQModel, ReadoutSignal
from .simulate import Measurement, SimulationResult, _IQSource

__all__: list[str] = []

# Mixed into the simulation's seed: the points' own stream ("iq").
_STREAM = 0x6971
# Rows of traces drawn at once, which bounds the memory a draw takes.
_CHUNK = 4096
_NO_DRIVE = (np.nan, np.nan, np.nan, None)


def _rows_of(
    held: _IQSource, paths: list[tuple[tuple[int, ...], tuple[int, ...], int]]
) -> list[Any]:
    """The rows of ``records`` each path's shots took, paths given as
    (reported levels, true levels, shots) in order: rows of the same levels
    are given out in row order, which the shuffle of the rows makes a fair
    draw of which path each took."""
    records = held.records
    assert records is not None
    true = held.true_records if held.true_records is not None else records
    both = np.ascontiguousarray(np.concatenate([records, true], axis=1), dtype=np.int64)
    groups: dict[bytes, Any] = {}
    if len(both):
        unique, inverse = np.unique(both, axis=0, return_inverse=True)
        inverse = inverse.reshape(-1)
        order = np.argsort(inverse, kind="stable")
        ends = np.cumsum(np.bincount(inverse, minlength=len(unique))).tolist()
        for g, row in enumerate(unique):
            groups[np.ascontiguousarray(row).tobytes()] = order[(ends[g - 1] if g else 0) : ends[g]]
    taken: dict[bytes, int] = {}
    rows = []
    width = records.shape[1]
    for reported, levels, count in paths:
        key = np.array([*reported, *levels], dtype=np.int64).reshape(1, 2 * width).tobytes()
        start = taken.get(key, 0)
        found = groups.get(key, np.zeros(0, dtype=np.int64))[start : start + count]
        taken[key] = start + len(found)
        rows.append(np.array(found, dtype=np.int64))
    return rows


def resolved(held: _IQSource) -> Any:
    """What ``iq`` and ``iq_trace`` read of *held*, as plain data: the
    target, whether relaxation is drawn, the seed, and per path its rows,
    its true level, signal, fed points and the populations at the window's
    end per measurement column."""
    source = held.source
    if len(source) != 7:
        return source
    tree, target, decay, seed, leaves, column, module = source
    key_of = {c: key for key, c in column.items()}
    width = len(held.measurements)
    drives_cache: dict[tuple[int, Any], dict[Any, Any]] = {}

    # One signal object per distinct signal, however many paths read it.
    interned: dict[Any, Any] = {}

    def of(drive: Any) -> Any:
        frequency, amplitude, start, signal = ReadoutSignal.of(drive)
        if signal is not None:
            signal = interned.setdefault(signal._key, signal)
        return frequency, amplitude, start, signal

    def drives(current: Any, entries: list[list[int]], base: int) -> dict[Any, Any]:
        found = drives_cache.get((id(current), repr(entries)))
        if found is None:
            found = {
                (drive[0] + base, tuple(drive[1])): of(drive)
                for drive in current.readout_drives(entries)
            }
            drives_cache[(id(current), repr(entries))] = found
        return found

    paths = []
    per_leaf = []
    consumed: dict[int, int] = {}
    for leaf in leaves:
        if tree:
            path, count, truth = leaf.path, leaf.count, leaf.truth or {}
            windows = []
            for window in leaf.call_windows or ():
                current, entries, _ = window
                windows.append((current, entries, current.window_bases()[0]))
            if leaf.window is not None:
                windows.append(leaf.window)
        else:
            _, outcomes, count = leaf
            path = [(key, k) for key, k, _, _ in outcomes]
            truth = {key: (k, ends) for key, k, ends, _ in outcomes}
            windows = [(module, [entry for _, _, _, entry in outcomes], 0)]
        reported = [-1] * width
        levels = [-1] * width
        populations: dict[int, Any] = {}
        for key, k in path:
            c = column[key]
            reported[c] = k
            levels[c], populations[c] = truth.get(key, (k, None))
        paths.append((tuple(reported), tuple(levels), count))
        signals: dict[Any, Any] = {}
        for current, entries, base in windows:
            signals.update(drives(current, entries, base))
        fed: dict[int, Any] = {}
        changes: dict[int, Any] = {}
        for window in (leaf.call_windows or ()) if tree else ():
            points = window[2]
            if points is None or not count:
                continue
            start = consumed.get(id(points), 0)
            consumed[id(points)] = start + count
            for i, taken in enumerate(points[start : start + count]):
                for key, (x, y, *change) in taken.items():
                    c = column.get(key)
                    if c is not None:
                        if c not in fed:
                            fed[c] = np.full(count, np.nan, dtype=np.complex128)
                            changes[c] = np.full((count, 1), np.nan)
                        if len(change) > changes[c].shape[1]:
                            wider = np.full((count, len(change)), np.nan)
                            wider[:, : changes[c].shape[1]] = changes[c]
                            changes[c] = wider
                        fed[c][i] = complex(x, y)
                        changes[c][i, : len(change)] = change
        per_leaf.append(
            (
                levels,
                {c: signals.get(key_of[c], _NO_DRIVE) for c in range(width) if levels[c] >= 0},
                {c: (fed[c], changes[c]) for c in fed},
                {
                    c: None if populations.get(c) is None else [float(x) for x in populations[c]]
                    for c in range(width)
                    if levels[c] >= 0
                },
            )
        )
    rows = _rows_of(held, paths)
    return (target, decay, seed, [(r, *leaf) for r, leaf in zip(rows, per_leaf, strict=True)])


def pickled(held: _IQSource) -> Any:
    """What a pickle of *held* keeps of its source: plain data
    (``resolved``), or for a post-selected result its parent's
    ``_IQSource``, which pickles as plain data in turn, and its rows."""
    if len(held.source) == 7:
        return resolved(held)
    return held.source


def _held(result: SimulationResult) -> _IQSource:
    held: _IQSource | None = result.__dict__.get("_iq_source")
    if held is None:
        if result.records is None:
            raise InvalidValueError(
                "IQ points are drawn per shot; simulate with shots_count and iq=True"
            )
        raise UnsupportedError(
            "this result keeps no IQ points: pass iq=True to pulse.simulate to keep them "
            "(a result made from expectations, or post-selected where its records could "
            "not be kept, holds none either)"
        )
    return held


def _source(held: _IQSource) -> Any:
    if len(held.source) == 7:
        held.source = resolved(held)
    return held.source


def _model(held: _IQSource, source: Any) -> IQModel:
    """The readout model of *held*'s measured qudits, made once (and not
    pickled)."""
    model: IQModel | None = held.model
    if model is None:
        target, decay = source[:2]
        measured = sorted({m.qudit for m in held.measurements})
        model = held.model = IQModel(target, measured, decay=decay)
    return model


def _drawn(held: _IQSource) -> tuple[Any, Any]:
    """The points of *held* and, by point, the levels it held and when it
    changed (rows of ``_calls._record``, NaN-padded), drawn once."""
    found: tuple[Any, Any] | None = held.drawn
    if found is not None:
        return found
    source = _source(held)
    records = held.records
    assert records is not None
    if len(source) == 2:
        parent, chosen = source
        iq, changes = _drawn(parent)
        found = held.drawn = (iq[chosen], changes[chosen])
        return found
    target, decay, seed, leaves = source
    model = _model(held, source)
    rng = np.random.default_rng(None if seed is None else [int(seed), _STREAM])
    iq = np.full(records.shape, np.nan, dtype=np.complex128)
    # Per point, the levels it held and when it changed (``_record`` rows,
    # NaN-padded to the widest).
    parts = []
    for rows, levels, signals, fed, populations in leaves:
        if not len(rows):
            continue
        for c, (frequency, amplitude, start, signal) in signals.items():
            m = held.measurements[c]
            window = m.end_ns - m.start_ns
            response = model._response(m.qudit, frequency, amplitude, window, start, signal)
            ends = populations.get(c)
            starts = () if ends is None else model.window_starts(m.qudit, ends, window)[levels[c]]
            points, drawn = model.points(
                rng, response, m.qudit, (levels[c], starts), len(rows), window
            )
            if drawn is None:
                drawn = np.full((len(rows), 1), float(levels[c]))
            if c in fed:
                # The points a classical call took, with their level changes.
                given, given_changes = fed[c]
                width = max(drawn.shape[1], given_changes.shape[1])
                drawn = _padded(drawn, width)
                taken = ~np.isnan(given)
                points = np.where(taken, given, points)
                drawn = np.where(taken[:, None], _padded(given_changes, width), drawn)
            iq[rows, c] = points
            parts.append((rows, c, drawn))
    width = max((drawn.shape[1] for _, _, drawn in parts), default=1)
    changes = np.full((*records.shape, width), np.nan)
    for rows, c, drawn in parts:
        changes[rows, c, : drawn.shape[1]] = drawn
    found = held.drawn = (iq, changes)
    return found


def _padded(rows: Any, width: int) -> Any:
    """*rows* NaN-padded to *width* columns."""
    if rows.shape[1] == width:
        return rows
    out = np.full((len(rows), width), np.nan)
    out[:, : rows.shape[1]] = rows
    return out


def iq(self: SimulationResult) -> Any:
    """The IQ point of each shot's measurements: a ``complex128`` array
    shaped as ``records``, NaN where the shot did not measure. Each point is
    drawn when first read, as a classical call's is: at the level the
    shot's window started at, inferred from its true level at the window's
    end (``true_records``) and the populations there, from the readout's
    ``DispersiveReadout`` and its envelope (``IQModel``),
    from a stream of its own, so the records do not depend on reading it; a
    shot that gave a classical call its IQ points has those. It needs
    ``shots_count``, and each measured qudit's dispersive shift and
    linewidth."""
    return _drawn(_held(self))[0]


def iq_trace(self: SimulationResult, measurement: Any) -> Any:
    """The demodulated signal of one measurement's window, one sample per
    clock cycle with its noise, for each shot: a ``complex64`` array of
    (shots, samples), NaN where the shot did not measure (or past a shorter
    window). *measurement* is an index into ``measurements``, or one of
    its entries. A row integrates to the shot's point,
    ``iq[:, m] == (trace * conj(w)).sum(axis=1) * dt / sqrt(window_ns)``,
    with ``w`` the window's weights (1 for a ``readout``) and ``dt`` one
    cycle: it is drawn given the point."""
    measurements = self.measurements
    if isinstance(measurement, Measurement):
        if measurement not in measurements:
            raise InvalidValueError(f"{measurement!r} is not one of this result's measurements")
        m = measurements.index(measurement)
    elif isinstance(measurement, (int, np.integer)) and not isinstance(measurement, bool):
        m = int(measurement)
        if not -len(measurements) <= m < len(measurements):
            raise InvalidValueError(
                f"iq_trace({m}): this result has measurements 0 to {len(measurements) - 1}"
            )
        m %= len(measurements)
    else:
        raise InvalidValueError(
            "iq_trace() takes an index into result.measurements or one of its entries, "
            f"got {type(measurement).__name__}"
        )
    return _trace(_held(self), m)


def _trace(held: _IQSource, m: int) -> Any:
    """``iq_trace`` of measurement *m* (an index) of *held*."""
    iq_values, changes = _drawn(held)
    source = _source(held)
    if len(source) == 2:
        parent, chosen = source
        return _trace(parent, m)[chosen]
    _, _, seed, leaves = source
    model = _model(held, source)
    rng = np.random.default_rng(None if seed is None else [int(seed), _STREAM, 1, m])
    parts = []
    for rows, levels, signals, _, _ in leaves:
        if not len(rows) or m not in signals:
            continue
        frequency, amplitude, start, signal = signals[m]
        entry = held.measurements[m]
        response = model._response(
            entry.qudit, frequency, amplitude, entry.end_ns - entry.start_ns, start, signal
        )
        for at in range(0, len(rows), _CHUNK):
            chunk = rows[at : at + _CHUNK]
            drawn = model.traces(rng, response, levels[m], iq_values[chunk, m], changes[chunk, m])
            parts.append((chunk, drawn))
    samples = max((drawn.shape[1] for _, drawn in parts), default=0)
    out = np.full((len(iq_values), samples), np.nan, dtype=np.complex64)
    for chunk, drawn in parts:
        out[chunk, : drawn.shape[1]] = drawn
    return out
