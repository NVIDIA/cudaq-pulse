# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The simulation of a program that takes expectations
(``expectation(qudits, operator)`` in its kernel), and what its result reads.

Loaded when such a program is first simulated: the walk of a program without
expectations refuses it (``simulate._ExpectationsHeldError``) before anything is
evolved, and ``simulate._simulate_lowered`` hands it here with the same
arguments.

The density matrix: each path of measured outcomes is evolved from one stop
to the next, a stop being a measurement (where the path splits, as
``simulate._measurement_tree`` splits it) or an expectation (where
``tr(O rho) / tr(rho)`` is taken, ``O`` the operator's matrix at the simulated
levels of its qudits). An expectation and a measurement at the same time are
taken in program order. A branch's value of an expectation is that of the path
it ends; the mean over branches is weighted by their probability, and its
error is 0.

Trajectories (a model that simulates the register by trajectories,
``runtime._trajectories``): each trajectory's value is
``<psi|O|psi> / <psi|psi>`` at the statement's time; the mean is over the
trajectories, and its error is a bound at the confidence of every other
value a result of trajectories states, for any distribution of the values
(a betting interval; ``_trajectories._estimate``), over the range of the
operator's eigenvalues (of its Hermitian and anti-Hermitian parts apart,
where it is not Hermitian).

What the result reads (``runtime._returned`` gives the names): ``returned``
with each expectation its mean, ``errors`` and ``counts`` of the same shape,
and each branch's ``values``, one per execution of a statement, ordered by
the statement's number.

Built so far: statements at the top level of the kernel and in loops (each
round's is a statement of its own), of one qudit or a tuple of qudits, on the
CPU; measurements before and after them (density matrix); pulses on coupling
lines, mapped with the quantum system as ``runtime._coupled`` maps them.
Everything else is refused by name.
"""

from __future__ import annotations

import functools
import math
from collections.abc import Mapping
from typing import Any, NamedTuple

import numpy as np

from .._errors import ExecutionError, InvalidValueError, UnsupportedError, _hide
from ..compiler import _LISTED_EVENTS
from ..kernel._expectation import Expected, Taken
from ..kernel._kernel import _Sequence
from ..kernel._returned import NUMBER_KINDS
from ._attributes import _level_attributes, _target_attributes
from .simulate import (
    _NEGLIGIBLE,
    Branch,
    Measurement,
    SimulationResult,
    _arm_default_step,
    _columns,
    _CpuBackend,
    _initial_state,
    _kernel_numbered,
    _thermal_state,
    _UnbatchedError,
    _with_values,
)

# pytest leaves this module's lines out of a PulseError's traceback.
__tracebackhide__ = _hide

__all__: list[str] = []


def _not_yet(what: str) -> UnsupportedError:
    return UnsupportedError(f"a program that takes an expectation is not simulated {what} yet")


def operators_of(spec: Any, found: dict[int, Any]) -> dict[int, Any]:
    """The operator of each expectation the description *spec* of what a
    kernel returns holds, by the statement's number: of a ``Taken``, every
    statement the kernel made, returned or not."""
    if spec.__class__ is Taken:
        found.update(spec.operators)
        return found
    if spec.__class__ is Expected:
        found[spec.number] = spec.operator
    elif isinstance(spec, (tuple, list)):
        for item in spec:
            operators_of(item, found)
    elif isinstance(spec, dict):
        for item in spec.values():
            operators_of(item, found)
    else:
        items = getattr(spec, "items", None)
        if items.__class__ is tuple:
            operators_of(items, found)
    return found


def _lowering(levels: int) -> Any:
    return np.diag(np.sqrt(np.arange(1, levels, dtype=float)), 1).astype(np.complex128)


def matrix(operator: Any, levels: tuple[int, ...], number: int) -> Any:
    """The matrix *operator* gives on qudits of *levels* (in the order the
    statement names them), checked: square of the product of their levels,
    finite. Each lowering operator is on the qudits' joint space, the first
    named the most significant digit (``a = A (x) 1``, ``b = 1 (x) B``)."""
    single = [_lowering(d) for d in levels]
    lowerings = []
    for i in range(len(levels)):
        full: Any = np.ones((1, 1), dtype=np.complex128)
        for j, d in enumerate(levels):
            full = np.kron(full, single[i] if j == i else np.eye(d))
        lowerings.append(full)
    size = math.prod(levels)
    try:
        value = np.asarray(operator(*lowerings), dtype=np.complex128)
    except Exception as error:
        raise InvalidValueError(
            f"expectation {number}: the operator failed on the lowering "
            f"operator{'s' if len(levels) > 1 else ''} of "
            f"{' x '.join(map(str, levels))} levels: {error}"
        ) from error
    if value.shape != (size, size):
        which = (
            f"its qudit is simulated with {levels[0]} levels"
            if len(levels) == 1
            else f"its qudits are simulated with {' x '.join(map(str, levels))} levels"
        )
        raise InvalidValueError(
            f"expectation {number}: the operator gives a matrix of shape {value.shape}; "
            f"{which}, so it must give {size} x {size}"
        )
    if not np.all(np.isfinite(value)):
        raise InvalidValueError(
            f"expectation {number}: the operator gives a matrix with an entry that is not finite"
        )
    return value


def _reduced(rho: Any, dims: tuple[int, ...], modes: tuple[int, ...]) -> Any:
    """The density matrix of *modes* (in that order, the first the most
    significant digit) of *rho* on the register of *dims* (mode 0 the least
    significant digit). For a stack of states, keep the leading member axis."""
    n = len(dims)
    batch = rho.shape[:-2]
    tensor = rho.reshape(batch + dims[::-1] * 2)
    letters = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"
    rows = list(letters[:n])
    cols = list(letters[n : 2 * n])
    for m in range(n):
        if m not in modes:
            cols[n - 1 - m] = rows[n - 1 - m]
    out = "".join(rows[n - 1 - m] for m in modes) + "".join(cols[n - 1 - m] for m in modes)
    size = math.prod(dims[m] for m in modes)
    reduced = np.einsum("..." + "".join(rows + cols) + "->..." + out, tensor)
    return reduced.reshape((*batch, size, size))


def _member_values(
    states: Any, dims: tuple[int, ...], modes: tuple[int, ...], matrices: Any
) -> Any:
    """Take tr(O rho) / tr(rho) for each member of a sweep. The operator
    on *modes* can be shared or given separately for each member."""
    reduced = _reduced(states, dims, modes)
    traces = np.trace(states, axis1=1, axis2=2)
    return np.einsum("...ij,...ji->...", matrices, reduced) / traces


def _applied(op: Any, psi: Any, dims: tuple[int, ...], modes: tuple[int, ...]) -> Any:
    """*op* (on *modes*, the first the most significant digit) applied to
    the columns of *psi* (register of *dims*, mode 0 the least significant
    digit)."""
    n, columns = len(dims), psi.shape[1]
    tensor = psi.reshape((*dims[::-1], columns))
    named = [dims[m] for m in modes]
    axes = [n - 1 - m for m in modes]
    shaped = op.reshape(named * 2)
    k = len(modes)
    out = np.tensordot(shaped, tensor, axes=(list(range(k, 2 * k)), axes))
    # tensordot puts the operator's row axes first; back to their places.
    rest = [a for a in range(n + 1) if a not in axes]
    order = [0] * (n + 1)
    for i, a in enumerate(axes):
        order[a] = i
    for i, a in enumerate(rest):
        order[a] = k + i
    return np.transpose(out, order).reshape(psi.shape)


_Leaf = tuple[Any, list[Any], dict[int, complex], dict[Any, int]]


class _Stop(NamedTuple):
    number: int
    name: str
    qudits: tuple[int, ...]
    start: int
    before: int


def _stops(module: Any, operators: dict[int, Any], qudits: tuple[int, ...]) -> list[_Stop]:
    stops = []
    for number, name, on, start, before in module.expectation_stops(None):
        if number not in operators:
            raise UnsupportedError(
                f"expectation {number} ({name}) is not among what the kernel returns, or the "
                "program was read from a pickle or a text that does not hold its operator; "
                "return what expectation() gives from the kernel, and simulate the program "
                "the kernel compiled"
            )
        for qudit in on:
            if qudit not in qudits:
                raise ExecutionError(
                    f"expectation {number} is of qudit {qudit}, which is not simulated"
                )
        if start < 0:
            raise ExecutionError(f"expectation {number} is not placed in time")
        stops.append(_Stop(number, name, tuple(on), start, before))
    # In time; at one time, in program order.
    stops.sort(key=lambda s: (s.start, s.before, s.number))
    return stops


def _end(module: Any, events: list[Any], clock_ghz: float) -> float:
    ends = [
        start + length
        for _, _, _, start, length in events
        if start is not None and length is not None
    ]
    latest = max(ends, default=0)
    if module.leaves_loops():
        # A loop left at run time: to the latest end of every way out of it.
        from .._timing import exits_end

        latest = exits_end(module, latest)
    return latest / clock_ghz


def final_stops(
    module: Any, target: Any, qudits: tuple[int, ...], clock_ghz: float
) -> tuple[float, dict[int, tuple[int, ...]]]:
    """When this member ends and the modes of each expectation there.
    A return statement can precede the end of a drive on another qudit."""
    # Keep the same attributes and event limit as a simulation on its own.
    if module.moves or module.coupling_lines():
        raise _UnbatchedError
    if type(target)._simulation_attributes is not _target_attributes:
        raise _UnbatchedError
    events = module.event_tree(_LISTED_EVENTS)
    if events.__class__ is not list or module.expectation_stops([]) is not None:
        raise _UnbatchedError
    end = _end(module, events, clock_ghz)
    spec = getattr(qudits, "returns", None)
    stops = _stops(module, operators_of(spec, {}), qudits)
    if any(s.start / clock_ghz != end for s in stops):
        raise _UnbatchedError
    return end, {s.number: tuple(qudits.index(q) for q in s.qudits) for s in stops}


def member_matrices(
    lowered: list[Any], dims: tuple[int, ...], final: dict[int, tuple[int, ...]]
) -> dict[int, Any]:
    """Check the operators before evolution, in the order of the calls."""
    levels = {n: tuple(dims[m] for m in modes) for n, modes in final.items()}
    matrices = {}
    for n, ds in levels.items():
        size = math.prod(ds)
        matrices[n] = np.empty((len(lowered), size, size), dtype=np.complex128)
    for k, member in enumerate(lowered):
        operators = operators_of(getattr(member.qudits, "returns", None), {})
        for n, ds in levels.items():
            # An operator may reuse the same array on its next call.
            matrices[n][k] = matrix(operators[n], ds, n)
    return matrices


def member_results(
    lowered: list[Any],
    states: Any,
    dims: tuple[int, ...],
    final: dict[int, tuple[int, ...]],
    matrices: dict[int, Any],
    t_start: float,
    ends: list[float],
    shots_count: int | None,
    seed: int | None,
) -> list[SimulationResult]:
    """Take each expectation across the final states, then give each
    member its one branch with the values of its own statements."""
    columns = {n: _member_values(states, dims, modes, matrices[n]) for n, modes in final.items()}
    results = []
    for k, member in enumerate(lowered):
        values = {n: complex(column[k]) for n, column in columns.items()}
        hermitian = {n: bool(np.allclose(m[k], m[k].conj().T)) for n, m in matrices.items()}
        leaves: list[_Leaf] = [(states[k], [], values, {})]
        results.append(
            _result(
                member.qudits, dims, (t_start, ends[k]), shots_count, seed, hermitian, leaves, {}
            )
        )
    return results


def simulated(lowered: Any, target: Any, system: Any, **options: Any) -> SimulationResult:
    """``simulate()`` of *lowered*, a program that takes expectations, on
    *target*, with the arguments ``_simulate_lowered`` gives its model. The
    lowering refuses a program that also holds a coupling line: it is then
    simulated with those pulses mapped by the quantum system *system* (its
    description: *target*)."""
    try:
        return _simulated(lowered, target, **options)
    except UnsupportedError as refused:
        if not str(refused).startswith("this program holds a coupling line"):
            raise
        from ._coupled import _checked

        _checked(refused, lowered, target, options["backend"])
    if getattr(target.model, "_buffer", None) == "eliminated":
        raise UnsupportedError(
            "a program that takes an expectation (expectation()) and holds a coupling "
            'line is not simulated with CatModel(buffer="eliminated") yet; simulate it '
            'with the buffer modeled (CatModel(..., buffer="modeled"))'
        )
    return _simulated(lowered, target, system=system, **options)


def _simulated(
    lowered: Any,
    target: Any,
    *,
    levels: Any,
    initial_state: Any,
    shots_count: int | None,
    seed: int | None,
    backend: str,
    t_start: float,
    t_end: float | None,
    dt_ns: float,
    integrator: str,
    clock_ghz: float,
    dephasing: str,
    handlers: Any,
    readout: Any,
    branches: Any,
    accuracy: float | None = None,
    system: Any = None,
) -> SimulationResult:
    """``simulate()`` of *lowered*, a program that takes expectations, on
    *target*, with the arguments ``_simulate_lowered`` gives its model.
    *system*, given for a program that holds a coupling line, is the quantum
    system that maps the pulses on its coupling lines."""
    compiled = lowered
    if backend != "cpu":
        raise _not_yet("on the GPU (backend='gpu')")
    if tuple(getattr(compiled, "classical", ())):
        raise _not_yet("with classical calls")
    if branches != "all":
        raise _not_yet(f"with branches={branches!r}")
    if compiled.runtime_selects:
        raise _not_yet("with values a measurement selects")
    qudits = compiled.qudits
    dims, level_fields = _level_attributes(target, qudits, levels)
    threshold = getattr(target.model, "_dense_up_to", None)
    if threshold is not None and math.prod(dims) > threshold:
        from ._trajectories import simulate_trajectories

        mapping: Any = None
        if system is not None:
            from ._coupled import _Mapping

            mapping = functools.partial(_Mapping, target=system)
        taken: dict[str, Any] = {}
        result = simulate_trajectories(
            compiled,
            target,
            levels=levels,
            initial_state=initial_state,
            shots_count=shots_count,
            seed=seed,
            backend=backend,
            t_start=t_start,
            t_end=t_end,
            dt_ns=dt_ns,
            integrator=integrator,
            clock_ghz=clock_ghz,
            dephasing=dephasing,
            handlers=handlers,
            readout=readout,
            taken=taken,
            mapping=mapping,
        )
        return _with_trajectory_values(result, taken)

    arguments = list(compiled.arguments)
    for v in arguments:
        if v.__class__ is not float and v.__class__ is not int or v - v != 0.0:
            arguments = compiled._checked_arguments()
            break
    if compiled.waits:
        module = compiled._concrete()
    elif system is not None and arguments:
        # A mapped pulse's samples are read from its waveform's values: the
        # program with them put in, scheduled as it was compiled.
        module, arguments = _with_values(compiled, arguments), []
    elif compiled.carriers:
        from .._programs import _placement

        module = _placement(compiled) if compiled.arguments else compiled._concrete()
    else:
        module = compiled._module
    events = module.event_tree(_LISTED_EVENTS)
    if events.__class__ is not list:
        raise _not_yet("with this many events")
    spec = getattr(qudits, "returns", None)
    stops = _stops(module, operators_of(spec, {}), qudits)

    mode = {q: i for i, q in enumerate(qudits)}
    base = _target_attributes(
        target,
        qudits,
        integrator=integrator,
        dephasing=dephasing,
        levels=level_fields,
        module=module,
    )
    if t_end is None:
        t_end = _end(module, events, clock_ghz)
    if t_end < t_start:
        raise InvalidValueError(f"t_end ({t_end}) must not precede t_start ({t_start})")
    dim = math.prod(dims)
    state = _initial_state(initial_state, dim)
    if initial_state is None:
        state = _thermal_state(target, qudits, dims, state)
    engine: _CpuBackend
    if system is None:
        engine = _CpuBackend(module, dims, dt_ns, base, compiled._lock, arguments)
    else:
        from ._coupled import _MappingBackend

        engine = _MappingBackend(
            system, compiled, module, dims, dt_ns, base, compiled._lock, arguments
        )
    # Only when simulate() was given an accuracy.
    if accuracy is not None:
        _arm_default_step(
            engine, target, qudits, levels, clock_ghz, dt_ns, t_end - t_start, accuracy
        )
    state = engine.prepare(state)

    operators = operators_of(spec, {})
    matrices = {}
    for stop in stops:
        ds = tuple(dims[mode[q]] for q in stop.qudits)
        op = matrix(operators[stop.number], ds, stop.number)
        # A later operator can write into the same array.
        matrices[stop.number] = op.copy() if len(stops) > 1 else op
    hermitian = {n: bool(np.allclose(m, m.conj().T)) for n, m in matrices.items()}
    taken_stops = [s for s in stops if s.start / clock_ghz <= t_end]
    model = None
    if readout != "ideal":
        from ._calls import ReadoutModel

        model = ReadoutModel(
            target,
            qudits,
            dims,
            matrices=readout if isinstance(readout, Mapping) else None,
        )

    def value(state: Any, stop: _Stop) -> complex:
        rho = engine.density(state)
        reduced = _reduced(np.asarray(rho), dims, tuple(mode[q] for q in stop.qudits))
        trace = complex(np.trace(rho))
        return complex(np.sum(matrices[stop.number] * reduced.T)) / trace

    # A path: (state, time, path entries for the walk, (key, reported level)
    # per measurement, the next stop's index, values by statement number,
    # the true level by key).
    seen: dict[tuple[int, tuple[int, ...]], Measurement] = {}
    leaves: list[_Leaf] = []
    norm = engine.weight(state)
    stack: list[
        tuple[Any, float, list[list[int]], list[Any], int, dict[int, complex], dict[Any, int]]
    ] = [(state, t_start, [], [], 0, {}, {})]
    while stack:
        state, t, entries, path, i, values, truth = stack.pop()
        found = module.expectation_stops(entries)
        if found is not None and found[4] > t_end:
            found = None
        while i < len(taken_stops):
            stop = taken_stops[i]
            time = stop.start / clock_ghz
            if found is not None and (
                time > found[4] or (time == found[4] and stop.before > found[0])
            ):
                break
            if time > t:
                state = engine.evolve(state, entries, t, time)
                t = time
            values[stop.number] = value(state, stop)
            i += 1
        if found is None:
            if t_end > t:
                state = engine.evolve(state, entries, t, t_end)
            leaves.append((state, path, values, truth))
            continue
        index, iteration, qudit, start, end = found
        if end > t:
            state = engine.evolve(state, entries, t, end)
        t = max(t, end)
        measurement = Measurement(index, tuple(iteration), qudit, start, end)
        key = (index, tuple(iteration))
        seen[key] = measurement
        m = mode[qudit]
        children = []
        for k in range(dims[m]):
            branch = engine.project(state, dims, m, k)
            if max(engine.weight(branch), 0.0) > _NEGLIGIBLE * norm:
                # The walk follows the reported level; with a readout model a
                # true level splits into each it is reported as.
                for r, p in [(k, 1.0)] if model is None else model.reports(m, k):
                    children.append(
                        (
                            branch if p == 1.0 else branch * p,
                            t,
                            [*entries, [index, *iteration, r]],
                            [*path, (key, r)],
                            i,
                            dict(values),
                            {**truth, key: k},
                        )
                    )
        # Depth first, outcomes in increasing order.
        stack.extend(reversed(children))

    numbered = _kernel_numbered(module, seen) if seen else {}
    return _result(
        qudits, dims, (t_start, t_end), shots_count, seed, hermitian, leaves, numbered, model
    )


def _result(
    qudits: tuple[int, ...],
    dims: tuple[int, ...],
    times: tuple[float, float],
    shots_count: int | None,
    seed: int | None,
    hermitian: dict[int, bool],
    leaves: list[_Leaf],
    numbered: dict[tuple[int, tuple[int, ...]], Measurement],
    model: Any = None,
) -> SimulationResult:
    """Assemble a result from its paths, including a sweep member's only path."""
    measurements, column = _columns(numbered)
    dim = math.prod(dims)
    rho = np.zeros((dim, dim), dtype=np.complex128)
    out_branches = []
    weights = []
    true_rows: list[list[int]] | None = None if model is None else []
    for leaf, path, _, truth in leaves:
        density = _CpuBackend.density(leaf)
        rho += density
        outcomes = [-1] * len(measurements)
        for key, k in path:
            outcomes[column[key]] = k
        weight = float(np.real(np.trace(density)))
        weights.append(weight)
        out_branches.append(Branch(tuple(outcomes), weight))
        if true_rows is not None:
            true = [-1] * len(measurements)
            for key, _ in path:
                true[column[key]] = truth[key]
            true_rows.append(true)
    shots = None
    records = true_records = None
    if shots_count is not None:
        p = np.maximum(np.array(weights), 0.0)
        rng = np.random.default_rng(seed)
        shots = rng.multinomial(shots_count, p / p.sum()) if shots_count else np.zeros(len(p))
        rows = []
        for branch, count in zip(out_branches, shots.tolist(), strict=True):
            rows.extend([list(branch.levels)] * int(count))
        width = len(measurements)
        records = np.array(rows, dtype=np.int64).reshape(len(rows), width)
        if true_rows is None:
            rng.shuffle(records)
            true_records = records
        else:
            # One order for both, the one shuffle() would give the records
            # alone, so each shot's rows stay paired.
            order = rng.permutation(len(rows))
            records = records[order]
            trues = np.array(true_rows, dtype=np.int64).reshape(len(true_rows), width)
            true_records = np.repeat(trues, shots.astype(np.int64), axis=0)[order]
    result = SimulationResult(
        density_matrix=rho,
        dims=dims,
        qudits=qudits,
        measurements=measurements,
        branches=out_branches,
        records=records,
        times_ns=times,
        true_records=true_records,
        _states=[leaf for leaf, _, _, _ in leaves],
    )
    numbers = sorted(hermitian)
    table = np.full((len(leaves), len(numbers)), np.nan, dtype=np.complex128)
    for b, (_, _, values, _) in enumerate(leaves):
        for j, number in enumerate(numbers):
            if number in values:
                table[b, j] = values[number]
    _held(result, _Values(numbers, table, [hermitian[n] for n in numbers], shots, None))
    return result


class _Values:
    """What a result holds of its expectations: per branch (rows) and per
    execution (columns: the statements' *numbers*, in order) the value,
    NaN where the branch did not reach it; whether each statement's
    operator is Hermitian; the shots per branch, or None; and, from
    trajectories, the means, errors and counts the trajectories state."""

    __slots__ = ("numbers", "table", "hermitian", "shots", "stated")

    def __init__(
        self,
        numbers: list[int],
        table: Any,
        hermitian: list[bool],
        shots: Any,
        stated: Any,
    ) -> None:
        self.numbers = numbers
        self.table = table
        self.hermitian = hermitian
        self.shots = shots
        self.stated = stated


def _plain(x: complex, hermitian: bool) -> Any:
    if math.isnan(x.real):
        return math.nan
    return x.real if hermitian else x


def _held(result: SimulationResult, values: _Values) -> None:
    """Keep *values* on *result*, and give each branch its row."""
    result.__dict__["_expected"] = values
    for branch, row in zip(result.branches, values.table, strict=True):
        object.__setattr__(
            branch,
            "values",
            tuple(_plain(complex(x), h) for x, h in zip(row, values.hermitian, strict=True)),
        )


def kept(source: SimulationResult, result: SimulationResult, kept: list[bool]) -> None:
    """*result*, ``source.postselect(...)`` keeping the branches *kept*,
    given its expectations: the kept branches' rows."""
    values: _Values = source.__dict__["_expected"]
    if values.stated is not None:
        return
    rows = np.array(kept, dtype=bool)
    shots = None if values.shots is None else values.shots[rows]
    _held(result, _Values(values.numbers, values.table[rows], values.hermitian, shots, None))


def statistics(result: SimulationResult) -> dict[int, tuple[Any, Any, Any]]:
    """Per statement number, (mean, error, count) of *result*."""
    values: _Values = result.__dict__["_expected"]
    if values.stated is not None:
        return values.stated  # type: ignore[no-any-return]
    out = {}
    p = np.array([b.probability for b in result.branches], dtype=float)
    for j, number in enumerate(values.numbers):
        column = values.table[:, j]
        reached = ~np.isnan(column.real)
        if not reached.any():
            # After the simulation's window: no branch reached it.
            continue
        weight = float(p[reached].sum())
        if weight <= 0.0:
            out[number] = (math.nan, math.nan, 0 if values.shots is not None else 0.0)
            continue
        mean = complex(np.sum(p[reached] * column[reached]) / weight)
        count: Any = weight if values.shots is None else int(values.shots[reached].sum())
        out[number] = (_plain(mean, values.hermitian[j]), 0.0, count)
    return out


def _with_trajectory_values(result: SimulationResult, taken: dict[str, Any]) -> SimulationResult:
    """*result*, of trajectories, given the values *taken* of its
    expectations: its one branch's values are their means."""
    numbers, stated = taken["numbers"], taken["stated"]
    # One branch, whose values are the means: trajectories do not yet take
    # measurements in a program that takes expectations.
    table = np.array(
        [[complex(stated[n][0]) if n in stated else complex(math.nan) for n in numbers]],
        dtype=np.complex128,
    ).reshape(1, len(numbers))
    _held(result, _Values(numbers, table, taken["hermitian"], None, stated))
    result.__dict__["_per_trajectory"] = taken["per"]
    return result


def trajectory_stops(
    module: Any,
    spec: Any,
    qudits: tuple[int, ...],
    dims: tuple[int, ...],
    clock_ghz: float,
    t_end: float,
) -> tuple[list[tuple[float, list[tuple[int, Any, tuple[int, ...]]]]], dict[int, bool]]:
    """The stops of trajectories: per time (in order), the statements
    taken then, each (number, matrix, modes); and whether each operator is
    Hermitian."""
    mode = {q: i for i, q in enumerate(qudits)}
    operators = operators_of(spec, {})
    grouped: dict[float, list[tuple[int, Any, tuple[int, ...]]]] = {}
    hermitian = {}
    for stop in _stops(module, operators, qudits):
        time = stop.start / clock_ghz
        modes = tuple(mode[q] for q in stop.qudits)
        m = matrix(operators[stop.number], tuple(dims[i] for i in modes), stop.number)
        hermitian[stop.number] = bool(np.allclose(m, m.conj().T))
        if time <= t_end:
            grouped.setdefault(time, []).append((stop.number, m, modes))
    return sorted(grouped.items()), hermitian


def trajectory_value(
    psi: Any, norms: Any, op: Any, dims: tuple[int, ...], modes: tuple[int, ...]
) -> Any:
    """``<psi|O|psi> / <psi|psi>`` of each column of *psi*."""
    applied = _applied(op, psi, dims, modes)
    return np.einsum("ij,ij->j", psi.conj(), applied) / norms


def trajectory_statistics(
    per: Any,
    numbers: list[int],
    matrices: dict[int, Any],
    hermitian: dict[int, bool],
    floor: float,
) -> dict[int, tuple[Any, Any, Any]]:
    """Per statement, (mean, error, count) of the trajectories' values
    *per* (trajectories x statements), as ``_trajectories._estimate``
    states every other value; *floor* is the probability of the branches
    left unresolved, scaled by each operator's range."""
    from ._trajectories import _estimate

    n = per.shape[0]
    # Every part of every statement is one column of one estimate.
    columns: list[Any] = []
    lows: list[float] = []
    highs: list[float] = []
    # Per statement, each part's (mean, error), or its column in the estimate.
    parts_of: list[list[tuple[float, float] | int]] = []
    for j, number in enumerate(numbers):
        op = matrices[number]
        parts = [(op + op.conj().T) / 2]
        if not hermitian[number]:
            parts.append((op - op.conj().T) / 2j)
        taken: list[tuple[float, float] | int] = []
        for k, part in enumerate(parts):
            x = per[:, j].real if k == 0 else per[:, j].imag
            eig = np.linalg.eigvalsh(part)
            low, high = float(eig[0]), float(eig[-1])
            if high - low <= 0.0:
                taken.append((float(x.mean()), math.nan if n < 2 else 0.0))
                continue
            taken.append(len(columns))
            columns.append(x)
            lows.append(low)
            highs.append(high)
        parts_of.append(taken)
    if columns:
        low_, high_ = np.array(lows), np.array(highs)
        means, errors, _ = _estimate(np.stack(columns, axis=1), low_, high_, floor * (high_ - low_))
    out: dict[int, tuple[Any, Any, Any]] = {}
    for number, taken in zip(numbers, parts_of, strict=True):
        pairs = [t if isinstance(t, tuple) else (float(means[t]), float(errors[t])) for t in taken]
        if hermitian[number]:
            out[number] = (pairs[0][0], pairs[0][1], n)
        else:
            out[number] = (
                complex(pairs[0][0], pairs[1][0]),
                complex(pairs[0][1], pairs[1][1]),
                n,
            )
    return out


def _filled(spec: Any, of: Any, other: Any) -> Any:
    """*spec* with each expectation replaced by ``of(statement number)`` and
    every other leaf by ``other(leaf)``."""
    kind = spec.__class__
    if kind is Expected:
        return of(spec.number)
    if kind is _Sequence:
        if spec.kind in NUMBER_KINDS:
            return other(spec)
        return spec.kind([_filled(i, of, other) for i in spec.items])
    if kind is tuple or kind is list:
        return kind(_filled(i, of, other) for i in spec)
    if kind is dict:
        return {key: _filled(i, of, other) for key, i in spec.items()}
    return other(spec)


def returned_means(result: SimulationResult, shaped: Any) -> Any:
    """``result.returned`` of a result that holds expectation values:
    *shaped* (what the kernel returned, measurements and numbers as
    ``runtime._returned`` gives them, each expectation left as its handle)
    with each expectation its mean."""
    stats = statistics(result)

    def mean(number: int) -> Any:
        found = stats.get(number)
        if found is None:
            raise ExecutionError(
                f"result.returned reads expectation {number} of the kernel, which "
                "this simulation's window ends before; lengthen t_end, or leave it out "
                "to simulate to the end of the program"
            )
        return found[0]

    return _filled(shaped, mean, lambda leaf: leaf)


def inner(spec: Any) -> Any:
    """What the kernel returned, of *spec* (a ``Taken`` or the description
    itself)."""
    return spec.value if spec.__class__ is Taken else spec


def holds_expected(spec: Any) -> bool:
    """Whether *spec*, what a kernel returned, holds an expectation."""
    kind = spec.__class__
    if kind is Expected:
        return True
    if kind is _Sequence:
        return any(holds_expected(i) for i in spec.items)
    if kind is tuple or kind is list:
        return any(holds_expected(i) for i in spec)
    if kind is dict:
        return any(holds_expected(i) for i in spec.values())
    return False


def _stated(result: SimulationResult, which: int) -> Any:
    spec = inner(getattr(result.qudits, "returns", None))
    if "_expected" not in vars(result) or not holds_expected(spec):
        return None
    stats = statistics(result)

    def of(number: int) -> Any:
        found = stats.get(number)
        return None if found is None else found[which]

    return _filled(spec, of, lambda leaf: None)


def errors(result: SimulationResult) -> Any:
    """The stated error of each expectation the kernel returned, shaped as
    ``returned``: 0.0 from the density matrix; from trajectories, a bound
    at the confidence of four standard errors for any distribution of the
    trajectories' values (NaN for one trajectory).
    ``None`` in place of what is not an expectation, and where the kernel
    returns none."""
    return _stated(result, 1)


def counts(result: SimulationResult) -> Any:
    """The weight each mean of ``returned`` is over, shaped as
    ``returned``: the number of shots that reached the expectation, or,
    without ``shots_count``, the probability of the branches that reached
    it. ``None`` in place of what is not an expectation, and where the
    kernel returns none."""
    return _stated(result, 2)


# ── The state of the qubit a qudit encodes ──────────────────────────────


class CodeState(NamedTuple):
    """The state of the qubit a qudit encodes (``SimulationResult.code_state``):
    ``density_matrix``, 2 x 2 in the qudit's two code states (``|0>``,
    ``|1>``), normalised to the code space; ``leakage``, the probability
    outside it."""

    density_matrix: Any
    leakage: float


def code_state(result: SimulationResult, qudit: Any = None) -> CodeState:
    """The state of the qubit *qudit* encodes, in its two code states:
    levels 0 and 1, unless the model that made the result gives others
    (``model.code_states(qudit, levels)``, two vectors of the qudit's
    levels, made orthonormal here). Every other qudit is traced out.
    ``leakage`` is the probability outside the two code states (of a
    transmon, the population of level 2 and above)."""
    mode = result._mode(qudit)
    dims = result.dims
    levels = dims[mode]
    reduced = _reduced(np.asarray(result.density_matrix), dims, (mode,))
    reduced = reduced / np.trace(reduced)
    index = result.qudits[mode]
    # A model whose qudits encode their qubit in other states than levels 0
    # and 1 keeps itself on the results it makes (``_model``), so that a
    # result of any other model holds nothing more for it.
    given = getattr(vars(result).get("_model"), "code_states", None)
    if levels < 2:
        raise InvalidValueError(f"qudit {index} is simulated with one level; it encodes no qubit")
    if given is None:
        vectors = np.eye(levels, 2, dtype=np.complex128)
    else:
        vectors = np.asarray(given(index, levels), dtype=np.complex128).T
        if vectors.shape != (levels, 2):
            raise InvalidValueError(
                f"the model gives code states of shape {vectors.T.shape} for qudit {index}; "
                f"two vectors of its {levels} levels are needed"
            )
        # Symmetric orthonormalisation: neither code state is preferred.
        overlap = vectors.conj().T @ vectors
        w, v = np.linalg.eigh(overlap)
        vectors = vectors @ (v @ np.diag(w**-0.5) @ v.conj().T)
    inside = vectors.conj().T @ reduced @ vectors
    kept = float(np.real(np.trace(inside)))
    if not kept > 0.0:
        raise InvalidValueError(
            f"qudit {index} has no probability in its two code states; nothing to normalise"
        )
    return CodeState(inside / kept, max(0.0, 1.0 - kept))
