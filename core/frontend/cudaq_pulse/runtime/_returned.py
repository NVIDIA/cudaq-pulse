# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""What the kernel returned, for all shots of a simulation
(``SimulationResult.returned``).

Loaded when a result is first asked for a name its class does not hold
(``SimulationResult.__getattr__``): this module then gives the class
``returned`` and takes that method away, so that nothing but that method is
defined for it when the simulation module is imported. Nothing is kept for
it while a program is simulated either: the result holds the program's
qudits, which hold what the kernel returns (``kernel._returned``), and the
values are read from ``records`` when asked for.

``counted`` is not part of the result, nor held by it or by the program:
given a result and the program simulated, it walks the program once per
distinct record and counts the rounds each shot started of each loop that
is left when the program runs.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .._errors import CompilationError, ExecutionError, UnsupportedError, _hide
from ..kernel._kernel import _Measured, _Sequence
from ..kernel._returned import NUMBER_KINDS, chosen
from .simulate import SimulationResult

# pytest leaves this module's lines out of a PulseError's traceback.
__tracebackhide__ = _hide

__all__: list[str] = []

# The classes of a number: Python's, and NumPy's, such as what np.cos() gives.
_NUMBERS: tuple[type, ...] = (
    *(bool, int, float, complex, np.bool_),
    *(t for t in np.ScalarType if issubclass(t, np.number)),
)


def first_read(result: SimulationResult, name: str) -> Any:
    """What *result* reads under *name*, a name its class did not hold
    before this module was loaded; the class holds it now, or the name is
    none of the result's."""
    return getattr(result, name)


def _numbers(spec: Any) -> bool:
    """Whether *spec* is one number per shot: a measurement, a number, or a
    number measurements chose."""
    if spec.__class__ is _Sequence:
        return spec.kind in NUMBER_KINDS
    return spec.__class__ is _Measured or spec.__class__ in _NUMBERS


def _shaped(spec: Any, level: Any, shots: int) -> Any:
    kind = spec.__class__
    if kind is _Measured:
        return level(spec.readout)
    if kind is _Sequence:
        kind = spec.kind
        if kind is chosen:
            test, then, other = (_shaped(item, level, shots) for item in spec.items)
            return np.where(test != 0, then, other)
        if kind is not list:
            return kind(_shaped(item, level, shots) for item in spec.items)
        spec = spec.items
    if kind is tuple:
        return tuple(_shaped(item, level, shots) for item in spec)
    if kind is list:
        items = [_shaped(item, level, shots) for item in spec]
        if all(map(_numbers, spec)):
            # A list of numbers is one array, a row per shot.
            return np.stack(items, axis=1) if items else np.zeros((shots, 0), dtype=np.int64)
        return items
    if kind is dict:
        return {key: _shaped(item, level, shots) for key, item in spec.items()}
    if kind in _NUMBERS:
        try:
            return np.full(shots, spec)
        except OverflowError:
            return np.full(shots, spec, dtype=object)
    return spec


def returned(self: SimulationResult) -> Any:
    """What the kernel returned, for all shots: shaped as the kernel's
    ``return``, with a NumPy array of one entry per shot in place of each
    returned number. A returned measurement is the array of the levels the
    shots read (the column of ``records`` of that readout), a number
    measurements chose (``n = 1 if m else 0``) the array of what each shot's
    levels chose, and a number known when the kernel compiles the array
    that repeats it. A tuple or dict the kernel returned is a tuple or dict
    of these, so ``a, b = result.returned`` reads as ``a, b = kernel(...)``
    does for one shot; a list of numbers is one array of a row per shot,
    ``(shots, len(list))``; any other list is a list. A value that is not a
    number (a str, ``None`` among other values) is held as it is.

    An expectation the kernel returned (``expectation(q, operator)``) is
    its value at the time the program takes it, a float (a complex number
    where the operator is not Hermitian at the simulated levels), with or
    without ``shots_count``.

    ``None`` for a kernel that returns nothing, without ``shots_count``,
    and for a program that was not compiled from a kernel. A kernel that
    returns the answer of a classical call raises here the
    ``CompilationError`` a call of it raises. A simulation whose window
    (``t_end``) ends before a measurement the kernel returns, or that
    chooses a returned number, raises ``ExecutionError`` naming that
    measurement: the shots did not read it. Worked out when read, from
    ``records``; the arrays are the caller's own."""
    records = self.records
    qudits: Any = self.qudits
    if records is None or qudits.__class__ is tuple:
        if qudits.__class__ is not tuple and "_expected" in vars(self):
            from ._expectations import holds_expected, inner, returned_means

            spec = inner(getattr(qudits, "returns", None))
            # A kernel that returns no expectation gives what it gives
            # without one: nothing, without shots.
            if holds_expected(spec):
                return returned_means(self, _without_shots(spec))
        return None
    spec = getattr(qudits, "returns", None)
    if spec is None:
        return None
    if isinstance(spec, CompilationError):
        raise CompilationError(*spec.args, code=spec.code)
    column = {m.readout: i for i, m in enumerate(self.measurements) if not m.iteration}
    shots = len(records)

    def level(readout: int) -> Any:
        i = column.get(readout)
        if i is None:
            # Every measurement made at the top level of the kernel is taken
            # by every shot that reaches it: one the result does not list is
            # after the end of the simulation's window.
            raise ExecutionError(
                f"result.returned reads measurement {readout} of the kernel (its readouts "
                "counted from 0 in program order), which this simulation's window ends "
                "before: no shot read it; lengthen t_end, or leave it out to simulate "
                "to the end of the program"
            )
        return records[:, i].copy()

    if "_expected" in vars(self):
        from ._expectations import holds_expected, inner, returned_means

        spec = inner(spec)
        if spec is None:
            return None
        if isinstance(spec, CompilationError):
            raise CompilationError(*spec.args, code=spec.code)
        if holds_expected(spec):
            return returned_means(self, _shaped(spec, level, shots))
    return _shaped(spec, level, shots)


def _without_shots(spec: Any) -> Any:
    """*spec*, of a kernel that returned an expectation, shaped for a
    simulation without shots: numbers as they are; a measurement has no
    value without shots."""
    from ._expectations import inner

    spec = inner(spec)
    if isinstance(spec, CompilationError):
        raise CompilationError(*spec.args, code=spec.code)
    if spec.__class__ is _Measured or spec.__class__ is _Sequence and spec.kind is chosen:
        raise ExecutionError(
            "result.returned reads a measurement the kernel returned beside an "
            "expectation; a measurement is read per shot: simulate with shots_count"
        )
    if spec.__class__ is _Sequence:
        return spec.kind([_without_shots(i) for i in spec.items])
    if spec.__class__ in (tuple, list):
        return spec.__class__(_without_shots(i) for i in spec)
    if spec.__class__ is dict:
        return {key: _without_shots(i) for key, i in spec.items()}
    return spec


def errors(self: SimulationResult) -> Any:
    """The stated error of each expectation value in ``returned``, shaped as
    ``returned``: 0.0 from the density matrix; from trajectories, a bound at
    the confidence of four standard errors of a normal mean that holds for
    any distribution of the trajectories' values (a betting interval; NaN
    for one trajectory).
    ``None`` in place of a measurement or a number, and for a kernel that
    returns no expectation (``expectation(...)``)."""
    if "_expected" not in vars(self):
        return None
    from ._expectations import errors as stated

    return stated(self)


def counts(self: SimulationResult) -> Any:
    """The weight each expectation value in ``returned`` is a mean over,
    shaped as ``returned``: the number of shots (trajectories) that reached
    the statement, or, without ``shots_count``, the probability of the
    branches that reached it. ``None`` in place of a measurement or a
    number, and for a kernel that returns no expectation."""
    if "_expected" not in vars(self):
        return None
    from ._expectations import counts as stated

    return stated(self)


def code_state(self: SimulationResult, qudit: Any = None) -> Any:
    """The state of the qubit *qudit* encodes: ``density_matrix``, 2 x 2 in
    its two code states (levels 0 and 1 of a transmon), normalised to the
    code space, and ``leakage``, the probability outside them. Every other
    qudit is traced out. *qudit* may be left out when the result models one
    qudit."""
    from ._expectations import code_state as of

    return of(self, qudit)


# ── The rounds each shot started of a loop that is left ──────────────


def counted(result: SimulationResult, program: Any) -> tuple[dict[int, Any], dict[int, Any]] | None:
    """``(rounds, left)`` of *result*, a simulation of *program*, or None
    for one without shots: per loop that is left when the program runs, by
    its number in program order, an array shaped ``(shots, *trips of the
    loops around the loop)`` of the rounds each shot started (a round is
    started when the loop has not been left as the round begins) and one of
    whether the shot left the loop. ``({}, {})`` for a program without such
    a loop. Nothing is kept: each call walks the program again."""
    records = result.records
    if records is None:
        return None
    counts: dict[int, Any] = {}
    leaves: dict[int, Any] = {}
    module = program._module
    if not module.left_loops():
        return counts, leaves
    shots = len(records)
    for number, (_, around) in enumerate(module.left_loops()):
        counts[number] = np.zeros((shots, *around), dtype=np.int64)
        leaves[number] = np.zeros((shots, *around), dtype=np.bool_)
    keys = [[m.readout, *m.iteration] for m in result.measurements]
    # One walk per distinct record: the shots that share it share its counts.
    rows, of = np.unique(records, axis=0, return_inverse=True)
    of = of.reshape(-1)
    for index, row in enumerate(rows.tolist()):
        path = [[*key, level] for key, level in zip(keys, row, strict=True) if level >= 0]
        try:
            found = module.left_rounds(path)
        except ValueError as error:
            if "classical" not in str(error):
                raise
            raise UnsupportedError(
                "the rounds of a loop that is left when the program runs are not counted "
                "for a program that calls classical functions"
            ) from None
        except RuntimeError as error:
            if isinstance(error, ExecutionError):
                raise
            raise ExecutionError(
                "the rounds of the loops that are left when the program runs cannot be "
                f"counted from this result's records: {error}"
            ) from None
        which = np.nonzero(of == index)[0]
        for number, around, started, gone in found:
            counts[number][(which, *around)] = started
            leaves[number][(which, *around)] = gone
    return counts, leaves


# The class holds it from here on, as if it had defined it, and no longer
# asks this module for a name it does not hold.
setattr(SimulationResult, "returned", property(returned))  # noqa: B010
setattr(SimulationResult, "errors", property(errors))  # noqa: B010
setattr(SimulationResult, "counts", property(counts))  # noqa: B010
setattr(SimulationResult, "code_state", code_state)  # noqa: B010


def _iq(self: SimulationResult) -> Any:
    from ._iq import iq

    return iq(self)


def _iq_trace(self: SimulationResult, measurement: Any) -> Any:
    from ._iq import iq_trace

    return iq_trace(self, measurement)


_iq.__doc__ = "The IQ point of each shot's measurements (``runtime._iq.iq``)."
_iq_trace.__doc__ = "The trace of one measurement's window (``runtime._iq.iq_trace``)."
setattr(SimulationResult, "iq", property(_iq))  # noqa: B010
setattr(SimulationResult, "iq_trace", _iq_trace)  # noqa: B010
if "__getattr__" in vars(SimulationResult):
    delattr(SimulationResult, "__getattr__")
