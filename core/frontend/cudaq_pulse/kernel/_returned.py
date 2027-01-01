# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""What a kernel returns, described for its compiled program.

Loaded when a kernel that returns something is first compiled, when a
program or result holding such a description is read from a pickle, or when
a result is first asked for a name its class does not define
(``result.returned`` of any result, one of a kernel that returns nothing
included, through ``runtime._returned``). Compiling, simulating and
exporting kernels that return nothing do not load it.

The description names each returned measurement by its readout, keeps the
tuples, lists and dicts the kernel built, and holds every other value as it
is. A call of the kernel fills it
with the outcomes of its one shot (``_kernel._materialize``); a simulation's
result fills it with the outcomes of all its shots (``result.returned``).

The program's ``qudits`` hold the description (``_Holding``): every view of
the program and every result of simulating it holds the program's qudits,
so a result reads what the kernel returned without a simulation keeping
anything more.
"""

from __future__ import annotations

import dataclasses
import pickle
from typing import Any

from .._errors import _hide
from ._kernel import _Measured, _Sequence
from .ir_builder import (
    AnswerValue,
    CompilationError,
    IRValue,
    Selection,
    _UndecidableComparisons,
    contains_answer,
    is_symbolic,
    parameter_names,
)

# pytest leaves this module's lines out of a PulseError's traceback.
__tracebackhide__ = _hide

__all__: list[str] = []


class _Keyed:
    """Makes the dict a kernel returned from its values: the kind of a
    ``_Sequence`` whose items are the values under *keys*, in their order."""

    __slots__ = ("keys",)
    __name__ = "dict"

    def __init__(self, keys: tuple[Any, ...]) -> None:
        self.keys = keys

    def __call__(self, values: Any) -> dict[Any, Any]:
        return dict(zip(self.keys, values, strict=True))

    def __reduce__(self) -> tuple[Any, ...]:
        return (_Keyed, (self.keys,))


def chosen(items: Any) -> Any:
    """The value measurements chose: the kind of a ``_Sequence`` of (the
    measurement, the value where it read a level other than 0, the value
    where it read 0)."""
    test, then, other = items
    return then if test else other


def differ(items: Any) -> Any:
    """Whether two measurements differ (``a ^ b``, ``a != b``), as an if
    tests it: one read 0 and the other did not. Two levels give a bool, and
    two arrays of levels an array of them."""
    a, b = items
    return (a != 0) != (b != 0)


def agree(items: Any) -> Any:
    """Whether two measurements agree (``a == b``): not ``differ``."""
    a, b = items
    return (a != 0) == (b != 0)


# The kinds of a ``_Sequence`` that give one number per shot.
NUMBER_KINDS = (chosen, differ, agree)


def _inside(name: str, what: str) -> CompilationError:
    return CompilationError(
        f"{name}() returns {what} made inside a loop or branch; "
        "only measurements made at the top level of the kernel can be returned",
        code="runtime_value",
    )


def _answer_error(name: str) -> CompilationError:
    return CompilationError(
        f"{name}() returns the answer of a classical call, which only the "
        "running program has; called from Python, a kernel returns "
        "measurements or values known at compile time",
        code="runtime_value",
    )


def _parameter_error(name: str) -> CompilationError:
    return CompilationError(
        f"{name}() returns a value computed from a float parameter, which is "
        "only known when the kernel runs",
        code="runtime_value",
    )


def described(value: Any, readouts: dict[int, int], name: str) -> Any:
    """What a call returns, from the *value* the trace returned: for a value
    only the running program knows, the error calling the kernel raises."""
    if isinstance(value, IRValue):
        if value.vtype == "measurement":
            ordinal = readouts.get(value.vid)
            if ordinal is None:
                raise _inside(name, "a measurement")
            return _Measured(ordinal)
        raise CompilationError(
            f"{name}() returns a pulse {value.vtype} value; a kernel returns "
            "measurements or values known at compile time",
            code="unsupported_construct",
        )
    if is_symbolic(value):
        if contains_answer(value):
            return _answer_error(name)
        if isinstance(value, Selection):
            return _selected(value, readouts, name)
        raise _parameter_error(name)
    kind = type(value)
    if kind in (tuple, list) or isinstance(value, tuple) and hasattr(kind, "_make"):
        items = tuple(described(v, readouts, name) for v in value)
        for item in items:
            if isinstance(item, CompilationError):
                return item
        if any(isinstance(i, (_Measured, _Sequence)) for i in items):
            # A NamedTuple is made again from its items by its _make.
            return _Sequence(kind if kind in (tuple, list) else kind._make, items)
    elif kind is dict:
        items = tuple(described(v, readouts, name) for v in value.values())
        for item in items:
            if isinstance(item, CompilationError):
                return item
        if any(isinstance(i, (_Measured, _Sequence)) for i in items):
            return _Sequence(_Keyed(tuple(value)), items)  # type: ignore[arg-type]
    elif kind is _TAKEN:
        # A kernel that takes expectations: what it returned, described, with
        # every statement's operator (kernel._expectation.Taken).
        returned = value.value
        return _TAKEN(
            None if returned is None else described(returned, readouts, name), value.operators
        )
    elif isinstance(value, _UndecidableComparisons):
        from ._emitter import _NotMeasurement

        if isinstance(value, _NotMeasurement):
            test = value.value
            if test.vtype != "measurement" and value.operand is not None:
                # ``not`` of a condition: what it was taken of.
                test = value.operand
            test = described(test, readouts, name)
            if isinstance(test, CompilationError):
                return test
            # ``not m``: True where the measurement read 0.
            return _Sequence(chosen, (test, False, True))  # type: ignore[arg-type]
        return _compared(value, readouts, name)
    elif _holding(value):
        raise CompilationError(
            f"{name}() returns a {kind.__name__} that holds measurements or values only known "
            "when the kernel runs; return them alone or in tuples, lists and dicts",
            code="unsupported_construct",
        )
    return value


def _compared(value: Any, readouts: dict[int, int], name: str) -> Any:
    """The description of a returned comparison: of two measurements, a bool
    of their levels; any other is refused as the values it compares are."""
    from ._conditions import is_result, measured

    if value.op in ("==", "!=") and is_result(value.lhs) and is_result(value.rhs):
        items = tuple(described(v, readouts, name) for v in (value.lhs, value.rhs))
        return _Sequence(agree if value.op == "==" else differ, items)  # type: ignore[arg-type]
    if contains_answer(value):
        return _answer_error(name)
    if not measured(value) and parameter_names(value):
        raise _parameter_error(name)
    return bool(value)  # raises the error of an if on it


def _holding(value: Any, depth: int = 0) -> bool:
    """Whether the items of *value*, a container, or the fields of a
    dataclass hold a value the trace made, a few levels down."""
    if isinstance(value, dict):
        items: Any = value.values()
    elif dataclasses.is_dataclass(value):
        items = [getattr(value, field.name, None) for field in dataclasses.fields(value)]
    elif isinstance(value, (tuple, list, set, frozenset)):
        items = value
    else:
        return False
    return depth < 4 and any(
        isinstance(item, (IRValue, _UndecidableComparisons)) or _holding(item, depth + 1)
        for item in items
    )


# kernel._expectation.Taken, set when that module is first loaded (by a
# kernel's first expectation): until then no value is one.
_TAKEN: Any = None


def _selected(value: Selection, readouts: dict[int, int], name: str) -> Any:
    """The description of a number measurements chose (``n = 1 if m else
    0``, and arithmetic on such values): a choice per measurement, down to
    the numbers."""
    test = value.cond
    ordinal = readouts.get(test.vid) if test.vtype == "measurement" else None
    if ordinal is None:
        raise CompilationError(
            f"{name}() returns a value chosen by a measurement made inside a loop or "
            "branch, or by a condition computed when the program runs; a kernel returns "
            "values chosen by measurements made at its top level",
            code="runtime_value",
        )
    arms = []
    for arm in (value.then, value.other):
        if isinstance(arm, Selection):
            arm = _selected(arm, readouts, name)
        elif isinstance(arm, AnswerValue) or contains_answer(arm):
            return _answer_error(name)
        elif is_symbolic(arm) or isinstance(arm, IRValue):
            raise CompilationError(
                f"{name}() returns a value measurements chose among values that are "
                "only known when the kernel runs; a kernel returns a choice among numbers",
                code="runtime_value",
            )
        if isinstance(arm, CompilationError):
            return arm
        arms.append(arm)
    return _Sequence(chosen, (_Measured(ordinal), *arms))  # type: ignore[arg-type]


# ── What a program's qudits hold ─────────────────────────────────────


class _Holding(tuple[int, ...]):
    """The qudits of a program, which also hold what its kernel returns
    (``returns``)."""

    returns: Any = None

    def __reduce__(self) -> tuple[Any, ...]:
        returns = self.returns
        try:
            pickle.dumps(returns)
        except Exception:
            # A value of the kernel's that cannot be pickled: the program
            # is pickled as it would be without it.
            returns = None
        return (_Holding, (tuple(self),), {"returns": returns})

    def __copy__(self) -> _Holding:
        return self

    def __deepcopy__(self, memo: Any) -> _Holding:
        return self


def placed(lowered: Any, qudits: _Holding) -> None:
    """For a program with runtime qudits whose qudits were made *qudits*:
    each of its placements holds what they hold."""
    role = lowered._role
    role.placed = _Placements(role, qudits)


class _Placements(dict[Any, Any]):
    """The qudits of each placement of a program with runtime qudits whose
    qudits hold something: worked out as ``_programs._place`` works them
    out, and holding what the program's own hold."""

    def __init__(self, role: Any, qudits: _Holding) -> None:
        super().__init__()
        self.role = role
        self.listed = qudits

    def get(self, carriers: Any, default: Any = None) -> Any:
        placed = super().get(carriers)
        if placed is None:
            role = self.role
            qudits = {*role.used, *(carriers[k] for k in role.lines)}
            placed = _Holding(sorted(qudits or {*role.every, *carriers}))
            vars(placed).update(vars(self.listed))
            if len(self) < 64:
                self[carriers] = placed
        return placed
