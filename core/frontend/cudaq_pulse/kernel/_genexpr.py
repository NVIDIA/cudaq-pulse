# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Running a generator expression in a kernel. The tracer imports this module
at the first one, so a kernel without one never loads it.

A generator expression runs to the end where it is written. A name it assigns
with ``:=`` is one of the function around it, though, and what consumes the
items may stop early, as ``any()`` does. So each item carries the values such
names had when it was made, and the function's names take them as the item is
read."""

from __future__ import annotations

from collections.abc import Iterator
from operator import length_hint
from types import CodeType
from typing import Any

from .._errors import _hide
from . import _bytecode_normalize as bc
from ._emitter import _EMPTY_CELL, _MISSING, PulseIREmitter, _Lines, _Unrolled
from .ir_builder import IRValue

# pytest leaves this module's lines out of a PulseError's traceback.
__tracebackhide__ = _hide


class Generated(_Unrolled):
    """What a generator expression returns: an iterator, for ``next()`` and
    Python's functions, over the items it yielded."""

    __slots__ = ()

    def __iter__(self) -> Generated:
        return self

    def __next__(self) -> Any:
        return next(self.it)

    def __length_hint__(self) -> Any:
        left = length_hint(self.it, -1)
        return NotImplemented if left < 0 else left


class _Yielded(list[Any]):
    """The items made so far, with the values of *names* in *local_vars* as
    each was made, by its index: an arm of an if may take items back."""

    __slots__ = ("local_vars", "names", "values")

    def __init__(self, local_vars: dict[str, Any], names: tuple[str, ...]) -> None:
        self.local_vars = local_vars
        self.names = names
        self.values: dict[int, list[Any]] = {}

    def note(self) -> None:
        self.values[len(self)] = [self.local_vars.get(n, _MISSING) for n in self.names]

    def append(self, item: Any) -> None:
        self.note()
        super().append(item)


def run(emitter: PulseIREmitter, code: CodeType, call_args: list[Any]) -> None:
    """Run a generator expression to the end, and push an iterator over
    what it yields, with its pulse ops in order where it is made."""
    closures = {}
    for name in code.co_freevars:
        value = emitter.locals.get(name, _MISSING)
        closures[name] = emitter._fn_closures.get(name, _EMPTY_CELL) if value is _MISSING else value
    helper = emitter.__class__(
        emitter.b, fn_globals=emitter._fn_globals, fn_closures=closures, caller=emitter
    )
    names = bc.genexpr_targets(code)
    # A name it assigns starts from its value outside, which an if whose
    # other arm assigns it chooses.
    entered = {n: closures[n] for n in names if closures[n] is not _EMPTY_CELL}
    helper.locals.update(entered)
    yielded: list[Any] = _Yielded(helper.locals, names) if names else []
    helper.locals[".0"] = call_args[0]
    helper.locals[".yielded"] = yielded
    helper.run(code)
    emitter._refresh_lines()
    if isinstance(yielded, _Yielded):
        yielded.note()
        made = Generated(_assigning(emitter.locals, yielded, entered))
    else:
        made = Generated(iter(yielded))
    emitter._note_fresh(made)
    emitter.stack.append(made)


def _assigning(
    local_vars: dict[str, Any], yielded: _Yielded, entered: dict[str, Any]
) -> Iterator[Any]:
    """The items of *yielded*, giving the names in *local_vars* the values the
    generator expression assigned before each, and after the last."""
    before = [entered.get(n, _MISSING) for n in yielded.names]
    for i in range(len(yielded) + 1):
        after = yielded.values[i]
        for name, old, new in zip(yielded.names, before, after, strict=True):
            if new is not old:
                # A line or tone is its channel's value by now.
                current = _Lines.current(new) if new.__class__ is IRValue else None
                local_vars[name] = new if current is None else current
        before = after
        if i < len(yielded):
            yield yielded[i]
