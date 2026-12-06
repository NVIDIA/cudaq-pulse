# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``pulse.round_period(duration)`` while tracing: a record in the body of
the loop it is written in, which the native module makes the loop's
``pulse.period_cycles``. Loaded at the first such call.

Where it stands is read from the tracer's own call stack: the loop over the
kernel's instructions it is in, and the loop the tracer keeps rolled
nearest it, so that the tracer does nothing for it before a kernel calls
it."""

from __future__ import annotations

import sys
from types import FrameType
from typing import Any

from .._errors import CompilationError
from ._bytecode_normalize import FOR_ITER

__all__: list[str] = []

# OpCodes
# [period]: the period, in program cycles, of the loop whose body holds it.
_LOOP_PERIOD = 54

_WHERE = "pulse.round_period"


def _innermost_for(instrs: Any, index: int) -> int | None:
    """The header of the innermost ``for`` whose body holds *index*."""
    for at in range(index - 1, -1, -1):
        op, arg = instrs[at]
        if op is FOR_ITER and arg[0] > index:
            return at
    return None


def _tracing_calls(tracer: Any) -> tuple[FrameType | None, FrameType | None]:
    """The calls on the stack of *tracer*'s loop over the instructions it
    traces, and of what keeps the loop nearest it rolled (``_roll``, or
    ``_loop_entries.roll``)."""
    traced: FrameType | None = None
    rolled: FrameType | None = None
    call: FrameType | None = sys._getframe(2)
    while call is not None:
        name = call.f_code.co_name
        if traced is None and name == "_loop" and call.f_locals.get("self") is tracer:
            traced = call
        if name == "_roll" or (
            name == "roll" and call.f_code.co_filename.endswith("_loop_entries.py")
        ):
            rolled = call
            break
        call = call.f_back
    return traced, rolled


def traced_round_period(tracer: Any, args: list[Any]) -> tuple[Any, ...]:
    """``round_period(duration)`` in a kernel: the period of the loop whose
    body it is written in, recorded for the loop. Refused where it states no
    one loop's period."""
    from ._durations import cycles
    from .ir_builder import is_symbolic

    if len(args) != 1:
        raise CompilationError(
            f"{_WHERE}() takes one duration, the loop's period; got {len(args)} arguments",
            code="wrong_argument",
        )
    builder = tracer.b
    regions: list[dict[str, Any]] = getattr(builder, "_regions", None) or []
    traced, rolled = _tracing_calls(tracer)
    prog = traced.f_locals["prog"] if traced is not None else None
    pc = traced.f_locals.get("pc") if traced is not None else None
    header = _innermost_for(prog.instrs, pc) if prog is not None and isinstance(pc, int) else None
    opener = None
    if rolled is not None:
        opener = rolled.f_locals.get("self", rolled.f_locals.get("emitter"))
    kept = (
        regions
        and rolled is not None
        and (opener is not tracer or header == rolled.f_locals.get("for_idx"))
    )
    if not kept:
        raise CompilationError(
            f"{_WHERE}() states the period of the for loop it is written in, and it is "
            "not in a loop kept as a loop: a short loop (see unroll_threshold), or one "
            "whose rounds differ, is written out round by round; give the kernel "
            "unroll_threshold=0, or write it in the body of a loop it keeps",
            code="unsupported_construct",
        )
    if "if" in regions[-1]:
        raise CompilationError(
            f"{_WHERE}() states the period of the loop it is in and cannot depend on a "
            "condition; write it in the loop's body",
            code="unsupported_construct",
        )
    if opener is not tracer:
        called = prog.code.co_name if prog is not None else "a function"
        raise CompilationError(
            f"{_WHERE}() states the period of the loop it is written in; write it in the "
            f"loop's body, not in {called}, which the loop calls",
            code="unsupported_construct",
        )
    (duration,) = args
    if is_symbolic(duration):
        raise CompilationError(
            f"{_WHERE}() needs a period known while the kernel compiles",
            code="invalid_duration",
        )
    period = cycles(_WHERE, "period", duration, True, "pulse.round_period({})", builder.clock_ghz)
    if isinstance(period, bool) or not isinstance(period, int) or period <= 0:
        raise CompilationError(
            f"{_WHERE}(): a loop's period is a positive number of cycles or a time, "
            f"got {duration!r}",
            code="invalid_duration",
        )
    filename, line = "", 0
    if prog is not None and isinstance(pc, int):
        filename, found, *_ = prog.location(pc)
        line = int(found or 0)
    region = regions[-1]
    if "period" in region:
        raise CompilationError(
            f"{_WHERE}() is written twice in this loop (lines {region['period'][1]} and "
            f"{line}); a loop has one period",
            code="unsupported_construct",
        )
    region["period"] = (period, line)
    builder._record(_LOOP_PERIOD, [period])
    # Where each period is stated, for the error of a loop that cannot keep
    # its period (_schedule_errors).
    stated = builder.__dict__.setdefault("stated_periods", [])
    if (period, filename, line) not in stated:
        stated.append((period, filename, line))
    return ()
