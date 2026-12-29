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

import struct
import sys
from contextvars import ContextVar
from types import FrameType
from typing import Any

from .._errors import CompilationError, _hide
from ._bytecode_normalize import FOR_ITER

# pytest leaves this module's lines out of a PulseError's traceback.
__tracebackhide__ = _hide

__all__: list[str] = []

# OpCodes
# [period, kernel line, length of the kernel's file name in bytes, the name's
# bytes eight to a word]: the period, in program cycles, of the loop whose
# body holds it, and the line that states it (0 and no name: none known).
# BEGIN GENERATED packed-schema
_LOOP_PERIOD = 54
# END

_WHERE = "pulse.round_period"
_WORD = struct.Struct("=q")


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


#: While a refused period is searched, in the build that searches it only:
#: the period of each loop to build with instead of the one it states, by
#: (file, line) of its round_period. Other builds, in other threads or
#: contexts, see none.
_PERIODS: ContextVar[dict[Any, Any] | None] = ContextVar(
    "cudaq_pulse_searched_periods", default=None
)
#: The key of _PERIODS under which a search counts the loops each kernel
#: line states, by (file, line).
SEEN = "seen"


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
    # A period refused is searched for the least the loop takes
    # (_schedule_errors.with_least_periods): the program is built again with
    # other periods of the loops it names, by their kernel lines.
    searched = _PERIODS.get()
    if searched:
        period = searched.get((filename, line), period)
        # The loops of this trace by line; a build traced again (placed by
        # the limits) counts its loops once.
        traced_here = searched[SEEN].setdefault((filename, line), {})
        traced_here[id(builder)] = traced_here.get(id(builder), 0) + 1
    region = regions[-1]
    if "period" in region:
        raise CompilationError(
            f"{_WHERE}() is written twice in this loop (lines {region['period'][1]} and "
            f"{line}); a loop has one period",
            code="unsupported_construct",
        )
    region["period"] = (period, line)
    # The kernel line becomes the loop's place, which the schedule's errors
    # and the timing report name.
    encoded = filename.encode("utf-8") if line else b""
    padded = encoded + b"\0" * (-len(encoded) % 8)
    words = [_WORD.unpack(padded[i : i + 8])[0] for i in range(0, len(padded), 8)]
    builder._record(_LOOP_PERIOD, [period, line, len(encoded), *words])
    return ()
