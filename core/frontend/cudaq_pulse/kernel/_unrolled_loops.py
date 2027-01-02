# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The loops a trace is writing out now, read off the tracer's call
stack: for the error of a trace past its limit, which names the widest of
them and estimates the operations a round makes from how far it is.
Loaded where one is asked for, not by a compile that raises nothing.
"""

from __future__ import annotations

import operator
import sys
import types
from typing import Any

from .._errors import _hide
from . import _bytecode_normalize as bc
from ._bytecode_normalize import FOR_ITER
from ._emitter import PulseIREmitter, _Loop, _Unrolled

# pytest leaves this module's lines out of a PulseError's traceback.
__tracebackhide__ = _hide


# The loops being unrolled now, outermost first, as (loop, trip count
# or None, iterations started, the frames ``pulse_source`` and
# ``pulse_callers`` name for its ``for`` line).
def unrolled_loops() -> list[tuple[Any, int | None, int, list[tuple[bc.DecodedCode, int]]]]:
    code = PulseIREmitter._loop.__code__
    frames: list[tuple[bc.DecodedCode, int, Any]] = []
    frame: types.FrameType | None = sys._getframe(1)
    while frame is not None:
        if frame.f_code is code:
            prog = frame.f_locals["prog"]
            if not frames or frames[-1][0] is not prog:
                frames.append((prog, frame.f_locals["pc"] - 1, frame.f_locals["self"].stack))
        frame = frame.f_back
    found: list[tuple[Any, int | None, int, list[tuple[bc.DecodedCode, int]]]] = []
    for depth in range(len(frames) - 1, -1, -1):
        prog, index, stack = frames[depth]
        # A Region's list also holds the ends of the ifs being traced inside
        # it: its own instructions are its function's, with its own ends.
        own: bc.DecodedCode = prog
        ends: set[int] = set()
        if isinstance(prog, bc.Region):
            own, ends = prog.base, prog.ends()
        headers = [
            i
            for i, (op, arg) in enumerate(own.instrs[:index])
            if op is FOR_ITER and i < index < arg[0] and i not in ends
        ]
        loops = [v for v in stack if type(v) is _Loop or isinstance(v, _Unrolled)]
        if len(loops) != len(headers):
            continue
        callers = [(p, i) for p, i, _ in frames[depth + 1 :]]
        for loop, header in zip(loops, headers, strict=False):
            if isinstance(loop, _Unrolled):
                left = operator.length_hint(loop.it, -1)
                trips = None if left < 0 else loop.count + left
                found.append((loop, trips, loop.count, [(prog, header), *callers]))
            elif loop.rolled is False:
                rng = loop.rng
                past = rng.step - (1 if rng.step > 0 else -1)
                count = max(0, (rng.stop - rng.start + past) // rng.step)
                started = count - operator.length_hint(loop.it)
                found.append((loop, count, started, [(prog, header), *callers]))
    return found


# Of ``unrolled_loops()``, the loop with the most iterations.
def widest(loops: list[Any]) -> Any:
    return max(loops, key=lambda entry: entry[2] if entry[1] is None else entry[1])


def note_unrolled_progress(op_count: int, checks: dict[int, tuple[int, int]]) -> None:
    """Remember how far the widest unrolled loop is, at *op_count* ops; the
    error of a trace past its limit estimates the ops per iteration from it."""
    loops = unrolled_loops()
    if loops:
        loop, _, started, _ = widest(loops)
        checks[id(loop)] = (started, op_count)
