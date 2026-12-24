# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A wait whose length is an answer of a classical call: where a program's
timing can move while it runs. Its record carries the kernel line it was
traced at. Loaded when the tracer meets the first such wait, so a program
without one never loads it."""

import sys
from types import CodeType
from typing import Any

from .._errors import _hide
from ._emitter import PulseIREmitter
from .packed_ir_builder import _VARIABLE_WAIT, _header

# pytest leaves this module's lines out of a PulseError's traceback.
__tracebackhide__ = _hide

# The header of the record of a wait whose length is computed while the
# program runs.
_WAIT = _header(_VARIABLE_WAIT, 6)
# The code of the tracer's loop: its frames are the kernels being traced.
_LOOP = PulseIREmitter._loop.__code__


class _SitedRoutes(list[tuple[int, int, str | None]]):
    """The routes of a program's calls (``PackedIRBuilder.routes``) of a
    program whose timing can move: ``sites`` is its ``break_sites``. The
    table leaves the trace with the routes, which a compiled program
    keeps: a program without such a line carries a plain list and nothing
    more."""

    sites: dict[tuple[str, int], int]


def put_wait(
    builder: Any,
    line: int,
    result: int,
    cycles: int,
    lowest: int,
    highest: int,
    grid: int | None,
    loop: CodeType = _LOOP,
) -> None:
    """Write the record of a wait whose length is an answer for *builder*'s
    ``_variable_wait``: the record every variable wait writes, its last word
    2 + the index of its kernel line in ``builder.break_sites`` ((file,
    line) to index, made at the first such line), or 1 outside a trace. A
    line traced again, as an unrolled loop's is, has one index: the wait's
    op carries it as ``pulse.break_line``. Where the lines move in
    timesteps of *grid* cycles, the length is rounded up to a whole one."""
    if grid is not None and grid > 1:
        from ._rounding import whole_timesteps

        cycles = whole_timesteps(builder, cycles, grid)
    # The innermost kernel frame, which tracing_frames() names first: the
    # frames above it are not walked, and the locals of one frame are read,
    # once. This function and _variable_wait are not it, so the walk starts
    # at the caller of _variable_wait.
    frame = sys._getframe(2)
    try:
        while frame.f_code is not loop:
            frame = frame.f_back  # type: ignore[assignment]
    except AttributeError:
        site = 1
    else:
        traced = frame.f_locals
        prog = traced["prog"]
        position = prog.positions[traced["pc"] - 1]
        sites: dict[tuple[str, int], int] | None = getattr(builder, "break_sites", None)
        if sites is None:
            sites = builder.break_sites = {}
            routes = builder.routes = _SitedRoutes(builder.routes or ())
            routes.sites = sites
        site = 2 + sites.setdefault(
            (prog.code.co_filename, (position and position.lineno) or 0), len(sites)
        )
    builder._put((_WAIT, line, result, cycles, lowest, highest, site))
