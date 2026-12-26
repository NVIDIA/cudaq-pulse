# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Drives that meet across the rounds of a loop kept as a loop.

Written out, back-to-back square drives of one amplitude fuse into one
(``fuse_pulses``); kept as a loop, a round's last drive and the next round's
first stay two drives. On a controller that needs its operations further
apart than such a drive lasts, the loop is refused where its rounds written
out compile. Where placing it by the limits (rcp or alap_rcp) does not
help either, such a program is built again with ``pulse-fuse-rounds`` after
``pulse-fuse-pulses``: each kept loop whose drives meet closer than a
controller allows (across rounds, or with the drive before or after the
loop) fuses as written out. A program the controller takes, placed by the
limits or not, is never built again, so it compiles as before.
"""

from __future__ import annotations

import contextvars
import dataclasses
import math
from collections.abc import Sequence
from fractions import Fraction
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from ._clocks import ClockPlan
    from ._programs import _Role
    from .compiler import CompileOptions, ScheduledKernel
    from .kernel.ir_builder import CompilationError

# Set while a build placed by the limits (compiler._placed_by_limits) runs:
# a program it refuses is not built again fused there, since the caller
# tries the schedule asked for fused first.
PLACING: contextvars.ContextVar[bool] = contextvars.ContextVar("placing", default=False)


class FusedRounds:
    """The pass of ``CompileOptions.passes`` that a program built again
    runs in place of ``Pass.FUSE_PULSES``: ``pulse-fuse-pulses``, then
    ``pulse-fuse-rounds`` for *spacing* (``spacing()``). One per spacing,
    so options with it compare and hash as other options do, and pickle."""

    __slots__ = ("spacing",)

    def __init__(self, spacing: tuple[int, ...]) -> None:
        self.spacing = spacing

    def __repr__(self) -> str:
        return f"fuse_pulses(rounds_spacing={list(self.spacing)})"

    def __reduce__(self) -> tuple[Any, ...]:
        return (fused_rounds, (self.spacing,))


_MADE: dict[tuple[int, ...], FusedRounds] = {}


def fused_rounds(round_spacing: tuple[int, ...]) -> FusedRounds:
    """The ``FusedRounds`` pass of *round_spacing*, its pipeline in
    ``compiler._PASS_MAP`` (the pipeline cache's key holds the spacing)."""
    made = _MADE.get(round_spacing)
    if made is None:
        from .compiler import _PASS_MAP

        made = FusedRounds(round_spacing)
        # Mapped before it is shared, so any thread that finds it finds it
        # mapped.
        _PASS_MAP[made] = (  # type: ignore[index]
            "pulse-fuse-pulses,pulse-fuse-rounds{spacing=" + ",".join(map(str, round_spacing)) + "}"
        )
        made = _MADE.setdefault(round_spacing, made)
    return made


def spacing(options: CompileOptions, clocks: ClockPlan | None) -> tuple[int, ...]:
    """Per controller of *options*, the distance in program cycles below its
    least spacing that it takes (-1: none), and that least spacing: two
    operations of a line *d* cycles apart are refused where *d* is not the
    one and is below the other, as the controller check refuses them."""
    machine = options.machine
    controllers = (
        (machine.controller,)
        if machine.controller is not None
        else (() if machine._system is None else tuple(machine._system.controllers))
    )
    if clocks is None:
        ratios = [Fraction(1)] * len(controllers)
    elif len(clocks.controllers) == len(controllers):
        ratios = [c.ratio for c in clocks.controllers]
    else:
        # Lines of unknown owner: the slowest clock refuses the most.
        ratios = [min(c.ratio for c in clocks.controllers)] * len(controllers)
    found: list[int] = []
    for controller, ratio in zip(controllers, ratios, strict=True):
        issue = controller.instruction_cycles
        gap = issue + controller.min_idle_cycles
        least = math.ceil(Fraction(gap) / ratio)
        if least <= 1:
            continue
        exact = Fraction(issue) / ratio
        found += [int(exact) if exact.denominator == 1 else -1, least]
    return tuple(found)


def refused_spacing(error: CompilationError) -> bool:
    """Whether the controller check refused two operations of a line for
    being too close (``min_idle_cycles`` among its entries). The texts are
    looked at first, so that an error for other limits reads no entries."""
    from .controller import ControllerLimitError

    if not isinstance(error, ControllerLimitError):
        return False
    violations = error.violations
    texts = violations if isinstance(violations, tuple) else (str(error),)
    if not any(" cycles after the " in text for text in texts):
        return False
    from ._limits import exceeded

    # Not kept on the error: it reads its entries only when asked.
    return any(entry["limit"] == "min_idle_cycles" for entry in exceeded(violations, error.usage))


def keeps_loops(lowered: ScheduledKernel) -> bool:
    """Whether *lowered*'s module keeps a loop as a loop."""
    try:
        return bool(lowered._module.loop_timings())
    except Exception:
        return False


def rebuilt(
    error: CompilationError,
    lowered: ScheduledKernel,
    fn: Any,
    trace_args: Sequence[Any],
    parameters: tuple[str, ...],
    target: Any,
    options: CompileOptions,
    slots: int,
    role: _Role | None,
    max_duration_cycles: int | None,
    clocks: ClockPlan | None,
) -> tuple[ScheduledKernel, Any] | None:
    """The program *error* refuses for operations of a line too close,
    built again with its kept loops' drives fused across rounds where they
    meet that close: with options whose ``Pass.FUSE_PULSES`` is the
    ``FusedRounds`` of the spacing. None when it does not fuse pulses (or
    is built fused already), is placed by the limits, keeps no loop, is
    refused for other limits, or is refused again."""
    from .compiler import Pass, build
    from .kernel.ir_builder import CompilationError

    if (
        Pass.FUSE_PULSES not in options.passes
        or PLACING.get()
        or not keeps_loops(lowered)
        or not refused_spacing(error)
    ):
        return None
    round_spacing = spacing(options, clocks)
    if not round_spacing:
        return None
    fused = fused_rounds(round_spacing)
    passes: Any = tuple(fused if p is Pass.FUSE_PULSES else p for p in options.passes)
    again = dataclasses.replace(options, passes=passes)
    try:
        return build(fn, trace_args, parameters, target, again, slots, role, max_duration_cycles)
    except CompilationError:
        # Refused again: the error is the first build's.
        return None
