# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Per-kernel scheduling policies.

A kernel declared with ``@kernel(schedule="asap")`` or ``schedule="alap"``
and called from another kernel is traced into a ``pulse.schedule_block``: it
is scheduled on its own with its policy, then placed whole by the policy of
the kernel that calls it. A kernel without ``schedule=`` is inlined into its
caller and scheduled with it.

``compile(k, schedule=...)`` sets the policy of ``k`` only; the kernels it
calls keep theirs. ``compile(k, flatten_schedules=True)`` ignores every
called kernel's policy and schedules the program as one.
"""

from __future__ import annotations

from typing import Any

from .._errors import InvalidTypeError, InvalidValueError, _closest, _hide
from .ir_builder import CompilationError

# pytest leaves this module's lines out of a PulseError's traceback.
__tracebackhide__ = _hide

# Policies a called kernel can be scheduled with on its own.
BLOCK_SCHEDULES = frozenset({"asap", "alap"})
# Resource limits belong to the machine, so they apply to the whole program.
ROOT_ONLY_SCHEDULES = frozenset({"rcp", "alap_rcp"})
DEFAULT_SCHEDULE = "alap"


def validate_kernel_schedule(schedule: str | None) -> str | None:
    """Check a ``@kernel(schedule=...)`` value when the kernel is declared."""
    if schedule is None:
        return schedule
    if not isinstance(schedule, str):
        raise InvalidTypeError(
            "kernel(schedule=) takes a policy name as a str, one of "
            + ", ".join(sorted(BLOCK_SCHEDULES))
            + f", or None to schedule the kernel with its caller; got {type(schedule).__name__} "
            f"{schedule!r}"
        )
    if schedule in BLOCK_SCHEDULES:
        return schedule
    if schedule in ROOT_ONLY_SCHEDULES:
        raise InvalidValueError(
            f"schedule={schedule!r} applies to a whole program, not to one kernel; "
            f"pass it to cudaq_pulse.compile(..., schedule={schedule!r}) instead"
        )
    close = _closest(str(schedule).lower(), BLOCK_SCHEDULES | ROOT_ONLY_SCHEDULES)
    if close in ROOT_ONLY_SCHEDULES:
        hint = (
            f" Did you mean {close!r}? It applies to a whole program; pass it to "
            f"cudaq_pulse.compile(..., schedule={close!r}) instead."
        )
    else:
        hint = f" Did you mean {close!r}?" if close else ""
    raise InvalidValueError(
        f"Unknown kernel schedule {schedule!r}.{hint} Choose from: "
        + ", ".join(sorted(BLOCK_SCHEDULES))
        + ", or None to schedule the kernel with its caller"
    )


def validate_max_duration(cycles: int | None) -> int | None:
    """Check a ``@kernel(max_duration_cycles=...)`` value."""
    if cycles is None:
        return None
    if isinstance(cycles, float):
        from ._durations import float_duration

        raise float_duration(
            "kernel",
            "max_duration_cycles",
            cycles,
            "@pulse.kernel(max_duration_cycles={})",
            cycles_only=True,
        )
    if isinstance(cycles, bool) or not isinstance(cycles, int) or cycles <= 0:
        raise InvalidValueError(
            f"max_duration_cycles must be a whole number of cycles > 0, got {cycles!r}"
        )
    return cycles


def block_budget(kernel: Any, builder: Any) -> int | None:
    """The ``max_duration_cycles`` of called *kernel*, which its block carries.

    Raises ``CompilationError`` when its calls have no length of their own
    to hold to it.
    """
    cycles = getattr(kernel, "max_duration_cycles", None)
    if cycles is None:
        return None
    name = kernel.__name__
    if getattr(kernel, "schedule", None) is None:
        raise CompilationError(
            f"{name}() has max_duration_cycles but no schedule=, so it is scheduled "
            "with its caller and its calls have no length of their own; give it "
            'schedule="asap" or schedule="alap"'
        )
    if not getattr(builder, "schedule_blocks", False):
        raise CompilationError(
            f"flatten_schedules=True schedules {name}() with its caller, so its "
            "max_duration_cycles cannot hold",
            code="schedule_block",
            fix="compile without flatten_schedules",
        )
    return int(cycles)


def root_schedule(own: str | None, schedule: str | None) -> str:
    """The policy for a compiled kernel: ``compile``'s, else its own."""
    if schedule is not None:
        return schedule
    return own or DEFAULT_SCHEDULE


def check_root_schedule(schedule: str, builder: Any) -> None:
    """Reject resource-constrained scheduling of a program with blocks."""
    if schedule in ROOT_ONLY_SCHEDULES and vars(builder).get("kept_exits"):
        from ._loop_exit import refused_schedule

        refused = refused_schedule(schedule, builder)
        if refused is not None:
            raise refused
    if schedule in ROOT_ONLY_SCHEDULES and builder.schedule_block_count:
        raise CompilationError(
            f"schedule={schedule!r} does not support kernels called with their own schedule= yet",
            code="schedule_block",
            fix="remove schedule= from the called kernels, or compile with flatten_schedules=True",
        )
