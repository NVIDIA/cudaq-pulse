# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``pulse.round_period``: the period of the loop a kernel writes it in.

Loaded where a program first names it; the tracer then knows the function
(kernel/_round_period.py traces it), and a kernel that never names it traces
as before.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ._units import Time

__all__ = ["round_period"]


def round_period(duration: int | Time) -> None:
    """State the period of the ``for`` loop this is written in: each round of
    the loop starts *duration* after the one before, an int number of program
    cycles or a time (``552 * pulse.ns``) known while the kernel compiles.

    Each op of the loop's body repeats every period. A round may run on while
    the next starts on other lines, as the rounds of a loop that states no
    period do, but no round holds a line longer than the period; each line
    leaves the loop once its last round is done with it, and a line the loop
    does not use is not touched. A period the rounds cannot keep is refused,
    naming the loop. A line's delay moves each of its rounds alike.

    On lines of several controllers, each controller holds its own rounds to
    the period on its own clock, within the controllers' start uncertainty
    of each other; the round boundary is no ``sync``. A ``sync`` in the
    body is held to ``alignment_tolerance_cycles``, and an operation that
    depends on another controller's readout waits for its feedback latency.

    Write it once, anywhere at the top level of the loop's body: not in a
    branch, not in a function or kernel the loop calls, and not twice. The
    loop must be kept as a loop: a short one (its rounds times the calls in
    its body at most ``unroll_threshold``, 8 by default), or one whose rounds
    differ, is written out round by round, and the statement is refused
    there; ``unroll_threshold=0`` keeps every loop that can be kept.

    Example::

        @pulse.kernel(unroll_threshold=0)
        def rounds(q):
            d = get_drive_line(q)
            for _ in range(3):
                pulse.round_period(72)
                drive(d, square(40, 0.25))
    """
    from ._errors import CompilationError

    raise CompilationError(
        "pulse.round_period() states the period of the for loop it is written in, "
        "in the body of a @cudaq_pulse.kernel function",
        code="unsupported_construct",
    )


def _register() -> None:
    """Make round_period an op of the tracer."""
    from .kernel import _emitter

    if not _emitter._PULSE_FUNCTIONS:
        _emitter._load_pulse_functions()
    _emitter._PULSE_FUNCTIONS[round_period] = "round_period"


_register()
