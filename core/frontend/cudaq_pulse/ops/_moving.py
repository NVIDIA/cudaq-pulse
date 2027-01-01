# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``get_move_line`` and ``move``, operations of the kernel language that
``cudaq_pulse.ops`` gives from this module, loaded at their first use: a
program that moves no qudit loads none of it. Loading it makes the tracer
know the two functions by identity, as it knows the other operations, so
that a kernel may import them by name.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

from .._errors import _hide
from . import Numeric, _require_context

# pytest leaves this module's lines out of a PulseError's traceback.
__tracebackhide__ = _hide

if TYPE_CHECKING:
    from . import Line

__all__ = ["get_move_line", "move"]


def get_move_line(*, line: str | None = None) -> Line:
    """A move line of the control system the kernel is compiled for
    (``Controller(move_lines=[...])``): its only one, or the one named
    *line*. Like a qudit's line, it is one line for the whole program:
    ``move`` carries qudits on it, and ``sync`` and ``wait`` take it.

    Example::

        @pulse.kernel
        def park(atom, duration: int):
            tweezers = get_move_line()
            move(tweezers, atom, to=4, duration=duration)

    Args:
        line: The name of the ``MoveLine``, when the control system has
            several.
    """
    return _require_context("get_move_line")


def move(
    line: Line, *qudits: Any, to: int | Sequence[int], duration: Numeric | None = None
) -> None:
    """Carry *qudits* on the move line *line* from the sites they sit at to
    the sites *to*, one per qudit in their order, as one operation.

    The compiler follows where each qudit sits through the program, in the
    order it is written: from the quantum system's sites and each qudit's
    starting site, through every move before this one (in loops, and in the
    arms of measured ifs, whose paths it follows one by one). A site holds
    one qudit: a qudit that does not move in the same statement may not sit
    at a site in *to*. A loop kept as one body begins each round where the
    first round begins; one whose rounds end elsewhere is written out.

    The move lasts the line's ``shortest_ns`` for it, rounded up to a whole
    cycle, unless *duration* gives a longer one; a shorter one is a
    ``ControllerLimitError``, as is a move the line's own rules refuse.
    After scheduling, the compiler checks that nothing reaches a qudit while
    it is carried (``sync`` the line that reaches it after the move line),
    that a site holds one qudit at a time, and that the moves of one qudit
    run in the order they are written. A wait whose length a float argument
    gives is checked so for each call's values, when the call schedules the
    program again.

    A backend reads the moves through the walk of the scheduled program, which
    lists each move line and each move (its qudits, the sites they leave and
    reach, its start and length) for a backend that says it plays move lines
    (``move_lines = True``); the walk refuses the program to any other backend,
    and the exports (``export_to_controller``, ``export_to_emulator``) refuse
    it. ``cudaq_pulse.simulate`` treats a move as ideal: the carried qudits'
    states do not change while they move, and time passes; a program that
    ends with a move is simulated to that move's end. A program that moves
    qudits may not also hold a coupling line yet.

    Example::

        @pulse.kernel
        def park_pair(a, b, duration: int):
            tweezers = get_move_line()
            move(tweezers, a, b, to=(4, 5), duration=duration)

    Args:
        line: A move line from ``get_move_line()``.
        qudits: The qudits it carries.
        to: The site each is carried to: indices of the quantum system's
            sites, known when the kernel is traced.
        duration: Its length, an int number of cycles or a time; by default
            the line's shortest for this move.
    """
    _require_context("move")


def _known() -> None:
    from ..kernel import _emitter

    if not _emitter._PULSE_FUNCTIONS:
        _emitter._load_pulse_functions()
    _emitter._PULSE_FUNCTIONS.update({get_move_line: "get_move_line", move: "move"})


_known()
