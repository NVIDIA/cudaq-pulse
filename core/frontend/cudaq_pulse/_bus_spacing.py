# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Spacing the updates of update buses (``Controller.space_updates``): the
scheduled module scheduled again with the update that clashes first held
back on its line, as little as it must, until no update clashes. The
scheduler moves what follows it and keeps every other constraint; the
controller checks then run on the result. A late schedule (``alap``,
``alap_rcp``) places a program from its end, where a pulse held back stays
where it is; a program that does not settle this way under one is spaced
from its end instead, the pulse of the earlier of two clashing updates
moved ahead by a wait that places it and is removed once the module is
scheduled. Only a compile for a controller that asks for spacing loads
this."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

from ._errors import _hide
from .controller import _AMPLITUDES, _PARAMETERS, _bus_clashes
from .kernel.ir_builder import CompilationError

# pytest leaves this module's lines out of a PulseError's traceback.
__tracebackhide__ = _hide

if TYPE_CHECKING:
    from ._device import QuantumSystem
    from ._system import Controller

# The reschedules spacing makes at most before it gives up.
MAX_ROUNDS = 256
# The schedules that place a program from its end.
_LATE = ("alap", "alap_rcp")


def spaced(
    module: Any,
    controllers: Sequence[Controller],
    target: QuantumSystem,
    schedule_args: Sequence[Any],
    checked_per_call: Any = None,
) -> Any:
    """*module*, scheduled, with the updates on the buses of *controllers*
    spaced (``_held_back``). Under a late schedule a program that cannot be
    spaced by holding updates back is spaced from its end (``_from_the_end``),
    unless a call or a simulation schedules it again unchecked (a program of
    calls of definitions keeps the moves, ``_keeps_moves``, and is spaced
    from its end too); one that neither way settles raises the error of the
    first. *checked_per_call* is true
    when each call of the program is checked against the controller limits
    (it has a float wait length). *module* is never one spacing returned: compiling
    again for other line delays spaces again the module from before
    spacing (``compiler.with_line_delays``)."""
    try:
        return _held_back(module, controllers, target, schedule_args)
    except CompilationError as error:
        if schedule_args[0] not in _LATE:
            raise
        if _scheduled_again(module, checked_per_call) and not _keeps_moves(module):
            if "classical.submit" in module.print():
                raise
            # A call of the program schedules it again from its ops, which
            # would lose the waits that spacing from the end places.
            raise CompilationError(
                f"{error}. Under {schedule_args[0]!r} a program that takes values or qudits when "
                "called (a float argument of the kernel, a number a call of a definition names, "
                "or a qudit bound at each call) is spaced "
                "only by holding updates back, which does not settle here; compile it with "
                "schedule='asap' or 'rcp', or space the updates with waits or syncs",
                code="limit_exceeded",
            ) from None
        found = _from_the_end(module, controllers, target, schedule_args)
        if found is None:
            raise
        return found


def _scheduled_again(module: Any, checked_per_call: Any) -> bool:
    """Whether a later step schedules *module* again from its ops with no
    check of what it places: the simulation of its classical calls, or a
    call, when ``main`` takes arguments (values or qudits). That schedule
    would not keep the moves of ``_from_the_end``, whose waits only the
    schedule that spaced the module holds. A program whose calls are each
    checked (a float wait length) is spaced from its end: a call whose
    schedule clashes on a bus is refused where it is made."""
    text = module.print()
    if "classical.submit" in text:
        return True
    return not checked_per_call and "func.func @main()" not in text


def _keeps_moves(module: Any) -> bool:
    """Whether a later schedule of *module* keeps the moves of
    ``_from_the_end``: a program of calls of definitions is scheduled again
    from the module its calls are written out of, which keeps the waits
    that place them (``PulseModule.with_holds``). Not one that also
    simulates its classical calls."""
    return bool(module.keeps_calls()) and "classical.submit" not in module.print()


def _bus_cycles(controllers: Sequence[Controller], clock: float) -> list[list[int]]:
    """Each bus's cycles in program cycles, rounded up."""
    return [
        [
            math.ceil(bus.cycles_per_update * clock / (c.clock_ghz or clock) - 1e-9)
            for bus in c.update_buses
        ]
        for c in controllers
    ]


def _from_the_end(
    module: Any,
    controllers: Sequence[Controller],
    target: QuantumSystem,
    schedule_args: Sequence[Any],
) -> Any:
    """*module* under a late schedule with its updates spaced from the end
    of the program, or ``None`` when that does not settle: each round takes
    the last clash, and of clashes at one cycle the first found. When a
    pulse plays its later update, which a late schedule keeps where it is,
    the earlier one moves: ahead by the difference when a pulse plays it (a
    wait on its line after it, which ``PulseModule.with_holds`` removes once
    the module is scheduled, places it and what precedes it), and back to
    ``cycles_per_update`` after the later one when no pulse does. A later
    update that no pulse plays is held back, as in ``_held_back``."""
    clock = target.clock_ghz
    cycles = _bus_cycles(controllers, clock)
    holds: dict[int, int] = {}
    for _ in range(MAX_ROUNDS):
        current = module.with_holds(holds, *schedule_args)
        ids: list[int] = []
        lines, events, _ = current.controller_program(
            _PARAMETERS, _AMPLITUDES, False, exportable=False, ids=ids
        )
        final = None
        for controller, bus_cycles in zip(controllers, cycles, strict=True):
            for index, previous, event, gap in _bus_clashes(
                target, events, controller, lines, clock, None, bus_cycles
            ):
                if final is None or event["start_cycles"] > final[0]["start_cycles"]:
                    final = (event, previous, gap, bus_cycles[index] - gap)
        if final is None:
            return current
        event, previous, gap, need = final
        if event["kind"] == "frame_update":
            op, by = ids[event["index"]], need
        elif previous["kind"] == "frame_update":
            op, by = ids[previous["index"]], need + 2 * gap
        else:
            op, by = ids[previous["index"]], -need
        if op < 0:
            return None
        # Two updates of one call, which moves whole: moving one moves the
        # other, so no number of rounds spaces them.
        if _one_call(current.held_calls(), op, ids[event["index"]], current.written_in_place()):
            return None
        holds[op] = holds.get(op, 0) + by
    return None


def _one_call(spans: Sequence[int], op: int, other: int, apart: Sequence[int] = ()) -> bool:
    """Whether ops *op* and *other*, two of them, are in one call that
    ``with_holds`` held back whole (*spans*: each call's first op and count;
    *apart*: the numbers of a call's changes written in place, each held
    on its own)."""
    if op == other or op in apart or other in apart:
        return False
    for index in range(0, len(spans), 2):
        first, count = spans[index], spans[index + 1]
        if first <= op < first + count:
            return first <= other < first + count
    return False


def _earliest(events: Sequence[Any], ids: Sequence[int], op: int) -> int | None:
    """The earliest start of op *op* among *events* (``ids``: each event's
    op number), or ``None`` when it has none."""
    starts = [e["start_cycles"] for e in events if ids[e["index"]] == op]
    return min(starts) if starts else None


def _held_back(
    module: Any,
    controllers: Sequence[Controller],
    target: QuantumSystem,
    schedule_args: Sequence[Any],
) -> Any:
    """*module*, scheduled, with the updates on the buses of *controllers*
    spaced: each round schedules its module before scheduling again with
    each op held back as it says (``PulseModule.with_holds``), finds the
    earliest update that starts less than its bus's ``cycles_per_update``
    after the one before it, and holds that op back by the difference, in
    program cycles; an op in a loop is held back in every iteration. A hold
    moves what follows the op on its line, through syncs as the scheduler
    places them, and can change which later pulses are updates (a retuned
    tone gains phase over the delay), so each round checks the whole
    program again. A hold that leaves its op where it was (its lines idle
    longer than the hold before what else starts it) is doubled until the
    op moves (under asap and rcp), then taken back to the start the op
    needs. *module* itself when nothing clashes; a ``CompilationError`` when
    an update cannot move, moves with the update before it (a call is held
    back whole, its pulses kept at their places in it), or the rounds do not
    settle."""
    clock = target.clock_ghz
    cycles = _bus_cycles(controllers, clock)
    holds: dict[int, int] = {}
    last: tuple[int, int, int, int] | None = None
    # An op whose hold left it where it was: its number, its earliest start
    # then, the start its update needs, and the hold added since.
    stuck: tuple[int, int, int, int] | None = None
    early = schedule_args[0] not in _LATE
    for _ in range(MAX_ROUNDS):
        # Scheduled again from the same module, with its ops numbered.
        current = module.with_holds(holds, *schedule_args)
        ids: list[int] = []
        lines, events, _ = current.controller_program(
            _PARAMETERS, _AMPLITUDES, False, exportable=False, ids=ids
        )
        if stuck is not None:
            held, before_start, wanted, _added = stuck
            now = _earliest(events, ids, held)
            if now is not None and now > before_start:
                # Moved at last: by as much as its hold passed the slack of
                # its lines, which the doubling overshoots. Back to the start
                # it needs, and checked again.
                stuck = None
                if now > wanted:
                    holds[held] -= now - wanted
                    continue
        first = None
        for controller, bus_cycles in zip(controllers, cycles, strict=True):
            for index, previous, event, gap in _bus_clashes(
                target, events, controller, lines, clock, None, bus_cycles
            ):
                if first is None or event["start_cycles"] < first[1]["start_cycles"]:
                    first = (index, event, bus_cycles[index] - gap, previous)
        if first is None:
            return current if holds else module
        index, event, need, previous = first
        op = ids[event["index"]]
        start, gap = event["start_cycles"], event["start_cycles"] - previous["start_cycles"]
        before = ids[previous["index"]]
        if last is not None and last[:2] == (op, start) and op >= 0 and early:
            # The hold left it where it was: something other than its lines
            # starts it (a wait of run-time length, the outcome an arm waits
            # for, a tone), with its lines idle longer than the hold. Held
            # back more, twice as much each round, until it moves; a hold of
            # its start plus *need* moves it if its lines can place it. A
            # late schedule keeps a held op where it is and is spaced from
            # its end instead (``spaced``).
            if stuck is None or stuck[0] != op:
                earliest = _earliest(events, ids, op)
                first_start = start if earliest is None else earliest
                stuck = (op, first_start, first_start + need, 0)
            added = min(stuck[3] + max(need, stuck[3]), start + need)
            if added > stuck[3]:
                holds[op] += added - stuck[3]
                stuck = stuck[:3] + (added,)
                continue
        if op < 0 or (last is not None and last[:2] == (op, start)):
            raise CompilationError(
                f"Controller.space_updates: the {event['kind']} on line {event['line']} at "
                f"{start} cannot be held back to space update bus {index}, "
                f"{need} cycles after the {previous['kind']} on line {previous['line']} at "
                f"{previous['start_cycles']}; space them with a wait or a sync",
                code="limit_exceeded",
            )
        # Held back, it took the update before it along, both in one call
        # held back whole: holding it again would not space them.
        if (
            last is not None
            and last == (op, last[1], gap, before)
            and _one_call(current.held_calls(), op, before, current.written_in_place())
        ):
            raise CompilationError(
                f"Controller.space_updates: spacing the updates of the update buses did not "
                f"settle: the {event['kind']} on line {event['line']} at {start}, held back "
                f"to space update bus {index}, moves with the {previous['kind']} on line "
                f"{previous['line']} {gap} cycles before it (one call holds both); space them "
                f"with a wait or a sync",
                code="limit_exceeded",
            )
        last = (op, start, gap, before)
        holds[op] = holds.get(op, 0) + need
    raise CompilationError(
        f"Controller.space_updates: spacing the updates of the update buses did not settle "
        f"after {MAX_ROUNDS} reschedules; space some with waits or syncs",
        code="limit_exceeded",
    )
