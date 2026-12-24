# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Whether the rounds of a loop kept as one body trace alike, by what a
measured if left: a name or a list place on lines of different channels.

After such an if the name holds one line when the measurement is set and
another when it is not; no operation may be written on it. The tracer
traces a kept loop's body once, as its first round, and a round cannot
carry such a value into the next. A name that enters or leaves the loop on
one is traced again unbound (``PulseIREmitter._roll``), as the next round
enters: when the body binds it before reading it, the loop is kept and the
name is not carried. (So is a name the body leaves without a value:
``PulseIREmitter._rebound``, ``left_apart``.) Otherwise the next round would trace
otherwise than the first, and the loop is written out round by round, where
each round is checked as the program writes it. For a name or place on
lines, a loop of more than ``_MOST_WRITTEN_OUT`` rounds is instead kept
with the name carried, which is refused as an if that leaves it so in a
loop always was: its cost does not grow with the rounds. Nothing here is
imported until an if of the trace leaves such a value (``_Lines.differ``),
or a name an if left without a value is read (``one_arm_only``).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from .ir_builder import LINEAR_TYPES, IRValue

if TYPE_CHECKING:
    from ._emitter import PulseIREmitter, StackVal, _Loop, _UndefinedLocalError

# The most rounds of a loop written out for a name or place left on lines
# of different channels.
_MOST_WRITTEN_OUT = 1024


def rounds_alike(
    tracer: PulseIREmitter,
    loop: _Loop,
    delta: dict[str, IRValue],
    entering: dict[str, StackVal],
    unbound: dict[str, StackVal] | None,
    slot_changes: list[tuple[Any, int, IRValue]] | None,
    containers: list[tuple[Any, Any]],
    crossing: list[str],
) -> bool:
    """False, with *crossing* emptied, when a later round of *loop*, whose
    body was traced once, would trace otherwise than the first. A name
    that enters or leaves on lines of different channels is put in
    *crossing*: the body is traced again with it unbound."""
    state = _state(tracer)
    crossed = state.get(loop)
    if crossed == "carried":
        return True
    now = tracer.locals
    if unbound and crossed.__class__ is set:
        for n in crossed:
            if n in unbound and n not in now:
                # Bound in one arm of an if only: the next round's if
                # would join it with what this round left.
                return _written_out(state, loop, crossing)
    if slot_changes:
        copies = {id(obj): copy for obj, copy in containers}
        for obj, i, new in slot_changes:
            for v in (new, copies[id(obj)][i]):
                if v.__class__ is IRValue and v.chan is None and v.vtype in LINEAR_TYPES:
                    return _written_out(state, loop, crossing)
    mixed = None
    for n, v in delta.items():
        old = entering.get(n, v)
        if (
            old is not v
            and old.__class__ is IRValue
            and (v.chan is None or old.chan is None)
            and v.vtype in LINEAR_TYPES
            and old.vtype in LINEAR_TYPES
            and n not in crossing
        ):
            crossing.append(n)
            if mixed is None:
                mixed = crossed if crossed.__class__ is set else set()
                state[loop] = mixed
            mixed.add(n)
    return True


def left_apart(tracer: PulseIREmitter, entering: dict[str, StackVal]) -> list[str]:
    """The names of Python values bound entering a loop whose body left
    them without a value because an if's arms left values it cannot choose
    between (``_settled.apart``): the next round enters without them, and
    the body is traced again with them unbound. Empty unless every name
    the body left without a value is one."""
    from ._settled import _Apart

    one_arm = getattr(tracer, "_one_arm", None)
    now = tracer.locals
    gone = [n for n in entering if n not in now]
    if one_arm and gone:
        for n in gone:
            where = one_arm.get(n)
            if where is None or where[0].__class__ is not _Apart:
                return []
        return gone
    return []


def as_carried(
    tracer: PulseIREmitter,
    loop: _Loop,
    unbound: dict[str, StackVal] | None,
    crossing: list[str],
) -> dict[str, StackVal] | None:
    """For a loop that is not kept, too long to write out, whose rounds
    would differ by a name or place on lines: the names to leave unbound
    when it is traced again, with those names and places carried; else
    None. That is so where its first trace found it so, or where a trace
    with such names unbound failed (it read one before binding it) and has
    no other names to trace again."""
    state = _state(tracer)
    crossed = state.get(loop)
    if crossed.__class__ is set and not crossing and unbound:
        if any(n in unbound for n in crossed):
            _written_out(state, loop, crossing)
            crossed = state.get(loop)
    if crossed != "long":
        return None
    carried = state.get((loop,), ())
    state[loop] = "carried"
    return {n: v for n, v in (unbound or {}).items() if n not in carried}


def _written_out(state: dict[Any, Any], loop: _Loop, crossing: list[str]) -> bool:
    crossing.clear()
    if len(loop.rng) > _MOST_WRITTEN_OUT:
        crossed = state.get(loop)
        state[(loop,)] = crossed if crossed.__class__ is set else ()
        state[loop] = "long"
    return False


# By loop, what this module found of its rounds: the names it traces again
# unbound, "long", or "carried"; on the tracer from the first look on.
def _state(tracer: PulseIREmitter) -> dict[Any, Any]:
    try:
        state: dict[Any, Any] = getattr(tracer, "_round_joins")  # noqa: B009
    except AttributeError:
        state = {}
        setattr(tracer, "_round_joins", state)  # noqa: B010
    return state


def one_arm_only(name: str, where: tuple[Any, int]) -> _UndefinedLocalError:
    """The error for reading *name*, which a measurement-conditioned if
    (*where*: its function's code and its branch) bound in one arm only, or
    whose arms left it values the if cannot choose between (*where* holds
    a ``_settled._Apart``: its error is raised here)."""
    from ._emitter import _UndefinedLocalError

    prog, index = where
    line = prog.location(index)[1]
    return _UndefinedLocalError(
        name,
        f"{name!r} is assigned in only one arm of the measurement-conditioned if "
        f"at line {line} and has no value before it, so it has no value after the "
        "if when the other arm runs; assign it in both arms, or before the if",
    )
