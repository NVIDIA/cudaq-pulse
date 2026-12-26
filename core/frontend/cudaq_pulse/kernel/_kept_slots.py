# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A list place a loop kept as one body leaves on the line of another
channel than the one it entered on.

A loop carries a line from one round to the next as a value of its
channel: a place that enters on one channel and leaves on another cannot
be carried. The next rounds enter with the place on the channel the round
before left it on, so the body is traced again so (``PulseIREmitter._roll``,
``entered``): where that trace makes the same operations and leaves the
same values as the first, the first round did not read what the place held
entering it, and the loop is kept, the place carried on its new channel.
Otherwise the first round differs from the next, and the loop is written
out round by round, as a name that enters on one channel and is read
before the body binds it to another is. Nothing here is imported until a
kept loop's body changes a list, or it or an arm changes an entry of
another container (``same_lines``).
"""

from __future__ import annotations

import sys
from collections.abc import Iterable
from itertools import compress, count
from typing import TYPE_CHECKING, Any

from .._errors import _hide
from ._emitter import (
    _IS_NOT,
    _container_unchanged,
    _NotRollableError,
    _slot_changes,
)
from .ir_builder import LINEAR_TYPES, IRValue

if TYPE_CHECKING:
    from ._emitter import PulseIREmitter

# pytest leaves this module's lines out of a PulseError's traceback.
__tracebackhide__ = _hide


class CrossingError(_NotRollableError):
    """A list place the body left on another channel than it entered on
    (``crossed``): the trace is undone, and ``entered`` sees what it left
    first."""

    def __init__(self) -> None:
        super().__init__()
        self.entered = _seen


def left_places(
    tracer: PulseIREmitter,
    containers: list[tuple[Any, Any]],
    entered: _Entered | None,
    checkpoint: tuple[Any, ...],
) -> list[tuple[Any, int, IRValue]] | None:
    """``_slot_changes`` of a kept loop's body that changed a list, or of
    its trace again (``entered``): raises ``CrossingError`` at a list
    place it left on another channel than it entered on (``crossed``).
    A body that changed no list leaves no place so: an operation on a
    line leaves it on the line's channel."""
    if entered is not None:
        return entered.changes(tracer, containers, checkpoint)
    changes: list[tuple[Any, int, IRValue]] = []
    for obj, copy in containers:
        if len(obj) != len(copy):
            return None
        if not isinstance(obj, list):
            if not _container_unchanged(obj, copy):
                return None
            continue
        if obj.__class__ is not list:
            # A list subclass's places cross as a list's do.
            first = len(changes)
            if not _subclass_slot_changes(obj, copy, changes):
                return None
            for _, i, new in changes[first:]:
                if new.chan is not copy[i].chan:
                    crossed(tracer, obj, new, copy[i])
            continue
        for i in compress(count(), map(_IS_NOT, obj, copy)):
            new = obj[i]
            old = copy[i]
            if not (
                isinstance(new, IRValue)
                and isinstance(old, IRValue)
                and new.vtype == old.vtype
                and new.vtype in LINEAR_TYPES
            ):
                return None
            if new.chan is not old.chan:
                crossed(tracer, obj, new, old)
            changes.append((obj, i, new))
    return changes


def crossed(tracer: PulseIREmitter, obj: list[Any], new: IRValue, old: IRValue) -> None:
    """Raise ``CrossingError`` where a list place a kept loop's body left
    holds *new*, a line of another channel than *old*, which it held
    entering the loop (``_slot_changes``), and the next round can read the
    list *obj*: a name of the body's function holds it, or a list, tuple or
    dict a name holds. Where the body bound its names elsewhere, the next
    round reads none of its places."""
    if new.chan is None or old.chan is None:
        return
    for v in tracer.locals.values():
        if v is obj:
            raise CrossingError
        cls = v.__class__
        if cls is dict:
            v = v.values()
        elif cls is not list and cls is not tuple:
            continue
        for item in v:
            if item is obj:
                raise CrossingError


def old_entering(
    changes: list[tuple[Any, int, IRValue]],
    originals: dict[int, Any],
    entering: Any,
) -> bool:
    """After a kept loop's body that changed a list, ``same_channel``
    where a list place it changed entered on an old value of its channel;
    whether any change is left."""
    before = {id(cell): value for cell, value in entering}
    for obj, i, new in changes:
        chan = new.chan
        old = originals[id(obj)][i]
        if (
            chan is not None
            and old.chan is chan
            and (new is old or before.get(id(chan), old) is not old)
        ):
            # (A place left on an old value of the channel it entered on,
            # which names the value it entered with, is no change.)
            return same_channel(changes, originals, entering)
    return True


def same_channel(
    changes: list[tuple[Any, int, IRValue]],
    originals: dict[int, Any],
    entering: Any,
) -> bool:
    """After a kept loop's body, a list place that entered on an old value
    of a channel (a line read into the list before an operation on it) and
    leaves on the same channel holds the channel's value: it enters with
    the channel's value entering the loop, and is no change where the body
    left the channel as it entered. *changes* loses those places; whether
    any change is left."""
    before = {id(cell): value for cell, value in entering}
    kept = []
    for obj, i, new in changes:
        chan = new.chan
        copy = originals[id(obj)]
        old = copy[i]
        if chan is not None and old.__class__ is IRValue and old.chan is chan:
            if chan.value is not new:
                new = chan.value
            entry = before.get(id(chan))
            if entry is not None:
                copy[i] = entry
                old = entry
            if new is old:
                list.__setitem__(obj, i, new)
                continue
        kept.append((obj, i, new))
    changes[:] = kept
    return bool(kept)


def same_lines(held: Iterable[Any], before: Iterable[Any]) -> bool:
    """Whether each entry of *held* is the one of *before* in its place, or
    another value of the same line or tone (``_container_unchanged``): an
    operation on either uses the line's value then, so the place names
    what it did."""
    return all(
        a is b
        or (
            a.__class__ is IRValue
            and b.__class__ is IRValue
            and a.chan is not None
            and a.chan is b.chan
        )
        for a, b in zip(held, before, strict=False)
    )


# ``_slot_changes`` of a list subclass, read as list's own methods read
# it, not as the subclass iterates: False for any change but a linear
# value replaced.
def _subclass_slot_changes(obj: list[Any], copy: list[Any], changes: list[Any]) -> bool:
    for i, (new, old) in enumerate(zip(list.__iter__(obj), copy, strict=False)):
        if new is old:
            continue
        if not (
            isinstance(new, IRValue)
            and isinstance(old, IRValue)
            and new.vtype == old.vtype
            and new.vtype in LINEAR_TYPES
        ):
            return False
        changes.append((obj, i, new))
    return True


def _seen(
    tracer: PulseIREmitter,
    checkpoint: tuple[Any, ...],
    containers: list[tuple[Any, Any]],
    entering: Any,
) -> Any:
    """What the trace that left a place on another channel left, for the
    trace again (``_Entered``); False where a place left so is on a channel
    the loop did not enter with."""
    before = {id(cell): value for cell, value in entering}
    places = []
    for obj, copy in containers:
        if not isinstance(obj, list) or len(obj) != len(copy):
            continue
        for i, (new, old) in enumerate(zip(list.__iter__(obj), copy, strict=True)):
            if (
                new is not old
                and new.__class__ is IRValue
                and old.__class__ is IRValue
                and new.chan is not None
                and old.chan is not None
                and new.chan is not old.chan
            ):
                now = before.get(id(new.chan))
                if now is None:
                    return _hoist(tracer, checkpoint)
                places.append((obj, i, old, now))
    entered = _Entered(places, _left(tracer, checkpoint, containers))
    roll = sys._getframe(1).f_locals
    var = roll["var"]
    names = tracer.locals
    for n, v in roll["saved_locals"].items():
        if n != var and not _alike(v, names.get(n, _Entered)):
            # The trace again enters with this name as the first round
            # did, not as the next does: what it raises the program may
            # not.
            entered.own = False
            break
    return entered


def _alike(old: Any, new: Any) -> bool:
    """Whether a name that held *old* entering the body and *new* leaving
    it enters the next round as it entered the first: the same value, or
    a line of the same channel."""
    if old is new:
        return True
    if old.__class__ is IRValue and new.__class__ is IRValue:
        return old.chan is not None and old.chan is new.chan
    return bool(_value(old) == _value(new))


def _hoist(tracer: PulseIREmitter, checkpoint: tuple[Any, ...]) -> bool:
    """Whether the roll that called ``_seen`` traces the body again with
    the channels it acquired acquired before the loop, as a body that
    acquired them and left no place on another channel is
    (``PulseIREmitter._roll``): the place is looked at again then."""
    roll = sys._getframe(2).f_locals
    acquired = roll["acquired"]
    if roll["hoisted"] or tracer._acquired[0] == acquired:
        return False
    log, mark, first = roll["log"], roll["mark"], checkpoint[1]
    return len(log) - mark == tracer._acquired[0] - acquired and all(
        q.vid < first for _, q in log[mark:]
    )


class _Entered:
    """The places a trace left on other channels: ``(list, index, value
    entering, value of the new channel entering)``, and what that trace
    left (``_left``). ``own``: whether the names enter the trace again as
    they enter the next round, so what it raises the program raises."""

    __slots__ = ("places", "left", "roll", "own")

    def __init__(self, places: list[tuple[Any, int, IRValue, IRValue]], left: Any) -> None:
        self.places = places
        self.left = left
        self.roll: Any = None
        self.own = True

    def again(self, tracer: PulseIREmitter, *roll: Any) -> bool:
        """``tracer._roll(*roll)``, with each place entering on its new
        channel's value."""
        for obj, i, _, now in self.places:
            list.__setitem__(obj, i, now)
        self.roll = roll
        call: Any = tracer._roll
        kept: bool = call(*roll, self)
        return kept

    def changes(
        self,
        tracer: PulseIREmitter,
        containers: list[tuple[Any, Any]],
        checkpoint: tuple[Any, ...],
    ) -> list[tuple[Any, int, IRValue]] | None:
        """``_slot_changes`` of the trace again, where it made the same
        operations and left the same values as the first: the first round
        did not read what the places held entering the loop. Otherwise the
        rounds differ, and the loop is written out or refused."""
        if _left(tracer, checkpoint, containers) == self.left:
            return _slot_changes(containers)
        self.failed(tracer)
        return None

    def failed(self, tracer: PulseIREmitter, error: BaseException | None = None) -> None:
        """The rounds after the first differ from it: the loop is written
        out, or refused where its rounds do not fit
        (``_round_joins.written_out``); *error* is what the trace again
        raised, raised in place of that refusal where the program raises
        it (``own``)."""
        from ._round_joins import written_out

        loop, prog, for_idx = self.roll[:3]
        written_out(
            tracer,
            loop,
            prog,
            for_idx,
            "the first round reads a list place the round then binds to the line of "
            "another channel, and each later round the line the round before bound",
            error if self.own else None,
        )

    def back(self) -> None:
        """Each place holds what it held entering the loop again."""
        for obj, i, old, _ in self.places:
            list.__setitem__(obj, i, old)


def _left(tracer: PulseIREmitter, checkpoint: tuple[Any, ...], containers: Any) -> Any:
    """What a trace of the body left: the operations it wrote, the values
    of its names, of the lists the loop entered with, of the channels and
    on the stack."""
    b = tracer.b
    lines = tracer._lines
    return (
        b._buf[checkpoint[0] : b._cur].tobytes(),
        b._next_id,
        {n: _value(v) for n, v in tracer.locals.items()},
        [_value(list(obj)) for obj, _ in containers],
        [_value(cell.value) for h in lines.held.values() for cell in h.cells],
        _value(list(tracer.stack)),
    )


def _value(v: Any, depth: int = 0) -> Any:
    cls = v.__class__
    if cls is IRValue:
        return ("v", v.vid, v.vtype)
    if cls in (int, float, complex, str, bool, bytes) or v is None:
        return (cls, v)
    if depth < 8:
        if cls is tuple or cls is list:
            return (cls, tuple(_value(x, depth + 1) for x in v))
        if cls is dict:
            return (cls, tuple((_value(k, depth + 1), _value(x, depth + 1)) for k, x in v.items()))
    return ("o", id(v))
