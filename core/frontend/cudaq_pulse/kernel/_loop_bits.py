# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The truth of a condition on the answers of classical calls, held in a
name, that a rolled loop's body may rebind: what ``_loop_entries`` does for
a measurement result, and what such a bit needs beyond it.

The tracer loads this module where the bit becomes a value a name can hold
(``_conditions.held``), or where a test is settled in a kernel that has
read nothing out (``_settled.watch_entering``).

Such a bit differs from a result in two ways.

Its id has holders that no reference to a name's value shows: the answer
it is the truth of, and every other value made from that answer, name the
id through objects of their own. So every name of it that a body stores is
looked at, whatever the count of references says (``hold``).

And a name of it is given a value of its own only where the loop would
carry the bit (``roll_bits``): the body is first traced with the names as
they are, and where every name of a bit leaves the body on the value it
entered on, that trace is the program, the one that was compiled before
such a bit was looked at, which was right for such a loop. A value of its
own for a name that only moves the bit between its names would make the
loop carry a bit that it is given, which the controller export refuses,
and would keep apart, in the body, tests that one of its arms settles.
"""

from __future__ import annotations

from sys import _getframe
from typing import Any

from .._errors import _hide
from . import _bytecode_normalize as bc
from ._emitter import PulseIREmitter, _Loop
from ._loop_entries import _AROUND, _served, _stand_in, _twins
from .ir_builder import IRValue
from .packed_ir_builder import _FOR_BEGIN, _FOR_END, _MAX_PAYLOAD, PackedIRBuilder

# pytest leaves this module's lines out of a PulseError's traceback.
__tracebackhide__ = _hide


class _NoReadoutYet(int):
    """The packed builder's count of readouts while it is 0, and true."""

    __slots__ = ()

    def __bool__(self) -> bool:
        return True

    def __reduce__(self) -> tuple[type, tuple[int]]:
        return (int, (0,))


class _Ordinals(dict[int, int]):
    """The packed builder's ordinals of the readouts outside every region,
    each kept as a plain int: the builder stores its count as the ordinal
    of the next one, and the count that is true at 0 is no ordinal to keep
    (a test of an ordinal's truth would take the first readout for a
    later one)."""

    __slots__ = ()

    def __setitem__(self, vid: int, ordinal: int) -> None:
        dict.__setitem__(self, vid, int(ordinal))


def look_at_loops(builder: Any) -> None:
    """The tracer hands a loop to ``roll`` after a readout. *builder* has
    recorded none, and a name can hold a bit all the same, or a test was
    settled (``_settled.watch_entering``): the packed builder's count of
    readouts is made true, at 0 as it is, so that the loops from here on
    are handed over too. A count the builder goes back to (a loop's body
    that is traced again) is made true again. The builder that keeps every
    op hands every loop over."""
    if builder._n_readouts:
        return
    builder._n_readouts = _NoReadoutYet()
    if builder.readouts.__class__ is dict:
        builder.readouts = _Ordinals(builder.readouts)
    rollback = builder.rollback

    def rolled_back(checkpoint: Any) -> None:
        rollback(checkpoint)
        if not builder._n_readouts:
            builder._n_readouts = _NoReadoutYet()

    builder.rollback = rolled_back


def hold(builder: Any, bit: IRValue) -> None:
    """*bit*, the truth of a condition on answers, is a value from here on,
    one that names can hold (``_conditions.held``).

    Its id has holders that hold no reference to *bit*: where it is the
    truth of a bool answer, the answer itself and each condition, negation
    or second bit made from that answer are objects of their own with the
    same id, and a test of any of them in a loop's body names that id. A
    count of the references to *bit* cannot see them, so *bit* is kept
    here: ``_loop_entries.roll`` then finds every name of it held elsewhere
    too.

    From here on the packed builder keeps the values of their own that
    have not served in a ``_Waiting``: ``roll`` is told by it where the
    first name of such a bit is to be given one, and leaves the loop to
    ``roll_bits``."""
    held = vars(builder)
    bits = held.get("_held_bits")
    if bits is None:
        held["_held_bits"] = [bit]
        if isinstance(builder, PackedIRBuilder):
            held["_stood_for"] = _Waiting(builder, held.get("_stood_for", ()))
    else:
        bits.append(bit)
    look_at_loops(builder)


class OfBit(Exception):  # noqa: N818
    """``_stand_in`` was asked by ``_loop_entries.roll`` for a value of its
    own for a name of a bit of a condition (``_Waiting``). It says whose
    the loop is from there (``roll_bits``), which is all ``roll`` knows of
    it."""

    roll_bits: Any = None


class _Waiting(dict[int, list[IRValue]]):
    """``builder._stood_for`` in a trace that holds a bit of a condition
    (``hold``): the values of their own that have not served, by id, as in
    any trace. ``_stand_in`` adds each one as it is made. Where that is for
    a name of such a bit, and ``roll`` is asking, what ``_stand_in`` did is
    undone and ``OfBit`` tells ``roll`` to leave the loop to
    ``roll_bits``; so ``roll`` runs for a result what it runs in a trace
    without such a bit, and nothing for a bit."""

    __slots__ = ("asked", "builder")

    def __init__(self, builder: PackedIRBuilder, waiting: Any) -> None:
        dict.__init__(self, waiting)
        self.builder = builder
        # Whether ``roll`` is the one asking ``_stand_in``.
        self.asked = True

    def __setitem__(self, vid: int, named: list[IRValue]) -> None:
        if self.asked and _getframe(1).f_locals["value"].vtype == "i1":
            # The record of four words and the id.
            builder = self.builder
            builder._cur -= 4
            builder._next_id -= 1
            raise OfBit
        dict.__setitem__(self, vid, named)


# A name no kernel has, bound while a body is traced to be undone
# (``_as_it_is``).
_UNDONE = " undone"


def _as_it_is(
    emitter: PulseIREmitter, loop: _Loop, prog: bc.DecodedCode, for_idx: int, exit_idx: int
) -> dict[str, Any] | None:
    """Trace the loop's body once with the names as they are, and undo it:
    the names as that trace leaves them, or None where the loop cannot be
    traced as one body with them.

    The trace is the tracer's own (``emitter._roll``), up to the end of
    the body: what it does when it settles a test (``_settled``: a loop
    that two holders of a bit enter is then written out), where it stops,
    and what it refuses are what they are in a trace that gives no name of
    a bit a value of its own. It is undone by the tracer too, which undoes
    a body that unbinds a name of a value of Python: the one bound here,
    unbound again as the loop's first record is written, when the tracer
    has noted the names entering the loop. The names are read where the
    tracer goes back to the state before the loop: its call has bound what
    it binds at a body's end only if the body was traced to its end."""
    builder = emitter.b
    local_vars = emitter.locals
    record = builder._record
    recording_before = builder.__dict__.get("_record")
    rollback = builder.rollback
    rollback_before = builder.__dict__.get("rollback")
    left: dict[str, Any] | None = None

    def recording(opcode: int, payload: list[int]) -> None:
        if opcode == _FOR_BEGIN:
            local_vars.pop(_UNDONE, None)
        record(opcode, payload)

    def rolled_back(checkpoint: Any) -> None:
        # Once at most: the body ends with the name bound here unbound, so
        # the tracer goes back without tracing the body again.
        nonlocal left
        # The tracer's frame, past any rollback put over this one since
        # (``_arm_lines._hook``, ``_coupling._MadeByFills.hook``).
        frame: Any = _getframe(1)
        while frame.f_code.co_name == "rolled_back":
            frame = frame.f_back
        at = frame.f_locals
        if (
            "rebound" in at
            and at.get("self") is emitter
            and at.get("for_idx") == for_idx
            and at.get("prog") is prog
        ):
            left = dict(local_vars)
        rollback(checkpoint)

    # What it is put over (``_arm_lines._hook``).
    rolled_back.wraps = rollback  # type: ignore[attr-defined]
    local_vars[_UNDONE] = None
    builder._record = recording
    builder.rollback = rolled_back
    try:
        rolled = emitter._roll(loop, prog, for_idx, exit_idx, False, {})
    finally:
        if recording_before is None:
            del builder._record
        else:
            builder._record = recording_before
        if rollback_before is None:
            del builder.rollback
        else:
            builder.rollback = rollback_before
        if "_arm_rollback" in builder.__dict__:
            # The rollback that takes back what kernel/_arm_lines.py kept,
            # put over this one in the body, is put over the one before.
            from ._arm_lines import _hook

            _hook(builder, False)
        local_vars.pop(_UNDONE, None)
    if rolled:
        raise AssertionError("a loop traced to be undone was kept")
    return left


def _for_good(
    emitter: PulseIREmitter, loop: _Loop, prog: bc.DecodedCode, for_idx: int, exit_idx: int
) -> bool:
    # With an empty dict for no names left unbound: the loop was looked at.
    return emitter._roll(loop, prog, for_idx, exit_idx, False, {})


def roll_bits(
    emitter: PulseIREmitter,
    loop: _Loop,
    prog: bc.DecodedCode,
    for_idx: int,
    exit_idx: int,
    nested: bool,
    shared: list[str],
    entered: list[tuple[str, IRValue, IRValue]],
) -> bool:
    """``roll``, from the first of the names in *shared* that holds a bit
    of a condition on answers: the names before it are in *entered*, on
    values of their own. *nested*: the body holds a loop.

    A name of a result is given a value of its own as ``roll`` gives it.
    For the names of bits the body is first traced as it is and undone
    (``_as_it_is``). Where that trace cannot be one body, the loop is
    written out. Where it leaves every name of a bit on the value the name
    entered on, the loop carries none of them, every use of the bit in the
    body is the bit, and the body is traced again as it is, for good.
    Else each name of a bit that one of its names left is given a value of
    its own, as a name of a result is, and the body is traced with them;
    those of them that leave it on their bit all the same are taken out of
    what the loop carries (``_same_bit``)."""
    builder = emitter.b
    local_vars = emitter.locals
    waiting = builder.__dict__["_stood_for"]
    bits: list[tuple[str, IRValue]] = []
    for n in shared[len(entered) :]:
        value = local_vars[n]
        if value.vtype == "i1":
            bits.append((n, value))
        else:
            own = _stand_in(builder, value)
            local_vars[n] = own
            entered.append((n, value, own))

    def traced(trace: Any) -> Any:
        # As ``roll`` traces a body that holds a loop.
        if not nested:
            return trace(emitter, loop, prog, for_idx, exit_idx)
        rolls = _AROUND.setdefault(id(emitter), [])
        rolls.append(list(map(id, local_vars.values())))
        try:
            return trace(emitter, loop, prog, for_idx, exit_idx)
        finally:
            rolls.pop()
            if not rolls:
                del _AROUND[id(emitter)]

    left = traced(_as_it_is)
    ends: list[int] = []
    rolled = False
    if left is not None:
        carried = {value.vid for n, value in bits if left.get(n) is not value}
        waiting.asked = False
        try:
            for n, value in bits:
                if value.vid in carried:
                    own = _stand_in(builder, value)
                    local_vars[n] = own
                    entered.append((n, value, own))
        finally:
            waiting.asked = True
        record = builder._record
        shadowed = builder.__dict__.get("_record")

        def recording(opcode: int, payload: list[int]) -> None:
            record(opcode, payload)
            if opcode == _FOR_END:
                ends.append(builder._cur - len(payload))

        if entered:
            builder._record = recording
        try:
            rolled = traced(_for_good)
        finally:
            if entered:
                if shadowed is None:
                    del builder._record
                else:
                    builder._record = shadowed
    # As ``roll`` ends.
    for n, value, own in entered:
        if local_vars.get(n) is own:
            local_vars[n] = value
    if rolled and ends:
        at, entered = _same_bit(builder, ends[-1], entered, local_vars)
        of: dict[int, list[IRValue]] = {}
        for _, value, own in entered:
            of.setdefault(value.vid, []).append(own)
        twins: dict[int, IRValue] = {}
        for owns in of.values():
            if len(owns) > 1:
                twins.update(_twins(builder, at, owns))
        if twins:
            name_of = {own.vid: n for n, _, own in entered}
            rest = []
            for n, value, own in entered:
                first = twins.get(own.vid)
                if first is None:
                    rest.append((n, value, own))
                    continue
                kept = local_vars.get(name_of[first.vid])
                if kept.__class__ is IRValue:
                    local_vars[n] = kept
                _served(builder, own, value, first)
            entered = rest
    for _, value, own in entered:
        _served(builder, own, value)
    return rolled


def _same_bit(
    builder: PackedIRBuilder,
    at: int,
    entered: list[tuple[str, IRValue, IRValue]],
    local_vars: dict[str, Any],
) -> tuple[int, list[tuple[str, IRValue, IRValue]]]:
    """The loop whose end record has its payload at word *at*, the last
    record, was traced with the names in *entered* on values of their own.
    Those that stand for a bit of a condition and leave the body on that
    bit, or on the value of another such name of the same bit, hold that
    bit in every round: a loop that carried them would compute at run time
    a bit that it is given, which the controller export refuses. They are
    taken out of what the record carries, are bound to the bit again, and
    have served. Returns where the record's payload is now, and the rest
    of *entered*."""
    buf = builder._buf
    count = buf[at]
    inits = list(buf[at + 1 : at + 1 + count])
    leaves = list(buf[at + 1 + count : at + 1 + 2 * count])
    results = list(buf[at + 1 + 2 * count : at + 1 + 3 * count])
    bit_of = {own.vid: value.vid for _, value, own in entered if value.vtype == "i1"}
    # The largest set of them in which each one the loop carries leaves on
    # its bit, or on one of the set that stands for the same bit.
    same = {own for own, bit in bit_of.items() if bit not in inits}
    settled = False
    while not settled:
        settled = True
        for i in range(count):
            vid = inits[i]
            if vid in same:
                left = leaves[i]
                bit = bit_of[vid]
                if left != bit and not (left in same and bit_of[left] == bit):
                    same.discard(vid)
                    settled = False
    out = {inits[i] for i in range(count) if inits[i] in same}
    if not out:
        return at, entered
    kept = [i for i in range(count) if inits[i] not in same]
    payload = [len(kept)]
    for part in (inits, leaves, results):
        payload.extend([part[i] for i in kept])
    builder._cur = at - (2 if 1 + 3 * count >= _MAX_PAYLOAD else 1)
    builder._record(_FOR_END, payload)
    rest: list[tuple[str, IRValue, IRValue]] = []
    for n, value, own in entered:
        if own.vid in out:
            local_vars[n] = value
            _served(builder, own, value)
        else:
            rest.append((n, value, own))
    return builder._cur - len(payload), rest


OfBit.roll_bits = staticmethod(roll_bits)
