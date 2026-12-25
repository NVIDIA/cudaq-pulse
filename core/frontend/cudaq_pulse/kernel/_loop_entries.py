# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A bit known only when the program runs (a measurement result, or the
truth of a condition on the answers of classical calls) that a rolled
loop's body may rebind under one name and that is held elsewhere too as the
loop begins: under another name, in a list, in an object, in a condition
kept in a name.

The ops of a rolled body name the value a name held when the body was
traced, and the loop gives every use of a carried value in its body the
iteration's value. So a name the body rebinds and a holder it leaves alone
must not enter the body as one value: what reads the kept holder would
follow the rebound name from the second iteration on. Nor can two names
that enter on one value and leave on different ones be one carried value.

This is settled before the body is traced, from what is known then: the
names the body's code stores, and whether the bit a name holds has any
other holder. Such a name enters the loop on a value of its own, which is
the shared value and yet another one to the uses in the body: the loop that
carries it begins on the shared value. The packed builder is given a record
for it (``_stand_in``) and another once the loop has been traced
(``_served``), when what stood for the result is taken out of the program
being built; the builder that keeps every op is given a loop of no
iterations that carries the shared value.

The tracer imports this module when a loop that may roll begins after a
readout. In a kernel that has read nothing out, the only bit a name can
hold is the truth of a condition on answers, which ``not`` of its negation
gives as a value (``_conditions.held``): the loops from there on are looked
at too (``_loop_bits.look_at_loops``).

Such a bit differs from a result, and a trace that holds one settles the
difference in a module of its own (``_loop_bits``), which it loads at the
first such bit: a trace without one runs what it always ran, and loads what
it always loaded.
"""

from __future__ import annotations

from itertools import compress
from operator import itemgetter
from sys import getrefcount
from types import CodeType

from .._errors import _hide
from . import _bytecode_normalize as bc
from ._emitter import PulseIREmitter, _Loop, _NotRollableError
from .ir_builder import IRValue
from .packed_ir_builder import _FOR_END, _STAND_IN, PackedIRBuilder

# pytest leaves this module's lines out of a PulseError's traceback.
__tracebackhide__ = _hide

_OP = itemgetter(0)
_ARG = itemgetter(1)
# Every instruction that binds a name of the function: a plain store, the
# store to a name that a comprehension somewhere in the function saves and
# puts back (each store to such a name is of this kind), and the store to a
# name that a generator expression of the function reads.
_STORES = frozenset({bc.STORE_FAST, bc.STORE_FAST_MAYBE, bc.STORE_DEREF}).__contains__
# What is read once from the code of a loop's body, by the function's code
# and the loop's instruction: the names it stores, sorted, and whether it
# holds a loop. The loop's own variable is not among the names: the loop
# binds it before the body reads it. Nor is any name if the body assigns to
# a slot of a list or a dict, whatever it assigns and to whichever list: a
# rolled body may only store there the value the slot holds, and a name's
# own value is another object than the shared one, so such a loop is left
# as it is.
_BODIES: dict[tuple[CodeType, int], tuple[tuple[str, ...], bool]] = {}
_BODIES_LIMIT = 4096

# By the ``id`` of a tracer: the ``id`` of each local's value as each loop it
# is rolling around the one at hand began, innermost last.
# ``PulseIREmitter._roll`` keeps two copies of those locals while it traces
# the body.
_AROUND: dict[int, list[list[int]]] = {}


def _body(prog: bc.DecodedCode, for_idx: int, exit_idx: int) -> tuple[tuple[str, ...], bool]:
    body = prog.instrs[for_idx + 2 : exit_idx]
    ops = list(map(_OP, body))
    stored: set[str] = set()
    if bc.STORE_SUBSCR not in ops:
        stored.update(compress(map(_ARG, body), map(_STORES, ops)), bc.targets_in(body))
    found = (tuple(sorted(stored)), bc.FOR_ITER in ops)
    if len(_BODIES) >= _BODIES_LIMIT:
        _BODIES.clear()
    _BODIES[(prog.code, for_idx)] = found
    return found


# The packed builder's records for a name's own value. They are written
# here, and not by a method of the builder, because the builder's module is
# loaded by every compile and this one only by a compile that needs them.
def _stand_in(builder: PackedIRBuilder, value: IRValue) -> IRValue:
    """A value of its own for a name that holds the result *value* with
    another holder, as a loop whose body may rebind the name begins. It is
    no op of the program."""
    own = IRValue(builder._next_id, value.vtype)
    builder._next_id += 1
    builder._record(_STAND_IN, [0, value.vid, own.vid])
    # By the id of a stand-in that has not served: the stand-ins that have
    # served and stood for it.
    builder.__dict__.setdefault("_stood_for", {})[own.vid] = []
    return own


def _served(
    builder: PackedIRBuilder, own: IRValue, value: IRValue, twin: IRValue | None = None
) -> None:
    """The loop *own* was made for has been traced, or is written out: from
    here on *own* is *value*, which it stood for, and is given its id, so
    that whatever still holds *own* (a list the body made) names *value*.
    Where *value* is itself a stand-in that has not served, *own* is given
    the id *value* is given when it has. *twin*: the loop was recorded as
    carrying *twin* in the place of *own* (``_twins``)."""
    builder._record(_STAND_IN, [1, own.vid, own.vid if twin is None else twin.vid])
    waiting = builder.__dict__["_stood_for"]
    named = waiting.pop(own.vid)
    named.append(own)
    for stood in named:
        stood.vid = value.vid
    outer = waiting.get(value.vid)
    if outer is not None:
        outer.extend(named)


def _twins(builder: PackedIRBuilder, at: int, owns: list[IRValue]) -> dict[int, IRValue]:
    """*owns* stand for one result under several names, and the loop whose
    end record has its payload at word *at* carries them. Names that leave
    it on one value are one carried value, as two names of a value that
    nothing stands for are: the record is made to carry the first of them
    under the others' names too. Returns, by the id of each stand-in so
    replaced, the one carried in its place."""
    buf = builder._buf
    count = buf[at]
    by_id = {own.vid: own for own in owns}
    first: dict[int, IRValue] = {}
    twins: dict[int, IRValue] = {}
    for i in range(count):
        init = buf[at + 1 + i]
        if init in by_id:
            leaves = buf[at + 1 + count + i]
            if leaves in first:
                twins[init] = first[leaves]
                buf[at + 1 + i] = first[leaves].vid
            else:
                first[leaves] = by_id[init]
    return twins


def roll(
    emitter: PulseIREmitter, loop: _Loop, prog: bc.DecodedCode, for_idx: int, exit_idx: int
) -> bool:
    """``emitter._roll`` for a loop entered after a readout, or after a
    bit of a condition on answers became a value: each name the body's
    code stores that holds such a bit with another holder is bound, for
    the trace, to a value of its own that stands for the bit.

    Another holder is anything that holds a reference to the result
    object: another name, a list, a dict, an object's attribute, a closure,
    whether a trace could find the holder or not. No holder is searched
    for; the references are counted. What the count itself adds is counted
    beside it each time, on a list made on the spot that nothing holds, so
    it is never an earlier answer; the name's own reference is one more.
    What holds a copy of the result (``copy.copy``) or a value made from
    it (``not m0`` in the body) holds another object and is not seen.

    The two copies of its locals that each roll around this loop keeps are
    told apart by count; any other reference (an if being traced, a roll
    traced again, a frame's locals read by a trace function) counts as a
    holder. A value of its own where none was needed changes nothing in the
    program. In a nest there is one: the roll of an outer loop holds the
    value it gave a name, so each inner loop whose code stores that name
    gives it another.
    """
    local_vars = emitter.locals
    entering = emitter._lines.entering
    if entering is not None:
        # A test was settled before in this trace: the names entering the
        # loop are checked (``_settled.entering_names``), and a loop that
        # fails is written out.
        try:
            entering(local_vars, None, prog, for_idx, exit_idx)
        except _NotRollableError:
            return False
    found = _BODIES.get((prog.code, for_idx))
    if found is None:
        found = _body(prog, for_idx, exit_idx)
    shared = []
    for n in found[0]:
        if local_vars.get(n).__class__ is IRValue and local_vars[n].vtype in ("measurement", "i1"):
            # References other than the name's own. No name of this
            # function is bound to the result: a frame's locals can be
            # held by others. The fresh list is one the collector tracks:
            # code that fetched every tracked object between its making
            # and its count, and kept them, would hide one holder. An
            # object the collector does not track costs a call or two
            # instructions more for each name.
            more = getrefcount(local_vars[n]) - getrefcount([]) - 1
            if more:
                around = _AROUND.get(id(emitter))
                if around:
                    key = id(local_vars[n])
                    if more <= 2 * sum([ids.count(key) for ids in around]):
                        continue
                shared.append(n)
    if not shared and not found[1]:
        # An empty dict for no names left unbound: the loop was looked at.
        return emitter._roll(loop, prog, for_idx, exit_idx, False, {})
    builder = emitter.b
    # The packed builder is given a record for it; the builder that keeps
    # every op, a loop of no iterations that carries the result.
    packed = isinstance(builder, PackedIRBuilder)
    entered: list[tuple[str, IRValue, IRValue]] = []
    try:
        for n in shared:
            value = local_vars[n]
            if packed:
                own = _stand_in(builder, value)
            else:
                builder.emit("scf.for", (), (), {"lb": 0, "ub": 0, "step": 1, "var": n})
                builder.emit("scf.yield", (value,), ())
                (own,) = builder.emit("scf.for_end", (value,), (value.vtype,), {"iter_args": [n]})
            local_vars[n] = own
            entered.append((n, value, own))
        # Two of them may leave the loop on one value: where the packed
        # builder writes the payload of each loop's end record is kept
        # while the body is traced. The last is this loop's.
        ends: list[int] = []
        watched = packed and len(entered) > 1
        if watched:
            record = builder._record
            shadowed = builder.__dict__.get("_record")

            def recording(opcode: int, payload: list[int]) -> None:
                record(opcode, payload)
                if opcode == _FOR_END:
                    ends.append(builder._cur - len(payload))

            builder._record = recording
        if found[1]:
            rolls = _AROUND.setdefault(id(emitter), [])
            rolls.append(list(map(id, local_vars.values())))
        rolled = emitter._roll(loop, prog, for_idx, exit_idx, False, {})
    except BaseException as stopped:
        roll_bits = getattr(stopped, "roll_bits", None)
        if roll_bits is not None:
            # ``_stand_in`` was asked for a value of its own for a name of
            # a bit of a condition, in a trace that holds one
            # (``_loop_bits._Waiting``): the loop is ``_loop_bits``'s from
            # here.
            return roll_bits(emitter, loop, prog, for_idx, exit_idx, found[1], shared, entered)  # type: ignore[no-any-return]
        # What follows the trace, where every name was given its value and
        # the trace was begun. (Not in a ``finally``: with this handler
        # that would be a second ``try``, and an instruction more for
        # every loop that comes here.)
        if len(entered) == len(shared):
            if found[1]:
                rolls.pop()
                if not rolls:
                    del _AROUND[id(emitter)]
            if watched:
                if shadowed is None:
                    del builder._record
                else:
                    builder._record = shadowed
        raise
    if found[1]:
        rolls.pop()
        if not rolls:
            del _AROUND[id(emitter)]
    if watched:
        if shadowed is None:
            del builder._record
        else:
            builder._record = shadowed
    # A name the body left alone, or a loop that is written out after all:
    # the name holds the shared value again.
    for n, value, own in entered:
        if local_vars.get(n) is own:
            local_vars[n] = value
    if not packed:
        return rolled
    if ends:
        # Names of one result that the loop carries to one value are one
        # carried value: the first of them, under each name.
        of: dict[int, list[IRValue]] = {}
        for _, value, own in entered:
            of.setdefault(id(value), []).append(own)
        twins: dict[int, IRValue] = {}
        for owns in of.values():
            if len(owns) > 1:
                twins.update(_twins(builder, ends[-1], owns))
        if twins:
            # The loop has one result for those names, and they are bound
            # to one value again, the earlier name's: what a loop after
            # this one must find, to tell that the result has two holders,
            # and what a loop around this one must, to see the names leave
            # its body on one value. They are told first: each names the
            # one carried in its place, which has not served yet.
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
