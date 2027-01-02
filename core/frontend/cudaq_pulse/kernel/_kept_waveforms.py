# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The waveforms a loop kept as one body leaves on a name it rebinds.

A loop kept as one body carries no waveform from one round to the next:
the scheduler times a drive by the length of its waveform, and a waveform
a loop carries has none it can know. A name the body binds to a waveform
is traced again unbound (``PulseIREmitter._roll``): where the body reads it
before binding it, a round drives the waveform the round before left, and
the first round the one bound before the loop, so the rounds differ; the
loop is written out round by round, as when it is not kept, and refused
where the rounds written out in the compile would pass
``_round_joins._MOST_WRITTEN_OUT``, as its cost would grow with them.
Where the body binds it before it reads it, the loop is kept and the
name is not carried: after the loop it holds the waveform its last round
made, made again after the loop from the same
numbers, where those are known outside the loop. Nothing here is imported
until a body leaves a name on a waveform it made.
"""

from __future__ import annotations

import sys
from typing import TYPE_CHECKING, Any

from .._errors import _hide
from ._acquire import _WF_SCALE_COMPLEX
from .ir_builder import IRValue
from .packed_ir_builder import (
    _MAX_PAYLOAD,
    _NUM_CONST,
    _WF_ADD,
    _WF_DERIVATIVE,
    _WF_MUL,
    _WF_NAMES,
    _WF_NEG,
    _WF_SCALE,
    _WF_SUB,
)

if TYPE_CHECKING:
    from ._emitter import PulseIREmitter, StackVal, _Loop

# pytest leaves this module's lines out of a PulseError's traceback.
__tracebackhide__ = _hide


def left(
    name: str,
    value: IRValue,
    before: dict[str, StackVal],
    stale: list[Any],
    crossing: list[str],
) -> None:
    """*value*, a waveform the body made, is what a trace of a loop's body
    left on *name* (``_emitter._stale_names``, called by the roll): entering
    with a value, the name is traced again unbound (*crossing*); else, where
    *value* can be made again after the loop, it is not carried (*stale*,
    whose ``value`` makes it). Else it is carried, as before."""
    if name in before:
        crossing.append(name)
        return
    # The roll that traced the body, and where its trace began.
    roll = sys._getframe(2).f_locals
    tracer = roll["self"]
    checkpoint = roll["checkpoint"]
    record = _record(tracer.b, checkpoint[0], value.vid, checkpoint[1])
    if record is not None:
        stale.append((name, _MadeAgain(tracer, record, value)))


def read_first(
    tracer: PulseIREmitter, loop: _Loop, prog: Any, for_idx: int, name: str, value: Any
) -> None:
    """A loop whose body reads *name* and then binds it again, which held
    *value* entering the loop: where *value* is a waveform, written out
    round by round, or refused where it is long
    (``_round_joins.written_out``)."""
    if value.__class__ is not IRValue or value.vtype != "waveform":
        return
    from ._round_joins import _state, written_out

    before = loop.it
    written_out(
        tracer,
        loop,
        prog,
        for_idx,
        f"each round drives the waveform {name!r} held as the round began, which the round "
        "before it bound, and the first round the one bound before the loop; a loop kept as "
        "one body cannot carry a waveform from one round to the next, as the length of each "
        "drive must be known",
    )

    if loop.it is before and len(loop.rng) > 1 and before.__class__.__name__ != "_Peeled":
        # A surrounding loop may discard this trace and try the same nest
        # again. Remember the retry, never the pulses or their round count.
        key = (prog.code, for_idx, len(loop.rng), id(tracer._fn_globals))
        state = _state(tracer)
        if key not in state:
            state[key] = name if _fixed_nest(tracer, prog, for_idx, name) else None
            if state[key] is not None and tracer._lines.written is None:
                # Enable the revisit path without marking this loop as already
                # written out. Each retry must still account for its rounds.
                tracer._lines.written = set()


def _fixed_nest(tracer: PulseIREmitter, prog: Any, header: int, name: str) -> bool:
    """A nest of nonempty literal ranges that reads *name* before replacing
    it with a fresh waveform. No branch may skip the read or assignment."""
    from . import _bytecode_normalize as bc
    from ._emitter import _EMIT_TABLE, _PULSE_FUNCTIONS

    ops = prog.instrs
    end = ops[header][1][0]
    outer = header
    while True:
        if ops[header + 1][0] != bc.STORE_FAST or ops[header + 1][1] == name:
            return False
        if ops[end - 1] != (bc.JUMP, header):
            return False
        start = header + 2
        if start + 5 >= end or ops[start] != (bc.LOAD_GLOBAL, "range"):
            break
        op, trips = ops[start + 1]
        if op != bc.LOAD_CONST or trips.__class__ is not int or trips <= 0:
            return False
        if ops[start + 2] != (bc.CALL, 1) or ops[start + 3][0] != bc.GET_ITER:
            return False
        op, arg = ops[start + 4]
        if op != bc.FOR_ITER or arg[0] != end - 1:
            return False
        header, end = start + 4, end - 1
    if header == outer or tracer._resolve_global("range") is not range:
        return False
    # The leaf must end in name = waveform(literals). Leave dynamic bounds,
    # conditionals and any other assignments to the usual pair of traces.
    if end - start < 5 or ops[end - 2] != (bc.STORE_FAST, name):
        return False
    op, count = ops[end - 3]
    if op != bc.CALL or end - 4 - count <= start:
        return False
    maker = end - 4 - count
    if ops[maker][0] != bc.LOAD_GLOBAL or any(
        i != bc.LOAD_CONST for i, _ in ops[maker + 1 : end - 3]
    ):
        return False
    allowed = (bc.LOAD_FAST, bc.LOAD_GLOBAL, bc.LOAD_CONST, bc.CALL, bc.POP_TOP)
    if any(i not in allowed for i, _ in ops[start:maker]):
        return False
    fn = tracer._fn_globals.get(ops[maker][1])
    return any(
        fn is obj and key in _EMIT_TABLE and _EMIT_TABLE[key][2] == ("waveform",)
        for obj, key in _PULSE_FUNCTIONS.items()
    )


# The records made again after a loop besides a waveform function's: the
# algebra of waveforms and their scales, each operand a value id, and a
# constant number, with none.
_OPERANDS = {
    _WF_ADD: 2,
    _WF_SUB: 2,
    _WF_MUL: 2,
    _WF_NEG: 1,
    _WF_DERIVATIVE: 1,
    _WF_SCALE: 2,
    _WF_SCALE_COMPLEX: 3,
    _NUM_CONST: 0,
}


def _record(builder: Any, start: int, vid: int, first: int) -> list[list[int]] | None:
    """The records that make the value *vid*, at *start* or after it in
    *builder*'s buffer, those it reads first: each one of a waveform
    function (not of samples), of the algebra of waveforms or a constant,
    whose values are each made before *first* or by another of them; else
    None."""
    buf = builder._buf
    end = builder._cur
    made: dict[int, tuple[int, int]] = {}
    p = start
    while p < end:
        header = buf[p]
        length = (header >> 8) & 0xFF
        if length == _MAX_PAYLOAD:
            p += 2 + buf[p + 1]
            continue
        if length:
            made.setdefault(buf[p + 1], (p, 1 + length))
        p += 1 + length

    def reads(v: int) -> list[int] | None:
        # The value ids the record that makes *v* reads; None where no
        # record of those kinds makes it.
        at = made.get(v)
        if at is None:
            return None
        p, size = at
        header = buf[p]
        opcode = header & 0xFF
        if opcode in _WF_NAMES:
            mask = header >> 16
            return [buf[p + k] for k in range(2, size) if (mask >> (k - 1)) & 1]
        count = _OPERANDS.get(opcode)
        if count is None or size != 2 + count + (2 if opcode == _NUM_CONST else 0):
            return None
        return list(buf[p + 2 : p + 2 + count])

    # Each record after those of the values it reads, walked without
    # recursion: a chain of records may be long.
    plan: list[list[int]] = []
    seen: set[int] = set()
    if vid < first:
        return plan
    first_reads = reads(vid)
    if first_reads is None:
        return None
    walk: list[tuple[int, list[int], int]] = [(vid, first_reads, 0)]
    while walk:
        v, operands, i = walk[-1]
        if i < len(operands):
            walk[-1] = (v, operands, i + 1)
            u = operands[i]
            if u < first or u in seen:
                continue
            more = reads(u)
            if more is None:
                return None
            walk.append((u, more, 0))
            continue
        walk.pop()
        if v not in seen:
            seen.add(v)
            p, size = made[v]
            plan.append(list(buf[p : p + size]))
    return plan


class _MadeAgain:
    """In place of the channel of a name a loop kept as one body leaves on
    an old value: ``value`` is the waveform the *plan*'s records make,
    made again after the loop, as the name's value there."""

    __slots__ = ("tracer", "plan", "made")

    def __init__(self, tracer: PulseIREmitter, plan: list[list[int]], made: IRValue) -> None:
        self.tracer = tracer
        self.plan = plan
        self.made = made

    @property
    def value(self) -> IRValue:
        tracer = self.tracer
        b = tracer.b
        durations = tracer._durations
        new: dict[int, int] = {}
        for record in self.plan:
            record = list(record)
            old = record[1]
            vid = b._next_id
            b._next_id = vid + 1
            b._op_count += 1
            record[1] = vid
            for k in range(2, len(record)):
                if record[k] in new and _reads(record, k):
                    record[k] = new[record[k]]
            b._put(record)
            new[old] = vid
            duration = durations.get(old)
            if duration is not None:
                durations[vid] = duration
        return IRValue(new[self.made.vid], "waveform")


def _reads(record: list[int], k: int) -> bool:
    """Whether word *k* of *record* is a value id it reads."""
    header = record[0]
    opcode = header & 0xFF
    if opcode in _WF_NAMES:
        return bool((header >> 16 >> (k - 1)) & 1)
    return opcode != _NUM_CONST
