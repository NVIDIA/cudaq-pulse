# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The next rounds of a range() loop of many rounds that the tracer writes
out, watched from a check of the trace's size as its buffer grows
(``PackedIRBuilder._check_operations``). Where the loop's body is plain, so that every
round traces as many operations as the next, and its next rounds, which
make nothing the program makes once (a line, a tone), show its rounds would
take the trace past its limit (compile's
``max_traced_operations``), the trace is refused as those rounds end, with
the projected total, rather than once it reaches the limit. Any other loop
is held to the stop at the limit. Loaded at the first check, so that a
trace that fits its first buffer runs none of this."""

from __future__ import annotations

import operator
import sys
import types
from typing import Any

from . import _bytecode_normalize as bc

# The rounds compared before the loop's operations are projected, after a
# first round that may make what the program makes once (a line, a tone).
ROUNDS = 4

_END = object()

# What a plain body may run: no jump but the one back to its header, no
# return, raise, attribute (and so method) or nested loop.
_PLAIN = frozenset(
    {
        bc.LOAD_FAST,
        bc.STORE_FAST,
        bc.LOAD_CONST,
        bc.LOAD_GLOBAL,
        bc.LOAD_DEREF,
        bc.CALL,
        bc.CALL_KW,
        bc.BINARY,
        bc.UNARY,
        bc.NOT,
        bc.COMPARE,
        bc.IS,
        bc.CONTAINS,
        bc.SUBSCR,
        bc.BUILD_TUPLE,
        bc.BUILD_LIST,
        bc.BUILD_SLICE,
        bc.BUILD_STRING,
        bc.POP_TOP,
        bc.COPY,
        bc.SWAP,
        bc.CONVERT,
        bc.FORMAT,
        bc.JUMP,
    }
)


def _named(value: Any) -> bool:
    """Whether *value*, which a plain body names, cannot run code of the
    kernel's own: not a function or kernel it calls into (the pulse ops,
    types and built-ins can)."""
    if value is _END or not callable(value):
        return True
    if isinstance(value, (type, types.BuiltinFunctionType)):
        return True
    return isinstance(value, types.FunctionType) and value.__module__.startswith("cudaq_pulse")


def _plain(held: dict[str, Any], header: int) -> bool:
    """Whether the body of the loop at *header* in the call of the tracer
    (*held*, its locals) is plain: it cannot stop early (break, return), take
    another path from round to round (a Python-level conditional jump), or
    call into a function of the kernel's own, which could do either."""
    instrs = held["prog"].instrs
    end = instrs[header][1][0]
    names = held["local_vars"]
    closures = held["closures"]
    found = held["fn_globals"]
    for op, arg in instrs[header + 1 : end]:
        if op not in _PLAIN or (op is bc.JUMP and arg != header):
            return False
        if op is bc.LOAD_FAST and not _named(names.get(arg, _END)):
            return False
        if op is bc.LOAD_DEREF and not _named(names.get(arg, closures.get(arg, _END))):
            return False
        if op is bc.LOAD_GLOBAL and not _named(found.get(arg, _END)):
            return False
    return True


# A range's own iterators: a loop whose rounds are not watched yet.
_RANGE_ITERATORS = (type(iter(range(0))), type(iter(range(1 << 64))))


def watch() -> None:
    """Watch the next rounds of each range() loop the tracer is writing out
    with more than ``ROUNDS + 1`` rounds left, and not watched yet: those
    on the stacks of the tracer's calls, found without reading their code,
    so that a check costs the same however long the kernel."""
    from ._emitter import PulseIREmitter, _Loop

    code = PulseIREmitter._loop.__code__
    frame: types.FrameType | None = sys._getframe(1)
    while frame is not None:
        if frame.f_code is code:
            for loop in frame.f_locals["self"].stack:
                if (
                    type(loop) is _Loop
                    and loop.rolled is False
                    and type(loop.it) in _RANGE_ITERATORS
                    and operator.length_hint(loop.it) > ROUNDS + 1
                ):
                    loop.it = Watched(loop.it)
        frame = frame.f_back


class Watched:
    """In place of the iterator *it* of a range() loop being written out:
    its next round, asked by the tracer, runs ``rounds``; asked by another
    (idle replacement's peel), it gives the range's. Its length is the
    range's rounds left, as the estimate of a trace past its limit reads
    it."""

    __slots__ = ("it", "_rounds")

    def __init__(self, it: Any) -> None:
        self.it = it
        self._rounds: Any = None

    def __iter__(self) -> Watched:
        return self

    def __length_hint__(self) -> int:
        return operator.length_hint(self.it)

    def __next__(self) -> Any:
        found = self._rounds
        if found is None:
            from ._emitter import PulseIREmitter

            caller = sys._getframe(1)
            if caller.f_code is PulseIREmitter._loop.__code__:
                found = rounds(caller.f_locals["loop"], self.it, caller)
            else:
                found = self.it
            self._rounds = found
        return next(found)


# By the tracer's class, the class it takes while rounds are watched.
_WATCHING: dict[type, type] = {}


def _watching(cls: type) -> type:
    """*cls*, the tracer's class, as it is while a loop's rounds are
    watched: entering a function or kernel of the kernel's own, however
    reached (a subscript, getattr), notes it on the builder, so that the
    rounds that did are not projected. Outside watched rounds the tracer
    runs as it is, at no cost."""
    if getattr(cls, "_watching", False):
        return cls
    found = _WATCHING.get(cls)
    if found is None:
        inline = cls._inline_helper  # type: ignore[attr-defined]

        def _inline_helper(self: Any, *args: Any, **kwargs: Any) -> Any:
            self.b.inlined = True
            return inline(self, *args, **kwargs)

        found = _WATCHING[cls] = type(
            cls.__name__,
            (cls,),
            {"__slots__": (), "_watching": True, "_inline_helper": _inline_helper},
        )
    return found


def rounds(loop: Any, it: Any, caller: Any) -> Any:
    """The rounds of *loop* from *it*, the range's own iterator, which the
    tracer's call *caller* writes out: a first round, then ``ROUNDS``
    counted where its body is plain, then the loop takes *it* back. Where
    they show its rounds take the trace past the limit, the next operation
    the round writes stops the trace, in the round, where the loop is
    named."""
    held = caller.f_locals
    emitter: Any = held["self"]
    builder: Any = emitter.b
    most = getattr(builder, "max_operations", None)
    seen: list[int] = []
    acquired: list[int] = []
    inlined = False
    if most is not None and _plain(held, held["pc"] - 1):
        # Whether its rounds run a function or kernel of the kernel's own,
        # however reached (a subscript, getattr): the tracer, of its
        # watching class meanwhile, notes each it enters (_watching).
        before = getattr(builder, "inlined", False)
        builder.inlined = False
        cls = emitter.__class__
        emitter.__class__ = _watching(cls)
        try:
            while True:
                seen.append(builder._op_count)
                # What the program makes once (a line, a tone, a coupling
                # line), each counted by the tracer as it is made: a round
                # that makes one traces more than one that reuses it.
                acquired.append(emitter._acquired[0])
                if len(seen) > ROUNDS + 1:
                    break
                value = next(it, _END)
                if value is _END:
                    return
                yield value
        finally:
            emitter.__class__ = cls
            inlined = builder.inlined
            builder.inlined = before or inlined
    loop.it = it
    # The first round is left out: it may make what the rest reuse.
    if most is not None and len(seen) > ROUNDS + 1 and not inlined and acquired[1] == acquired[-1]:
        per = seen[2] - seen[1]
        if per > 0 and all(b - a == per for a, b in zip(seen[1:], seen[2:], strict=False)):
            projected = seen[-1] + per * operator.length_hint(it)
            if projected > most:
                builder.estimated = (loop, per, projected)
                builder._cap = builder._cur
    value = next(it, _END)
    if value is not _END:
        yield value
