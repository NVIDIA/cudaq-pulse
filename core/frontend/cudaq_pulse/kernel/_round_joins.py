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

from numbers import Number
from typing import TYPE_CHECKING, Any

from .._errors import CompilationError
from .ir_builder import LINEAR_TYPES, IRValue

if TYPE_CHECKING:
    from ._emitter import PulseIREmitter, StackVal, _Loop, _UndefinedLocalError

# The most rounds of a loop written out for a name or place left on lines
# of different channels.
_MOST_WRITTEN_OUT = 1024


def waveform_retry(
    tracer: PulseIREmitter,
    loop: _Loop,
    prog: Any,
    for_idx: int,
    hoisted: bool,
    unbound: dict[str, StackVal] | None,
    entered: Any,
) -> dict[str, StackVal] | None:
    """On a repeated waveform nest, start with the current incoming waveform.
    Readout entries, peeled loops and retries keep their own tracing rules.
    """
    if unbound is not None or entered is not None or hoisted or tracer.b._n_readouts:
        return unbound
    retries = getattr(tracer, "_round_joins", None)
    if retries and loop.it.__class__.__name__ != "_Peeled":
        name = retries.get((prog.code, for_idx, len(loop.rng), id(tracer._fn_globals)))
        if name is not None:
            value = tracer.locals.get(name)
            if value.__class__ is IRValue and value.vtype == "waveform":
                return {name: value}
    return None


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
                # would join it with what this round left. Its rounds are
                # counted where it is not a line.
                value = unbound[n]
                line = value.__class__ is IRValue and value.vtype in LINEAR_TYPES
                return _written_out(state, loop, crossing, None if line else tracer)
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


def written_out(
    tracer: PulseIREmitter,
    loop: _Loop,
    prog: Any,
    for_idx: int,
    why: str,
    error: BaseException | None = None,
) -> None:
    """A loop whose rounds differ (*why* says why), which the tracer writes
    out round by round: its rounds are counted toward the compile's
    ``_MOST_WRITTEN_OUT`` (``_charge``), and the loop is refused instead
    where they would pass it, as the cost would grow with them. *error*,
    where given, is what a trace of the next round raised: it is raised in
    place of the refusal, as the program written out raises it."""
    if len(loop.rng) < 2:
        # No round follows the one traced: written out, at the cost of
        # its trace, whatever the trace of a next round raised.
        return
    total = _charge(tracer, loop, prog, for_idx)
    if not total or _peel(tracer, loop, prog, for_idx):
        return
    if error is not None:
        raise error
    rounds = len(loop.rng)
    it = loop.it
    if it.__class__ is _Peeled:
        # Its rest, after its first round written out.
        rounds = len(it.whole)
    line = prog.location(for_idx)[1]
    at_line = f" at line {line}" if line else ""
    outer = _outermost(tracer, loop)
    inside = ""
    if outer is not None:
        where, at = outer
        inside = f", inside the loop at line {at}"
        if where != prog.location(0)[0]:
            import os

            inside += f" of {os.path.basename(where)}"
        inside += ", written out too"
    raise CompilationError(
        f"{why}, so the rounds of the loop{at_line} differ: a loop kept as one body traces "
        f"its body once for every round. Give an unroll_threshold of at least "
        f"{rounds * _calls(prog, for_idx):,}, its rounds times its calls, to write it out "
        f"round by round (at most {_MOST_WRITTEN_OUT:,} rounds of loops whose rounds differ "
        f"are written out in a compile without one); this loop has {rounds:,}{inside}"
        + (
            ""
            if rounds > _MOST_WRITTEN_OUT
            else ", which with the rounds of the loops written out before it or around it "
            f"come to more than {_MOST_WRITTEN_OUT:,}"
        ),
        code="unsupported_construct",
    )


def _peel(tracer: PulseIREmitter, loop: _Loop, prog: Any, for_idx: int) -> bool:
    """Whether *loop*, too long to write out, has its first round written
    out and the rest tried as one body from where that round ends
    (``_Peeled``): its first round may differ from the next, which are
    alike. Not where its rest was tried so already."""
    it = loop.it
    # (A loop whose sites differ is peeled so too: _sites._Peeled.)
    if len(loop.rng) < 2 or it.__class__.__name__ == "_Peeled":
        return False
    roll = _roll_of(loop)
    if roll is None:
        return False
    loop.it = _Peeled(tracer, loop, prog, for_idx, roll["exit_idx"], it)
    return True


class _Peeled:
    """In place of the iterator of a loop too long to write out whose
    rounds differ: its first round is written out, and the rest is traced
    as one body from where that round ends; where it is not kept so, the
    loop is refused (``written_out``) or, where its rest fits, written
    out."""

    __slots__ = ("tracer", "loop", "prog", "for_idx", "exit_idx", "it", "first", "whole")

    def __init__(
        self, tracer: PulseIREmitter, loop: _Loop, prog: Any, for_idx: int, exit_idx: int, it: Any
    ) -> None:
        self.tracer = tracer
        self.loop = loop
        self.prog = prog
        self.for_idx = for_idx
        self.exit_idx = exit_idx
        self.it = it
        self.first = True
        self.whole = loop.rng

    def __iter__(self) -> _Peeled:
        return self

    def __length_hint__(self) -> int:
        import operator

        return operator.length_hint(self.it)

    def __next__(self) -> Any:
        if self.first:
            self.first = False
            return next(self.it)
        loop = self.loop
        tracer = self.tracer
        whole = loop.rng
        loop.rng = whole[1:]
        loop.rolled = None
        kept = tracer._roll(loop, self.prog, self.for_idx, self.exit_idx)
        loop.rolled = kept
        if kept:
            raise StopIteration
        it = loop.it
        if it is self:
            # Its rest fits: written out round by round.
            loop.rng = whole
            loop.it = it = self.it
        # (Else the trace set another in its place, which gives the rounds
        # of the rest: _loop_exit._Kept.)
        return next(it)


def _charge(tracer: PulseIREmitter, loop: _Loop, prog: Any, for_idx: int) -> int:
    """Count the rounds of *loop*, at *for_idx* of *prog*, written out as
    its rounds differ, toward the compile's ``_MOST_WRITTEN_OUT``: 0 where
    they fit, else the rounds written out with them (not counted).

    Each time a loop is written out its rounds count, so a loop inside one
    written out counts again in each of its rounds. Counted in the trace of
    a loop around it as one body, they no longer count where that loop is
    written out after all: its rounds count them again. A loop the default
    unroll threshold writes out (``_few``) counts none of its own, and its
    rounds multiply those counted in its trace as one body: at the default
    threshold it is written out, its body traced once a round. So the
    rounds counted do not depend on the threshold."""
    rounds = len(loop.rng)
    if rounds < 2:
        # One round costs as much written out as traced.
        return 0
    it = loop.it
    if it.__class__ is _Peeled:
        # Its first round written out, and the rest.
        rounds = len(it.whole)
    if _few(prog, for_idx, rounds):
        # Not traced as one body again: at the default threshold it is not.
        lines = tracer._lines
        if lines.written is None:
            lines.written = set()
        lines.written.add((prog.code, for_idx, len(loop.rng)))
        return 0
    import sys

    from ._emitter import PulseIREmitter

    roll = PulseIREmitter._roll.__code__
    around: list[Any] = []
    caller: Any = sys._getframe(1)
    while caller is not None:
        if caller.f_code is roll:
            local = caller.f_locals
            other = local.get("loop")
            if other is not loop and all(other is not v for v in around):
                around.append(other)
                trips = len(other.rng)
                if other.rolled is None and _few(local["prog"], local["for_idx"], trips):
                    rounds *= trips
        caller = caller.f_back
    b: Any = tracer.b
    counted: list[tuple[int, tuple[Any, ...], Any, Any, int]] | None = getattr(
        b, "_written_rounds", None
    )
    if counted is None:
        counted = []
        b._written_rounds = counted
    # A loop traced as one body and then written out (this one, too)
    # undoes its trace.
    counted[:] = [c for c in counted if all(v.rolled is not False and v is not loop for v in c[1])]
    total = rounds + sum(c[0] for c in counted)
    if total > _MOST_WRITTEN_OUT:
        return total
    counted.append((rounds, tuple(around), loop, prog, for_idx))
    return 0


def uncounted(b: Any, loop: _Loop) -> Any:
    """The rounds counted (``_charge``) in a trace of *loop* as one body
    that is undone (those with *loop* around them) are no longer counted:
    traced again, they count again; written out, its rounds count them.
    A callable that counts those of *loop* itself again, as it is written
    out; None where there are none."""
    counted = b._written_rounds
    own = [c for c in counted if c[2] is loop]
    counted[:] = [c for c in counted if c[2] is not loop and all(v is not loop for v in c[1])]
    return (lambda: counted.extend(own)) if own else None


def _outermost(tracer: PulseIREmitter, loop: _Loop) -> tuple[str, int | None] | None:
    """The (file, line) of the outermost loop around *loop* that is written
    out now, as its rounds differ (counted by ``_charge``); else None."""
    import sys

    from ._emitter import PulseIREmitter

    code = PulseIREmitter._loop.__code__
    on: set[int] = set()
    caller: Any = sys._getframe(1)
    while caller is not None:
        if caller.f_code is code:
            on.update(map(id, caller.f_locals["self"].stack))
        caller = caller.f_back
    for _, _, other, prog, for_idx in getattr(tracer.b, "_written_rounds", ()):
        if other is not loop and id(other) in on:
            where, line = prog.location(for_idx)[:2]
            return where, line
    return None


def _few(prog: Any, header: int, rounds: int) -> bool:
    """Whether the loop at *header* of *prog* has rounds and calls few
    enough that the default unroll threshold writes it out."""
    from ._unroll import DEFAULT_UNROLL_THRESHOLD

    if rounds > DEFAULT_UNROLL_THRESHOLD:
        return False
    return rounds * _calls(prog, header) <= DEFAULT_UNROLL_THRESHOLD


def _calls(prog: Any, header: int) -> int:
    """The calls of the body of the loop at *header* of *prog*, at least 1,
    as the unroll threshold counts them."""
    from . import _bytecode_normalize as bc

    calls = (bc.CALL, bc.CALL_KW, bc.CALL_EX)
    # A Region's list may hold the end of an if being traced in its place.
    instrs = getattr(prog, "base", prog).instrs
    body = instrs[header + 1 : instrs[header][1][0]]
    return max(sum(op in calls for op, _ in body), 1)


def _written_out(
    state: dict[Any, Any],
    loop: _Loop,
    crossing: list[str],
    tracer: PulseIREmitter | None = None,
) -> bool:
    """A loop whose rounds differ by a name or place on lines, or by a
    number an arm binds alone (with *tracer*: its rounds are counted,
    ``_charge``): written out, or kept with them carried where it has more
    than ``_MOST_WRITTEN_OUT`` rounds or its rounds do not fit."""
    crossing.clear()
    long = len(loop.rng) > _MOST_WRITTEN_OUT
    if not long and tracer is not None:
        roll = _roll_of(loop)
        long = roll is not None and bool(_charge(tracer, loop, roll["prog"], roll["for_idx"]))
    if long:
        crossed = state.get(loop)
        state[(loop,)] = crossed if crossed.__class__ is set else ()
        state[loop] = "long"
    return False


def _roll_of(loop: _Loop) -> dict[str, Any] | None:
    """The locals of the trace of *loop* as one body
    (``PulseIREmitter._roll``) on the stack."""
    import sys

    from ._emitter import PulseIREmitter

    roll = PulseIREmitter._roll.__code__
    caller: Any = sys._getframe(2)
    while caller is not None:
        if caller.f_code is roll and caller.f_locals.get("loop") is loop:
            found: dict[str, Any] = caller.f_locals
            return found
        caller = caller.f_back
    return None


def one_arm_entered(tracer: PulseIREmitter, name: str) -> None:
    """A measurement-conditioned if bound *name* in one arm only. Where
    that is in the body of a loop traced with *name* unbound although it
    had a value entering the loop (``PulseIREmitter._roll``, on the stack
    here), after the if *name* holds the value of the arm or the value the
    round before left, so each round leaves it otherwise than the first;
    unless the body binds it again, the rounds differ (``rounds_alike``).
    Traced with it carried, the body of a loop too long to write out
    leaves it without a value: a read of it is refused, with that reason."""
    import sys

    from ._emitter import PulseIREmitter

    roll = PulseIREmitter._roll.__code__
    caller: Any = sys._getframe(1)
    while caller is not None:
        if caller.f_code is roll:
            local = caller.f_locals
            unbound = local.get("unbound")
            if unbound and name in unbound and local.get("self") is tracer:
                _entered_unbound(tracer, local["loop"], name, unbound[name])
        caller = caller.f_back


def _entered_unbound(tracer: PulseIREmitter, loop: _Loop, name: str, value: Any) -> None:
    state = _state(tracer)
    crossed = state.get(loop)
    if crossed == "carried":
        # Its reasons are a DecodedCode or an object with its location.
        one_arm: dict[str, tuple[Any, int]] = tracer._one_arm
        where = one_arm.get(name)
        if where is not None and where[0].__class__ is not _Kept:
            # A number or a waveform an if chooses: written out, its values
            # would grow by one a round, past the most a choice holds.
            # (A bool and a NumPy scalar of a number are numbers.)
            chosen = isinstance(value, Number) or (
                value.__class__ is IRValue and value.vtype in ("f64", "i64", "waveform")
            )
            one_arm[name] = (_Kept(name, loop, where, chosen), 0)
    elif crossed is None or crossed.__class__ is set:
        if crossed is None:
            crossed = set()
            state[loop] = crossed
        crossed.add(name)
        tracer._lines.differ = True


class _Kept:
    """In place of the function a name bound in one arm only is noted with
    (``PulseIREmitter._undefined``): the reason a name an if of a loop too
    long to write out bound in one arm only, which had a value entering
    the loop, has none after it."""

    __slots__ = ("name", "loop", "where", "chosen")

    def __init__(self, name: str, loop: _Loop, where: tuple[Any, int], chosen: bool) -> None:
        self.name = name
        self.loop = loop
        self.where = where
        self.chosen = chosen

    def location(self, index: int) -> Any:
        from ._emitter import _MAX_CHOICE_VALUES, _UndefinedLocalError

        prog, at = self.where
        line = prog.location(at)[1]
        name = self.name
        loop = self.loop
        it = loop.it
        # A loop whose first round was written out: its rounds, not its rest.
        rounds = len(it.whole if it.__class__ is _Peeled else loop.rng)
        if self.chosen and rounds > _MAX_CHOICE_VALUES:
            # As the loop written out is refused, past its first rounds: the
            # value an if chooses holds one value per combination of the
            # outcomes of each round's if.
            e = CompilationError(
                f"the value the measurement-conditioned if at line {line} chose for {name!r} "
                f"would have more than {_MAX_CHOICE_VALUES} values, one for each combination "
                "of measurement outcomes it depends on; use it inside the arms of the ifs "
                "instead",
                code="limit_exceeded",
            )
            error = _UndefinedLocalError(name, str(e))
            error.__dict__.update(e.__dict__)
            raise error from None
        raise _UndefinedLocalError(
            name,
            f"{name!r} is assigned in only one arm of the measurement-conditioned if at line "
            f"{line}, in a loop of {rounds:,} rounds kept as one body, so the loop "
            "cannot carry it from one iteration to the next: after each round it holds the "
            "value of that arm or the value the round before left, which a loop kept as one "
            "body has no value for; assign it in both arms, or give an unroll_threshold of at "
            "least the loop's rounds times its calls to write the loop out round by round "
            + (
                f"(a loop of at most {_MOST_WRITTEN_OUT:,} rounds is written out without one)"
                if rounds > _MOST_WRITTEN_OUT
                else f"(at most {_MOST_WRITTEN_OUT:,} rounds of loops whose rounds differ are "
                "written out in a compile without one, and the loops written out before it "
                "or around it leave too few for its rounds)"
            ),
        )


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
