# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A loop that is left while the program runs: ``break`` in one arm of an
``if`` on a value known only then, directly in a ``for ... in range(...)``,
and what ``loop_exit=`` says to do with one on a control system that cannot
leave a counted loop early.

Loaded only when a trace comes to such an ``if``, or for a ``loop_exit=``,
so a kernel without one decodes and traces as before, and a kernel is
traced once.

The tracer traces a loop's round as one loop when the loop is over the
unroll threshold. Where that round comes to an ``if`` on a value known only
when the program runs, one arm of which goes back to the loop's header where
the other does not, the tracer asks this module for the refusal
(``left_or_refused``). If the other arm only leaves the loop, the answer is
instead what stops the tracer's own attempt, which the tracer undoes, and
the loop's iterator is replaced by one (``_Kept``) that, asked for the
loop's first value, traces the loop as one loop with a tracer that writes
``pulse.leave_if`` at the ``if``, and then says the loop is done. Only the
round is traced again, as the tracer traces any round again (it stops before
code that changes state); nothing outside the round is.

A loop under the unroll threshold is written out round by round, and by the
time its first round comes to the ``if`` nothing holds what the tracer was
at the loop's start: such a loop is refused, by name.

The interpreter's compiler writes ``break`` as: drop the loop's iterator,
then jump to the code after the loop, or, when little follows the loop, run
a copy of that code up to its return. So the rule names what the arm does,
not the keyword: a ``return`` that is the same instructions leaves the loop
too, and one that skips code after the loop does not.
"""

from __future__ import annotations

import contextvars
import dataclasses
import re
import struct
import sys
from typing import Any

from .._errors import InvalidTypeError, InvalidValueError, _hide
from ..compiler import _PASS_MAP, CompileOptions
from ._bytecode_normalize import (
    FOR_ITER,
    JUMP,
    JUMP_IF_FALSE,
    JUMP_IF_NONE,
    JUMP_IF_NOT_NONE,
    JUMP_IF_TRUE,
    LOAD_FAST,
    POP_TOP,
    RETURN,
    DecodedCode,
)
from ._emitter import (
    _BRANCH_TYPE_MESSAGE,
    _PACKED_BRANCH_MESSAGE,
    _REJOIN_MESSAGE,
    PulseIREmitter,
    _channel_values,
    _Loop,
    _NotMeasurement,
    _NotRollableError,
    _UndefinedLocalError,
)
from ._kernel import Kernel
from .ir_builder import LINEAR_TYPES, CompilationError, IRValue, Op, PythonIRBuilder

# pytest leaves this module's lines out of a PulseError's traceback.
__tracebackhide__ = _hide

_BRANCHES = (JUMP_IF_FALSE, JUMP_IF_TRUE, JUMP_IF_NONE, JUMP_IF_NOT_NONE, FOR_ITER)

# The records of the packed program for such a loop, written from here so
# that the packed builder holds nothing of them: [condition, 1 if the loop is
# left when the condition does not hold, 1 if the loop runs out its budget
# instead, the kernel line of the break, its file name's length in bytes,
# the name eight bytes to a word] where the round is left, and, after the loop's end, [n, each of
# the n values the loop carries as it was there (-1: none yet), the loop's n
# results].
# OpCodes
# BEGIN GENERATED packed-schema
_LEAVE_POINT = 47
_LEAVE_VALUES = 48
# END
# One word of a record.
_WORD = struct.Struct("=q")


# ── What an arm does ─────────────────────────────────────────────────


def _loop_around(instrs: Any, branch: int) -> tuple[int, int] | None:
    """(header, exit) of the innermost ``for`` whose body holds *branch*."""
    for index in range(branch - 1, -1, -1):
        op, arg = instrs[index]
        if op is FOR_ITER and arg[0] > branch:
            return index, arg[0]
    return None


def _tail_copy(instrs: Any, start: int, exit_index: int) -> bool:
    """Whether the instructions from *start* are those from *exit_index*
    up to its return: a copy of the code after the loop."""
    count = len(instrs)
    i, j = start, exit_index
    while i < count and j < count and instrs[i] == instrs[j]:
        op = instrs[i][0]
        if op is RETURN:
            return True
        if op is JUMP or op in _BRANCHES:
            return False
        i += 1
        j += 1
    return False


def _lands(instrs: Any, index: int) -> int:
    """Where control is once it reaches *index*: past the jumps that do
    nothing but go on. The interpreter's compiler sends a ``break`` straight
    there: to the header of the loop around, when the loop it leaves is the
    last statement of that loop's round."""
    count = len(instrs)
    hops = 0
    while index < count and instrs[index][0] is JUMP and hops < count:
        index = instrs[index][1]
        hops += 1
    return index


def _after_an_else(instrs: Any, start: int, exit_index: int) -> bool:
    """Whether the instructions from *start* up to their return are the end
    of those from *exit_index* up to theirs, and not all of them: a copy of
    the code after the loop's ``else`` block."""
    count = len(instrs)

    def straight(index: int) -> list[Any] | None:
        run = []
        while index < count:
            op = instrs[index][0]
            run.append(instrs[index])
            if op is RETURN:
                return run
            if op is JUMP or op in _BRANCHES:
                return None
            index += 1
        return None

    # A tail that is only the function's last return is also what a return
    # in the loop is: not told apart here (see _writes_break).
    tail, rest = straight(start), straight(exit_index)
    if tail is None or rest is None or not 2 < len(tail) < len(rest):
        return False
    return rest[len(rest) - len(tail) :] == tail


def _writes_break(prog: DecodedCode, index: int) -> bool:
    """Whether the source line of the instruction at *index* is a
    ``break``, where the source can be read."""
    import linecache

    line = prog.location(index)[1] if 0 <= index < len(prog.instrs) else None
    if line is None:
        return False
    return linecache.getline(prog.code.co_filename, line).strip().startswith("break")


# How the arm starting at *start* ends, for a loop whose code ends at
# *exit_index*: "leaves" (it only drops the iterator and goes where the
# loop's end goes), "else" (the same, past the loop's else block), "works"
# (it leaves the loop after other statements), "returns" (it returns past
# code that follows the loop), or None (anything else). What counts is where
# the arm goes, not which jump the interpreter's compiler wrote for it.
def _arm(instrs: Any, start: int, exit_index: int) -> str | None:
    count = len(instrs)
    end = _lands(instrs, exit_index)
    i = start
    while i < count and instrs[i][0] is POP_TOP:
        i += 1
    only_leaves = i > start
    if only_leaves:
        if _lands(instrs, i) == end:
            return "leaves"
        if i < count and instrs[i][0] is JUMP and instrs[i][1] > exit_index:
            return "else"
        if _tail_copy(instrs, i, exit_index):
            return "leaves"
        if _after_an_else(instrs, i, exit_index):
            return "else"
    # Straight on to the arm's last instruction.
    while i < count:
        op, arg = instrs[i]
        if op is JUMP:
            if arg >= exit_index:
                return "works"
            # Back to the header of a loop around, where the loop's end
            # goes too, after dropping the iterator.
            dropped = i > start and instrs[i - 1][0] is POP_TOP
            return "works" if dropped and _lands(instrs, arg) == end != exit_index else None
        if op is RETURN:
            # After work, a copy of the code after the loop still leaves it.
            back = i
            while back > start and instrs[back - 1][0] is not POP_TOP:
                back -= 1
            if back > start and _tail_copy(instrs, back, exit_index):
                return "works"
            return "returns"
        if op in _BRANCHES:
            return None
        i += 1
    return None


def _line(prog: DecodedCode, index: int) -> str:
    line = prog.location(index)[1] if 0 <= index < len(prog.instrs) else None
    return "?" if line is None else str(line)


def _own(view: DecodedCode) -> DecodedCode:
    """The function's own decoded code: a view of it while an if is traced
    holds the ends of the ifs being traced."""
    return getattr(view, "base", view)


def _cannot_stay(prog: DecodedCode, branch: int, header: int) -> CompilationError:
    var = prog.instrs[header + 1][1]
    body = prog.instrs[header : prog.instrs[header][1][0]]
    if any(arg == "expectation" for _, arg in body):
        # Such a loop holds a statement only written out, which it cannot be.
        from ._expectation import _not_yet

        return _not_yet(
            f"in a loop that is left when the program runs (line {_line(prog, branch)})"
        )
    return CompilationError(
        f"this loop is left when the program runs (line {_line(prog, branch)}), so it must stay "
        "one loop, and it cannot: it does not run over a range, its body reads the loop "
        f"variable {var!r} or updates a name in place (`+=`), or a round changes a Python "
        "value the next round reads (a counter, a list it adds to, a tone it fetches with "
        "`line.tones[...]`), or binds again a name that holds a condition on results as the "
        "loop begins (`c = not m`)",
        code="runtime_value",
        fix="loop over range(n), keep in the loop only what every round does alike (fetch a "
        "tone before the loop), and test a result itself (`if not m: break`) where a round "
        "binds the condition again",
    )


def left_or_refused(tracer: Any, view: DecodedCode, branch: int, start: int) -> BaseException:
    """For *tracer*, the refusal for the ``if`` at ``view.instrs[branch]`` whose arm
    starting at *start* went back to a loop's header where the other arm
    does not: what the other arm does that a loop left at run time may not,
    or why its loop cannot be one."""
    from ._conditions import rejoin_error

    error = rejoin_error(view, branch)
    if error.args[0] != _REJOIN_MESSAGE:
        return error
    prog = _own(view)
    instrs = prog.instrs
    loop = _loop_around(instrs, branch)
    target = instrs[branch][1]
    if loop is None or target.__class__ is not int:
        return error
    header, exit_index = loop
    if _pair(instrs, branch, exit_index) is not None:
        return _kept_or_refused(tracer, prog, branch, header, exit_index, paired=True)
    # Either arm may be the one that leaves: the one whose trace stopped
    # (it left the round), or the other (this one went back to the header).
    other = branch + 1 if start == target else target
    how = _arm(instrs, other, exit_index)
    if how is None:
        other = start
        how = _arm(instrs, other, exit_index)
    if how is None:
        # Neither arm leaves by itself: an if in one of them may.
        for inner in _leaving_ifs(instrs, header, exit_index):
            if inner > branch and _in_an_arm(instrs, inner, header):
                return _several(prog, inner, header, exit_index)
    if how == "returns" and _writes_break(prog, other):
        # A break past the loop's else block, with nothing after the block.
        how = "else"
    if how == "leaves":
        return _kept_or_refused(tracer, prog, branch, header, exit_index)
    if how == "else":
        return CompilationError(
            "`for ... else` on a loop that is left when the program runs is not supported: "
            f"the break of line {_line(prog, branch)} would skip the else block only then",
            code="unsupported_construct",
            fix="test the condition again after the loop instead of the else block",
        )
    if how == "works":
        return CompilationError(
            f"the arm of the if at line {_line(prog, branch)} that leaves the loop also runs "
            f"other statements (line {_line(prog, other)}); an arm that leaves a loop when "
            "the program runs may hold only `break`",
            code="runtime_value",
            fix="run them after the loop under the same condition: the value it tests "
            "still holds there",
        )
    if how == "returns":
        return CompilationError(
            f"this return skips the rest of the kernel (line {_line(prog, exit_index)}) only "
            "when the program runs",
            code="runtime_value",
            fix="leave the loop with `break` and branch after the loop",
        )
    return error


# ── What a compilation does with one ─────────────────────────────────

#: ``loop_exit=``: what a loop that is left at run time compiles to on a
#: control system that cannot leave a counted loop early.
LOOP_EXITS = ("run_out", "host")


class _LoopExit:
    """A compilation's ``loop_exit=``, first among its passes: the options
    are then equal only to others with the same one, and whatever copies
    them (a control system put in, unit warnings, idle replacement) keeps
    it. As a pass it is ``pulse-run-out-loops``, which finds nothing to do:
    the module built from the kernel has run its loops out already."""

    __slots__ = ("loop_exit",)

    def __init__(self, loop_exit: str) -> None:
        self.loop_exit = loop_exit

    def __repr__(self) -> str:
        return f"loop_exit={self.loop_exit!r}"

    def __reduce__(self) -> tuple[Any, ...]:
        return (_exit_named, (self.loop_exit,))


def _exit_named(loop_exit: str) -> _LoopExit:
    return _EXITS[loop_exit]


_EXITS = {name: _LoopExit(name) for name in LOOP_EXITS}
for _exit in _EXITS.values():
    _PASS_MAP[_exit] = "pulse-run-out-loops"  # type: ignore[index]

# The loop_exit= of the compilation that is tracing now, in this thread:
# set by the kernel that compiles (_LoopExitKernel._specialize) for as long
# as it does, and read where a trace comes to an if that leaves a loop.
_COMPILING: contextvars.ContextVar[str | None] = contextvars.ContextVar("loop_exit", default=None)


def _given(options: CompileOptions) -> str | None:
    """The ``loop_exit=`` of *options*, if they have one."""
    first: Any = options.passes[:1]
    if first and first[0].__class__ is _LoopExit:
        return str(first[0].loop_exit)
    return None


def _checked(loop_exit: Any, unroll_threshold: Any) -> None:
    message = f"loop_exit must be one of {', '.join(map(repr, LOOP_EXITS))}, got {loop_exit!r}"
    if not isinstance(loop_exit, str):
        raise InvalidTypeError(message)
    if loop_exit not in LOOP_EXITS:
        raise InvalidValueError(message)
    if unroll_threshold is not None and unroll_threshold != 0:
        raise InvalidValueError(
            "loop_exit= keeps every loop of the compilation one loop, which is "
            f"unroll_threshold=0; got unroll_threshold={unroll_threshold!r}"
        )


def with_loop_exit(options: CompileOptions, loop_exit: str) -> CompileOptions:
    """*options*, for a compilation with ``loop_exit=`` *loop_exit*: it is
    the first of their passes, and they keep every loop one loop (an unroll
    threshold of 0), a short one that is left when the program runs too."""
    passes = options.passes[1:] if _given(options) is not None else options.passes
    return dataclasses.replace(
        options,
        passes=(_EXITS[loop_exit], *passes),  # type: ignore[arg-type]
        unroll_threshold=0,
    )


def _chosen(options: CompileOptions, loop_exit: str) -> CompileOptions:
    """*options* with a kernel's own ``loop_exit=``, unless the compilation
    gave one."""
    return options if _given(options) is not None else with_loop_exit(options, loop_exit)


def _choice(builder: Any) -> str | None:
    """The ``loop_exit=`` of the compilation tracing into *builder*; a
    builder that is not a compilation's may say its own."""
    said: str | None = vars(builder).get("loop_exit")
    return _COMPILING.get() if said is None else said


class _LoopExitKernel(Kernel[Any]):
    """A kernel with a ``loop_exit=``: every compilation of it has the
    kernel's choice, unless it gives its own, and says so while it traces."""

    loop_exit: str
    # The kernel this one is a twin of (compile's keyword on a kernel that
    # says nothing, or something else), else None.
    _twin_of: Any = None

    # What Kernel sets is kept as it is set; what it reads makes the options
    # the kernel's.
    @property
    def _dispatcher_type(self) -> Any:
        base = vars(self)["_dispatcher_type"]
        loop_exit = self.loop_exit

        def dispatcher(kernel: Any, options: CompileOptions, capacity: Any) -> Any:
            return base(kernel, _chosen(options, loop_exit), capacity)

        return dispatcher

    @_dispatcher_type.setter
    def _dispatcher_type(self, base: Any) -> None:
        vars(self)["_dispatcher_type"] = base

    # Every compilation of the kernel comes through here, with the options
    # it builds with (idle replacement's too).
    def _specialize(self, values: tuple[Any, ...], target: Any, options: CompileOptions) -> Any:
        said = _COMPILING.set(_given(options) or self.loop_exit)
        try:
            return super()._specialize(values, target, options)
        finally:
            _COMPILING.reset(said)

    def __reduce__(self) -> Any:
        plain = self._twin_of
        if plain is None:
            return super().__reduce__()
        return (_twin, (plain, self.loop_exit))


def choosing(wrap: Any, fn: Any, loop_exit: Any) -> Any:
    """For ``@kernel(loop_exit=...)``: *wrap*, the decorator, whose kernel
    also has the choice; applied to *fn* if it is given."""
    _checked(loop_exit, None)

    def chosen(f: Any, /) -> Any:
        kernel = wrap(f)
        _checked(loop_exit, kernel.unroll_threshold)
        kernel.loop_exit = loop_exit
        kernel.__class__ = _LoopExitKernel
        # The kernel's own compilations, those of its calls.
        own = kernel._dispatch
        own.options = _chosen(own.options, loop_exit)
        return kernel

    return chosen if fn is None else chosen(fn)


def _twin(kernel: Any, loop_exit: str) -> Any:
    """*kernel* as a kernel with ``loop_exit=`` *loop_exit*: itself if that
    is its own, else a twin of it (the same function, parameters and traced
    programs) that says so while it compiles, made once."""
    if getattr(kernel, "loop_exit", None) == loop_exit:
        return kernel
    twins = vars(kernel).get("_loop_exit_twins")
    if twins is None:
        twins = kernel._loop_exit_twins = {}
        # kernel.cache_clear() clears its twins' specializations too (the
        # traced programs are one dictionary).
        kernel._dispatch._twins = twins
    twin = twins.get(loop_exit)
    if twin is None:
        twin = object.__new__(_LoopExitKernel)
        held = vars(twin)
        held.update(vars(kernel))
        for own_only in ("_pickle_token", "_pickled_fn", "_loop_exit_twins"):
            held[own_only] = None
        twin.loop_exit = loop_exit
        twin._twin_of = kernel
        own = kernel._dispatch
        twin._dispatch = twin._dispatcher_type(twin, own.options, own._capacity)
        twins[loop_exit] = twin
    return twin


def compiling(
    kernel: Any, options: CompileOptions, loop_exit: Any, unroll_threshold: Any
) -> tuple[Any, CompileOptions]:
    """For ``compile(kernel, loop_exit=...)``: the kernel to compile and
    its options. *unroll_threshold* is what ``compile`` was given."""
    _checked(loop_exit, kernel.unroll_threshold if unroll_threshold is None else unroll_threshold)
    return _twin(kernel, loop_exit), with_loop_exit(options, loop_exit)


def _refused(prog: DecodedCode, index: int, loop_exit: Any) -> CompilationError:
    """The refusal of a loop that is left at run time: no control system
    leaves a counted loop early yet, and nothing else is done unless the
    compilation says so."""
    line = _line(prog, index)
    if loop_exit == "host":
        return CompilationError(
            f'loop_exit="host" is not available yet: the loop left at line {line} cannot be '
            "left by the host stopping and restarting the program",
            code="control_system",
            fix='compile with loop_exit="run_out" to run the rest of its budget as waits',
        )
    return CompilationError(
        f"this loop is left when the program runs (line {line}), and the control system "
        'cannot leave a counted loop early (it does not support "loop_exit")',
        code="control_system",
        fix="say what to do instead with loop_exit=..., on pulse.compile or on the "
        "@pulse.kernel that is compiled (the choice is the compilation's: a kernel called "
        'from another is compiled with its caller, not with its own): "run_out" runs the '
        "rounds that remain as waits, so the program always lasts its whole budget; "
        '"host", where the host stops and restarts the program, is not available yet',
    )


def _nested(prog: DecodedCode, branch: int) -> CompilationError:
    """The refusal of a loop left by the control system at the if at
    *branch* inside another loop kept as a loop."""
    error = CompilationError(
        f"this loop is left when the program runs (line {_line(prog, branch)}) inside another "
        "loop that stays a loop, which the control system cannot leave it in yet",
        code="unsupported_construct",
        fix='compile with loop_exit="run_out" to run the rest of its budget as waits, or '
        "have the other loop written out: an unroll threshold that it is within and this "
        "loop's budget is over, or its code written once for each of its rounds",
    )
    error.pulse_source = (prog, branch)  # type: ignore[attr-defined]
    return error


def refused_schedule(schedule: str, builder: Any) -> CompilationError | None:
    """The refusal of *schedule*, rcp or alap_rcp, for a program whose
    trace into *builder* kept a loop that the control system leaves at run
    time: those schedules do not place one yet."""
    kept = vars(builder).get("kept_exits")
    if not kept:
        return None
    prog, branch = kept[0]
    error = CompilationError(
        f"schedule={schedule!r} does not place a loop that is left when the program runs "
        f"(line {_line(prog, branch)}) yet",
        code="unsupported_construct",
        fix='compile with schedule="asap" or "alap", or with loop_exit="run_out" to run '
        "the rest of its budget as waits",
    )
    error.pulse_source = (prog, branch)  # type: ignore[attr-defined]
    # Refused after the trace: the note and location name the line here.
    from ._emit_errors import add_source_note

    add_source_note(error)
    return error


def unalike_rounds(text: str, schedule: str, builder: Any) -> CompilationError | None:
    """The refusal of a kept loop left at run time whose rounds the
    schedule *text* failed with could not place alike, or of more such loops
    than the schedule counts, or None for any other failure. The loop is the
    one at the line the text names."""
    kept = vars(builder).get("kept_exits")
    many = re.search(r"more than (\d+) loops in this kernel can be left while it runs", text)
    if kept and many:
        return _too_many_left(int(many[1]), kept)
    marker = "which is left at run time, are not placed alike"
    if not kept or marker not in text:
        return None
    at = re.search(r'loc\("[^"]*":(\d+):\d+\): the rounds of this loop, ' + marker, text)
    named = [(prog, branch) for prog, branch in kept if at and _line(prog, branch) == at[1]]
    prog, branch = (named or kept)[0]
    if schedule == "alap":
        why = (
            "under alap, a round's ops are as late as what follows them allows, and the "
            "last round is followed by something else"
        )
        fix = (
            'compile with schedule="asap", end each round with a sync of every line its '
            "ops use and give those lines the same length after the break, state the "
            'rounds\' period with round_period, or compile with loop_exit="run_out"'
        )
    else:
        why = "a round's ops do not start where the round before started them"
        fix = (
            "end each round with a sync of every line its ops use, state the rounds' "
            'period with round_period, or compile with loop_exit="run_out"'
        )
    error = CompilationError(
        f"schedule={schedule!r} places the rounds of a loop that is left when the program "
        f"runs (line {_line(prog, branch)}) apart from each other, and such a loop's "
        f"rounds must be placed alike: {why}",
        code="unsupported_construct",
        fix=fix,
    )
    error.pulse_source = (prog, branch)  # type: ignore[attr-defined]
    from ._emit_errors import add_source_note

    add_source_note(error)
    return error


def _too_many_left(most: int, kept: list[tuple[Any, Any]]) -> CompilationError:
    """The refusal of a kernel with more than *most* loops left at run time
    (*kept*, their breaks), at the first past them."""
    prog, branch = kept[min(most, len(kept) - 1)]
    error = CompilationError(
        f"more than {most} loops in this kernel can be left when the program runs: when "
        "what follows them starts depends on which of them run all their rounds, and the "
        f"schedule counts that for at most {most} such loops",
        code="limit_exceeded",
        fix='split the kernel, or compile with loop_exit="run_out" to run the rest of '
        "each loop's budget as waits",
    )
    error.pulse_source = (prog, branch)  # type: ignore[attr-defined]
    from ._emit_errors import add_source_note

    add_source_note(error)
    return error


def _keeps(builder: Any) -> bool:
    """Whether *builder* is not a compilation's and keeps the op: the
    in-memory one, and one that says so."""
    return isinstance(builder, PythonIRBuilder) or bool(vars(builder).get("keeps_left_loops"))


# ── The loop, kept ───────────────────────────────────────────────────

_LOOP = PulseIREmitter._loop.__code__
_LEFT: dict[Any, Any] = {}


def left_tracer(base: Any) -> Any:
    """The tracer *base* that writes ``pulse.leave_if`` at the ifs that
    leave the loop it is keeping; a tracer becomes one in place (it has
    the same slots), and its helpers' tracers are of its type."""
    if issubclass(base, _Left):
        return base
    made = _LEFT.get(base)
    if made is None:
        made = _LEFT[base] = type(f"Left{base.__name__}", (_Left, base), {"__slots__": ()})
    return made


def _leaving_ifs(instrs: Any, for_idx: int, exit_idx: int) -> tuple[int, ...]:
    """The ifs directly in the round of the loop at *for_idx* with an arm
    that only leaves the loop."""
    return tuple(
        index
        for index in range(for_idx + 1, exit_idx)
        if instrs[index][0] in (JUMP_IF_FALSE, JUMP_IF_TRUE)
        and _loop_around(instrs, index) == (for_idx, exit_idx)
        and "leaves"
        in (_arm(instrs, instrs[index][1], exit_idx), _arm(instrs, index + 1, exit_idx))
    )


@dataclasses.dataclass(frozen=True)
class _Pair:
    """Two measurement tests that share a loop exit.

    ``second`` indexes the second jump and ``name`` is the local it tests.
    ``negate_first`` and ``negate_second`` select which bits to invert before
    combining them with ``op``. ``resume`` is the instruction index to continue
    at when the loop does not break.
    """

    second: int
    name: str
    op: str
    negate_first: bool
    negate_second: bool
    resume: int


def _pair(instrs: Any, first: int, end: int) -> _Pair | None:
    """Two tests with a shared break or a shared continuation.

    Only look through a local load. Executing a call (in particular another
    readout) on the short-circuited path would change the program.
    """
    op, target = instrs[first]
    if op not in (JUMP_IF_TRUE, JUMP_IF_FALSE):
        return None
    for load, other in ((first + 1, target), (target, first + 1)):
        if not first < load < end - 1 or instrs[load][0] is not LOAD_FAST:
            continue
        second = load + 1
        jump, dest = instrs[second]
        if jump not in (JUMP_IF_TRUE, JUMP_IF_FALSE):
            continue
        on_jump = _arm(instrs, dest, end) == "leaves"
        leave, resume = (dest, second + 1) if on_jump else (second + 1, dest)
        if not on_jump and _arm(instrs, leave, end) != "leaves":
            continue
        shared = _lands(instrs, other)
        either = shared == _lands(instrs, leave)
        if not either and shared != _lands(instrs, resume):
            continue
        # For 'or' the first true result leaves; for 'and' it tests the second.
        first_true = (op is JUMP_IF_TRUE) == (target == other)
        return _Pair(
            second,
            instrs[load][1],
            "or" if either else "and",
            first_true != either,
            (jump is JUMP_IF_TRUE) != on_jump,
            resume,
        )
    return None


def _combined(builder: Any, pair: _Pair, first: IRValue, second: IRValue) -> IRValue:
    """Build the single i1 consumed by the leave point in either trace."""

    def bit(value: IRValue, invert: bool) -> IRValue:
        if isinstance(builder, PythonIRBuilder):
            result = builder.emit("pulse.is_set", (value,), ("i1",))[0]
            if invert:
                one = builder.emit("arith.constant", (), ("i1",), {"value": True})[0]
                result = builder.emit("arith.xori", (result, one), ("i1",))[0]
            return result
        vid = builder.is_set(value.vid)
        if invert:
            vid = builder.compare_bits("==", vid, builder.bit_constant(False))
        return IRValue(vid, "i1")

    a, b = bit(first, pair.negate_first), bit(second, pair.negate_second)
    if isinstance(builder, PythonIRBuilder):
        return builder.emit(f"arith.{pair.op}i", (a, b), ("i1",))[0]
    return IRValue(builder.compare_bits(pair.op, a.vid, b.vid), "i1")


def _several(prog: DecodedCode, index: int, header: int, exit_index: int) -> CompilationError:
    """The refusal of an if that leaves the loop inside an arm of another
    if of the round, or after one that left: a second place where the loop
    is left, or a condition of several values."""
    instrs = prog.instrs
    line = _line(prog, index)
    target = instrs[index][1]
    leaving = target if _arm(instrs, target, exit_index) == "leaves" else index + 1
    for earlier in _leaving_ifs(instrs, header, exit_index):
        if earlier >= index:
            break
        for start in (instrs[earlier][1], earlier + 1):
            if start != leaving and _arm(instrs, start, exit_index) == "leaves":
                return CompilationError(
                    "this loop is left when the program runs at two places (lines "
                    f"{_line(prog, earlier)} and {line}); a loop is left at one place",
                    code="runtime_value",
                    fix="keep one `if ...: break` in the loop, and test the other "
                    "condition after it",
                )
    return CompilationError(
        f"the loop is left (line {line}) on a condition of several values that cannot be "
        "combined into one exit",
        code="runtime_value",
        fix="store both measurement results before the test and use `if a and b: break` "
        "or `if a or b: break`",
    )


def _too_short(
    prog: DecodedCode, branch: int, count: int, threshold: int, nested: bool
) -> CompilationError:
    # Inside another loop, keeping every loop one loop would keep that one
    # too, which is refused (_nested): the budget is what can change.
    fix = (
        "give the loop a budget over the unroll threshold, so that it stays one loop while "
        'the loop around it is written out, or compile with loop_exit="run_out"'
        if nested
        else "compile with unroll_threshold=0, which keeps every loop one loop, or give the "
        "loop a larger budget"
    )
    return CompilationError(
        f"this loop is left when the program runs (line {_line(prog, branch)}), and it is short "
        f"enough to be written out round by round ({count} round{'s' if count != 1 else ''}, "
        f"with an unroll threshold of {threshold}), which a loop that is left when the program "
        "runs cannot be",
        code="runtime_value",
        fix=fix,
    )


def _innermost(stack: Any) -> Any:
    """The loop whose round a tracer with *stack* is in, if it is over a
    range."""
    for value in reversed(stack):
        if value.__class__ is _Loop:
            return value
    return None


def _open_ifs(builder: Any) -> int:
    """How many ifs are open in *builder* inside the innermost open loop."""
    flow = getattr(builder, "flow", None)
    count = 0
    if flow is not None:
        for _, is_loop in reversed(flow):
            if is_loop:
                break
            count += 1
        return count
    depth = 0
    for op in reversed(builder.ops):
        kind = op.kind
        if kind in ("scf.for_end", "scf.if_end"):
            depth += 1
        elif kind in ("scf.for", "scf.if"):
            if depth:
                depth -= 1
            elif kind == "scf.for":
                break
            else:
                count += 1
    return count


def _in_an_arm(instrs: Any, branch: int, header: int) -> bool:
    """Whether the if at *branch* is inside an arm of another if of the
    round of the loop at *header*: the arm that if falls into, or the arm
    it jumps to, which the first arm's last jump goes past."""
    for index in range(header + 1, branch):
        op, target = instrs[index]
        if op is not JUMP_IF_FALSE and op is not JUMP_IF_TRUE:
            continue
        if target > branch:
            return True
        if index < target and instrs[target - 1][0] is JUMP and instrs[target - 1][1] > branch:
            return True
    return False


def _kept_or_refused(
    tracer: Any,
    prog: DecodedCode,
    branch: int,
    header: int,
    exit_index: int,
    *,
    paired: bool = False,
) -> BaseException:
    """For the if at *branch*, one arm of which only leaves the loop at
    *header*: what stops the tracer's attempt at the loop as one loop, with
    the loop set to be kept (``_Kept``), or the refusal."""
    # The loop is the innermost on the tracer's own stack, and the tracer is
    # in its attempt at it as one loop exactly while it has not decided
    # (``rolled`` is None); else the loop is being written out.
    loop = _innermost(tracer.stack)
    builder = tracer.b
    # The if itself is open; another open one holds it in an arm.
    ifs_open = _open_ifs(builder)
    if loop is not None and loop.rolled is None:
        if ifs_open > 1 and not paired:
            # A short-circuit test can have both arms open when the inner
            # test reaches the loop header. Let the outer test inspect it.
            for outer in range(header + 1, branch):
                pair = _pair(prog.instrs, outer, exit_index)
                if pair is not None and pair.second == branch:
                    return _NotRollableError()
            return _several(prog, branch, header, exit_index)
        if loop.it.__class__ is _Kept:
            return _cannot_stay(prog, branch, header)
        if not _keeps(builder) and _choice(builder) is None:
            # Left by the control system: its schedule takes the loop at the
            # top of the program only, and only placed as asap or alap
            # place it (refused_schedule()).
            if any(
                value.__class__ is _Loop and value is not loop and value.rolled is not False
                for value in tracer.stack
            ):
                return _nested(prog, branch)
            vars(builder).setdefault("kept_exits", []).append((prog, branch))
        # The attempt is undone by the tracer, which then asks the loop for
        # its first value.
        loop.it = _Kept()
        return _NotRollableError()
    if ifs_open > 1 and _in_an_arm(prog.instrs, branch, header):
        return _several(prog, branch, header, exit_index)
    # Written out: for one of the reasons a loop cannot stay one loop, or
    # because it is short. A compilation that does not say what to do with
    # the loop is told that first.
    if not _keeps(builder):
        loop_exit = _choice(builder)
        if loop_exit == "host":
            return _refused(prog, branch, loop_exit)
    if (
        loop is not None
        and not prog.instrs[header][1][1]
        and tracer._can_roll
        and tracer._unrolls(loop, prog, header, exit_index)
    ):
        nested = any(value.__class__ is _Loop and value is not loop for value in tracer.stack)
        return _too_short(prog, branch, len(loop.rng), tracer._unroll, nested)
    return _cannot_stay(prog, branch, header)


class _Kept:
    """In place of the iterator of a loop whose round, traced as one loop,
    came to an if on a value known only when the program runs that leaves
    it. The tracer has undone that trace and asks for the loop's first
    value: the loop is traced as one loop that is left at the if, and is
    then done; if it cannot be, its rounds are those of its range, and the
    first of them comes to the if and its refusal."""

    __slots__ = ()

    def __iter__(self) -> _Kept:
        return self

    def __next__(self) -> Any:
        frame = sys._getframe(1)
        held = frame.f_locals
        loop = held["loop"]
        if frame.f_code is _LOOP and _keep(held["self"], held["prog"], held["pc"] - 1, loop):
            raise StopIteration
        loop.it = rounds = iter(loop.rng)
        return next(rounds)


def _keep(tracer: Any, prog: Any, for_idx: int, loop: Any) -> bool:
    own = _own(prog)
    instrs = own.instrs
    exit_idx = instrs[for_idx][1][0]
    builder = tracer.b
    rounds = vars(builder).setdefault("left_rounds", [])
    plain = tracer.__class__
    tracer.__class__ = left_tracer(plain)
    frame = _Round(loop, own.code, for_idx, _leaving_ifs(instrs, for_idx, exit_idx))
    rounds.append(frame)
    try:
        kept = tracer._roll(loop, prog, for_idx, exit_idx)
    finally:
        rounds.pop()
        frame.live = False
    if kept and frame.placed:
        # Left at run time, and one loop: nothing more of it is traced.
        frame.after(tracer, prog, for_idx)
        return True
    if not vars(builder).get("left_unbound"):
        tracer.__class__ = plain
    return bool(kept)


class _Round:
    """The round of a loop that may be left at run time, while it is traced
    as one loop: the ifs that would leave it; what the loop's lines and
    lists hold as the round begins; and, once the trace is at such an
    ``if`` on a value known only when the program runs, what they and the
    names hold there."""

    __slots__ = (
        "loop",
        "code",
        "header",
        "ifs",
        "entering",
        "lists",
        "names",
        "live",
        "watching",
        "placed",
        "mark",
        "branch",
        "locals",
        "there",
        "opens",
        "sites",
    )

    def __init__(self, loop: Any, code: Any, header: int, ifs: tuple[int, ...]) -> None:
        # The loop itself: a call of the same function inside the round has
        # a loop of the same code and header, and its own record.
        self.loop = loop
        self.code = code
        self.header = header
        self.ifs = ifs
        self.live = True
        # While the builder's emit is watched for the loop's end.
        self.watching = False
        self.placed = False
        self.mark: int | None = None
        self.branch = -1
        self.entering: Any = ()
        self.lists: Any = ()
        self.names: frozenset[str] = frozenset()
        self.locals: dict[str, Any] = {}
        self.there: dict[int, Any] = {}
        # Where each loop open in the builder began.
        self.opens: list[int] = []
        # The path states of the qudits that can be moved at the ``if``
        # (_sites.Sites), where the trace has them.
        self.sites: Any = None

    def begin(self, tracer: Any, unbound: Any) -> None:
        """One trace of the round begins (the tracer may trace it again)."""
        self.entering = _channel_values(tracer._lines.held)
        # The names bound as the round begins: not those its trace leaves
        # unbound, which the round binds before it reads them.
        names = tracer.locals
        if unbound:
            names = {n: v for n, v in names.items() if n not in unbound}
        self.lists = [(v, list(v)) for v in names.values() if v.__class__ is list]
        self.names = frozenset(names)
        self.placed = False
        self.mark = None
        self.branch = -1
        self.locals = {}
        self.there = {}
        del self.opens[:]
        self.sites = None

    def after(self, tracer: Any, prog: Any, for_idx: int) -> None:
        """The loop is kept and left at run time: how many rounds ran is
        known only when the program runs, and a name first bound after the
        if has no value when the loop is left in its first round."""
        unbound_after = vars(tracer.b).setdefault("left_unbound", {})
        scope = id(tracer.locals)
        line = _line(_own(prog), self.branch)
        var = prog.instrs[for_idx + 1][1]
        tracer.locals.pop(var, None)
        if self.sites is not None:
            # Left at the if: the qudits that can be moved are where they
            # were there, or where the rounds end.
            tracer._lines.sites.left(tracer, self.sites)
        unbound_after[(scope, var)] = (
            f"the loop variable {var!r} is read after a loop that is left when the program "
            f"runs (line {line}): how many rounds ran is known only then"
        )
        late = [n for n in tracer.locals if n not in self.locals and n not in self.names]
        for name in late:
            del tracer.locals[name]
            unbound_after[(scope, name)] = (
                f"{name!r} is first assigned after the if that leaves the loop (line {line}), so "
                "it has no value after the loop when the loop is left in its first round; "
                "assign it before the loop, or before that if"
            )

    def leave(self, tracer: Any, mark: int, branch: int) -> None:
        """The trace is at the ``if`` that leaves the loop."""
        self.mark = mark
        self.branch = branch
        self.locals = dict(tracer.locals)
        held = getattr(tracer._lines, "sites", None)
        if held is not None:
            self.sites = held.paths(tracer)
        # By what entered the loop there: what is there now.
        there = self.there
        for cell, before in self.entering:
            there[id(before)] = cell.value
        for obj, held in self.lists:
            for old, now in zip(held, obj, strict=False):
                if old.__class__ is IRValue and now.__class__ is IRValue:
                    there.setdefault(id(old), now)

    def close(self, tracer: Any, inits: Any, results: Any, attrs: Any) -> None:
        """The loop has closed with *inits* entering it and *results*
        leaving it: its ``pulse.leave_if`` takes each carried value as it
        was at the ``if``."""
        if not self.live or self.mark is None or self.placed:
            return
        self.placed = True
        labels = (attrs or {}).get("iter_args", ())
        values = []
        for init, result, label in zip(inits, results, labels, strict=True):
            value = None
            if label.isidentifier():
                # A name: what it holds there, a line or tone as its
                # channel has it.
                value = self.locals.get(label)
                if value.__class__ is not IRValue:
                    value = None
                elif value.vtype in LINEAR_TYPES and value.chan is not None:
                    value = self.there.get(id(_before(self.entering, value.chan)), value)
            if value is None:
                value = self.there.get(id(init))
            if value is None or value.vtype != result.vtype:
                # Not bound yet there: what entered the round.
                value = init
            values.append(value)
        builder = tracer.b
        if isinstance(builder, PythonIRBuilder):
            # The in-memory builder lists the op with the values as they
            # are there; the rest of the round names them as before.
            made = builder.ops[self.mark]
            builder.ops[self.mark] = Op(made.kind, (made.operands[0], *values), (), made.attrs)
        else:
            builder._record(
                _LEAVE_VALUES, [len(values), *(v.vid for v in values), *(r.vid for r in results)]
            )


def _before(entering: Any, chan: Any) -> Any:
    for cell, before in entering:
        if cell is chan:
            return before
    return None


def _in_loop(builder: Any) -> bool:
    """Whether the region open in *builder* is a loop's body."""
    flow = getattr(builder, "flow", None)
    if flow is not None:
        return bool(flow) and bool(flow[-1][1])
    depth = 0
    for op in reversed(builder.ops):
        kind = op.kind
        if kind in ("scf.for_end", "scf.if_end"):
            depth += 1
        elif kind in ("scf.for", "scf.if"):
            if depth == 0:
                return bool(kind == "scf.for")
            depth -= 1
    return False


class _Left:
    """Mixed into a tracer while it keeps a loop that may be left at run
    time, and from then on if one is."""

    __slots__ = ()

    def _roll(
        self: Any,
        loop: Any,
        prog: Any,
        for_idx: int,
        exit_idx: int,
        hoisted: bool = False,
        unbound: Any = None,
        entered: Any = None,
    ) -> bool:
        rounds = vars(self.b).get("left_rounds")
        frame = rounds[-1] if rounds else None
        if frame is None or frame.loop is not loop:
            return super()._roll(loop, prog, for_idx, exit_idx, hoisted, unbound, entered)  # type: ignore[misc, no-any-return]
        builder = self.b
        frame.begin(self, unbound)
        if frame.watching:
            # The tracer's own next trace of the round: with a result that
            # is held elsewhere too given a value of its own, with channels
            # acquired before the loop, with names unbound.
            return super()._roll(loop, prog, for_idx, exit_idx, hoisted, unbound, entered)  # type: ignore[misc, no-any-return]
        frame.watching = True
        emit = builder.emit
        had = "emit" in vars(builder)
        opens = frame.opens

        def watched(
            kind: str,
            operands: tuple[Any, ...] = (),
            result_types: tuple[str, ...] = (),
            attrs: dict[str, Any] | None = None,
        ) -> tuple[Any, ...]:
            # A loop whose trace was undone began at or after here.
            at = builder.mark()
            while opens and opens[-1] >= at:
                opens.pop()
            if kind == "scf.for":
                opens.append(at)
            results: tuple[Any, ...] = emit(kind, operands, result_types, attrs)
            if kind == "scf.for_end":
                if opens:
                    opens.pop()
                if not opens:
                    frame.close(self, operands, results, attrs)
            return results

        builder.emit = watched
        try:
            return super()._roll(loop, prog, for_idx, exit_idx, hoisted, unbound, entered)  # type: ignore[misc, no-any-return]
        finally:
            frame.watching = False
            if vars(builder).get("emit") is watched:
                if had:
                    builder.emit = emit
                else:
                    del builder.emit

    def _undefined(self: Any, name: str) -> Any:
        unbound_after = vars(self.b).get("left_unbound")
        message = unbound_after.get((id(self.locals), name)) if unbound_after else None
        if message is None:
            return super()._undefined(name)  # type: ignore[misc]
        return _UndefinedLocalError(name, message)

    def _runtime_branch(self: Any, prog: Any, index: int, cond: Any, jump_if_true: bool) -> int:
        rounds = vars(self.b).get("left_rounds")
        frame = rounds[-1] if rounds else None
        if frame is None or frame.code is not prog.code or frame.loop is not _innermost(self.stack):
            return super()._runtime_branch(prog, index, cond, jump_if_true)  # type: ignore[misc, no-any-return]
        own = _own(prog)
        instrs = own.instrs
        header = frame.header
        exit_index = instrs[header][1][0]
        pair = _pair(instrs, index, exit_index)
        if pair is None and index not in frame.ifs:
            return super()._runtime_branch(prog, index, cond, jump_if_true)  # type: ignore[misc, no-any-return]
        negated = isinstance(cond, _NotMeasurement)
        value = cond.value if negated else cond
        if value.vtype not in ("measurement", "i1"):
            raise CompilationError(_BRANCH_TYPE_MESSAGE.format(value.vtype), code="runtime_value")
        if not self._can_roll:
            raise CompilationError(_PACKED_BRANCH_MESSAGE)
        builder = self.b
        target = instrs[index][1]
        leaves_on_jump = _arm(instrs, target, exit_index) == "leaves"
        if frame.mark is not None or not _in_loop(builder):
            # Inside the arm of an earlier if of the round, or after one
            # that left. One that leaves the loop too, at another place, is
            # a second break; anything else tests another value.
            raise _several(own, index, header, exit_index)
        # What the compilation says to do with the loop.
        loop_exit = _choice(builder)
        run_out = loop_exit == "run_out"
        if loop_exit == "host" and not _keeps(builder):
            raise _refused(own, index, loop_exit)
        go_on = index + 1 if leaves_on_jump else target
        # The loop is left when the condition holds, or when it does not.
        when_true = (leaves_on_jump == jump_if_true) != negated
        if pair is not None:
            second = self.locals.get(pair.name)
            if (
                negated
                or value.vtype != "measurement"
                or not isinstance(second, IRValue)
                or second.vtype != "measurement"
            ):
                raise _several(own, index, header, exit_index)
            value = _combined(builder, pair, value, second)
            go_on = pair.resume
            when_true = True
        mark = builder.mark()
        if isinstance(builder, PythonIRBuilder):
            attrs = {"negated": not when_true}
            if run_out:
                attrs["run_out"] = True
            builder.emit("pulse.leave_if", (value,), (), attrs)
        else:
            builder._op_count += 1
            # The kernel line of the break, which the timing report names:
            # [line, the length of the file name in bytes, the name eight
            # bytes to a word].
            filename, line = prog.location(index)[:2]
            encoded = filename.encode("utf-8") if line else b""
            padded = encoded + b"\0" * (-len(encoded) % 8)
            builder._record(
                _LEAVE_POINT,
                [
                    value.vid,
                    0 if when_true else 1,
                    1 if run_out else 0,
                    line or 0,
                    len(encoded),
                    *(_WORD.unpack_from(padded, at)[0] for at in range(0, len(padded), 8)),
                ],
            )
        frame.leave(self, mark, index)
        return go_on
