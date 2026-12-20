# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The errors about a point where a program's timing can move while it runs
(a wait whose length is an answer of a classical call, or an answer waited
for as long as it takes), in the terms of the kernel. Loaded when a pass or
the schedule refuses such a point.

A kernel's trace keeps no line for such a point. Its op carries the number
of the wait among the kernel's waits of that kind, and the line is found
when an error names the op, by tracing the kernel again: only a kernel whose
code is shown to run nothing of its host code and to change nothing it did
not make (``_self_contained``), so that the second trace is the first one
again and leaves no mark. Of any other kernel the error names no line."""

import builtins
import linecache
import math
import re
import sys
import types
from collections.abc import Sequence
from typing import Any

from . import ops as _operations
from ._device import Qudit, Register
from ._errors import CompilationError, Problem, _hide
from ._units import Time
from .classical import _CLASSES
from .kernel import _bytecode_normalize as bc
from .kernel._emitter import _PULSE_OP_NAMES, tracing_frames
from .kernel._kernel import Kernel
from .kernel.bytecode_bridge import _trace_kernel_with_builder
from .kernel.ir_builder import Parameter
from .kernel.packed_ir_builder import (
    _MAX_CYCLES,
    _MAX_PAYLOAD,
    _VARIABLE_WAIT,
    _header,
    _RecordFinder,
    _Stop,
)

# pytest leaves this module's lines out of a PulseError's traceback.
__tracebackhide__ = _hide

# What a failure starts with: of the passes, which check such a point before
# the schedule, and of the schedule itself, which refuses it when no pass
# ran (``passes=()``).
_HEADINGS = ("MLIR pass pipeline failed\n", "pulse scheduling failed\n")
_PLACE = "  loc(unknown): "
_NOTE = "    note: see current operation: "
# The number of a wait whose length is an answer, among the kernel's.
_SITE = re.compile(r"\bpulse\.break_site = (\d+) : i64")
# The classical function a wait takes the answer of, as the module names it.
_CALLEE = re.compile(r"callee = @([^,\s>}]+)")

# What a pass says of a point it refuses, by how its message starts: the
# error's code, whether it is an answer waited for (else a wait whose length
# is an answer), what is wrong and what to write instead.
_REFUSED = (
    (
        "a variable wait cannot be inside one arm of an scf.if",
        "runtime_value",
        False,
        "a wait whose length is an answer cannot be inside one arm of a branch taken while "
        "the program runs: its arms would end at times known only then",
        "wait after the branch, and let the answer be 0 where no wait is wanted",
    ),
    (
        "a blocking wait cannot be inside one arm of an scf.if",
        "runtime_value",
        True,
        "the answer of {} is waited for as long as it takes, which cannot be inside one arm "
        "of a branch taken while the program runs",
        "take it before or after the branch",
    ),
    (
        "a variable wait cannot be inside a pulse.schedule_block",
        "schedule_block",
        False,
        "a wait whose length is an answer cannot be inside a kernel called with its own "
        "schedule=, whose length is fixed",
        "call the kernel without schedule=, or move the wait out of it",
    ),
    (
        "a blocking wait cannot be inside a pulse.schedule_block",
        "schedule_block",
        True,
        "the answer of {} is waited for as long as it takes, which cannot be inside a kernel "
        "called with its own schedule=, whose length is fixed",
        "return the future from the kernel and take the answer after it returns, or call "
        "the kernel without schedule=",
    ),
)


def refusals(text: str) -> list[tuple[str, str]] | None:
    """The messages of *text*, what a pass or the schedule failed with, each
    with the operation its note shows (empty without one); ``None`` when
    *text* has a line that is neither a message nor part of a note."""
    found: list[tuple[str, str]] = []
    noted = False
    for line in text.split("\n")[1:]:
        if line.startswith(_PLACE):
            found.append((line[len(_PLACE) :], ""))
            noted = False
        elif line.startswith(_NOTE) and found:
            found[-1] = (found[-1][0], line[len(_NOTE) :])
            noted = True
        elif noted:
            # More of the operation a note shows, or another note.
            found[-1] = (found[-1][0], found[-1][1] + "\n" + line)
        else:
            return None
    return found


class _WaitLines(_RecordFinder):
    """Traces a kernel again to find the lines of its waits whose length is
    an answer: ``found`` has, for each in the order the program holds them,
    where its record starts and its (file, line)."""

    found: list[tuple[int, tuple[str, int]]] | None = None

    def _variable_wait(
        self,
        line: int,
        result: int,
        duration: Any,
        lowest: int,
        highest: int,
        answer: bool = False,
        grid: int | None = None,
    ) -> None:
        super()._variable_wait(line, result, duration, lowest, highest, answer, grid)
        found = self.found
        if answer and found is not None:
            place = ("", 0)
            frames = tracing_frames()
            if frames:
                prog, at = frames[0]
                filename, lineno, *_ = prog.location(at)
                place = (filename, lineno or 0)
            found.append((self._cur - 7, place))

    def rollback(self, checkpoint: tuple[Any, ...]) -> None:
        # A loop traced kept and then written out: the waits written since
        # the checkpoint are no longer in the program.
        super().rollback(checkpoint)
        found = self.found
        while found and found[-1][0] >= self._cur:
            found.pop()


def _answer_waits(program: Sequence[int]) -> int:
    """How many waits whose length is an answer the packed *program* holds."""
    wait = _header(_VARIABLE_WAIT, 6)
    count = at = 0
    while at < len(program):
        word = program[at]
        if word == wait and program[at + 6] >= 1:
            count += 1
        length = (word >> 8) & _MAX_PAYLOAD
        at += 2 + program[at + 1] if length == _MAX_PAYLOAD else 1 + length
    return count


# What a kernel may call by a builtin's name: each computes from its
# arguments and changes none of them.
_COMPUTES = frozenset(
    {
        abs, all, any, bool, complex, dict, divmod, enumerate, float, int, isinstance, len,
        list, max, min, pow, range, reversed, round, sorted, str, sum, tuple, zip,
    }
)  # fmt: skip
_SCALARS = frozenset({int, float, complex, str, bytes, bool, type(None)})
# The values of this package a kernel may hold: each is immutable, and no
# attribute of one is read (a qudit's quantum system is not).
_OURS = frozenset({Time, Qudit, Register, Parameter})
# The methods a kernel may call on a list or dict it builds itself.
_METHODS = frozenset(
    {"append", "extend", "insert", "pop", "get", "items", "keys", "values", "index", "count"}
)
# Every instruction a self-contained function may have; the three of
# ``_STORES`` only where no list or dict from outside the trace is in reach.
_STORES = frozenset({bc.STORE_SUBSCR, bc.DELETE_SUBSCR, bc.NOTE_INPLACE})
_ALLOWED = frozenset(
    {
        bc.LOAD_FAST, bc.STORE_FAST, bc.DELETE_FAST, bc.LOAD_CONST, bc.LOAD_GLOBAL, bc.LOAD_DEREF,
        bc.LOAD_ATTR, bc.CALL, bc.CALL_KW, bc.CALL_EX, bc.DICT_MERGE, bc.BINARY, bc.SUBSCR,
        bc.BUILD_SLICE, bc.UNARY, bc.NOT, bc.COMPARE, bc.IS, bc.CONTAINS, bc.BUILD_TUPLE,
        bc.BUILD_LIST, bc.BUILD_MAP, bc.BUILD_CONST_KEY_MAP, bc.LIST_APPEND, bc.LIST_EXTEND,
        bc.UNPACK_SEQUENCE, bc.UNPACK_EX, bc.POP_TOP, bc.COPY, bc.SWAP, bc.JUMP,
        bc.JUMP_IF_FALSE, bc.JUMP_IF_TRUE, bc.JUMP_IF_NONE, bc.JUMP_IF_NOT_NONE, bc.GET_ITER,
        bc.FOR_ITER, bc.RETURN, bc.REGION_END, bc.LOAD_FAST_AND_CLEAR, bc.STORE_FAST_MAYBE,
        # What decoding leaves in code no trace reaches (a comprehension's
        # cleanup); a trace that reaches one fails, the first time too.
        bc.UNSUPPORTED,
        *_STORES,
    }
)  # fmt: skip
# The most values of one kernel's containers that are looked at.
_MOST = 4096


def _plain(value: Any, budget: list[int]) -> bool | None:
    """Whether *value*, which a kernel can reach, holds a list or a dict
    (which its code could change); ``None`` for a value that is not a number,
    a string, one of ``_OURS``, or a tuple, list or dict of those, each of
    exactly that type: anything else could run code of its own."""
    kind = type(value)
    if kind in _SCALARS or kind in _OURS:
        return False
    budget[0] -= 1
    if budget[0] < 0 or kind not in (tuple, list, dict):
        return None
    items = [*value, *value.values()] if kind is dict else value
    held = kind is not tuple
    for item in items:
        inner = _plain(item, budget)
        if inner is None:
            return None
        held = held or inner
    return held


def _operation(value: Any) -> bool:
    """Whether *value* is one of the operations of a kernel as an object
    (``pulse.round_duration``, ``pulse.drive``): a function of
    ``cudaq_pulse.ops``, which the trace takes over and never runs."""
    return type(value) is types.FunctionType and vars(_operations).get(value.__name__) is value


_JUMPS = frozenset(
    {bc.JUMP, bc.JUMP_IF_FALSE, bc.JUMP_IF_TRUE, bc.JUMP_IF_NONE, bc.JUMP_IF_NOT_NONE, bc.FOR_ITER}
)


def _flows(instrs: Sequence[tuple[Any, Any]]) -> bool:
    """Whether the flow of a function from its first instruction, through
    its jumps, reaches no instruction that stands for code a kernel cannot
    have: such a one is only where a comprehension is cleaned up after an
    error, which no flow of the function's own leads to."""
    seen: set[int] = set()
    pending = [0]
    while pending:
        at = pending.pop()
        if at in seen or at >= len(instrs):
            continue
        seen.add(at)
        op, arg = instrs[at]
        if op is bc.UNSUPPORTED:
            return False
        if op is bc.RETURN or op is bc.REGION_END:
            continue
        if op in _JUMPS:
            pending.append(arg[0] if op is bc.FOR_ITER else arg)
            if op is bc.JUMP:
                continue
        pending.append(at + 1)
    return True


def _self_contained(fn: Any, trace_args: Sequence[Any]) -> bool:
    """Whether tracing *fn* on *trace_args* runs no code but this package's
    and changes no object the trace did not make, shown from the code alone.
    What is not listed here is refused; nothing is taken on trust.

    Every function in reach is read whole, the kernel and each function or
    kernel it names, and none holds code of its own (a nested function, a
    lambda, a class body, a generator). Each has only the instructions of
    ``_ALLOWED``. A name it reads from its globals, or closes over, is one
    of:

    - an operation of a kernel, by its name or as a function of
      ``cudaq_pulse.ops``, or one of the builtins of ``_COMPUTES``;
    - ``math`` or this package, and then only to read one name of it, whose
      value is one of the kinds here;
    - a function or kernel, which is read in turn;
    - a classical function, and then only to call its ``submit``;
    - a number, a string, one of ``_OURS``, or a tuple, list or dict of
      those (``_plain``), as its arguments and defaults are.

    Besides, an attribute is read only as ``.tone`` of a local name, as
    ``.result`` of a local name or of what a call returns, and as one of ``_METHODS`` of a
    local name that only ever holds a list or dict the function builds:
    every store to it is of a list or dict the instruction before built, on
    the only path to that store. Nothing is judged by the instruction
    before it where a jump lands: an attribute read there is refused. And
    where a list or dict from outside the trace is in reach, no function
    assigns to an item or changes a value in place.

    Then every value in the trace is a number, a string, a value of this
    package or a container of those; the containers from outside are only
    read; and the second trace reads what the first one read."""
    budget = [_MOST]
    shared = False
    stores = False
    values = list(trace_args)
    seen: set[Any] = set()
    pending = [fn]
    ours = sys.modules["cudaq_pulse"]
    while pending:
        function = pending.pop()
        if type(function) is Kernel:
            function = function.__pulse_kernel_fn__
        if type(function) is not types.FunctionType:
            return False
        code = function.__code__
        if code in seen:
            continue
        seen.add(code)
        if any(type(constant) is types.CodeType for constant in code.co_consts):
            return False
        values += [*(function.__defaults__ or ()), *(function.__kwdefaults__ or {}).values()]
        scope = function.__globals__
        try:
            cells = [cell.cell_contents for cell in function.__closure__ or ()]
        except ValueError:
            return False
        closed = dict(zip(code.co_freevars, cells, strict=True))
        instrs = bc.decode(code).instrs
        # Where a jump lands: there the value on hand comes from more than
        # one path, and the instruction before says nothing of it.
        joins = set()
        for op, arg in instrs:
            if op in _JUMPS:
                joins.add(arg[0] if op is bc.FOR_ITER else arg)
        # Code a try, a with or another statement a kernel cannot have
        # stands in, where the function's own flow reaches it, is not read.
        if not _flows(instrs):
            return False
        # The names that only ever hold a list or dict the function builds:
        # every store to one is of a list or dict built by the instruction
        # before it, on the only path there. A parameter is none.
        parameters = code.co_argcount + code.co_kwonlyargcount
        parameters += bool(code.co_flags & 0x04) + bool(code.co_flags & 0x08)
        built: dict[Any, bool] = {name: False for name in code.co_varnames[:parameters]}
        for at, (op, arg) in enumerate(instrs):
            if op is bc.STORE_FAST or op is bc.STORE_FAST_MAYBE:
                made = (
                    op is bc.STORE_FAST
                    and at > 0
                    and at not in joins
                    and instrs[at - 1][0] in (bc.BUILD_LIST, bc.BUILD_MAP)
                )
                built[arg] = built.get(arg, True) and made
        # What the name read before each instruction is, when that is a
        # module or a classical function: only an attribute read may follow.
        held: Any = None
        for at, (op, arg) in enumerate(instrs):
            holder, held = held, None
            if op not in _ALLOWED:
                return False
            if op in _STORES:
                stores = True
            elif op is bc.LOAD_ATTR:
                if at in joins:
                    # What the attribute is read of comes from several paths.
                    return False
                before = instrs[at - 1] if at else (None, None)
                if type(holder) is types.ModuleType:
                    # A name the module does not hold is refused as the module is.
                    value = vars(holder).get(arg, holder)
                    if _operation(value):
                        pass
                    elif type(value) is types.FunctionType or type(value) is Kernel:
                        pending.append(value)
                    elif type(value) in _CLASSES:
                        held = value
                    else:
                        values.append(value)
                elif type(holder) in _CLASSES:
                    if arg != "submit":
                        return False
                elif arg == "tone":
                    if before[0] is not bc.LOAD_FAST:
                        return False
                elif arg == "result":
                    if before[0] not in (bc.CALL, bc.CALL_KW, bc.CALL_EX, bc.LOAD_FAST):
                        return False
                elif arg not in _METHODS or not (
                    before[0] is bc.LOAD_FAST and built.get(before[1], False)
                ):
                    return False
            elif holder is not None:
                # A module or a classical function used as a value.
                return False
            elif op is bc.LOAD_GLOBAL or op is bc.LOAD_DEREF:
                # As the trace resolves a name: the function's globals, the
                # names it closes over, the builtins, a kernel's operations.
                named = op is bc.LOAD_GLOBAL and arg in scope
                if named or arg in closed:
                    value = scope[arg] if named else closed[arg]
                    if _operation(value):
                        pass
                    elif type(value) is types.FunctionType or type(value) is Kernel:
                        pending.append(value)
                    elif value is math or value is ours or type(value) in _CLASSES:
                        held = value
                    else:
                        values.append(value)
                elif op is bc.LOAD_DEREF:
                    return False
                elif arg in vars(builtins):
                    if vars(builtins)[arg] not in _COMPUTES:
                        return False
                elif arg not in _PULSE_OP_NAMES:
                    return False
        if held is not None:
            return False
    for value in values:
        outside = _plain(value, budget)
        if outside is None:
            return False
        shared = shared or outside
    return not (shared and stores)


class WaitLines:
    """The kernel lines of the waits whose length is an answer, in the order
    the program holds them, which is the number each one's op carries.

    Found at the first op asked about, by tracing the kernel again, in this
    thread and with nothing watching any other: only a kernel that is
    ``_self_contained``, whose second trace is its first again and touches
    nothing of its host code. Of another kernel, or when the second trace
    ends otherwise or writes other waits than the program holds, no wait has
    a line: no line is better than another wait's."""

    def __init__(self, fn: Any, trace_args: Sequence[Any], builder: Any) -> None:
        self._traced = (fn, trace_args, builder)
        self._lines: list[tuple[str, int]] | None = None

    def _find(self) -> list[tuple[str, int]]:
        fn, trace_args, builder = self._traced
        found: list[tuple[int, tuple[str, int]]] = []
        try:
            if fn is None or not _self_contained(fn, trace_args):
                return []
            finder = builder.finder(-1, _WaitLines)
            finder.found = found
            _trace_kernel_with_builder(fn, finder, trace_args)
            written = finder.get_buffer()
        except (Exception, _Stop):
            return []
        # The second trace wrote the program again, word for word after the
        # record of a controller's longest program, which the compile writes
        # first and the second trace does not; or it names nothing.
        program = builder.get_buffer()
        if program and program[0] == _header(_MAX_CYCLES, 1):
            program = program[2:]
        if written != program or len(found) != _answer_waits(program):
            return []
        return [place for _, place in found]

    def of(self, operation: str) -> tuple[str, int] | None:
        """The kernel line (file, line) of *operation*, an op as a note
        shows it; ``None`` for an op that is no such wait, or whose line the
        second trace did not reach."""
        numbered = _SITE.search(operation)
        if numbered is None:
            return None
        if self._lines is None:
            self._lines = self._find()
        index = int(numbered[1])
        if index < len(self._lines) and self._lines[index][1]:
            return self._lines[index]
        return None


def _problem(message: str, fix: str, place: tuple[str, int] | None) -> Problem:
    if place is None:
        return Problem(message, fix=fix)
    file, line = place
    return Problem(
        message, fix=fix, file=file, line=line, source=linecache.getline(file, line).strip()
    )


def refused_error(
    text: str, kernel: str, fn: Any, trace_args: Sequence[Any], builder: Any
) -> CompilationError | None:
    """The error for *text*, what the passes or the schedule of *kernel*
    failed with, when every message of it refuses a point where the
    program's timing can move: each with its kernel line, where its op is
    a wait whose line is found. ``None`` for any other failure, which stays as it is."""
    if not text.startswith(_HEADINGS):
        return None
    messages = refusals(text)
    if not messages:
        return None
    names = {f.name: f.base_name for f in builder.classical}
    lines = WaitLines(fn, trace_args, builder)
    problems: list[Problem] = []
    codes: list[str] = []
    for message, operation in messages:
        refused = next((row for row in _REFUSED if message.startswith(row[0])), None)
        if refused is None:
            return None
        _, code, answer, what, fix = refused
        if answer:
            callee = _CALLEE.search(operation)
            symbol = callee[1] if callee else ""
            what = what.format(names.get(symbol, symbol) or "a classical call")
        problem = _problem(what, fix, lines.of(operation))
        if problem not in problems:
            problems.append(problem)
            codes.append(code)
    code = codes[0] if len(set(codes)) == 1 else "other"
    return CompilationError(f"kernel '{kernel}' cannot be scheduled", problems=problems, code=code)


def placed(line: str, text: str, fn: Any, trace_args: Sequence[Any], builder: Any) -> str:
    """*line*, the message of *text* about a wait or an answer that nothing
    bounds, naming the kernel line of the wait where it is found."""
    lines = WaitLines(fn, trace_args, builder)
    for message, operation in refusals(text) or ():
        if message.endswith(line) or line in message:
            place = lines.of(operation)
            if place is not None:
                return line.replace(
                    "but this wait in it has", f"but the wait at {place[0]}:{place[1]} has", 1
                )
    return line
