# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The errors cudaq-pulse raises, and the problems they carry."""

from __future__ import annotations

import abc
import enum
import numbers
import operator
import sys
import threading
import types
from collections.abc import Callable, Iterable
from dataclasses import Field, dataclass
from itertools import compress, repeat
from typing import TYPE_CHECKING, Any, ClassVar, Final

if TYPE_CHECKING:
    from ._error_codes import ErrorCode

__all__ = [
    "CompilationError",
    "QuantumSystemDefinitionError",
    "ExecutionError",
    "IndexOutOfRangeError",
    "InternalError",
    "InvalidTypeError",
    "InvalidValueError",
    "NotFoundError",
    "Problem",
    "PulseError",
    "PulseWarning",
    "TimingError",
    "UnsupportedError",
    "UpgradeNotice",
]

# How many problems an error's message lists; ``problems`` holds them all.
_SHOWN = 10
_ISSUES_URL = "https://github.com/NVIDIA/cudaq-pulse/issues"


class _Unset:
    __slots__ = ()

    def __repr__(self) -> str:
        return "UNSET"

    def __reduce__(self) -> str:
        return "UNSET"


UNSET: Final[Any] = _Unset()


# What ``dataclass(frozen=True)`` sets on a class whose body does not.
_DATACLASS_NAMES = frozenset(
    (
        "__dataclass_params__",
        "__dataclass_fields__",
        "__init__",
        "__repr__",
        "__eq__",
        "__hash__",
        "__setattr__",
        "__delattr__",
        "__match_args__",
    )
    + (("__replace__",) if sys.version_info >= (3, 13) else ())
)
_DATACLASS_LOCK = threading.RLock()
# The copies a class made when used was made from, whose hook ran on them.
_MADE_FROM: list[type] = []


class _WhenUsed(tuple[type, str, Any]):
    """``(cls, name, field)``: a name ``dataclass`` is yet to set, or to
    change, on *cls*. Reading it, from the class or from an instance, makes
    the class the dataclass, and reads the name it then has. *field* is the
    ``field()`` the class body gave the name, if it gave one."""

    __slots__ = ()

    def __get__(self, instance: object, owner: type | None = None) -> Any:
        cls, name, _ = self
        with _DATACLASS_LOCK:
            if cls.__dict__.get(name) is self:
                # The class becomes the dataclass. No name it holds is ever
                # missing meanwhile: a thread that read one that was (an
                # instance's ==, hash, repr or setattr, or __init__) would
                # get object's, and not wait for the lock. So the dataclass
                # is made from a copy of the class, and each of the copy's
                # names takes the place of the class's placeholder at once,
                # its methods bound to the class where they name the copy
                # (a frozen dataclass's __setattr__ and __delattr__ do).
                # (Here, not in a function of the module: this runs once per
                # class, and importing the module stays as it was.)
                # The class's own slots (and their descriptors) are made
                # anew for the copy and stay the class's.
                slots = cls.__dict__.get("__slots__", ())
                own = {"__dict__", "__weakref__", *((slots,) if slots.__class__ is str else slots)}
                namespace = {
                    key: value[2] if value.__class__ is _WhenUsed else value
                    for key, value in cls.__dict__.items()
                    if key not in own and not (value.__class__ is _WhenUsed and value[2] is None)
                }
                namespace["__qualname__"] = cls.__qualname__
                copy = type(cls)(cls.__name__, cls.__bases__, namespace)
                # What making the copy set (its metaclass's state, what a
                # base's __init_subclass__ sets) is not dataclass's: the
                # class keeps its own.
                before = dict(vars(copy))
                made = vars(dataclass(frozen=True)(copy))
                # What the class asks to run once it is made runs on the
                # copy, so that what it sets (Controller's native __init__)
                # reaches the class in the same one assignment. The copy is
                # kept: what the hook made may name it without holding it.
                when_made = namespace.get("_when_made")
                if when_made is not None:
                    when_made(copy)
                    _MADE_FROM.append(copy)
                # What dataclass set or changed (a placeholder's value, a
                # __hash__ an __eq__ of the class body left None, a missing
                # docstring) takes the class's name in one assignment.
                seen: dict[int, Any] = {}
                for key, value in list(made.items()):
                    if key in own or (key in before and value is before[key]):
                        continue
                    setattr(cls, key, _rebound(value, copy, cls, seen))
                for key in before:
                    if key not in made and key in cls.__dict__ and key not in own:
                        # What dataclass took away: a field whose field()
                        # gave no default (a factory).
                        delattr(cls, key)
                for key, value in list(cls.__dict__.items()):
                    if value.__class__ is _WhenUsed:
                        # A placeholder dataclass set nothing for (the
                        # signature a hook may give).
                        delattr(cls, key)
                abc.update_abstractmethods(cls)
        value = cls.__dict__.get(name, self)
        if value is self:
            return getattr(owner or cls, name) if instance is None else getattr(instance, name)
        get = getattr(value.__class__, "__get__", None)
        return value if get is None else get(value, instance, owner)


def _rebound(value: Any, old: type, new: type, seen: dict[int, Any]) -> Any:
    """*value*, a function ``dataclass`` made for the class *old*, with each
    cell that holds *old* holding *new* (and so the functions it wraps or,
    on Python 3.14 and later, annotates); anything else as it is."""
    if value.__class__ is not types.FunctionType:
        return value
    done = seen.get(id(value))
    if done is not None:
        # Rebound already, or being rebound (a function its own cells reach).
        return done
    seen[id(value)] = value
    cells = value.__closure__ or ()
    moved = tuple(_rebound_cell(cell, old, new, seen) for cell in cells)
    wrapped = value.__dict__.get("__wrapped__")
    rewrapped = None if wrapped is None else _rebound(wrapped, old, new, seen)
    annotate = getattr(value, "__annotate__", None)
    reannotate = None if annotate is None else _rebound(annotate, old, new, seen)
    if all(map(operator.is_, moved, cells)) and rewrapped is wrapped and reannotate is annotate:
        return value
    function = types.FunctionType(
        value.__code__, value.__globals__, value.__name__, value.__defaults__, moved or None
    )
    function.__qualname__ = value.__qualname__
    function.__kwdefaults__ = value.__kwdefaults__
    function.__doc__ = value.__doc__
    function.__module__ = value.__module__
    function.__dict__.update(value.__dict__)
    if rewrapped is not wrapped:
        function.__dict__["__wrapped__"] = rewrapped
    if reannotate is not None:
        setattr(function, "__annotate__", reannotate)  # noqa: B010 (3.14's attribute)
    else:
        function.__annotations__ = value.__annotations__
    seen[id(value)] = function
    return function


def _rebound_cell(cell: Any, old: type, new: type, seen: dict[int, Any]) -> Any:
    try:
        contents = cell.cell_contents
    except ValueError:
        return cell
    if contents is old:
        return types.CellType(new)
    rebound = _rebound(contents, old, new, seen)
    return cell if rebound is contents else types.CellType(rebound)


# ``dataclass(frozen=True)``, applied when the class is first used, for
# a class most programs never use. Every name the dataclass sets, and every
# field given a ``field()``, reads as it would, from the class or an
# instance (made, or unpickled), and makes the class the dataclass first:
# ``dataclasses.fields``, ``is_dataclass``, ``inspect.signature``,
# pickling and subclassing see the dataclass. Annotate with ``dataclass``
# under ``TYPE_CHECKING``.
def _dataclass_when_used(*, frozen: bool) -> Callable[[type], type]:
    if not frozen:
        raise InternalError("only a frozen dataclass is made when used")

    def wrap(cls: type) -> type:
        namespace = cls.__dict__
        names = _DATACLASS_NAMES
        if "_when_made" in namespace:
            # Its hook may give it a signature: one read before the class
            # is made makes it first, so that help() and inspect see it.
            names = names | {"__signature__"}
        for name in names.difference(namespace):
            setattr(cls, name, _WhenUsed((cls, name, None)))
        # The fields given a field(), found without a Python step per field:
        # this runs as the package is imported.
        annotations = namespace.get("__annotations__", ())
        given = map(isinstance, map(namespace.get, annotations), repeat(Field))
        for name in compress(annotations, given):
            setattr(cls, name, _WhenUsed((cls, name, namespace[name])))
        return cls

    return wrap


# Checkers see the dataclass, as in the modules that import the decorator.
if TYPE_CHECKING:
    from dataclasses import dataclass as _made_when_used
else:
    _made_when_used = _dataclass_when_used


@_made_when_used(frozen=True)
class Problem:
    """One thing that is wrong, where it is, and how to fix it.

    ``message`` says what is wrong; ``path`` where, in the terms of what the
    user wrote (``"layout[2]"``, ``"controllers[0].drive_lines"``);
    ``value`` is the offending value (``Problem.UNSET`` when there is none);
    ``fix`` what to do. ``file``, ``line`` and ``column`` locate it in a
    file, when it came from one; ``line`` and ``column`` count from 1, and
    ``source`` is that line's text, stripped, when it was read.
    """

    UNSET: ClassVar[Any] = UNSET

    message: str
    path: str = ""
    value: Any = UNSET
    fix: str = ""
    file: str | None = None
    line: int | None = None
    column: int | None = None
    source: str = ""

    def __str__(self) -> str:
        text = f"{self.path}: {self.message}" if self.path else self.message
        if self.fix:
            text = f"{text}; {self.fix}"
        if self.file is None:
            return text
        where = self.file
        if self.line is not None:
            where += f":{self.line}"
            if self.column is not None:
                where += f":{self.column}"
        return f"{where}: {text}"


class PulseError(Exception):
    """Base class of every error cudaq-pulse raises on purpose.

    Each subclass also has the built-in base its kind of error has in
    Python, so ``except ValueError``, ``except KeyError`` or ``except
    RuntimeError`` catches it as it would the built-in error. Errors that
    the native extension raises while running MLIR passes are not
    subclasses yet, nor are some ``ValueError`` and ``TypeError`` for a
    malformed compile option or controller limit.

    An error that found several problems at once lists them in
    ``problems``, and its message shows the first ten.
    """

    problems: tuple[Problem, ...] = ()

    def __init__(self, *args: object, problems: Iterable[Problem] = ()) -> None:
        super().__init__(*args)
        if problems:
            self.problems = tuple(problems)

    def __reduce__(self) -> tuple[Any, ...]:
        from ._pickling import error_reduce

        return error_reduce(self)

    @property
    def location(self) -> Problem | None:
        """The first problem that names a file, if any; else, for an error
        raised while a kernel was traced, the kernel line that raised it:
        ``file``, ``line``, ``source`` (the line's text) and ``path`` (the
        function's name), with the error's message and fix, and as
        ``value`` the misspelled name a ``did_you_mean`` replaces."""
        found = next((p for p in self.problems if p.file is not None), None)
        traced = self.__dict__.get("_traced_at")
        if found is not None or traced is None:
            return found
        file, line, source, function = traced
        fix = getattr(self, "fix", "")
        message = Exception.__str__(self)
        if fix and message.endswith(f"; {fix}"):
            message = message[: -len(fix) - 2]
        value = self.__dict__.get("_misspelled", UNSET)
        return Problem(message, function, value, fix, file=file, line=line, source=source)

    def _header(self) -> str:
        return Exception.__str__(self)

    def __str__(self) -> str:
        text = self._header()
        if not self.problems:
            return text
        lines = [self._format_problem(p) for p in self.problems[:_SHOWN]]
        if len(self.problems) > _SHOWN:
            lines.append(f"... and {len(self.problems) - _SHOWN} more")
        return text + ":\n  " + "\n  ".join(lines)

    def _format_problem(self, problem: Problem) -> str:
        return str(problem)

class QuantumSystemDefinitionError(PulseError, ValueError):
    """A quantum system's definition is wrong: ``pulse.quantum_system()`` lists every problem
    of its config or file in ``problems``, each with its path in the config
    (and, for a file, its line and column)."""

    def __init__(self, message: str = "", *, problems: Iterable[Problem] = ()) -> None:
        problems = tuple(problems)
        if not message:
            message = f"{_count(len(problems), 'problem')} in the quantum system definition"
        super().__init__(message, problems=problems)


class InvalidValueError(PulseError, ValueError):
    """An argument, option or setting has the right type but a value that
    cannot be used: a negative duration, an empty list, a shape that does
    not match."""


class InvalidTypeError(PulseError, TypeError):
    """An argument, option or callback result has a type that cannot be
    used, such as a string where a number is needed."""


class NotFoundError(PulseError, KeyError):
    """A name has nothing behind it: a calibration value, a handler, a
    parameter or a file that is not there. The message lists what there is."""


class UnsupportedError(PulseError, NotImplementedError):
    """What was asked is not available yet, or not on this platform or
    Python version. It is a ``NotImplementedError``, and so also a
    ``RuntimeError``."""


# Classify an argument error without changing its public error code.
class _RecoveryKind(enum.Enum):
    NONE = enum.auto()
    WAVEFORM_ARITY = enum.auto()
    UNEXPECTED_WAVEFORM_KEYWORD = enum.auto()
    INVALID_WAVEFORM_TYPE = enum.auto()



class CompilationError(PulseError, RuntimeError):
    """A kernel cannot be traced or compiled: an unsupported construct, an
    operation given the wrong kind of argument, or invalid pulse IR. The
    message says what to write instead, and a note gives the kernel line.

    ``code`` is the ``ErrorCode`` of the error; ``fix``, when not empty,
    the part of the message that says what to write instead;
    ``did_you_mean``, when not ``None``, the name to write in place of the
    misspelled one, which ``location.value`` holds; and ``location``, for
    an error raised while the kernel was traced, the kernel line that
    raised it.
    """
    pulse_rolled_back: bool = False
    _recovery_kind: _RecoveryKind = _RecoveryKind.NONE
    trace_kernel_name: str | None = None


    def __init__(
        self,
        *args: object,
        problems: Iterable[Problem] = (),
        code: str | None = None,
        fix: str = "",
        did_you_mean: str | None = None,
        misspelled: str | None = None,
    ) -> None:
        if fix:
            args = (f"{args[0]}; {fix}", *args[1:]) if args else (fix,)
        super().__init__(*args, problems=problems)
        self._code = code
        self.fix = fix
        self.did_you_mean = did_you_mean
        if misspelled is not None:
            self._misspelled = misspelled

    def _header(self) -> str:
        """Summarize a kernel's collected errors while keeping other headers unchanged."""
        if self.trace_kernel_name is not None:
            return f"{len(self.problems)} problems in kernel '{self.trace_kernel_name}'"
        return super()._header()

    def _format_problem(self, problem: Problem) -> str:
        """Display each collected tracing problem on one line."""
        if self.trace_kernel_name is not None:
            return str(problem).partition("\n")[0]
        return super()._format_problem(problem)

    @property
    def code(self) -> ErrorCode:
        """The kind of error, an ``ErrorCode``."""
        from ._error_codes import ErrorCode

        code = self.__dict__.get("_code") or (
            "timing" if isinstance(self, TimingError) else "other"
        )
        return ErrorCode(code)


class TimingError(CompilationError):
    """A program cannot meet a timing it declares: a deadline for an answer,
    or a limit on its length. ``problems`` names each one that is missed."""


class ExecutionError(PulseError, RuntimeError):
    """Running a compiled program failed: a simulation, a classical call or
    a GPU launch."""


class InternalError(PulseError, RuntimeError):
    """A bug in cudaq-pulse: a check that a valid program never fails. The
    message asks for a report with the kernel that raised it."""

    def _header(self) -> str:
        from ._build_config import PACKAGE_VERSION

        return (
            f"{Exception.__str__(self)}; this is a bug in cudaq-pulse {PACKAGE_VERSION}; "
            f"please report it at {_ISSUES_URL} with the kernel that raised it"
        )


class _CallTimeoutError(ExecutionError, TimeoutError):
    """A classical call got no answer in time."""


class IndexOutOfRangeError(PulseError, IndexError):
    """An index past the end of what it indexes, such as a qudit index past
    the qudits of a quantum system or register. The message says how many there are."""


class PulseWarning(UserWarning):
    """Base class of the warnings cudaq-pulse issues, so that
    ``warnings.filterwarnings("error", category=pulse.PulseWarning)`` turns
    them all into errors."""


class UpgradeNotice(PulseWarning):
    """Something still works but has a newer form, such as a file in an
    older format; the message names the newer form. Issued once per cause."""


class _SpecializationWarning(PulseWarning, RuntimeWarning):
    """A kernel call compiled a new specialization of the kernel."""


class _CoarseStepWarning(PulseWarning, RuntimeWarning):
    """A simulation's ``dt_ns`` is too coarse for the frequencies it holds."""


class _DressedLayoutWarning(PulseWarning, RuntimeWarning):
    """A simulation of some of a coupled system's qudits cannot give them the
    dressed frequencies they have on the whole system."""


# The module each class that shows by its public name is written in, by
# name: the docs' source links follow it (docs/conf.py).
_DEFINED_IN: dict[str, str] = {}


def _public_name(*classes: type) -> None:
    """Show *classes* as ``cudaq_pulse.CompilationError`` in a traceback,
    and pickle them by that name, which the package exports."""
    for cls in classes:
        _DEFINED_IN[cls.__qualname__] = cls.__module__
        cls.__module__ = "cudaq_pulse"


_public_name(
    PulseError,
    QuantumSystemDefinitionError,
    InvalidValueError,
    InvalidTypeError,
    NotFoundError,
    UnsupportedError,
    CompilationError,
    TimingError,
    ExecutionError,
    InternalError,
    IndexOutOfRangeError,
    PulseWarning,
    UpgradeNotice,
)

# The variable that, set to ``full``, keeps cudaq-pulse's own lines in the
# traceback of a PulseError.
_TRACEBACK_VARIABLE: Final = "CUDAQ_PULSE_TRACEBACK"
_HIDDEN_NOTE: Final = (
    f"(most of cudaq-pulse's own lines are left out; {_TRACEBACK_VARIABLE}=full shows them)"
)


def _full() -> bool:
    import os

    return os.environ.get(_TRACEBACK_VARIABLE, "").strip().lower() == "full"


def _hide(excinfo: Any) -> bool:
    """Whether pytest leaves a line of cudaq-pulse's code out of the
    traceback of *excinfo*'s error: each module of the package names this
    its ``__tracebackhide__``, which pytest looks for in a line's locals,
    then in its globals, and calls only when it shows a traceback. A PulseError hides them, unless
    it is an InternalError (a bug, whose report needs them) or
    ``CUDAQ_PULSE_TRACEBACK=full``; any other error shows them all."""
    error = getattr(excinfo, "value", None)
    return isinstance(error, PulseError) and not isinstance(error, InternalError) and not _full()


__tracebackhide__ = _hide


def _ours(tb: types.TracebackType) -> bool:
    name = tb.tb_frame.f_globals.get("__name__")
    return name.__class__ is str and (name == "cudaq_pulse" or name.startswith("cudaq_pulse."))


def _without_ours(tb: types.TracebackType | None) -> tuple[types.TracebackType | None, bool]:
    """*tb* without the entries of cudaq-pulse's own code, and whether it had any."""
    kept: list[types.TracebackType] = []
    while tb is not None:
        kept.append(tb)
        tb = tb.tb_next
    others = [entry for entry in kept if not _ours(entry)]
    if len(others) == len(kept):
        return (kept[0] if kept else None), False
    out: types.TracebackType | None = None
    for entry in reversed(others):
        out = types.TracebackType(out, entry.tb_frame, entry.tb_lasti, entry.tb_lineno)
    return out, True


def _raised_by_us(error: BaseException) -> bool:
    tb = error.__traceback__
    if tb is None:
        return True
    while tb.tb_next is not None:
        tb = tb.tb_next
    return _ours(tb)


def _short_traceback(error: PulseError) -> None:
    """Shorten *error*'s traceback to the caller's own lines, on its way out
    of a public call (in an ``except PulseError`` there, so never on the path
    that raises nothing).

    cudaq-pulse's own entries leave the traceback; the error that caused it
    leaves the chain when it is a PulseError cudaq-pulse raised and this
    message starts or ends with its message; and a note says how to see
    everything. Any other cause stays as it was raised, with every line: a
    Python error (a bug's, or one the caller's code raised in a classical
    function or a callback). An InternalError, a bug, is left whole, and
    ``CUDAQ_PULSE_TRACEBACK=full`` leaves every error as it was raised."""
    if isinstance(error, InternalError) or _full():
        return
    seen: set[int] = set()
    hidden = False
    current: BaseException | None = error
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if current is not error and (
            not isinstance(current, PulseError) or isinstance(current, InternalError)
        ):
            # An error that is not one of ours, such as a bug's TypeError,
            # or a bug of ours, keeps every line.
            break
        tb, dropped = _without_ours(current.__traceback__)
        if dropped:
            current.__traceback__ = tb
            hidden = True
        cause = current.__cause__
        if cause is None and not current.__suppress_context__:
            cause = current.__context__
        if (
            isinstance(cause, PulseError)
            and not isinstance(cause, InternalError)
            and _raised_by_us(cause)
        ):
            said = str(cause)
            message = str(current)
            if said and (message.startswith(said) or message.endswith(said)):
                current.__cause__ = None
                current.__suppress_context__ = True
                hidden = True
                break
        current = cause
    if hidden and _HIDDEN_NOTE not in getattr(error, "__notes__", ()):
        error.add_note(_HIDDEN_NOTE)


# *value*, a count such as ``shots_count``, as an int of at least 1; otherwise
# the error saying what it got.
def _positive_int(name: str, value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, numbers.Integral):
        raise InvalidTypeError(f"{name} must be a positive int, got {value!r}")
    if value < 1:
        raise InvalidValueError(f"{name} must be a positive int, got {value!r}")
    return int(value)


def _count(n: int, noun: str) -> str:
    return f"{n} {noun}" if n == 1 else f"{n} {noun}s"


# The candidate closest to *name*, if one is close: the one
# ``difflib.get_close_matches`` picks.
def _closest(name: str, candidates: Iterable[str]) -> str | None:
    # difflib rejects a candidate whose characters shared with *name*,
    # counted with repeats, are too few for its cutoff of 0.6 (its
    # quick_ratio): 10 * shared < 3 * (len(name) + len(candidate)). Those are
    # dropped before difflib, and most names go without loading it. A
    # candidate's characters that occur in *name* bound its shared count; one
    # translate finds them for every candidate, and only the candidates that
    # bound lets through are counted exactly.
    candidates = list(candidates)
    size = len(name)
    near = candidates
    whole = "\0".join(candidates)
    if whole.count("\0") == len(candidates) - 1:
        foreign = "".join(set(whole).difference(name, "\0"))
        kept = whole.translate(str.maketrans("", "", foreign)).split("\0")
        lengths = zip(candidates, map(len, kept), strict=False)
        near = [c for c, k in lengths if 10 * k >= 3 * (size + len(c))]
    chars = tuple(set(name))
    counts = tuple(map(name.count, chars))
    near = [
        c for c in near if 10 * sum(map(min, map(c.count, chars), counts)) >= 3 * (size + len(c))
    ]
    if not near:
        return None
    import difflib

    close = difflib.get_close_matches(name, near, n=1)
    return close[0] if close else None


# ``"0..3, 5, 7..9"`` for the sorted distinct *numbers*.
def _ranges(numbers: Iterable[int]) -> str:
    parts: list[str] = []
    run: list[int] = []
    for n in sorted(set(numbers)):
        if run and n == run[-1] + 1:
            run.append(n)
            continue
        if run:
            parts.append(str(run[0]) if len(run) == 1 else f"{run[0]}..{run[-1]}")
        run = [n]
    if run:
        parts.append(str(run[0]) if len(run) == 1 else f"{run[0]}..{run[-1]}")
    return ", ".join(parts)


def pump_refusal(text: str) -> CompilationError | None:
    """The error for *text*, what the passes failed with, when a pass refused a
    change of a drive tone that a coupling line's tone follows, made while its
    pump plays (FrameChanges.cpp); ``None`` for any other failure."""
    import re

    found = re.search(
        r"loc\(unknown\): (a phase or frequency change of the drive tone of qudit "
        r"[^\n]*; make it before or after that drive)",
        text,
    )
    return CompilationError(found[1]) if found else None
