# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A program's named values: those ``load`` is given for the value arguments
of a function, the programs it makes of them, and ``rebind``.

A loaded function keeps the schedule it came with, or the one ``load`` gave
it: its values set no length (``load`` puts in those that do), so a program
with other values has the same schedule, and its module with the values put
in is not scheduled again (``PulseModule.with_values``). A new number for a
value that sets a length loads the function again (``_load._Read``), from
one parse of its module the program's rebinds share, when ``load``
scheduled it. ``compiler`` and
``_load`` import it when a program has values to give or to change.
"""

from __future__ import annotations

import math
import operator
from collections.abc import Mapping, Sequence
from typing import Any

from ._errors import _hide
from ._programs import _CheckedPerCall, _ClockedLowered
from .compiler import ScheduledKernel, _View

# pytest leaves this module's lines out of a PulseError's traceback.
__tracebackhide__ = _hide

# The values an i64 argument may take: a signed 64-bit integer.
_I64 = range(-(2**63), 2**63)

# Whether the process has been given a waveform value (samples_of): until it
# has, no program's arguments hold samples, and put_in and loaded take the
# path of numbers alone without looking.
_SAMPLES_GIVEN = False


def given_values(values: Any, entry: str) -> dict[str, Any]:
    """``load(values=)`` for the function *entry* as a dict of each name to
    an ``int`` (given as an integer, for an i64 or an f64), a finite
    ``float``, or, for a waveform value, a tuple of finite floats (its
    samples, one per cycle), or the error naming the entry and the first
    that is none of them."""
    from ._errors import InvalidTypeError, InvalidValueError

    where = f"load(values=) for {entry}"
    if not isinstance(values, Mapping):
        raise InvalidTypeError(
            f"{where} takes a mapping of each value's name to its number, "
            f"got {type(values).__name__}"
        )
    given: dict[str, Any] = {}
    for name, value in values.items():
        if not isinstance(name, str):
            raise InvalidTypeError(
                f"{where} names each value by a str, got {type(name).__name__} {name!r}"
            )
        if value.__class__ is float and math.isfinite(value):
            given[name] = value
        elif _integer(value):
            whole = operator.index(value)
            if whole not in _I64:
                raise InvalidValueError(
                    f"{where}: the value of {name!r} is {whole}, outside the 64-bit integers"
                )
            given[name] = whole
        elif (listed := samples_of(where, name, value)) is not None:
            given[name] = listed
        else:
            given[name] = _real(where, name, value)
    return given


def samples_of(where: str, name: str, value: Any) -> tuple[float, ...] | None:
    """*value* as a waveform value's samples, a tuple of finite floats, when
    it is a list, a tuple or a one-dimensional array; None for anything else
    (a number). The error names *name* for a sample that is not a finite
    real number, and for no samples."""
    global _SAMPLES_GIVEN
    from ._errors import InvalidValueError

    if not isinstance(value, (list, tuple)) and not (
        type(value).__module__ == "numpy" and getattr(value, "ndim", 0) == 1
    ):
        return None
    samples = tuple(_real(where, f"{name}[{k}]", v) for k, v in enumerate(value))
    if not samples:
        raise InvalidValueError(f"{where}: the waveform value {name!r} has no samples")
    _SAMPLES_GIVEN = True
    return samples


def put_in(module: Any, arguments: Any) -> Any:
    """*module* with *arguments* put in (``with_values``): each a float, or
    a waveform value's samples (a tuple), which go in as samples."""
    if not _SAMPLES_GIVEN or tuple not in map(type, arguments):
        return module.with_values(arguments)
    floats = [0.0 if v.__class__ is tuple else v for v in arguments]
    samples = {k: list(v) for k, v in enumerate(arguments) if v.__class__ is tuple}
    return module.with_values(floats, samples)


def _integer(value: Any) -> bool:
    """Whether *value* is an integer and not a bool: an ``int`` or an integer
    of numpy."""
    if isinstance(value, bool) or type(value).__name__ in ("bool", "bool_"):
        return False
    return isinstance(value, int) or (
        hasattr(value, "__index__") and type(value).__module__ == "numpy"
    )


def _real(where: str, name: str, value: Any) -> float:
    """*value* as a finite float, or the error naming *name*."""
    from ._errors import InvalidTypeError, InvalidValueError

    if (
        isinstance(value, (bool, str, bytes, complex))
        or not hasattr(value, "__float__")
        or type(value).__name__ in ("bool", "bool_")
    ):
        raise InvalidTypeError(
            f"{where}: the value of {name!r} must be a real number, "
            f"got {type(value).__name__} {value!r}"
        )
    number = float(value)
    if not math.isfinite(number):
        raise InvalidValueError(
            f"{where}: the value of {name!r} is {number!r}; a value is a finite number"
        )
    return number


class _WithValues(_View):
    """A loaded program with its values: its module with the values put in
    has the schedule of the module without them."""

    __slots__ = ()

    def _concrete(self) -> Any:
        if not self.arguments:
            return self._module
        if self._concrete_module is None:
            arguments = self._checked_arguments()
            with self._lock:
                module = put_in(self._module, arguments)
            self._concrete_module = module
        return self._concrete_module


def _viewed(view: ScheduledKernel) -> ScheduledKernel:
    """*view*, a call's view of a loaded module, as one with its values."""
    if type(view) is _View:
        view.__class__ = _WithValues
    return view


class _Loaded(ScheduledKernel):
    """A loaded function that takes values, without them. ``_fixed`` gives
    the values ``load`` put in, which set a length, by name, and
    ``_reload`` what ``load`` read of the module, to load it again with
    other numbers for them (None where ``load`` kept the schedule as
    written)."""

    __slots__ = ("_fixed", "_reload")
    _fixed: dict[str, int | float]
    _reload: Any

    def bind(self, values: Sequence[float]) -> ScheduledKernel:
        return _viewed(ScheduledKernel.bind(self, values))


class _LoadedClocked(_ClockedLowered):
    """A ``_Loaded`` function on several clocks."""

    __slots__ = ("_fixed", "_reload")
    _fixed: dict[str, int | float]
    _reload: Any

    def bind(self, values: Sequence[float]) -> ScheduledKernel:
        return _viewed(ScheduledKernel.bind(self, values))


class _LoadedChecked(_CheckedPerCall):
    """A ``_Loaded`` function whose controller limits each call's values are
    checked against."""

    __slots__ = ("_fixed", "_reload")
    _fixed: dict[str, int | float]
    _reload: Any

    def bind(self, values: Sequence[float]) -> ScheduledKernel:
        return self._accept(_viewed(ScheduledKernel.bind(self, values)))


# By type of program: the slots ``loaded`` copies to the loaded function.
# It leaves out what a program keeps for itself between calls
# (``_pickling._KEPT``), what a program fresh from load never holds or keeps
# elsewhere (``_arity``, set by a generic module's first bind;
# ``_loaded_from``, which a program given values keeps in ``_reload``), the
# programs a split program runs as (``_programs``, unset unless it is split:
# a copy takes it apart, ``copy_programs``), and the slots that are not
# attributes to copy (``__weakref__``, ``__dict__``).
_COPIED: dict[type, tuple[str, ...]] = {}
_NOT_COPIED = frozenset({"_arity", "_loaded_from", "_programs", "__weakref__", "__dict__"})


def copy_programs(program: ScheduledKernel, copy: Any) -> None:
    """Give *copy* the programs *program* was split into, if it was."""
    split = getattr(program, "_programs", None)
    if split is not None:
        copy._programs = split


def _copied(cls: type) -> tuple[str, ...]:
    names = _COPIED.get(cls)
    if names is None:
        from ._pickling import _KEPT

        skipped = _KEPT | _NOT_COPIED
        found: list[str] = []
        for klass in cls.__mro__:
            slots = getattr(klass, "__slots__", ())
            found.extend((slots,) if isinstance(slots, str) else slots)
        names = _COPIED[cls] = tuple(name for name in found if name not in skipped)
    return names


def loaded(
    program: ScheduledKernel,
    given: Mapping[str, Any],
    kept: tuple[str, ...],
    read: Any = None,
) -> ScheduledKernel:
    """*program*, a loaded function given the values *given*, of which it
    keeps *kept* as its float parameters: with those values, or itself when
    it keeps none. *read* is what ``load`` read of the module, when it
    scheduled the function: a rebind loads it again from that."""
    cls: type[ScheduledKernel]
    if type(program) is _CheckedPerCall:
        cls = _LoadedChecked
    elif isinstance(program, _CheckedPerCall):
        # One that holds a coupling line keeps its own check of each call:
        # the walks of the other check refuse it.
        from ._coupling_limits import _CoupledPerCall, _LoadedCoupled

        cls = _LoadedCoupled if isinstance(program, _CoupledPerCall) else _LoadedChecked
    elif isinstance(program, _ClockedLowered):
        cls = _LoadedClocked
    else:
        cls = _Loaded
    generic: Any = cls.__new__(cls)
    for name in _COPIED.get(type(program)) or _copied(type(program)):
        try:
            setattr(generic, name, getattr(program, name))
        except AttributeError:
            pass
    copy_programs(program, generic)
    generic._fixed = {name: number for name, number in given.items() if name not in kept}
    generic._reload = read
    if not kept:
        return generic  # type: ignore[no-any-return]
    if not _SAMPLES_GIVEN:
        return generic.bind([float(given[name]) for name in kept])  # type: ignore[no-any-return]
    return generic.bind(  # type: ignore[no-any-return]
        [v if (v := given[name]).__class__ is tuple else float(v) for name in kept]
    )


def rebind(program: ScheduledKernel, values: Any) -> ScheduledKernel:
    """``ScheduledKernel.rebind``."""
    from ._errors import InvalidTypeError, InvalidValueError, UnsupportedError

    if not isinstance(values, Mapping):
        raise InvalidTypeError(
            "rebind() takes a mapping of each value's name to its number, "
            f"got {type(values).__name__}"
        )
    role = program._role
    if role is not None and role.slots:
        # A list parameter's items are float parameters by name (amps[0]); a
        # qudit parameter's qudits would have to be bound again with them.
        found = dict.fromkeys(of for _, kind, of, _ in role.symbols if kind == "slot")
        qudits = ", ".join(repr(name) for name in found)
        raise UnsupportedError(
            f"rebind() does not take a program with qudit parameters yet, and {qudits} "
            + ("is one" if len(found) == 1 else "are")
            + "; lower the kernel again with the new values"
        )
    generic = program.generic
    names = generic.parameters
    fixed: Mapping[str, int | float] = getattr(generic, "_fixed", {})
    before: dict[str, Any] = (
        dict(zip(names, program.arguments, strict=True)) if program.arguments else {}
    )
    after: dict[str, Any] = dict(before)
    lengths: dict[str, Any] = {}
    for name, value in values.items():
        if not isinstance(name, str):
            raise InvalidTypeError(
                f"rebind() names each value by a str, got {type(name).__name__} {name!r}"
            )
        if name in fixed:
            number = _length("rebind()", name, value)
            # The number it was loaded with is the program's already; a float
            # for one given as an int is checked as load checks it.
            was = fixed[name]
            if number != was or (isinstance(number, float) and not isinstance(was, float)):
                lengths[name] = number
            continue
        if name not in names:
            known = ", ".join(repr(n) for n in names)
            raise InvalidValueError(
                f"rebind(): the program has no value named {name!r}; "
                + (f"its values are {known}" if names else "it has no named values")
            )
        if value.__class__ is float and math.isfinite(value):
            after[name] = value
            continue
        listed = samples_of("rebind()", name, value)
        previous = before.get(name)
        if listed is not None and previous.__class__ is tuple and len(listed) != len(previous):
            # A waveform value of another length sets a length.
            lengths[name] = listed
            continue
        after[name] = listed if listed is not None else _real("rebind()", name, value)
    missing = [name for name in names if name not in after]
    if missing:
        raise InvalidTypeError(
            "rebind(): the program has no values yet, and "
            + ", ".join(repr(n) for n in missing)
            + (" is" if len(missing) == 1 else " are")
            + " not given; give every value the first time"
        )
    if lengths:
        read = getattr(generic, "_reload", None)
        if type(read) is tuple:
            # The arguments load kept: the record its rebinds share.
            from ._load import _Read

            read = generic._reload = _Read(read)  # type: ignore[attr-defined]
        if read is None:
            name = next(iter(lengths))
            raise InvalidValueError(
                f"rebind(): the value {name!r} sets a length, and the program keeps the "
                "schedule its module was written with (it was loaded without schedule=): "
                "load the function again with the new value"
            )
        # Loaded again from the module load parsed, as load loads it with
        # these numbers: scheduled again, and checked as a load checks it.
        return read.again({**fixed, **after, **lengths})  # type: ignore[no-any-return]
    if after == before:
        return program
    # A compiled kernel whose float values set a wait's length is scheduled
    # again with them by bind, as lower() schedules it.
    return generic.bind([after[name] for name in names])


def _length(where: str, name: str, value: Any) -> int | float:
    """*value*, a new number for the value *name* that sets a length, as
    ``load(values=)`` takes it: an ``int`` given as an integer, or a finite
    ``float``."""
    from ._errors import InvalidValueError

    if _integer(value):
        whole = operator.index(value)
        if whole not in _I64:
            raise InvalidValueError(
                f"{where}: the value of {name!r} is {whole}, outside the 64-bit integers"
            )
        return whole
    return _real(where, name, value)
