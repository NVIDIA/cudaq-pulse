# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Python state a rolled loop's body may change that the tracer cannot put
back: an iterator made before the loop, an object a method changes, a
random generator, a NumPy array changed in place.

A rolled body is traced once, and every iteration would then read the state
that one trace left. So a call, an assignment or a read of an iterator that
may change such state stops the trace before it runs, and the loop is
unrolled from the state before it. The tracer imports this module when a
branch arm or a rolled body first calls Python, changes an object in place
or reads an iterator.
"""

from __future__ import annotations

import collections
import sys
import types
from typing import Any

from .._errors import _hide
from ._emitter import _CONTAINERS, _MUTABLE, PulseIREmitter, _NotRollableError

# pytest leaves this module's lines out of a PulseError's traceback.
__tracebackhide__ = _hide

# A host call into these packages changes no Python state but an iterator
# passed to it, unless it is to one of the functions in _WRITES.
_COMPUTES = frozenset({"builtins", "math", "cmath", "numpy", "cudaq_pulse"})
_WRITES = frozenset(
    {
        "setattr",
        "delattr",
        "exec",
        "eval",
        "input",
        "copyto",
        "put",
        "place",
        "putmask",
        "put_along_axis",
        "fill_diagonal",
    }
)
_IMMUTABLE = frozenset({int, float, complex, bool, str, bytes, tuple, frozenset, range})
_SCALARS = frozenset({int, float, complex, bool, str, bytes, type(None)})
_SEQUENCES = (list, tuple, set, frozenset, collections.deque)
# The methods through which an augmented assignment, an item assignment or a
# del of an item changes an object in place.
_IN_PLACE = (
    "__iadd__",
    "__isub__",
    "__imul__",
    "__imatmul__",
    "__itruediv__",
    "__ifloordiv__",
    "__imod__",
    "__ipow__",
    "__ilshift__",
    "__irshift__",
    "__iand__",
    "__ixor__",
    "__ior__",
    "__setitem__",
    "__delitem__",
)
# The methods of a NumPy array or scalar that change it; the others compute.
_NUMPY_WRITES = frozenset(
    {
        "fill",
        "sort",
        "put",
        "resize",
        "partition",
        "setfield",
        "setflags",
        "itemset",
        "byteswap",
        "__setstate__",
        *_IN_PLACE,
    }
)
# The methods of the containers ``_note_mutation`` copies that consume an
# iterable they are given.
_CONSUMES = frozenset(
    {
        "extend",
        "extendleft",
        "update",
        "difference_update",
        "intersection_update",
        "symmetric_difference_update",
        "union",
        "intersection",
        "difference",
        "symmetric_difference",
        "isdisjoint",
        "issubset",
        "issuperset",
    }
)
# Lazy iterators a call makes from its arguments, without advancing them.
_ITERATORS = frozenset({zip, map, filter, enumerate, reversed})


class ChangesStateError(_NotRollableError):
    """The traced iteration of a rolled loop was about to change Python state
    that the iterations after it would read, and that cannot be put back."""


def in_rolled_body() -> bool:
    """Whether a rolled loop's body is being traced: ``PulseIREmitter._roll``
    runs further up this thread's stack, around the trace, inlined call or
    branch arm that asks. Asked only where a call or an assignment would
    change state, so that tracing pays nothing for it elsewhere."""
    roll = PulseIREmitter._roll.__code__
    frame: types.FrameType | None = sys._getframe(1)
    while frame is not None:
        if frame.f_code is roll:
            return True
        frame = frame.f_back
    return False


def _made_before(array: Any, method: Any) -> bool:
    """Whether the kernel could read the memory of *array* before one of the
    *method* calls (``PulseIREmitter._roll``, or ``_runtime_branch`` for the
    arms of an if) this trace is in: its locals there, or the globals and the
    closure of the functions it traces, hold an array on that memory,
    themselves or in a container or an object. Asked only where an array
    changes."""
    from ._guard import _attributes

    held: list[Any] = []
    found: list[Any] = []
    frame: types.FrameType | None = sys._getframe(1)
    while frame is not None:
        if "self" in frame.f_code.co_varnames:
            emitter = frame.f_locals.get("self")
            if isinstance(emitter, PulseIREmitter):
                held += (emitter._fn_globals, emitter._fn_closures)
                if frame.f_code is method.__code__:
                    found += (frame.f_locals["saved_locals"], *held)
                    held = []
        frame = frame.f_back
    numpy = sys.modules["numpy"]
    seen: dict[int, Any] = {}
    while found:
        value = found.pop()
        cls = type(value)
        if cls in _SCALARS or id(value) in seen:
            continue
        seen[id(value)] = value
        if issubclass(cls, numpy.ndarray):
            if numpy.may_share_memory(value, array):
                return True
        elif issubclass(cls, dict):
            found += dict.values(value)
        elif issubclass(cls, _SEQUENCES):
            found += next(c for c in _SEQUENCES if issubclass(cls, c)).__iter__(value)
        else:
            found += (getattr(value, name, None) for name in _attributes(value))
    return False


def _arrays(values: list[Any]) -> list[Any]:
    """The NumPy arrays among *values*, and in the lists and tuples among
    them, that can be written to."""
    numpy = sys.modules.get("numpy")
    if numpy is None:
        return []
    return [
        v
        for value in values
        for v in (value if value.__class__ in (list, tuple) else (value,))
        if issubclass(type(v), numpy.ndarray) and v.flags.writeable
    ]


def _arm_changed(array: Any) -> Exception:
    from ._emit_errors import arm_changed_an_array

    return arm_changed_an_array()


def _refused(array: Any) -> Exception | None:
    """What to raise where the code being traced changes *array* in place:
    nothing for one made in the rolled body or the arm the code is in."""
    if _made_before(array, PulseIREmitter._roll):
        return ChangesStateError()
    return _arm_changed(array) if _made_before(array, PulseIREmitter._runtime_branch) else None


def check_arrays(arrays: list[tuple[Any, Any]], refused: Any = _arm_changed) -> None:
    """Raise what *refused* gives for one of *arrays* that no longer holds
    what its copy does, and give it back what it held. By default they are
    those the kernel's names held when an arm, traced now, began. An arm may
    not change them at all: the arms are traced one after the other, and the
    code after them would read both changes."""
    for array, copy in arrays:
        if array.tobytes() != copy.tobytes() and (error := refused(array)) is not None:
            array[...] = copy
            raise error


def _watched(fn: Any, owner: Any) -> Any:
    """*fn*, a method of *owner* or a function given NumPy arrays. What it
    writes to them is found by comparing each with a copy: a NumPy function
    takes the array it writes to in many places (``out=``, the last positional
    argument, ``np.add.at``), and a Python one may write to any."""

    def watched(*args: Any, **kwargs: Any) -> Any:
        before = [(a, a.copy()) for a in _arrays([owner, *args, *kwargs.values()])]
        result = fn(*args, **kwargs)
        check_arrays(before, _refused)
        return result

    watched.__self__ = owner  # type: ignore[attr-defined]  # read by call_error
    return watched


def may_change_state(fn: Any, owner: Any, fname: str, kwargs: dict[str, Any] | None) -> bool:
    """Whether a host call of *fn*, not a method of a container
    ``_note_mutation`` copies, may change Python state other than an
    iterator passed to it: the object it is a method of, unless that is an
    immutable value or a NumPy array or scalar it does not write to; a
    random generator it draws from; anything a user function reaches."""
    cls = owner.__class__
    if cls in _IMMUTABLE:
        return False
    if cls.__module__ == "numpy":
        return fname in _NUMPY_WRITES or (kwargs is not None and "out" in kwargs)
    module = getattr(fn, "__module__", None) or ""
    top = module.partition(".")[0]
    if top not in _COMPUTES or module.startswith("numpy.random"):
        return True
    return fname in _WRITES or (kwargs is not None and "out" in kwargs)


def changes_in_place(obj: Any) -> bool:
    """Whether an item assignment or an augmented assignment may change
    *obj*, which is not one of the containers ``_MUTABLE`` names, in place."""
    cls = obj.__class__
    return cls not in _IMMUTABLE and any(hasattr(cls, name) for name in _IN_PLACE)


def advances_an_iterator(
    mutated: dict[int, tuple[Any, Any]], args: list[Any], kwargs: dict[str, Any] | None
) -> bool:
    """Whether a call is passed an iterator that the body or arm being
    traced, whose record of changed containers is *mutated*, did not make."""
    for value in [*args, *kwargs.values()] if kwargs else args:
        if hasattr(value.__class__, "__next__"):
            noted = mutated.get(id(value))
            if noted is None or noted[1] is not None:
                return True
    return False


def check_read(iterator: Any) -> None:
    """Stop a rolled body's trace before the tracer itself takes items from
    *iterator*, as ``for`` and ``*`` do, unless the body made it."""
    arm = PulseIREmitter._trace_arm.__code__
    roll = PulseIREmitter._roll.__code__
    frame: types.FrameType | None = sys._getframe(1)
    while frame is not None:
        if frame.f_code is arm or frame.f_code is roll:
            noted = frame.f_locals["mutated"].get(id(iterator))
            if noted is not None and noted[1] is None:
                return
            if frame.f_code is roll:
                raise ChangesStateError
        frame = frame.f_back


def checked_call(
    emitter: PulseIREmitter,
    fn: Any,
    owner: Any,
    fname: str,
    args: list[Any],
    kwargs: dict[str, Any] | None,
) -> Any:
    """Before *emitter* calls *fn* as Python in a branch arm or a rolled
    body: raise ``ChangesStateError`` in a rolled body if the call may change
    state a later iteration reads. Returns what to call: *fn*, for one that
    makes an iterator, *fn* that marks the iterator free to advance, or for
    one given NumPy arrays, *fn* that looks at what it wrote to them.
    Between measured ifs (a record of another class) nothing is checked."""
    mutated = emitter._mutated
    if mutated.__class__ is not dict:
        return fn
    assert mutated is not None
    if owner.__class__ in _CONTAINERS or isinstance(owner, _MUTABLE):
        # A method of a container changes that container only, which the
        # tracer copies, or also an iterator it consumes (lst.extend(it)).
        if fname in _CONSUMES and advances_an_iterator(mutated, args, kwargs) and in_rolled_body():
            raise ChangesStateError
        return fn
    if (
        may_change_state(fn, owner, fname, kwargs) or advances_an_iterator(mutated, args, kwargs)
    ) and in_rolled_body():
        if fn.__class__ is types.FunctionType:
            # A Python helper whose code is known to change nothing keeps
            # the loop rolled. Read only here, where the loop would unroll.
            from ._host_helpers import changes_nothing

            if changes_nothing(fn, args, kwargs):
                return fn
        raise ChangesStateError
    if fn is iter or (fn.__class__ is type and fn in _ITERATORS):

        def made_here(*args: Any, **kwargs: Any) -> Any:
            # An iterator made here, as by zip(...), is free to advance.
            made = fn(*args, **kwargs)
            emitter._note_fresh(made)
            return made

        return made_here
    if getattr(fn, "__module__", None) != "builtins" and _arrays(
        [owner, *args, *(kwargs or {}).values()]
    ):
        return _watched(fn, owner)
    return fn


def check_in_place(obj: Any) -> None:
    """Stop a rolled body's trace before it changes *obj*, which is not one
    of the containers ``_note_mutation`` copies, in place: the change could
    not be put back. Refuse the change in an arm if *obj* is a NumPy array
    made before it."""
    if changes_in_place(obj):
        if in_rolled_body():
            raise ChangesStateError
        for array in _arrays([obj.base if type(obj).__name__ == "flatiter" else obj]):
            if (error := _refused(array)) is not None:
                raise error
