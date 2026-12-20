# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A qudit handle a kernel reads from a global or a closure (``Q[2]``,
``qs.qudit("B0")``), and a dict keyed by qudit handles read with one of
the kernel's qudits (``BUFFER[q]``). Loaded only when a trace meets one:
a kernel that compiles without them runs nothing of this."""

from __future__ import annotations

from typing import Any

from .._device import QuantumSystemMismatchError, Qudit
from .._errors import InternalError, _hide
from ._emitter import _ACQUIRES
from .ir_builder import CompilationError, IRValue

# pytest leaves this module's lines out of a PulseError's traceback.
__tracebackhide__ = _hide

_BOUND = (
    "binds its qudits at each call (parameters annotated Qudit or Register), so it names "
    "qudits by its parameters only"
)


def _target(emitter: Any) -> Any:
    """The quantum system the trace compiles for, or None: ``compile()``
    hands the builder the system's own ``_line_tones``."""
    return getattr(getattr(emitter.b, "line_tones", None), "__self__", None)


def _bound_at_call(emitter: Any) -> bool:
    """Whether the kernel binds its qudits at each call: those trace as
    qudits of negative index (``compiler.build``)."""
    return any(index < 0 for index in emitter.b._qref_to_qudit.values())


def qudit_ref(emitter: Any, fname: str, value: Any, place: int = 1) -> IRValue | None:
    """The kernel's qudit that the handle *value*, given to *fname* as its
    argument *place*, names; None when *value* is no qudit handle."""
    if value.__class__ is not Qudit:
        return None
    for held in emitter.locals.values():
        # From a list or tuple the kernel holds, such as one it was passed:
        # refused as before (operand_error says how to pass qudits).
        if held.__class__ in (list, tuple) and any(item is value for item in held):
            return None
    target = _target(emitter)
    where = f"{fname}(): argument {place} is qudit {value.index} of {value.quantum_system.name}"
    if target is None:
        raise CompilationError(
            f"{where}; a kernel names a qudit by its handle only when it compiles for a "
            "quantum system",
            code="wrong_argument",
        )
    if value.quantum_system.fingerprint != target.fingerprint:
        # Handles of two quantum systems in one call, as two passed handles
        # of two quantum systems would be.
        raise QuantumSystemMismatchError(
            f"{where}, and the kernel compiles for {target.name}: take the handle from "
            f"{target.name}, or pass handles of {value.quantum_system.name} (or compile "
            "for it)"
        )
    if _bound_at_call(emitter):
        raise CompilationError(f"{where}, and the kernel {_BOUND}", code="wrong_argument")
    # One qudit is one value of the trace: its lines are keyed by it.
    builder = emitter.b
    index = value.index
    # Counted again at each use: undoing a loop body counts the program's
    # qudits as they were before it.
    if builder.qudit_count <= index:
        builder.qudit_count = index + 1
    for vid, held in builder._qref_to_qudit.items():
        if held == index:
            return IRValue(vid, "qref")
    # A qudit the kernel was not given is a value of the whole trace, as
    # an argument is: its id is below every id the trace gives, so a loop
    # body traced again, or undone, keeps it, and its lines are acquired
    # before the loop (the builder records a qudit, it writes no op).
    vid = -2 - index
    builder._qref_to_qudit[vid] = index
    return IRValue(vid, "qref")


def named_by_handle(emitter: Any, fname: str, call_args: list[Any]) -> tuple[Any, ...]:
    """What ``get_drive_line`` or ``get_readout_line`` gives for a handle in
    *call_args*; the error for an operand of the wrong type to any op of
    one operand."""
    if fname in _ACQUIRES:
        ref = qudit_ref(emitter, fname, call_args[0])
        if ref is not None:
            # The acquisition is counted by the call made with the qudit.
            emitter._acquired[0] -= 1
            return emitter._emit_pulse_call(fname, [ref, *call_args[1:]])  # type: ignore[no-any-return]
    from ._emit_errors import operand_error

    raise operand_error(fname, call_args)


def subscripted(emitter: Any, mapping: Any, key: Any) -> tuple[Qudit, Any]:
    """``mapping[key]``, which Python refused: for a dict read with one of
    the kernel's qudits, that qudit's handle and its entry; any other read
    is the error of Python's refusal (read again for its words)."""
    if key.__class__ is not IRValue or key.vtype != "qref" or mapping.__class__ is not dict:
        try:
            mapping[key]
        except (TypeError, IndexError, KeyError) as error:
            raise CompilationError(
                f"subscript failed: {type(mapping).__name__}[{key!r}]: {error}",
                code="python_error",
            ) from error
        raise InternalError(f"subscript: {type(mapping).__name__}[{key!r}] was refused once")
    target = _target(emitter)
    if target is None:
        raise CompilationError(
            "a dict is read with a qudit only in a kernel that compiles for a quantum system",
            code="python_error",
        )
    index = emitter.b._qref_to_qudit[key.vid]
    if index < 0 or _bound_at_call(emitter):
        raise CompilationError(
            f"a dict is read with a qudit, and the kernel {_BOUND}", code="python_error"
        )
    handle = Qudit(target, index, index)
    if handle not in mapping:
        raise CompilationError(
            f"a dict read with qudit {index} of {target.name} has no key for it",
            code="python_error",
            fix=f"key the dict by qudit handles of {target.name}",
        )
    # With the handle, as the tracer keeps the read for the guard.
    return handle, mapping[handle]
