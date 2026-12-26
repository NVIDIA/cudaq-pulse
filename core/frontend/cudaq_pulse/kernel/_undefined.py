# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A name that a kernel reads and that nothing in its scope defines, other
than a pulse op's name.

The tracer resolves a name that is not a local, a global, a closure variable
or a built-in when the kernel uses it (``PulseIREmitter._resolve_global``). A
pulse op's name gives ``("__unresolved__", name)``, which a call takes as
that op. Any other name gives an ``Undefined`` from this module, loaded only
then, so a kernel that reads no such name does not load it.

An ``Undefined`` is the same tuple, so the tracer calls it and reads its
attributes as before: a call of it is refused as a call of an unknown pulse
op is, and an attribute of it is ``("__unresolved__", attribute)``. Any
other use is refused as Python refuses the name: a truth test, a
number conversion, an operator or a comparison on it, or an op given it, raises
``CompilationError: name '...' is not defined``, with the closest name in
scope when one is close. Its length, items and iteration stay a tuple's,
which the tracer reads.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from .._errors import CompilationError

if TYPE_CHECKING:
    from ._emitter import PulseIREmitter


def _refuse(self: Undefined, *args: Any) -> Any:
    raise self.error()


class Undefined(tuple[str, str]):
    """The name *name*, read in the trace of *emitter*: a tuple
    ``("__unresolved__", name)``, as the tracer's placeholder for a name it
    does not find, so that a call of it and an attribute of it are traced as
    before (``PulseIREmitter._dispatch_call`` and the tracer's ``LOAD_ATTR``)."""

    emitter: PulseIREmitter

    def __new__(cls, emitter: PulseIREmitter, name: str) -> Undefined:
        self = super().__new__(cls, ("__unresolved__", name))
        self.emitter = emitter
        return self

    @property
    def name(self) -> str:
        return self[1]

    def __repr__(self) -> str:
        return f"<undefined name {self.name!r}>"

    def error(self) -> CompilationError:
        """Python's NameError for the name, with the closest name in scope."""
        from ._emit_errors import unknown
        from ._emitter import _BUILTINS

        emitter = self.emitter
        known = [*emitter.locals, *emitter._fn_globals, *emitter._fn_closures, *_BUILTINS]
        return unknown(f"name {self.name!r} is not defined", "unknown_name", self.name, known)

    # A truth test, a number conversion, an operator or a comparison. A tuple's
    # length, items and iteration stay, for the tracer's own reading.
    __bool__ = __index__ = __int__ = __float__ = __complex__ = __format__ = _refuse
    __contains__ = __neg__ = __pos__ = __abs__ = __invert__ = _refuse
    __eq__ = __ne__ = __lt__ = __le__ = __gt__ = __ge__ = _refuse
    __add__ = __sub__ = __mul__ = __matmul__ = __truediv__ = __floordiv__ = _refuse
    __mod__ = __divmod__ = __pow__ = __lshift__ = __rshift__ = _refuse
    __and__ = __xor__ = __or__ = _refuse
    __radd__ = __rsub__ = __rmul__ = __rmatmul__ = __rtruediv__ = __rfloordiv__ = _refuse
    __rmod__ = __rdivmod__ = __rpow__ = __rlshift__ = __rrshift__ = _refuse
    __rand__ = __rxor__ = __ror__ = _refuse
    __hash__ = tuple.__hash__
