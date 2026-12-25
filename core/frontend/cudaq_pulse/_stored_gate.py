# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The handle ``QuantumSystem.gate`` gives for a stored gate.

Kept apart from ``cudaq_pulse.gates``, which a kernel that reads a
calibration (``line.get_calibration(pulse.gates.X)``) loads: only a
program that binds a stored gate loads this module."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from ._errors import _hide
from .ops import call

if TYPE_CHECKING:
    from ._device import Qudit
    from ._units import Time

# pytest leaves this module's lines out of a PulseError's traceback.
__tracebackhide__ = _hide


class StoredGate:
    """A gate kept in a quantum system's ``mlir_definitions``, by its name,
    as ``QuantumSystem.gate(name)`` gives it.

    Called in a kernel, ``gate(*qudits, **values)`` runs the definition
    as ``call(name, *qudits, **values)`` does (``cudaq_pulse.ops.call``):
    on the qudits in the order the definition takes them, each value by
    the name the definition gives it, a float or, for a length, an int
    number of cycles. A length the call leaves out is the one the
    definition is written at. It returns what the definition returns:
    ``None``, one measurement, or a tuple of them.

    The gate is its name: which definition runs is read when the kernel
    compiles, from the quantum system the compile binds, so a kernel
    compiled for a recalibrated system runs that system's definition, and
    one compiled for a system with no definition of the name is refused,
    naming the definitions it has. Two gates of one name are equal. A gate
    pickles, and a kernel reads it from a global, a closure or an
    argument alike.

    Called outside a kernel, it raises ``CompilationError``.
    """

    __slots__ = ("_name",)

    def __init__(self, name: str) -> None:
        if not isinstance(name, str):
            from ._errors import InvalidTypeError

            raise InvalidTypeError(f"a gate's name is a str, got {type(name).__name__}")
        self._name = name

    @property
    def name(self) -> str:
        """The name of the definition, a key of ``mlir_definitions``."""
        return self._name

    def __call__(self, *qudits: Qudit, **values: int | float | Time) -> Any:
        # A kernel inlines this: call() of the compile's system. Its frame
        # is left out of where a call is said to be (kernel/_definition_calls.py).
        return call(self._name, *qudits, **values)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, StoredGate):
            return NotImplemented
        return self._name == other._name

    def __hash__(self) -> int:
        return hash((StoredGate, self._name))

    def __repr__(self) -> str:
        return f"StoredGate({self._name!r})"

    def __reduce__(self) -> tuple[Any, ...]:
        return (StoredGate, (self._name,))


# The code of a call, which says where a call is from the line that calls
# the gate.
CALL_CODE = StoredGate.__call__.__code__
