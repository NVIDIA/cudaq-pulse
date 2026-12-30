# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A coupling that states its own operator: ``Coupling(..., operator=f)``.

``f`` is a callable of the two qudits' lowering operators that gives the
operator ``O`` of the term ``g (O + O^dagger)``. Such a coupling is of a
class made for its callable from the class it was built as, with
``operator`` a class attribute, so its fields are a plain coupling's and a
coupling given no operator runs none of this module (it is loaded when the
first such coupling is made). Its ``_calibrations`` is a copy whose content,
which a quantum system's fingerprint takes, also holds the callable's
identity: its module, qualified name and the number this process first gave
it (never its address).
"""

from __future__ import annotations

import itertools
import pickle
import sys
import threading
import types
import weakref
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, NoReturn

from .._errors import (
    InvalidTypeError,
    InvalidValueError,
    Problem,
    QuantumSystemDefinitionError,
    _count,
    _hide,
)
from .base import (
    _COUPLING_GATES,
    _NO_CALIBRATIONS,
    Coupling,
    _Calibrations,
    _calibrations,
    _plain_value,
)

# pytest leaves this module's lines out of a PulseError's traceback.
__tracebackhide__ = _hide

if TYPE_CHECKING:
    from typing import Self

    from .base import _Description


# The number each callable was first given in this process, by the
# callable; the same by id for a callable that takes no weak reference,
# kept with it.
_SERIALS: weakref.WeakKeyDictionary[Any, int] = weakref.WeakKeyDictionary()
_KEPT_SERIALS: dict[int, tuple[Any, int]] = {}
_NEXT = itertools.count(1)
_LOCK = threading.Lock()

# The class made for each (class, callable), by their ids; each lives as long
# as a coupling of it does, and holds the callable.
_CLASSES: weakref.WeakValueDictionary[tuple[int, Any], type] = weakref.WeakValueDictionary()


def _matrices(given: Sequence[Any], where: str) -> tuple[Any, Any]:
    """``operator=(Xa, Xb)``: two Hermitian matrices as rows of numbers."""
    from ._spectrum import drive_operator

    try:
        return (drive_operator(given[0]), drive_operator(given[1]))
    except (InvalidTypeError, InvalidValueError) as error:
        raise type(error)(
            f"the operator of {where} is two Hermitian matrices, one per qudit in its "
            f"eigenbasis: {str(error).replace('the drive operator', 'one')}"
        ) from None


def fingerprint_of(given: Any) -> tuple[Any, ...]:
    """What a quantum system's fingerprint takes of a callable: its module,
    qualified name and the number it was first given in this process (two
    functions of one name, a function defined again or two lambdas of one
    line, are not one). Of two matrices: their numbers."""
    if given.__class__ is tuple:
        return ("matrices", given)
    with _LOCK:
        try:
            serial = _SERIALS.get(given)
            if serial is None:
                serial = _SERIALS[given] = next(_NEXT)
        except TypeError:
            kept = _KEPT_SERIALS.get(id(given))
            if kept is None or kept[0] is not given:
                kept = _KEPT_SERIALS[id(given)] = (given, next(_NEXT))
            serial = kept[1]
    return (
        "callable",
        getattr(given, "__module__", None),
        getattr(given, "__qualname__", type(given).__qualname__),
        serial,
    )


class _Operated:
    """What a coupling given ``operator=`` adds to its class: ``operator``,
    a class attribute of the class made for it (``_operated_class``)."""

    __slots__ = ()
    if TYPE_CHECKING:
        operator: Any
        qudits: tuple[int, ...]
        strength_hz: Any
        _calibrations: Any

    def __init__(
        self,
        qudits: Any,
        strength_hz: Any,
        calibrations: Any = _NO_CALIBRATIONS,
        operator: Any = None,
        control: Any = _Calibrations,
        charge_coupling_hz: Any = tuple,
    ) -> None:
        # The class made for an operator, called again: a coupling of the
        # class it was made from, built as that class builds one.
        base: Any = type(self).__mro__[2]
        object.__setattr__(self, "__class__", base)
        base.__init__(
            self, qudits, strength_hz, calibrations, operator, control, charge_coupling_hz
        )

    def __eq__(self, other: object) -> bool:
        # Of one operator, and equal as the couplings of its class are: a
        # coupling given a control compares by its control too.
        if isinstance(other, Coupling) and other.operator is not self.operator:
            if not (self.operator.__class__ is tuple and other.operator == self.operator):
                return False
        return super().__eq__(other)

    __hash__ = Coupling.__hash__

    def __copy__(self) -> Self:
        # A coupling is read-only: a copy is itself (a lambda's would not
        # pickle, which copy otherwise goes through).
        return self

    def __deepcopy__(self, memo: Any) -> Self:
        return self

    def __repr__(self) -> str:
        name = getattr(self.operator, "__qualname__", None) or repr(self.operator)
        if self.operator.__class__ is tuple:
            name = repr(tuple(tuple(map(list, m)) for m in self.operator))
        shown = (
            f"{type(self).__name__}(qudits={self.qudits!r}, strength_hz={self.strength_hz!r}, "
            f"calibrations={_plain_value(self._calibrations)!r}, operator={name}"
        )
        control = self.control  # type: ignore[attr-defined]
        return shown + ("" if control is None else f", control={control!r}") + ")"

    def _values(self) -> dict[str, Any]:
        values = {
            "qudits": self.qudits,
            "strength_hz": self.strength_hz,
            "calibrations": _Calibrations(dict(self._calibrations)),
            "operator": self.operator,
        }
        control = self.control  # type: ignore[attr-defined]
        if control is not None:
            values["control"] = control
        return values

    def __reduce__(self) -> tuple[Any, ...]:
        _picklable(self.operator, self.qudits)
        control = self.control  # type: ignore[attr-defined]
        if control is not None:
            from .tuning import _picklable as _control_picklable

            a, b = self.qudits
            _control_picklable(control, f"the control of the coupling of qudits {a} and {b}")
        values = self._values()
        values["calibrations"] = dict(values["calibrations"])
        return (_rebuilt, (_root(type(self)), values))

    def replace(self, **changes: Any) -> Coupling:
        """A copy with the fields *changes* names set to their values;
        ``operator=None`` gives one with the model's operator."""
        from .base import _replaced_calibrations

        values = self._values()
        values.update(changes)
        _replaced_calibrations(self, values, changes)
        made: Coupling = _root(type(self))(**values)
        return made

    __replace__ = replace

    def _refused_in_file(self, described: _Description) -> NoReturn:
        file_problems(described)
        raise AssertionError("no coupling of the system states its own operator")


def _root(cls: type) -> type:
    """The class a coupling of class *cls* was built as: past the classes
    made for its operator and for its control."""
    from .tuning import _Controlled

    for made in cls.__mro__:
        if issubclass(made, Coupling) and not issubclass(made, (_Operated, _Controlled)):
            return made
    return Coupling


def _rebuilt(cls: type, values: dict[str, Any]) -> Coupling:
    made: Coupling = cls(**values)
    return made


def _picklable(given: Any, qudits: tuple[int, ...]) -> None:
    """Refuse to pickle a coupling whose operator is a function pickle
    cannot name (a lambda, a function made in another function, one defined
    again): a pickle holds a function by its module and qualified name."""
    if not isinstance(given, types.FunctionType):
        return
    module = getattr(given, "__module__", None)
    qualname = getattr(given, "__qualname__", "")
    found: Any = sys.modules.get(module) if isinstance(module, str) else None
    if "<" not in qualname:
        for part in qualname.split("."):
            found = getattr(found, part, None)
    if found is not given:
        a, b = qudits
        raise pickle.PicklingError(
            f"the operator of the coupling of qudits {a} and {b} is the function "
            f"{qualname or given!r}, which a pickle holds by its module and name, and this one "
            "is not reachable by them (a lambda, a function made in another function, or one "
            "defined again); define it at the top level of a module"
        )


def _operated_class(base: type, operator: Any) -> type:
    """The class of a coupling of class *base* given *operator*."""
    key = (id(base), operator if operator.__class__ is tuple else id(operator))
    with _LOCK:
        made = _CLASSES.get(key)
        if (
            made is None
            or (getattr(made, "operator", None) is not operator and operator.__class__ is not tuple)
            or made.__mro__[2] is not base
        ):
            made = type(
                base.__name__,
                (_Operated, base),
                {
                    "__slots__": (),
                    "__module__": base.__module__,
                    "__qualname__": base.__qualname__,
                    "operator": operator if operator.__class__ is tuple else staticmethod(operator),
                },
            )
            _CLASSES[key] = made
    return made


def operator_coupling(
    coupling: Coupling,
    qudits: Any,
    strength_hz: Any,
    calibrations: Any,
    operator: Any,
    given: Any = _Calibrations,
) -> None:
    """What ``Coupling(..., operator=operator)`` builds into *coupling*: its
    fields, and the class made for *operator*; ``None`` is the model's
    operator, a coupling of the class it was built as. *given* is what
    ``Coupling.__init__`` made of ``control=`` and ``charge_coupling_hz=``
    (the control, or both as a ``tuning._Both``)."""
    if qudits.__class__ is not tuple and isinstance(qudits, Sequence):
        qudits = tuple(qudits)
    where = f"the coupling of qudits {qudits}"
    control: Any = None
    if given is not _Calibrations and given is not None:
        from .tuning import _Both

        both = given.__class__ is _Both
        control, charge = (given.control, given.charge) if both else (given, None)
        if control is _Calibrations:
            control = None
        if charge is not None and operator is not None:
            raise InvalidValueError(
                f"{where} is given an operator and a charge coupling; a coupling that states "
                "its own operator is turned on by its own control (control=), not through its "
                "qudits' tunings"
            )
    if operator is not None and not callable(operator):
        if isinstance(operator, Sequence) and len(operator) == 2:
            operator = _matrices(operator, where)
        else:
            raise InvalidTypeError(
                f"the operator of {where} is a callable of the two qudits' lowering operators, "
                "as operator=lambda a, b: a @ a @ b.conj().T, or two Hermitian matrices, one per "
                "qudit in its eigenbasis, as operator=(n_a, n_b); got "
                f"{type(operator).__name__}"
            )
    if calibrations.__class__ is not _Calibrations:
        calibrations = _calibrations(calibrations, where, _COUPLING_GATES)
    base: Any = type(coupling)
    if issubclass(base, _Operated):
        base = base.__mro__[2]
    if control is not None or (given is not _Calibrations and given is not None):
        # The control, and the class made for it (tuning._controlled_class),
        # as Coupling(..., control=) builds them; the operator's class is
        # made from that one, so the coupling is of both.
        from .tuning import _controlled_coupling

        _controlled_coupling(coupling, qudits, strength_hz, calibrations, given)
        if operator is None:
            return
        calibrations = coupling._calibrations
        base = type(coupling)
    elif "_Controlled" in {c.__name__ for c in base.__mro__}:
        from .tuning import _Controlled

        # A coupling with a control replaced with none: the plain class.
        base = next(c for c in base.__mro__ if not issubclass(c, _Controlled))
    set_ = object.__setattr__
    set_(coupling, "qudits", qudits)
    set_(coupling, "strength_hz", strength_hz)
    if operator is None:
        set_(coupling, "_calibrations", calibrations)
        set_(coupling, "__class__", base)
        return
    content = _Calibrations(dict(calibrations))
    held = calibrations._content
    # The control's part of the content stays (and its kind of tuple).
    content._content = held.__class__((*held, ("operator", fingerprint_of(operator))))
    set_(coupling, "_calibrations", content)
    set_(coupling, "__class__", _operated_class(base, operator))


def file_problems(described: _Description) -> None:
    """Refuse to write *described* to a system file if a coupling of it
    states its own operator: a file holds numbers, not functions."""
    problems = []
    for i, coupling in enumerate(described.couplings):
        operator = coupling.operator
        if operator is None or operator.__class__ is tuple:
            continue
        name = getattr(operator, "__qualname__", None) or type(operator).__name__
        problems.append(
            Problem(
                f"is a function ({name}), which a system file cannot hold",
                path=f"couplings[{i}].operator",
                value=operator,
                fix="reach the system by a registered name, or write the file without the "
                "coupling and give it with Coupling(..., operator=...) after reading",
            )
        )
    if problems:
        raise QuantumSystemDefinitionError(
            f"{_count(len(problems), 'problem')} in the quantum system {described.name!r}",
            problems=problems,
        )
