# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tuning a qudit's frequency and turning a coupling on.

A qudit's ``tuning`` and a coupling's ``control`` are callables of an
amplitude, an offset from the idle point in whatever unit the coupling line
carries: ``PhysicalQudit(..., tuning=f)`` with ``f(a)`` the qudit's 0-1
frequency in Hz (or the frequency and the anharmonicity, a pair), and
``Coupling(..., control=g)`` with ``g(a)`` the pair's exchange in Hz. Any
callable does; the ready-made ones here are written to a system file:
``FluxTuning`` (a flux-tuned transmon), ``ExchangeControl`` (an exchange
tabulated against its amplitude) and ``Table`` (any value tabulated against
its amplitude). ``Coupling(..., charge_coupling_hz=g_c)`` is a pair coupled
through charge, whose exchange its qudits' tunings make.

A qudit given a tuning, or a coupling given a control or a charge coupling,
is of a class made from ``PhysicalQudit`` or ``Coupling`` when that value
is first given (one per value): a qudit or a coupling without one is built,
compared, printed and pickled by the code it always was, and this module
loads only when one is given or read.
"""

from __future__ import annotations

import itertools
import math
import numbers
import pickle
import sys
import threading
import types
import weakref
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from .._errors import (
    InvalidTypeError,
    InvalidValueError,
    Problem,
    QuantumSystemDefinitionError,
    _count,
    _hide,
)
from . import _file_steps
from .base import (
    _COUPLING_GATES,
    Coupling,
    Offset,
    PhysicalQudit,
    _Calibrations,
    _calibrations,
    _Component,
    _Field,
    _finite,
    _HeldQudit,
    _offset_hz,
    _OwnCarrierQudit,
    _plain_value,
    _QuditFields,
)

# pytest leaves this module's lines out of a PulseError's traceback.
__tracebackhide__ = _hide

if TYPE_CHECKING:
    from collections.abc import Mapping

    import numpy as np
    import numpy.typing as npt

__all__ = [
    "CouplingPoint",
    "ExchangeControl",
    "FluxTuning",
    "Table",
]


# Charge states -25..25, as transmon_model.TransmonCircuit diagonalizes them.
_CHARGE_CUTOFF = 25
# Operating points diagonalized at once: a batch of 51 x 51 matrices.
_BATCH = 512
# How far a coupling's control at amplitude 0 may be from its strength_hz,
# in Hz: the two state one idle exchange, which dresses the qudits
# (strength_hz) and against which a pulse's change is taken (the control).
# A difference of 1 Hz turns a phase of 2 pi x 1e-4 rad in 100 us, a
# coherence time of a good transmon; values that differ by more are two
# statements, and values computed in floating point differ by far less.
_IDLE_TOLERANCE_HZ = 1.0


class FluxTuning(_Component):
    """A qudit tuned by the flux through its SQUID: an asymmetric-SQUID
    transmon of charging energy ``ec_hz``, largest Josephson energy
    ``ej_max_hz`` and SQUID asymmetry ``asymmetry`` (d = (E_J2 - E_J1) /
    (E_J1 + E_J2)), idling at the flux ``idle_flux`` in flux quanta, from 0
    to 1/2, its sweet spots (the circuit is periodic and even in flux, so
    every idle point has its equal there).

    An amplitude is a flux offset from the idle point, in flux quanta
    (``unit`` ``"flux_quantum"``), and signed: the frequency is even about a
    sweet spot, so ``a`` and ``-a`` give the same one there, which is why a
    net-zero pulse returns the qudit to its frequency. The levels are the
    Cooper-pair box's, H = 4 E_C n^2 - E_J(Phi) cos(phi) with E_J(Phi) =
    E_J,max sqrt(cos^2(pi Phi) + d^2 sin^2(pi Phi)), diagonalized in the
    charge basis. Called with an amplitude (a float or an array), it gives
    the 0-1 frequency and the anharmonicity in Hz, as a pair.

    ``source`` says where the values come from: a citation, or the
    calibration entries they were read from (``Calibration.entry`` gives each
    with its kind, source and method).
    """

    __slots__ = ()
    _fields = ("ec_hz", "ej_max_hz", "asymmetry", "idle_flux", "source")
    _kind = "flux"
    unit = "flux_quantum"

    def __init__(
        self,
        *,
        ec_hz: float,
        ej_max_hz: float,
        asymmetry: float,
        idle_flux: float,
        source: str = "",
    ) -> None:
        object.__setattr__(self, "_values", (ec_hz, ej_max_hz, asymmetry, idle_flux, source))

    if TYPE_CHECKING:

        @property
        def ec_hz(self) -> float:
            """The charging energy E_C / h."""
            ...

        @property
        def ej_max_hz(self) -> float:
            """The Josephson energy E_J,max / h of the SQUID at zero flux."""
            ...

        @property
        def asymmetry(self) -> float:
            """The SQUID asymmetry d."""
            ...

        @property
        def idle_flux(self) -> float:
            """The flux (flux quanta) the qudit idles at."""
            ...

        @property
        def source(self) -> str:
            """Where the values come from."""
            ...

    else:
        ec_hz, ej_max_hz, asymmetry, idle_flux, source = map(_Field, range(5))

    def __call__(self, amplitude: Any) -> tuple[Any, Any]:
        """The 0-1 frequency and the anharmonicity (Hz) at the flux offset
        *amplitude* from the idle point: floats, or arrays for an array."""
        energies, _ = self._spectrum(amplitude, 3)
        return (
            _scalar(energies[..., 1], amplitude),
            _scalar(energies[..., 2] - 2.0 * energies[..., 1], amplitude),
        )

    def frequency_at(self, amplitude: Any) -> Any:
        """The 0-1 frequency (Hz) at the flux offset *amplitude* from the
        idle point: a float, or an array for an array of amplitudes."""
        energies, _ = self._spectrum(amplitude, 2)
        return _scalar(energies[..., 1], amplitude)

    def anharmonicity_at(self, amplitude: Any) -> Any:
        """The anharmonicity E_12 - E_01 (Hz) at *amplitude*."""
        energies, _ = self._spectrum(amplitude, 3)
        return _scalar(energies[..., 2] - 2.0 * energies[..., 1], amplitude)

    def amplitude_for(self, frequency_hz: Any) -> Any:
        """The flux offset from the idle point that puts the 0-1 frequency at
        *frequency_hz*, on the branch between the two sweet spots (fluxes 0
        and 1/2) the idle point is on; its negative gives the same frequency
        when the qudit idles at a sweet spot. A frequency the qudit cannot
        reach is an ``InvalidValueError``."""
        import numpy as np

        from .transmon_model import TransmonCircuit

        circuit = TransmonCircuit(self._values[0], self._values[1], self._values[2])
        idle = float(self._values[3])
        given = np.asarray(frequency_hz, dtype=float)
        found = np.array([circuit.flux_for_f01(float(f)) - idle for f in given.reshape(-1)])
        return _scalar(found.reshape(given.shape), frequency_hz)

    def _spectrum(
        self, amplitude: Any, count: int
    ) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
        """The first *count* energies above the ground state (Hz) and the
        charge matrix ``<i|n|j>`` at each amplitude, with the signs that make
        ``<i|n|i+1>`` positive, as ``TransmonCircuit.eigensystem`` gives them."""
        import numpy as np

        ec, ej_max, d, idle = (float(v) for v in self._values[:4])
        flux = idle + np.asarray(amplitude, dtype=float)
        flat = flux.reshape(-1)
        n = np.arange(-_CHARGE_CUTOFF, _CHARGE_CUTOFF + 1, dtype=float)
        size = n.size
        rows = np.arange(size)
        energies = np.empty((flat.size, count))
        charge = np.empty((flat.size, count, count))
        for start in range(0, flat.size, _BATCH):
            x = math.pi * flat[start : start + _BATCH]
            ej = ej_max * np.sqrt(np.cos(x) ** 2 + d**2 * np.sin(x) ** 2)
            h = np.zeros((x.size, size, size))
            h[:, rows, rows] = 4.0 * ec * n**2
            h[:, rows[:-1], rows[1:]] = -0.5 * ej[:, None]
            h[:, rows[1:], rows[:-1]] = -0.5 * ej[:, None]
            values, vectors = np.linalg.eigh(h)
            vectors = vectors[:, :, :count]
            for i in range(1, count):
                overlap = np.einsum("pk,k,pk->p", vectors[:, :, i - 1], n, vectors[:, :, i])
                vectors[:, :, i] *= np.where(overlap < 0, -1.0, 1.0)[:, None]
            energies[start : start + x.size] = values[:, :count] - values[:, :1]
            charge[start : start + x.size] = np.einsum("pki,k,pkj->pij", vectors, n, vectors)
        return (
            energies.reshape(flux.shape + (count,)),
            charge.reshape(flux.shape + (count, count)),
        )

    def _problems(self, where: str) -> list[Problem]:
        problems = []
        for name, value, ok in (
            ("ec_hz", self._values[0], _finite(self._values[0]) and self._values[0] > 0),
            ("ej_max_hz", self._values[1], _finite(self._values[1]) and self._values[1] > 0),
            ("asymmetry", self._values[2], _finite(self._values[2]) and 0 <= self._values[2] <= 1),
            (
                "idle_flux",
                self._values[3],
                _finite(self._values[3]) and 0.0 <= self._values[3] <= 0.5,
            ),
        ):
            if not ok:
                what = "a finite asymmetry in [0, 1]" if name == "asymmetry" else None
                problems.append(
                    Problem(
                        f"{value!r} is not {what or _WHAT[name]}",
                        path=f"{where}.{name}",
                        value=value,
                    )
                )
        return problems


_WHAT = {
    "ec_hz": "a finite energy above 0 Hz",
    "ej_max_hz": "a finite energy above 0 Hz",
    "idle_flux": "a flux between the sweet spots, 0 to 0.5 flux quanta",
}


def _table_problems(
    amplitudes: tuple[Any, ...], values: tuple[Any, ...], where: str, name: str
) -> list[Problem]:
    """The problems of a table of *values* (its field *name*) at *amplitudes*."""
    problems = []
    if len(amplitudes) < 2 or len(amplitudes) != len(values):
        problems.append(
            Problem(
                f"gives {len(amplitudes)} amplitudes and {len(values)} values",
                path=f"{where}.{name}",
                fix="give a value at each amplitude, at two amplitudes or more",
            )
        )
        return problems
    if not all(map(_finite, amplitudes)) or any(
        lo >= hi for lo, hi in zip(amplitudes, amplitudes[1:], strict=False)
    ):
        problems.append(
            Problem("must be finite and increasing", path=f"{where}.amplitudes", value=amplitudes)
        )
    elif not amplitudes[0] <= 0.0 <= amplitudes[-1]:
        problems.append(
            Problem(
                "does not span the idle point, amplitude 0",
                path=f"{where}.amplitudes",
                value=amplitudes,
                fix="give values at amplitudes on both sides of 0, or at 0",
            )
        )
    if not all(map(_finite, values)):
        problems.append(Problem("must be finite (Hz)", path=f"{where}.{name}", value=values))
    return problems


def _interpolated(amplitudes: tuple[Any, ...], values: tuple[Any, ...], at: Any, unit: str) -> Any:
    """*values* at *at*, linear between *amplitudes*; an amplitude outside
    them is an ``InvalidValueError``. A complex amplitude that is not real
    (a drive at a coupling line's tone) gives the value at its modulus
    turned by its phase, ``t(|A|) e^{i arg A}``; a real one, of any sign,
    the value there, as before."""
    import numpy as np

    given = np.asarray(at)
    turned = None
    if given.dtype.kind == "c":
        if np.any(given.imag):
            # The real ones keep their own sign; the others are taken at
            # their modulus and turned by their phase.
            real = given.imag == 0
            turned = np.where(real, 1.0 + 0j, np.exp(1j * np.angle(given)))
            given = np.where(real, given.real, np.abs(given))
        else:
            given = given.real
    given = np.asarray(given, dtype=float)
    if given.size and (given.min() < amplitudes[0] or given.max() > amplitudes[-1]):
        shown = f"{at!r}" if turned is None else f"{at!r} (at its modulus)"
        raise InvalidValueError(
            f"the table is given from {amplitudes[0]} to {amplitudes[-1]}{unit}; "
            f"{shown} is outside it"
        )
    found = np.interp(given, amplitudes, values)
    if turned is not None:
        found = found * turned
        return complex(found) if given.ndim == 0 else found
    return float(found) if given.ndim == 0 else found


class Table(_Component):
    """A value tabulated against an amplitude, linear between the
    ``amplitudes`` (offsets from the idle point, increasing, spanning 0):
    as a qudit's ``tuning``, ``values`` are its 0-1 frequency in Hz; as a
    coupling's ``control``, its exchange in Hz. Called with an amplitude (a
    float or an array), it gives the value there; an amplitude outside the
    table is an ``InvalidValueError``. A complex amplitude that is not real
    (a pulse at a coupling line's tone) gives the value at its modulus
    turned by its phase, ``t(|A|) e^{i arg A}``. ``source`` says where the
    table comes from. A system file holds it, which it does not a function."""

    __slots__ = ()
    _fields = ("amplitudes", "values", "source")
    _kind = "table"

    def __init__(
        self, amplitudes: Sequence[float], values: Sequence[float], *, source: str = ""
    ) -> None:
        object.__setattr__(self, "_values", (tuple(amplitudes), tuple(values), source))

    if TYPE_CHECKING:

        @property
        def amplitudes(self) -> tuple[float, ...]:
            """The amplitudes the values are given at, increasing."""
            ...

        @property
        def values(self) -> tuple[float, ...]:
            """The value at each amplitude, in Hz."""
            ...

        @property
        def source(self) -> str:
            """Where the table comes from."""
            ...

    else:
        amplitudes, values, source = map(_Field, range(3))

    def __call__(self, amplitude: Any) -> Any:
        """The value at *amplitude*: a float, or an array for an array."""
        return _interpolated(self._values[0], self._values[1], amplitude, "")

    def _problems(self, where: str) -> list[Problem]:
        return _table_problems(self._values[0], self._values[1], where, "values")


class ExchangeControl(_Component):
    """The pair's own control, such as a tunable coupler's flux or the
    voltage of a gate between two qudits: the 0-1 exchange J / 2 pi (Hz) of
    the coupled qudits at each of ``amplitudes`` (in ``unit``, offsets from
    the idle point, increasing, and spanning 0) is ``exchange_hz``, and
    linear between them. It moves no qudit's frequency. The exchange at 0 is
    the idle coupling, the coupling's ``strength_hz``. Called with an
    amplitude (a float or an array), it gives the exchange there; a complex
    amplitude that is not real, the exchange at its modulus turned by its
    phase, ``J(|A|) e^{i arg A}``. ``source`` says where the table comes
    from.
    """

    __slots__ = ()
    _fields = ("unit", "amplitudes", "exchange_hz", "source")
    _kind = "exchange"

    def __init__(
        self,
        *,
        unit: str,
        amplitudes: Sequence[float],
        exchange_hz: Sequence[float],
        source: str = "",
    ) -> None:
        object.__setattr__(self, "_values", (unit, tuple(amplitudes), tuple(exchange_hz), source))

    if TYPE_CHECKING:

        @property
        def unit(self) -> str:
            """The unit of an amplitude, as ``"volt"`` or ``"flux_quantum"``."""
            ...

        @property
        def amplitudes(self) -> tuple[float, ...]:
            """The amplitudes the exchange is given at, increasing."""
            ...

        @property
        def exchange_hz(self) -> tuple[float, ...]:
            """The exchange J / 2 pi at each amplitude."""
            ...

        @property
        def source(self) -> str:
            """Where the table comes from."""
            ...

    else:
        unit, amplitudes, exchange_hz, source = map(_Field, range(4))

    def __call__(self, amplitude: Any) -> Any:
        """The exchange (Hz) at *amplitude*: a float, or an array for an array."""
        unit, amplitudes, exchange = self._values[:3]
        return _interpolated(amplitudes, exchange, amplitude, f" {unit}")

    def at(self, amplitude: Any) -> CouplingPoint:
        """The coupling at *amplitude* of this control (a float or an array,
        in the control's unit, from its idle point): its 0-1 exchange."""
        j = self(amplitude)
        return CouplingPoint(
            frequencies_hz={},
            anharmonicities_hz={},
            exchange_hz=j,
            exchanges_hz={((0, 1), (1, 0)): j},
        )

    def _problems(self, where: str) -> list[Problem]:
        unit, amplitudes, exchange, _ = self._values
        problems = []
        if not (isinstance(unit, str) and unit):
            problems.append(
                Problem(
                    f"{unit!r} is not the name of a unit",
                    path=f"{where}.unit",
                    value=unit,
                    fix='name the unit of an amplitude, as "volt"',
                )
            )
        return problems + _table_problems(amplitudes, exchange, where, "exchange_hz")


@dataclass(frozen=True)
class CouplingPoint:
    """A coupling at an amplitude of its control, as ``ExchangeControl.at``
    reads it: each tuned qudit's 0-1 frequency and anharmonicity (Hz) by
    qudit index, the 0-1 exchange J / 2 pi (Hz), and the exchange of each
    pair of levels the control gives, keyed ``((i_a, i_b), (j_a, j_b))`` by
    the coupled qudits' levels in the coupling's order: ``((1, 1), (2, 0))``
    is ``|11> <-> |20>``. Floats, or arrays the shape of the amplitude. An
    ``ExchangeControl`` moves no qudit, so its point has no frequencies."""

    frequencies_hz: Mapping[int, Any]
    anharmonicities_hz: Mapping[int, Any]
    exchange_hz: Any
    exchanges_hz: Mapping[tuple[tuple[int, int], tuple[int, int]], Any]


def _scalar(values: Any, given: Any) -> Any:
    """*values*, a float where the amplitude *given* is a number."""
    import numpy as np

    return float(values) if np.ndim(given) == 0 else values


# The ready-made callables a system file holds, by the kind it writes.
KINDS: dict[str, type[_Component]] = {
    FluxTuning._kind: FluxTuning,
    ExchangeControl._kind: ExchangeControl,
    Table._kind: Table,
}


# ── A callable's identity ───────────────────────────────────────────────────

# The number each callable that is not a ready-made one was first given in
# this process, by the callable: what a quantum system's fingerprint takes
# of it besides its module and qualified name, since two functions of one
# name (a function defined again, two lambdas of one line) are not one.
_SERIALS: weakref.WeakKeyDictionary[Any, int] = weakref.WeakKeyDictionary()
# The same, by id, for a callable that takes no weak reference; kept with it.
_KEPT_SERIALS: dict[int, tuple[Any, int]] = {}
_NEXT = itertools.count(1)
_SERIAL_LOCK = threading.Lock()


def fingerprint_of(given: Any) -> tuple[Any, ...]:
    """What a quantum system's fingerprint takes of a tuning or a control:
    a ready-made one's class and values; any other callable's module,
    qualified name and the number it was first given in this process."""
    if isinstance(given, _Component):
        kind = type(given)
        return ("component", kind.__module__, kind.__qualname__, *map(_canonical, given._values))
    with _SERIAL_LOCK:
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


def _canonical(value: Any) -> Any:
    """*value* as a fingerprint takes it: equal values give equal content. A
    number is its float where that is exact (``1``, ``1.0`` and a numpy 1
    are one value; -0.0 is 0.0), and a sequence is tagged as one."""
    if value.__class__ is float:
        return value + 0.0
    if value.__class__ is str:
        return value
    if isinstance(value, numbers.Real) and not isinstance(value, bool):
        try:
            exact = float(value)
        except OverflowError:
            return ("number", repr(value))
        return exact + 0.0 if exact == value else ("number", repr(value))
    if isinstance(value, (tuple, list)):
        return ("sequence", *map(_canonical, value))
    return ("other", repr(value))


def _same(a: Any, b: Any) -> bool:
    """Whether two tunings or controls are one: the same object, or
    ready-made ones of equal values."""
    return a is b or (isinstance(a, _Component) and a == b)


def _picklable(given: Any, where: str) -> None:
    """Refuses to pickle a system whose *given* callable (the one at
    *where*) is a function pickle cannot name: a lambda, a function made in
    another function, one that is not reachable by its module and qualified
    name. Any other callable pickles as pickle pickles it."""
    if not isinstance(given, types.FunctionType):
        return
    module = getattr(given, "__module__", None)
    qualname = getattr(given, "__qualname__", "")
    found: Any = sys.modules.get(module) if isinstance(module, str) else None
    if "<" not in qualname:
        for part in qualname.split("."):
            found = getattr(found, part, None)
    if found is not given:
        raise pickle.PicklingError(
            f"{where} is the function {qualname or given!r}, which a pickle holds by its module "
            "and name, and this one is not reachable by them (a lambda, a function made in "
            "another function, or one defined again); define it at the top level of a module, "
            "or give a FluxTuning or a Table"
        )


def _checked(given: Any, field: str, owner: str) -> None:
    """Refuses *given* as the *field* (``tuning`` or ``control``) of
    *owner* if it is not a callable, or is a ready-made one with problems."""
    if not callable(given):
        made = "a FluxTuning" if field == "tuning" else "an ExchangeControl"
        raise InvalidTypeError(
            f"the {field} of {owner} must be a callable of the amplitude, such as a function, "
            f"a Table or {made}; got {type(given).__name__}"
        )
    found = getattr(given, "_problems", None) if isinstance(given, _Component) else None
    problems = found(field) if found is not None else []
    if problems:
        raise QuantumSystemDefinitionError(
            f"{_count(len(problems), 'problem')} in the {field} of {owner}", problems=problems
        )


def _calibrations_with(calibrations: Any, extra: tuple[Any, ...]) -> _Calibrations:
    """*calibrations* (checked) as a copy whose content, which a quantum
    system's fingerprint takes, also holds *extra*: so a system's
    fingerprint takes in a qudit's tuning, or a coupling's control, without
    a step for qudits and couplings that have none."""
    made = _Calibrations(dict(calibrations))
    made._content = _Extended((*made._content, extra))
    return made


class _Extended(tuple):  # type: ignore[type-arg]
    """The content of calibrations with what a tuning or a control adds
    (``_calibrations_with``): written and compared as a tuple, hashed as
    the content of the same calibrations without it, as the calibrations
    compare equal to them; pickled as those calibrations, the qudit or
    coupling giving its tuning or control again."""

    def __hash__(self) -> int:
        return hash(self[:2])

    def reduced(self, calibrations: _Calibrations) -> tuple[Any, ...]:
        return (_Calibrations, (dict(calibrations),))


# The classes made for qudits and couplings given a value, by the class
# they are made from and the value (by value for a hashable one, else by
# identity); each lives as long as something of it does.
_CLASSES: weakref.WeakValueDictionary[Any, type] = weakref.WeakValueDictionary()


def _key(given: Any) -> Any:
    try:
        hash(given)
    except TypeError:
        return ("id", id(given))
    return ("value", given)


# ── A qudit with a tuning ───────────────────────────────────────────────────


class _Tuned:
    """What a qudit given a tuning adds to the class it is made from: its
    tuning, a class attribute of the class made for it (``_tuned_class``)."""

    __slots__ = ()
    if TYPE_CHECKING:
        tuning: Any
        _untuned: type[PhysicalQudit]

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, PhysicalQudit):
            return NotImplemented
        return _same(self.tuning, other.tuning) and all(
            getattr(self, n) == getattr(other, n) for n in _QuditFields.__slots__
        )

    def _values(self) -> dict[str, Any]:
        values = {n: getattr(self, n) for n in _QuditFields.__slots__}
        values["calibrations"] = dict(values.pop("_calibrations"))
        values["tuning"] = self.tuning
        return values

    def __repr__(self) -> str:
        shown = ", ".join(
            f"{n.lstrip('_')}={_plain_value(getattr(self, n))!r}" for n in _QuditFields.__slots__
        )
        return f"PhysicalQudit({shown}, tuning={self.tuning!r})"

    def __reduce__(self) -> tuple[Any, ...]:
        _picklable(self.tuning, f"the tuning of qudit {self.index}")  # type: ignore[attr-defined]
        values = self._values()
        values["metadata"] = dict(values["metadata"])
        return (_rebuilt_qudit, (values,))

    def replace(self, **changes: Any) -> PhysicalQudit:
        """A copy with the fields *changes* names set to their values;
        ``tuning=None`` gives one without a tuning."""
        from .base import _replaced_calibrations

        values = self._values()
        values.update(changes)
        _replaced_calibrations(self, values, changes)
        made: type[PhysicalQudit] = self._untuned
        if issubclass(made, _HeldQudit):
            made = PhysicalQudit
        return made(**values)

    __replace__ = replace


def _rebuilt_qudit(values: dict[str, Any]) -> PhysicalQudit:
    return PhysicalQudit(**values)


class _Carried:
    """A qudit with the calibrated tuning replace() carried over to it: a
    qudit given that tuning, except that replace() resets it as it resets a
    calibrated one (``_keeping_tuning``)."""

    __slots__ = ()

    def replace(self, **changes: Any) -> PhysicalQudit:
        """``PhysicalQudit.replace``; ``tuning=`` gives the one it names."""
        if "tuning" in changes:
            return _Tuned.replace(self, **changes)  # type: ignore[arg-type]
        return _keeping_tuning(self, _Tuned.replace(self, tuning=None, **changes))  # type: ignore[arg-type]

    __replace__ = replace

    def __reduce__(self) -> tuple[Any, ...]:
        return (_rebuilt_carried, _Tuned.__reduce__(self)[1])  # type: ignore[arg-type]


def _keeping_tuning(qudit: PhysicalQudit, made: PhysicalQudit) -> PhysicalQudit:
    """*made*, the copy replace() makes of *qudit* without a tuning, with the
    tuning of *qudit* if its index and neither field of the tuning changed and
    *made* has none of its own: the tuning is the qudit's at its index."""
    if (
        made.index != qudit.index
        or made.frequency_hz != qudit.frequency_hz
        or made.anharmonicity_hz != qudit.anharmonicity_hz
        or (tuning := qudit.tuning) is None
        or made.tuning is not None
    ):
        return made
    values = {n: getattr(made, n) for n in _QuditFields.__slots__}
    values["calibrations"] = dict(values.pop("_calibrations"))
    return _carried(PhysicalQudit(**values, tuning=tuning))


def _rebuilt_carried(values: dict[str, Any]) -> PhysicalQudit:
    return _carried(PhysicalQudit(**values))


def _carried(qudit: PhysicalQudit) -> PhysicalQudit:
    """*qudit*, given a tuning, as one whose tuning replace() carried over."""
    base = qudit.__class__
    key = (base, "carried")
    made = _CLASSES.get(key)
    if made is None:
        made = type(
            base.__name__,
            (_Carried, base),
            {
                "__slots__": (),
                "__module__": base.__module__,
                "__qualname__": base.__qualname__,
                "__hash__": PhysicalQudit.__hash__,
            },
        )
        made = _CLASSES.setdefault(key, made)
    object.__setattr__(qudit, "__class__", made)
    return qudit


def _tuned_class(base: type, tuning: Any) -> type:
    """The class of a qudit of class *base* given *tuning*."""
    key = (base, "tuning", _key(tuning))
    made = _CLASSES.get(key)
    if made is None:
        made = type(
            base.__name__,
            (_Tuned, base),
            {
                "__slots__": (),
                "__module__": base.__module__,
                "__qualname__": base.__qualname__,
                "__hash__": PhysicalQudit.__hash__,
                "tuning": staticmethod(tuning),
                "_untuned": base,
            },
        )
        made = _CLASSES.setdefault(key, made)
    return made


def _tuned_qudit(
    cls: type,
    tuning: Any,
    index: Any,
    frequency_hz: Any,
    readout: Any,
    calibrations: Any,
    metadata: Any,
) -> tuple[type, Any, Any, _Calibrations, Any]:
    """What ``PhysicalQudit(..., tuning=tuning, metadata=metadata)`` builds,
    for a qudit of class *cls*: the class made for its tuning, and its
    frequency, readout, calibrations and metadata as such a qudit holds
    them; with *tuning* None, *cls* and the values as given. A qudit whose
    frequency is an ``Offset`` (or as a system file holds one) or ``None``
    is held as a system holds one (``_HeldQudit.of``) from the start."""
    from .base import _EMPTY, _metadata

    if metadata is not _EMPTY:
        metadata = _metadata(metadata, index)
    if tuning is None:
        return cls, frequency_hz, readout, calibrations, metadata
    _checked(tuning, "tuning", f"qudit {index}")
    base = getattr(cls, "_untuned", cls)
    if base is PhysicalQudit or issubclass(base, _HeldQudit):
        offset = _offset_hz(frequency_hz)
        if frequency_hz is None:
            base = _OwnCarrierQudit
        elif offset is not None:
            base = _HeldQudit
            frequency_hz = Offset(offset)
            given = getattr(readout, "frequency_hz", None)
            if given is not None and given.__class__ is not Offset:
                readout = readout.replace(frequency_hz=Offset(_offset_hz(given)))  # type: ignore[arg-type]
        else:
            base = PhysicalQudit
    return (
        _tuned_class(base, tuning),
        frequency_hz,
        readout,
        _calibrations_with(calibrations, ("tuning", fingerprint_of(tuning))),
        metadata,
    )


# ── A coupling with a control or a charge coupling ─────────────────────────


class _Both:
    """``control=`` and ``charge_coupling_hz=`` as ``Coupling.__init__``
    hands on both, when the second is given."""

    __slots__ = ("control", "charge")

    def __init__(self, control: Any, charge: Any) -> None:
        self.control = control
        self.charge = charge


class _Controlled:
    """What a coupling given a control or a charge coupling adds to
    ``Coupling``: the two, class attributes of the class made for them
    (``_controlled_class``)."""

    __slots__ = ()
    if TYPE_CHECKING:
        control: Any
        operator: Any
        charge_coupling_hz: Any
        qudits: tuple[int, ...]
        strength_hz: Any
        _calibrations: Any

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Coupling):
            return NotImplemented
        return (
            _same(self.control, other.control)
            and self.charge_coupling_hz == other.charge_coupling_hz
            and (self.qudits, self.strength_hz, self._calibrations)
            == (other.qudits, other.strength_hz, other._calibrations)
        )

    def __repr__(self) -> str:
        shown = (
            f"Coupling(qudits={self.qudits!r}, strength_hz={self.strength_hz!r}, "
            f"calibrations={dict(self._calibrations)!r}"
        )
        if self.control is not None:
            shown += f", control={self.control!r}"
        if self.charge_coupling_hz is not None:
            shown += f", charge_coupling_hz={self.charge_coupling_hz!r}"
        return shown + ")"

    def _values(self) -> dict[str, Any]:
        return {
            "qudits": self.qudits,
            "strength_hz": self.strength_hz,
            "calibrations": dict(self._calibrations),
            "control": self.control,
            "charge_coupling_hz": self.charge_coupling_hz,
        }

    def __reduce__(self) -> tuple[Any, ...]:
        a, b = self.qudits
        _picklable(self.control, f"the control of the coupling of qudits {a} and {b}")
        return (_rebuilt_coupling, (self._values(),))

    def replace(self, **changes: Any) -> Coupling:
        """A copy with the fields *changes* names set to their values."""
        from .base import _replaced_calibrations

        values = self._values()
        values.update(changes)
        _replaced_calibrations(self, values, changes)
        return Coupling(**values)

    __replace__ = replace

    def _turned_on(self, where: str, known: Mapping[int, Any]) -> list[Problem]:
        """The problems of the coupling's control or charge coupling, entry
        *where* of a system of the qudits *known*: a control that does not
        give the coupling's strength at amplitude 0; a charge coupling of
        qudits that have no tuning or give no frequency in Hz."""
        problems = []
        control, strength = self.control, self.strength_hz
        if control is not None and strength is not None and _finite(strength):
            try:
                # A control may give complex Hz (a pump's rate has a phase):
                # a float where the imaginary part is 0.
                idle = complex(control(0.0))
                if idle.imag == 0.0:
                    idle = idle.real
            except Exception as error:  # noqa: BLE001 - anyone's callable
                problems.append(
                    Problem(
                        f"control(0.0) raised {type(error).__name__}: {error}",
                        path=f"{where}.control",
                        value=control,
                    )
                )
            else:
                if not abs(idle - strength) <= _IDLE_TOLERANCE_HZ:
                    problems.append(
                        Problem(
                            f"gives {idle!r} Hz at amplitude 0, and the coupling's "
                            f"strength_hz is {strength!r}: both are its idle "
                            f"{'exchange' if self.operator is None else 'rate'}",
                            path=f"{where}.control",
                            value=control,
                            fix=f"make them agree within {_IDLE_TOLERANCE_HZ:g} Hz",
                        )
                    )
        if self.charge_coupling_hz is not None:
            for qudit in self.qudits:
                found = known.get(qudit)
                if found is None:
                    continue
                if found.frequency_hz is None or found.frequency_hz.__class__ is Offset:
                    problems.append(
                        Problem(
                            f"is made through its qudits' frequencies in Hz, and qudit {qudit} "
                            "gives none (a system whose qudits give offsets or no frequency "
                            "does not state them)",
                            path=f"{where}.charge_coupling_hz",
                            value=self.charge_coupling_hz,
                            fix="give each qudit its 0-1 frequency in Hz, or the pair a "
                            "control of its own with control=",
                        )
                    )
                    break
                if found.tuning is None:
                    problems.append(
                        Problem(
                            f"is made through its qudits' tunings, and qudit {qudit} has none",
                            path=f"{where}.charge_coupling_hz",
                            value=self.charge_coupling_hz,
                            fix=f"give qudit {qudit} a tuning: PhysicalQudit(..., tuning=...)",
                        )
                    )
        return problems


def _rebuilt_coupling(values: dict[str, Any]) -> Coupling:
    return Coupling(**values)


def _controlled_class(control: Any, charge: Any) -> type:
    """The class of a coupling given *control* and *charge* (either None)."""
    key = ("coupling", _key(control), charge)
    made = _CLASSES.get(key)
    if made is None:
        made = type(
            "Coupling",
            (_Controlled, Coupling),
            {
                "__slots__": (),
                "__module__": Coupling.__module__,
                "__qualname__": Coupling.__qualname__,
                "__hash__": Coupling.__hash__,
                "control": staticmethod(control) if control is not None else None,
                "charge_coupling_hz": charge,
            },
        )
        made = _CLASSES.setdefault(key, made)
    return made


def _controlled_coupling(
    coupling: Coupling, qudits: Any, strength_hz: Any, calibrations: Any, given: Any
) -> None:
    """What ``Coupling(..., control=, charge_coupling_hz=)`` builds into
    *coupling*: its fields, and the class made for what it is given (*given*:
    the control, or both as a ``_Both``). ``None`` for both is a plain
    coupling."""
    control: Any = given.control if given.__class__ is _Both else given
    charge: Any = given.charge if given.__class__ is _Both else None
    if control is _Calibrations:
        control = None
    if calibrations.__class__ is not _Calibrations:
        calibrations = _calibrations(
            calibrations, f"the coupling of qudits {qudits}", _COUPLING_GATES
        )
    if qudits.__class__ is not tuple and isinstance(qudits, Sequence):
        qudits = tuple(qudits)
    set_ = object.__setattr__
    set_(coupling, "qudits", qudits)
    set_(coupling, "strength_hz", strength_hz)
    if control is None and charge is None:
        set_(coupling, "_calibrations", calibrations)
        return
    where = f"the coupling of qudits {qudits}"
    if control is not None and charge is not None:
        raise InvalidValueError(
            f"{where} is given a control and a charge coupling; a coupling is turned on by its "
            "own control or through its qudits' tunings, not both"
        )
    if control is not None:
        _checked(control, "control", where)
        extra: tuple[Any, ...] = ("control", fingerprint_of(control))
    else:
        if not (_finite(charge) and charge > 0):
            raise InvalidValueError(
                f"the charge_coupling_hz of {where}, {charge!r}, is not a finite coupling above "
                "0 Hz"
            )
        charge = float(charge)
        extra = ("charge_coupling_hz", charge)
    set_(coupling, "_calibrations", _calibrations_with(calibrations, extra))
    set_(coupling, "__class__", _controlled_class(control, charge))


# ── What a calibration gives ───────────────────────────────────────────────


def calibrated_tuning(
    name: str | None,
    label: str,
    ec_hz: float,
    ej_max_hz: float,
    asymmetry: float,
    idle_flux: float,
) -> FluxTuning:
    """The tuning a calibration gives its qudit *label*: the ``FluxTuning``
    of its calibrated circuit, whose ``source`` names the calibration if it
    is the shipped one *name* (a calibration of other values is known by its
    values, as a quantum system knows it)."""
    # As _from_calibration writes it for a calibration's qudit.
    named = f"{name} calibration" if name is not None else "calibration"
    return FluxTuning(
        ec_hz=ec_hz,
        ej_max_hz=ej_max_hz,
        asymmetry=asymmetry,
        idle_flux=idle_flux,
        source=f"{named}, qudits.{label}: ec, ej_max, asymmetry_d, sweet_spot_idle",
    )


# A calibration applied to a quantum system (``Calibration._apply``) marks
# the calibrations of the qudits and couplings it changes
# (``_from_calibration``); the system a shipped calibration builds
# (``transmon._calibrated_surface17``) is built without them, as it was
# before qudits had tunings. A qudit (coupling) reads its tuning (g_c) when
# first asked: from the calibration that made it, else, for a plain qudit
# (coupling) of the values of a shipped system's, from that system's
# calibration. The FluxTuning of each, made when first read: by its fields
# (_MADE), by the shipped calibration's name and the label (_SHIPPED).
_MADE: dict[tuple[Any, ...], FluxTuning] = {}
_SHIPPED: dict[tuple[str, str], FluxTuning] = {}


def _calibrated_tuning(qudit: PhysicalQudit) -> FluxTuning | None:
    """``PhysicalQudit.tuning`` of a qudit given none: the ``FluxTuning``
    of its calibrated circuit, for a qudit a calibration made (if it holds
    the circuit), a qudit of the system a shipped calibration builds
    (``transmon_surface17``) or one of its values at its index, whatever
    its label (a label is a name, as for a qudit a calibration made); else
    None."""
    held = getattr(qudit._calibrations._content, "held", None)  # type: ignore[attr-defined]
    if held is not None:
        # The tuning of the circuit the calibration holds for the label the
        # qudit had when it made it.
        found: FluxTuning | None = held()
        return found
    # A shipped qudit has calibrated gates: a qudit without any is none.
    if qudit.__class__ is not PhysicalQudit or not qudit._calibrations:
        return None
    from ._shipped_tunings import SHIPPED_TUNINGS
    from .transmon import _calibrated_surface17

    for name, (_, _, circuits) in SHIPPED_TUNINGS.items():
        built = _calibrated_surface17(name).qudits.get(qudit.index)
        if built is None:
            continue
        label = built.label
        # Neither the label nor the metadata makes a qudit another one (the
        # metadata is the user's: it does not make a quantum system differ).
        if not (
            built is qudit
            or built
            == (
                qudit
                if qudit.label == label and qudit.metadata == built.metadata
                else qudit._copy({"label": label, "metadata": built.metadata})
            )
        ):
            continue
        given = dict(circuits).get(label)
        if given is None:
            return None
        found = _SHIPPED.get((name, label))
        if found is None:
            found = _SHIPPED.setdefault((name, label), calibrated_tuning(name, label, *given))
        return found
    return None


def _circuit_tuning(fields: tuple[Any, ...]) -> FluxTuning:
    """The FluxTuning of the circuit whose fields (``ec_hz``, ``ej_max_hz``,
    ``asymmetry``, ``idle_flux``, ``source``) a calibration gave a qudit;
    one object for equal fields (calibrations of equal values under other
    names give one)."""
    found = _MADE.get(fields)
    if found is None:
        ec_hz, ej_max_hz, asymmetry, idle_flux, source = fields
        found = _MADE.setdefault(
            fields,
            FluxTuning(
                ec_hz=ec_hz,
                ej_max_hz=ej_max_hz,
                asymmetry=asymmetry,
                idle_flux=idle_flux,
                source=source,
            ),
        )
    return found


def _calibrated_charge_coupling(coupling: Coupling) -> float | None:
    """``Coupling.charge_coupling_hz`` of a coupling given none: the g_c of
    the calibration that made it (a calibrated pair of qudits whose circuits
    it holds), or of the shipped calibration that built it (or one of its
    values); else None."""
    held = getattr(coupling._calibrations._content, "held", None)  # type: ignore[attr-defined]
    if held is not None:
        found: float = held()
        return found
    if coupling.__class__ is not Coupling:
        return None
    from ._shipped_tunings import SHIPPED_TUNINGS
    from .transmon import _calibrated_surface17

    for name, (_, g_c, _) in SHIPPED_TUNINGS.items():
        if any(c is coupling or c == coupling for c in _calibrated_surface17(name).couplings):
            return float(g_c)
    return None


# ── Calling a tuning or a control ──────────────────────────────────────────


def evaluated(given: Any, amplitudes: Any) -> Any:
    """*given* (a tuning or a control) at *amplitudes*, an array: called
    with the array, or, for a callable that fails on one or does not give
    one value per amplitude, at each amplitude (numpy.vectorize). A tuning
    that gives a pair gives a pair of arrays."""
    import numpy as np

    at = np.asarray(amplitudes)
    # Complex amplitudes (a drive at a coupling line's tone) are given as
    # they are; a control may give complex Hz (the rate's phase): kept
    # complex where an imaginary part is not zero.
    kind: Any = complex if at.dtype.kind == "c" else float
    at = np.asarray(at, dtype=kind)
    try:
        found = given(at)
        if isinstance(found, tuple):
            pair = tuple(np.broadcast_to(np.asarray(v, dtype=float), at.shape) for v in found)
            if len(pair) == 2 and all(np.shape(v) == at.shape for v in found):
                return pair
        elif np.shape(found) == at.shape:
            found = np.asarray(found)
            if found.dtype.kind != "c":
                return np.asarray(found, dtype=float)
            return found if np.any(found.imag) else np.ascontiguousarray(found.real)
    except (TypeError, ValueError):
        pass
    if at.size and isinstance(given(kind(at.reshape(-1)[0])), tuple):
        first, second = np.vectorize(given, otypes=[float, float])(at)
        return (first, second)
    found = np.vectorize(given, otypes=[complex])(at)
    return found if np.any(found.imag) else np.ascontiguousarray(found.real)


# ── What a system file holds of them ───────────────────────────────────────


def _components_step(quantum_system: Any) -> dict[str, Any]:
    """What a system file holds of the tunings, controls and charge
    couplings of *quantum_system* (``components.components_data``): those of
    a system written with every value inline, not by a registered name."""
    if quantum_system._spec is not None:
        return {}
    from .components import components_data

    found: dict[str, Any] = components_data(quantum_system._base_target)
    return found


# A qudit with a tuning and a coupling with a control or a charge coupling
# are of classes this module makes, so none exists before it is loaded:
# loading it gives the writer of system files the step that writes them,
# and a process that has none writes a system as it did before they existed.
_file_steps.add_step(_components_step)
