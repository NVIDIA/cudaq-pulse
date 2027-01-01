# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Closed loops between shots: the parameters a program runs with, and the
log of what was estimated.

A loop compiles its kernel once and runs it with the store's current
values each iteration, without compiling again. Amplitudes, phases and
frequencies can be float parameters of the kernel, passed each iteration. A
quantity that shapes the timeline, such as a wait, is read at run time
instead: ``store.reader("wait_ns")`` is a classical function that answers
with the store's current value (on hardware, a read of a controller
register), and a variable wait takes its length from the answer::

    store = ParameterStore(amplitude=0.157, wait_ns=2000.0)
    read_wait = store.reader("wait_ns", bounds=(0.0, 40000.0))

    @pulse.kernel
    def probe(q, amplitude: float):
        ...
        wait(d, read_wait.submit().result() * pulse.ns, bounds=(0, 40 * pulse.us))

    log = EstimateLog()
    compiled = pulse.compile(probe, quantum_system=qs)
    for i in range(10_000):
        scheduled = compiled.lower(q, store["amplitude"])
        outcome = ...  # run or simulate it
        estimate = update(...)  # the estimator, outside the kernel
        store.set("amplitude", estimate, iteration=i)
        log.record(i, "amplitude", estimate, uncertainty=..., truth=...)

The estimators of ``cudaq_pulse.classical.calibration`` serve both inside
kernels (as the bodies of classical functions) and in such loops.
"""

from __future__ import annotations

import json
import math
import numbers
from collections.abc import Iterable, Mapping
from dataclasses import MISSING, asdict, dataclass, fields
from typing import TYPE_CHECKING, Any

from .._errors import InvalidTypeError, InvalidValueError, NotFoundError, _hide
from . import ClassicalFunction

# pytest leaves this module's lines out of a PulseError's traceback.
__tracebackhide__ = _hide

if TYPE_CHECKING:
    from .._units import Time

__all__ = ["Estimate", "EstimateLog", "ParameterStore", "Update"]


@dataclass(frozen=True)
class Update:
    """One change of a parameter: its new value, the store's version after
    it, and the loop iteration that made it.

    Example::

        from cudaq_pulse.classical.loop import ParameterStore

        store = ParameterStore(amplitude=0.157)
        store.set("amplitude", 0.161, iteration=3)
        print(store.history[-1])  # Update(name='amplitude', value=0.161, version=2, iteration=3)
    """

    name: str
    value: float
    version: int
    iteration: int | None


def _check_parameter_name(name: object) -> None:
    if not isinstance(name, str):
        raise InvalidTypeError(f"a parameter name is a str, got {name!r}")


def _check_parameter_mapping(values: object) -> None:
    if not isinstance(values, Mapping):
        raise InvalidTypeError(
            f'expected a mapping of parameter names to numbers, like {{"amp": 0.5}}, got {values!r}'
        )


class ParameterStore:
    """Named calibration parameters, versioned on every change.

    ``store[name]`` reads one; ``values(*names)`` reads several in order, for
    a kernel's float arguments; ``set`` and ``update`` change them and bump
    ``version``; ``history`` lists every change.

    Example::

        from cudaq_pulse.classical.loop import ParameterStore

        store = ParameterStore(amplitude=0.157, wait_ns=2000.0)
        print(store["amplitude"], store.values("wait_ns", "amplitude"))  # 0.157 (2000.0, 0.157)
        store.update({"amplitude": 0.161, "wait_ns": 2500}, iteration=1)
        print(store)  # ParameterStore({'amplitude': 0.161, 'wait_ns': 2500.0}, version=4)
        print(len(store.history))  # 4
    """

    #: The number of parameter changes committed so far.
    version: int
    #: Every committed change in order.
    history: list[Update]

    def __init__(self, values: Mapping[str, float] | None = None, /, **named: float) -> None:
        self._values: dict[str, float] = {}
        self.version = 0
        self.history = []
        if values is None:
            values = {}
        _check_parameter_mapping(values)
        for name, value in {**values, **named}.items():
            self.set(name, value)

    def __getitem__(self, name: str) -> float:
        _check_parameter_name(name)
        try:
            return self._values[name]
        except KeyError:
            known = ", ".join(sorted(self._values)) or "none"
            raise NotFoundError(f"no parameter {name!r} (the store has {known})") from None

    def __contains__(self, name: object) -> bool:
        return name in self._values

    def __len__(self) -> int:
        return len(self._values)

    def values(self, *names: str) -> tuple[float, ...]:
        """The current values of *names*, in that order, as a kernel's float
        arguments take them. A name the store does not have raises
        ``NotFoundError``."""
        return tuple(self[name] for name in names)

    def set(self, name: str, value: float, *, iteration: int | None = None) -> None:
        """Set *name* to *value*, bump ``version`` and add the change, with the
        loop *iteration* that made it, to ``history``. *value* is anything
        ``float()`` converts (a number, a bool, or a string or bytes of a
        number, such as ``"0.5"``), stored as a float. A name that is not a
        str, or a value ``float()`` cannot convert, raises
        ``InvalidTypeError``; a NaN or infinity raises ``InvalidValueError``.
        Either changes nothing."""
        _check_parameter_name(name)
        try:
            value = float(value)
        except (TypeError, ValueError):
            raise InvalidTypeError(f"{name} must be a number, got {value!r}") from None
        if not math.isfinite(value):
            raise InvalidValueError(f"{name} must be finite, got {value}")
        self._values[name] = value
        self.version += 1
        self.history.append(Update(name, value, self.version, iteration))

    def update(self, values: Mapping[str, float], *, iteration: int | None = None) -> None:
        """``set`` each of *values* in turn, all with the same *iteration*; each
        bumps ``version``. Each name and value is checked as ``set`` checks
        it: an error raised for one leaves the values before it set."""
        _check_parameter_mapping(values)
        for name, value in values.items():
            self.set(name, value, iteration=iteration)

    def reader(
        self,
        name: str,
        *,
        link: int | str = 0,
        max_latency_ns: float | Time = 0.0,
        bounds: tuple[float, float] | None = None,
    ) -> ClassicalFunction[..., Any]:
        """A classical function of no arguments that answers with the current
        value of *name* (in clock cycles if it is a wait's length), so a
        program compiled once reads each iteration's value at run time. With
        *bounds* the value is clamped to them. On hardware it is a read of a
        controller register named like the function, ``read_<name>``."""
        self[name]  # it must exist
        if bounds is not None:
            if (
                not isinstance(bounds, (tuple, list))
                or len(bounds) != 2
                or not all(isinstance(bound, numbers.Real) for bound in bounds)
            ):
                raise InvalidTypeError(
                    f"read_{name}: bounds is a pair (low, high) of numbers, got {bounds!r}"
                )
            if not bounds[0] <= bounds[1]:  # also refuses a NaN
                raise InvalidValueError(
                    f"read_{name}: bounds must be (low, high) with low <= high, got {bounds!r}"
                )
            bounds = (bounds[0], bounds[1])

        def read() -> float:
            value = self[name]
            if bounds is not None:
                value = min(max(value, bounds[0]), bounds[1])
            return value

        return ClassicalFunction(
            read,
            name=f"read_{name}",
            max_latency_ns=max_latency_ns,
            link=link,
        )

    def snapshot(self) -> dict[str, float]:
        """The current values (a copy)."""
        return dict(self._values)

    def __repr__(self) -> str:
        return f"ParameterStore({self._values!r}, version={self.version})"


@dataclass(frozen=True)
class Estimate:
    """One estimate of a quantity, with what was true if known.

    Example::

        from cudaq_pulse.classical.loop import Estimate

        estimate = Estimate(0, "t1_us", 21.3, uncertainty=1.2, truth=20.0)
        print(estimate.name, estimate.value, estimate.uncertainty)  # t1_us 21.3 1.2
        print(round(estimate.value - estimate.truth, 3))  # 1.3
    """

    iteration: int
    name: str
    value: float
    uncertainty: float | None = None
    truth: float | None = None
    time_s: float | None = None


_FIELDS = frozenset(field.name for field in fields(Estimate))
_REQUIRED = tuple(field.name for field in fields(Estimate) if field.default is MISSING)


def _number(value: Any, what: str) -> float:
    """*value* as a float, or ``InvalidTypeError`` naming *what* for a value
    ``float()`` does not take, worded as ``ParameterStore.set`` words it."""
    try:
        return float(value)
    except (TypeError, ValueError):
        raise InvalidTypeError(f"{what} must be a number, got {value!r}") from None


class EstimateLog:
    """Every estimate a loop made, by quantity.

    Example::

        from cudaq_pulse.classical.loop import EstimateLog

        log = EstimateLog()
        for i, value in enumerate([21.3, 19.4, 20.2]):
            log.record(i, "t1_us", value, truth=20.0)
        print(log)  # <EstimateLog of 3 estimates of t1_us>
        print(round(log.tracking_error("t1_us"), 3))  # 0.835
        print(len(EstimateLog.from_json(log.to_json())))  # 3
    """

    #: All estimates in recording order.
    entries: list[Estimate]

    def __init__(self) -> None:
        self.entries = []

    def record(
        self,
        iteration: int,
        name: str,
        value: float,
        *,
        uncertainty: float | None = None,
        truth: float | None = None,
        time_s: float | None = None,
    ) -> None:
        """Add an ``Estimate`` of *name* made at *iteration*, with its
        *uncertainty*, *truth* and *time_s* if given. A name that is not a
        str, an iteration that is not an int, or a value, uncertainty, truth
        or time_s that is not a number raises ``InvalidTypeError`` and adds
        nothing."""
        if not isinstance(name, str):
            raise InvalidTypeError(f"an estimate name is a str, got {name!r}")
        if not isinstance(iteration, numbers.Integral) or isinstance(iteration, bool):
            raise InvalidTypeError(f"{name}: iteration must be an int, got {iteration!r}")
        iteration = int(iteration)
        value = _number(value, name)
        optional = {"uncertainty": uncertainty, "truth": truth, "time_s": time_s}
        for field, given in optional.items():
            if given is not None:
                optional[field] = _number(given, f"{name}: {field}")
        self.entries.append(Estimate(iteration, name, value, **optional))

    def __len__(self) -> int:
        return len(self.entries)

    def series(self, name: str) -> list[Estimate]:
        """The estimates of *name*, in the order they were recorded."""
        return [e for e in self.entries if e.name == name]

    def tracking_error(self, name: str) -> float:
        """The root-mean-square of estimate minus truth over the estimates of
        *name* that have a truth."""
        errors = [e.value - e.truth for e in self.series(name) if e.truth is not None]
        if not errors:
            raise InvalidValueError(f"no estimates of {name!r} with a truth")
        return math.sqrt(sum(x * x for x in errors) / len(errors))

    def to_json(self) -> str:
        """The log as a JSON array with an object of fields per estimate, which
        ``from_json`` reads back."""
        return json.dumps([asdict(e) for e in self.entries])

    @classmethod
    def from_json(cls, text: str) -> EstimateLog:
        """A log of the estimates in *text*, a JSON array as ``to_json`` writes.
        Text that is not such an array, or an estimate with a field missing or
        one an ``Estimate`` does not have, raises ``InvalidValueError``.
        Each entry goes through the same checks and conversions as ``record``.
        An invalid value raises ``InvalidValueError`` naming the entry."""
        data = json.loads(text)
        if not isinstance(data, list):
            raise InvalidValueError(
                f"an estimate log is a JSON array of estimates, got {type(data).__name__} {data!r}"
            )
        log = cls()
        for index, entry in enumerate(data):
            if not isinstance(entry, dict):
                raise InvalidValueError(
                    f"estimate {index} is a JSON object, got {type(entry).__name__} {entry!r}"
                )
            for field in _REQUIRED:
                if field not in entry:
                    raise InvalidValueError(f'estimate {index} has no "{field}"')
            extra = sorted(set(entry) - _FIELDS)
            if extra:
                raise InvalidValueError(
                    f"estimate {index} has fields an Estimate does not have: "
                    + ", ".join(f'"{field}"' for field in extra)
                )
            try:
                log.record(**entry)
            except InvalidTypeError as error:
                raise InvalidValueError(f"estimate {index}: {error}") from None
        return log

    def extend(self, entries: Iterable[Estimate]) -> None:
        """Add *entries* after the estimates already here. Check each estimate
        as in ``record`` and add nothing if any entry is invalid."""
        pending = EstimateLog()
        for index, entry in enumerate(entries):
            if not isinstance(entry, Estimate):
                raise InvalidTypeError(
                    f"estimate {index} must be an Estimate, got {type(entry).__name__}"
                )
            pending.record(
                entry.iteration,
                entry.name,
                entry.value,
                uncertainty=entry.uncertainty,
                truth=entry.truth,
                time_s=entry.time_s,
            )
        self.entries.extend(pending.entries)

    def __repr__(self) -> str:
        names = sorted({e.name for e in self.entries})
        return f"<EstimateLog of {len(self.entries)} estimates of {', '.join(names) or 'nothing'}>"
