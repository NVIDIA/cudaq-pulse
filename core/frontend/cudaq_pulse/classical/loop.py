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
        wait(d, read_wait.submit().result(), bounds=(0, 80000))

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
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Any

from .._errors import InvalidTypeError, InvalidValueError, NotFoundError
from . import ClassicalFunction

if TYPE_CHECKING:
    from .._units import Time

__all__ = ["Estimate", "EstimateLog", "ParameterStore", "Update"]


@dataclass(frozen=True)
class Update:
    """One change of a parameter: its new value, the store's version after
    it, and the loop iteration that made it."""

    name: str
    value: float
    version: int
    iteration: int | None


class ParameterStore:
    """Named calibration parameters, versioned on every change.

    ``store[name]`` reads one; ``values(*names)`` reads several in order, for
    a kernel's float arguments; ``set`` and ``update`` change them and bump
    ``version``; ``history`` lists every change.
    """

    def __init__(self, values: Mapping[str, float] | None = None, /, **named: float) -> None:
        self._values: dict[str, float] = {}
        self.version = 0
        self.history: list[Update] = []
        for name, value in {**(values or {}), **named}.items():
            self.set(name, value)

    def __getitem__(self, name: str) -> float:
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
        loop *iteration* that made it, to ``history``. A non-finite value
        raises ``InvalidValueError`` and changes nothing."""
        value = float(value)
        if not math.isfinite(value):
            raise InvalidValueError(f"{name} must be finite, got {value}")
        self._values[name] = value
        self.version += 1
        self.history.append(Update(name, value, self.version, iteration))

    def update(self, values: Mapping[str, float], *, iteration: int | None = None) -> None:
        """``set`` each of *values* in turn, all with the same *iteration*; each
        bumps ``version``. A non-finite value raises ``InvalidValueError``,
        and the values before it stay set."""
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
                or any(isinstance(b, bool) or not isinstance(b, numbers.Real) for b in bounds)
            ):
                raise InvalidTypeError(
                    f"read_{name}: bounds is a pair (low, high) of numbers, got {bounds!r}"
                )
            low, high = float(bounds[0]), float(bounds[1])
            if math.isnan(low) or math.isnan(high) or low > high:
                raise InvalidValueError(
                    f"read_{name}: bounds must be (low, high) with low <= high, got {bounds!r}"
                )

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
    """One estimate of a quantity, with what was true if known."""

    iteration: int
    name: str
    value: float
    uncertainty: float | None = None
    truth: float | None = None
    time_s: float | None = None


class EstimateLog:
    """Every estimate a loop made, by quantity."""

    def __init__(self) -> None:
        self.entries: list[Estimate] = []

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
        *uncertainty*, *truth* and *time_s* if given."""
        self.entries.append(Estimate(iteration, name, float(value), uncertainty, truth, time_s))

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
        """A log of the estimates in *text*, a JSON array as ``to_json`` writes."""
        log = cls()
        log.entries = [Estimate(**e) for e in json.loads(text)]
        return log

    def extend(self, entries: Iterable[Estimate]) -> None:
        """Add *entries*, such as another log's, after the estimates already here."""
        self.entries.extend(entries)

    def __repr__(self) -> str:
        names = sorted({e.name for e in self.entries})
        return f"<EstimateLog of {len(self.entries)} estimates of {', '.join(names) or 'nothing'}>"
