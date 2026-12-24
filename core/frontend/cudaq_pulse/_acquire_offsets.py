# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``ReadoutLine(..., return_delay_ns=...)``: where an acquisition of a
readout line's probe opens.

A line's ``delay_ns`` is what its controller adds: every operation on it
leaves that much later than scheduled, the whole timesteps of it in the
operation's start and the rest as the line's fine delay. The return delay
is the time from the probe leaving its output to what the qudit sends back
reaching the input that acquires it, the probe line's own delay and the
return's (the round trip), each qudit its own on a feedline shared by
several: ``return_delay_ns=30.0`` for every qudit of the line, or ``{0:
30.0, 1: 50.0}`` by qudit (a qudit left out returns at once).
``pulse.acquire(probe, offset_cycles, ...)`` opens its window
*offset_cycles* after the probe starts, and so the line's fine delay and
that qudit's return delay later at the input, rounded up to whole cycles:
``ScheduledKernel.detail()`` gives each ``Acquisition`` its
``window_start_cycles`` so, a shot lasts until the last window so placed
ends (``shot_duration``), and the window holds its qudit's detector from
there (``lease_cycles``, which the native check and the walks are given).

The controller's feedback latency (``Controller.feedback_latency_cycles``)
is from the end of a readout to the first operation that may depend on it:
it counts the round trip and what follows it at the input (an ADC's
pipeline, a discriminator), which do not move the window. The export, which
is frozen, does not carry the return delays; a backend reads them from
``detail()`` or from the line. A system file holds them.

A line that states one is of a class of its own, made here; only a process
that states one loads this module, and only a program compiled for a
control system that states one looks them up (``return_cycles``).
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

from ._errors import InvalidTypeError, InvalidValueError, _hide

# pytest leaves this module's lines out of a PulseError's traceback.
__tracebackhide__ = _hide

if TYPE_CHECKING:
    from .compiler import ScheduledKernel

# By line class, the class of its lines that state return delays.
_CLASSES: dict[type, type] = {}


class _ReturnDelays(tuple[Any, ...]):
    """What a readout line that states ``return_delay_ns`` adds to its
    class: the delay of each qudit it reaches, in order, kept beside its
    items (``_returns``), and in its equality, hash, repr, pickle and system
    file data; not in its export. ``_inner`` is the class of the same line
    without them."""

    __slots__ = ()
    _inner: type

    @property
    def return_delay_ns(self) -> Mapping[int, float]:
        return MappingProxyType(dict(self.__dict__["_returns"]))

    def _without(self) -> Any:
        """The line without them (made once, then kept)."""
        held = self.__dict__
        inner = held.get("_bare")
        if inner is None:
            inner = tuple.__new__(self._inner, tuple(self))
            kept = {k: v for k, v in held.items() if k not in ("_returns", "_bare")}
            if kept:
                inner.__dict__.update(kept)
            held["_bare"] = inner
        return inner

    def __eq__(self, other: object) -> bool:
        if other.__class__ is not self.__class__:
            return NotImplemented
        assert isinstance(other, _ReturnDelays)
        return bool(
            self.__dict__["_returns"] == other.__dict__["_returns"]
            and self._without() == other._without()
        )

    def __ne__(self, other: object) -> bool:
        equal = self.__eq__(other)
        return equal if equal is NotImplemented else not equal

    def __hash__(self) -> int:
        return hash((hash(self._without()), self.__dict__["_returns"]))

    def _given(self) -> Any:
        """The delays as written: one number where every qudit has it,
        else ``{qudit: ns}``."""
        returns = self.__dict__["_returns"]
        values = {ns for _, ns in returns}
        if len(values) == 1:
            return returns[0][1]
        return dict(returns)

    def __repr__(self) -> str:
        return repr(self._without())[:-1] + f", return_delay_ns={self._given()!r})"

    def __reduce__(self) -> tuple[Any, ...]:
        return (return_line, (self._without(), dict(self.__dict__["_returns"])))

    def _undelayed(self) -> Any:
        inner = self._without()
        if len(inner) > 2:
            under = inner._undelayed()
        else:
            # A line of one qudit: the same line at delay 0.
            under = tuple.__new__(type(inner), (inner[0], 0.0))
            held = getattr(inner, "__dict__", None)
            if held:
                under.__dict__.update(held)
        return return_line(under, dict(self.__dict__["_returns"]))

    def _data(self) -> Any:
        """The line as the controller exports list it: without them."""
        return self._without()._data()

    def _file_data(self) -> dict[str, Any]:
        """The line as a system file holds it, with them: a number, or
        ``{"0": 30.0, "1": 50.0}`` by qudit."""
        inner = self._without()
        written = getattr(inner, "_file_data", None)
        found = inner._data() if written is None else written()
        data: dict[str, Any] = dict(found) if isinstance(found, dict) else {"qudit": found}
        given = self._given()
        data["return_delay_ns"] = (
            {str(q): ns for q, ns in given.items()} if isinstance(given, dict) else given
        )
        return data


def _ns(value: Any, owner: str) -> float:
    from ._units import as_nanoseconds

    ns = as_nanoseconds(value)
    if isinstance(ns, bool) or not isinstance(ns, (int, float)):
        raise InvalidTypeError(f"{owner} is a time or a number of ns, got {value!r}")
    ns = float(ns)
    if not (math.isfinite(ns) and ns >= 0):
        raise InvalidValueError(f"{owner} must be a finite time, 0 or more; got {value!r}")
    return ns


def return_line(line: Any, return_delay_ns: Any) -> Any:
    """*line* (a ``ReadoutLine``, made with every other keyword it was
    given) stating the return delays of its qudits: one time for all, or a
    mapping by qudit; 0 for every qudit is the line as it is."""
    if line._role != "readout":
        raise InvalidValueError(
            "DriveLine states no return_delay_ns: a readout line (ReadoutLine) says how long "
            "what each of its qudits sends back takes to reach the input that acquires it"
        )
    if isinstance(line, _ReturnDelays):
        line = line._without()
    qudits = tuple(line.qudits)
    if isinstance(return_delay_ns, Mapping):
        given = {}
        for qudit, value in return_delay_ns.items():
            if isinstance(qudit, bool) or not isinstance(qudit, int) or qudit not in qudits:
                raise InvalidValueError(
                    f"ReadoutLine.return_delay_ns is keyed by the qudits the line reaches "
                    f"({', '.join(map(str, qudits))}), got {qudit!r}"
                )
            given[qudit] = _ns(value, f"ReadoutLine.return_delay_ns[{qudit}]")
        returns = tuple((q, given.get(q, 0.0)) for q in qudits)
    else:
        ns = _ns(return_delay_ns, "ReadoutLine.return_delay_ns")
        returns = tuple((q, ns) for q in qudits)
    if not any(ns for _, ns in returns):
        return line
    base = type(line)
    cls = _CLASSES.get(base)
    if cls is None:
        cls = type(
            base.__name__,
            (_ReturnDelays, base),
            {"__module__": base.__module__, "__qualname__": base.__qualname__, "_inner": base},
        )
        _CLASSES[base] = cls
        from . import _system

        _system._RETURNING.add(cls)
        for registry in (_system._LIMITED, _system._REACHING, _system._PROGRAMMED):
            if base in registry:
                registry.add(cls)
    made: Any = tuple.__new__(cls, tuple(line))
    held = getattr(line, "__dict__", None)
    if held:
        made.__dict__.update(held)
    made.__dict__["_returns"] = returns
    return made


def file_data(controller: Any, data: dict[str, Any]) -> None:
    """*data*, ``controller.as_dict()``, with the return delays its readout
    lines state, each such line written as a system file holds it."""
    lines = controller.readout_lines
    written = list(data["readout_lines"])
    for index, line in enumerate(lines):
        if isinstance(line, _ReturnDelays):
            entry = written[index]
            entry = dict(entry) if isinstance(entry, dict) else {"qudit": entry}
            entry["return_delay_ns"] = line._file_data()["return_delay_ns"]
            written[index] = entry
    data["readout_lines"] = written


def returns_by_qudit(machine: Any, controllers: Any) -> dict[int, float]:
    """The return delay of each qudit of the control system *machine* stands
    for (*controllers* its controllers), the longest where several readout
    lines reach it: made once per control system, then kept on *machine*."""
    held = getattr(machine, "__dict__", None)
    found: dict[int, float] | None = None if held is None else held.get("_returns")
    if found is not None:
        return found
    found = {}
    for controller in controllers:
        for line in controller.readout_lines:
            if isinstance(line, _ReturnDelays):
                for qudit, ns in line.__dict__["_returns"]:
                    if ns > found.get(qudit, 0.0):
                        found[qudit] = ns
    if held is not None:
        held["_returns"] = found
    return found


def return_cycles(program: ScheduledKernel, clock_ghz: float) -> dict[int, int] | None:
    """By qudit, the cycles of *clock_ghz* after its window's offset that an
    acquisition opens at the input: its readout line's fine delay and its
    return delay, rounded up; ``None`` where no readout line of the
    program's control system states one."""
    from . import _system
    from ._shot_time import _controllers

    if not _system._RETURNING:
        return None
    found = returns_by_qudit(program.options.machine, _controllers(program))
    if not found:
        return None
    fine = _fine(program)
    return {
        q: max(0, math.ceil((ns + fine.get(("readout", q), 0.0)) * clock_ghz - 1e-9))
        for q, ns in found.items()
    }


def _fine(program: Any) -> Mapping[tuple[str, int], float]:
    """The fine delay of each line of *program*, by (role, qudit), in ns: a
    bound call's are its generic program's."""
    if program is None:
        return {}
    return (getattr(program, "_generic", None) or program).fine_delays or {}


def lease_cycles(
    limits: Any, clocks: Any, program_ghz: float, program: Any = None
) -> dict[int, int] | None:
    """By qudit with a detector on controller *limits*, how many cycles after
    its offset a window of its probe opens at the input that acquires it,
    so how much later it holds the detector: the fine delay of its readout
    line in *program* and the return delay its readout lines of *limits*
    state, the longest of them, rounded up in the cycles the check counts
    the qudit's events in (its controller's on *clocks*, else those of the
    program clock *program_ghz*); ``None`` for none."""
    fine = _fine(program)
    found: dict[int, int] = {}
    detectors = limits.detectors
    for line in limits.readout_lines:
        if not isinstance(line, _ReturnDelays):
            continue
        for qudit, ns in line.__dict__["_returns"]:
            if not ns or qudit not in detectors:
                continue
            ghz = (
                program_ghz if clocks is None else clocks.controller_of("readout", qudit).clock_ghz
            )
            cycles = max(0, math.ceil((ns + fine.get(("readout", qudit), 0.0)) * ghz - 1e-9))
            if cycles > found.get(qudit, 0):
                found[qudit] = cycles
    return found or None
