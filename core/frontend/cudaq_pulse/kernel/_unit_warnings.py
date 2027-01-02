# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The ``UnitWarning`` checks of ``unit_warnings=True``: a tracer that warns
at each time a kernel gives without units and each frequency far below the
quantum system's carriers. Loaded only by a compilation that asks for them,
so a kernel compiled without them traces as before.
"""

from __future__ import annotations

import dataclasses
import numbers
import warnings
from typing import TYPE_CHECKING, Any

from .._errors import PulseWarning, _hide
from .._units import Time
from ..compiler import CompileOptions
from ._durations import TIMES
from ._emitter import _OPTIONAL_LAST, PulseIREmitter, tracing_frames
from .ir_builder import OP_TABLE

# pytest leaves this module's lines out of a PulseError's traceback.
__tracebackhide__ = _hide

if TYPE_CHECKING:
    from collections.abc import Iterator

    from .._device import QuantumSystem


class UnitWarning(PulseWarning):
    """A number given without units that is probably not what was meant: a
    bare number as a duration, wait or other time of a pulse, which counts
    clock cycles, or a frequency so far below the quantum system's carriers
    that it is probably in MHz or kHz rather than Hz.

    Issued while a kernel compiled with ``unit_warnings=True`` traces, at
    the kernel line; ``warnings.filterwarnings("error",
    category=pulse.UnitWarning)`` makes each one an error."""


def _time_arguments(fname: str) -> tuple[tuple[int, str], ...]:
    """Positions and names of the arguments the tracer converts to cycles."""
    value_count, attrs, _ = OP_TABLE[fname]
    if fname in _OPTIONAL_LAST:
        attrs = (*attrs, _OPTIONAL_LAST[fname])
    return tuple((value_count + attrs.index(name), name) for name, _, _ in TIMES[fname])


_TIMES = {fname: _time_arguments(fname) for fname in TIMES}
# The ops that take a frequency in Hz as their second argument, and how far
# below the lowest carrier one is taken for a frequency in other units: a shift
# by a millionth of the carrier (5 kHz at 5 GHz), a frequency of a
# thousandth (5 MHz).
_FREQUENCIES = {"shift_frequency": 1e-6, "set_frequency": 1e-3}


class _UnitWarningOptions(CompileOptions):
    """The options of a compilation with unit warnings: equal only to
    others with them, so its programs are traced apart, and with the repr of
    the same options without them, since the program is the same."""

    unit_warnings = True
    units = True

    def __repr__(self) -> str:
        return repr(CompileOptions(*(getattr(self, f.name) for f in dataclasses.fields(self))))


def with_unit_warnings(options: CompileOptions) -> CompileOptions:
    """*options*, for a compilation with unit warnings."""
    if options.unit_warnings:
        return options
    return _UnitWarningOptions(*(getattr(options, f.name) for f in dataclasses.fields(options)))


def carrier_hz(quantum_system: QuantumSystem) -> float:
    """The lowest qudit frequency of *quantum_system*, which frequencies are
    held against; its clock rate when it gives none."""
    given = [q._frame_hz for q in quantum_system.physical_qudits.values() if q._frame_hz > 0]
    return float(min(given)) if given else quantum_system.clock_ghz * 1e9


def _bare(value: Any) -> bool:
    """Whether *value* is a nonzero number with no unit: not a time, a
    count of cycles from ``round_duration``, a bool or a value of the
    program."""
    cls = value.__class__
    if cls is not int and not (
        isinstance(value, numbers.Real) and not isinstance(value, (int, Time))
    ):
        return False
    return bool(value != 0)


def _clock(value: float) -> str:
    return f"{value:g} GHz" if value >= 1 else f"{value * 1e3:g} MHz"


def _hz(value: float) -> str:
    for scale, unit in ((1e9, "GHz"), (1e6, "MHz"), (1e3, "kHz")):
        if abs(value) >= scale:
            return f"{value / scale:g} {unit}"
    return f"{value:g} Hz"


class _UnitChecks:
    """Warns, then emits as the tracer it is mixed into."""

    __slots__ = ()

    def _emit_pulse_call(self, fname: str, call_args: list[Any]) -> tuple[Any, ...]:
        builder: Any = self.b  # type: ignore[attr-defined]
        if fname in _TIMES:
            times = self._literal_times(fname, call_args)
            rounded = builder.__dict__.get("_unit_rounded", ())
            for index, name in times:
                if index >= len(call_args):
                    continue
                value = call_args[index]
                if name == "bounds":
                    if not isinstance(value, (tuple, list)):
                        continue
                    for i, bound in enumerate(value):
                        if _bare(bound) and bound not in rounded:
                            self._warn_time(fname, f"bounds[{i}]", bound)
                elif _bare(value) and value not in rounded:
                    self._warn_time(fname, name, value)
        elif fname in _FREQUENCIES:
            if len(call_args) > 1 and _bare(call_args[1]):
                self._check_frequency(fname, call_args[1], _FREQUENCIES[fname])
        results: tuple[Any, ...] = super()._emit_pulse_call(fname, call_args)  # type: ignore[misc]
        if fname == "round_duration" and results[0].__class__ is int:
            # Cycles counted by round_duration are meant as cycles.
            builder.__dict__.setdefault("_unit_rounded", set()).add(results[0])
        return results

    def _literal_times(self, fname: str, args: list[Any]) -> Iterator[tuple[int, str]]:
        """Warn about parameter times and leave the other arguments to the numeric checks."""
        from ._durations import Cycles, _has_time
        from .ir_builder import Parameter, arithmetic_text, is_symbolic, parameter_names

        for index, name in _TIMES[fname]:
            if index >= len(args):
                continue
            value = args[index]
            if is_symbolic(value):
                if _has_time(value) or not parameter_names(value):
                    continue
                text = arithmetic_text(value)
                simple = isinstance(value, Parameter)
            elif value.__class__ is Cycles and value:
                local = self._find_local_name(value)  # type: ignore[attr-defined]
                text = local or "expression"
                simple = local is not None
            else:
                yield index, name
                continue
            hint = f"write {text} * pulse.ns" if simple else "multiply the expression by pulse.ns"
            self._warn(
                f"{fname}(): {name} {text} has no units, so it counts clock cycles. "
                f"For nanoseconds, {hint}"
            )

    def _warn_time(self, fname: str, name: str, value: Any) -> None:
        clock_ghz = float(getattr(self.b, "clock_ghz", 2.0))  # type: ignore[attr-defined]
        self._warn(
            f"{fname}(): {name} {value!r} has no units, so it is {value!r} clock cycles "
            f"({value / clock_ghz:g} ns at the {_clock(clock_ghz)} clock); write it with "
            f"units, as {value!r} * pulse.ns"
        )

    def _check_frequency(self, fname: str, value: Any, below: float) -> None:
        carrier = float(self.b.unit_scale_hz)  # type: ignore[attr-defined]
        if abs(value) >= below * carrier:
            return
        what = "a shift" if fname == "shift_frequency" else "a frequency"
        self._warn(
            f"{fname}(): {value!r} is {what} of {_hz(float(value))}, far below the quantum "
            f"system's carriers (the lowest is {_hz(carrier)}), so it is probably not in Hz; "
            f"frequencies are in Hz, as {value!s} * 1e6 for {value!s} MHz"
        )

    def _warn(self, message: str) -> None:
        frames = tracing_frames()
        if not frames:
            warnings.warn(message, UnitWarning, stacklevel=2)
            return
        prog, index = frames[0]
        filename, line, *_ = prog.location(index)
        module_globals: dict[str, Any] = self._fn_globals  # type: ignore[attr-defined]
        warnings.warn_explicit(
            message,
            UnitWarning,
            filename,
            line or 0,
            module=module_globals.get("__name__"),
            registry=module_globals.setdefault("__warningregistry__", {}),
        )


_CHECKED: dict[type[PulseIREmitter], type[PulseIREmitter]] = {}


def unit_checked(builder: Any, quantum_system: QuantumSystem) -> type[PulseIREmitter]:
    """The tracer *builder*'s sample rates take, with the unit checks; its
    helpers' tracers, which are of its type, have them too. Frequencies are
    held against *quantum_system*'s carriers."""
    builder.unit_scale_hz = carrier_hz(quantum_system)
    if builder.tracer is None:
        emitter_type: type[PulseIREmitter] = PulseIREmitter
    else:
        emitter_type = builder.tracer
    checked = _CHECKED.get(emitter_type)
    if checked is None:
        checked = type(
            f"UnitChecked{emitter_type.__name__}", (_UnitChecks, emitter_type), {"__slots__": ()}
        )
        _CHECKED[emitter_type] = checked
    return checked
