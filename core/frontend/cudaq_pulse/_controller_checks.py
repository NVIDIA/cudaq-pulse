# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The checks of a ``Controller``'s fields, as one table.

``Controller.__post_init__`` runs the table in order and raises the first
error, as it always has. ``collect`` runs the same table and keeps going, so
that a controller description or a system file can report every bad field
at once, each at its key (``_system._parse_description``,
``_system._Reader.controller``).

Each check takes its field's value, and the values of the fields it reads,
and returns the value the controller holds (the value normalised, or the
same object) or raises the error the constructor raises for it. A check that
reads another field runs only when that field passed, and a field's later
check only when its earlier one did.
"""

from __future__ import annotations

import math
import numbers
from collections.abc import Callable, Iterable, Mapping
from dataclasses import MISSING, fields
from types import MappingProxyType
from typing import Any, NamedTuple

from ._errors import InvalidTypeError, InvalidValueError, _closest
from ._system import (
    _REPLACED_CAPABILITIES,
    DriveLine,
    Processor,
    ReadoutLine,
    _backend_checked,
    _cycles,
    _lines,
    _longest_program,
    _processor_of,
    _update_buses,
    _whole,
)
from ._units import as_nanoseconds


class _Check(NamedTuple):
    """One check of the table: the *field* it checks, the function, the
    other fields it *reads* (passed after the value), and *each*, for a
    list field, the check of one item, which ``collect`` runs on every item
    so that each bad one is a problem of its own (``supports[3]``)."""

    field: str
    check: Callable[..., Any]
    reads: tuple[str, ...] = ()
    each: Callable[[Any], Any] | None = None


def _flag(name: str) -> Callable[[Any], Any]:
    def check(value: Any) -> Any:
        if not isinstance(value, bool):
            raise InvalidValueError(f"Controller.{name} must be a bool, got {value!r}")
        return value

    return check


def _clock(clock: float | None) -> float | None:
    if clock is not None:
        if isinstance(clock, bool) or not isinstance(clock, numbers.Real):
            raise InvalidTypeError(
                f"Controller.clock_ghz must be a positive number or None, got {clock!r}"
            )
        if not (math.isfinite(clock) and clock > 0):
            raise InvalidValueError(
                f"Controller.clock_ghz must be a positive number or None, got {clock!r}"
            )
    return clock


def _memory_scope(value: Any) -> Any:
    from .controller import WaveformMemoryScope

    try:
        return WaveformMemoryScope(value)
    except ValueError:
        raise InvalidValueError(
            f"Controller.waveform_memory must be 'per_line' or 'shared', got {value!r}"
        ) from None


def _timestep(steps: Any) -> Any:
    if isinstance(steps, bool) or not isinstance(steps, int) or steps < 1:
        raise InvalidValueError(
            f"Controller.cycles_per_timestep must be an int of at least 1, got {steps!r}"
        )
    return steps


def _whole_cycles(name: str) -> Callable[[Any], int]:
    def check(value: Any) -> int:
        return _cycles(value, name, whole_floats=True)

    return check


def _instruction(cycles: int) -> int:
    if cycles < 1:
        raise InvalidValueError(f"Controller.instruction_cycles must be at least 1, got {cycles!r}")
    return cycles


def _shortest(least: Any) -> Any:
    if isinstance(least, bool) or not isinstance(least, int) or least < 0:
        raise InvalidValueError(
            f"Controller.min_pulse_cycles must be an int of at least 0, got {least!r}"
        )
    return least


def _longest(most: Any, least: int) -> Any:
    if most is not None and (
        isinstance(most, bool) or not isinstance(most, int) or most < max(least, 1)
    ):
        raise InvalidValueError(
            "Controller.max_pulse_cycles must be None or an int of at least 1 and at "
            f"least min_pulse_cycles ({least}), got {most!r}"
        )
    return most


def _program(value: Any) -> Any:
    return None if value is None else _longest_program(value)


def _finite(name: str) -> Callable[[Any], Any]:
    def check(value: Any) -> Any:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise InvalidTypeError(f"Controller.{name} must be a finite number >= 0, got {value!r}")
        if not math.isfinite(value) or value < 0:
            raise InvalidValueError(
                f"Controller.{name} must be a finite number >= 0, got {value!r}"
            )
        return value

    return check


def _step_ns(value: Any) -> Any:
    # 0, the default, is no step: any fine delay up to the range. A time
    # (0.3 * pulse.ns) is converted before it is compared with anything.
    if value.__class__ in (int, float, bool) and value == 0:
        return value
    return as_nanoseconds(value)


def _step_within(step: float, most: float) -> float:
    if step > most:
        raise InvalidValueError(
            f"Controller.fine_delay_step_ns ({step:g}) must be at most max_fine_delay_ns "
            f"({most:g}): a fine delay adds whole steps up to its range, and a step needs a range"
        )
    return step


def _positive(name: str) -> Callable[[Any], Any]:
    def check(value: Any) -> Any:
        if value is not None and (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or not value > 0
        ):
            raise InvalidValueError(
                f"Controller.{name} must be a positive number or None, got {value!r}"
            )
        return value

    return check


def _count(name: str) -> Callable[[Any], Any]:
    def check(value: Any) -> Any:
        if value is None:
            return None
        # A whole number of another type (4096.0) is that count, as before.
        count = _whole(value)
        if isinstance(count, bool) or not isinstance(count, int) or count < 1:
            raise InvalidValueError(
                f"Controller.{name} must be a positive int or None, got {value!r}"
            )
        return count

    return check


def _instructions(size: Any) -> Any:
    if size is not None and (isinstance(size, bool) or not isinstance(size, int) or size < 1):
        raise InvalidValueError(
            f"Controller.max_instructions must be a positive int or None, got {size!r}"
        )
    return size


def _detector_index(value: Any, name: str) -> int:
    index = _whole(value)
    if isinstance(index, bool) or not isinstance(index, int):
        raise InvalidTypeError(f"Controller.detectors {name} must be an int, got {value!r}")
    if index < 0:
        raise InvalidValueError(f"Controller.detectors {name} cannot be negative, got {value!r}")
    return index


def _detectors(value: Any) -> Any:
    if not isinstance(value, Mapping):
        raise InvalidTypeError(
            f"Controller.detectors must map qudit indices to detector indices, got {value!r}"
        )
    return MappingProxyType(
        {
            _detector_index(qudit, "key"): _detector_index(detector, f"value for qudit {qudit!r}")
            for qudit, detector in value.items()
        }
    )


def _drive_lines(value: Any) -> Any:
    return _lines(value, "drive_lines", DriveLine)


def _readout_lines(value: Any) -> Any:
    return _lines(value, "readout_lines", ReadoutLine)


def _peer_latency(peers: Any) -> Any:
    if isinstance(peers, Mapping):
        # A mapping that names no receiver states nothing.
        return (
            MappingProxyType(
                {
                    _cycles(k, "peer_latency_cycles keys"): _cycles(v, "peer_latency_cycles")
                    for k, v in peers.items()
                }
            )
            if peers
            else None
        )
    if peers is not None:
        _cycles(peers, "peer_latency_cycles")
    return peers


def _skew(value: Any) -> Any:
    _cycles(value, "clock_skew_cycles")
    return value


def _capability(given: Any) -> Any:
    from ._capability import Capability

    try:
        return Capability(given)
    except ValueError:
        replaced = _REPLACED_CAPABILITIES.get(str(given))
        if replaced is not None:
            raise InvalidValueError(
                f"Controller.supports has {given!r}, which is two capabilities "
                f"now: {replaced[0]!r} (a tone's frequency set from a value "
                f"computed while the QPU runs) and {replaced[1]!r} (its phase "
                "likewise); list the ones the controller has"
            ) from None
        hint = _closest(str(given), [c.value for c in Capability])
        raise InvalidValueError(
            f"Controller.supports has an unknown capability {given!r}"
            + (f" (did you mean {hint!r}?)" if hint else "")
            + f"; the capabilities are {', '.join(c.value for c in Capability)}"
        ) from None


def _supports(value: Any) -> Any:
    if value is None:
        return None
    try:
        capabilities = iter(value)
    except TypeError:
        capabilities = None
    if capabilities is None or isinstance(value, str):
        raise InvalidTypeError(f"Controller.supports is a list of capabilities, got {value!r}")
    return tuple(dict.fromkeys(_capability(given) for given in capabilities))


def _backend(value: Any) -> Any:
    if isinstance(value, str):
        if not value.strip():
            raise InvalidValueError(
                f"Controller.backend names an installed backend, or is None for none, got {value!r}"
            )
        # Backend lookup distinguishes names from objects by exact type.
        return str.__str__(value)
    if value is not None:
        _backend_checked(value)
    return value


def _text(name: str) -> Callable[[Any], Any]:
    def check(value: Any) -> Any:
        if value is not None and not isinstance(value, str):
            raise InvalidTypeError(f"Controller.{name} is a string, got {value!r}")
        return value

    return check


def _processors(value: Any) -> Any:
    if isinstance(value, (str, bytes, Processor, Mapping)) or not isinstance(value, Iterable):
        raise InvalidTypeError(f"Controller.processors is a list of pulse.Processor, got {value!r}")
    processors = []
    for index, item in enumerate(value):
        if isinstance(item, Mapping):
            # As a description or a system file states it.
            try:
                item = _processor_of(item)
            except TypeError as error:
                raise InvalidValueError(f"Controller.processors[{index}]: {error}") from None
        elif not isinstance(item, Processor):
            raise InvalidTypeError(
                f"Controller.processors[{index}] is not a pulse.Processor: {item!r}"
            )
        processors.append(item)
    return tuple(processors)


def _output_limit(name: str, *, zero: bool) -> Callable[[Any], Any]:
    def check(value: Any) -> Any:
        if value is None:
            return None
        from ._line_limits import _checked

        return _checked(value, name, "Controller", zero=zero)

    return check


def _move_lines(value: Any) -> Any:
    if not value:
        return value
    from ._move_lines import move_lines

    return move_lines(value)


def _shot(value: Any) -> Any:
    if value is None:
        return None
    from ._shot_time import shot_of

    return shot_of(value)


# In the order the constructor has always checked them, so that it raises
# the same first error. A controller's line programs (AFTER_TABLE) are
# checked after the table (_line_programs.stated); they were the last
# check, so the order holds.
CHECKS: tuple[_Check, ...] = (
    _Check("persistent_frames", _flag("persistent_frames")),
    _Check("blocks_on_calls", _flag("blocks_on_calls")),
    _Check("space_updates", _flag("space_updates")),
    _Check("supports_timeouts", _flag("supports_timeouts")),
    _Check("clock_ghz", _clock),
    _Check("waveform_memory", _memory_scope),
    _Check("cycles_per_timestep", _timestep),
    _Check("instruction_cycles", _whole_cycles("instruction_cycles")),
    _Check("min_idle_cycles", _whole_cycles("min_idle_cycles")),
    _Check("detector_recovery_cycles", _whole_cycles("detector_recovery_cycles")),
    _Check("feedback_latency_cycles", _whole_cycles("feedback_latency_cycles")),
    _Check("acquisition_stop_dead_cycles", _whole_cycles("acquisition_stop_dead_cycles")),
    _Check("instruction_cycles", _instruction),
    _Check("min_pulse_cycles", _shortest),
    _Check("max_pulse_cycles", _longest, reads=("min_pulse_cycles",)),
    _Check("max_fine_delay_ns", as_nanoseconds),
    _Check("fine_delay_step_ns", _step_ns),
    _Check("max_program_duration", _program),
    _Check("max_fine_delay_ns", _finite("max_fine_delay_ns")),
    _Check("fine_delay_step_ns", _finite("fine_delay_step_ns")),
    _Check("alignment_tolerance_cycles", _finite("alignment_tolerance_cycles")),
    _Check("fine_delay_step_ns", _step_within, reads=("max_fine_delay_ns",)),
    _Check("max_amplitude", _positive("max_amplitude")),
    _Check("sample_rate_ghz", _positive("sample_rate_ghz")),
    _Check("waveform_memory_samples", _count("waveform_memory_samples")),
    _Check("max_frequencies_per_line", _count("max_frequencies_per_line")),
    _Check("max_pulses", _count("max_pulses")),
    _Check("max_instructions", _instructions),
    _Check("detectors", _detectors),
    _Check("drive_lines", _drive_lines),
    _Check("readout_lines", _readout_lines),
    _Check("update_buses", _update_buses),
    _Check("peer_latency_cycles", _peer_latency),
    _Check("clock_skew_cycles", _skew),
    _Check("loop_exit_cycles", _whole_cycles("loop_exit_cycles")),
    _Check("supports", _supports, each=_capability),
    _Check("backend", _backend),
    _Check("model", _text("model")),
    _Check("version", _text("version")),
    _Check("processors", _processors),
    _Check("max_slew_per_ns", _output_limit("max_slew_per_ns", zero=False)),
    _Check("max_frequency_offset_hz", _output_limit("max_frequency_offset_hz", zero=True)),
    _Check("move_lines", _move_lines),
    _Check("shot", _shot),
)

# The fields Controller.__post_init__ checks after the table.
AFTER_TABLE = ("max_line_instructions", "max_condition_readouts")
# The fields the constructor takes as they are given, unchecked.
UNCHECKED: tuple[str, ...] = ()


# A value no field holds.
_NONE = object()


def fast_table() -> tuple[tuple[str, Callable[..., Any], tuple[str, ...], Any], ...]:
    """``CHECKS`` as ``Controller.__post_init__`` runs it: each check with
    the default of its field where the check gives that very object back
    for it, which the constructor then need not check (most fields of most
    controllers are their defaults), else a value no field holds."""
    from ._system import Controller

    defaults = {f.name: f.default for f in fields(Controller) if f.default is not MISSING}
    table = []
    for name, check, reads, _ in CHECKS:
        default = defaults.get(name, _NONE)
        if reads or default is _NONE or check(default) is not default:
            default = _NONE
        table.append((name, check, reads, default))
    return tuple(table)


def collect(given: Mapping[str, Any]) -> list[tuple[str, Exception]]:
    """Every problem of a controller made of the fields *given* (the others
    at their defaults): for each bad field, its path (the field, or an item
    of a list field, ``"supports[3]"``) and the error the constructor would
    raise for it, in the order of the table. A check that reads a field
    with a problem, or follows a failed check of its own field, is not run.
    An empty list: the table passes, and ``Controller(**given)`` can raise
    only for the fields it checks after it (``AFTER_TABLE``)."""
    from ._system import Controller

    values: dict[str, Any] = {}
    for f in fields(Controller):
        if f.name in given:
            values[f.name] = given[f.name]
        elif f.default is not MISSING:
            values[f.name] = f.default
        elif f.default_factory is not MISSING:
            values[f.name] = f.default_factory()
    found: list[tuple[str, Exception]] = []
    bad: set[str] = set()
    for name, check, reads, each in CHECKS:
        if name in bad or not bad.isdisjoint(reads):
            continue
        value = values[name]
        if each is not None and _is_list(value):
            items = []
            for index, item in enumerate(value):
                try:
                    each(item)
                except (TypeError, ValueError) as error:
                    items.append((f"{name}[{index}]", error))
            if items:
                found.extend(items)
                bad.add(name)
                continue
        try:
            values[name] = check(value, *(values[r] for r in reads))
        except (TypeError, ValueError) as error:
            found.append((name, error))
            bad.add(name)
    return found


def _is_list(value: Any) -> bool:
    return isinstance(value, Iterable) and not isinstance(value, (str, bytes, Mapping))
