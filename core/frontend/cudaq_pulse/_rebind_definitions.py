# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``ScheduledKernel.rebind_definitions``: a loaded program with some of its
gates running new definitions, loaded again from the module it was loaded
from, as ``load`` loads it. Its loops keep their periods: one stated keeps
it, one derived that was one period is held to it as if stated, and one
whose operations repeated at periods of their own may not change them.
``compiler`` imports it when a program swaps a definition."""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from ._errors import CompilationError
    from .compiler import ScheduledKernel

# A loop's refusal by the schedule passes: its place, its period and what
# one round of it needs.
_NEEDS = re.compile(
    r'loc\("((?:[^"\\]|\\.)*)":(\d+):(\d+)\): this loop states a period of (\d+) cycles, '
    r"and one round of it needs (\d+) \((\d+) more\)"
)

# A loop's place in the module's text: file, line, column.
Place = tuple[str, int, int]


def rebind_definitions(program: ScheduledKernel, definitions: Any) -> ScheduledKernel:
    """``ScheduledKernel.rebind_definitions``."""
    from ._errors import CompilationError, InvalidTypeError, InvalidValueError, UnsupportedError
    from ._load import _load
    from ._native import _cudaq_pulse_native as native

    if not isinstance(definitions, Mapping):
        raise InvalidTypeError(
            "rebind_definitions() takes a mapping of each definition's name to its "
            f"Pulse MLIR text, got {type(definitions).__name__}"
        )
    for name, text in definitions.items():
        if not isinstance(name, str) or not isinstance(text, str):
            raise InvalidTypeError(
                "rebind_definitions() takes a mapping of each definition's name to its "
                f"Pulse MLIR text, got {type(name).__name__} {name!r}: {type(text).__name__}"
            )
    generic = program.generic
    loaded = getattr(generic, "_loaded_from", None)
    if loaded is None:
        raise UnsupportedError(
            "rebind_definitions(): the program keeps no pulse.call: a compiled kernel "
            "writes the kernels it calls in place; compile it again with the new "
            "definitions"
        )
    if loaded.schedule is None:
        raise CompilationError(
            f"rebind_definitions(): the calls of {loaded.entry} were placed by the module "
            "(pulse.load without schedule=); Pulse places calls again only in a program "
            "it placed: load the function with schedule=",
            code="wrong_argument",
        )
    if not definitions:
        return program
    own = dict(native.called_names(loaded.module))
    for name in definitions:
        if name not in own:
            raise InvalidValueError(
                f"rebind_definitions(): the program calls no definition named {name!r}; "
                f"it calls {_listed(sorted(own))}"
            )
        if own[name]:
            # A module function of a definition's name runs only where it is
            # the function the definition makes (load's rule).
            raise CompilationError(
                f"rebind_definitions(): the module holds its own @{name}, which its calls "
                f"run; a new definition of {name!r} would be another function of that "
                "name: rename the module's function, or leave it out of the module to run "
                "the definition, and load the program again",
                code="wrong_argument",
            )
    target = program.quantum_system
    for name, why in native.check_definitions(dict(definitions), target.clock_ghz).items():
        if why:
            raise CompilationError(
                f"rebind_definitions(): the new definition of {name!r} {why}",
                code="wrong_argument",
            )
    values = None if loaded.values is None else dict(loaded.values)
    if program.arguments:
        values = (values or {}) | dict(zip(generic.parameters, program.arguments, strict=True))
    given = dict(target.mlir_definitions if loaded.definitions is None else loaded.definitions)
    given.update(definitions)
    periods = dict(((file, line, column), period) for file, line, column, period in loaded.periods)
    with generic._lock:
        before = _loop_periods(generic._module)
    swapped = _listed(sorted(definitions))
    # Each loop the swap moves to other periods is held to the one it had:
    # one more load per loop at most. A loop held so, now or by an earlier
    # swap, is in periods; a loop the module states its period on never is.
    while True:
        try:
            result = _load(
                loaded.module,
                loaded.entry,
                loaded.qudits,
                loaded.control_system,
                loaded.classical,
                loaded.links,
                loaded.schedule,
                values,
                (given, tuple((*place, period) for place, period in periods.items())),
            )
        except CompilationError as error:
            raise _refusal(error, periods, swapped) from None
        with result.generic._lock:
            after = _loop_periods(result.generic._module)
        moved = False
        for place, (stated, repeats) in before.items():
            if stated or place in periods or not repeats or after.get(place, (0, ()))[1] == repeats:
                continue
            if len(repeats) > 1:
                raise CompilationError(
                    f"rebind_definitions(): the loop at {_where(place)} has operations "
                    f"{_listed([str(r) for r in repeats], quote=False)} cycles apart from "
                    f"round to round, and with the new {swapped} they would be "
                    f"{_listed([str(r) for r in after.get(place, (0, ()))[1]], quote=False)}; "
                    "it has no one period to keep: state its period (pulse.period_cycles), "
                    "or load the program again",
                    code="timing",
                )
            periods[place] = repeats[0]
            moved = True
        if not moved:
            break
    result.generic._loaded_from = loaded._replace(
        definitions=given,
        periods=tuple((*place, period) for place, period in periods.items()),
    )
    return result


def _loop_periods(module: Any) -> dict[Place, tuple[int, tuple[int, ...]]]:
    """Per loop of *module* that has a place: the period it states (0 for
    none) and the periods its operations repeat at."""
    from ._native import _cudaq_pulse_native as native

    found: dict[Place, tuple[int, tuple[int, ...]]] = {}
    for file, line, column, stated, repeats in native.loop_periods(module.serialize()[0]):
        place = (file, line, column)
        # A loop a schedule peeled is in the module once per copy: the same
        # loop, at the same periods.
        known = found.get(place)
        found[place] = (stated, tuple(sorted({*repeats, *(known[1] if known else ())})))
    return found


def _refusal(error: CompilationError, held: Mapping[Place, int], swapped: str) -> Exception:
    """*error*, raised loading the program again, as rebind_definitions says
    it: a round that no longer fits the period its loop states or keeps (a
    loop of *held*), named with the swapped definitions."""
    from ._errors import CompilationError

    text = str(error)
    found = _NEEDS.search(text)
    if found is not None:
        file, line, column, period, needs, more = found.groups()
        place = (file, int(line), int(column))
        if place in held:
            return CompilationError(
                f"rebind_definitions(): the loop at {_where(place)} keeps the period of "
                f"{period} cycles it had, and one round of it needs {needs} with the new "
                f"{swapped} ({more} more); state a longer period on it "
                "(pulse.period_cycles) or load the program again",
                code="timing",
            )
        return CompilationError(
            f"rebind_definitions(): the loop at {_where(place)} states a period of "
            f"{period} cycles, and one round of it needs {needs} with the new {swapped} "
            f"({more} more); raise its period or shorten the round",
            code="timing",
        )
    return CompilationError("rebind_definitions(): " + text.removeprefix("load: "), code=error.code)


def _where(place: Place) -> str:
    file, line, column = place
    return f'loc("{file}":{line}:{column})'


def _listed(items: list[str], quote: bool = True) -> str:
    shown = [repr(item) if quote else item for item in items]
    if len(shown) < 2:
        return "".join(shown)
    return ", ".join(shown[:-1]) + " and " + shown[-1]
