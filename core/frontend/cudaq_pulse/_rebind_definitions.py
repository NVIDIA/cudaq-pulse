# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``ScheduledKernel.rebind_definitions``: a loaded program with some of its
gates running new definitions, the program a fresh ``load`` with the new
definitions gives.

The module is not read again: the first swap of a program reads it once,
as ``load`` reads it (its calls resolved to the definitions they run), and
the program and the programs its swaps and rebinds give keep that read
(``_load._Again``). A swap takes a copy of it and makes the callees of the
changed definitions alone (``swap_definitions``). Where each new callee has
the timing of the one it replaces and a program of the same lengths and
policy keeps the module the schedule passes left (``swap_placed``), the new
callees go into a copy of that module and its calls are written out where
they were: nothing is scheduled again. Otherwise the copy is loaded as a
rebind of a length loads its read: scheduled again, and checked as ``load``
checks it. ``compiler`` imports it when a program swaps a definition."""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, cast

from ._errors import _hide

# pytest leaves this module's lines out of a PulseError's traceback.
__tracebackhide__ = _hide

if TYPE_CHECKING:
    from ._errors import CompilationError
    from ._load import _Again
    from .compiler import ScheduledKernel

# A loop's refusal by the schedule passes: its place, its period and what
# one round of it needs.
_NEEDS = re.compile(
    r'loc\("((?:[^"\\]|\\.)*)":(\d+):(\d+)\): this loop states a period of (\d+) cycles, '
    r"and one round of it needs (\d+) \((\d+) more\)"
)

# The name makeCallee gives a callee of a definition: the definition's
# name, a dot and eight hex digits.
_CALLEE = re.compile(r"(.+)\.[0-9a-f]{8}")


def rebind_definitions(program: ScheduledKernel, definitions: Any) -> ScheduledKernel:
    """``ScheduledKernel.rebind_definitions``."""
    from ._errors import CompilationError, InvalidTypeError, InvalidValueError, UnsupportedError
    from ._load import _Again, _Read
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
    if not definitions:
        # Nothing to swap: the program itself, which a fresh load gives.
        return program
    generic: Any = program.generic
    # A program loaded with values shares its record with its rebinds of a
    # length (``_reload``), which a rebind may have made a ``_Read`` of.
    read = getattr(generic, "_reload", None)
    if read is None:
        read = getattr(generic, "_loaded_from", None)
    if read is None and hasattr(generic, "_fixed"):
        if getattr(type(generic), "_definition_calls", False):
            # A compiled kernel's calls are written out: none to swap.
            from .kernel._definition_calls import refused_swap

            raise refused_swap()
        # A function loaded with values and without schedule= keeps a record
        # only where it holds a call (a rebind of a length loads it again).
        raise _no_call(next(iter(definitions)))
    if read is None:
        raise UnsupportedError(
            "rebind_definitions(): the program keeps no pulse.call: a compiled kernel "
            "writes the kernels it calls in place; compile it again with the new "
            "definitions"
        )
    args = read if type(read) is tuple else read.args
    module, entry, placed, _, _, _, schedule, _ = args
    if schedule is None:
        if not _holds_call(native.PulseModuleBuilder(), module, entry, program, placed):
            raise _no_call(next(iter(definitions)))
        raise _placed_by_module(entry)
    if type(read) is tuple or read.state is None:
        # The first swap of the program: its rebinds of a length and its
        # swaps share one state from here on.
        read = _Read(args, _Again())
        generic._loaded_from = read
        if getattr(generic, "_reload", None) is not None:
            generic._reload = read
    state = cast("_Again", read.state)
    target = program.quantum_system
    base = target.mlir_definitions if state.definitions is None else state.definitions
    builder = native.PulseModuleBuilder()
    held = state.held
    if held is None or not builder.held_here(held, module):
        # Read once, as load reads it; every later swap copies this read.
        held = state.held = _read(builder, module, entry, base, _lines(state, placed, program))
        if state.kept:
            from ._load import _KEPT_LOCK

            # Its modules are of the retired context; a load may be
            # evicting one now.
            with _KEPT_LOCK:
                state.kept.clear()
    called = builder.held_calls(held)
    runs: dict[str, bool] = {}
    for callee in called:
        found = _CALLEE.fullmatch(callee)
        if found is not None and found.group(1) in base:
            runs[found.group(1)] = False
        else:
            # A function of the module's own.
            runs.setdefault(callee, True)
    for name in definitions:
        if name not in runs:
            if not runs:
                raise _no_call(name)
            raise InvalidValueError(
                f"rebind_definitions(): the program calls no definition named {name!r}; "
                f"it calls {_listed(sorted(runs))}"
            )
        if runs[name]:
            # A module function of a definition's name runs only where it is
            # the function the definition makes (load's rule).
            raise CompilationError(
                f"rebind_definitions(): the module holds its own @{name}, which its calls "
                f"run; a new definition of {name!r} would be another function of that "
                "name: rename the module's function, or leave it out of the module to run "
                "the definition, and load the program again",
                code="wrong_argument",
            )
    changed = {name: text for name, text in definitions.items() if base.get(name) != text}
    if not changed:
        return program
    swapped = _listed(sorted(changed))
    try:
        new = builder.swap_definitions(
            held, changed, entry, _lines(state, placed, program), target.clock_ghz
        )
    except (RuntimeError, ValueError) as error:
        raise CompilationError(
            "rebind_definitions(): " + str(error).removeprefix("load: "), code="wrong_argument"
        ) from None
    given = {**base, **changed}
    if state.kept is None:
        state.kept = {}
    after = _Again(state.front, new, False, given, state.kept)
    after.lines = state.lines
    fixed = getattr(generic, "_fixed", None)
    numbers = dict(args[7])
    if fixed:
        numbers.update(fixed)
    if program.arguments:
        numbers.update(zip(generic.parameters, program.arguments, strict=True))
    from ._load import _kept_key

    # The module the schedule passes left for a program of these lengths,
    # under the policy that placed it: a load that went past a controller's
    # limits under the policy it was given was placed by the policy that
    # keeps to them, and a fresh load places a swap of the same timing so.
    policy = program.options.schedule
    kept = state.kept.get(_kept_key(policy, fixed))
    if kept is not None and not program.options.machine._line_delays:
        placed_by_passes, placed_with = kept
        before = target.mlir_definitions if placed_with is None else placed_with
        names = [name for name in given if before.get(name) != given[name]]
        written = placed_by_passes.swap_placed(new, names)
        if written is not None:
            after.fast = (written, generic.clocks, generic.fine_delays)
    loaded = args
    if after.fast is not None and policy != schedule:
        loaded = (*args[:6], policy, args[7])
    try:
        result = _Read(loaded, after).again(numbers)
    except CompilationError as error:
        raise _refusal(error, swapped) from None
    finally:
        after.fast = None
    if not numbers and type(getattr(result.generic, "_loaded_from", None)) is tuple:
        # load keeps a plain tuple; the program's swaps share this state.
        result.generic._loaded_from = _Read(result.generic._loaded_from, after)
    if loaded is not args:
        # Loaded by the policy that placed it; its rebinds load as the
        # program was loaded: by the policy it was given.
        _given_policy(result.generic, schedule, after)
    if state.front is None:
        state.front = after.front
    return result


def _placed_by_module(entry: str) -> Exception:
    """The refusal of a program whose calls the module placed (``load``
    without *schedule*), *entry* its function."""
    from ._errors import CompilationError

    return CompilationError(
        f"rebind_definitions(): the calls of {entry} were placed by the module "
        "(pulse.load without schedule=); Pulse places calls again only in a program "
        "it placed: load the function with schedule=",
        code="wrong_argument",
    )


def _no_call(name: str) -> Exception:
    """The refusal of a swap of *name* in a program that holds no call."""
    from ._errors import InvalidValueError

    return InvalidValueError(
        f"rebind_definitions(): the program calls no definition named {name!r}: it holds no call"
    )


def _holds_call(
    builder: Any, module: bytes, entry: str, program: ScheduledKernel, placed: tuple[Any, ...]
) -> bool:
    """Whether *module*, read as ``load`` read it for *program*, holds a call."""
    from ._load import _Again

    base = program.quantum_system.mlir_definitions
    held = _read(builder, module, entry, base, _lines(_Again(), placed, program))
    return bool(held.holds_call())


def _given_policy(generic: Any, schedule: str, state: Any) -> None:
    """*generic*'s records of what it was loaded with, with the policy the
    program was given (*schedule*) in place of the one that placed it."""
    from ._load import _Read

    for name in ("_reload", "_loaded_from"):
        record = getattr(generic, name, None)
        if record is None:
            continue
        args = record if type(record) is tuple else record.args
        setattr(generic, name, _Read((*args[:6], schedule, *args[7:]), state))
    if getattr(generic, "_reload", None) is not None:
        generic._loaded_from = generic._reload


def _read(
    builder: Any, module: bytes, entry: str, definitions: Mapping[str, str], lines: Any
) -> Any:
    """*module* read as ``load`` reads it, its calls running *definitions*
    (*lines* as ``lines_of`` gives them)."""
    from ._errors import CompilationError

    calls = bool(definitions) and (
        b"pulse.call" in module or b"\\" in module or module[:4] == b"ML\xefR"
    )
    try:
        return builder.read_module(
            module, dict(definitions) if calls else {}, entry, lines if calls else []
        )
    except (RuntimeError, ValueError) as error:
        raise CompilationError(str(error), code="wrong_argument") from None


def _lines(state: Any, placed: tuple[Any, ...], program: ScheduledKernel) -> Any:
    """Whether each qudit's controller has a drive line and a readout line,
    as ``load`` gives them to the step that resolves definitions; found once
    for the state *state* and the states made from it."""
    lines = state.lines
    if lines is None:
        from ._calibration_definitions import lines_of

        lines = state.lines = lines_of(tuple(q.index for q in placed), program.options.machine)
    return lines


def _refusal(error: CompilationError, swapped: str) -> Exception:
    """*error*, raised loading the program again, as rebind_definitions says
    it: a round that no longer fits the period its loop states, named with
    the swapped definitions."""
    from ._errors import CompilationError

    text = str(error)
    found = _NEEDS.search(text)
    if found is not None:
        file, line, column, period, needs, more = found.groups()
        return CompilationError(
            f'rebind_definitions(): the loop at loc("{file}":{line}:{column}) states a '
            f"period of {period} cycles, and one round of it needs {needs} with the new "
            f"{swapped} ({more} more); raise its period or shorten the round",
            code="timing",
        )
    return CompilationError("rebind_definitions(): " + text.removeprefix("load: "), code=error.code)


def _listed(items: list[str]) -> str:
    shown = [repr(item) for item in items]
    if len(shown) < 2:
        return "".join(shown)
    return ", ".join(shown[:-1]) + " and " + shown[-1]
