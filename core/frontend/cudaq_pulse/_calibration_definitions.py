# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The ``"calibrations"`` block of a system file: each gate's definition as
Pulse MLIR text, which ``QuantumSystem.mlir_definitions`` reads and
``pulse.load`` resolves a call to by name::

    "calibrations": {
        "format": "cudaq-pulse.calibrations/1",
        "definitions": {"x": ["module {", "  func.func @x(...", "}"], ...}
    }

A definition is a module of one ``func.func``: a scheduled function of the
qudits it plays on, and of the ``f64`` and ``i64`` values it reads, the form
the native callee step takes (``cudaq-pulse/Transforms/Definitions.h``).
Read only from a file that holds the block, or given by
``QuantumSystem.replace(mlir_definitions=...)``, as text or as a kernel
whose module the native step ``definition_of_kernel`` makes a definition
of: a quantum system without one never loads this module."""

from __future__ import annotations

import re
import weakref
from collections.abc import Mapping
from contextvars import ContextVar
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

from ._device import QuantumSystem
from ._errors import _hide

# pytest leaves this module's lines out of a PulseError's traceback.
__tracebackhide__ = _hide

if TYPE_CHECKING:
    from ._errors import Problem
    from .kernel._kernel import Kernel

FORMAT = "cudaq-pulse.calibrations/1"
# The format of a system file that holds the block; one without it is
# written as cudaq-pulse.system/1, as before the block.
SYSTEM_FORMAT = "cudaq-pulse.system/2"
_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_$.]*")


def read(
    block: Any, clock_ghz: float, problems: list[Problem], file_format: Any = SYSTEM_FORMAT
) -> dict[str, str] | None:
    """The definitions of a system file's ``"calibrations"`` *block*, each
    by name, its text with its lines joined by newlines; or ``None`` with
    a ``Problem`` for each thing wrong added to *problems*. Each definition
    is checked as the native callee step takes it (with a drive line and a
    readout line for each of its qudits), and against the program clock
    *clock_ghz*, in which its schedule counts. The block is read only from
    a file whose format, *file_format*, is ``cudaq-pulse.system/2``: a file
    that states ``/1``, or no format, and holds the block is refused."""
    from ._errors import Problem

    found = len(problems)
    if file_format not in (SYSTEM_FORMAT, "cudaq-pulse.system/3"):
        problems.append(
            Problem(
                "is read only from a system file of format "
                f"{SYSTEM_FORMAT}, and this file "
                + ("states no format" if file_format is None else f"is {file_format}"),
                path="calibrations",
                fix=f'state "format": "{SYSTEM_FORMAT}"',
            )
        )
        return None
    if not isinstance(block, Mapping):
        problems.append(
            Problem(f"must be a mapping, got {type(block).__name__}", path="calibrations")
        )
        return None
    for key in block:
        if key not in ("format", "definitions"):
            problems.append(
                Problem(
                    "is not a key of a calibrations block",
                    path=f"calibrations.{key}",
                    fix="the keys are format, definitions",
                )
            )
    given = block.get("format")
    if given != FORMAT:
        kind, _, major = str(given).rpartition("/")
        if given is None:
            problems.append(Problem("is missing", path="calibrations.format", fix=FORMAT))
        elif kind == FORMAT.rpartition("/")[0] and major.isdigit() and int(major) > 1:
            problems.append(
                Problem(
                    f"is newer than this cudaq-pulse reads ({FORMAT})",
                    path="calibrations.format",
                    value=given,
                    fix="upgrade cudaq-pulse to load it",
                )
            )
        else:
            problems.append(
                Problem(
                    "is not a calibrations block format",
                    path="calibrations.format",
                    value=given,
                    fix=f"this cudaq-pulse reads {FORMAT}",
                )
            )
    definitions = block.get("definitions")
    if not isinstance(definitions, Mapping):
        problems.append(
            Problem(
                "is missing"
                if definitions is None
                else f"must be a mapping, got {type(definitions).__name__}",
                path="calibrations.definitions",
                fix="map each definition's name to its Pulse MLIR text",
            )
        )
        return None
    texts: dict[str, str] = {}
    for name, text in definitions.items():
        path = f"calibrations.definitions.{name}"
        if not isinstance(name, str) or _NAME.fullmatch(name) is None:
            problems.append(
                Problem(
                    "is not a name of a definition",
                    path=path,
                    value=name,
                    fix="a letter or _, then letters, digits, _, $ and .",
                )
            )
            continue
        if isinstance(text, str):
            # Lines end at "\n" alone: MLIR reads any other line separator
            # (U+2028, a form feed, ...) as a character of a comment or string.
            lines = text.split("\n")
        elif isinstance(text, list) and all(isinstance(line, str) for line in text):
            lines = text
        else:
            problems.append(
                Problem(
                    "must be the definition's Pulse MLIR text, a string or a list of its "
                    f"lines, got {type(text).__name__}",
                    path=path,
                )
            )
            continue
        texts[name] = "\n".join(lines)
    if len(problems) > found:
        return None
    from ._native import _cudaq_pulse_native as native

    for name, why in native.check_definitions(texts, clock_ghz).items():
        if why:
            problems.append(Problem(why, path=f"calibrations.definitions.{name}"))
    return None if len(problems) > found else texts


def attach(system: QuantumSystem, definitions: Mapping[str, str]) -> QuantumSystem:
    """*system*, just made and not shared yet, as the quantum system of a
    system file that holds *definitions*: its ``mlir_definitions``, and
    equal only to a system with the same."""
    kept = dict(sorted(definitions.items()))
    # Read first: a variant makes its identity when it is first read.
    identity = system._identity
    system.__class__ = _WithDefinitions
    system.__dict__["_mlir_definitions"] = MappingProxyType(kept)
    system.__dict__["_identity"] = (identity, tuple(kept.items()))
    system.__dict__["_definitions_key"] = tuple(kept.items())
    return system


def replaced(
    system: QuantumSystem, definitions: Mapping[str, Any], changes: dict[str, Any]
) -> QuantumSystem:
    """``system.replace(mlir_definitions=definitions, **changes)``: the
    variant *changes* make (*system* itself, copied, without them) with
    *definitions*, each a kernel lowered on the variant or a text, each
    checked as a system file's block is read, against the variant's program
    clock; none, a system without the block."""
    from ._errors import InvalidTypeError, InvalidValueError, QuantumSystemDefinitionError, _count

    if not isinstance(definitions, Mapping):
        raise InvalidTypeError(
            "QuantumSystem.replace(): mlir_definitions must be a mapping of each "
            "definition's name to its kernel or its Pulse MLIR text, got "
            f"{type(definitions).__name__}"
        )
    if changes:
        made = QuantumSystem.replace(system, **changes)
    elif system._drift:
        raise InvalidValueError(
            "QuantumSystem.replace(): a quantum system at a drift age takes no "
            "mlir_definitions; give them to the quantum system it drifts from, "
            "and drift that one"
        )
    else:
        made = _copy(system)
    if not definitions:
        return made
    from .kernel._kernel import Kernel

    problems: list[Problem] = []
    given = dict(definitions)
    for name, value in given.items():
        if isinstance(value, Kernel) and isinstance(name, str) and _NAME.fullmatch(name):
            given[name] = of_kernel(value, name, made, problems)
    lowered = len(problems)
    texts = read(
        {"format": FORMAT, "definitions": {n: v for n, v in given.items() if v is not None}},
        made.clock_ghz,
        problems,
    )
    if texts is None or lowered:
        raise QuantumSystemDefinitionError(
            f"QuantumSystem.replace(): {_count(len(problems), 'problem')} in mlir_definitions",
            problems=problems,
        )
    return attach(made, texts)


def of_kernel(kernel: Any, name: str, system: QuantumSystem, problems: list[Problem]) -> str | None:
    """The text of the definition *name* that *kernel* makes on *system*:
    each ``float`` parameter an ``f64`` argument and each ``Qudit`` a qudit,
    in order, its schedule as it compiles, and the measurements it returns
    the function's results; or ``None`` with a ``Problem`` added to
    *problems*."""
    from ._errors import Problem

    found = _lowered(kernel, name, system)
    if isinstance(found, str):
        # A file's lines end at "\n": the printed module's last one ends none.
        return found.removesuffix("\n")
    message, fix = found
    problems.append(
        Problem(
            f"is the kernel {kernel.__name__}(), which {message}",
            path=f"calibrations.definitions.{name}",
            fix=fix,
        )
    )
    return None


# Set while a definition kernel compiles: get_coupling_line of a qudit a
# call binds is checked by the call, which binds it (kernel/_coupling.py).
DEFINING: ContextVar[bool] = ContextVar("defining", default=False)


def _is_int(annotation: Any) -> bool:
    return annotation is int or annotation == "int"


# Per kernel kept as a definition, its copies by the lengths traced as
# values (_apart): each keeps its specializations, so a replace() of the
# same kernel again finds its definition compiled.
_COPIES: weakref.WeakKeyDictionary[Any, dict[tuple[tuple[str, ...], bool], Any]] = (
    weakref.WeakKeyDictionary()
)


def _apart(kernel: Any, lengths: tuple[str, ...] = (), unfused: bool = False) -> Any:
    """*kernel*'s function as a kernel of its own, its compiles kept apart
    from *kernel*'s (they skip a check a call makes); the parameters
    *lengths* annotated ``float``, so that they trace as values. With
    *unfused*, compiled without ``fuse_pulses``: a kernel with lengths is
    compiled at its lengths and with them as values, and the two must
    place the same operations, which fusing back-to-back drives of
    constant lengths would make differ. Made once per kernel and lengths."""
    copies = _COPIES.get(kernel)
    if copies is None:
        copies = _COPIES[kernel] = {}
    made = copies.get((lengths, unfused))
    if made is not None:
        return made
    import dataclasses
    import types

    from .compiler import Pass
    from .kernel._kernel import Kernel

    fn = kernel.__wrapped__
    copy = types.FunctionType(
        fn.__code__, fn.__globals__, fn.__name__, fn.__defaults__, fn.__closure__
    )
    copy.__qualname__ = fn.__qualname__
    copy.__module__ = fn.__module__
    copy.__kwdefaults__ = fn.__kwdefaults__
    annotations = dict(fn.__annotations__)
    for length in lengths:
        annotations[length] = float
    copy.__annotations__ = annotations
    made = Kernel(copy)
    if unfused:
        options = made._dispatch.options
        made._dispatch.options = dataclasses.replace(
            options, passes=tuple(p for p in options.passes if p is not Pass.FUSE_PULSES)
        )
    copies[(lengths, unfused)] = made
    return made


def _lowered(kernel: Any, name: str, system: QuantumSystem) -> str | tuple[str, str]:
    """``of_kernel``'s text, or what is wrong with *kernel* and its fix."""
    import inspect
    import warnings

    from ._errors import PulseError, _SpecializationWarning
    from ._native import _cudaq_pulse_native as native
    from .kernel._kernel import _FLOAT, _QUDIT

    annotate = "annotate each qudit parameter Qudit, each value float and each length int"
    as_numbers = (
        "write the Python control flow of a definition with numbers; its float values go "
        "to the waveforms, and its int lengths to the lengths of waveforms and waits"
    )
    names, kinds = kernel._names, kernel._kinds
    parameters = inspect.signature(kernel.__wrapped__).parameters
    lengths = tuple(
        n for i, n in enumerate(names) if i not in kinds and _is_int(parameters[n].annotation)
    )
    others = [n for i, n in enumerate(names) if kinds.get(i) not in (_FLOAT, _QUDIT)]
    others = [n for n in others if n not in lengths]
    if others:
        taken = ", ".join(map(repr, others))
        return f"takes {taken}; a definition takes qudits, float values and int lengths", annotate
    for n in lengths:
        default = parameters[n].default
        if default is inspect.Parameter.empty:
            said = "with no default"
        elif default.__class__ is not int:
            said = f"with the default {default!r}, which is not an int"
        elif default < 1:
            said = f"with the default {default}, below 1 cycle"
        else:
            continue
        return (
            f"takes the length {n!r} {said}; a definition is written and timed at the "
            "default of each length, a whole number of cycles from 1, and a call that "
            "gives other lengths runs it timed for them",
            f"give it the length it is written at, as {n}: int = 40",
        )
    count = sum(kind == _QUDIT for kind in kinds.values())
    if not count:
        return "takes no qudit; a definition is a function of the qudits it acts on", annotate
    if count > len(system.qudits):
        return f"takes {count} qudits, and the quantum system has {len(system.qudits)}", ""

    def stand_ins(made: Any, as_float: bool) -> tuple[Any, ...]:
        qudits = iter(system.qudits)
        values: list[Any] = []
        for i, n in enumerate(names):
            if n in lengths:
                default = parameters[n].default
                values.append(float(default) if as_float else default)
            elif made._kinds[i] == _QUDIT:
                values.append(next(qudits))
            else:
                values.append(0.0)
        return tuple(values)

    def traced_with(made: Any) -> str:
        # Values tracing made static: their numbers would be kept.
        static = [made._names[i] for i in made._split[0] if made._kinds.get(i) == _FLOAT]
        return ", ".join(map(repr, static))

    # Compiled apart, with the lengths as values: a definition of them; and,
    # with lengths, again at their defaults, which times it.
    made = _apart(kernel, lengths, bool(lengths))
    timed = _apart(kernel, (), True) if lengths else None
    failed = None
    entry = None
    timed_text = ""
    defining = DEFINING.set(True)
    try:
        with warnings.catch_warnings():
            # A value the trace needs is refused below, in place of the
            # warning that the kernel compiles again for each of its values.
            warnings.simplefilter("ignore", _SpecializationWarning)
            try:
                entry = made._dispatch.lookup(stand_ins(made, True))
                if timed is not None and not traced_with(made):
                    timed_text = timed._dispatch.lookup(stand_ins(timed, False)).lowered.mlir()
            except PulseError as error:
                failed = error
    finally:
        DEFINING.reset(defining)
    if traced_with(made):
        needed = [n for n in names if n in lengths and repr(n) in traced_with(made).split(", ")]
        if needed and len(needed) == len(traced_with(made).split(", ")):
            # Only lengths: computed with what a length cannot be.
            return (
                f"needs the length {needed[0]!r} while it traces: a definition computes "
                "a length from its int lengths with +, - and * (not //, % or /, and no "
                "Python control flow on it)",
                f"give the length it computes as an int length of its own, as "
                f"half: int = {max(parameters[needed[0]].default // 2, 1)}",
            )
        return f"needs {traced_with(made)} while it traces", as_numbers
    if failed is not None or entry is None:
        return f"does not compile: {failed}", ""
    returned = _readouts(entry.returns)
    if returned is None:
        return (
            "returns something other than measurements; a definition returns nothing, "
            "the measurement of a readout, or a tuple of them",
            "",
        )
    module = entry.lowered.mlir()
    if not lengths and "#pulse.schedule_state<timed>" not in module:
        # Scheduled with each call's lengths: a float value sets one.
        return (
            "sets a length with a float value, so it is not timed where it compiles",
            "annotate each length int, with the length it is written at as its default",
        )
    try:
        if lengths:
            # Each length's place among the function's float arguments,
            # which come first.
            places = [i for i in made._split[1] if made._kinds[i] == _FLOAT]
            text: str = native.definition_of_kernel(
                module,
                name,
                returned,
                timed_text,
                [places.index(names.index(n)) for n in lengths],
                {n: parameters[n].default for n in lengths},
            )
        else:
            text = native.definition_of_kernel(module, name, returned)
    except ValueError as error:
        return f"makes no definition: {error}", ""
    return text


def _readouts(returns: Any) -> list[int] | None:
    """The numbers of the readouts whose measurements *returns*, what a
    kernel returns as its program describes it, holds in order; ``None``
    where it holds anything else."""
    from .kernel._kernel import _Measured, _Sequence

    if returns is None:
        return []
    if isinstance(returns, _Measured):
        return [returns.readout]
    if (
        isinstance(returns, _Sequence)
        and returns.kind in (tuple, list)
        and all(isinstance(item, _Measured) for item in returns.items)
    ):
        return [item.readout for item in returns.items]
    return None


def _inputs(system: QuantumSystem) -> tuple[dict[str, Any], dict[str, Any]]:
    """The inputs of the constructor that builds *system* again, and the
    attributes they do not set, which ``as_dict`` writes."""
    inputs: dict[str, Any] = {
        "name": system.name,
        "layout": system.layout,
        "source": system.source,
        "calibration": system.calibration,
        "control_system": system.control_system,
    }
    if system.control_system is not None:
        inputs["clock_ghz"] = system.clock_ghz
    return inputs, {"_spec": system._spec, "_base_target": system._base_target}


def _copy(system: QuantumSystem) -> QuantumSystem:
    """*system* built again, without its definitions: its own qudit handles,
    equal to *system* without the block."""
    inputs, state = _inputs(system)
    return _rebuilt(system._description, inputs, state, None)


def lines_of(carriers: tuple[int, ...], machine: Any) -> list[tuple[bool, bool]]:
    """Per carrier of *carriers*, the qudits of a loaded entry in order,
    whether the control system of *machine* has a drive line and a readout
    line for it; empty where it plays every line. ``load`` resolves the
    calls of the definitions with them (the extension's ``read_module``):
    the callee step makes each definition's callee for those lines."""
    from ._system import _one_controller

    system = machine._system
    if machine.controller is not None:
        system = _one_controller(machine.controller)
    if system is None or system._plays_everything:
        return []
    owners = system._line_owners
    return [(("drive", c) in owners, ("readout", c) in owners) for c in carriers]


class _WithDefinitions(QuantumSystem):
    """A quantum system whose system file holds a ``"calibrations"`` block."""

    _mlir_definitions: Mapping[str, str]

    @property
    def mlir_definitions(self) -> Mapping[str, str]:
        return self._mlir_definitions

    def as_dict(self) -> dict[str, Any]:
        data = QuantumSystem.as_dict(self)
        if data["format"] != "cudaq-pulse.system/3":
            data["format"] = SYSTEM_FORMAT
        data["calibrations"] = {
            "format": FORMAT,
            "definitions": {
                name: text.split("\n") for name, text in self._mlir_definitions.items()
            },
        }
        return data

    def replace(
        self, *, mlir_definitions: Mapping[str, str | Kernel[...]] | None = None, **changes: Any
    ) -> QuantumSystem:
        if mlir_definitions is not None:
            return replaced(self, mlir_definitions, changes)
        made = QuantumSystem.replace(self, **changes)
        if made.clock_ghz != self.clock_ghz:
            # The definitions count in the program clock: checked again in
            # the new one, as a file of the variant would be read.
            from ._errors import QuantumSystemDefinitionError

            problems: list[Problem] = []
            block = {"format": FORMAT, "definitions": dict(self._mlir_definitions)}
            if read(block, made.clock_ghz, problems) is None:
                raise QuantumSystemDefinitionError(
                    f"QuantumSystem.replace(): the program clock {made.clock_ghz:g} GHz does "
                    "not fit the system's calibration definitions",
                    problems=problems,
                )
        return attach(made, self._mlir_definitions)

    def __reduce__(self) -> tuple[Any, ...]:
        # As QuantumSystem's, without its table of the systems unpickled by
        # their key, which leaves the definitions out.
        inputs, state = _inputs(self)
        return (_rebuilt, (self._description, inputs, state, dict(self._mlir_definitions)))


def _rebuilt(
    target: Any,
    inputs: dict[str, Any],
    state: dict[str, Any],
    definitions: dict[str, str] | None,
) -> QuantumSystem:
    made = QuantumSystem(target, **inputs)
    vars(made).update(state)
    return made if definitions is None else attach(made, definitions)
