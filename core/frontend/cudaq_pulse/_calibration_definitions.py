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
from collections.abc import Mapping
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


def _lowered(kernel: Any, name: str, system: QuantumSystem) -> str | tuple[str, str]:
    """``of_kernel``'s text, or what is wrong with *kernel* and its fix."""
    import warnings

    from ._errors import PulseError, _SpecializationWarning
    from ._native import _cudaq_pulse_native as native
    from .kernel._kernel import _FLOAT, _QUDIT

    def traced_with() -> str:
        # Float parameters tracing made static: their values would be kept.
        static = [kernel._names[i] for i in kernel._split[0] if kernel._kinds.get(i) == _FLOAT]
        return ", ".join(map(repr, static))

    annotate = "annotate each qudit parameter Qudit and each value float"
    as_numbers = (
        "write the lengths and the Python control flow of a definition with numbers; "
        "its float values go to the waveforms"
    )
    names, kinds = kernel._names, kernel._kinds
    others = [n for i, n in enumerate(names) if kinds.get(i) not in (_FLOAT, _QUDIT)]
    if others:
        taken = ", ".join(map(repr, others))
        return f"takes {taken}; a definition takes qudits and float values", annotate
    if traced_with():
        return f"needs {traced_with()} while it traces", as_numbers
    count = sum(kind == _QUDIT for kind in kinds.values())
    if not count:
        return "takes no qudit; a definition is a function of the qudits it acts on", annotate
    if count > len(system.qudits):
        return f"takes {count} qudits, and the quantum system has {len(system.qudits)}", ""
    stand_ins = iter(system.qudits)
    values = tuple(0.0 if kinds[i] == _FLOAT else next(stand_ins) for i in range(len(names)))
    failed = None
    with warnings.catch_warnings():
        # A float the trace needs is refused below, in place of the warning
        # that the kernel compiles again for each of its values.
        warnings.simplefilter("ignore", _SpecializationWarning)
        try:
            entry = kernel._dispatch.lookup(values)
        except PulseError as error:
            failed = error
    if traced_with():
        return f"needs {traced_with()} while it traces", as_numbers
    if failed is not None:
        return f"does not compile: {failed}", ""
    returned = _readouts(entry.returns)
    if returned is None:
        return (
            "returns something other than measurements; a definition returns nothing, "
            "the measurement of a readout, or a tuple of them",
            "",
        )
    try:
        text: str = native.definition_of_kernel(entry.lowered.mlir(), name, returned)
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
