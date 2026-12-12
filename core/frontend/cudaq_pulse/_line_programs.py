# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""What one line of a controller holds of a program, and what its
conditional operations may read.

- The instructions a line holds (``Controller.max_line_instructions`` by the
  line's role, or the line's own ``max_instructions``): an instrument keeps a
  program's instructions per output, so a line holds at most so many.
- The readout lines a drive line takes feedback from
  (``DriveLine(..., feedback_from=[...])``): an operation on it in a measured
  branch may read only readouts made on those lines.
- The readouts one decision reads (``Controller.max_condition_readouts``): an
  operation inside nested measured branches depends on each of their
  readouts, and the controller decides on at most so many.

A line that states one of its own is of a class of its own, made here; only
a process that states one loads this module, and only a control system that
states one is checked against them (``Controller._programs``).

How a line's instructions are counted: by the controller's backend, where it
names one (``Controller.backend``) that is installed and has
``count_instructions(program)``, given ``export_to_controller()`` of the
program (of that controller's part on a control system of several), which
returns instructions by the program's line index (the entries of a shared
line add up); else by cudaq-pulse, as ``max_instructions`` counts a
controller's: each drive, readout, wait and tone change listed apart from a
drive on the line, and each sync once on every line it names, every
execution, or a rolled loop's body once on a controller that runs loops.
"""

from __future__ import annotations

import numbers
from collections.abc import Iterable, Mapping, Sequence
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

from ._errors import InvalidTypeError, InvalidValueError

if TYPE_CHECKING:
    from ._system import Controller, ControlSystem
    from .compiler import ScheduledKernel

# The roles a line has, which max_line_instructions is keyed by.
ROLES = ("drive", "readout", "coupling")
# The keywords a line states them by.
NAMES = ("max_instructions", "feedback_from")


def _count(value: Any, owner: str) -> int:
    if isinstance(value, bool) or not isinstance(value, numbers.Integral) or value < 1:
        raise InvalidValueError(f"{owner} must be a positive int, got {value!r}")
    return int(value)


def stated(controller: Controller) -> None:
    """*controller*'s own limits, checked (``Controller.__post_init__``):
    ``max_line_instructions`` as a read-only mapping by role, and
    ``max_condition_readouts``; it is then checked against them, and against
    those its lines state (``Controller._programs``)."""
    given = controller.max_line_instructions
    if not isinstance(given, Mapping):
        raise InvalidTypeError(
            "Controller.max_line_instructions maps a line's role ('drive', 'readout', "
            f"'coupling') to the instructions one such line holds, got {given!r}"
        )
    limits = {}
    for role, value in given.items():
        if role not in ROLES:
            raise InvalidValueError(
                f"Controller.max_line_instructions has an unknown role {role!r}; the roles "
                f"are {', '.join(ROLES)}"
            )
        limits[str(role)] = _count(value, f"Controller.max_line_instructions[{role!r}]")
    object.__setattr__(controller, "max_line_instructions", MappingProxyType(limits))
    most = controller.max_condition_readouts
    if most is not None:
        object.__setattr__(
            controller, "max_condition_readouts", _count(most, "Controller.max_condition_readouts")
        )
    if (
        limits
        or most is not None
        or any(isinstance(line, _Programmed) for line in _lines(controller))
    ):
        object.__setattr__(controller, "_programs", True)


def _lines(controller: Controller) -> tuple[Any, ...]:
    return (*controller.drive_lines, *controller.readout_lines)


# ── Lines that state their own ──────────────────────────────────────────────

# By line class, the class of its lines that state one of these.
_CLASSES: dict[type, type] = {}


class _Programmed(tuple[Any, ...]):
    """What a line that states ``max_instructions`` or ``feedback_from``
    adds to its class: the two, kept beside its items (``_programs``), and
    in its equality, hash, repr, pickle and system file data. ``_inner`` is
    the class of the same line without them."""

    __slots__ = ()
    _inner: type

    @property
    def max_instructions(self) -> int | None:
        most: int | None = self.__dict__["_programs"][0]
        return most

    @property
    def feedback_from(self) -> tuple[str | int, ...] | None:
        sources: tuple[str | int, ...] | None = self.__dict__["_programs"][1]
        return sources

    def _without(self) -> Any:
        """The line without them."""
        inner: Any = tuple.__new__(self._inner, tuple(self))
        held = {k: v for k, v in self.__dict__.items() if k != "_programs"}
        if held:
            inner.__dict__.update(held)
        return inner

    def __eq__(self, other: object) -> bool:
        if other.__class__ is not self.__class__:
            return NotImplemented
        assert isinstance(other, _Programmed)
        return bool(
            self.__dict__["_programs"] == other.__dict__["_programs"]
            and self._without() == other._without()
        )

    def __ne__(self, other: object) -> bool:
        equal = self.__eq__(other)
        return equal if equal is NotImplemented else not equal

    def __hash__(self) -> int:
        return hash((hash(self._without()), self.__dict__["_programs"]))

    def __repr__(self) -> str:
        most, sources = self.__dict__["_programs"]
        text = repr(self._without())[:-1]
        if most is not None:
            text += f", max_instructions={most!r}"
        if sources is not None:
            text += f", feedback_from={list(sources)!r}"
        return text + ")"

    def __reduce__(self) -> tuple[Any, ...]:
        return (programmed, (self._without(), *self.__dict__["_programs"]))

    def _undelayed(self) -> Any:
        return programmed(self._without()._undelayed(), *self.__dict__["_programs"])

    def _data(self) -> Any:
        """The line as the controller exports list it: without them, which
        a system file alone holds (``_file_data``)."""
        return self._without()._data()

    def _file_data(self) -> dict[str, Any]:
        inner = self._without()
        written = getattr(inner, "_file_data", None)
        data = inner._data() if written is None else written()
        data = dict(data) if isinstance(data, dict) else {"qudit": data}
        most, sources = self.__dict__["_programs"]
        if most is not None:
            data["max_instructions"] = most
        if sources is not None:
            data["feedback_from"] = list(sources)
        return data


def programmed(line: Any, max_instructions: Any, feedback_from: Any) -> Any:
    """*line* (made with every other keyword it was given) stating the
    instructions it holds and the readout lines it takes feedback from
    (``None``: its controller's, and any)."""
    owner = "DriveLine" if line._role == "drive" else "ReadoutLine"
    most = (
        None if max_instructions is None else _count(max_instructions, f"{owner}.max_instructions")
    )
    sources = None
    if feedback_from is not None:
        if line._role != "drive":
            raise InvalidValueError(
                "ReadoutLine states no feedback_from: a drive line (DriveLine) says which "
                "readout lines its measured branches may read"
            )
        if isinstance(feedback_from, (str, bytes)) or not isinstance(feedback_from, Iterable):
            raise InvalidTypeError(
                "DriveLine.feedback_from is a list of readout lines, each its name or a "
                f"qudit it reads out, got {feedback_from!r}"
            )
        found: list[str | int] = []
        for item in feedback_from:
            if isinstance(item, str):
                found.append(item)
            elif (
                isinstance(item, numbers.Integral) and not isinstance(item, bool) and int(item) >= 0
            ):
                found.append(int(item))
            else:
                raise InvalidTypeError(
                    "DriveLine.feedback_from names a readout line by its name or by a qudit "
                    f"it reads out (a carrier index), got {item!r}"
                )
        sources = tuple(dict.fromkeys(found))
    if isinstance(line, _Programmed):
        line = line._without()
    if most is None and sources is None:
        return line
    base = type(line)
    cls = _CLASSES.get(base)
    if cls is None:
        cls = type(
            base.__name__,
            (_Programmed, base),
            {"__module__": base.__module__, "__qualname__": base.__qualname__, "_inner": base},
        )
        _CLASSES[base] = cls
        from . import _system

        _system._PROGRAMMED.add(cls)
        for registry in (_system._LIMITED, _system._REACHING):
            if base in registry:
                registry.add(cls)
    made: Any = tuple.__new__(cls, tuple(line))
    held = getattr(line, "__dict__", None)
    if held:
        made.__dict__.update(held)
    made.__dict__["_programs"] = (most, sources)
    return made


def file_data(controller: Controller, data: dict[str, Any]) -> None:
    """*data*, ``controller.as_dict()``, with these limits: the controller's
    own and those its lines state."""
    if controller.max_line_instructions:
        data["max_line_instructions"] = dict(controller.max_line_instructions)
    if controller.max_condition_readouts is not None:
        data["max_condition_readouts"] = controller.max_condition_readouts
    for name in ("drive_lines", "readout_lines"):
        lines: Sequence[Any] = getattr(controller, name)
        if any(isinstance(line, _Programmed) for line in lines):
            data[name] = [
                line._file_data() if hasattr(line, "_file_data") else line._data() for line in lines
            ]


# ── The check ────────────────────────────────────────────────────────────────


def _physical(controller: Controller, role: str, qudit: Any) -> Any:
    """The line of *controller* that plays the program's line of *role* and
    *qudit* (a shared line's tones are one line), or ``None``."""
    if role == "coupling":
        wanted = set(qudit) if isinstance(qudit, (tuple, list)) else {qudit}
        for line in getattr(controller, "coupling_lines", ()):
            if set(line.qudits) == wanted:
                return line
        return None
    lines: Sequence[Any] = controller.drive_lines if role == "drive" else controller.readout_lines
    own = None
    for line in lines:
        if qudit in line.qudits:
            # The qudit's own line (not a named one) where it has several.
            if getattr(line, "name", None) is None:
                return line
            own = line if own is None else own
    return own


def _line_text(role: str, line: Any) -> str:
    name = getattr(line, "name", None)
    if name is not None:
        return f"{role} line {name!r}"
    qudits = getattr(line, "qudits", None)
    if qudits is None:
        return f"{role} line"
    if len(qudits) == 1:
        return f"{role} line of qudit {qudits[0]}"
    return f"{role} line of qudits {', '.join(map(str, qudits))}"


def _limit_of(controller: Controller, role: str, line: Any) -> int | None:
    own = getattr(line, "max_instructions", None)
    if own is not None:
        return int(own)
    most = controller.max_line_instructions.get(role)
    return None if most is None else int(most)


def _backend_counts(
    lowered: ScheduledKernel, controller: Controller, index: int | None
) -> tuple[Mapping[int, int] | None, list[Mapping[str, Any]], str | None]:
    """The instructions by line that *controller*'s backend counts, with
    the export's lines; ``None`` where it names none, or one not installed
    or without ``count_instructions`` (the third: why, for the words)."""
    name = controller.backend
    if name is None:
        return None, [], None
    from . import backends

    try:
        backend = backends.get(name)
    except backends.BackendError:
        return None, [], f"backend {name!r} is not installed"
    counter = getattr(backend, "count_instructions", None)
    if counter is None:
        return None, [], None
    program = lowered.export_to_controller(controller=index)
    counted = counter(program)
    if not isinstance(counted, Mapping):
        raise InvalidTypeError(
            f"backend {name!r}: count_instructions() returns the instructions by line index, "
            f"got {type(counted).__name__}"
        )
    return counted, list(program["lines"]), None


def _export_physical(controller: Controller, entry: Mapping[str, Any]) -> Any:
    role = entry["role"]
    qudits = entry.get("qudits")
    qudit = entry.get("qudit") if qudits is None else qudits[0]
    if role == "coupling":
        qudit = tuple(qudits) if qudits is not None else qudit
    return _physical(controller, role, qudit)


def stating(
    limits: Controller | None, system: ControlSystem | None
) -> list[tuple[int, Controller]]:
    """The controllers checked for these limits, each with its index: of
    *system* when it has several, else *limits* (or the system's one)."""
    if system is not None and len(system.controllers) > 1 and not system._one_box:
        return [(k, c) for k, c in enumerate(system.controllers) if c._programs]
    one = limits
    if one is None and system is not None and len(system.controllers) == 1:
        one = system.controllers[0]
    return [] if one is None or not one._programs else [(0, one)]


def _context(
    lowered: ScheduledKernel,
    controllers: Sequence[tuple[int, Controller]],
    system: ControlSystem | None,
) -> tuple[Any, ...]:
    from .controller import _line_counts

    lines, counts, flat = _line_counts(lowered)
    several = system is not None and not system._one_box and len(system.controllers) > 1
    owners: Sequence[int | None]
    if several:
        assert system is not None
        owners = system._owners(lines)[0]
    else:
        owners = [controllers[0][0] if controllers else 0] * len(lines)
    return lines, counts, flat, owners, several


def instruction_violations(
    lowered: ScheduledKernel,
    controllers: Sequence[tuple[int, Controller]],
    system: ControlSystem | None,
) -> list[str]:
    """The lines of *controllers* (each with its index in *system*) past
    the instructions they hold in *lowered*."""
    from ._system import _label

    lines, counts, _, owners, several = _context(lowered, controllers, system)
    found: list[str] = []
    for index, controller in controllers:
        where = f"{_label(index, controller)}: " if several else ""
        found.extend(
            where + text
            for text in _instruction_texts(
                lowered, controller, index if several else None, lines, counts, owners, index
            )
        )
    return found


def violations(
    lowered: ScheduledKernel,
    controllers: Sequence[tuple[int, Controller]],
    system: ControlSystem | None,
) -> list[str]:
    """The violations of *controllers* (each with its index in *system*) by
    *lowered*: the instructions on each line (``max_line_instructions``,
    a line's ``max_instructions``), the readout lines a drive line takes
    feedback from (``feedback_from``) and the readouts one decision reads
    (``max_condition_readouts``)."""
    from ._system import _label

    lines, counts, flat, owners, several = _context(lowered, controllers, system)
    found: list[str] = []
    for index, controller in controllers:
        where = f"{_label(index, controller)}: " if several else ""
        found.extend(
            where + text
            for text in _instruction_texts(
                lowered, controller, index if several else None, lines, counts, owners, index
            )
        )
        found.extend(
            where + text for text in _feedback_texts(controller, lines, flat, owners, index, system)
        )
    return found


def _per_line(
    controller: Controller,
    lines: Sequence[Mapping[str, Any]],
    counts: Mapping[int, list[Any]],
    owners: Sequence[int | None],
    index: int,
) -> dict[int, list[Any]]:
    """By line of *controller* (its identity), its own count: ``[role,
    line, total, held, rounds by loop]``, a shared line's tones together."""
    per: dict[int, list[Any]] = {}
    for k, line in enumerate(lines):
        if owners[k] != index or k not in counts:
            continue
        physical = _physical(controller, line["role"], line["qudit"])
        if physical is None:
            continue
        row = per.setdefault(id(physical), [line["role"], physical, 0, 0, {}])
        total, held, rounds = counts[k]
        row[2] += total
        row[3] += held
        for loop, (trips, each, start) in rounds.items():
            got = row[4].setdefault(loop, [trips, 0, start])
            got[1] += each
    return per


def least_programs(
    lowered: ScheduledKernel,
    controllers: Sequence[tuple[int, Controller]],
    system: ControlSystem | None,
) -> int:
    """The fewest programs *lowered* splits into: the most times a line's
    instructions fill what it holds, counted as its check counts them (by
    the controller's backend where it counts them)."""
    lines, counts, _, owners, several = _context(lowered, controllers, system)
    least = 1
    for index, controller in controllers:
        per = _per_line(controller, lines, counts, owners, index)
        if not any(
            _limit_of(controller, role, line) is not None for role, line, *_ in per.values()
        ):
            continue
        backend, export_lines, _ = _backend_counts(lowered, controller, index if several else None)
        counted = None if backend is None else _by_line(controller, backend, export_lines)
        for key, (role, physical, total, held, _) in per.items():
            most = _limit_of(controller, role, physical)
            if most is None:
                continue
            if counted is not None:
                n = counted.get(key, 0)
            else:
                n = held if controller._runs_loops else total
            least = max(least, -(-n // most))
    return least


def _by_line(
    controller: Controller, backend: Mapping[int, int], export_lines: Sequence[Mapping[str, Any]]
) -> dict[int, int]:
    """A backend's count by line index, by line of *controller* (its
    identity), a shared line's entries added up."""
    counted: dict[int, int] = {}
    for key, value in backend.items():
        if not 0 <= int(key) < len(export_lines):
            raise InvalidValueError(
                f"backend {controller.backend!r}: count_instructions() counts line {key}, "
                f"and the program has {len(export_lines)} lines"
            )
        physical = _export_physical(controller, export_lines[int(key)])
        if physical is not None:
            counted[id(physical)] = counted.get(id(physical), 0) + int(value)
    return counted


def _instruction_texts(
    lowered: ScheduledKernel,
    controller: Controller,
    export_index: int | None,
    lines: Sequence[Mapping[str, Any]],
    counts: Mapping[int, list[Any]],
    owners: Sequence[int | None],
    index: int,
) -> list[str]:
    """The lines of *controller* past the instructions they hold."""
    if not controller.max_line_instructions and not any(
        getattr(line, "max_instructions", None) is not None for line in _lines(controller)
    ):
        return []
    runs_loops = controller._runs_loops
    per = _per_line(controller, lines, counts, owners, index)
    backend: Mapping[int, int] | None = None
    export_lines: list[Mapping[str, Any]] = []
    why: str | None = None
    if any(
        _limit_of(controller, role, physical) is not None for role, physical, *_ in per.values()
    ):
        backend, export_lines, why = _backend_counts(lowered, controller, export_index)
    counted = {} if backend is None else _by_line(controller, backend, export_lines)
    found = []
    for key, (role, physical, total, held, rounds) in per.items():
        most = _limit_of(controller, role, physical)
        if most is None:
            continue
        what = _line_text(role, physical)
        if backend is not None:
            n = counted.get(key, 0)
            if n > most:
                found.append(
                    f"{what}: {n} instructions, as backend {controller.backend!r} counts them; "
                    f"the line holds at most {most}"
                )
            continue
        by = "" if why is None else f" (counted by cudaq-pulse: {why})"
        if runs_loops:
            if held > most:
                found.append(
                    f"{what}: {held} instructions, a rolled loop's body counted once; the line "
                    f"holds at most {most}{by}"
                )
            continue
        if total <= most:
            continue
        text = f"{what}: {total} instructions; the line holds at most {most}{by}"
        if rounds:
            # The loop that gives the line most of its instructions.
            trips, each, _ = max(rounds.values(), key=lambda row: row[0] * row[1])
            fixed = total - trips * each
            if each > 0:
                fit = max(0, (most - fixed) // each)
                text += (
                    f". It does not support 'loop', so the loop of {trips} rounds is unrolled "
                    f"for it: {each} per round on this line; at most {fit} rounds fit"
                )
        found.append(text)
    return found


def _feedback_texts(
    controller: Controller,
    lines: Sequence[Mapping[str, Any]],
    flat: Sequence[Mapping[str, Any]],
    owners: Sequence[int | None],
    index: int,
    system: ControlSystem | None,
) -> list[str]:
    """The operations of *controller* that read readouts its lines may not
    take feedback from, or more readouts than it decides on."""
    most = controller.max_condition_readouts
    routed = any(
        getattr(line, "feedback_from", None) is not None for line in controller.drive_lines
    )
    if most is None and not routed:
        return []
    every = system.controllers if system is not None else (controller,)
    found = []
    for event in flat:
        conditions = event.get("conditions") or ()
        line = event.get("line")
        if not conditions or line is None or event["kind"] in ("submit", "answer"):
            continue
        if line >= len(lines) or owners[line] != index:
            continue
        refs = list(dict.fromkeys(ref for c in conditions for ref in c.get("readouts", ())))
        role = lines[line]["role"]
        at = event.get("start_cycles")
        what = f"the {event['kind']} on the {role} line of qudit {lines[line]['qudit']}" + (
            "" if at is None else f" at cycle {at}"
        )
        read = [lines[flat[ref]["line"]]["qudit"] for ref in refs]
        if most is not None and len(refs) > most:
            found.append(
                f"{what} depends on {len(refs)} readouts (qudits "
                f"{', '.join(map(str, read))}, in nested measured branches); the controller "
                f"decides on at most {most} (max_condition_readouts)"
            )
        if role != "drive":
            continue
        physical = _physical(controller, "drive", lines[line]["qudit"])
        sources = getattr(physical, "feedback_from", None)
        if sources is None:
            continue
        allowed = _sources(sources, every)
        for ref, qudit in zip(refs, read, strict=True):
            readout = None
            for other in every:
                readout = _physical(other, "readout", lines[flat[ref]["line"]]["qudit"])
                if readout is not None:
                    break
            if readout is None or id(readout) not in allowed:
                found.append(
                    f"{what} branches on the readout of qudit {qudit}"
                    + ("" if readout is None else f" on the {_line_text('readout', readout)}")
                    + "; the drive line takes feedback only from "
                    + (", ".join(map(repr, sources)) if sources else "no readout line")
                    + " (DriveLine.feedback_from)"
                )
    return found


def _sources(sources: Sequence[str | int], controllers: Sequence[Controller]) -> set[int]:
    """The ids of the readout lines *sources* names, by name or by a qudit
    they read out, among *controllers*' readout lines."""
    found = set()
    for source in sources:
        for controller in controllers:
            lines: Sequence[Any] = controller.readout_lines
            for line in lines:
                if (isinstance(source, str) and getattr(line, "name", None) == source) or (
                    not isinstance(source, str) and source in line.qudits
                ):
                    found.add(id(line))
    return found


def unknown_sources(controllers: Sequence[Controller]) -> list[str]:
    """The names in a drive line's ``feedback_from`` that no readout line
    of *controllers* has (a qudit no readout line reads out included)."""
    problems = []
    for index, controller in enumerate(controllers):
        for line in controller.drive_lines:
            sources = getattr(line, "feedback_from", None)
            for source in sources or ():
                if not _sources([source], controllers):
                    what = f"named {source!r}" if isinstance(source, str) else f"of qudit {source}"
                    problems.append(
                        f"controllers[{index}]: {line!r} takes feedback from a readout line "
                        f"{what}, and no controller has one"
                    )
    return problems
