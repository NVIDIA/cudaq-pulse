# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Lines with a name, and drive lines that hold what drives their qudits:
``DriveLine(0, name="ef", transition=(1, 2), amplitude_scale_rad_per_ns=0.08,
calibrations={pulse.gates.X: ...})``.

A kernel takes a named line with ``get_drive_line(q, line="ef")``, the
line's handle for qudit ``q``, or the whole line with
``get_drive_line(line="raman")``. Two lines of a role may reach one qudit
when each has a name, and a kernel then names the one it takes. A drive
line's transition is the one its tone is at, and the one its Rabi scale
and its calibrations are of. What the line states wins; each qudit's
``Drive`` and calibrations are the fallback.

The line keeps the items of the line it would be without them (``(qudit,
delay_ns)``, ``(qudits, max_concurrent_tones, delay_ns)`` or a broadcast
line's four), so everything that reads lines reads it as such a line. Only
a process that makes such a line loads this module, and only a control
system with one compiles through its model (``machine_model``): a line
that is the only one of its role on its qudit and states no transition or
Rabi scale is acquired as on any other system, and a program that takes
no other line is the program it is on such a system."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, cast

from . import _system
from ._errors import (
    CompilationError,
    InvalidTypeError,
    InvalidValueError,
    NotFoundError,
    UnsupportedError,
    _hide,
    _ranges,
)

# pytest leaves this module's lines out of a PulseError's traceback.
__tracebackhide__ = _hide

if TYPE_CHECKING:
    from ._errors import Problem
    from ._system import Controller, ControlSystem, _Line

# ── The line ────────────────────────────────────────────────────────────────

# By made class, the class of the line it would be without its extras; and
# by that class, the made one.
_BASES: dict[type, Any] = {}
_MADE: dict[type, type] = {}
# The keywords a line takes here, and those a readout line does not.
_KEYWORDS = ("name", "transition", "amplitude_scale_rad_per_ns", "calibrations")
_DRIVE_ONLY = ("amplitude_scale_rad_per_ns", "calibrations")


class _Extras:
    """Mixed into a line class made on first use: the line's name,
    transition, Rabi scale and calibrations (``_extras``), beside its
    items. It compares, hashes, pickles and writes itself with them."""

    __slots__ = ()
    _extras: tuple[str | None, tuple[int, int] | None, float | None, Any]

    @property
    def name(self: Any) -> str | None:
        return cast("str | None", self._extras[0])

    @property
    def transition(self: Any) -> tuple[int, int] | None:
        return cast("tuple[int, int] | None", self._extras[1])

    @property
    def amplitude_scale_rad_per_ns(self: Any) -> float | None:
        return cast("float | None", self._extras[2])

    def __eq__(self: Any, other: Any) -> bool:
        if other.__class__ is not self.__class__:
            return NotImplemented
        return tuple.__eq__(self, other) and self._extras == other._extras

    def __ne__(self: Any, other: object) -> bool:
        equal = self.__eq__(other)
        return equal if equal is NotImplemented else not equal

    def __hash__(self: Any) -> int:
        return hash((tuple.__hash__(self), self._extras))

    def __repr__(self: Any) -> str:
        text = _BASES[type(self)].__repr__(self)
        name, transition, scale, calibrations = self._extras
        said = ""
        if name is not None:
            said += f", name={name!r}"
        if transition is not None:
            said += f", transition={transition!r}"
        if scale is not None:
            said += f", amplitude_scale_rad_per_ns={scale!r}"
        if calibrations:
            from .quantum_systems.base import _by_gate

            said += f", calibrations={dict(_by_gate(calibrations))!r}"
        return f"{text[:-1]}{said})"

    def __reduce__(self: Any) -> tuple[Any, ...]:
        return (_rebuilt, (_BASES[type(self)], tuple(self), self._extras))

    def _undelayed(self: Any) -> Any:
        base = _BASES[type(self)]
        plain: Any = tuple.__new__(base, self)
        undelayed = tuple.__new__(base, (self[0], 0.0)) if len(self) == 2 else plain._undelayed()
        return _with(undelayed, self._extras)

    def _data(self: Any) -> dict[str, Any]:
        """The line as a system file holds it: as the line it would be,
        with its name, transition, Rabi scale and calibrations."""
        found = _BASES[type(self)]._data(self)
        data: dict[str, Any] = {"qudit": found} if found.__class__ is int else found
        name, transition, scale, calibrations = self._extras
        if name is not None:
            data["name"] = name
        if transition is not None:
            data["transition"] = list(transition)
        if scale is not None:
            data["amplitude_scale_rad_per_ns"] = scale
        if calibrations:
            from ._system import _calibration_data

            data["calibrations"] = _calibration_data(calibrations)
        return data


def _made(base: type) -> type:
    """The class of a *base* line with extras, made on first use."""
    found = _MADE.get(base)
    if found is None:
        # Named as the public class it is one of (a broadcast line's base is
        # private): the shared and dedicated reprs print the class name.
        public = base.__name__ if not base.__name__.startswith("_") else "DriveLine"
        found = _MADE[base] = type(public, (_Extras, base), {"__module__": base.__module__})
        _BASES[found] = base
    return found


def _with(line: Any, extras: tuple[Any, ...]) -> Any:
    made: Any = tuple.__new__(_made(line.__class__), line)
    made._extras = extras
    return made


def _rebuilt(base: type, items: tuple[Any, ...], extras: tuple[Any, ...]) -> Any:
    """A pickled line with extras, as it was."""
    _first_use()
    return _with(tuple.__new__(base, items), extras)


def _first_use() -> None:
    """Once per process, at the first line with extras: control systems
    look for such lines from now on (``_Line._named``), and the
    controller export gives a line with a transition of its own the
    frequency of its tone (``_export``)."""
    if _system._Line._named:
        return
    from . import controller

    _system._Line._named = True
    controller.export = _exporting(controller.export)  # type: ignore[method-assign]


def _exporting(export: Any) -> Any:
    def exported(lowered: Any, *args: Any, **kwargs: Any) -> Any:
        program = export(lowered, *args, **kwargs)
        system = lowered.options.machine._system
        if system is not None and isinstance(system._machine, _NamedModel):
            _own_frequencies(program, lowered)
        return program

    exported.__doc__ = export.__doc__
    exported.__wrapped__ = export  # type: ignore[attr-defined]
    return exported


def _own_frequencies(program: dict[str, Any], lowered: Any) -> None:
    """Give each line of *program* whose acquisition states its own tone
    (a drive line with a transition of its own, a broadcast line of several
    over one set of qudits) the frequency it states, in place: the export
    gives a line its qudit's. An entry is matched to its acquisition by
    role, qudit and the line's number on the qudit, never by index alone: in
    format /2 a shared line is one entry for the acquisitions of all its
    qudits (``_shared_lines.structured``)."""
    system = lowered.options.machine._system
    module = lowered._concrete()
    # The module's drive and readout acquisitions, in the order the
    # exports number lines (line_frequencies and line_places skip coupling
    # lines).
    rows = [row for row in module.lines() if row[0] != "coupling"]
    found = module.line_frequencies()
    places = module.line_places()
    on = table(system).on
    # By acquisition, the frequency of the tone it states, where it states one.
    own: list[float | None] = []
    for index, (role, qudits) in enumerate(rows):
        hz = found[index] if index < len(found) else None
        place = places[index] if index < len(places) else 0
        specs = on.get((role, qudits[0])) if qudits else None
        spec = specs[place] if specs is not None and place < len(specs) else None
        states = spec is not None and (
            spec.broadcast or (role == "drive" and spec.transition is not None)
        )
        own.append(hz if states else None)
    if not any(hz is not None for hz in own):
        return
    from .controller import _STRUCTURED

    lines = program["lines"]
    if program.get("format") == _STRUCTURED:
        # Format /2: each acquisition's entry, as _shared_lines.structured
        # numbers them (a shared line once, in order of first use).
        from ._shared_lines import on_lines, physical

        shared = physical(system)
        handles = [(role, qudits[0] if qudits else -1) for role, qudits in rows]
        physical_of: list[Any] = (
            [None] * len(rows)
            if shared is None
            else on_lines(shared, handles, places if getattr(shared, "mixed", False) else None)
        )
        entry_of: dict[Any, int] = {}
        for index, (role, qudit) in enumerate(handles):
            line = physical_of[index]
            key = index if line is None else line
            if key not in entry_of:
                entry_of[key] = len(entry_of)
            hz = own[index]
            if hz is None or entry_of[key] >= len(lines):
                continue
            entry = lines[entry_of[key]]
            if entry.get("role") != role or qudit not in entry.get("qudits", ()):
                continue
            if entry.get("broadcast"):
                # Past the entry's own frequency, which is by qudit
                # (_broadcast_lines._Entry).
                dict.__setitem__(entry, "native_frequency_hz", hz)
            elif "native_frequencies_hz" in entry:
                at = entry["qudits"].index(qudit)
                entry["native_frequencies_hz"][at] = hz
        return
    # Format /1: one entry per acquisition, numbered as the module numbers them.
    for entry in lines:
        index = entry.get("line")
        if index is None or not 0 <= index < len(rows) or own[index] is None:
            continue
        role, qudits = rows[index]
        if entry.get("role") != role or entry.get("qudit", qudits[0]) != qudits[0]:
            continue
        if entry.get("broadcast"):
            dict.__setitem__(entry, "native_frequency_hz", own[index])
        elif "native_frequency_hz" in entry:
            entry["native_frequency_hz"] = own[index]


def line(
    cls: type[_Line],
    qudits: Any,
    delay_ns: Any,
    tones: Any,
    broadcast: Any,
    frequency_hz: Any,
    extras: dict[str, Any],
) -> Any:
    """``cls(qudits, ...)`` given any of a name, a transition, a Rabi scale
    or calibrations (*extras*), checked: the line, of a class made on first
    use, or without any of them (all ``None``) the plain line."""
    unknown = [key for key in extras if key not in _KEYWORDS]
    if unknown:
        raise InvalidTypeError(
            f"{cls.__name__}() got an unexpected keyword argument {unknown[0]!r}"
        )
    plain = cls(
        qudits,
        delay_ns,
        max_concurrent_tones=tones,
        broadcast=broadcast,
        frequency_hz=frequency_hz,
    )
    said = f"{cls.__name__}({list(plain.qudits) if len(plain) > 2 else plain[0]})"
    name = extras.get("name")
    if cls._role == "readout":
        given = [key for key in _DRIVE_ONLY if extras.get(key) is not None]
        if given:
            raise InvalidValueError(
                f"{said}: {given[0]}= is a drive line's; a ReadoutLine takes name= and transition="
            )
    if name is not None and (name.__class__ is not str or not name):
        raise InvalidTypeError(f"{said}.name is a non-empty str, got {name!r}")
    transition = extras.get("transition")
    if transition is not None:
        from .quantum_systems.base import _transition

        transition = tuple(_transition(transition))
    scale = extras.get("amplitude_scale_rad_per_ns")
    if scale is not None:
        if isinstance(scale, bool) or not isinstance(scale, (int, float)):
            raise InvalidTypeError(
                f"{said}.amplitude_scale_rad_per_ns is a number of rad/ns, got {scale!r}"
            )
        scale = float(scale)
        if not 0.0 < scale < math.inf:
            raise InvalidValueError(
                f"{said}.amplitude_scale_rad_per_ns is the Rabi rate in rad/ns of a pulse of "
                f"amplitude 1, a positive number; got {scale!r}"
            )
    calibrations = extras.get("calibrations")
    if calibrations is not None:
        calibrations = _checked_calibrations(calibrations, name, said, transition)
    found = (name, transition, scale, calibrations or None)
    if found == (None, None, None, None):
        return plain
    _first_use()
    return _with(plain, found)


def _checked_calibrations(given: Any, name: Any, said: str, transition: Any) -> Any:
    """*given*, a drive line's calibrations, checked: keyed as a qudit's
    are, a gate given alone being of the line's *transition*."""
    from .quantum_systems.base import (
        _DEFAULT_TRANSITION,
        _DRIVE_GATES,
        _calibration_key,
        _Calibrations,
        _calibrations,
    )

    owner = f"the drive line {name!r}" if name is not None else said
    checked = _calibrations(given, owner, _DRIVE_GATES)
    if transition is None or transition == _DEFAULT_TRANSITION:
        return checked
    return _Calibrations(
        {
            (_calibration_key(key, transition) if key.__class__ is str else key): value
            for key, value in checked.items()
        }
    )


def reached_by_named(lines: Sequence[_Line], cls: type[_Line]) -> bool:
    """Whether every qudit two of a controller's dedicated *lines* reach
    is reached by at most one line without a name (the qudit's own), each
    name given once."""
    seen: dict[int, list[_Line]] = {}
    for each in lines:
        seen.setdefault(each[0], []).append(each)
    names = [each.name for each in lines if each.name is not None]
    if len(set(names)) != len(names):
        return False
    return all(sum(each.name is None for each in found) <= 1 for found in seen.values())


# ── A control system with such lines ────────────────────────────────────────


class _Spec:
    """One line of a control system that has a line with extras: its role,
    name, qudits, its number on each qudit (its place among the lines of
    its role that reach the qudit, in the order the controllers list them),
    transition, Rabi scale and calibrations, and the label errors name it
    by."""

    __slots__ = (
        "line",
        "role",
        "name",
        "qudits",
        "numbers",
        "transition",
        "scale",
        "calibrations",
        "broadcast",
        "owner",
        "label",
    )

    def __init__(self, found: Any, owner: int, position: int) -> None:
        self.line = found
        self.role = found._role
        self.name = found.name
        self.qudits = found.qudits
        self.numbers: dict[int, int] = {}
        self.transition = found.transition
        self.scale = found.amplitude_scale_rad_per_ns
        self.calibrations = found._extras[3] if isinstance(found, _Extras) else None
        self.broadcast = len(found) > 3
        self.owner = owner
        self.label = (
            f"the {self.role} line {self.name!r}"
            if self.name is not None
            else f"the {self.role} line of qudits {_ranges(list(self.qudits))} "
            f"(controllers[{owner}].{self.role}_lines[{position}])"
        )

    def plain_on(self, qudit: int) -> bool:
        """Whether its acquisition on *qudit* is that of a line without
        extras: its first line there, no transition, no Rabi scale."""
        return self.numbers[qudit] == 0 and self.transition is None and self.scale is None


class _Table:
    """The lines of a control system with a line with extras: by role and
    name; by role and qudit, for each qudit a line with extras reaches or
    two lines reach, its lines in order; and the roles that have such
    qudits."""

    __slots__ = ("by_name", "on", "roles", "broadcast")

    def __init__(self, system: ControlSystem) -> None:
        self.by_name: dict[tuple[str, str], _Spec] = {}
        # Every broadcast line, in order.
        self.broadcast: list[_Spec] = []
        reach: dict[tuple[str, int], list[_Spec]] = {}
        lines: Any
        for owner, controller in enumerate(system.controllers):
            for role, lines in (
                ("drive", controller.drive_lines),
                ("readout", controller.readout_lines),
            ):
                for position, found in enumerate(lines):
                    spec = _Spec(found, owner, position)
                    if spec.broadcast:
                        self.broadcast.append(spec)
                    if spec.name is not None:
                        self.by_name.setdefault((role, spec.name), spec)
                    for qudit in spec.qudits:
                        at = reach.setdefault((role, qudit), [])
                        spec.numbers[qudit] = len(at)
                        at.append(spec)
        self.on = {
            key: specs
            for key, specs in reach.items()
            if len(specs) > 1 or isinstance(specs[0].line, _Extras)
        }
        self.roles = {role for role, _ in self.on}


def table(system: ControlSystem) -> _Table:
    """``_Table`` of *system*, made once."""
    cache = system.__dict__
    found: Any = cache.get("_named_lines")
    if found is None:
        found = _Table(system)
        object.__setattr__(system, "_named_lines", found)
    return cast("_Table", found)


def system_problems(
    system: ControlSystem, controllers: Sequence[Controller], model: Any
) -> tuple[list[Problem], Any]:
    """What is wrong with the lines of *system* that have extras, and the
    class of the model that compiles for it: *model*, or with such a line
    its ``machine_model``. Two lines of a role may reach a qudit when each
    has a name; they are on one controller, with one delay, and of two
    broadcast lines each reaches the same qudits (a qudit's controller and
    delay are kept by qudit). A name is given once per role."""
    from ._errors import Problem

    problems: list[Problem] = []
    names: dict[tuple[str, str], str] = {}
    reach: dict[tuple[str, int], list[tuple[str, Any, int]]] = {}
    extras = False
    lines: Any
    for index, controller in enumerate(controllers):
        for role, lines in (
            ("drive", controller.drive_lines),
            ("readout", controller.readout_lines),
        ):
            for position, found in enumerate(lines):
                path = f"controllers[{index}].{role}_lines[{position}]"
                if isinstance(found, _Extras):
                    extras = True
                name = found.name
                if name is not None:
                    first = names.setdefault((role, name), path)
                    if first != path:
                        problems.append(
                            Problem(
                                f"two {role} lines are named {name!r}, {first} and this one",
                                path=path,
                                value=name,
                                fix=f"give each {role} line its own name",
                            )
                        )
                for qudit in found.qudits:
                    reach.setdefault((role, qudit), []).append((path, found, index))
    if not extras:
        return problems, model
    for (role, qudit), reached in reach.items():
        if len(reached) < 2:
            continue
        path = reached[1][0]
        unnamed = [p for p, each, _ in reached if each.name is None]
        if len(unnamed) > 1:
            problems.append(
                Problem(
                    f"qudit {qudit} is reached by {len(unnamed)} {role} lines without a name, "
                    f"{unnamed[0]} and {unnamed[1]}; one may be the qudit's own, which "
                    f"get_{role}_line(q) takes, and a kernel takes the others by name",
                    path=unnamed[1],
                    value=qudit,
                    fix=f"name the others, as {reached[0][1].__class__.__name__}"
                    f"({qudit}, name='...'), and take them with get_{role}_line(q, line='...')",
                )
            )
        if len({index for _, _, index in reached}) > 1:
            problems.append(
                Problem(
                    f"qudit {qudit} is reached by {role} lines on two controllers; two lines of "
                    "one qudit on two controllers are not supported yet",
                    path=path,
                    value=qudit,
                    fix="put the lines of a qudit on one controller",
                )
            )
        if len({each.delay_ns for _, each, _ in reached}) > 1:
            problems.append(
                Problem(
                    f"the {role} lines of qudit {qudit} have different delays; lines of one qudit "
                    "with delays of their own are not supported yet",
                    path=path,
                    value=qudit,
                    fix="give the lines of a qudit one delay_ns",
                )
            )
        shared = [each for _, each, _ in reached if len(each) > 2]
        if len(shared) > 1 and (
            any(len(each) == 3 for each in shared) or len({each.qudits for each in shared}) > 1
        ):
            problems.append(
                Problem(
                    f"qudit {qudit} is reached by {len(shared)} {role} lines that reach other "
                    "qudits too; of such lines, only broadcast lines that reach the same qudits "
                    "may share a qudit yet",
                    path=path,
                    value=qudit,
                    fix="reach the same qudits with each broadcast line, or give the qudit "
                    "one line that reaches several",
                )
            )
    for index, controller in enumerate(controllers):
        for at, bus in enumerate(controller.update_buses):
            for role, qudit in bus._lines:
                if len(reach.get((role, qudit), ())) > 1:
                    problems.append(
                        Problem(
                            f"update bus {at} lists the {role} line of qudit {qudit}, which "
                            f"{len(reach[role, qudit])} {role} lines reach; a bus names a line "
                            "by its qudit, so a qudit with several lines of a role on a bus is "
                            "not supported yet",
                            path=f"controllers[{index}].update_buses[{at}]",
                            value=qudit,
                            fix=f"give qudit {qudit} one {role} line, or leave it off the bus",
                        )
                    )
    return problems, machine_model(model)


def crowded(lines: Sequence[Sequence[Any]], module: Any, machine: Any) -> set[int]:
    """The qudits that two or more drive lines of a program reach, from the
    *lines* of scheduled *module* (``site_tree``'s, move lines among them)
    on the control system *machine* stands for: a qudit's named line and
    its own, or a broadcast line and a line of one of its qudits."""
    system = getattr(machine, "_system", None)
    if system is None or not isinstance(system._machine, _NamedModel):
        return set()
    on = table(system).on
    places = module.line_places()
    count: dict[int, int] = {}
    number = 0
    for entry in lines:
        role = entry[0]
        if role not in ("drive", "readout"):
            continue
        place = places[number] if number < len(places) else 0
        number += 1
        qudit = entry[1]
        if role != "drive" or not isinstance(qudit, int) or qudit < 0:
            continue
        specs = on.get(("drive", qudit))
        spec = specs[place] if specs is not None and place < len(specs) else None
        reached = spec.qudits if spec is not None and spec.broadcast else (qudit,)
        for each in reached:
            count[each] = count.get(each, 0) + 1
    return {qudit for qudit, n in count.items() if n > 1}


# ── Compiling for such a control system ─────────────────────────────────────

_MODELS: dict[Any, Any] = {}


class _NamedModel:
    """Mixed into the model of a control system with a line with extras."""

    __slots__ = ()


def machine_model(model: Any) -> Any:
    """The class of the model that compiles for a control system with a
    line with extras: *model* (``compiler._MachineModel``, or a broadcast
    line's) whose ``_clocked_builder`` also sets the trace up for the
    lines, and whose ``_clocked_module`` gives each broadcast line its own
    entry."""
    found = _MODELS.get(model)
    if found is None:
        base = model

        def clocked_builder(self: Any, builder: Any, target: Any) -> Any:
            clocks = base._clocked_builder(self, builder, target)
            if hasattr(builder, "_next_id"):
                builder.named_lines = _Trace(self._system, builder, target)
                builder.tracer = _tracer(builder.tracer)
            return clocks

        def clocked_module(
            self: Any,
            module: Any,
            target: Any,
            clocks: Any,
            max_duration_cycles: int | None,
            used_links: Sequence[int] = (),
        ) -> Any:
            from .compiler import _MachineModel

            fine = _MachineModel._clocked_module(
                self, module, target, clocks, max_duration_cycles, used_links
            )
            _broadcast_entries(self._system, module, target)
            return fine

        found = _MODELS[model] = type(
            "_NamedLinesMachineModel",
            (_NamedModel, model),
            {
                "__module__": __name__,
                "__doc__": "``compiler._MachineModel`` of a system with a line with extras.",
                "_clocked_builder": clocked_builder,
                "_clocked_module": clocked_module,
                "__reduce__": _model_reduce,
                "_named_base": model,
            },
        )
    return found


def _model_reduce(self: Any) -> tuple[Any, ...]:
    from ._pickling import frozen_reduce

    broadcast = self._named_base.__module__ != "cudaq_pulse.compiler"
    return (_rebuilt_model, (frozen_reduce(self)[1][1], broadcast))


def _rebuilt_model(inputs: dict[str, Any], broadcast: bool) -> Any:
    from .compiler import _MachineModel

    base: Any = _MachineModel
    if broadcast:
        from ._broadcast_lines import machine_model as broadcast_model

        base = broadcast_model(_MachineModel)
    return machine_model(base)(**inputs)


def _broadcast_entries(system: ControlSystem, module: Any, target: Any) -> None:
    """Each broadcast line of *system* listed for the ``pulse-broadcast-lines``
    pass with its qudits, its tone's frequency and, where it is not its
    lowest qudit's first line, its number there."""
    entries = []
    for spec in table(system).broadcast:
        hz, _ = _tone_hz(spec, target)
        if hz is None:
            continue
        number = spec.numbers[spec.qudits[0]]
        entries.append(
            f"{{qudits = [{', '.join(map(str, spec.qudits))}], frequency_hz = {hz!r} : f64"
            + (f", line = {number} : i64" if number else "")
            + "}"
        )
    if entries:
        module.set_attributes(f"{{pulse.broadcast_lines = [{', '.join(entries)}]}}")
        module.run_passes(["pulse-broadcast-lines"])


def _tone_hz(spec: _Spec, target: Any) -> tuple[float | None, str | None]:
    """The frequency of broadcast line *spec*'s tone on *target*, and the
    error of a line without one (``_broadcast_lines._tone_hz``): of a line
    with a transition of its own, the frequency it states, else that
    transition's, which its qudits share."""
    from ._broadcast_lines import _tone_hz as broadcast_tone_hz

    transition = spec.transition
    if transition is None or target.frequency_frame == "own_carrier" or spec.line[3] is not None:
        return broadcast_tone_hz(spec.line, target)
    own = []
    for qudit in spec.qudits:
        default, tones = target._line_tones(qudit, False)
        if transition == default:
            own.append(target.frequencies[qudit])
        elif transition in tones:
            own.append(tones[transition])
        else:
            return None, (
                f"{spec.label} drives transition {transition}, which qudit {qudit} does not "
                f"have; it has {', '.join(map(repr, tones))}"
            )
    if len(set(own)) == 1:
        return own[0], None
    return None, (
        f"{spec.label} has one tone, on transition {transition}, and its qudits' "
        f"transitions are at different frequencies; state the tone's frequency_hz"
    )


class _Trace:
    """What a trace keeps of the lines of a control system with a line
    with extras: the table; for each line, the value it is acquired from
    (made before the trace, so a loop body keeps it), by line and qudit; the
    handles acquired so far, by their key, with their line."""

    __slots__ = ("table", "target", "values", "held", "reserved")

    def __init__(self, system: ControlSystem, builder: Any, target: Any) -> None:
        from .kernel.ir_builder import IRValue

        found = self.table = table(system)
        self.target = target
        self.held: dict[tuple[Any, ...], _Spec] = {}
        self.values: dict[tuple[int, int], Any] = {}
        first = builder._next_id
        broadcast = getattr(builder, "broadcast_lines", None)
        for specs in found.on.values():
            for spec in specs:
                for qudit in spec.qudits[:1] if spec.broadcast else spec.qudits:
                    if (id(spec), qudit) in self.values:
                        continue
                    entry = None
                    if spec.broadcast:
                        entry = _reached(spec, system, broadcast, builder, target)
                    if entry is None:
                        entry = IRValue(builder._next_id, "qref")
                        builder._next_id += 1
                    self.values[id(spec), qudit] = entry
        # The ids made here, a broadcast line's own included.
        self.reserved = builder._next_id - first
        if broadcast is None:
            # So that a builder made to find a record (PackedIRBuilder.finder)
            # is set up as this one (_broadcast_lines.armed_like, armed_like).
            builder.broadcast_lines = {}
            builder.broadcast_carriers = None


def _reached(spec: _Spec, system: ControlSystem, broadcast: Any, builder: Any, target: Any) -> Any:
    """The broadcast line *spec* as the trace takes it
    (``_broadcast_lines._Reached``): the trace's own where it has the line,
    else one made for it."""
    from ._broadcast_lines import _lines, _Reached

    lowest = spec.qudits[0]
    if broadcast is not None and _lines(system)[lowest] is spec.line:
        return broadcast[lowest]
    return _Reached(spec.qudits, _tone_hz(spec, target)[1], builder)


def armed_like(found: Any, builder: Any) -> None:
    """Set *found*, a new builder, up as *builder* was before its trace
    (``PackedIRBuilder.finder``), after its broadcast lines."""
    found.named_lines = builder.named_lines
    found.tracer = builder.tracer
    # _broadcast_lines.armed_like counted the ids of the trace's own
    # broadcast lines.
    found._next_id += builder.named_lines.reserved - sum(
        len(entry.qudits) for entry in dict.fromkeys(builder.broadcast_lines.values())
    )


def _extend_record(builder: Any, readout: bool, words: tuple[Any, ...]) -> None:
    """Make the line acquisition *builder* (a ``PackedIRBuilder``) just
    recorded carry the line's number, tone frequency, Rabi scale and
    transition (*words*; NaN: the qudit's, -1: none), as the module loader
    reads them."""
    from .kernel import packed_ir_builder as packed

    kind = packed._ALLOC_READOUT if readout else packed._ALLOC_DRIVE
    buffer = getattr(builder, "_buf", None)
    at = getattr(builder, "_cur", 0) - 4
    if buffer is None or at < 0 or buffer[at] != packed._header(kind, 3):
        raise UnsupportedError(
            "this trace does not record a line's own number, frequency or Rabi scale; compile "
            "the kernel with pulse.compile"
        )
    buffer[at] = packed._header(kind, 7)
    number, hz, scale, transition = words
    builder._put((number, packed._f2i(hz), packed._f2i(scale), transition))


# ── The trace ───────────────────────────────────────────────────────────────

_TRACERS: dict[Any, Any] = {}


def _tracer(base: Any) -> Any:
    """The tracer *base* (``None``: the plain one) that takes lines by
    name, and a qudit's line as its line with extras where it has one."""
    from .kernel._emitter import PulseIREmitter

    base = base or PulseIREmitter
    found = _TRACERS.get(base)
    if found is None:
        found = _TRACERS[base] = type(f"Named{base.__name__}", (_Named, base), {"__slots__": ()})
    return found


class _Acquisition(str):
    """The op name a trace logs a named line's acquisition with, so that a
    loop that acquires it before itself acquires the same line."""

    spec: _Spec
    qudit: int


class _Named:
    """Traces the acquisition of a line with extras, and of a qudit two
    lines of a role reach, here, and ``line=``; anything else as the tracer
    it is mixed into."""

    __slots__ = ()

    def _dispatch_call(self, callable_val: Any, call_args: list[Any], kwargs: Any) -> None:
        if kwargs and "line" in kwargs:
            from .kernel._emitter import _ACQUIRES, _PULSE_FUNCTIONS

            if callable_val.__class__ is tuple and len(callable_val) == 2:
                name = callable_val[1] if callable_val[0] == "__unresolved__" else None
            else:
                try:
                    name = _PULSE_FUNCTIONS.get(callable_val)
                except TypeError:
                    name = None
            if name in _ACQUIRES:
                self.stack.append(acquire_named(self, name, call_args, kwargs))  # type: ignore[attr-defined]
                return
        super()._dispatch_call(callable_val, call_args, kwargs)  # type: ignore[misc]

    def _emit_pulse_call(self, fname: str, call_args: list[Any]) -> Any:
        if fname.__class__ is _Acquisition:
            acquired: Any = fname
            return _acquire(self, str(fname), acquired.spec, acquired.qudit)
        if fname == "get_drive_line" or fname == "get_readout_line":
            spec = _qudit_line(self, fname, call_args)
            if spec is not None:
                return spec
        return super()._emit_pulse_call(fname, call_args)  # type: ignore[misc]

    def _value_attribute(self, value: Any, name: str) -> Any:
        chan = value.chan
        if chan is not None and (name == "tones" or name == "get_calibration"):
            builder: Any = self.b  # type: ignore[attr-defined]
            spec = builder.named_lines.held.get(chan.held.key)
            if spec is not None:
                if name == "get_calibration":
                    return _LineCalibrations(builder, chan.held, spec).get_calibration
                if not spec.broadcast:
                    from .kernel._emitter import _Tones

                    tones = _Tones(self, chan.held)  # type: ignore[arg-type]
                    if spec.transition is not None:
                        tones._default = spec.transition
                    return tones
        return super()._value_attribute(value, name)  # type: ignore[misc]


def _role(fname: str) -> str:
    return "readout" if fname == "get_readout_line" else "drive"


def _qudit_of(builder: Any, value: Any, fname: str) -> int:
    from .kernel.ir_builder import IRValue

    if value.__class__ is not IRValue or value.vtype != "qref":
        raise CompilationError(
            f"{fname}() takes qudits; got {value!r}",
            code="wrong_argument",
        )
    qudit = builder._qref_to_qudit.get(value.vid)
    if qudit is None or qudit < 0:
        raise CompilationError(
            f"{fname}(): this qudit is a runtime parameter (annotated Qudit), and the control "
            "system names its lines or gives a line a transition or Rabi scale, which a "
            "run-time qudit's line does not know yet; pass the qudit when the kernel is lowered "
            "(a parameter without the Qudit annotation)",
            code="control_system",
        )
    return int(qudit)


def _qudit_line(tracer: Any, fname: str, call_args: list[Any]) -> Any:
    """``get_drive_line(q)`` (or of a broadcast line's qudits) or
    ``get_readout_line(q)``: the acquisition of q's line where it has
    extras, an error where two lines of the role reach q, else ``None``
    (the tracer mixed into takes it)."""
    from .kernel.ir_builder import IRValue

    builder = tracer.b
    trace = builder.named_lines
    role = _role(fname)
    if role not in trace.table.roles or not call_args:
        return None
    first = call_args[0]
    if first.__class__ is not IRValue or first.vtype != "qref":
        return None
    qudit = builder._qref_to_qudit.get(first.vid)
    if qudit is None:
        return None
    if qudit < 0:
        _qudit_of(builder, first, fname)
    specs = trace.table.on.get((role, qudit))
    if specs is None:
        return None
    spec = _default(specs)
    if spec is None:
        names = ", ".join(repr(each.name) for each in specs)
        raise CompilationError(
            f"{fname}(): qudit {qudit} is reached by {len(specs)} {role} lines, {names}, each "
            f"named; name the one to take, as {fname}(q, line={specs[0].name!r})",
            code="control_system",
        )
    if spec.broadcast:
        from ._broadcast_lines import _line_arguments

        # The broadcast line's own checks of the qudits named.
        _line_arguments(builder, call_args)
        return _acquire(tracer, fname, spec, spec.qudits[0])
    if len(call_args) > 1:
        return None
    return _acquire(tracer, fname, spec, qudit)


def _default(specs: list[_Spec]) -> _Spec | None:
    """Of the lines of a role that reach a qudit, the one ``get_*_line(q)``
    takes: the only one, else the one without a name; ``None`` when each
    is named."""
    if len(specs) == 1:
        return specs[0]
    for spec in specs:
        if spec.name is None:
            return spec
    return None


def acquire_named(tracer: Any, fname: str, call_args: list[Any], kwargs: dict[str, Any]) -> Any:
    """``get_drive_line(..., line=name)`` or ``get_readout_line(...,
    line=name)``: the line named *name*, whole without qudits, else its
    handle for the qudit given (of a broadcast line, one or all of its
    qudits)."""
    keywords = dict(kwargs)
    name = keywords.pop("line")
    if keywords:
        raise CompilationError(
            f"{fname}: got an unexpected keyword argument {next(iter(keywords))!r}",
            code="wrong_argument",
        )
    role = _role(fname)
    builder = tracer.b
    trace = getattr(builder, "named_lines", None)
    spec = None
    if name.__class__ is str and trace is not None:
        spec = trace.table.by_name.get((role, name))
    if spec is None:
        raise unknown_line(builder, fname, call_args, name)
    qudits = [_qudit_of(builder, value, fname) for value in call_args]
    if spec.broadcast:
        given = set(qudits)
        if (
            qudits
            and (not given <= set(spec.qudits) or (len(qudits) > 1 and given != set(spec.qudits)))
            or len(given) != len(qudits)
        ):
            raise CompilationError(
                f"{fname}(): {spec.label} reaches qudits {_ranges(list(spec.qudits))}; name any "
                f"one of them, all of them, each once, or none; got {_ranges(sorted(given))}",
                code="control_system",
            )
        return _acquire(tracer, fname, spec, spec.qudits[0])[0]
    if not qudits:
        if len(spec.qudits) > 1:
            # A line with a tone per qudit: its line of each qudit.
            return tuple(_acquire(tracer, fname, spec, qudit)[0] for qudit in spec.qudits)
        qudits = [spec.qudits[0]]
    if len(qudits) > 1:
        raise CompilationError(
            f"{fname}(): {spec.label} is taken for one qudit, got {len(qudits)}",
            code="wrong_argument",
        )
    if qudits[0] not in spec.numbers:
        raise CompilationError(
            f"{fname}(): {spec.label} reaches qudits {_ranges(list(spec.qudits))}, not qudit "
            f"{qudits[0]}",
            code="control_system",
        )
    return _acquire(tracer, fname, spec, qudits[0])[0]


class LineKeywordError(CompilationError):
    """``line=`` of ``get_drive_line`` or ``get_readout_line`` on a system
    none of whose lines has a name, transition or Rabi scale, raised where
    the call binds (``_emitter._bind_positional``); the tracer's loop raises
    ``unknown_line(builder)`` in its place, which names the qudit."""

    def __init__(self, fname: str, call_args: list[Any], name: Any) -> None:
        super().__init__(f"{fname}(): no line is named {name!r}", code="control_system")
        self.call = (fname, call_args, name)

    def unknown_line(self, builder: Any) -> CompilationError:
        return unknown_line(builder, *self.call)


def unknown_line(builder: Any, fname: str, call_args: list[Any], name: Any) -> CompilationError:
    """The error of ``line=name`` where no line of the role has that name:
    of the one qudit given, the names of its lines of the role, or that
    it has none or no such line at all, and the names the control system
    has; without a control system, that no line has a name."""
    role = _role(fname)
    if name.__class__ is not str:
        return CompilationError(
            f"{fname}(): line= is the name of a {role} line, a str; got {name!r}",
            code="wrong_argument",
        )
    from .kernel.ir_builder import IRValue

    qudit = None
    if len(call_args) == 1 and call_args[0].__class__ is IRValue:
        qudit = getattr(builder, "_qref_to_qudit", {}).get(call_args[0].vid)
        if qudit is not None and qudit < 0:
            qudit = None
    declared = "DriveLine" if role == "drive" else "ReadoutLine"
    # The quantum system the trace is of (None: a trace without one).
    system = getattr(getattr(builder, "line_tones", None), "__self__", None)
    control = getattr(system, "control_system", None)
    if control is None:
        said = f"{fname}(): " + ("no" if qudit is None else f"qudit {qudit} has no")
        said += f" {role} line named {name!r}"
        if system is not None:
            said += "; the quantum system has no control system, so no line has a name"
            if qudit is not None:
                said += f" ({fname}(q) takes the qudit's own)"
            said += (
                f"; a line is named in a control system, as "
                f"{declared}({0 if qudit is None else qudit}, name={name!r})"
            )
        return CompilationError(said, code="control_system")
    lines = [
        line
        for controller in control.controllers
        for line in (controller.drive_lines if role == "drive" else controller.readout_lines)
    ]
    known = sorted({line.name for line in lines if line.name is not None})
    own: list[str] = []
    if qudit is None:
        said = f"{fname}(): the control system has no {role} line named {name!r}"
        if not known:
            said += (
                f"; a {role} line is named where it is declared, as "
                f"{declared}(0, name={name!r}), in the quantum system's control system"
            )
    else:
        said = f"{fname}(): qudit {qudit} has no {role} line named {name!r}"
        reaching = [line for line in lines if qudit in line.qudits]
        own = sorted(line.name for line in reaching if line.name is not None)
        if not reaching:
            said += f"; no {role} line of the control system reaches qudit {qudit}"
        elif own:
            said += f"; its {role} lines are named {', '.join(map(repr, own))}"
        else:
            said += f"; its {role} line has no name ({fname}(q) takes it)"
            if not known:
                said += (
                    f"; a {role} line is named where it is declared, as "
                    f"{_declaration(declared, reaching[0], name)}"
                )
    if known and known != own:
        said += f"; the control system's {role} lines are named {', '.join(map(repr, known))}"
    return CompilationError(said, code="control_system")


def _declaration(declared: str, line: Any, name: str) -> str:
    """*line*'s declaration with ``name=``: ``DriveLine(1, name='x')``,
    ``DriveLine([0, 1], name='x')``, ``DriveLine([0, 1, 2], broadcast=True,
    name='x')``."""
    qudits = list(line.qudits)
    where = str(qudits[0]) if len(qudits) == 1 else str(qudits)
    broadcast = ", broadcast=True" if getattr(line, "broadcast", False) else ""
    return f"{declared}({where}{broadcast}, name={name!r})"


# The bit of a line's transition word that says the target's model drives
# that transition alone (|i><j| + h.c.) on such a line, where core drives the
# qudit's own operator.
_ONE_TRANSITION = 1 << 30


def _one_transition(builder: Any) -> bool:
    """Whether the model of the quantum system *builder* traces for drives
    a line that states its transition on that transition alone: a target's
    model says so with ``_drives_one_transition = True``."""
    system = builder.line_tones.__self__
    return bool(getattr(system._description.model, "_drives_one_transition", False))


def _acquire(tracer: Any, fname: str, spec: _Spec, qudit: int) -> Any:
    """The handle of line *spec* on *qudit* (a broadcast line's lowest):
    as it now is where the trace holds it, else acquired, from the value
    the trace keeps for that line and qudit."""
    from .kernel._emitter import _OP_NAMES

    builder = tracer.b
    trace = builder.named_lines
    entry = trace.values[id(spec), qudit]
    if spec.broadcast:
        if entry.error is not None:
            raise CompilationError(entry.error, code="control_system")
        qref = entry.values[0]
        builder._qref_to_qudit.update(entry.vids)
        builder._line_qudit.update(entry.vids)
        top = entry.qudits[-1]
    else:
        qref = entry
        builder._qref_to_qudit[qref.vid] = qudit
        top = qudit
    if builder.qudit_count <= top:
        builder.qudit_count = top + 1
    number = spec.numbers[qudit]
    # The value is the line's own (``_Trace``), so it keys the line.
    key = (qref.vid, fname)
    lines = tracer._lines
    held = lines.held.get(key)
    if held is not None:
        lines.share(held)
        return held.cells[0].value, held.cells[1].value
    logged = _Acquisition(fname)
    logged.spec = spec
    logged.qudit = qudit
    lines.log.append((logged, qref))
    if getattr(builder, "_arm_lines", None) is not None:
        from .kernel._arm_lines import first_fetch

        first_fetch(tracer, key, fname)
    tracer._acquired[0] += 1
    readout = fname == "get_readout_line"
    types = ("readout_line" if readout else "drive_line", "tone")
    results: Any
    if spec.plain_on(qudit):
        results = builder.emit(_OP_NAMES[fname], (qref,), types, {})
    else:
        hz: Any = math.nan
        transition = spec.transition
        word = -1
        if transition is not None:
            word = transition[0] << 16 | transition[1]
            if not readout and _one_transition(builder):
                word |= _ONE_TRANSITION
            if readout:
                # Which levels the probe tells apart: a transition of the
                # qudit's, checked; the readout tone stays the qudit's.
                tones = builder.line_tones(qudit, False)[1]
                if transition not in tones:
                    raise CompilationError(
                        f"{spec.label} distinguishes transition {transition}, which qudit "
                        f"{qudit} does not have; it has {', '.join(map(repr, tones))}",
                        code="control_system",
                    )
            elif not spec.broadcast:
                default, tones = builder.line_tones(qudit, readout)
                if transition != default:
                    hz = tones.get(transition) if transition in tones else None
                    if hz is None:
                        raise CompilationError(
                            f"{spec.label} drives transition {transition}, which qudit {qudit} "
                            f"does not have; it has {', '.join(map(repr, tones))}",
                            code="control_system",
                        )
        results = builder.emit(_OP_NAMES[fname], (qref,), types, {})
        _extend_record(
            builder,
            readout,
            (
                number,
                math.nan if hz is None else hz,
                math.nan if spec.scale is None else spec.scale,
                word,
            ),
        )
    lines.add(key, results)
    trace.held[key] = spec
    return results


# ── Calibrations ────────────────────────────────────────────────────────────


class _Holder:
    """A line's calibrations as ``quantum_systems.base._qudit_calibration``
    reads a qudit's: its calibrations, its drive (with the Rabi scale it
    states, else its qudit's) and the name its errors give."""

    __slots__ = ("_calibrations", "drive", "index", "label")

    def __init__(self, spec: _Spec, qudit: Any) -> None:
        from .quantum_systems.base import Drive, _drive_scale

        self._calibrations = spec.calibrations
        scale = spec.scale if spec.scale is not None else _drive_scale(qudit)
        self.drive = Drive(amplitude_scale_rad_per_ns=scale)
        self.index = spec.label
        self.label = None


class _LineCalibrations:
    """``line.get_calibration`` of a line with extras: the line's own
    calibration of the gate on its transition (derived as ``pulse.gates``
    describes), else, on a line that is taken for one qudit, the qudit's."""

    __slots__ = ("_system", "_spec", "_qudit")

    def __init__(self, builder: Any, held: Any, spec: _Spec) -> None:
        self._system = builder.line_tones.__self__
        self._spec = spec
        self._qudit = builder._qref_to_qudit.get(held.key[0])

    def get_calibration(self, gate: Any, transition: Any = None) -> Any:
        from .quantum_systems.base import _DEFAULT_TRANSITION, _gate_label, _gate_name

        spec = self._spec
        at = transition if transition is not None else (spec.transition or _DEFAULT_TRANSITION)
        system = self._system
        try:
            if spec.calibrations:
                from .quantum_systems.base import _qudit_calibration

                holder = _Holder(spec, system._description.qudits[self._qudit])
                try:
                    return _qudit_calibration(cast("Any", holder), gate, at)
                except NotFoundError:
                    pass
            if not spec.broadcast:
                return system._line_calibration(self._qudit, spec.role == "readout", gate, at)
            found = []
            for qudit in spec.qudits:
                try:
                    found.append(system._line_calibration(qudit, spec.role == "readout", gate, at))
                except NotFoundError:
                    break
            else:
                if all(each == found[0] for each in found):
                    return found[0]
        except (NotFoundError, InvalidTypeError, InvalidValueError, UnsupportedError) as error:
            raise CompilationError(Exception.__str__(error), code="calibration") from error
        try:
            said = _gate_label(_gate_name(gate))
        except (InvalidTypeError, InvalidValueError):
            said = repr(gate)
        raise CompilationError(
            f"{spec.label} holds no {said} calibration"
            + ("" if at == _DEFAULT_TRANSITION else f" of transition {tuple(at)}")
            + f", and its qudits {_ranges(list(spec.qudits))} do not publish one and the same; "
            "give the line calibrations={pulse.gates.X90: ...}",
            code="calibration",
        )
