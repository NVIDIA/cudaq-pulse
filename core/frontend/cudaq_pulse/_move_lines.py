# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``MoveLine``: a line of a controller that carries qudits between sites.

Loaded the first time ``cudaq_pulse.controller.MoveLine`` is read, a
controller is given ``move_lines``, a kernel takes a move line, or a drive
line says it reaches qudits in transit (``DriveLine(...,
reaches_moving=True)``), so that a program without moves imports none of it.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from ._errors import InvalidTypeError, InvalidValueError, _hide
from ._waits import _GridWaitLengths, _WaitLengths

# pytest leaves this module's lines out of a PulseError's traceback.
__tracebackhide__ = _hide

__all__ = ["MoveLine"]


class MoveLine:
    """A line of a controller that carries qudits from the sites they sit
    at to other sites of the quantum system (``Controller(move_lines=[...])``).
    A kernel takes it with ``get_move_line()``, or ``get_move_line(line=name)``
    among several, and carries qudits with ``move(line, *qudits, to=...)``.

    The line states its own rules through two methods the compiler calls
    with plain data, and nothing else about it is read:

    - ``shortest_ns(positions, at, moving)``: the shortest duration, in ns,
      of a move that carries each qudit of ``moving`` (qudit index -> the
      site it is carried to) while every qudit sits where ``at`` says (qudit
      index -> site); ``positions`` gives each site's position, by site
      index, as ``(x, y)`` or ``(x, y, z)`` in um. It raises
      ``ControllerLimitError`` naming the line's rule for a move the line
      cannot make at all. A move given a shorter ``duration=`` is a
      ``ControllerLimitError``; a move given none lasts this long, rounded
      up to a whole cycle.
    - ``path(start, end, s)``: where a qudit carried from position *start*
      to position *end* is at the fraction *s* (0 to 1) of the move's
      duration. By default a straight line at constant speed.

    ``MoveLine`` itself has no rule: give a line by a subclass that defines
    ``shortest_ns`` (and ``path`` where the motion is not straight at
    constant speed). ``name`` is how a kernel names the line among several
    (``None``: the only one).

    While a move carries a qudit, a drive or readout that reaches it is
    refused, unless the drive is on a line that says it reaches moving
    qudits (``DriveLine(..., reaches_moving=True)``).
    """

    __slots__ = ("_name",)

    def __init__(self, *, name: str | None = None) -> None:
        if name is not None and (name.__class__ is not str or not name):
            raise InvalidTypeError(f"MoveLine name= is a non-empty str or None, got {name!r}")
        self._name = name

    @property
    def name(self) -> str | None:
        """How a kernel names the line (``get_move_line(line=name)``), or ``None``."""
        return self._name

    def shortest_ns(
        self,
        positions: Sequence[Sequence[float]],
        at: Mapping[int, int],
        moving: Mapping[int, int],
    ) -> float:
        """The shortest duration in ns of a move that carries each qudit of
        *moving* to its site there, every qudit sitting where *at* says;
        raises ``ControllerLimitError`` for a move the line cannot make."""
        from ._errors import UnsupportedError

        raise UnsupportedError(
            f"{type(self).__name__} states no rule for a move: a move line is a subclass "
            "of MoveLine that defines shortest_ns(positions, at, moving)"
        )

    def path(self, start: Sequence[float], end: Sequence[float], s: float) -> tuple[float, ...]:
        """Where a qudit carried from *start* to *end* is at the fraction
        *s* of the move's duration: on the straight line between them, at
        constant speed."""
        return tuple(a + (b - a) * s for a, b in zip(start, end, strict=True))

    def __repr__(self) -> str:
        named = "" if self._name is None else f"name={self._name!r}"
        return f"{type(self).__name__}({named})"


# ── Drive lines that reach qudits in transit ────────────────────────────────

# By line class, the class of its lines that reach qudits in transit.
_CLASSES: dict[type, type] = {}


class _ReachesMoving(tuple[Any, ...]):
    """What a drive line that reaches qudits in transit adds to its class
    (``DriveLine(..., reaches_moving=True)``): the flag, in its equality (by
    class), repr, pickle and system file data. ``_inner`` is the class of
    the same line without it: a plain, broadcast or limited line's."""

    __slots__ = ()
    _inner: type

    @property
    def reaches_moving(self) -> bool:
        return True

    def _without(self) -> Any:
        """The line without the flag."""
        inner: Any = tuple.__new__(self._inner, tuple(self))
        held = getattr(self, "__dict__", None)
        if held:
            inner.__dict__.update(held)
        return inner

    def __repr__(self) -> str:
        return repr(self._without())[:-1] + ", reaches_moving=True)"

    def __reduce__(self) -> tuple[Any, ...]:
        return (reaching_line, (self._without(), True))

    def _undelayed(self) -> Any:
        return reaching_line(self._without()._undelayed(), True)

    def _data(self) -> Any:
        """The line as the controller exports list it: without the flag,
        which a system file alone holds (``_file_data``)."""
        return self._without()._data()

    def _file_data(self) -> dict[str, Any]:
        inner = self._without()
        written = getattr(inner, "_file_data", None)
        return _flagged(inner._data() if written is None else written())


def _flagged(data: Any) -> dict[str, Any]:
    flagged: dict[str, Any] = dict(data) if isinstance(data, dict) else {"qudit": data}
    flagged["reaches_moving"] = True
    return flagged


def reaching_line(line: Any, reaches_moving: Any) -> Any:
    """*line* (a ``DriveLine``, made with every other keyword it was given)
    stating that it reaches qudits in transit (``reaches_moving=True``)."""
    if reaches_moving is not True:
        raise InvalidTypeError(
            f"{type(line).__name__}.reaches_moving is True or False, got {reaches_moving!r}"
        )
    if line._role != "drive":
        raise InvalidValueError(
            "ReadoutLine states no reaches_moving: a drive line (DriveLine) says that it "
            "reaches qudits while a move carries them"
        )
    base = type(line)
    if isinstance(line, _ReachesMoving):
        return line
    cls = _CLASSES.get(base)
    if cls is None:
        cls = type(
            base.__name__,
            (_ReachesMoving, base),
            {"__module__": base.__module__, "__qualname__": base.__qualname__, "_inner": base},
        )
        _CLASSES[base] = cls
        from ._system import _LIMITED, _REACHING

        _REACHING.add(cls)
        if base in _LIMITED:
            _LIMITED.add(cls)
    made: Any = tuple.__new__(cls, tuple(line))
    held = getattr(line, "__dict__", None)
    if held:
        made.__dict__.update(held)
    return made


def file_data(controller: Any, data: dict[str, Any]) -> None:
    """*data*, ``controller.as_dict()``, with the drive lines that reach
    qudits in transit saying so (``"reaches_moving": true``)."""
    data["drive_lines"] = [
        line._file_data()
        if isinstance(line, _ReachesMoving)
        else (line._file_data() if hasattr(line, "_file_data") else line._data())
        for line in controller.drive_lines
    ]


def move_lines(value: Any) -> tuple[MoveLine, ...]:
    """``Controller.move_lines`` as a tuple of ``MoveLine``, names unique."""
    if isinstance(value, (str, bytes, Mapping, MoveLine)) or not isinstance(value, Iterable):
        raise InvalidTypeError(f"Controller.move_lines is a list of MoveLine, got {value!r}")
    lines = tuple(value)
    for index, line in enumerate(lines):
        if not isinstance(line, MoveLine):
            raise InvalidTypeError(
                f"Controller.move_lines[{index}] is not a MoveLine: {line!r}; a move line is "
                "a subclass of cudaq_pulse.controller.MoveLine that states its rules"
            )
        if type(line).shortest_ns is MoveLine.shortest_ns:
            raise InvalidTypeError(
                f"Controller.move_lines[{index}] ({line!r}) states no rule for a move: a move "
                "line is a subclass of MoveLine that defines shortest_ns(positions, at, moving)"
            )
    names = [line.name for line in lines if line.name is not None]
    if len(names) != len(set(names)):
        twice = next(n for n in names if names.count(n) > 1)
        raise InvalidValueError(f"Controller.move_lines names the line {twice!r} twice")
    return lines


def lines_of(machine: Any) -> list[MoveLine]:
    """The move lines of the control system a program is compiled for
    (*machine*, ``ControlSystem._machine``), controller after controller:
    a move line's index in the program is its place here."""
    return [line for controller in _controllers(machine) for line in controller.move_lines]


def find(machine: Any, name: str | None) -> tuple[int, MoveLine]:
    """The index and line ``get_move_line(line=name)`` takes on the control
    system *machine* stands for: the one named *name*, or with no name the
    only one."""
    from ._errors import CompilationError

    lines = lines_of(machine)
    if not lines:
        raise CompilationError(
            "get_move_line(): the control system has no move line; give a controller "
            "move_lines=[...] (a MoveLine that states its rules), and compile for it",
            code="control_system",
        )
    if name is None:
        if len(lines) > 1:
            named = [line.name for line in lines]
            raise CompilationError(
                f"get_move_line(): the control system has {len(lines)} move lines; name one "
                f"with get_move_line(line=...): {named!r}",
                code="control_system",
            )
        return 0, lines[0]
    for index, line in enumerate(lines):
        if line.name == name:
            return index, line
    from ._errors import _closest

    known = [line.name for line in lines if line.name is not None]
    close = _closest(name, known)
    hint = f" (did you mean {close!r}?)" if close else ""
    raise CompilationError(
        f"get_move_line(): the control system has no move line {name!r}{hint}; it has {known!r}",
        code="control_system",
    )


def _controllers(machine: Any) -> Sequence[Any]:
    """The controllers of the control system *machine* stands for."""
    controller = getattr(machine, "controller", None)
    if controller is not None:
        return (controller,)
    system = getattr(machine, "_system", None)
    return () if system is None else system.controllers


def _drive_places(lines: Sequence[Sequence[Any]], module: Any) -> list[tuple[int, int] | None]:
    """By index among *lines* (``site_tree``'s of scheduled *module*), the
    (qudit, place) of each drive line, the place being its line's among the
    drive lines that reach the qudit (``line_places``); ``None`` for the
    other lines. Only a control system with named lines gives a qudit two
    drive lines: without one every place is 0."""
    from ._system import _Line

    # line_places() numbers the drive and readout lines alone, in the
    # order site_tree() lists them among the move lines.
    places = module.line_places() if _Line._named else None
    found: list[tuple[int, int] | None] = []
    number = 0
    for entry in lines:
        if entry[0] == "move":
            found.append(None)
            continue
        place = places[number] if places is not None and number < len(places) else 0
        number += 1
        qudit = entry[1]
        found.append((qudit, place) if entry[0] == "drive" and isinstance(qudit, int) else None)
    return found


def _by_place(machine: Any, wanted: Any) -> dict[tuple[int, int], Any]:
    """By (qudit, place) of each qudit a drive line reaches, the place being
    the line's among the drive lines that reach the qudit, in the order the
    controllers list them (as ``_line_limits._stated``), ``wanted(line)``
    where it is not ``None``."""
    found: dict[tuple[int, int], Any] = {}
    places: dict[int, int] = {}
    for held in _controllers(machine):
        for line in held.drive_lines:
            value = wanted(line)
            for qudit in line.qudits:
                place = places.get(qudit, 0)
                places[qudit] = place + 1
                if value is not None:
                    found[qudit, place] = value
    return found


def reaching(lines: Sequence[Sequence[Any]], machine: Any, module: Any) -> frozenset[int]:
    """The indices, among the *lines* of scheduled *module* (``site_tree``'s),
    of the drive lines that reach qudits while they are carried: those of
    the control system's drive lines that say so (``reaches_moving``), each
    by line, not by qudit, as two named lines of a qudit are two lines. The
    one set the time check, the idle windows and the check of a fill take."""
    reach = _by_place(
        machine, lambda line: True if getattr(line, "reaches_moving", False) else None
    )
    if not reach:
        return frozenset()
    return frozenset(
        index
        for index, key in enumerate(_drive_places(lines, module))
        if key is not None and key in reach
    )


def named(lines: Sequence[Sequence[Any]], machine: Any, module: Any) -> list[tuple[Any, ...]]:
    """*lines* (``site_tree``'s of scheduled *module*) with the name of each
    move line, and of each drive line, where it has one, for the messages:
    ``("move", index, name)``, ``("drive", qudit, name)``."""
    found = lines_of(machine)
    names: dict[tuple[int, int], Any] = {}
    places: list[tuple[int, int] | None] = []
    from ._system import _Line

    if _Line._named:
        names = _by_place(machine, lambda line: line.name)
        if names:
            places = _drive_places(lines, module)
    out: list[tuple[Any, ...]] = []
    for index, entry in enumerate(lines):
        if entry[0] == "move" and 0 <= entry[1] < len(found) and found[entry[1]].name:
            out.append(("move", entry[1], found[entry[1]].name))
            continue
        key = places[index] if index < len(places) else None
        if key is not None and key in names:
            out.append((entry[0], entry[1], names[key]))
        else:
            out.append(tuple(entry))
    return out


def carried(moves: Mapping[int, Iterable[int]] | None, machine: Any) -> str:
    """What a program moves, for the messages: "qudits 0, 1 on move line
    'mover'", from *moves* (by move line index, the qudits moves on it
    carry, as the trace records them)."""
    if not moves:
        return "qudits"
    found = lines_of(machine)
    parts = []
    for index, qudits in sorted(moves.items()):
        name = found[index].name if 0 <= index < len(found) else None
        line = f"move line {name!r}" if name else f"move line {index}"
        held = sorted(qudits)
        if not held:
            parts.append(f"no qudit on {line}")
            continue
        noun = "qudit" if len(held) == 1 else "qudits"
        parts.append(f"{noun} {', '.join(map(str, held))} on {line}")
    return "; ".join(parts)


def confirm(
    module: Any,
    machine: Any,
    clock_ghz: float,
    moves: Mapping[int, Iterable[int]] | None = None,
) -> None:
    """Check scheduled *module*, which takes a move line, against where its
    qudits are over time (``_sites_time.confirm``). *moves* is what the
    trace records of its moves (``carried``), for the refusals."""
    from ._errors import UnsupportedError
    from ._sites_time import confirm as confirmed

    try:
        lines, tree = module.site_tree()
    except UnsupportedError as error:
        if "holds a coupling line" not in str(error):
            raise
        coupling = [
            tuple(row[1]) if isinstance(row[1], (tuple, list)) else (row[1],)
            for row in module.lines()
            if row[0] == "coupling"
        ]
        held = ", ".join(f"the coupling line of qudits {list(q)}" for q in coupling)
        raise UnsupportedError(
            f"a program that moves {carried(moves, machine)} and holds "
            f"{held or 'a coupling line'} is not supported yet: the check of where its "
            "qudits are over time does not read a program with a coupling line"
        ) from None
    except RuntimeError as error:
        if "pulse.call" not in str(error):
            raise
        raise UnsupportedError(
            f"a program that moves {carried(moves, machine)} and keeps a called kernel as "
            "one call (pulse.call) is not supported yet: where its qudits are over time is "
            "checked on a program whose calls are written out"
        ) from None
    confirmed(
        named(lines, machine, module),
        tree,
        reaches_moving=reaching(lines, machine, module),
        clock_ghz=clock_ghz,
    )


def latest_end(module: Any) -> int:
    """The latest end, in cycles, of the moves and the waits on move lines
    of scheduled *module*, over every round of the loops around them and
    both arms of every if: what no event lists."""
    lines, tree = module.site_tree()
    moving = {index for index, entry in enumerate(lines) if entry[0] == "move"}
    end = 0

    def walk(nodes: Sequence[Any], trips: tuple[int, ...]) -> None:
        nonlocal end
        for node in nodes:
            kind = node[0]
            if kind == "for":
                if node[1] > 0:
                    walk(node[2], (*trips, int(node[1])))
            elif kind == "if":
                walk(node[1], trips)
                walk(node[2], trips)
            elif kind in ("move", "wait") and node[2] in moving:
                start, duration, shifts = node[4], node[5], node[6]
                if start is None or duration is None or None in shifts:
                    continue
                last = start + sum(
                    (n - 1) * shift for n, shift in zip(trips, shifts, strict=True) if shift > 0
                )
                end = max(end, last + duration)

    walk(tree, ())
    return end


# ── The check of each call's schedule ───────────────────────────────────────
#
# A wait whose length a float argument gives is scheduled again for each
# call's values (``ScheduledKernel.bind``), and compile() checked only the
# module traced with that length unknown. A program that moves qudits and
# has such a wait keeps its wait lengths' checks in a class of its own,
# whose check also checks the schedule of the call's values against where
# the qudits are over time; every other program keeps the class it had.


def _confirm_values(lengths: Any, values: Sequence[float]) -> None:
    """``confirm`` of the module scheduled for a call's *values*, once for
    the last values checked."""
    key = tuple(values)
    if key == lengths._last:
        return
    from ._programs import _schedule_args

    lowered, moves = lengths._moved
    arguments = [float(v) for v in key]
    args = _schedule_args(lowered.options, getattr(lowered, "clocks", None))
    with lowered._lock:
        module = lowered._module.specialize(arguments, [], *args)
    confirm(module, lowered.options.machine, lowered.quantum_system.clock_ghz, moves)
    lengths._last = key


class _MovedWaitLengths(_WaitLengths):
    """``_WaitLengths`` of a program that moves qudits."""

    __slots__ = ("_last", "_moved")
    # The program and its moves (``checked_waits``); the values last checked.
    _moved: tuple[Any, Mapping[int, Iterable[int]] | None]
    _last: tuple[float, ...] | None

    def check(self, values: Sequence[float]) -> None:
        super().check(values)
        _confirm_values(self, values)

    def __reduce__(self) -> tuple[Any, ...]:
        return (*super().__reduce__(), (None, {"_moved": self._moved, "_last": None}))


class _MovedGridWaitLengths(_GridWaitLengths):
    """``_GridWaitLengths`` of a program that moves qudits."""

    __slots__ = ("_last", "_moved")
    # The program and its moves (``checked_waits``); the values last checked.
    _moved: tuple[Any, Mapping[int, Iterable[int]] | None]
    _last: tuple[float, ...] | None

    def check(self, values: Sequence[float]) -> None:
        super().check(values)
        _confirm_values(self, values)

    def __reduce__(self) -> tuple[Any, ...]:
        return (*super().__reduce__(), (None, {"_moved": self._moved, "_last": None}))


def checked_waits(waits: Any, lowered: Any, moves: Mapping[int, Iterable[int]] | None) -> Any:
    """*waits* (the wait lengths of *lowered*, a program that moves qudits)
    with a check that also confirms the schedule of each call's values."""
    grid = isinstance(waits, _GridWaitLengths)
    cls: type[_WaitLengths] = _MovedGridWaitLengths if grid else _MovedWaitLengths
    made: Any = cls.__new__(cls)
    made.waits = waits.waits
    made.length = waits.length
    made.shapes = waits.shapes
    made.sigmas = waits.sigmas
    made.ok = waits.ok
    if grid:
        made.grids = waits.grids
    made._moved = (lowered, moves)
    made._last = None
    return made
